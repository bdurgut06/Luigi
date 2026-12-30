//! `cargo xtask alpine`: boot the full Alpine arm64 live system (OpenRC, login, apk) and time commands in it.
//!
//! The ISO is fetched into the target directory. The root filesystem is a tmpfs, so nothing survives poweroff.

use std::io::{self, IsTerminal, Read, Write};
use std::os::fd::AsFd;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::linux::{Console, Disk, END_TAG, SpawnOptions, find_end_marker};
use crate::{Result, run_tool};

const ISO: &str = "alpine-virt-3.21.10-aarch64.iso";
const ISO_URL: &str = "https://dl-cdn.alpinelinux.org/alpine/v3.21/releases/aarch64";
const ISO_SHA256: &str = "119f78d3e6cb1412dc47acdb05c9b0b75147b4234b2b9d63a000eeb98bea4220";
pub(crate) const APPEND: &str = "console=ttyAMA0 modules=loop,squashfs,sd-mod,usb-storage quiet";

const BOOT_TIMEOUT: Duration = Duration::from_secs(300);
const SETUP_TIMEOUT: Duration = Duration::from_secs(60);
const COMMAND_TIMEOUT: Duration = Duration::from_secs(600);

const BEGIN_MARKER: &str = "<LUIGI_BEGIN>";
/// Starts every interactive prompt: an OSC sequence, which the host side replaces with the elapsed time.
const PROMPT_MARKER: &[u8] = b"\x1b]luigi\x07";
/// Busybox prompt escapes that print `PROMPT_MARKER`. Typing this does not echo the marker itself.
const SET_PROMPT: &str = r"PS1='\[\e]luigi\a\]\h:\w\$ '";

pub const USAGE: &str = "usage: cargo xtask alpine [--accel <luigi|tcg>] [--smp N] [--memory MIB] [-c COMMAND]...";

#[derive(Debug)]
pub struct Args {
    accel: String,
    smp: u32,
    memory_mib: u64,
    /// Commands to time; empty means an interactive shell.
    commands: Vec<String>,
}

pub fn parse(args: &[String]) -> Result<Args> {
    let mut out = Args {
        accel: "luigi".into(),
        smp: 1,
        memory_mib: 512,
        commands: Vec::new(),
    };
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match (arg.as_str(), it.next()) {
            ("--accel", Some(accel)) if matches!(accel.as_str(), "luigi" | "tcg") => out.accel.clone_from(accel),
            ("--smp", Some(n)) => out.smp = crate::parse_smp(n)?,
            ("--memory", Some(m)) => out.memory_mib = crate::parse_memory_mib(m)?,
            // The command is typed into the guest's line editor, where Tab, Escape or a newline would act as keys.
            ("-c", Some(cmd)) if cmd.chars().any(char::is_control) => {
                return Err(format!(
                    "control characters are not supported in `-c` commands: {cmd:?}"
                ));
            }
            ("-c", Some(cmd)) => out.commands.push(cmd.clone()),
            _ => return Err(USAGE.into()),
        }
    }
    Ok(out)
}

fn verify_sha256(path: &Path, expected: &str) -> Result {
    let output = Command::new("sha256sum")
        .arg(path)
        .output()
        .map_err(|e| format!("cannot run sha256sum: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "sha256sum failed for {}: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let actual = stdout.split_whitespace().next().unwrap_or("");
    if actual != expected {
        return Err(format!(
            "{} has SHA-256 `{actual}`, expected {expected}",
            path.display()
        ));
    }
    Ok(())
}

/// Downloads the ISO if needed and returns the paths of the ISO, the kernel and the initramfs.
pub(crate) fn fetch(dir: &Path) -> Result<(PathBuf, PathBuf, PathBuf)> {
    let iso = dir.join(ISO);
    let files = ["boot/vmlinuz-virt", "boot/initramfs-virt"];
    if !iso.is_file() {
        crate::create_parent(&iso)?;
        let part = dir.join(format!("{ISO}.part"));
        run_tool(
            Command::new("curl")
                .args(["-fL", "--progress-bar", "-o"])
                .arg(&part)
                .arg(format!("{ISO_URL}/{ISO}")),
        )?;
        verify_sha256(&part, ISO_SHA256)?;
        run_tool(
            Command::new("bsdtar")
                .arg("-C")
                .arg(dir)
                .arg("-xf")
                .arg(&part)
                .args(files),
        )?;
        // Last, so that an ISO in place means that everything is.
        std::fs::rename(&part, &iso).map_err(|e| format!("cannot rename {}: {e}", part.display()))?;
    }
    // An ISO cached by an earlier run must still match the pinned hash.
    verify_sha256(&iso, ISO_SHA256)?;
    Ok((iso, dir.join(files[0]), dir.join(files[1])))
}

fn sh_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', r"'\''"))
}

pub(crate) struct Outcome {
    pub output: String,
    pub status: i32,
    pub elapsed: Duration,
}

impl Outcome {
    /// Fails with the output if the command did.
    pub(crate) fn check(&self) -> Result {
        if self.status == 0 {
            return Ok(());
        }
        let text = self.output.trim();
        let detail = if text.is_empty() { "(no output)" } else { text };
        Err(format!("exited {}: {detail}", self.status))
    }
}

/// Types `cmd` at the guest's shell prompt and measures, on the host clock, how long it runs.
fn run(console: &mut Console, cmd: &str, timeout: Duration, on_begin: impl FnOnce(Instant)) -> Result<Outcome> {
    let offset = console.transcript.len();
    console.send(&format!(
        "printf '<LUIGI_%s>\\n' BEGIN; {cmd}; printf '\\n<%s:%s>\\n' {END_TAG} $?"
    ))?;
    let begin = console.wait_for(offset, BEGIN_MARKER, SETUP_TIMEOUT)?;
    let start = Instant::now();
    on_begin(start);
    let (end, status) = console.wait_until(timeout, &format!("`{cmd}` to finish"), |t| {
        find_end_marker(&t[begin..]).map(|(end, status)| (begin + end, status))
    })?;
    Ok(Outcome {
        elapsed: start.elapsed(),
        output: console.transcript[begin..end].trim().to_owned(),
        status,
    })
}

/// Like `run`, but isolated from the login shell: a syntax error, `exit` or reading stdin cannot stall it.
pub(crate) fn run_isolated(console: &mut Console, cmd: &str, timeout: Duration) -> Result<Outcome> {
    run_isolated_with(console, cmd, timeout, |_| {})
}

/// Like `run_isolated`, and calls `on_begin` with the time at which the command started.
pub(crate) fn run_isolated_with(
    console: &mut Console,
    cmd: &str,
    timeout: Duration,
    on_begin: impl FnOnce(Instant),
) -> Result<Outcome> {
    let isolated = format!("(eval {}) </dev/null", sh_quote(cmd));
    run(console, &isolated, timeout, on_begin)
}

/// Waits for the login prompt and returns the console offset just past it.
pub(crate) fn wait_for_login(console: &mut Console) -> Result<usize> {
    console.wait_for(0, "localhost login:", BOOT_TIMEOUT)
}

/// Logs in at the prompt that ends at `login`, then brings up the network and the online package repositories, so
/// that `apk add` works. The outcome is that of the network setup.
pub(crate) fn open_shell(console: &mut Console, login: usize) -> Result<Outcome> {
    console.send("root")?;
    console.wait_for(login, "localhost:~#", SETUP_TIMEOUT)?;
    let setup = "ip link set eth0 up && udhcpc -i eth0 -n -q && \
                 for r in main community; do \
                 echo https://dl-cdn.alpinelinux.org/alpine/v3.21/$r >>/etc/apk/repositories; done";
    run_isolated(console, setup, SETUP_TIMEOUT)
}

/// `wait_for_login` and `open_shell`, reporting the times.
pub(crate) fn log_in(console: &mut Console) -> Result {
    let login = wait_for_login(console)?;
    println!("\n\nlogin prompt after {:.2?}", console.start.elapsed());
    console.echo = false;
    let net = open_shell(console, login)?;
    if net.status != 0 {
        eprintln!("warning: no network in the guest:\n{}", net.output);
    }
    println!("shell ready after {:.2?}\n", console.start.elapsed());
    Ok(())
}

fn run_commands(mut console: Console, commands: &[String]) -> Result {
    let mut summary = String::new();
    for cmd in commands {
        println!("$ {cmd}");
        let outcome = run_isolated(&mut console, cmd, COMMAND_TIMEOUT)?;
        if !outcome.output.is_empty() {
            println!("{}", outcome.output);
        }
        let elapsed = format!("{:.2?}", outcome.elapsed);
        println!("[{elapsed}, status {}]\n", outcome.status);
        summary += &format!("{elapsed:>10}  {:>6}  {cmd}\n", outcome.status);
    }
    console.power_off(Duration::from_secs(15))?;
    print!("{:>10}  {:>6}  command\n{summary}", "time", "status");
    Ok(())
}

/// Runs `stty` on the terminal xtask was started from.
fn stty(args: &[&str]) -> Result<String> {
    let output = Command::new("stty")
        .args(args)
        .stdin(Stdio::inherit())
        .output()
        .map_err(|e| format!("cannot run stty: {e}"))?;
    if !output.status.success() {
        return Err(format!("stty failed: {}", String::from_utf8_lossy(&output.stderr)));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

/// Puts the terminal in raw mode, so that keys such as Ctrl-C reach the guest, until dropped.
struct RawTerminal {
    saved: String,
}

impl RawTerminal {
    fn enter() -> Result<Self> {
        let saved = stty(&["-g"])?;
        stty(&["raw", "-echo"])?;
        Ok(Self { saved })
    }
}

impl Drop for RawTerminal {
    fn drop(&mut self) {
        let _ = stty(&[&self.saved]);
    }
}

/// Finds `PROMPT_MARKER` in a byte stream that arrives in arbitrary chunks.
#[derive(Default)]
struct PromptFilter {
    held: Vec<u8>,
}

impl PromptFilter {
    /// Returns the bytes to display, with each marker replaced by `at_prompt()`.
    fn feed(&mut self, chunk: &[u8], mut at_prompt: impl FnMut() -> String) -> Vec<u8> {
        let mut out = Vec::new();
        for &byte in chunk {
            if byte != PROMPT_MARKER[self.held.len()] {
                out.append(&mut self.held);
            }
            // The marker's first byte occurs only once in it, so a mismatch can only restart at that byte.
            if byte == PROMPT_MARKER[self.held.len()] {
                self.held.push(byte);
            } else {
                out.push(byte);
            }
            if self.held == PROMPT_MARKER {
                self.held.clear();
                out.extend(at_prompt().into_bytes());
            }
        }
        out
    }
}

/// Connects the terminal to the guest until QEMU exits, printing how long each command took.
fn interact(mut console: Console) -> Result {
    println!("Each command's time is printed after it. `poweroff` ends the session; Ctrl-A x kills the VM.\n");
    let size = stty(&["size"])?;
    if let Some((rows, cols)) = size.split_once(' ').filter(|&(rows, _)| rows != "0") {
        run(
            &mut console,
            &format!("stty rows {rows} cols {cols}"),
            SETUP_TIMEOUT,
            |_| {},
        )?;
    }
    let offset = console.transcript.len();
    console.send(SET_PROMPT)?;

    let _raw = RawTerminal::enter()?;
    let marker = std::str::from_utf8(PROMPT_MARKER).expect("the marker is ASCII");
    let prompt = console.wait_for(offset, marker, SETUP_TIMEOUT)?;

    // When the first Enter since the last prompt was sent, i.e. when the running command started.
    let started: Arc<Mutex<Option<Instant>>> = Arc::default();
    let mut guest = console
        .stdin
        .as_fd()
        .try_clone_to_owned()
        .map(std::fs::File::from)
        .map_err(|e| format!("cannot duplicate QEMU's stdin: {e}"))?;
    let keys_started = Arc::clone(&started);
    // Never joined: it blocks reading the terminal until xtask exits.
    thread::spawn(move || {
        let mut buf = [0u8; 1024];
        while let Ok(n @ 1..) = io::stdin().read(&mut buf) {
            if buf[..n].contains(&b'\r') {
                keys_started.lock().unwrap().get_or_insert_with(Instant::now);
            }
            if guest.write_all(&buf[..n]).is_err() {
                break;
            }
        }
    });

    let mut filter = PromptFilter::default();
    let mut show = |bytes: &[u8]| {
        let bytes = filter.feed(bytes, || match started.lock().unwrap().take() {
            Some(start) => format!("\x1b[2m[{:.2?}]\x1b[0m\r\n", start.elapsed()),
            None => String::new(),
        });
        let mut stdout = io::stdout().lock();
        stdout
            .write_all(&bytes)
            .and_then(|()| stdout.flush())
            .map_err(|e| format!("cannot write to the terminal: {e}"))
    };
    show(&console.transcript.as_bytes()[prompt..])?;
    while let Ok(chunk) = console.rx.recv() {
        show(&chunk)?;
    }
    let status = console
        .child
        .wait()
        .map_err(|e| format!("waiting for QEMU failed: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("QEMU failed: {status}"))
    }
}

/// The QEMU command that boots the Alpine live system. Downloads the ISO if needed.
pub(crate) fn qemu_command(
    target_dir: &Path,
    accel: &str,
    smp: u32,
    memory_mib: u64,
    extra_disks: &[&Path],
) -> Result<Command> {
    let qemu = target_dir.join("qemu-build").join("qemu-system-aarch64");
    if !qemu.is_file() {
        return Err(format!(
            "{} not found; run `cargo xtask qemu --release`",
            qemu.display()
        ));
    }
    let (iso, kernel, initrd) = fetch(&target_dir.join("alpine"))?;

    let mut disks = Vec::with_capacity(1 + extra_disks.len());
    disks.push(Disk::ReadOnly(&iso));
    disks.extend(extra_disks.iter().copied().map(Disk::ReadOnly));
    Ok(Console::command(
        &qemu,
        SpawnOptions {
            kernel: Some(&kernel),
            initrd: Some(&initrd),
            firmware: None,
            accel,
            append: APPEND,
            smp,
            memory_mib,
            disks,
            rng: false,
        },
    ))
}

/// Boots the Alpine live system into a logged-in shell with network and repositories ready.
pub(crate) fn boot(
    target_dir: &Path,
    accel: &str,
    smp: u32,
    memory_mib: u64,
    extra_disks: &[&Path],
) -> Result<Console> {
    let command = qemu_command(target_dir, accel, smp, memory_mib, extra_disks)?;
    println!("booting Alpine with -accel {accel}, -smp {smp}, {memory_mib} MiB");
    let mut console = Console::start(command)?;
    log_in(&mut console)?;
    Ok(console)
}

pub fn alpine(target_dir: &Path, args: &Args) -> Result {
    if args.commands.is_empty() && !(io::stdin().is_terminal() && io::stdout().is_terminal()) {
        return Err(format!(
            "the interactive shell needs a terminal; use `-c COMMAND`\n{USAGE}"
        ));
    }
    let console = boot(target_dir, &args.accel, args.smp, args.memory_mib, &[])?;
    if args.commands.is_empty() {
        interact(console)
    } else {
        run_commands(console, &args.commands)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|&s| s.to_owned()).collect()
    }

    #[test]
    fn parses_accel_and_commands() {
        let parsed = parse(&args(&["-c", "uname -a", "--accel", "tcg", "-c", "ls"])).unwrap();
        assert_eq!(parsed.accel, "tcg");
        assert_eq!(parsed.commands, ["uname -a", "ls"]);
        assert_eq!(parse(&[]).unwrap().accel, "luigi");
    }

    #[test]
    fn parses_smp_and_memory() {
        let parsed = parse(&args(&["--smp", "4", "--memory", "4096"])).unwrap();
        assert_eq!(parsed.smp, 4);
        assert_eq!(parsed.memory_mib, 4096);
        let default = parse(&[]).unwrap();
        assert_eq!(default.smp, 1);
        assert_eq!(default.memory_mib, 512);
    }

    #[test]
    fn rejects_bad_arguments() {
        for bad in [
            &["-c"][..],
            &["--accel", "kvm"],
            &["ls"],
            &["-c", "a\nb"],
            &["--smp", "0"],
            &["--smp", "65"],
            &["--memory", "0"],
        ] {
            assert!(parse(&args(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn quotes_single_quotes() {
        assert_eq!(sh_quote("echo 'a b'"), r"'echo '\''a b'\'''");
    }

    #[test]
    fn prompt_marker_is_replaced_for_every_chunking() {
        let stream = b"out\x1b[1m\x1b\x1b]luigi\x07host# \x1b]other\x07";
        for size in 1..=stream.len() {
            let mut filter = PromptFilter::default();
            let mut out = Vec::new();
            for chunk in stream.chunks(size) {
                out.extend(filter.feed(chunk, || "[T]".into()));
            }
            assert_eq!(out, b"out\x1b[1m\x1b[T]host# \x1b]other\x07", "chunk size {size}");
        }
    }
}
