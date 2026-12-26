//! `cargo xtask snapshot-test`: check savevm/loadvm, live migration and the gdbstub with Alpine's initramfs.

use std::fs;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use crate::Result;
use crate::gdb::Gdb;
use crate::install::{create_qcow2, qemu_img};
use crate::linux::{Console, Disk, FIRST_APPEND, SpawnOptions, set_up_shell};
use crate::qmp::{Json, Qmp, quote};

pub const USAGE: &str = "usage: cargo xtask snapshot-test [--accel <luigi|tcg>] [--only <snapshot|migration|gdb>]";

const BOOT_TIMEOUT: Duration = Duration::from_secs(90);
const STEP_TIMEOUT: Duration = Duration::from_secs(30);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(20);
const MIGRATION_TIMEOUT: Duration = Duration::from_secs(60);
const LOADS: u32 = 3;
/// How long the guest runs on before each `loadvm`, so that an uptime that was not rewound shows.
const RUN_ON: Duration = Duration::from_secs(4);
/// Tolerated difference between host and guest time, in seconds. Less than `RUN_ON`.
const UPTIME_SLACK: f64 = 2.0;
/// One busy loop for each of the two vCPUs.
const BUSY_LOOPS: &str = "for i in 1 2; do (while :; do :; done) & done";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Check {
    Snapshot,
    Migration,
    Gdb,
}

impl Check {
    const ALL: [Check; 3] = [Check::Snapshot, Check::Migration, Check::Gdb];

    fn name(self) -> &'static str {
        match self {
            Check::Snapshot => "snapshot",
            Check::Migration => "migration",
            Check::Gdb => "gdb",
        }
    }
}

#[derive(Debug)]
pub struct Args {
    pub accel: String,
    pub only: Option<Check>,
}

pub fn parse(args: &[String]) -> Result<Args> {
    let mut out = Args {
        accel: "luigi".into(),
        only: None,
    };
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match (arg.as_str(), it.next()) {
            ("--accel", Some(accel)) if matches!(accel.as_str(), "luigi" | "tcg") => out.accel.clone_from(accel),
            ("--only", Some(name)) => {
                let check = Check::ALL.into_iter().find(|c| c.name() == name);
                out.only = Some(check.ok_or(USAGE)?);
            }
            _ => return Err(USAGE.into()),
        }
    }
    Ok(out)
}

struct Env {
    qemu: PathBuf,
    qemu_img: PathBuf,
    kernel: PathBuf,
    initrd: PathBuf,
    accel: String,
    /// Holds the disks and sockets of this run.
    dir: PathBuf,
}

impl Env {
    /// The path of a unix socket in the run directory.
    fn socket(&self, name: &str) -> Result<PathBuf> {
        let path = self.dir.join(name);
        // `sun_path` holds 108 bytes, including the terminating NUL.
        if path.as_os_str().len() >= 108 {
            return Err(format!(
                "{} is too long for a unix socket; set CARGO_TARGET_DIR to a shorter path",
                path.display()
            ));
        }
        Ok(path)
    }

    /// Starts QEMU with the initramfs shell as its init, plus `extra` options.
    fn spawn(&self, smp: u32, disks: Vec<Disk>, extra: &[String]) -> Result<Console> {
        let mut cmd = Console::command(
            &self.qemu,
            SpawnOptions {
                kernel: Some(&self.kernel),
                initrd: Some(&self.initrd),
                firmware: None,
                accel: &self.accel,
                append: FIRST_APPEND,
                smp,
                memory_mib: 512,
                disks,
                rng: false,
            },
        );
        cmd.args(extra);
        let mut console = Console::start(cmd)?;
        console.echo = false;
        Ok(console)
    }
}

fn qmp_option(socket: &Path) -> [String; 2] {
    ["-qmp".into(), format!("unix:{},server=on,wait=off", socket.display())]
}

/// Connects to a socket that QEMU creates while it starts.
fn connect(console: &mut Console, socket: &Path) -> Result<UnixStream> {
    let deadline = Instant::now() + CONNECT_TIMEOUT;
    loop {
        let error = match UnixStream::connect(socket) {
            Ok(stream) => return Ok(stream),
            Err(e) => e,
        };
        if let Ok(Some(status)) = console.child.try_wait() {
            return Err(format!(
                "QEMU exited with {status} before {} was ready",
                socket.display()
            ));
        }
        if Instant::now() >= deadline {
            return Err(format!("cannot connect to {}: {error}", socket.display()));
        }
        thread::sleep(Duration::from_millis(20));
    }
}

/// Adds the last console lines to an error that does not show console output already.
fn with_console(error: String, name: &str, console: &mut Console) -> String {
    if error.contains("--- console tail ---") || error.contains("--- step output ---") {
        error
    } else {
        format!("{error}\n--- {name}console tail ---\n{}", console.last_output())
    }
}

fn boot_shell(console: &mut Console) -> Result {
    console.wait_for(0, "~ #", BOOT_TIMEOUT)?;
    set_up_shell(console)?;
    // Kernel messages must not split the lines that are parsed below.
    console.run_step("quiet the kernel", "dmesg -n 1", STEP_TIMEOUT)?;
    Ok(())
}

/// The value of the output line `<key>_VAL:<value>`. The echoed command holds `<key>_%s` instead.
fn marked_value<'a>(output: &'a str, key: &str) -> Option<&'a str> {
    let marker = format!("{key}_VAL:");
    output.lines().find_map(|line| line.trim().strip_prefix(&marker))
}

/// Runs `substitution` in the guest and returns what it printed.
fn guest_value(console: &mut Console, key: &str, substitution: &str) -> Result<String> {
    let command = format!("printf '{key}_%s:%s\\n' VAL \"$({substitution})\"");
    let output = console.run_step(key, &command, STEP_TIMEOUT)?;
    marked_value(&output, key)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| format!("`{substitution}` printed nothing:\n{output}"))
}

fn checksum(console: &mut Console, path: &str) -> Result<String> {
    guest_value(console, "SUM", &format!("sha256sum {path} | cut -d' ' -f1"))
}

fn uptime(console: &mut Console) -> Result<f64> {
    let value = guest_value(console, "UP", "cut -d' ' -f1 /proc/uptime")?;
    value.parse().map_err(|_| format!("bad uptime `{value}`"))
}

/// Checks that guest time went on from `before` for no longer than the guest has run since, `ran`.
fn check_uptime(before: f64, now: f64, ran: Duration) -> Result {
    let latest = before + ran.as_secs_f64() + UPTIME_SLACK;
    if (before..=latest).contains(&now) {
        Ok(())
    } else {
        Err(format!(
            "guest uptime jumped: {now:.2} s, expected between {before:.2} and {latest:.2} s"
        ))
    }
}

fn snapshot(env: &Env) -> Result {
    let disk = env.dir.join("snapshot.qcow2");
    create_qcow2(&env.qemu_img, &disk, 1)?;
    let socket = env.socket("snapshot.qmp")?;
    let mut console = env.spawn(2, vec![Disk::ReadWriteQcow2(&disk)], &qmp_option(&socket))?;
    let result = run_snapshot(&mut console, &socket);
    result.map_err(|e| with_console(e, "", &mut console))
}

fn run_snapshot(console: &mut Console, socket: &Path) -> Result {
    let mut qmp = Qmp::new(connect(console, socket)?)?;
    boot_shell(console)?;
    console.run_step("start busy loops", BUSY_LOOPS, STEP_TIMEOUT)?;
    console.run_step("write /old", "dd if=/dev/urandom of=/old bs=1M count=4", STEP_TIMEOUT)?;
    let sum = checksum(console, "/old")?;

    let read_start = Instant::now();
    let before = uptime(console)?;
    // The guest is stopped during `savevm` and `loadvm`, so neither counts as time it ran.
    let ran_before_save = read_start.elapsed();
    qmp.quiet_hmp("savevm s1")?;

    for load in 1..=LOADS {
        let step = format!("change state before loadvm {load}");
        console.run_step(&step, "echo new >/new && rm /old && [ ! -e /old ]", STEP_TIMEOUT)?;
        thread::sleep(RUN_ON);
        qmp.quiet_hmp("loadvm s1")?;
        let loaded = Instant::now();
        let now = uptime(console).map_err(|e| format!("after loadvm {load}: {e}"))?;
        check_uptime(before, now, ran_before_save + loaded.elapsed()).map_err(|e| format!("loadvm {load}: {e}"))?;
        let step = format!("files after loadvm {load}");
        console.run_step(&step, "[ -e /old ] && [ ! -e /new ]", STEP_TIMEOUT)?;
        let restored = checksum(console, "/old")?;
        if restored != sum {
            return Err(format!("loadvm {load}: /old has checksum {restored}, expected {sum}"));
        }
    }
    Ok(())
}

fn migration(env: &Env) -> Result {
    let source_socket = env.socket("source.qmp")?;
    let destination_socket = env.socket("destination.qmp")?;
    let stream = env.socket("migration.sock")?;
    let mut source = env.spawn(2, Vec::new(), &qmp_option(&source_socket))?;
    let mut extra = qmp_option(&destination_socket).to_vec();
    extra.extend(["-incoming".into(), format!("unix:{}", stream.display())]);

    // The destination is started only when the source is ready, so that it does not sit idle.
    let mut destination = None;
    let result = run_migration(
        env,
        &mut source,
        &mut destination,
        &source_socket,
        &destination_socket,
        &stream,
        &extra,
    );
    result.map_err(|e| {
        let e = with_console(e, "source ", &mut source);
        match &mut destination {
            Some(console) => format!("{e}\n--- destination console tail ---\n{}", console.last_output()),
            None => e,
        }
    })
}

fn run_migration(
    env: &Env,
    source: &mut Console,
    destination: &mut Option<Console>,
    source_socket: &Path,
    destination_socket: &Path,
    stream: &Path,
    incoming: &[String],
) -> Result {
    let mut source_qmp = Qmp::new(connect(source, source_socket)?)?;
    boot_shell(source)?;
    source.run_step("start busy loops", BUSY_LOOPS, STEP_TIMEOUT)?;
    source.run_step("write /big", "dd if=/dev/urandom of=/big bs=1M count=40", STEP_TIMEOUT)?;
    let sum = checksum(source, "/big")?;

    let destination = destination.insert(env.spawn(2, Vec::new(), incoming)?);
    let mut destination_qmp = Qmp::new(connect(destination, destination_socket)?)?;
    let deadline = Instant::now() + CONNECT_TIMEOUT;
    while !stream.exists() {
        if Instant::now() >= deadline {
            return Err(format!("the destination did not listen on {}", stream.display()));
        }
        thread::sleep(Duration::from_millis(20));
    }

    let read_start = Instant::now();
    let before = uptime(source)?;
    let uri = quote(&format!("unix:{}", stream.display()));
    source_qmp.execute("migrate", &format!("{{\"uri\":{uri}}}"))?;
    let deadline = Instant::now() + MIGRATION_TIMEOUT;
    loop {
        let (status, reply) = source_qmp.status("query-migrate")?;
        match status.as_str() {
            "completed" => break,
            "failed" | "cancelled" => {
                let cause = reply
                    .get("error-desc")
                    .and_then(Json::as_str)
                    .unwrap_or("no description");
                return Err(format!("migration {status}: {cause}"));
            }
            _ if Instant::now() >= deadline => {
                return Err(format!("migration still `{status}` after {MIGRATION_TIMEOUT:?}"));
            }
            _ => thread::sleep(Duration::from_millis(50)),
        }
    }
    let (status, _) = source_qmp.status("query-status")?;
    if status != "postmigrate" {
        return Err(format!("the source is `{status}`, expected `postmigrate`"));
    }
    let deadline = Instant::now() + STEP_TIMEOUT;
    loop {
        let (status, _) = destination_qmp.status("query-status")?;
        if status == "running" {
            break;
        }
        if Instant::now() >= deadline {
            return Err(format!("the destination is still `{status}` after {STEP_TIMEOUT:?}"));
        }
        thread::sleep(Duration::from_millis(50));
    }

    let now = uptime(destination)?;
    check_uptime(before, now, read_start.elapsed())?;
    let received = checksum(destination, "/big")?;
    if received != sum {
        return Err(format!(
            "/big has checksum {received} on the destination, expected {sum}"
        ));
    }
    Ok(())
}

/// Whether an A64 instruction may continue somewhere else than at the next one.
fn is_branch(insn: u32) -> bool {
    insn & 0x7c00_0000 == 0x1400_0000 // B, BL
        || insn & 0xff00_0000 == 0x5400_0000 // B.cond
        || insn & 0x7c00_0000 == 0x3400_0000 // CBZ, CBNZ, TBZ, TBNZ
        || insn & 0xfe00_0000 == 0xd600_0000 // BR, BLR, RET
}

fn gdb(env: &Env) -> Result {
    let socket = env.socket("gdb.sock")?;
    let extra = [
        "-S".into(),
        "-gdb".into(),
        format!("unix:{},server=on,wait=off", socket.display()),
    ];
    let mut console = env.spawn(1, Vec::new(), &extra)?;
    let result = run_gdb(&mut console, &socket);
    result.map_err(|e| with_console(e, "", &mut console))
}

fn run_gdb(console: &mut Console, socket: &Path) -> Result {
    let mut gdb = Gdb::new(connect(console, socket)?)?;
    gdb.halt_reason()?;
    let reset = gdb.pc()?;

    // QEMU's boot code at the reset address only loads registers before it branches to the kernel, so it can
    // be run again: the fourth instruction is reached twice by moving the PC back.
    let breakpoint = reset + 12;
    gdb.insert_breakpoint(breakpoint)?;
    for hit in 1..=2 {
        gdb.resume()?;
        let pc = gdb.pc()?;
        if pc != breakpoint {
            return Err(format!(
                "breakpoint hit {hit}: stopped at {pc:#x}, expected {breakpoint:#x}"
            ));
        }
        gdb.set_pc(reset)?;
    }
    gdb.remove_breakpoint(breakpoint)?;

    let breakpoint = reset + 8;
    gdb.insert_hw_breakpoint(breakpoint)?;
    gdb.resume()?;
    let pc = gdb.pc()?;
    if pc != breakpoint {
        return Err(format!(
            "hardware breakpoint: stopped at {pc:#x}, expected {breakpoint:#x}"
        ));
    }
    gdb.remove_hw_breakpoint(breakpoint)?;

    // The fifth instruction loads the kernel's address from the literal at offset 32. Arm stops before the access.
    let (load, literal) = (reset + 16, reset + 32);
    gdb.insert_read_watchpoint(literal, 8)?;
    gdb.resume_to_read_of(literal)?;
    let pc = gdb.pc()?;
    if pc != load {
        return Err(format!("watchpoint: stopped at {pc:#x}, expected {load:#x}"));
    }
    gdb.remove_read_watchpoint(literal, 8)?;
    gdb.set_pc(reset)?;

    // These also run the instruction that the software breakpoint replaced.
    let mut pc = reset;
    for step in 1..=8 {
        let insn = gdb.read_u32(pc)?;
        gdb.step()?;
        let next = gdb.pc()?;
        if next == pc || (!is_branch(insn) && next != pc + 4) {
            return Err(format!(
                "single step {step}: {insn:#010x} at {pc:#x} continued at {next:#x}"
            ));
        }
        pc = next;
    }
    gdb.detach()?;

    boot_shell(console)
}

pub fn snapshot_test(target_dir: &Path, args: &Args) -> Result {
    let checks: Vec<Check> = match args.only {
        Some(check) => vec![check],
        None => Check::ALL.to_vec(),
    };
    let env = Env {
        qemu: target_dir.join("qemu-build/qemu-system-aarch64"),
        qemu_img: qemu_img(target_dir),
        kernel: target_dir.join("linux/vmlinuz-virt"),
        initrd: target_dir.join("linux/initramfs-virt"),
        accel: args.accel.clone(),
        dir: target_dir.join("snapshot-test").join(std::process::id().to_string()),
    };
    for path in [&env.qemu, &env.kernel, &env.initrd] {
        if !path.is_file() {
            return Err(format!("missing required artifact: {}", path.display()));
        }
    }
    if env.dir.exists() {
        fs::remove_dir_all(&env.dir).map_err(|e| format!("cannot remove {}: {e}", env.dir.display()))?;
    }
    fs::create_dir_all(&env.dir).map_err(|e| format!("cannot create {}: {e}", env.dir.display()))?;

    for check in checks {
        let start = Instant::now();
        let run = match check {
            Check::Snapshot => snapshot,
            Check::Migration => migration,
            Check::Gdb => gdb,
        };
        run(&env).map_err(|e| {
            format!(
                "snapshot-test {} on -accel {} failed (files in {}): {e}",
                check.name(),
                env.accel,
                env.dir.display()
            )
        })?;
        println!("PASS {} (-accel {}, {:.1?})", check.name(), env.accel, start.elapsed());
    }
    fs::remove_dir_all(&env.dir).map_err(|e| format!("cannot remove {}: {e}", env.dir.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|&s| s.to_owned()).collect()
    }

    #[test]
    fn parses_options() {
        let parsed = parse(&[]).unwrap();
        assert_eq!((parsed.accel.as_str(), parsed.only), ("luigi", None));
        let parsed = parse(&args(&["--only", "migration", "--accel", "tcg"])).unwrap();
        assert_eq!((parsed.accel.as_str(), parsed.only), ("tcg", Some(Check::Migration)));
        for bad in [&["--only"][..], &["--only", "all"], &["--accel", "kvm"], &["gdb"]] {
            assert!(parse(&args(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn reads_marked_values_and_not_the_echo() {
        let output = "printf 'UP_%s:%s\\n' VAL \"$(cut)\"; printf x\r\nUP_VAL:12.34\r\n";
        assert_eq!(marked_value(output, "UP"), Some("12.34"));
        assert_eq!(marked_value(output, "SUM"), None);
    }

    #[test]
    fn detects_uptime_jumps() {
        let ran = Duration::from_secs(1);
        assert!(check_uptime(10.0, 10.0, ran).is_ok());
        assert!(check_uptime(10.0, 12.9, ran).is_ok());
        assert!(check_uptime(10.0, 9.9, ran).is_err());
        assert!(check_uptime(10.0, 10.0 + 1.0 + RUN_ON.as_secs_f64(), ran).is_err());
    }

    #[test]
    fn recognizes_branches() {
        // b, bl, b.eq, cbz, cbnz, tbz, br, blr, ret
        for insn in [
            0x1400_0000,
            0x9400_0001,
            0x5400_0040,
            0xb400_0040,
            0x3500_0040,
            0x3600_0040,
            0xd61f_0080,
            0xd63f_0080,
            0xd65f_03c0,
        ] {
            assert!(is_branch(insn), "{insn:#010x}");
        }
        // ldr (literal), mov, nop, ccmp, add, msr
        for insn in [
            0x5800_00c0,
            0xaa1f_03e1,
            0xd503_201f,
            0xfa40_5a4d,
            0x9100_0400,
            0xd518_1000,
        ] {
            assert!(!is_branch(insn), "{insn:#010x}");
        }
    }
}
