//! `cargo xtask linux-boot`: boot unmodified Alpine arm64 Linux on QEMU `-accel luigi` and verify M6 exit criteria.

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use crate::Result;

pub const END_TAG: &str = "LUIGI_END";
pub(crate) const FIRST_APPEND: &str = "console=ttyAMA0 rdinit=/bin/sh earlycon=pl011,0x09000000";
const INIT_APPEND: &str = "console=ttyAMA0 earlycon=pl011,0x09000000";

/// Finds the first `<LUIGI_END:status>` marker in `text`, returning its start byte and status.
pub fn find_end_marker(text: &str) -> Option<(usize, i32)> {
    let needle = format!("<{END_TAG}:");
    let mut from = 0;
    while let Some(rel) = text[from..].find(&needle) {
        let start = from + rel;
        let digits_start = start + needle.len();
        let digits_len = text[digits_start..].bytes().take_while(|b| b.is_ascii_digit()).count();
        if digits_len > 0 {
            let digits_end = digits_start + digits_len;
            if text[digits_end..].starts_with('>')
                && let Ok(status) = text[digits_start..digits_end].parse()
            {
                return Some((start, status));
            }
        }
        from = digits_start;
    }
    None
}

fn has_line(output: &str, expected: &str) -> bool {
    output.lines().any(|line| line.trim() == expected)
}

fn tail(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut start = s.len() - max_bytes;
    while !s.is_char_boundary(start) {
        start += 1;
    }
    &s[start..]
}

/// The image behind the guest's virtio-blk disk.
pub enum Disk<'a> {
    ReadWrite(&'a Path),
    ReadOnly(&'a Path),
    /// A qcow2 overlay, attached read-write.
    ReadWriteQcow2(&'a Path),
}

pub const USAGE: &str = "usage: cargo xtask linux-boot [--accel <luigi|tcg>] [--smp N] [--memory MIB]";

#[derive(Debug)]
pub struct Args {
    pub accel: String,
    pub smp: u32,
    pub memory_mib: u64,
}

pub fn parse(args: &[String]) -> Result<Args> {
    let mut out = Args {
        accel: "luigi".into(),
        smp: 1,
        memory_mib: 512,
    };
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match (arg.as_str(), it.next()) {
            ("--accel", Some(accel)) if matches!(accel.as_str(), "luigi" | "tcg") => out.accel.clone_from(accel),
            ("--smp", Some(n)) => out.smp = crate::parse_smp(n)?,
            ("--memory", Some(m)) => out.memory_mib = crate::parse_memory_mib(m)?,
            _ => return Err(USAGE.into()),
        }
    }
    Ok(out)
}

pub struct SpawnOptions<'a> {
    pub kernel: Option<&'a Path>,
    pub initrd: Option<&'a Path>,
    /// UEFI firmware; when set, QEMU exposes any `-kernel` through fw_cfg and boots firmware.
    pub firmware: Option<&'a crate::firmware::Firmware>,
    pub accel: &'a str,
    pub append: &'a str,
    pub smp: u32,
    pub memory_mib: u64,
    /// Attached in order: the first is /dev/vda, the second /dev/vdb, and so on.
    pub disks: Vec<Disk<'a>>,
    /// Attach a virtio-rng-pci device.
    pub rng: bool,
}

type Tap = Box<dyn FnMut(&str) + Send>;

pub struct Console {
    pub child: Child,
    pub stdin: ChildStdin,
    pub rx: mpsc::Receiver<Vec<u8>>,
    reader: Option<thread::JoinHandle<()>>,
    pub transcript: String,
    /// Whether console output is also printed as it arrives.
    pub echo: bool,
    /// Called with console output as it arrives.
    pub tap: Option<Tap>,
    /// When it becomes true, `wait_until` gives up.
    pub cancel: Option<Arc<AtomicBool>>,
    /// When set, `wait_until` and `wait_exit` print an elapsed-time line this often.
    pub progress_interval: Option<Duration>,
    log: Option<File>,
    pub start: Instant,
}

/// Console output after which an unattended installer waits forever.
const FATAL_MARKERS: [&str; 5] = [
    "Kernel panic - not syncing",
    "ERROR!!!",                               // debian-installer dialog
    "Installation step failed",               // debian-installer dialog
    "The installation was stopped",           // Anaconda
    "Please make a selection from the above", // Anaconda menu: the kickstart is incomplete
];

impl Console {
    pub fn spawn(qemu: &Path, opts: SpawnOptions) -> Result<Self> {
        Self::start(Self::command(qemu, opts))
    }

    /// The QEMU command line for `opts`, for callers that add options before `start`.
    pub fn command(qemu: &Path, opts: SpawnOptions) -> Command {
        let mut cmd = Command::new(qemu);
        let smp = opts.smp.to_string();
        let memory = format!("{}M", opts.memory_mib);
        cmd.args([
            "-M",
            "virt,gic-version=3,virtualization=off",
            "-accel",
            opts.accel,
            "-cpu",
            "max",
            "-smp",
            &smp,
            "-m",
            &memory,
            "-nographic",
            "-no-reboot",
        ]);
        if let Some(firmware) = opts.firmware {
            cmd.arg("-drive")
                .arg(format!(
                    "if=pflash,format=raw,readonly=on,unit=0,file={}",
                    firmware.code.display()
                ))
                .arg("-drive")
                .arg(format!("if=pflash,format=raw,unit=1,file={}", firmware.vars.display()));
        }
        if let Some(kernel) = opts.kernel {
            cmd.arg("-kernel").arg(kernel);
            if let Some(initrd) = opts.initrd {
                cmd.arg("-initrd").arg(initrd);
            }
            if !opts.append.is_empty() {
                cmd.arg("-append").arg(opts.append);
            }
        }
        let has_disks = !opts.disks.is_empty();
        for (i, disk) in opts.disks.into_iter().enumerate() {
            let (path, read_only, format) = match disk {
                Disk::ReadWrite(path) => (path, "off", "raw"),
                Disk::ReadOnly(path) => (path, "on", "raw"),
                Disk::ReadWriteQcow2(path) => (path, "off", "qcow2"),
            };
            let id = format!("d{i}");
            cmd.arg("-drive")
                .arg(format!(
                    "if=none,id={id},format={format},readonly={read_only},file={}",
                    path.display()
                ))
                .arg("-device")
                .arg(format!("virtio-blk-pci,drive={id}"));
        }
        if has_disks {
            cmd.args(["-netdev", "user,id=n0", "-device", "virtio-net-pci,netdev=n0"]);
        }
        if opts.rng {
            cmd.args(["-device", "virtio-rng-pci"]);
        }
        cmd
    }

    /// Runs a QEMU command from `command`, with its serial console on the child's stdin and stdout.
    pub fn start(cmd: Command) -> Result<Self> {
        Self::start_with_stderr(cmd, Stdio::inherit())
    }

    /// Like `start`, with QEMU's own messages going to `stderr`.
    pub fn start_with_stderr(mut cmd: Command, stderr: Stdio) -> Result<Self> {
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(stderr);

        let start = Instant::now();
        let mut child = cmd.spawn().map_err(|e| format!("failed to spawn QEMU: {e}"))?;
        let stdin = child.stdin.take().ok_or("missing QEMU stdin")?;
        let mut stdout = child.stdout.take().ok_or("missing QEMU stdout")?;
        let (tx, rx) = mpsc::channel::<Vec<u8>>();
        let reader = thread::spawn(move || {
            let mut buf = [0u8; 4096];
            loop {
                match stdout.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        if tx.send(buf[..n].to_vec()).is_err() {
                            break;
                        }
                    }
                }
            }
        });
        Ok(Self {
            child,
            stdin,
            rx,
            reader: Some(reader),
            transcript: String::new(),
            echo: true,
            tap: None,
            cancel: None,
            progress_interval: None,
            log: None,
            start,
        })
    }

    /// Writes every serial byte received from now on, and the transcript so far, to `path`.
    pub fn log_to(&mut self, path: &Path) -> Result {
        crate::create_parent(path)?;
        let mut file = File::create(path).map_err(|e| format!("cannot create {}: {e}", path.display()))?;
        file.write_all(self.transcript.as_bytes())
            .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        self.log = Some(file);
        Ok(())
    }

    fn join_reader(&mut self) {
        if let Some(handle) = self.reader.take() {
            let _ = handle.join();
        }
    }

    fn drain_serial(&mut self) {
        while let Ok(chunk) = self.rx.try_recv() {
            self.receive(&chunk);
        }
    }

    fn receive(&mut self, chunk: &[u8]) {
        let s = String::from_utf8_lossy(chunk);
        if let Some(log) = &mut self.log {
            let _ = log.write_all(chunk);
        }
        if self.echo {
            print!("{s}");
            let _ = std::io::stdout().flush();
        }
        if let Some(tap) = &mut self.tap {
            tap(&s);
        }
        self.transcript.push_str(&s);
    }

    pub fn send(&mut self, line: &str) -> Result {
        write!(self.stdin, "{line}\r")
            .and_then(|()| self.stdin.flush())
            .map_err(|e| format!("failed to write `{line}` to QEMU stdin: {e}"))
    }

    /// Reads console output until `check` returns `Some`, updating `transcript`.
    pub fn wait_until<T>(
        &mut self,
        timeout: Duration,
        what: &str,
        mut check: impl FnMut(&str) -> Option<T>,
    ) -> Result<T> {
        let deadline = Instant::now() + timeout;
        let mut last_report = Instant::now();
        loop {
            if let Some(value) = check(&self.transcript) {
                return Ok(value);
            }
            if self.cancel.as_ref().is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(format!("cancelled while waiting for {what}"));
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(format!(
                    "timed out waiting for {what} after {timeout:?}\n--- console tail ---\n{}",
                    tail(&self.transcript, 2000)
                ));
            }
            match self.rx.recv_timeout((deadline - now).min(Duration::from_millis(500))) {
                Ok(chunk) => {
                    self.receive(&chunk);
                    if let Some(interval) = self.progress_interval
                        && last_report.elapsed() >= interval
                    {
                        eprintln!("  ... waiting for {what} ({:.1?} elapsed)", self.start.elapsed());
                        last_report = Instant::now();
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if let Some(interval) = self.progress_interval
                        && last_report.elapsed() >= interval
                    {
                        eprintln!("  ... waiting for {what} ({:.1?} elapsed)", self.start.elapsed());
                        last_report = Instant::now();
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    if let Some(value) = check(&self.transcript) {
                        return Ok(value);
                    }
                    return Err(format!(
                        "QEMU stdout closed before {what} appeared\n--- console tail ---\n{}",
                        tail(&self.transcript, 2000)
                    ));
                }
            }
        }
    }

    /// Waits for QEMU to exit on its own, as `-no-reboot` does after an installer reboots.
    pub fn wait_exit(&mut self, what: &str, timeout: Duration) -> Result {
        let deadline = Instant::now() + timeout;
        let mut last_report = Instant::now();
        loop {
            match self.child.try_wait() {
                Ok(Some(status)) => {
                    self.join_reader();
                    self.drain_serial();
                    if status.success() {
                        return Ok(());
                    }
                    return Err(format!(
                        "QEMU exited with status {status} while waiting for {what}\n--- console tail ---\n{}",
                        tail(&self.transcript, 2000)
                    ));
                }
                Ok(None) if Instant::now() >= deadline => {
                    self.drain_serial();
                    return Err(format!(
                        "timed out waiting for {what} after {timeout:?}\n--- console tail ---\n{}",
                        tail(&self.transcript, 2000)
                    ));
                }
                Ok(None) => {
                    if let Some(interval) = self.progress_interval
                        && last_report.elapsed() >= interval
                    {
                        eprintln!("  ... waiting for {what} ({:.1?} elapsed)", self.start.elapsed());
                        last_report = Instant::now();
                    }
                    // Drain serial output so the log and the failure tail stay current.
                    self.drain_serial();
                    if let Some(marker) = FATAL_MARKERS.iter().find(|m| self.transcript.contains(**m)) {
                        return Err(format!(
                            "the console shows `{marker}` while waiting for {what}\n--- console tail ---\n{}",
                            tail(&self.transcript, 2000)
                        ));
                    }
                    thread::sleep(Duration::from_millis(100));
                }
                Err(e) => {
                    return Err(format!(
                        "waiting for QEMU failed while waiting for {what}: {e}\n--- console tail ---\n{}",
                        tail(&self.transcript, 2000)
                    ));
                }
            }
        }
    }

    /// Waits for `needle` at or after `offset` and returns the offset just past it.
    pub fn wait_for(&mut self, offset: usize, needle: &str, timeout: Duration) -> Result<usize> {
        self.wait_until(timeout, &format!("`{needle}`"), |t| {
            t.get(offset..)
                .and_then(|s| s.find(needle))
                .map(|i| offset + i + needle.len())
        })
    }

    /// The last console output, including what has arrived since the last wait.
    pub(crate) fn last_output(&mut self) -> &str {
        self.drain_serial();
        tail(&self.transcript, 2000)
    }

    /// Runs a shell step, waits for its end marker and returns the step output.
    pub(crate) fn run_step(&mut self, step: &str, cmd: &str, timeout: Duration) -> Result<String> {
        let offset = self.transcript.len();
        let line = format!("{cmd}; printf '\\n<%s:%s>\\n' {END_TAG} $?");
        self.send(&line).map_err(|e| format!("step `{step}`: {e}"))?;
        let (start, status) = self.wait_until(timeout, &format!("end marker for step `{step}`"), |t| {
            let slice = t.get(offset..)?;
            find_end_marker(slice).map(|(start, status)| (offset + start, status))
        })?;
        let output = self.transcript[offset..start].to_owned();
        if output.contains("Segmentation fault") {
            return Err(format!(
                "step `{step}` reported Segmentation fault\n--- step output ---\n{}",
                output.trim_end()
            ));
        }
        if status != 0 {
            return Err(format!(
                "step `{step}` failed with status {status}\n--- step output ---\n{}",
                output.trim_end()
            ));
        }
        Ok(output)
    }

    pub fn power_off(mut self, timeout: Duration) -> Result {
        self.send("poweroff -f")?;
        let deadline = Instant::now() + timeout;
        loop {
            match self.child.try_wait() {
                Ok(Some(status)) => {
                    self.join_reader();
                    self.drain_serial();
                    if status.success() {
                        return Ok(());
                    }
                    return Err(format!("QEMU exited with non-zero status after poweroff: {status}"));
                }
                Ok(None) if Instant::now() >= deadline => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    self.join_reader();
                    return Err(format!("QEMU did not exit within {timeout:?} after poweroff -f"));
                }
                Ok(None) => thread::sleep(Duration::from_millis(25)),
                Err(e) => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    self.join_reader();
                    return Err(format!("waiting for QEMU failed: {e}"));
                }
            }
        }
    }
}

impl Drop for Console {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.join_reader();
    }
}

fn ensure_disk(path: &Path, size_bytes: u64) -> Result {
    let f = File::create(path).map_err(|e| format!("cannot create {}: {e}", path.display()))?;
    f.set_len(size_bytes)
        .map_err(|e| format!("cannot size {}: {e}", path.display()))
}

fn check_uname(console: &mut Console, step: &str) -> Result {
    let output = console.run_step(step, "uname -m", Duration::from_secs(15))?;
    if !has_line(&output, "aarch64") {
        return Err(format!("{step} did not print a line exactly `aarch64`:\n{output}"));
    }
    Ok(())
}

fn online_cpu_list(smp: u32) -> String {
    if smp <= 1 {
        "0".to_owned()
    } else {
        format!("0-{}", smp - 1)
    }
}

/// Makes the `rdinit=/bin/sh` shell usable, since Alpine's /init did not run.
pub(crate) fn set_up_shell(console: &mut Console) -> Result {
    // Install BusyBox applets inside Alpine's raw initramfs.
    console.run_step(
        "busybox --install",
        "/bin/busybox mkdir -p /usr/bin /usr/sbin /sbin && /bin/busybox --install -s",
        Duration::from_secs(15),
    )?;
    console.run_step(
        "mount pseudo-filesystems",
        "mount -t proc proc /proc && mount -t sysfs sys /sys && mount -t devtmpfs dev /dev",
        Duration::from_secs(20),
    )?;
    Ok(())
}

fn first_boot(mut console: Console, smp: u32) -> Result {
    // Wait for initial BusyBox prompt from rdinit=/bin/sh (`~ #`).
    console.wait_for(0, "~ #", Duration::from_secs(90))?;
    println!("first shell prompt after {:.2?}", console.start.elapsed());

    set_up_shell(&mut console)?;

    check_uname(&mut console, "uname -m")?;

    let expected = online_cpu_list(smp);
    let output = console.run_step(
        "cpu online",
        "cat /sys/devices/system/cpu/online",
        Duration::from_secs(15),
    )?;
    if !has_line(&output, &expected) {
        return Err(format!(
            "expected /sys/devices/system/cpu/online to be `{expected}`:\n{output}"
        ));
    }
    console.run_step("proc interrupts", "test -f /proc/interrupts", Duration::from_secs(15))?;

    // Load virtio drivers present in initramfs-virt, each in its own step.
    for module in ["virtio_pci", "virtio_blk", "virtio_net"] {
        let step = format!("modprobe {module}");
        console.run_step(&step, &step, Duration::from_secs(30))?;
    }

    // Require virtio devices to have probed.
    console.run_step(
        "virtio devices present",
        "i=0; while [ \"$i\" -lt 10 ]; do \
         [ -e /sys/block/vda ] && [ -e /sys/class/net/eth0 ] && break; \
         i=$((i+1)); sleep 1; done; \
         [ -e /sys/block/vda ] && [ -e /sys/class/net/eth0 ]",
        Duration::from_secs(30),
    )?;

    // Check /proc/cpuinfo features.
    console.run_step(
        "cpuinfo Features",
        "grep -i '^Features' /proc/cpuinfo",
        Duration::from_secs(15),
    )?;

    // virtio-blk-pci write/sync/readback check.
    let output = console.run_step(
        "virtio-blk readback",
        "printf 'LUIGI_BLK_OK_%s' 1234567890 | dd of=/dev/vda bs=512 count=1 conv=sync 2>/dev/null && \
         sync && printf 'BLK_%s:%s\\n' RD \"$(dd if=/dev/vda bs=23 count=1 2>/dev/null)\"",
        Duration::from_secs(30),
    )?;
    if !has_line(&output, "BLK_RD:LUIGI_BLK_OK_1234567890") {
        return Err(format!("virtio-blk readback mismatch:\n{output}"));
    }

    // Process fork/exec/copy-on-write stress.
    let output = console.run_step(
        "fork/exec stress",
        "fail=0; i=0; while [ \"$i\" -lt 100 ]; do \
         /bin/busybox true || fail=$((fail+1)); i=$((i+1)); done; \
         printf 'STRESS_FAIL:%s\\n' \"$fail\"",
        Duration::from_secs(60),
    )?;
    if !has_line(&output, "STRESS_FAIL:0") {
        return Err(format!("fork/exec stress reported failures:\n{output}"));
    }

    // Userspace FP + SHA256 check.
    let output = console.run_step(
        "awk sqrt",
        "printf 'FP_%s:%s\\n' RES \"$(awk 'BEGIN { printf \"%.6f\", sqrt(2.0)*3.14159265 }')\"",
        Duration::from_secs(15),
    )?;
    if !has_line(&output, "FP_RES:4.442883") {
        return Err(format!("awk sqrt mismatch:\n{output}"));
    }

    let output = console.run_step(
        "sha256sum",
        "printf 'SHA_%s:%s\\n' RES \"$(printf 'luigi' | sha256sum | cut -d' ' -f1)\"",
        Duration::from_secs(15),
    )?;
    if !has_line(
        &output,
        "SHA_RES:5839ecdfd43bc7467f77cba4a40ea64c8ee5f986f61cf16a0e024ed2225891a4",
    ) {
        return Err(format!("sha256sum mismatch:\n{output}"));
    }

    // Clean PSCI poweroff.
    console.power_off(Duration::from_secs(15))
}

fn second_boot(mut console: Console) -> Result {
    // Alpine's real /init with no boot media drops to an emergency recovery shell.
    let init_text = console.wait_for(0, "emergency recovery shell launched", Duration::from_secs(180))?;
    console.wait_for(init_text, "~ #", Duration::from_secs(15))?;
    check_uname(&mut console, "initramfs uname -m")?;
    console.power_off(Duration::from_secs(15))
}

pub fn linux_boot(target_dir: &Path, args: &Args) -> Result {
    let qemu = target_dir.join("qemu-build").join("qemu-system-aarch64");
    let kernel = target_dir.join("linux").join("vmlinuz-virt");
    let initrd = target_dir.join("linux").join("initramfs-virt");
    let disk = target_dir.join("linux").join("test-disk.img");

    for p in [&qemu, &kernel, &initrd] {
        if !p.is_file() {
            return Err(format!("missing required artifact: {}", p.display()));
        }
    }
    ensure_disk(&disk, 16 << 20)?;

    let console = Console::spawn(
        &qemu,
        SpawnOptions {
            kernel: Some(&kernel),
            initrd: Some(&initrd),
            firmware: None,
            accel: &args.accel,
            append: FIRST_APPEND,
            smp: args.smp,
            memory_mib: args.memory_mib,
            disks: vec![Disk::ReadWrite(&disk)],
            rng: false,
        },
    )?;
    first_boot(console, args.smp)?;

    let console = Console::spawn(
        &qemu,
        SpawnOptions {
            kernel: Some(&kernel),
            initrd: Some(&initrd),
            firmware: None,
            accel: &args.accel,
            append: INIT_APPEND,
            smp: args.smp,
            memory_mib: args.memory_mib,
            disks: Vec::new(),
            rng: false,
        },
    )?;
    second_boot(console)?;

    println!("\nlinux-boot: PASS (shell, virtio-blk, virtio-net, FP/crypto, stress, PSCI poweroff, /init)");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ECHOED: &str = "uname -m; printf '\\n<%s:%s>\\n' LUIGI_END $?\r\n";

    #[test]
    fn echoed_command_does_not_match_marker() {
        let text = format!("{ECHOED}aarch64\r\n");
        assert_eq!(find_end_marker(&text), None);
    }

    #[test]
    fn wrapped_echo_does_not_match_marker() {
        let wrapped = "printf '\\n<%s:%s>\\n'\r\nLUIGI_END $?\r\n";
        assert_eq!(find_end_marker(wrapped), None);
    }

    #[test]
    fn parses_non_zero_status() {
        let text = "something failed\r\n<LUIGI_END:7>\r\n";
        let (start, status) = find_end_marker(text).unwrap();
        assert_eq!(status, 7);
        assert_eq!(&text[..start], "something failed\r\n");
    }

    #[test]
    fn marker_split_across_chunks() {
        let mut transcript = String::from("out\r\n<LUIGI_E");
        assert_eq!(find_end_marker(&transcript), None);
        transcript.push_str("ND:0>\r\n");
        assert_eq!(find_end_marker(&transcript).map(|(_, status)| status), Some(0));
    }

    #[test]
    fn stale_marker_before_offset_is_ignored() {
        let transcript = "stale\r\n<LUIGI_END:0>\r\nnew\r\n<LUIGI_END:9>\r\n";
        let offset = "stale\r\n<LUIGI_END:0>\r\n".len();
        let (start, status) = find_end_marker(&transcript[offset..]).unwrap();
        assert_eq!(status, 9);
        assert_eq!(&transcript[offset..][..start], "new\r\n");
    }

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parses_boot_options() {
        let parsed = parse(&[]).unwrap();
        assert_eq!(parsed.accel, "luigi");
        assert_eq!(parsed.smp, 1);
        assert_eq!(parsed.memory_mib, 512);

        let parsed = parse(&args(&["--smp", "8", "--memory", "2048", "--accel", "tcg"])).unwrap();
        assert_eq!(parsed.accel, "tcg");
        assert_eq!(parsed.smp, 8);
        assert_eq!(parsed.memory_mib, 2048);
    }

    #[test]
    fn rejects_bad_boot_options() {
        for bad in [
            &["--smp", "0"][..],
            &["--smp", "65"],
            &["--smp"],
            &["--memory", "0"],
            &["--memory", "x"],
            &["--accel", "kvm"],
            &["extra"],
        ] {
            assert!(parse(&args(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn formats_online_cpu_list() {
        assert_eq!(online_cpu_list(1), "0");
        assert_eq!(online_cpu_list(2), "0-1");
        assert_eq!(online_cpu_list(8), "0-7");
    }
}
