//! `cargo xtask linux-boot`: boot unmodified Alpine arm64 Linux on QEMU `-accel luigi` and verify M6 exit criteria.

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use crate::Result;

fn wait_for(
    rx: &mpsc::Receiver<Vec<u8>>,
    transcript: &mut String,
    needle: &str,
    timeout: Duration,
) -> Result {
    let deadline = Instant::now() + timeout;
    while !transcript.contains(needle) {
        let now = Instant::now();
        if now >= deadline {
            return Err(format!(
                "timed out waiting for `{needle}` after {timeout:?}\n--- console tail ---\n{}",
                tail(transcript, 2000)
            ));
        }
        let rem = deadline - now;
        match rx.recv_timeout(rem.min(Duration::from_millis(500))) {
            Ok(chunk) => {
                let s = String::from_utf8_lossy(&chunk);
                print!("{s}");
                let _ = std::io::stdout().flush();
                transcript.push_str(&s);
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                if transcript.contains(needle) {
                    return Ok(());
                }
                return Err(format!(
                    "QEMU stdout closed before `{needle}` appeared\n--- console tail ---\n{}",
                    tail(transcript, 2000)
                ));
            }
        }
    }
    Ok(())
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

fn send_cmd(stdin: &mut impl Write, cmd: &str) -> Result {
    write!(stdin, "{cmd}\r")
        .and_then(|()| stdin.flush())
        .map_err(|e| format!("failed to write command `{cmd}` to QEMU stdin: {e}"))
}

fn ensure_disk(path: &Path, size_bytes: u64) -> Result {
    let f = File::create(path).map_err(|e| format!("cannot create {}: {e}", path.display()))?;
    f.set_len(size_bytes)
        .map_err(|e| format!("cannot size {}: {e}", path.display()))
}

pub fn linux_boot(target_dir: &Path) -> Result {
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

    let mut cmd = Command::new(&qemu);
    cmd.args([
        "-M",
        "virt,gic-version=3,virtualization=off,secure=off",
        "-accel",
        "luigi",
        "-cpu",
        "max",
        "-smp",
        "1",
        "-m",
        "512M",
        "-nographic",
        "-no-reboot",
        "-kernel",
    ])
    .arg(&kernel)
    .arg("-initrd")
    .arg(&initrd)
    .args([
        "-append",
        "console=ttyAMA0 rdinit=/bin/sh earlycon=pl011,0x09000000",
        "-drive",
        &format!("if=none,id=d0,format=raw,file={}", disk.display()),
        "-device",
        "virtio-blk-pci,drive=d0",
        "-netdev",
        "user,id=n0",
        "-device",
        "virtio-net-pci,netdev=n0",
    ])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::inherit());

    let mut child = cmd.spawn().map_err(|e| format!("failed to spawn QEMU: {e}"))?;
    let mut stdin = child.stdin.take().ok_or("missing QEMU stdin")?;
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

    let mut transcript = String::new();
    let res = (|| -> Result {
        // Wait for initial BusyBox prompt from rdinit=/bin/sh (`~ #`).
        wait_for(&rx, &mut transcript, "~ #", Duration::from_secs(90))?;

        // Install BusyBox applets inside Alpine's raw initramfs (since /init didn't run).
        send_cmd(
            &mut stdin,
            "mkdir -p /usr/bin /usr/sbin /sbin; /bin/busybox --install -s; printf 'BB_%s\\n' OK",
        )?;
        wait_for(&rx, &mut transcript, "BB_OK", Duration::from_secs(15))?;

        send_cmd(
            &mut stdin,
            "mount -t proc proc /proc; mount -t sysfs sys /sys; mount -t devtmpfs dev /dev; printf 'MNT_%s\\n' OK",
        )?;
        wait_for(&rx, &mut transcript, "MNT_OK", Duration::from_secs(20))?;

        send_cmd(&mut stdin, "uname -a; printf 'UN_%s\\n' OK")?;
        wait_for(&rx, &mut transcript, "UN_OK", Duration::from_secs(15))?;
        if !transcript.contains("aarch64") {
            return Err("uname -a did not report aarch64".into());
        }

        // Load virtio drivers present in initramfs-virt.
        send_cmd(
            &mut stdin,
            "modprobe virtio_pci 2>/dev/null || true; modprobe virtio_blk 2>/dev/null || true; modprobe virtio_net 2>/dev/null || true; sleep 1; printf 'MOD_%s\\n' OK",
        )?;
        wait_for(&rx, &mut transcript, "MOD_OK", Duration::from_secs(30))?;

        // Check /proc/cpuinfo features.
        send_cmd(&mut stdin, "grep -i Features /proc/cpuinfo; printf 'CPU_%s\\n' OK")?;
        wait_for(&rx, &mut transcript, "CPU_OK", Duration::from_secs(15))?;

        // virtio-blk-pci write/sync/readback check.
        send_cmd(
            &mut stdin,
            "printf 'LUIGI_BLK_OK_1234567890' | dd of=/dev/vda bs=512 count=1 conv=sync 2>/dev/null; sync; printf 'BLK_%s:%s\\n' RD \"$(dd if=/dev/vda bs=23 count=1 2>/dev/null)\"",
        )?;
        wait_for(
            &rx,
            &mut transcript,
            "BLK_RD:LUIGI_BLK_OK_1234567890",
            Duration::from_secs(30),
        )?;

        // virtio-net-pci probe check.
        send_cmd(&mut stdin, "ls /sys/class/net; printf 'NET_%s\\n' OK")?;
        wait_for(&rx, &mut transcript, "NET_OK", Duration::from_secs(15))?;
        if !transcript.contains("eth0") {
            return Err("eth0 not found in /sys/class/net".into());
        }

        // Userspace FP + SHA256 check.
        send_cmd(
            &mut stdin,
            "printf 'FP_%s:%s\\n' RES \"$(awk 'BEGIN { printf \"%.6f\", sqrt(2.0)*3.14159265 }')\"",
        )?;
        wait_for(&rx, &mut transcript, "FP_RES:4.44288", Duration::from_secs(15))?;

        send_cmd(
            &mut stdin,
            "printf 'SHA_%s:%s\\n' RES \"$(printf 'luigi' | sha256sum | cut -d' ' -f1)\"",
        )?;
        wait_for(
            &rx,
            &mut transcript,
            "SHA_RES:5839ecdfd43bc7467f77cba4a40ea64c8ee5f986f61cf16a0e024ed2225891a4",
            Duration::from_secs(15),
        )?;

        // Clean PSCI poweroff.
        send_cmd(&mut stdin, "poweroff -f")?;
        Ok(())
    })();

    if res.is_err() {
        let _ = child.kill();
    }
    let status = child.wait().map_err(|e| format!("wait failed: {e}"))?;
    let _ = reader.join();
    res?;

    if !status.success() {
        return Err(format!("QEMU exited with non-zero status: {status}"));
    }
    println!("\nlinux-boot: PASS (shell, virtio-blk, virtio-net, FP/crypto, PSCI poweroff)");
    Ok(())
}
