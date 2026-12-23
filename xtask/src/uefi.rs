//! `cargo xtask uefi-boot`: boot the Alpine ISO through EDK2 UEFI and verify the guest sees EFI firmware.

use std::path::Path;
use std::time::Duration;

use crate::Result;
use crate::alpine;
use crate::firmware;
use crate::linux::{Args, Console, Disk, SpawnOptions};

const BOOT_TIMEOUT: Duration = Duration::from_secs(300);
const SETUP_TIMEOUT: Duration = Duration::from_secs(60);
const COMMAND_TIMEOUT: Duration = Duration::from_secs(60);
const POWEROFF_TIMEOUT: Duration = Duration::from_secs(15);

/// Boots the Alpine ISO via pflash EDK2 firmware, logs in and checks `/sys/firmware/efi` and `dmesg`.
pub(crate) fn uefi_boot(target_dir: &Path, args: &Args) -> Result {
    let qemu = target_dir.join("qemu-build").join("qemu-system-aarch64");
    if !qemu.is_file() {
        return Err(format!(
            "{} not found; run `cargo xtask qemu --release`",
            qemu.display()
        ));
    }
    let (iso, _, _) = alpine::fetch(&target_dir.join("alpine"))?;
    let vars = target_dir.join("firmware").join("uefi-vars.fd");
    let fw = firmware::prepare(target_dir, &vars)?;

    println!(
        "booting Alpine through UEFI with -accel {}, -smp {}, {} MiB",
        args.accel, args.smp, args.memory_mib
    );
    let mut console = Console::spawn(
        &qemu,
        SpawnOptions {
            kernel: None,
            initrd: None,
            firmware: Some(&fw),
            accel: &args.accel,
            append: "",
            smp: args.smp,
            memory_mib: args.memory_mib,
            disks: vec![Disk::ReadOnly(&iso)],
            rng: false,
        },
    )?;
    let login = console.wait_for(0, "login:", BOOT_TIMEOUT)?;
    println!("\nlogin prompt after {:.2?}", console.start.elapsed());
    console.echo = false;
    console.send("root")?;
    console.wait_for(login, "localhost:~#", SETUP_TIMEOUT)?;

    let efi = alpine::run_isolated(&mut console, "test -e /sys/firmware/efi", COMMAND_TIMEOUT)?;
    if efi.status != 0 {
        return Err(format!(
            "/sys/firmware/efi is missing (status {})\n{}",
            efi.status, efi.output
        ));
    }
    let dmesg = alpine::run_isolated(&mut console, "dmesg", COMMAND_TIMEOUT)?;
    if dmesg.status != 0 {
        return Err(format!("dmesg failed with status {}\n{}", dmesg.status, dmesg.output));
    }
    let bad: Vec<&str> = dmesg
        .output
        .lines()
        .filter(|line| line.contains("BUG:") || line.contains("Oops") || line.contains("panic"))
        .collect();
    if !bad.is_empty() {
        return Err(format!("dmesg contains errors:\n{}", bad.join("\n")));
    }

    let elapsed = console.start.elapsed();
    console.power_off(POWEROFF_TIMEOUT)?;
    println!("\nuefi-boot: PASS in {:.2?}", elapsed);
    Ok(())
}
