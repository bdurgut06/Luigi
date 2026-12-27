//! `cargo xtask acs`: run Arm's compliance suite for virtual machines, the VBSA ACS, on QEMU.
//!
//! The suite is a UEFI program from <https://github.com/ARM-software/sysarch-acs> (Apache-2.0). It checks the CPU, the
//! GIC, the timers and the devices of a VM against the Virtual Base System Architecture. We know of no
//! public suite for the instruction set and the exception model; `arch_kvm` and the vectors in `tests/a64` stand in for it.

use std::fs::{self, File};
use std::path::Path;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use crate::{Result, firmware, install};

/// Release v26.03_VBSA_1.0.0, as in this commit.
const BASE_URL: &str = "https://raw.githubusercontent.com/ARM-software/sysarch-acs/\
                        c41d51a3b19f7217ab1d65286cd568fe7c700f13/prebuilt_images/VBSA/v26.03_VBSA_1.0.0";
/// Name, path on the boot disk and SHA-256.
const FILES: &[(&str, &str, &str)] = &[
    (
        "Shell.efi",
        "EFI/BOOT/BOOTAA64.EFI",
        "e526604f0d329b481c6a1f62f7a0db8ea24ce8178b2c6abda8e247425f38775c",
    ),
    (
        "Vbsa.efi",
        "Vbsa.efi",
        "0232d3625e03d00514205408a1058e6a9a85e883eea82e9c97cd2589c22a0c60",
    ),
];

/// Rules that need a PMU, which Luigi does not have: it is optional in ARMv8.0-A, but VBSA asks for one. They cannot run
/// and fail, because without a PMU they break the suite itself: `B_PE_10` reads `PMCR_EL0` before it checks the ID
/// register, and `V_L1PE_02` leaves the secondary CPUs in an exception loop. The second happens on TCG too.
const NO_PMU: &[&str] = &["B_PE_10", "V_L1PE_02", "V_L2PE_01", "V_L2PE_02"];

/// Rules that must pass. Others are not implemented in the suite, or skipped because the VM has no such device; a rule
/// that fails is always an error.
const MUST_PASS: &[&str] = &[
    "B_PE_01",
    "B_PE_02",
    "B_PE_03",
    "B_PE_04",
    "B_PE_06",
    "B_PE_07",
    "B_PE_08",
    "B_PE_13",
    "B_MEM_01",
    "B_MEM_05",
    "B_GIC_01",
    "B_GIC_03",
    "B_GIC_05",
    "V_L1PP_00",
    "V_L1TM_01",
    "V_L1TM_02",
    "V_L1TM_04",
    "V_L1WK_02",
    "V_L1WK_05",
    "B_PER_05",
    "B_PER_06",
    "PCI_IN_01",
    "PCI_IN_02",
    "PCI_IN_16",
    "PCI_IN_18",
];

const TIME_LIMIT: Duration = Duration::from_secs(100);

pub fn parse(args: &[String]) -> Result<String> {
    match args {
        [] => Ok("luigi".into()),
        [flag, accel] if flag == "--accel" && matches!(accel.as_str(), "luigi" | "tcg") => Ok(accel.clone()),
        _ => Err("usage: cargo xtask acs [--accel <luigi|tcg>]".into()),
    }
}

/// The rule that a line like `B_PE_01 : 1 : Check ...` announces.
fn announced_rule(line: &str) -> Option<&str> {
    let mut fields = line.split(':');
    let (rule, number) = (fields.next()?.trim(), fields.next()?.trim());
    let is_rule = rule.contains('_') && rule.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    (is_rule && (number == "-" || number.parse::<u32>().is_ok())).then_some(rule)
}

/// Rules and their results, in the order of the log.
fn results(log: &str) -> Vec<(&str, &str)> {
    let mut out = Vec::new();
    let mut rule = "";
    for line in log.lines().map(str::trim) {
        if let Some(name) = announced_rule(line) {
            rule = name;
        } else if let Some(end) = line.strip_prefix("=== End tests for rules referenced by ") {
            // The result of the rule that groups the ones before follows.
            rule = end.trim_end_matches(['=', ' ']);
        } else if let Some(result) = line.strip_prefix("Result:") {
            out.push((rule, result.trim()));
        }
    }
    out
}

/// What is wrong with a run, given its results and whether the suite printed its summary.
fn problems(results: &[(&str, &str)], finished: bool) -> Vec<String> {
    if !finished {
        let last = results.last().map_or("the first rule", |r| r.0);
        return vec![format!("the suite did not finish; the last result was that of {last}")];
    }
    let failed = results.iter().filter(|r| r.1.starts_with("FAILED"));
    let mut out: Vec<String> = failed.map(|(rule, result)| format!("{rule}: {result}")).collect();
    for rule in MUST_PASS {
        match results.iter().find(|r| r.0 == *rule) {
            Some((_, "PASSED")) => {}
            // Listed above.
            Some((_, result)) if result.starts_with("FAILED") => {}
            Some((_, result)) => out.push(format!("{rule}: {result}, but it must pass")),
            None => out.push(format!("{rule}: no result, but it must pass")),
        }
    }
    out
}

pub fn acs(target: &Path, accel: &str) -> Result {
    let qemu = target.join("qemu-build/qemu-system-aarch64");
    if !qemu.is_file() {
        return Err(format!(
            "{} not found; run `cargo xtask qemu --release`",
            qemu.display()
        ));
    }
    let dir = target.join("acs");
    let disk = dir.join(format!("disk-{accel}"));
    for (name, on_disk, sha256) in FILES {
        let file = dir.join(name);
        install::download_verified(&format!("{BASE_URL}/{name}"), &file, sha256)?;
        let dest = disk.join(on_disk);
        crate::create_parent(&dest)?;
        fs::copy(&file, &dest).map_err(|e| format!("cannot write {}: {e}", dest.display()))?;
    }
    let script = disk.join("startup.nsh");
    fs::write(
        &script,
        format!("fs0:\r\nVbsa.efi -v 1 -skip {}\r\nreset -s\r\n", NO_PMU.join(",")),
    )
    .map_err(|e| format!("cannot write {}: {e}", script.display()))?;

    // Each run starts with an empty variable store, so that nothing but the disk decides what boots.
    let vars = dir.join(format!("vars-{accel}.fd"));
    let _ = fs::remove_file(&vars);
    let firmware = firmware::prepare(target, &vars)?;
    let log = dir.join(format!("{accel}.log"));
    let io = |e: std::io::Error| format!("cannot write {}: {e}", log.display());
    let file = File::create(&log).map_err(io)?;

    let drive = |options: &str, path: &Path| format!("if={options},file={}", path.display());
    let mut cmd = Command::new(&qemu);
    cmd.args(["-nodefaults", "-M", "virt,gic-version=3,virtualization=off"])
        .args(["-accel", accel, "-cpu"])
        .arg(if accel == "tcg" { "max,pmu=off" } else { "max" })
        .args(["-smp", "4", "-m", "2048", "-display", "none", "-serial", "stdio"])
        .args(["-drive", &drive("pflash,format=raw,readonly=on", &firmware.code)])
        .args(["-drive", &drive("pflash,format=raw", &firmware.vars)])
        .arg("-drive")
        .arg(format!(
            "if=none,id=disk,format=raw,readonly=on,file=fat:{}",
            disk.display()
        ))
        .args(["-device", "virtio-blk-pci,drive=disk"])
        .args(["-netdev", "user,id=net", "-device", "virtio-net-pci,netdev=net"])
        .args(["-device", "virtio-rng-pci"])
        .stdin(Stdio::null())
        .stdout(file.try_clone().map_err(io)?)
        .stderr(file);
    println!("running Arm's VBSA compliance suite on -accel {accel} with 4 vCPUs");
    let start = Instant::now();
    let mut child = cmd.spawn().map_err(|e| format!("cannot run {}: {e}", qemu.display()))?;
    while child.try_wait().map_err(|e| e.to_string())?.is_none() {
        if start.elapsed() > TIME_LIMIT {
            child.kill().map_err(|e| e.to_string())?;
            child.wait().map_err(|e| e.to_string())?;
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }

    let text = String::from_utf8_lossy(&fs::read(&log).map_err(io)?).into_owned();
    let results = results(&text);
    let mut counts: Vec<(&str, usize)> = Vec::new();
    for (_, result) in &results {
        match counts.iter_mut().find(|c| c.0 == *result) {
            Some(count) => count.1 += 1,
            None => counts.push((result, 1)),
        }
    }
    for (result, count) in &counts {
        println!("{count:4} {result}");
    }
    println!("not run, as they need a PMU: {}", NO_PMU.join(", "));
    println!("{:.1} s, log: {}", start.elapsed().as_secs_f64(), log.display());
    let problems = problems(&results, text.contains("ACS Summary"));
    if problems.is_empty() {
        Ok(())
    } else {
        Err(format!("{} problems\n{}", problems.len(), problems.join("\n")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOG: &str = "\
\r
  === Start tests for rules referenced by V_L1PE_01 ===\r
    B_PE_01 : 1 : Check Arch symmetry across PE\r
    test_pool/pe/pe001.c:300 pe001_entry\r
       PSCI_CPU_ON: success\r
       Result:  PASSED\r
    B_PE_05 : - : \r
       Result:  NOT TESTED (TEST NOT IMPLEMENTED)\r
  === End tests for rules referenced by V_L1PE_01 ===\r
\r
   Result:  PASSED(*PARTIAL)\r
V_L1TM_01 : 401 : Check Virt and Phy counter presence\r
       Failed at checkpoint -  1\r
   Result:  FAILED\r
";

    #[test]
    fn reads_results_with_their_rules() {
        assert_eq!(
            results(LOG),
            [
                ("B_PE_01", "PASSED"),
                ("B_PE_05", "NOT TESTED (TEST NOT IMPLEMENTED)"),
                ("V_L1PE_01", "PASSED(*PARTIAL)"),
                ("V_L1TM_01", "FAILED"),
            ]
        );
    }

    #[test]
    fn a_run_must_finish_without_failures_and_pass_the_listed_rules() {
        let all: Vec<(&str, &str)> = MUST_PASS.iter().map(|&rule| (rule, "PASSED")).collect();
        assert!(problems(&all, true).is_empty());
        assert_eq!(problems(&all, false).len(), 1);
        assert_eq!(problems(&all[1..], true).len(), 1);
        for result in ["FAILED", "SKIPPED"] {
            let mut changed = all.clone();
            changed[3].1 = result;
            assert_eq!(problems(&changed, true).len(), 1, "{result}");
        }
        // Any other rule may be skipped, but not fail.
        let with = |result| [all.clone(), vec![("PCI_MSI_1", result)]].concat();
        assert!(problems(&with("SKIPPED"), true).is_empty());
        assert_eq!(problems(&with("FAILED"), true), ["PCI_MSI_1: FAILED"]);
    }

    #[test]
    fn parses_the_accelerator() {
        let args = |args: &[&str]| parse(&args.iter().map(|&a| a.to_owned()).collect::<Vec<_>>());
        assert_eq!(args(&[]).unwrap(), "luigi");
        assert_eq!(args(&["--accel", "tcg"]).unwrap(), "tcg");
        assert!(args(&["--accel", "kvm"]).is_err());
        assert!(args(&["--smp"]).is_err());
    }
}
