//! `cargo xtask arch-reference`: runs the bare-metal architecture suite on QEMU's own CPU models.
//!
//! This checks the tests, not Luigi: a test that fails here is wrong, or QEMU deviates from the architecture. The
//! three models cover ARMv8.0-A without later features, a complete ARMv8.2-A CPU, and everything QEMU knows, so both
//! halves of a feature test run (present and absent).

use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use luigi_testvec::arch_suite::{self, LIST_TESTS, Outcome, SELECT_PA, SuiteTest};

use crate::Result;

/// Where QEMU (11.2) deviates from the architecture on every model.
const QEMU_DEVIATIONS: &[(&str, &str)] = &[
    ("exc.sp_alignment_el1", "QEMU does not check the alignment of SP"),
    ("exc.sp_alignment_el0", "QEMU does not check the alignment of SP"),
    (
        "exc.el0_daifset_control",
        "QEMU swaps op1 and op2 in the syndrome of a trapped MSR DAIFSet",
    ),
    ("dbg.authentication_status", "QEMU has no DBGAUTHSTATUS_EL1"),
];

/// The models, with their own deviations.
const CPUS: &[(&str, &[(&str, &str)])] = &[
    (
        "cortex-a57",
        &[(
            "v81.hierarchical_permission_disable",
            "QEMU uses TCR_EL1.HPD0 on CPUs without FEAT_HPDS",
        )],
    ),
    ("cortex-a76", &[]),
    (
        "max",
        &[(
            "align.exclusive",
            "QEMU reports a misaligned load-exclusive as a write if there is FEAT_LSE2",
        )],
    ),
];

const TIME_LIMIT: Duration = Duration::from_secs(20);

fn run(cpu: &str, image: &Path, select: u32) -> Result<String> {
    let mut child = Command::new("qemu-system-aarch64")
        .args(["-M", "virt", "-cpu", cpu, "-m", "128", "-net", "none"])
        .args(["-display", "none", "-monitor", "none", "-serial", "stdio", "-kernel"])
        .arg(image)
        .arg("-device")
        .arg(format!("loader,addr={SELECT_PA:#x},data={select},data-len=4"))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot run qemu-system-aarch64: {e}"))?;
    let start = Instant::now();
    let mut note = String::new();
    while child.try_wait().map_err(|e| e.to_string())?.is_none() {
        if start.elapsed() > TIME_LIMIT {
            child.kill().map_err(|e| e.to_string())?;
            note = format!("  no end after {TIME_LIMIT:?}\n");
            break;
        }
        thread::sleep(Duration::from_millis(5));
    }
    let output = child.wait_with_output().map_err(|e| e.to_string())?;
    Ok(format!(
        "{}{}{note}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    ))
}

pub fn arch_reference(root: &Path, target: &Path) -> Result {
    let image = arch_suite::build(root, &target.join("luigi/arch-reference"))?;
    let tests = arch_suite::parse_list(&run(CPUS[0].0, &image, LIST_TESTS)?);
    if tests.is_empty() {
        return Err("the image printed no list of tests".into());
    }
    let next = AtomicUsize::new(0);
    let workers = thread::available_parallelism().map_or(1, |n| (n.get() / 2).max(1));
    let outputs: Vec<(usize, Result<String>)> = thread::scope(|s| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                s.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some((cpu, _)) = CPUS.get(i / tests.len()) else {
                            return done;
                        };
                        done.push((i, run(cpu, &image, (i % tests.len()) as u32)));
                    }
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().expect("worker")).collect()
    });

    let mut results: Vec<Vec<(SuiteTest, Outcome, String)>> = vec![Vec::new(); CPUS.len()];
    for (i, output) in outputs {
        let output = output?;
        let test = tests[i % tests.len()].clone();
        results[i / tests.len()].push((test, arch_suite::outcome(&output), output));
    }
    let mut problems = 0;
    for ((cpu, own), results) in CPUS.iter().zip(&results) {
        let expected = [QEMU_DEVIATIONS, own].concat();
        let count = |o| results.iter().filter(|r| r.1 == o).count();
        println!(
            "{cpu:12} {:3} pass, {:2} skipped, {} known deviations of QEMU",
            count(Outcome::Pass),
            count(Outcome::Skip),
            expected.len()
        );
        for message in arch_suite::compare(results, &expected) {
            println!("  {message}");
            problems += 1;
        }
    }
    if problems > 0 {
        return Err(format!("{problems} unexpected results"));
    }
    Ok(())
}
