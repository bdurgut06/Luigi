//! `cargo xtask kvm-unit-tests`: fetch kvm-unit-tests at a pinned commit, build it for arm64 with clang, and run the
//! tests that apply to Luigi's machine on QEMU.
//!
//! kvm-unit-tests is GPL-2.0 and is not vendored: it is fetched into the target directory. Its `run_tests.sh` is not
//! used; [`TESTS`] mirrors the entries of `arm/unittests.cfg` that apply.

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::process::{Command, ExitStatus, Stdio};
use std::sync::{Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::{Result, coremark, run_tool};

const REPO: &str = "https://gitlab.com/kvm-unit-tests/kvm-unit-tests.git";
const COMMIT: &str = "e1cac567e28134673e623652a6123dc3ebd23dde";

/// Tests that fail on Luigi: name and reason. A listed test that passes is an error, so the list stays current.
const EXPECTED_FAILURES: &[(&str, &str)] = &[
    ("debug-bp", "breakpoints do nothing (issue #25)"),
    ("debug-wp", "watchpoints do nothing (issue #25)"),
    ("debug-sstep", "software step does nothing (issue #25)"),
];

struct Test {
    name: &'static str,
    /// `arm/<image>.flat`.
    image: &'static str,
    /// The guest's command line (`test_args`).
    args: &'static str,
    smp: u32,
    memory_mib: u32,
}

const fn test(name: &'static str, image: &'static str, args: &'static str, smp: u32) -> Test {
    Test {
        name,
        image,
        args,
        smp,
        memory_mib: 128,
    }
}

/// vCPUs busy at a time, and the size of the tests that upstream runs on every host CPU (`$MAX_SMP`).
const MAX_VCPUS: u32 = 8;
const MAX_JOBS: usize = 4;

/// Left out: what the machine does not have (EL2, PMU, MTE, 32-bit), `migration` tests, and GICv2.
const TESTS: &[Test] = &[
    Test {
        memory_mib: 256,
        ..test("selftest-setup", "selftest", "setup smp=2 mem=256", 2)
    },
    test("selftest-vectors-kernel", "selftest", "vectors-kernel", 1),
    test("selftest-vectors-user", "selftest", "vectors-user", 1),
    test("selftest-smp", "selftest", "smp", MAX_VCPUS),
    test("pci-test", "pci-test", "", 1),
    test("gicv3-ipi", "gic", "ipi", MAX_VCPUS),
    test("gicv3-active", "gic", "active", MAX_VCPUS),
    test("its-introspection", "gic", "its-introspection", MAX_VCPUS),
    test("its-trigger", "gic", "its-trigger", MAX_VCPUS),
    test("psci", "psci", "", MAX_VCPUS),
    test("timer", "timer", "", 1),
    test("micro-bench", "micro-bench", "", 2),
    test("cache", "cache", "", 1),
    test("debug-bp", "debug", "bp", 1),
    test("debug-wp", "debug", "wp", 1),
    test("debug-sstep", "debug", "ss", 1),
    test("fpu-context", "fpu", "", 2),
];

/// Upstream's default.
const TIME_LIMIT: Duration = Duration::from_secs(90);
/// The status of QEMU is `(code << 1) | 1` for the guest's exit code: 0 is success, 38 (77 >> 1) is "all skipped".
const STATUS_PASS: i32 = 1;
const STATUS_SKIP: i32 = 77;
const TAIL_LINES: usize = 20;

pub struct Args {
    accel: String,
    /// Empty: all of them.
    names: Vec<String>,
}

pub fn parse(args: &[String]) -> Result<Args> {
    let mut out = Args {
        accel: "luigi".into(),
        names: Vec::new(),
    };
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        if arg == "--accel" {
            match it.next() {
                Some(accel) if matches!(accel.as_str(), "luigi" | "tcg") => out.accel.clone_from(accel),
                _ => return Err("--accel needs `luigi` or `tcg`".into()),
            }
        } else if TESTS.iter().any(|t| t.name == arg) {
            out.names.push(arg.clone());
        } else {
            let names: Vec<&str> = TESTS.iter().map(|t| t.name).collect();
            return Err(format!("unknown test `{arg}`; the tests are: {}", names.join(" ")));
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Pass,
    Skip,
    /// QEMU's exit status, or `None` if a signal ended it.
    Fail(Option<i32>),
    Timeout,
}

/// Judges a run that ended by itself. The status alone is not enough: QEMU also exits with 1 when it cannot start,
/// so the guest must have printed the same status.
fn outcome(status: Option<i32>, console: &str) -> Outcome {
    let printed = console
        .lines()
        .rev()
        .find_map(|line| line.trim().strip_prefix("EXIT: STATUS=")?.parse::<i32>().ok());
    match status {
        Some(code @ (STATUS_PASS | STATUS_SKIP)) if printed == Some(code) => {
            if code == STATUS_PASS {
                Outcome::Pass
            } else {
                Outcome::Skip
            }
        }
        other => Outcome::Fail(other),
    }
}

/// The table's result column, and whether the run is an error.
fn judge(outcome: Outcome, expected: Option<&str>) -> (String, bool) {
    let (text, failed) = match outcome {
        Outcome::Pass => ("PASS".to_owned(), false),
        Outcome::Skip => ("SKIP".to_owned(), false),
        Outcome::Fail(Some(status)) => (format!("FAIL (status {status})"), true),
        Outcome::Fail(None) => ("FAIL (killed by a signal)".to_owned(), true),
        Outcome::Timeout => (format!("FAIL (no end after {TIME_LIMIT:?})"), true),
    };
    match expected {
        Some(reason) if failed => (format!("{text}, expected: {reason}"), false),
        Some(reason) if outcome == Outcome::Pass => (format!("PASS, but listed as failing: {reason}"), true),
        _ => (text, failed),
    }
}

/// The first of the `pending` tests that fits into the `free` vCPUs.
fn next_fitting(pending: &[&Test], free: u32) -> Option<usize> {
    pending.iter().position(|t| t.smp <= free)
}

fn last_lines(text: &str, count: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(count)..].join("\n")
}

fn build(src: &Path) -> Result {
    coremark::fetch_commit(src, REPO, COMMIT)?;
    let mut configure = Command::new(src.join("configure"));
    configure.current_dir(src).args([
        "--arch=arm64",
        "--cc=clang",
        "--cflags=--target=aarch64-none-elf",
        "--ld=ld.lld",
        // Upstream enables -Werror in a git checkout, and is developed with GCC.
        "--disable-werror",
    ]);
    run_tool(&mut configure)?;
    // `configure` takes these only as GNU binutils behind a common prefix.
    run_tool(Command::new("make").current_dir(src).args([
        "-s",
        "-j",
        "3",
        "OBJCOPY=llvm-objcopy",
        "AR=llvm-ar",
        "READELF=llvm-readelf",
    ]))
}

struct Run {
    outcome: Outcome,
    time: Duration,
    console: String,
}

fn run(test: &Test, accel: &str, qemu: &Path, src: &Path, log: &Path) -> Result<Run> {
    let smp = test.smp.to_string();
    let memory = format!("{}M", test.memory_mib);
    let mut cmd = Command::new(qemu);
    // The devices of upstream's `arm/run`: the guest exits through the test device behind a virtio console.
    cmd.args(["-nodefaults", "-M", "virt,gic-version=3,virtualization=off"])
        .args(["-accel", accel, "-cpu", "max", "-smp", &smp, "-m", &memory])
        .args(["-device", "virtio-serial-device", "-device", "virtconsole,chardev=ctd"])
        .args(["-chardev", "testdev,id=ctd", "-device", "pci-testdev"])
        .args(["-display", "none", "-serial", "stdio", "-kernel"])
        .arg(src.join("arm").join(format!("{}.flat", test.image)));
    if !test.args.is_empty() {
        cmd.args(["-append", test.args]);
    }

    let io = |e: std::io::Error| format!("cannot write {}: {e}", log.display());
    let mut file = File::create(log).map_err(io)?;
    writeln!(file, "$ {}", crate::display_command(&cmd)).map_err(io)?;
    cmd.stdin(Stdio::null())
        .stdout(file.try_clone().map_err(io)?)
        .stderr(file);

    let start = Instant::now();
    let mut child = cmd.spawn().map_err(|e| format!("cannot run {}: {e}", qemu.display()))?;
    let status: Option<ExitStatus> = loop {
        if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
            break Some(status);
        }
        if start.elapsed() > TIME_LIMIT {
            child.kill().map_err(|e| e.to_string())?;
            child.wait().map_err(|e| e.to_string())?;
            break None;
        }
        thread::sleep(Duration::from_millis(5));
    };
    let time = start.elapsed();
    let console = String::from_utf8_lossy(&fs::read(log).map_err(io)?).into_owned();
    Ok(Run {
        outcome: status.map_or(Outcome::Timeout, |s| outcome(s.code(), &console)),
        time,
        console,
    })
}

/// Runs the tests, at most [`MAX_JOBS`] of them and [`MAX_VCPUS`] vCPUs at a time; results in the order given.
fn run_all(tests: &[&Test], accel: &str, qemu: &Path, src: &Path, logs: &Path) -> Result<Vec<Run>> {
    // The tests not yet started, and the free vCPUs.
    let queue = Mutex::new((tests.to_vec(), MAX_VCPUS));
    let freed = Condvar::new();
    let mut done: Vec<(usize, Result<Run>)> = thread::scope(|s| {
        let workers: Vec<_> = (0..MAX_JOBS)
            .map(|_| {
                s.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let mut state = queue.lock().expect("queue");
                        let test = loop {
                            if state.0.is_empty() {
                                return done;
                            }
                            if let Some(i) = next_fitting(&state.0, state.1) {
                                break state.0.remove(i);
                            }
                            state = freed.wait(state).expect("queue");
                        };
                        state.1 -= test.smp;
                        drop(state);
                        let log = logs.join(format!("{}.log", test.name));
                        let result = run(test, accel, qemu, src, &log);
                        let index = tests.iter().position(|t| t.name == test.name).expect("queued test");
                        done.push((index, result));
                        queue.lock().expect("queue").1 += test.smp;
                        freed.notify_all();
                    }
                })
            })
            .collect();
        workers.into_iter().flat_map(|w| w.join().expect("worker")).collect()
    });
    done.sort_by_key(|d| d.0);
    done.into_iter().map(|d| d.1).collect()
}

pub fn kvm_unit_tests(target: &Path, args: &Args) -> Result {
    let qemu = target.join("qemu-build/qemu-system-aarch64");
    if !qemu.is_file() {
        return Err(format!(
            "{} not found; run `cargo xtask qemu --release`",
            qemu.display()
        ));
    }
    let src = target.join("kvm-unit-tests");
    build(&src)?;
    let logs = target.join("kvm-unit-tests-logs");
    fs::create_dir_all(&logs).map_err(|e| format!("cannot create {}: {e}", logs.display()))?;

    let tests: Vec<&Test> = TESTS
        .iter()
        .filter(|t| args.names.is_empty() || args.names.iter().any(|n| n == t.name))
        .collect();
    eprintln!("running {} tests on -accel {}", tests.len(), args.accel);
    let runs = run_all(&tests, &args.accel, &qemu, &src, &logs)?;

    let expected: &[(&str, &str)] = if args.accel == "luigi" { EXPECTED_FAILURES } else { &[] };
    let mut errors = Vec::new();
    let mut table = String::new();
    for (test, run) in tests.iter().zip(&runs) {
        let reason = expected.iter().find(|e| e.0 == test.name).map(|e| e.1);
        let (result, error) = judge(run.outcome, reason);
        table += &format!("{:24} {:>7.1} s  {result}\n", test.name, run.time.as_secs_f64());
        if error {
            errors.push(test.name);
        }
        if matches!(run.outcome, Outcome::Fail(_) | Outcome::Timeout) {
            println!("--- {} ---\n{}", test.name, last_lines(&run.console, TAIL_LINES));
        }
    }
    println!("\n{:24} {:>9}  result\n{table}logs: {}", "test", "time", logs.display());
    if errors.is_empty() {
        Ok(())
    } else {
        Err(format!("{} unexpected results: {}", errors.len(), errors.join(", ")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(args: &[&str]) -> Result<Args> {
        parse(&args.iter().map(|&a| a.to_owned()).collect::<Vec<_>>())
    }

    #[test]
    fn parses_accel_and_names() {
        let all = args(&[]).unwrap();
        assert_eq!((all.accel.as_str(), all.names.len()), ("luigi", 0));
        let some = args(&["psci", "--accel", "tcg", "timer"]).unwrap();
        assert_eq!(some.accel, "tcg");
        assert_eq!(some.names, ["psci", "timer"]);
        for bad in [&["--accel"][..], &["--accel", "kvm"], &["gicv2-ipi"], &["--smp"]] {
            assert!(args(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn needs_the_guest_to_confirm_the_status() {
        let console = |status| format!("PASS: x\r\nSUMMARY: 1 tests\r\n\r\nEXIT: STATUS={status}\r\n");
        assert_eq!(outcome(Some(1), &console(1)), Outcome::Pass);
        assert_eq!(outcome(Some(77), &console(77)), Outcome::Skip);
        assert_eq!(outcome(Some(3), &console(3)), Outcome::Fail(Some(3)));
        // QEMU's own errors exit with 1, and a crash can follow a successful test.
        assert_eq!(outcome(Some(1), "qemu: invalid accelerator\n"), Outcome::Fail(Some(1)));
        assert_eq!(outcome(None, &console(1)), Outcome::Fail(None));
    }

    #[test]
    fn expected_failures_must_fail() {
        assert!(!judge(Outcome::Pass, None).1);
        assert!(!judge(Outcome::Skip, None).1);
        assert!(judge(Outcome::Timeout, None).1);
        assert!(!judge(Outcome::Fail(Some(3)), Some("why")).1);
        assert!(judge(Outcome::Pass, Some("why")).1);
        for (name, _) in EXPECTED_FAILURES {
            assert!(TESTS.iter().any(|t| t.name == *name), "{name}");
        }
    }

    #[test]
    fn every_test_can_be_scheduled() {
        for (i, test) in TESTS.iter().enumerate() {
            assert!((1..=MAX_VCPUS).contains(&test.smp), "{}", test.name);
            assert!(TESTS[..i].iter().all(|t| t.name != test.name), "{}", test.name);
        }
        let pending = [&TESTS[3], &TESTS[1]];
        assert_eq!(next_fitting(&pending, MAX_VCPUS), Some(0));
        assert_eq!(next_fitting(&pending, 1), Some(1));
        assert_eq!(next_fitting(&pending, 0), None);
    }

    #[test]
    fn keeps_the_last_lines() {
        assert_eq!(last_lines("a\nb\nc\n", 2), "b\nc");
        assert_eq!(last_lines("a", 2), "a");
    }
}
