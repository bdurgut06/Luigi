//! `cargo xtask guest-bench` and `cargo xtask guest-build`: workloads and the M7 kernel build in Alpine.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use crate::alpine;
use crate::linux::Console;
use crate::{Result, create_parent, run_tool};

pub(crate) const BENCH_MEMORY_MIB: u64 = 1024;
const BUILD_MEMORY_MIB: u64 = 6144;
const SETUP_TIMEOUT: Duration = Duration::from_secs(900);
const WORKLOAD_TIMEOUT: Duration = Duration::from_secs(300);
const BUILD_TIMEOUT: Duration = Duration::from_secs(60 * 60);
const POWEROFF_TIMEOUT: Duration = Duration::from_secs(15);

const KERNEL_TARBALL: &str = "linux-6.12.123.tar.xz";
const KERNEL_URL: &str = "https://cdn.kernel.org/pub/linux/kernel/v6.x";
/// From kernel.org's `sha256sums.asc`.
const KERNEL_SHA256: &str = "392e4f76ff9c70efabf4dc6d35ed340934b8b8c58e1c02fe8e19c53d842d37d5";

const COREMARK_FILES: [&str; 8] = [
    "core_list_join.c",
    "core_main.c",
    "core_matrix.c",
    "core_state.c",
    "core_util.c",
    "coremark.h",
    "posix/core_portme.c",
    "posix/core_portme.h",
];
const COREMARK_OVERRIDES: &str = "posix/core_portme_posix_overrides.h";

pub const BENCH_USAGE: &str = "usage: cargo xtask guest-bench [--accel <luigi|tcg|both>] [--smp N] [--only NAME,...]";
pub const BUILD_USAGE: &str = "usage: cargo xtask guest-build [--accel <luigi|tcg>] [--smp N] [--jobs J]";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Accelerator {
    Luigi,
    Tcg,
}

impl Accelerator {
    fn name(self) -> &'static str {
        match self {
            Accelerator::Luigi => "luigi",
            Accelerator::Tcg => "tcg",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AccelChoice {
    Luigi,
    Tcg,
    Both,
}

impl AccelChoice {
    fn parse(value: &str) -> Result<Self> {
        match value {
            "luigi" => Ok(AccelChoice::Luigi),
            "tcg" => Ok(AccelChoice::Tcg),
            "both" => Ok(AccelChoice::Both),
            _ => Err(BENCH_USAGE.into()),
        }
    }

    fn list(self) -> Vec<Accelerator> {
        match self {
            AccelChoice::Luigi => vec![Accelerator::Luigi],
            AccelChoice::Tcg => vec![Accelerator::Tcg],
            AccelChoice::Both => vec![Accelerator::Luigi, Accelerator::Tcg],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Workload {
    Coremark,
    Sqlite3,
    Gzip,
    Gunzip,
    Xz,
    Zstd,
    Sha256,
    Awk,
    ForkExec,
    ShellLoop,
}

impl Workload {
    pub(crate) const ALL: [Workload; 10] = [
        Workload::Coremark,
        Workload::Sqlite3,
        Workload::Gzip,
        Workload::Gunzip,
        Workload::Xz,
        Workload::Zstd,
        Workload::Sha256,
        Workload::Awk,
        Workload::ForkExec,
        Workload::ShellLoop,
    ];

    pub(crate) fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|w| w.key() == name)
    }

    pub(crate) fn key(self) -> &'static str {
        match self {
            Workload::Coremark => "coremark",
            Workload::Sqlite3 => "sqlite3",
            Workload::Gzip => "gzip",
            Workload::Gunzip => "gunzip",
            Workload::Xz => "xz",
            Workload::Zstd => "zstd",
            Workload::Sha256 => "sha256sum",
            Workload::Awk => "awk",
            Workload::ForkExec => "forkexec",
            Workload::ShellLoop => "shellloop",
        }
    }

    pub(crate) fn title(self) -> &'static str {
        match self {
            Workload::Coremark => "CoreMark",
            Workload::Sqlite3 => "sqlite3",
            Workload::Gzip => "gzip -6",
            Workload::Gunzip => "gunzip",
            Workload::Xz => "xz -1",
            Workload::Zstd => "zstd -3",
            Workload::Sha256 => "sha256sum",
            Workload::Awk => "awk (FP)",
            Workload::ForkExec => "fork+exec /bin/true",
            Workload::ShellLoop => "shell loop",
        }
    }

    fn metric(self) -> Metric {
        match self {
            Workload::Coremark => Metric::IterationsPerSec,
            _ => Metric::Seconds,
        }
    }
}

#[derive(Debug)]
pub struct BenchArgs {
    accel: AccelChoice,
    smp: u32,
    only: Option<Vec<Workload>>,
}

impl BenchArgs {
    fn workloads(&self) -> Vec<Workload> {
        Workload::ALL
            .into_iter()
            .filter(|w| match &self.only {
                Some(only) => only.contains(w),
                None => true,
            })
            .collect()
    }
}

pub fn parse_bench(args: &[String]) -> Result<BenchArgs> {
    let mut accel = AccelChoice::Both;
    let mut smp = 1;
    let mut only: Option<Vec<Workload>> = None;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--accel" => {
                let value = it.next().ok_or(BENCH_USAGE)?;
                accel = AccelChoice::parse(value)?;
            }
            "--smp" => {
                let value = it.next().ok_or(BENCH_USAGE)?;
                smp = crate::parse_smp(value)?;
            }
            "--only" => {
                let value = it.next().ok_or(BENCH_USAGE)?;
                let list = only.get_or_insert_with(Vec::new);
                for name in value.split(',') {
                    let workload = Workload::parse(name.trim())
                        .ok_or_else(|| format!("unknown workload `{name}`\n{BENCH_USAGE}"))?;
                    if !list.contains(&workload) {
                        list.push(workload);
                    }
                }
            }
            _ => return Err(BENCH_USAGE.into()),
        }
    }
    if only.as_ref().is_some_and(Vec::is_empty) {
        return Err(BENCH_USAGE.into());
    }
    Ok(BenchArgs { accel, smp, only })
}

#[derive(Debug)]
pub struct BuildArgs {
    accel: Accelerator,
    smp: u32,
    jobs: Option<u32>,
}

pub fn parse_build(args: &[String]) -> Result<BuildArgs> {
    let mut accel = Accelerator::Luigi;
    let mut smp = 1;
    let mut jobs = None;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--accel" => {
                let value = it.next().ok_or(BUILD_USAGE)?;
                accel = match value.as_str() {
                    "luigi" => Accelerator::Luigi,
                    "tcg" => Accelerator::Tcg,
                    _ => return Err(BUILD_USAGE.into()),
                };
            }
            "--smp" => {
                let value = it.next().ok_or(BUILD_USAGE)?;
                smp = crate::parse_smp(value)?;
            }
            "--jobs" => {
                let value = it.next().ok_or(BUILD_USAGE)?;
                let n: u32 = value.parse().map_err(|_| format!("bad job count `{value}`"))?;
                if n == 0 || n > 256 {
                    return Err(format!("job count must be 1..=256: `{value}`"));
                }
                jobs = Some(n);
            }
            _ => return Err(BUILD_USAGE.into()),
        }
    }
    Ok(BuildArgs { accel, smp, jobs })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Metric {
    Seconds,
    IterationsPerSec,
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Cell {
    value: Option<f64>,
    error: Option<String>,
}

impl Cell {
    fn ok(value: f64) -> Self {
        Self {
            value: Some(value),
            error: None,
        }
    }

    fn failed(error: impl Into<String>) -> Self {
        Self {
            value: None,
            error: Some(error.into()),
        }
    }
}

struct Row {
    title: &'static str,
    metric: Metric,
    cells: [Cell; 2],
}

pub(crate) fn clean_cell(text: &str) -> String {
    let flat: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let escaped = flat.replace('|', "\\|");
    if escaped.chars().count() <= 80 {
        escaped
    } else {
        let mut short: String = escaped.chars().take(77).collect();
        short.push_str("...");
        short
    }
}

fn format_cell(cell: &Cell, metric: Metric) -> String {
    if let Some(error) = &cell.error {
        let message = clean_cell(error);
        return if message.is_empty() {
            "failed".to_owned()
        } else {
            format!("failed: {message}")
        };
    }
    match cell.value {
        Some(value) => match metric {
            Metric::Seconds => format!("{value:.3} s"),
            Metric::IterationsPerSec => format!("{value:.0} iter/s"),
        },
        None => "—".to_owned(),
    }
}

fn format_ratio(cells: &[Cell; 2], metric: Metric) -> String {
    match (cells[0].value, cells[1].value) {
        (Some(luigi), Some(tcg)) if luigi > 0.0 && tcg > 0.0 => {
            let ratio = match metric {
                Metric::Seconds => tcg / luigi,
                Metric::IterationsPerSec => luigi / tcg,
            };
            format!("{ratio:.2}×")
        }
        _ => "—".to_owned(),
    }
}

fn render_table(rows: &[Row]) -> String {
    let mut out = String::from("| Workload | Luigi | TCG | Ratio |\n|---|---:|---:|---:|\n");
    for row in rows {
        let luigi = format_cell(&row.cells[0], row.metric);
        let tcg = format_cell(&row.cells[1], row.metric);
        let ratio = format_ratio(&row.cells, row.metric);
        out.push_str(&format!("| {} | {luigi} | {tcg} | {ratio} |\n", row.title));
    }
    out.push_str("\nRatio is TCG time / Luigi time (CoreMark: Luigi iter/s / TCG iter/s); >1 means Luigi is faster.\n");
    out
}

pub(crate) fn median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    Some(if sorted.len().is_multiple_of(2) {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    } else {
        sorted[mid]
    })
}

fn parse_coremark_score(output: &str) -> Option<f64> {
    output.lines().find_map(|line| {
        let (label, value) = line.split_once(':')?;
        if label.trim() == "Iterations/Sec" {
            value.trim().parse().ok()
        } else {
            None
        }
    })
}

/// Whether the final CRC is the one that 10000 iterations of the 2K performance run give.
fn coremark_crc_ok(output: &str) -> bool {
    output.lines().any(|line| {
        line.split_once(':')
            .is_some_and(|(label, value)| label.trim() == "[0]crcfinal" && value.trim() == "0x988c")
    })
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

fn prepare_dir(path: &Path) -> Result {
    if path.exists() {
        fs::remove_dir_all(path).map_err(|e| format!("cannot clear {}: {e}", path.display()))?;
    }
    fs::create_dir_all(path).map_err(|e| format!("cannot create {}: {e}", path.display()))
}

fn copy_file(src: &Path, dst: &Path) -> Result {
    create_parent(dst)?;
    fs::copy(src, dst).map_err(|e| format!("cannot copy {} to {}: {e}", src.display(), dst.display()))?;
    Ok(())
}

fn copy_or_link(src: &Path, dst: &Path) -> Result {
    create_parent(dst)?;
    if fs::hard_link(src, dst).is_err() {
        fs::copy(src, dst).map_err(|e| format!("cannot copy {} to {}: {e}", src.display(), dst.display()))?;
    }
    Ok(())
}

fn make_tar(staging: &Path, out: &Path) -> Result {
    create_parent(out)?;
    let mut cmd = Command::new("tar");
    cmd.arg("-C").arg(staging).arg("-cf").arg(out).arg(".");
    run_tool(&mut cmd)
}

pub(crate) fn make_bench_payload(root: &Path, target: &Path) -> Result<PathBuf> {
    let src = target.join("coremark-src");
    crate::coremark::fetch(&src)?;
    let staging = target.join("tmp/guest-bench-payload");
    prepare_dir(&staging)?;
    let guest = root.join("tests/guest");
    for name in ["bench.sh", "bench.sql"] {
        copy_file(&guest.join(name), &staging.join("tests/guest").join(name))?;
    }
    for name in COREMARK_FILES.iter().chain(std::iter::once(&COREMARK_OVERRIDES)) {
        copy_file(&src.join(name), &staging.join("coremark").join(name))?;
    }
    let out = target.join("guest-bench-payload.tar");
    make_tar(&staging, &out)?;
    Ok(out)
}

fn make_build_payload(root: &Path, target: &Path, kernel: &Path) -> Result<PathBuf> {
    let staging = target.join("tmp/guest-build-payload");
    prepare_dir(&staging)?;
    copy_file(
        &root.join("tests/guest/build.sh"),
        &staging.join("tests/guest/build.sh"),
    )?;
    copy_or_link(kernel, &staging.join(KERNEL_TARBALL))?;
    let out = target.join("guest-build-payload.tar");
    make_tar(&staging, &out)?;
    Ok(out)
}

fn sha256_file(path: &Path) -> Result<String> {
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
    Ok(String::from_utf8_lossy(&output.stdout)
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_owned())
}

fn fetch_kernel(target: &Path) -> Result<PathBuf> {
    let dir = target.join("kernel");
    let tarball = dir.join(KERNEL_TARBALL);
    if !tarball.is_file() {
        create_parent(&tarball)?;
        let part = dir.join(format!("{KERNEL_TARBALL}.part"));
        run_tool(
            Command::new("curl")
                .args(["-fL", "--progress-bar", "-o"])
                .arg(&part)
                .arg(format!("{KERNEL_URL}/{KERNEL_TARBALL}")),
        )?;
        fs::rename(&part, &tarball).map_err(|e| format!("cannot rename {}: {e}", part.display()))?;
    }
    let actual = sha256_file(&tarball)?;
    if KERNEL_SHA256.is_empty() {
        return Err(format!(
            "KERNEL_SHA256 is empty in xtask/src/guest.rs; set it to `{actual}` for {KERNEL_TARBALL}"
        ));
    }
    if actual != KERNEL_SHA256 {
        return Err(format!(
            "{} has SHA-256 `{actual}`, expected {KERNEL_SHA256}",
            tarball.display()
        ));
    }
    Ok(tarball)
}

/// Unpacks the benchmark payload on /dev/vdb and installs the tools that the workloads need.
pub(crate) fn set_up_bench(console: &mut Console) -> Result {
    let extracted = alpine::run_isolated(
        console,
        "mkdir -p /tmp/guest && cd /tmp/guest && tar x </dev/vdb",
        SETUP_TIMEOUT,
    )?;
    if extracted.status != 0 {
        return Err(format!(
            "guest payload extraction failed ({}):\n{}",
            extracted.status,
            tail(&extracted.output, 2000)
        ));
    }
    let setup = alpine::run_isolated(console, "sh /tmp/guest/tests/guest/bench.sh setup", SETUP_TIMEOUT)?;
    if setup.status != 0 {
        return Err(format!(
            "guest bench setup failed ({}):\n{}",
            setup.status,
            tail(&setup.output, 4000)
        ));
    }
    Ok(())
}

/// Runs a workload once and checks that it succeeded. `on_begin` gets the time at which it started.
pub(crate) fn run_workload(
    console: &mut Console,
    workload: Workload,
    on_begin: impl FnOnce(Instant),
) -> Result<alpine::Outcome> {
    let command = format!("sh /tmp/guest/tests/guest/bench.sh {}", workload.key());
    let outcome = alpine::run_isolated_with(console, &command, WORKLOAD_TIMEOUT, on_begin)?;
    outcome.check()?;
    // Runs shorter than 10 s are never "validated", so check the CRC of the fixed iteration count instead.
    if workload == Workload::Coremark && !coremark_crc_ok(&outcome.output) {
        return Err("CoreMark did not validate its results".into());
    }
    Ok(outcome)
}

fn measure_workload(console: &mut Console, workload: Workload) -> Cell {
    let mut values = Vec::new();
    for attempt in 1..=3 {
        let outcome = match run_workload(console, workload, |_| {}) {
            Ok(outcome) => outcome,
            Err(err) => return Cell::failed(format!("run {attempt}: {err}")),
        };
        let value = match workload.metric() {
            Metric::Seconds => outcome.elapsed.as_secs_f64(),
            Metric::IterationsPerSec => match parse_coremark_score(&outcome.output) {
                Some(score) => score,
                None => return Cell::failed(format!("run {attempt}: no Iterations/Sec line")),
            },
        };
        values.push(value);
    }
    median(&values).map_or_else(|| Cell::failed("no timings"), Cell::ok)
}

fn run_bench_accel(
    target_dir: &Path,
    payload: &Path,
    accel: Accelerator,
    smp: u32,
    workloads: &[Workload],
    cells: &mut [[Cell; 2]],
    index: usize,
) -> Result {
    let mut console = alpine::boot(target_dir, accel.name(), smp, BENCH_MEMORY_MIB, &[payload])?;
    set_up_bench(&mut console)?;
    for (i, workload) in workloads.iter().enumerate() {
        eprintln!("[{}] {}", accel.name(), workload.title());
        let cell = measure_workload(&mut console, *workload);
        eprintln!("  {}", format_cell(&cell, workload.metric()));
        cells[i][index] = cell;
    }
    console.power_off(POWEROFF_TIMEOUT)?;
    Ok(())
}

pub fn guest_bench(root: &Path, target_dir: &Path, args: &BenchArgs) -> Result {
    let workloads = args.workloads();
    if workloads.is_empty() {
        return Err("no workloads selected".into());
    }
    let payload = make_bench_payload(root, target_dir)?;
    let mut cells = vec![[Cell::default(), Cell::default()]; workloads.len()];
    for accel in args.accel.list() {
        let index = match accel {
            Accelerator::Luigi => 0,
            Accelerator::Tcg => 1,
        };
        run_bench_accel(target_dir, &payload, accel, args.smp, &workloads, &mut cells, index)?;
    }
    let rows: Vec<Row> = workloads
        .iter()
        .enumerate()
        .map(|(i, workload)| Row {
            title: workload.title(),
            metric: workload.metric(),
            cells: [cells[i][0].clone(), cells[i][1].clone()],
        })
        .collect();
    print!("{}", render_table(&rows));
    Ok(())
}

pub fn guest_build(root: &Path, target_dir: &Path, args: &BuildArgs) -> Result {
    let kernel = fetch_kernel(target_dir)?;
    let payload = make_build_payload(root, target_dir, &kernel)?;
    let jobs = args.jobs.unwrap_or(args.smp);
    let mut console = alpine::boot(target_dir, args.accel.name(), args.smp, BUILD_MEMORY_MIB, &[&payload])?;

    let extracted = alpine::run_isolated(
        &mut console,
        "mkdir -p /tmp/guest && cd /tmp/guest && tar x </dev/vdb",
        SETUP_TIMEOUT,
    )?;
    if extracted.status != 0 {
        return Err(format!(
            "guest payload extraction failed ({}):\n{}",
            extracted.status,
            tail(&extracted.output, 2000)
        ));
    }

    eprintln!("installing build packages and configuring the kernel");
    let setup = alpine::run_isolated(&mut console, "sh /tmp/guest/tests/guest/build.sh setup", SETUP_TIMEOUT)?;
    if setup.status != 0 {
        return Err(format!(
            "kernel setup failed ({}):\n{}",
            setup.status,
            tail(&setup.output, 4000)
        ));
    }

    // Stream the build so that a long run shows progress on the console.
    console.echo = true;
    let build = alpine::run_isolated(
        &mut console,
        &format!("sh /tmp/guest/tests/guest/build.sh build {jobs}"),
        BUILD_TIMEOUT,
    )?;
    console.echo = false;
    println!("kernel build time: {:.2?}", build.elapsed);
    if build.status != 0 {
        return Err(format!(
            "kernel build failed ({}):\n{}",
            build.status,
            tail(&build.output, 4000)
        ));
    }

    let image = alpine::run_isolated(
        &mut console,
        "test -f /tmp/linux/linux-*/arch/arm64/boot/Image",
        SETUP_TIMEOUT,
    )?;
    if image.status != 0 {
        return Err(format!(
            "arch/arm64/boot/Image is missing after the build:\n{}",
            tail(&image.output, 2000)
        ));
    }

    let dmesg = alpine::run_isolated(&mut console, "sh /tmp/guest/tests/guest/build.sh dmesg", SETUP_TIMEOUT)?;
    if dmesg.status == 0 {
        return Err(format!(
            "guest dmesg has warning/bug lines after the build:\n{}",
            tail(&dmesg.output, 4000)
        ));
    }
    if dmesg.status != 1 {
        return Err(format!(
            "dmesg check exited with status {}:\n{}",
            dmesg.status,
            tail(&dmesg.output, 2000)
        ));
    }

    console.power_off(POWEROFF_TIMEOUT)?;
    println!(
        "guest-build: PASS (arch/arm64/boot/Image built in {:.2?}, dmesg clean)",
        build.elapsed
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parses_bench_options() {
        let parsed = parse_bench(&[]).unwrap();
        assert_eq!(parsed.accel, AccelChoice::Both);
        assert_eq!(parsed.smp, 1);
        assert_eq!(parsed.workloads(), Workload::ALL);

        let parsed = parse_bench(&args(&["--accel", "tcg", "--smp", "4", "--only", "sqlite3,coremark"])).unwrap();
        assert_eq!(parsed.accel, AccelChoice::Tcg);
        assert_eq!(parsed.smp, 4);
        assert_eq!(parsed.workloads(), [Workload::Coremark, Workload::Sqlite3]);
    }

    #[test]
    fn rejects_bad_bench_options() {
        for bad in [
            &["--accel", "kvm"][..],
            &["--accel"],
            &["--smp", "0"],
            &["--smp", "65"],
            &["--only", "nope"],
            &["--only"],
            &["extra"],
        ] {
            assert!(parse_bench(&args(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn parses_build_options() {
        let parsed = parse_build(&[]).unwrap();
        assert_eq!(parsed.accel, Accelerator::Luigi);
        assert_eq!(parsed.smp, 1);
        assert_eq!(parsed.jobs, None);

        let parsed = parse_build(&args(&["--accel", "tcg", "--smp", "8", "--jobs", "12"])).unwrap();
        assert_eq!(parsed.accel, Accelerator::Tcg);
        assert_eq!(parsed.smp, 8);
        assert_eq!(parsed.jobs, Some(12));
    }

    #[test]
    fn rejects_bad_build_options() {
        for bad in [
            &["--accel", "both"][..],
            &["--smp", "0"],
            &["--jobs", "0"],
            &["--jobs", "x"],
            &["--jobs"],
            &["extra"],
        ] {
            assert!(parse_build(&args(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn takes_median() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), Some(2.5));
        assert_eq!(median(&[5.0]), Some(5.0));
        assert_eq!(median(&[]), None);
    }

    #[test]
    fn parses_coremark_score() {
        let text = "CoreMark Size    : 666\nIterations/Sec   : 1234.5\nIterations       : 10000\n";
        assert_eq!(parse_coremark_score(text), Some(1234.5));
        assert_eq!(parse_coremark_score("no score here\n"), None);
        assert!(coremark_crc_ok("[0]crcfinal      : 0x988c\nErrors detected\n"));
        assert!(!coremark_crc_ok("[0]crcfinal      : 0x1234\n"));
    }

    #[test]
    fn renders_table() {
        let rows = vec![
            Row {
                title: "CoreMark",
                metric: Metric::IterationsPerSec,
                cells: [Cell::ok(3000.0), Cell::ok(1000.0)],
            },
            Row {
                title: "sqlite3",
                metric: Metric::Seconds,
                cells: [Cell::ok(1.5), Cell::ok(6.0)],
            },
            Row {
                title: "xz -1",
                metric: Metric::Seconds,
                cells: [Cell::failed("boom | bad\nline"), Cell::ok(2.0)],
            },
            Row {
                title: "gzip -6",
                metric: Metric::Seconds,
                cells: [Cell::default(), Cell::ok(1.0)],
            },
        ];
        let table = render_table(&rows);
        assert!(
            table.contains("| CoreMark | 3000 iter/s | 1000 iter/s | 3.00× |"),
            "{table}"
        );
        assert!(table.contains("| sqlite3 | 1.500 s | 6.000 s | 4.00× |"), "{table}");
        assert!(
            table.contains("| xz -1 | failed: boom \\| bad line | 2.000 s | — |"),
            "{table}"
        );
        assert!(table.contains("| gzip -6 | — | 1.000 s | — |"), "{table}");
    }
}
