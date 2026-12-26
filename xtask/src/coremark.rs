//! `cargo xtask coremark`: fetch EEMBC CoreMark at a pinned commit, build it for bare-metal arm64 with our port
//! (`tests/baremetal/coremark`), and run it in `luigi-harness`.
//!
//! CoreMark is Apache-2.0 and is not vendored: it is fetched into the target directory.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::{Result, cargo, run_tool};

const REPO: &str = "https://github.com/eembc/coremark.git";
const COMMIT: &str = "96a71e474305e2ba177bcc5427a46f5429582bc8";
const SOURCES: [&str; 5] = [
    "core_list_join.c",
    "core_main.c",
    "core_matrix.c",
    "core_state.c",
    "core_util.c",
];
/// CRCs of the 2K performance run (seeds 0, 0, 0x66), from CoreMark's `core_main.c`.
const KNOWN: [&str; 4] = [
    "seedcrc          : 0xe9f5",
    "crclist       : 0xe714",
    "crcmatrix     : 0x1fd7",
    "crcstate      : 0x8e3a",
];

pub struct Args {
    /// 0: let CoreMark pick a count that runs at least 10 seconds (a valid, reportable result).
    pub iterations: u32,
    pub harness_args: Vec<String>,
}

pub fn parse(args: &[String]) -> Result<Args> {
    let mut out = Args {
        iterations: 0,
        harness_args: Vec::new(),
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--iterations" => {
                out.iterations = it
                    .next()
                    .and_then(|n| n.parse().ok())
                    .ok_or("--iterations needs a number")?;
            }
            "--" => out.harness_args.extend(it.by_ref().cloned()),
            other => return Err(format!("unexpected argument `{other}` (harness options go after `--`)")),
        }
    }
    Ok(out)
}

fn git(dir: &Path, args: &[&str]) -> Result {
    run_tool(Command::new("git").current_dir(dir).args(args))
}

pub(crate) fn fetch(src: &Path) -> Result {
    fetch_commit(src, REPO, COMMIT)
}

/// Checks out `commit` of `repo` in `src`, without history. Git verifies what it downloads against the hash.
pub(crate) fn fetch_commit(src: &Path, repo: &str, commit: &str) -> Result {
    let head = Command::new("git")
        .current_dir(src)
        .args(["rev-parse", "HEAD"])
        .output();
    if head.is_ok_and(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).trim() == commit) {
        return Ok(());
    }
    std::fs::create_dir_all(src).map_err(|e| format!("cannot create {}: {e}", src.display()))?;
    if !src.join(".git").exists() {
        git(src, &["init", "-q"])?;
        git(src, &["remote", "add", "origin", repo])?;
    }
    git(src, &["fetch", "-q", "--depth", "1", "origin", commit])?;
    git(src, &["checkout", "-q", "--detach", "FETCH_HEAD"])
}

fn build_image(root: &Path, src: &Path, out: &Path, iterations: u32) -> Result {
    let port = root.join("tests/baremetal");
    let mut cmd = Command::new("clang");
    cmd.args([
        "--target=aarch64-none-elf",
        "-march=armv8-a",
        "-mgeneral-regs-only",
        "-ffreestanding",
        "-fno-builtin",
        "-nostdlib",
        "-static",
        "-fno-pic",
        "-fno-stack-protector",
        "-O2",
        "-fuse-ld=lld",
        "-Wl,--build-id=none",
        "-DPERFORMANCE_RUN=1",
        "-DFLAGS_STR=\"-O2\"",
    ])
    .arg(format!("-DITERATIONS={iterations}"))
    .arg("-I")
    .arg(port.join("coremark"))
    .arg("-I")
    .arg(port.join("common"))
    .arg("-I")
    .arg(src)
    .arg("-Wl,-T")
    .arg(port.join("common/link.ld"))
    .arg(port.join("common/crt0.S"))
    .arg(port.join("coremark/core_portme.c"))
    .args(SOURCES.iter().map(|s| src.join(s)))
    .arg("-o")
    .arg(out);
    run_tool(&mut cmd)
}

pub fn coremark(root: &Path, target: &Path, args: Args) -> Result {
    let src = target.join("coremark-src");
    fetch(&src)?;
    let image: PathBuf = target.join(format!("coremark/coremark-{}.elf", args.iterations));
    crate::create_parent(&image)?;
    build_image(root, &src, &image, args.iterations)?;
    cargo(root, ["build", "--release", "-p", "luigi-harness"], &[])?;

    let harness = target.join("release/luigi-harness");
    let mut cmd = Command::new(&harness);
    cmd.arg("run").args(&args.harness_args).arg(&image);
    eprintln!("$ {}", crate::display_command(&cmd));
    let output = cmd
        .output()
        .map_err(|e| format!("cannot run {}: {e}", harness.display()))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    print!("{stdout}");
    eprint!("{}", String::from_utf8_lossy(&output.stderr));
    if !output.status.success() {
        return Err(format!("luigi-harness failed: {}", output.status));
    }
    let missing: Vec<&str> = KNOWN.iter().copied().filter(|k| !stdout.contains(k)).collect();
    if !missing.is_empty() {
        return Err(format!("wrong CoreMark results; expected: {}", missing.join(", ")));
    }
    if args.iterations == 0 && !stdout.contains("Correct operation validated.") {
        return Err("CoreMark did not validate its run".into());
    }
    Ok(())
}
