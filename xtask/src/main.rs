//! Build orchestration for Luigi. Run it through the alias: `cargo xtask <command>`.

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::thread;

mod acs;
mod alpine;
mod arch_reference;
mod coremark;
mod firmware;
mod fuzz_decoder;
mod gdb;
mod guest;
mod install;
mod isa_coverage;
mod kvm_unit_tests;
mod libvirt;
mod linux;
mod qemu;
mod qmp;
mod race;
mod snapshot_test;
mod uefi;
mod vectors;

const USAGE: &str = "\
usage: cargo xtask <command> [options]

commands:
  build [--release]   build the host crates, the stub image and luigi.h
  ci                  run the checks required before a push: fmt, clippy, tests, build
  test --kvm          run host unit tests plus KVM integration tests in parallel
  qemu [--release]    build qemu-system-aarch64 with accel/luigi
  linux-boot [--accel <luigi|tcg>] [--smp N] [--memory MIB]
                      boot unmodified Alpine arm64 Linux (default accel: luigi, smp: 1, memory: 512)
  alpine [--accel <luigi|tcg>] [--smp N] [--memory MIB] [-c COMMAND]...
                      boot the full Alpine arm64 system into a shell that times each command, or time the
                      given commands and exit (needs curl, bsdtar)
  uefi-boot [--accel <luigi|tcg>] [--smp N] [--memory MIB]
                      boot the Alpine ISO through EDK2 pflash UEFI and check /sys/firmware/efi and dmesg
  install <alpine|debian|fedora> [--accel <luigi|tcg>] [--smp N] [--memory MIB] [--disk-gb N] [--keep]
                      unattended UEFI install onto a fresh qcow2 disk, then boot the installed system and
                      check uname, os-release and systemd/OpenRC (needs curl, sha256sum, bsdtar, qemu-img, UEFI)
  snapshot-test [--accel <luigi|tcg>] [--only <snapshot|migration|gdb>]
                      check savevm/loadvm, live migration between two QEMUs and the gdbstub with Alpine's
                      initramfs (needs qemu-img)
  guest-bench [--accel <luigi|tcg|both>] [--smp N] [--only NAME,...]
                      boot Alpine once per accelerator and run the guest benchmark suite three times each
  race [--smp N] [--memory MIB] [--runs N] [--only NAME,...|boot] [-c COMMAND]... [--warm-cache] [--start]
       [--output FILE]
                      boot Luigi and TCG side by side in a terminal UI, run the same workloads on both at the same
                      time and show the results; --start skips the menu, -c adds a command of your own
  guest-build [--accel <luigi|tcg>] [--smp N] [--jobs J]
                      parallel arm64 Linux kernel build inside the Alpine guest (M7)
  gen-vectors         regenerate the vector files in tests/a64 (needs llvm-mc, clang, qemu-aarch64)
  fuzz-decoder [N]    compare the A64 decoder with llvm-mc on N random words (default 200000)
  arch-reference      run the bare-metal architecture suite on QEMU's CPU models, to check the tests themselves
                      (needs clang, ld.lld, qemu-system-aarch64)
  isa-coverage [--suggest]
                      list the A64 instruction forms without a test template and those Luigi rejects (needs llvm-mc);
                      --suggest prints templates for the missing ones
  coremark [--iterations N] [-- HARNESS-OPTIONS]
                      fetch, build and run CoreMark hosted in luigi-harness (needs git, clang, ld.lld);
                      N = 0 (default) runs for at least 10 s, as a valid result needs
  kvm-unit-tests [--accel <luigi|tcg>] [NAME...]
                      fetch and build kvm-unit-tests for arm64 and run those that apply (default accel: luigi;
                      needs git, make, clang, ld.lld, llvm binutils and the QEMU that `qemu` builds)
  acs [--accel <luigi|tcg>]
                      run Arm's compliance suite for virtual machines (VBSA ACS) through UEFI (needs curl,
                      sha256sum and the QEMU that `qemu` builds)
  libvirt <xml|define|test> [--name N] [--disk PATH] [--iso PATH] [--memory MIB] [--smp N]
                      libvirt/virt-manager phase 1 (qemu:///session + LUIGI_REPLACE_TCG=1)
";

/// Target the in-VM stub is built for.
const STUB_TARGET: &str = "x86_64-unknown-none";
const STUB_CRATE: &str = "luigi-stub";

type Result<T = (), E = String> = std::result::Result<T, E>;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let (command, rest) = match args.split_first() {
        Some((command, rest)) => (command.as_str(), rest),
        None => {
            eprint!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    // Tests and benchmarks must neither write into the user's translation cache nor start warm from it. `libvirt`
    // is left alone: it writes the variable into the domain it defines.
    if command != "libvirt" && env::var_os("LUIGI_CACHE_DIR").is_none() {
        // SAFETY: the process has no other thread yet, so nothing reads the environment concurrently.
        unsafe { env::set_var("LUIGI_CACHE_DIR", "off") };
    }
    let result = match command {
        "build" => parse_build(rest).and_then(build),
        "ci" => no_options(rest).and_then(|()| ci()),
        "test" => match rest {
            [flag] if flag == "--kvm" => test_kvm(),
            _ => Err("usage: cargo xtask test --kvm".into()),
        },
        "gen-vectors" => no_options(rest).and_then(|()| {
            let root = workspace_root();
            vectors::gen_vectors(&root, &target_dir(&root))
        }),
        "fuzz-decoder" => match rest {
            [] => fuzz_decoder::fuzz_decoder(200_000),
            [n] => n
                .parse()
                .map_err(|_| format!("bad count `{n}`"))
                .and_then(fuzz_decoder::fuzz_decoder),
            _ => Err("usage: cargo xtask fuzz-decoder [count]".into()),
        },
        "arch-reference" => no_options(rest).and_then(|()| {
            let root = workspace_root();
            arch_reference::arch_reference(&root, &target_dir(&root))
        }),
        "isa-coverage" => match rest {
            [] => isa_coverage::isa_coverage(&workspace_root(), false),
            [flag] if flag == "--suggest" => isa_coverage::isa_coverage(&workspace_root(), true),
            _ => Err("usage: cargo xtask isa-coverage [--suggest]".into()),
        },
        "coremark" => coremark::parse(rest).and_then(|args| {
            let root = workspace_root();
            coremark::coremark(&root, &target_dir(&root), args)
        }),
        "kvm-unit-tests" => kvm_unit_tests::parse(rest).and_then(|args| {
            let root = workspace_root();
            kvm_unit_tests::kvm_unit_tests(&target_dir(&root), &args)
        }),
        "acs" => acs::parse(rest).and_then(|accel| acs::acs(&target_dir(&workspace_root()), &accel)),
        "qemu" => parse_build(rest).and_then(|profile| {
            let root = workspace_root();
            qemu::qemu(&root, &target_dir(&root), profile)
        }),
        "linux-boot" => linux::parse(rest).and_then(|args| {
            let root = workspace_root();
            linux::linux_boot(&target_dir(&root), &args)
        }),
        "alpine" => alpine::parse(rest).and_then(|args| {
            let root = workspace_root();
            alpine::alpine(&target_dir(&root), &args)
        }),
        "uefi-boot" => linux::parse(rest).and_then(|args| {
            let root = workspace_root();
            uefi::uefi_boot(&target_dir(&root), &args)
        }),
        "install" => install::parse(rest).and_then(|args| {
            let root = workspace_root();
            install::install(&target_dir(&root), &args)
        }),
        "snapshot-test" => snapshot_test::parse(rest).and_then(|args| {
            let root = workspace_root();
            snapshot_test::snapshot_test(&target_dir(&root), &args)
        }),
        "guest-bench" => guest::parse_bench(rest).and_then(|args| {
            let root = workspace_root();
            guest::guest_bench(&root, &target_dir(&root), &args)
        }),
        "race" => race::parse(rest).and_then(|args| {
            let root = workspace_root();
            race::race(&root, &target_dir(&root), args)
        }),
        "guest-build" => guest::parse_build(rest).and_then(|args| {
            let root = workspace_root();
            guest::guest_build(&root, &target_dir(&root), &args)
        }),
        "libvirt" => libvirt::cli(&target_dir(&workspace_root()), rest),
        "help" | "-h" | "--help" => {
            print!("{USAGE}");
            Ok(())
        }
        other => Err(format!("unknown command `{other}`\n\n{USAGE}")),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("xtask: error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[derive(Clone, Copy)]
enum Profile {
    Debug,
    Release,
}

impl Profile {
    /// Directory name Cargo uses for this profile under `target/`.
    fn dir(self) -> &'static str {
        match self {
            Profile::Debug => "debug",
            Profile::Release => "release",
        }
    }

    fn cargo_args(self) -> &'static [&'static str] {
        match self {
            Profile::Debug => &[],
            Profile::Release => &["--release"],
        }
    }
}

fn parse_build(args: &[String]) -> Result<Profile> {
    match args {
        [] => Ok(Profile::Debug),
        [flag] if flag == "--release" => Ok(Profile::Release),
        _ => Err(format!("unexpected arguments to `build`: {}", args.join(" "))),
    }
}

fn no_options(args: &[String]) -> Result {
    if args.is_empty() {
        Ok(())
    } else {
        Err(format!("unexpected arguments: {}", args.join(" ")))
    }
}

pub(crate) fn parse_smp(value: &str) -> Result<u32> {
    let smp: u32 = value.parse().map_err(|_| format!("bad --smp value `{value}`"))?;
    if !(1..=64).contains(&smp) {
        return Err(format!("--smp must be between 1 and 64: `{value}`"));
    }
    Ok(smp)
}

pub(crate) fn parse_memory_mib(value: &str) -> Result<u64> {
    let memory: u64 = value.parse().map_err(|_| format!("bad --memory value `{value}`"))?;
    if memory == 0 {
        return Err(format!("--memory must be at least 1 MiB: `{value}`"));
    }
    Ok(memory)
}

/// `cargo xtask build`: host crates, stub image and C header.
///
/// Outputs, besides Cargo's own:
/// - `target/luigi/<profile>/luigi-stub.elf`
/// - `target/luigi/include/luigi.h`
fn build(profile: Profile) -> Result {
    let root = workspace_root();
    let out = target_dir(&root).join("luigi");

    cargo(
        &root,
        ["build", "--workspace", "--exclude", STUB_CRATE, "--exclude", "xtask"],
        profile.cargo_args(),
    )?;

    // Without link-time optimization, as in `crates/luigi-vmm/build.rs`.
    cargo(
        &root,
        [
            "build",
            "--package",
            STUB_CRATE,
            "--target",
            STUB_TARGET,
            "--config",
            "profile.release.lto=\"off\"",
        ],
        profile.cargo_args(),
    )?;
    let stub_src = target_dir(&root).join(STUB_TARGET).join(profile.dir()).join(STUB_CRATE);
    let stub_dst = out.join(profile.dir()).join("luigi-stub.elf");
    copy(&stub_src, &stub_dst)?;

    let header = out.join("include").join("luigi.h");
    generate_header(&root.join("crates").join("luigi-ffi"), &header)?;

    println!("stub image: {}", stub_dst.display());
    println!("C header:   {}", header.display());
    Ok(())
}

struct TestBinary {
    label: String,
    package_dir: PathBuf,
    path: PathBuf,
    ignored: bool,
}

/// `cargo xtask test --kvm`: host tests plus every KVM integration suite, run in parallel.
fn test_kvm() -> Result {
    let root = workspace_root();
    let cargo_bin = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut cmd = Command::new(&cargo_bin);
    cmd.current_dir(&root)
        .args([
            "test",
            "--workspace",
            "--exclude",
            STUB_CRATE,
            "--no-run",
            "--message-format=json",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    let shown = display_command(&cmd);
    eprintln!("$ {shown}");
    let output = cmd.output().map_err(|err| format!("cannot run `{shown}`: {err}"))?;
    if !output.status.success() {
        return Err(format!("`{shown}` failed: {}", output.status));
    }
    let json = String::from_utf8_lossy(&output.stdout);
    let binaries = parse_test_binaries(&json)?;
    if binaries.is_empty() {
        return Err("cargo produced no test binaries".into());
    }
    // Each binary runs normally, like `cargo test --workspace`; the KVM targets also run with `--ignored`.
    // Every test binary of `luigi-ffi` is in that set, which covers `smp_kvm` once it exists.
    let mut runs: Vec<TestBinary> = Vec::new();
    for binary in binaries {
        let ignored = binary.ignored;
        runs.push(TestBinary {
            label: binary.label.clone(),
            package_dir: binary.package_dir.clone(),
            path: binary.path.clone(),
            ignored: false,
        });
        if ignored {
            runs.push(TestBinary {
                label: format!("{} --ignored", binary.label),
                package_dir: binary.package_dir,
                path: binary.path,
                ignored: true,
            });
        }
    }

    let mut children = Vec::new();
    for run in runs {
        let mut cmd = Command::new(&run.path);
        if run.ignored {
            cmd.arg("--ignored");
        }
        cmd.current_dir(&run.package_dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let child = cmd
            .spawn()
            .map_err(|err| format!("cannot run {}: {err}", run.path.display()))?;
        children.push((run.label, child));
    }
    let handles: Vec<_> = children
        .into_iter()
        .map(|(label, child)| (label, thread::spawn(move || child.wait_with_output())))
        .collect();
    let mut failed = Vec::new();
    for (label, handle) in handles {
        let output = handle
            .join()
            .map_err(|_| format!("test runner thread for `{label}` panicked"))?
            .map_err(|err| format!("waiting for `{label}` failed: {err}"))?;
        if output.status.success() {
            println!("ok  {label}");
        } else {
            failed.push((label, output));
        }
    }
    if !failed.is_empty() {
        for (label, output) in &failed {
            eprintln!("--- failed: {label} ({}) ---", output.status);
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            if !stdout.is_empty() {
                eprint!("{stdout}");
                if !stdout.ends_with('\n') {
                    eprintln!();
                }
            }
            if !stderr.is_empty() {
                eprint!("{stderr}");
                if !stderr.ends_with('\n') {
                    eprintln!();
                }
            }
        }
        let names: Vec<&str> = failed.iter().map(|(label, _)| label.as_str()).collect();
        return Err(format!("{} test binaries failed: {}", failed.len(), names.join(", ")));
    }
    Ok(())
}

fn json_string(line: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\":\"");
    let start = line.find(&needle)? + needle.len();
    let mut out = String::new();
    let mut escaped = false;
    for ch in line[start..].chars() {
        if escaped {
            out.push(ch);
            escaped = false;
            continue;
        }
        match ch {
            '\\' => escaped = true,
            '"' => return Some(out),
            other => out.push(other),
        }
    }
    None
}

/// Returns the brace-balanced JSON object value stored under `key`, without its key prefix.
fn json_object<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\":{{");
    let start = line.find(&needle)? + needle.len() - 1;
    let bytes = line.as_bytes();
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (i, &byte) in bytes.iter().enumerate().skip(start) {
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(&line[start..=i]);
                }
            }
            _ => {}
        }
    }
    None
}

fn parse_test_binaries(json: &str) -> Result<Vec<TestBinary>> {
    let mut out = Vec::new();
    for line in json.lines() {
        if !line.contains("\"reason\":\"compiler-artifact\"") {
            continue;
        }
        let Some(executable) = json_string(line, "executable") else {
            continue;
        };
        let Some(target) = json_object(line, "target") else {
            continue;
        };
        if !target.contains("\"test\":true") {
            continue;
        }
        // A bin's plain executable is also built (integration tests use it), with target.test=true but
        // profile.test=false. Only artifacts built as test harnesses should run.
        let Some(profile) = json_object(line, "profile") else {
            continue;
        };
        if !profile.contains("\"test\":true") {
            continue;
        }
        let manifest = json_string(line, "manifest_path").ok_or("compiler-artifact without manifest_path")?;
        let manifest = PathBuf::from(manifest);
        let package_dir = manifest.parent().unwrap_or(Path::new("")).to_owned();
        let package = package_dir.file_name().and_then(OsStr::to_str).unwrap_or("");
        let name = json_string(target, "name").unwrap_or_default();
        let ignored = package == "luigi-ffi"
            || (package == "luigi-vmm" && matches!(name.as_str(), "m3_kvm" | "precise_faults_kvm"))
            || (package == "luigi-harness" && matches!(name.as_str(), "m4_system" | "arch_kvm"));
        out.push(TestBinary {
            label: format!("{package}/{name}"),
            package_dir,
            path: PathBuf::from(executable),
            ignored,
        });
    }
    Ok(out)
}

/// `cargo xtask ci`: the checks to run before a push. There is no hosted CI.
fn ci() -> Result {
    let root = workspace_root();
    cargo(&root, ["fmt", "--all", "--check"], &[])?;
    cargo(
        &root,
        [
            "clippy",
            "--workspace",
            "--exclude",
            STUB_CRATE,
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ],
        &[],
    )?;
    cargo(
        &root,
        [
            "clippy",
            "--package",
            STUB_CRATE,
            "--target",
            STUB_TARGET,
            "--",
            "-D",
            "warnings",
        ],
        &[],
    )?;
    cargo(&root, ["test", "--workspace", "--exclude", STUB_CRATE], &[])?;
    build(Profile::Debug)
}

fn generate_header(ffi_crate: &Path, dst: &Path) -> Result {
    let config = cbindgen::Config::from_file(ffi_crate.join("cbindgen.toml"))?;
    let bindings = cbindgen::Builder::new()
        .with_crate(ffi_crate)
        .with_config(config)
        .generate()
        .map_err(|err| format!("cbindgen: {err}"))?;
    create_parent(dst)?;
    bindings.write_to_file(dst);
    Ok(())
}

/// Runs `cargo <args> <extra>` in `dir`, failing if it does not exit successfully.
fn cargo<'a>(dir: &Path, args: impl IntoIterator<Item = &'a str>, extra: &[&str]) -> Result {
    let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut cmd = Command::new(&cargo);
    cmd.current_dir(dir).args(args).args(extra);
    let shown = display_command(&cmd);
    eprintln!("$ {shown}");
    let status = cmd.status().map_err(|err| format!("cannot run `{shown}`: {err}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("`{shown}` failed: {status}"))
    }
}

/// Runs any command, failing if it does not exit successfully.
fn run_tool(cmd: &mut Command) -> Result {
    let shown = display_command(cmd);
    eprintln!("$ {shown}");
    let status = cmd.status().map_err(|err| format!("cannot run `{shown}`: {err}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("`{shown}` failed: {status}"))
    }
}

fn display_command(cmd: &Command) -> String {
    let program = Path::new(cmd.get_program()).file_name().unwrap_or(OsStr::new("cargo"));
    std::iter::once(program)
        .chain(cmd.get_args())
        .map(|s| s.to_string_lossy())
        .collect::<Vec<_>>()
        .join(" ")
}

fn copy(src: &Path, dst: &Path) -> Result {
    create_parent(dst)?;
    fs::copy(src, dst).map_err(|err| format!("cannot copy {} to {}: {err}", src.display(), dst.display()))?;
    Ok(())
}

fn create_parent(path: &Path) -> Result {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|err| format!("cannot create {}: {err}", parent.display()))?;
    }
    Ok(())
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask lives one level below the workspace root")
        .to_owned()
}

/// Cargo's target directory, honouring `CARGO_TARGET_DIR`.
fn target_dir(root: &Path) -> PathBuf {
    match env::var_os("CARGO_TARGET_DIR") {
        Some(dir) => root.join(dir),
        None => root.join("target"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_smp_and_memory() {
        assert_eq!(parse_smp("1").unwrap(), 1);
        assert_eq!(parse_smp("64").unwrap(), 64);
        assert_eq!(parse_memory_mib("512").unwrap(), 512);
        for bad in ["0", "65", "x", ""] {
            assert!(parse_smp(bad).is_err(), "{bad:?}");
        }
        for bad in ["0", "x", ""] {
            assert!(parse_memory_mib(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn finds_test_binaries_in_cargo_json() {
        let json = concat!(
            // Plain bin built so integration tests can invoke it: target.test is true, profile.test false.
            r#"{"reason":"compiler-artifact","manifest_path":"/w/crates/luigi-harness/Cargo.toml","target":{"kind":["bin"],"name":"luigi-harness","test":true},"profile":{"opt_level":"0","debuginfo":2,"test":false},"executable":"/w/target/debug/luigi-harness"}"#,
            "\n",
            // The bin's unit-test harness.
            r#"{"reason":"compiler-artifact","manifest_path":"/w/crates/luigi-harness/Cargo.toml","target":{"kind":["bin"],"name":"luigi-harness","test":true},"profile":{"opt_level":"0","debuginfo":2,"test":true},"executable":"/w/target/debug/deps/luigi_harness-2"}"#,
            "\n",
            // A lib's unit-test harness, plus its non-test rlib artifact with no executable.
            r#"{"reason":"compiler-artifact","manifest_path":"/w/crates/luigi-ir/Cargo.toml","target":{"kind":["lib"],"name":"luigi_ir","test":true},"profile":{"opt_level":"0","debuginfo":2,"test":true},"executable":"/w/target/debug/deps/luigi_ir-3"}"#,
            "\n",
            r#"{"reason":"compiler-artifact","manifest_path":"/w/crates/luigi-ir/Cargo.toml","target":{"kind":["lib"],"name":"luigi_ir","test":true},"profile":{"opt_level":"0","debuginfo":2,"test":false},"executable":null}"#,
            "\n",
            r#"{"reason":"compiler-artifact","manifest_path":"/w/crates/luigi-ffi/Cargo.toml","target":{"kind":["test"],"name":"smp_kvm","test":true},"profile":{"opt_level":"0","debuginfo":2,"test":true},"executable":"/w/target/debug/deps/smp_kvm-1"}"#,
            "\n",
            r#"{"reason":"compiler-artifact","manifest_path":"/w/crates/luigi-vmm/Cargo.toml","target":{"kind":["test"],"name":"m3_kvm","test":true},"profile":{"opt_level":"0","debuginfo":2,"test":true},"executable":"/w/target/debug/deps/m3_kvm-1"}"#,
            "\n",
            r#"{"reason":"compiler-artifact","manifest_path":"/w/crates/luigi-vmm/Cargo.toml","target":{"kind":["example"],"name":"demo","test":false},"profile":{"opt_level":"0","debuginfo":2,"test":false},"executable":"/w/target/debug/examples/demo"}"#,
        );
        let bins = parse_test_binaries(json).unwrap();
        assert_eq!(bins.len(), 4);
        assert_eq!(bins[0].label, "luigi-harness/luigi-harness");
        assert!(!bins[0].ignored);
        assert_eq!(bins[0].package_dir, Path::new("/w/crates/luigi-harness"));
        assert_eq!(bins[0].path, Path::new("/w/target/debug/deps/luigi_harness-2"));
        assert_eq!(bins[1].label, "luigi-ir/luigi_ir");
        assert!(!bins[1].ignored);
        assert_eq!(bins[1].path, Path::new("/w/target/debug/deps/luigi_ir-3"));
        assert_eq!(bins[2].label, "luigi-ffi/smp_kvm");
        assert!(bins[2].ignored);
        assert_eq!(bins[2].package_dir, Path::new("/w/crates/luigi-ffi"));
        assert_eq!(bins[2].path, Path::new("/w/target/debug/deps/smp_kvm-1"));
        assert_eq!(bins[3].label, "luigi-vmm/m3_kvm");
        assert!(bins[3].ignored);
    }
}
