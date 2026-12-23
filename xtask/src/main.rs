//! Build orchestration for Luigi. Run it through the alias: `cargo xtask <command>`.

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

mod alpine;
mod coremark;
mod fuzz_decoder;
mod linux;
mod qemu;
mod vectors;

const USAGE: &str = "\
usage: cargo xtask <command> [options]

commands:
  build [--release]   build the host crates, the stub image and luigi.h
  ci                  run every CI check: fmt, clippy, tests, build
  test --kvm          run host unit tests plus M3/M4/M6 KVM integration tests
  qemu [--release]    build qemu-system-aarch64 with accel/luigi
  linux-boot [--accel <luigi|tcg>]
                      boot unmodified Alpine arm64 Linux (default accel: luigi)
  alpine [--accel <luigi|tcg>] [-c COMMAND]...
                      boot the full Alpine arm64 system into a shell that times each command, or time the
                      given commands and exit (needs curl, bsdtar)
  gen-vectors         regenerate tests/a64/vectors.txt (needs llvm-mc, clang, qemu-aarch64)
  fuzz-decoder [N]    compare the A64 decoder with llvm-mc on N random words (default 200000)
  coremark [--iterations N] [-- HARNESS-OPTIONS]
                      fetch, build and run CoreMark hosted in luigi-harness (needs git, clang, ld.lld);
                      N = 0 (default) runs for at least 10 s, as a valid result needs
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
        "coremark" => coremark::parse(rest).and_then(|args| {
            let root = workspace_root();
            coremark::coremark(&root, &target_dir(&root), args)
        }),
        "qemu" => parse_build(rest).and_then(|profile| {
            let root = workspace_root();
            qemu::qemu(&root, &target_dir(&root), profile)
        }),
        "linux-boot" => parse_linux_boot(rest).and_then(|accel| {
            let root = workspace_root();
            linux::linux_boot(&target_dir(&root), accel)
        }),
        "alpine" => alpine::parse(rest).and_then(|args| {
            let root = workspace_root();
            alpine::alpine(&target_dir(&root), &args)
        }),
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

fn parse_linux_boot(args: &[String]) -> Result<&str> {
    match args {
        [] => Ok("luigi"),
        [flag, value] if flag == "--accel" && matches!(value.as_str(), "luigi" | "tcg") => Ok(value),
        _ => Err("usage: cargo xtask linux-boot [--accel <luigi|tcg>]".into()),
    }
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

/// `cargo xtask test --kvm`: host tests plus every KVM integration suite.
fn test_kvm() -> Result {
    let root = workspace_root();
    cargo(&root, ["test", "--workspace", "--exclude", STUB_CRATE], &[])?;
    cargo(
        &root,
        ["test", "--package", "luigi-vmm", "--test", "m3_kvm", "--", "--ignored"],
        &[],
    )?;
    cargo(
        &root,
        [
            "test",
            "--package",
            "luigi-harness",
            "--test",
            "m4_system",
            "--",
            "--ignored",
        ],
        &[],
    )?;
    cargo(
        &root,
        ["test", "--package", "luigi-ffi", "--tests", "--", "--ignored"],
        &[],
    )
}

/// `cargo xtask ci`: the same checks as `.github/workflows/ci.yml`.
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
