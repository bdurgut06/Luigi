//! Builds `luigi-stub` for `x86_64-unknown-none` so `src/lib.rs` can embed it with `include_bytes!`.
//!
//! Stable Cargo cannot depend on a binary built for another target (artifact dependencies are unstable), so this
//! runs a nested `cargo build`. It uses its own target directory under `OUT_DIR`, so it never waits on the lock of
//! the outer build.

use std::env;
use std::path::PathBuf;
use std::process::{Command, Stdio};

const STUB_TARGET: &str = "x86_64-unknown-none";

/// Variables the outer Cargo sets for the host build that must not leak into the stub build.
const HOST_ONLY_ENV: &[&str] = &[
    "CARGO_ENCODED_RUSTFLAGS",
    "RUSTFLAGS",
    "CARGO_BUILD_RUSTFLAGS",
    "CARGO_BUILD_TARGET",
    "CARGO_TARGET_DIR",
    // Set by `cargo clippy`; the stub is linted separately (`cargo xtask ci`).
    "RUSTC_WORKSPACE_WRAPPER",
];

fn main() {
    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("set by Cargo"));
    let crates = manifest_dir.parent().expect("luigi-vmm lives in crates/");
    let workspace = crates.parent().expect("crates/ lives in the workspace root");

    for path in [
        crates.join("luigi-stub"),
        crates.join("luigi-mmu"),
        crates.join("luigi-helpers"),
        workspace.join("Cargo.toml"),
        workspace.join("Cargo.lock"),
    ] {
        println!("cargo::rerun-if-changed={}", path.display());
    }

    let release = env::var("PROFILE").as_deref() == Ok("release");
    let target_dir = PathBuf::from(env::var_os("OUT_DIR").expect("set by Cargo")).join("stub-target");

    let mut cmd = Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    cmd.current_dir(workspace)
        .args([
            "build",
            "--package",
            "luigi-stub",
            "--target",
            STUB_TARGET,
            "--target-dir",
        ])
        .arg(&target_dir)
        // Cargo reads this script's stdout for directives: keep the nested build's output off it.
        .stdout(Stdio::from(std::io::stderr()));
    if release {
        cmd.arg("--release");
    }
    // The stub uses the large code model, and link-time optimization cannot combine it with the prebuilt `core`.
    cmd.args(["--config", "profile.release.lto=\"off\""]);
    for var in HOST_ONLY_ENV {
        cmd.env_remove(var);
    }

    let status = cmd.status().expect("cannot run cargo to build luigi-stub");
    assert!(status.success(), "building luigi-stub failed: {status}");

    let image = target_dir
        .join(STUB_TARGET)
        .join(if release { "release" } else { "debug" })
        .join("luigi-stub");
    println!("cargo::rustc-env=LUIGI_STUB_IMAGE={}", image.display());
}
