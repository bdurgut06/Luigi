//! Builds `luigi-stub` for `x86_64-unknown-none` so `src/lib.rs` can embed it with `include_bytes!`.
//!
//! Stable Cargo cannot depend on a binary built for another target (artifact dependencies are unstable), so this
//! runs a nested `cargo build`. It uses its own target directory under `OUT_DIR`, so it never waits on the lock of
//! the outer build.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const STUB_TARGET: &str = "x86_64-unknown-none";

/// Crates whose sources determine the generated code, for the persistent-cache build id.
const TRANSLATOR_CRATES: &[&str] = &[
    "luigi-a64",
    "luigi-helpers",
    "luigi-ir",
    "luigi-opt",
    "luigi-x86",
    "luigi-vmm",
    "luigi-mmu",
];

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect_files(&path, out);
            } else if path.is_file() {
                out.push(path);
            }
        }
    }
}

/// 256-bit FNV-1a digest: four lanes with distinct seeds, enough to tell translator builds apart.
fn fnv256(data: &[u8]) -> [u8; 32] {
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    const SEEDS: [u64; 4] = [
        0xcbf2_9ce4_8422_2325,
        0x8422_2325_cbf2_9ce4,
        0x9e37_79b9_7f4a_7c15,
        0xd6e8_feb8_6659_fd93,
    ];
    let mut out = [0u8; 32];
    for (i, &seed) in SEEDS.iter().enumerate() {
        let mut h = seed;
        for &b in data {
            h ^= u64::from(b);
            h = h.wrapping_mul(PRIME);
        }
        out[i * 8..i * 8 + 8].copy_from_slice(&h.to_le_bytes());
    }
    out
}

fn source_build_id(crates: &Path) -> [u8; 32] {
    let mut bytes = Vec::new();
    for name in TRANSLATOR_CRATES {
        let crate_dir = crates.join(name);
        println!("cargo::rerun-if-changed={}", crate_dir.join("src").display());
        println!("cargo::rerun-if-changed={}", crate_dir.join("Cargo.toml").display());
        let mut files = Vec::new();
        collect_files(&crate_dir.join("src"), &mut files);
        if crate_dir.join("build.rs").is_file() {
            files.push(crate_dir.join("build.rs"));
        }
        if crate_dir.join("Cargo.toml").is_file() {
            files.push(crate_dir.join("Cargo.toml"));
        }
        files.sort();
        for file in files {
            let rel = file.strip_prefix(crates).unwrap_or(&file);
            bytes.extend_from_slice(rel.to_string_lossy().as_bytes());
            bytes.push(0);
            if let Ok(contents) = fs::read(&file) {
                bytes.extend_from_slice(&(contents.len() as u64).to_le_bytes());
                bytes.extend_from_slice(&contents);
            }
        }
    }
    fnv256(&bytes)
}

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

    let mut build_id = String::with_capacity(64);
    for b in source_build_id(crates) {
        let _ = write!(&mut build_id, "{b:02x}");
    }
    println!("cargo::rustc-env=LUIGI_BUILD_ID={build_id}");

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
