//! Passes `link.ld` to the linker when building `luigi-stub`.

use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("set by Cargo"));
    let ld = manifest_dir.join("link.ld");
    println!("cargo::rerun-if-changed={}", ld.display());
    println!("cargo::rustc-link-arg=-T{}", ld.display());
}
