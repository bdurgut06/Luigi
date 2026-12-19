//! Stable C ABI used by QEMU's `accel/luigi` (`libluigi.so` / `libluigi.a`).
//!
//! The header `luigi.h` is generated from this crate by `cargo xtask build`. No Rust types or panics cross this
//! boundary.

/// Version of the C ABI described by `luigi.h`. Bump it on every incompatible change.
pub const LUIGI_ABI_VERSION: u32 = 0;

/// Returns the ABI version this library was built with.
///
/// QEMU compares it with the `LUIGI_ABI_VERSION` of the header it was compiled against.
#[unsafe(no_mangle)]
pub extern "C" fn luigi_abi_version() -> u32 {
    LUIGI_ABI_VERSION
}
