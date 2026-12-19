//! Host KVM side: VM setup, memslots, vCPU threads, exit handling and stub loading.

/// The in-VM stub (`luigi-stub`) as an ELF64 x86-64 image, built by this crate's build script.
///
/// Embedded so that Luigi ships as a single artifact. Loading it into the VM comes in roadmap M3. The bytes are
/// only byte-aligned: copy them before reading multi-byte fields in place.
pub static STUB_IMAGE: &[u8] = include_bytes!(env!("LUIGI_STUB_IMAGE"));

#[cfg(test)]
mod tests {
    use super::STUB_IMAGE;

    #[test]
    fn stub_image_is_elf64_x86_64() {
        assert!(STUB_IMAGE.len() > 64, "stub image is smaller than an ELF header");
        assert_eq!(&STUB_IMAGE[..4], b"\x7fELF", "magic");
        assert_eq!(STUB_IMAGE[4], 2, "EI_CLASS: ELFCLASS64");
        assert_eq!(STUB_IMAGE[5], 1, "EI_DATA: little-endian");
        let machine = u16::from_le_bytes([STUB_IMAGE[18], STUB_IMAGE[19]]);
        assert_eq!(machine, 62, "e_machine: EM_X86_64");
    }
}
