//! The format in which translated code keeps the condition flags in the vCPU context.

/// Bits of the packed flags word at `Context::flags`. Other bits have no meaning.
pub const PACKED_V: u16 = 1;
/// The *inverse* of arm64 C: x86 `CF` after a subtraction is a borrow.
pub const PACKED_NOT_C: u16 = 1 << 8;
pub const PACKED_Z: u16 = 1 << 14;
pub const PACKED_N: u16 = 1 << 15;
/// The meaningful bits, in the order of the NZCV nibble (`pext`/`pdep` convert, apart from the inverted C).
pub const PACKED_FLAGS: u16 = PACKED_N | PACKED_Z | PACKED_NOT_C | PACKED_V;

/// Packs an NZCV nibble (N = bit 3) for `Context::flags`.
pub const fn pack_nzcv(nzcv: u8) -> u16 {
    let n = nzcv as u16;
    (n >> 3 & 1) << 15 | (n >> 2 & 1) << 14 | (!n >> 1 & 1) << 8 | n & 1
}

/// Inverse of [`pack_nzcv`].
pub const fn unpack_nzcv(packed: u16) -> u8 {
    ((packed >> 15) << 3 | (packed >> 14 & 1) << 2 | (!packed >> 8 & 1) << 1 | packed & 1) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_and_unpack_are_inverse_and_ignore_other_bits() {
        for nzcv in 0..16u8 {
            let packed = pack_nzcv(nzcv);
            assert_eq!(packed & !PACKED_FLAGS, 0);
            assert_eq!(unpack_nzcv(packed), nzcv);
            assert_eq!(unpack_nzcv(packed | !PACKED_FLAGS), nzcv);
        }
        assert_eq!(pack_nzcv(0b1000), PACKED_N | PACKED_NOT_C);
        assert_eq!(pack_nzcv(0b0110), PACKED_Z);
        assert_eq!(pack_nzcv(0b0011), PACKED_V);
    }
}
