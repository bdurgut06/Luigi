//! The arm64 guest CPU state that IR instructions read and write.

/// Integer guest state. `#[repr(C)]` because translated code addresses it through the vCPU context block; the
/// `*_OFFSET` constants give its layout.
#[repr(C)]
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct GuestState {
    /// `X0`–`X30` at indices 0–30, the current `SP` at index 31 (see [`crate::GuestReg::index`]).
    pub regs: [u64; 32],
    pub pc: u64,
    /// NZCV in the `NZCV` system register layout: N = bit 31, Z = 30, C = 29, V = 28; other bits are zero.
    pub nzcv: u64,
}

impl GuestState {
    pub const REGS_OFFSET: usize = 0;
    pub const PC_OFFSET: usize = 256;
    pub const NZCV_OFFSET: usize = 264;
    pub const SIZE: usize = 272;

    /// Offset of register `index` (0–31) in the struct.
    pub const fn reg_offset(index: usize) -> usize {
        Self::REGS_OFFSET + index * 8
    }

    /// The 4-bit NZCV value (N = bit 3).
    pub const fn flags(&self) -> u8 {
        ((self.nzcv >> 28) & 0xF) as u8
    }

    pub const fn set_flags(&mut self, nzcv: u8) {
        self.nzcv = ((nzcv & 0xF) as u64) << 28;
    }
}

const _: () = {
    assert!(core::mem::offset_of!(GuestState, regs) == GuestState::REGS_OFFSET);
    assert!(core::mem::offset_of!(GuestState, pc) == GuestState::PC_OFFSET);
    assert!(core::mem::offset_of!(GuestState, nzcv) == GuestState::NZCV_OFFSET);
    assert!(core::mem::size_of::<GuestState>() == GuestState::SIZE);
};
