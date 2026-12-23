//! The arm64 guest CPU state that IR instructions read and write.

use crate::types::{GuestReg, PlainSysReg};

/// Full arm64 guest CPU state. `#[repr(C)]` because translated code addresses it through the vCPU context
/// block; the `*_OFFSET` constants give its layout.
#[repr(C)]
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GuestState {
    /// `X0`–`X30` at indices 0–30, the current `SP` at index 31.
    pub regs: [u64; 32],
    pub pc: u64,
    /// NZCV in the `NZCV` system register layout: N = bit 31, Z = bit 30, C = bit 29, V = bit 28; other bits are zero.
    pub nzcv: u64,
    /// Vector/FP registers `V0`–`V31` in little-endian `[lo, hi]` 64-bit halves.
    pub vregs: [[u64; 2]; 32],
    pub fpcr: u32,
    pub fpsr: u32,
    /// Exclusive monitor state (`excl_addr == u64::MAX` means cleared).
    pub excl_addr: u64,
    pub excl_val_lo: u64,
    pub excl_val_hi: u64,
    pub excl_size: u8,
    pub _excl_pad: [u8; 7],
    /// Old pair returned by `CASP` (`Inst::CasPair`).
    pub cas_old_lo: u64,
    pub cas_old_hi: u64,
    /// Indexed by [`PlainSysReg`].
    pub sys: [u64; PlainSysReg::ALL.len()],
}

impl Default for GuestState {
    fn default() -> GuestState {
        GuestState {
            regs: [0; 32],
            pc: 0,
            nzcv: 0,
            vregs: [[0; 2]; 32],
            fpcr: 0,
            fpsr: 0,
            excl_addr: u64::MAX,
            excl_val_lo: 0,
            excl_val_hi: 0,
            excl_size: 0,
            _excl_pad: [0; 7],
            cas_old_lo: 0,
            cas_old_hi: 0,
            sys: [0; PlainSysReg::ALL.len()],
        }
    }
}

impl GuestState {
    pub fn reg(&self, reg: GuestReg) -> u64 {
        match reg {
            GuestReg::X(n) => self.regs[n as usize],
            GuestReg::Sp => self.regs[31],
            GuestReg::Sys(r) => self.sys[r as usize],
        }
    }

    pub fn set_reg(&mut self, reg: GuestReg, value: u64) {
        match reg {
            GuestReg::X(n) => self.regs[n as usize] = value,
            GuestReg::Sp => self.regs[31] = value,
            GuestReg::Sys(r) => self.sys[r as usize] = value,
        }
    }

    pub const REGS_OFFSET: usize = 0;
    pub const PC_OFFSET: usize = 256;
    pub const NZCV_OFFSET: usize = 264;
    pub const VREGS_OFFSET: usize = 272;
    pub const FPCR_OFFSET: usize = 784;
    pub const FPSR_OFFSET: usize = 788;
    pub const EXCL_ADDR_OFFSET: usize = 792;
    pub const EXCL_VAL_LO_OFFSET: usize = 800;
    pub const EXCL_VAL_HI_OFFSET: usize = 808;
    pub const EXCL_SIZE_OFFSET: usize = 816;
    pub const CAS_OLD_LO_OFFSET: usize = 824;
    pub const CAS_OLD_HI_OFFSET: usize = 832;
    pub const SYS_OFFSET: usize = 840;
    pub const SIZE: usize = 904;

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
    assert!(core::mem::offset_of!(GuestState, vregs) == GuestState::VREGS_OFFSET);
    assert!(core::mem::offset_of!(GuestState, fpcr) == GuestState::FPCR_OFFSET);
    assert!(core::mem::offset_of!(GuestState, fpsr) == GuestState::FPSR_OFFSET);
    assert!(core::mem::offset_of!(GuestState, excl_addr) == GuestState::EXCL_ADDR_OFFSET);
    assert!(core::mem::offset_of!(GuestState, excl_val_lo) == GuestState::EXCL_VAL_LO_OFFSET);
    assert!(core::mem::offset_of!(GuestState, excl_val_hi) == GuestState::EXCL_VAL_HI_OFFSET);
    assert!(core::mem::offset_of!(GuestState, excl_size) == GuestState::EXCL_SIZE_OFFSET);
    assert!(core::mem::offset_of!(GuestState, cas_old_lo) == GuestState::CAS_OLD_LO_OFFSET);
    assert!(core::mem::offset_of!(GuestState, cas_old_hi) == GuestState::CAS_OLD_HI_OFFSET);
    assert!(core::mem::offset_of!(GuestState, sys) == GuestState::SYS_OFFSET);
    assert!(core::mem::size_of::<GuestState>() == GuestState::SIZE);
};
