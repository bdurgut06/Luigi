//! The contract between generated code and the runtime that runs it (`luigi-jit` in hosted mode, `luigi-stub`
//! inside the VM later).
//!
//! - `r15` points to the vCPU **context block** (layout below) for the whole time translated code runs.
//! - `rsp` points to a frame of [`FRAME_SLOTS`] 8-byte spill slots (`[rsp + 8 * n]`), set up by the entry
//!   trampoline. Translated code never pushes, pops or calls.
//! - Guest memory is addressed through `GS`: `gs:[guest address]`. In hosted mode the address is also truncated
//!   to 32 bits with the `0x67` address-size prefix, so it always lands in a 4 GiB reservation.
//! - Translated code leaves by storing an exit reason (and details) in the context block and jumping to the
//!   address in `ctx.epilogue`.
//! - `rax`, `rcx`, `rdx` and `r11` are scratch registers; the rest of the allocatable registers are only live
//!   inside a region. Callee-saved registers are saved by the trampoline, not by translated code.

/// Offsets into the context block.
pub mod ctx {
    use luigi_ir::GuestReg;

    /// `X0`–`X30` and `SP` (index 31), 8 bytes each.
    pub const REGS: i32 = 0;
    pub const PC: i32 = 256;
    /// NZCV as a 16-bit word ([`super::pack_nzcv`]): what `lahf; seto al` leaves in `ax` after an x86 subtraction.
    pub const FLAGS: i32 = 264;
    /// Non-zero when the runtime wants translated code to stop at the next block entry.
    pub const PENDING: i32 = 268;
    /// Set to 1 by the runtime when this vCPU has asked others for invalidations that its next `DSB` must wait for. That
    /// `DSB` ([`luigi_ir::FenceKind::Dsb`]) changes it to 2 and sets `PENDING`, and the dispatcher then waits.
    pub const DSB_WAIT: i32 = 269;
    /// The event register (one byte), used with a single vCPU: `SEV`, `SEVL` and exception return set it, and `WFE`
    /// consumes it.
    pub const EVENT: i32 = 270;
    /// One of [`super::exit`].
    pub const EXIT_REASON: i32 = 272;
    /// Immediate of an exception exit; for [`super::exit::CHAIN`], flags about the target.
    pub const EXIT_IMM: i32 = 276;
    /// For [`super::exit::CHAIN`]: host address of the `rel32` field of the `jmp` to patch.
    pub const CHAIN_SITE: i32 = 280;
    /// Address of the indirect-branch lookup table ([`super::LOOKUP_ENTRIES`] entries of [`super::LookupEntry`]).
    pub const LOOKUP: i32 = 288;
    /// Address translated code jumps to when it exits.
    pub const EPILOGUE: i32 = 296;
    /// Base VA of the per-vCPU `LDTR`/`STTR` software TLB (supervisor-only, `U=0`).
    pub const SOFT_TLB: i32 = 304;
    /// Address of the helper-dispatch trampoline (`rax = (id<<32)|imm, rcx = arg0, rdx = arg1 -> rax`).
    pub const HELPER_FN: i32 = 312;
    /// Vector/FP registers `V0`–`V31` (16 bytes each, `[lo, hi]`, 16-byte aligned).
    pub const VREGS: i32 = 320;
    pub const FPCR: i32 = 832;
    pub const FPSR: i32 = 836;
    /// Exclusive monitor state (`EXCL_ADDR == u64::MAX` means cleared).
    pub const EXCL_ADDR: i32 = 840;
    pub const EXCL_VAL_LO: i32 = 848;
    pub const EXCL_VAL_HI: i32 = 856;
    pub const EXCL_SIZE: i32 = 864;
    /// Old pair returned by `CASP` (`Inst::CasPair`).
    pub const CAS_OLD_LO: i32 = 872;
    pub const CAS_OLD_HI: i32 = 880;
    /// Guest address of the page that a relocatable region runs from. The dispatcher sets it before entering
    /// translated code, and relocatable regions update it when they leave their page.
    pub const PC_PAGE: i32 = 888;
    /// System registers without side effects, indexed by [`luigi_ir::PlainSysReg`], 8 bytes each.
    pub const SYS: i32 = 896;
    pub const SIZE: usize = 976;

    pub const fn reg(reg: GuestReg) -> i32 {
        match reg {
            GuestReg::X(n) => REGS + 8 * n as i32,
            GuestReg::Sp => REGS + 8 * 31,
            GuestReg::Sys(r) => SYS + 8 * r as i32,
        }
    }

    pub const fn vreg_half(index: u8, hi: bool) -> i32 {
        VREGS + 16 * index as i32 + if hi { 8 } else { 0 }
    }
}

pub use luigi_helpers::flags::{PACKED_FLAGS, PACKED_N, PACKED_NOT_C, PACKED_V, PACKED_Z, pack_nzcv, unpack_nzcv};

/// Exit reasons (`ctx.exit_reason`).
pub mod exit {
    /// An unchained direct exit: `ctx.pc` is the target, `ctx.chain_site` the jump to patch,
    /// `ctx.exit_imm` a combination of [`CHAIN_CROSS_PAGE`] and [`CHAIN_USER_DIRECT`].
    pub const CHAIN: u32 = 1;
    /// The target is on a different 4 KiB page than the region entry.
    pub const CHAIN_CROSS_PAGE: i32 = 1;
    /// The block uses the direct form of the user view, and may only be linked to blocks that do too.
    pub const CHAIN_USER_DIRECT: i32 = 2;
    /// An indirect branch missed the lookup table: `ctx.pc` is the target.
    pub const INDIRECT: u32 = 2;
    /// `exit_exception`: bits 15:8 hold the [`luigi_ir::ExceptionKind`] index, `ctx.pc` the instruction,
    /// `ctx.exit_imm` its immediate.
    pub const EXCEPTION: u32 = 3;
    /// `ctx.pending` was set at a block entry: `ctx.pc` is that block.
    pub const PENDING: u32 = 4;
    /// Reserved for soft-TLB exits.
    pub const SOFT_TLB_MISS: u32 = 5;
}

/// Spill slots in the frame.
pub const FRAME_SLOTS: usize = 256;

/// Number of lookup-table entries (a power of two). Index: `(pc >> 2) & (LOOKUP_ENTRIES - 1)`.
pub const LOOKUP_ENTRIES: usize = 1 << 15;

/// Entries of the software TLB, 16 bytes each; the same as `luigi_mmu::proto::SOFT_TLB_ENTRIES`.
pub const SOFT_TLB_ENTRIES: usize = 1024;

/// One lookup-table entry: a guest PC and the host address of its translation. Empty entries hold
/// [`EMPTY_PC`], which no guest PC can equal (it is not 4-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LookupEntry {
    pub pc: u64,
    pub host: u64,
}

pub const EMPTY_PC: u64 = u64::MAX;
