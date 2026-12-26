//! The vCPU context block that translated code works on (layout: [`luigi_x86::abi::ctx`]).

use std::mem::{offset_of, size_of};
use std::sync::atomic::{AtomicU8, Ordering};

use luigi_ir::{GuestState, PlainSysReg};
use luigi_x86::abi::{self, ctx};

/// 16-byte aligned, because translated code accesses `vregs` with aligned SSE loads and stores.
#[repr(C, align(16))]
#[derive(Debug)]
pub struct Context {
    /// `X0`–`X30`, then `SP`.
    pub regs: [u64; 32],
    pub pc: u64,
    /// N, Z, C, V as [`abi::pack_nzcv`] packs them. Zero is *not* the reset value: the carry is stored inverted.
    pub flags: u16,
    pub _flags_pad: [u8; 2],
    /// Set (from any thread) to make translated code return to the dispatcher at the next block entry.
    pub pending: AtomicU8,
    /// See [`ctx::DSB_WAIT`].
    pub dsb_wait: u8,
    /// See [`ctx::EVENT`].
    pub event: u8,
    _pad: u8,
    pub exit_reason: u32,
    pub exit_imm: u32,
    pub chain_site: u64,
    pub lookup: u64,
    pub epilogue: u64,
    pub soft_tlb: u64,
    pub helper_fn: u64,
    /// Vector/FP registers `V0`–`V31` in little-endian `[lo, hi]` 64-bit halves.
    pub vregs: [[u64; 2]; 32],
    pub fpcr: u32,
    pub fpsr: u32,
    /// Exclusive monitor state (`excl_addr == u64::MAX` means cleared).
    pub excl_addr: u64,
    pub excl_val_lo: u64,
    pub excl_val_hi: u64,
    pub excl_size: u8,
    _excl_pad: [u8; 7],
    /// Old pair returned by `CASP` (`Inst::CasPair`).
    pub cas_old_lo: u64,
    pub cas_old_hi: u64,
    /// Guest address of the page that relocatable code runs from.
    pub pc_page: u64,
    /// Indexed by [`PlainSysReg`].
    pub sys: [u64; PlainSysReg::ALL.len()],
}

impl Default for Context {
    fn default() -> Context {
        Context {
            regs: [0; 32],
            pc: 0,
            flags: abi::pack_nzcv(0),
            _flags_pad: [0; 2],
            pending: AtomicU8::new(0),
            dsb_wait: 0,
            // Set, so that an event lost by a reset or restore cannot be missed: a spurious wakeup is allowed.
            event: 1,
            _pad: 0,
            exit_reason: 0,
            exit_imm: 0,
            chain_site: 0,
            lookup: 0,
            epilogue: 0,
            soft_tlb: 0,
            helper_fn: 0,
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
            pc_page: 0,
            sys: [0; PlainSysReg::ALL.len()],
        }
    }
}

const _: () = {
    assert!(offset_of!(Context, regs) == ctx::REGS as usize);
    assert!(offset_of!(Context, pc) == ctx::PC as usize);
    assert!(offset_of!(Context, flags) == ctx::FLAGS as usize);
    assert!(offset_of!(Context, pending) == ctx::PENDING as usize);
    assert!(offset_of!(Context, dsb_wait) == ctx::DSB_WAIT as usize);
    assert!(offset_of!(Context, event) == ctx::EVENT as usize);
    assert!(offset_of!(Context, exit_reason) == ctx::EXIT_REASON as usize);
    assert!(offset_of!(Context, exit_imm) == ctx::EXIT_IMM as usize);
    assert!(offset_of!(Context, chain_site) == ctx::CHAIN_SITE as usize);
    assert!(offset_of!(Context, lookup) == ctx::LOOKUP as usize);
    assert!(offset_of!(Context, epilogue) == ctx::EPILOGUE as usize);
    assert!(offset_of!(Context, soft_tlb) == ctx::SOFT_TLB as usize);
    assert!(offset_of!(Context, helper_fn) == ctx::HELPER_FN as usize);
    assert!(offset_of!(Context, vregs) == ctx::VREGS as usize);
    assert!(offset_of!(Context, fpcr) == ctx::FPCR as usize);
    assert!(offset_of!(Context, fpsr) == ctx::FPSR as usize);
    assert!(offset_of!(Context, excl_addr) == ctx::EXCL_ADDR as usize);
    assert!(offset_of!(Context, excl_val_lo) == ctx::EXCL_VAL_LO as usize);
    assert!(offset_of!(Context, excl_val_hi) == ctx::EXCL_VAL_HI as usize);
    assert!(offset_of!(Context, excl_size) == ctx::EXCL_SIZE as usize);
    assert!(offset_of!(Context, cas_old_lo) == ctx::CAS_OLD_LO as usize);
    assert!(offset_of!(Context, cas_old_hi) == ctx::CAS_OLD_HI as usize);
    assert!(offset_of!(Context, pc_page) == ctx::PC_PAGE as usize);
    assert!(offset_of!(Context, sys) == ctx::SYS as usize);
    assert!(size_of::<Context>() == ctx::SIZE.next_multiple_of(16));
};

impl Context {
    pub fn new() -> Context {
        Context::default()
    }

    pub fn from_state(state: &GuestState) -> Context {
        let mut c = Context::new();
        c.load(state);
        c
    }

    pub fn load(&mut self, state: &GuestState) {
        self.regs = state.regs;
        self.pc = state.pc;
        self.set_nzcv(state.flags());
        self.vregs = state.vregs;
        self.fpcr = state.fpcr;
        self.fpsr = state.fpsr;
        self.excl_addr = state.excl_addr;
        self.excl_val_lo = state.excl_val_lo;
        self.excl_val_hi = state.excl_val_hi;
        self.excl_size = state.excl_size;
        self.cas_old_lo = state.cas_old_lo;
        self.cas_old_hi = state.cas_old_hi;
        self.sys = state.sys;
    }

    pub fn store(&self, state: &mut GuestState) {
        state.regs = self.regs;
        state.pc = self.pc;
        state.set_flags(self.nzcv());
        state.vregs = self.vregs;
        state.fpcr = self.fpcr;
        state.fpsr = self.fpsr;
        state.excl_addr = self.excl_addr;
        state.excl_val_lo = self.excl_val_lo;
        state.excl_val_hi = self.excl_val_hi;
        state.excl_size = self.excl_size;
        state.cas_old_lo = self.cas_old_lo;
        state.cas_old_hi = self.cas_old_hi;
        state.sys = self.sys;
    }

    pub fn to_state(&self) -> GuestState {
        let mut s = GuestState::default();
        self.store(&mut s);
        s
    }

    /// NZCV as a nibble (N = bit 3).
    pub fn nzcv(&self) -> u8 {
        abi::unpack_nzcv(self.flags)
    }

    pub fn set_nzcv(&mut self, nzcv: u8) {
        self.flags = abi::pack_nzcv(nzcv);
    }

    pub fn request_stop(&self) {
        self.pending.store(1, Ordering::Release);
    }

    pub fn clear_stop(&self) {
        self.pending.store(0, Ordering::Release);
    }
}
