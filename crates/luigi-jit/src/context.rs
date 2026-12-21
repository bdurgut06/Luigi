//! The vCPU context block that translated code works on (layout: [`luigi_x86::abi::ctx`]).

use std::mem::{offset_of, size_of};
use std::sync::atomic::{AtomicU8, Ordering};

use luigi_ir::GuestState;
use luigi_x86::abi::ctx;

#[repr(C)]
#[derive(Debug, Default)]
pub struct Context {
    /// `X0`–`X30`, then `SP`.
    pub regs: [u64; 32],
    pub pc: u64,
    /// N, Z, C, V: one byte each, 0 or 1.
    pub flags: [u8; 4],
    /// Set (from any thread) to make translated code return to the dispatcher at the next block entry.
    pub pending: AtomicU8,
    _pad: [u8; 3],
    pub exit_reason: u32,
    pub exit_imm: u32,
    pub chain_site: u64,
    pub lookup: u64,
    pub epilogue: u64,
    pub soft_tlb: u64,
}

const _: () = {
    assert!(offset_of!(Context, regs) == ctx::REGS as usize);
    assert!(offset_of!(Context, pc) == ctx::PC as usize);
    assert!(offset_of!(Context, flags) == ctx::FLAG_N as usize);
    assert!(ctx::FLAG_V == ctx::FLAG_N + 3);
    assert!(offset_of!(Context, pending) == ctx::PENDING as usize);
    assert!(offset_of!(Context, exit_reason) == ctx::EXIT_REASON as usize);
    assert!(offset_of!(Context, exit_imm) == ctx::EXIT_IMM as usize);
    assert!(offset_of!(Context, chain_site) == ctx::CHAIN_SITE as usize);
    assert!(offset_of!(Context, lookup) == ctx::LOOKUP as usize);
    assert!(offset_of!(Context, epilogue) == ctx::EPILOGUE as usize);
    assert!(offset_of!(Context, soft_tlb) == ctx::SOFT_TLB as usize);
    assert!(size_of::<Context>() == ctx::SIZE);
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
    }

    pub fn store(&self, state: &mut GuestState) {
        state.regs = self.regs;
        state.pc = self.pc;
        state.set_flags(self.nzcv());
    }

    pub fn to_state(&self) -> GuestState {
        let mut s = GuestState::default();
        self.store(&mut s);
        s
    }

    /// NZCV as a nibble (N = bit 3).
    pub fn nzcv(&self) -> u8 {
        self.flags.iter().fold(0, |acc, &f| acc << 1 | (f & 1))
    }

    pub fn set_nzcv(&mut self, nzcv: u8) {
        for (i, f) in self.flags.iter_mut().enumerate() {
            *f = (nzcv >> (3 - i)) & 1;
        }
    }

    pub fn request_stop(&self) {
        self.pending.store(1, Ordering::Release);
    }

    pub fn clear_stop(&self) {
        self.pending.store(0, Ordering::Release);
    }
}
