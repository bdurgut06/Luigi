//! Inline SSE/AVX2/AVX-512 code for the helper calls that crypto and memory code is made of: AES, SHA-1, SHA-256,
//! `PMULL`, CRC32, and the AdvSIMD logic, compare, add, shift, byte-reverse, `EXT`, `ZIP`, `TBL`, multiply and
//! narrowing instructions between them.
//!
//! `luigi-helpers` stays the reference for the semantics, and runs whatever [`Emitter::inline_helper`] declines.
//! Inlining matters most at EL0, where each helper call is a software interrupt.
//!
//! Legacy SSE encodings are used when the host has no AVX2 (so generated code never depends on `XCR0`); the v3
//! tier uses VEX.128 three-operand forms, and the v4 tier uses EVEX.128 with all 32 vector registers and opmasks.

use luigi_helpers::HelperId;

use super::*;
use crate::asm::{Evex, Kreg, Sse, SseImm, SseShift, Xmm, XmmRm};

/// Implicit operand of `sha256rnds2`; never holds a cached value.
const XMM0: Xmm = Xmm(0);

/// `pshufd` immediates.
const SWAP_PAIRS: u8 = 0b10_11_00_01;
const REVERSE: u8 = 0b00_01_10_11;
const HIGH_HALF: u8 = 0b11_10_11_10;

/// The CRC-32 polynomial (bit-reflected) with its `x^32` term: a 33-bit value with bit 0 set.
const CRC32_POLY: u64 = 0xEDB8_8320 << 1 | 1;

/// The carry-less inverse of `p` modulo `x^64`: `clmul(p, inverse) & u64::MAX == 1`.
const fn clmul_inverse(p: u64) -> u64 {
    assert!(p & 1 == 1);
    let mut inverse = 0;
    let mut product = 0;
    let mut i = 0;
    while i < 64 {
        if (product >> i) & 1 != (i == 0) as u64 {
            inverse |= 1 << i;
            product ^= p << i;
        }
        i += 1;
    }
    inverse
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Held {
    /// The guest register `V<n>`.
    Vreg(u8),
    Const(u128),
}

/// What the host SSE registers hold at this point of a block.
///
/// Guest registers are written through to the context block, so dropping an entry is always correct, and faults
/// and exits find the current values there.
pub(super) struct XmmCache {
    held: [Option<Held>; 16],
    /// The instruction (`now`) that last used each register.
    used: [u32; 16],
    now: u32,
    /// Guest registers written as 64-bit halves in this block. The host cannot forward two stores to one 16-byte
    /// load, so these are also loaded in halves.
    split: u32,
}

impl XmmCache {
    pub(super) fn new() -> XmmCache {
        XmmCache {
            held: [None; 16],
            used: [0; 16],
            now: 0,
            split: 0,
        }
    }

    fn find(&mut self, what: Held) -> Option<Xmm> {
        let i = self.held.iter().position(|&h| h == Some(what))?;
        self.used[i] = self.now;
        Some(Xmm(i as u8))
    }

    fn forget(&mut self, reg: u8) {
        for h in &mut self.held {
            if *h == Some(Held::Vreg(reg)) {
                *h = None;
            }
        }
    }

    /// Notes a write of half of `V<reg>` to the context block.
    pub(super) fn half_written(&mut self, reg: u8) {
        self.forget(reg);
        self.split |= 1 << reg;
    }

    /// Marks a new guest instruction, so registers used for it stay protected.
    pub(super) fn tick(&mut self) {
        self.now += 1;
    }

    /// Lets the current instruction take `x` again.
    pub(super) fn release(&mut self, x: Xmm) {
        self.used[x.0 as usize] = 0;
    }

    /// A register the current instruction may overwrite: an empty one, or the least recently used.
    pub(super) fn take(&mut self) -> Xmm {
        let i = (1..16)
            .filter(|&i| self.used[i] != self.now)
            .min_by_key(|&i| (self.held[i].is_some(), self.used[i]))
            .expect("one guest instruction uses only a few registers");
        self.held[i] = None;
        self.used[i] = self.now;
        Xmm(i as u8)
    }
}

/// What a multiplication does with the destination register.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Accumulate {
    No,
    Add,
    Subtract,
}

/// `pshufd` immediate that moves the two 32-bit elements a widening instruction reads (the upper ones if `Q` is
/// set) to the even lanes.
const fn long_lanes(insn: u32) -> u8 {
    if insn >> 30 & 1 != 0 {
        0b11_11_10_10
    } else {
        0b01_01_00_00
    }
}

const fn field(insn: u32, lsb: u32) -> u8 {
    (insn >> lsb & 31) as u8
}

/// `pshufb` mask that reverses the `elem`-byte elements in each `container`-byte group.
fn reverse_mask(container: usize, elem: usize) -> u128 {
    let mut mask = [0u8; 16];
    for (i, m) in mask.iter_mut().enumerate() {
        let (group, at) = (i / container * container, i % container);
        *m = (group + container - elem - at / elem * elem + at % elem) as u8;
    }
    u128::from_le_bytes(mask)
}

impl Emitter<'_> {
    /// Emits inline code for a helper call. Returns `false`, having emitted nothing, if there is none for it.
    pub(super) fn inline_helper(&mut self, v: Value, id: u16, imm: u32, arg0: Value, arg1: Value) -> bool {
        self.xmm.tick();
        let host = self.cfg.host;
        let done = match HelperId::from_u16(id) {
            Some(id) if fp::is_vector_fp16(id, imm) => false,
            Some(HelperId::Crc32) => return self.crc32(v, imm, arg0, arg1),
            Some(HelperId::Aes) if host.aes => self.aes(imm),
            Some(HelperId::Sha1) => self.sha1(imm),
            Some(HelperId::Sha256) if host.sha => self.sha256(imm),
            Some(HelperId::SimdThreeSame) => self.three_same(imm),
            Some(HelperId::SimdThreeDiff) => self.three_diff(imm),
            Some(HelperId::SimdIndexed) => self.multiply_long_indexed(imm),
            Some(HelperId::SimdTwoRegMisc) => self.reverse(imm) || self.xtn(imm) || self.two_reg_misc(imm),
            Some(HelperId::SimdAcrossLanes) => self.across_lanes(imm),
            Some(HelperId::SimdExt) => self.vector_ext(imm),
            Some(HelperId::SimdTbl) => self.table(imm),
            Some(HelperId::SimdPermute) => self.permute(imm),
            Some(HelperId::SimdShiftImm) => self.shift_imm(imm, false),
            Some(HelperId::SimdScalarPairwise) => self.addp_scalar(imm),
            Some(HelperId::SimdScalarShiftImm) => self.shift_imm(imm, true),
            _ => false,
        };
        // These helpers return 0, which the lifter does not use.
        if done && !self.sel.users.of(v).is_empty() {
            let d = self.dst(v);
            self.a.mov_imm(d, 0, false);
            self.finish(v, d);
        }
        done
    }

    // ---- Encoding selection and vector helpers -----------------------------------------------------------

    /// VEX.128 encodes every instruction that has one; only instructions without a VEX form use EVEX.
    fn use_vex(&self) -> bool {
        self.cfg.host.avx2
    }

    fn vmov(&mut self, dst: Xmm, src: Xmm) {
        if dst == src {
            return;
        }
        if self.use_vex() {
            self.a.vex_unary(Sse::Movdqa, dst, src);
        } else {
            self.a.sse(Sse::Movdqa, dst, src);
        }
    }

    fn v_load(&mut self, dst: Xmm, mem: Mem) {
        if self.use_vex() {
            self.a.vex_unary(Sse::Movdqa, dst, mem);
        } else {
            self.a.sse(Sse::Movdqa, dst, mem);
        }
    }

    fn v_store(&mut self, mem: Mem, src: Xmm) {
        if self.use_vex() {
            self.a.vex_movdqa_store(mem, src);
        } else {
            self.a.movdqa_store(mem, src);
        }
    }

    fn v_movq(&mut self, dst: Xmm, src: impl Into<XmmRm>) {
        let src = src.into();
        if self.use_vex() {
            self.a.vex_movq(dst, src);
        } else {
            self.a.sse(Sse::Movq, dst, src);
        }
    }

    fn v_movq_gpr(&mut self, dst: Xmm, src: Reg) {
        if self.use_vex() {
            self.a.vex_movq_gpr(dst, src);
        } else {
            self.a.mov_to_xmm(Size::Q, dst, src);
        }
    }

    fn v_movd_gpr(&mut self, dst: Xmm, src: Reg) {
        if self.use_vex() {
            self.a.vex_movd_gpr(dst, src);
        } else {
            self.a.mov_to_xmm(Size::D, dst, src);
        }
    }

    fn v_pextrq_high(&mut self, dst: Reg, src: Xmm) {
        if self.use_vex() {
            self.a.vex_pextrq_high(dst, src);
        } else {
            self.a.pextrq_high(dst, src);
        }
    }

    /// `dst = op(dst, src)` for a two-operand SSE instruction.
    fn v_sse(&mut self, op: Sse, dst: Xmm, src: impl Into<XmmRm>) {
        let src = src.into();
        if self.use_vex() {
            self.a.vex_sse(op, dst, dst, src);
        } else {
            self.a.sse(op, dst, src);
        }
    }

    /// `dst = op(src)` for a unary SSE instruction or copy.
    fn v_unary(&mut self, op: Sse, dst: Xmm, src: impl Into<XmmRm>) {
        let src = src.into();
        if self.use_vex() {
            self.a.vex_unary(op, dst, src);
        } else {
            self.a.sse(op, dst, src);
        }
    }

    /// `dst = op(a, b)` without modifying `a` or `b`.
    fn v_combine(&mut self, op: Sse, dst: Xmm, a: Xmm, b: impl Into<XmmRm>) {
        let b = b.into();
        if self.use_vex() {
            self.a.vex_sse(op, dst, a, b);
        } else {
            if dst != a {
                self.a.sse(Sse::Movdqa, dst, a);
            }
            self.a.sse(op, dst, b);
        }
    }

    fn v_pshufd(&mut self, dst: Xmm, src: impl Into<XmmRm>, imm: u8) {
        let src = src.into();
        if self.use_vex() {
            self.a.vex_pshufd(dst, src, imm);
        } else {
            self.a.sse_imm(SseImm::Pshufd, dst, src, imm);
        }
    }

    /// `palignr`: `dst = (high:low) >> 8 * imm`.
    fn v_palignr(&mut self, dst: Xmm, high: Xmm, low: impl Into<XmmRm>, imm: u8) {
        let low = low.into();
        if self.use_vex() {
            self.a.vex_palignr(dst, high, low, imm);
        } else {
            if dst != high {
                self.a.sse(Sse::Movdqa, dst, high);
            }
            self.a.sse_imm(SseImm::Palignr, dst, low, imm);
        }
    }

    /// `pclmulqdq`: `dst = clmul(high, low, imm)`.
    fn v_pclmul(&mut self, dst: Xmm, high: Xmm, low: impl Into<XmmRm>, imm: u8) {
        let low = low.into();
        if dst != high {
            self.a.sse(Sse::Movdqa, dst, high);
        }
        self.a.sse_imm(SseImm::Pclmulqdq, dst, low, imm);
    }

    /// `dst = shift(src, imm)` (in place when `dst == src`).
    fn v_shift_to(&mut self, op: SseShift, dst: Xmm, src: Xmm, imm: u8) {
        if self.use_vex() {
            self.a.vex_shift_imm(op, dst, src, imm);
        } else {
            if dst != src {
                self.vmov(dst, src);
            }
            self.a.sse_shift(op, dst, imm);
        }
    }

    fn v_shift(&mut self, op: SseShift, x: Xmm, imm: u8) {
        self.v_shift_to(op, x, x, imm);
    }

    // ---- Register cache ---------------------------------------------------------------------------------

    pub(super) fn load_vreg(&mut self, x: Xmm, reg: u8) {
        let lo = ctx_mem(ctx::vreg_half(reg, false));
        if self.xmm.split & 1 << reg != 0 {
            self.v_movq(x, lo);
            self.v_movq(XMM0, ctx_mem(ctx::vreg_half(reg, true)));
            self.v_combine(Sse::Punpcklqdq, x, x, XMM0);
        } else {
            self.v_load(x, lo);
        }
    }

    /// `V<reg>` in a register that must not be modified.
    pub(super) fn vreg(&mut self, reg: u8) -> Xmm {
        if let Some(x) = self.xmm.find(Held::Vreg(reg)) {
            return x;
        }
        let x = self.xmm.take();
        self.load_vreg(x, reg);
        self.xmm.held[x.0 as usize] = Some(Held::Vreg(reg));
        x
    }

    /// `V<reg>` in a register the current instruction may modify.
    pub(super) fn vreg_copy(&mut self, reg: u8) -> Xmm {
        let held = self.xmm.find(Held::Vreg(reg));
        let x = self.xmm.take();
        match held {
            Some(h) => self.vmov(x, h),
            None => self.load_vreg(x, reg),
        }
        x
    }

    /// A constant, in a register that must not be modified. Overwrites `rax` and `xmm0`.
    pub(super) fn vconst(&mut self, value: u128) -> Xmm {
        if let Some(x) = self.xmm.find(Held::Const(value)) {
            return x;
        }
        let x = self.xmm.take();
        let (lo, hi) = (value as u64, (value >> 64) as u64);
        if value == 0 {
            self.v_sse(Sse::Pxor, x, x);
        } else {
            self.a.mov_imm(Reg::RAX, lo, false);
            self.v_movq_gpr(x, Reg::RAX);
            if hi == lo {
                self.v_combine(Sse::Punpcklqdq, x, x, x);
            } else {
                self.a.mov_imm(Reg::RAX, hi, false);
                self.v_movq_gpr(XMM0, Reg::RAX);
                self.v_combine(Sse::Punpcklqdq, x, x, XMM0);
            }
        }
        self.xmm.held[x.0 as usize] = Some(Held::Const(value));
        x
    }

    /// Writes `x`, which came from [`Self::vreg_copy`] or [`XmmCache::take`], to `V<reg>`.
    pub(super) fn set_vreg(&mut self, reg: u8, x: Xmm) {
        self.v_store(ctx_mem(ctx::vreg_half(reg, false)), x);
        self.xmm.forget(reg);
        self.xmm.held[x.0 as usize] = Some(Held::Vreg(reg));
        self.xmm.split &= !(1 << reg);
    }

    /// Like [`Self::set_vreg`], for an instruction that clears the high half unless its `Q` bit is set.
    pub(super) fn set_vreg_q(&mut self, insn: u32, x: Xmm) {
        if insn >> 30 & 1 == 0 {
            self.v_movq(x, x);
        }
        self.set_vreg(field(insn, 0), x);
    }

    // ---- Crypto -----------------------------------------------------------------------------------------

    /// If the next instruction is `AESMC`/`AESIMC` (`op`) from `V<reg>` to itself, marks it as already emitted.
    fn fuse_mix_columns(&mut self, reg: u8, op: u32) -> bool {
        let next = self
            .rest
            .iter()
            .find(|v| !matches!(self.sel.kind[v.index()], Kind::Folded | Kind::Const(_)));
        let Some(&next) = next else { return false };
        let want = reg as u32 | (reg as u32) << 5 | op << 10;
        let fuse = matches!(*self.r.inst(next), Inst::CallHelper { id, imm, .. }
            if id == HelperId::Aes as u16 && imm == want)
            && self.sel.users.of(next).is_empty();
        if fuse {
            self.fused = Some(next);
        }
        fuse
    }

    fn aes(&mut self, imm: u32) -> bool {
        let (rd, rn, op) = (field(imm, 0), field(imm, 5), imm >> 10 & 0xF);
        let zero = self.vconst(0);
        let x = match op {
            // The Arm instructions xor the round key first, the x86 ones last. So the key goes in by hand, and the
            // x86 instruction gets a zero key.
            0 | 1 => {
                let x = self.vreg_copy(rd);
                let key = self.vreg(rn);
                self.v_sse(Sse::Pxor, x, key);
                let round = match (op, self.fuse_mix_columns(rd, op + 2)) {
                    (0, true) => Sse::Aesenc,
                    (0, false) => Sse::Aesenclast,
                    (_, true) => Sse::Aesdec,
                    (_, false) => Sse::Aesdeclast,
                };
                self.a.sse(round, x, zero);
                x
            }
            2 => {
                // aesdeclast undoes the ShiftRows and SubBytes of aesenc, which leaves MixColumns.
                let x = self.vreg_copy(rn);
                self.a.sse(Sse::Aesdeclast, x, zero);
                self.a.sse(Sse::Aesenc, x, zero);
                x
            }
            _ => {
                let n = self.vreg(rn);
                let x = self.xmm.take();
                self.a.sse(Sse::Aesimc, x, n);
                x
            }
        };
        self.set_vreg(rd, x);
        true
    }

    fn sha1(&mut self, imm: u32) -> bool {
        let (rd, rn, rm, op) = (field(imm, 0), field(imm, 5), field(imm, 10), imm >> 15 & 0xF);
        match op {
            // SHA1C, SHA1P, SHA1M. The host has the lanes in reverse order, wants E added to the first schedule
            // word, and adds the round constant that the guest has already added.
            0..=2 => {
                if !self.cfg.host.sha {
                    return false;
                }
                const K: [u32; 3] = [0x5A82_7999, 0x6ED9_EBA1, 0x8F1B_BCDC];
                let k = K[op as usize] as u128;
                let k = self.vconst(k | k << 32 | k << 64 | k << 96);
                let (abcd, e, w) = (self.vreg(rd), self.vreg(rn), self.vreg(rm));
                let (x, first, words) = (self.xmm.take(), self.xmm.take(), self.xmm.take());
                self.v_pshufd(words, w, REVERSE);
                self.v_sse(Sse::Psubd, words, k);
                self.vmov(first, e);
                self.v_shift(SseShift::Pslldq, first, 12);
                self.v_sse(Sse::Paddd, words, first);
                self.v_pshufd(x, abcd, REVERSE);
                self.a.sse_imm(SseImm::Sha1rnds4, x, words, op as u8);
                self.v_pshufd(x, x, REVERSE);
                self.set_vreg(rd, x);
            }
            // SHA1SU0
            3 => {
                let (d, n, w) = (self.vreg(rd), self.vreg(rn), self.vreg(rm));
                let x = self.xmm.take();
                self.vmov(x, n);
                self.v_palignr(x, x, d, 8);
                self.v_sse(Sse::Pxor, x, d);
                self.v_sse(Sse::Pxor, x, w);
                self.set_vreg(rd, x);
            }
            // SHA1H
            4 => {
                let x = self.xmm.take();
                self.a.load(Size::D, Reg::RAX, ctx_mem(ctx::vreg_half(rn, false)));
                self.a.shift_ri(ShiftOp::Rol, Size::D, Reg::RAX, 30);
                self.v_movd_gpr(x, Reg::RAX);
                self.set_vreg(rd, x);
            }
            // SHA1SU1: rol(d ^ n >> 32, 1), where the last lane also takes in the first result, rotated again.
            _ => {
                let x = self.vreg_copy(rn);
                let d = self.vreg(rd);
                self.v_shift(SseShift::Psrldq, x, 4);
                self.v_sse(Sse::Pxor, x, d);
                self.rol1_lanes(x);
                let y = self.xmm.take();
                self.vmov(y, x);
                self.v_shift(SseShift::Pslldq, y, 12);
                self.rol1_lanes(y);
                self.v_sse(Sse::Pxor, x, y);
                self.set_vreg(rd, x);
            }
        }
        true
    }

    /// Rotates each 32-bit lane left by one.
    fn rol1_lanes(&mut self, x: Xmm) {
        if self.cfg.host.avx512 {
            self.a.vprol_imm(false, true, x, x, 1);
            return;
        }
        let t = self.xmm.take();
        self.vmov(t, x);
        self.v_shift(SseShift::Psrld, t, 31);
        self.v_shift(SseShift::Pslld, x, 1);
        self.v_sse(Sse::Por, x, t);
    }

    fn sha256(&mut self, imm: u32) -> bool {
        let (rd, rn, rm, op) = (field(imm, 0), field(imm, 5), field(imm, 10), imm >> 15 & 0xF);
        match op {
            // SHA256H and SHA256H2 do the same four rounds and return ABCD or EFGH. The host has the state as
            // (from lane 0) FEBA and HGDC, and after two rounds the old FEBA is the new HGDC.
            0 | 1 => {
                let (abcd, efgh) = if op == 0 { (rd, rn) } else { (rn, rd) };
                let (abcd, efgh, w) = (self.vreg(abcd), self.vreg(efgh), self.vreg(rm));
                let (feba, hgdc) = (self.xmm.take(), self.xmm.take());
                self.vmov(feba, efgh);
                self.vmov(hgdc, efgh);
                self.v_sse(Sse::Punpcklqdq, feba, abcd);
                self.v_sse(Sse::Punpckhqdq, hgdc, abcd);
                self.v_pshufd(feba, feba, SWAP_PAIRS);
                self.v_pshufd(hgdc, hgdc, SWAP_PAIRS);
                self.vmov(XMM0, w);
                self.a.sse(Sse::Sha256rnds2, hgdc, feba);
                self.v_pshufd(XMM0, w, HIGH_HALF);
                self.a.sse(Sse::Sha256rnds2, feba, hgdc);
                // `feba` now holds the state after four rounds, `hgdc` its other half.
                let half = if op == 0 { Sse::Punpckhqdq } else { Sse::Punpcklqdq };
                self.v_sse(half, feba, hgdc);
                self.v_pshufd(feba, feba, SWAP_PAIRS);
                self.set_vreg(rd, feba);
            }
            // SHA256SU0
            2 => {
                let x = self.vreg_copy(rd);
                let n = self.vreg(rn);
                self.a.sse(Sse::Sha256msg1, x, n);
                self.set_vreg(rd, x);
            }
            // SHA256SU1
            _ => {
                let x = self.vreg_copy(rm);
                let (d, n, m) = (self.vreg(rd), self.vreg(rn), self.vreg(rm));
                self.v_palignr(x, x, n, 4);
                self.v_sse(Sse::Paddd, x, d);
                self.a.sse(Sse::Sha256msg2, x, m);
                self.set_vreg(rd, x);
            }
        }
        true
    }

    /// `PMULL`/`PMULL2` of 64-bit elements.
    fn pmull(&mut self, insn: u32) -> bool {
        if !self.cfg.host.pclmulqdq || insn & 0xBFE0_FC00 != 0x0EE0_E000 {
            return false;
        }
        let x = self.vreg_copy(field(insn, 5));
        let m = self.vreg(field(insn, 16));
        let halves = if insn >> 30 & 1 != 0 { 0x11 } else { 0x00 };
        self.v_pclmul(x, x, m, halves);
        self.set_vreg(field(insn, 0), x);
        true
    }

    fn crc32(&mut self, v: Value, imm: u32, acc: Value, data: Value) -> bool {
        let castagnoli = imm & 4 != 0;
        if !castagnoli && !self.cfg.host.pclmulqdq {
            return false;
        }
        self.move_into(Reg::RCX, acc);
        self.move_into(Reg::RDX, data);
        let size = [Size::B, Size::W, Size::D, Size::Q][(imm & 3) as usize];
        if castagnoli {
            self.a.mov_rr(Size::D, Reg::RAX, Reg::RCX);
            self.a.crc32c(size, Reg::RAX, Reg::RDX);
        } else {
            // One step of the bitwise algorithm clears bit 0 by adding the polynomial, then shifts right. All
            // `bits` steps together add the multiple `q * poly` that clears the low `bits` bits of `acc ^ data`,
            // so `q = (acc ^ data) * poly^-1 mod x^bits`.
            let bits = 8 * size.bytes() as u8;
            let k = self.vconst(clmul_inverse(CRC32_POLY) as u128 | (CRC32_POLY as u128) << 64);
            match size {
                Size::B | Size::W => self.a.movzx(Size::D, size, Reg::RDX, Rm::Reg(Reg::RDX)),
                Size::D => self.a.mov_rr(Size::D, Reg::RDX, Reg::RDX),
                Size::Q => {}
            }
            self.a.mov_rr(Size::D, Reg::RAX, Reg::RCX);
            self.a.alu_rr(Alu::Xor, Size::Q, Reg::RAX, Reg::RDX);
            let x = self.xmm.take();
            self.v_movq_gpr(x, Reg::RAX);
            self.v_pclmul(x, x, k, 0x00);
            if bits < 64 {
                // Drops the bits of `q` above `bits` and leaves `q * poly >> bits` in the high half below.
                self.v_shift(SseShift::Psllq, x, 64 - bits);
            }
            self.v_pclmul(x, x, k, 0x10);
            if bits < 32 {
                self.v_pextrq_high(Reg::RCX, x);
                self.a.shift_ri(ShiftOp::Shr, Size::D, Reg::RAX, bits);
                self.a.alu_rr(Alu::Xor, Size::D, Reg::RAX, Reg::RCX);
            } else {
                self.v_pextrq_high(Reg::RAX, x);
            }
        }
        let d = self.dst(v);
        if d != Reg::RAX {
            self.a.mov_rr(Size::Q, d, Reg::RAX);
        }
        self.finish(v, d);
        true
    }

    // ---- AdvSIMD ----------------------------------------------------------------------------------------

    /// The bitwise instructions, and vector `ADD` and `SUB`.
    fn three_same(&mut self, insn: u32) -> bool {
        let (rd, rn, rm) = (field(insn, 0), field(insn, 5), field(insn, 16));
        let u = insn >> 29 & 1 != 0;
        let size = insn >> 22 & 3;
        if insn & 0x00E0_FC00 == 0x0080_9400 {
            return self.dot_vector(insn);
        }
        let x = match (insn >> 11 & 31, u, size) {
            // ORR of a register with itself is MOV.
            (0b00011, false, 2) if rn == rm => self.vreg_copy(rn),
            (0b00011, false, 0) => self.combine(Sse::Pand, rn, rm),
            (0b00011, false, 1) => self.combine(Sse::Pandn, rm, rn), // BIC
            (0b00011, false, 2) => self.combine(Sse::Por, rn, rm),
            (0b00011, false, 3) => {
                // ORN
                let (n, m) = (self.vreg(rn), self.vreg(rm));
                let x = self.xmm.take();
                self.v_sse(Sse::Pcmpeqd, x, x);
                self.v_sse(Sse::Pxor, x, m);
                self.v_sse(Sse::Por, x, n);
                x
            }
            (0b00011, true, 0) => self.combine(Sse::Pxor, rn, rm),
            (0b00011, true, _) => {
                // BSL: m ^ ((n ^ m) & d); BIT: d ^ ((n ^ d) & m); BIF: d ^ ((n ^ d) & !m)
                let (base, mask) = if size == 1 { (rm, rd) } else { (rd, rm) };
                let (base, mask) = (self.vreg(base), self.vreg(mask));
                let mut x = self.vreg_copy(rn);
                self.v_sse(Sse::Pxor, x, base);
                if size == 3 {
                    let not_masked = self.xmm.take();
                    self.vmov(not_masked, mask);
                    self.v_sse(Sse::Pandn, not_masked, x);
                    x = not_masked;
                } else {
                    self.v_sse(Sse::Pand, x, mask);
                }
                self.v_sse(Sse::Pxor, x, base);
                x
            }
            (0b10000, false, _) => {
                let op = [Sse::Paddb, Sse::Paddw, Sse::Paddd, Sse::Paddq][size as usize];
                self.combine(op, rn, rm)
            }
            (0b10000, true, _) => {
                let op = [Sse::Psubb, Sse::Psubw, Sse::Psubd, Sse::Psubq][size as usize];
                self.combine(op, rn, rm)
            }
            // Compare instructions.
            (0b00110 | 0b00111 | 0b10001, _, _) => self.compare_three(insn, insn >> 11 & 31, u, size),
            // MUL, MLA and MLS.
            (0b10011 | 0b10010, _, _) => match self.multiply_three(insn, insn >> 11 & 31, u, size) {
                Some(x) => x,
                None => return false,
            },
            // Pairwise SMAXP/UMAXP/SMINP/UMINP.
            (0b10100 | 0b10101, _, _) => match self.pairwise_minmax(insn, u, size, insn >> 11 & 31 == 0b10100) {
                Some(x) => x,
                None => return false,
            },
            // SSHL / USHL variable shifts.
            (0b01000, _, _) => {
                if !self.variable_shift(insn, !u, size) {
                    return false;
                }
                return true;
            }
            // ADDP of bytes has no host instruction.
            (0b10111, false, 1..) => {
                if size == 3 {
                    let x = self.combine(Sse::Punpcklqdq, rn, rm);
                    let y = self.combine(Sse::Punpckhqdq, rn, rm);
                    self.v_sse(Sse::Paddq, x, y);
                    x
                } else {
                    let op = if size == 1 { Sse::Phaddw } else { Sse::Phaddd };
                    if insn >> 30 & 1 != 0 {
                        let x = self.vreg_copy(rn);
                        let m = self.vreg(rm);
                        self.a.sse(op, x, m);
                        x
                    } else {
                        let x = self.combine(Sse::Punpcklqdq, rn, rm);
                        self.a.sse(op, x, x);
                        x
                    }
                }
            }
            _ => return false,
        };
        self.set_vreg_q(insn, x);
        true
    }

    /// Scalar `ADDP Dd, Vn.2D`.
    fn addp_scalar(&mut self, insn: u32) -> bool {
        if insn & 0xFFFF_FC00 != 0x5EF1_B800 {
            return false;
        }
        let n = self.vreg(field(insn, 5));
        let x = self.xmm.take();
        self.v_pshufd(x, n, HIGH_HALF);
        self.v_sse(Sse::Paddq, x, n);
        self.v_movq(x, x);
        self.set_vreg(field(insn, 0), x);
        true
    }

    fn three_diff(&mut self, insn: u32) -> bool {
        if self.pmull(insn) {
            return true;
        }
        let kind = match insn >> 12 & 15 {
            0b1000 => Accumulate::Add,
            0b1010 => Accumulate::Subtract,
            0b1100 => Accumulate::No,
            _ => return false,
        };
        // 32-bit elements, vector form.
        if insn >> 22 & 3 != 2 || insn >> 28 & 1 != 0 {
            return false;
        }
        let m = self.vreg(field(insn, 16));
        let y = self.xmm.take();
        self.v_pshufd(y, m, long_lanes(insn));
        self.multiply_long(insn, kind, y);
        true
    }

    /// The by-element forms of [`Self::three_diff`]'s multiplications, and `SDOT`/`UDOT` by element.
    fn multiply_long_indexed(&mut self, insn: u32) -> bool {
        if insn >> 12 & 15 == 0b1110 && insn >> 22 & 3 == 2 {
            return self.dot_indexed(insn);
        }
        let kind = match insn >> 12 & 15 {
            0b0010 => Accumulate::Add,
            0b0110 => Accumulate::Subtract,
            0b1010 => Accumulate::No,
            _ => return false,
        };
        if insn >> 22 & 3 != 2 {
            return false;
        }
        let index = (insn >> 11 & 1) << 1 | insn >> 21 & 1;
        let m = self.vreg(field(insn, 16));
        let y = self.xmm.take();
        self.v_pshufd(y, m, (index * 0b01_01_01_01) as u8);
        self.multiply_long(insn, kind, y);
        true
    }

    /// `SDOT`/`UDOT` (vector): four bytes per 32-bit lane accumulate with wrap-around.
    fn dot_vector(&mut self, insn: u32) -> bool {
        if insn & 0x00E0_FC00 != 0x0080_9400 {
            return false;
        }
        let m = self.vreg(field(insn, 16));
        self.dot_product(insn, m);
        true
    }

    /// `SDOT`/`UDOT` (by element): the indexed 32-bit group of `Vm`, replicated across all lanes.
    fn dot_indexed(&mut self, insn: u32) -> bool {
        if insn >> 22 & 3 != 2 || insn >> 12 & 15 != 0b1110 {
            return false;
        }
        let index = ((insn >> 11 & 1) << 1) | (insn >> 21 & 1);
        let src = self.vreg(field(insn, 16));
        let m = self.xmm.take();
        self.v_pshufd(m, src, (index * 0b01_01_01_01) as u8);
        self.dot_product(insn, m);
        true
    }

    /// Widens the bytes to 16 bits and uses `vpmaddwd`: unlike `vpmaddubsw` (which saturates and multiplies
    /// unsigned by signed), zero- or sign-extended bytes fit without overflow.
    fn dot_product(&mut self, insn: u32, m: Xmm) {
        let n = self.vreg(field(insn, 5));
        let extend = if insn >> 29 & 1 != 0 {
            Sse::Pmovzxbw
        } else {
            Sse::Pmovsxbw
        };
        let lo = self.xmm.take();
        self.v_unary(extend, lo, n);
        let ml = self.xmm.take();
        self.v_unary(extend, ml, m);
        self.v_sse(Sse::Pmaddwd, lo, ml);
        self.v_sse(Sse::Phaddd, lo, lo);
        let nhi = self.v_shift_from(SseShift::Psrldq, n, 8);
        self.v_unary(extend, nhi, nhi);
        let mh = self.v_shift_from(SseShift::Psrldq, m, 8);
        self.v_unary(extend, mh, mh);
        self.v_sse(Sse::Pmaddwd, nhi, mh);
        self.v_sse(Sse::Phaddd, nhi, nhi);
        self.v_sse(Sse::Punpcklqdq, lo, nhi);
        let d = self.vreg(field(insn, 0));
        self.v_sse(Sse::Paddd, lo, d);
        self.set_vreg_q(insn, lo);
    }

    /// `[SU]MULL`, `[SU]MLAL` and `[SU]MLSL` of 32-bit elements. `y` has the second factors in its even lanes and
    /// is overwritten.
    fn multiply_long(&mut self, insn: u32, kind: Accumulate, y: Xmm) {
        let rd = field(insn, 0);
        let n = self.vreg(field(insn, 5));
        let x = self.xmm.take();
        self.v_pshufd(x, n, long_lanes(insn));
        let unsigned = insn >> 29 & 1 != 0;
        self.v_sse(if unsigned { Sse::Pmuludq } else { Sse::Pmuldq }, x, y);
        let x = match kind {
            Accumulate::No => x,
            Accumulate::Add => {
                let d = self.vreg(rd);
                self.v_sse(Sse::Paddq, x, d);
                x
            }
            Accumulate::Subtract => {
                let d = self.vreg_copy(rd);
                self.v_sse(Sse::Psubq, d, x);
                d
            }
        };
        self.set_vreg(rd, x);
    }

    fn xtn(&mut self, insn: u32) -> bool {
        let size = insn >> 22 & 3;
        if insn >> 12 & 31 != 0b10010 || insn >> 29 & 1 != 0 || size == 3 {
            return false;
        }
        let x = self.vreg_copy(field(insn, 5));
        self.narrow(insn, 1 << size, x);
        true
    }

    /// Writes the low halves of `x`'s elements, `elem` bytes each, to the low half of `Vd` (clearing the rest), or
    /// to its high half (keeping the rest) if `Q` is set.
    fn narrow(&mut self, insn: u32, elem: usize, x: Xmm) {
        if elem == 4 {
            self.v_pshufd(x, x, 0b10_00_10_00);
        } else {
            let mut mask = [0u8; 16];
            for (i, m) in mask.iter_mut().enumerate() {
                let i = i % 8;
                *m = (i / elem * 2 * elem + i % elem) as u8;
            }
            let mask = self.vconst(u128::from_le_bytes(mask));
            self.v_sse(Sse::Pshufb, x, mask);
        }
        let rd = field(insn, 0);
        if insn >> 30 & 1 != 0 {
            let d = self.vreg_copy(rd);
            self.v_sse(Sse::Punpcklqdq, d, x);
            self.set_vreg(rd, d);
        } else {
            self.v_movq(x, x);
            self.set_vreg(rd, x);
        }
    }

    /// `op(V<a>, V<b>)` in a new register.
    fn combine(&mut self, op: Sse, a: u8, b: u8) -> Xmm {
        let x = self.vreg_copy(a);
        let b: XmmRm = self.vreg(b).into();
        self.v_sse(op, x, b);
        x
    }

    /// `REV16`, `REV32`, `REV64`.
    fn reverse(&mut self, insn: u32) -> bool {
        let container = match (insn >> 12 & 31, insn >> 29 & 1) {
            (0, 0) => 8,
            (0, 1) => 4,
            (1, 0) => 2,
            _ => return false,
        };
        let elem = 1usize << (insn >> 22 & 3);
        if elem >= container {
            return false;
        }
        let mask = self.vconst(reverse_mask(container, elem));
        let x = self.vreg_copy(field(insn, 5));
        self.v_sse(Sse::Pshufb, x, mask);
        self.set_vreg_q(insn, x);
        true
    }

    fn vector_ext(&mut self, insn: u32) -> bool {
        let (rn, rm, first) = (field(insn, 5), field(insn, 16), (insn >> 11 & 15) as u8);
        let x = if insn >> 30 & 1 != 0 {
            let x = self.vreg_copy(rm);
            let n = self.vreg(rn);
            self.v_palignr(x, x, n, first);
            x
        } else {
            let x = self.combine(Sse::Punpcklqdq, rn, rm);
            self.v_shift(SseShift::Psrldq, x, first);
            x
        };
        self.set_vreg_q(insn, x);
        true
    }

    /// `TBL`/`TBX` with a one- or two-register table.
    fn table(&mut self, insn: u32) -> bool {
        let len = (insn >> 13 & 3) as u8 + 1;
        let tbx = insn >> 12 & 1 != 0;
        if len == 2 && self.cfg.host.avx512 && self.cfg.host.avx512_vbmi {
            return self.table2(insn, tbx);
        }
        if len != 1 || tbx {
            return false;
        }
        // The guest gives 0 for an index above 15, `pshufb` for one with bit 7 set.
        let bias = self.vconst(u128::from_le_bytes([0x70; 16]));
        let index = self.vreg_copy(field(insn, 16));
        self.v_sse(Sse::Paddusb, index, bias);
        let x = self.vreg_copy(field(insn, 5));
        self.v_sse(Sse::Pshufb, x, index);
        self.set_vreg_q(insn, x);
        true
    }

    /// `ZIP`, and `UZP` and `TRN` of 64-bit elements, which do the same as `ZIP`.
    fn permute(&mut self, insn: u32) -> bool {
        let q = insn >> 30 & 1 != 0;
        let size = insn >> 22 & 3;
        let (second, zip) = (insn >> 14 & 1 != 0, insn >> 12 & 3 == 3);
        // Without `Q`, ZIP2 reads the middle of the register.
        if !(zip || size == 3) || (second && !q) {
            return false;
        }
        let op = if second {
            [Sse::Punpckhbw, Sse::Punpckhwd, Sse::Punpckhdq, Sse::Punpckhqdq]
        } else {
            [Sse::Punpcklbw, Sse::Punpcklwd, Sse::Punpckldq, Sse::Punpcklqdq]
        };
        let x = self.combine(op[size as usize], field(insn, 5), field(insn, 16));
        self.set_vreg_q(insn, x);
        true
    }

    /// `SHRN`, `SSHLL` and `USHLL`.
    fn shift_long_or_narrow(&mut self, insn: u32) -> bool {
        let immh_immb = (insn >> 16 & 0x7F) as u8;
        // The narrow element width, the shifts of wide elements, and the sign- and zero-extensions.
        let (bits, left, right, extend) = match immh_immb {
            64.. | 0..8 => return false,
            32.. => (32, SseShift::Psllq, SseShift::Psrlq, [Sse::Pmovsxdq, Sse::Pmovzxdq]),
            16.. => (16, SseShift::Pslld, SseShift::Psrld, [Sse::Pmovsxwd, Sse::Pmovzxwd]),
            8.. => (8, SseShift::Psllw, SseShift::Psrlw, [Sse::Pmovsxbw, Sse::Pmovzxbw]),
        };
        let rn = field(insn, 5);
        let unsigned = insn >> 29 & 1;
        match (insn >> 11 & 31, unsigned) {
            (0b10000, 0) => {
                let x = self.vreg_copy(rn);
                self.v_shift(right, x, 2 * bits - immh_immb);
                self.narrow(insn, bits as usize / 8, x);
            }
            (0b10100, _) => {
                let n = self.vreg(rn);
                let x = self.xmm.take();
                let mut source = n;
                if insn >> 30 & 1 != 0 {
                    self.v_pshufd(x, n, HIGH_HALF);
                    source = x;
                }
                self.v_unary(extend[unsigned as usize], x, source);
                if immh_immb != bits {
                    self.v_shift(left, x, immh_immb - bits);
                }
                self.set_vreg(field(insn, 0), x);
            }
            _ => return false,
        }
        true
    }

    /// `SHL`, `USHR`, `SLI` and `SRI` of 16-, 32- and 64-bit elements, `SHRN`, `SSHLL` and `USHLL`.
    fn shift_imm(&mut self, insn: u32, scalar: bool) -> bool {
        if !scalar && self.shift_long_or_narrow(insn) {
            return true;
        }
        let immh_immb = (insn >> 16 & 0x7F) as u8;
        let (bits, left, right) = match immh_immb {
            64.. => (64, SseShift::Psllq, SseShift::Psrlq),
            32.. => (32, SseShift::Pslld, SseShift::Psrld),
            16.. => (16, SseShift::Psllw, SseShift::Psrlw),
            _ => return false,
        };
        let (rd, rn) = (field(insn, 0), field(insn, 5));
        // A host shift by the whole element width gives 0, like the guest's.
        let (left_by, right_by) = (immh_immb - bits, (2 * bits as u16 - immh_immb as u16) as u8);
        let x = match (insn >> 11 & 31, insn >> 29 & 1) {
            (0b00000, uflag) => {
                let x = self.vreg_copy(rn);
                if uflag == 1 {
                    self.v_shift(right, x, right_by);
                } else if !self.signed_shift_right_imm(x, bits as u32, right_by) {
                    return false;
                }
                x
            }
            (0b00010, uflag) => {
                let x = self.vreg_copy(rn);
                if uflag == 1 {
                    self.v_shift(right, x, right_by);
                } else if !self.signed_shift_right_imm(x, bits as u32, right_by) {
                    return false;
                }
                let add = match bits {
                    16 => Sse::Paddw,
                    32 => Sse::Paddd,
                    _ => Sse::Paddq,
                };
                let d = self.vreg(rd);
                self.v_sse(add, x, d);
                x
            }
            (0b01010, 0) => {
                let x = self.vreg_copy(rn);
                self.v_shift(left, x, left_by);
                x
            }
            // SLI and SRI keep the bits of the destination that the shift would fill with zeros.
            (op @ (0b01010 | 0b01000), 1) => {
                let (x, kept) = (self.vreg_copy(rn), self.vreg_copy(rd));
                if op == 0b01010 {
                    self.v_shift(left, x, left_by);
                    self.v_shift(left, kept, bits - left_by);
                    self.v_shift(right, kept, bits - left_by);
                } else {
                    self.v_shift(right, x, right_by);
                    self.v_shift(right, kept, bits - right_by);
                    self.v_shift(left, kept, bits - right_by);
                }
                self.v_sse(Sse::Por, x, kept);
                x
            }
            _ => return false,
        };
        if scalar {
            self.v_movq(x, x);
            self.set_vreg(rd, x);
        } else {
            self.set_vreg_q(insn, x);
        }
        true
    }
}

/// `value` repeated in every `esize`-bit lane of a 128-bit vector.
fn lane_const(esize: u32, value: u128) -> u128 {
    let mask = if esize >= 128 { u128::MAX } else { (1u128 << esize) - 1 };
    let v = value & mask;
    let mut out = 0u128;
    let mut shift = 0;
    while shift < 128 {
        out |= v << shift;
        shift += esize;
    }
    out
}

impl Emitter<'_> {
    /// `dst = shift(n, imm)` where `dst` and `n` may differ.
    fn v_shift_from(&mut self, op: SseShift, src: Xmm, imm: u8) -> Xmm {
        let x = self.xmm.take();
        self.v_shift_to(op, x, src, imm);
        x
    }

    /// Reduces `x` lane-wise with `op` by shifting right `start`, `start/2`, ... bytes down to `min` bytes.
    fn reduce_lanes(&mut self, x: Xmm, start: u8, min: u8, op: Sse) {
        if start < min {
            return;
        }
        let mut shift = start;
        loop {
            let t = self.xmm.take();
            self.v_shift_to(SseShift::Psrldq, t, x, shift);
            self.v_sse(op, x, t);
            if shift <= min {
                break;
            }
            shift /= 2;
        }
    }

    /// Keeps only the low `esize`-bit lane of `x` and clears the rest.
    fn scalar_mask(&mut self, x: Xmm, esize: u32) {
        let mask = if esize >= 64 {
            u64::MAX as u128
        } else {
            (1u128 << esize) - 1
        };
        let m = self.vconst(mask);
        self.v_sse(Sse::Pand, x, m);
    }

    fn addlp(&mut self, insn: u32, unsigned: bool, accumulate: bool) -> bool {
        let size = insn >> 22 & 3;
        let n = field(insn, 5);
        let rd = field(insn, 0);
        if size == 3 {
            return false;
        }
        let n = self.vreg(n);
        let out = match size {
            0 => {
                if unsigned {
                    let ones = self.vconst(lane_const(8, 1));
                    let x = self.xmm.take();
                    self.v_combine(Sse::Pmaddubsw, x, n, ones);
                    x
                } else {
                    let a = self.xmm.take();
                    self.v_unary(Sse::Pmovsxbw, a, n);
                    let s = self.v_shift_from(SseShift::Psrldq, n, 8);
                    let b = self.xmm.take();
                    self.v_unary(Sse::Pmovsxbw, b, s);
                    self.a.sse(Sse::Phaddw, a, b);
                    a
                }
            }
            1 => {
                if !unsigned {
                    let ones = self.vconst(lane_const(16, 1));
                    let x = self.xmm.take();
                    self.v_combine(Sse::Pmaddwd, x, n, ones);
                    x
                } else {
                    let a = self.xmm.take();
                    self.v_unary(Sse::Pmovzxwd, a, n);
                    let s = self.v_shift_from(SseShift::Psrldq, n, 8);
                    let b = self.xmm.take();
                    self.v_unary(Sse::Pmovzxwd, b, s);
                    self.a.sse(Sse::Phaddd, a, b);
                    a
                }
            }
            _ => {
                let widen = if unsigned { Sse::Pmovzxdq } else { Sse::Pmovsxdq };
                let a = self.xmm.take();
                self.v_unary(widen, a, n);
                let s = self.v_shift_from(SseShift::Psrldq, n, 8);
                let b = self.xmm.take();
                self.v_unary(widen, b, s);
                for v in [a, b] {
                    let sw = self.xmm.take();
                    self.v_pshufd(sw, v, 0x4E);
                    self.v_sse(Sse::Paddq, v, sw);
                }
                let x = self.xmm.take();
                self.v_combine(Sse::Punpcklqdq, x, a, b);
                x
            }
        };
        let x = out;
        if accumulate {
            let d = self.vreg(rd);
            let add = if size == 0 {
                Sse::Paddw
            } else if size == 1 {
                Sse::Paddd
            } else {
                Sse::Paddq
            };
            self.v_sse(add, x, d);
        }
        self.set_vreg_q(insn, x);
        true
    }

    fn shll(&mut self, insn: u32, size: u32) -> bool {
        let q = insn >> 30 & 1 != 0;
        let n = self.vreg(field(insn, 5));
        let src = if q {
            self.v_shift_from(SseShift::Psrldq, n, 8)
        } else {
            n
        };
        let x = self.xmm.take();
        match size {
            0 => {
                self.v_unary(Sse::Pmovzxbw, x, src);
                self.v_shift(SseShift::Psllw, x, 8);
            }
            1 => {
                self.v_unary(Sse::Pmovzxwd, x, src);
                self.v_shift(SseShift::Pslld, x, 16);
            }
            2 => {
                self.v_unary(Sse::Pmovzxdq, x, src);
                self.v_shift(SseShift::Psllq, x, 32);
            }
            _ => return false,
        }
        self.set_vreg(field(insn, 0), x);
        true
    }

    fn two_reg_misc(&mut self, insn: u32) -> bool {
        let u = insn >> 29 & 1 != 0;
        let size = insn >> 22 & 3;
        let opcode = insn >> 12 & 31;
        let rn = field(insn, 5);
        match (u, opcode) {
            // CNT: popcount of each byte.
            (false, 0b00101) if size == 0 => {
                let n = self.vreg(rn);
                let x = self.xmm.take();
                if self.cfg.host.avx512 && self.cfg.host.avx512_bitalg {
                    self.a.evex_unary(Evex::Vpopcntb, x, n, None, false);
                } else {
                    const LUT: [u8; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];
                    let lut = self.vconst(u128::from_le_bytes(LUT));
                    let mask0f = self.vconst(lane_const(8, 0x0f));
                    let lo = self.xmm.take();
                    self.v_combine(Sse::Pand, lo, n, mask0f);
                    let hi = self.v_shift_from(SseShift::Psrlw, n, 4);
                    self.v_sse(Sse::Pand, hi, mask0f);
                    self.v_combine(Sse::Pshufb, x, lut, lo);
                    // `lo` is dead after the first lookup, so reuse it for the second.
                    self.v_combine(Sse::Pshufb, lo, lut, hi);
                    self.v_sse(Sse::Paddb, x, lo);
                }
                self.set_vreg_q(insn, x);
                true
            }
            // ABS.
            (false, 0b01011) => {
                let n = self.vreg(rn);
                let x = self.xmm.take();
                match size {
                    0 => self.v_unary(Sse::Pabsb, x, n),
                    1 => self.v_unary(Sse::Pabsw, x, n),
                    2 => self.v_unary(Sse::Pabsd, x, n),
                    _ => {
                        if self.cfg.host.avx512 {
                            self.a.evex_unary(Evex::Vpabsq, x, n, None, false);
                        } else if self.cfg.host.avx2 {
                            let zero = self.vconst(0);
                            let mask = self.xmm.take();
                            self.v_combine(Sse::Pcmpgtq, mask, zero, n);
                            self.vmov(x, n);
                            self.v_sse(Sse::Pxor, x, mask);
                            self.v_sse(Sse::Psubq, x, mask);
                        } else {
                            return false;
                        }
                    }
                }
                self.set_vreg_q(insn, x);
                true
            }
            // NEG.
            (true, 0b01011) => {
                let n = self.vreg(rn);
                let zero = self.vconst(0);
                let x = self.xmm.take();
                let op = [Sse::Psubb, Sse::Psubw, Sse::Psubd, Sse::Psubq][size as usize];
                self.v_combine(op, x, zero, n);
                self.set_vreg_q(insn, x);
                true
            }
            // SADDLP / UADDLP.
            (u, 0b00010) if size <= 2 => self.addlp(insn, u, false),
            // SADALP / UADALP.
            (u, 0b00110) if size <= 2 => self.addlp(insn, u, true),
            // SHLL / SHLL2.
            (true, 0b10011) if size <= 2 => self.shll(insn, size),
            _ => false,
        }
    }

    fn across_lanes(&mut self, insn: u32) -> bool {
        let q = insn >> 30 & 1 != 0;
        let u = insn >> 29 & 1 != 0;
        let size = insn >> 22 & 3;
        let opcode = insn >> 12 & 31;
        let rn = field(insn, 5);
        let rd = field(insn, 0);
        if size == 3 {
            return false;
        }
        let esize = 8u32 << size;
        let min_b = (esize / 8) as u8;
        let n = self.vreg(rn);
        let mut x = self.xmm.take();
        self.vmov(x, n);
        match opcode {
            // SMAXV / UMAXV / SMINV / UMINV.
            0b01010 | 0b11010 => {
                let is_max = opcode == 0b01010;
                let signed = !u;
                {
                    let op = match (is_max, signed, size) {
                        (true, true, 0) => Sse::Pmaxsb,
                        (true, true, 1) => Sse::Pmaxsw,
                        (true, true, 2) => Sse::Pmaxsd,
                        (true, false, 0) => Sse::Pmaxub,
                        (true, false, 1) => Sse::Pmaxuw,
                        (true, false, 2) => Sse::Pmaxud,
                        (false, true, 0) => Sse::Pminsb,
                        (false, true, 1) => Sse::Pminsw,
                        (false, true, 2) => Sse::Pminsd,
                        (false, false, 0) => Sse::Pminub,
                        (false, false, 1) => Sse::Pminuw,
                        (false, false, 2) => Sse::Pminud,
                        _ => unreachable!(),
                    };
                    if !q {
                        // Duplicate the low half so a full-width reduction sees only its lanes.
                        self.v_movq(x, x);
                        self.v_combine(Sse::Punpcklqdq, x, x, x);
                    }
                    self.reduce_lanes(x, 8, min_b, op);
                }
                self.scalar_mask(x, esize);
                self.set_vreg(rd, x);
                true
            }
            // SADDLV / UADDLV.
            0b00011 => {
                if size == 3 {
                    return false;
                }
                let widen = match (size, u) {
                    (0, false) => Sse::Pmovsxbw,
                    (0, true) => Sse::Pmovzxbw,
                    (1, false) => Sse::Pmovsxwd,
                    (1, true) => Sse::Pmovzxwd,
                    (2, false) => Sse::Pmovsxdq,
                    _ => Sse::Pmovzxdq,
                };
                self.v_unary(widen, x, n);
                if q {
                    let s = self.v_shift_from(SseShift::Psrldq, n, 8);
                    let b = self.xmm.take();
                    self.v_unary(widen, b, s);
                    let add = match size {
                        0 => Sse::Paddw,
                        1 => Sse::Paddd,
                        _ => Sse::Paddq,
                    };
                    self.v_sse(add, x, b);
                }
                match size {
                    0 => {
                        let ones = self.vconst(lane_const(16, 1));
                        let d = self.xmm.take();
                        self.v_combine(Sse::Pmaddwd, d, x, ones);
                        self.reduce_lanes(d, 8, 4, Sse::Paddd);
                        x = d;
                    }
                    1 => self.reduce_lanes(x, 8, 4, Sse::Paddd),
                    _ => {
                        let t = self.xmm.take();
                        self.v_shift_to(SseShift::Psrldq, t, x, 8);
                        self.v_sse(Sse::Paddq, x, t);
                    }
                }
                self.scalar_mask(x, esize * 2);
                self.set_vreg(rd, x);
                true
            }
            // ADDV.
            0b11011 if !u => {
                if !q {
                    self.v_movq(x, x);
                }
                let op = [Sse::Paddb, Sse::Paddw, Sse::Paddd, Sse::Paddq][size as usize];
                let start = if q { 8 } else { 4 };
                self.reduce_lanes(x, start, min_b, op);
                self.scalar_mask(x, esize);
                self.set_vreg(rd, x);
                true
            }
            _ => false,
        }
    }
    fn signed_shift_right_imm(&mut self, x: Xmm, bits: u32, by: u8) -> bool {
        match bits {
            16 => {
                self.v_shift_to(SseShift::Psraw, x, x, by);
                true
            }
            32 => {
                self.v_shift_to(SseShift::Psrad, x, x, by);
                true
            }
            _ => {
                if self.cfg.host.avx512 {
                    self.a.vpsraq_imm(x, x, by);
                    true
                } else if self.cfg.host.avx2 {
                    let zero = self.vconst(0);
                    if by >= 64 {
                        let mask = self.xmm.take();
                        self.v_combine(Sse::Pcmpgtq, mask, zero, x);
                        self.vmov(x, mask);
                    } else {
                        let mask = self.xmm.take();
                        self.v_combine(Sse::Pcmpgtq, mask, zero, x);
                        self.v_shift_to(SseShift::Psrlq, x, x, by);
                        let ms = self.v_shift_from(SseShift::Psllq, mask, 64 - by);
                        self.v_sse(Sse::Por, x, ms);
                    }
                    true
                } else {
                    false
                }
            }
        }
    }

    fn compare_three(&mut self, insn: u32, opcode: u32, u: bool, size: u32) -> Xmm {
        let (rn, rm) = (field(insn, 5), field(insn, 16));
        let n = self.vreg(rn);
        let m = self.vreg(rm);
        if self.cfg.host.avx512 {
            let s = match size {
                0 => Size::B,
                1 => Size::W,
                2 => Size::D,
                _ => Size::Q,
            };
            let k = Kreg(1);
            match opcode {
                0b10001 if u => self.a.vpcmp_eq(s, k, n, m),
                0b10001 => self.a.vptestm(s, k, n, m),
                0b00110 => self.a.vpcmp(s, !u, k, n, m, 6), // signed CMGT / unsigned CMHI
                _ => self.a.vpcmp(s, !u, k, n, m, 5),       // signed CMGE / unsigned CMHS
            }
            let x = self.xmm.take();
            self.a.vpmovm2(s, x, k);
            return x;
        }
        let allones = self.vconst(u128::MAX);
        let zero = self.vconst(0);
        let eq = [Sse::Pcmpeqb, Sse::Pcmpeqw, Sse::Pcmpeqd, Sse::Pcmpeqq][size as usize];
        let gt = [Sse::Pcmpgtb, Sse::Pcmpgtw, Sse::Pcmpgtd, Sse::Pcmpgtq][size as usize];
        match opcode {
            0b10001 if !u => {
                // CMTST: (n & m) != 0
                let t = self.xmm.take();
                self.v_combine(Sse::Pand, t, n, m);
                let x = self.xmm.take();
                self.v_combine(eq, x, t, zero);
                self.v_sse(Sse::Pxor, x, allones);
                x
            }
            0b10001 => {
                let x = self.xmm.take();
                self.v_combine(eq, x, n, m);
                x
            }
            0b00110 if !u => {
                let x = self.xmm.take();
                self.v_combine(gt, x, n, m);
                x
            }
            0b00111 if !u => {
                // n >= m = !(m > n)
                let x = self.xmm.take();
                self.v_combine(gt, x, m, n);
                self.v_sse(Sse::Pxor, x, allones);
                x
            }
            _ => {
                // Unsigned compares: flip the sign bit and compare signed.
                let bias = self.vconst(lane_const(8u32 << size, 1u128 << (8 * (1 << size) - 1)));
                let tn = self.xmm.take();
                self.v_combine(Sse::Pxor, tn, n, bias);
                let tm = self.xmm.take();
                self.v_combine(Sse::Pxor, tm, m, bias);
                let x = self.xmm.take();
                if opcode == 0b00110 {
                    self.v_combine(gt, x, tn, tm);
                } else {
                    self.v_combine(gt, x, tm, tn);
                    self.v_sse(Sse::Pxor, x, allones);
                }
                x
            }
        }
    }

    fn multiply_three(&mut self, insn: u32, opcode: u32, u: bool, size: u32) -> Option<Xmm> {
        let (rd, rn, rm) = (field(insn, 0), field(insn, 5), field(insn, 16));
        if size == 0 || size == 3 {
            return None;
        }
        let op = if size == 1 { Sse::Pmullw } else { Sse::Pmulld };
        let product = self.combine(op, rn, rm);
        if opcode == 0b10011 {
            return Some(product);
        }
        let (add, sub) = if size == 1 {
            (Sse::Paddw, Sse::Psubw)
        } else {
            (Sse::Paddd, Sse::Psubd)
        };
        if !u {
            let d = self.vreg(rd);
            self.v_sse(add, product, d);
            Some(product)
        } else {
            let d = self.vreg_copy(rd);
            self.v_sse(sub, d, product);
            Some(d)
        }
    }

    fn pairwise_minmax(&mut self, insn: u32, u: bool, size: u32, is_max: bool) -> Option<Xmm> {
        let q = insn >> 30 & 1 != 0;
        let (rn, rm) = (field(insn, 5), field(insn, 16));
        if size == 3 {
            return None;
        }
        let half_bytes = if q { 8usize } else { 4usize };
        let b = 1usize << size;
        let pairs = half_bytes / b;
        let mut even = [0x80u8; 16];
        let mut odd = [0x80u8; 16];
        for k in 0..pairs {
            for j in 0..b {
                even[k * b + j] = ((2 * k) * b + j) as u8;
                odd[k * b + j] = ((2 * k + 1) * b + j) as u8;
            }
        }
        let em = self.vconst(u128::from_le_bytes(even));
        let om = self.vconst(u128::from_le_bytes(odd));
        let n = self.vreg(rn);
        let m = self.vreg(rm);
        let evn = self.xmm.take();
        self.v_combine(Sse::Pshufb, evn, n, em);
        let odn = self.xmm.take();
        self.v_combine(Sse::Pshufb, odn, n, om);
        let evm = self.xmm.take();
        self.v_combine(Sse::Pshufb, evm, m, em);
        let odm = self.xmm.take();
        self.v_combine(Sse::Pshufb, odm, m, om);
        let op = match (is_max, u, size) {
            (true, false, 0) => Sse::Pmaxsb,
            (true, false, 1) => Sse::Pmaxsw,
            (true, false, 2) => Sse::Pmaxsd,
            (true, true, 0) => Sse::Pmaxub,
            (true, true, 1) => Sse::Pmaxuw,
            (true, true, 2) => Sse::Pmaxud,
            (false, false, 0) => Sse::Pminsb,
            (false, false, 1) => Sse::Pminsw,
            (false, false, 2) => Sse::Pminsd,
            (false, true, 0) => Sse::Pminub,
            (false, true, 1) => Sse::Pminuw,
            (false, true, 2) => Sse::Pminud,
            _ => unreachable!(),
        };
        let apply = |e: &mut Self, dst: Xmm, src: Xmm| e.v_sse(op, dst, src);
        apply(self, evn, odn);
        apply(self, evm, odm);
        self.v_shift(SseShift::Pslldq, evm, half_bytes as u8);
        self.v_sse(Sse::Por, evn, evm);
        Some(evn)
    }

    fn variable_shift(&mut self, insn: u32, signed: bool, size: u32) -> bool {
        if !self.cfg.host.avx512 || size == 0 {
            return false;
        }
        let (rn, rm) = (field(insn, 5), field(insn, 16));
        let n = self.vreg(rn);
        let m = self.vreg(rm);
        let ssize = match size {
            1 => Size::W,
            2 => Size::D,
            _ => Size::Q,
        };
        // Sign-extend the low byte of each count lane.
        let t = self.xmm.take();
        match size {
            1 => {
                self.v_shift_to(SseShift::Psllw, t, m, 8);
                self.v_shift_to(SseShift::Psraw, t, t, 8);
            }
            2 => {
                self.v_shift_to(SseShift::Pslld, t, m, 24);
                self.v_shift_to(SseShift::Psrad, t, t, 24);
            }
            _ => {
                self.v_shift_to(SseShift::Psllq, t, m, 56);
                self.a.vpsraq_imm(t, t, 56);
            }
        }
        let zero = self.vconst(0);
        let k = Kreg(1);
        self.a.vpcmp(ssize, true, k, t, zero, 5); // count >= 0
        let neg = self.xmm.take();
        let subop = match size {
            1 => Sse::Psubw,
            2 => Sse::Psubd,
            _ => Sse::Psubq,
        };
        self.v_combine(subop, neg, zero, t);
        let left = self.xmm.take();
        let left_ev = match size {
            1 => Evex::Vpsllvw,
            2 => Evex::Vpsllvd,
            _ => Evex::Vpsllvq,
        };
        self.a.evex_op(left_ev, left, n, t, None, false);
        let right = self.xmm.take();
        let right_ev = match (signed, size) {
            (true, 1) => Evex::Vpsravw,
            (true, 2) => Evex::Vpsravd,
            (true, _) => Evex::Vpsravq,
            (false, 1) => Evex::Vpsrlvw,
            (false, 2) => Evex::Vpsrlvd,
            (false, _) => Evex::Vpsrlvq,
        };
        self.a.evex_op(right_ev, right, n, neg, None, false);
        let mask = self.xmm.take();
        self.a.vpmovm2(ssize, mask, k);
        self.a.vpternlog(true, mask, left, right, 0xCA, None, false);
        self.set_vreg_q(insn, mask);
        true
    }

    fn table2(&mut self, insn: u32, tbx: bool) -> bool {
        let (rd, rn, rm) = (field(insn, 0), field(insn, 5), field(insn, 16));
        let idx = self.vreg(rm);
        let t1 = self.vreg(rn);
        let t2 = self.vreg((rn + 1) & 31);
        let bound = self.vconst(lane_const(8, 32));
        let k = Kreg(1);
        self.a.vpcmp(Size::B, false, k, idx, bound, 1); // index < 32
        let x = self.xmm.take();
        self.vmov(x, idx);
        self.a.evex_op(Evex::Vpermi2b, x, t1, t2, Some(k), true);
        if tbx {
            let k2 = Kreg(2);
            self.a.vpcmp(Size::B, false, k2, idx, bound, 5); // index >= 32
            let keep = self.xmm.take();
            self.a.vpmovm2(Size::B, keep, k2);
            let out = self.vreg_copy(rd);
            self.a.vpternlog(true, out, x, keep, 0xE4, None, false);
            self.set_vreg_q(insn, out);
        } else {
            self.set_vreg_q(insn, x);
        }
        true
    }
}
