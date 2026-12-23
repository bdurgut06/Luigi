//! Inline SSE code for the helper calls that crypto code is made of: AES, SHA-1, SHA-256, `PMULL`, CRC32, and the
//! AdvSIMD logic, add, shift, byte-reverse, `EXT`, `ZIP`, `TBL`, widening
//! multiply and narrowing instructions between them.
//!
//! `luigi-helpers` stays the reference for the semantics, and runs whatever [`Emitter::inline_helper`] declines.
//! Inlining matters most at EL0, where each helper call is a software interrupt.
//!
//! Only legacy SSE encodings are used, so generated code never depends on `XCR0`.

use luigi_helpers::HelperId;

use super::*;
use crate::asm::{Sse, SseImm, SseShift, Xmm, XmmRm};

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
#[derive(Default)]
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

    /// A register the current instruction may overwrite: an empty one, or the least recently used.
    fn take(&mut self) -> Xmm {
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
        self.xmm.now += 1;
        let host = self.cfg.host;
        let done = match HelperId::from_u16(id) {
            Some(HelperId::Crc32) => return self.crc32(v, imm, arg0, arg1),
            Some(HelperId::Aes) if host.aes => self.aes(imm),
            Some(HelperId::Sha1) => self.sha1(imm),
            Some(HelperId::Sha256) if host.sha => self.sha256(imm),
            Some(HelperId::SimdThreeSame) => self.three_same(imm),
            Some(HelperId::SimdThreeDiff) => self.three_diff(imm),
            Some(HelperId::SimdIndexed) => self.multiply_long_indexed(imm),
            Some(HelperId::SimdTwoRegMisc) => self.reverse(imm) || self.xtn(imm),
            Some(HelperId::SimdExt) => self.vector_ext(imm),
            Some(HelperId::SimdTbl) => self.table(imm),
            Some(HelperId::SimdPermute) => self.permute(imm),
            Some(HelperId::SimdShiftImm) => self.shift_imm(imm, false),
            Some(HelperId::SimdScalarPairwise) => self.addp_scalar(imm),
            Some(HelperId::SimdScalarShiftImm) => self.shift_imm(imm, true),
            _ => false,
        };
        // These helpers return 0, which the lifter does not use.
        if done && !self.sel.users[v.index()].is_empty() {
            let d = self.dst(v);
            self.a.mov_imm(d, 0, false);
            self.finish(v, d);
        }
        done
    }

    // ---- Register cache ---------------------------------------------------------------------------------

    fn load_vreg(&mut self, x: Xmm, reg: u8) {
        let lo = ctx_mem(ctx::vreg_half(reg, false));
        if self.xmm.split & 1 << reg != 0 {
            self.a.sse(Sse::Movq, x, lo);
            self.a.movhps_load(x, ctx_mem(ctx::vreg_half(reg, true)));
        } else {
            self.a.sse(Sse::Movdqa, x, lo);
        }
    }

    /// `V<reg>` in a register that must not be modified.
    fn vreg(&mut self, reg: u8) -> Xmm {
        if let Some(x) = self.xmm.find(Held::Vreg(reg)) {
            return x;
        }
        let x = self.xmm.take();
        self.load_vreg(x, reg);
        self.xmm.held[x.0 as usize] = Some(Held::Vreg(reg));
        x
    }

    /// `V<reg>` in a register the current instruction may modify.
    fn vreg_copy(&mut self, reg: u8) -> Xmm {
        let held = self.xmm.find(Held::Vreg(reg));
        let x = self.xmm.take();
        match held {
            Some(h) => self.a.sse(Sse::Movdqa, x, h),
            None => self.load_vreg(x, reg),
        }
        x
    }

    /// A constant, in a register that must not be modified. Overwrites `rax`.
    fn vconst(&mut self, value: u128) -> Xmm {
        if let Some(x) = self.xmm.find(Held::Const(value)) {
            return x;
        }
        let x = self.xmm.take();
        let (lo, hi) = (value as u64, (value >> 64) as u64);
        if value == 0 {
            self.a.sse(Sse::Pxor, x, x);
        } else {
            self.a.mov_imm(Reg::RAX, lo, false);
            self.a.mov_to_xmm(Size::Q, x, Reg::RAX);
            if hi == lo {
                self.a.sse(Sse::Punpcklqdq, x, x);
            } else {
                self.a.mov_imm(Reg::RAX, hi, false);
                self.a.pinsrq_high(x, Reg::RAX);
            }
        }
        self.xmm.held[x.0 as usize] = Some(Held::Const(value));
        x
    }

    /// Writes `x`, which came from [`Self::vreg_copy`] or [`XmmCache::take`], to `V<reg>`.
    fn set_vreg(&mut self, reg: u8, x: Xmm) {
        self.a.movdqa_store(ctx_mem(ctx::vreg_half(reg, false)), x);
        self.xmm.forget(reg);
        self.xmm.held[x.0 as usize] = Some(Held::Vreg(reg));
        self.xmm.split &= !(1 << reg);
    }

    /// Like [`Self::set_vreg`], for an instruction that clears the high half unless its `Q` bit is set.
    fn set_vreg_q(&mut self, insn: u32, x: Xmm) {
        if insn >> 30 & 1 == 0 {
            self.a.sse(Sse::Movq, x, x);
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
            && self.sel.users[next.index()].is_empty();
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
                self.a.sse(Sse::Pxor, x, key);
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
                self.a.sse_imm(SseImm::Pshufd, words, w, REVERSE);
                self.a.sse(Sse::Psubd, words, k);
                self.a.sse(Sse::Movdqa, first, e);
                self.a.sse_shift(SseShift::Pslldq, first, 12);
                self.a.sse(Sse::Paddd, words, first);
                self.a.sse_imm(SseImm::Pshufd, x, abcd, REVERSE);
                self.a.sse_imm(SseImm::Sha1rnds4, x, words, op as u8);
                self.a.sse_imm(SseImm::Pshufd, x, x, REVERSE);
                self.set_vreg(rd, x);
            }
            // SHA1SU0
            3 => {
                let (d, n, w) = (self.vreg(rd), self.vreg(rn), self.vreg(rm));
                let x = self.xmm.take();
                self.a.sse(Sse::Movdqa, x, n);
                self.a.sse_imm(SseImm::Palignr, x, d, 8);
                self.a.sse(Sse::Pxor, x, d);
                self.a.sse(Sse::Pxor, x, w);
                self.set_vreg(rd, x);
            }
            // SHA1H
            4 => {
                let x = self.xmm.take();
                self.a.load(Size::D, Reg::RAX, ctx_mem(ctx::vreg_half(rn, false)));
                self.a.shift_ri(ShiftOp::Rol, Size::D, Reg::RAX, 30);
                self.a.mov_to_xmm(Size::D, x, Reg::RAX);
                self.set_vreg(rd, x);
            }
            // SHA1SU1: rol(d ^ n >> 32, 1), where the last lane also takes in the first result, rotated again.
            _ => {
                let x = self.vreg_copy(rn);
                let d = self.vreg(rd);
                self.a.sse_shift(SseShift::Psrldq, x, 4);
                self.a.sse(Sse::Pxor, x, d);
                self.rol1_lanes(x);
                let y = self.xmm.take();
                self.a.sse(Sse::Movdqa, y, x);
                self.a.sse_shift(SseShift::Pslldq, y, 12);
                self.rol1_lanes(y);
                self.a.sse(Sse::Pxor, x, y);
                self.set_vreg(rd, x);
            }
        }
        true
    }

    /// Rotates each 32-bit lane left by one.
    fn rol1_lanes(&mut self, x: Xmm) {
        let t = self.xmm.take();
        self.a.sse(Sse::Movdqa, t, x);
        self.a.sse_shift(SseShift::Psrld, t, 31);
        self.a.sse_shift(SseShift::Pslld, x, 1);
        self.a.sse(Sse::Por, x, t);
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
                self.a.sse(Sse::Movdqa, feba, efgh);
                self.a.sse(Sse::Movdqa, hgdc, efgh);
                self.a.sse(Sse::Punpcklqdq, feba, abcd);
                self.a.sse(Sse::Punpckhqdq, hgdc, abcd);
                self.a.sse_imm(SseImm::Pshufd, feba, feba, SWAP_PAIRS);
                self.a.sse_imm(SseImm::Pshufd, hgdc, hgdc, SWAP_PAIRS);
                self.a.sse(Sse::Movdqa, XMM0, w);
                self.a.sse(Sse::Sha256rnds2, hgdc, feba);
                self.a.sse_imm(SseImm::Pshufd, XMM0, w, HIGH_HALF);
                self.a.sse(Sse::Sha256rnds2, feba, hgdc);
                // `feba` now holds the state after four rounds, `hgdc` its other half.
                let half = if op == 0 { Sse::Punpckhqdq } else { Sse::Punpcklqdq };
                self.a.sse(half, feba, hgdc);
                self.a.sse_imm(SseImm::Pshufd, feba, feba, SWAP_PAIRS);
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
                self.a.sse_imm(SseImm::Palignr, x, n, 4);
                self.a.sse(Sse::Paddd, x, d);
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
        self.a.sse_imm(SseImm::Pclmulqdq, x, m, halves);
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
            self.a.mov_to_xmm(Size::Q, x, Reg::RAX);
            self.a.sse_imm(SseImm::Pclmulqdq, x, k, 0x00);
            if bits < 64 {
                // Drops the bits of `q` above `bits` and leaves `q * poly >> bits` in the high half below.
                self.a.sse_shift(SseShift::Psllq, x, 64 - bits);
            }
            self.a.sse_imm(SseImm::Pclmulqdq, x, k, 0x10);
            if bits < 32 {
                self.a.pextrq_high(Reg::RCX, x);
                self.a.shift_ri(ShiftOp::Shr, Size::D, Reg::RAX, bits);
                self.a.alu_rr(Alu::Xor, Size::D, Reg::RAX, Reg::RCX);
            } else {
                self.a.pextrq_high(Reg::RAX, x);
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
                self.a.sse(Sse::Pcmpeqd, x, x);
                self.a.sse(Sse::Pxor, x, m);
                self.a.sse(Sse::Por, x, n);
                x
            }
            (0b00011, true, 0) => self.combine(Sse::Pxor, rn, rm),
            (0b00011, true, _) => {
                // BSL: m ^ ((n ^ m) & d); BIT: d ^ ((n ^ d) & m); BIF: d ^ ((n ^ d) & !m)
                let (base, mask) = if size == 1 { (rm, rd) } else { (rd, rm) };
                let (base, mask) = (self.vreg(base), self.vreg(mask));
                let mut x = self.vreg_copy(rn);
                self.a.sse(Sse::Pxor, x, base);
                if size == 3 {
                    let not_masked = self.xmm.take();
                    self.a.sse(Sse::Movdqa, not_masked, mask);
                    self.a.sse(Sse::Pandn, not_masked, x);
                    x = not_masked;
                } else {
                    self.a.sse(Sse::Pand, x, mask);
                }
                self.a.sse(Sse::Pxor, x, base);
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
            // ADDP of bytes has no host instruction.
            (0b10111, false, 1..) => {
                if size == 3 {
                    let x = self.combine(Sse::Punpcklqdq, rn, rm);
                    let y = self.combine(Sse::Punpckhqdq, rn, rm);
                    self.a.sse(Sse::Paddq, x, y);
                    x
                } else {
                    let op = if size == 1 { Sse::Phaddw } else { Sse::Phaddd };
                    if insn >> 30 & 1 != 0 {
                        self.combine(op, rn, rm)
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
        self.a.sse_imm(SseImm::Pshufd, x, n, HIGH_HALF);
        self.a.sse(Sse::Paddq, x, n);
        self.a.sse(Sse::Movq, x, x);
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
        self.a.sse_imm(SseImm::Pshufd, y, m, long_lanes(insn));
        self.multiply_long(insn, kind, y);
        true
    }

    /// The by-element forms of [`Self::three_diff`]'s multiplications.
    fn multiply_long_indexed(&mut self, insn: u32) -> bool {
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
        self.a.sse_imm(SseImm::Pshufd, y, m, (index * 0b01_01_01_01) as u8);
        self.multiply_long(insn, kind, y);
        true
    }

    /// `[SU]MULL`, `[SU]MLAL` and `[SU]MLSL` of 32-bit elements. `y` has the second factors in its even lanes and
    /// is overwritten.
    fn multiply_long(&mut self, insn: u32, kind: Accumulate, y: Xmm) {
        let rd = field(insn, 0);
        let n = self.vreg(field(insn, 5));
        let x = self.xmm.take();
        self.a.sse_imm(SseImm::Pshufd, x, n, long_lanes(insn));
        let unsigned = insn >> 29 & 1 != 0;
        self.a.sse(if unsigned { Sse::Pmuludq } else { Sse::Pmuldq }, x, y);
        let x = match kind {
            Accumulate::No => x,
            Accumulate::Add => {
                let d = self.vreg(rd);
                self.a.sse(Sse::Paddq, x, d);
                x
            }
            Accumulate::Subtract => {
                let d = self.vreg_copy(rd);
                self.a.sse(Sse::Psubq, d, x);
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
            self.a.sse_imm(SseImm::Pshufd, x, x, 0b10_00_10_00);
        } else {
            let mut mask = [0u8; 16];
            for (i, m) in mask.iter_mut().enumerate() {
                let i = i % 8;
                *m = (i / elem * 2 * elem + i % elem) as u8;
            }
            let mask = self.vconst(u128::from_le_bytes(mask));
            self.a.sse(Sse::Pshufb, x, mask);
        }
        let rd = field(insn, 0);
        if insn >> 30 & 1 != 0 {
            let d = self.vreg_copy(rd);
            self.a.sse(Sse::Punpcklqdq, d, x);
            self.set_vreg(rd, d);
        } else {
            self.a.sse(Sse::Movq, x, x);
            self.set_vreg(rd, x);
        }
    }

    /// `op(V<a>, V<b>)` in a new register.
    fn combine(&mut self, op: Sse, a: u8, b: u8) -> Xmm {
        let x = self.vreg_copy(a);
        let b: XmmRm = self.vreg(b).into();
        self.a.sse(op, x, b);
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
        self.a.sse(Sse::Pshufb, x, mask);
        self.set_vreg_q(insn, x);
        true
    }

    fn vector_ext(&mut self, insn: u32) -> bool {
        let (rn, rm, first) = (field(insn, 5), field(insn, 16), (insn >> 11 & 15) as u8);
        let x = if insn >> 30 & 1 != 0 {
            let x = self.vreg_copy(rm);
            let n = self.vreg(rn);
            self.a.sse_imm(SseImm::Palignr, x, n, first);
            x
        } else {
            let x = self.combine(Sse::Punpcklqdq, rn, rm);
            self.a.sse_shift(SseShift::Psrldq, x, first);
            x
        };
        self.set_vreg_q(insn, x);
        true
    }

    /// `TBL` with a one-register table.
    fn table(&mut self, insn: u32) -> bool {
        if insn >> 12 & 7 != 0 {
            return false;
        }
        // The guest gives 0 for an index above 15, `pshufb` for one with bit 7 set.
        let bias = self.vconst(u128::from_le_bytes([0x70; 16]));
        let index = self.vreg_copy(field(insn, 16));
        self.a.sse(Sse::Paddusb, index, bias);
        let x = self.vreg_copy(field(insn, 5));
        self.a.sse(Sse::Pshufb, x, index);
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
                self.a.sse_shift(right, x, 2 * bits - immh_immb);
                self.narrow(insn, bits as usize / 8, x);
            }
            (0b10100, _) => {
                let n = self.vreg(rn);
                let x = self.xmm.take();
                let mut source = n;
                if insn >> 30 & 1 != 0 {
                    self.a.sse_imm(SseImm::Pshufd, x, n, HIGH_HALF);
                    source = x;
                }
                self.a.sse(extend[unsigned as usize], x, source);
                if immh_immb != bits {
                    self.a.sse_shift(left, x, immh_immb - bits);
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
            (0b00000, 1) => {
                let x = self.vreg_copy(rn);
                self.a.sse_shift(right, x, right_by);
                x
            }
            (0b01010, 0) => {
                let x = self.vreg_copy(rn);
                self.a.sse_shift(left, x, left_by);
                x
            }
            // SLI and SRI keep the bits of the destination that the shift would fill with zeros.
            (op @ (0b01010 | 0b01000), 1) => {
                let (x, kept) = (self.vreg_copy(rn), self.vreg_copy(rd));
                if op == 0b01010 {
                    self.a.sse_shift(left, x, left_by);
                    self.a.sse_shift(left, kept, bits - left_by);
                    self.a.sse_shift(right, kept, bits - left_by);
                } else {
                    self.a.sse_shift(right, x, right_by);
                    self.a.sse_shift(right, kept, bits - right_by);
                    self.a.sse_shift(left, kept, bits - right_by);
                }
                self.a.sse(Sse::Por, x, kept);
                x
            }
            _ => return false,
        };
        if scalar {
            self.a.sse(Sse::Movq, x, x);
            self.set_vreg(rd, x);
        } else {
            self.set_vreg_q(insn, x);
        }
        true
    }
}
