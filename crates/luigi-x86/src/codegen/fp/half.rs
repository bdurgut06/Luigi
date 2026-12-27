//! Inline half precision (FEAT_FP16) with F16C: widen with `vcvtph2ps`, operate, narrow with `vcvtps2ph`.
//!
//! - `+ - * / sqrt` in single and then rounded to half give the correctly rounded half result (24 >= 2 * 11 + 2
//!   bits), so their two roundings are invisible, and `PE`, `OE`, `ZE` and `IE` of the pair equal the arm64 flags.
//! - Fused multiply-add is computed in double. The product is exact, and the sum is exact unless one term is too
//!   small to matter or the result overflows half. The sum is rounded to odd at single precision, so that narrowing
//!   rounds it only once.
//! - A result with the magnitude of the smallest normal half goes to the helper (x86 detects tininess after
//!   rounding, arm64 before it), as does every NaN.
//!
//! Lanes that the guest instruction does not use are zero before any conversion, so that they raise no flags. Only
//! 128-bit registers are used: the VM stub does not preserve the upper halves of `ymm` registers.

use luigi_helpers::HelperId;

use super::*;
use crate::asm::{Sse, SseImm, SseShift, Xmm};

/// How many lanes an instruction has: `H`, `4H` or `8H`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Shape {
    Scalar,
    Half,
    Full,
}

impl Shape {
    fn vector(q: bool) -> Shape {
        if q { Shape::Full } else { Shape::Half }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum LaneOp {
    Add,
    Sub,
    Mul,
    /// `FNMUL`.
    NegMul,
    Div,
    Sqrt,
    /// `FMAX`/`FMAXNM`, which only differ for NaNs.
    Max,
    Min,
    /// `a + n * m` with one rounding.
    Fma,
    /// `cmpps` predicate.
    Compare(u8),
    /// The same on the absolute values.
    AbsCompare(u8),
    Abs,
    Neg,
    FromInt {
        unsigned: bool,
    },
    ToInt {
        unsigned: bool,
    },
}

/// The second source operand.
#[derive(Clone, Copy)]
pub(super) enum Src {
    Reg(u8),
    /// One half of a register, in every lane.
    Element(u8, u8),
    Zero,
}

/// A lane-wise instruction.
#[derive(Clone, Copy)]
pub(super) struct Lanes {
    pub op: LaneOp,
    pub shape: Shape,
    pub rd: u8,
    pub n: u8,
    pub m: Src,
    /// The addend of `Fma`.
    pub a: u8,
    pub neg_a: bool,
    pub neg_n: bool,
}

impl Lanes {
    pub(super) fn new(op: LaneOp, shape: Shape, rd: u8, n: u8, m: Src) -> Lanes {
        Lanes {
            op,
            shape,
            rd,
            n,
            m,
            a: rd,
            neg_a: false,
            neg_n: false,
        }
    }
}

/// An AdvSIMD instruction with inline half-precision code.
#[derive(Clone, Copy)]
pub(super) enum VectorHalf {
    Lanes(Lanes),
    /// `FCVTL`/`FCVTL2` from `4H`.
    Extend {
        rd: u8,
        rn: u8,
        high: bool,
    },
    /// `FCVTN`/`FCVTN2` to `4H`.
    Narrow {
        rd: u8,
        rn: u8,
        high: bool,
    },
}

pub(super) fn decode_vector(id: HelperId, insn: u32) -> Option<VectorHalf> {
    let q = insn >> 30 & 1 != 0;
    let u = insn >> 29 & 1 != 0;
    let a = insn >> 23 & 1 != 0;
    let size = insn >> 22 & 3;
    let rn = (insn >> 5 & 31) as u8;
    let rd = (insn & 31) as u8;
    let shape = Shape::vector(q);
    let lanes = |op, m| Some(VectorHalf::Lanes(Lanes::new(op, shape, rd, rn, m)));
    match id {
        HelperId::SimdThreeSame => {
            // Bit 21 clear, bit 22 and bit 10 set, bits 15:14 clear.
            if insn & (1 << 21 | 1 << 22 | 3 << 14 | 1 << 10) != 1 << 22 | 1 << 10 {
                return None;
            }
            let m = Src::Reg((insn >> 16 & 31) as u8);
            let op = match (u, a, insn >> 11 & 7) {
                (false, false, 0) | (false, false, 6) => LaneOp::Max,
                (false, true, 0) | (false, true, 6) => LaneOp::Min,
                (false, _, 1) => {
                    let mut l = Lanes::new(LaneOp::Fma, shape, rd, rn, m);
                    l.neg_n = a;
                    return Some(VectorHalf::Lanes(l));
                }
                (false, false, 2) => LaneOp::Add,
                (false, true, 2) => LaneOp::Sub,
                (true, false, 3) => LaneOp::Mul,
                (true, false, 7) => LaneOp::Div,
                (false, false, 4) => LaneOp::Compare(0),
                (true, false, 4) => LaneOp::Compare(5),
                (true, true, 4) => LaneOp::Compare(6),
                (true, false, 5) => LaneOp::AbsCompare(5),
                (true, true, 5) => LaneOp::AbsCompare(6),
                _ => return None,
            };
            lanes(op, m)
        }
        HelperId::SimdTwoRegMisc => {
            if insn >> 17 & 31 == 0b10000 {
                // Base ARMv8.0 conversions between `4H` and `4S`.
                return match (u, size, insn >> 12 & 31) {
                    (false, 0, 0b10110) => Some(VectorHalf::Narrow { rd, rn, high: q }),
                    (false, 0, 0b10111) => Some(VectorHalf::Extend { rd, rn, high: q }),
                    _ => None,
                };
            }
            if insn >> 17 & 63 != 0b111100 {
                return None;
            }
            let op = match (u, a, insn >> 12 & 31) {
                (false, true, 0b01111) => LaneOp::Abs,
                (true, true, 0b01111) => LaneOp::Neg,
                (true, true, 0b11111) => LaneOp::Sqrt,
                (_, false, 0b11101) => LaneOp::FromInt { unsigned: u },
                (_, true, 0b11011) => LaneOp::ToInt { unsigned: u },
                (false, true, 0b01100) => LaneOp::Compare(6),
                (true, true, 0b01100) => LaneOp::Compare(5),
                (false, true, 0b01101) => LaneOp::Compare(0),
                (true, true, 0b01101) => LaneOp::Compare(2),
                (false, true, 0b01110) => LaneOp::Compare(1),
                _ => return None,
            };
            lanes(op, Src::Zero)
        }
        HelperId::SimdIndexed => {
            if size != 0 || u {
                return None;
            }
            // `H:L:M` is the element index and `Rm` has four bits.
            let index = ((insn >> 11 & 1) << 2 | (insn >> 20 & 3)) as u8;
            let m = Src::Element((insn >> 16 & 15) as u8, index);
            match insn >> 12 & 15 {
                opcode @ (0b0001 | 0b0101) => {
                    let mut l = Lanes::new(LaneOp::Fma, shape, rd, rn, m);
                    l.neg_n = opcode == 0b0101;
                    Some(VectorHalf::Lanes(l))
                }
                0b1001 => lanes(LaneOp::Mul, m),
                _ => None,
            }
        }
        _ => None,
    }
}

const fn h_vec(bits: u16) -> u128 {
    bits as u128 * 0x0001_0001_0001_0001_0001_0001_0001_0001
}

const H_SIGN: u128 = h_vec(0x8000);
const H_ABS: u128 = h_vec(0x7FFF);
const H_INF: u128 = h_vec(0x7C00);
const H_MIN_NORMAL: u128 = h_vec(0x0400);
/// The double fraction bits below the single-precision ones, in both lanes.
const ODD_LOW: u128 = super::f64_vec(0x1FFF_FFFF);

/// The helper call that a failed check falls back to.
#[derive(Clone, Copy)]
pub(super) struct Fallback {
    pub id: u16,
    pub imm: u32,
    pub arg0: Value,
    pub arg1: Value,
}

impl Emitter<'_> {
    /// Adds the cold stub of `fallback`, which returns to the current position with `V<reg>` reloaded.
    fn half_stub(&mut self, f: Fallback, cold: Label, vreg: Option<(u8, Xmm)>, clear_only: bool) {
        let done = self.a.new_label();
        self.a.bind(done);
        let at = self.at;
        self.stubs.push((
            cold,
            at,
            Stub::FpCold {
                id: f.id,
                imm: f.imm,
                arg0: f.arg0,
                arg1: f.arg1,
                vreg,
                gpr: None,
                clear_only,
                done,
            },
        ));
    }

    fn half_copy(&mut self, src: Xmm) -> Xmm {
        let t = self.xmm.take();
        self.a.sse(Sse::Movdqa, t, src);
        t
    }

    /// Keeps the low half of `x` and clears the others.
    fn half_clear_upper(&mut self, x: Xmm) {
        self.a.sse_shift(SseShift::Pslldq, x, 14);
        self.a.sse_shift(SseShift::Psrldq, x, 14);
    }

    /// The source operand `V<reg>` with its unused lanes zero. The result must not be modified.
    fn half_operand(&mut self, reg: u8, shape: Shape) -> Xmm {
        match shape {
            Shape::Scalar => {
                let x = self.vreg_copy(reg);
                self.half_clear_upper(x);
                x
            }
            Shape::Half => {
                let x = self.vreg_copy(reg);
                self.a.sse(Sse::Movq, x, x);
                x
            }
            Shape::Full => self.vreg(reg),
        }
    }

    fn half_second(&mut self, m: Src, shape: Shape) -> Xmm {
        match m {
            Src::Reg(r) => self.half_operand(r, shape),
            Src::Zero => self.vconst(0),
            Src::Element(r, index) => {
                let at = u128::from(index) * 2;
                let pattern = self.vconst(h_vec((at | (at + 1) << 8) as u16));
                let x = self.vreg_copy(r);
                self.a.sse(Sse::Pshufb, x, pattern);
                if shape == Shape::Half {
                    self.a.sse(Sse::Movq, x, x);
                }
                x
            }
        }
    }

    /// Rounds the two doubles in `x` to odd at single precision: sets the lowest bit of a single if any bit below it
    /// is set, and clears the bits below. `low` holds [`ODD_LOW`].
    fn half_round_to_odd(&mut self, x: Xmm, tmp: Xmm, low: Xmm) {
        self.a.sse(Sse::Movdqa, tmp, x);
        self.a.sse(Sse::Pand, tmp, low);
        self.a.sse(Sse::Paddq, tmp, low);
        self.a.sse(Sse::Por, tmp, x);
        self.a.sse(Sse::Movdqa, x, low);
        self.a.sse(Sse::Pandn, x, tmp);
    }

    /// Scalar `V<reg>` widened to single (the other lanes are zero).
    pub(super) fn half_widen_scalar(&mut self, reg: u8) -> Xmm {
        let x = self.half_operand(reg, Shape::Scalar);
        self.a.vcvtph2ps(x, x);
        x
    }

    /// Widens half `part` (0 or 1, four lanes each) of `src` to single in `dst`.
    fn half_widen_part(&mut self, dst: Xmm, src: Xmm, part: u8) {
        if part == 0 {
            self.a.vcvtph2ps(dst, src);
        } else {
            self.a.sse_imm(SseImm::Pshufd, dst, src, 0xEE);
            self.a.vcvtph2ps(dst, dst);
        }
    }

    /// Branches to `cold` if a lane of the result `x` is a NaN or, with `tiny`, the smallest normal number.
    fn half_check_result(&mut self, x: Xmm, tiny: bool, cold: Label) {
        let abs = self.vconst(H_ABS);
        let inf = self.vconst(H_INF);
        let min = tiny.then(|| self.vconst(H_MIN_NORMAL));
        let t = self.half_copy(x);
        self.a.sse(Sse::Pand, t, abs);
        if let Some(min) = min {
            let e = self.half_copy(t);
            self.a.sse(Sse::Pcmpeqw, e, min);
            self.a.sse(Sse::Pcmpgtw, t, inf);
            self.a.sse(Sse::Por, t, e);
        } else {
            self.a.sse(Sse::Pcmpgtw, t, inf);
        }
        self.a.sse(Sse::Ptest, t, t);
        self.a.jcc(Cc::Ne, cold);
    }

    /// Branches to `cold` if a lane of `x` or `y` is a NaN, before any conversion.
    fn half_check_inputs(&mut self, x: Xmm, y: Xmm, cold: Label) {
        let abs = self.vconst(H_ABS);
        let inf = self.vconst(H_INF);
        let t = self.half_copy(x);
        self.a.sse(Sse::Pand, t, abs);
        self.a.sse(Sse::Pcmpgtw, t, inf);
        let s = self.half_copy(y);
        self.a.sse(Sse::Pand, s, abs);
        self.a.sse(Sse::Pcmpgtw, s, inf);
        self.a.sse(Sse::Por, t, s);
        self.a.sse(Sse::Ptest, t, t);
        self.a.jcc(Cc::Ne, cold);
    }

    pub(super) fn half_vector(&mut self, insn: VectorHalf, f: Fallback) {
        match insn {
            VectorHalf::Lanes(l) => self.half_lanes(l, f),
            VectorHalf::Extend { rd, rn, high } => {
                self.xmm.tick();
                let cold = self.a.new_label();
                let n = self.vreg(rn);
                let x = self.xmm.take();
                self.half_widen_part(x, n, u8::from(high));
                self.cold_if_nan_vec(x, false, cold);
                self.set_vreg(rd, x);
                self.half_stub(f, cold, Some((rd, x)), false);
            }
            VectorHalf::Narrow { rd, rn, high } => {
                self.xmm.tick();
                let cold = self.a.new_label();
                let n = self.vreg(rn);
                let r = self.xmm.take();
                self.a.vcvtps2ph(r, n);
                let x = if high {
                    let x = self.vreg_copy(rd);
                    self.a.sse(Sse::Punpcklqdq, x, r);
                    x
                } else {
                    r
                };
                self.half_check_result(r, true, cold);
                self.set_vreg(rd, x);
                self.half_stub(f, cold, Some((rd, x)), false);
            }
        }
    }

    pub(super) fn half_lanes(&mut self, l: Lanes, f: Fallback) {
        self.xmm.tick();
        match l.op {
            LaneOp::Add | LaneOp::Sub | LaneOp::Mul | LaneOp::NegMul | LaneOp::Div | LaneOp::Sqrt => {
                self.half_arith(l, f);
            }
            LaneOp::Max | LaneOp::Min => self.half_min_max(l, f),
            LaneOp::Fma => self.half_fma(l, f),
            LaneOp::Compare(pred) => self.half_compare(l, pred, false, f),
            LaneOp::AbsCompare(pred) => self.half_compare(l, pred, true, f),
            LaneOp::Abs | LaneOp::Neg => {
                let (mask, op) = if l.op == LaneOp::Abs {
                    (H_ABS, Sse::Pand)
                } else {
                    (H_SIGN, Sse::Pxor)
                };
                let mask = self.vconst(mask);
                let x = self.vreg_copy(l.n);
                self.a.sse(op, x, mask);
                if l.shape == Shape::Half {
                    self.a.sse(Sse::Movq, x, x);
                }
                self.set_vreg(l.rd, x);
            }
            LaneOp::FromInt { unsigned } => self.half_from_int(l, unsigned),
            LaneOp::ToInt { unsigned } => self.half_to_int(l, unsigned, f),
        }
    }

    fn half_arith(&mut self, l: Lanes, f: Fallback) {
        let cold = self.a.new_label();
        let n = self.half_operand(l.n, l.shape);
        let m = (l.op != LaneOp::Sqrt).then(|| self.half_second(l.m, l.shape));
        let scalar = l.shape == Shape::Scalar;
        let op = match (l.op, scalar) {
            (LaneOp::Add, true) => Sse::Addss,
            (LaneOp::Add, false) => Sse::Addps,
            (LaneOp::Sub, true) => Sse::Subss,
            (LaneOp::Sub, false) => Sse::Subps,
            (LaneOp::Mul | LaneOp::NegMul, true) => Sse::Mulss,
            (LaneOp::Mul | LaneOp::NegMul, false) => Sse::Mulps,
            (LaneOp::Div, true) => Sse::Divss,
            (LaneOp::Div, false) => Sse::Divps,
            (_, true) => Sse::Sqrtss,
            (_, false) => Sse::Sqrtps,
        };
        let x = self.xmm.take();
        let y = self.xmm.take();
        let parts = if l.shape == Shape::Full { 2 } else { 1 };
        let mut high = None;
        for part in 0..parts {
            let out = if part == 0 { x } else { self.xmm.take() };
            self.half_widen_part(out, n, part);
            match m {
                Some(m) => {
                    self.half_widen_part(y, m, part);
                    self.a.sse(op, out, y);
                }
                None => self.a.sse(op, out, out),
            }
            self.a.vcvtps2ph(out, out);
            high = (part == 1).then_some(out);
        }
        if let Some(high) = high {
            self.a.sse(Sse::Punpcklqdq, x, high);
        }
        if l.op == LaneOp::NegMul {
            let sign = self.vconst(if scalar { 0x8000 } else { H_SIGN });
            self.a.sse(Sse::Pxor, x, sign);
        }
        // Only a product or quotient can be tiny and inexact.
        let tiny = matches!(l.op, LaneOp::Mul | LaneOp::NegMul | LaneOp::Div);
        self.half_check_result(x, tiny, cold);
        self.set_vreg(l.rd, x);
        self.half_stub(f, cold, Some((l.rd, x)), false);
    }

    fn half_min_max(&mut self, l: Lanes, f: Fallback) {
        let cold = self.a.new_label();
        let n = self.half_operand(l.n, l.shape);
        let m = self.half_second(l.m, l.shape);
        self.half_check_inputs(n, m, cold);
        let max = l.op == LaneOp::Max;
        let (x, y, mask, both) = (self.xmm.take(), self.xmm.take(), self.xmm.take(), self.xmm.take());
        let parts = if l.shape == Shape::Full { 2 } else { 1 };
        let mut high = None;
        for part in 0..parts {
            let out = if part == 0 { x } else { self.xmm.take() };
            self.half_widen_part(out, n, part);
            self.half_widen_part(y, m, part);
            // Equal operands may be zeros of different signs: `+0` wins a maximum, `-0` a minimum.
            self.a.sse(Sse::Movdqa, mask, out);
            self.a.sse_imm(SseImm::Cmpps, mask, y, 0);
            self.a.sse(Sse::Movdqa, both, out);
            self.a.sse(if max { Sse::Pand } else { Sse::Por }, both, y);
            self.a.sse(if max { Sse::Maxps } else { Sse::Minps }, out, y);
            self.a.sse(Sse::Pxor, both, out);
            self.a.sse(Sse::Pand, both, mask);
            self.a.sse(Sse::Pxor, out, both);
            self.a.vcvtps2ph(out, out);
            high = (part == 1).then_some(out);
        }
        if let Some(high) = high {
            self.a.sse(Sse::Punpcklqdq, x, high);
        }
        self.set_vreg(l.rd, x);
        self.half_stub(f, cold, Some((l.rd, x)), false);
    }

    fn half_compare(&mut self, l: Lanes, pred: u8, absolute: bool, f: Fallback) {
        let cold = self.a.new_label();
        let mut n = self.half_operand(l.n, l.shape);
        let mut m = self.half_second(l.m, l.shape);
        if absolute {
            let abs = self.vconst(H_ABS);
            n = self.half_copy(n);
            self.a.sse(Sse::Pand, n, abs);
            m = self.half_copy(m);
            self.a.sse(Sse::Pand, m, abs);
        }
        self.half_check_inputs(n, m, cold);
        let (x, y) = (self.xmm.take(), self.xmm.take());
        let high = self.xmm.take();
        self.half_widen_part(x, n, 0);
        self.half_widen_part(y, m, 0);
        self.a.sse_imm(SseImm::Cmpps, x, y, pred);
        if l.shape == Shape::Full {
            self.half_widen_part(high, n, 1);
            self.half_widen_part(y, m, 1);
            self.a.sse_imm(SseImm::Cmpps, high, y, pred);
        } else {
            self.a.sse(Sse::Pxor, high, high);
        }
        self.a.sse(Sse::Packssdw, x, high);
        self.set_vreg(l.rd, x);
        self.half_stub(f, cold, Some((l.rd, x)), false);
    }

    /// `FMA` in double precision, two lanes at a time.
    fn half_fma(&mut self, l: Lanes, f: Fallback) {
        let cold = self.a.new_label();
        let a = self.half_operand(l.a, l.shape);
        let n = self.half_operand(l.n, l.shape);
        let m = self.half_second(l.m, l.shape);
        let sign = if l.shape == Shape::Scalar { 0x8000 } else { H_SIGN };
        let sign = (l.neg_a || l.neg_n).then(|| self.vconst(sign));
        let low = self.vconst(ODD_LOW);
        let pairs: u8 = match l.shape {
            Shape::Scalar => 1,
            Shape::Half => 2,
            Shape::Full => 4,
        };
        let (x, y, z) = (self.xmm.take(), self.xmm.take(), self.xmm.take());
        let singles = self.xmm.take();
        let result = self.xmm.take();
        for pair in 0..pairs {
            for (dst, src, negate) in [(x, a, l.neg_a), (y, n, l.neg_n), (z, m, false)] {
                // Pair `pair` of halves, repeated so that all four converted lanes are valid.
                self.a.sse_imm(SseImm::Pshufd, dst, src, pair * 0x55);
                if let Some(sign) = sign
                    && negate
                {
                    self.a.sse(Sse::Pxor, dst, sign);
                }
                self.a.vcvtph2ps(dst, dst);
                self.a.sse(Sse::Cvtps2pd, dst, dst);
            }
            self.a.sse(Sse::Mulpd, y, z);
            self.a.sse(Sse::Addpd, x, y);
            self.half_round_to_odd(x, y, low);
            // Two pairs make four singles, which narrow to one half of the result.
            if pair % 2 == 0 {
                self.a.sse(Sse::Cvtpd2ps, singles, x);
            } else {
                self.a.sse(Sse::Cvtpd2ps, x, x);
                self.a.sse(Sse::Punpcklqdq, singles, x);
            }
            if pair == 1 || pairs == 1 {
                self.a.vcvtps2ph(result, singles);
            } else if pair == 3 {
                self.a.vcvtps2ph(x, singles);
                self.a.sse(Sse::Punpcklqdq, result, x);
            }
        }
        // The check needs registers of its own.
        for r in [a, n, m, x, y, z, singles, low].into_iter().chain(sign) {
            self.xmm.release(r);
        }
        self.half_check_result(result, true, cold);
        self.set_vreg(l.rd, result);
        self.half_stub(f, cold, Some((l.rd, result)), false);
    }

    /// `SCVTF`/`UCVTF` from 16-bit integers: the single value is exact, so no check is needed.
    fn half_from_int(&mut self, l: Lanes, unsigned: bool) {
        let n = self.half_operand(l.n, l.shape);
        let extend = if unsigned { Sse::Pmovzxwd } else { Sse::Pmovsxwd };
        let x = self.xmm.take();
        self.a.sse(extend, x, n);
        self.a.sse(Sse::Cvtdq2ps, x, x);
        self.a.vcvtps2ph(x, x);
        if l.shape == Shape::Full {
            let y = self.xmm.take();
            self.a.sse_imm(SseImm::Pshufd, y, n, 0xEE);
            self.a.sse(extend, y, y);
            self.a.sse(Sse::Cvtdq2ps, y, y);
            self.a.vcvtps2ph(y, y);
            self.a.sse(Sse::Punpcklqdq, x, y);
        }
        self.set_vreg(l.rd, x);
    }

    /// `FCVTZS`/`FCVTZU` to 16-bit integers; a value out of range, a NaN or an infinity goes to the helper.
    fn half_to_int(&mut self, l: Lanes, unsigned: bool, f: Fallback) {
        self.emit_fold_mxcsr();
        let cold = self.a.new_label();
        let n = self.half_operand(l.n, l.shape);
        // In range exactly when adding the bias leaves the upper 16 bits clear.
        let bias = self.vconst(if unsigned { 0 } else { super::f32_vec(0x8000) });
        let x = self.xmm.take();
        let high = self.xmm.take();
        self.half_widen_part(x, n, 0);
        self.a.sse(Sse::Cvttps2dq, x, x);
        if l.shape == Shape::Full {
            self.half_widen_part(high, n, 1);
            self.a.sse(Sse::Cvttps2dq, high, high);
        } else {
            self.a.sse(Sse::Pxor, high, high);
        }
        let t = self.half_copy(x);
        self.a.sse(Sse::Paddd, t, bias);
        let s = self.half_copy(high);
        self.a.sse(Sse::Paddd, s, bias);
        self.a.sse(Sse::Por, t, s);
        self.a.sse_shift(SseShift::Psrld, t, 16);
        self.a.sse(Sse::Ptest, t, t);
        self.a.jcc(Cc::Ne, cold);
        self.a
            .sse(if unsigned { Sse::Packusdw } else { Sse::Packssdw }, x, high);
        // With `4H` the unused lanes of `high` are zero.
        self.set_vreg(l.rd, x);
        self.half_stub(f, cold, Some((l.rd, x)), true);
    }

    /// `FCVT` with a half source or destination.
    pub(super) fn half_cvt_float(&mut self, src: u32, dst: u32, rd: u8, rn: u8, f: Fallback) {
        self.xmm.tick();
        let cold = self.a.new_label();
        let x;
        if src == 3 {
            x = self.half_widen_scalar(rn);
            self.cold_if_nan_scalar(x, false, cold);
            if dst == 1 {
                self.a.sse(Sse::Cvtss2sd, x, x);
            }
        } else {
            x = self.vreg_copy(rn);
            if src == 0 {
                self.finalize_scalar(x, false);
            } else {
                // Round to odd at single precision first, then `vcvtps2ph` rounds correctly.
                let low = self.vconst(ODD_LOW);
                let t = self.xmm.take();
                self.a.sse(Sse::Movq, x, x);
                self.half_round_to_odd(x, t, low);
                self.a.sse(Sse::Cvtpd2ps, x, x);
            }
            self.a.vcvtps2ph(x, x);
            self.half_check_result(x, true, cold);
        }
        self.set_vreg(rd, x);
        self.half_stub(f, cold, Some((rd, x)), false);
    }
}
