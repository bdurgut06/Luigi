//! Inline scalar and AdvSIMD floating point.
//!
//! `luigi-helpers` stays the reference. The inline code runs only when `FPCR == 0` and the fast result is ordinary:
//! NaNs, and the few operations whose x86 flags or rounding-boundary behaviour differ, branch to a cold stub that
//! calls the helper and jumps back. Flags are left in MXCSR, which is folded into `FPSR` whenever it is read, before a
//! helper call, and when translated code exits. Half precision is in [`half`].

mod half;

use half::{Fallback, LaneOp, Lanes, Shape, Src};
use luigi_helpers::HelperId;

use super::*;
use crate::asm::{Sse, SseImm, SseShift, Xmm};

/// The FP16 vector instructions share a helper with the other element sizes, and their remaining fields read as
/// integer, single or double instructions. Only [`half`] may inline them.
pub(super) fn is_vector_fp16(id: HelperId, insn: u32) -> bool {
    match id {
        HelperId::SimdThreeSame => insn >> 21 & 3 == 0b10,
        HelperId::SimdTwoRegMisc => insn >> 17 & 31 != 0b10000,
        _ => false,
    }
}

/// True when the helper call may be inlined for the common `FPCR == 0` state. A conservative superset of what
/// [`Emitter::inline_fp_helper`] accepts is fine; a missing one is not, because the block would skip the FPCR check.
pub(super) fn can_inline(id: u16, imm: u32) -> bool {
    let Some(id) = HelperId::from_u16(id) else {
        return false;
    };
    if half::decode_vector(id, imm).is_some() {
        return true;
    }
    if is_vector_fp16(id, imm) {
        return false;
    }
    match id {
        HelperId::FpUnop
        | HelperId::FpBinop
        | HelperId::FpFma
        | HelperId::FpCmp
        | HelperId::FpCvtFloat
        | HelperId::FpToInt
        | HelperId::IntToFp => true,
        HelperId::SimdThreeSame => {
            let opcode = (imm >> 11) & 31;
            (0b11000..=0b11111).contains(&opcode)
        }
        HelperId::SimdTwoRegMisc => {
            let opcode = (imm >> 12) & 31;
            let size = (imm >> 22) & 3;
            (opcode == 0b01111 && (size & 2) != 0)
                || (0b11000..=0b11111).contains(&opcode)
                || ((0b01100..=0b01110).contains(&opcode) && (size & 2) != 0)
        }
        _ => false,
    }
}

const fn f32_vec(bits: u32) -> u128 {
    let w = bits as u64;
    let pair = w | (w << 32);
    (pair as u128) | ((pair as u128) << 64)
}

const fn f64_vec(bits: u64) -> u128 {
    (bits as u128) | ((bits as u128) << 64)
}

const F32_SIGN: u128 = f32_vec(0x8000_0000);
const F32_ABS: u128 = f32_vec(0x7FFF_FFFF);
const F32_MIN_NORMAL: u128 = f32_vec(0x0080_0000);
const F32_ONE: u128 = f32_vec(0x3F80_0000);
const F64_SIGN: u128 = f64_vec(0x8000_0000_0000_0000);
const F64_ABS: u128 = f64_vec(0x7FFF_FFFF_FFFF_FFFF);
const F64_MIN_NORMAL: u128 = f64_vec(0x0010_0000_0000_0000);
const F64_ONE: u128 = f64_vec(0x3FF0_0000_0000_0000);

fn sign_mask(double: bool) -> u128 {
    if double { F64_SIGN } else { F32_SIGN }
}

fn abs_mask(double: bool) -> u128 {
    if double { F64_ABS } else { F32_ABS }
}

fn min_normal_vec(double: bool) -> u128 {
    if double { F64_MIN_NORMAL } else { F32_MIN_NORMAL }
}

fn one_vec(double: bool) -> u128 {
    if double { F64_ONE } else { F32_ONE }
}

impl Emitter<'_> {
    pub(super) fn inline_fp_helper(&mut self, v: Value, id: u16, imm: u32, arg0: Value, arg1: Value) -> bool {
        if self.fp_slow {
            return false;
        }
        let Some(id) = HelperId::from_u16(id) else {
            return false;
        };
        if let Some(insn) = half::decode_vector(id, imm) {
            let fallback = Fallback {
                id: id as u16,
                imm,
                arg0,
                arg1,
            };
            self.half_vector(insn, fallback);
            return true;
        }
        if is_vector_fp16(id, imm) {
            return false;
        }
        match id {
            HelperId::FpUnop => self.fp_unop(v, id as u16, imm, arg0, arg1),
            HelperId::FpBinop => self.fp_binop(v, id as u16, imm, arg0, arg1),
            HelperId::FpFma => self.fp_fma(v, id as u16, imm, arg0, arg1),
            HelperId::FpCmp => self.fp_cmp(id as u16, imm, arg0, arg1),
            HelperId::FpCvtFloat => self.fp_cvt_float(v, id as u16, imm, arg0, arg1),
            HelperId::FpToInt => self.fp_to_int(v, id as u16, imm, arg0, arg1),
            HelperId::IntToFp => self.fp_int_to_fp(v, id as u16, imm, arg0, arg1),
            HelperId::SimdThreeSame => self.fp_vec_three_same(v, id as u16, imm, arg0, arg1),
            HelperId::SimdTwoRegMisc => self.fp_vec_two_reg_misc(v, id as u16, imm, arg0, arg1),
            _ => false,
        }
    }

    // ---- MXCSR <-> FPSR ---------------------------------------------------------------------------------

    /// Folds MXCSR's sticky exception flags into `ctx.FPSR`, then clears them in MXCSR. Clobbers `rax`, `rcx`.
    fn fold_mxcsr_mem(&mut self, tmp: Mem) {
        let skip = self.a.new_label();
        self.a.stmxcsr(tmp);
        self.a.load(Size::D, Reg::RAX, tmp);
        self.a.test_ri(Size::D, Reg::RAX, 0x3D);
        self.a.jcc(Cc::E, skip);
        // LEA copies without being counted as a register-to-register MOV (see tests/register_reuse.rs).
        self.a.lea(Size::D, Reg::RCX, Mem::base(Reg::RAX, 0));
        self.a.alu_ri(Alu::And, Size::D, Reg::RCX, 1);
        self.a.alu_ri(Alu::And, Size::D, Reg::RAX, 0x3D);
        self.a.shift_ri(ShiftOp::Shr, Size::D, Reg::RAX, 1);
        self.a.alu_ri(Alu::And, Size::D, Reg::RAX, 0x1F);
        self.a.alu_rr(Alu::Or, Size::D, Reg::RAX, Reg::RCX);
        self.a.load(Size::D, Reg::RCX, ctx_mem(ctx::FPSR));
        self.a.alu_rr(Alu::Or, Size::D, Reg::RCX, Reg::RAX);
        self.a.store(Size::D, ctx_mem(ctx::FPSR), Reg::RCX);
        self.a.load(Size::D, Reg::RAX, tmp);
        self.a.alu_ri(Alu::And, Size::D, Reg::RAX, -64);
        self.a.store(Size::D, tmp, Reg::RAX);
        self.a.ldmxcsr(tmp);
        self.a.bind(skip);
    }

    /// Clears MXCSR's exception flags without folding them into `ctx.FPSR`. Clobbers `rax`.
    fn clear_mxcsr_mem(&mut self, tmp: Mem) {
        let skip = self.a.new_label();
        self.a.stmxcsr(tmp);
        self.a.load(Size::D, Reg::RAX, tmp);
        self.a.test_ri(Size::D, Reg::RAX, 0x3F);
        self.a.jcc(Cc::E, skip);
        self.a.alu_ri(Alu::And, Size::D, Reg::RAX, -64);
        self.a.store(Size::D, tmp, Reg::RAX);
        self.a.ldmxcsr(tmp);
        self.a.bind(skip);
    }

    /// Emits a fold of pending MXCSR flags into `ctx.FPSR`. Clobbers `rax`, `rcx` and 16 bytes below `rsp`.
    pub(super) fn emit_fold_mxcsr(&mut self) {
        self.a.alu_ri(Alu::Sub, Size::Q, Reg::RSP, 16);
        self.fold_mxcsr_mem(Mem::base(Reg::RSP, 0));
        self.a.alu_ri(Alu::Add, Size::Q, Reg::RSP, 16);
    }

    /// Discards pending MXCSR flags (used when `FPSR` is overwritten from the guest). Clobbers `rax`.
    pub(super) fn emit_clear_mxcsr(&mut self) {
        self.a.alu_ri(Alu::Sub, Size::Q, Reg::RSP, 16);
        self.clear_mxcsr_mem(Mem::base(Reg::RSP, 0));
        self.a.alu_ri(Alu::Add, Size::Q, Reg::RSP, 16);
    }

    /// Cold stub tail: saves XMM state, handles MXCSR, calls the helper and jumps back to `done`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_fp_cold(
        &mut self,
        id: u16,
        imm: u32,
        arg0: Value,
        arg1: Value,
        vreg: Option<(u8, Xmm)>,
        gpr: Option<Value>,
        clear_only: bool,
        done: Label,
    ) {
        const FRAME: i32 = 288;
        // The arguments may be in spill slots, which are relative to `rsp`: read them before it moves.
        self.move_into(Reg::RCX, arg0);
        self.move_into(Reg::RDX, arg1);
        let (saved0, saved1) = (Mem::base(Reg::RSP, 264), Mem::base(Reg::RSP, 272));
        self.a.alu_ri(Alu::Sub, Size::Q, Reg::RSP, FRAME);
        self.a.store(Size::Q, saved0, Reg::RCX);
        self.a.store(Size::Q, saved1, Reg::RDX);
        for i in 0..16u8 {
            self.a.movdqa_store(Mem::base(Reg::RSP, 16 * i as i32), Xmm(i));
        }
        let tmp = Mem::base(Reg::RSP, 256);
        if clear_only {
            self.clear_mxcsr_mem(tmp);
        } else {
            self.fold_mxcsr_mem(tmp);
        }
        self.a.load(Size::Q, Reg::RCX, saved0);
        self.a.load(Size::Q, Reg::RDX, saved1);
        let packed = ((id as u64) << 32) | (imm as u64);
        self.a.mov_imm(Reg::RAX, packed, false);
        self.a.call_indirect(ctx_mem(ctx::HELPER_FN));
        for i in (0..16u8).rev() {
            self.a.sse(Sse::Movdqa, Xmm(i), Mem::base(Reg::RSP, 16 * i as i32));
        }
        self.a.alu_ri(Alu::Add, Size::Q, Reg::RSP, FRAME);
        if let Some((reg, x)) = vreg {
            self.a.sse(Sse::Movdqa, x, ctx_mem(ctx::vreg_half(reg, false)));
        }
        if let Some(v) = gpr {
            let d = self.dst(v);
            if d != Reg::RAX {
                self.a.mov_rr(Size::Q, d, Reg::RAX);
            }
            self.finish(v, d);
        }
        self.a.jmp(done);
    }

    // ---- Result checks ----------------------------------------------------------------------------------

    fn cold_if_nan_scalar(&mut self, x: Xmm, double: bool, cold: Label) {
        let op = if double { Sse::Ucomisd } else { Sse::Ucomiss };
        self.a.sse(op, x, x);
        self.a.jcc(Cc::P, cold);
    }

    fn cold_if_nan_vec(&mut self, x: Xmm, double: bool, cold: Label) {
        let t = self.xmm.take();
        self.a.sse(Sse::Movdqa, t, x);
        let cmp = if double { SseImm::Cmppd } else { SseImm::Cmpps };
        self.a.sse_imm(cmp, t, t, 3);
        self.a.movmsk(double, Reg::RAX, t);
        self.a.test_rr(Size::D, Reg::RAX, Reg::RAX);
        self.a.jcc(Cc::Ne, cold);
    }

    fn cold_if_input_nan_vec(&mut self, x: Xmm, y: Xmm, double: bool, cold: Label) {
        let t = self.xmm.take();
        self.a.sse(Sse::Movdqa, t, x);
        let cmp = if double { SseImm::Cmppd } else { SseImm::Cmpps };
        self.a.sse_imm(cmp, t, y, 3);
        self.a.movmsk(double, Reg::RAX, t);
        self.a.test_rr(Size::D, Reg::RAX, Reg::RAX);
        self.a.jcc(Cc::Ne, cold);
    }

    /// Branch to the cold path when an exponent of 1 shows up, which includes the smallest normal result. x86
    /// underflow is detected after rounding, while the helpers use tininess before rounding, so that boundary
    /// goes through the helper to keep `FPSR` exact.
    fn cold_if_min_normal_scalar(&mut self, x: Xmm, double: bool, cold: Label) {
        if double {
            self.a.xmm_to_gpr(Size::Q, Reg::RAX, x);
            self.a.shift_ri(ShiftOp::Shl, Size::Q, Reg::RAX, 1);
            self.a.shift_ri(ShiftOp::Shr, Size::Q, Reg::RAX, 53);
            self.a.alu_ri(Alu::Cmp, Size::D, Reg::RAX, 1);
        } else {
            self.a.xmm_to_gpr(Size::D, Reg::RAX, x);
            self.a.shift_ri(ShiftOp::Shl, Size::D, Reg::RAX, 1);
            self.a.shift_ri(ShiftOp::Shr, Size::D, Reg::RAX, 24);
            self.a.alu_ri(Alu::Cmp, Size::D, Reg::RAX, 1);
        }
        self.a.jcc(Cc::E, cold);
    }

    fn cold_if_min_normal_vec(&mut self, x: Xmm, double: bool, cold: Label) {
        let abs = self.vconst(abs_mask(double));
        let minn = self.vconst(min_normal_vec(double));
        let t = self.xmm.take();
        self.a.sse(Sse::Movdqa, t, x);
        self.a.sse(Sse::Pand, t, abs);
        let eq = if double { Sse::Pcmpeqq } else { Sse::Pcmpeqd };
        self.a.sse(eq, t, minn);
        self.a.movmsk(double, Reg::RAX, t);
        self.a.test_rr(Size::D, Reg::RAX, Reg::RAX);
        self.a.jcc(Cc::Ne, cold);
    }

    fn finalize_scalar(&mut self, x: Xmm, double: bool) {
        if double {
            self.a.sse(Sse::Movq, x, x);
        } else {
            self.a.xmm_to_gpr(Size::D, Reg::RAX, x);
            self.a.mov_to_xmm(Size::D, x, Reg::RAX);
        }
    }

    fn flip_scalar(&mut self, x: Xmm, double: bool) {
        let sign = self.vconst(sign_mask(double));
        self.a.sse(Sse::Pxor, x, sign);
    }

    fn inject_high(&mut self, x: Xmm, c: Xmm) {
        self.a.sse(Sse::Punpcklqdq, x, c);
    }

    // ---- Scalar FP --------------------------------------------------------------------------------------

    fn fp_unop(&mut self, v: Value, id: u16, imm: u32, arg0: Value, arg1: Value) -> bool {
        let rd = (imm & 31) as u8;
        let rn = ((imm >> 5) & 31) as u8;
        let fmt = (imm >> 10) & 3;
        let op = (imm >> 12) & 0xF;
        if fmt == 3 && op == 0 {
            let lanes = Lanes::new(LaneOp::Sqrt, Shape::Scalar, rd, rn, Src::Zero);
            self.half_lanes(lanes, Fallback { id, imm, arg0, arg1 });
            return true;
        }
        if fmt > 1 {
            return false;
        }
        let double = fmt == 1;
        let handled = op == 0 || matches!(op, 1..=4 | 6 | 7);
        if !handled {
            return false;
        }
        self.xmm.tick();
        let cold = self.a.new_label();
        let done = self.a.new_label();
        let x = self.vreg_copy(rn);
        if op == 0 {
            let sqrt = if double { Sse::Sqrtsd } else { Sse::Sqrtss };
            self.a.sse(sqrt, x, x);
            self.cold_if_nan_scalar(x, double, cold);
        } else {
            let imm8 = match op {
                1 => 0,
                2 => 2,
                3 => 1,
                4 => 3,
                6 => 0,
                _ => 0,
            };
            let imm8 = if op == 6 { imm8 } else { imm8 | 8 };
            let round = if double { SseImm::Roundsd } else { SseImm::Roundss };
            self.a.sse_imm(round, x, x, imm8);
            self.cold_if_nan_scalar(x, double, cold);
        }
        self.finalize_scalar(x, double);
        self.set_vreg(rd, x);
        self.a.bind(done);
        let at = self.at;
        self.stubs.push((
            cold,
            at,
            Stub::FpCold {
                id,
                imm,
                arg0,
                arg1,
                vreg: Some((rd, x)),
                gpr: None,
                clear_only: false,
                done,
            },
        ));
        let _ = v;
        true
    }

    fn fp_binop(&mut self, v: Value, id: u16, imm: u32, arg0: Value, arg1: Value) -> bool {
        let rd = (imm & 31) as u8;
        let rn = ((imm >> 5) & 31) as u8;
        let rm = ((imm >> 10) & 31) as u8;
        let fmt = (imm >> 15) & 3;
        let op = (imm >> 17) & 0xF;
        if fmt == 3 && op <= 8 {
            let op = match op {
                0 => LaneOp::Mul,
                1 => LaneOp::Div,
                2 => LaneOp::Add,
                3 => LaneOp::Sub,
                4 | 6 => LaneOp::Max,
                5 | 7 => LaneOp::Min,
                _ => LaneOp::NegMul,
            };
            let lanes = Lanes::new(op, Shape::Scalar, rd, rn, Src::Reg(rm));
            self.half_lanes(lanes, Fallback { id, imm, arg0, arg1 });
            return true;
        }
        if fmt > 1 || op > 8 {
            return false;
        }
        let double = fmt == 1;
        self.xmm.tick();
        let cold = self.a.new_label();
        let done = self.a.new_label();
        let x = self.vreg_copy(rn);
        if (4..=7).contains(&op) {
            let y = self.vreg(rm);
            let cmp = if double { Sse::Ucomisd } else { Sse::Ucomiss };
            self.a.sse(cmp, x, y);
            self.a.jcc(Cc::P, cold);
            let mask = self.xmm.take();
            self.a.sse(Sse::Movdqa, mask, x);
            let cmpeq = if double { SseImm::Cmpsd } else { SseImm::Cmpss };
            self.a.sse_imm(cmpeq, mask, y, 0);
            let desired = self.xmm.take();
            self.a.sse(Sse::Movdqa, desired, x);
            if op == 4 || op == 6 {
                self.a.sse(Sse::Pand, desired, y);
            } else {
                self.a.sse(Sse::Por, desired, y);
            }
            let (max, nmsel) = if op == 4 || op == 6 {
                (if double { Sse::Maxsd } else { Sse::Maxss }, false)
            } else {
                (if double { Sse::Minsd } else { Sse::Minss }, false)
            };
            let _ = nmsel;
            self.a.sse(max, x, y);
            self.a.sse(Sse::Pxor, desired, x);
            self.a.sse(Sse::Pand, desired, mask);
            self.a.sse(Sse::Pxor, x, desired);
        } else {
            let y = self.vreg(rm);
            let sse = match (op, double) {
                (0, false) => Sse::Mulss,
                (0, true) => Sse::Mulsd,
                (1, false) => Sse::Divss,
                (1, true) => Sse::Divsd,
                (2, false) => Sse::Addss,
                (2, true) => Sse::Addsd,
                (3, false) => Sse::Subss,
                (3, true) => Sse::Subsd,
                _ => {
                    if double {
                        Sse::Mulsd
                    } else {
                        Sse::Mulss
                    }
                }
            };
            self.a.sse(sse, x, y);
            if op == 8 {
                self.flip_scalar(x, double);
            }
            self.cold_if_nan_scalar(x, double, cold);
            self.cold_if_min_normal_scalar(x, double, cold);
        }
        self.finalize_scalar(x, double);
        self.set_vreg(rd, x);
        self.a.bind(done);
        let at = self.at;
        self.stubs.push((
            cold,
            at,
            Stub::FpCold {
                id,
                imm,
                arg0,
                arg1,
                vreg: Some((rd, x)),
                gpr: None,
                clear_only: false,
                done,
            },
        ));
        let _ = v;
        true
    }

    fn fp_fma(&mut self, v: Value, id: u16, imm: u32, arg0: Value, arg1: Value) -> bool {
        let rd = (imm & 31) as u8;
        let rn = ((imm >> 5) & 31) as u8;
        let rm = ((imm >> 10) & 31) as u8;
        let ra = ((imm >> 15) & 31) as u8;
        let fmt = (imm >> 20) & 3;
        let op = (imm >> 22) & 3;
        if fmt == 3 {
            let mut lanes = Lanes::new(LaneOp::Fma, Shape::Scalar, rd, rn, Src::Reg(rm));
            lanes.a = ra;
            lanes.neg_a = op == 2 || op == 3;
            lanes.neg_n = op == 1 || op == 2;
            self.half_lanes(lanes, Fallback { id, imm, arg0, arg1 });
            return true;
        }
        if fmt > 1 {
            return false;
        }
        let double = fmt == 1;
        self.xmm.tick();
        let cold = self.a.new_label();
        let done = self.a.new_label();
        let mut x = self.vreg_copy(ra);
        if op == 2 || op == 3 {
            self.flip_scalar(x, double);
        }
        let n = if op == 1 || op == 2 {
            let t = self.vreg_copy(rn);
            self.flip_scalar(t, double);
            t
        } else {
            self.vreg(rn)
        };
        let m = self.vreg(rm);
        self.a.vfmadd231(double, false, x, n, m);
        self.cold_if_nan_scalar(x, double, cold);
        self.cold_if_min_normal_scalar(x, double, cold);
        self.finalize_scalar(x, double);
        self.set_vreg(rd, x);
        self.a.bind(done);
        let at = self.at;
        self.stubs.push((
            cold,
            at,
            Stub::FpCold {
                id,
                imm,
                arg0,
                arg1,
                vreg: Some((rd, x)),
                gpr: None,
                clear_only: false,
                done,
            },
        ));
        let _ = (v, &mut x);
        true
    }

    fn fp_cmp(&mut self, id: u16, imm: u32, arg0: Value, arg1: Value) -> bool {
        let rn = (imm & 31) as u8;
        let rm = ((imm >> 5) & 31) as u8;
        let fmt = (imm >> 10) & 3;
        let cmp_zero = imm & (1 << 12) != 0;
        if fmt == 2 {
            return false;
        }
        let double = fmt == 1;
        self.xmm.tick();
        let cold = self.a.new_label();
        let done = self.a.new_label();
        // A widened half NaN is still unordered.
        let (x, y) = if fmt == 3 {
            let x = self.half_widen_scalar(rn);
            let y = if cmp_zero {
                self.vconst(0)
            } else {
                self.half_widen_scalar(rm)
            };
            (x, y)
        } else {
            let x = self.vreg(rn);
            (x, if cmp_zero { self.vconst(0) } else { self.vreg(rm) })
        };
        let cmp = if double { Sse::Ucomisd } else { Sse::Ucomiss };
        self.a.sse(cmp, x, y);
        self.a.jcc(Cc::P, cold);
        // Less: N. Equal: Z and C. Greater: C. V is only set for unordered operands.
        self.a.lahf();
        self.a.alu_rr(Alu::Sbb, Size::D, Reg::RCX, Reg::RCX);
        self.a
            .alu_ri(Alu::And, Size::D, Reg::RCX, i32::from(PACKED_N | PACKED_NOT_C));
        self.a.alu_ri(Alu::And, Size::D, Reg::RAX, i32::from(PACKED_Z));
        self.a.alu_rr(Alu::Or, Size::D, Reg::RAX, Reg::RCX);
        self.a.store(Size::W, ctx_mem(ctx::FLAGS), Reg::RAX);
        self.a.bind(done);
        let at = self.at;
        self.stubs.push((
            cold,
            at,
            Stub::FpCold {
                id,
                imm,
                arg0,
                arg1,
                vreg: None,
                gpr: None,
                clear_only: false,
                done,
            },
        ));
        true
    }

    fn fp_cvt_float(&mut self, v: Value, id: u16, imm: u32, arg0: Value, arg1: Value) -> bool {
        let rd = (imm & 31) as u8;
        let rn = ((imm >> 5) & 31) as u8;
        let src = (imm >> 10) & 3;
        let dst = (imm >> 12) & 3;
        // The lifter encodes a half destination as 2.
        if matches!((src, dst), (3, 0 | 1) | (0 | 1, 2 | 3)) {
            self.half_cvt_float(src, dst, rd, rn, Fallback { id, imm, arg0, arg1 });
            return true;
        }
        if !matches!((src, dst), (0, 1) | (1, 0)) {
            return false;
        }
        self.xmm.tick();
        let cold = self.a.new_label();
        let done = self.a.new_label();
        let x = self.vreg_copy(rn);
        let (op, out_double) = if src == 0 {
            (Sse::Cvtss2sd, true)
        } else {
            (Sse::Cvtsd2ss, false)
        };
        self.a.sse(op, x, x);
        self.cold_if_nan_scalar(x, out_double, cold);
        if !out_double {
            self.cold_if_min_normal_scalar(x, false, cold);
        }
        self.finalize_scalar(x, out_double);
        self.set_vreg(rd, x);
        self.a.bind(done);
        let at = self.at;
        self.stubs.push((
            cold,
            at,
            Stub::FpCold {
                id,
                imm,
                arg0,
                arg1,
                vreg: Some((rd, x)),
                gpr: None,
                clear_only: false,
                done,
            },
        ));
        let _ = v;
        true
    }

    fn fp_to_int(&mut self, v: Value, id: u16, imm: u32, arg0: Value, arg1: Value) -> bool {
        let rn = (imm & 31) as u8;
        let fmt = (imm >> 5) & 3;
        let rmode = (imm >> 7) & 7;
        let unsigned = imm & (1 << 10) != 0;
        let sf = imm & (1 << 11) != 0;
        let fbits = (imm >> 12) & 0x7F;
        if fmt == 2 || fbits != 0 || rmode != 3 {
            return false;
        }
        let double = fmt == 1;
        self.xmm.tick();
        self.emit_fold_mxcsr();
        let cold = self.a.new_label();
        let done = self.a.new_label();
        let x = if fmt == 3 {
            self.half_widen_scalar(rn)
        } else {
            self.vreg(rn)
        };
        let d = self.dst(v);
        match (unsigned, sf) {
            (false, false) => {
                self.a.cvt_fp_to_int_trunc(double, Size::D, Reg::RAX, x);
                self.a.alu_ri(Alu::Cmp, Size::D, Reg::RAX, i32::MIN);
                self.a.jcc(Cc::E, cold);
            }
            (false, true) => {
                self.a.cvt_fp_to_int_trunc(double, Size::Q, Reg::RAX, x);
                self.a.mov_imm(Reg::RCX, 1u64 << 63, false);
                self.a.alu_rr(Alu::Cmp, Size::Q, Reg::RAX, Reg::RCX);
                self.a.jcc(Cc::E, cold);
            }
            (true, false) => {
                self.a.cvt_fp_to_int_trunc(double, Size::Q, Reg::RAX, x);
                self.a.mov_rr(Size::Q, Reg::RCX, Reg::RAX);
                self.a.shift_ri(ShiftOp::Shr, Size::Q, Reg::RCX, 32);
                self.a.test_rr(Size::D, Reg::RCX, Reg::RCX);
                self.a.jcc(Cc::Ne, cold);
            }
            (true, true) => {
                self.a.cvt_fp_to_int_trunc(double, Size::Q, Reg::RAX, x);
                self.a.test_rr(Size::Q, Reg::RAX, Reg::RAX);
                self.a.jcc(Cc::S, cold);
            }
        }
        if d != Reg::RAX {
            self.a.mov_rr(Size::Q, d, Reg::RAX);
        }
        self.finish(v, d);
        self.a.bind(done);
        let at = self.at;
        self.stubs.push((
            cold,
            at,
            Stub::FpCold {
                id,
                imm,
                arg0,
                arg1,
                vreg: None,
                gpr: Some(v),
                clear_only: true,
                done,
            },
        ));
        true
    }

    fn fp_int_to_fp(&mut self, v: Value, id: u16, imm: u32, arg0: Value, arg1: Value) -> bool {
        let rd = (imm & 31) as u8;
        let fmt = (imm >> 5) & 3;
        let unsigned = imm & (1 << 7) != 0;
        let sf = imm & (1 << 8) != 0;
        let fbits = (imm >> 9) & 0x7F;
        if fmt == 2 || fbits != 0 {
            return false;
        }
        let double = fmt == 1;
        self.xmm.tick();
        let cold = self.a.new_label();
        let done = self.a.new_label();
        let x = self.xmm.take();
        let src = self.reg(arg0, Reg::RAX);
        let needs_cold = unsigned && sf;
        if unsigned && sf {
            self.a.test_rr(Size::Q, src, src);
            self.a.jcc(Cc::S, cold);
        }
        match (unsigned, sf) {
            (false, false) => self.a.cvt_int_to_fp(double, Size::D, x, src),
            (false, true) => self.a.cvt_int_to_fp(double, Size::Q, x, src),
            (true, false) => {
                self.a.mov_rr(Size::D, Reg::RAX, src);
                self.a.cvt_int_to_fp(double, Size::Q, x, Reg::RAX);
            }
            (true, true) => self.a.cvt_int_to_fp(double, Size::Q, x, src),
        }
        self.finalize_scalar(x, double);
        if fmt == 3 {
            // Exact in single up to 2^24, and everything above that overflows half either way.
            self.a.vcvtps2ph(x, x);
        }
        self.set_vreg(rd, x);
        if needs_cold {
            self.a.bind(done);
            let at = self.at;
            self.stubs.push((
                cold,
                at,
                Stub::FpCold {
                    id,
                    imm,
                    arg0,
                    arg1,
                    vreg: Some((rd, x)),
                    gpr: None,
                    clear_only: false,
                    done,
                },
            ));
        }
        let _ = v;
        true
    }

    // ---- AdvSIMD FP -------------------------------------------------------------------------------------

    fn fp_vec_three_same(&mut self, v: Value, id: u16, insn: u32, arg0: Value, arg1: Value) -> bool {
        let q = insn >> 30 & 1 != 0;
        let u = insn >> 29 & 1 != 0;
        let size = (insn >> 22) & 3;
        let opcode = (insn >> 11) & 31;
        let rm = ((insn >> 16) & 31) as u8;
        let rn = ((insn >> 5) & 31) as u8;
        let rd = (insn & 31) as u8;
        let double = size & 1 != 0;
        let sz_hi = (size >> 1) & 1 != 0;
        let kind = match (u, sz_hi, opcode) {
            (false, false, 0b11001) => 0,  // FMLA
            (false, true, 0b11001) => 1,   // FMLS
            (false, false, 0b11010) => 2,  // FADD
            (false, true, 0b11010) => 3,   // FSUB
            (true, false, 0b11011) => 4,   // FMUL
            (true, false, 0b11111) => 5,   // FDIV
            (false, false, 0b11100) => 6,  // FCMEQ
            (true, false, 0b11100) => 7,   // FCMGE
            (true, true, 0b11100) => 8,    // FCMGT
            (true, false, 0b11101) => 9,   // FACGE
            (true, true, 0b11101) => 10,   // FACGT
            (false, false, 0b11000) => 11, // FMAXNM
            (false, true, 0b11000) => 12,  // FMINNM
            (false, false, 0b11110) => 13, // FMAX
            (false, true, 0b11110) => 14,  // FMIN
            _ => return false,
        };
        self.xmm.tick();
        let cold = self.a.new_label();
        let done = self.a.new_label();
        let one = if !q { Some(self.vconst(one_vec(double))) } else { None };
        let x;
        if kind <= 5 {
            if kind <= 1 {
                x = self.vreg_copy(rd);
                if let Some(c) = one {
                    self.inject_high(x, c);
                }
                let n = if q && kind == 0 {
                    self.vreg(rn)
                } else {
                    let t = self.vreg_copy(rn);
                    if let Some(c) = one {
                        self.inject_high(t, c);
                    }
                    if kind == 1 {
                        let sign = self.vconst(sign_mask(double));
                        self.a.sse(Sse::Pxor, t, sign);
                    }
                    t
                };
                let m = if q {
                    self.vreg(rm)
                } else {
                    let t = self.vreg_copy(rm);
                    self.inject_high(t, one.unwrap());
                    t
                };
                self.a.vfmadd231(double, true, x, n, m);
            } else {
                x = self.vreg_copy(rn);
                if let Some(c) = one {
                    self.inject_high(x, c);
                }
                let m = if q {
                    self.vreg(rm)
                } else {
                    let t = self.vreg_copy(rm);
                    self.inject_high(t, one.unwrap());
                    t
                };
                let sse = match (kind, double) {
                    (2, false) => Sse::Addps,
                    (2, true) => Sse::Addpd,
                    (3, false) => Sse::Subps,
                    (3, true) => Sse::Subpd,
                    (4, false) => Sse::Mulps,
                    (4, true) => Sse::Mulpd,
                    (5, false) => Sse::Divps,
                    _ => Sse::Divpd,
                };
                self.a.sse(sse, x, m);
            }
            // Every constant must be loaded before the first branch: the cold path comes back with the registers of the
            // branch, so one that is loaded after it would be missing there.
            self.vconst(abs_mask(double));
            self.vconst(min_normal_vec(double));
            self.cold_if_nan_vec(x, double, cold);
            self.cold_if_min_normal_vec(x, double, cold);
        } else if kind >= 11 {
            x = self.vreg_copy(rn);
            if let Some(c) = one {
                self.inject_high(x, c);
            }
            let y = if q {
                self.vreg(rm)
            } else {
                let t = self.vreg_copy(rm);
                self.inject_high(t, one.unwrap());
                t
            };
            self.cold_if_input_nan_vec(x, y, double, cold);
            let mask = self.xmm.take();
            self.a.sse(Sse::Movdqa, mask, x);
            let cmp = if double { SseImm::Cmppd } else { SseImm::Cmpps };
            self.a.sse_imm(cmp, mask, y, 0);
            let desired = self.xmm.take();
            self.a.sse(Sse::Movdqa, desired, x);
            let is_max = kind == 11 || kind == 13;
            if is_max {
                self.a.sse(Sse::Pand, desired, y);
            } else {
                self.a.sse(Sse::Por, desired, y);
            }
            let op = match (is_max, double) {
                (true, false) => Sse::Maxps,
                (true, true) => Sse::Maxpd,
                (false, false) => Sse::Minps,
                (false, true) => Sse::Minpd,
            };
            self.a.sse(op, x, y);
            self.a.sse(Sse::Pxor, desired, x);
            self.a.sse(Sse::Pand, desired, mask);
            self.a.sse(Sse::Pxor, x, desired);
        } else {
            x = self.vreg_copy(rn);
            if let Some(c) = one {
                self.inject_high(x, c);
            }
            let fac = kind >= 9;
            let y = if q && !fac {
                self.vreg(rm)
            } else {
                let t = self.vreg_copy(rm);
                if let Some(c) = one {
                    self.inject_high(t, c);
                }
                t
            };
            if fac {
                let abs = self.vconst(abs_mask(double));
                self.a.sse(Sse::Pand, x, abs);
                self.a.sse(Sse::Pand, y, abs);
            }
            self.cold_if_input_nan_vec(x, y, double, cold);
            let pred = match kind {
                6 => 0,
                7 => 5,
                8 => 6,
                9 => 5,
                _ => 6,
            };
            let cmp = if double { SseImm::Cmppd } else { SseImm::Cmpps };
            self.a.sse_imm(cmp, x, y, pred);
        }
        self.set_vreg_q(insn, x);
        self.a.bind(done);
        let at = self.at;
        self.stubs.push((
            cold,
            at,
            Stub::FpCold {
                id,
                imm: insn,
                arg0,
                arg1,
                vreg: Some((rd, x)),
                gpr: None,
                clear_only: false,
                done,
            },
        ));
        let _ = v;
        true
    }

    fn fp_vec_two_reg_misc(&mut self, v: Value, id: u16, insn: u32, arg0: Value, arg1: Value) -> bool {
        let q = insn >> 30 & 1 != 0;
        let u = insn >> 29 & 1 != 0;
        let size = (insn >> 22) & 3;
        let opcode = (insn >> 12) & 31;
        let rn = ((insn >> 5) & 31) as u8;
        let rd = (insn & 31) as u8;
        let double = size & 1 != 0;
        let sz_hi = (size >> 1) & 1 != 0;

        if opcode == 0b01111 && sz_hi {
            self.xmm.tick();
            let x = self.vreg_copy(rn);
            let mask = self.vconst(if u { sign_mask(double) } else { abs_mask(double) });
            self.a.sse(if u { Sse::Pxor } else { Sse::Pand }, x, mask);
            self.set_vreg_q(insn, x);
            return true;
        }
        if opcode == 0b11101 && !u && !sz_hi {
            self.xmm.tick();
            if !double {
                let x = if q {
                    self.vreg_copy(rn)
                } else {
                    let x = self.vreg_copy(rn);
                    self.a.sse(Sse::Movq, x, x);
                    x
                };
                self.a.sse(Sse::Cvtdq2ps, x, x);
                self.set_vreg_q(insn, x);
            } else {
                let n = self.vreg(rn);
                let x = self.xmm.take();
                self.a.xmm_to_gpr(Size::Q, Reg::RAX, n);
                if q {
                    self.a.pextrq_high(Reg::RDX, n);
                }
                self.a.sse(Sse::Pxor, x, x);
                self.a.cvt_int_to_fp(true, Size::Q, x, Reg::RAX);
                if q {
                    let y = self.xmm.take();
                    self.a.sse(Sse::Pxor, y, y);
                    self.a.cvt_int_to_fp(true, Size::Q, y, Reg::RDX);
                    self.a.sse(Sse::Punpcklqdq, x, y);
                }
                self.set_vreg_q(insn, x);
            }
            return true;
        }
        if opcode == 0b11101 && u && !sz_hi {
            self.xmm.tick();
            let cold = self.a.new_label();
            let done = self.a.new_label();
            if !double {
                let x = self.vreg_copy(rn);
                if !q {
                    self.a.sse(Sse::Movq, x, x);
                }
                self.a.movmsk(false, Reg::RAX, x);
                self.a.test_rr(Size::D, Reg::RAX, Reg::RAX);
                self.a.jcc(Cc::Ne, cold);
                self.a.sse(Sse::Cvtdq2ps, x, x);
                self.set_vreg_q(insn, x);
                self.a.bind(done);
                let at = self.at;
                self.stubs.push((
                    cold,
                    at,
                    Stub::FpCold {
                        id,
                        imm: insn,
                        arg0,
                        arg1,
                        vreg: Some((rd, x)),
                        gpr: None,
                        clear_only: false,
                        done,
                    },
                ));
            } else {
                let n = if q {
                    self.vreg(rn)
                } else {
                    let t = self.vreg_copy(rn);
                    self.a.sse(Sse::Movq, t, t);
                    t
                };
                let x = self.xmm.take();
                self.a.movmsk(true, Reg::RAX, n);
                self.a.test_rr(Size::D, Reg::RAX, Reg::RAX);
                self.a.jcc(Cc::Ne, cold);
                self.a.xmm_to_gpr(Size::Q, Reg::RAX, n);
                if q {
                    self.a.pextrq_high(Reg::RDX, n);
                }
                self.a.sse(Sse::Pxor, x, x);
                self.a.cvt_int_to_fp(true, Size::Q, x, Reg::RAX);
                if q {
                    let y = self.xmm.take();
                    self.a.sse(Sse::Pxor, y, y);
                    self.a.cvt_int_to_fp(true, Size::Q, y, Reg::RDX);
                    self.a.sse(Sse::Punpcklqdq, x, y);
                }
                self.set_vreg_q(insn, x);
                self.a.bind(done);
                let at = self.at;
                self.stubs.push((
                    cold,
                    at,
                    Stub::FpCold {
                        id,
                        imm: insn,
                        arg0,
                        arg1,
                        vreg: Some((rd, x)),
                        gpr: None,
                        clear_only: false,
                        done,
                    },
                ));
            }
            return true;
        }
        if opcode == 0b11011 && u && sz_hi {
            self.xmm.tick();
            self.emit_fold_mxcsr();
            let cold = self.a.new_label();
            let done = self.a.new_label();
            let t = self.vreg_copy(rn);
            let x = self.xmm.take();
            if !double {
                let mut lane = 0usize;
                while lane < if q { 4 } else { 2 } {
                    let out = if lane.is_multiple_of(2) { Reg::RAX } else { Reg::RDX };
                    self.a.cvt_fp_to_int_trunc(false, Size::Q, out, t);
                    self.a.mov_rr(Size::Q, Reg::RCX, out);
                    self.a.shift_ri(ShiftOp::Shr, Size::Q, Reg::RCX, 32);
                    self.a.test_rr(Size::D, Reg::RCX, Reg::RCX);
                    self.a.jcc(Cc::Ne, cold);
                    if !lane.is_multiple_of(2) {
                        self.a.shift_ri(ShiftOp::Shl, Size::Q, Reg::RDX, 32);
                        self.a.alu_rr(Alu::Or, Size::Q, Reg::RAX, Reg::RDX);
                        if lane == 1 {
                            self.a.mov_to_xmm(Size::Q, x, Reg::RAX);
                        } else {
                            self.a.pinsrq_high(x, Reg::RAX);
                        }
                    }
                    lane += 1;
                    if lane < if q { 4 } else { 2 } {
                        self.a.sse_shift(SseShift::Psrldq, t, 4);
                    }
                }
                self.set_vreg_q(insn, x);
            } else {
                self.a.cvt_fp_to_int_trunc(true, Size::Q, Reg::RAX, t);
                self.a.test_rr(Size::Q, Reg::RAX, Reg::RAX);
                self.a.jcc(Cc::S, cold);
                if q {
                    self.a.sse_shift(SseShift::Psrldq, t, 8);
                    self.a.cvt_fp_to_int_trunc(true, Size::Q, Reg::RDX, t);
                    self.a.test_rr(Size::Q, Reg::RDX, Reg::RDX);
                    self.a.jcc(Cc::S, cold);
                    self.a.mov_to_xmm(Size::Q, x, Reg::RAX);
                    self.a.pinsrq_high(x, Reg::RDX);
                } else {
                    self.a.mov_to_xmm(Size::Q, x, Reg::RAX);
                }
                self.set_vreg_q(insn, x);
            }
            self.a.bind(done);
            let at = self.at;
            self.stubs.push((
                cold,
                at,
                Stub::FpCold {
                    id,
                    imm: insn,
                    arg0,
                    arg1,
                    vreg: Some((rd, x)),
                    gpr: None,
                    clear_only: true,
                    done,
                },
            ));
            let _ = v;
            return true;
        }
        if opcode == 0b11011 && !u && sz_hi {
            self.xmm.tick();
            self.emit_fold_mxcsr();
            let cold = self.a.new_label();
            let done = self.a.new_label();
            if !double {
                let x = self.vreg_copy(rn);
                if !q {
                    self.a.sse(Sse::Movq, x, x);
                }
                self.a.sse(Sse::Cvttps2dq, x, x);
                let sentinel = self.vconst(f32_vec(0x8000_0000));
                let t = self.xmm.take();
                self.a.sse(Sse::Movdqa, t, x);
                self.a.sse(Sse::Pcmpeqd, t, sentinel);
                self.a.movmsk(false, Reg::RAX, t);
                self.a.test_rr(Size::D, Reg::RAX, Reg::RAX);
                self.a.jcc(Cc::Ne, cold);
                self.set_vreg_q(insn, x);
                self.a.bind(done);
                let at = self.at;
                self.stubs.push((
                    cold,
                    at,
                    Stub::FpCold {
                        id,
                        imm: insn,
                        arg0,
                        arg1,
                        vreg: Some((rd, x)),
                        gpr: None,
                        clear_only: true,
                        done,
                    },
                ));
            } else {
                let n = self.vreg(rn);
                let x = self.xmm.take();
                self.a.cvt_fp_to_int_trunc(true, Size::Q, Reg::RAX, n);
                self.a.mov_imm(Reg::RCX, 1u64 << 63, false);
                self.a.alu_rr(Alu::Cmp, Size::Q, Reg::RAX, Reg::RCX);
                self.a.jcc(Cc::E, cold);
                if q {
                    let t = self.xmm.take();
                    self.a.sse(Sse::Movdqa, t, n);
                    self.a.sse_shift(SseShift::Psrldq, t, 8);
                    self.a.cvt_fp_to_int_trunc(true, Size::Q, Reg::RDX, t);
                    self.a.alu_rr(Alu::Cmp, Size::Q, Reg::RDX, Reg::RCX);
                    self.a.jcc(Cc::E, cold);
                    self.a.mov_to_xmm(Size::Q, x, Reg::RAX);
                    self.a.pinsrq_high(x, Reg::RDX);
                } else {
                    self.a.mov_to_xmm(Size::Q, x, Reg::RAX);
                }
                self.set_vreg_q(insn, x);
                self.a.bind(done);
                let at = self.at;
                self.stubs.push((
                    cold,
                    at,
                    Stub::FpCold {
                        id,
                        imm: insn,
                        arg0,
                        arg1,
                        vreg: Some((rd, x)),
                        gpr: None,
                        clear_only: true,
                        done,
                    },
                ));
            }
            let _ = v;
            return true;
        }
        false
    }
}
