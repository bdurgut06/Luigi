//! ARMv8.0-A AdvSIMD (vector and scalar-SIMD) pure-integer execution helpers.
//!
//! `imm` carries the raw A64 instruction word directly (bits 31:0), keeping the lifter compact and
//! guaranteeing exact correspondence with the Arm ARM encoding tables.

use crate::crypto::{pmull8, pmull64};
use crate::fp::{
    self, Fmt, RMode, fabd, fadd, fcmp, fcvt_float, fdiv, ffma, fminmax, fminmaxnm, fmul, fmulx, fp_to_int, fpcr_rmode,
    frecpe, frecps, frecpx, frint, frsqrte, frsqrts, fsqrt, fsub, int_to_fp, urecpe, ursqrte,
};
use crate::{FPSR_QC, FpState};

#[inline]
fn bits(x: u32, hi: u32, lo: u32) -> u32 {
    (x >> lo) & ((1 << (hi - lo + 1)) - 1)
}

#[inline]
fn bit(x: u32, n: u32) -> bool {
    (x >> n) & 1 == 1
}

#[inline]
fn read_lane_u(v: u128, esize: u32, i: usize) -> u64 {
    let shift = i as u32 * esize;
    if esize == 64 {
        (v >> shift) as u64
    } else {
        ((v >> shift) as u64) & ((1u64 << esize) - 1)
    }
}

#[inline]
fn read_lane_s(v: u128, esize: u32, i: usize) -> i64 {
    let u = read_lane_u(v, esize, i);
    if esize == 64 {
        u as i64
    } else {
        ((u as i64) << (64 - esize)) >> (64 - esize)
    }
}

#[inline]
fn write_lane(v: &mut u128, esize: u32, i: usize, val: u64) {
    let shift = i as u32 * esize;
    let mask: u128 = if esize == 64 {
        u64::MAX as u128
    } else {
        (1u128 << esize) - 1
    };
    *v = (*v & !(mask << shift)) | (((val as u128) & mask) << shift);
}

#[inline]
fn lane_mask(esize: u32) -> u64 {
    if esize == 64 { u64::MAX } else { (1u64 << esize) - 1 }
}

#[inline]
fn signed_sat(val: i128, bits: u32, fpsr: &mut u32) -> u64 {
    let max = (1i128 << (bits - 1)) - 1;
    let min = -(1i128 << (bits - 1));
    if val > max {
        *fpsr |= FPSR_QC;
        max as u64
    } else if val < min {
        *fpsr |= FPSR_QC;
        (min as u64) & lane_mask(bits)
    } else {
        (val as u64) & lane_mask(bits)
    }
}

#[inline]
fn unsigned_sat(val: i128, bits: u32, fpsr: &mut u32) -> u64 {
    let max = if bits == 64 {
        u64::MAX as i128
    } else {
        (1i128 << bits) - 1
    };
    if val > max {
        *fpsr |= FPSR_QC;
        max as u64
    } else if val < 0 {
        *fpsr |= FPSR_QC;
        0
    } else {
        val as u64
    }
}

#[inline]
fn unsigned_sat_u128(val: u128, bits: u32, fpsr: &mut u32) -> u64 {
    let max = if bits == 64 {
        u64::MAX as u128
    } else {
        (1u128 << bits) - 1
    };
    if val > max {
        *fpsr |= FPSR_QC;
        max as u64
    } else {
        val as u64
    }
}

#[inline]
fn sqdmul_helper(a: i64, b: i64, esize: u32, round: bool, fpsr: &mut u32) -> i64 {
    let mut prod = (a as i128) * (b as i128) * 2;
    if round {
        prod += 1i128 << (esize - 1);
    }
    let min = -(1i128 << (esize - 1));
    let max = (1i128 << (esize - 1)) - 1;
    let res = prod >> esize;
    if res > max {
        *fpsr |= FPSR_QC;
        max as i64
    } else if res < min {
        *fpsr |= FPSR_QC;
        min as i64
    } else {
        res as i64
    }
}

#[inline]
fn s_shift_right(val: i64, shift: u32, round: bool) -> i64 {
    if shift == 0 {
        return val;
    }
    if shift >= 64 {
        if round {
            return if shift == 64 && val < 0 {
                let r = (val as i128 + (1i128 << 63)) >> 64;
                r as i64
            } else {
                0
            };
        }
        return if val < 0 { -1 } else { 0 };
    }
    let mut v = val as i128;
    if round {
        v += 1i128 << (shift - 1);
    }
    (v >> shift) as i64
}

#[inline]
fn u_shift_right(val: u64, shift: u32, round: bool) -> u64 {
    if shift == 0 {
        return val;
    }
    if shift >= 64 {
        if round && shift == 64 {
            return ((val as u128 + (1u128 << 63)) >> 64) as u64;
        }
        return 0;
    }
    let mut v = val as u128;
    if round {
        v += 1u128 << (shift - 1);
    }
    (v >> shift) as u64
}

/// Shift left signed saturating: `val << shift` with `shift >= 0`.
#[inline]
fn sqshl_val(val: i64, shift: u32, esize: u32, fpsr: &mut u32) -> u64 {
    if shift >= esize {
        if val == 0 {
            return 0;
        }
        *fpsr |= FPSR_QC;
        return if val > 0 {
            (1u64 << (esize - 1)) - 1
        } else {
            1u64 << (esize - 1)
        };
    }
    signed_sat((val as i128) << shift, esize, fpsr)
}

#[inline]
fn sqshlu_val(val: i64, shift: u32, esize: u32, fpsr: &mut u32) -> u64 {
    if val < 0 {
        *fpsr |= FPSR_QC;
        return 0;
    }
    if shift >= esize {
        if val == 0 {
            return 0;
        }
        *fpsr |= FPSR_QC;
        return lane_mask(esize);
    }
    unsigned_sat_u128((val as u128) << shift, esize, fpsr)
}

#[inline]
fn uqshl_val(val: u64, shift: u32, esize: u32, fpsr: &mut u32) -> u64 {
    if shift >= esize {
        if val == 0 {
            return 0;
        }
        *fpsr |= FPSR_QC;
        return lane_mask(esize);
    }
    unsigned_sat_u128((val as u128) << shift, esize, fpsr)
}

#[inline]
fn simd_fp_fmt(sz_bit: bool) -> Fmt {
    if sz_bit { Fmt::F64 } else { Fmt::F32 }
}

#[inline]
fn decode_immh_esize(immh: u32) -> (u32, u32) {
    if (immh & 8) != 0 {
        (64, 3)
    } else if (immh & 4) != 0 {
        (32, 2)
    } else if (immh & 2) != 0 {
        (16, 1)
    } else {
        (8, 0)
    }
}

/// Helper: execute `exec_shift_imm` on vector (`is_scalar = false`) or scalar (`is_scalar = true`).
pub fn exec_shift_imm(state: &mut FpState<'_>, insn: u32) -> u64 {
    shift_imm_common(state, insn, false)
}

pub fn exec_scalar_shift_imm(state: &mut FpState<'_>, insn: u32) -> u64 {
    shift_imm_common(state, insn, true)
}

fn shift_imm_common(state: &mut FpState<'_>, insn: u32, scalar: bool) -> u64 {
    let q = bit(insn, 30);
    let u = bit(insn, 29);
    let immh = bits(insn, 22, 19);
    let immb = bits(insn, 18, 16);
    let immhb = (immh << 3) | immb;
    let opcode = bits(insn, 15, 11);
    let rn = bits(insn, 9, 5) as usize;
    let rd = bits(insn, 4, 0) as usize;
    let is_narrow = matches!((u, opcode), (false, 0b10000..=0b10011) | (true, 0b10000..=0b10011));
    let is_widen = matches!((u, opcode), (false, 0b10100) | (true, 0b10100));
    let (esize, _sz) = decode_immh_esize(immh);
    let datasize = if scalar {
        esize
    } else if q && !is_narrow && !is_widen {
        128
    } else {
        64
    };
    let elements = (datasize / esize) as usize;
    let shr_amt = (esize * 2).saturating_sub(immhb);
    let shl_amt = immhb.saturating_sub(esize);

    let vn = state.read_v(rn);
    let mut vd = state.read_v(rd);
    let mut res: u128 = if !scalar && is_narrow && q {
        vd // high-half narrowing preserves low 64 bits
    } else {
        0
    };
    let mut out_esize = esize;

    for e in 0..elements {
        let eu = read_lane_u(vn, esize, e);
        let es = read_lane_s(vn, esize, e);
        let du = read_lane_u(vd, esize, e);
        let val: u64 = match (u, opcode) {
            // SSHR / USHR
            (false, 0b00000) => s_shift_right(es, shr_amt, false) as u64,
            (true, 0b00000) => u_shift_right(eu, shr_amt, false),
            // SSRA / USRA
            (false, 0b00010) => du.wrapping_add(s_shift_right(es, shr_amt, false) as u64),
            (true, 0b00010) => du.wrapping_add(u_shift_right(eu, shr_amt, false)),
            // SRSHR / URSHR
            (false, 0b00100) => s_shift_right(es, shr_amt, true) as u64,
            (true, 0b00100) => u_shift_right(eu, shr_amt, true),
            // SRSRA / URSRA
            (false, 0b00110) => du.wrapping_add(s_shift_right(es, shr_amt, true) as u64),
            (true, 0b00110) => du.wrapping_add(u_shift_right(eu, shr_amt, true)),
            // SRI
            (true, 0b01000) => {
                let shifted = u_shift_right(eu, shr_amt, false);
                let mask = if shr_amt >= esize {
                    0
                } else {
                    lane_mask(esize) >> shr_amt
                };
                (du & !mask) | (shifted & mask)
            }
            // SLI
            (true, 0b01010) => {
                let shifted = (eu << shl_amt) & lane_mask(esize);
                let mask = (lane_mask(esize) << shl_amt) & lane_mask(esize);
                (du & !mask) | shifted
            }
            // SHL
            (false, 0b01010) => (eu << shl_amt) & lane_mask(esize),
            // SQSHLU
            (true, 0b01100) => sqshlu_val(es, shl_amt, esize, state.fpsr),
            // SQSHL / UQSHL
            (false, 0b01110) => sqshl_val(es, shl_amt, esize, state.fpsr),
            (true, 0b01110) => uqshl_val(eu, shl_amt, esize, state.fpsr),
            // Narrowing shifts: `esize` is the narrow output width, `in_esize = esize * 2` is the wide input width.
            (false, 0b10000) | (false, 0b10001) => {
                let in_esize = esize * 2;
                let round = opcode & 1 != 0;
                let sh = in_esize - immhb;
                let src = read_lane_u(vn, in_esize, e);
                let r = u_shift_right(src, sh, round) & lane_mask(esize);
                let idx = if q && !scalar { elements + e } else { e };
                write_lane(&mut res, esize, idx, r);
                continue;
            }
            (true, 0b10000) | (true, 0b10001) => {
                // SQSHRUN / SQRSHRUN
                let in_esize = esize * 2;
                let round = opcode & 1 != 0;
                let sh = in_esize - immhb;
                let src = read_lane_s(vn, in_esize, e);
                let v = s_shift_right(src, sh, round) as i128;
                let r = unsigned_sat(v, esize, state.fpsr);
                let idx = if q && !scalar { elements + e } else { e };
                write_lane(&mut res, esize, idx, r);
                continue;
            }
            (false, 0b10010) | (false, 0b10011) => {
                // SQSHRN / SQRSHRN
                let in_esize = esize * 2;
                let round = opcode & 1 != 0;
                let sh = in_esize - immhb;
                let src = read_lane_s(vn, in_esize, e);
                let v = s_shift_right(src, sh, round) as i128;
                let r = signed_sat(v, esize, state.fpsr);
                let idx = if q && !scalar { elements + e } else { e };
                write_lane(&mut res, esize, idx, r);
                continue;
            }
            (true, 0b10010) | (true, 0b10011) => {
                // UQSHRN / UQRSHRN
                let in_esize = esize * 2;
                let round = opcode & 1 != 0;
                let sh = in_esize - immhb;
                let src = read_lane_u(vn, in_esize, e);
                let v = u_shift_right(src, sh, round) as u128;
                let r = unsigned_sat_u128(v, esize, state.fpsr);
                let idx = if q && !scalar { elements + e } else { e };
                write_lane(&mut res, esize, idx, r);
                continue;
            }
            // SSHLL/2 / USHLL/2 (vector only)
            (false, 0b10100) | (true, 0b10100) => {
                let half_idx = if q { elements + e } else { e };
                let src = if u {
                    read_lane_u(vn, esize, half_idx)
                } else {
                    read_lane_s(vn, esize, half_idx) as u64
                };
                out_esize = esize * 2;
                let sh = immhb - esize;
                let r = (src << sh) & lane_mask(out_esize);
                write_lane(&mut res, out_esize, e, r);
                continue;
            }
            // Fixed-point SCVTF / UCVTF (opcode 0b11100)
            (_, 0b11100) => {
                let fmt = match esize {
                    16 => Fmt::F16,
                    64 => Fmt::F64,
                    _ => Fmt::F32,
                };
                let fbits = (esize * 2) - immhb;
                int_to_fp(fmt, eu, esize, u, fbits, *state.fpcr, state.fpsr)
            }
            // Fixed-point FCVTZS / FCVTZU (opcode 0b11111)
            (_, 0b11111) => {
                let fmt = match esize {
                    16 => Fmt::F16,
                    64 => Fmt::F64,
                    _ => Fmt::F32,
                };
                let fbits = (esize * 2) - immhb;
                fp_to_int(fmt, eu, esize, u, RMode::Rz, fbits, *state.fpcr, state.fpsr)
            }
            _ => 0,
        };
        let _ = out_esize;
        write_lane(&mut res, esize, e, val);
    }
    let _ = &mut vd;
    state.write_v(rd, res);
    0
}

/// Lane-wise product of two bytes, signed or unsigned, as a wrapping 32-bit term.
#[inline]
fn dot_term(n: u64, m: u64, unsigned: bool) -> u32 {
    if unsigned {
        (n as u32) * (m as u32)
    } else {
        ((n as u8 as i8 as i32) * (m as u8 as i8 as i32)) as u32
    }
}

/// `SDOT`/`UDOT` (vector): two or four 32-bit lanes, each accumulating four byte products.
fn dot_vector(state: &mut FpState<'_>, insn: u32) -> u64 {
    let q = bit(insn, 30);
    let unsigned = bit(insn, 29);
    let rm = bits(insn, 20, 16) as usize;
    let rn = bits(insn, 9, 5) as usize;
    let rd = bits(insn, 4, 0) as usize;
    let vn = state.read_v(rn);
    let vm = state.read_v(rm);
    let vd = state.read_v(rd);
    let lanes = if q { 4 } else { 2 };
    let mut res = 0u128;
    for e in 0..lanes {
        let mut acc = read_lane_u(vd, 32, e) as u32;
        for b in 0..4 {
            acc = acc.wrapping_add(dot_term(
                read_lane_u(vn, 8, e * 4 + b),
                read_lane_u(vm, 8, e * 4 + b),
                unsigned,
            ));
        }
        write_lane(&mut res, 32, e, acc as u64);
    }
    state.write_v(rd, res);
    0
}

/// `SDOT`/`UDOT` (by element): every 32-bit lane uses the same four bytes of `Vm`, selected by the index.
fn dot_indexed(state: &mut FpState<'_>, insn: u32) -> u64 {
    let q = bit(insn, 30);
    let unsigned = bit(insn, 29);
    let rm = bits(insn, 20, 16) as usize;
    let rn = bits(insn, 9, 5) as usize;
    let rd = bits(insn, 4, 0) as usize;
    let idx = ((bit(insn, 11) as usize) << 1) | bit(insn, 21) as usize;
    let vn = state.read_v(rn);
    let vm = state.read_v(rm);
    let vd = state.read_v(rd);
    let group = read_lane_u(vm, 32, idx);
    let lanes = if q { 4 } else { 2 };
    let mut res = 0u128;
    for e in 0..lanes {
        let mut acc = read_lane_u(vd, 32, e) as u32;
        for b in 0..4 {
            acc = acc.wrapping_add(dot_term(
                read_lane_u(vn, 8, e * 4 + b),
                (group >> (8 * b)) & 0xFF,
                unsigned,
            ));
        }
        write_lane(&mut res, 32, e, acc as u64);
    }
    state.write_v(rd, res);
    0
}

#[allow(
    clippy::too_many_arguments,
    reason = "FP16 three-same unpacks the raw encoding fields"
)]
fn three_same_fp16(
    state: &mut FpState<'_>,
    scalar: bool,
    q: bool,
    u: bool,
    variant: bool,
    rm: usize,
    opcode: u32,
    rn: usize,
    rd: usize,
) -> u64 {
    let fmt = Fmt::F16;
    let es = 16u32;
    let elems = if scalar {
        1
    } else if q {
        8
    } else {
        4
    };
    let vn = state.read_v(rn);
    let vm = state.read_v(rm);
    let vd = state.read_v(rd);
    let pairwise = !scalar && u && (opcode == 0 || (opcode == 2 && !variant) || opcode == 6);
    let mut res = 0u128;
    if pairwise {
        let half = elems / 2;
        for e in 0..elems {
            let (a, b) = if e < half {
                (read_lane_u(vn, es, 2 * e), read_lane_u(vn, es, 2 * e + 1))
            } else {
                let k = e - half;
                (read_lane_u(vm, es, 2 * k), read_lane_u(vm, es, 2 * k + 1))
            };
            let v = match (opcode, variant) {
                (0, false) => fminmaxnm(fmt, a, b, true, *state.fpcr, state.fpsr),
                (0, true) => fminmaxnm(fmt, a, b, false, *state.fpcr, state.fpsr),
                (2, false) => fadd(fmt, a, b, *state.fpcr, state.fpsr),
                (6, false) => fminmax(fmt, a, b, true, *state.fpcr, state.fpsr),
                (6, true) => fminmax(fmt, a, b, false, *state.fpcr, state.fpsr),
                _ => 0,
            };
            write_lane(&mut res, es, e, v);
        }
        state.write_v(rd, res);
        return 0;
    }
    for e in 0..elems {
        let n = read_lane_u(vn, es, e);
        let m = read_lane_u(vm, es, e);
        let d = read_lane_u(vd, es, e);
        let v: u64 = match (u, variant, opcode) {
            (false, false, 0) => fminmaxnm(fmt, n, m, true, *state.fpcr, state.fpsr),
            (false, true, 0) => fminmaxnm(fmt, n, m, false, *state.fpcr, state.fpsr),
            (false, false, 1) => ffma(fmt, d, n, m, *state.fpcr, state.fpsr),
            (false, true, 1) => ffma(fmt, d, n ^ fmt.sign_mask(), m, *state.fpcr, state.fpsr),
            (false, false, 2) => fadd(fmt, n, m, *state.fpcr, state.fpsr),
            (false, true, 2) => fsub(fmt, n, m, *state.fpcr, state.fpsr),
            (true, true, 2) => fabd(fmt, n, m, *state.fpcr, state.fpsr),
            (false, false, 3) => fmulx(fmt, n, m, *state.fpcr, state.fpsr),
            (true, false, 3) => fmul(fmt, n, m, *state.fpcr, state.fpsr),
            (false, false, 4) => {
                let c = fcmp(fmt, n, m, false, *state.fpcr, state.fpsr);
                if c == 0b0110 { lane_mask(es) } else { 0 }
            }
            (true, false, 4) => {
                let c = fcmp(fmt, n, m, true, *state.fpcr, state.fpsr);
                if c == 0b0110 || c == 0b0010 { lane_mask(es) } else { 0 }
            }
            (true, true, 4) => {
                let c = fcmp(fmt, n, m, true, *state.fpcr, state.fpsr);
                if c == 0b0010 { lane_mask(es) } else { 0 }
            }
            (true, false, 5) => {
                let c = fcmp(
                    fmt,
                    n & !fmt.sign_mask(),
                    m & !fmt.sign_mask(),
                    true,
                    *state.fpcr,
                    state.fpsr,
                );
                if c == 0b0110 || c == 0b0010 { lane_mask(es) } else { 0 }
            }
            (true, true, 5) => {
                let c = fcmp(
                    fmt,
                    n & !fmt.sign_mask(),
                    m & !fmt.sign_mask(),
                    true,
                    *state.fpcr,
                    state.fpsr,
                );
                if c == 0b0010 { lane_mask(es) } else { 0 }
            }
            (false, false, 6) => fminmax(fmt, n, m, true, *state.fpcr, state.fpsr),
            (false, true, 6) => fminmax(fmt, n, m, false, *state.fpcr, state.fpsr),
            (false, false, 7) => frecps(fmt, n, m, *state.fpcr, state.fpsr),
            (false, true, 7) => frsqrts(fmt, n, m, *state.fpcr, state.fpsr),
            (true, false, 7) => fdiv(fmt, n, m, *state.fpcr, state.fpsr),
            _ => 0,
        };
        write_lane(&mut res, es, e, v);
    }
    if scalar {
        state.write_h(rd, res as u16);
    } else {
        state.write_v(rd, res);
    }
    0
}

pub fn exec_three_same(state: &mut FpState<'_>, insn: u32) -> u64 {
    three_same_common(state, insn, false)
}

pub fn exec_scalar_three_same(state: &mut FpState<'_>, insn: u32) -> u64 {
    three_same_common(state, insn, true)
}

fn three_same_common(state: &mut FpState<'_>, insn: u32, scalar: bool) -> u64 {
    let q = bit(insn, 30);
    let u = bit(insn, 29);
    let size = bits(insn, 23, 22);
    let rm = bits(insn, 20, 16) as usize;
    let opcode = bits(insn, 15, 11);
    let rn = bits(insn, 9, 5) as usize;
    let rd = bits(insn, 4, 0) as usize;

    // SDOT/UDOT (vector): `0 Q U 01110 10 0 Rm 100101 Rn Rd`, with bit 21 clear unlike three-same.
    if !scalar && !bit(insn, 21) && size == 2 && bits(insn, 15, 10) == 0b100101 {
        return dot_vector(state, insn);
    }

    if !bit(insn, 21) && bit(insn, 22) && bit(insn, 10) {
        return three_same_fp16(
            state,
            scalar,
            q,
            u,
            bit(insn, 23),
            bits(insn, 20, 16) as usize,
            bits(insn, 13, 11),
            rn,
            rd,
        );
    }
    let esize = 8u32 << size;
    let is_fp = matches!(opcode, 0b11001..=0b11111)
        && (size & 2 != 0 || (opcode == 0b11001 && !scalar) || (opcode == 0b11100 && !scalar));
    // Actually FP three-same has opcode >= 0b11000 and is distinguished by exact `(u, size, opcode)`:
    let _ = is_fp;

    let vn = state.read_v(rn);
    let vm = state.read_v(rm);
    let vd = state.read_v(rd);
    let datasize = if scalar {
        if (0b11000..=0b11111).contains(&opcode) && opcode != 0b11011 {
            // Scalar FP three-same uses bit 22 (`size & 1`) for S/D!
            32u32 << (size & 1)
        } else {
            esize
        }
    } else if q {
        128
    } else {
        64
    };
    let elem_size = if matches!(
        opcode,
        0b11000 | 0b11001 | 0b11010 | 0b11100 | 0b11101 | 0b11110 | 0b11111
    ) {
        32u32 << (size & 1)
    } else {
        esize
    };
    let elements = (datasize / elem_size) as usize;
    let mut res = 0u128;

    // FP three-same ops (both vector and scalar):
    let fp_three_same = matches!(
        (u, (size >> 1) & 1, opcode),
        (false, 0, 0b11001) // FMLA / FMAXNM
        | (false, 1, 0b11001) // FMLS / FMINNM
        | (false, 0, 0b11010) // FADD
        | (false, 1, 0b11010) // FSUB
        | (false, 0, 0b11011) // FMULX (when scalar: actually 0b11011 is handled below)
        | (false, 0, 0b11100) // FCMEQ
        | (false, 0, 0b11110) // FMAX
        | (false, 1, 0b11110) // FMIN
        | (false, 0, 0b11111) // FRECPS
        | (false, 1, 0b11111) // FRSQRTS
        | (true, 0, 0b11001)  // FMAXNM (vec)
        | (true, 1, 0b11001)  // FMINNM (vec)
        | (true, 0, 0b11010)  // FADDP (vec)
        | (true, 1, 0b11010)  // FABD
        | (true, 0, 0b11011)  // FMUL
        | (true, 0, 0b11100)  // FCMGE
        | (true, 1, 0b11100)  // FCMGT
        | (true, 0, 0b11110)  // FMAXP
        | (true, 1, 0b11110)  // FMINP
        | (true, 0, 0b11111)  // FDIV
        | (true, 1, 0b11000)  // FMINNMP (no, check below)
        | (false, 0, 0b11000) // FMAXNMP
    );
    let _ = fp_three_same;

    // Handle vector pairwise FP ops specially (concatenate vn:vm).
    if !scalar && matches!(opcode, 0b11000 | 0b11010 | 0b11110) && u {
        let fmt = simd_fp_fmt((size & 1) != 0);
        let es = fmt.bits();
        let half = elements / 2;
        for e in 0..elements {
            let (a, b) = if e < half {
                (read_lane_u(vn, es, 2 * e), read_lane_u(vn, es, 2 * e + 1))
            } else {
                let k = e - half;
                (read_lane_u(vm, es, 2 * k), read_lane_u(vm, es, 2 * k + 1))
            };
            let v = match (opcode, (size >> 1) & 1) {
                (0b11000, 0) => fminmaxnm(fmt, a, b, true, *state.fpcr, state.fpsr), // FMAXNMP
                (0b11000, 1) => fminmaxnm(fmt, a, b, false, *state.fpcr, state.fpsr), // FMINNMP
                (0b11010, 0) => fadd(fmt, a, b, *state.fpcr, state.fpsr),            // FADDP
                (0b11010, 1) => {
                    // FABD (NOT pairwise!)
                    let n = read_lane_u(vn, es, e);
                    let m = read_lane_u(vm, es, e);
                    fabd(fmt, n, m, *state.fpcr, state.fpsr)
                }
                (0b11110, 0) => fminmax(fmt, a, b, true, *state.fpcr, state.fpsr), // FMAXP
                (0b11110, 1) => fminmax(fmt, a, b, false, *state.fpcr, state.fpsr), // FMINP
                _ => 0,
            };
            write_lane(&mut res, es, e, v);
        }
        state.write_v(rd, res);
        return 0;
    }

    // Handle vector pairwise integer ops (ADDP, SMAXP, UMAXP, SMINP, UMINP).
    if !scalar && matches!(opcode, 0b10100 | 0b10101 | 0b10111) && (opcode != 0b10111 || u) {
        let half = elements / 2;
        for e in 0..elements {
            let (au, bu, as_, bs) = if e < half {
                (
                    read_lane_u(vn, esize, 2 * e),
                    read_lane_u(vn, esize, 2 * e + 1),
                    read_lane_s(vn, esize, 2 * e),
                    read_lane_s(vn, esize, 2 * e + 1),
                )
            } else {
                let k = e - half;
                (
                    read_lane_u(vm, esize, 2 * k),
                    read_lane_u(vm, esize, 2 * k + 1),
                    read_lane_s(vm, esize, 2 * k),
                    read_lane_s(vm, esize, 2 * k + 1),
                )
            };
            let v = match (u, opcode) {
                (false, 0b10111) => au.wrapping_add(bu), // ADDP (handled via u=false below? No, ADDP is u=0, op=10111!)
                (false, 0b10100) => as_.max(bs) as u64,  // SMAXP
                (true, 0b10100) => au.max(bu),           // UMAXP
                (false, 0b10101) => as_.min(bs) as u64,  // SMINP
                (true, 0b10101) => au.min(bu),           // UMINP
                (true, 0b10111) => {
                    // ADDP? Check: ARMv8 ADDP is U=0, opcode=10111!
                    // U=1, opcode=10111 is reserved.
                    au.wrapping_add(bu)
                }
                _ => 0,
            };
            write_lane(&mut res, esize, e, v);
        }
        state.write_v(rd, res);
        return 0;
    }

    // Handle ADDP (U=0, opcode=10111) explicitly.
    if !scalar && !u && opcode == 0b10111 {
        let half = elements / 2;
        for e in 0..elements {
            let (au, bu) = if e < half {
                (read_lane_u(vn, esize, 2 * e), read_lane_u(vn, esize, 2 * e + 1))
            } else {
                let k = e - half;
                (read_lane_u(vm, esize, 2 * k), read_lane_u(vm, esize, 2 * k + 1))
            };
            write_lane(&mut res, esize, e, au.wrapping_add(bu));
        }
        state.write_v(rd, res);
        return 0;
    }

    // FP ops (non-pairwise)
    if matches!(opcode, 0b11000..=0b11111) {
        let fmt = simd_fp_fmt((size & 1) != 0);
        let es = fmt.bits();
        let sz_hi = (size >> 1) & 1;
        let elems = if scalar { 1 } else { (datasize / es) as usize };
        for e in 0..elems {
            let n = read_lane_u(vn, es, e);
            let m = read_lane_u(vm, es, e);
            let d = read_lane_u(vd, es, e);
            let v: u64 = match (u, sz_hi, opcode) {
                (false, 0, 0b11000) => fminmaxnm(fmt, n, m, true, *state.fpcr, state.fpsr), // FMAXNM
                (false, 1, 0b11000) => fminmaxnm(fmt, n, m, false, *state.fpcr, state.fpsr), // FMINNM
                (false, 0, 0b11001) => ffma(fmt, d, n, m, *state.fpcr, state.fpsr),         // FMLA
                (false, 1, 0b11001) => ffma(fmt, d, n ^ fmt.sign_mask(), m, *state.fpcr, state.fpsr), // FMLS
                (false, 0, 0b11010) => fadd(fmt, n, m, *state.fpcr, state.fpsr),            // FADD
                (false, 1, 0b11010) => fsub(fmt, n, m, *state.fpcr, state.fpsr),            // FSUB
                (false, 0, 0b11011) => fmulx(fmt, n, m, *state.fpcr, state.fpsr),           // FMULX
                (true, 0, 0b11011) => fmul(fmt, n, m, *state.fpcr, state.fpsr),             // FMUL
                (false, 0, 0b11100) => {
                    let mut tmp = 0u32;
                    let c = fcmp(fmt, n, m, false, *state.fpcr, &mut tmp);
                    *state.fpsr |= tmp;
                    if c == 0b0110 { lane_mask(es) } else { 0 } // FCMEQ
                }
                (true, 0, 0b11100) => {
                    let mut tmp = 0u32;
                    let c = fcmp(fmt, n, m, true, *state.fpcr, &mut tmp);
                    *state.fpsr |= tmp;
                    if c == 0b0110 || c == 0b0010 { lane_mask(es) } else { 0 } // FCMGE
                }
                (true, 1, 0b11100) => {
                    let mut tmp = 0u32;
                    let c = fcmp(fmt, n, m, true, *state.fpcr, &mut tmp);
                    *state.fpsr |= tmp;
                    if c == 0b0010 { lane_mask(es) } else { 0 } // FCMGT
                }
                (true, 0, 0b11101) => {
                    let c = fcmp(
                        fmt,
                        n & !fmt.sign_mask(),
                        m & !fmt.sign_mask(),
                        true,
                        *state.fpcr,
                        state.fpsr,
                    );
                    if c == 0b0110 || c == 0b0010 { lane_mask(es) } else { 0 } // FACGE
                }
                (true, 1, 0b11101) => {
                    let c = fcmp(
                        fmt,
                        n & !fmt.sign_mask(),
                        m & !fmt.sign_mask(),
                        true,
                        *state.fpcr,
                        state.fpsr,
                    );
                    if c == 0b0010 { lane_mask(es) } else { 0 } // FACGT
                }
                (false, 0, 0b11110) => fminmax(fmt, n, m, true, *state.fpcr, state.fpsr), // FMAX
                (false, 1, 0b11110) => fminmax(fmt, n, m, false, *state.fpcr, state.fpsr), // FMIN
                (false, 0, 0b11111) => frecps(fmt, n, m, *state.fpcr, state.fpsr),        // FRECPS
                (false, 1, 0b11111) => frsqrts(fmt, n, m, *state.fpcr, state.fpsr),       // FRSQRTS
                (true, 0, 0b11111) => fdiv(fmt, n, m, *state.fpcr, state.fpsr),           // FDIV
                (true, 1, 0b11010) => fabd(fmt, n, m, *state.fpcr, state.fpsr),           // FABD (scalar)
                (true, 0, 0b11001) => fminmaxnm(fmt, n, m, true, *state.fpcr, state.fpsr), // FMAXNM (vec/scalar)
                (true, 1, 0b11001) => fminmaxnm(fmt, n, m, false, *state.fpcr, state.fpsr), // FMINNM
                _ => {
                    // Integer `SUB`/`ADD`? Never reaches here since opcode >= 0b11000.
                    0
                }
            };
            write_lane(&mut res, es, e, v);
        }
        state.write_v(rd, res);
        return 0;
    }

    // Integer three-same ops (opcode < 0b11000).
    for e in 0..elements {
        let nu = read_lane_u(vn, esize, e);
        let mu = read_lane_u(vm, esize, e);
        let ns = read_lane_s(vn, esize, e);
        let ms = read_lane_s(vm, esize, e);
        let du = read_lane_u(vd, esize, e);
        let v: u64 = match (u, opcode) {
            // SHADD / UHADD
            (false, 0b00000) => ((ns as i128 + ms as i128) >> 1) as u64,
            (true, 0b00000) => ((nu as u128 + mu as u128) >> 1) as u64,
            // SQADD / UQADD
            (false, 0b00001) => signed_sat(ns as i128 + ms as i128, esize, state.fpsr),
            (true, 0b00001) => unsigned_sat_u128(nu as u128 + mu as u128, esize, state.fpsr),
            // SRHADD / URHADD
            (false, 0b00010) => ((ns as i128 + ms as i128 + 1) >> 1) as u64,
            (true, 0b00010) => ((nu as u128 + mu as u128 + 1) >> 1) as u64,
            // Bitwise (AND, BIC, ORR, ORN, EOR, BSL, BIT, BIF)
            (false, 0b00011) => match size {
                0 => nu & mu,
                1 => nu & !mu,
                2 => nu | mu,
                _ => nu | !mu,
            },
            (true, 0b00011) => match size {
                0 => nu ^ mu,
                1 => (du & nu) | (!du & mu), // BSL
                2 => (du & !mu) | (nu & mu), // BIT
                _ => (du & mu) | (nu & !mu), // BIF
            },
            // SHSUB / UHSUB
            (false, 0b00100) => ((ns as i128 - ms as i128) >> 1) as u64,
            (true, 0b00100) => ((nu as i128 - mu as i128) >> 1) as u64,
            // SQSUB / UQSUB
            (false, 0b00101) => signed_sat(ns as i128 - ms as i128, esize, state.fpsr),
            (true, 0b00101) => unsigned_sat(nu as i128 - mu as i128, esize, state.fpsr),
            // CMGT / CMHI
            (false, 0b00110) => {
                if ns > ms {
                    lane_mask(esize)
                } else {
                    0
                }
            }
            (true, 0b00110) => {
                if nu > mu {
                    lane_mask(esize)
                } else {
                    0
                }
            }
            // CMGE / CMHS
            (false, 0b00111) => {
                if ns >= ms {
                    lane_mask(esize)
                } else {
                    0
                }
            }
            (true, 0b00111) => {
                if nu >= mu {
                    lane_mask(esize)
                } else {
                    0
                }
            }
            // SSHL / USHL
            (false, 0b01000) => {
                let sh = (ms as i8) as i32;
                if sh >= 0 {
                    if sh as u32 >= esize {
                        0
                    } else {
                        (nu << sh) & lane_mask(esize)
                    }
                } else {
                    s_shift_right(ns, (-sh) as u32, false) as u64
                }
            }
            (true, 0b01000) => {
                let sh = (ms as i8) as i32;
                if sh >= 0 {
                    if sh as u32 >= esize {
                        0
                    } else {
                        (nu << sh) & lane_mask(esize)
                    }
                } else {
                    u_shift_right(nu, (-sh) as u32, false)
                }
            }
            // SQSHL / UQSHL (register)
            (false, 0b01001) => {
                let sh = (ms as i8) as i32;
                if sh >= 0 {
                    sqshl_val(ns, sh as u32, esize, state.fpsr)
                } else {
                    s_shift_right(ns, (-sh) as u32, false) as u64
                }
            }
            (true, 0b01001) => {
                let sh = (ms as i8) as i32;
                if sh >= 0 {
                    uqshl_val(nu, sh as u32, esize, state.fpsr)
                } else {
                    u_shift_right(nu, (-sh) as u32, false)
                }
            }
            // SRSHL / URSHL
            (false, 0b01010) => {
                let sh = (ms as i8) as i32;
                if sh >= 0 {
                    if sh as u32 >= esize {
                        0
                    } else {
                        (nu << sh) & lane_mask(esize)
                    }
                } else {
                    s_shift_right(ns, (-sh) as u32, true) as u64
                }
            }
            (true, 0b01010) => {
                let sh = (ms as i8) as i32;
                if sh >= 0 {
                    if sh as u32 >= esize {
                        0
                    } else {
                        (nu << sh) & lane_mask(esize)
                    }
                } else {
                    u_shift_right(nu, (-sh) as u32, true)
                }
            }
            // SQRSHL / UQRSHL
            (false, 0b01011) => {
                let sh = (ms as i8) as i32;
                if sh >= 0 {
                    sqshl_val(ns, sh as u32, esize, state.fpsr)
                } else {
                    s_shift_right(ns, (-sh) as u32, true) as u64
                }
            }
            (true, 0b01011) => {
                let sh = (ms as i8) as i32;
                if sh >= 0 {
                    uqshl_val(nu, sh as u32, esize, state.fpsr)
                } else {
                    u_shift_right(nu, (-sh) as u32, true)
                }
            }
            // SMAX / UMAX
            (false, 0b01100) => ns.max(ms) as u64,
            (true, 0b01100) => nu.max(mu),
            // SMIN / UMIN
            (false, 0b01101) => ns.min(ms) as u64,
            (true, 0b01101) => nu.min(mu),
            // SABD / UABD
            (false, 0b01110) => (ns as i128 - ms as i128).unsigned_abs() as u64,
            (true, 0b01110) => nu.abs_diff(mu),
            // SABA / UABA
            (false, 0b01111) => du.wrapping_add((ns as i128 - ms as i128).unsigned_abs() as u64),
            (true, 0b01111) => du.wrapping_add(nu.abs_diff(mu)),
            // ADD / SUB
            (false, 0b10000) => nu.wrapping_add(mu),
            (true, 0b10000) => nu.wrapping_sub(mu),
            // CMTST / CMEQ
            (false, 0b10001) => {
                if (nu & mu) != 0 {
                    lane_mask(esize)
                } else {
                    0
                }
            }
            (true, 0b10001) => {
                if nu == mu {
                    lane_mask(esize)
                } else {
                    0
                }
            }
            // MLA / MLS
            (false, 0b10010) => du.wrapping_add(nu.wrapping_mul(mu)),
            (true, 0b10010) => du.wrapping_sub(nu.wrapping_mul(mu)),
            // MUL / PMUL
            (false, 0b10011) => nu.wrapping_mul(mu),
            (true, 0b10011) => pmull8(nu as u8, mu as u8) as u64,
            // SQDMULH / SQRDMULH
            (false, 0b10110) => sqdmul_helper(ns, ms, esize, false, state.fpsr) as u64,
            (true, 0b10110) => sqdmul_helper(ns, ms, esize, true, state.fpsr) as u64,
            _ => 0,
        };
        write_lane(&mut res, esize, e, v);
    }
    state.write_v(rd, res);
    0
}

pub fn exec_three_diff(state: &mut FpState<'_>, insn: u32) -> u64 {
    let scalar = bit(insn, 28);
    let q = !scalar && bit(insn, 30);
    let u = bit(insn, 29);
    let size = bits(insn, 23, 22);
    let rm = bits(insn, 20, 16) as usize;
    let opcode = bits(insn, 15, 12);
    let rn = bits(insn, 9, 5) as usize;
    let rd = bits(insn, 4, 0) as usize;
    let esize = 8u32 << size;
    let wide = esize * 2;
    let elements = if scalar { 1 } else { (64 / esize) as usize };
    let vn = state.read_v(rn);
    let vm = state.read_v(rm);
    let vd = state.read_v(rd);
    let mut res = if matches!(opcode, 0b0100 | 0b0110) && q {
        vd // ADDHN2/RADDHN2/SUBHN2/RSUBHN2 preserve low 64 bits
    } else {
        0
    };

    if !u && opcode == 0b1110 && size == 3 {
        let hi = if q { 1 } else { 0 };
        state.write_v(rd, pmull64(read_lane_u(vn, 64, hi), read_lane_u(vm, 64, hi)));
        return 0;
    }

    for e in 0..elements {
        let idx = if scalar {
            0
        } else if q {
            elements + e
        } else {
            e
        };
        let nu = read_lane_u(vn, esize, idx);
        let mu = read_lane_u(vm, esize, idx);
        let ns = read_lane_s(vn, esize, idx);
        let ms = read_lane_s(vm, esize, idx);
        let du = read_lane_u(vd, wide, e);
        let ds = read_lane_s(vd, wide, e);
        let nu_w = read_lane_u(vn, wide, e);
        let ns_w = read_lane_s(vn, wide, e);

        match (u, opcode) {
            // SADDL/2 / UADDL/2
            (false, 0b0000) => write_lane(&mut res, wide, e, (ns + ms) as u64),
            (true, 0b0000) => write_lane(&mut res, wide, e, nu + mu),
            // SADDW/2 / UADDW/2
            (false, 0b0001) => write_lane(&mut res, wide, e, ns_w.wrapping_add(ms) as u64),
            (true, 0b0001) => write_lane(&mut res, wide, e, nu_w.wrapping_add(mu)),
            // SSUBL/2 / USUBL/2
            (false, 0b0010) => write_lane(&mut res, wide, e, (ns - ms) as u64),
            (true, 0b0010) => write_lane(&mut res, wide, e, nu.wrapping_sub(mu)),
            // SSUBW/2 / USUBW/2
            (false, 0b0011) => write_lane(&mut res, wide, e, ns_w.wrapping_sub(ms) as u64),
            (true, 0b0011) => write_lane(&mut res, wide, e, nu_w.wrapping_sub(mu)),
            // ADDHN/2 / RADDHN/2
            (false, 0b0100) | (true, 0b0100) => {
                let a = read_lane_u(vn, wide, e) as u128;
                let b = read_lane_u(vm, wide, e) as u128;
                let sum = a + b + if u { 1u128 << (esize - 1) } else { 0 };
                write_lane(&mut res, esize, idx, (sum >> esize) as u64);
            }
            // SABAL/2 / UABAL/2
            (false, 0b0101) => write_lane(&mut res, wide, e, du.wrapping_add((ns - ms).unsigned_abs())),
            (true, 0b0101) => write_lane(&mut res, wide, e, du.wrapping_add(nu.abs_diff(mu))),
            // SUBHN/2 / RSUBHN/2
            (false, 0b0110) | (true, 0b0110) => {
                let a = read_lane_u(vn, wide, e) as u128;
                let b = read_lane_u(vm, wide, e) as u128;
                let diff = a.wrapping_sub(b).wrapping_add(if u { 1u128 << (esize - 1) } else { 0 });
                write_lane(&mut res, esize, idx, (diff >> esize) as u64);
            }
            // SABDL/2 / UABDL/2
            (false, 0b0111) => write_lane(&mut res, wide, e, (ns - ms).unsigned_abs()),
            (true, 0b0111) => write_lane(&mut res, wide, e, nu.abs_diff(mu)),
            // SMLAL/2 / UMLAL/2
            (false, 0b1000) => write_lane(&mut res, wide, e, ds.wrapping_add(ns * ms) as u64),
            (true, 0b1000) => write_lane(&mut res, wide, e, du.wrapping_add(nu * mu)),
            // SQDMLAL/2
            (false, 0b1001) => {
                let p = (ns as i128) * (ms as i128) * 2;
                let v = signed_sat(ds as i128 + p, wide, state.fpsr);
                write_lane(&mut res, wide, e, v);
            }
            // SMLSL/2 / UMLSL/2
            (false, 0b1010) => write_lane(&mut res, wide, e, ds.wrapping_sub(ns * ms) as u64),
            (true, 0b1010) => write_lane(&mut res, wide, e, du.wrapping_sub(nu * mu)),
            // SQDMLSL/2
            (false, 0b1011) => {
                let p = (ns as i128) * (ms as i128) * 2;
                let v = signed_sat(ds as i128 - p, wide, state.fpsr);
                write_lane(&mut res, wide, e, v);
            }
            // SMULL/2 / UMULL/2
            (false, 0b1100) => write_lane(&mut res, wide, e, (ns * ms) as u64),
            (true, 0b1100) => write_lane(&mut res, wide, e, nu * mu),
            // SQDMULL/2
            (false, 0b1101) => {
                let p = (ns as i128) * (ms as i128) * 2;
                let v = signed_sat(p, wide, state.fpsr);
                write_lane(&mut res, wide, e, v);
            }
            // PMULL/2 (8-bit or 64-bit!)
            (false, 0b1110) => {
                if size == 0 {
                    write_lane(&mut res, 16, e, pmull8(nu as u8, mu as u8) as u64);
                } else {
                    let hi = if q { 1 } else { 0 };
                    res = pmull64(read_lane_u(vn, 64, hi), read_lane_u(vm, 64, hi));
                    break;
                }
            }
            _ => {}
        }
    }
    state.write_v(rd, res);
    0
}

pub fn exec_two_reg_misc(state: &mut FpState<'_>, insn: u32) -> u64 {
    two_reg_misc_common(state, insn, false)
}

pub fn exec_scalar_two_reg_misc(state: &mut FpState<'_>, insn: u32) -> u64 {
    two_reg_misc_common(state, insn, true)
}

fn two_reg_misc_common(state: &mut FpState<'_>, insn: u32, scalar: bool) -> u64 {
    let q = bit(insn, 30);
    let u = bit(insn, 29);
    let size = bits(insn, 23, 22);
    let opcode = bits(insn, 16, 12);
    let rn = bits(insn, 9, 5) as usize;
    let rd = bits(insn, 4, 0) as usize;
    let esize = 8u32 << size;
    let vn = state.read_v(rn);
    let vd = state.read_v(rd);
    let mut res = 0u128;

    // Special FP 2-reg-misc ops (FCVTN/2, FCVTXN/2, FCVTL/2) have distinct element widths!
    if !scalar && opcode == 0b10110 {
        let half_idx = if q { 1 } else { 0 };
        match (u, size) {
            (false, 0) => {
                // FCVTN/2: 4x f32 -> 4x f16
                let mut out = if q { vd } else { 0 };
                for e in 0..4 {
                    let v = fcvt_float(
                        Fmt::F32,
                        Fmt::F16,
                        read_lane_u(vn, 32, e),
                        None,
                        *state.fpcr,
                        state.fpsr,
                    );
                    write_lane(&mut out, 16, if q { 4 + e } else { e }, v);
                }
                state.write_v(rd, out);
                return 0;
            }
            (false, 1) => {
                // FCVTN/2: 2x f64 -> 2x f32
                let mut out = if q { vd } else { 0 };
                for e in 0..2 {
                    let v = fcvt_float(
                        Fmt::F64,
                        Fmt::F32,
                        read_lane_u(vn, 64, e),
                        None,
                        *state.fpcr,
                        state.fpsr,
                    );
                    write_lane(&mut out, 32, if q { 2 + e } else { e }, v);
                }
                state.write_v(rd, out);
                return 0;
            }
            (true, 1) => {
                // FCVTXN/2: 2x f64 -> 2x f32 (round to odd)
                let mut out = if q { vd } else { 0 };
                for e in 0..2 {
                    let v = fcvt_float(
                        Fmt::F64,
                        Fmt::F32,
                        read_lane_u(vn, 64, e),
                        Some(RMode::Ro),
                        *state.fpcr,
                        state.fpsr,
                    );
                    write_lane(&mut out, 32, if q { 2 + e } else { e }, v);
                }
                state.write_v(rd, out);
                return 0;
            }
            _ => {}
        }
        let _ = half_idx;
    }

    if !scalar && !u && opcode == 0b10111 {
        // FCVTL/2: widen f16->f32 or f32->f64
        match size {
            0 => {
                for e in 0..4 {
                    let v = fcvt_float(
                        Fmt::F16,
                        Fmt::F32,
                        read_lane_u(vn, 16, if q { 4 + e } else { e }),
                        None,
                        *state.fpcr,
                        state.fpsr,
                    );
                    write_lane(&mut res, 32, e, v);
                }
            }
            1 => {
                for e in 0..2 {
                    let v = fcvt_float(
                        Fmt::F32,
                        Fmt::F64,
                        read_lane_u(vn, 32, if q { 2 + e } else { e }),
                        None,
                        *state.fpcr,
                        state.fpsr,
                    );
                    write_lane(&mut res, 64, e, v);
                }
            }
            _ => {}
        }
        state.write_v(rd, res);
        return 0;
    }

    // Scalar FCVTXN
    if scalar && u && opcode == 0b10110 && size == 1 {
        let v = fcvt_float(
            Fmt::F64,
            Fmt::F32,
            read_lane_u(vn, 64, 0),
            Some(RMode::Ro),
            *state.fpcr,
            state.fpsr,
        );
        state.write_s(rd, v as u32);
        return 0;
    }

    // Integer narrowing / widening 2-reg-misc (vector only).
    if !scalar && matches!(opcode, 0b10010 | 0b10100) {
        let mut out = if q { vd } else { 0 };
        let wide = esize * 2;
        let elems = (64 / esize) as usize;
        for e in 0..elems {
            let idx = if q { elems + e } else { e };
            let r = match (u, opcode) {
                (false, 0b10010) => read_lane_u(vn, wide, e) & lane_mask(esize), // XTN/2
                (true, 0b10010) => unsigned_sat(read_lane_s(vn, wide, e) as i128, esize, state.fpsr), // SQXTUN/2
                (false, 0b10100) => signed_sat(read_lane_s(vn, wide, e) as i128, esize, state.fpsr), // SQXTN/2
                (true, 0b10100) => unsigned_sat_u128(read_lane_u(vn, wide, e) as u128, esize, state.fpsr), // UQXTN/2
                _ => 0,
            };
            write_lane(&mut out, esize, idx, r);
        }
        state.write_v(rd, out);
        return 0;
    }

    // SHLL/2 (U=1, opcode=0b10011)
    if !scalar && u && opcode == 0b10011 {
        let wide = esize * 2;
        let elems = (64 / esize) as usize;
        for e in 0..elems {
            let v = read_lane_u(vn, esize, if q { elems + e } else { e });
            write_lane(&mut res, wide, e, v << esize);
        }
        state.write_v(rd, res);
        return 0;
    }

    // Scalar SQXTUN / SQXTN / UQXTN
    if scalar && matches!(opcode, 0b10010 | 0b10100) {
        let wide = esize * 2;
        let r = match (u, opcode) {
            (true, 0b10010) => unsigned_sat(read_lane_s(vn, wide, 0) as i128, esize, state.fpsr),
            (false, 0b10100) => signed_sat(read_lane_s(vn, wide, 0) as i128, esize, state.fpsr),
            (true, 0b10100) => unsigned_sat_u128(read_lane_u(vn, wide, 0) as u128, esize, state.fpsr),
            _ => 0,
        };
        state.write_d(rd, r);
        return 0;
    }

    // REV64 / REV32 / REV16
    if !scalar && opcode <= 0b00001 {
        let bytes = if q { 16 } else { 8 };
        let mut src = vn.to_le_bytes();
        let chunk = match (u, opcode) {
            (false, 0b00000) => 8usize, // REV64
            (true, 0b00000) => 4usize,  // REV32
            (false, 0b00001) => 2usize, // REV16
            _ => 1,
        };
        if chunk > 1 {
            for b in src[..bytes].chunks_mut(chunk) {
                b.reverse();
                for sub in b.chunks_mut((esize / 8) as usize) {
                    sub.reverse();
                }
            }
            if !q {
                src[8..].fill(0);
            }
            state.write_v(rd, u128::from_le_bytes(src));
            return 0;
        }
    }

    // Integer `NOT` / `RBIT` (operate on bytes for `RBIT`, ignoring `esize = 16`).
    if !scalar && u && opcode == 0b00101 {
        let bytes = if q { 16 } else { 8 };
        let mut src = vn.to_le_bytes();
        if size == 0 {
            for b in &mut src[..bytes] {
                *b = !*b;
            }
        } else {
            for b in &mut src[..bytes] {
                *b = b.reverse_bits();
            }
        }
        src[bytes..].fill(0);
        state.write_v(rd, u128::from_le_bytes(src));
        return 0;
    }

    // SADDLP / UADDLP / SADALP / UADALP
    if !scalar && matches!(opcode, 0b00010 | 0b00110) {
        let datasize = if q { 128 } else { 64 };
        let wide = esize * 2;
        let out_elems = (datasize / wide) as usize;
        for e in 0..out_elems {
            let sum = if u {
                read_lane_u(vn, esize, 2 * e).wrapping_add(read_lane_u(vn, esize, 2 * e + 1))
            } else {
                read_lane_s(vn, esize, 2 * e).wrapping_add(read_lane_s(vn, esize, 2 * e + 1)) as u64
            };
            let v = if opcode == 0b00110 {
                read_lane_u(vd, wide, e).wrapping_add(sum)
            } else {
                sum
            };
            write_lane(&mut res, wide, e, v);
        }
        state.write_v(rd, res);
        return 0;
    }

    // FP two-reg-misc. The FP16 class has bit22:17 = 111100; standard FP uses variant bit23.
    let fp16_misc = bits(insn, 22, 17) == 0b111100;
    let sz_hi = (size >> 1) & 1;
    let is_fp_misc = matches!(
        (u, sz_hi, opcode),
        (false, 1, 0b01111) // FABS
        | (true, 1, 0b01111) // FNEG
        | (false, 0, 0b11000) | (false, 1, 0b11000) // FRINTN / FRINTP
        | (true, 0, 0b11000) // FRINTA
        | (false, 0, 0b11001) | (false, 1, 0b11001) // FRINTM / FRINTZ
        | (true, 0, 0b11001) | (true, 1, 0b11001) // FRINTX / FRINTI
        | (false, 0, 0b11010) | (false, 1, 0b11010) // FCVTNS / FCVTPS
        | (true, 0, 0b11010) | (true, 1, 0b11010) // FCVTNU / FCVTPU
        | (false, 0, 0b11011) | (false, 1, 0b11011) // FCVTMS / FCVTZS
        | (true, 0, 0b11011) | (true, 1, 0b11011) // FCVTMU / FCVTZU
        | (false, 0, 0b11100) | (true, 0, 0b11100) // FCVTAS / FCVTAU
        | (false, 0, 0b11101) | (true, 0, 0b11101) // SCVTF / UCVTF
        | (false, 1, 0b11101) | (true, 1, 0b11101) // FRECPE / FRSQRTE
        | (false, 1, 0b11111) | (true, 1, 0b11111) // FRECPX / FSQRT
        | (false, 1, 0b01100) | (true, 1, 0b01100) // FCMGT / FCMGE #0
        | (false, 1, 0b01101) | (true, 1, 0b01101) // FCMEQ / FCMLE #0
        | (false, 1, 0b01110) // FCMLT #0
    );
    if fp16_misc || is_fp_misc {
        let (fmt, elems) = if fp16_misc {
            let e = if scalar {
                1
            } else if q {
                8
            } else {
                4
            };
            (Fmt::F16, e)
        } else {
            let fmt = simd_fp_fmt((size & 1) != 0);
            let e = if scalar {
                1
            } else if q {
                (128 / fmt.bits()) as usize
            } else {
                (64 / fmt.bits()) as usize
            };
            (fmt, e)
        };
        let es = fmt.bits();
        for e in 0..elems {
            let n = read_lane_u(vn, es, e);
            let v = match (u, sz_hi, opcode) {
                (false, 1, 0b01111) => n & !fmt.sign_mask(), // FABS
                (true, 1, 0b01111) => n ^ fmt.sign_mask(),   // FNEG
                (false, 0, 0b11000) => frint(fmt, n, RMode::Rn, false, *state.fpcr, state.fpsr),
                (false, 1, 0b11000) => frint(fmt, n, RMode::Rp, false, *state.fpcr, state.fpsr),
                (true, 0, 0b11000) => frint(fmt, n, RMode::Ra, false, *state.fpcr, state.fpsr),
                (false, 0, 0b11001) => frint(fmt, n, RMode::Rm, false, *state.fpcr, state.fpsr),
                (false, 1, 0b11001) => frint(fmt, n, RMode::Rz, false, *state.fpcr, state.fpsr),
                (true, 0, 0b11001) => frint(fmt, n, fpcr_rmode(*state.fpcr), true, *state.fpcr, state.fpsr),
                (true, 1, 0b11001) => frint(fmt, n, fpcr_rmode(*state.fpcr), false, *state.fpcr, state.fpsr),
                (false, 0, 0b11010) => fp_to_int(fmt, n, es, false, RMode::Rn, 0, *state.fpcr, state.fpsr),
                (false, 1, 0b11010) => fp_to_int(fmt, n, es, false, RMode::Rp, 0, *state.fpcr, state.fpsr),
                (true, 0, 0b11010) => fp_to_int(fmt, n, es, true, RMode::Rn, 0, *state.fpcr, state.fpsr),
                (true, 1, 0b11010) => fp_to_int(fmt, n, es, true, RMode::Rp, 0, *state.fpcr, state.fpsr),
                (false, 0, 0b11011) => fp_to_int(fmt, n, es, false, RMode::Rm, 0, *state.fpcr, state.fpsr),
                (false, 1, 0b11011) => fp_to_int(fmt, n, es, false, RMode::Rz, 0, *state.fpcr, state.fpsr),
                (true, 0, 0b11011) => fp_to_int(fmt, n, es, true, RMode::Rm, 0, *state.fpcr, state.fpsr),
                (true, 1, 0b11011) => fp_to_int(fmt, n, es, true, RMode::Rz, 0, *state.fpcr, state.fpsr),
                (false, 0, 0b11100) => fp_to_int(fmt, n, es, false, RMode::Ra, 0, *state.fpcr, state.fpsr),
                (true, 0, 0b11100) => fp_to_int(fmt, n, es, true, RMode::Ra, 0, *state.fpcr, state.fpsr),
                (false, 0, 0b11101) => int_to_fp(fmt, n, es, false, 0, *state.fpcr, state.fpsr),
                (true, 0, 0b11101) => int_to_fp(fmt, n, es, true, 0, *state.fpcr, state.fpsr),
                (false, 1, 0b11101) => frecpe(fmt, n, *state.fpcr, state.fpsr),
                (true, 1, 0b11101) => frsqrte(fmt, n, *state.fpcr, state.fpsr),
                (false, 1, 0b11111) => frecpx(fmt, n, *state.fpcr, state.fpsr),
                (true, 1, 0b11111) => fsqrt(fmt, n, *state.fpcr, state.fpsr),
                (false, 1, 0b01100) => {
                    let c = fcmp(fmt, n, 0, true, *state.fpcr, state.fpsr);
                    if c == 0b0010 { lane_mask(es) } else { 0 }
                }
                (true, 1, 0b01100) => {
                    let c = fcmp(fmt, n, 0, true, *state.fpcr, state.fpsr);
                    if c == 0b0110 || c == 0b0010 { lane_mask(es) } else { 0 }
                }
                (false, 1, 0b01101) => {
                    let c = fcmp(fmt, n, 0, false, *state.fpcr, state.fpsr);
                    if c == 0b0110 { lane_mask(es) } else { 0 }
                }
                (true, 1, 0b01101) => {
                    let c = fcmp(fmt, n, 0, true, *state.fpcr, state.fpsr);
                    if c == 0b1000 || c == 0b0110 { lane_mask(es) } else { 0 }
                }
                (false, 1, 0b01110) => {
                    let c = fcmp(fmt, n, 0, true, *state.fpcr, state.fpsr);
                    if c == 0b1000 { lane_mask(es) } else { 0 }
                }
                _ => 0,
            };
            write_lane(&mut res, es, e, v);
        }
        state.write_v(rd, res);
        return 0;
    }

    // Integer two-reg-misc ops.
    let datasize = if scalar {
        esize
    } else if q {
        128
    } else {
        64
    };
    let elems = (datasize / esize) as usize;
    for e in 0..elems {
        let nu = read_lane_u(vn, esize, e);
        let ns = read_lane_s(vn, esize, e);
        let du = read_lane_u(vd, esize, e);
        let ds = read_lane_s(vd, esize, e);
        let v: u64 = match (u, opcode) {
            // SUQADD / USQADD
            (false, 0b00011) => signed_sat(ds as i128 + nu as i128, esize, state.fpsr),
            (true, 0b00011) => unsigned_sat(du as i128 + ns as i128, esize, state.fpsr),
            // CLS / CLZ
            (false, 0b00100) => {
                let s = if ns < 0 { !nu } else { nu } & lane_mask(esize);
                let l = (s.leading_zeros() - (64 - esize)) as u64;
                l.saturating_sub(1)
            }
            (true, 0b00100) => (nu.leading_zeros() - (64 - esize)) as u64,
            // CNT / NOT / RBIT
            (false, 0b00101) => nu.count_ones() as u64,
            (true, 0b00101) => match size {
                0 => (!nu) & lane_mask(esize),
                1 => (nu as u8).reverse_bits() as u64,
                _ => 0,
            },
            // SQABS / SQNEG
            (false, 0b00111) => signed_sat((ns as i128).abs(), esize, state.fpsr),
            (true, 0b00111) => signed_sat(-(ns as i128), esize, state.fpsr),
            // CMGT #0 / CMGE #0 / CMEQ #0 / CMLE #0 / CMLT #0
            (false, 0b01000) => {
                if ns > 0 {
                    lane_mask(esize)
                } else {
                    0
                }
            }
            (true, 0b01000) => {
                if ns >= 0 {
                    lane_mask(esize)
                } else {
                    0
                }
            }
            (false, 0b01001) => {
                if nu == 0 {
                    lane_mask(esize)
                } else {
                    0
                }
            }
            (true, 0b01001) => {
                if ns <= 0 {
                    lane_mask(esize)
                } else {
                    0
                }
            }
            (false, 0b01010) => {
                if ns < 0 {
                    lane_mask(esize)
                } else {
                    0
                }
            }
            // ABS / NEG
            (false, 0b01011) => ns.wrapping_abs() as u64,
            (true, 0b01011) => ns.wrapping_neg() as u64,
            // URECPE / URSQRTE
            (false, 0b11100) if size == 2 => urecpe(nu as u32) as u64,
            (true, 0b11100) if size == 2 => ursqrte(nu as u32) as u64,
            _ => 0,
        };
        write_lane(&mut res, esize, e, v);
    }
    state.write_v(rd, res);
    0
}

pub fn exec_indexed(state: &mut FpState<'_>, insn: u32) -> u64 {
    indexed_common(state, insn, false)
}

pub fn exec_scalar_indexed(state: &mut FpState<'_>, insn: u32) -> u64 {
    indexed_common(state, insn, true)
}

fn indexed_common(state: &mut FpState<'_>, insn: u32, scalar: bool) -> u64 {
    let q = bit(insn, 30);
    let u = bit(insn, 29);
    let size = bits(insn, 23, 22);
    let l = bit(insn, 21);
    let m = bit(insn, 20);
    let rm_lo = bits(insn, 19, 16);
    let opcode = bits(insn, 15, 12);
    let h = bit(insn, 11);
    let rn = bits(insn, 9, 5) as usize;
    let rd = bits(insn, 4, 0) as usize;

    if !scalar && size == 2 && opcode == 0b1110 {
        return dot_indexed(state, insn);
    }

    let vn = state.read_v(rn);
    let vd = state.read_v(rd);

    // FP indexed ops (opcode in {0b0001 FMLA, 0b0101 FMLS, 0b1001 FMUL, 0b1101 FMULX}? Check: opcode bit 3 = mul, bit 2 = sub, bit 0 = 1).
    let is_fp = (opcode & 0b0011) == 0b0001
        && matches!(opcode, 0b0001 | 0b0101 | 0b1001)
        && (u || scalar || matches!(opcode, 0b0001 | 0b0101 | 0b1001));
    let _ = is_fp;
    let is_fp_idx = (!u && matches!(opcode, 0b0001 | 0b0101 | 0b1001)) || (u && opcode == 0b1001);
    if is_fp_idx {
        let fmt = if size == 0 {
            Fmt::F16
        } else if (size & 1) != 0 {
            Fmt::F64
        } else {
            Fmt::F32
        };
        let es = fmt.bits();
        let (rm, idx) = if fmt == Fmt::F16 {
            (rm_lo as usize, ((h as usize) << 2) | ((l as usize) << 1) | (m as usize))
        } else if fmt == Fmt::F64 {
            ((rm_lo | ((m as u32) << 4)) as usize, h as usize)
        } else {
            ((rm_lo | ((m as u32) << 4)) as usize, ((h as usize) << 1) | (l as usize))
        };
        let elem = read_lane_u(state.read_v(rm), es, idx);
        let elems = if scalar {
            1
        } else if q {
            (128 / es) as usize
        } else {
            (64 / es) as usize
        };
        let mut res = 0u128;
        for e in 0..elems {
            let n = read_lane_u(vn, es, e);
            let d = read_lane_u(vd, es, e);
            let v = match (u, opcode) {
                (false, 0b0001) => ffma(fmt, d, n, elem, *state.fpcr, state.fpsr), // FMLA
                (false, 0b0101) => ffma(fmt, d, n ^ fmt.sign_mask(), elem, *state.fpcr, state.fpsr), // FMLS
                (false, 0b1001) => fmul(fmt, n, elem, *state.fpcr, state.fpsr),    // FMUL
                (true, 0b1001) => fmulx(fmt, n, elem, *state.fpcr, state.fpsr),    // FMULX
                _ => 0,
            };
            write_lane(&mut res, es, e, v);
        }
        state.write_v(rd, res);
        return 0;
    }

    // Integer indexed ops.
    let esize = 8u32 << size;
    let (rm, idx) = if esize == 16 {
        (rm_lo as usize, ((h as usize) << 2) | ((l as usize) << 1) | (m as usize))
    } else {
        ((rm_lo | ((m as u32) << 4)) as usize, ((h as usize) << 1) | (l as usize))
    };
    let vm = state.read_v(rm);
    let mu = read_lane_u(vm, esize, idx);
    let ms = read_lane_s(vm, esize, idx);
    let mut res = 0u128;

    // Widening ops (SMULL/2, UMULL/2, SMLAL/2, UMLAL/2, SMLSL/2, UMLSL/2, SQDMULL/2, SQDMLAL/2, SQDMLSL/2).
    if matches!(opcode, 0b0010 | 0b0011 | 0b0110 | 0b0111 | 0b1010 | 0b1011) {
        let wide = esize * 2;
        let elems = if scalar { 1 } else { (64 / esize) as usize };
        for e in 0..elems {
            let nidx = if !scalar && q { elems + e } else { e };
            let nu = read_lane_u(vn, esize, nidx);
            let ns = read_lane_s(vn, esize, nidx);
            let du = read_lane_u(vd, wide, e);
            let ds = read_lane_s(vd, wide, e);
            let v = match (u, opcode) {
                (false, 0b0010) => ds.wrapping_add(ns * ms) as u64, // SMLAL
                (true, 0b0010) => du.wrapping_add(nu * mu),         // UMLAL
                (false, 0b0011) => signed_sat(ds as i128 + (ns as i128) * (ms as i128) * 2, wide, state.fpsr), // SQDMLAL
                (false, 0b0110) => ds.wrapping_sub(ns * ms) as u64,                                            // SMLSL
                (true, 0b0110) => du.wrapping_sub(nu * mu),                                                    // UMLSL
                (false, 0b0111) => signed_sat(ds as i128 - (ns as i128) * (ms as i128) * 2, wide, state.fpsr), // SQDMLSL
                (false, 0b1010) => (ns * ms) as u64,                                                           // SMULL
                (true, 0b1010) => nu * mu,                                                                     // UMULL
                (false, 0b1011) => signed_sat((ns as i128) * (ms as i128) * 2, wide, state.fpsr), // SQDMULL
                _ => 0,
            };
            write_lane(&mut res, wide, e, v);
        }
        state.write_v(rd, res);
        return 0;
    }

    // Same-width ops (MLA, MLS, MUL, SQDMULH, SQRDMULH).
    let elems = if scalar {
        1
    } else if q {
        (128 / esize) as usize
    } else {
        (64 / esize) as usize
    };
    for e in 0..elems {
        let nu = read_lane_u(vn, esize, e);
        let ns = read_lane_s(vn, esize, e);
        let du = read_lane_u(vd, esize, e);
        let v = match (u, opcode) {
            (true, 0b0000) => du.wrapping_add(nu.wrapping_mul(mu)), // MLA
            (true, 0b0100) => du.wrapping_sub(nu.wrapping_mul(mu)), // MLS
            (false, 0b1000) => nu.wrapping_mul(mu),                 // MUL
            (false, 0b1100) => sqdmul_helper(ns, ms, esize, false, state.fpsr) as u64, // SQDMULH
            (false, 0b1101) => sqdmul_helper(ns, ms, esize, true, state.fpsr) as u64, // SQRDMULH
            _ => 0,
        };
        write_lane(&mut res, esize, e, v);
    }
    state.write_v(rd, res);
    0
}

pub fn exec_across_lanes(state: &mut FpState<'_>, insn: u32) -> u64 {
    let q = bit(insn, 30);
    let u = bit(insn, 29);
    let size = bits(insn, 23, 22);
    let opcode = bits(insn, 16, 12);
    let rn = bits(insn, 9, 5) as usize;
    let rd = bits(insn, 4, 0) as usize;
    let vn = state.read_v(rn);

    // FP across lanes: FMAXNMV, FMINNMV, FMAXV, FMINV (4S for U=1, 4H/8H for U=0).
    if matches!(opcode, 0b01100 | 0b01111) {
        let (fmt, elems) = if u {
            (Fmt::F32, 4usize)
        } else {
            (Fmt::F16, if q { 8 } else { 4 })
        };
        let is_min = (size & 2) != 0;
        let es = fmt.bits();
        let mut vals = [0u64; 8];
        for (i, v) in vals.iter_mut().enumerate().take(elems) {
            *v = read_lane_u(vn, es, i);
        }
        let mut n = elems;
        while n > 1 {
            for i in 0..n / 2 {
                let (a, b) = (vals[2 * i], vals[2 * i + 1]);
                vals[i] = if opcode == 0b01100 {
                    fminmaxnm(fmt, a, b, !is_min, *state.fpcr, state.fpsr)
                } else {
                    fminmax(fmt, a, b, !is_min, *state.fpcr, state.fpsr)
                };
            }
            n /= 2;
        }
        if fmt == Fmt::F16 {
            state.write_h(rd, vals[0] as u16);
        } else {
            state.write_s(rd, vals[0] as u32);
        }
        return 0;
    }

    let esize = 8u32 << size;
    let datasize = if q { 128 } else { 64 };
    let elems = (datasize / esize) as usize;
    let out: u64 = match (u, opcode) {
        // SADDLV / UADDLV
        (false, 0b00011) => {
            let mut sum = 0i128;
            for e in 0..elems {
                sum += read_lane_s(vn, esize, e) as i128;
            }
            (sum as u64) & lane_mask(esize * 2)
        }
        (true, 0b00011) => {
            let mut sum = 0u128;
            for e in 0..elems {
                sum += read_lane_u(vn, esize, e) as u128;
            }
            (sum as u64) & lane_mask(esize * 2)
        }
        // SMAXV / UMAXV
        (false, 0b01010) => {
            let mut m = read_lane_s(vn, esize, 0);
            for e in 1..elems {
                m = m.max(read_lane_s(vn, esize, e));
            }
            (m as u64) & lane_mask(esize)
        }
        (true, 0b01010) => {
            let mut m = read_lane_u(vn, esize, 0);
            for e in 1..elems {
                m = m.max(read_lane_u(vn, esize, e));
            }
            m
        }
        // SMINV / UMINV
        (false, 0b11010) => {
            let mut m = read_lane_s(vn, esize, 0);
            for e in 1..elems {
                m = m.min(read_lane_s(vn, esize, e));
            }
            (m as u64) & lane_mask(esize)
        }
        (true, 0b11010) => {
            let mut m = read_lane_u(vn, esize, 0);
            for e in 1..elems {
                m = m.min(read_lane_u(vn, esize, e));
            }
            m
        }
        // ADDV
        (false, 0b11011) => {
            let mut sum = 0u64;
            for e in 0..elems {
                sum = sum.wrapping_add(read_lane_u(vn, esize, e));
            }
            sum & lane_mask(esize)
        }
        _ => 0,
    };
    state.write_d(rd, out);
    0
}

pub fn exec_permute(state: &mut FpState<'_>, insn: u32) -> u64 {
    let q = bit(insn, 30);
    let size = bits(insn, 23, 22);
    let rm = bits(insn, 20, 16) as usize;
    let opcode = bits(insn, 14, 12);
    let rn = bits(insn, 9, 5) as usize;
    let rd = bits(insn, 4, 0) as usize;
    let esize = 8u32 << size;
    let datasize = if q { 128 } else { 64 };
    let elems = (datasize / esize) as usize;
    let vn = state.read_v(rn);
    let vm = state.read_v(rm);
    let mut res = 0u128;

    let read_pair = |idx: usize| -> u64 {
        if idx < elems {
            read_lane_u(vn, esize, idx)
        } else {
            read_lane_u(vm, esize, idx - elems)
        }
    };

    match opcode {
        0b001 => {
            // UZP1
            for e in 0..elems {
                write_lane(&mut res, esize, e, read_pair(2 * e));
            }
        }
        0b010 => {
            // TRN1
            for e in (0..elems).step_by(2) {
                write_lane(&mut res, esize, e, read_lane_u(vn, esize, e));
                write_lane(&mut res, esize, e + 1, read_lane_u(vm, esize, e));
            }
        }
        0b011 => {
            // ZIP1
            for e in 0..(elems / 2) {
                write_lane(&mut res, esize, 2 * e, read_lane_u(vn, esize, e));
                write_lane(&mut res, esize, 2 * e + 1, read_lane_u(vm, esize, e));
            }
        }
        0b101 => {
            // UZP2
            for e in 0..elems {
                write_lane(&mut res, esize, e, read_pair(2 * e + 1));
            }
        }
        0b110 => {
            // TRN2
            for e in (0..elems).step_by(2) {
                write_lane(&mut res, esize, e, read_lane_u(vn, esize, e + 1));
                write_lane(&mut res, esize, e + 1, read_lane_u(vm, esize, e + 1));
            }
        }
        0b111 => {
            // ZIP2
            let base = elems / 2;
            for e in 0..base {
                write_lane(&mut res, esize, 2 * e, read_lane_u(vn, esize, base + e));
                write_lane(&mut res, esize, 2 * e + 1, read_lane_u(vm, esize, base + e));
            }
        }
        _ => {}
    }
    state.write_v(rd, res);
    0
}

pub fn exec_ext(state: &mut FpState<'_>, insn: u32) -> u64 {
    let q = bit(insn, 30);
    let rm = bits(insn, 20, 16) as usize;
    let imm4 = bits(insn, 14, 11) as usize;
    let rn = bits(insn, 9, 5) as usize;
    let rd = bits(insn, 4, 0) as usize;
    let datasize = if q { 16 } else { 8 };
    let nbytes = state.read_v(rn).to_le_bytes();
    let mbytes = state.read_v(rm).to_le_bytes();
    let mut out = [0u8; 16];
    for (i, slot) in out.iter_mut().enumerate().take(datasize) {
        let src_i = i + imm4;
        *slot = if src_i < datasize {
            nbytes[src_i]
        } else {
            mbytes[src_i - datasize]
        };
    }
    state.write_v(rd, u128::from_le_bytes(out));
    0
}

pub fn exec_tbl(state: &mut FpState<'_>, insn: u32) -> u64 {
    let q = bit(insn, 30);
    let rm = bits(insn, 20, 16) as usize;
    let len = bits(insn, 14, 13) as usize + 1;
    let is_tbx = bit(insn, 12);
    let rn = bits(insn, 9, 5) as usize;
    let rd = bits(insn, 4, 0) as usize;

    let mut table = [0u8; 64];
    for r in 0..len {
        let b = state.read_v((rn + r) & 31).to_le_bytes();
        table[r * 16..(r + 1) * 16].copy_from_slice(&b);
    }
    let tbl_len = len * 16;
    let idx = state.read_v(rm).to_le_bytes();
    let mut out = if is_tbx {
        state.read_v(rd).to_le_bytes()
    } else {
        [0u8; 16]
    };
    let datasize = if q { 16 } else { 8 };
    for i in 0..datasize {
        let k = idx[i] as usize;
        if k < tbl_len {
            out[i] = table[k];
        } else if !is_tbx {
            out[i] = 0;
        }
    }
    if !q {
        out[8..].fill(0);
    }
    state.write_v(rd, u128::from_le_bytes(out));
    0
}

pub fn exec_scalar_pairwise(state: &mut FpState<'_>, insn: u32) -> u64 {
    let u = bit(insn, 29);
    let size = bits(insn, 23, 22);
    let opcode = bits(insn, 16, 12);
    let rn = bits(insn, 9, 5) as usize;
    let rd = bits(insn, 4, 0) as usize;
    let vn = state.read_v(rn);
    if opcode == 0b11011 {
        // Integer ADDP (2D -> D)
        let a = read_lane_u(vn, 64, 0);
        let b = read_lane_u(vn, 64, 1);
        state.write_d(rd, a.wrapping_add(b));
        return 0;
    }
    let is_half = !u;
    let fmt = if is_half {
        Fmt::F16
    } else {
        simd_fp_fmt((size & 1) != 0)
    };
    let es = fmt.bits();
    let a = read_lane_u(vn, es, 0);
    let b = read_lane_u(vn, es, 1);
    let sz_hi = (size >> 1) & 1;
    let v = match (u || is_half, sz_hi, opcode) {
        (true, 0, 0b01100) => fminmaxnm(fmt, a, b, true, *state.fpcr, state.fpsr), // FMAXNMP
        (true, 1, 0b01100) => fminmaxnm(fmt, a, b, false, *state.fpcr, state.fpsr), // FMINNMP
        (true, 0, 0b01101) => fadd(fmt, a, b, *state.fpcr, state.fpsr),            // FADDP
        (true, 0, 0b01111) => fminmax(fmt, a, b, true, *state.fpcr, state.fpsr),   // FMAXP
        (true, 1, 0b01111) => fminmax(fmt, a, b, false, *state.fpcr, state.fpsr),  // FMINP
        _ => 0,
    };
    let _ = fp::cond_holds;
    if is_half {
        state.write_h(rd, v as u16);
    } else {
        state.write_d(rd, v);
    }
    0
}
