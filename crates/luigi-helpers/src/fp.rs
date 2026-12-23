//! Pure-integer, `no_std`, bit-exact ARMv8-A IEEE-754 floating-point engine (`f16`, `f32`, `f64`).
//!
//! Uses a single normalized internal representation and wide integer arithmetic (`U256` for exact FMA,
//! division, and square root), so results match hardware / QEMU bit-for-bit across all rounding modes,
//! `FZ`, `DN`, `AHP`, subnormals, NaN propagation, and cumulative `FPSR` exception flags.

use crate::{
    FPCR_AHP, FPCR_DN, FPCR_FZ, FPCR_FZ16, FPCR_RMODE_MASK, FPCR_RMODE_SHIFT, FPSR_DZC, FPSR_IDC, FPSR_IOC, FPSR_IXC,
    FPSR_OFC, FPSR_UFC, FpState,
};

/// Rounding modes matching `FPCR.RMode` (plus tie-away `RA` and round-to-odd `RO`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RMode {
    /// Round to nearest, ties to even (`FPCR.RMode = 0`).
    Rn = 0,
    /// Round towards +infinity (`FPCR.RMode = 1`).
    Rp = 1,
    /// Round towards -infinity (`FPCR.RMode = 2`).
    Rm = 2,
    /// Round towards zero (`FPCR.RMode = 3`).
    Rz = 3,
    /// Round to nearest, ties away from zero (`FRINTA`, `FCVTAS`, `FCVTAU`).
    Ra = 4,
    /// Round to odd (`FCVTXN`).
    Ro = 5,
}

#[inline]
pub fn fpcr_rmode(fpcr: u32) -> RMode {
    match (fpcr & FPCR_RMODE_MASK) >> FPCR_RMODE_SHIFT {
        0 => RMode::Rn,
        1 => RMode::Rp,
        2 => RMode::Rm,
        _ => RMode::Rz,
    }
}

#[inline]
pub fn fpcr_fz(fpcr: u32) -> bool {
    (fpcr & FPCR_FZ) != 0
}

#[inline]
pub fn fpcr_dn(fpcr: u32) -> bool {
    (fpcr & FPCR_DN) != 0
}

#[inline]
pub fn fpcr_ahp(fpcr: u32) -> bool {
    (fpcr & FPCR_AHP) != 0
}

#[inline]
pub fn fpcr_fz16(fpcr: u32) -> bool {
    (fpcr & FPCR_FZ16) != 0
}

/// Flush-to-zero applies per format: FZ16 for half, FZ for single/double.
#[inline]
fn fz_enabled(fmt: Fmt, fpcr: u32) -> bool {
    if fmt == Fmt::F16 {
        fpcr_fz16(fpcr)
    } else {
        fpcr_fz(fpcr)
    }
}

/// IEEE-754 binary format descriptor (`f16`, `f32`, `f64`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fmt {
    F16,
    F32,
    F64,
}

impl Fmt {
    pub const fn from_type(t: u32) -> Fmt {
        match t {
            0 => Fmt::F32,
            1 => Fmt::F64,
            _ => Fmt::F16,
        }
    }

    pub const fn bits(self) -> u32 {
        match self {
            Fmt::F16 => 16,
            Fmt::F32 => 32,
            Fmt::F64 => 64,
        }
    }

    pub const fn exp_bits(self) -> u32 {
        match self {
            Fmt::F16 => 5,
            Fmt::F32 => 8,
            Fmt::F64 => 11,
        }
    }

    pub const fn frac_bits(self) -> u32 {
        match self {
            Fmt::F16 => 10,
            Fmt::F32 => 23,
            Fmt::F64 => 52,
        }
    }

    pub const fn bias(self) -> i32 {
        match self {
            Fmt::F16 => 15,
            Fmt::F32 => 127,
            Fmt::F64 => 1023,
        }
    }

    pub const fn max_exp(self) -> i32 {
        match self {
            Fmt::F16 => 15,
            Fmt::F32 => 127,
            Fmt::F64 => 1023,
        }
    }

    pub const fn min_exp(self) -> i32 {
        match self {
            Fmt::F16 => -14,
            Fmt::F32 => -126,
            Fmt::F64 => -1022,
        }
    }

    pub const fn sign_mask(self) -> u64 {
        1u64 << (self.bits() - 1)
    }

    pub const fn exp_mask(self) -> u64 {
        ((1u64 << self.exp_bits()) - 1) << self.frac_bits()
    }

    pub const fn frac_mask(self) -> u64 {
        (1u64 << self.frac_bits()) - 1
    }

    pub const fn qnan_bit(self) -> u64 {
        1u64 << (self.frac_bits() - 1)
    }

    pub const fn default_nan(self) -> u64 {
        self.exp_mask() | self.qnan_bit()
    }

    pub const fn inf(self, sign: bool) -> u64 {
        (if sign { self.sign_mask() } else { 0 }) | self.exp_mask()
    }

    pub const fn zero(self, sign: bool) -> u64 {
        if sign { self.sign_mask() } else { 0 }
    }

    pub const fn one(self, sign: bool) -> u64 {
        (if sign { self.sign_mask() } else { 0 }) | ((self.bias() as u64) << self.frac_bits())
    }

    pub const fn two(self, sign: bool) -> u64 {
        (if sign { self.sign_mask() } else { 0 }) | (((self.bias() + 1) as u64) << self.frac_bits())
    }

    pub const fn three(self, sign: bool) -> u64 {
        (if sign { self.sign_mask() } else { 0 })
            | (((self.bias() + 1) as u64) << self.frac_bits())
            | (1u64 << (self.frac_bits() - 1))
    }

    pub const fn max_normal(self, sign: bool) -> u64 {
        (if sign { self.sign_mask() } else { 0 }) | (self.exp_mask() - (1u64 << self.frac_bits())) | self.frac_mask()
    }

    pub const fn is_snan(self, bits: u64) -> bool {
        (bits & self.exp_mask()) == self.exp_mask() && (bits & self.frac_mask()) != 0 && (bits & self.qnan_bit()) == 0
    }

    pub const fn is_qnan(self, bits: u64) -> bool {
        (bits & self.exp_mask()) == self.exp_mask() && (bits & self.qnan_bit()) != 0
    }

    pub const fn is_nan(self, bits: u64) -> bool {
        (bits & self.exp_mask()) == self.exp_mask() && (bits & self.frac_mask()) != 0
    }

    pub const fn is_inf(self, bits: u64) -> bool {
        (bits & self.exp_mask()) == self.exp_mask() && (bits & self.frac_mask()) == 0
    }

    pub const fn is_zero(self, bits: u64) -> bool {
        (bits & !self.sign_mask()) == 0
    }

    pub const fn sign(self, bits: u64) -> bool {
        (bits & self.sign_mask()) != 0
    }

    pub const fn mask(self, bits: u64) -> u64 {
        if self.bits() == 64 {
            bits
        } else {
            bits & ((1u64 << self.bits()) - 1)
        }
    }
}

/// Unpacked finite non-zero float: `(-1)^sign * (sig / 2^62) * 2^exp`, with bit 62 of `sig` set.
///Wait: using `sig` with implicit bit at bit 62 (so `sig` is in `[2^62, 2^63)`), `sig * 2^(exp - 62)`.
#[derive(Clone, Copy, Debug)]
enum Class {
    Zero(bool),
    Inf(bool),
    Nan { snan: bool },
    Norm { sign: bool, exp: i32, sig: u64 }, // bit 62 set!
}

#[inline]
fn unpack(fmt: Fmt, raw: u64, fpsr: &mut u32, fz_enable: bool) -> Class {
    let bits = fmt.mask(raw);
    let sign = fmt.sign(bits);
    let exp_raw = ((bits & fmt.exp_mask()) >> fmt.frac_bits()) as i32;
    let frac = bits & fmt.frac_mask();
    let max_raw_exp = (1i32 << fmt.exp_bits()) - 1;

    if exp_raw == max_raw_exp {
        if frac == 0 {
            Class::Inf(sign)
        } else {
            let snan = (frac & fmt.qnan_bit()) == 0;
            Class::Nan { snan }
        }
    } else if exp_raw == 0 {
        if frac == 0 {
            Class::Zero(sign)
        } else if fz_enable {
            // FZ16 flushes half input denormals without setting IDC; FZ sets IDC.
            if fmt != Fmt::F16 {
                *fpsr |= FPSR_IDC;
            }
            Class::Zero(sign)
        } else {
            let shift = 63 - (64 - frac.leading_zeros());
            let sig = frac << (62 - (63 - frac.leading_zeros()));
            let exp = fmt.min_exp() - (fmt.frac_bits() as i32 - (63 - frac.leading_zeros()) as i32);
            let _ = shift;
            Class::Norm { sign, exp, sig }
        }
    } else {
        let shift = 62 - fmt.frac_bits();
        let sig = (1u64 << 62) | (frac << shift);
        let exp = exp_raw - fmt.bias();
        Class::Norm { sign, exp, sig }
    }
}

/// Process a single NaN operand per ARMv8-A `FPProcessNaN`.
#[inline]
fn process_nan(fmt: Fmt, bits: u64, fpcr: u32, fpsr: &mut u32) -> u64 {
    if fmt.is_snan(bits) {
        *fpsr |= FPSR_IOC;
    }
    if fpcr_dn(fpcr) {
        fmt.default_nan()
    } else {
        fmt.mask(bits) | fmt.qnan_bit()
    }
}

/// Process NaNs for 2-operand FP ops per ARMv8-A `FPProcessNaNs(op1, op2)`:
/// SNaN1 > SNaN2 > QNaN1 > QNaN2.
#[inline]
fn is_subnormal(fmt: Fmt, raw: u64) -> bool {
    let bits = fmt.mask(raw);
    (bits & fmt.exp_mask()) == 0 && (bits & fmt.frac_mask()) != 0
}

#[inline]
fn process_nans2(fmt: Fmt, a: u64, b: u64, fpcr: u32, fpsr: &mut u32) -> Option<u64> {
    let res = if fmt.is_snan(a) {
        process_nan(fmt, a, fpcr, fpsr)
    } else if fmt.is_snan(b) {
        process_nan(fmt, b, fpcr, fpsr)
    } else if fmt.is_qnan(a) {
        process_nan(fmt, a, fpcr, fpsr)
    } else if fmt.is_qnan(b) {
        process_nan(fmt, b, fpcr, fpsr)
    } else {
        return None;
    };
    // Only FZ reports flushed inputs; FZ16 does not.
    if fmt != Fmt::F16 && fpcr_fz(fpcr) && (is_subnormal(fmt, a) || is_subnormal(fmt, b)) {
        *fpsr |= FPSR_IDC;
    }
    Some(res)
}

/// Process NaNs for 3-operand FP ops (`op1`, `op2`, `op3`):
/// SNaN1 > SNaN2 > SNaN3 > QNaN1 > QNaN2 > QNaN3.
#[inline]
fn process_nans3(fmt: Fmt, a: u64, b: u64, c: u64, fpcr: u32, fpsr: &mut u32) -> Option<u64> {
    if fmt.is_snan(a) {
        Some(process_nan(fmt, a, fpcr, fpsr))
    } else if fmt.is_snan(b) {
        Some(process_nan(fmt, b, fpcr, fpsr))
    } else if fmt.is_snan(c) {
        Some(process_nan(fmt, c, fpcr, fpsr))
    } else if fmt.is_qnan(a) {
        Some(process_nan(fmt, a, fpcr, fpsr))
    } else if fmt.is_qnan(b) {
        Some(process_nan(fmt, b, fpcr, fpsr))
    } else if fmt.is_qnan(c) {
        Some(process_nan(fmt, c, fpcr, fpsr))
    } else {
        None
    }
}

#[inline]
fn round_inc(sign: bool, lsb: bool, round_bit: bool, sticky: bool, mode: RMode) -> bool {
    match mode {
        RMode::Rn => round_bit && (sticky || lsb),
        RMode::Ra => round_bit,
        RMode::Rp => !sign && (round_bit || sticky),
        RMode::Rm => sign && (round_bit || sticky),
        RMode::Rz => false,
        RMode::Ro => !lsb && (round_bit || sticky),
    }
}

/// Pack a finite non-zero number `(-1)^sign * (sig / 2^62) * 2^exp` with `sticky` into `fmt`.
/// `sig` must be normalized (bit 62 set) OR `sig` may have bit 63 set (we renormalize first).
#[allow(
    clippy::too_many_arguments,
    reason = "packing needs format, sign, exp, sig, sticky, fpcr, fpsr, mode, and fz control"
)]
fn pack(
    fmt: Fmt,
    sign: bool,
    mut exp: i32,
    mut sig: u64,
    mut sticky: bool,
    fpsr: &mut u32,
    mode: RMode,
    fz_enable: bool,
) -> u64 {
    if sig == 0 {
        return fmt.zero(sign);
    }
    // Normalize so implicit 1 is at bit 62.
    let lead = sig.leading_zeros();
    if lead == 0 {
        // Bit 63 is set: shift right by 1.
        sticky |= (sig & 1) != 0;
        sig >>= 1;
        exp += 1;
    } else if lead > 1 {
        let sh = lead - 1;
        sig <<= sh;
        exp -= sh as i32;
    }

    let fbits = fmt.frac_bits();
    let drop = 62 - fbits; // bits below the normal LSB (e.g. 10 for f64, 39 for f32, 52 for f16)

    // Subnormal / underflow path.
    if exp < fmt.min_exp() {
        let fz = fz_enable;
        // Check tininess before rounding (ARMv8-A detects tininess before rounding per Arm ARM).
        if fz {
            *fpsr |= FPSR_UFC;
            return fmt.zero(sign);
        }
        let sub_shift = (fmt.min_exp() - exp) as u32;
        let total_drop = drop + sub_shift;
        let (mant, round_bit, sub_sticky) = if total_drop >= 64 {
            let rb = total_drop == 64 && (sig >> 63) != 0;
            let st = if total_drop == 64 {
                sticky || (sig & ((1u64 << 63) - 1)) != 0
            } else {
                sticky || sig != 0
            };
            (0u64, rb, st)
        } else {
            let m = sig >> total_drop;
            let rb = ((sig >> (total_drop - 1)) & 1) != 0;
            let st = sticky || (sig & ((1u64 << (total_drop - 1)) - 1)) != 0;
            (m, rb, st)
        };
        let inexact = round_bit || sub_sticky;
        let inc = round_inc(sign, (mant & 1) != 0, round_bit, sub_sticky, mode);
        let mant_r = mant + inc as u64;
        // Wait: ARMv8-A sets UFC when tiny AND inexact (or before rounding when FZ=1).
        if inexact {
            *fpsr |= FPSR_UFC | FPSR_IXC;
        }
        if mant_r >= (1u64 << fbits) {
            // Rounded up to smallest normal.
            return (if sign { fmt.sign_mask() } else { 0 }) | (1u64 << fbits);
        }
        return (if sign { fmt.sign_mask() } else { 0 }) | mant_r;
    }

    // Normal rounding.
    let mant = sig >> drop;
    let round_bit = ((sig >> (drop - 1)) & 1) != 0;
    let rem_sticky = sticky || (sig & ((1u64 << (drop - 1)) - 1)) != 0;
    let inexact = round_bit || rem_sticky;
    let inc = round_inc(sign, (mant & 1) != 0, round_bit, rem_sticky, mode);
    let mut mant_r = mant + inc as u64;
    if mant_r >= (2u64 << fbits) {
        mant_r >>= 1;
        exp += 1;
    }

    if exp > fmt.max_exp() {
        *fpsr |= FPSR_OFC | FPSR_IXC;
        return match mode {
            RMode::Rz | RMode::Ro => fmt.max_normal(sign),
            RMode::Rp if sign => fmt.max_normal(true),
            RMode::Rm if !sign => fmt.max_normal(false),
            _ => fmt.inf(sign),
        };
    }

    if inexact {
        *fpsr |= FPSR_IXC;
    }

    let exp_bits = ((exp + fmt.bias()) as u64) << fbits;
    (if sign { fmt.sign_mask() } else { 0 }) | exp_bits | (mant_r & fmt.frac_mask())
}

/// Pack with `u128` significand where implicit 1 is at bit 126 (for exact FMA / mul / add / div / sqrt).
#[allow(
    clippy::too_many_arguments,
    reason = "packing needs format, sign, exp, sig, sticky, fpcr, fpsr, mode, and fz control"
)]
fn pack_u128(
    fmt: Fmt,
    sign: bool,
    mut exp: i32,
    mut sig: u128,
    mut sticky: bool,
    fpsr: &mut u32,
    mode: RMode,
    fz_enable: bool,
) -> u64 {
    if sig == 0 {
        return fmt.zero(sign);
    }
    let lead = sig.leading_zeros();
    if lead == 0 {
        sticky |= (sig & 1) != 0;
        sig >>= 1;
        exp += 1;
    } else if lead > 1 {
        let sh = lead - 1;
        sig <<= sh;
        exp -= sh as i32;
    }
    // Fold bits 63..0 into sticky, placing implicit 1 at bit 62.
    let lo = sig as u64;
    sticky |= lo != 0;
    let sig64 = (sig >> 64) as u64;
    pack(fmt, sign, exp, sig64, sticky, fpsr, mode, fz_enable)
}

#[inline]
fn pack_f16_ahp(sign: bool, mut exp: i32, mut sig: u64, mut sticky: bool, fpsr: &mut u32, mode: RMode) -> u64 {
    // Alternative half-precision (`FPCR.AHP = 1`): exp=31 is normal (max_exp = 16), no Inf/NaN.
    if sig == 0 {
        return Fmt::F16.zero(sign);
    }
    let lead = sig.leading_zeros();
    if lead == 0 {
        sticky |= (sig & 1) != 0;
        sig >>= 1;
        exp += 1;
    } else if lead > 1 {
        let sh = lead - 1;
        sig <<= sh;
        exp -= sh as i32;
    }
    let fbits = 10u32;
    let drop = 62 - fbits;
    if exp < -14 {
        let total_drop = drop + (-14 - exp) as u32;
        let (mant, rb, st) = if total_drop >= 64 {
            let rb = total_drop == 64 && (sig >> 63) != 0;
            let st = if total_drop == 64 {
                sticky || (sig & ((1u64 << 63) - 1)) != 0
            } else {
                sticky || sig != 0
            };
            (0u64, rb, st)
        } else {
            (
                sig >> total_drop,
                ((sig >> (total_drop - 1)) & 1) != 0,
                sticky || (sig & ((1u64 << (total_drop - 1)) - 1)) != 0,
            )
        };
        let inexact = rb || st;
        let mant_r = mant + round_inc(sign, (mant & 1) != 0, rb, st, mode) as u64;
        if inexact {
            *fpsr |= FPSR_UFC | FPSR_IXC;
        }
        return (if sign { 0x8000 } else { 0 }) | mant_r;
    }
    let mant = sig >> drop;
    let rb = ((sig >> (drop - 1)) & 1) != 0;
    let st = sticky || (sig & ((1u64 << (drop - 1)) - 1)) != 0;
    let inexact = rb || st;
    let mut mant_r = mant + round_inc(sign, (mant & 1) != 0, rb, st, mode) as u64;
    if mant_r >= (2u64 << fbits) {
        mant_r >>= 1;
        exp += 1;
    }
    if exp > 16 {
        *fpsr |= FPSR_IOC;
        return if sign { 0xFFFF } else { 0x7FFF };
    }
    if inexact {
        *fpsr |= FPSR_IXC;
    }
    (if sign { 0x8000 } else { 0 }) | (((exp + 15) as u64) << 10) | (mant_r & 0x3FF)
}

/// Shift `u128` right by `shift`, folding shifted-out bits into sticky.
#[inline]
fn shr_sticky_u128(v: u128, shift: u32) -> (u128, bool) {
    if shift == 0 {
        (v, false)
    } else if shift >= 128 {
        (0, v != 0)
    } else {
        (v >> shift, (v & ((1u128 << shift) - 1)) != 0)
    }
}

/// Exact floating-point add of two normalized non-zero values (with `sig` bit 126 set).
#[allow(
    clippy::too_many_arguments,
    reason = "normalized add needs both operands' sign, exponent, significand, plus fp state"
)]
fn add_norm_u128(
    fmt: Fmt,
    sa: bool,
    ea: i32,
    ma: u128,
    sb: bool,
    eb: i32,
    mb: u128,
    fpsr: &mut u32,
    mode: RMode,
    fz_enable: bool,
) -> u64 {
    let (s_big, e_big, m_big, s_sm, e_sm, m_sm) = if ea > eb || (ea == eb && ma >= mb) {
        (sa, ea, ma, sb, eb, mb)
    } else {
        (sb, eb, mb, sa, ea, ma)
    };
    let diff = (e_big - e_sm) as u32;
    let (m_sm_sh, sticky) = shr_sticky_u128(m_sm, diff);

    if s_big == s_sm {
        let sum = m_big.wrapping_add(m_sm_sh);
        // `m_big` has bit 126 set, so sum fits in u128 (at most bit 127 set).
        pack_u128(fmt, s_big, e_big, sum, sticky, fpsr, mode, fz_enable)
    } else {
        let mut mag = m_big - m_sm_sh;
        if sticky {
            if mag == 0 {
                return fmt.zero(mode == RMode::Rm);
            }
            // Exact difference is strictly smaller than `mag`: borrow 1 and mark sticky.
            mag -= 1;
            let lead = mag.leading_zeros();
            if lead > 1 {
                let sh = lead - 1;
                let e_res = e_big - sh as i32;
                let m_res = mag << sh;
                // Keep sticky bit alive at LSB? Wait: if sticky was borrowed from bit 0 of `m_big`,
                // shifting left by `sh` places `1` at bit `sh - 1`, wait we should set sticky=true.
                // Exact value is `(m_big - m_sm_sh - eps) = (mag + (1 - eps))`.
                // Wait: if we just pass `sticky = true` with `mag`, `mag + (1 - eps)` has all 1s below LSB!
                let ones = (1u128 << sh) - 1;
                return pack_u128(fmt, s_big, e_res, m_res | ones, true, fpsr, mode, fz_enable);
            }
            return pack_u128(fmt, s_big, e_big, mag, true, fpsr, mode, fz_enable);
        }
        if mag == 0 {
            return fmt.zero(mode == RMode::Rm);
        }
        pack_u128(fmt, s_big, e_big, mag, false, fpsr, mode, fz_enable)
    }
}

pub fn fadd(fmt: Fmt, a: u64, b: u64, fpcr: u32, fpsr: &mut u32) -> u64 {
    let fz = fz_enabled(fmt, fpcr);
    if let Some(nan) = process_nans2(fmt, a, b, fpcr, fpsr) {
        return nan;
    }
    let ca = unpack(fmt, a, fpsr, fz);
    let cb = unpack(fmt, b, fpsr, fz);
    let mode = fpcr_rmode(fpcr);
    match (ca, cb) {
        (Class::Inf(sa), Class::Inf(sb)) => {
            if sa != sb {
                *fpsr |= FPSR_IOC;
                fmt.default_nan()
            } else {
                fmt.inf(sa)
            }
        }
        (Class::Inf(sa), _) => fmt.inf(sa),
        (_, Class::Inf(sb)) => fmt.inf(sb),
        (Class::Zero(sa), Class::Zero(sb)) => {
            if sa == sb {
                fmt.zero(sa)
            } else {
                fmt.zero(mode == RMode::Rm)
            }
        }
        (Class::Zero(_), Class::Norm { sign, exp, sig }) | (Class::Norm { sign, exp, sig }, Class::Zero(_)) => {
            pack(fmt, sign, exp, sig, false, fpsr, mode, fz)
        }
        (
            Class::Norm {
                sign: sa,
                exp: ea,
                sig: ma,
            },
            Class::Norm {
                sign: sb,
                exp: eb,
                sig: mb,
            },
        ) => add_norm_u128(
            fmt,
            sa,
            ea,
            (ma as u128) << 64,
            sb,
            eb,
            (mb as u128) << 64,
            fpsr,
            mode,
            fz,
        ),
        _ => unreachable!(),
    }
}

pub fn fsub(fmt: Fmt, a: u64, b: u64, fpcr: u32, fpsr: &mut u32) -> u64 {
    if let Some(nan) = process_nans2(fmt, a, b, fpcr, fpsr) {
        return nan;
    }
    fadd(fmt, a, b ^ fmt.sign_mask(), fpcr, fpsr)
}

pub fn fmul(fmt: Fmt, a: u64, b: u64, fpcr: u32, fpsr: &mut u32) -> u64 {
    let fz = fz_enabled(fmt, fpcr);
    if let Some(nan) = process_nans2(fmt, a, b, fpcr, fpsr) {
        return nan;
    }
    let ca = unpack(fmt, a, fpsr, fz);
    let cb = unpack(fmt, b, fpsr, fz);
    let mode = fpcr_rmode(fpcr);
    match (ca, cb) {
        (Class::Inf(_), Class::Zero(_)) | (Class::Zero(_), Class::Inf(_)) => {
            *fpsr |= FPSR_IOC;
            fmt.default_nan()
        }
        (Class::Inf(sa), Class::Inf(sb))
        | (Class::Inf(sa), Class::Norm { sign: sb, .. })
        | (Class::Norm { sign: sa, .. }, Class::Inf(sb)) => fmt.inf(sa ^ sb),
        (Class::Zero(sa), Class::Zero(sb))
        | (Class::Zero(sa), Class::Norm { sign: sb, .. })
        | (Class::Norm { sign: sa, .. }, Class::Zero(sb)) => fmt.zero(sa ^ sb),
        (
            Class::Norm {
                sign: sa,
                exp: ea,
                sig: ma,
            },
            Class::Norm {
                sign: sb,
                exp: eb,
                sig: mb,
            },
        ) => {
            // `ma`, `mb` have bit 62 set -> product has bit 124 or 125 set.
            // Shift left by 1 so bit 125 or 126 is set (`exp = ea + eb + 1`).
            let mut prod = (ma as u128) * (mb as u128);
            let mut exp = ea + eb;
            // Product represents `(prod / 2^124) * 2^(ea + eb)`.
            // Target representation for `pack_u128` is `(sig / 2^126) * 2^exp`.
            prod <<= 2;
            if (prod >> 127) != 0 {
                // Bit 127 set: shift right by 1.
                let st = (prod & 1) != 0;
                prod >>= 1;
                exp += 1;
                return pack_u128(fmt, sa ^ sb, exp, prod, st, fpsr, mode, fz);
            }
            pack_u128(fmt, sa ^ sb, exp, prod, false, fpsr, mode, fz)
        }
        _ => unreachable!(),
    }
}

/// Fused multiply-add: `a + b * c` with single rounding (ARMv8-A `FPMulAdd`).
pub fn ffma(fmt: Fmt, a: u64, b: u64, c: u64, fpcr: u32, fpsr: &mut u32) -> u64 {
    let fz = fz_enabled(fmt, fpcr);
    let mode = fpcr_rmode(fpcr);

    // Check ARMv8-A special `0 * Inf + QNaN`: raises IOC and returns default NaN!
    let ca_raw = unpack(fmt, a, fpsr, fz);
    let cb_raw = unpack(fmt, b, fpsr, fz);
    let cc_raw = unpack(fmt, c, fpsr, fz);
    let mul_invalid = matches!(
        (cb_raw, cc_raw),
        (Class::Inf(_), Class::Zero(_)) | (Class::Zero(_), Class::Inf(_))
    );
    if mul_invalid && matches!(ca_raw, Class::Nan { snan: false, .. }) {
        *fpsr |= FPSR_IOC;
        return fmt.default_nan();
    }

    if let Some(nan) = process_nans3(fmt, a, b, c, fpcr, fpsr) {
        return nan;
    }

    match (ca_raw, cb_raw, cc_raw) {
        (_, Class::Inf(_), Class::Zero(_)) | (_, Class::Zero(_), Class::Inf(_)) => {
            *fpsr |= FPSR_IOC;
            fmt.default_nan()
        }
        (Class::Inf(sa), Class::Inf(sb), Class::Norm { sign: sc, .. })
        | (Class::Inf(sa), Class::Norm { sign: sb, .. }, Class::Inf(sc))
        | (Class::Inf(sa), Class::Inf(sb), Class::Inf(sc)) => {
            let sp = sb ^ sc;
            if sa != sp {
                *fpsr |= FPSR_IOC;
                fmt.default_nan()
            } else {
                fmt.inf(sa)
            }
        }
        (Class::Inf(sa), _, _) => fmt.inf(sa),
        (_, Class::Inf(sb), Class::Norm { sign: sc, .. })
        | (_, Class::Norm { sign: sb, .. }, Class::Inf(sc))
        | (_, Class::Inf(sb), Class::Inf(sc)) => fmt.inf(sb ^ sc),
        (Class::Zero(sa), Class::Zero(sb), _) | (Class::Zero(sa), _, Class::Zero(sb)) => {
            let sp = match (cb_raw, cc_raw) {
                (Class::Zero(s1), Class::Zero(s2))
                | (Class::Zero(s1), Class::Norm { sign: s2, .. })
                | (Class::Norm { sign: s1, .. }, Class::Zero(s2)) => s1 ^ s2,
                _ => unreachable!(),
            };
            let _ = sb;
            if sa == sp {
                fmt.zero(sa)
            } else {
                fmt.zero(mode == RMode::Rm)
            }
        }
        (Class::Norm { sign, exp, sig }, Class::Zero(_), _) | (Class::Norm { sign, exp, sig }, _, Class::Zero(_)) => {
            pack(fmt, sign, exp, sig, false, fpsr, mode, fz)
        }
        (
            Class::Zero(_),
            Class::Norm {
                sign: sb,
                exp: eb,
                sig: mb,
            },
            Class::Norm {
                sign: sc,
                exp: ec,
                sig: mc,
            },
        ) => {
            let mut prod = ((mb as u128) * (mc as u128)) << 2;
            let mut exp = eb + ec;
            if (prod >> 127) != 0 {
                let st = (prod & 1) != 0;
                prod >>= 1;
                exp += 1;
                return pack_u128(fmt, sb ^ sc, exp, prod, st, fpsr, mode, fz);
            }
            pack_u128(fmt, sb ^ sc, exp, prod, false, fpsr, mode, fz)
        }
        (
            Class::Norm {
                sign: sa,
                exp: ea,
                sig: ma,
            },
            Class::Norm {
                sign: sb,
                exp: eb,
                sig: mb,
            },
            Class::Norm {
                sign: sc,
                exp: ec,
                sig: mc,
            },
        ) => {
            let sp = sb ^ sc;
            // Exact product: `mb * mc` is at most 126 bits (bit 62 * bit 62 = bit 124, or 125).
            // Shifting left by 2 puts the implicit 1 at bit 126 (or 127).
            let mut prod = ((mb as u128) * (mc as u128)) << 2;
            let mut ep = eb + ec;
            let mut prod_sticky = false;
            if (prod >> 127) != 0 {
                prod_sticky = (prod & 1) != 0;
                prod >>= 1;
                ep += 1;
            }
            // Note: `prod` has implicit 1 at bit 126; exact if `prod_sticky == false`.
            let va = (ma as u128) << 64;
            let (s_big, e_big, m_big, big_st, s_sm, e_sm, m_sm, sm_st) = if ea > ep || (ea == ep && va >= prod) {
                (sa, ea, va, false, sp, ep, prod, prod_sticky)
            } else {
                (sp, ep, prod, prod_sticky, sa, ea, va, false)
            };
            let diff = (e_big - e_sm) as u32;
            let (m_sm_sh, sh_st) = shr_sticky_u128(m_sm, diff);
            let sticky_sm = sm_st || sh_st;
            if s_big == s_sm {
                let sum = m_big.wrapping_add(m_sm_sh);
                pack_u128(fmt, s_big, e_big, sum, big_st || sticky_sm, fpsr, mode, fz)
            } else {
                // Careful when `big_st` and `sticky_sm` are both possible (here `va` is exact so `big_st` is only true if `prod` shifted 1 bit).
                // Use 256-bit exact difference for complete bit-exactness!
                let big_lo = if big_st { 1u128 << 127 } else { 0 };
                let (sm_hi, sm_lo, sm_extra) = if diff == 0 {
                    (m_sm, if sm_st { 1u128 << 127 } else { 0 }, false)
                } else if diff < 128 {
                    let lo = (m_sm << (128 - diff)) | (if sm_st { 1u128 << (127 - diff) } else { 0 });
                    (m_sm >> diff, lo, false)
                } else if diff == 128 {
                    (0, m_sm, sm_st)
                } else if diff < 256 {
                    let d = diff - 128;
                    let extra = sm_st || (m_sm & ((1u128 << d) - 1)) != 0;
                    (0, m_sm >> d, extra)
                } else {
                    (0, 0, true)
                };
                // Subtract `(sm_hi, sm_lo)` from `(m_big, big_lo)`.
                let (mut d_lo, borrow1) = big_lo.overflowing_sub(sm_lo);
                let mut d_hi = m_big.wrapping_sub(sm_hi).wrapping_sub(borrow1 as u128);
                let mut st = sm_extra;
                if sm_extra {
                    // Strictly smaller than (d_hi, d_lo).
                    let (nl, b) = d_lo.overflowing_sub(1);
                    d_lo = nl;
                    d_hi = d_hi.wrapping_sub(b as u128);
                    st = true;
                }
                if d_hi == 0 && d_lo == 0 && !st {
                    return fmt.zero(mode == RMode::Rm);
                }
                // Normalize `(d_hi, d_lo)` so bit 126 of `d_hi` is set.
                let mut res_exp = e_big;
                if d_hi == 0 {
                    d_hi = d_lo;
                    d_lo = 0;
                    res_exp -= 128;
                }
                let lead = d_hi.leading_zeros();
                if lead > 1 {
                    let sh = lead - 1;
                    d_hi = (d_hi << sh) | (d_lo >> (128 - sh));
                    d_lo <<= sh;
                    res_exp -= sh as i32;
                }
                st |= d_lo != 0;
                if st && sm_extra && d_hi == 0 {
                    // Shouldn't happen since normalized.
                }
                pack_u128(fmt, s_big, res_exp, d_hi, st, fpsr, mode, fz)
            }
        }
        _ => unreachable!(),
    }
}

pub fn fdiv(fmt: Fmt, a: u64, b: u64, fpcr: u32, fpsr: &mut u32) -> u64 {
    let fz = fz_enabled(fmt, fpcr);
    if let Some(nan) = process_nans2(fmt, a, b, fpcr, fpsr) {
        return nan;
    }
    let ca = unpack(fmt, a, fpsr, fz);
    let cb = unpack(fmt, b, fpsr, fz);
    let mode = fpcr_rmode(fpcr);
    match (ca, cb) {
        (Class::Inf(_), Class::Inf(_)) | (Class::Zero(_), Class::Zero(_)) => {
            *fpsr |= FPSR_IOC;
            fmt.default_nan()
        }
        (Class::Inf(sa), Class::Zero(sb)) | (Class::Inf(sa), Class::Norm { sign: sb, .. }) => fmt.inf(sa ^ sb),
        (Class::Zero(sa), Class::Inf(sb)) | (Class::Zero(sa), Class::Norm { sign: sb, .. }) => fmt.zero(sa ^ sb),
        (Class::Norm { sign: sa, .. }, Class::Inf(sb)) => fmt.zero(sa ^ sb),
        (Class::Norm { sign: sa, .. }, Class::Zero(sb)) => {
            *fpsr |= FPSR_DZC;
            fmt.inf(sa ^ sb)
        }
        (
            Class::Norm {
                sign: sa,
                exp: ea,
                sig: ma,
            },
            Class::Norm {
                sign: sb,
                exp: eb,
                sig: mb,
            },
        ) => {
            // Long division producing 63 bits + sticky.
            let mut rem = ma as u128;
            let div = mb as u128;
            let mut exp = ea - eb;
            if rem < div {
                rem <<= 1;
                exp -= 1;
            }
            let mut q = 0u64;
            for bit in (0..63).rev() {
                if rem >= div {
                    rem -= div;
                    q |= 1u64 << bit;
                }
                rem <<= 1;
            }
            let sticky = rem != 0;
            pack(fmt, sa ^ sb, exp, q, sticky, fpsr, mode, fz)
        }
        _ => unreachable!(),
    }
}

pub fn fsqrt(fmt: Fmt, a: u64, fpcr: u32, fpsr: &mut u32) -> u64 {
    let fz = fz_enabled(fmt, fpcr);
    if fmt.is_nan(a) {
        return process_nan(fmt, a, fpcr, fpsr);
    }
    let ca = unpack(fmt, a, fpsr, fz);
    let mode = fpcr_rmode(fpcr);
    match ca {
        Class::Zero(s) => fmt.zero(s),
        Class::Inf(false) => fmt.inf(false),
        Class::Inf(true) | Class::Norm { sign: true, .. } => {
            *fpsr |= FPSR_IOC;
            fmt.default_nan()
        }
        Class::Norm { sign: false, exp, sig } => {
            let rad = if exp & 1 == 0 {
                (sig as u128) << 62
            } else {
                (sig as u128) << 63
            };
            let res_exp = if exp & 1 == 0 { exp / 2 } else { (exp - 1) / 2 };
            // Exact digit-by-digit integer square root of `rad` (128-bit).
            let mut root = 0u128;
            let mut rem = rad;
            let mut bit = 1u128 << 126;
            while bit > rem {
                bit >>= 2;
            }
            while bit != 0 {
                if rem >= root + bit {
                    rem -= root + bit;
                    root = (root >> 1) + bit;
                } else {
                    root >>= 1;
                }
                bit >>= 2;
            }
            let sticky = rem != 0;
            pack(fmt, false, res_exp, root as u64, sticky, fpsr, mode, fz)
        }
        _ => unreachable!(),
    }
}

/// ARMv8-A `FMAX` / `FMIN` (with `is_max`).
pub fn fminmax(fmt: Fmt, a: u64, b: u64, is_max: bool, fpcr: u32, fpsr: &mut u32) -> u64 {
    let fz = fz_enabled(fmt, fpcr);
    if let Some(nan) = process_nans2(fmt, a, b, fpcr, fpsr) {
        return nan;
    }
    let ca = unpack(fmt, a, fpsr, fz);
    let cb = unpack(fmt, b, fpsr, fz);
    // A flushed input yields a zero, not its original bits.
    let value = |class, raw| match class {
        Class::Zero(sign) => fmt.zero(sign),
        _ => fmt.mask(raw),
    };
    let a_val = value(ca, a);
    let b_val = value(cb, b);
    let cmp = cmp_classes(ca, cb);
    if cmp == 0 {
        // Equal: handle +0 vs -0.
        match (ca, cb) {
            (Class::Zero(sa), Class::Zero(sb)) if sa != sb => {
                return fmt.zero(!is_max);
            }
            _ => return a_val,
        }
    }
    let a_wins = if is_max { cmp > 0 } else { cmp < 0 };
    if a_wins { a_val } else { b_val }
}

/// ARMv8-A `FMAXNM` / `FMINNM`: returns the number if only one operand is a quiet NaN.
pub fn fminmaxnm(fmt: Fmt, a: u64, b: u64, is_max: bool, fpcr: u32, fpsr: &mut u32) -> u64 {
    let a_snan = fmt.is_snan(a);
    let b_snan = fmt.is_snan(b);
    let a_qnan = fmt.is_qnan(a);
    let b_qnan = fmt.is_qnan(b);
    if a_snan || b_snan || (a_qnan && b_qnan) {
        return process_nans2(fmt, a, b, fpcr, fpsr).unwrap();
    }
    if a_qnan || b_qnan {
        let number = if a_qnan { b } else { a };
        return match unpack(fmt, number, fpsr, fz_enabled(fmt, fpcr)) {
            Class::Zero(sign) => fmt.zero(sign),
            _ => fmt.mask(number),
        };
    }
    fminmax(fmt, a, b, is_max, fpcr, fpsr)
}

/// Returns -1 if a < b, 0 if a == b, +1 if a > b (assumes no NaNs).
fn cmp_classes(a: Class, b: Class) -> i32 {
    match (a, b) {
        (Class::Zero(_), Class::Zero(_)) => 0,
        (Class::Inf(sa), Class::Inf(sb)) => {
            if sa == sb {
                0
            } else if sa {
                -1
            } else {
                1
            }
        }
        (Class::Inf(true), _) => -1,
        (Class::Inf(false), _) => 1,
        (_, Class::Inf(true)) => 1,
        (_, Class::Inf(false)) => -1,
        (Class::Zero(_), Class::Norm { sign, .. }) => {
            if sign {
                1
            } else {
                -1
            }
        }
        (Class::Norm { sign, .. }, Class::Zero(_)) => {
            if sign {
                -1
            } else {
                1
            }
        }
        (
            Class::Norm {
                sign: sa,
                exp: ea,
                sig: ma,
            },
            Class::Norm {
                sign: sb,
                exp: eb,
                sig: mb,
            },
        ) => {
            if sa != sb {
                return if sa { -1 } else { 1 };
            }
            let mag = (ea, ma).cmp(&(eb, mb));
            match mag {
                core::cmp::Ordering::Equal => 0,
                core::cmp::Ordering::Less => {
                    if sa {
                        1
                    } else {
                        -1
                    }
                }
                core::cmp::Ordering::Greater => {
                    if sa {
                        -1
                    } else {
                        1
                    }
                }
            }
        }
        _ => 0,
    }
}

/// `FCMP`/`FCMPE` returning NZCV nibble (`N=8, Z=4, C=2, V=1`).
pub fn fcmp(fmt: Fmt, a: u64, b: u64, signal_qnan: bool, fpcr: u32, fpsr: &mut u32) -> u8 {
    let fz = fz_enabled(fmt, fpcr);
    if fmt.is_nan(a) || fmt.is_nan(b) {
        if fmt.is_snan(a) || fmt.is_snan(b) || signal_qnan {
            *fpsr |= FPSR_IOC;
        }
        if fmt != Fmt::F16 && fz && (is_subnormal(fmt, a) || is_subnormal(fmt, b)) {
            *fpsr |= FPSR_IDC;
        }
        return 0b0011; // unordered: N=0, Z=0, C=1, V=1
    }
    let ca = unpack(fmt, a, fpsr, fz);
    let cb = unpack(fmt, b, fpsr, fz);
    match cmp_classes(ca, cb) {
        0 => 0b0110,  // equal: Z=1, C=1
        -1 => 0b1000, // less: N=1
        _ => 0b0010,  // greater: C=1
    }
}

/// Convert float between formats (`f16`, `f32`, `f64`).
pub fn fcvt_float(
    src_fmt: Fmt,
    dst_fmt: Fmt,
    raw: u64,
    mode_override: Option<RMode>,
    fpcr: u32,
    fpsr: &mut u32,
) -> u64 {
    if src_fmt == dst_fmt {
        return fmt_mask_same(src_fmt, raw);
    }
    let ahp_src = src_fmt == Fmt::F16 && fpcr_ahp(fpcr);
    let ahp_dst = dst_fmt == Fmt::F16 && fpcr_ahp(fpcr);
    let bits = src_fmt.mask(raw);
    let sign = src_fmt.sign(bits);
    let exp_raw = ((bits & src_fmt.exp_mask()) >> src_fmt.frac_bits()) as i32;
    let frac = bits & src_fmt.frac_mask();
    let max_raw_exp = (1i32 << src_fmt.exp_bits()) - 1;
    let mode = mode_override.unwrap_or_else(|| fpcr_rmode(fpcr));
    // Conversions between formats ignore FZ16 (`FPUnpackCV`, `FPRoundCV`), so they never flush a half value.
    let fz_src = src_fmt != Fmt::F16 && fpcr_fz(fpcr);
    let fz_dst = dst_fmt != Fmt::F16 && fpcr_fz(fpcr);

    if exp_raw == max_raw_exp && !ahp_src {
        if frac == 0 {
            if ahp_dst {
                *fpsr |= FPSR_IOC;
                return if sign { 0xFFFF } else { 0x7FFF };
            }
            return dst_fmt.inf(sign);
        }
        // NaN conversion
        if src_fmt.is_snan(bits) {
            *fpsr |= FPSR_IOC;
        }
        if ahp_dst {
            *fpsr |= FPSR_IOC;
            return dst_fmt.zero(sign);
        }
        if fpcr_dn(fpcr) {
            return dst_fmt.default_nan();
        }
        let payload = if dst_fmt.frac_bits() > src_fmt.frac_bits() {
            frac << (dst_fmt.frac_bits() - src_fmt.frac_bits())
        } else {
            frac >> (src_fmt.frac_bits() - dst_fmt.frac_bits())
        };
        return (if sign { dst_fmt.sign_mask() } else { 0 }) | dst_fmt.exp_mask() | dst_fmt.qnan_bit() | payload;
    }

    let (exp, sig) = if exp_raw == 0 {
        if frac == 0 {
            return dst_fmt.zero(sign);
        }
        if fz_src {
            *fpsr |= FPSR_IDC;
            return dst_fmt.zero(sign);
        }
        let msb = 63 - frac.leading_zeros();
        let sig = frac << (62 - msb);
        let exp = src_fmt.min_exp() - (src_fmt.frac_bits() as i32 - msb as i32);
        (exp, sig)
    } else {
        let sig = (1u64 << 62) | (frac << (62 - src_fmt.frac_bits()));
        let exp = exp_raw - src_fmt.bias();
        (exp, sig)
    };

    if ahp_dst {
        pack_f16_ahp(sign, exp, sig, false, fpsr, mode)
    } else {
        pack(dst_fmt, sign, exp, sig, false, fpsr, mode, fz_dst)
    }
}

#[inline]
fn fmt_mask_same(fmt: Fmt, v: u64) -> u64 {
    fmt.mask(v)
}

/// Round floating-point value to an integral floating-point value (`FRINT*`).
pub fn frint(fmt: Fmt, a: u64, mode: RMode, exact: bool, fpcr: u32, fpsr: &mut u32) -> u64 {
    let fz = fz_enabled(fmt, fpcr);
    if fmt.is_nan(a) {
        return process_nan(fmt, a, fpcr, fpsr);
    }
    let c = unpack(fmt, a, fpsr, fz);
    match c {
        Class::Zero(s) => fmt.zero(s),
        Class::Inf(s) => fmt.inf(s),
        Class::Norm { sign, exp, sig } => {
            if exp >= fmt.frac_bits() as i32 {
                // Already an integer.
                return fmt.mask(a);
            }
            if exp < 0 {
                // |x| < 1: rounds to 0 or 1.
                if exact {
                    *fpsr |= FPSR_IXC;
                }
                let inc = match mode {
                    RMode::Rn => exp == -1 && (sig & ((1u64 << 62) - 1)) != 0,
                    RMode::Ra => exp == -1,
                    RMode::Rp => !sign,
                    RMode::Rm => sign,
                    RMode::Rz => false,
                    RMode::Ro => true,
                };
                if inc { fmt.one(sign) } else { fmt.zero(sign) }
            } else {
                // Integer bit is at `62 - exp`.
                let frac_shift = 62 - exp as u32;
                let int_part = sig >> frac_shift;
                let rb = ((sig >> (frac_shift - 1)) & 1) != 0;
                let st = (sig & ((1u64 << (frac_shift - 1)) - 1)) != 0;
                let inexact = rb || st;
                if inexact && exact {
                    *fpsr |= FPSR_IXC;
                }
                let inc = round_inc(sign, (int_part & 1) != 0, rb, st, mode);
                let mut res = (int_part + inc as u64) << frac_shift;
                let mut rexp = exp;
                if (res >> 63) != 0 {
                    res >>= 1;
                    rexp += 1;
                }
                pack(fmt, sign, rexp, res, false, fpsr, mode, fz)
            }
        }
        _ => unreachable!(),
    }
}

/// Convert float to signed/unsigned integer (with `fbits` fractional bits for fixed-point).
#[allow(
    clippy::too_many_arguments,
    reason = "fp-to-int needs format, operand, width, signedness, rounding, fbits, and fp state"
)]
pub fn fp_to_int(
    fmt: Fmt,
    raw: u64,
    int_bits: u32,
    unsigned: bool,
    mode: RMode,
    fbits: u32,
    fpcr: u32,
    fpsr: &mut u32,
) -> u64 {
    let fz = fz_enabled(fmt, fpcr);
    if fmt.is_nan(raw) {
        *fpsr |= FPSR_IOC;
        return 0;
    }
    let c = unpack(fmt, raw, fpsr, fz);
    let max_u: u64 = if int_bits == 64 {
        u64::MAX
    } else {
        (1u64 << int_bits) - 1
    };
    let max_s: u64 = (1u64 << (int_bits - 1)) - 1;
    let min_s_abs: u64 = 1u64 << (int_bits - 1);
    match c {
        Class::Zero(_) => 0,
        Class::Inf(sign) => {
            *fpsr |= FPSR_IOC;
            if unsigned {
                if sign { 0 } else { max_u }
            } else if sign {
                min_s_abs
            } else {
                max_s
            }
        }
        Class::Norm { sign, exp, sig } => {
            let scaled_exp = exp + fbits as i32;
            if scaled_exp < 0 {
                // Strictly between -1 and 1.
                let rb = scaled_exp == -1;
                let st = scaled_exp < -1 || (sig & ((1u64 << 62) - 1)) != 0;
                let inc = round_inc(sign, false, rb, st, mode);
                if inc {
                    if unsigned && sign {
                        *fpsr |= FPSR_IOC;
                        return 0;
                    }
                    *fpsr |= FPSR_IXC;
                    return if sign {
                        if int_bits == 64 { u64::MAX } else { max_u }
                    } else {
                        1
                    };
                }
                *fpsr |= FPSR_IXC;
                return 0;
            }
            if scaled_exp >= 64 {
                *fpsr |= FPSR_IOC;
                return if unsigned {
                    if sign { 0 } else { max_u }
                } else if sign {
                    min_s_abs
                } else {
                    max_s
                };
            }
            let (mag, rb, st) = if scaled_exp >= 62 {
                (sig << (scaled_exp - 62), false, false)
            } else {
                let sh = (62 - scaled_exp) as u32;
                let m = sig >> sh;
                let rb = ((sig >> (sh - 1)) & 1) != 0;
                let st = (sig & ((1u64 << (sh - 1)) - 1)) != 0;
                (m, rb, st)
            };
            let inc = round_inc(sign, (mag & 1) != 0, rb, st, mode);
            let (mag_r, overflow_64) = mag.overflowing_add(inc as u64);
            let inexact = rb || st;
            if unsigned {
                if sign {
                    if mag_r == 0 {
                        if inexact {
                            *fpsr |= FPSR_IXC;
                        }
                        0
                    } else {
                        *fpsr |= FPSR_IOC;
                        0
                    }
                } else if overflow_64 || mag_r > max_u {
                    *fpsr |= FPSR_IOC;
                    max_u
                } else {
                    if inexact {
                        *fpsr |= FPSR_IXC;
                    }
                    mag_r
                }
            } else if sign {
                if overflow_64 || mag_r > min_s_abs {
                    *fpsr |= FPSR_IOC;
                    min_s_abs
                } else {
                    if inexact {
                        *fpsr |= FPSR_IXC;
                    }
                    mag_r.wrapping_neg() & max_u
                }
            } else if overflow_64 || mag_r > max_s {
                *fpsr |= FPSR_IOC;
                max_s
            } else {
                if inexact {
                    *fpsr |= FPSR_IXC;
                }
                mag_r
            }
        }
        _ => unreachable!(),
    }
}

/// Convert signed/unsigned integer (with `fbits` fractional bits for fixed-point) to float.
pub fn int_to_fp(fmt: Fmt, raw: u64, int_bits: u32, unsigned: bool, fbits: u32, fpcr: u32, fpsr: &mut u32) -> u64 {
    let fz = fz_enabled(fmt, fpcr);
    let mode = fpcr_rmode(fpcr);
    let masked = if int_bits == 64 {
        raw
    } else {
        raw & ((1u64 << int_bits) - 1)
    };
    if masked == 0 {
        return fmt.zero(false);
    }
    let (sign, mag) = if unsigned {
        (false, masked)
    } else {
        let sbit = 1u64 << (int_bits - 1);
        if (masked & sbit) != 0 {
            let neg = masked.wrapping_neg()
                & if int_bits == 64 {
                    u64::MAX
                } else {
                    (1u64 << int_bits) - 1
                };
            (true, neg)
        } else {
            (false, masked)
        }
    };
    let msb = 63 - mag.leading_zeros();
    let exp = msb as i32 - fbits as i32;
    let (sig, sticky) = if msb <= 62 {
        (mag << (62 - msb), false)
    } else {
        // msb == 63
        (mag >> 1, (mag & 1) != 0)
    };
    pack(fmt, sign, exp, sig, sticky, fpsr, mode, fz)
}

// ---- ARMv8-A Reciprocal / Reciprocal Square-Root Estimate Tables ----

const RECIP_EST_TABLE: [u8; 128] = [
    255, 253, 251, 249, 247, 245, 243, 242, 240, 238, 236, 234, 233, 231, 229, 228, 226, 224, 223, 221, 219, 218, 216,
    215, 213, 212, 210, 209, 207, 206, 204, 203, 201, 200, 198, 197, 196, 194, 193, 192, 190, 189, 188, 186, 185, 184,
    183, 181, 180, 179, 178, 176, 175, 174, 173, 172, 170, 169, 168, 167, 166, 165, 164, 163, 162, 160, 159, 158, 157,
    156, 155, 154, 153, 152, 151, 150, 149, 148, 147, 146, 145, 144, 143, 142, 141, 140, 140, 139, 138, 137, 136, 135,
    134, 133, 132, 131, 131, 130, 129, 128, 127, 126, 126, 125, 124, 123, 122, 122, 121, 120, 119, 118, 118, 117, 116,
    115, 115, 114, 113, 112, 112, 111, 110, 109, 109, 108, 107, 107,
];

/// Exact Arm ARM `UnsignedRecipEstimate(int a)` for `a` in `[256, 511]`: returns `u8` in `[0, 255]`.
fn recip_est_u8(a: u32) -> u32 {
    let q = (a * 2) + 1;
    let b = (1u32 << 19) / q;
    let r = b.div_ceil(2);
    r.clamp(256, 511) - 256
}

/// Exact Arm ARM `UnsignedRSqrtEstimate(int a)` for `a` in `[128, 511]`.
fn rsqrt_est(a: u32) -> u32 {
    let (m, limit) = if a < 256 {
        ((a * 2 + 1) as u64, 1u64 << 26)
    } else {
        ((a | 1) as u64, 1u64 << 25)
    };
    let mut b = 511u32;
    while (b as u64) * (b as u64) * m >= limit {
        b -= 1;
    }
    let bp = (2 * b + 1) as u64;
    if b < 511 && bp * bp * m < 4 * limit {
        b += 1;
    }
    b.saturating_sub(256) & 0xFF
}

pub fn frecpe(fmt: Fmt, raw: u64, fpcr: u32, fpsr: &mut u32) -> u64 {
    let _ = RECIP_EST_TABLE;
    let fz = fz_enabled(fmt, fpcr);
    if fmt.is_nan(raw) {
        return process_nan(fmt, raw, fpcr, fpsr);
    }
    let c = unpack(fmt, raw, fpsr, fz);
    let mode = fpcr_rmode(fpcr);
    match c {
        Class::Inf(s) => fmt.zero(s),
        Class::Zero(s) => {
            *fpsr |= FPSR_DZC;
            fmt.inf(s)
        }
        Class::Norm { sign, exp, sig } => {
            // `scaled = (sig >> 54)` in `[256, 511]` (9 bits).
            let scaled = (sig >> 54) as u32;
            let result_exp = -exp - 1;
            let min_exp = fmt.min_exp();
            if fz && result_exp < min_exp {
                *fpsr |= FPSR_UFC;
                return fmt.zero(sign);
            }
            if result_exp < min_exp - 2 {
                *fpsr |= FPSR_UFC | FPSR_IXC;
                return match mode {
                    RMode::Rp if !sign => fmt.zero(false) | 1,
                    RMode::Rm if sign => fmt.zero(true) | 1,
                    _ => fmt.zero(sign),
                };
            }
            if result_exp > fmt.max_exp() {
                *fpsr |= FPSR_OFC | FPSR_IXC;
                return match mode {
                    RMode::Rz => fmt.max_normal(sign),
                    RMode::Rp if sign => fmt.max_normal(true),
                    RMode::Rm if !sign => fmt.max_normal(false),
                    _ => fmt.inf(sign),
                };
            }
            let est = recip_est_u8(scaled) as u64;
            let frac = (est << (fmt.frac_bits() - 8)) & fmt.frac_mask();
            if result_exp < min_exp {
                // Subnormal output (result_exp == min_exp - 1 or min_exp - 2).
                let sh = (min_exp - result_exp) as u32;
                let full_sig = (1u64 << fmt.frac_bits()) | frac;
                return (if sign { fmt.sign_mask() } else { 0 }) | (full_sig >> sh);
            }
            (if sign { fmt.sign_mask() } else { 0 }) | (((result_exp + fmt.bias()) as u64) << fmt.frac_bits()) | frac
        }
        _ => unreachable!(),
    }
}

pub fn frsqrte(fmt: Fmt, raw: u64, fpcr: u32, fpsr: &mut u32) -> u64 {
    let fz = fz_enabled(fmt, fpcr);
    if fmt.is_nan(raw) {
        return process_nan(fmt, raw, fpcr, fpsr);
    }
    let c = unpack(fmt, raw, fpsr, fz);
    match c {
        Class::Zero(s) => {
            *fpsr |= FPSR_DZC;
            fmt.inf(s)
        }
        Class::Inf(false) => fmt.zero(false),
        Class::Inf(true) | Class::Norm { sign: true, .. } => {
            *fpsr |= FPSR_IOC;
            fmt.default_nan()
        }
        Class::Norm { sign: false, exp, sig } => {
            let (scaled, res_exp) = if exp & 1 == 0 {
                // Value in [1, 2): scaled in [256, 511] >> 1 -> [128, 255].
                ((sig >> 55) as u32, -exp / 2 - 1)
            } else {
                // Value in [2, 4): scaled in [256, 511].
                ((sig >> 54) as u32, -(exp + 1) / 2)
            };
            let est = rsqrt_est(scaled) as u64;
            let frac = (est << (fmt.frac_bits() - 8)) & fmt.frac_mask();
            (((res_exp + fmt.bias()) as u64) << fmt.frac_bits()) | frac
        }
        _ => unreachable!(),
    }
}

pub fn frecps(fmt: Fmt, a: u64, b: u64, fpcr: u32, fpsr: &mut u32) -> u64 {
    // 2.0 - a * b (with ARMv8-A special: (Inf, 0) or (0, Inf) -> 2.0, NOT NaN!).
    // Per Arm ARM FPRecipStepFused, negate operand 1 BEFORE NaN processing.
    let fz = fz_enabled(fmt, fpcr);
    let a = a ^ fmt.sign_mask();
    if let Some(nan) = process_nans2(fmt, a, b, fpcr, fpsr) {
        return nan;
    }
    let ca = unpack(fmt, a, fpsr, fz);
    let cb = unpack(fmt, b, fpsr, fz);
    if matches!(
        (ca, cb),
        (Class::Inf(_), Class::Zero(_)) | (Class::Zero(_), Class::Inf(_))
    ) {
        return fmt.two(false);
    }
    ffma(fmt, fmt.two(false), a, b, fpcr, fpsr)
}

pub fn frsqrts(fmt: Fmt, a: u64, b: u64, fpcr: u32, fpsr: &mut u32) -> u64 {
    // (3.0 - a * b) / 2.0 (with ARMv8-A special: (Inf, 0) or (0, Inf) -> 1.5!).
    // Per Arm ARM FPRSqrtStepFused, negate operand 1 BEFORE NaN processing.
    let fz = fz_enabled(fmt, fpcr);
    let a = a ^ fmt.sign_mask();
    if let Some(nan) = process_nans2(fmt, a, b, fpcr, fpsr) {
        return nan;
    }
    let ca = unpack(fmt, a, fpsr, fz);
    let cb = unpack(fmt, b, fpsr, fz);
    if matches!(
        (ca, cb),
        (Class::Inf(_), Class::Zero(_)) | (Class::Zero(_), Class::Inf(_))
    ) {
        // 1.5
        return ((fmt.bias() as u64) << fmt.frac_bits()) | (1u64 << (fmt.frac_bits() - 1));
    }
    let num = ffma(fmt, fmt.three(false), a, b, fpcr, fpsr);
    let half = ((fmt.bias() - 1) as u64) << fmt.frac_bits();
    fmul(fmt, num, half, fpcr, fpsr)
}

pub fn frecpx(fmt: Fmt, raw: u64, fpcr: u32, fpsr: &mut u32) -> u64 {
    let fz = fz_enabled(fmt, fpcr);
    if fmt.is_nan(raw) {
        return process_nan(fmt, raw, fpcr, fpsr);
    }
    let c = unpack(fmt, raw, fpsr, fz);
    match c {
        Class::Zero(s) => {
            let max_raw = (1u64 << fmt.exp_bits()) - 1;
            (if s { fmt.sign_mask() } else { 0 }) | ((max_raw - 1) << fmt.frac_bits())
        }
        Class::Inf(s) => fmt.zero(s),
        Class::Norm { sign, exp, .. } => {
            if exp == fmt.min_exp() - 1 && fz_enabled(fmt, fpcr) {
                let max_raw = (1u64 << fmt.exp_bits()) - 1;
                (if sign { fmt.sign_mask() } else { 0 }) | ((max_raw - 1) << fmt.frac_bits())
            } else {
                // `2^(min_exp - 1)` wait: Arm ARM `FPRecipX`: result = (-1)^sign * 2^(max(exp, min_exp)?)
                // Actually: unbiased exponent of result = `-exp` clamped to `min_exp`? Arm ARM:
                //   if exp == 0: result = sign : 1s(E-1)0 : zeros(F) (i.e. bias-1 = 2^-1? No, 2^(max-1)!)
                //   else: result = sign : (~exp_bits) : zeros(F)
                let _ = exp;
                let exp_raw = (raw & fmt.exp_mask()) >> fmt.frac_bits();
                let max_raw = (1u64 << fmt.exp_bits()) - 1;
                let res_exp = if exp_raw == 0 {
                    max_raw - 1
                } else {
                    (!exp_raw) & max_raw
                };
                (if sign { fmt.sign_mask() } else { 0 }) | (res_exp << fmt.frac_bits())
            }
        }
        _ => unreachable!(),
    }
}

pub fn fmulx(fmt: Fmt, a: u64, b: u64, fpcr: u32, fpsr: &mut u32) -> u64 {
    let fz = fz_enabled(fmt, fpcr);
    if let Some(nan) = process_nans2(fmt, a, b, fpcr, fpsr) {
        return nan;
    }
    let ca = unpack(fmt, a, fpsr, fz);
    let cb = unpack(fmt, b, fpsr, fz);
    match (ca, cb) {
        (Class::Inf(sa), Class::Zero(sb)) | (Class::Zero(sa), Class::Inf(sb)) => fmt.two(sa ^ sb),
        _ => fmul(fmt, a, b, fpcr, fpsr),
    }
}

pub fn fabd(fmt: Fmt, a: u64, b: u64, fpcr: u32, fpsr: &mut u32) -> u64 {
    fsub(fmt, a, b, fpcr, fpsr) & !fmt.sign_mask()
}

/// Unsigned integer reciprocal estimate (`URECPE`, 32-bit).
pub fn urecpe(a: u32) -> u32 {
    if (a & 0x8000_0000) == 0 {
        return 0xFFFF_FFFF;
    }
    let b = ((a >> 23) & 0x1FF) * 2 + 1;
    let r = (1u64 << 19) / b as u64;
    let r = r.div_ceil(2) as u32;
    r << 23
}

/// Unsigned integer reciprocal square-root estimate (`URSQRTE`, 32-bit).
pub fn ursqrte(a: u32) -> u32 {
    if (a & 0xC000_0000) == 0 {
        return 0xFFFF_FFFF;
    }
    let scaled = a >> 23;
    let est = rsqrt_est(scaled);
    (0x100 | est) << 23
}

// ---- Helper dispatchers called from IR `CallHelper` ----

/// `imm`: bits 4:0 = rd, bits 9:5 = rn, bits 11:10 = fmt (0=S, 1=D, 2=H), bits 15:12 = op.
/// `op`: 0=FSQRT, 1=FRINTN, 2=FRINTP, 3=FRINTM, 4=FRINTZ, 5=FRINTA, 6=FRINTX, 7=FRINTI.
pub fn exec_unop(state: &mut FpState<'_>, imm: u32, _a: u64) -> u64 {
    let rd = (imm & 31) as usize;
    let rn = ((imm >> 5) & 31) as usize;
    let fmt = Fmt::from_type((imm >> 10) & 3);
    let op = (imm >> 12) & 0xF;
    let n = state.read_d(rn);
    let res = match op {
        0 => fsqrt(fmt, n, *state.fpcr, state.fpsr),
        1 => frint(fmt, n, RMode::Rn, false, *state.fpcr, state.fpsr),
        2 => frint(fmt, n, RMode::Rp, false, *state.fpcr, state.fpsr),
        3 => frint(fmt, n, RMode::Rm, false, *state.fpcr, state.fpsr),
        4 => frint(fmt, n, RMode::Rz, false, *state.fpcr, state.fpsr),
        5 => frint(fmt, n, RMode::Ra, false, *state.fpcr, state.fpsr),
        6 => frint(fmt, n, fpcr_rmode(*state.fpcr), true, *state.fpcr, state.fpsr),
        7 => frint(fmt, n, fpcr_rmode(*state.fpcr), false, *state.fpcr, state.fpsr),
        _ => n,
    };
    state.write_d(rd, fmt.mask(res));
    0
}

/// `imm`: bits 4:0 = rd, bits 9:5 = rn, bits 14:10 = rm, bits 16:15 = fmt, bits 20:17 = op.
/// `op`: 0=FMUL, 1=FDIV, 2=FADD, 3=FSUB, 4=FMAX, 5=FMIN, 6=FMAXNM, 7=FMINNM, 8=FNMUL.
pub fn exec_binop(state: &mut FpState<'_>, imm: u32, _a: u64, _b: u64) -> u64 {
    let rd = (imm & 31) as usize;
    let rn = ((imm >> 5) & 31) as usize;
    let rm = ((imm >> 10) & 31) as usize;
    let fmt = Fmt::from_type((imm >> 15) & 3);
    let op = (imm >> 17) & 0xF;
    let n = state.read_d(rn);
    let m = state.read_d(rm);
    let res = match op {
        0 => fmul(fmt, n, m, *state.fpcr, state.fpsr),
        1 => fdiv(fmt, n, m, *state.fpcr, state.fpsr),
        2 => fadd(fmt, n, m, *state.fpcr, state.fpsr),
        3 => fsub(fmt, n, m, *state.fpcr, state.fpsr),
        4 => fminmax(fmt, n, m, true, *state.fpcr, state.fpsr),
        5 => fminmax(fmt, n, m, false, *state.fpcr, state.fpsr),
        6 => fminmaxnm(fmt, n, m, true, *state.fpcr, state.fpsr),
        7 => fminmaxnm(fmt, n, m, false, *state.fpcr, state.fpsr),
        8 => fmul(fmt, n, m, *state.fpcr, state.fpsr) ^ fmt.sign_mask(),
        _ => 0,
    };
    state.write_d(rd, fmt.mask(res));
    0
}

/// `imm`: bits 4:0 = rd, 9:5 = rn, 14:10 = rm, 19:15 = ra, 21:20 = fmt, 23:22 = op.
/// `op`: 0=FMADD, 1=FMSUB, 2=FNMADD, 3=FNMSUB.
pub fn exec_fma(state: &mut FpState<'_>, imm: u32, _a: u64, _b: u64) -> u64 {
    let rd = (imm & 31) as usize;
    let rn = ((imm >> 5) & 31) as usize;
    let rm = ((imm >> 10) & 31) as usize;
    let ra = ((imm >> 15) & 31) as usize;
    let fmt = Fmt::from_type((imm >> 20) & 3);
    let op = (imm >> 22) & 3;
    let (mut n, m, mut a) = (state.read_d(rn), state.read_d(rm), state.read_d(ra));
    match op {
        0 => {}                    // a + n * m
        1 => n ^= fmt.sign_mask(), // a - n * m
        2 => {
            a ^= fmt.sign_mask();
            n ^= fmt.sign_mask();
        } // -a - n * m
        _ => a ^= fmt.sign_mask(), // -a + n * m
    }
    let res = ffma(fmt, a, n, m, *state.fpcr, state.fpsr);
    state.write_d(rd, fmt.mask(res));
    0
}

/// `imm`: bits 4:0 = rn, 9:5 = rm, 11:10 = fmt, bit 12 = cmp_zero, bit 13 = signal_qnan.
pub fn exec_cmp(state: &mut FpState<'_>, imm: u32, _a: u64, _b: u64) -> u64 {
    let rn = (imm & 31) as usize;
    let rm = ((imm >> 5) & 31) as usize;
    let fmt = Fmt::from_type((imm >> 10) & 3);
    let cmp_zero = (imm & (1 << 12)) != 0;
    let signal = (imm & (1 << 13)) != 0;
    let n = state.read_d(rn);
    let m = if cmp_zero { 0 } else { state.read_d(rm) };
    *state.flags = fcmp(fmt, n, m, signal, *state.fpcr, state.fpsr);
    0
}

/// `imm`: bits 4:0 = rn, 9:5 = rm, 11:10 = fmt, 15:12 = cond, 19:16 = nzcv, bit 20 = signal_qnan.
pub fn exec_ccmp(state: &mut FpState<'_>, imm: u32, _a: u64, _b: u64) -> u64 {
    let rn = (imm & 31) as usize;
    let rm = ((imm >> 5) & 31) as usize;
    let fmt = Fmt::from_type((imm >> 10) & 3);
    let cond = (imm >> 12) & 0xF;
    let nzcv = ((imm >> 16) & 0xF) as u8;
    let signal = (imm & (1 << 20)) != 0;
    if cond_holds(*state.flags, cond) {
        let n = state.read_d(rn);
        let m = state.read_d(rm);
        *state.flags = fcmp(fmt, n, m, signal, *state.fpcr, state.fpsr);
    } else {
        *state.flags = nzcv;
    }
    0
}

#[inline]
pub fn cond_holds(nzcv: u8, cond: u32) -> bool {
    let n = (nzcv & 8) != 0;
    let z = (nzcv & 4) != 0;
    let c = (nzcv & 2) != 0;
    let v = (nzcv & 1) != 0;
    match cond & 0xF {
        0 => z,
        1 => !z,
        2 => c,
        3 => !c,
        4 => n,
        5 => !n,
        6 => v,
        7 => !v,
        8 => c && !z,
        9 => !(c && !z),
        10 => n == v,
        11 => n != v,
        12 => !z && (n == v),
        13 => !(!z && (n == v)),
        _ => true,
    }
}

/// `imm`: bits 4:0 = rd, 9:5 = rn, 11:10 = src_fmt, 13:12 = dst_fmt.
pub fn exec_cvt_float(state: &mut FpState<'_>, imm: u32, _a: u64) -> u64 {
    let rd = (imm & 31) as usize;
    let rn = ((imm >> 5) & 31) as usize;
    let src_fmt = Fmt::from_type((imm >> 10) & 3);
    let dst_fmt = Fmt::from_type((imm >> 12) & 3);
    let n = state.read_d(rn);
    let res = fcvt_float(src_fmt, dst_fmt, n, None, *state.fpcr, state.fpsr);
    state.write_d(rd, res);
    0
}

/// Returns converted integer value in `rax`.
/// `imm`: bits 4:0 = rn, 6:5 = fmt, 9:7 = rmode (0=RN,1=RP,2=RM,3=RZ,4=RA), bit 10 = unsigned,
/// bit 11 = sf (64-bit), bits 18:12 = fbits.
pub fn exec_fp_to_int(state: &mut FpState<'_>, imm: u32, _a: u64) -> u64 {
    let rn = (imm & 31) as usize;
    let fmt = Fmt::from_type((imm >> 5) & 3);
    let mode = match (imm >> 7) & 7 {
        0 => RMode::Rn,
        1 => RMode::Rp,
        2 => RMode::Rm,
        3 => RMode::Rz,
        _ => RMode::Ra,
    };
    let unsigned = (imm & (1 << 10)) != 0;
    let sf = (imm & (1 << 11)) != 0;
    let fbits = (imm >> 12) & 0x7F;
    let n = state.read_d(rn);
    fp_to_int(
        fmt,
        n,
        if sf { 64 } else { 32 },
        unsigned,
        mode,
        fbits,
        *state.fpcr,
        state.fpsr,
    )
}

/// `a` = GP integer value.
/// `imm`: bits 4:0 = rd, 6:5 = fmt, bit 7 = unsigned, bit 8 = sf (64-bit), bits 15:9 = fbits.
pub fn exec_int_to_fp(state: &mut FpState<'_>, imm: u32, a: u64) -> u64 {
    let rd = (imm & 31) as usize;
    let fmt = Fmt::from_type((imm >> 5) & 3);
    let unsigned = (imm & (1 << 7)) != 0;
    let sf = (imm & (1 << 8)) != 0;
    let fbits = (imm >> 9) & 0x7F;
    let res = int_to_fp(
        fmt,
        a,
        if sf { 64 } else { 32 },
        unsigned,
        fbits,
        *state.fpcr,
        state.fpsr,
    );
    state.write_d(rd, res);
    0
}

pub fn exec_frecpe(state: &mut FpState<'_>, imm: u32, _a: u64) -> u64 {
    let rd = (imm & 31) as usize;
    let rn = ((imm >> 5) & 31) as usize;
    let fmt = Fmt::from_type((imm >> 10) & 3);
    let res = frecpe(fmt, state.read_d(rn), *state.fpcr, state.fpsr);
    state.write_d(rd, res);
    0
}

pub fn exec_frsqrte(state: &mut FpState<'_>, imm: u32, _a: u64) -> u64 {
    let rd = (imm & 31) as usize;
    let rn = ((imm >> 5) & 31) as usize;
    let fmt = Fmt::from_type((imm >> 10) & 3);
    let res = frsqrte(fmt, state.read_d(rn), *state.fpcr, state.fpsr);
    state.write_d(rd, res);
    0
}

pub fn exec_frecps(state: &mut FpState<'_>, imm: u32, _a: u64, _b: u64) -> u64 {
    let rd = (imm & 31) as usize;
    let rn = ((imm >> 5) & 31) as usize;
    let rm = ((imm >> 10) & 31) as usize;
    let fmt = Fmt::from_type((imm >> 15) & 3);
    let res = frecps(fmt, state.read_d(rn), state.read_d(rm), *state.fpcr, state.fpsr);
    state.write_d(rd, res);
    0
}

pub fn exec_frsqrts(state: &mut FpState<'_>, imm: u32, _a: u64, _b: u64) -> u64 {
    let rd = (imm & 31) as usize;
    let rn = ((imm >> 5) & 31) as usize;
    let rm = ((imm >> 10) & 31) as usize;
    let fmt = Fmt::from_type((imm >> 15) & 3);
    let res = frsqrts(fmt, state.read_d(rn), state.read_d(rm), *state.fpcr, state.fpsr);
    state.write_d(rd, res);
    0
}

pub fn exec_frecpx(state: &mut FpState<'_>, imm: u32, _a: u64) -> u64 {
    let rd = (imm & 31) as usize;
    let rn = ((imm >> 5) & 31) as usize;
    let fmt = Fmt::from_type((imm >> 10) & 3);
    let res = frecpx(fmt, state.read_d(rn), *state.fpcr, state.fpsr);
    state.write_d(rd, res);
    0
}

pub fn exec_fmulx(state: &mut FpState<'_>, imm: u32, _a: u64, _b: u64) -> u64 {
    let rd = (imm & 31) as usize;
    let rn = ((imm >> 5) & 31) as usize;
    let rm = ((imm >> 10) & 31) as usize;
    let fmt = Fmt::from_type((imm >> 15) & 3);
    let res = fmulx(fmt, state.read_d(rn), state.read_d(rm), *state.fpcr, state.fpsr);
    state.write_d(rd, res);
    0
}

pub fn exec_fabd(state: &mut FpState<'_>, imm: u32, _a: u64, _b: u64) -> u64 {
    let rd = (imm & 31) as usize;
    let rn = ((imm >> 5) & 31) as usize;
    let rm = ((imm >> 10) & 31) as usize;
    let fmt = Fmt::from_type((imm >> 15) & 3);
    let res = fabd(fmt, state.read_d(rn), state.read_d(rm), *state.fpcr, state.fpsr);
    state.write_d(rd, res);
    0
}
