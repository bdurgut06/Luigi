//! Helper routines called from translated code (FP, AdvSIMD, crypto, CRC32).
//!
//! `no_std`, pure integer, `#![forbid(unsafe_code)]`: shared verbatim by `luigi-ir::interp`,
//! `luigi-jit` (hosted), and `luigi-stub` (`x86_64-unknown-none`).

#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

pub mod crypto;
pub mod flags;
pub mod fp;
pub mod recovery;
pub mod simd;

/// Guest FP/SIMD state passed to every helper call.
pub struct FpState<'a> {
    /// Vector registers `V0`–`V31` in little-endian `[lo, hi]` 64-bit halves.
    pub vregs: &'a mut [[u64; 2]; 32],
    /// 4-bit NZCV nibble (`N = bit 3, Z = bit 2, C = bit 1, V = bit 0`).
    pub flags: &'a mut u8,
    /// Floating-point control register (`FPCR`).
    pub fpcr: &'a mut u32,
    /// Floating-point status register (`FPSR`).
    pub fpsr: &'a mut u32,
}

impl FpState<'_> {
    #[inline]
    pub fn read_v(&self, r: usize) -> u128 {
        let [lo, hi] = self.vregs[r & 31];
        (lo as u128) | ((hi as u128) << 64)
    }

    #[inline]
    pub fn write_v(&mut self, r: usize, val: u128) {
        self.vregs[r & 31] = [val as u64, (val >> 64) as u64];
    }

    #[inline]
    pub fn read_d(&self, r: usize) -> u64 {
        self.vregs[r & 31][0]
    }

    #[inline]
    pub fn write_d(&mut self, r: usize, val: u64) {
        self.vregs[r & 31] = [val, 0];
    }

    #[inline]
    pub fn read_s(&self, r: usize) -> u32 {
        self.vregs[r & 31][0] as u32
    }

    #[inline]
    pub fn write_s(&mut self, r: usize, val: u32) {
        self.vregs[r & 31] = [val as u64, 0];
    }

    #[inline]
    pub fn read_h(&self, r: usize) -> u16 {
        self.vregs[r & 31][0] as u16
    }

    #[inline]
    pub fn write_h(&mut self, r: usize, val: u16) {
        self.vregs[r & 31] = [val as u64, 0];
    }
}

/// FPCR bit masks (ARMv8.0-A).
pub const FPCR_AHP: u32 = 1 << 26;
pub const FPCR_DN: u32 = 1 << 25;
pub const FPCR_FZ: u32 = 1 << 24;
pub const FPCR_FZ16: u32 = 1 << 19;
pub const FPCR_RMODE_SHIFT: u32 = 22;
pub const FPCR_RMODE_MASK: u32 = 3 << 22;
pub const FPCR_WRITABLE_MASK: u32 = FPCR_AHP | FPCR_DN | FPCR_FZ | FPCR_FZ16 | FPCR_RMODE_MASK;

/// FPSR cumulative exception bit masks.
pub const FPSR_IOC: u32 = 1 << 0;
pub const FPSR_DZC: u32 = 1 << 1;
pub const FPSR_OFC: u32 = 1 << 2;
pub const FPSR_UFC: u32 = 1 << 3;
pub const FPSR_IXC: u32 = 1 << 4;
pub const FPSR_IDC: u32 = 1 << 7;
pub const FPSR_QC: u32 = 1 << 27;
pub const FPSR_WRITABLE_MASK: u32 = FPSR_QC | FPSR_IDC | FPSR_IXC | FPSR_UFC | FPSR_OFC | FPSR_DZC | FPSR_IOC;

/// Identifier of a helper routine called via IR `CallHelper`.
#[repr(u16)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HelperId {
    // Scalar FP
    FpUnop = 1,
    FpBinop = 2,
    FpFma = 3,
    FpCmp = 4,
    FpCcmp = 5,
    FpCvtFloat = 6,
    FpToInt = 7,
    IntToFp = 8,
    FpFrecpe = 9,
    FpFrsqrte = 10,
    FpFrecps = 11,
    FpFrsqrts = 12,
    FpFrecpx = 13,
    FpFmulx = 14,
    FpFabd = 15,

    // AdvSIMD
    SimdShiftImm = 20,
    SimdThreeSame = 21,
    SimdThreeDiff = 22,
    SimdTwoRegMisc = 23,
    SimdIndexed = 24,
    SimdAcrossLanes = 25,
    SimdPermute = 26,
    SimdExt = 27,
    SimdTbl = 28,
    SimdScalarPairwise = 29,
    SimdScalarThreeSame = 30,
    SimdScalarTwoRegMisc = 31,
    SimdScalarShiftImm = 32,
    SimdScalarIndexed = 33,

    // Crypto & CRC32
    Crc32 = 40,
    Aes = 41,
    Sha1 = 42,
    Sha256 = 43,
}

impl HelperId {
    pub const fn from_u16(v: u16) -> Option<Self> {
        Some(match v {
            1 => Self::FpUnop,
            2 => Self::FpBinop,
            3 => Self::FpFma,
            4 => Self::FpCmp,
            5 => Self::FpCcmp,
            6 => Self::FpCvtFloat,
            7 => Self::FpToInt,
            8 => Self::IntToFp,
            9 => Self::FpFrecpe,
            10 => Self::FpFrsqrte,
            11 => Self::FpFrecps,
            12 => Self::FpFrsqrts,
            13 => Self::FpFrecpx,
            14 => Self::FpFmulx,
            15 => Self::FpFabd,
            20 => Self::SimdShiftImm,
            21 => Self::SimdThreeSame,
            22 => Self::SimdThreeDiff,
            23 => Self::SimdTwoRegMisc,
            24 => Self::SimdIndexed,
            25 => Self::SimdAcrossLanes,
            26 => Self::SimdPermute,
            27 => Self::SimdExt,
            28 => Self::SimdTbl,
            29 => Self::SimdScalarPairwise,
            30 => Self::SimdScalarThreeSame,
            31 => Self::SimdScalarTwoRegMisc,
            32 => Self::SimdScalarShiftImm,
            33 => Self::SimdScalarIndexed,
            40 => Self::Crc32,
            41 => Self::Aes,
            42 => Self::Sha1,
            43 => Self::Sha256,
            _ => return None,
        })
    }
}

/// Dispatches a helper call by numeric ID (matches IR `Inst::CallHelper`).
pub fn exec_helper_raw(state: &mut FpState<'_>, id: u16, imm: u32, a: u64, b: u64) -> u64 {
    let Some(id) = HelperId::from_u16(id) else {
        return 0;
    };
    exec_helper(state, id, imm, a, b)
}

/// Dispatches a helper call on the guest FP/SIMD state.
pub fn exec_helper(state: &mut FpState<'_>, id: HelperId, imm: u32, a: u64, b: u64) -> u64 {
    match id {
        HelperId::FpUnop => fp::exec_unop(state, imm, a),
        HelperId::FpBinop => fp::exec_binop(state, imm, a, b),
        HelperId::FpFma => fp::exec_fma(state, imm, a, b),
        HelperId::FpCmp => fp::exec_cmp(state, imm, a, b),
        HelperId::FpCcmp => fp::exec_ccmp(state, imm, a, b),
        HelperId::FpCvtFloat => fp::exec_cvt_float(state, imm, a),
        HelperId::FpToInt => fp::exec_fp_to_int(state, imm, a),
        HelperId::IntToFp => fp::exec_int_to_fp(state, imm, a),
        HelperId::FpFrecpe => fp::exec_frecpe(state, imm, a),
        HelperId::FpFrsqrte => fp::exec_frsqrte(state, imm, a),
        HelperId::FpFrecps => fp::exec_frecps(state, imm, a, b),
        HelperId::FpFrsqrts => fp::exec_frsqrts(state, imm, a, b),
        HelperId::FpFrecpx => fp::exec_frecpx(state, imm, a),
        HelperId::FpFmulx => fp::exec_fmulx(state, imm, a, b),
        HelperId::FpFabd => fp::exec_fabd(state, imm, a, b),

        HelperId::SimdShiftImm => simd::exec_shift_imm(state, imm),
        HelperId::SimdThreeSame => simd::exec_three_same(state, imm),
        HelperId::SimdThreeDiff => simd::exec_three_diff(state, imm),
        HelperId::SimdTwoRegMisc => simd::exec_two_reg_misc(state, imm),
        HelperId::SimdIndexed => simd::exec_indexed(state, imm),
        HelperId::SimdAcrossLanes => simd::exec_across_lanes(state, imm),
        HelperId::SimdPermute => simd::exec_permute(state, imm),
        HelperId::SimdExt => simd::exec_ext(state, imm),
        HelperId::SimdTbl => simd::exec_tbl(state, imm),
        HelperId::SimdScalarPairwise => simd::exec_scalar_pairwise(state, imm),
        HelperId::SimdScalarThreeSame => simd::exec_scalar_three_same(state, imm),
        HelperId::SimdScalarTwoRegMisc => simd::exec_scalar_two_reg_misc(state, imm),
        HelperId::SimdScalarShiftImm => simd::exec_scalar_shift_imm(state, imm),
        HelperId::SimdScalarIndexed => simd::exec_scalar_indexed(state, imm),

        HelperId::Crc32 => crypto::exec_crc32(imm, a, b),
        HelperId::Aes => crypto::exec_aes(state, imm),
        HelperId::Sha1 => crypto::exec_sha1(state, imm),
        HelperId::Sha256 => crypto::exec_sha256(state, imm),
    }
}
