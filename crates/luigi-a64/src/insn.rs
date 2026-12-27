//! Decoded A64 instructions.
//!
//! Register fields are raw 5-bit numbers. Whether 31 means the zero register or `SP` depends on the operand;
//! each field documents it, and the lifter applies it.

/// Shift applied to a register operand.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Shift {
    Lsl,
    Lsr,
    Asr,
    Ror,
}

impl Shift {
    pub const fn from_bits(bits: u32) -> Shift {
        match bits & 3 {
            0 => Shift::Lsl,
            1 => Shift::Lsr,
            2 => Shift::Asr,
            _ => Shift::Ror,
        }
    }
}

/// Register extension (`UXTB` … `SXTX`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Extend {
    Uxtb,
    Uxth,
    Uxtw,
    Uxtx,
    Sxtb,
    Sxth,
    Sxtw,
    Sxtx,
}

impl Extend {
    pub const fn from_bits(bits: u32) -> Extend {
        match bits & 7 {
            0 => Extend::Uxtb,
            1 => Extend::Uxth,
            2 => Extend::Uxtw,
            3 => Extend::Uxtx,
            4 => Extend::Sxtb,
            5 => Extend::Sxth,
            6 => Extend::Sxtw,
            _ => Extend::Sxtx,
        }
    }

    /// Width of the source field in bits and whether it is sign-extended.
    pub const fn field(self) -> (u32, bool) {
        match self {
            Extend::Uxtb => (8, false),
            Extend::Uxth => (16, false),
            Extend::Uxtw => (32, false),
            Extend::Uxtx => (64, false),
            Extend::Sxtb => (8, true),
            Extend::Sxth => (16, true),
            Extend::Sxtw => (32, true),
            Extend::Sxtx => (64, true),
        }
    }
}

/// `AND`/`ORR`/`EOR`/`ANDS` (with `invert`: `BIC`/`ORN`/`EON`/`BICS`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LogicOp {
    And,
    Orr,
    Eor,
    Ands,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MoveWideOp {
    Movn,
    Movz,
    Movk,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BitfieldOp {
    Sbfm,
    Bfm,
    Ubfm,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BranchRegOp {
    Br,
    Blr,
    Ret,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ExceptionOp {
    Svc,
    Hvc,
    Smc,
    Brk,
    Hlt,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BarrierOp {
    Clrex,
    Dsb,
    Dmb,
    Isb,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CondSelectOp {
    Csel,
    Csinc,
    Csinv,
    Csneg,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DataProc1Op {
    Rbit,
    Rev16,
    /// 64-bit only.
    Rev32,
    Rev,
    Clz,
    Cls,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DataProc2Op {
    Udiv,
    Sdiv,
    Lslv,
    Lsrv,
    Asrv,
    Rorv,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DataProc3Op {
    Madd,
    Msub,
    Smaddl,
    Smsubl,
    Umaddl,
    Umsubl,
    Smulh,
    Umulh,
}

/// What a single-register load or store does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MemOp {
    Store,
    /// Load, zero-extended to 64 bits.
    Load,
    /// Load, sign-extended to 64 bits (`LDRSB/LDRSH/LDRSW Xt`).
    LoadSigned64,
    /// Load, sign-extended to 32 bits and zero-extended above (`LDRSB/LDRSH Wt`).
    LoadSigned32,
    /// Prefetch: no architectural effect.
    Prefetch,
}

/// Addressing of a single-register load or store.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AddrMode {
    /// `[Xn|SP, #offset]`
    Offset(i64),
    /// `[Xn|SP, #offset]!`
    PreIndex(i64),
    /// `[Xn|SP], #offset`
    PostIndex(i64),
    /// `[Xn|SP, Rm, extend #amount]`: `Rm` (31 = zero register) extended, then shifted left by `shift`.
    Register { rm: u8, extend: Extend, shift: u8 },
}

/// Addressing of a load/store pair.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PairMode {
    Offset,
    PreIndex,
    PostIndex,
}

/// Element of a load/store pair.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PairKind {
    W,
    X,
    /// `LDPSW`: 32-bit loads sign-extended to 64 bits.
    Sw,
}

impl PairKind {
    pub const fn bytes(self) -> u32 {
        match self {
            PairKind::W | PairKind::Sw => 4,
            PairKind::X => 8,
        }
    }
}

/// `LDR (literal)` variants.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LiteralKind {
    W,
    X,
    Sw,
    Prefetch,
}

/// A system register as its `op0:op1:CRn:CRm:op2` encoding (16 bits, `op0` in bits 15:14).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SysReg(pub u16);

impl SysReg {
    pub const NZCV: SysReg = SysReg::new(3, 3, 4, 2, 0);
    pub const DAIF: SysReg = SysReg::new(3, 3, 4, 2, 1);
    pub const DCZID_EL0: SysReg = SysReg::new(3, 3, 0, 0, 7);
    pub const FPCR: SysReg = SysReg::new(3, 3, 4, 4, 0);
    pub const FPSR: SysReg = SysReg::new(3, 3, 4, 4, 1);
    pub const SPSR_EL1: SysReg = SysReg::new(3, 0, 4, 0, 0);
    pub const ELR_EL1: SysReg = SysReg::new(3, 0, 4, 0, 1);
    pub const SP_EL0: SysReg = SysReg::new(3, 0, 4, 1, 0);
    pub const ESR_EL1: SysReg = SysReg::new(3, 0, 5, 2, 0);
    pub const FAR_EL1: SysReg = SysReg::new(3, 0, 6, 0, 0);
    pub const TPIDR_EL1: SysReg = SysReg::new(3, 0, 13, 0, 4);
    pub const TPIDR_EL0: SysReg = SysReg::new(3, 3, 13, 0, 2);
    pub const TPIDRRO_EL0: SysReg = SysReg::new(3, 3, 13, 0, 3);

    pub const fn new(op0: u16, op1: u16, crn: u16, crm: u16, op2: u16) -> SysReg {
        SysReg(op0 << 14 | op1 << 11 | crn << 7 | crm << 3 | op2)
    }
}

/// Classification of decoded FP, AdvSIMD, and Crypto instructions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FpSimdKind {
    // Scalar FP
    Fp1Src,
    Fp2Src,
    Fp3Src,
    FpCmp,
    FpCcmp,
    FpCsel,
    FpImm,
    FpCvtInt,
    FpCvtFixed,
    // AdvSIMD
    SimdCopy,
    SimdModImm,
    SimdShiftImm,
    SimdThreeSame,
    SimdThreeDiff,
    SimdTwoRegMisc,
    SimdIndexed,
    SimdAcrossLanes,
    SimdPermute,
    SimdExt,
    SimdTbl,
    SimdScalarPairwise,
    SimdScalarThreeSame,
    SimdScalarTwoRegMisc,
    SimdScalarShiftImm,
    SimdScalarIndexed,
    // Crypto
    Aes,
    Sha1,
    Sha256,
}

/// LSE atomic memory operation (`LDADD`/`LDCLR`/`LDEOR`/`LDSET`/`LDSMAX`/`LDSMIN`/`LDUMAX`/`LDUMIN`/`SWP`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AtomicMemOp {
    Add,
    Clr,
    Eor,
    Set,
    Smax,
    Smin,
    Umax,
    Umin,
    Swp,
}

/// A decoded A64 instruction.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Insn {
    /// `ADR Xd, pc + offset`. `rd`: 31 = zero register.
    Adr { rd: u8, offset: i64 },
    /// `ADRP Xd, (pc & !0xfff) + offset`. `rd`: 31 = zero register.
    Adrp { rd: u8, offset: i64 },
    /// `ADD/SUB(S) Rd, Rn, #imm` (`imm` already shifted). `rn`: 31 = SP; `rd`: 31 = SP unless `set_flags`.
    AddSubImm {
        sf: bool,
        sub: bool,
        set_flags: bool,
        rd: u8,
        rn: u8,
        imm: u64,
    },
    /// `AND/ORR/EOR/ANDS Rd, Rn, #imm`. `rn`: 31 = zero; `rd`: 31 = SP except for `ANDS`.
    LogicalImm {
        sf: bool,
        op: LogicOp,
        rd: u8,
        rn: u8,
        imm: u64,
    },
    /// `MOVN/MOVZ/MOVK Rd, #imm16, LSL #shift`. `rd`: 31 = zero.
    MoveWide {
        sf: bool,
        op: MoveWideOp,
        rd: u8,
        imm16: u16,
        shift: u8,
    },
    /// `SBFM/BFM/UBFM Rd, Rn, #immr, #imms`. Registers: 31 = zero.
    Bitfield {
        sf: bool,
        op: BitfieldOp,
        rd: u8,
        rn: u8,
        immr: u8,
        imms: u8,
    },
    /// `EXTR Rd, Rn, Rm, #lsb`. Registers: 31 = zero.
    Extr { sf: bool, rd: u8, rn: u8, rm: u8, lsb: u8 },
    /// `B pc + offset`.
    B { offset: i64 },
    /// `BL pc + offset`.
    Bl { offset: i64 },
    /// `B.cond pc + offset`; `cond` is the 4-bit encoding.
    BCond { cond: u8, offset: i64 },
    /// `CBZ/CBNZ Rt, pc + offset`. `rt`: 31 = zero.
    CompareBranch {
        sf: bool,
        nonzero: bool,
        rt: u8,
        offset: i64,
    },
    /// `TBZ/TBNZ Rt, #bit, pc + offset`. `rt`: 31 = zero.
    TestBranch {
        nonzero: bool,
        rt: u8,
        bit: u8,
        offset: i64,
    },
    /// `BR/BLR/RET Xn`. `rn`: 31 = zero.
    BranchReg { op: BranchRegOp, rn: u8 },
    /// `SVC/HVC/SMC/BRK/HLT #imm`.
    Exception { op: ExceptionOp, imm: u16 },
    /// `HINT #op` (`CRm:op2`): `NOP` = 0, `YIELD` = 1, `WFE` = 2, `WFI` = 3, `SEV` = 4, `SEVL` = 5, others are NOPs.
    Hint { op: u8 },
    /// `CLREX/DSB/DMB/ISB` with the `CRm` option.
    Barrier { op: BarrierOp, crm: u8 },
    /// `MRS Xt, sysreg`. `rt`: 31 = zero.
    Mrs { rt: u8, reg: SysReg },
    /// `MSR sysreg, Xt`. `rt`: 31 = zero.
    Msr { reg: SysReg, rt: u8 },
    /// `MSR (immediate)`: `SPSel`, `DAIFSet`, `DAIFClr`, `PAN`.
    MsrImm { op1: u8, crm: u8, op2: u8 },
    /// `SYS` / `SYSL`: `TLBI`, `AT`, `DC`, `IC`.
    Sys {
        l: bool,
        op1: u8,
        crn: u8,
        crm: u8,
        op2: u8,
        rt: u8,
    },
    /// `ERET`: exception return.
    Eret,
    /// `ADD/SUB(S) Rd, Rn, Rm, shift #amount`. Registers: 31 = zero.
    AddSubShifted {
        sf: bool,
        sub: bool,
        set_flags: bool,
        rd: u8,
        rn: u8,
        rm: u8,
        shift: Shift,
        amount: u8,
    },
    /// `ADD/SUB(S) Rd, Rn, Rm, extend #amount`. `rn`: 31 = SP; `rd`: 31 = SP unless `set_flags`; `rm`: 31 = zero.
    AddSubExtended {
        sf: bool,
        sub: bool,
        set_flags: bool,
        rd: u8,
        rn: u8,
        rm: u8,
        extend: Extend,
        amount: u8,
    },
    /// `ADC/SBC(S) Rd, Rn, Rm`. Registers: 31 = zero.
    AddSubCarry {
        sf: bool,
        sub: bool,
        set_flags: bool,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// `AND/ORR/EOR/ANDS` (or `BIC/ORN/EON/BICS` with `invert`) `Rd, Rn, Rm, shift #amount`. Registers: 31 = zero.
    LogicalShifted {
        sf: bool,
        op: LogicOp,
        invert: bool,
        rd: u8,
        rn: u8,
        rm: u8,
        shift: Shift,
        amount: u8,
    },
    /// `CCMN/CCMP Rn, Rm|#imm, #nzcv, cond`. `rm_or_imm` is a register (31 = zero) unless `imm`.
    CondCompare {
        sf: bool,
        sub: bool,
        rn: u8,
        rm_or_imm: u8,
        imm: bool,
        nzcv: u8,
        cond: u8,
    },
    /// `CSEL/CSINC/CSINV/CSNEG Rd, Rn, Rm, cond`. Registers: 31 = zero.
    CondSelect {
        sf: bool,
        op: CondSelectOp,
        rd: u8,
        rn: u8,
        rm: u8,
        cond: u8,
    },
    /// One-source data processing. Registers: 31 = zero.
    DataProc1 { sf: bool, op: DataProc1Op, rd: u8, rn: u8 },
    /// Two-source data processing. Registers: 31 = zero.
    DataProc2 {
        sf: bool,
        op: DataProc2Op,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// Three-source data processing (`MADD` … `UMULH`). Registers: 31 = zero.
    DataProc3 {
        sf: bool,
        op: DataProc3Op,
        rd: u8,
        rn: u8,
        rm: u8,
        ra: u8,
    },
    /// Single-register load/store of `1 << size` bytes. `rn`: 31 = SP; `rt`: 31 = zero.
    LoadStore {
        size: u8,
        op: MemOp,
        rt: u8,
        rn: u8,
        addr: AddrMode,
    },
    /// Unprivileged single-register load/store (`LDTR*`/`STTR*`) of `1 << size` bytes.
    LoadStoreUnpriv {
        size: u8,
        op: MemOp,
        rt: u8,
        rn: u8,
        offset: i64,
    },
    /// `LDP/STP/LDPSW` (and `LDNP/STNP` as `Offset`). `offset` is in bytes. `rn`: 31 = SP; `rt`/`rt2`: 31 = zero.
    LoadStorePair {
        kind: PairKind,
        load: bool,
        rt: u8,
        rt2: u8,
        rn: u8,
        mode: PairMode,
        offset: i64,
    },
    /// `LDR (literal)` from `pc + offset`. `rt`: 31 = zero.
    LoadLiteral { kind: LiteralKind, rt: u8, offset: i64 },
    /// `LDAR`/`STLR` of `1 << size` bytes. `rn`: 31 = SP; `rt`: 31 = zero.
    LoadStoreOrdered { size: u8, load: bool, rt: u8, rn: u8 },
    /// `LDAPR` of `1 << size` bytes (FEAT_LRCPC, RCpc acquire). `rn`: 31 = SP; `rt`: 31 = zero.
    LoadAcquirePc { size: u8, rt: u8, rn: u8 },
    /// Load/store exclusive (`LDXR*`/`LDAXR*`/`STXR*`/`STLXR*`/`LDXP`/`LDAXP`/`STXP`/`STLXP`).
    LoadStoreExclusive {
        size: u8,
        load: bool,
        acquire: bool,
        release: bool,
        pair: bool,
        rs: u8,
        rt: u8,
        rt2: u8,
        rn: u8,
    },
    /// LSE `CAS*` (`1 << size` bytes).
    Cas {
        size: u8,
        acquire: bool,
        release: bool,
        rs: u8,
        rt: u8,
        rn: u8,
    },
    /// LSE `CASP*` (pair of `W` if `!sf`, pair of `X` if `sf`).
    CasPair {
        sf: bool,
        acquire: bool,
        release: bool,
        rs: u8,
        rt: u8,
        rn: u8,
    },
    /// LSE `LDADD*`/`LDCLR*`/`LDEOR*`/`LDSET*`/`LDSMAX*`/`LDSMIN*`/`LDUMAX*`/`LDUMIN*`/`SWP*`.
    AtomicMem {
        size: u8,
        op: AtomicMemOp,
        acquire: bool,
        release: bool,
        rs: u8,
        rt: u8,
        rn: u8,
    },
    /// `CRC32B/H/W/X` and `CRC32CB/CH/CW/CX`.
    Crc32 {
        size: u8,
        castagnoli: bool,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// FP/SIMD single-register load/store (`size`: 0=B, 1=H, 2=S, 3=D, 4=Q).
    LoadStoreFp {
        size: u8,
        load: bool,
        rt: u8,
        rn: u8,
        addr: AddrMode,
    },
    /// FP/SIMD pair load/store (`size`: 0=S, 1=D, 2=Q).
    LoadStorePairFp {
        size: u8,
        load: bool,
        rt: u8,
        rt2: u8,
        rn: u8,
        mode: PairMode,
        offset: i64,
    },
    /// FP/SIMD literal load (`size`: 0=S, 1=D, 2=Q).
    LoadLiteralFp { size: u8, rt: u8, offset: i64 },
    /// AdvSIMD structure load/store (`LD1..4`, `ST1..4`, `LD1R..4R`).
    SimdLoadStoreStruct { word: u32 },
    /// Decoded FP, AdvSIMD, or Crypto instruction.
    FpSimd { kind: FpSimdKind, word: u32 },
    /// `UDF #imm`: permanently undefined.
    Udf { imm: u16 },
    /// An unallocated encoding, or one for a feature Luigi does not advertise: UNDEFINED.
    Undefined,
    /// An allocated encoding of an advertised feature that Luigi does not implement yet.
    Unsupported,
}

impl Insn {
    /// True if the instruction always ends a block: branches, exception generation, `ISB`, `WFI`/`WFE`,
    /// and anything that raises UNDEF.
    pub fn ends_block(&self) -> bool {
        match self {
            Insn::B { .. }
            | Insn::Bl { .. }
            | Insn::BCond { .. }
            | Insn::CompareBranch { .. }
            | Insn::TestBranch { .. }
            | Insn::BranchReg { .. }
            | Insn::Eret
            | Insn::MsrImm { .. }
            | Insn::Sys { .. }
            | Insn::Exception { .. }
            | Insn::Udf { .. }
            | Insn::Undefined
            | Insn::Unsupported => true,
            Insn::Mrs { reg, .. } | Insn::Msr { reg, .. } => {
                !matches!(*reg, SysReg::NZCV | SysReg::FPCR | SysReg::FPSR)
            }
            Insn::Hint { op } => matches!(op, 2 | 3),
            Insn::Barrier { op, .. } => *op == BarrierOp::Isb,
            _ => false,
        }
    }

    /// True if executing this instruction is governed by `CPACR_EL1.FPEN`.
    pub fn is_fp_simd(&self) -> bool {
        match self {
            Insn::LoadStoreFp { .. }
            | Insn::LoadStorePairFp { .. }
            | Insn::LoadLiteralFp { .. }
            | Insn::SimdLoadStoreStruct { .. }
            | Insn::FpSimd { .. } => true,
            Insn::Mrs { reg, .. } | Insn::Msr { reg, .. } => matches!(*reg, SysReg::FPCR | SysReg::FPSR),
            _ => false,
        }
    }
}
