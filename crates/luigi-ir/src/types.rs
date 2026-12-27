//! IR value types, guest registers and the small enums instructions carry.

use core::fmt;

/// Type of an IR value.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Type {
    I1,
    I8,
    I16,
    I32,
    I64,
    I128,
    F32,
    F64,
    V128,
    /// An arm64 NZCV flag set (4 bits: N = bit 3, Z = bit 2, C = bit 1, V = bit 0).
    Flags,
}

/// The value of an [`crate::Inst::Const`]: a `u128` kept as two halves, because one with the alignment of a `u128`
/// would pad every instruction from 24 to 32 bytes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ConstValue([u64; 2]);

impl ConstValue {
    pub const fn get(self) -> u128 {
        self.0[0] as u128 | (self.0[1] as u128) << 64
    }
}

impl From<u128> for ConstValue {
    fn from(value: u128) -> ConstValue {
        ConstValue([value as u64, (value >> 64) as u64])
    }
}

impl std::fmt::Debug for ConstValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.get(), f)
    }
}

impl Type {
    /// Width in bits. `Flags` is 4 bits wide.
    pub const fn bits(self) -> u32 {
        match self {
            Type::I1 => 1,
            Type::I8 => 8,
            Type::I16 => 16,
            Type::I32 | Type::F32 => 32,
            Type::I64 | Type::F64 => 64,
            Type::I128 | Type::V128 => 128,
            Type::Flags => 4,
        }
    }

    /// True for `i1` to `i128`.
    pub const fn is_int(self) -> bool {
        matches!(
            self,
            Type::I1 | Type::I8 | Type::I16 | Type::I32 | Type::I64 | Type::I128
        )
    }

    /// Mask with the low `bits()` bits set.
    pub const fn mask(self) -> u128 {
        mask(self.bits())
    }

    /// The integer type with `bits` bits, if there is one.
    pub const fn int(bits: u32) -> Option<Type> {
        Some(match bits {
            1 => Type::I1,
            8 => Type::I8,
            16 => Type::I16,
            32 => Type::I32,
            64 => Type::I64,
            128 => Type::I128,
            _ => return None,
        })
    }

    pub const fn name(self) -> &'static str {
        match self {
            Type::I1 => "i1",
            Type::I8 => "i8",
            Type::I16 => "i16",
            Type::I32 => "i32",
            Type::I64 => "i64",
            Type::I128 => "i128",
            Type::F32 => "f32",
            Type::F64 => "f64",
            Type::V128 => "v128",
            Type::Flags => "flags",
        }
    }

    pub fn from_name(name: &str) -> Option<Type> {
        ALL_TYPES.iter().copied().find(|t| t.name() == name)
    }
}

const ALL_TYPES: [Type; 10] = [
    Type::I1,
    Type::I8,
    Type::I16,
    Type::I32,
    Type::I64,
    Type::I128,
    Type::F32,
    Type::F64,
    Type::V128,
    Type::Flags,
];

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Mask with the low `bits` bits set (`bits` ≤ 128).
pub const fn mask(bits: u32) -> u128 {
    if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 }
}

/// Sign-extends the low `bits` bits of `v` to 128 bits.
pub const fn sign_extend(v: u128, bits: u32) -> i128 {
    if bits == 0 {
        return 0;
    }
    let shift = 128 - bits;
    ((v << shift) as i128) >> shift
}

/// An arm64 general-purpose register as guest state: `X0`–`X30` or the current `SP`.
///
/// The zero register is not guest state: the lifter turns reads of it into constants and drops writes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum GuestReg {
    X(u8),
    Sp,
    /// A system register without side effects.
    Sys(PlainSysReg),
}

impl GuestReg {
    pub fn parse(s: &str) -> Option<GuestReg> {
        if s == "sp" {
            return Some(GuestReg::Sp);
        }
        if let Some(reg) = PlainSysReg::from_name(s) {
            return Some(GuestReg::Sys(reg));
        }
        let n: u8 = s.strip_prefix('x')?.parse().ok()?;
        (n <= 30).then_some(GuestReg::X(n))
    }
}

impl fmt::Display for GuestReg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GuestReg::X(n) => write!(f, "x{n}"),
            GuestReg::Sp => f.write_str("sp"),
            GuestReg::Sys(reg) => reg.fmt(f),
        }
    }
}

macro_rules! named_enum {
    ($(#[$meta:meta])* $name:ident { $($(#[$vmeta:meta])* $variant:ident = $text:literal),* $(,)? }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
        pub enum $name { $($(#[$vmeta])* $variant),* }

        impl $name {
            pub const ALL: &'static [$name] = &[$($name::$variant),*];

            pub const fn name(self) -> &'static str {
                match self { $($name::$variant => $text),* }
            }

            pub fn from_name(s: &str) -> Option<Self> {
                Self::ALL.iter().copied().find(|v| v.name() == s)
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.name())
            }
        }
    };
}

named_enum! {
    /// System registers that only hold a value: a write has no effect other than on later reads. Translated code
    /// accesses them like general registers. The discriminant is the index in [`crate::GuestState::sys`].
    PlainSysReg {
        /// The banked `SP_EL0`. While it is the current stack pointer, its value is in [`GuestReg::Sp`] instead.
        SpEl0 = "sp_el0",
        TpidrEl0 = "tpidr_el0",
        TpidrroEl0 = "tpidrro_el0",
        TpidrEl1 = "tpidr_el1",
        ElrEl1 = "elr_el1",
        SpsrEl1 = "spsr_el1",
        EsrEl1 = "esr_el1",
        FarEl1 = "far_el1",
        /// `PSTATE.{D,A,I,F}` in bits 9:6. Clearing a bit that is set in [`PlainSysReg::Waiting`] is left to the stub.
        Daif = "daif",
        /// The bits of `DAIF` that hold something back, such as a pending interrupt. Not an arm64 register.
        Waiting = "waiting",
    }
}

named_enum! {
    /// Single-operand integer operations. The result has the operand's type.
    UnaryOp {
        Not = "not",
        Neg = "neg",
        /// Count leading zeros; the type width for zero.
        Clz = "clz",
        /// Count trailing zeros; the type width for zero.
        Ctz = "ctz",
        Popcnt = "popcnt",
        /// Byte swap (`i16`, `i32`, `i64`).
        Bswap = "bswap",
        /// Bit reversal.
        Rbit = "rbit",
    }
}

named_enum! {
    /// Two-operand integer operations. Both operands and the result share one type.
    ///
    /// Shift and rotate amounts are taken modulo the type width, as in arm64 `LSLV` & co. Division follows
    /// arm64: dividing by zero gives 0, and `MIN / -1` gives `MIN`. `umulh`/`smulh` give the high half of the
    /// double-width product.
    BinaryOp {
        Add = "add",
        Sub = "sub",
        Mul = "mul",
        Umulh = "umulh",
        Smulh = "smulh",
        Udiv = "udiv",
        Sdiv = "sdiv",
        And = "and",
        Or = "or",
        Xor = "xor",
        /// `lhs & !rhs`
        Andn = "andn",
        Shl = "shl",
        Lshr = "lshr",
        Ashr = "ashr",
        Ror = "ror",
    }
}

impl BinaryOp {
    pub const fn is_commutative(self) -> bool {
        matches!(
            self,
            BinaryOp::Add
                | BinaryOp::Mul
                | BinaryOp::Umulh
                | BinaryOp::Smulh
                | BinaryOp::And
                | BinaryOp::Or
                | BinaryOp::Xor
        )
    }
}

named_enum! {
    /// Integer comparison predicates (`icmp`).
    IntCC {
        Eq = "eq",
        Ne = "ne",
        Ult = "ult",
        Ule = "ule",
        Ugt = "ugt",
        Uge = "uge",
        Slt = "slt",
        Sle = "sle",
        Sgt = "sgt",
        Sge = "sge",
    }
}

impl IntCC {
    /// Evaluates the predicate on two values of `bits` bits.
    pub fn eval(self, a: u128, b: u128, bits: u32) -> bool {
        let (sa, sb) = (sign_extend(a, bits), sign_extend(b, bits));
        match self {
            IntCC::Eq => a == b,
            IntCC::Ne => a != b,
            IntCC::Ult => a < b,
            IntCC::Ule => a <= b,
            IntCC::Ugt => a > b,
            IntCC::Uge => a >= b,
            IntCC::Slt => sa < sb,
            IntCC::Sle => sa <= sb,
            IntCC::Sgt => sa > sb,
            IntCC::Sge => sa >= sb,
        }
    }

    /// The predicate with its operands swapped.
    pub const fn swap(self) -> IntCC {
        match self {
            IntCC::Eq => IntCC::Eq,
            IntCC::Ne => IntCC::Ne,
            IntCC::Ult => IntCC::Ugt,
            IntCC::Ule => IntCC::Uge,
            IntCC::Ugt => IntCC::Ult,
            IntCC::Uge => IntCC::Ule,
            IntCC::Slt => IntCC::Sgt,
            IntCC::Sle => IntCC::Sge,
            IntCC::Sgt => IntCC::Slt,
            IntCC::Sge => IntCC::Sle,
        }
    }
}

named_enum! {
    /// arm64 condition codes, evaluated on an NZCV value by `cond`.
    Cond {
        Eq = "eq",
        Ne = "ne",
        Cs = "cs",
        Cc = "cc",
        Mi = "mi",
        Pl = "pl",
        Vs = "vs",
        Vc = "vc",
        Hi = "hi",
        Ls = "ls",
        Ge = "ge",
        Lt = "lt",
        Gt = "gt",
        Le = "le",
        Al = "al",
        Nv = "nv",
    }
}

impl Cond {
    /// The condition with arm64 encoding `bits` (0–15).
    pub const fn from_bits(bits: u32) -> Cond {
        const TABLE: [Cond; 16] = [
            Cond::Eq,
            Cond::Ne,
            Cond::Cs,
            Cond::Cc,
            Cond::Mi,
            Cond::Pl,
            Cond::Vs,
            Cond::Vc,
            Cond::Hi,
            Cond::Ls,
            Cond::Ge,
            Cond::Lt,
            Cond::Gt,
            Cond::Le,
            Cond::Al,
            Cond::Nv,
        ];
        TABLE[(bits & 15) as usize]
    }

    /// arm64 `ConditionHolds()` on a 4-bit NZCV value.
    pub const fn holds(self, nzcv: u8) -> bool {
        let n = nzcv & 8 != 0;
        let z = nzcv & 4 != 0;
        let c = nzcv & 2 != 0;
        let v = nzcv & 1 != 0;
        match self {
            Cond::Eq => z,
            Cond::Ne => !z,
            Cond::Cs => c,
            Cond::Cc => !c,
            Cond::Mi => n,
            Cond::Pl => !n,
            Cond::Vs => v,
            Cond::Vc => !v,
            Cond::Hi => c && !z,
            Cond::Ls => !(c && !z),
            Cond::Ge => n == v,
            Cond::Lt => n != v,
            Cond::Gt => !z && n == v,
            Cond::Le => !(!z && n == v),
            Cond::Al | Cond::Nv => true,
        }
    }

    /// The opposite condition (`AL`/`NV` stay always-true, as in the architecture).
    pub const fn invert(self) -> Cond {
        match self {
            Cond::Al | Cond::Nv => self,
            _ => Cond::from_bits(self as u32 ^ 1),
        }
    }
}

named_enum! {
    /// Extension or truncation to the instruction's result type.
    ExtOp {
        Zext = "zext",
        Sext = "sext",
        Trunc = "trunc",
    }
}

named_enum! {
    /// Memory ordering of a load or store.
    Ordering {
        Plain = "plain",
        Acquire = "acquire",
        /// RCpc acquire (`LDAPR`).
        AcquirePc = "acquire_pc",
        Release = "release",
    }
}

named_enum! {
    /// Barrier kinds (`fence`).
    FenceKind {
        /// Orders loads against later loads and stores (`DMB ISHLD`).
        Load = "load",
        /// Orders stores against later stores (`DMB ISHST`).
        Store = "store",
        /// Orders everything (`DMB ISH`, and `DSB` with a single vCPU).
        Full = "full",
        /// `DSB` with several vCPUs: like `Full`, and also waits for the invalidations that this vCPU asked others for.
        /// The wait happens on entry to the next region, so the lifter ends the region after it.
        Dsb = "dsb",
        /// Context synchronization (`ISB`): ends the region in the lifter.
        Isb = "isb",
    }
}

named_enum! {
    /// Atomic read-modify-write operations (ARMv8.1-A LSE).
    AtomicOp {
        Add = "add",
        Clr = "clr",
        Eor = "eor",
        Set = "set",
        Smax = "smax",
        Smin = "smin",
        Umax = "umax",
        Umin = "umin",
        Swp = "swp",
    }
}

named_enum! {
    /// Why a region left through `exit_exception`.
    ExceptionKind {
        Svc = "svc",
        Hvc = "hvc",
        Smc = "smc",
        Brk = "brk",
        /// Not produced by the A64 lifter (`HLT` is UNDEFINED); kept so that the indices stay the same.
        Hlt = "hlt",
        /// Undefined or unimplemented instruction.
        Undef = "undef",
        /// `WFI`/`WFE`: not an exception, but leaves translated code the same way.
        Wfi = "wfi",
        /// The instruction at `pc` could not be fetched.
        InsnAbort = "insn_abort",
        /// `ERET` exception return.
        Eret = "eret",
        /// `MRS Xt, sysreg` (non-NZCV). `imm = (sysreg << 5) | rt`.
        Mrs = "mrs",
        /// `MSR sysreg, Xt` (non-NZCV). `imm = (sysreg << 5) | rt`.
        Msr = "msr",
        /// `MSR PSTATEfield, #imm` (`SPSel`, `DAIFSet`, `DAIFClr`, `PAN`).
        /// `imm = (op1 << 7) | (crm << 3) | op2`.
        MsrImm = "msr_imm",
        /// `SYS` / `SYSL` (`TLBI`, `AT`, `DC`, `IC`).
        /// `imm = (l << 19) | (op1 << 16) | (crn << 12) | (crm << 8) | (op2 << 5) | rt`.
        Sys = "sys",
        /// Trapped access to FP/AdvSIMD (`CPACR_EL1.FPEN`).
        FpTrap = "fp_trap",
    }
}

/// What [`crate::Inst::CheckAlign`] requires, and which exception it raises otherwise.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AlignCheck {
    /// The address of a `size`-byte (2, 4, 8, 16) load or store is a multiple of `size`, or Data Abort.
    Data { size: u8, write: bool },
    /// `DC ZVA` to Device memory: always a Data Abort.
    Zva,
    /// The stack pointer is a multiple of 16, or SP alignment fault.
    Sp,
}

impl AlignCheck {
    /// Parses the name that [`fmt::Display`] writes: `r8` (read), `w16` (write), `zva` or `sp`.
    pub fn from_name(name: &str) -> Option<AlignCheck> {
        match name {
            "zva" => Some(AlignCheck::Zva),
            "sp" => Some(AlignCheck::Sp),
            _ => {
                let write = match name.get(..1)? {
                    "r" => false,
                    "w" => true,
                    _ => return None,
                };
                let size = name.get(1..)?.parse().ok()?;
                Some(AlignCheck::Data { size, write })
            }
        }
    }
}

impl fmt::Display for AlignCheck {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            AlignCheck::Data { size, write } => write!(f, "{}{size}", if write { 'w' } else { 'r' }),
            AlignCheck::Zva => f.write_str("zva"),
            AlignCheck::Sp => f.write_str("sp"),
        }
    }
}
