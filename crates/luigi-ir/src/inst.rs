//! IR instructions.

use crate::types::{
    AlignCheck, AtomicOp, BinaryOp, Cond, ConstValue, ExceptionKind, ExtOp, FenceKind, GuestReg, IntCC, Ordering, Type,
    UnaryOp,
};

/// Expands to a match over every instruction that calls `$f` on each value operand, in order.
macro_rules! visit_args {
    ($inst:expr, $f:expr) => {{
        let mut f = $f;
        match $inst {
            Inst::Const { .. }
            | Inst::GetReg { .. }
            | Inst::GetFlags
            | Inst::GetVregHalf { .. }
            | Inst::GetPcPage
            | Inst::GetFpcr
            | Inst::GetFpsr
            | Inst::GetCasOld { .. }
            | Inst::Clrex
            | Inst::Sev
            | Inst::Fence { .. }
            | Inst::Br { .. }
            | Inst::ExitDirect { .. }
            | Inst::ExitException { .. } => {}
            Inst::SetReg { value: a, .. }
            | Inst::SetFlags { flags: a }
            | Inst::SetVregHalf { value: a, .. }
            | Inst::SetFpcr { value: a }
            | Inst::SetFpsr { value: a }
            | Inst::Unary { arg: a, .. }
            | Inst::Ext { arg: a, .. }
            | Inst::Extract { arg: a, .. }
            | Inst::LogicFlags { arg: a }
            | Inst::FlagsUnpack { arg: a }
            | Inst::Cond { flags: a, .. }
            | Inst::FlagsPack { flags: a }
            | Inst::Load { addr: a, .. }
            | Inst::CheckAlign { addr: a, .. }
            | Inst::CondBr { cond: a, .. }
            | Inst::ExitIndirect { target: a } => f(a),
            Inst::Binary { lhs: a, rhs: b, .. }
            | Inst::Icmp { lhs: a, rhs: b, .. }
            | Inst::AddFlags { lhs: a, rhs: b }
            | Inst::SubFlags { lhs: a, rhs: b }
            | Inst::Deposit { dst: a, src: b, .. }
            | Inst::Store { addr: a, value: b, .. }
            | Inst::CallHelper { arg0: a, arg1: b, .. }
            | Inst::AtomicRmw { addr: a, value: b, .. } => {
                f(a);
                f(b)
            }
            Inst::Select {
                cond: a,
                then: b,
                els: c,
            }
            | Inst::Adc {
                lhs: a,
                rhs: b,
                carry: c,
            }
            | Inst::Sbc {
                lhs: a,
                rhs: b,
                carry: c,
            }
            | Inst::AdcFlags {
                lhs: a,
                rhs: b,
                carry: c,
            }
            | Inst::SbcFlags {
                lhs: a,
                rhs: b,
                carry: c,
            }
            | Inst::SetExcl {
                addr: a,
                val_lo: b,
                val_hi: c,
                ..
            }
            | Inst::StoreExcl {
                addr: a,
                val_lo: b,
                val_hi: c,
                ..
            }
            | Inst::CmpXchg {
                addr: a,
                expected: b,
                desired: c,
                ..
            } => {
                f(a);
                f(b);
                f(c)
            }
            Inst::CasPair {
                addr: a,
                exp_lo: b,
                exp_hi: c,
                des_lo: d,
                des_hi: e,
                ..
            } => {
                f(a);
                f(b);
                f(c);
                f(d);
                f(e)
            }
        }
    }};
}

/// An SSA value: the result of the instruction with the same index in its [`crate::Region`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct Value(pub u32);

impl Value {
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// A basic block of a [`crate::Region`]. Block 0 is the entry.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct Block(pub u32);

impl Block {
    pub const ENTRY: Block = Block(0);

    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// One IR instruction. Its result type, if it has one, is stored next to it in the region.
///
/// Semantics are given on the variants; [`crate::interp`] is the executable reference.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Inst {
    /// An integer or flags constant (masked to the result type).
    Const {
        value: ConstValue,
    },
    /// Reads a guest register (`i64`).
    GetReg {
        reg: GuestReg,
    },
    /// Writes a guest register (`i64`).
    SetReg {
        reg: GuestReg,
        value: Value,
    },
    /// Reads the guest NZCV flags (`flags`).
    GetFlags,
    /// Writes the guest NZCV flags.
    SetFlags {
        flags: Value,
    },
    /// Reads the low (`hi == false`) or high (`hi == true`) 64-bit half of vector register `reg` (`0..32`).
    GetVregHalf {
        reg: u8,
        hi: bool,
    },
    /// Writes the low or high 64-bit half of vector register `reg` (`0..32`).
    SetVregHalf {
        reg: u8,
        hi: bool,
        value: Value,
    },
    /// The guest address of the page that the region is running from (`i64`). Only in relocatable regions; see
    /// [`crate::Region::relocatable`].
    GetPcPage,
    /// Reads `FPCR` zero-extended to `i64`.
    GetFpcr,
    /// Writes `FPCR` (low 32 bits).
    SetFpcr {
        value: Value,
    },
    /// Reads `FPSR` zero-extended to `i64`.
    GetFpsr,
    /// Writes `FPSR` (low 32 bits).
    SetFpsr {
        value: Value,
    },
    /// Calls a pure-integer `luigi-helpers` routine (`id: HelperId as u16`, `imm: u32`, two `i64` args).
    CallHelper {
        id: u16,
        imm: u32,
        arg0: Value,
        arg1: Value,
    },
    /// Records the exclusive monitor `(addr, val_lo, val_hi, size)` (1, 2, 4, 8, or 16 bytes).
    SetExcl {
        addr: Value,
        val_lo: Value,
        val_hi: Value,
        size: u8,
    },
    /// Clears the exclusive monitor (`excl_addr = u64::MAX`).
    Clrex,
    /// `SEV`/`SEVL`: sets the vCPU's event register, which `WFE` consumes.
    Sev,
    /// Store-exclusive (`STXR*`/`STLXR*`/`STXP`/`STLXP`): returns `i32` (0 = success, 1 = fail).
    StoreExcl {
        addr: Value,
        val_lo: Value,
        val_hi: Value,
        size: u8,
        ord: Ordering,
    },
    /// Atomic read-modify-write (`LDADD*`/`LDCLR*`/`LDEOR*`/`LDSET*`/`LDSMAX*`/`LDSMIN*`/`LDUMAX*`/`LDUMIN*`/`SWP*`).
    AtomicRmw {
        op: AtomicOp,
        addr: Value,
        value: Value,
        ord: Ordering,
    },
    /// Atomic compare-and-exchange (`CAS*`), returning the old value loaded from memory.
    CmpXchg {
        addr: Value,
        expected: Value,
        desired: Value,
        ord: Ordering,
    },
    /// 64-bit (`size = 8`, two `u32`s) or 128-bit (`size = 16`, two `u64`s) `CASP*`.
    /// Stores the old pair into `cas_old_lo`/`cas_old_hi` and returns `i1` (1 = swapped).
    CasPair {
        addr: Value,
        exp_lo: Value,
        exp_hi: Value,
        des_lo: Value,
        des_hi: Value,
        size: u8,
        ord: Ordering,
    },
    /// Reads `cas_old_lo` (`hi = false`) or `cas_old_hi` (`hi = true`) written by the preceding `CasPair`.
    GetCasOld {
        hi: bool,
    },
    Unary {
        op: UnaryOp,
        arg: Value,
    },
    Binary {
        op: BinaryOp,
        lhs: Value,
        rhs: Value,
    },
    /// Integer comparison, giving `i1`.
    Icmp {
        cc: IntCC,
        lhs: Value,
        rhs: Value,
    },
    /// Zero/sign extension or truncation to the result type.
    Ext {
        op: ExtOp,
        arg: Value,
    },
    /// Bits `[lsb, lsb + width)` of `arg`, zero- or sign-extended to `arg`'s type.
    Extract {
        arg: Value,
        lsb: u8,
        width: u8,
        signed: bool,
    },
    /// `dst` with bits `[lsb, lsb + width)` replaced by the low `width` bits of `src` (same type).
    Deposit {
        dst: Value,
        src: Value,
        lsb: u8,
        width: u8,
    },
    /// `cond ? then : els`, for any type.
    Select {
        cond: Value,
        then: Value,
        els: Value,
    },
    /// `lhs + rhs + carry` (carry is `i1`).
    Adc {
        lhs: Value,
        rhs: Value,
        carry: Value,
    },
    /// `lhs + !rhs + carry`, arm64 `SBC`.
    Sbc {
        lhs: Value,
        rhs: Value,
        carry: Value,
    },
    /// NZCV of `lhs + rhs` (arm64 `AddWithCarry(lhs, rhs, 0)`).
    AddFlags {
        lhs: Value,
        rhs: Value,
    },
    /// NZCV of `lhs - rhs` (arm64 `AddWithCarry(lhs, !rhs, 1)`; C means "no borrow").
    SubFlags {
        lhs: Value,
        rhs: Value,
    },
    /// NZCV of `AddWithCarry(lhs, rhs, carry)`.
    AdcFlags {
        lhs: Value,
        rhs: Value,
        carry: Value,
    },
    /// NZCV of `AddWithCarry(lhs, !rhs, carry)`.
    SbcFlags {
        lhs: Value,
        rhs: Value,
        carry: Value,
    },
    /// NZCV of a logical result: N and Z from `arg`, C = V = 0.
    LogicFlags {
        arg: Value,
    },
    /// Whether arm64 condition `cc` holds for `flags` (`i1`).
    Cond {
        flags: Value,
        cc: Cond,
    },
    /// `flags` in the `NZCV` system register layout (bits 31:28) as `i64`.
    FlagsPack {
        flags: Value,
    },
    /// Flags from bits 31:28 of an `i64`.
    FlagsUnpack {
        arg: Value,
    },
    /// Little-endian load of the result type from guest address `addr` (`i64`).
    /// `unpriv` marks EL1 unprivileged loads (`LDTR*`), checked with EL0 permissions.
    Load {
        addr: Value,
        ord: Ordering,
        unpriv: bool,
    },
    /// Little-endian store of `value` (its type gives the size).
    /// `unpriv` marks EL1 unprivileged stores (`STTR*`), checked with EL0 permissions.
    Store {
        addr: Value,
        value: Value,
        ord: Ordering,
        unpriv: bool,
    },
    Fence {
        kind: FenceKind,
    },
    /// Raises the exception of `check` if guest address `addr` (`i64`) does not pass it. Emitted before the access
    /// that it belongs to.
    CheckAlign {
        addr: Value,
        check: AlignCheck,
    },

    // Terminators.
    Br {
        target: Block,
    },
    CondBr {
        cond: Value,
        then: Block,
        els: Block,
    },
    /// Leaves the region to guest address `pc`.
    ExitDirect {
        pc: u64,
    },
    /// Leaves the region to the guest address in `target` (`i64`).
    ExitIndirect {
        target: Value,
    },
    /// Leaves the region for the host or stub to handle an exception-like event. `pc` is the address of the
    /// instruction that caused it; `imm` is its immediate (`SVC #imm`, …) or syndrome.
    ExitException {
        kind: ExceptionKind,
        pc: u64,
        imm: u32,
    },
}

impl Inst {
    pub const fn is_terminator(&self) -> bool {
        matches!(
            self,
            Inst::Br { .. }
                | Inst::CondBr { .. }
                | Inst::ExitDirect { .. }
                | Inst::ExitIndirect { .. }
                | Inst::ExitException { .. }
        )
    }

    /// True if the instruction has effects besides its result, so DCE must keep it.
    pub const fn has_side_effects(&self) -> bool {
        matches!(
            self,
            Inst::SetReg { .. }
                | Inst::SetFlags { .. }
                | Inst::SetVregHalf { .. }
                | Inst::SetFpcr { .. }
                | Inst::SetFpsr { .. }
                | Inst::CallHelper { .. }
                | Inst::SetExcl { .. }
                | Inst::Clrex
                | Inst::Sev
                | Inst::StoreExcl { .. }
                | Inst::AtomicRmw { .. }
                | Inst::CmpXchg { .. }
                | Inst::CasPair { .. }
                | Inst::Store { .. }
                | Inst::Fence { .. }
                | Inst::Load { .. }
                | Inst::CheckAlign { .. }
        ) || self.is_terminator()
    }

    /// True if the instruction may fault (needs precise guest state).
    pub const fn may_fault(&self) -> bool {
        matches!(
            self,
            Inst::Load { .. }
                | Inst::Store { .. }
                | Inst::StoreExcl { .. }
                | Inst::AtomicRmw { .. }
                | Inst::CmpXchg { .. }
                | Inst::CasPair { .. }
                | Inst::CheckAlign { .. }
        )
    }

    /// Calls `f` on every value operand, in operand order.
    pub fn for_each_arg(&self, mut f: impl FnMut(Value)) {
        visit_args!(self, |v: &Value| f(*v));
    }

    /// The value operands, in operand order.
    pub fn args(&self) -> Vec<Value> {
        let mut out = Vec::with_capacity(3);
        self.for_each_arg(|v| out.push(v));
        out
    }

    /// Calls `f` on every value operand, allowing it to be replaced.
    pub fn for_each_arg_mut(&mut self, mut f: impl FnMut(&mut Value)) {
        visit_args!(self, |v: &mut Value| f(v));
    }

    /// Successor blocks of a terminator.
    pub fn successors(&self) -> impl Iterator<Item = Block> + use<> {
        let (first, second) = match self {
            Inst::Br { target } => (Some(*target), None),
            Inst::CondBr { then, els, .. } => (Some(*then), Some(*els)),
            _ => (None, None),
        };
        first.into_iter().chain(second)
    }

    /// The instruction's mnemonic in the text format.
    pub fn mnemonic(&self) -> &'static str {
        match self {
            Inst::Const { .. } => "const",
            Inst::GetReg { .. } => "get_reg",
            Inst::SetReg { .. } => "set_reg",
            Inst::GetFlags => "get_flags",
            Inst::SetFlags { .. } => "set_flags",
            Inst::GetVregHalf { .. } => "get_vreg_half",
            Inst::SetVregHalf { .. } => "set_vreg_half",
            Inst::GetPcPage => "get_pc_page",
            Inst::GetFpcr => "get_fpcr",
            Inst::SetFpcr { .. } => "set_fpcr",
            Inst::GetFpsr => "get_fpsr",
            Inst::SetFpsr { .. } => "set_fpsr",
            Inst::CallHelper { .. } => "call_helper",
            Inst::SetExcl { .. } => "set_excl",
            Inst::Clrex => "clrex",
            Inst::Sev => "sev",
            Inst::StoreExcl { .. } => "store_excl",
            Inst::AtomicRmw { .. } => "atomic_rmw",
            Inst::CmpXchg { .. } => "cmpxchg",
            Inst::CasPair { .. } => "cas_pair",
            Inst::GetCasOld { .. } => "get_cas_old",
            Inst::Unary { op, .. } => op.name(),
            Inst::Binary { op, .. } => op.name(),
            Inst::Icmp { .. } => "icmp",
            Inst::Ext { op, .. } => op.name(),
            Inst::Extract { signed: false, .. } => "extract",
            Inst::Extract { signed: true, .. } => "sextract",
            Inst::Deposit { .. } => "deposit",
            Inst::Select { .. } => "select",
            Inst::Adc { .. } => "adc",
            Inst::Sbc { .. } => "sbc",
            Inst::AddFlags { .. } => "add_flags",
            Inst::SubFlags { .. } => "sub_flags",
            Inst::AdcFlags { .. } => "adc_flags",
            Inst::SbcFlags { .. } => "sbc_flags",
            Inst::LogicFlags { .. } => "logic_flags",
            Inst::Cond { .. } => "cond",
            Inst::FlagsPack { .. } => "flags_pack",
            Inst::FlagsUnpack { .. } => "flags_unpack",
            Inst::Load { .. } => "load",
            Inst::Store { .. } => "store",
            Inst::Fence { .. } => "fence",
            Inst::CheckAlign { .. } => "check_align",
            Inst::Br { .. } => "br",
            Inst::CondBr { .. } => "cond_br",
            Inst::ExitDirect { .. } => "exit_direct",
            Inst::ExitIndirect { .. } => "exit_indirect",
            Inst::ExitException { .. } => "exit_exception",
        }
    }
}

/// An instruction and its result type (`None` for instructions without a result).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct InstData {
    pub inst: Inst,
    pub ty: Option<Type>,
}

// Every pass reads them all, so their size shows in the translation time.
const _: () = assert!(size_of::<InstData>() <= 32);
