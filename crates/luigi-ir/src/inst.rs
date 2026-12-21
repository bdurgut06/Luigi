//! IR instructions.

use crate::types::{BinaryOp, Cond, ExceptionKind, ExtOp, FenceKind, GuestReg, IntCC, Ordering, Type, UnaryOp};

/// Expands to a match over every instruction that calls `$f` on each value operand, in order.
macro_rules! visit_args {
    ($inst:expr, $f:expr) => {{
        let mut f = $f;
        match $inst {
            Inst::Const { .. }
            | Inst::GetReg { .. }
            | Inst::GetFlags
            | Inst::Fence { .. }
            | Inst::Br { .. }
            | Inst::ExitDirect { .. }
            | Inst::ExitException { .. } => {}
            Inst::SetReg { value: a, .. }
            | Inst::SetFlags { flags: a }
            | Inst::Unary { arg: a, .. }
            | Inst::Ext { arg: a, .. }
            | Inst::Extract { arg: a, .. }
            | Inst::LogicFlags { arg: a }
            | Inst::FlagsUnpack { arg: a }
            | Inst::Cond { flags: a, .. }
            | Inst::FlagsPack { flags: a }
            | Inst::Load { addr: a, .. }
            | Inst::CondBr { cond: a, .. }
            | Inst::ExitIndirect { target: a } => f(a),
            Inst::Binary { lhs: a, rhs: b, .. }
            | Inst::Icmp { lhs: a, rhs: b, .. }
            | Inst::AddFlags { lhs: a, rhs: b }
            | Inst::SubFlags { lhs: a, rhs: b }
            | Inst::Deposit { dst: a, src: b, .. }
            | Inst::Store { addr: a, value: b, .. } => {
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
            } => {
                f(a);
                f(b);
                f(c)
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
        value: u128,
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
            Inst::SetReg { .. } | Inst::SetFlags { .. } | Inst::Store { .. } | Inst::Fence { .. } | Inst::Load { .. }
        ) || self.is_terminator()
    }

    /// True if the instruction may fault (needs precise guest state).
    pub const fn may_fault(&self) -> bool {
        matches!(self, Inst::Load { .. } | Inst::Store { .. })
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
    pub fn successors(&self) -> Vec<Block> {
        match self {
            Inst::Br { target } => vec![*target],
            Inst::CondBr { then, els, .. } => vec![*then, *els],
            _ => Vec::new(),
        }
    }

    /// The instruction's mnemonic in the text format.
    pub fn mnemonic(&self) -> &'static str {
        match self {
            Inst::Const { .. } => "const",
            Inst::GetReg { .. } => "get_reg",
            Inst::SetReg { .. } => "set_reg",
            Inst::GetFlags => "get_flags",
            Inst::SetFlags { .. } => "set_flags",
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
