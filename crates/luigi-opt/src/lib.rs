//! Luigi IR optimization passes. Every pass is linear or near-linear in region size.
//!
//! [`optimize`] runs the standard pipeline: guest-state forwarding, constant folding and simplification, then
//! dead code elimination. Address-mode folding happens in the backend's instruction selection, where the target's
//! addressing modes are known.

#![forbid(unsafe_code)]

use luigi_ir::{
    BinaryOp, Cond, ExtOp, GuestReg, Inst, PlainSysReg, Region, Type, UnaryOp, Value, interp, mask, verify,
};

/// Runs the standard pass pipeline. In debug builds the region is verified after every pass.
pub fn optimize(region: &mut Region) {
    let check = |r: &Region, pass: &str| {
        if cfg!(debug_assertions)
            && let Err(e) = verify(r)
        {
            panic!("IR invalid after {pass}: {e}\n{}", luigi_ir::text::print(r));
        }
    };
    forward_guest_state(region);
    check(region, "forward_guest_state");
    fold_constants(region);
    check(region, "fold_constants");
    lower_conditional_compares(region);
    check(region, "lower_conditional_compares");
    eliminate_dead_code(region);
    check(region, "eliminate_dead_code");
}

/// A piece of guest state that `get_*`/`set_*` instructions access.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Slot {
    Reg(GuestReg),
    Flags,
    VregHalf(u8, bool),
    /// Never written, so every read after the first is forwarded.
    PcPage,
    Fpcr,
    Fpsr,
}

fn slot_read(inst: &Inst) -> Option<Slot> {
    match *inst {
        Inst::GetReg { reg } => Some(Slot::Reg(reg)),
        Inst::GetFlags => Some(Slot::Flags),
        Inst::GetVregHalf { reg, hi } => Some(Slot::VregHalf(reg, hi)),
        Inst::GetPcPage => Some(Slot::PcPage),
        Inst::GetFpcr => Some(Slot::Fpcr),
        Inst::GetFpsr => Some(Slot::Fpsr),
        _ => None,
    }
}

fn slot_write(inst: &Inst) -> Option<(Slot, Value)> {
    match *inst {
        Inst::SetReg { reg, value } => Some((Slot::Reg(reg), value)),
        Inst::SetFlags { flags } => Some((Slot::Flags, flags)),
        Inst::SetVregHalf { reg, hi, value } => Some((Slot::VregHalf(reg, hi), value)),
        Inst::SetFpcr { value } => Some((Slot::Fpcr, value)),
        Inst::SetFpsr { value } => Some((Slot::Fpsr, value)),
        _ => None,
    }
}

impl Slot {
    const COUNT: usize = 31 + 1 + PlainSysReg::ALL.len() + 1 + 1 + 2 + 64;

    /// A dense number: first what helpers leave alone, then the slots from [`FIRST_FP_SLOT`] on.
    fn index(self) -> usize {
        match self {
            Slot::Reg(GuestReg::X(n)) => n as usize,
            Slot::Reg(GuestReg::Sp) => 31,
            Slot::Reg(GuestReg::Sys(reg)) => 32 + reg as usize,
            Slot::PcPage => FIRST_FP_SLOT - 1,
            Slot::Flags => FIRST_FP_SLOT,
            Slot::Fpcr => FIRST_FP_SLOT + 1,
            Slot::Fpsr => FIRST_FP_SLOT + 2,
            Slot::VregHalf(reg, hi) => FIRST_FP_SLOT + 3 + 2 * reg as usize + hi as usize,
        }
    }
}

/// Helpers may access the slots from this one on (flags and FP/SIMD state).
const FIRST_FP_SLOT: usize = 32 + PlainSysReg::ALL.len() + 1;

/// A set of [`Slot`]s.
#[derive(Clone, Copy, Default)]
struct SlotSet(u128);

const _: () = assert!(Slot::COUNT <= 128);

impl SlotSet {
    fn contains(self, slot: Slot) -> bool {
        self.0 >> slot.index() & 1 != 0
    }

    fn insert(&mut self, slot: Slot) {
        self.0 |= 1 << slot.index();
    }

    fn remove(&mut self, slot: Slot) {
        self.0 &= !(1 << slot.index());
    }

    fn remove_fp(&mut self) {
        self.0 &= (1 << FIRST_FP_SLOT) - 1;
    }
}

/// The values that guest state is known to hold.
#[derive(Clone)]
struct Known {
    set: SlotSet,
    /// Meaningful for the slots in `set`.
    values: [Value; Slot::COUNT],
}

impl Known {
    const NOTHING: Known = Known {
        set: SlotSet(0),
        values: [Value(0); Slot::COUNT],
    };

    fn get(&self, slot: Slot) -> Option<Value> {
        self.set.contains(slot).then(|| self.values[slot.index()])
    }

    fn insert(&mut self, slot: Slot, value: Value) {
        self.set.insert(slot);
        self.values[slot.index()] = value;
    }
}

/// Replacements for values, possibly chained.
struct Substitution {
    /// By value; a value that is not replaced maps to itself.
    to: Vec<Value>,
    empty: bool,
}

impl Substitution {
    fn new(region: &Region) -> Substitution {
        Substitution {
            to: (0..region.num_insts() as u32).map(Value).collect(),
            empty: true,
        }
    }

    fn insert(&mut self, from: Value, to: Value) {
        self.to[from.index()] = to;
        self.empty = false;
    }

    fn resolve(&self, mut v: Value) -> Value {
        loop {
            let next = self.to[v.index()];
            if next == v {
                return v;
            }
            v = next;
        }
    }
}

/// Applies a substitution to every operand.
fn substitute(region: &mut Region, subst: &Substitution) {
    if subst.empty {
        return;
    }
    for b in region.blocks() {
        for i in 0..region.block_insts(b).len() {
            let v = region.block_insts(b)[i];
            region.inst_mut(v).for_each_arg_mut(|a| *a = subst.resolve(*a));
        }
    }
}

/// Guest register and flag forwarding:
///
/// - a `get_reg`/`get_flags` after a known value of that state (an earlier get or set, in this block or along
///   the single-predecessor chain) is replaced by that value;
/// - a `set_reg`/`set_flags` overwritten later in the same block is removed, unless an instruction that may fault
///   lies between them: a fault needs the guest state as of the faulting instruction.
pub fn forward_guest_state(region: &mut Region) {
    let order = region.reverse_postorder();
    let preds = region.predecessors();
    // What is known at the end of each block, if another block may continue from there.
    let mut end_state: Vec<Option<Known>> = vec![None; region.num_blocks()];
    let mut subst = Substitution::new(region);
    let mut known = Known::NOTHING;

    for &b in &order {
        match preds[b.index()].as_slice() {
            [single] if let Some(state) = &end_state[single.index()] => known.clone_from(state),
            _ => known.set = SlotSet::default(),
        }
        let mut insts = std::mem::take(region.block_insts_mut(b));
        insts.retain(|&v| {
            let inst = region.inst(v);
            if let Some(slot) = slot_read(inst) {
                if let Some(value) = known.get(slot) {
                    subst.insert(v, value);
                    return false;
                }
                known.insert(slot, v);
            } else if let Some((slot, value)) = slot_write(inst) {
                known.insert(slot, value);
            } else if matches!(inst, Inst::CallHelper { .. }) {
                known.set.remove_fp();
            }
            true
        });
        *region.block_insts_mut(b) = insts;
        if order.len() > 1 {
            end_state[b.index()] = Some(known.clone());
        }
    }
    substitute(region, &subst);

    // Dead stores, per block, scanning backwards.
    for b in order {
        let mut insts = std::mem::take(region.block_insts_mut(b));
        let mut overwritten = SlotSet::default();
        insts.reverse();
        insts.retain(|&v| {
            let inst = region.inst(v);
            if let Some((slot, _)) = slot_write(inst) {
                if overwritten.contains(slot) {
                    return false;
                }
                overwritten.insert(slot);
            } else if let Some(slot) = slot_read(inst) {
                overwritten.remove(slot);
            } else if matches!(inst, Inst::CallHelper { .. }) {
                overwritten.remove_fp();
            } else if inst.may_fault() {
                overwritten = SlotSet::default();
            }
            true
        });
        insts.reverse();
        *region.block_insts_mut(b) = insts;
    }
}

/// Constant folding and algebraic simplification. Pure instructions with constant operands become constants;
/// identities (`x + 0`, `x & -1`, `trunc(zext(x))`, `select` on a constant, …) are replaced by their operand;
/// `cond_br` on a constant becomes `br`.
pub fn fold_constants(region: &mut Region) {
    let mut subst = Substitution::new(region);
    // Narrowing instructions of the current block, to share repeated ones: the lifter truncates at every 32-bit use.
    let mut narrowed: Vec<(Narrowing, Value)> = Vec::new();

    for b in region.reverse_postorder() {
        narrowed.clear();
        for i in 0..region.block_insts(b).len() {
            let v = region.block_insts(b)[i];
            region.inst_mut(v).for_each_arg_mut(|a| *a = subst.resolve(*a));
            let inst = region.inst(v).clone();

            if let Inst::CondBr { cond, then, els } = inst {
                if let Some(c) = region.as_const(cond) {
                    *region.inst_mut(v) = Inst::Br {
                        target: if c != 0 { then } else { els },
                    };
                }
                continue;
            }
            if region.data(v).ty.is_none() || matches!(inst, Inst::Const { .. }) {
                continue;
            }
            let (mut has_args, mut all_const) = (false, true);
            inst.for_each_arg(|a| {
                has_args = true;
                all_const &= region.as_const(a).is_some();
            });
            if has_args
                && all_const
                && let Some(value) = interp::eval_pure(region, v, |a| region.as_const(a).expect("checked"))
            {
                *region.inst_mut(v) = Inst::Const { value };
                continue;
            }
            if let Some(replacement) = simplify(region, &inst, v) {
                match replacement {
                    Simplified::Value(r) => subst.insert(v, r),
                    Simplified::Const(c) => *region.inst_mut(v) = Inst::Const { value: c },
                    Simplified::Inst(i) => *region.inst_mut(v) = i,
                }
            } else if let Some(key) = narrowing(region, &inst, v) {
                match narrowed.iter().find(|(k, _)| *k == key) {
                    Some(&(_, first)) => subst.insert(v, first),
                    None => narrowed.push((key, v)),
                }
            }
        }
    }
    substitute(region, &subst);
}

/// Identifies a truncation or bit-field extraction: `(arg, result type, lsb, width, signed)`.
type Narrowing = (Value, Type, u8, u8, bool);

fn narrowing(region: &Region, inst: &Inst, v: Value) -> Option<Narrowing> {
    let ty = region.data(v).ty?;
    match *inst {
        Inst::Ext { op: ExtOp::Trunc, arg } => Some((arg, ty, 0, 0, false)),
        Inst::Extract {
            arg,
            lsb,
            width,
            signed,
        } => Some((arg, ty, lsb, width, signed)),
        _ => None,
    }
}

enum Simplified {
    Value(Value),
    Const(u128),
    /// Another instruction of the same result type.
    Inst(Inst),
}

fn simplify(region: &Region, inst: &Inst, v: Value) -> Option<Simplified> {
    let c = |x: Value| region.as_const(x);
    let ty = region.data(v).ty?;
    let all_ones = mask(ty.bits());
    match *inst {
        Inst::Binary { op, lhs, rhs } => {
            let (cl, cr) = (c(lhs), c(rhs));
            match op {
                BinaryOp::Add | BinaryOp::Or | BinaryOp::Xor if cr == Some(0) => Some(Simplified::Value(lhs)),
                BinaryOp::Add | BinaryOp::Or | BinaryOp::Xor if cl == Some(0) => Some(Simplified::Value(rhs)),
                BinaryOp::Sub | BinaryOp::Shl | BinaryOp::Lshr | BinaryOp::Ashr | BinaryOp::Ror | BinaryOp::Andn
                    if cr == Some(0) =>
                {
                    Some(Simplified::Value(lhs))
                }
                BinaryOp::And if cr == Some(all_ones) => Some(Simplified::Value(lhs)),
                BinaryOp::And if cl == Some(all_ones) => Some(Simplified::Value(rhs)),
                BinaryOp::And | BinaryOp::Mul if cr == Some(0) || cl == Some(0) => Some(Simplified::Const(0)),
                BinaryOp::Mul if cr == Some(1) => Some(Simplified::Value(lhs)),
                BinaryOp::Mul if cl == Some(1) => Some(Simplified::Value(rhs)),
                BinaryOp::Sub | BinaryOp::Xor if lhs == rhs => Some(Simplified::Const(0)),
                _ => None,
            }
        }
        // `clz(rbit x)`, how A64 counts trailing zeros. Both give the width for zero.
        Inst::Unary { op: UnaryOp::Clz, arg } => match *region.inst(arg) {
            Inst::Unary {
                op: UnaryOp::Rbit,
                arg: inner,
            } => Some(Simplified::Inst(Inst::Unary {
                op: UnaryOp::Ctz,
                arg: inner,
            })),
            _ => None,
        },
        Inst::Ext { op: ExtOp::Trunc, arg } => match *region.inst(arg) {
            // trunc(zext/sext(x)) to x's own type is x.
            Inst::Ext {
                op: ExtOp::Zext | ExtOp::Sext,
                arg: inner,
            } if region.ty(inner) == ty => Some(Simplified::Value(inner)),
            _ => None,
        },
        // The low bits of a value that is already zero-extended from at most that width.
        Inst::Extract {
            arg,
            lsb: 0,
            width,
            signed: false,
        } if region.ty(arg) == ty
            && matches!(*region.inst(arg), Inst::Ext { op: ExtOp::Zext, arg: inner } if region.ty(inner).bits() <= width as u32) =>
        {
            Some(Simplified::Value(arg))
        }
        Inst::Select { cond, then, els } => match c(cond) {
            Some(x) => Some(Simplified::Value(if x != 0 { then } else { els })),
            None if then == els => Some(Simplified::Value(then)),
            None => None,
        },
        Inst::Extract {
            arg,
            lsb: 0,
            width,
            signed: false,
        } if width as u32 == region.ty(arg).bits() => Some(Simplified::Value(arg)),
        _ => None,
    }
}

/// Turns a condition on the flags of a `CCMP`/`CCMN`, `cond(select(c, F, K), cc)` with constant `K`, into boolean
/// logic on `c` and `cond(F, cc)`: `!c | cond(F, cc)` if `K` satisfies `cc`, else `c & cond(F, cc)`. The backend
/// then needs no NZCV value for it. Chains work because `c` is rewritten before its users.
pub fn lower_conditional_compares(region: &mut Region) {
    for b in region.blocks().collect::<Vec<_>>() {
        let mut i = 0;
        while i < region.block_insts(b).len() {
            let v = region.block_insts(b)[i];
            if let Some((c, then, holds, cc)) = conditional_compare(region, v) {
                let pc = region.inst_pc(v);
                let mut insert = |region: &mut Region, inst: Inst| {
                    let new = region.push_inst_at(inst, Some(Type::I1), pc);
                    region.block_insts_mut(b).insert(i, new);
                    i += 1;
                    new
                };
                let inner = insert(region, Inst::Cond { flags: then, cc });
                let (op, lhs) = if holds {
                    let not = Inst::Unary {
                        op: UnaryOp::Not,
                        arg: c,
                    };
                    (BinaryOp::Or, insert(region, not))
                } else {
                    (BinaryOp::And, c)
                };
                *region.inst_mut(v) = Inst::Binary { op, lhs, rhs: inner };
            }
            i += 1;
        }
    }
}

/// For `v = cond(select(c, F, K), cc)` with `F` computed by an instruction and `K` constant: `c`, `F`, whether `K`
/// satisfies `cc`, and `cc`.
fn conditional_compare(region: &Region, v: Value) -> Option<(Value, Value, bool, Cond)> {
    let Inst::Cond { flags, cc } = *region.inst(v) else {
        return None;
    };
    let Inst::Select { cond, then, els } = *region.inst(flags) else {
        return None;
    };
    let computed = matches!(
        region.inst(then),
        Inst::AddFlags { .. }
            | Inst::SubFlags { .. }
            | Inst::AdcFlags { .. }
            | Inst::SbcFlags { .. }
            | Inst::LogicFlags { .. }
    );
    let k = region.as_const(els)?;
    computed.then(|| (cond, then, cc.holds(k as u8), cc))
}

/// Removes instructions without side effects whose results are unused.
pub fn eliminate_dead_code(region: &mut Region) {
    let mut uses = region.use_counts();
    let mut dead = vec![false; region.num_insts()];
    let mut work: Vec<Value> = Vec::new();
    for b in region.blocks() {
        for &v in region.block_insts(b) {
            if uses[v.index()] == 0 && !region.inst(v).has_side_effects() {
                work.push(v);
            }
        }
    }
    while let Some(v) = work.pop() {
        if dead[v.index()] {
            continue;
        }
        dead[v.index()] = true;
        region.inst(v).for_each_arg(|a| {
            uses[a.index()] -= 1;
            if uses[a.index()] == 0 && !region.inst(a).has_side_effects() {
                work.push(a);
            }
        });
    }
    for b in region.blocks().collect::<Vec<_>>() {
        region.block_insts_mut(b).retain(|v| !dead[v.index()]);
    }
}

#[cfg(test)]
mod tests;
