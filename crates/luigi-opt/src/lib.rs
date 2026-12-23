//! Luigi IR optimization passes. Every pass is linear or near-linear in region size.
//!
//! [`optimize`] runs the standard pipeline: guest-state forwarding, constant folding and simplification, then
//! dead code elimination. Address-mode folding happens in the backend's instruction selection, where the target's
//! addressing modes are known.

#![forbid(unsafe_code)]

use std::collections::HashMap;

use luigi_ir::{BinaryOp, Block, ExtOp, GuestReg, Inst, Region, Value, interp, mask, verify};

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

fn is_fp_slot(slot: Slot) -> bool {
    !matches!(slot, Slot::Reg(_) | Slot::PcPage)
}

/// Applies a substitution map (value → replacement, possibly chained) to every operand.
fn substitute(region: &mut Region, subst: &HashMap<Value, Value>) {
    if subst.is_empty() {
        return;
    }
    let resolve = |mut v: Value| {
        while let Some(&next) = subst.get(&v) {
            v = next;
        }
        v
    };
    for b in region.blocks().collect::<Vec<_>>() {
        for v in region.block_insts(b).to_vec() {
            region.inst_mut(v).for_each_arg_mut(|a| *a = resolve(*a));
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
    let mut end_state: HashMap<Block, HashMap<Slot, Value>> = HashMap::new();
    let mut subst = HashMap::new();

    for &b in &order {
        let mut known = match preds[b.index()].as_slice() {
            [single] => end_state.get(single).cloned().unwrap_or_default(),
            _ => HashMap::new(),
        };
        let insts = region.block_insts(b).to_vec();
        let mut keep = Vec::with_capacity(insts.len());
        for v in insts {
            let inst = region.inst(v);
            if let Some(slot) = slot_read(inst) {
                if let Some(&value) = known.get(&slot) {
                    subst.insert(v, value);
                    continue;
                }
                known.insert(slot, v);
            } else if let Some((slot, value)) = slot_write(inst) {
                known.insert(slot, value);
            } else if matches!(inst, Inst::CallHelper { .. }) {
                known.retain(|&s, _| !is_fp_slot(s));
            }
            keep.push(v);
        }
        *region.block_insts_mut(b) = keep;
        end_state.insert(b, known);
    }
    substitute(region, &subst);

    // Dead stores, per block, scanning backwards.
    for b in order {
        let insts = region.block_insts(b).to_vec();
        let mut overwritten: Vec<Slot> = Vec::new();
        let mut keep = Vec::with_capacity(insts.len());
        for &v in insts.iter().rev() {
            let inst = region.inst(v);
            if let Some((slot, _)) = slot_write(inst) {
                if overwritten.contains(&slot) {
                    continue;
                }
                overwritten.push(slot);
            } else if let Some(slot) = slot_read(inst) {
                overwritten.retain(|s| *s != slot);
            } else if matches!(inst, Inst::CallHelper { .. }) {
                overwritten.retain(|s| !is_fp_slot(*s));
            } else if inst.may_fault() {
                overwritten.clear();
            }
            keep.push(v);
        }
        keep.reverse();
        *region.block_insts_mut(b) = keep;
    }
}

/// Constant folding and algebraic simplification. Pure instructions with constant operands become constants;
/// identities (`x + 0`, `x & -1`, `trunc(zext(x))`, `select` on a constant, …) are replaced by their operand;
/// `cond_br` on a constant becomes `br`.
pub fn fold_constants(region: &mut Region) {
    let mut subst: HashMap<Value, Value> = HashMap::new();
    let resolve = |subst: &HashMap<Value, Value>, mut v: Value| {
        while let Some(&n) = subst.get(&v) {
            v = n;
        }
        v
    };

    for b in region.reverse_postorder() {
        for v in region.block_insts(b).to_vec() {
            region.inst_mut(v).for_each_arg_mut(|a| *a = resolve(&subst, *a));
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
            let mut all_const = true;
            inst.for_each_arg(|a| all_const &= region.as_const(a).is_some());
            if all_const && !inst.args().is_empty() {
                let consts: HashMap<Value, u128> = inst
                    .args()
                    .into_iter()
                    .map(|a| (a, region.as_const(a).expect("checked")))
                    .collect();
                if let Some(value) = interp::eval_pure(region, v, |a| consts[&a]) {
                    *region.inst_mut(v) = Inst::Const { value };
                    continue;
                }
            }
            if let Some(replacement) = simplify(region, &inst, v) {
                match replacement {
                    Simplified::Value(r) => {
                        subst.insert(v, r);
                    }
                    Simplified::Const(c) => *region.inst_mut(v) = Inst::Const { value: c },
                }
            }
        }
    }
    substitute(region, &subst);
}

enum Simplified {
    Value(Value),
    Const(u128),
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
        Inst::Ext { op: ExtOp::Trunc, arg } => match *region.inst(arg) {
            // trunc(zext/sext(x)) to x's own type is x.
            Inst::Ext {
                op: ExtOp::Zext | ExtOp::Sext,
                arg: inner,
            } if region.ty(inner) == ty => Some(Simplified::Value(inner)),
            _ => None,
        },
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
