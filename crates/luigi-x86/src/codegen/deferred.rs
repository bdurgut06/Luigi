//! Deferred guest-state writes.
//!
//! A `set_reg` or `set_flags` whose slot is written again later on the straight path only matters to what comes in
//! between: side exits, which store the value themselves in their cold code, and accesses that may fault, which get a
//! recovery record ([`luigi_helpers::recovery`]) that the stub applies. The write itself then needs no code.
//!
//! Both need the value to stay in its register until the last such place. The register allocator grants that only while
//! registers are free; otherwise the write is kept where it was, so deferring never causes a spill.

use luigi_helpers::recovery::FlagsOp;
use luigi_ir::{BinaryOp, Block, GuestReg, Inst, Region, Type, Value};

use super::{Config, Kind, MemMode, Selection};

#[derive(Clone, Copy, Debug)]
pub(super) enum What {
    /// `X0`–`X30`, or `SP` as 31.
    Reg {
        reg: u8,
        value: Value,
    },
    ConstFlags(u8),
    /// The flags can be computed again from two values.
    Flags {
        producer: Value,
        op: FlagsOp,
        a: Value,
        b: Option<Value>,
    },
}

impl What {
    pub(super) fn values(&self) -> [Option<Value>; 2] {
        match *self {
            What::Reg { value, .. } => [Some(value), None],
            What::ConstFlags(_) => [None, None],
            What::Flags { a, b, .. } => [Some(a), b],
        }
    }

    /// Instructions that the write costs where it is.
    fn cost(&self) -> u32 {
        match self {
            What::Reg { .. } | What::ConstFlags(_) => 1,
            What::Flags { .. } => 3,
        }
    }
}

/// A write that is overwritten at `end`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Item {
    /// The `set_reg` or `set_flags`.
    pub inst: Value,
    pub start: usize,
    pub end: usize,
    /// The last position that needs the values of `what` in their registers, or 0.
    pub need: usize,
    pub what: What,
    /// The write stays where it is after all.
    pub kept: bool,
}

/// What a block that leaves the region has to store first.
#[derive(Clone, Copy, Debug)]
pub(super) struct SideExit {
    pub block: Block,
    /// Position of the branch.
    pub at: usize,
    /// The producer whose flags are in EFLAGS when the branch is taken.
    pub eflags: Option<Value>,
}

#[derive(Default)]
pub(super) struct Deferred {
    pub items: Vec<Item>,
    pub exits: Vec<SideExit>,
}

impl Deferred {
    /// Finds the writes that can be deferred. Only the chain of blocks from the region's entry is searched, in which each
    /// block ends with a branch to the next one or out of the region.
    pub(super) fn find(r: &Region, sel: &Selection, cfg: &Config) -> Deferred {
        let mut out = Deferred {
            items: Vec::with_capacity(16),
            exits: Vec::new(),
        };
        let mut open_regs: [Option<Item>; 32] = [None; 32];
        let mut open_flags: Option<Item> = None;
        // The last positions that need registers, and flags that are not in EFLAGS.
        let (mut reg_need, mut flags_need) = (0, 0);
        // The last side exit that goes backwards: likely a loop, where the write is needed each time.
        let mut last_loop = 0;
        let close = |items: &mut Vec<Item>, open: Option<Item>, end: usize, need: usize, last_loop: usize| {
            if let Some(mut item) = open
                && last_loop <= item.start
            {
                item.end = end;
                item.need = if need > item.start { need } else { 0 };
                items.push(item);
            }
        };

        // How many edges lead to each block, counted at the first branch.
        let preds = std::cell::OnceCell::new();
        let count_preds = || {
            let mut counts = vec![0u32; r.num_blocks()];
            for &b in &sel.order {
                for s in r.successors(b) {
                    counts[s.index()] += 1;
                }
            }
            counts
        };
        let has_one_pred = |b: Block| preds.get_or_init(count_preds)[b.index()] == 1;
        let mut block = sel.order[0];
        loop {
            for &v in r.block_insts(block) {
                let pos = sel.pos[v.index()];
                let inst = r.inst(v);
                if inst.may_fault() && cfg.mem_mode != MemMode::Hosted32 {
                    (reg_need, flags_need) = (pos, pos);
                }
                let new = |what| Item {
                    inst: v,
                    start: pos,
                    end: 0,
                    need: 0,
                    what,
                    kept: false,
                };
                match *inst {
                    Inst::SetReg { reg, value } => {
                        if let Some(reg) = index(reg) {
                            let slot = &mut open_regs[reg as usize];
                            close(&mut out.items, slot.take(), pos, reg_need, last_loop);
                            *slot = usable(sel, value).then(|| new(What::Reg { reg, value }));
                        }
                    }
                    Inst::GetReg { reg } => {
                        if let Some(reg) = index(reg) {
                            open_regs[reg as usize] = None;
                        }
                    }
                    Inst::SetFlags { flags } => {
                        close(&mut out.items, open_flags.take(), pos, flags_need, last_loop);
                        open_flags = flags_recipe(r, sel, flags).map(new);
                    }
                    // Helpers may read and write the flags.
                    Inst::GetFlags | Inst::CallHelper { .. } => open_flags = None,
                    _ => {}
                }
            }

            let Some(&last) = r.block_insts(block).last() else {
                break;
            };
            let (cond, then, els) = match *r.inst(last) {
                Inst::CondBr { cond, then, els } => (cond, then, els),
                // A branch whose condition turned out to be constant.
                Inst::Br { target } if has_one_pred(target) => {
                    block = target;
                    continue;
                }
                _ => break,
            };
            let leaves = |b: Block| match *r.block_insts(b) {
                [v] if has_one_pred(b) => match *r.inst(v) {
                    Inst::ExitDirect { pc } => Some(pc),
                    _ => None,
                },
                _ => None,
            };
            let (exit, target, next) = match (leaves(then), leaves(els)) {
                (Some(pc), None) => (then, pc, els),
                (None, Some(pc)) => (els, pc, then),
                _ => break,
            };
            if !has_one_pred(next) {
                break;
            }
            let at = sel.pos[last.index()];
            let eflags = match *r.inst(cond) {
                Inst::Cond { flags, .. }
                    if sel.kind[cond.index()] == Kind::Folded && sel.kind[flags.index()] == Kind::Eflags =>
                {
                    Some(flags)
                }
                _ => None,
            };
            out.exits.push(SideExit {
                block: exit,
                at,
                eflags,
            });
            reg_need = at;
            let in_eflags = matches!(open_flags, Some(Item { what: What::Flags { producer, .. }, .. })
                if eflags == Some(producer));
            if !in_eflags {
                flags_need = at;
            }
            if target <= r.inst_pc(last) {
                last_loop = at;
            }
            block = next;
        }
        out
    }

    /// The items that are pending at position `at`: written before it, not stored, and overwritten after it.
    pub(super) fn pending(&self, at: usize) -> impl Iterator<Item = &Item> {
        self.items.iter().filter(move |i| !i.kept && i.start < at && at < i.end)
    }

    /// For each value, the last position at which an item needs it (0 if none does).
    pub(super) fn needs(&self, sel: &Selection, n: usize) -> Vec<usize> {
        let mut needs = vec![0; n];
        for item in &self.items {
            for v in item.what.values().into_iter().flatten() {
                let need = &mut needs[sel.root(v).index()];
                *need = (*need).max(item.need);
            }
        }
        needs
    }

    /// Instructions saved by keeping `v` in its register from `from` on.
    pub(super) fn worth(&self, sel: &Selection, v: Value, from: usize) -> u32 {
        self.users(sel, v, from).map(|i| self.items[i].what.cost()).sum()
    }

    /// Keeps the writes that would need `v` at or after `from`, because its register is used for something else.
    pub(super) fn give_up(&mut self, sel: &Selection, v: Value, from: usize) {
        let users: Vec<usize> = self.users(sel, v, from).collect();
        for i in users {
            self.items[i].kept = true;
        }
    }

    fn users(&self, sel: &Selection, v: Value, from: usize) -> impl Iterator<Item = usize> {
        self.items
            .iter()
            .enumerate()
            .filter(move |(_, i)| {
                !i.kept && i.need >= from && i.what.values().into_iter().flatten().any(|x| sel.root(x) == v)
            })
            .map(|(k, _)| k)
    }

    /// Marks the instructions that need no code: deferred writes, and comparisons that only they used.
    pub(super) fn elided(&self, sel: &Selection, n: usize) -> Vec<bool> {
        let mut elided = vec![false; n];
        for item in self.items.iter().filter(|i| !i.kept) {
            elided[item.inst.index()] = true;
        }
        for item in self.items.iter().filter(|i| !i.kept) {
            if let What::Flags { producer, .. } = item.what
                && sel.kind[producer.index()] == Kind::Eflags
                && sel.users.of(producer).iter().all(|u| elided[u.index()])
            {
                elided[producer.index()] = true;
            }
        }
        elided
    }
}

fn index(reg: GuestReg) -> Option<u8> {
    match reg {
        GuestReg::X(n) => Some(n),
        GuestReg::Sp => Some(31),
        // Rarely written, and the stub accesses them in the context.
        GuestReg::Sys(_) => None,
    }
}

/// True if `v` has a location of its own or is a constant.
fn usable(sel: &Selection, v: Value) -> bool {
    matches!(sel.kind[v.index()], Kind::Const(_) | Kind::Reg | Kind::Alias(_))
}

fn flags_recipe(r: &Region, sel: &Selection, flags: Value) -> Option<What> {
    if let Kind::Const(nzcv) = sel.kind[flags.index()] {
        return Some(What::ConstFlags(nzcv as u8 & 0xF));
    }
    // An operand of the arithmetic instruction that computed these flags as well may have given its register to the
    // result, so the flags follow from the result and the other operand.
    let result = sel.flags_from[flags.index()];
    let (op, a, b) = match *r.inst(flags) {
        Inst::AddFlags { lhs, rhs } => match result {
            Some(sum) => {
                let Inst::Binary { op: BinaryOp::Add, .. } = r.inst(sum) else {
                    return None;
                };
                let other = if r.as_const(lhs).is_some() { lhs } else { rhs };
                (FlagsOp::AddResult, sum, Some(other))
            }
            None => (FlagsOp::Add, lhs, Some(rhs)),
        },
        Inst::SubFlags { lhs, rhs } => match result {
            Some(difference) => (FlagsOp::SubResult, difference, Some(rhs)),
            None => (FlagsOp::Sub, lhs, Some(rhs)),
        },
        Inst::LogicFlags { arg } => (FlagsOp::Logic, arg, None),
        _ => return None,
    };
    let fits = |v: Value| usable(sel, v) && matches!(r.ty(v), Type::I32 | Type::I64);
    (fits(a) && b.is_none_or(fits)).then_some(What::Flags {
        producer: flags,
        op,
        a,
        b,
    })
}
