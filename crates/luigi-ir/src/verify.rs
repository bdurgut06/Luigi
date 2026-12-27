//! IR verifier: structure, types, SSA dominance and acyclicity.

use core::fmt;

use crate::inst::{Block, Inst, Value};
use crate::region::Region;
use crate::types::{AlignCheck, BinaryOp, ExtOp, Type, UnaryOp};

/// A verifier finding.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct VerifyError {
    pub block: Option<Block>,
    pub value: Option<Value>,
    pub message: String,
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(b) = self.block {
            write!(f, "b{}: ", b.0)?;
        }
        if let Some(v) = self.value {
            write!(f, "inst {}: ", v.0)?;
        }
        f.write_str(&self.message)
    }
}

impl std::error::Error for VerifyError {}

/// Checks that `region` is well formed:
///
/// - every block is non-empty and ends in its only terminator, and branch targets exist;
/// - every instruction is placed at most once, and its operands are results of placed instructions;
/// - operand and result types match each instruction's rules;
/// - every use is dominated by its definition (in reachable blocks);
/// - the control-flow graph is acyclic (guest loops leave the region and come back through chaining).
pub fn verify(region: &Region) -> Result<(), VerifyError> {
    let mut v = Verifier {
        region,
        placed: vec![None; region.num_insts()],
    };
    v.structure()?;
    v.types()?;
    v.cfg_and_dominance()
}

struct Verifier<'a> {
    region: &'a Region,
    /// Block and position of each placed instruction.
    placed: Vec<Option<(Block, usize)>>,
}

fn err(block: Block, value: Option<Value>, message: impl Into<String>) -> VerifyError {
    VerifyError {
        block: Some(block),
        value,
        message: message.into(),
    }
}

impl Verifier<'_> {
    fn structure(&mut self) -> Result<(), VerifyError> {
        let r = self.region;
        for b in r.blocks() {
            let insts = r.block_insts(b);
            let Some(&last) = insts.last() else {
                return Err(err(b, None, "empty block"));
            };
            for (i, &v) in insts.iter().enumerate() {
                if v.index() >= r.num_insts() {
                    return Err(err(b, Some(v), "instruction out of range"));
                }
                if self.placed[v.index()].is_some() {
                    return Err(err(b, Some(v), "instruction placed twice"));
                }
                self.placed[v.index()] = Some((b, i));
                let inst = r.inst(v);
                if inst.is_terminator() != (v == last) {
                    return Err(err(b, Some(v), "terminator must be the last instruction, and only it"));
                }
                for s in inst.successors() {
                    if s.index() >= r.num_blocks() {
                        return Err(err(b, Some(v), format!("branch to missing block b{}", s.0)));
                    }
                }
            }
        }
        Ok(())
    }

    fn types(&self) -> Result<(), VerifyError> {
        let r = self.region;
        for b in r.blocks() {
            for &v in r.block_insts(b) {
                let mut bad_arg = None;
                r.inst(v).for_each_arg(|a| {
                    let ok = a.index() < r.num_insts() && self.placed[a.index()].is_some() && r.data(a).ty.is_some();
                    if !ok && bad_arg.is_none() {
                        bad_arg = Some(a);
                    }
                });
                if let Some(a) = bad_arg {
                    return Err(err(b, Some(v), format!("operand {} is not a placed value", a.0)));
                }
                check_types(r, v).map_err(|m| err(b, Some(v), m))?;
            }
        }
        Ok(())
    }

    fn cfg_and_dominance(&self) -> Result<(), VerifyError> {
        let r = self.region;
        let n = r.num_blocks();
        let succs: Vec<Vec<Block>> = r.blocks().map(|b| r.successors(b).collect()).collect();

        // Topological order of reachable blocks (DFS post-order, reversed); a back edge means a cycle.
        #[derive(Clone, Copy, PartialEq)]
        enum Mark {
            New,
            Active,
            Done,
        }
        let mut mark = vec![Mark::New; n];
        let mut post = Vec::with_capacity(n);
        let mut stack = vec![(Block::ENTRY, 0usize)];
        mark[0] = Mark::Active;
        while let Some(&mut (b, ref mut i)) = stack.last_mut() {
            if let Some(&s) = succs[b.index()].get(*i) {
                *i += 1;
                match mark[s.index()] {
                    Mark::New => {
                        mark[s.index()] = Mark::Active;
                        stack.push((s, 0));
                    }
                    Mark::Active => return Err(err(b, None, format!("cycle through b{}", s.0))),
                    Mark::Done => {}
                }
            } else {
                mark[b.index()] = Mark::Done;
                post.push(b);
                stack.pop();
            }
        }
        let reachable: Vec<bool> = mark.iter().map(|&m| m == Mark::Done).collect();

        // Dominator sets in topological order: dom(b) = {b} ∪ ⋂ dom(pred).
        let mut preds = vec![Vec::new(); n];
        for b in r.blocks() {
            if reachable[b.index()] {
                for &s in &succs[b.index()] {
                    preds[s.index()].push(b);
                }
            }
        }
        let mut dom: Vec<Vec<bool>> = vec![vec![false; n]; n];
        for &b in post.iter().rev() {
            let mut set = vec![b != Block::ENTRY; n];
            for &p in &preds[b.index()] {
                for (x, d) in set.iter_mut().zip(&dom[p.index()]) {
                    *x &= *d;
                }
            }
            if b == Block::ENTRY {
                set.iter_mut().for_each(|x| *x = false);
            }
            set[b.index()] = true;
            dom[b.index()] = set;
        }

        for b in r.blocks().filter(|b| reachable[b.index()]) {
            for (pos, &v) in r.block_insts(b).iter().enumerate() {
                let mut failure = None;
                r.inst(v).for_each_arg(|a| {
                    let (db, dpos) = self.placed[a.index()].expect("checked in types()");
                    let ok = if db == b {
                        dpos < pos
                    } else {
                        dom[b.index()][db.index()]
                    };
                    if !ok && failure.is_none() {
                        failure = Some(a);
                    }
                });
                if let Some(a) = failure {
                    return Err(err(
                        b,
                        Some(v),
                        format!("use of {} is not dominated by its definition", a.0),
                    ));
                }
            }
        }
        Ok(())
    }
}

fn check_types(r: &Region, v: Value) -> Result<(), String> {
    let ty = |x: Value| r.ty(x);
    let result = r.data(v).ty;
    let expect_result = |want: Option<Type>| {
        if result == want {
            Ok(())
        } else {
            Err(format!("result type {result:?}, expected {want:?}"))
        }
    };
    let int_flags_operand = |x: Value| -> Result<(), String> {
        match ty(x) {
            Type::I32 | Type::I64 => Ok(()),
            t => Err(format!("flags operations take i32 or i64, not {t}")),
        }
    };
    let same = |a: Value, b: Value| -> Result<Type, String> {
        if ty(a) == ty(b) {
            Ok(ty(a))
        } else {
            Err(format!("operand types differ: {} vs {}", ty(a), ty(b)))
        }
    };
    let is_i1 = |x: Value| {
        if ty(x) == Type::I1 {
            Ok(())
        } else {
            Err(format!("expected i1, got {}", ty(x)))
        }
    };
    let is_i64 = |x: Value| {
        if ty(x) == Type::I64 {
            Ok(())
        } else {
            Err(format!("expected i64, got {}", ty(x)))
        }
    };
    let memory_type = |t: Type| {
        if t.is_int() && t != Type::I1 {
            Ok(())
        } else {
            Err(format!("cannot load or store {t}"))
        }
    };

    match *r.inst(v) {
        Inst::Const { value } => {
            let value = value.get();
            let t = result.ok_or("const without type")?;
            if !(t.is_int() || t == Type::Flags) {
                return Err(format!("const of type {t}"));
            }
            if value & !t.mask() != 0 {
                return Err("const out of range for its type".into());
            }
            Ok(())
        }
        Inst::GetReg { .. } => expect_result(Some(Type::I64)),
        Inst::SetReg { value, .. } => {
            is_i64(value)?;
            expect_result(None)
        }
        Inst::GetFlags => expect_result(Some(Type::Flags)),
        Inst::SetFlags { flags } => {
            if ty(flags) != Type::Flags {
                return Err("set_flags takes flags".into());
            }
            expect_result(None)
        }
        Inst::GetVregHalf { reg, .. } => {
            if reg >= 32 {
                return Err(format!("invalid vector register v{reg}"));
            }
            expect_result(Some(Type::I64))
        }
        Inst::SetVregHalf { reg, value, .. } => {
            if reg >= 32 {
                return Err(format!("invalid vector register v{reg}"));
            }
            is_i64(value)?;
            expect_result(None)
        }
        Inst::GetPcPage if !r.relocatable => Err("get_pc_page in a region that is not relocatable".into()),
        Inst::GetPcPage | Inst::GetFpcr | Inst::GetFpsr | Inst::GetCasOld { .. } => expect_result(Some(Type::I64)),
        Inst::SetFpcr { value } | Inst::SetFpsr { value } => {
            is_i64(value)?;
            expect_result(None)
        }
        Inst::CallHelper { arg0, arg1, .. } => {
            is_i64(arg0)?;
            is_i64(arg1)?;
            expect_result(Some(Type::I64))
        }
        Inst::SetExcl {
            addr,
            val_lo,
            val_hi,
            size,
        } => {
            is_i64(addr)?;
            is_i64(val_lo)?;
            is_i64(val_hi)?;
            if !matches!(size, 1 | 2 | 4 | 8 | 16) {
                return Err(format!("invalid exclusive size {size}"));
            }
            expect_result(None)
        }
        Inst::Clrex | Inst::Sev => expect_result(None),
        Inst::CheckAlign { addr, check } => {
            is_i64(addr)?;
            if let AlignCheck::Data { size, .. } = check
                && !matches!(size, 2 | 4 | 8 | 16)
            {
                return Err(format!("invalid alignment {size}"));
            }
            expect_result(None)
        }
        Inst::StoreExcl {
            addr,
            val_lo,
            val_hi,
            size,
            ..
        } => {
            is_i64(addr)?;
            is_i64(val_lo)?;
            is_i64(val_hi)?;
            if !matches!(size, 1 | 2 | 4 | 8 | 16) {
                return Err(format!("invalid exclusive size {size}"));
            }
            expect_result(Some(Type::I32))
        }
        Inst::AtomicRmw { addr, value, .. } => {
            is_i64(addr)?;
            let t = ty(value);
            if !matches!(t, Type::I8 | Type::I16 | Type::I32 | Type::I64) {
                return Err(format!("atomic_rmw on {t}"));
            }
            expect_result(Some(t))
        }
        Inst::CmpXchg {
            addr,
            expected,
            desired,
            ..
        } => {
            is_i64(addr)?;
            let t = same(expected, desired)?;
            if !matches!(t, Type::I8 | Type::I16 | Type::I32 | Type::I64) {
                return Err(format!("cmpxchg on {t}"));
            }
            expect_result(Some(t))
        }
        Inst::CasPair {
            addr,
            exp_lo,
            exp_hi,
            des_lo,
            des_hi,
            size,
            ..
        } => {
            is_i64(addr)?;
            is_i64(exp_lo)?;
            is_i64(exp_hi)?;
            is_i64(des_lo)?;
            is_i64(des_hi)?;
            if !matches!(size, 8 | 16) {
                return Err(format!("invalid cas_pair size {size}"));
            }
            expect_result(Some(Type::I1))
        }
        Inst::Unary { op, arg } => {
            let t = ty(arg);
            if !t.is_int() {
                return Err(format!("{op} on {t}"));
            }
            if op == UnaryOp::Bswap && !matches!(t, Type::I16 | Type::I32 | Type::I64) {
                return Err(format!("bswap on {t}"));
            }
            expect_result(Some(t))
        }
        Inst::Binary { op, lhs, rhs } => {
            let t = same(lhs, rhs)?;
            if !t.is_int() {
                return Err(format!("{op} on {t}"));
            }
            if matches!(op, BinaryOp::Umulh | BinaryOp::Smulh) && t.bits() > 64 {
                return Err(format!("{op} on {t}"));
            }
            expect_result(Some(t))
        }
        Inst::Icmp { lhs, rhs, .. } => {
            let t = same(lhs, rhs)?;
            if !t.is_int() {
                return Err(format!("icmp on {t}"));
            }
            expect_result(Some(Type::I1))
        }
        Inst::Ext { op, arg } => {
            let (from, to) = (ty(arg), result.ok_or("ext without type")?);
            if !from.is_int() || !to.is_int() {
                return Err(format!("{op} from {from} to {to}"));
            }
            let ok = match op {
                ExtOp::Zext | ExtOp::Sext => to.bits() > from.bits(),
                ExtOp::Trunc => to.bits() < from.bits(),
            };
            if ok {
                Ok(())
            } else {
                Err(format!("{op} from {from} to {to}"))
            }
        }
        Inst::Extract { arg, lsb, width, .. } => {
            let t = ty(arg);
            if !t.is_int() || width == 0 || lsb as u32 + width as u32 > t.bits() {
                return Err(format!("extract [{lsb}, +{width}) of {t}"));
            }
            expect_result(Some(t))
        }
        Inst::Deposit { dst, src, lsb, width } => {
            let t = same(dst, src)?;
            if !t.is_int() || width == 0 || lsb as u32 + width as u32 > t.bits() {
                return Err(format!("deposit [{lsb}, +{width}) into {t}"));
            }
            expect_result(Some(t))
        }
        Inst::Select { cond, then, els } => {
            is_i1(cond)?;
            let t = same(then, els)?;
            expect_result(Some(t))
        }
        Inst::Adc { lhs, rhs, carry } | Inst::Sbc { lhs, rhs, carry } => {
            let t = same(lhs, rhs)?;
            int_flags_operand(lhs)?;
            is_i1(carry)?;
            expect_result(Some(t))
        }
        Inst::AddFlags { lhs, rhs } | Inst::SubFlags { lhs, rhs } => {
            same(lhs, rhs)?;
            int_flags_operand(lhs)?;
            expect_result(Some(Type::Flags))
        }
        Inst::AdcFlags { lhs, rhs, carry } | Inst::SbcFlags { lhs, rhs, carry } => {
            same(lhs, rhs)?;
            int_flags_operand(lhs)?;
            is_i1(carry)?;
            expect_result(Some(Type::Flags))
        }
        Inst::LogicFlags { arg } => {
            int_flags_operand(arg)?;
            expect_result(Some(Type::Flags))
        }
        Inst::Cond { flags, .. } => {
            if ty(flags) != Type::Flags {
                return Err("cond takes flags".into());
            }
            expect_result(Some(Type::I1))
        }
        Inst::FlagsPack { flags } => {
            if ty(flags) != Type::Flags {
                return Err("flags_pack takes flags".into());
            }
            expect_result(Some(Type::I64))
        }
        Inst::FlagsUnpack { arg } => {
            is_i64(arg)?;
            expect_result(Some(Type::Flags))
        }
        Inst::Load { addr, .. } => {
            is_i64(addr)?;
            memory_type(result.ok_or("load without type")?)
        }
        Inst::Store { addr, value, .. } => {
            is_i64(addr)?;
            memory_type(ty(value))?;
            expect_result(None)
        }
        Inst::Fence { .. } | Inst::Br { .. } | Inst::ExitDirect { .. } | Inst::ExitException { .. } => {
            expect_result(None)
        }
        Inst::CondBr { cond, .. } => {
            is_i1(cond)?;
            expect_result(None)
        }
        Inst::ExitIndirect { target } => {
            is_i64(target)?;
            expect_result(None)
        }
    }
}
