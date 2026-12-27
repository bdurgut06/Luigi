//! Regions (the translation unit) and the builder that creates them.

use crate::inst::{Block, Inst, InstData, Value};
use crate::types::{
    AlignCheck, AtomicOp, BinaryOp, Cond, ExceptionKind, ExtOp, FenceKind, GuestReg, IntCC, Ordering, Type, UnaryOp,
    mask,
};

/// One translation unit: basic blocks of SSA instructions with a single entry (block 0) and one or more exits.
///
/// Instructions live in one arena; a [`Value`] is the index of the instruction that defines it. Blocks list their
/// instructions in order, and the last one is the block's terminator.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Region {
    /// Guest address of the first instruction.
    pub entry_pc: u64,
    /// True if the region can run at any page-aligned displacement. Its guest addresses (`entry_pc`, instruction
    /// PCs and the `pc` of exits) are then wrapping offsets from the start of the page that holds its entry, and
    /// [`Inst::GetPcPage`] gives the address of that page.
    pub relocatable: bool,
    insts: Vec<InstData>,
    /// Guest PC corresponding to each instruction in `insts`.
    inst_pcs: Vec<u64>,
    blocks: Vec<Vec<Value>>,
}

impl Region {
    pub fn new(entry_pc: u64) -> Region {
        Region {
            entry_pc,
            relocatable: false,
            // Enough for most blocks: growing step by step costs more than lifting them.
            insts: Vec::with_capacity(256),
            inst_pcs: Vec::with_capacity(256),
            blocks: vec![Vec::with_capacity(64)],
        }
    }

    /// The guest address that `pc` (an address stored in this region) stands for when the region's entry is at
    /// guest address `entry`.
    pub fn resolve_pc(&self, entry: u64, pc: u64) -> u64 {
        if self.relocatable {
            (entry & !0xFFF).wrapping_add(pc)
        } else {
            pc
        }
    }

    pub fn num_insts(&self) -> usize {
        self.insts.len()
    }

    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn blocks(&self) -> impl Iterator<Item = Block> + use<> {
        (0..self.blocks.len() as u32).map(Block)
    }

    /// Instructions of `block`, in order.
    pub fn block_insts(&self, block: Block) -> &[Value] {
        &self.blocks[block.index()]
    }

    /// Mutable instruction list of `block`, for passes that remove or reorder instructions.
    pub fn block_insts_mut(&mut self, block: Block) -> &mut Vec<Value> {
        &mut self.blocks[block.index()]
    }

    pub fn inst(&self, v: Value) -> &Inst {
        &self.insts[v.index()].inst
    }

    pub fn inst_mut(&mut self, v: Value) -> &mut Inst {
        &mut self.insts[v.index()].inst
    }

    pub fn data(&self, v: Value) -> &InstData {
        &self.insts[v.index()]
    }

    /// Result type of the instruction defining `v`.
    ///
    /// # Panics
    /// If that instruction has no result.
    pub fn ty(&self, v: Value) -> Type {
        self.insts[v.index()]
            .ty
            .unwrap_or_else(|| panic!("{v:?} has no result"))
    }

    /// Guest PC associated with instruction `v`.
    pub fn inst_pc(&self, v: Value) -> u64 {
        self.inst_pcs.get(v.index()).copied().unwrap_or(self.entry_pc)
    }

    /// Appends an instruction to the arena without placing it in a block.
    pub fn push_inst(&mut self, inst: Inst, ty: Option<Type>) -> Value {
        self.push_inst_at(inst, ty, self.entry_pc)
    }

    /// Appends an instruction to the arena with an explicit guest PC.
    pub fn push_inst_at(&mut self, inst: Inst, ty: Option<Type>, pc: u64) -> Value {
        let v = Value(self.insts.len() as u32);
        self.insts.push(InstData { inst, ty });
        self.inst_pcs.push(pc);
        v
    }

    pub fn add_block(&mut self) -> Block {
        // Growing from nothing would allocate several times for most blocks.
        self.blocks.push(Vec::with_capacity(32));
        Block(self.blocks.len() as u32 - 1)
    }

    /// The last instruction of `block`, if it is a terminator.
    pub fn terminator(&self, block: Block) -> Option<&Inst> {
        let last = *self.blocks[block.index()].last()?;
        let inst = self.inst(last);
        inst.is_terminator().then_some(inst)
    }

    /// Replaces every use of `from` with `to`.
    pub fn replace_uses(&mut self, from: Value, to: Value) {
        for data in &mut self.insts {
            data.inst.for_each_arg_mut(|v| {
                if *v == from {
                    *v = to;
                }
            });
        }
    }

    /// Number of uses of each value by instructions that are placed in a block.
    pub fn use_counts(&self) -> Vec<u32> {
        let mut counts = vec![0u32; self.insts.len()];
        for block in &self.blocks {
            for &v in block {
                self.inst(v).for_each_arg(|a| counts[a.index()] += 1);
            }
        }
        counts
    }

    /// If `v` is a constant, its value.
    pub fn as_const(&self, v: Value) -> Option<u128> {
        match self.inst(v) {
            Inst::Const { value } => Some(value.get()),
            _ => None,
        }
    }

    /// Number of instructions placed in blocks.
    pub fn len(&self) -> usize {
        self.blocks.iter().map(Vec::len).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Successors of `block` (empty if it has no terminator yet).
    pub fn successors(&self, block: Block) -> impl Iterator<Item = Block> + use<> {
        self.terminator(block).map(Inst::successors).into_iter().flatten()
    }

    /// Blocks reachable from the entry, in reverse postorder: the entry first, and every block after all of its
    /// predecessors (regions are acyclic).
    pub fn reverse_postorder(&self) -> Vec<Block> {
        if self.num_blocks() == 1 {
            return vec![Block::ENTRY];
        }
        let mut seen = vec![false; self.num_blocks()];
        let mut post = Vec::with_capacity(self.num_blocks());
        let mut stack = Vec::with_capacity(self.num_blocks());
        stack.push((Block::ENTRY, 0usize));
        seen[0] = true;
        while let Some(&mut (b, ref mut i)) = stack.last_mut() {
            if let Some(s) = self.successors(b).nth(*i) {
                *i += 1;
                if !seen[s.index()] {
                    seen[s.index()] = true;
                    stack.push((s, 0));
                }
            } else {
                post.push(b);
                stack.pop();
            }
        }
        post.reverse();
        post
    }

    /// Predecessors of each block, counting only edges from reachable blocks.
    pub fn predecessors(&self) -> Vec<Vec<Block>> {
        let mut preds = vec![Vec::new(); self.num_blocks()];
        for b in self.reverse_postorder() {
            for s in self.successors(b) {
                preds[s.index()].push(b);
            }
        }
        preds
    }
}

/// Appends instructions to a [`Region`]. Result types are inferred from the operands; [`crate::verify`] checks
/// that the operands make sense.
pub struct Builder {
    region: Region,
    current: Block,
    current_pc: u64,
}

impl Builder {
    pub fn new(entry_pc: u64) -> Builder {
        Builder {
            region: Region::new(entry_pc),
            current: Block::ENTRY,
            current_pc: entry_pc,
        }
    }

    /// A builder for a relocatable region ([`Region::relocatable`]) whose entry is `page_offset` bytes into a page.
    pub fn new_relocatable(page_offset: u64) -> Builder {
        let mut b = Builder::new(page_offset);
        b.region.relocatable = true;
        b
    }

    /// The `i64` guest address that `pc` stands for (see [`Region::resolve_pc`]).
    pub fn pc_value(&mut self, pc: u64) -> Value {
        let offset = self.i64(pc);
        if !self.region.relocatable {
            return offset;
        }
        let page = self.push_value(Inst::GetPcPage, Type::I64);
        self.add(page, offset)
    }

    /// Sets the guest PC recorded for subsequent emitted instructions.
    pub fn set_current_pc(&mut self, pc: u64) {
        self.current_pc = pc;
    }

    pub fn finish(self) -> Region {
        self.region
    }

    pub fn region(&self) -> &Region {
        &self.region
    }

    pub fn current_block(&self) -> Block {
        self.current
    }

    pub fn create_block(&mut self) -> Block {
        self.region.add_block()
    }

    pub fn switch_to(&mut self, block: Block) {
        self.current = block;
    }

    /// True once the current block ends in a terminator.
    pub fn is_terminated(&self) -> bool {
        self.region.terminator(self.current).is_some()
    }

    pub fn ty(&self, v: Value) -> Type {
        self.region.ty(v)
    }

    /// Appends `inst` with result type `ty` to the current block.
    pub fn push(&mut self, inst: Inst, ty: Option<Type>) -> Value {
        let v = self.region.push_inst_at(inst, ty, self.current_pc);
        self.region.blocks[self.current.index()].push(v);
        v
    }

    fn push_value(&mut self, inst: Inst, ty: Type) -> Value {
        self.push(inst, Some(ty))
    }

    fn push_void(&mut self, inst: Inst) {
        self.push(inst, None);
    }

    pub fn iconst(&mut self, ty: Type, value: u128) -> Value {
        self.push_value(
            Inst::Const {
                value: (value & ty.mask()).into(),
            },
            ty,
        )
    }

    pub fn i64(&mut self, value: u64) -> Value {
        self.iconst(Type::I64, value as u128)
    }

    pub fn i32(&mut self, value: u32) -> Value {
        self.iconst(Type::I32, value as u128)
    }

    pub fn bool(&mut self, value: bool) -> Value {
        self.iconst(Type::I1, value as u128)
    }

    /// A flags constant from a 4-bit NZCV value.
    pub fn flags_const(&mut self, nzcv: u8) -> Value {
        self.iconst(Type::Flags, nzcv as u128)
    }

    pub fn get_reg(&mut self, reg: GuestReg) -> Value {
        self.push_value(Inst::GetReg { reg }, Type::I64)
    }

    pub fn set_reg(&mut self, reg: GuestReg, value: Value) {
        self.push_void(Inst::SetReg { reg, value });
    }

    pub fn get_flags(&mut self) -> Value {
        self.push_value(Inst::GetFlags, Type::Flags)
    }

    pub fn set_flags(&mut self, flags: Value) {
        self.push_void(Inst::SetFlags { flags });
    }

    pub fn get_vreg_half(&mut self, reg: u8, hi: bool) -> Value {
        self.push_value(Inst::GetVregHalf { reg, hi }, Type::I64)
    }

    pub fn set_vreg_half(&mut self, reg: u8, hi: bool, value: Value) {
        self.push_void(Inst::SetVregHalf { reg, hi, value });
    }

    pub fn get_fpcr(&mut self) -> Value {
        self.push_value(Inst::GetFpcr, Type::I64)
    }

    pub fn set_fpcr(&mut self, value: Value) {
        self.push_void(Inst::SetFpcr { value });
    }

    pub fn get_fpsr(&mut self) -> Value {
        self.push_value(Inst::GetFpsr, Type::I64)
    }

    pub fn set_fpsr(&mut self, value: Value) {
        self.push_void(Inst::SetFpsr { value });
    }

    pub fn call_helper(&mut self, id: u16, imm: u32, arg0: Value, arg1: Value) -> Value {
        self.push_value(Inst::CallHelper { id, imm, arg0, arg1 }, Type::I64)
    }

    pub fn set_excl(&mut self, addr: Value, val_lo: Value, val_hi: Value, size: u8) {
        self.push_void(Inst::SetExcl {
            addr,
            val_lo,
            val_hi,
            size,
        });
    }

    pub fn sev(&mut self) {
        self.push_void(Inst::Sev);
    }

    pub fn check_align(&mut self, addr: Value, check: AlignCheck) {
        self.push_void(Inst::CheckAlign { addr, check });
    }

    pub fn clrex(&mut self) {
        self.push_void(Inst::Clrex);
    }

    pub fn store_excl(&mut self, addr: Value, val_lo: Value, val_hi: Value, size: u8, ord: Ordering) -> Value {
        self.push_value(
            Inst::StoreExcl {
                addr,
                val_lo,
                val_hi,
                size,
                ord,
            },
            Type::I32,
        )
    }

    pub fn atomic_rmw(&mut self, op: AtomicOp, addr: Value, value: Value, ord: Ordering) -> Value {
        let ty = self.ty(value);
        self.push_value(Inst::AtomicRmw { op, addr, value, ord }, ty)
    }

    pub fn cmpxchg(&mut self, addr: Value, expected: Value, desired: Value, ord: Ordering) -> Value {
        let ty = self.ty(expected);
        self.push_value(
            Inst::CmpXchg {
                addr,
                expected,
                desired,
                ord,
            },
            ty,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "CAS pair needs address, two expected, two desired, size, and ordering"
    )]
    pub fn cas_pair(
        &mut self,
        addr: Value,
        exp_lo: Value,
        exp_hi: Value,
        des_lo: Value,
        des_hi: Value,
        size: u8,
        ord: Ordering,
    ) -> Value {
        self.push_value(
            Inst::CasPair {
                addr,
                exp_lo,
                exp_hi,
                des_lo,
                des_hi,
                size,
                ord,
            },
            Type::I1,
        )
    }

    pub fn get_cas_old(&mut self, hi: bool) -> Value {
        self.push_value(Inst::GetCasOld { hi }, Type::I64)
    }

    pub fn unary(&mut self, op: UnaryOp, arg: Value) -> Value {
        let ty = self.ty(arg);
        self.push_value(Inst::Unary { op, arg }, ty)
    }

    pub fn binary(&mut self, op: BinaryOp, lhs: Value, rhs: Value) -> Value {
        let ty = self.ty(lhs);
        self.push_value(Inst::Binary { op, lhs, rhs }, ty)
    }

    pub fn add(&mut self, lhs: Value, rhs: Value) -> Value {
        self.binary(BinaryOp::Add, lhs, rhs)
    }

    pub fn sub(&mut self, lhs: Value, rhs: Value) -> Value {
        self.binary(BinaryOp::Sub, lhs, rhs)
    }

    pub fn and(&mut self, lhs: Value, rhs: Value) -> Value {
        self.binary(BinaryOp::And, lhs, rhs)
    }

    pub fn or(&mut self, lhs: Value, rhs: Value) -> Value {
        self.binary(BinaryOp::Or, lhs, rhs)
    }

    pub fn xor(&mut self, lhs: Value, rhs: Value) -> Value {
        self.binary(BinaryOp::Xor, lhs, rhs)
    }

    pub fn shl(&mut self, lhs: Value, rhs: Value) -> Value {
        self.binary(BinaryOp::Shl, lhs, rhs)
    }

    pub fn icmp(&mut self, cc: IntCC, lhs: Value, rhs: Value) -> Value {
        self.push_value(Inst::Icmp { cc, lhs, rhs }, Type::I1)
    }

    /// Extends or truncates `arg` to `ty`; returns `arg` itself if it already has that type.
    pub fn ext(&mut self, op: ExtOp, arg: Value, ty: Type) -> Value {
        if self.ty(arg) == ty {
            return arg;
        }
        self.push_value(Inst::Ext { op, arg }, ty)
    }

    pub fn zext(&mut self, arg: Value, ty: Type) -> Value {
        self.ext(ExtOp::Zext, arg, ty)
    }

    pub fn sext(&mut self, arg: Value, ty: Type) -> Value {
        self.ext(ExtOp::Sext, arg, ty)
    }

    pub fn trunc(&mut self, arg: Value, ty: Type) -> Value {
        self.ext(ExtOp::Trunc, arg, ty)
    }

    pub fn extract(&mut self, arg: Value, lsb: u8, width: u8, signed: bool) -> Value {
        let ty = self.ty(arg);
        self.push_value(
            Inst::Extract {
                arg,
                lsb,
                width,
                signed,
            },
            ty,
        )
    }

    pub fn deposit(&mut self, dst: Value, src: Value, lsb: u8, width: u8) -> Value {
        let ty = self.ty(dst);
        self.push_value(Inst::Deposit { dst, src, lsb, width }, ty)
    }

    pub fn select(&mut self, cond: Value, then: Value, els: Value) -> Value {
        let ty = self.ty(then);
        self.push_value(Inst::Select { cond, then, els }, ty)
    }

    pub fn adc(&mut self, lhs: Value, rhs: Value, carry: Value) -> Value {
        let ty = self.ty(lhs);
        self.push_value(Inst::Adc { lhs, rhs, carry }, ty)
    }

    pub fn sbc(&mut self, lhs: Value, rhs: Value, carry: Value) -> Value {
        let ty = self.ty(lhs);
        self.push_value(Inst::Sbc { lhs, rhs, carry }, ty)
    }

    pub fn add_flags(&mut self, lhs: Value, rhs: Value) -> Value {
        self.push_value(Inst::AddFlags { lhs, rhs }, Type::Flags)
    }

    pub fn sub_flags(&mut self, lhs: Value, rhs: Value) -> Value {
        self.push_value(Inst::SubFlags { lhs, rhs }, Type::Flags)
    }

    pub fn adc_flags(&mut self, lhs: Value, rhs: Value, carry: Value) -> Value {
        self.push_value(Inst::AdcFlags { lhs, rhs, carry }, Type::Flags)
    }

    pub fn sbc_flags(&mut self, lhs: Value, rhs: Value, carry: Value) -> Value {
        self.push_value(Inst::SbcFlags { lhs, rhs, carry }, Type::Flags)
    }

    pub fn logic_flags(&mut self, arg: Value) -> Value {
        self.push_value(Inst::LogicFlags { arg }, Type::Flags)
    }

    pub fn cond(&mut self, flags: Value, cc: Cond) -> Value {
        self.push_value(Inst::Cond { flags, cc }, Type::I1)
    }

    pub fn flags_pack(&mut self, flags: Value) -> Value {
        self.push_value(Inst::FlagsPack { flags }, Type::I64)
    }

    pub fn flags_unpack(&mut self, arg: Value) -> Value {
        self.push_value(Inst::FlagsUnpack { arg }, Type::Flags)
    }

    pub fn load(&mut self, ty: Type, addr: Value, ord: Ordering) -> Value {
        self.push_value(
            Inst::Load {
                addr,
                ord,
                unpriv: false,
            },
            ty,
        )
    }

    pub fn load_unpriv(&mut self, ty: Type, addr: Value) -> Value {
        self.push_value(
            Inst::Load {
                addr,
                ord: Ordering::Plain,
                unpriv: true,
            },
            ty,
        )
    }

    pub fn store(&mut self, addr: Value, value: Value, ord: Ordering) {
        self.push_void(Inst::Store {
            addr,
            value,
            ord,
            unpriv: false,
        });
    }

    pub fn store_unpriv(&mut self, addr: Value, value: Value) {
        self.push_void(Inst::Store {
            addr,
            value,
            ord: Ordering::Plain,
            unpriv: true,
        });
    }

    pub fn fence(&mut self, kind: FenceKind) {
        self.push_void(Inst::Fence { kind });
    }

    pub fn br(&mut self, target: Block) {
        self.push_void(Inst::Br { target });
    }

    pub fn cond_br(&mut self, cond: Value, then: Block, els: Block) {
        self.push_void(Inst::CondBr { cond, then, els });
    }

    pub fn exit_direct(&mut self, pc: u64) {
        self.push_void(Inst::ExitDirect { pc });
    }

    pub fn exit_indirect(&mut self, target: Value) {
        self.push_void(Inst::ExitIndirect { target });
    }

    pub fn exit_exception(&mut self, kind: ExceptionKind, pc: u64, imm: u32) {
        self.push_void(Inst::ExitException { kind, pc, imm });
    }

    /// `mask(bits)` as a constant of type `ty`.
    pub fn mask_const(&mut self, ty: Type, bits: u32) -> Value {
        self.iconst(ty, mask(bits))
    }
}
