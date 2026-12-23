//! Code generation: Luigi IR region → x86-64 machine code (tier v3: BMI1/BMI2/LZCNT).
//!
//! Three steps:
//!
//! 1. **Selection** ([`Selection`]) decides how each value is produced: as an immediate, folded into its single
//!    user (address arithmetic → `[base + index*scale + disp]`; a condition → `jcc`/`cmovcc` at its branch or
//!    select), as x86 EFLAGS only (a flags producer whose consumers are all `set_flags`/`cond` right behind it),
//!    or in a register.
//! 2. **Register allocation**: linear scan over the region in reverse postorder. Regions are acyclic and values
//!    dominate their uses, so one location per value for its whole interval is enough. When registers run out,
//!    the interval that ends last goes to a spill slot.
//! 3. **Emission**, one instruction at a time, with the scratch registers from [`crate::abi`].
//!
//! Registers holding a value narrower than 64 bits keep it zero-extended.

use luigi_ir::{
    AtomicOp, BinaryOp, Block, Cond, ExceptionKind, ExtOp, FenceKind, Inst, IntCC, Ordering, Region, Type, UnaryOp,
    Value, mask,
};

use crate::abi::{self, ctx, exit};
use crate::asm::{Alu, Asm, Cc, Label, Mem, Reg, Rm, ShiftOp, ShiftX, Size, Unary};

mod simd;

/// Software interrupt vector emitted by `LDTR`/`STTR` inline soft-TLB misses (ring-0 only, `DPL=0`).
pub const SOFT_TLB_INT: u8 = 0x80;
/// Software interrupt vector emitted by the EL0 helper trampoline (ring-3 callable, `DPL=3`).
pub const HELPER_INT: u8 = 0x81;
/// Reserved spill slots used as internal codegen scratch for atomics (never allocated to SSA values).
const SCRATCH_SLOT_RBX: u32 = (abi::FRAME_SLOTS - 3) as u32;
pub const SCRATCH_SLOT_VA: u32 = (abi::FRAME_SLOTS - 2) as u32;
const SCRATCH_SLOT_VAL: u32 = (abi::FRAME_SLOTS - 1) as u32;

/// Guest memory addressing mode.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MemMode {
    /// Hosted mode (M2): guest addresses truncated to 32 bits inside a 4 GiB reservation.
    Hosted32,
    /// KVM with MMU disabled: 64-bit `gs:[ea]` with fault recovery metadata.
    Flat64,
    /// KVM EL1 with MMU enabled (TTBR1 view): reserves `r14` for `KERNEL_GS_BASE`, emits `lea rcx, [ea + r14]`,
    /// inline soft-TLB for `LDTR`/`STTR`.
    KernelView,
    /// KVM EL0 with MMU enabled (TTBR0 view): reserves `r14` for `USER_TBI_MASK`, emits mask + `btc 47` +
    /// `- 2^47`, with `GS.base = WINDOW_SIZE`.
    UserView { tbi: bool },
}

/// Host CPU features beyond the x86-64-v3 baseline that generated code may use.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HostFeatures {
    pub aes: bool,
    pub pclmulqdq: bool,
    pub sha: bool,
}

impl HostFeatures {
    /// Only the baseline: crypto instructions go through the `luigi-helpers` routines.
    pub const NONE: HostFeatures = HostFeatures {
        aes: false,
        pclmulqdq: false,
        sha: false,
    };

    /// The features of the CPU this process runs on, which also runs the generated code.
    pub fn detect() -> HostFeatures {
        HostFeatures {
            aes: std::arch::is_x86_feature_detected!("aes"),
            pclmulqdq: std::arch::is_x86_feature_detected!("pclmulqdq"),
            sha: std::arch::is_x86_feature_detected!("sha"),
        }
    }
}

/// Backend options.
#[derive(Clone, Debug)]
pub struct Config {
    pub mem_mode: MemMode,
    /// Number of allocatable registers to use (at most 10; at most 9 in [`MemMode::UserView`]).
    pub max_regs: usize,
    pub host: HostFeatures,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            mem_mode: MemMode::Hosted32,
            max_regs: ALLOCATABLE.len(),
            host: HostFeatures::detect(),
        }
    }
}

/// Recovery metadata for one guest memory access instruction in [`Compiled::code`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FaultSite {
    /// Offset of the faulting instruction (or the pushed RIP right after `int 0x80` for soft-TLB misses).
    pub rip_offset: usize,
    /// Offset of the next instruction to resume at after slow-path / MMIO completion.
    pub next_rip_offset: usize,
    /// Guest arm64 PC of the load/store instruction.
    pub guest_pc: u64,
    pub disp: i32,
    pub imm_val: i32,
    /// x86 register index `0..15`, or `0xFF` for none.
    pub base_reg: u8,
    /// x86 register index `0..15`, or `0xFF` for none.
    pub index_reg: u8,
    pub scale: u8,
    /// x86 register index `0..15` (load dest or store src), or `0xFF` for immediate store.
    pub val_reg: u8,
    /// Access width in bytes: `1`, `2`, `4`, or `8`; `16` only for the atomic pair operation `CMPXCHG16B`.
    pub size: u8,
    pub is_write: bool,
    pub sign_extend: bool,
    pub va_in_rdx: bool,
    pub pair_va_in_slot: bool,
    pub unpriv: bool,
    pub is_imm: bool,
    pub atomic_op: u8,
    pub aux_reg: u8,
}

/// Generated code for one region.
#[derive(Clone, Debug)]
pub struct Compiled {
    /// Position-independent machine code; the region's entry is offset 0.
    pub code: Vec<u8>,
    /// Direct exits: offset of each patchable `rel32` and the guest PC it leads to.
    pub chain_sites: Vec<(usize, u64)>,
    /// Fault recovery sites for guest memory accesses (empty in [`MemMode::Hosted32`]).
    pub fault_sites: Vec<FaultSite>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum CodegenError {
    /// The region uses an instruction or type the backend does not handle yet.
    Unsupported(String),
    /// More values had to be spilled than the frame holds; translate a smaller region.
    TooManySpills,
}

impl std::fmt::Display for CodegenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CodegenError::Unsupported(what) => write!(f, "unsupported: {what}"),
            CodegenError::TooManySpills => f.write_str("too many spills"),
        }
    }
}

impl std::error::Error for CodegenError {}

/// Allocatable registers, in allocation order. `r15` (context), `rsp` (frame) and the scratch registers `rax`,
/// `rcx`, `rdx`, `r11` are never allocated.
pub const ALLOCATABLE: [Reg; 10] = [
    Reg::RBX,
    Reg::RSI,
    Reg::RDI,
    Reg::R8,
    Reg::R9,
    Reg::R10,
    Reg::R12,
    Reg::R13,
    Reg::R14,
    Reg::RBP,
];

/// Destination scratch for spilled results.
const DST: Reg = Reg::R11;
const CTX: Reg = Reg::R15;

/// Compiles `region`, which must pass [`luigi_ir::verify`].
pub fn compile(region: &Region, cfg: &Config) -> Result<Compiled, CodegenError> {
    compile_owned(region.clone(), cfg)
}

/// Like [`compile`], for a caller that does not need the region afterwards.
pub fn compile_owned(mut region: Region, cfg: &Config) -> Result<Compiled, CodegenError> {
    schedule_flags(&mut region);
    let sel = Selection::new(&region, cfg)?;
    let alloc = allocate(&region, &sel, cfg)?;
    Emitter::new(&region, &sel, &alloc, cfg).emit()
}

// ---- Flags scheduling ----------------------------------------------------------------------------------

const fn is_flags_producer(inst: &Inst) -> bool {
    matches!(
        inst,
        Inst::AddFlags { .. }
            | Inst::SubFlags { .. }
            | Inst::AdcFlags { .. }
            | Inst::SbcFlags { .. }
            | Inst::LogicFlags { .. }
    )
}

/// Moves each `set_flags P` and `cond P` up to just behind its producer `P` (same block), so they can read the
/// x86 flags `P` leaves behind. `set_flags` does not move across `get_flags`, `set_flags`, a possible fault or
/// the terminator.
fn schedule_flags(region: &mut Region) {
    // `(i, is not set_flags, j)`: instruction `j` of the block moves to just behind `i`, and set_flags go first.
    let mut moves: Vec<(usize, bool, usize)> = Vec::new();
    for b in region.blocks() {
        moves.clear();
        let insts = region.block_insts(b);
        for (j, &v) in insts.iter().enumerate() {
            let (producer, is_set) = match region.inst(v) {
                Inst::SetFlags { flags } => (*flags, true),
                Inst::Cond { flags, .. } => (*flags, false),
                _ => continue,
            };
            if !is_flags_producer(region.inst(producer)) {
                continue;
            }
            let Some(i) = insts[..j].iter().rposition(|&x| x == producer) else {
                continue;
            };
            let blocked = is_set
                && insts[i + 1..j].iter().any(|&x| {
                    let inst = region.inst(x);
                    matches!(inst, Inst::GetFlags | Inst::SetFlags { .. }) || inst.may_fault()
                });
            if !blocked {
                moves.push((i, !is_set, j));
            }
        }
        if moves.is_empty() {
            continue;
        }
        moves.sort_unstable();
        let mut order = Vec::with_capacity(insts.len());
        let mut next = moves.iter().peekable();
        for (i, &v) in insts.iter().enumerate() {
            if moves.iter().any(|&(_, _, j)| j == i) {
                continue;
            }
            order.push(v);
            while let Some(&(_, _, j)) = next.next_if(|m| m.0 == i) {
                order.push(insts[j]);
            }
        }
        *region.block_insts_mut(b) = order;
    }
}

// ---- Selection ---------------------------------------------------------------------------------------------

/// How the C flag relates to x86 CF after a flags producer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Polarity {
    /// C = CF (addition).
    Add,
    /// C = !CF (subtraction: arm64 C means "no borrow").
    Sub,
    /// C = V = 0 (logical results).
    Logic,
}

fn polarity(inst: &Inst) -> Polarity {
    match inst {
        Inst::AddFlags { .. } | Inst::AdcFlags { .. } => Polarity::Add,
        Inst::SubFlags { .. } | Inst::SbcFlags { .. } => Polarity::Sub,
        _ => Polarity::Logic,
    }
}

/// The x86 condition for arm64 condition `cc` after a producer of the given polarity, if there is one.
fn eflags_cc(p: Polarity, cc: Cond) -> Option<Cc> {
    Some(match (cc, p) {
        (Cond::Eq, _) => Cc::E,
        (Cond::Ne, _) => Cc::Ne,
        (Cond::Mi, _) => Cc::S,
        (Cond::Pl, _) => Cc::Ns,
        (Cond::Cs, Polarity::Sub) => Cc::Ae,
        (Cond::Cc, Polarity::Sub) => Cc::B,
        (Cond::Cs, Polarity::Add) => Cc::B,
        (Cond::Cc, Polarity::Add) => Cc::Ae,
        (Cond::Vs, Polarity::Add | Polarity::Sub) => Cc::O,
        (Cond::Vc, Polarity::Add | Polarity::Sub) => Cc::No,
        (Cond::Hi, Polarity::Sub) => Cc::A,
        (Cond::Ls, Polarity::Sub) => Cc::Be,
        (Cond::Ge, Polarity::Add | Polarity::Sub) => Cc::Ge,
        (Cond::Lt, Polarity::Add | Polarity::Sub) => Cc::L,
        (Cond::Ge, Polarity::Logic) => Cc::Ns,
        (Cond::Lt, Polarity::Logic) => Cc::S,
        (Cond::Gt, _) => Cc::G,
        (Cond::Le, _) => Cc::Le,
        _ => return None,
    })
}

fn icmp_cc(cc: IntCC) -> Cc {
    match cc {
        IntCC::Eq => Cc::E,
        IntCC::Ne => Cc::Ne,
        IntCC::Ult => Cc::B,
        IntCC::Ule => Cc::Be,
        IntCC::Ugt => Cc::A,
        IntCC::Uge => Cc::Ae,
        IntCC::Slt => Cc::L,
        IntCC::Sle => Cc::Le,
        IntCC::Sgt => Cc::G,
        IntCC::Sge => Cc::Ge,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// Not placed in a reachable block, or has no result.
    None,
    /// An immediate.
    Const(u64),
    /// Emitted as part of its only user.
    Folded,
    /// A flags producer that only leaves its result in EFLAGS.
    Eflags,
    /// Lives in a register or spill slot.
    Reg,
}

/// A folded address: `base + index * scale + disp`.
#[derive(Clone, Copy, Debug)]
struct Addr {
    base: Option<Value>,
    index: Option<(Value, u8)>,
    disp: i64,
}

/// The instructions that use each value, in order and once per operand.
struct Users {
    list: Vec<Value>,
    /// The users of value `v` are `list[start[v]..start[v + 1]]`.
    start: Vec<u32>,
}

impl Users {
    fn new(r: &Region, linear: &[Value]) -> Users {
        let mut start = vec![0u32; r.num_insts() + 1];
        for &v in linear {
            r.inst(v).for_each_arg(|a| start[a.index()] += 1);
        }
        // Turn the counts into the end of each range; filling the ranges from the back makes them the starts.
        let mut total = 0;
        for s in &mut start {
            total += *s;
            *s = total;
        }
        let mut list = vec![Value(0); total as usize];
        for &v in linear.iter().rev() {
            r.inst(v).for_each_arg(|a| {
                start[a.index()] -= 1;
                list[start[a.index()] as usize] = v;
            });
        }
        Users { list, start }
    }

    fn of(&self, v: Value) -> &[Value] {
        &self.list[self.start[v.index()] as usize..self.start[v.index() + 1] as usize]
    }
}

/// True if an EL1 load or store goes through the software TLB: `LDTR`/`STTR`, which need EL0 permissions, and every
/// access of code that runs from the low half. The kernel view cannot map low addresses, so each access to one takes a
/// `#GP`, and code in the identity map (as Linux uses early on) mostly accesses its own surroundings.
fn uses_soft_tlb(r: &Region, cfg: &Config, unpriv: bool) -> bool {
    cfg.mem_mode == MemMode::KernelView && (unpriv || r.entry_pc >> 55 & 1 == 0)
}

struct Selection {
    order: Vec<Block>,
    /// Linear position of each placed instruction (`usize::MAX` if unreachable).
    pos: Vec<usize>,
    kind: Vec<Kind>,
    /// Where each instruction's code is emitted: its own position, or its user's for folded values.
    emit_pos: Vec<usize>,
    users: Users,
    /// Folded addresses of loads and stores, by memory instruction.
    addrs: Vec<Option<Addr>>,
}

fn unsupported(what: impl Into<String>) -> CodegenError {
    CodegenError::Unsupported(what.into())
}

impl Selection {
    fn new(r: &Region, cfg: &Config) -> Result<Selection, CodegenError> {
        let n = r.num_insts();
        let order = r.reverse_postorder();
        let mut pos = vec![usize::MAX; n];
        let mut linear = Vec::with_capacity(n);
        for &b in &order {
            for &v in r.block_insts(b) {
                pos[v.index()] = linear.len();
                linear.push(v);
            }
        }
        let users = Users::new(r, &linear);
        let mut sel = Selection {
            order,
            pos,
            kind: vec![Kind::None; n],
            emit_pos: vec![usize::MAX; n],
            users,
            addrs: vec![None; n],
        };

        // Types and constants.
        for &v in &linear {
            let Some(ty) = r.data(v).ty else { continue };
            if ty.bits() > 64 || !(ty.is_int() || ty == Type::Flags) {
                return Err(unsupported(format!("values of type {ty}")));
            }
            sel.kind[v.index()] = match r.inst(v) {
                Inst::Const { value } => Kind::Const(*value as u64),
                _ => Kind::Reg,
            };
        }

        // Flags producers whose consumers all sit right behind them and can read EFLAGS.
        for (k, &v) in linear.iter().enumerate() {
            let inst = r.inst(v);
            if !is_flags_producer(inst) {
                continue;
            }
            let p = polarity(inst);
            let users = sel.users.of(v);
            let group_end = linear[k + 1..]
                .iter()
                .position(|&x| match r.inst(x) {
                    Inst::SetFlags { flags } | Inst::Cond { flags, .. } => *flags != v,
                    _ => true,
                })
                .map_or(linear.len(), |e| k + 1 + e);
            let ok = users.iter().all(|&u| {
                let in_group = (k + 1..group_end).contains(&sel.pos[u.index()]);
                in_group
                    && match r.inst(u) {
                        Inst::SetFlags { .. } => true,
                        Inst::Cond { cc, .. } => eflags_cc(p, *cc).is_some(),
                        _ => false,
                    }
            });
            if ok && !users.is_empty() {
                sel.kind[v.index()] = Kind::Eflags;
            }
        }

        // Conditions folded into their branch or select.
        for &v in &linear {
            let inst = r.inst(v);
            if !matches!(inst, Inst::Cond { .. } | Inst::Icmp { .. }) {
                continue;
            }
            let [u] = *sel.users.of(v) else { continue };
            let fusable_user = match r.inst(u) {
                Inst::CondBr { .. } => true,
                Inst::Select { cond, then, els } => *cond == v && *then != v && *els != v,
                _ => false,
            };
            if !fusable_user || sel.block_of(r, u) != sel.block_of(r, v) {
                continue;
            }
            let ok = match inst {
                Inst::Cond { flags, .. } if sel.kind[flags.index()] == Kind::Eflags => {
                    // EFLAGS must survive from the producer to the user.
                    let from = sel.pos[flags.index()];
                    linear[from + 1..sel.pos[u.index()]]
                        .iter()
                        .all(|&x| sel.flag_neutral(r, x, *flags, v, cfg))
                }
                _ => true,
            };
            if ok {
                sel.kind[v.index()] = Kind::Folded;
            }
        }

        // get_flags read directly from the context by its conds, if no set_flags intervenes.
        for &v in &linear {
            if !matches!(r.inst(v), Inst::GetFlags) {
                continue;
            }
            let users = sel.users.of(v);
            let ok = !users.is_empty()
                && users.iter().all(|&u| {
                    if !matches!(r.inst(u), Inst::Cond { .. }) || sel.block_of(r, u) != sel.block_of(r, v) {
                        return false;
                    }
                    let at = if sel.kind[u.index()] == Kind::Folded {
                        sel.pos[sel.users.of(u)[0].index()]
                    } else {
                        sel.pos[u.index()]
                    };
                    linear[sel.pos[v.index()] + 1..at]
                        .iter()
                        .all(|&x| !matches!(r.inst(x), Inst::SetFlags { .. } | Inst::CallHelper { .. }))
                });
            if ok {
                sel.kind[v.index()] = Kind::Folded;
            }
        }

        // Address folding.
        for &v in &linear {
            let addr = match r.inst(v) {
                Inst::Load { addr, .. } | Inst::Store { addr, .. } => *addr,
                _ => continue,
            };
            let a = sel.fold_addr(r, v, addr, cfg);
            sel.addrs[v.index()] = Some(a);
        }

        // Emission positions: folded values are emitted where their user is.
        for &v in linear.iter().rev() {
            sel.emit_pos[v.index()] = if sel.kind[v.index()] == Kind::Folded {
                sel.emit_pos[sel.users.of(v)[0].index()]
            } else {
                sel.pos[v.index()]
            };
        }
        Ok(sel)
    }

    fn block_of(&self, r: &Region, v: Value) -> Option<Block> {
        let p = self.pos[v.index()];
        let mut start = 0;
        for &b in &self.order {
            let len = r.block_insts(b).len();
            if p < start + len {
                return Some(b);
            }
            start += len;
        }
        None
    }

    /// True if emitting `x` leaves EFLAGS from `producer` intact (`cond` is the fused condition being checked).
    fn flag_neutral(&self, r: &Region, x: Value, producer: Value, cond: Value, cfg: &Config) -> bool {
        if x == cond || self.kind[x.index()] == Kind::Folded {
            return true;
        }
        match r.inst(x) {
            Inst::Const { .. } | Inst::GetReg { .. } | Inst::SetReg { .. } => true,
            Inst::Load { unpriv, .. } | Inst::Store { unpriv, .. } => {
                !uses_soft_tlb(r, cfg, *unpriv) && !matches!(cfg.mem_mode, MemMode::UserView { .. })
            }
            Inst::Fence { .. } => true,
            Inst::SetFlags { flags } | Inst::Cond { flags, .. } => *flags == producer,
            Inst::Ext { op: ExtOp::Zext, .. } => true,
            Inst::Ext { op: ExtOp::Trunc, .. } => r.ty(x) != Type::I1,
            Inst::Ext { op: ExtOp::Sext, arg } => r.ty(*arg) != Type::I1,
            _ => false,
        }
    }

    fn single_user_is(&self, v: Value, user: Value) -> bool {
        *self.users.of(v) == [user] && self.kind[v.index()] == Kind::Reg
    }

    fn fold_addr(&mut self, r: &Region, mem: Value, addr: Value, cfg: &Config) -> Addr {
        let mem32 = cfg.mem_mode == MemMode::Hosted32;
        let fits = |c: u64| mem32 || (c as i64) == (c as i32 as i64);
        if let Kind::Const(c) = self.kind[addr.index()]
            && fits(c)
        {
            return Addr {
                base: None,
                index: None,
                disp: c as i64,
            };
        }
        let plain = Addr {
            base: Some(addr),
            index: None,
            disp: 0,
        };
        if !self.single_user_is(addr, mem) {
            return plain;
        }
        let Inst::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
        } = *r.inst(addr)
        else {
            return plain;
        };
        let konst = |s: &Selection, v: Value| match s.kind[v.index()] {
            Kind::Const(c) if fits(c) => Some(c),
            _ => None,
        };
        let folded = if let Some(c) = konst(self, rhs) {
            Addr {
                base: Some(lhs),
                index: None,
                disp: c as i64,
            }
        } else if let Some(c) = konst(self, lhs) {
            Addr {
                base: Some(rhs),
                index: None,
                disp: c as i64,
            }
        } else {
            let mut index = (rhs, 1u8);
            if self.single_user_is(rhs, addr)
                && let Inst::Binary {
                    op: BinaryOp::Shl,
                    lhs: i,
                    rhs: k,
                } = *r.inst(rhs)
                && let Kind::Const(k) = self.kind[k.index()]
                && (1..=3).contains(&k)
                && self.kind[i.index()] != Kind::None
            {
                self.kind[rhs.index()] = Kind::Folded;
                index = (i, 1 << k);
            }
            Addr {
                base: Some(lhs),
                index: Some(index),
                disp: 0,
            }
        };
        self.kind[addr.index()] = Kind::Folded;
        folded
    }
}

// ---- Register allocation -----------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Loc {
    None,
    Reg(Reg),
    Spill(u32),
}

struct Alloc {
    loc: Vec<Loc>,
}

/// Operands of `v` whose register can also take its result, because the code for `v` reads them no later than it writes
/// the result, or because it starts by moving that operand there.
fn reusable_operands(r: &Region, v: Value) -> [Option<Value>; 2] {
    match *r.inst(v) {
        Inst::Binary { op, lhs, rhs } => match op {
            op if is_commutative(op) => [Some(lhs), Some(rhs)],
            BinaryOp::Sub => [(lhs != rhs).then_some(lhs), None],
            BinaryOp::Shl | BinaryOp::Lshr | BinaryOp::Ashr | BinaryOp::Ror if r.as_const(rhs).is_some() => {
                [Some(lhs), None]
            }
            _ => [None, None],
        },
        Inst::Unary { arg, .. } | Inst::Ext { arg, .. } | Inst::Extract { arg, .. } => [Some(arg), None],
        Inst::FlagsPack { flags } => [Some(flags), None],
        Inst::FlagsUnpack { arg } => [Some(arg), None],
        _ => [None, None],
    }
}

/// Operations that `binary` emits as `op d, src` and that give the same result with swapped operands.
fn is_commutative(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Add | BinaryOp::And | BinaryOp::Or | BinaryOp::Xor | BinaryOp::Mul
    )
}

fn allocate(r: &Region, sel: &Selection, cfg: &Config) -> Result<Alloc, CodegenError> {
    let n = r.num_insts();
    // Intervals [start, end] for register values, in start order.
    let mut intervals: Vec<(usize, usize, Value)> = Vec::with_capacity(n);
    for v in (0..n as u32).map(Value) {
        if sel.kind[v.index()] != Kind::Reg {
            continue;
        }
        let start = sel.pos[v.index()];
        let end = sel
            .users
            .of(v)
            .iter()
            .map(|u| sel.emit_pos[u.index()])
            .max()
            .unwrap_or(start)
            .max(start);
        intervals.push((start, end, v));
    }
    intervals.sort();

    let avail: Vec<Reg> = ALLOCATABLE
        .iter()
        .copied()
        .filter(|&r| !matches!(cfg.mem_mode, MemMode::KernelView | MemMode::UserView { .. }) || r != Reg::R14)
        .collect();
    let regs: Vec<Reg> = avail.iter().copied().take(cfg.max_regs.clamp(1, avail.len())).collect();
    let mut loc = vec![Loc::None; n];
    let mut free: Vec<Reg> = regs.iter().rev().copied().collect();
    // Latest end of any interval placed in each spill slot. A spilled interval lives in its slot from its start,
    // which for a victim lies in the past, so a slot is only reused once everything in it ended before then.
    let mut slot_end: Vec<usize> = Vec::new();
    let mut take_slot = |start: usize, end: usize| -> Result<Loc, CodegenError> {
        let slot = match slot_end.iter().position(|&e| e < start) {
            Some(s) => s,
            None if slot_end.len() < abi::FRAME_SLOTS - 3 => {
                slot_end.push(0);
                slot_end.len() - 1
            }
            None => return Err(CodegenError::TooManySpills),
        };
        slot_end[slot] = end;
        Ok(Loc::Spill(slot as u32))
    };
    // Active register intervals: (start, end, value).
    let mut active: Vec<(usize, usize, Value)> = Vec::with_capacity(regs.len());

    for &(start, end, v) in &intervals {
        // Expire intervals that ended before this one starts.
        active.retain(|&(_, e, a)| {
            if e < start {
                if let Loc::Reg(r) = loc[a.index()] {
                    free.push(r);
                }
                false
            } else {
                true
            }
        });
        // Take over the register of an operand that this instruction uses last, which saves a move.
        let reused = reusable_operands(r, v).into_iter().flatten().find_map(|a| {
            let i = active.iter().position(|&(_, e, x)| x == a && e == start)?;
            match loc[a.index()] {
                Loc::Reg(reg) => Some((i, reg)),
                _ => None,
            }
        });
        if let Some((i, reg)) = reused {
            loc[v.index()] = Loc::Reg(reg);
            active[i] = (start, end, v);
            continue;
        }
        if let Some(reg) = free.pop() {
            loc[v.index()] = Loc::Reg(reg);
            active.push((start, end, v));
            continue;
        }
        // Spill whichever of the active intervals and this one ends last.
        let victim = active
            .iter()
            .enumerate()
            .max_by_key(|(_, (_, e, _))| *e)
            .map(|(i, &x)| (i, x));
        match victim {
            Some((i, (vstart, e, a))) if e > end => {
                loc[v.index()] = loc[a.index()];
                loc[a.index()] = take_slot(vstart, e)?;
                active[i] = (start, end, v);
            }
            _ => loc[v.index()] = take_slot(start, end)?,
        }
    }
    Ok(Alloc { loc })
}

// ---- Emission ----------------------------------------------------------------------------------------------

/// An operand for instructions that take a register, memory or immediate.
#[derive(Clone, Copy, Debug)]
enum Opnd {
    Reg(Reg),
    Mem(Mem),
    Imm(i32),
}

struct Emitter<'a> {
    r: &'a Region,
    sel: &'a Selection,
    loc: &'a [Loc],
    cfg: &'a Config,
    a: Asm,
    labels: Vec<Label>,
    /// Cold code emitted after the main body: (label, what to emit).
    stubs: Vec<(Label, Stub)>,
    chain_sites: Vec<(usize, u64)>,
    fault_sites: Vec<FaultSite>,
    /// Guest vector registers held in host SSE registers.
    xmm: simd::XmmCache,
    /// The instructions behind the current one in its block.
    rest: &'a [Value],
    /// A following instruction whose effect has already been emitted.
    fused: Option<Value>,
}

enum Stub {
    Chain {
        pc: u64,
        site: Label,
    },
    Indirect,
    Pending,
    SoftTlbMiss {
        guest_pc: u64,
        done: Label,
        val_reg: u8,
        imm_val: i32,
        size: u8,
        is_write: bool,
        unpriv: bool,
        is_imm: bool,
    },
}

const fn size_of_bits(bits: u32) -> Size {
    Size::from_bits(bits)
}

fn spill_mem(slot: u32) -> Mem {
    Mem::base(Reg::RSP, 8 * slot as i32)
}

fn ctx_mem(off: i32) -> Mem {
    Mem::base(CTX, off)
}

const fn fits_i32(v: u64) -> bool {
    (v as i64) == (v as i32 as i64)
}

impl<'a> Emitter<'a> {
    fn new(r: &'a Region, sel: &'a Selection, alloc: &'a Alloc, cfg: &'a Config) -> Emitter<'a> {
        let mut a = Asm::new();
        let labels = (0..r.num_blocks()).map(|_| a.new_label()).collect();
        Emitter {
            r,
            sel,
            loc: &alloc.loc,
            cfg,
            a,
            labels,
            stubs: Vec::new(),
            chain_sites: Vec::new(),
            fault_sites: Vec::new(),
            xmm: simd::XmmCache::default(),
            rest: &[],
            fused: None,
        }
    }

    fn ty(&self, v: Value) -> Type {
        self.r.ty(v)
    }

    /// Records fault recovery metadata for one guest memory instruction.
    fn push_fault_site(&mut self, site: FaultSite) {
        debug_assert!(
            site.atomic_op != 0 || site.size <= 8,
            "non-atomic fault site with size {}",
            site.size
        );
        self.fault_sites.push(site);
    }

    fn size(&self, v: Value) -> Size {
        size_of_bits(self.ty(v).bits())
    }

    /// Size for an ALU operation on `v`'s type: 32-bit for anything up to 32 bits.
    fn op_size(&self, v: Value) -> Size {
        if self.ty(v).bits() > 32 { Size::Q } else { Size::D }
    }

    fn konst(&self, v: Value) -> Option<u64> {
        match self.sel.kind[v.index()] {
            Kind::Const(c) => Some(c),
            _ => None,
        }
    }

    /// `v` in a register: its own, or loaded into `scratch`. Never changes flags.
    fn reg(&mut self, v: Value, scratch: Reg) -> Reg {
        if let Some(c) = self.konst(v) {
            self.a.mov_imm(scratch, c, true);
            return scratch;
        }
        match self.loc[v.index()] {
            Loc::Reg(r) => r,
            Loc::Spill(s) => {
                self.a.load(Size::Q, scratch, spill_mem(s));
                scratch
            }
            Loc::None => panic!("{v:?} has no location (kind {:?})", self.sel.kind[v.index()]),
        }
    }

    /// `v` as a register, memory or (if it fits) immediate operand.
    fn opnd(&mut self, v: Value, scratch: Reg) -> Opnd {
        if let Some(c) = self.konst(v) {
            let c = c & mask(self.ty(v).bits()) as u64;
            // Operations up to 32 bits take any 32-bit immediate; 64-bit ones sign-extend it.
            if self.ty(v).bits() <= 32 {
                return Opnd::Imm(c as u32 as i32);
            }
            if fits_i32(c) {
                return Opnd::Imm(c as i32);
            }
            self.a.mov_imm(scratch, c, true);
            return Opnd::Reg(scratch);
        }
        match self.loc[v.index()] {
            Loc::Reg(r) => Opnd::Reg(r),
            Loc::Spill(s) => Opnd::Mem(spill_mem(s)),
            Loc::None => panic!("{v:?} has no location"),
        }
    }

    /// `v` as register or memory (immediates are loaded into `scratch`).
    fn rm(&mut self, v: Value, scratch: Reg) -> Rm {
        match self.opnd(v, scratch) {
            Opnd::Reg(r) => Rm::Reg(r),
            Opnd::Mem(m) => Rm::Mem(m),
            Opnd::Imm(_) => Rm::Reg(self.reg(v, scratch)),
        }
    }

    /// Register to compute `v` into.
    fn dst(&self, v: Value) -> Reg {
        match self.loc[v.index()] {
            Loc::Reg(r) => r,
            _ => DST,
        }
    }

    /// Stores the result if `v` is spilled.
    fn finish(&mut self, v: Value, d: Reg) {
        if let Loc::Spill(s) = self.loc[v.index()] {
            self.a.store(Size::Q, spill_mem(s), d);
        }
    }

    /// `mov d, v` at `size` (zero-extending). Never changes flags.
    fn move_into(&mut self, d: Reg, v: Value) {
        if let Some(c) = self.konst(v) {
            self.a.mov_imm(d, c, true);
            return;
        }
        match self.loc[v.index()] {
            Loc::Reg(r) if r == d => {}
            Loc::Reg(r) => self.a.mov_rr(Size::Q, d, r),
            Loc::Spill(s) => self.a.load(Size::Q, d, spill_mem(s)),
            Loc::None => panic!("{v:?} has no location"),
        }
    }

    fn alu(&mut self, op: Alu, size: Size, d: Reg, src: Opnd) {
        match src {
            Opnd::Reg(r) => self.a.alu_rr(op, size, d, r),
            Opnd::Mem(m) => self.a.alu_rm(op, size, d, m),
            Opnd::Imm(i) => self.a.alu_ri(op, size, d, i),
        }
    }

    fn guest_mem(&mut self, addr: Addr) -> Mem {
        let mem32 = self.cfg.mem_mode == MemMode::Hosted32;
        let base = addr.base.map(|b| self.reg(b, Reg::RCX));
        let index = addr.index.map(|(i, s)| (self.reg(i, Reg::RDX), s));
        let mut m = Mem {
            base,
            index: index.map(|(r, _)| r),
            scale: index.map_or(1, |(_, s)| s),
            disp: addr.disp as i32,
            gs: true,
            addr32: mem32,
        };
        if m.base.is_none() && m.index.is_none() && !mem32 && !fits_i32(addr.disp as u64) {
            self.a.mov_imm(Reg::RCX, addr.disp as u64, true);
            m.base = Some(Reg::RCX);
            m.disp = 0;
        }
        m
    }

    /// Computes the full 64-bit arm64 effective address of `addr` into `RDX` without modifying `R11` or flags.
    fn compute_ea_rdx(&mut self, addr: Addr) {
        if addr.base.is_none() && addr.index.is_none() {
            self.a.mov_imm(Reg::RDX, addr.disp as u64, true);
            return;
        }
        if addr.index.is_none() && addr.disp == 0 {
            let base = addr.base.unwrap();
            self.move_into(Reg::RDX, base);
            return;
        }
        let base = addr.base.map(|b| self.reg(b, Reg::RCX));
        let index = addr.index.map(|(i, s)| (self.reg(i, Reg::RAX), s));
        let m = Mem {
            base,
            index: index.map(|(r, _)| r),
            scale: index.map_or(1, |(_, s)| s),
            disp: addr.disp as i32,
            gs: false,
            addr32: false,
        };
        self.a.lea(Size::Q, Reg::RDX, m);
    }

    /// Transforms raw arm64 VA in `RDX` into user-view x86 offset in `RCX` (ADR-009).
    ///
    /// Computes `offset = ((va & USER_TBI_MASK) ^ 2^47) - 2^47`; `GS.base` is `WINDOW_SIZE`. Zen 4
    /// raises `#GP` when the `gs:` offset itself is non-canonical, even if `offset + GS.base` is canonical. Without
    /// the subtraction every VA below 2^47 would take the slow path.
    ///
    /// Uses `r14` (`USER_TBI_MASK`) and `rax` as scratch. When `!tbi`, non-zero bits 63:48 force bit 50 high
    /// (poison) so the access is guaranteed non-canonical (`#GP`). The poison must be applied *before* the
    /// subtraction: after it a poisoned VA >= 2^47 is negative (bit 50 already set), so the `or` would be a
    /// no-op and an invalid tagged address would alias a valid one. The subtraction runs on both paths.
    fn user_view_addr(&mut self, tbi: bool) {
        self.a.mov_rr(Size::Q, Reg::RCX, Reg::RDX);
        self.a.alu_rr(Alu::And, Size::Q, Reg::RCX, Reg::R14);
        self.a.btc_ri(Size::Q, Reg::RCX, 47);
        if !tbi {
            let ok = self.a.new_label();
            self.a.mov_rr(Size::Q, Reg::RAX, Reg::RDX);
            self.a.shift_ri(ShiftOp::Shr, Size::Q, Reg::RAX, 48);
            self.a.test_rr(Size::Q, Reg::RAX, Reg::RAX);
            self.a.jcc(Cc::E, ok);
            self.a.mov_imm(Reg::RAX, 1u64 << 50, false);
            self.a.alu_rr(Alu::Or, Size::Q, Reg::RCX, Reg::RAX);
            self.a.bind(ok);
        }
        self.a.mov_imm(Reg::RAX, 1u64 << 47, false);
        self.a.alu_rr(Alu::Sub, Size::Q, Reg::RCX, Reg::RAX);
    }

    fn emit_load_at(&mut self, size: Size, d: Reg, m: Mem) {
        match size {
            Size::B => self.a.movzx(Size::D, Size::B, d, Rm::Mem(m)),
            Size::W => self.a.movzx(Size::D, Size::W, d, Rm::Mem(m)),
            Size::D => self.a.load(Size::D, d, m),
            Size::Q => self.a.load(Size::Q, d, m),
        }
    }

    fn emit_store_at(&mut self, size: Size, m: Mem, val: Opnd) {
        match val {
            Opnd::Imm(i) => self.a.store_imm(size, m, i),
            Opnd::Reg(r) => self.a.store(size, m, r),
            Opnd::Mem(_) => unreachable!(),
        }
    }

    fn emit_guest_load(&mut self, v: Value, unpriv: bool) {
        let addr = self.sel.addrs[v.index()].expect("selected");
        let size = self.size(v);
        let d = self.dst(v);
        let guest_pc = self.r.inst_pc(v);

        if uses_soft_tlb(self.r, self.cfg, unpriv) {
            self.emit_soft_tlb(addr, size, false, unpriv, d.0, 0, false, guest_pc);
            self.finish(v, d);
            return;
        }

        match self.cfg.mem_mode {
            MemMode::Hosted32 => {
                let m = self.guest_mem(addr);
                self.emit_load_at(size, d, m);
            }
            MemMode::Flat64 => {
                let m = self.guest_mem(addr);
                let rip_offset = self.a.pos();
                self.emit_load_at(size, d, m);
                let next_rip_offset = self.a.pos();
                self.push_fault_site(FaultSite {
                    rip_offset,
                    next_rip_offset,
                    guest_pc,
                    disp: m.disp,
                    imm_val: 0,
                    base_reg: m.base.map_or(0xFF, |r| r.0),
                    index_reg: m.index.map_or(0xFF, |r| r.0),
                    scale: m.scale,
                    val_reg: d.0,
                    size: size.bytes() as u8,
                    is_write: false,
                    sign_extend: false,
                    va_in_rdx: false,
                    pair_va_in_slot: false,
                    unpriv,
                    is_imm: false,
                    atomic_op: 0,
                    aux_reg: 0xFF,
                });
            }
            MemMode::KernelView => {
                self.compute_ea_rdx(addr);
                self.a
                    .lea(Size::Q, Reg::RCX, Mem::indexed(Some(Reg::RDX), Reg::R14, 1, 0));
                let m = Mem::base(Reg::RCX, 0);
                let rip_offset = self.a.pos();
                self.emit_load_at(size, d, m);
                let next_rip_offset = self.a.pos();
                self.push_fault_site(FaultSite {
                    rip_offset,
                    next_rip_offset,
                    guest_pc,
                    disp: 0,
                    imm_val: 0,
                    base_reg: 0xFF,
                    index_reg: 0xFF,
                    scale: 1,
                    val_reg: d.0,
                    size: size.bytes() as u8,
                    is_write: false,
                    sign_extend: false,
                    va_in_rdx: true,
                    pair_va_in_slot: false,
                    unpriv,
                    is_imm: false,
                    atomic_op: 0,
                    aux_reg: 0xFF,
                });
            }
            MemMode::UserView { tbi } => {
                self.compute_ea_rdx(addr);
                self.user_view_addr(tbi);
                let m = Mem::base(Reg::RCX, 0).with_gs();
                let rip_offset = self.a.pos();
                self.emit_load_at(size, d, m);
                let next_rip_offset = self.a.pos();
                self.push_fault_site(FaultSite {
                    rip_offset,
                    next_rip_offset,
                    guest_pc,
                    disp: 0,
                    imm_val: 0,
                    base_reg: 0xFF,
                    index_reg: 0xFF,
                    scale: 1,
                    val_reg: d.0,
                    size: size.bytes() as u8,
                    is_write: false,
                    sign_extend: false,
                    va_in_rdx: true,
                    pair_va_in_slot: false,
                    unpriv: false,
                    is_imm: false,
                    atomic_op: 0,
                    aux_reg: 0xFF,
                });
            }
        }
        self.finish(v, d);
    }

    fn emit_guest_store(&mut self, v: Value, value: Value, ord: Ordering, unpriv: bool) {
        let addr = self.sel.addrs[v.index()].expect("selected");
        let size = self.size(value);
        let guest_pc = self.r.inst_pc(v);

        if uses_soft_tlb(self.r, self.cfg, unpriv) {
            let val = match self.opnd(value, Reg::R11) {
                Opnd::Mem(_) => Opnd::Reg(self.reg(value, Reg::R11)),
                o => o,
            };
            let (val_reg, imm_val, is_imm) = match val {
                Opnd::Reg(r) => (r.0, 0, false),
                Opnd::Imm(i) => (0xFF, i, true),
                Opnd::Mem(_) => unreachable!(),
            };
            self.emit_soft_tlb(addr, size, true, unpriv, val_reg, imm_val, is_imm, guest_pc);
            return;
        }

        match self.cfg.mem_mode {
            MemMode::Hosted32 => {
                let val = match self.opnd(value, Reg::RAX) {
                    Opnd::Mem(_) => Opnd::Reg(self.reg(value, Reg::RAX)),
                    o => o,
                };
                let m = self.guest_mem(addr);
                self.emit_store_at(size, m, val);
            }
            MemMode::Flat64 => {
                let val = match self.opnd(value, Reg::RAX) {
                    Opnd::Mem(_) => Opnd::Reg(self.reg(value, Reg::RAX)),
                    o => o,
                };
                let (val_reg, imm_val, is_imm) = match val {
                    Opnd::Reg(r) => (r.0, 0, false),
                    Opnd::Imm(i) => (0xFF, i, true),
                    Opnd::Mem(_) => unreachable!(),
                };
                let m = self.guest_mem(addr);
                let rip_offset = self.a.pos();
                self.emit_store_at(size, m, val);
                let next_rip_offset = self.a.pos();
                self.push_fault_site(FaultSite {
                    rip_offset,
                    next_rip_offset,
                    guest_pc,
                    disp: m.disp,
                    imm_val,
                    base_reg: m.base.map_or(0xFF, |r| r.0),
                    index_reg: m.index.map_or(0xFF, |r| r.0),
                    scale: m.scale,
                    val_reg,
                    size: size.bytes() as u8,
                    is_write: true,
                    sign_extend: false,
                    va_in_rdx: false,
                    pair_va_in_slot: false,
                    unpriv,
                    is_imm,
                    atomic_op: 0,
                    aux_reg: 0xFF,
                });
            }
            MemMode::KernelView => {
                let val = match self.opnd(value, Reg::R11) {
                    Opnd::Mem(_) => Opnd::Reg(self.reg(value, Reg::R11)),
                    o => o,
                };
                let (val_reg, imm_val, is_imm) = match val {
                    Opnd::Reg(r) => (r.0, 0, false),
                    Opnd::Imm(i) => (0xFF, i, true),
                    Opnd::Mem(_) => unreachable!(),
                };
                self.compute_ea_rdx(addr);
                self.a
                    .lea(Size::Q, Reg::RCX, Mem::indexed(Some(Reg::RDX), Reg::R14, 1, 0));
                let m = Mem::base(Reg::RCX, 0);
                let rip_offset = self.a.pos();
                self.emit_store_at(size, m, val);
                let next_rip_offset = self.a.pos();
                self.push_fault_site(FaultSite {
                    rip_offset,
                    next_rip_offset,
                    guest_pc,
                    disp: 0,
                    imm_val,
                    base_reg: 0xFF,
                    index_reg: 0xFF,
                    scale: 1,
                    val_reg,
                    size: size.bytes() as u8,
                    is_write: true,
                    sign_extend: false,
                    va_in_rdx: true,
                    pair_va_in_slot: false,
                    unpriv,
                    is_imm,
                    atomic_op: 0,
                    aux_reg: 0xFF,
                });
            }
            MemMode::UserView { tbi } => {
                let val = match self.opnd(value, Reg::R11) {
                    Opnd::Mem(_) => Opnd::Reg(self.reg(value, Reg::R11)),
                    o => o,
                };
                let (val_reg, imm_val, is_imm) = match val {
                    Opnd::Reg(r) => (r.0, 0, false),
                    Opnd::Imm(i) => (0xFF, i, true),
                    Opnd::Mem(_) => unreachable!(),
                };
                self.compute_ea_rdx(addr);
                self.user_view_addr(tbi);
                let m = Mem::base(Reg::RCX, 0).with_gs();
                let rip_offset = self.a.pos();
                self.emit_store_at(size, m, val);
                let next_rip_offset = self.a.pos();
                self.push_fault_site(FaultSite {
                    rip_offset,
                    next_rip_offset,
                    guest_pc,
                    disp: 0,
                    imm_val,
                    base_reg: 0xFF,
                    index_reg: 0xFF,
                    scale: 1,
                    val_reg,
                    size: size.bytes() as u8,
                    is_write: true,
                    sign_extend: false,
                    va_in_rdx: true,
                    pair_va_in_slot: false,
                    unpriv: false,
                    is_imm,
                    atomic_op: 0,
                    aux_reg: 0xFF,
                });
            }
        }
        // Stores are already release stores on x86, but a later acquire load could pass this one:
        // arm64 release/acquire pairs are sequentially consistent.
        if ord == Ordering::Release {
            self.a.mfence();
        }
    }

    /// Computes guest memory pointer into `RCX` (preserving raw VA in `RDX`) and returns `Mem`.
    fn prepare_atomic_mem(&mut self, addr: Value) -> (Mem, bool) {
        self.move_into(Reg::RDX, addr);
        match self.cfg.mem_mode {
            MemMode::Hosted32 => {
                self.a.mov_rr(Size::D, Reg::RCX, Reg::RDX);
                (Mem::base(Reg::RCX, 0).with_gs().with_addr32(), false)
            }
            MemMode::Flat64 => {
                self.a.mov_rr(Size::Q, Reg::RCX, Reg::RDX);
                (Mem::base(Reg::RCX, 0).with_gs(), true)
            }
            MemMode::KernelView => {
                self.a
                    .lea(Size::Q, Reg::RCX, Mem::indexed(Some(Reg::RDX), Reg::R14, 1, 0));
                (Mem::base(Reg::RCX, 0), true)
            }
            MemMode::UserView { tbi } => {
                self.user_view_addr(tbi);
                (Mem::base(Reg::RCX, 0).with_gs(), true)
            }
        }
    }

    /// Computes guest memory pointer into a caller-chosen register (`R11` for pair atomics) and saves raw VA
    /// in `SCRATCH_SLOT_VA`. Returns `(Mem, has_fault_site)`.
    fn prepare_pair_atomic_mem(&mut self, addr: Value) -> (Mem, bool) {
        self.move_into(Reg::RDX, addr);
        self.a.store(Size::Q, spill_mem(SCRATCH_SLOT_VA), Reg::RDX);
        match self.cfg.mem_mode {
            MemMode::Hosted32 => {
                self.a.mov_rr(Size::D, Reg::R11, Reg::RDX);
                (Mem::base(Reg::R11, 0).with_gs().with_addr32(), false)
            }
            MemMode::Flat64 => {
                self.a.mov_rr(Size::Q, Reg::R11, Reg::RDX);
                (Mem::base(Reg::R11, 0).with_gs(), true)
            }
            MemMode::KernelView => {
                self.a
                    .lea(Size::Q, Reg::R11, Mem::indexed(Some(Reg::RDX), Reg::R14, 1, 0));
                (Mem::base(Reg::R11, 0), true)
            }
            MemMode::UserView { tbi } => {
                self.user_view_addr(tbi);
                self.a.mov_rr(Size::Q, Reg::R11, Reg::RCX);
                (Mem::base(Reg::R11, 0).with_gs(), true)
            }
        }
    }

    fn emit_store_excl(&mut self, v: Value, addr: Value, val_lo: Value, val_hi: Value, size: u8, ord: Ordering) {
        let guest_pc = self.r.inst_pc(v);
        let d = self.dst(v);
        let fail = self.a.new_label();
        let done = self.a.new_label();

        // Check exclusive monitor (addr and size match), then clear monitor regardless of outcome.
        self.move_into(Reg::RAX, addr);
        self.a.alu_rm(Alu::Cmp, Size::Q, Reg::RAX, ctx_mem(ctx::EXCL_ADDR));
        self.a.jcc(Cc::Ne, fail);
        self.a.alu_ri(Alu::Cmp, Size::B, ctx_mem(ctx::EXCL_SIZE), size as i32);
        self.a.jcc(Cc::Ne, fail);
        self.a.store_imm(Size::Q, ctx_mem(ctx::EXCL_ADDR), -1);

        if size == 16 {
            let (m, has_fault) = self.prepare_pair_atomic_mem(addr);
            // Save RBX (may hold a live SSA value).
            self.a.store(Size::Q, spill_mem(SCRATCH_SLOT_RBX), Reg::RBX);
            // Desired pair -> rcx:rbx (save val_hi in rcx first, then val_lo in rbx).
            self.move_into(Reg::RCX, val_hi);
            self.move_into(Reg::RBX, val_lo);
            // Expected pair -> rdx:rax from exclusive monitor.
            self.a.load(Size::Q, Reg::RAX, ctx_mem(ctx::EXCL_VAL_LO));
            self.a.load(Size::Q, Reg::RDX, ctx_mem(ctx::EXCL_VAL_HI));
            let rip_offset = self.a.pos();
            self.a.lock_cmpxchg16b(m);
            let next_rip_offset = self.a.pos();
            if has_fault {
                self.push_fault_site(FaultSite {
                    rip_offset,
                    next_rip_offset,
                    guest_pc,
                    disp: 0,
                    imm_val: 0,
                    base_reg: 0xFF,
                    index_reg: 0xFF,
                    scale: 1,
                    val_reg: 0xFF,
                    size: 16,
                    is_write: true,
                    sign_extend: false,
                    va_in_rdx: false,
                    pair_va_in_slot: true,
                    unpriv: false,
                    is_imm: false,
                    atomic_op: 6, // FAULT_ATOMIC_CMPXCHG16B
                    aux_reg: 0xFF,
                });
            }
            self.a.setcc(Cc::Ne, Reg::RAX);
            self.a.movzx(Size::D, Size::B, Reg::RAX, Rm::Reg(Reg::RAX));
            self.a.load(Size::Q, Reg::RBX, spill_mem(SCRATCH_SLOT_RBX));
            self.a.mov_rr(Size::D, d, Reg::RAX);
            self.a.jmp(done);
        } else {
            let sz = Size::from_bits(size as u32 * 8);
            self.move_into(Reg::R11, val_lo);
            let (m, has_fault) = self.prepare_atomic_mem(addr);
            self.a.load(sz, Reg::RAX, ctx_mem(ctx::EXCL_VAL_LO));
            let rip_offset = self.a.pos();
            self.a.lock_cmpxchg(sz, m, Reg::R11);
            let next_rip_offset = self.a.pos();
            if has_fault {
                self.push_fault_site(FaultSite {
                    rip_offset,
                    next_rip_offset,
                    guest_pc,
                    disp: 0,
                    imm_val: 0,
                    base_reg: 0xFF,
                    index_reg: 0xFF,
                    scale: 1,
                    val_reg: Reg::R11.0,
                    size,
                    is_write: true,
                    sign_extend: false,
                    va_in_rdx: true,
                    pair_va_in_slot: false,
                    unpriv: false,
                    is_imm: false,
                    atomic_op: 4, // FAULT_ATOMIC_CMPXCHG_SET_ZF
                    aux_reg: Reg::RAX.0,
                });
            }
            self.a.setcc(Cc::Ne, d);
            self.a.movzx(Size::D, Size::B, d, Rm::Reg(d));
            self.a.jmp(done);
        }

        self.a.bind(fail);
        self.a.store_imm(Size::Q, ctx_mem(ctx::EXCL_ADDR), -1);
        self.a.mov_imm(d, 1, false);
        self.a.bind(done);
        if ord == Ordering::Release {
            self.a.mfence();
        }
        self.finish(v, d);
    }

    fn emit_atomic_rmw(&mut self, v: Value, op: AtomicOp, addr: Value, value: Value, ord: Ordering) {
        let guest_pc = self.r.inst_pc(v);
        let sz = self.size(v);
        let op_sz = if sz == Size::Q { Size::Q } else { Size::D };
        let d = self.dst(v);

        match op {
            AtomicOp::Add | AtomicOp::Swp => {
                self.move_into(Reg::R11, value);
                let (m, has_fault) = self.prepare_atomic_mem(addr);
                let rip_offset = self.a.pos();
                if op == AtomicOp::Add {
                    self.a.lock_xadd(sz, m, Reg::R11);
                } else {
                    self.a.xchg_mr(sz, m, Reg::R11);
                }
                let next_rip_offset = self.a.pos();
                if has_fault {
                    self.push_fault_site(FaultSite {
                        rip_offset,
                        next_rip_offset,
                        guest_pc,
                        disp: 0,
                        imm_val: 0,
                        base_reg: 0xFF,
                        index_reg: 0xFF,
                        scale: 1,
                        val_reg: Reg::R11.0,
                        size: sz.bytes() as u8,
                        is_write: true,
                        sign_extend: false,
                        va_in_rdx: true,
                        pair_va_in_slot: false,
                        unpriv: false,
                        is_imm: false,
                        atomic_op: if op == AtomicOp::Add { 1 } else { 2 }, // XADD / XCHG
                        aux_reg: 0xFF,
                    });
                }
                self.a.mov_rr(op_sz, d, Reg::R11);
                self.mask_to(d, self.ty(v));
            }
            _ => {
                // General cmpxchg retry loop using SCRATCH_SLOT_VAL for operand, RAX for old, R11 for new.
                self.move_into(Reg::R11, value);
                self.a.store(Size::Q, spill_mem(SCRATCH_SLOT_VAL), Reg::R11);
                let (m, has_fault) = self.prepare_atomic_mem(addr);
                let load_rip = self.a.pos();
                self.emit_load_at(sz, Reg::RAX, m);
                let load_next = self.a.pos();
                if has_fault {
                    // Initial load sets write=true so `#PF` verifies write permission upfront.
                    self.push_fault_site(FaultSite {
                        rip_offset: load_rip,
                        next_rip_offset: load_next,
                        guest_pc,
                        disp: 0,
                        imm_val: 0,
                        base_reg: 0xFF,
                        index_reg: 0xFF,
                        scale: 1,
                        val_reg: Reg::RAX.0,
                        size: sz.bytes() as u8,
                        is_write: true,
                        sign_extend: false,
                        va_in_rdx: true,
                        pair_va_in_slot: false,
                        unpriv: false,
                        is_imm: false,
                        atomic_op: 0,
                        aux_reg: 0xFF,
                    });
                }
                let retry = self.a.new_label();
                self.a.bind(retry);
                match op {
                    AtomicOp::Clr => {
                        self.a.load(op_sz, Reg::R11, spill_mem(SCRATCH_SLOT_VAL));
                        self.a.unary(Unary::Not, op_sz, Reg::R11);
                        self.a.alu_rr(Alu::And, op_sz, Reg::R11, Reg::RAX);
                    }
                    AtomicOp::Eor => {
                        self.a.load(op_sz, Reg::R11, spill_mem(SCRATCH_SLOT_VAL));
                        self.a.alu_rr(Alu::Xor, op_sz, Reg::R11, Reg::RAX);
                    }
                    AtomicOp::Set => {
                        self.a.load(op_sz, Reg::R11, spill_mem(SCRATCH_SLOT_VAL));
                        self.a.alu_rr(Alu::Or, op_sz, Reg::R11, Reg::RAX);
                    }
                    AtomicOp::Smax | AtomicOp::Smin | AtomicOp::Umax | AtomicOp::Umin => {
                        let bits = self.ty(v).bits();
                        let signed = matches!(op, AtomicOp::Smax | AtomicOp::Smin);
                        self.a.load(op_sz, Reg::R11, spill_mem(SCRATCH_SLOT_VAL));
                        if bits < 32 {
                            if signed {
                                self.a.movsx(Size::D, sz, Reg::R11, Rm::Reg(Reg::R11));
                                self.a.movsx(Size::D, sz, Reg::RAX, Rm::Reg(Reg::RAX));
                            } else {
                                self.a.movzx(Size::D, sz, Reg::R11, Rm::Reg(Reg::R11));
                                self.a.movzx(Size::D, sz, Reg::RAX, Rm::Reg(Reg::RAX));
                            }
                        }
                        self.a.alu_rr(Alu::Cmp, op_sz, Reg::RAX, Reg::R11);
                        let cc = match op {
                            AtomicOp::Smax => Cc::G,
                            AtomicOp::Smin => Cc::L,
                            AtomicOp::Umax => Cc::A,
                            AtomicOp::Umin => Cc::B,
                            _ => unreachable!(),
                        };
                        self.a.cmov(cc, op_sz, Reg::R11, Rm::Reg(Reg::RAX));
                        if bits < 32 {
                            self.mask_to(Reg::RAX, self.ty(v));
                            self.mask_to(Reg::R11, self.ty(v));
                        }
                    }
                    _ => unreachable!(),
                }
                let rip_offset = self.a.pos();
                self.a.lock_cmpxchg(sz, m, Reg::R11);
                let next_rip_offset = self.a.pos();
                if has_fault {
                    self.push_fault_site(FaultSite {
                        rip_offset,
                        next_rip_offset,
                        guest_pc,
                        disp: 0,
                        imm_val: 0,
                        base_reg: 0xFF,
                        index_reg: 0xFF,
                        scale: 1,
                        val_reg: Reg::R11.0,
                        size: sz.bytes() as u8,
                        is_write: true,
                        sign_extend: false,
                        va_in_rdx: true,
                        pair_va_in_slot: false,
                        unpriv: false,
                        is_imm: false,
                        atomic_op: 3, // FAULT_ATOMIC_CMPXCHG
                        aux_reg: Reg::RAX.0,
                    });
                }
                self.a.jcc(Cc::Ne, retry);
                self.a.mov_rr(op_sz, d, Reg::RAX);
                self.mask_to(d, self.ty(v));
            }
        }
        if ord == Ordering::Release {
            self.a.mfence();
        }
        self.finish(v, d);
    }

    fn emit_cmpxchg(&mut self, v: Value, addr: Value, expected: Value, desired: Value, ord: Ordering) {
        let guest_pc = self.r.inst_pc(v);
        let sz = self.size(v);
        let op_sz = if sz == Size::Q { Size::Q } else { Size::D };
        let d = self.dst(v);

        self.move_into(Reg::R11, desired);
        let (m, has_fault) = self.prepare_atomic_mem(addr);
        // `user_view_addr` clobbers RAX, so expected is loaded after it.
        self.move_into(Reg::RAX, expected);
        let rip_offset = self.a.pos();
        self.a.lock_cmpxchg(sz, m, Reg::R11);
        let next_rip_offset = self.a.pos();
        if has_fault {
            self.push_fault_site(FaultSite {
                rip_offset,
                next_rip_offset,
                guest_pc,
                disp: 0,
                imm_val: 0,
                base_reg: 0xFF,
                index_reg: 0xFF,
                scale: 1,
                val_reg: Reg::R11.0,
                size: sz.bytes() as u8,
                is_write: true,
                sign_extend: false,
                va_in_rdx: true,
                pair_va_in_slot: false,
                unpriv: false,
                is_imm: false,
                atomic_op: 3, // FAULT_ATOMIC_CMPXCHG
                aux_reg: Reg::RAX.0,
            });
        }
        self.a.mov_rr(op_sz, d, Reg::RAX);
        self.mask_to(d, self.ty(v));
        if ord == Ordering::Release {
            self.a.mfence();
        }
        self.finish(v, d);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_cas_pair(
        &mut self,
        v: Value,
        addr: Value,
        exp_lo: Value,
        exp_hi: Value,
        des_lo: Value,
        des_hi: Value,
        size: u8,
        ord: Ordering,
    ) {
        let guest_pc = self.r.inst_pc(v);
        let d = self.dst(v);
        let (m, has_fault) = self.prepare_pair_atomic_mem(addr);
        self.a.store(Size::Q, spill_mem(SCRATCH_SLOT_RBX), Reg::RBX);

        self.move_into(Reg::RAX, exp_lo);
        self.move_into(Reg::RDX, exp_hi);
        self.move_into(Reg::RCX, des_hi);
        self.move_into(Reg::RBX, des_lo);

        let rip_offset = self.a.pos();
        if size == 16 {
            self.a.lock_cmpxchg16b(m);
        } else {
            self.a.lock_cmpxchg8b(m);
        }
        let next_rip_offset = self.a.pos();
        if has_fault {
            self.push_fault_site(FaultSite {
                rip_offset,
                next_rip_offset,
                guest_pc,
                disp: 0,
                imm_val: 0,
                base_reg: 0xFF,
                index_reg: 0xFF,
                scale: 1,
                val_reg: 0xFF,
                size,
                is_write: true,
                sign_extend: false,
                va_in_rdx: false,
                pair_va_in_slot: true,
                unpriv: false,
                is_imm: false,
                atomic_op: if size == 16 { 6 } else { 5 }, // CMPXCHG16B / CMPXCHG8B
                aux_reg: 0xFF,
            });
        }
        self.a.setcc(Cc::E, Reg::R11);
        self.a.movzx(Size::D, Size::B, Reg::R11, Rm::Reg(Reg::R11));
        if size == 8 {
            self.a.mov_rr(Size::D, Reg::RAX, Reg::RAX);
            self.a.mov_rr(Size::D, Reg::RDX, Reg::RDX);
        }
        self.a.store(Size::Q, ctx_mem(ctx::CAS_OLD_LO), Reg::RAX);
        self.a.store(Size::Q, ctx_mem(ctx::CAS_OLD_HI), Reg::RDX);
        self.a.load(Size::Q, Reg::RBX, spill_mem(SCRATCH_SLOT_RBX));
        self.a.mov_rr(Size::D, d, Reg::R11);
        if ord == Ordering::Release {
            self.a.mfence();
        }
        self.finish(v, d);
    }

    /// Inline software-TLB fast path for accesses that [`uses_soft_tlb`] selects.
    ///
    /// On miss (or page crossing), jumps to a cold `int 0x80; ud2` stub that enters the ring-0 handler
    /// with the exact `FaultSite` metadata and returns straight to `done`.
    #[allow(clippy::too_many_arguments)]
    fn emit_soft_tlb(
        &mut self,
        addr: Addr,
        size: Size,
        is_write: bool,
        unpriv: bool,
        val_reg: u8,
        imm_val: i32,
        is_imm: bool,
        guest_pc: u64,
    ) {
        let miss = self.a.new_label();
        let done = self.a.new_label();
        let bytes = size.bytes();

        self.compute_ea_rdx(addr);

        // Page-crossing accesses always take the slow path.
        self.a.mov_rr(Size::D, Reg::RAX, Reg::RDX);
        self.a.alu_ri(Alu::And, Size::D, Reg::RAX, 0xFFF);
        self.a.alu_ri(Alu::Cmp, Size::D, Reg::RAX, (4096 - bytes) as i32);
        self.a.jcc(Cc::A, miss);

        // Compute soft-TLB entry pointer in RCX.
        self.a.mov_rr(Size::Q, Reg::RCX, Reg::RDX);
        self.a.shift_ri(ShiftOp::Shr, Size::Q, Reg::RCX, 12);
        self.a.alu_ri(Alu::And, Size::D, Reg::RCX, 0xFF);
        self.a.shift_ri(ShiftOp::Shl, Size::D, Reg::RCX, 4);
        self.a.alu_rm(Alu::Add, Size::Q, Reg::RCX, ctx_mem(ctx::SOFT_TLB));

        // Compare with the tag, `luigi_mmu::proto::soft_tlb_tag(va, is_write, unpriv)`.
        self.a.mov_rr(Size::Q, Reg::RAX, Reg::RDX);
        self.a.alu_ri(Alu::And, Size::Q, Reg::RAX, -4096);
        let tag_flags = (!unpriv as i32) << 2 | (is_write as i32) << 1 | 1;
        self.a.alu_ri(Alu::Or, Size::Q, Reg::RAX, tag_flags);
        self.a.alu_rm(Alu::Cmp, Size::Q, Reg::RAX, Mem::base(Reg::RCX, 0));
        self.a.jcc(Cc::Ne, miss);

        // Hit: RAX = host_page + (va & 0xFFF).
        self.a.mov_rr(Size::D, Reg::RAX, Reg::RDX);
        self.a.alu_ri(Alu::And, Size::D, Reg::RAX, 0xFFF);
        self.a.alu_rm(Alu::Add, Size::Q, Reg::RAX, Mem::base(Reg::RCX, 8));
        let m = Mem::base(Reg::RAX, 0);
        if is_write {
            let opnd = if is_imm {
                Opnd::Imm(imm_val)
            } else {
                Opnd::Reg(Reg(val_reg))
            };
            self.emit_store_at(size, m, opnd);
        } else {
            self.emit_load_at(size, Reg(val_reg), m);
        }
        self.a.bind(done);

        self.stubs.push((
            miss,
            Stub::SoftTlbMiss {
                guest_pc,
                done,
                val_reg,
                imm_val,
                size: bytes as u8,
                is_write,
                unpriv,
                is_imm,
            },
        ));
    }

    fn emit(mut self) -> Result<Compiled, CodegenError> {
        // Block entry check.
        let pending = self.a.new_label();
        self.a.alu_ri(Alu::Cmp, Size::B, ctx_mem(ctx::PENDING), 0);
        self.a.jcc(Cc::Ne, pending);
        self.stubs.push((pending, Stub::Pending));

        let order = self.sel.order.clone();
        for (k, &b) in order.iter().enumerate() {
            self.a.bind(self.labels[b.index()]);
            let next = order.get(k + 1).copied();
            self.xmm = simd::XmmCache::default();
            let r = self.r;
            let insts = r.block_insts(b);
            for (i, &v) in insts.iter().enumerate() {
                self.rest = &insts[i + 1..];
                self.inst(v, next)?;
            }
        }
        let stubs = std::mem::take(&mut self.stubs);
        for (label, stub) in stubs {
            self.a.bind(label);
            match stub {
                Stub::Chain { pc, site } => {
                    self.load_pc(pc);
                    self.a.store(Size::Q, ctx_mem(ctx::PC), Reg::RAX);
                    self.a.store_imm(Size::D, ctx_mem(ctx::EXIT_REASON), exit::CHAIN as i32);
                    let cross_page = (pc & !0xFFF) != (self.r.entry_pc & !0xFFF);
                    self.a.store_imm(Size::D, ctx_mem(ctx::EXIT_IMM), cross_page as i32);
                    self.a.lea_label(Reg::RAX, site);
                    self.a.store(Size::Q, ctx_mem(ctx::CHAIN_SITE), Reg::RAX);
                }
                Stub::Indirect => {
                    self.a.store(Size::Q, ctx_mem(ctx::PC), Reg::RAX);
                    self.a
                        .store_imm(Size::D, ctx_mem(ctx::EXIT_REASON), exit::INDIRECT as i32);
                }
                Stub::Pending => {
                    self.load_pc(self.r.entry_pc);
                    self.a.store(Size::Q, ctx_mem(ctx::PC), Reg::RAX);
                    self.a
                        .store_imm(Size::D, ctx_mem(ctx::EXIT_REASON), exit::PENDING as i32);
                }
                Stub::SoftTlbMiss {
                    guest_pc,
                    done,
                    val_reg,
                    imm_val,
                    size,
                    is_write,
                    unpriv,
                    is_imm,
                } => {
                    self.a.int(SOFT_TLB_INT);
                    let rip_offset = self.a.pos();
                    self.a.ud2();
                    let next_rip_offset = self.a.label_offset(done).expect("done label bound");
                    self.push_fault_site(FaultSite {
                        rip_offset,
                        next_rip_offset,
                        guest_pc,
                        disp: 0,
                        imm_val,
                        base_reg: 0xFF,
                        index_reg: 0xFF,
                        scale: 1,
                        val_reg,
                        size,
                        is_write,
                        sign_extend: false,
                        va_in_rdx: true,
                        pair_va_in_slot: false,
                        unpriv,
                        is_imm,
                        atomic_op: 0,
                        aux_reg: 0xFF,
                    });
                }
            }
            if !matches!(stub, Stub::SoftTlbMiss { .. }) {
                self.a.jmp_indirect(ctx_mem(ctx::EPILOGUE));
            }
        }
        let chain_sites = self.chain_sites;
        let fault_sites = self.fault_sites;
        let code = self.a.finish().map_err(|e| unsupported(format!("assembler: {e:?}")))?;
        Ok(Compiled {
            code,
            chain_sites,
            fault_sites,
        })
    }

    fn inst(&mut self, v: Value, next: Option<Block>) -> Result<(), CodegenError> {
        let kind = self.sel.kind[v.index()];
        if matches!(kind, Kind::Folded | Kind::Const(_)) {
            return Ok(());
        }
        if self.fused == Some(v) {
            self.fused = None;
            return Ok(());
        }
        let inst = self.r.inst(v).clone();
        match inst {
            Inst::Const { .. } => {}
            Inst::GetReg { reg } => {
                let d = self.dst(v);
                self.a.load(Size::Q, d, ctx_mem(ctx::reg(reg)));
                self.finish(v, d);
            }
            Inst::SetReg { reg, value } => {
                let m = ctx_mem(ctx::reg(reg));
                match self.opnd(value, Reg::RAX) {
                    Opnd::Imm(i) => self.a.store_imm(Size::Q, m, i),
                    Opnd::Reg(r) => self.a.store(Size::Q, m, r),
                    Opnd::Mem(_) => {
                        let r = self.reg(value, Reg::RAX);
                        self.a.store(Size::Q, m, r);
                    }
                }
            }
            Inst::GetFlags => {
                // Not folded: build the nibble N<<3 | Z<<2 | C<<1 | V.
                let d = self.dst(v);
                self.a.movzx(Size::D, Size::B, d, Rm::Mem(ctx_mem(ctx::FLAG_N)));
                self.a.shift_ri(ShiftOp::Shl, Size::D, d, 3);
                for (off, shift) in [(ctx::FLAG_Z, 2), (ctx::FLAG_C, 1), (ctx::FLAG_V, 0)] {
                    self.a.movzx(Size::D, Size::B, Reg::RAX, Rm::Mem(ctx_mem(off)));
                    if shift > 0 {
                        self.a.shift_ri(ShiftOp::Shl, Size::D, Reg::RAX, shift);
                    }
                    self.a.alu_rr(Alu::Or, Size::D, d, Reg::RAX);
                }
                self.finish(v, d);
            }
            Inst::SetFlags { flags } => self.set_flags(flags),
            Inst::GetVregHalf { reg, hi } => {
                let d = self.dst(v);
                self.a.load(Size::Q, d, ctx_mem(ctx::vreg_half(reg, hi)));
                self.finish(v, d);
            }
            Inst::SetVregHalf { reg, hi, value } => {
                self.xmm.half_written(reg);
                let m = ctx_mem(ctx::vreg_half(reg, hi));
                match self.opnd(value, Reg::RAX) {
                    Opnd::Imm(i) => self.a.store_imm(Size::Q, m, i),
                    Opnd::Reg(r) => self.a.store(Size::Q, m, r),
                    Opnd::Mem(_) => {
                        let r = self.reg(value, Reg::RAX);
                        self.a.store(Size::Q, m, r);
                    }
                }
            }
            Inst::GetPcPage => {
                let d = self.dst(v);
                self.a.load(Size::Q, d, ctx_mem(ctx::PC_PAGE));
                self.finish(v, d);
            }
            Inst::GetFpcr => {
                let d = self.dst(v);
                self.a.load(Size::D, d, ctx_mem(ctx::FPCR));
                self.finish(v, d);
            }
            Inst::SetFpcr { value } => {
                let r = self.reg(value, Reg::RAX);
                self.a.store(Size::D, ctx_mem(ctx::FPCR), r);
            }
            Inst::GetFpsr => {
                let d = self.dst(v);
                self.a.load(Size::D, d, ctx_mem(ctx::FPSR));
                self.finish(v, d);
            }
            Inst::SetFpsr { value } => {
                let r = self.reg(value, Reg::RAX);
                self.a.store(Size::D, ctx_mem(ctx::FPSR), r);
            }
            Inst::GetCasOld { hi } => {
                let d = self.dst(v);
                self.a
                    .load(Size::Q, d, ctx_mem(if hi { ctx::CAS_OLD_HI } else { ctx::CAS_OLD_LO }));
                self.finish(v, d);
            }
            Inst::CallHelper { id, imm, arg0, arg1 } => {
                if self.inline_helper(v, id, imm, arg0, arg1) {
                    return Ok(());
                }
                self.xmm = simd::XmmCache::default();
                self.move_into(Reg::RCX, arg0);
                self.move_into(Reg::RDX, arg1);
                let packed = ((id as u64) << 32) | (imm as u64);
                self.a.mov_imm(Reg::RAX, packed, false);
                self.a.call_indirect(ctx_mem(ctx::HELPER_FN));
                let d = self.dst(v);
                if d != Reg::RAX {
                    self.a.mov_rr(Size::Q, d, Reg::RAX);
                }
                self.finish(v, d);
            }
            Inst::SetExcl {
                addr,
                val_lo,
                val_hi,
                size,
            } => {
                let r = self.reg(addr, Reg::RAX);
                self.a.store(Size::Q, ctx_mem(ctx::EXCL_ADDR), r);
                let lo = self.reg(val_lo, Reg::RCX);
                self.a.store(Size::Q, ctx_mem(ctx::EXCL_VAL_LO), lo);
                let hi = self.reg(val_hi, Reg::RDX);
                self.a.store(Size::Q, ctx_mem(ctx::EXCL_VAL_HI), hi);
                self.a.store_imm(Size::B, ctx_mem(ctx::EXCL_SIZE), size as i32);
            }
            Inst::Clrex => {
                self.a.store_imm(Size::Q, ctx_mem(ctx::EXCL_ADDR), -1);
            }
            Inst::StoreExcl {
                addr,
                val_lo,
                val_hi,
                size,
                ord,
            } => self.emit_store_excl(v, addr, val_lo, val_hi, size, ord),
            Inst::AtomicRmw { op, addr, value, ord } => self.emit_atomic_rmw(v, op, addr, value, ord),
            Inst::CmpXchg {
                addr,
                expected,
                desired,
                ord,
            } => self.emit_cmpxchg(v, addr, expected, desired, ord),
            Inst::CasPair {
                addr,
                exp_lo,
                exp_hi,
                des_lo,
                des_hi,
                size,
                ord,
            } => self.emit_cas_pair(v, addr, exp_lo, exp_hi, des_lo, des_hi, size, ord),
            Inst::Unary { op, arg } => self.unary(v, op, arg)?,
            Inst::Binary { op, lhs, rhs } => self.binary(v, op, lhs, rhs)?,
            Inst::Icmp { .. } | Inst::Cond { .. } => {
                // A condition in a register: set flags, then setcc.
                let cc = self.condition(v);
                let d = self.dst(v);
                self.a.setcc(cc, d);
                self.a.movzx(Size::D, Size::B, d, Rm::Reg(d));
                self.finish(v, d);
            }
            Inst::Ext { op, arg } => self.ext(v, op, arg),
            Inst::Extract {
                arg,
                lsb,
                width,
                signed,
            } => {
                let bits = self.ty(arg).bits().max(32);
                let size = if bits == 64 { Size::Q } else { Size::D };
                let d = self.dst(v);
                self.move_into(d, arg);
                let up = bits - lsb as u32 - width as u32;
                if up > 0 {
                    self.a.shift_ri(ShiftOp::Shl, size, d, up as u8);
                }
                let down = bits - width as u32;
                if down > 0 {
                    self.a
                        .shift_ri(if signed { ShiftOp::Sar } else { ShiftOp::Shr }, size, d, down as u8);
                }
                if signed && self.ty(v).bits() < bits {
                    self.mask_to(d, self.ty(v));
                }
                self.finish(v, d);
            }
            Inst::Deposit { dst, src, lsb, width } => {
                let bits = self.ty(dst).bits().max(32);
                let size = if bits == 64 { Size::Q } else { Size::D };
                let d = self.dst(v);
                // rax = field in place.
                self.move_into(Reg::RAX, src);
                let up = bits - width as u32;
                if up > 0 {
                    self.a.shift_ri(ShiftOp::Shl, size, Reg::RAX, up as u8);
                }
                let down = bits - width as u32 - lsb as u32;
                if down > 0 {
                    self.a.shift_ri(ShiftOp::Shr, size, Reg::RAX, down as u8);
                }
                self.move_into(d, dst);
                let keep = (!(mask(width as u32) << lsb) & mask(self.ty(dst).bits())) as u64;
                if size == Size::D {
                    self.a.alu_ri(Alu::And, size, d, keep as u32 as i32);
                } else if fits_i32(keep) {
                    self.a.alu_ri(Alu::And, size, d, keep as i32);
                } else {
                    self.a.mov_imm(Reg::RCX, keep, true);
                    self.a.alu_rr(Alu::And, size, d, Reg::RCX);
                }
                self.a.alu_rr(Alu::Or, size, d, Reg::RAX);
                self.finish(v, d);
            }
            Inst::Select { cond, then, els } => {
                let size = self.op_size(v);
                let d = self.dst(v);
                self.move_into(d, els);
                let cc = if self.sel.kind[cond.index()] == Kind::Folded {
                    self.condition(cond)
                } else {
                    let c = self.reg(cond, Reg::RCX);
                    self.a.test_rr(Size::D, c, c);
                    Cc::Ne
                };
                let t = self.rm(then, Reg::RDX);
                self.a.cmov(cc, if size == Size::Q { Size::Q } else { Size::D }, d, t);
                self.finish(v, d);
            }
            Inst::Adc { lhs, rhs, carry } | Inst::Sbc { lhs, rhs, carry } => {
                let sub = matches!(inst, Inst::Sbc { .. });
                let size = self.op_size(v);
                let d = self.dst(v);
                self.move_into(d, lhs);
                let c = self.reg(carry, Reg::RCX);
                let b = self.opnd(rhs, Reg::RDX);
                self.a.bt_ri(Size::D, c, 0);
                if sub {
                    self.a.cmc();
                }
                self.alu(if sub { Alu::Sbb } else { Alu::Adc }, size, d, b);
                self.finish(v, d);
            }
            Inst::AddFlags { lhs, rhs }
            | Inst::SubFlags { lhs, rhs }
            | Inst::AdcFlags { lhs, rhs, .. }
            | Inst::SbcFlags { lhs, rhs, .. } => {
                let size = self.op_size(lhs);
                match inst {
                    Inst::SubFlags { .. } => {
                        let a = self.reg(lhs, Reg::RAX);
                        let b = self.opnd(rhs, Reg::RDX);
                        self.alu(Alu::Cmp, size, a, b);
                    }
                    Inst::AddFlags { .. } => {
                        self.move_into(Reg::RAX, lhs);
                        let b = self.opnd(rhs, Reg::RDX);
                        self.alu(Alu::Add, size, Reg::RAX, b);
                    }
                    Inst::AdcFlags { carry, .. } | Inst::SbcFlags { carry, .. } => {
                        let sub = matches!(inst, Inst::SbcFlags { .. });
                        self.move_into(Reg::RAX, lhs);
                        let c = self.reg(carry, Reg::RCX);
                        let b = self.opnd(rhs, Reg::RDX);
                        self.a.bt_ri(Size::D, c, 0);
                        if sub {
                            self.a.cmc();
                        }
                        self.alu(if sub { Alu::Sbb } else { Alu::Adc }, size, Reg::RAX, b);
                    }
                    _ => unreachable!(),
                }
                if self.sel.kind[v.index()] == Kind::Reg {
                    self.materialize_flags(v, polarity(&inst));
                }
            }
            Inst::LogicFlags { arg } => {
                let size = self.op_size(arg);
                let a = self.reg(arg, Reg::RAX);
                self.a.test_rr(size, a, a);
                if self.sel.kind[v.index()] == Kind::Reg {
                    self.materialize_flags(v, Polarity::Logic);
                }
            }
            Inst::FlagsPack { flags } => {
                let d = self.dst(v);
                self.move_into(d, flags);
                self.a.shift_ri(ShiftOp::Shl, Size::Q, d, 28);
                self.finish(v, d);
            }
            Inst::FlagsUnpack { arg } => {
                let d = self.dst(v);
                self.move_into(d, arg);
                self.a.shift_ri(ShiftOp::Shr, Size::Q, d, 28);
                self.a.alu_ri(Alu::And, Size::D, d, 0xF);
                self.finish(v, d);
            }
            Inst::Load { unpriv, .. } => self.emit_guest_load(v, unpriv),
            Inst::Store { value, ord, unpriv, .. } => self.emit_guest_store(v, value, ord, unpriv),
            Inst::Fence { kind } => {
                if kind == FenceKind::Full {
                    self.a.mfence();
                }
            }
            Inst::Br { target } => {
                if Some(target) != next {
                    self.a.jmp(self.labels[target.index()]);
                }
            }
            Inst::CondBr { cond, then, els } => {
                let cc = if self.sel.kind[cond.index()] == Kind::Folded {
                    self.condition(cond)
                } else {
                    let c = self.reg(cond, Reg::RCX);
                    self.a.test_rr(Size::D, c, c);
                    Cc::Ne
                };
                if Some(then) == next {
                    self.a.jcc(cc.invert(), self.labels[els.index()]);
                } else {
                    self.a.jcc(cc, self.labels[then.index()]);
                    if Some(els) != next {
                        self.a.jmp(self.labels[els.index()]);
                    }
                }
            }
            // The same code may run at several addresses, and what is mapped at an offset outside this page differs
            // between them, so such an exit cannot be chained.
            Inst::ExitDirect { pc } if self.r.relocatable && pc >= 0x1000 => {
                self.load_pc(pc);
                self.exit_to_rax();
            }
            Inst::ExitDirect { pc } => {
                // The rel32 field is 4-byte aligned so the runtime can patch it with one atomic store.
                self.a.align(4, 1);
                let stub = self.a.new_label();
                let at = self.a.jmp_rel32(stub);
                let site = self.a.new_label();
                self.a.bind_at(site, at);
                self.stubs.push((stub, Stub::Chain { pc, site }));
                self.chain_sites.push((at, pc));
            }
            Inst::ExitIndirect { target } => {
                self.move_into(Reg::RAX, target);
                self.exit_to_rax();
            }
            Inst::ExitException { kind, pc, imm } => {
                let index = ExceptionKind::ALL.iter().position(|&k| k == kind).expect("listed") as u32;
                self.load_pc(pc);
                self.a.store(Size::Q, ctx_mem(ctx::PC), Reg::RAX);
                self.a.store_imm(
                    Size::D,
                    ctx_mem(ctx::EXIT_REASON),
                    (exit::EXCEPTION | index << 8) as i32,
                );
                self.a.store_imm(Size::D, ctx_mem(ctx::EXIT_IMM), imm as i32);
                self.a.jmp_indirect(ctx_mem(ctx::EPILOGUE));
            }
        }
        Ok(())
    }

    /// Loads the guest address that `pc` (an address stored in the region) stands for into `rax`.
    fn load_pc(&mut self, pc: u64) {
        if !self.r.relocatable {
            self.a.mov_imm(Reg::RAX, pc, false);
            return;
        }
        // Offsets come from direct branches, which reach at most 128 MiB.
        let offset = i32::try_from(pc as i64).expect("branch offset fits in 32 bits");
        self.a.load(Size::Q, Reg::RAX, ctx_mem(ctx::PC_PAGE));
        if offset != 0 {
            self.a.alu_ri(Alu::Add, Size::Q, Reg::RAX, offset);
        }
    }

    /// Leaves the region to the guest address in `rax`, through the lookup table.
    fn exit_to_rax(&mut self) {
        self.a.mov_rr(Size::Q, Reg::RCX, Reg::RAX);
        self.a.shift_ri(ShiftOp::Shr, Size::Q, Reg::RCX, 2);
        self.a
            .alu_ri(Alu::And, Size::D, Reg::RCX, (abi::LOOKUP_ENTRIES - 1) as i32);
        self.a.shift_ri(ShiftOp::Shl, Size::D, Reg::RCX, 4);
        self.a.alu_rm(Alu::Add, Size::Q, Reg::RCX, ctx_mem(ctx::LOOKUP));
        self.a.alu_rm(Alu::Cmp, Size::Q, Reg::RAX, Mem::base(Reg::RCX, 0));
        let miss = self.a.new_label();
        self.a.jcc(Cc::Ne, miss);
        if self.r.relocatable {
            self.a.alu_ri(Alu::And, Size::Q, Reg::RAX, -0x1000);
            self.a.store(Size::Q, ctx_mem(ctx::PC_PAGE), Reg::RAX);
        }
        self.a.jmp_indirect(Mem::base(Reg::RCX, 8));
        self.stubs.push((miss, Stub::Indirect));
    }

    /// Zero-extends the low `ty.bits()` bits of `d` in place (for `i1`/`i8`/`i16` results of wider operations).
    fn mask_to(&mut self, d: Reg, ty: Type) {
        match ty.bits() {
            1 => self.a.alu_ri(Alu::And, Size::D, d, 1),
            8 => self.a.movzx(Size::D, Size::B, d, Rm::Reg(d)),
            16 => self.a.movzx(Size::D, Size::W, d, Rm::Reg(d)),
            32 => self.a.mov_rr(Size::D, d, d),
            _ => {}
        }
    }

    fn unary(&mut self, v: Value, op: UnaryOp, arg: Value) -> Result<(), CodegenError> {
        let ty = self.ty(v);
        if !matches!(ty, Type::I32 | Type::I64) {
            return Err(unsupported(format!("{op} on {ty}")));
        }
        let size = self.op_size(v);
        let d = self.dst(v);
        match op {
            UnaryOp::Not | UnaryOp::Neg => {
                self.move_into(d, arg);
                self.a
                    .unary(if op == UnaryOp::Not { Unary::Not } else { Unary::Neg }, size, d);
            }
            UnaryOp::Clz | UnaryOp::Ctz | UnaryOp::Popcnt => {
                let src = self.rm(arg, Reg::RCX);
                match op {
                    UnaryOp::Clz => self.a.lzcnt(size, d, src),
                    UnaryOp::Ctz => self.a.tzcnt(size, d, src),
                    _ => self.a.popcnt(size, d, src),
                }
            }
            UnaryOp::Bswap => {
                self.move_into(d, arg);
                self.a.bswap(size, d);
            }
            UnaryOp::Rbit => {
                self.move_into(d, arg);
                self.a.bswap(size, d);
                for (m, s) in [
                    (0x0F0F_0F0F_0F0F_0F0Fu64, 4u8),
                    (0x3333_3333_3333_3333, 2),
                    (0x5555_5555_5555_5555, 1),
                ] {
                    let m = if size == Size::D { m & 0xffff_ffff } else { m };
                    self.a.mov_imm(Reg::RAX, m, false);
                    self.a.mov_rr(size, Reg::RCX, d);
                    self.a.shift_ri(ShiftOp::Shr, size, Reg::RCX, s);
                    self.a.alu_rr(Alu::And, size, Reg::RCX, Reg::RAX);
                    self.a.alu_rr(Alu::And, size, d, Reg::RAX);
                    self.a.shift_ri(ShiftOp::Shl, size, d, s);
                    self.a.alu_rr(Alu::Or, size, d, Reg::RCX);
                }
            }
        }
        self.finish(v, d);
        Ok(())
    }

    fn binary(&mut self, v: Value, op: BinaryOp, lhs: Value, rhs: Value) -> Result<(), CodegenError> {
        let ty = self.ty(v);
        if !matches!(ty, Type::I32 | Type::I64) {
            return Err(unsupported(format!("{op} on {ty}")));
        }
        let size = self.op_size(v);
        let bits = ty.bits();
        let d = self.dst(v);
        // `d` may be the register of `rhs`, which moving `lhs` there would overwrite.
        let (lhs, rhs) = if is_commutative(op) && self.loc[rhs.index()] == Loc::Reg(d) {
            (rhs, lhs)
        } else {
            (lhs, rhs)
        };
        match op {
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::And | BinaryOp::Or | BinaryOp::Xor => {
                let alu = match op {
                    BinaryOp::Add => Alu::Add,
                    BinaryOp::Sub => Alu::Sub,
                    BinaryOp::And => Alu::And,
                    BinaryOp::Or => Alu::Or,
                    _ => Alu::Xor,
                };
                self.move_into(d, lhs);
                let b = self.opnd(rhs, Reg::RCX);
                self.alu(alu, size, d, b);
            }
            BinaryOp::Andn => {
                // lhs & !rhs = andn(rhs, lhs)
                let b = self.reg(rhs, Reg::RCX);
                let a = self.rm(lhs, Reg::RDX);
                self.a.andn(size, d, b, a);
            }
            BinaryOp::Mul => {
                self.move_into(d, lhs);
                let b = self.rm(rhs, Reg::RCX);
                self.a.imul_rr(size, d, b);
            }
            BinaryOp::Umulh | BinaryOp::Smulh => {
                self.move_into(Reg::RAX, lhs);
                let b = self.rm(rhs, Reg::RCX);
                self.a
                    .unary(if op == BinaryOp::Umulh { Unary::Mul } else { Unary::Imul }, size, b);
                self.a.mov_rr(size, d, Reg::RDX);
            }
            BinaryOp::Udiv | BinaryOp::Sdiv => {
                let b = self.reg(rhs, Reg::RCX);
                self.move_into(Reg::RAX, lhs);
                let (zero, neg, done) = (self.a.new_label(), self.a.new_label(), self.a.new_label());
                self.a.test_rr(size, b, b);
                self.a.jcc(Cc::E, zero);
                if op == BinaryOp::Sdiv {
                    self.a.alu_ri(Alu::Cmp, size, b, -1);
                    self.a.jcc(Cc::E, neg);
                    self.a.cqo(size);
                    self.a.unary(Unary::Idiv, size, b);
                } else {
                    self.a.alu_rr(Alu::Xor, Size::D, Reg::RDX, Reg::RDX);
                    self.a.unary(Unary::Div, size, b);
                }
                self.a.mov_rr(size, d, Reg::RAX);
                self.a.jmp(done);
                self.a.bind(zero);
                self.a.alu_rr(Alu::Xor, Size::D, d, d);
                if op == BinaryOp::Sdiv {
                    self.a.jmp(done);
                    self.a.bind(neg);
                    self.a.mov_rr(size, d, Reg::RAX);
                    self.a.unary(Unary::Neg, size, d);
                } else {
                    self.a.bind(neg);
                }
                self.a.bind(done);
            }
            BinaryOp::Shl | BinaryOp::Lshr | BinaryOp::Ashr | BinaryOp::Ror => {
                if let Some(c) = self.konst(rhs) {
                    let amt = (c % bits as u64) as u8;
                    if op == BinaryOp::Ror {
                        let src = self.rm(lhs, Reg::RCX);
                        self.a.rorx(size, d, src, amt);
                    } else {
                        self.move_into(d, lhs);
                        if amt != 0 {
                            let sop = match op {
                                BinaryOp::Shl => ShiftOp::Shl,
                                BinaryOp::Lshr => ShiftOp::Shr,
                                _ => ShiftOp::Sar,
                            };
                            self.a.shift_ri(sop, size, d, amt);
                        }
                    }
                } else if op == BinaryOp::Ror {
                    self.move_into(Reg::RCX, rhs);
                    self.move_into(d, lhs);
                    self.a.shift_cl(ShiftOp::Ror, size, d);
                } else {
                    let count = self.reg(rhs, Reg::RCX);
                    let src = self.rm(lhs, Reg::RDX);
                    let x = match op {
                        BinaryOp::Shl => ShiftX::Shlx,
                        BinaryOp::Lshr => ShiftX::Shrx,
                        _ => ShiftX::Sarx,
                    };
                    self.a.shiftx(x, size, d, src, count);
                }
            }
        }
        self.finish(v, d);
        Ok(())
    }

    fn ext(&mut self, v: Value, op: ExtOp, arg: Value) {
        let (from, to) = (self.ty(arg), self.ty(v));
        let d = self.dst(v);
        match op {
            ExtOp::Zext => self.move_into(d, arg),
            ExtOp::Trunc => {
                let src = self.rm(arg, Reg::RCX);
                match (to.bits(), src) {
                    (32, Rm::Reg(r)) => self.a.mov_rr(Size::D, d, r),
                    (32, Rm::Mem(m)) => self.a.load(Size::D, d, m),
                    (8 | 16, _) => self.a.movzx(Size::D, size_of_bits(to.bits()), d, src),
                    _ => {
                        self.move_into(d, arg);
                        self.mask_to(d, to);
                    }
                }
            }
            ExtOp::Sext => {
                let dsize = if to.bits() > 32 { Size::Q } else { Size::D };
                match from.bits() {
                    1 => {
                        self.move_into(d, arg);
                        self.a.unary(Unary::Neg, dsize, d);
                    }
                    8 | 16 | 32 => {
                        let src = self.rm(arg, Reg::RCX);
                        let ssize = size_of_bits(from.bits());
                        if ssize == Size::D && dsize == Size::D {
                            self.move_into(d, arg);
                        } else {
                            self.a.movsx(dsize, ssize, d, src);
                        }
                    }
                    _ => self.move_into(d, arg),
                }
                if to.bits() < 32 {
                    self.mask_to(d, to);
                }
            }
        }
        self.finish(v, d);
    }

    /// Sets EFLAGS for condition `c` (an `icmp` or `cond`) and returns the x86 condition that holds when it is
    /// true. Uses `rax`, `rcx`, `rdx` as scratch.
    fn condition(&mut self, c: Value) -> Cc {
        match *self.r.inst(c) {
            Inst::Icmp { cc, lhs, rhs } => {
                let size = size_of_bits(self.ty(lhs).bits());
                let (lhs, rhs, cc) = if self.konst(lhs).is_some() && self.konst(rhs).is_none() {
                    (rhs, lhs, cc.swap())
                } else {
                    (lhs, rhs, cc)
                };
                let a = self.reg(lhs, Reg::RCX);
                let b = self.opnd(rhs, Reg::RDX);
                match (b, size) {
                    (Opnd::Imm(i), _) => self.a.alu_ri(Alu::Cmp, size, a, i),
                    (Opnd::Reg(r), _) => self.a.alu_rr(Alu::Cmp, size, a, r),
                    (Opnd::Mem(m), _) => self.a.alu_rm(Alu::Cmp, size, a, m),
                }
                icmp_cc(cc)
            }
            Inst::Cond { flags, cc } => match self.sel.kind[flags.index()] {
                Kind::Eflags => eflags_cc(polarity(self.r.inst(flags)), cc).expect("checked in selection"),
                Kind::Folded => self.cond_from_context(cc),
                _ => {
                    let f = self.reg(flags, Reg::RDX);
                    self.cond_from_nibble(f, cc)
                }
            },
            _ => unreachable!("not a condition"),
        }
    }

    fn cond_from_context(&mut self, cc: Cond) -> Cc {
        let byte = |off| ctx_mem(off);
        match cc {
            Cond::Eq | Cond::Ne | Cond::Cs | Cond::Cc | Cond::Mi | Cond::Pl | Cond::Vs | Cond::Vc => {
                let off = match cc {
                    Cond::Eq | Cond::Ne => ctx::FLAG_Z,
                    Cond::Cs | Cond::Cc => ctx::FLAG_C,
                    Cond::Mi | Cond::Pl => ctx::FLAG_N,
                    _ => ctx::FLAG_V,
                };
                self.a.alu_ri(Alu::Cmp, Size::B, byte(off), 0);
                if matches!(cc, Cond::Eq | Cond::Cs | Cond::Mi | Cond::Vs) {
                    Cc::Ne
                } else {
                    Cc::E
                }
            }
            Cond::Hi | Cond::Ls => {
                self.a.load(Size::B, Reg::RAX, byte(ctx::FLAG_C));
                self.a.alu_rm(Alu::Cmp, Size::B, Reg::RAX, byte(ctx::FLAG_Z));
                if cc == Cond::Hi { Cc::A } else { Cc::Be }
            }
            Cond::Ge | Cond::Lt => {
                self.a.load(Size::B, Reg::RAX, byte(ctx::FLAG_N));
                self.a.alu_rm(Alu::Cmp, Size::B, Reg::RAX, byte(ctx::FLAG_V));
                if cc == Cond::Ge { Cc::E } else { Cc::Ne }
            }
            Cond::Gt | Cond::Le => {
                self.a.load(Size::B, Reg::RAX, byte(ctx::FLAG_N));
                self.a.alu_rm(Alu::Xor, Size::B, Reg::RAX, byte(ctx::FLAG_V));
                self.a.alu_rm(Alu::Or, Size::B, Reg::RAX, byte(ctx::FLAG_Z));
                if cc == Cond::Gt { Cc::E } else { Cc::Ne }
            }
            Cond::Al | Cond::Nv => {
                self.a.alu_rr(Alu::Xor, Size::D, Reg::RAX, Reg::RAX);
                Cc::E
            }
        }
    }

    fn cond_from_nibble(&mut self, f: Reg, cc: Cond) -> Cc {
        let bit = |cc| match cc {
            Cond::Eq | Cond::Ne => 4,
            Cond::Cs | Cond::Cc => 2,
            Cond::Mi | Cond::Pl => 8,
            _ => 1,
        };
        match cc {
            Cond::Eq | Cond::Ne | Cond::Cs | Cond::Cc | Cond::Mi | Cond::Pl | Cond::Vs | Cond::Vc => {
                self.a.test_ri(Size::D, f, bit(cc));
                if matches!(cc, Cond::Eq | Cond::Cs | Cond::Mi | Cond::Vs) {
                    Cc::Ne
                } else {
                    Cc::E
                }
            }
            Cond::Hi | Cond::Ls => {
                self.a.mov_rr(Size::D, Reg::RAX, f);
                self.a.alu_ri(Alu::And, Size::D, Reg::RAX, 6);
                self.a.alu_ri(Alu::Cmp, Size::D, Reg::RAX, 2);
                if cc == Cond::Hi { Cc::E } else { Cc::Ne }
            }
            Cond::Ge | Cond::Lt => {
                self.a.mov_rr(Size::D, Reg::RAX, f);
                self.a.shift_ri(ShiftOp::Shr, Size::D, Reg::RAX, 3);
                self.a.alu_rr(Alu::Xor, Size::D, Reg::RAX, f);
                self.a.test_ri(Size::D, Reg::RAX, 1);
                if cc == Cond::Ge { Cc::E } else { Cc::Ne }
            }
            Cond::Gt | Cond::Le => {
                self.a.mov_rr(Size::D, Reg::RAX, f);
                self.a.shift_ri(ShiftOp::Shr, Size::D, Reg::RAX, 3);
                self.a.alu_rr(Alu::Xor, Size::D, Reg::RAX, f);
                self.a.mov_rr(Size::D, Reg::RCX, f);
                self.a.shift_ri(ShiftOp::Shr, Size::D, Reg::RCX, 2);
                self.a.alu_rr(Alu::Or, Size::D, Reg::RAX, Reg::RCX);
                self.a.test_ri(Size::D, Reg::RAX, 1);
                if cc == Cond::Gt { Cc::E } else { Cc::Ne }
            }
            Cond::Al | Cond::Nv => {
                self.a.alu_rr(Alu::Xor, Size::D, Reg::RAX, Reg::RAX);
                Cc::E
            }
        }
    }

    /// Builds the NZCV nibble of flags producer `v` from EFLAGS.
    fn materialize_flags(&mut self, v: Value, p: Polarity) {
        let d = self.dst(v);
        self.a.setcc(Cc::S, Reg::RAX);
        self.a.setcc(Cc::E, Reg::RCX);
        match p {
            Polarity::Add => self.a.setcc(Cc::B, Reg::RDX),
            Polarity::Sub => self.a.setcc(Cc::Ae, Reg::RDX),
            Polarity::Logic => {}
        }
        if p != Polarity::Logic {
            self.a.setcc(Cc::O, d);
            self.a.movzx(Size::D, Size::B, d, Rm::Reg(d));
            self.a.movzx(Size::D, Size::B, Reg::RDX, Rm::Reg(Reg::RDX));
            self.a.alu_rr(Alu::Add, Size::D, Reg::RDX, Reg::RDX);
            self.a.alu_rr(Alu::Or, Size::D, d, Reg::RDX);
        } else {
            self.a.alu_rr(Alu::Xor, Size::D, d, d);
        }
        self.a.movzx(Size::D, Size::B, Reg::RAX, Rm::Reg(Reg::RAX));
        self.a.movzx(Size::D, Size::B, Reg::RCX, Rm::Reg(Reg::RCX));
        self.a.shift_ri(ShiftOp::Shl, Size::D, Reg::RAX, 3);
        self.a.shift_ri(ShiftOp::Shl, Size::D, Reg::RCX, 2);
        self.a.alu_rr(Alu::Or, Size::D, d, Reg::RAX);
        self.a.alu_rr(Alu::Or, Size::D, d, Reg::RCX);
        self.finish(v, d);
    }

    fn set_flags(&mut self, flags: Value) {
        let byte = |off| ctx_mem(off);
        match self.sel.kind[flags.index()] {
            Kind::Eflags => {
                let p = polarity(self.r.inst(flags));
                self.a.setcc(Cc::S, byte(ctx::FLAG_N));
                self.a.setcc(Cc::E, byte(ctx::FLAG_Z));
                match p {
                    Polarity::Add => self.a.setcc(Cc::B, byte(ctx::FLAG_C)),
                    Polarity::Sub => self.a.setcc(Cc::Ae, byte(ctx::FLAG_C)),
                    Polarity::Logic => self.a.store_imm(Size::B, byte(ctx::FLAG_C), 0),
                }
                if p == Polarity::Logic {
                    self.a.store_imm(Size::B, byte(ctx::FLAG_V), 0);
                } else {
                    self.a.setcc(Cc::O, byte(ctx::FLAG_V));
                }
            }
            Kind::Const(c) => {
                for (bit, off) in [(3, ctx::FLAG_N), (2, ctx::FLAG_Z), (1, ctx::FLAG_C), (0, ctx::FLAG_V)] {
                    self.a.store_imm(Size::B, byte(off), ((c >> bit) & 1) as i32);
                }
            }
            _ => {
                let f = self.reg(flags, Reg::RAX);
                for (bit, off) in [(3, ctx::FLAG_N), (2, ctx::FLAG_Z), (1, ctx::FLAG_C), (0, ctx::FLAG_V)] {
                    self.a.bt_ri(Size::D, f, bit);
                    self.a.setcc(Cc::B, byte(off));
                }
            }
        }
    }
}
