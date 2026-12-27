//! Lifter: decoded A64 instructions to Luigi IR.

use luigi_helpers::HelperId;
use luigi_ir::{
    AlignCheck, AtomicOp, BinaryOp, Builder, Cond, ExceptionKind, FenceKind, GuestReg, IntCC, Ordering, PlainSysReg,
    Region, Type, UnaryOp, Value,
};
use luigi_mmu::sys::{SysOp, sys_op};

use crate::decode::decode;
use crate::insn::*;

/// Guest page size: blocks never cross a page boundary, so translations can be invalidated per page.
pub const PAGE_SIZE: u64 = 4096;

/// Lifts the guest block starting at `pc` into a region.
///
/// The block ends at the first branch, exception-generating or UNDEFINED instruction, `ISB`, `WFI`/`WFE`, at a
/// page boundary, or after `max_insns` instructions. `fetch` returns the instruction word at a guest address, or
/// `None` if it cannot be fetched (the region then ends with an `insn_abort` exit at that address).
pub fn lift_block(pc: u64, max_insns: usize, fetch: &mut dyn FnMut(u64) -> Option<u32>) -> Region {
    lift_block_with(pc, max_insns, LiftConfig::default(), fetch)
}

/// The CPU state that a block is lifted for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LiftConfig {
    /// `CPACR_EL1.FPEN` allows FP/AdvSIMD instructions. If not, the first one becomes an `ExceptionKind::FpTrap`.
    pub fp_enabled: bool,
    /// The Exception level, to access [`PlainSysReg`]s in the block. `None` makes every such access an exception exit.
    pub el: Option<u8>,
    /// `PSTATE.SP` is 0 at EL1: `SP_EL0` is the stack pointer, so accessing it as a system register must reach the
    /// stub, which raises UNDEFINED.
    pub sp_el0_in_use: bool,
    /// The VM has several vCPUs, so `DSB` must wait for them ([`FenceKind::Dsb`]).
    pub smp: bool,
    /// `DC ZVA` is allowed. If not, it becomes an exception exit.
    pub dc_zva: bool,
    /// Cleaning the data cache by address is allowed. If not, it becomes an exception exit.
    pub dc_clean: bool,
    /// Every load and store must be aligned (`SCTLR_EL1.A`, or the MMU is off). Exclusive and ordered accesses are
    /// checked without it.
    pub check_align: bool,
    /// An SP base must be 16-byte aligned (`SCTLR_EL1.SA` or `SA0`).
    pub check_sp: bool,
    /// `DC ZVA` faults, because the MMU is off and all data accesses are to Device memory.
    pub zva_faults: bool,
}

impl Default for LiftConfig {
    fn default() -> LiftConfig {
        LiftConfig {
            fp_enabled: true,
            el: None,
            sp_el0_in_use: false,
            smp: false,
            dc_zva: true,
            dc_clean: true,
            check_align: false,
            check_sp: false,
            zva_faults: false,
        }
    }
}

/// Like [`lift_block`], for a given CPU state.
pub fn lift_block_with(
    pc: u64,
    max_insns: usize,
    config: LiftConfig,
    fetch: &mut dyn FnMut(u64) -> Option<u32>,
) -> Region {
    lift(Builder::new(pc), max_insns, config, fetch)
}

/// Like [`lift_block_with`], but the region is relocatable ([`Region::relocatable`]): it can run wherever a
/// page with the same contents is mapped.
pub fn lift_block_relocatable(
    pc: u64,
    max_insns: usize,
    config: LiftConfig,
    fetch: &mut dyn FnMut(u64) -> Option<u32>,
) -> Region {
    let page = pc & !(PAGE_SIZE - 1);
    let builder = Builder::new_relocatable(pc - page);
    lift(builder, max_insns, config, &mut |offset| {
        fetch(page.wrapping_add(offset))
    })
}

/// Most side exits (taken paths of conditional branches) that one superblock may have.
pub const MAX_SIDE_EXITS: usize = 12;

/// How lifting one instruction continues the region.
enum Flow {
    /// The next instruction is at `pc + 4`, in the current block.
    Next,
    /// Lifting continues at another guest address in the same block (an unconditional branch).
    Jump(u64),
    /// The instruction ended the region, so its block has a terminator.
    End,
}

fn lift(builder: Builder, max_insns: usize, config: LiftConfig, fetch: &mut dyn FnMut(u64) -> Option<u32>) -> Region {
    let entry_page = builder.region().entry_pc & !(PAGE_SIZE - 1);
    let mut pc = builder.region().entry_pc;
    let mut lifter = Lifter {
        b: builder,
        config,
        entry_page,
        visited: [0; 16],
        side_exits: 0,
        sp_checked: false,
    };
    let max_insns = max_insns.max(1);
    let mut count = 0;
    loop {
        if count >= max_insns || !lifter.same_page(pc) || lifter.is_visited(pc) {
            lifter.b.exit_direct(pc);
            return lifter.b.finish();
        }
        lifter.mark_visited(pc);
        lifter.b.set_current_pc(pc);
        let Some(word) = fetch(pc) else {
            lifter.b.exit_exception(ExceptionKind::InsnAbort, pc, 0);
            return lifter.b.finish();
        };
        let insn = decode(word);
        if !lifter.config.fp_enabled && insn.is_fp_simd() {
            lifter.b.exit_exception(ExceptionKind::FpTrap, pc, 0);
            return lifter.b.finish();
        }
        count += 1;
        match lifter.insn(insn, word, pc) {
            Flow::Next => pc = pc.wrapping_add(4),
            Flow::Jump(target) => pc = target,
            Flow::End => return lifter.b.finish(),
        }
    }
}

struct Lifter {
    b: Builder,
    config: LiftConfig,
    /// Page of the region's entry PC: every instruction and side exit stays inside it.
    entry_page: u64,
    /// One bit per instruction slot in the page, so no guest instruction is lifted twice.
    visited: [u64; 16],
    side_exits: usize,
    /// SP passed its alignment check and has only moved by multiples of 16 since, so it needs no other check.
    sp_checked: bool,
}

/// Returns the plain system register that `reg` encodes, if the CPU state of `config` may access it.
fn plain_sysreg(reg: SysReg, config: &LiftConfig, write: bool) -> Option<GuestReg> {
    let (reg, el0) = match reg {
        SysReg::SP_EL0 if config.sp_el0_in_use => return None,
        SysReg::SP_EL0 => (PlainSysReg::SpEl0, false),
        SysReg::TPIDR_EL0 => (PlainSysReg::TpidrEl0, true),
        SysReg::TPIDRRO_EL0 => (PlainSysReg::TpidrroEl0, !write),
        SysReg::TPIDR_EL1 => (PlainSysReg::TpidrEl1, false),
        SysReg::ELR_EL1 => (PlainSysReg::ElrEl1, false),
        SysReg::SPSR_EL1 => (PlainSysReg::SpsrEl1, false),
        SysReg::ESR_EL1 => (PlainSysReg::EsrEl1, false),
        SysReg::FAR_EL1 => (PlainSysReg::FarEl1, false),
        // Writes are not plain: see `Lifter::set_daif`.
        SysReg::DAIF if !write => (PlainSysReg::Daif, false),
        _ => return None,
    };
    (config.el? != 0 || el0).then_some(GuestReg::Sys(reg))
}

/// The bits of `DAIF`.
const DAIF_MASK: u64 = 0xF << 6;

/// Bytes that `DC ZVA` clears (`DCZID_EL0.BS`).
const ZVA_SIZE: u64 = 64;

const fn ty(sf: bool) -> Type {
    if sf { Type::I64 } else { Type::I32 }
}

impl Lifter {
    /// Reads `Xn` (31 = SP if `sp`, else the zero register) as `i64`.
    fn x(&mut self, r: u8, sp: bool) -> Value {
        match (r, sp) {
            (31, true) => self.b.get_reg(GuestReg::Sp),
            (31, false) => self.b.i64(0),
            _ => self.b.get_reg(GuestReg::X(r)),
        }
    }

    /// Reads `Wn` or `Xn` depending on `sf`.
    fn r(&mut self, sf: bool, r: u8, sp: bool) -> Value {
        let x = self.x(r, sp);
        self.b.trunc(x, ty(sf))
    }

    /// Writes `Wn` (zero-extended) or `Xn`; writes to the zero register are dropped.
    fn set(&mut self, r: u8, v: Value, sp: bool) {
        let v = self.b.zext(v, Type::I64);
        match (r, sp) {
            (31, true) => {
                self.sp_checked = false;
                self.b.set_reg(GuestReg::Sp, v);
            }
            (31, false) => {}
            _ => self.b.set_reg(GuestReg::X(r), v),
        }
    }

    /// Lifts a `SYS` instruction that translated code runs itself; false if the stub has to.
    fn inline_sys(&mut self, op: Option<SysOp>, rt: u8) -> bool {
        match op {
            Some(SysOp::DcZva) if self.config.dc_zva => {
                let va = self.x(rt, false);
                let align = self.b.i64(!(ZVA_SIZE - 1));
                let line = self.b.and(va, align);
                if self.config.zva_faults {
                    self.b.check_align(va, AlignCheck::Zva);
                }
                let zero = self.b.i64(0);
                for offset in (0..ZVA_SIZE).step_by(8) {
                    let offset = self.b.i64(offset);
                    let addr = self.b.add(line, offset);
                    self.b.store(addr, zero, Ordering::Plain);
                }
                true
            }
            // The host's caches are coherent.
            Some(SysOp::DcClean) => self.config.dc_clean,
            Some(SysOp::DcPrivileged) => self.config.el == Some(1),
            _ => false,
        }
    }

    /// Writes `v`, which is the old value of register `r` plus `delta`, to `Xr|SP`.
    fn set_moved(&mut self, r: u8, v: Value, delta: u64) {
        let keep = self.sp_checked && delta.is_multiple_of(16);
        self.set(r, v, true);
        if r == 31 {
            self.sp_checked = keep;
        }
    }

    /// Checks SP before an access whose base register is `rn`, with value `base`. It comes before the check of the
    /// address, which has lower priority.
    fn check_sp(&mut self, rn: u8, base: Value) {
        if self.config.check_sp && rn == 31 && !self.sp_checked {
            self.b.check_align(base, AlignCheck::Sp);
            self.sp_checked = true;
        }
    }

    /// Checks an access that `SCTLR_EL1.A` covers: `size` bytes is its element (of a pair, one register).
    fn check_align(&mut self, addr: Value, size: u8, write: bool) {
        if self.config.check_align {
            self.check_always(addr, size, write);
        }
    }

    /// Checks an access that must be aligned whatever `SCTLR_EL1.A` says. `size` bytes is the whole access.
    fn check_always(&mut self, addr: Value, size: u8, write: bool) {
        if size > 1 {
            self.b.check_align(addr, AlignCheck::Data { size, write });
        }
    }

    fn konst(&mut self, sf: bool, v: u64) -> Value {
        self.b.iconst(ty(sf), v as u128)
    }

    fn shifted(&mut self, sf: bool, v: Value, shift: Shift, amount: u8) -> Value {
        if amount == 0 {
            return v;
        }
        let amt = self.konst(sf, amount as u64);
        let op = match shift {
            Shift::Lsl => BinaryOp::Shl,
            Shift::Lsr => BinaryOp::Lshr,
            Shift::Asr => BinaryOp::Ashr,
            Shift::Ror => BinaryOp::Ror,
        };
        self.b.binary(op, v, amt)
    }

    /// Arm ARM `ExtendReg(m, extend, shift)` at the operation width.
    fn extended(&mut self, sf: bool, rm: u8, extend: Extend, shift: u8) -> Value {
        let (len, signed) = extend.field();
        let x = self.x(rm, false);
        let field = if len < 64 {
            self.b.extract(x, 0, len as u8, signed)
        } else {
            x
        };
        let v = self.b.trunc(field, ty(sf));
        self.shifted(sf, v, Shift::Lsl, shift)
    }

    fn nzcv_cond(&mut self, cond: u8) -> Option<Value> {
        let cc = Cond::from_bits(cond as u32);
        if matches!(cc, Cond::Al | Cond::Nv) {
            return None;
        }
        let f = self.b.get_flags();
        Some(self.b.cond(f, cc))
    }

    fn same_page(&self, pc: u64) -> bool {
        (pc & !(PAGE_SIZE - 1)) == self.entry_page
    }

    fn is_visited(&self, pc: u64) -> bool {
        let slot = ((pc & (PAGE_SIZE - 1)) >> 2) as usize;
        slot < 1024 && (self.visited[slot / 64] >> (slot % 64)) & 1 != 0
    }

    fn mark_visited(&mut self, pc: u64) {
        let slot = ((pc & (PAGE_SIZE - 1)) >> 2) as usize;
        if slot < 1024 {
            self.visited[slot / 64] |= 1 << (slot % 64);
        }
    }

    fn can_continue(&self, pc: u64) -> bool {
        self.same_page(pc) && !self.is_visited(pc)
    }

    /// Ends the region with a two-way branch on `cond` to `taken` / `not_taken`.
    fn branch(&mut self, cond: Value, taken: u64, not_taken: u64) {
        let (t, f) = (self.b.create_block(), self.b.create_block());
        self.b.cond_br(cond, t, f);
        self.b.switch_to(t);
        self.b.exit_direct(taken);
        self.b.switch_to(f);
        self.b.exit_direct(not_taken);
    }

    /// Makes `taken` a side exit and continues lifting along the fall-through path, if the side-exit budget
    /// allows it; otherwise ends the region at the branch.
    fn cond_branch(&mut self, cond: Value, taken: u64, next: u64) -> Flow {
        if self.side_exits < MAX_SIDE_EXITS && self.can_continue(next) {
            self.side_exits += 1;
            let side = self.b.create_block();
            let cont = self.b.create_block();
            self.b.cond_br(cond, side, cont);
            self.b.switch_to(side);
            self.b.exit_direct(taken);
            self.b.switch_to(cont);
            Flow::Next
        } else {
            self.branch(cond, taken, next);
            Flow::End
        }
    }

    /// Writes `new` to `DAIF`. If that unmasks something that is waiting, the stub executes the instruction instead, as
    /// exception `kind` with `imm`, and delivers it.
    fn set_daif(&mut self, new: Value, kind: ExceptionKind, imm: u32, pc: u64) -> Flow {
        if self.side_exits >= MAX_SIDE_EXITS {
            self.b.exit_exception(kind, pc, imm);
            return Flow::End;
        }
        self.side_exits += 1;
        let waiting = self.b.get_reg(GuestReg::Sys(PlainSysReg::Waiting));
        // `waiting & !new`: both only have bits of `DAIF_MASK`.
        let held = self.b.and(waiting, new);
        let c = self.b.icmp(IntCC::Ne, held, waiting);
        let side = self.b.create_block();
        let cont = self.b.create_block();
        self.b.cond_br(c, side, cont);
        self.b.switch_to(side);
        self.b.exit_exception(kind, pc, imm);
        self.b.switch_to(cont);
        self.b.set_reg(GuestReg::Sys(PlainSysReg::Daif), new);
        Flow::Next
    }

    fn undef(&mut self, pc: u64, word: u32) {
        self.b.exit_exception(ExceptionKind::Undef, pc, word);
    }

    /// Lifts one instruction at `pc`, returning how the region continues.
    fn insn(&mut self, insn: Insn, word: u32, pc: u64) -> Flow {
        let next = pc.wrapping_add(4);
        match insn {
            Insn::Adr { rd, offset } => {
                let v = self.b.pc_value(pc.wrapping_add(offset as u64));
                self.set(rd, v, false);
            }
            Insn::Adrp { rd, offset } => {
                let v = self.b.pc_value((pc & !0xfff).wrapping_add(offset as u64));
                self.set(rd, v, false);
            }
            Insn::AddSubImm {
                sf,
                sub,
                set_flags,
                rd,
                rn,
                imm,
            } => {
                let n = self.r(sf, rn, true);
                let m = self.konst(sf, imm);
                let keep = self.sp_checked && rn == 31 && imm.is_multiple_of(16);
                self.add_sub(sub, set_flags, rd, n, m, !set_flags);
                if rd == 31 && !set_flags {
                    self.sp_checked = keep;
                }
            }
            Insn::LogicalImm { sf, op, rd, rn, imm } => {
                let n = self.r(sf, rn, false);
                let m = self.konst(sf, imm);
                self.logic(op, rd, n, m, op != LogicOp::Ands);
            }
            Insn::MoveWide {
                sf,
                op,
                rd,
                imm16,
                shift,
            } => {
                let v = match op {
                    MoveWideOp::Movz => self.konst(sf, (imm16 as u64) << shift),
                    MoveWideOp::Movn => self.konst(sf, !((imm16 as u64) << shift)),
                    MoveWideOp::Movk => {
                        let old = self.r(sf, rd, false);
                        let imm = self.konst(sf, imm16 as u64);
                        self.b.deposit(old, imm, shift, 16)
                    }
                };
                self.set(rd, v, false);
            }
            Insn::Bitfield {
                sf,
                op,
                rd,
                rn,
                immr,
                imms,
            } => {
                let v = self.bitfield(sf, op, rd, rn, immr, imms);
                self.set(rd, v, false);
            }
            Insn::Extr { sf, rd, rn, rm, lsb } => {
                let m = self.r(sf, rm, false);
                let v = if lsb == 0 {
                    m
                } else {
                    let n = self.r(sf, rn, false);
                    let lo_amt = self.konst(sf, lsb as u64);
                    let hi_amt = self.konst(sf, ty(sf).bits() as u64 - lsb as u64);
                    let lo = self.b.binary(BinaryOp::Lshr, m, lo_amt);
                    let hi = self.b.shl(n, hi_amt);
                    self.b.or(hi, lo)
                };
                self.set(rd, v, false);
            }
            Insn::B { offset } => {
                let target = pc.wrapping_add(offset as u64);
                if self.can_continue(target) {
                    return Flow::Jump(target);
                }
                self.b.exit_direct(target);
                return Flow::End;
            }
            Insn::Bl { offset } => {
                let ret = self.b.pc_value(next);
                self.b.set_reg(GuestReg::X(30), ret);
                let target = pc.wrapping_add(offset as u64);
                if self.can_continue(target) {
                    return Flow::Jump(target);
                }
                self.b.exit_direct(target);
                return Flow::End;
            }
            Insn::BCond { cond, offset } => {
                let target = pc.wrapping_add(offset as u64);
                return match self.nzcv_cond(cond) {
                    Some(c) => self.cond_branch(c, target, next),
                    None => {
                        self.b.exit_direct(target);
                        Flow::End
                    }
                };
            }
            Insn::CompareBranch {
                sf,
                nonzero,
                rt,
                offset,
            } => {
                let v = self.r(sf, rt, false);
                let zero = self.konst(sf, 0);
                let c = self.b.icmp(if nonzero { IntCC::Ne } else { IntCC::Eq }, v, zero);
                return self.cond_branch(c, pc.wrapping_add(offset as u64), next);
            }
            Insn::TestBranch {
                nonzero,
                rt,
                bit,
                offset,
            } => {
                let v = self.x(rt, false);
                let m = self.b.i64(1 << bit);
                let t = self.b.and(v, m);
                let zero = self.b.i64(0);
                let c = self.b.icmp(if nonzero { IntCC::Ne } else { IntCC::Eq }, t, zero);
                return self.cond_branch(c, pc.wrapping_add(offset as u64), next);
            }
            Insn::BranchReg { op, rn } => {
                let target = self.x(rn, false);
                if op == BranchRegOp::Blr {
                    let ret = self.b.pc_value(next);
                    self.b.set_reg(GuestReg::X(30), ret);
                }
                self.b.exit_indirect(target);
                return Flow::End;
            }
            Insn::Exception { op, imm } => {
                let kind = match op {
                    ExceptionOp::Svc => ExceptionKind::Svc,
                    ExceptionOp::Hvc => ExceptionKind::Hvc,
                    ExceptionOp::Smc => ExceptionKind::Smc,
                    ExceptionOp::Brk => ExceptionKind::Brk,
                    // Without halting debug, `HLT` is UNDEFINED.
                    ExceptionOp::Hlt => {
                        self.undef(pc, word);
                        return Flow::End;
                    }
                };
                self.b.exit_exception(kind, pc, imm as u32);
                return Flow::End;
            }
            Insn::Hint { op } => {
                if matches!(op, 2 | 3) {
                    self.b.exit_exception(ExceptionKind::Wfi, pc, op as u32);
                    return Flow::End;
                }
                if matches!(op, 4 | 5) {
                    self.b.sev();
                }
            }
            Insn::Barrier { op, crm } => match op {
                BarrierOp::Clrex => self.b.clrex(),
                BarrierOp::Dmb => self.b.fence(match crm & 3 {
                    1 => FenceKind::Load,
                    2 => FenceKind::Store,
                    _ => FenceKind::Full,
                }),
                BarrierOp::Dsb if self.config.smp => {
                    self.b.fence(FenceKind::Dsb);
                    self.b.exit_direct(next);
                    return Flow::End;
                }
                BarrierOp::Dsb => self.b.fence(FenceKind::Full),
                BarrierOp::Isb => {
                    self.b.fence(FenceKind::Isb);
                    self.b.exit_direct(next);
                    return Flow::End;
                }
            },
            Insn::Mrs { rt, reg } if reg == SysReg::NZCV => {
                let f = self.b.get_flags();
                let v = self.b.flags_pack(f);
                self.set(rt, v, false);
            }
            Insn::Msr { reg, rt } if reg == SysReg::NZCV => {
                let v = self.x(rt, false);
                let f = self.b.flags_unpack(v);
                self.b.set_flags(f);
            }
            Insn::Mrs { rt, reg } if reg == SysReg::FPCR => {
                let v = self.b.get_fpcr();
                self.set(rt, v, false);
            }
            Insn::Msr { reg, rt } if reg == SysReg::FPCR => {
                let v = self.x(rt, false);
                let m = self.b.i64(luigi_helpers::FPCR_WRITABLE_MASK as u64);
                let v = self.b.and(v, m);
                self.b.set_fpcr(v);
            }
            Insn::Mrs { rt, reg } if reg == SysReg::FPSR => {
                let v = self.b.get_fpsr();
                self.set(rt, v, false);
            }
            Insn::Msr { reg, rt } if reg == SysReg::FPSR => {
                let v = self.x(rt, false);
                let m = self.b.i64(luigi_helpers::FPSR_WRITABLE_MASK as u64);
                let v = self.b.and(v, m);
                self.b.set_fpsr(v);
            }
            Insn::Mrs { rt, reg } if reg == SysReg::DCZID_EL0 && self.config.el.is_some() => {
                // `BS`, and `DZP` if `DC ZVA` traps.
                let words = u64::from(ZVA_SIZE.trailing_zeros() - 2);
                let v = self.b.i64(words | u64::from(!self.config.dc_zva) << 4);
                self.set(rt, v, false);
            }
            Insn::Msr { reg, rt } if reg == SysReg::DAIF && self.config.el == Some(1) => {
                let v = self.x(rt, false);
                let mask = self.b.i64(DAIF_MASK);
                let new = self.b.and(v, mask);
                let imm = ((reg.0 as u32) << 5) | rt as u32;
                return self.set_daif(new, ExceptionKind::Msr, imm, pc);
            }
            Insn::MsrImm {
                op1: 3,
                crm,
                op2: op2 @ (6 | 7),
            } if self.config.el == Some(1) => {
                let old = self.b.get_reg(GuestReg::Sys(PlainSysReg::Daif));
                let bits = u64::from(crm) << 6;
                if op2 == 6 {
                    let bits = self.b.i64(bits);
                    let new = self.b.or(old, bits);
                    self.b.set_reg(GuestReg::Sys(PlainSysReg::Daif), new);
                    return Flow::Next;
                }
                let kept = self.b.i64(DAIF_MASK & !bits);
                let new = self.b.and(old, kept);
                let imm = (3 << 7) | (u32::from(crm) << 3) | u32::from(op2);
                return self.set_daif(new, ExceptionKind::MsrImm, imm, pc);
            }
            Insn::Mrs { rt, reg } => {
                if let Some(reg) = plain_sysreg(reg, &self.config, false) {
                    let v = self.b.get_reg(reg);
                    self.set(rt, v, false);
                    return Flow::Next;
                }
                let imm = ((reg.0 as u32) << 5) | rt as u32;
                self.b.exit_exception(ExceptionKind::Mrs, pc, imm);
                return Flow::End;
            }
            Insn::Msr { reg, rt } => {
                if let Some(reg) = plain_sysreg(reg, &self.config, true) {
                    let v = self.x(rt, false);
                    self.b.set_reg(reg, v);
                    return Flow::Next;
                }
                let imm = ((reg.0 as u32) << 5) | rt as u32;
                self.b.exit_exception(ExceptionKind::Msr, pc, imm);
                return Flow::End;
            }
            Insn::MsrImm { op1, crm, op2 } => {
                let imm = ((op1 as u32) << 7) | ((crm as u32) << 3) | op2 as u32;
                self.b.exit_exception(ExceptionKind::MsrImm, pc, imm);
                return Flow::End;
            }
            Insn::Sys {
                l: false,
                op1,
                crn,
                crm,
                op2,
                rt,
            } if self.inline_sys(sys_op(op1, crn, crm, op2), rt) => {}
            Insn::Sys {
                l,
                op1,
                crn,
                crm,
                op2,
                rt,
            } => {
                let imm = ((l as u32) << 19)
                    | ((op1 as u32) << 16)
                    | ((crn as u32) << 12)
                    | ((crm as u32) << 8)
                    | ((op2 as u32) << 5)
                    | rt as u32;
                self.b.exit_exception(ExceptionKind::Sys, pc, imm);
                return Flow::End;
            }
            Insn::Eret => {
                self.b.exit_exception(ExceptionKind::Eret, pc, 0);
                return Flow::End;
            }
            Insn::AddSubShifted {
                sf,
                sub,
                set_flags,
                rd,
                rn,
                rm,
                shift,
                amount,
            } => {
                let n = self.r(sf, rn, false);
                let m = self.r(sf, rm, false);
                let m = self.shifted(sf, m, shift, amount);
                self.add_sub(sub, set_flags, rd, n, m, false);
            }
            Insn::AddSubExtended {
                sf,
                sub,
                set_flags,
                rd,
                rn,
                rm,
                extend,
                amount,
            } => {
                let n = self.r(sf, rn, true);
                let m = self.extended(sf, rm, extend, amount);
                self.add_sub(sub, set_flags, rd, n, m, !set_flags);
            }
            Insn::AddSubCarry {
                sf,
                sub,
                set_flags,
                rd,
                rn,
                rm,
            } => {
                let n = self.r(sf, rn, false);
                let m = self.r(sf, rm, false);
                let f = self.b.get_flags();
                let c = self.b.cond(f, Cond::Cs);
                let v = if sub { self.b.sbc(n, m, c) } else { self.b.adc(n, m, c) };
                if set_flags {
                    let f = if sub {
                        self.b.sbc_flags(n, m, c)
                    } else {
                        self.b.adc_flags(n, m, c)
                    };
                    self.b.set_flags(f);
                }
                self.set(rd, v, false);
            }
            Insn::LogicalShifted {
                sf,
                op,
                invert,
                rd,
                rn,
                rm,
                shift,
                amount,
            } => {
                let n = self.r(sf, rn, false);
                let m = self.r(sf, rm, false);
                let m = self.shifted(sf, m, shift, amount);
                let m = if invert { self.b.unary(UnaryOp::Not, m) } else { m };
                self.logic(op, rd, n, m, false);
            }
            Insn::CondCompare {
                sf,
                sub,
                rn,
                rm_or_imm,
                imm,
                nzcv,
                cond,
            } => {
                let n = self.r(sf, rn, false);
                let m = if imm {
                    self.konst(sf, rm_or_imm as u64)
                } else {
                    self.r(sf, rm_or_imm, false)
                };
                let computed = if sub {
                    self.b.sub_flags(n, m)
                } else {
                    self.b.add_flags(n, m)
                };
                let f = match self.nzcv_cond(cond) {
                    None => computed,
                    Some(c) => {
                        let fallback = self.b.flags_const(nzcv);
                        self.b.select(c, computed, fallback)
                    }
                };
                self.b.set_flags(f);
            }
            Insn::CondSelect {
                sf,
                op,
                rd,
                rn,
                rm,
                cond,
            } => {
                let n = self.r(sf, rn, false);
                let m = self.r(sf, rm, false);
                let m = match op {
                    CondSelectOp::Csel => m,
                    CondSelectOp::Csinc => {
                        let one = self.konst(sf, 1);
                        self.b.add(m, one)
                    }
                    CondSelectOp::Csinv => self.b.unary(UnaryOp::Not, m),
                    CondSelectOp::Csneg => self.b.unary(UnaryOp::Neg, m),
                };
                let v = match self.nzcv_cond(cond) {
                    None => n,
                    Some(c) => self.b.select(c, n, m),
                };
                self.set(rd, v, false);
            }
            Insn::DataProc1 { sf, op, rd, rn } => {
                let n = self.r(sf, rn, false);
                let v = self.data_proc1(sf, op, n);
                self.set(rd, v, false);
            }
            Insn::DataProc2 { sf, op, rd, rn, rm } => {
                let n = self.r(sf, rn, false);
                let m = self.r(sf, rm, false);
                let op = match op {
                    DataProc2Op::Udiv => BinaryOp::Udiv,
                    DataProc2Op::Sdiv => BinaryOp::Sdiv,
                    DataProc2Op::Lslv => BinaryOp::Shl,
                    DataProc2Op::Lsrv => BinaryOp::Lshr,
                    DataProc2Op::Asrv => BinaryOp::Ashr,
                    DataProc2Op::Rorv => BinaryOp::Ror,
                };
                let v = self.b.binary(op, n, m);
                self.set(rd, v, false);
            }
            Insn::DataProc3 { sf, op, rd, rn, rm, ra } => {
                let v = self.data_proc3(sf, op, rn, rm, ra);
                self.set(rd, v, false);
            }
            Insn::LoadStore { size, op, rt, rn, addr } => self.load_store(size, op, rt, rn, addr),
            Insn::LoadStoreUnpriv {
                size,
                op,
                rt,
                rn,
                offset,
            } => {
                let base = self.x(rn, true);
                let off = self.b.i64(offset as u64);
                let addr = self.b.add(base, off);
                let t = mem_type(size);
                if op != MemOp::Prefetch {
                    self.check_sp(rn, base);
                    self.check_align(addr, 1 << size, op == MemOp::Store);
                }
                match op {
                    MemOp::Prefetch => {}
                    MemOp::Store => {
                        let v = self.x(rt, false);
                        let v = self.b.trunc(v, t);
                        self.b.store_unpriv(addr, v);
                    }
                    MemOp::Load => {
                        let v = self.b.load_unpriv(t, addr);
                        self.set(rt, v, false);
                    }
                    MemOp::LoadSigned64 => {
                        let v = self.b.load_unpriv(t, addr);
                        let v = self.b.sext(v, Type::I64);
                        self.set(rt, v, false);
                    }
                    MemOp::LoadSigned32 => {
                        let v = self.b.load_unpriv(t, addr);
                        let v = self.b.sext(v, Type::I32);
                        self.set(rt, v, false);
                    }
                }
            }
            Insn::LoadStorePair {
                kind,
                load,
                rt,
                rt2,
                rn,
                mode,
                offset,
            } => {
                let base = self.x(rn, true);
                let off = self.b.i64(offset as u64);
                let moved = self.b.add(base, off);
                let addr = if mode == PairMode::PostIndex { base } else { moved };
                let bytes = kind.bytes() as u64;
                let elem = if kind == PairKind::X { Type::I64 } else { Type::I32 };
                let step = self.b.i64(bytes);
                let addr2 = self.b.add(addr, step);
                self.check_sp(rn, base);
                self.check_align(addr, bytes as u8, !load);
                if load {
                    let a = self.b.load(elem, addr, Ordering::Plain);
                    let b = self.b.load(elem, addr2, Ordering::Plain);
                    let (a, b) = if kind == PairKind::Sw {
                        (self.b.sext(a, Type::I64), self.b.sext(b, Type::I64))
                    } else {
                        (a, b)
                    };
                    self.set(rt, a, false);
                    self.set(rt2, b, false);
                } else {
                    let a = self.x(rt, false);
                    let b = self.x(rt2, false);
                    let (a, b) = (self.b.trunc(a, elem), self.b.trunc(b, elem));
                    self.b.store(addr, a, Ordering::Plain);
                    self.b.store(addr2, b, Ordering::Plain);
                }
                if mode != PairMode::Offset {
                    self.set_moved(rn, moved, offset as u64);
                }
            }
            Insn::LoadLiteral { kind, rt, offset } => {
                let addr = self.b.pc_value(pc.wrapping_add(offset as u64));
                if kind == LiteralKind::X {
                    // The other literals are 4 bytes, at an address that is a multiple of 4.
                    self.check_align(addr, 8, false);
                }
                let v = match kind {
                    LiteralKind::Prefetch => return Flow::Next,
                    LiteralKind::W => self.b.load(Type::I32, addr, Ordering::Plain),
                    LiteralKind::X => self.b.load(Type::I64, addr, Ordering::Plain),
                    LiteralKind::Sw => {
                        let w = self.b.load(Type::I32, addr, Ordering::Plain);
                        self.b.sext(w, Type::I64)
                    }
                };
                self.set(rt, v, false);
            }
            Insn::LoadStoreOrdered { size, load, rt, rn } => {
                let addr = self.x(rn, true);
                let t = mem_type(size);
                self.check_sp(rn, addr);
                self.check_always(addr, 1 << size, !load);
                if load {
                    let v = self.b.load(t, addr, Ordering::Acquire);
                    self.set(rt, v, false);
                } else {
                    let v = self.x(rt, false);
                    let v = self.b.trunc(v, t);
                    self.b.store(addr, v, Ordering::Release);
                }
            }
            Insn::LoadAcquirePc { size, rt, rn } => {
                let addr = self.x(rn, true);
                let t = mem_type(size);
                self.check_sp(rn, addr);
                self.check_always(addr, 1 << size, false);
                let v = self.b.load(t, addr, Ordering::AcquirePc);
                self.set(rt, v, false);
            }
            Insn::LoadStoreExclusive {
                size,
                load,
                acquire,
                release,
                pair,
                rs,
                rt,
                rt2,
                rn,
            } => {
                let addr = self.x(rn, true);
                let ord = if acquire && release {
                    Ordering::Release
                } else if acquire {
                    Ordering::Acquire
                } else if release {
                    Ordering::Release
                } else {
                    Ordering::Plain
                };
                self.check_sp(rn, addr);
                if load {
                    let bytes = if pair { 2u8 << size } else { 1u8 << size };
                    self.check_always(addr, bytes, false);
                }
                if pair {
                    let sf = size == 3;
                    let elem = if sf { Type::I64 } else { Type::I32 };
                    let bytes = if sf { 16u8 } else { 8u8 };
                    if load {
                        let lo = self.b.load(elem, addr, ord);
                        let step = self.b.i64(if sf { 8 } else { 4 });
                        let addr2 = self.b.add(addr, step);
                        let hi = self.b.load(elem, addr2, ord);
                        let (mon_lo, mon_hi) = if sf {
                            (lo, hi)
                        } else {
                            let lo64 = self.b.zext(lo, Type::I64);
                            let hi64 = self.b.zext(hi, Type::I64);
                            let sh = self.b.i64(32);
                            let hi_sh = self.b.shl(hi64, sh);
                            (self.b.or(lo64, hi_sh), self.b.i64(0))
                        };
                        self.b.set_excl(addr, mon_lo, mon_hi, bytes);
                        self.set(rt, lo, false);
                        self.set(rt2, hi, false);
                    } else {
                        let lo = self.x(rt, false);
                        let hi = self.x(rt2, false);
                        let (v_lo, v_hi) = if sf {
                            (lo, hi)
                        } else {
                            let lo32 = self.b.trunc(lo, Type::I32);
                            let lo64 = self.b.zext(lo32, Type::I64);
                            let sh = self.b.i64(32);
                            let hi_sh = self.b.shl(hi, sh);
                            (self.b.or(lo64, hi_sh), self.b.i64(0))
                        };
                        let status = self.b.store_excl(addr, v_lo, v_hi, bytes, ord);
                        self.set(rs, status, false);
                    }
                } else {
                    let t = mem_type(size);
                    let bytes = 1u8 << size;
                    if load {
                        let v = self.b.load(t, addr, ord);
                        let v64 = self.b.zext(v, Type::I64);
                        let zero = self.b.i64(0);
                        self.b.set_excl(addr, v64, zero, bytes);
                        self.set(rt, v, false);
                    } else {
                        let v = self.x(rt, false);
                        let v = self.b.trunc(v, t);
                        let v64 = self.b.zext(v, Type::I64);
                        let zero = self.b.i64(0);
                        let status = self.b.store_excl(addr, v64, zero, bytes, ord);
                        self.set(rs, status, false);
                    }
                }
            }
            Insn::Cas {
                size,
                acquire: _,
                release,
                rs,
                rt,
                rn,
            } => {
                let addr = self.x(rn, true);
                self.check_sp(rn, addr);
                let t = mem_type(size);
                let exp_x = self.x(rs, false);
                let des_x = self.x(rt, false);
                let exp = self.b.trunc(exp_x, t);
                let des = self.b.trunc(des_x, t);
                let ord = if release { Ordering::Release } else { Ordering::Plain };
                let old = self.b.cmpxchg(addr, exp, des, ord);
                self.set(rs, old, false);
            }
            Insn::CasPair {
                sf,
                acquire: _,
                release,
                rs,
                rt,
                rn,
            } => {
                let addr = self.x(rn, true);
                self.check_sp(rn, addr);
                let exp_lo = self.x(rs, false);
                let exp_hi = self.x((rs + 1).min(31), false);
                let des_lo = self.x(rt, false);
                let des_hi = self.x((rt + 1).min(31), false);
                let size = if sf { 16 } else { 8 };
                let ord = if release { Ordering::Release } else { Ordering::Plain };
                let _ok = self.b.cas_pair(addr, exp_lo, exp_hi, des_lo, des_hi, size, ord);
                let old_lo = self.b.get_cas_old(false);
                let old_hi = self.b.get_cas_old(true);
                let (old_lo, old_hi) = if sf {
                    (old_lo, old_hi)
                } else {
                    (self.b.trunc(old_lo, Type::I32), self.b.trunc(old_hi, Type::I32))
                };
                self.set(rs, old_lo, false);
                self.set((rs + 1).min(31), old_hi, false);
            }
            Insn::AtomicMem {
                size,
                op,
                acquire: _,
                release,
                rs,
                rt,
                rn,
            } => {
                let addr = self.x(rn, true);
                self.check_sp(rn, addr);
                let t = mem_type(size);
                let val_x = self.x(rs, false);
                let val = self.b.trunc(val_x, t);
                let ord = if release { Ordering::Release } else { Ordering::Plain };
                let ir_op = match op {
                    AtomicMemOp::Add => AtomicOp::Add,
                    AtomicMemOp::Clr => AtomicOp::Clr,
                    AtomicMemOp::Eor => AtomicOp::Eor,
                    AtomicMemOp::Set => AtomicOp::Set,
                    AtomicMemOp::Smax => AtomicOp::Smax,
                    AtomicMemOp::Smin => AtomicOp::Smin,
                    AtomicMemOp::Umax => AtomicOp::Umax,
                    AtomicMemOp::Umin => AtomicOp::Umin,
                    AtomicMemOp::Swp => AtomicOp::Swp,
                };
                let old = self.b.atomic_rmw(ir_op, addr, val, ord);
                self.set(rt, old, false);
            }
            Insn::Crc32 {
                size,
                castagnoli,
                rd,
                rn,
                rm,
            } => {
                let a = self.x(rn, false);
                let b = self.x(rm, false);
                let imm = (size as u32) | ((castagnoli as u32) << 2);
                let res = self.b.call_helper(HelperId::Crc32 as u16, imm, a, b);
                let res32 = self.b.trunc(res, Type::I32);
                self.set(rd, res32, false);
            }
            Insn::LoadStoreFp {
                size,
                load,
                rt,
                rn,
                addr,
            } => self.load_store_fp(size, load, rt, rn, addr),
            Insn::LoadStorePairFp {
                size,
                load,
                rt,
                rt2,
                rn,
                mode,
                offset,
            } => self.load_store_pair_fp(size, load, rt, rt2, rn, mode, offset),
            Insn::LoadLiteralFp { size, rt, offset } => {
                let addr = self.b.pc_value(pc.wrapping_add(offset as u64));
                // `size` is 0 to 2 for 4 to 16 bytes, and the address is a multiple of 4.
                if size > 0 {
                    self.check_align(addr, 4 << size, false);
                }
                self.load_fp_at(size, rt, addr);
            }
            Insn::SimdLoadStoreStruct { word } => self.lift_simd_struct_ls(word),
            Insn::FpSimd { kind, word } => self.lift_fp_simd(kind, word),
            Insn::Udf { .. } | Insn::Undefined | Insn::Unsupported => {
                self.undef(pc, word);
                return Flow::End;
            }
        }
        Flow::Next
    }

    fn add_sub(&mut self, sub: bool, set_flags: bool, rd: u8, n: Value, m: Value, rd_sp: bool) {
        let v = if sub { self.b.sub(n, m) } else { self.b.add(n, m) };
        if set_flags {
            let f = if sub {
                self.b.sub_flags(n, m)
            } else {
                self.b.add_flags(n, m)
            };
            self.b.set_flags(f);
        }
        self.set(rd, v, rd_sp);
    }

    fn logic(&mut self, op: LogicOp, rd: u8, n: Value, m: Value, rd_sp: bool) {
        let v = match op {
            LogicOp::And | LogicOp::Ands => self.b.and(n, m),
            LogicOp::Orr => self.b.or(n, m),
            LogicOp::Eor => self.b.xor(n, m),
        };
        if op == LogicOp::Ands {
            let f = self.b.logic_flags(v);
            self.b.set_flags(f);
        }
        self.set(rd, v, rd_sp);
    }

    fn bitfield(&mut self, sf: bool, op: BitfieldOp, rd: u8, rn: u8, immr: u8, imms: u8) -> Value {
        let datasize = ty(sf).bits() as u8;
        let src = self.r(sf, rn, false);
        let (r, s) = (immr, imms);
        match op {
            BitfieldOp::Ubfm if s >= r => self.b.extract(src, r, s - r + 1, false),
            BitfieldOp::Sbfm if s >= r => self.b.extract(src, r, s - r + 1, true),
            BitfieldOp::Ubfm => {
                let zero = self.konst(sf, 0);
                self.b.deposit(zero, src, datasize - r, s + 1)
            }
            BitfieldOp::Sbfm => {
                let field = self.b.extract(src, 0, s + 1, true);
                let amt = self.konst(sf, (datasize - r) as u64);
                self.b.shl(field, amt)
            }
            BitfieldOp::Bfm => {
                let dst = self.r(sf, rd, false);
                if s >= r {
                    let amt = self.konst(sf, r as u64);
                    let field = self.b.binary(BinaryOp::Lshr, src, amt);
                    self.b.deposit(dst, field, 0, s - r + 1)
                } else {
                    self.b.deposit(dst, src, datasize - r, s + 1)
                }
            }
        }
    }

    fn data_proc1(&mut self, sf: bool, op: DataProc1Op, n: Value) -> Value {
        match op {
            DataProc1Op::Rbit => self.b.unary(UnaryOp::Rbit, n),
            DataProc1Op::Rev => self.b.unary(UnaryOp::Bswap, n),
            DataProc1Op::Rev32 => {
                let swapped = self.b.unary(UnaryOp::Bswap, n);
                let amt = self.konst(sf, 32);
                self.b.binary(BinaryOp::Ror, swapped, amt)
            }
            DataProc1Op::Rev16 => {
                let lo_mask = self.konst(sf, 0x00ff_00ff_00ff_00ff);
                let hi_mask = self.konst(sf, 0xff00_ff00_ff00_ff00);
                let eight = self.konst(sf, 8);
                let down = self.b.binary(BinaryOp::Lshr, n, eight);
                let down = self.b.and(down, lo_mask);
                let up = self.b.shl(n, eight);
                let up = self.b.and(up, hi_mask);
                self.b.or(down, up)
            }
            DataProc1Op::Clz => self.b.unary(UnaryOp::Clz, n),
            DataProc1Op::Cls => {
                // CLS(x) = CLZ((x >> 1) ^ (x & mask(N-1))) - 1
                let one = self.konst(sf, 1);
                let low = self.konst(sf, (1u64 << (ty(sf).bits() - 1)) - 1);
                let hi = self.b.binary(BinaryOp::Lshr, n, one);
                let lo = self.b.and(n, low);
                let x = self.b.xor(hi, lo);
                let z = self.b.unary(UnaryOp::Clz, x);
                self.b.sub(z, one)
            }
        }
    }

    fn data_proc3(&mut self, sf: bool, op: DataProc3Op, rn: u8, rm: u8, ra: u8) -> Value {
        match op {
            DataProc3Op::Madd | DataProc3Op::Msub => {
                let n = self.r(sf, rn, false);
                let m = self.r(sf, rm, false);
                let a = self.r(sf, ra, false);
                let p = self.b.binary(BinaryOp::Mul, n, m);
                if op == DataProc3Op::Madd {
                    self.b.add(a, p)
                } else {
                    self.b.sub(a, p)
                }
            }
            DataProc3Op::Smaddl | DataProc3Op::Smsubl | DataProc3Op::Umaddl | DataProc3Op::Umsubl => {
                let signed = matches!(op, DataProc3Op::Smaddl | DataProc3Op::Smsubl);
                let n = self.r(false, rn, false);
                let m = self.r(false, rm, false);
                let (n, m) = if signed {
                    (self.b.sext(n, Type::I64), self.b.sext(m, Type::I64))
                } else {
                    (self.b.zext(n, Type::I64), self.b.zext(m, Type::I64))
                };
                let a = self.x(ra, false);
                let p = self.b.binary(BinaryOp::Mul, n, m);
                if matches!(op, DataProc3Op::Smaddl | DataProc3Op::Umaddl) {
                    self.b.add(a, p)
                } else {
                    self.b.sub(a, p)
                }
            }
            DataProc3Op::Smulh | DataProc3Op::Umulh => {
                let n = self.x(rn, false);
                let m = self.x(rm, false);
                self.b.binary(
                    if op == DataProc3Op::Smulh {
                        BinaryOp::Smulh
                    } else {
                        BinaryOp::Umulh
                    },
                    n,
                    m,
                )
            }
        }
    }

    fn load_store(&mut self, size: u8, op: MemOp, rt: u8, rn: u8, mode: AddrMode) {
        let base = self.x(rn, true);
        let (addr, writeback) = match mode {
            AddrMode::Offset(off) => {
                let off = self.b.i64(off as u64);
                (self.b.add(base, off), None)
            }
            AddrMode::PreIndex(imm) => {
                let off = self.b.i64(imm as u64);
                let a = self.b.add(base, off);
                (a, Some((a, imm as u64)))
            }
            AddrMode::PostIndex(imm) => {
                let off = self.b.i64(imm as u64);
                let a = self.b.add(base, off);
                (base, Some((a, imm as u64)))
            }
            AddrMode::Register { rm, extend, shift } => {
                let off = self.extended(true, rm, extend, shift);
                (self.b.add(base, off), None)
            }
        };
        let t = mem_type(size);
        if op != MemOp::Prefetch {
            self.check_sp(rn, base);
            self.check_align(addr, 1 << size, op == MemOp::Store);
        }
        match op {
            MemOp::Prefetch => {}
            MemOp::Store => {
                let v = self.x(rt, false);
                let v = self.b.trunc(v, t);
                self.b.store(addr, v, Ordering::Plain);
            }
            MemOp::Load => {
                let v = self.b.load(t, addr, Ordering::Plain);
                self.set(rt, v, false);
            }
            MemOp::LoadSigned64 => {
                let v = self.b.load(t, addr, Ordering::Plain);
                let v = self.b.sext(v, Type::I64);
                self.set(rt, v, false);
            }
            MemOp::LoadSigned32 => {
                let v = self.b.load(t, addr, Ordering::Plain);
                let v = self.b.sext(v, Type::I32);
                self.set(rt, v, false);
            }
        }
        if let Some((a, delta)) = writeback {
            self.set_moved(rn, a, delta);
        }
    }

    /// Expands an 8-bit FP immediate (`FMOV Sd/Dd, #imm8`) to IEEE-754 bits.
    fn fp_expand_imm(imm8: u8, double: bool) -> u64 {
        let sign = ((imm8 >> 7) & 1) as u64;
        let b6 = ((imm8 >> 6) & 1) as u64;
        let b5_4 = ((imm8 >> 4) & 3) as u64;
        let b3_0 = (imm8 & 0xF) as u64;
        if double {
            let exp = if b6 == 0 { 0x400u64 } else { 0x3FCu64 } | b5_4;
            (sign << 63) | (exp << 52) | (b3_0 << 48)
        } else {
            let exp = if b6 == 0 { 0x80u64 } else { 0x7Cu64 } | b5_4;
            (sign << 31) | (exp << 23) | (b3_0 << 19)
        }
    }

    /// Expands an 8-bit FP immediate to half-precision bits (`FMOV Hd, #imm8`, `FMOV Vd.4H/8H, #imm8`).
    fn fp_expand_imm_half(imm8: u8) -> u64 {
        let sign = ((imm8 >> 7) & 1) as u64;
        let b6 = ((imm8 >> 6) & 1) as u64;
        let b5_4 = ((imm8 >> 4) & 3) as u64;
        let b3_0 = (imm8 & 0xF) as u64;
        let exp = if b6 == 0 { 0x10u64 } else { 0x0Cu64 } | b5_4;
        (sign << 15) | (exp << 10) | (b3_0 << 6)
    }

    /// Reads an element of width `1 << size` bytes (1, 2, 4, 8) at `idx` from vector reg `r`.
    fn get_v_elem(&mut self, r: u8, size: u8, idx: u8) -> Value {
        let ebits = 8u8 << size;
        let per_half = 8u8 >> size;
        let hi = idx >= per_half;
        let sub_idx = if hi { idx - per_half } else { idx };
        let half = self.b.get_vreg_half(r, hi);
        if size == 3 {
            half
        } else {
            self.b.extract(half, sub_idx * ebits, ebits, false)
        }
    }

    /// Writes an element of width `1 << size` bytes (1, 2, 4, 8) at `idx` in vector reg `r`.
    fn set_v_elem(&mut self, r: u8, size: u8, idx: u8, val: Value) {
        let ebits = 8u8 << size;
        let per_half = 8u8 >> size;
        let hi = idx >= per_half;
        let sub_idx = if hi { idx - per_half } else { idx };
        let val64 = self.b.zext(val, Type::I64);
        let new_half = if size == 3 {
            val64
        } else {
            let old_half = self.b.get_vreg_half(r, hi);
            self.b.deposit(old_half, val64, sub_idx * ebits, ebits)
        };
        self.b.set_vreg_half(r, hi, new_half);
    }

    fn load_fp_at(&mut self, size: u8, rt: u8, addr: Value) {
        match size {
            0 => {
                // S (4 bytes)
                let v = self.b.load(Type::I32, addr, Ordering::Plain);
                let v64 = self.b.zext(v, Type::I64);
                let z = self.b.i64(0);
                self.b.set_vreg_half(rt, false, v64);
                self.b.set_vreg_half(rt, true, z);
            }
            1 => {
                // D (8 bytes)
                let v = self.b.load(Type::I64, addr, Ordering::Plain);
                let z = self.b.i64(0);
                self.b.set_vreg_half(rt, false, v);
                self.b.set_vreg_half(rt, true, z);
            }
            _ => {
                // Q (16 bytes)
                let lo = self.b.load(Type::I64, addr, Ordering::Plain);
                let eight = self.b.i64(8);
                let addr_hi = self.b.add(addr, eight);
                let hi = self.b.load(Type::I64, addr_hi, Ordering::Plain);
                self.b.set_vreg_half(rt, false, lo);
                self.b.set_vreg_half(rt, true, hi);
            }
        }
    }

    fn load_store_fp(&mut self, size: u8, load: bool, rt: u8, rn: u8, mode: AddrMode) {
        let base = self.x(rn, true);
        let (addr, writeback) = match mode {
            AddrMode::Offset(off) => {
                let off = self.b.i64(off as u64);
                (self.b.add(base, off), None)
            }
            AddrMode::PreIndex(imm) => {
                let off = self.b.i64(imm as u64);
                let a = self.b.add(base, off);
                (a, Some((a, imm as u64)))
            }
            AddrMode::PostIndex(imm) => {
                let off = self.b.i64(imm as u64);
                let a = self.b.add(base, off);
                (base, Some((a, imm as u64)))
            }
            AddrMode::Register { rm, extend, shift } => {
                let off = self.extended(true, rm, extend, shift);
                (self.b.add(base, off), None)
            }
        };
        self.check_sp(rn, base);
        // `size` is 0 to 4 for 1 to 16 bytes.
        self.check_align(addr, 1 << size, !load);
        if load {
            if size == 4 {
                self.load_fp_at(2, rt, addr);
            } else {
                let t = mem_type(size);
                let v = self.b.load(t, addr, Ordering::Plain);
                let v64 = self.b.zext(v, Type::I64);
                let z = self.b.i64(0);
                self.b.set_vreg_half(rt, false, v64);
                self.b.set_vreg_half(rt, true, z);
            }
        } else if size == 4 {
            let lo = self.b.get_vreg_half(rt, false);
            let hi = self.b.get_vreg_half(rt, true);
            self.b.store(addr, lo, Ordering::Plain);
            let eight = self.b.i64(8);
            let addr_hi = self.b.add(addr, eight);
            self.b.store(addr_hi, hi, Ordering::Plain);
        } else {
            let t = mem_type(size);
            let lo = self.b.get_vreg_half(rt, false);
            let v = self.b.trunc(lo, t);
            self.b.store(addr, v, Ordering::Plain);
        }
        if let Some((a, delta)) = writeback {
            self.set_moved(rn, a, delta);
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "pair load/store needs two target regs, base, addressing mode, and immediate offset"
    )]
    fn load_store_pair_fp(&mut self, size: u8, load: bool, rt: u8, rt2: u8, rn: u8, mode: PairMode, offset: i64) {
        let base = self.x(rn, true);
        let off = self.b.i64(offset as u64);
        let (addr, writeback) = match mode {
            PairMode::Offset => (self.b.add(base, off), None),
            PairMode::PreIndex => {
                let a = self.b.add(base, off);
                (a, Some((a, offset as u64)))
            }
            PairMode::PostIndex => (base, Some((self.b.add(base, off), offset as u64))),
        };
        let step = 4u64 << size;
        let step_v = self.b.i64(step);
        let addr2 = self.b.add(addr, step_v);
        self.check_sp(rn, base);
        self.check_align(addr, step as u8, !load);
        if load {
            self.load_fp_at(size, rt, addr);
            self.load_fp_at(size, rt2, addr2);
        } else {
            match size {
                0 => {
                    let h1 = self.b.get_vreg_half(rt, false);
                    let h2 = self.b.get_vreg_half(rt2, false);
                    let v1 = self.b.trunc(h1, Type::I32);
                    let v2 = self.b.trunc(h2, Type::I32);
                    self.b.store(addr, v1, Ordering::Plain);
                    self.b.store(addr2, v2, Ordering::Plain);
                }
                1 => {
                    let v1 = self.b.get_vreg_half(rt, false);
                    let v2 = self.b.get_vreg_half(rt2, false);
                    self.b.store(addr, v1, Ordering::Plain);
                    self.b.store(addr2, v2, Ordering::Plain);
                }
                _ => {
                    let eight = self.b.i64(8);
                    let lo1 = self.b.get_vreg_half(rt, false);
                    let hi1 = self.b.get_vreg_half(rt, true);
                    let addr_hi1 = self.b.add(addr, eight);
                    self.b.store(addr, lo1, Ordering::Plain);
                    self.b.store(addr_hi1, hi1, Ordering::Plain);
                    let lo2 = self.b.get_vreg_half(rt2, false);
                    let hi2 = self.b.get_vreg_half(rt2, true);
                    let addr_hi2 = self.b.add(addr2, eight);
                    self.b.store(addr2, lo2, Ordering::Plain);
                    self.b.store(addr_hi2, hi2, Ordering::Plain);
                }
            }
        }
        if let Some((a, delta)) = writeback {
            self.set_moved(rn, a, delta);
        }
    }

    fn lift_simd_struct_ls(&mut self, word: u32) {
        let q = (word >> 30) & 1 != 0;
        let is_single = ((word >> 24) & 0x3F) == 0b001101;
        let post = (word >> 23) & 1 != 0;
        let load = (word >> 22) & 1 != 0;
        let r_bit = ((word >> 21) & 1) as usize;
        let rm = ((word >> 16) & 31) as u8;
        let size = ((word >> 10) & 3) as u8;
        let rn = ((word >> 5) & 31) as u8;
        let rt = (word & 31) as u8;
        let datasize = if q { 16usize } else { 8usize };
        let base = self.x(rn, true);
        let mut cur_addr = base;
        let mut total_bytes = 0u64;
        self.check_sp(rn, base);

        if !is_single {
            // Multiple structures (`LD1..4`/`ST1..4`).
            let opcode = (word >> 12) & 0xF;
            let (rpt, selem): (usize, usize) = match opcode {
                0b0000 => (1, 4), // LD4/ST4
                0b0010 => (4, 1), // LD1/ST1 (4 regs)
                0b0100 => (1, 3), // LD3/ST3
                0b0110 => (3, 1), // LD1/ST1 (3 regs)
                0b0111 => (1, 1), // LD1/ST1 (1 reg)
                0b1000 => (1, 2), // LD2/ST2
                0b1010 => (2, 1), // LD1/ST1 (2 regs)
                _ => (1, 1),
            };
            self.check_align(base, 1 << size, !load);
            // LD1/ST1 copy whole registers. The guest is little-endian, so the element size makes no difference,
            // and 64-bit elements need the fewest accesses.
            let size = if selem == 1 { 3 } else { size };
            let ebytes = 1usize << size;
            let elems = datasize / ebytes;
            let t = mem_type(size);
            if load {
                for r_idx in 0..rpt {
                    for e in 0..elems {
                        for s_idx in 0..selem {
                            let tt = (rt + (r_idx + s_idx) as u8) & 31;
                            let v = self.b.load(t, cur_addr, Ordering::Plain);
                            self.set_v_elem(tt, size, e as u8, v);
                            let step = self.b.i64(ebytes as u64);
                            cur_addr = self.b.add(cur_addr, step);
                            total_bytes += ebytes as u64;
                        }
                    }
                }
                if !q {
                    let z = self.b.i64(0);
                    for k in 0..(rpt * selem) {
                        let tt = (rt + k as u8) & 31;
                        self.b.set_vreg_half(tt, true, z);
                    }
                }
            } else {
                for r_idx in 0..rpt {
                    for e in 0..elems {
                        for s_idx in 0..selem {
                            let tt = (rt + (r_idx + s_idx) as u8) & 31;
                            let v = self.get_v_elem(tt, size, e as u8);
                            let vt = self.b.trunc(v, t);
                            self.b.store(cur_addr, vt, Ordering::Plain);
                            let step = self.b.i64(ebytes as u64);
                            cur_addr = self.b.add(cur_addr, step);
                            total_bytes += ebytes as u64;
                        }
                    }
                }
            }
        } else {
            let opcode = (word >> 13) & 7;
            let s = ((word >> 12) & 1) as u8;
            let selem = (((opcode as usize & 1) << 1) | r_bit) + 1;
            if (opcode >> 1) == 0b11 {
                // LD1R..4R: load and replicate
                let ebytes = 1usize << size;
                let t = mem_type(size);
                self.check_align(base, 1 << size, false);
                for k in 0..selem {
                    let tt = (rt + k as u8) & 31;
                    let v = self.b.load(t, cur_addr, Ordering::Plain);
                    let v64 = self.b.zext(v, Type::I64);
                    // Replicate v64 across 64 bits (and optionally upper 64 bits).
                    let mut rep = v64;
                    let mut cur = 8u8 << size;
                    while cur < 64 {
                        let sh = self.b.i64(cur as u64);
                        let shifted = self.b.shl(rep, sh);
                        rep = self.b.or(rep, shifted);
                        cur *= 2;
                    }
                    self.b.set_vreg_half(tt, false, rep);
                    let hi_val = if q { rep } else { self.b.i64(0) };
                    self.b.set_vreg_half(tt, true, hi_val);
                    let step = self.b.i64(ebytes as u64);
                    cur_addr = self.b.add(cur_addr, step);
                    total_bytes += ebytes as u64;
                }
            } else {
                let (esize, index) = match opcode >> 1 {
                    0 => (0u8, (((q as u8) << 3) | (s << 2) | size)),
                    1 => (1u8, (((q as u8) << 2) | (s << 1) | (size >> 1))),
                    2 => {
                        if (size & 1) == 0 {
                            (2u8, (((q as u8) << 1) | s))
                        } else {
                            (3u8, q as u8)
                        }
                    }
                    _ => (0u8, 0u8),
                };
                let ebytes = 1u64 << esize;
                let t = mem_type(esize);
                self.check_align(base, 1 << esize, !load);
                for k in 0..selem {
                    let tt = (rt + k as u8) & 31;
                    if load {
                        let v = self.b.load(t, cur_addr, Ordering::Plain);
                        self.set_v_elem(tt, esize, index, v);
                    } else {
                        let v = self.get_v_elem(tt, esize, index);
                        let vt = self.b.trunc(v, t);
                        self.b.store(cur_addr, vt, Ordering::Plain);
                    }
                    let step = self.b.i64(ebytes);
                    cur_addr = self.b.add(cur_addr, step);
                    total_bytes += ebytes;
                }
            }
        }

        if post {
            if rm == 31 {
                let inc = self.b.i64(total_bytes);
                let new_base = self.b.add(base, inc);
                self.set_moved(rn, new_base, total_bytes);
            } else {
                let inc = self.x(rm, false);
                let new_base = self.b.add(base, inc);
                self.set(rn, new_base, true);
            }
        }
    }

    fn lift_fp_simd(&mut self, kind: FpSimdKind, word: u32) {
        let zero = self.b.i64(0);
        match kind {
            FpSimdKind::Fp1Src => {
                let ftype = (word >> 22) & 3;
                let opc = (word >> 15) & 0x3F;
                let rn = ((word >> 5) & 31) as u8;
                let rd = (word & 31) as u8;
                let mask: u64 = match ftype {
                    0 => 0xFFFF_FFFF,
                    1 => u64::MAX,
                    _ => 0xFFFF,
                };
                let sign_bit: u64 = match ftype {
                    0 => 1u64 << 31,
                    1 => 1u64 << 63,
                    _ => 1u64 << 15,
                };
                match opc {
                    0b000000 => {
                        // FMOV
                        let v = self.b.get_vreg_half(rn, false);
                        let m = self.b.i64(mask);
                        let r = self.b.and(v, m);
                        self.b.set_vreg_half(rd, false, r);
                        self.b.set_vreg_half(rd, true, zero);
                    }
                    0b000001 => {
                        // FABS
                        let v = self.b.get_vreg_half(rn, false);
                        let m = self.b.i64(mask & !sign_bit);
                        let r = self.b.and(v, m);
                        self.b.set_vreg_half(rd, false, r);
                        self.b.set_vreg_half(rd, true, zero);
                    }
                    0b000010 => {
                        // FNEG
                        let v = self.b.get_vreg_half(rn, false);
                        let sb = self.b.i64(sign_bit);
                        let m = self.b.i64(mask);
                        let x = self.b.xor(v, sb);
                        let r = self.b.and(x, m);
                        self.b.set_vreg_half(rd, false, r);
                        self.b.set_vreg_half(rd, true, zero);
                    }
                    0b000011 => {
                        // FSQRT
                        let imm = (rd as u32) | ((rn as u32) << 5) | (ftype << 10);
                        self.b.call_helper(HelperId::FpUnop as u16, imm, zero, zero);
                    }
                    0b000100 | 0b000101 | 0b000111 => {
                        let dst_fmt = match opc {
                            0b000100 => 0u32,
                            0b000101 => 1u32,
                            _ => 2u32,
                        };
                        let imm = (rd as u32) | ((rn as u32) << 5) | (ftype << 10) | (dst_fmt << 12);
                        self.b.call_helper(HelperId::FpCvtFloat as u16, imm, zero, zero);
                    }
                    _ => {
                        let op = match opc {
                            0b001000 => 1u32,
                            0b001001 => 2u32,
                            0b001010 => 3u32,
                            0b001011 => 4u32,
                            0b001100 => 5u32,
                            0b001110 => 6u32,
                            _ => 7u32,
                        };
                        let imm = (rd as u32) | ((rn as u32) << 5) | (ftype << 10) | (op << 12);
                        self.b.call_helper(HelperId::FpUnop as u16, imm, zero, zero);
                    }
                }
            }
            FpSimdKind::Fp2Src => {
                let ftype = (word >> 22) & 3;
                let rm = (word >> 16) & 31;
                let op = (word >> 12) & 0xF;
                let rn = (word >> 5) & 31;
                let rd = word & 31;
                let imm = rd | (rn << 5) | (rm << 10) | (ftype << 15) | (op << 17);
                self.b.call_helper(HelperId::FpBinop as u16, imm, zero, zero);
            }
            FpSimdKind::Fp3Src => {
                let ftype = (word >> 22) & 3;
                let o1 = (word >> 21) & 1;
                let rm = (word >> 16) & 31;
                let o0 = (word >> 15) & 1;
                let ra = (word >> 10) & 31;
                let rn = (word >> 5) & 31;
                let rd = word & 31;
                let op = (o1 << 1) | o0;
                let imm = rd | (rn << 5) | (rm << 10) | (ra << 15) | (ftype << 20) | (op << 22);
                self.b.call_helper(HelperId::FpFma as u16, imm, zero, zero);
            }
            FpSimdKind::FpCmp => {
                let ftype = (word >> 22) & 3;
                let rm = (word >> 16) & 31;
                let rn = (word >> 5) & 31;
                let signal = (word >> 4) & 1;
                let cmp_zero = (word >> 3) & 1;
                let imm = rn | (rm << 5) | (ftype << 10) | (cmp_zero << 12) | (signal << 13);
                self.b.call_helper(HelperId::FpCmp as u16, imm, zero, zero);
            }
            FpSimdKind::FpCcmp => {
                let ftype = (word >> 22) & 3;
                let rm = (word >> 16) & 31;
                let cond = (word >> 12) & 0xF;
                let rn = (word >> 5) & 31;
                let signal = (word >> 4) & 1;
                let nzcv = word & 0xF;
                let imm = rn | (rm << 5) | (ftype << 10) | (cond << 12) | (nzcv << 16) | (signal << 20);
                self.b.call_helper(HelperId::FpCcmp as u16, imm, zero, zero);
            }
            FpSimdKind::FpCsel => {
                let ftype = (word >> 22) & 3;
                let rm = ((word >> 16) & 31) as u8;
                let cond = ((word >> 12) & 0xF) as u8;
                let rn = ((word >> 5) & 31) as u8;
                let rd = (word & 31) as u8;
                let vn = self.b.get_vreg_half(rn, false);
                let vm = self.b.get_vreg_half(rm, false);
                let mask: u64 = match ftype {
                    0 => 0xFFFF_FFFF,
                    1 => u64::MAX,
                    _ => 0xFFFF,
                };
                let res = if let Some(c) = self.nzcv_cond(cond) {
                    self.b.select(c, vn, vm)
                } else {
                    vn
                };
                let res = if ftype != 1 {
                    let m = self.b.i64(mask);
                    self.b.and(res, m)
                } else {
                    res
                };
                self.b.set_vreg_half(rd, false, res);
                self.b.set_vreg_half(rd, true, zero);
            }
            FpSimdKind::FpImm => {
                let ftype = (word >> 22) & 3;
                let imm8 = ((word >> 13) & 0xFF) as u8;
                let rd = (word & 31) as u8;
                let bits = match ftype {
                    0 => Self::fp_expand_imm(imm8, false),
                    1 => Self::fp_expand_imm(imm8, true),
                    _ => Self::fp_expand_imm_half(imm8),
                };
                let v = self.b.i64(bits);
                self.b.set_vreg_half(rd, false, v);
                self.b.set_vreg_half(rd, true, zero);
            }
            FpSimdKind::FpCvtInt => {
                let sf = (word >> 31) & 1 != 0;
                let ftype = (word >> 22) & 3;
                let rmode = (word >> 19) & 3;
                let opcode = (word >> 16) & 7;
                let rn = ((word >> 5) & 31) as u8;
                let rd = (word & 31) as u8;
                match (rmode, opcode) {
                    (0b00, 0b110) => {
                        // FMOV GP <- FP (half forms zero-extend the 16-bit value)
                        let v = self.b.get_vreg_half(rn, false);
                        let v = if ftype == 3 {
                            let m = self.b.i64(0xFFFF);
                            let h = self.b.and(v, m);
                            self.b.trunc(h, if sf { Type::I64 } else { Type::I32 })
                        } else if sf {
                            v
                        } else {
                            self.b.trunc(v, Type::I32)
                        };
                        self.set(rd, v, false);
                    }
                    (0b00, 0b111) => {
                        // FMOV FP <- GP (half writes keep only bits 15:0 and clear the rest)
                        let v = self.r(sf, rn, false);
                        let v64 = self.b.zext(v, Type::I64);
                        let v64 = if ftype == 3 {
                            let m = self.b.i64(0xFFFF);
                            self.b.and(v64, m)
                        } else {
                            v64
                        };
                        self.b.set_vreg_half(rd, false, v64);
                        self.b.set_vreg_half(rd, true, zero);
                    }
                    (0b01, 0b110) => {
                        // FMOV Xd, Vn.D[1]
                        let v = self.b.get_vreg_half(rn, true);
                        self.set(rd, v, false);
                    }
                    (0b01, 0b111) => {
                        // FMOV Vd.D[1], Xn
                        let v = self.x(rn, false);
                        self.b.set_vreg_half(rd, true, v);
                    }
                    (0b00, 0b010) | (0b00, 0b011) => {
                        // SCVTF / UCVTF (int -> fp)
                        let unsigned = opcode & 1;
                        let val = self.x(rn, false);
                        let imm = (rd as u32) | (ftype << 5) | (unsigned << 7) | ((sf as u32) << 8);
                        self.b.call_helper(HelperId::IntToFp as u16, imm, val, zero);
                    }
                    _ => {
                        // FCVT{N,P,M,Z,A}{S,U} (fp -> int)
                        let rm_enc = match (rmode, opcode >> 1) {
                            (0b00, 0b00) => 0u32, // N
                            (0b00, 0b10) => 4u32, // A
                            (0b01, 0b00) => 1u32, // P
                            (0b10, 0b00) => 2u32, // M
                            _ => 3u32,            // Z
                        };
                        let unsigned = opcode & 1;
                        let imm = (rn as u32) | (ftype << 5) | (rm_enc << 7) | (unsigned << 10) | ((sf as u32) << 11);
                        let res = self.b.call_helper(HelperId::FpToInt as u16, imm, zero, zero);
                        let res = if sf { res } else { self.b.trunc(res, Type::I32) };
                        self.set(rd, res, false);
                    }
                }
            }
            FpSimdKind::FpCvtFixed => {
                let sf = (word >> 31) & 1 != 0;
                let ftype = (word >> 22) & 3;
                let opcode = (word >> 16) & 7;
                let scale = (word >> 10) & 0x3F;
                let fbits = 64 - scale;
                let rn = ((word >> 5) & 31) as u8;
                let rd = (word & 31) as u8;
                if matches!(opcode, 0b010 | 0b011) {
                    // SCVTF / UCVTF fixed-point
                    let unsigned = opcode & 1;
                    let val = self.x(rn, false);
                    let imm = (rd as u32) | (ftype << 5) | (unsigned << 7) | ((sf as u32) << 8) | (fbits << 9);
                    self.b.call_helper(HelperId::IntToFp as u16, imm, val, zero);
                } else {
                    // FCVTZS / FCVTZU fixed-point
                    let unsigned = opcode & 1;
                    let imm = (rn as u32)
                        | (ftype << 5)
                        | (3u32 << 7) // RZ
                        | (unsigned << 10)
                        | ((sf as u32) << 11)
                        | (fbits << 12);
                    let res = self.b.call_helper(HelperId::FpToInt as u16, imm, zero, zero);
                    let res = if sf { res } else { self.b.trunc(res, Type::I32) };
                    self.set(rd, res, false);
                }
            }
            FpSimdKind::SimdCopy => {
                let q = (word >> 30) & 1 != 0;
                let op = (word >> 29) & 1 != 0;
                let imm5 = (word >> 16) & 31;
                let imm4 = (word >> 11) & 15;
                let rn = ((word >> 5) & 31) as u8;
                let rd = (word & 31) as u8;
                let tz = imm5.trailing_zeros().min(3) as u8;
                let idx = (imm5 >> (tz + 1)) as u8;
                if op {
                    // INS (element)
                    let src_idx = (imm4 >> tz) as u8;
                    let v = self.get_v_elem(rn, tz, src_idx);
                    self.set_v_elem(rd, tz, idx, v);
                } else {
                    match imm4 {
                        0b0000 => {
                            // DUP (element) — scalar encoding has bit 28 == 1 (`0x5e...`).
                            let is_scalar = (word >> 28) & 1 != 0;
                            let v = self.get_v_elem(rn, tz, idx);
                            if is_scalar {
                                let v64 = self.b.zext(v, Type::I64);
                                self.b.set_vreg_half(rd, false, v64);
                                self.b.set_vreg_half(rd, true, zero);
                            } else {
                                let v64 = self.b.zext(v, Type::I64);
                                let mut rep = v64;
                                let mut cur = 8u8 << tz;
                                while cur < 64 {
                                    let sh = self.b.i64(cur as u64);
                                    let shifted = self.b.shl(rep, sh);
                                    rep = self.b.or(rep, shifted);
                                    cur *= 2;
                                }
                                self.b.set_vreg_half(rd, false, rep);
                                self.b.set_vreg_half(rd, true, if q { rep } else { zero });
                            }
                        }
                        0b0001 => {
                            // DUP (general)
                            let v = self.x(rn, false);
                            let ebits = 8u8 << tz;
                            let mask = if tz == 3 { u64::MAX } else { (1u64 << ebits) - 1 };
                            let m = self.b.i64(mask);
                            let mut rep = self.b.and(v, m);
                            let mut cur = ebits;
                            while cur < 64 {
                                let sh = self.b.i64(cur as u64);
                                let shifted = self.b.shl(rep, sh);
                                rep = self.b.or(rep, shifted);
                                cur *= 2;
                            }
                            self.b.set_vreg_half(rd, false, rep);
                            self.b.set_vreg_half(rd, true, if q { rep } else { zero });
                        }
                        0b0011 => {
                            // INS (general)
                            let v = self.x(rn, false);
                            self.set_v_elem(rd, tz, idx, v);
                        }
                        0b0101 => {
                            // SMOV: sign-extend element from lane width to 32 or 64 bits.
                            let ebits = 8u8 << tz;
                            let per_half = 8u8 >> tz;
                            let hi = idx >= per_half;
                            let sub_idx = if hi { idx - per_half } else { idx };
                            let half = self.b.get_vreg_half(rn, hi);
                            let sv64 = self.b.extract(half, sub_idx * ebits, ebits, true);
                            let sv = if q { sv64 } else { self.b.trunc(sv64, Type::I32) };
                            self.set(rd, sv, false);
                        }
                        0b0111 => {
                            // UMOV
                            let v = self.get_v_elem(rn, tz, idx);
                            self.set(rd, v, false);
                        }
                        _ => {}
                    }
                }
            }
            FpSimdKind::SimdModImm => {
                let q = (word >> 30) & 1 != 0;
                let op = (word >> 29) & 1 != 0;
                let abc = (word >> 16) & 7;
                let cmode = (word >> 12) & 0xF;
                let defgh = (word >> 5) & 0x1F;
                let rd = (word & 31) as u8;
                let imm8 = ((abc << 5) | defgh) as u8;
                let pattern: u64 = match cmode {
                    0b0000 | 0b0001 => {
                        let w = imm8 as u32;
                        ((w as u64) << 32) | (w as u64)
                    }
                    0b0010 | 0b0011 => {
                        let w = (imm8 as u32) << 8;
                        ((w as u64) << 32) | (w as u64)
                    }
                    0b0100 | 0b0101 => {
                        let w = (imm8 as u32) << 16;
                        ((w as u64) << 32) | (w as u64)
                    }
                    0b0110 | 0b0111 => {
                        let w = (imm8 as u32) << 24;
                        ((w as u64) << 32) | (w as u64)
                    }
                    0b1000 | 0b1001 => {
                        let h = imm8 as u64;
                        h | (h << 16) | (h << 32) | (h << 48)
                    }
                    0b1010 | 0b1011 => {
                        let h = (imm8 as u64) << 8;
                        h | (h << 16) | (h << 32) | (h << 48)
                    }
                    0b1100 => {
                        let w = ((imm8 as u32) << 8) | 0xFF;
                        ((w as u64) << 32) | (w as u64)
                    }
                    0b1101 => {
                        let w = ((imm8 as u32) << 16) | 0xFFFF;
                        ((w as u64) << 32) | (w as u64)
                    }
                    0b1110 => {
                        if !op {
                            let b = imm8 as u64;
                            b * 0x0101_0101_0101_0101
                        } else {
                            let mut r = 0u64;
                            for i in 0..8 {
                                if ((imm8 >> i) & 1) != 0 {
                                    r |= 0xFFu64 << (i * 8);
                                }
                            }
                            r
                        }
                    }
                    _ => {
                        // cmode == 1111: FMOV; bits 11:10 == 11 selects the FP16 form.
                        if ((word >> 10) & 3) == 3 {
                            let h = Self::fp_expand_imm_half(imm8);
                            h | (h << 16) | (h << 32) | (h << 48)
                        } else if !op {
                            let f = Self::fp_expand_imm(imm8, false);
                            f | (f << 32)
                        } else {
                            Self::fp_expand_imm(imm8, true)
                        }
                    }
                };
                let is_orr_bic = cmode <= 0b1011 && (cmode & 1) == 1;
                let final_pat = if op && cmode != 0b1110 && cmode != 0b1111 && !is_orr_bic {
                    !pattern
                } else {
                    pattern
                };
                let pv = self.b.i64(final_pat);
                if is_orr_bic {
                    let lo = self.b.get_vreg_half(rd, false);
                    let hi = self.b.get_vreg_half(rd, true);
                    let (nlo, nhi) = if op {
                        // BIC
                        let np = self.b.i64(!pattern);
                        (self.b.and(lo, np), self.b.and(hi, np))
                    } else {
                        // ORR
                        (self.b.or(lo, pv), self.b.or(hi, pv))
                    };
                    self.b.set_vreg_half(rd, false, nlo);
                    self.b.set_vreg_half(rd, true, if q { nhi } else { zero });
                } else {
                    self.b.set_vreg_half(rd, false, pv);
                    self.b.set_vreg_half(rd, true, if q { pv } else { zero });
                }
            }
            FpSimdKind::SimdShiftImm => {
                self.b.call_helper(HelperId::SimdShiftImm as u16, word, zero, zero);
            }
            FpSimdKind::SimdThreeSame => {
                self.b.call_helper(HelperId::SimdThreeSame as u16, word, zero, zero);
            }
            FpSimdKind::SimdThreeDiff => {
                self.b.call_helper(HelperId::SimdThreeDiff as u16, word, zero, zero);
            }
            FpSimdKind::SimdTwoRegMisc => {
                self.b.call_helper(HelperId::SimdTwoRegMisc as u16, word, zero, zero);
            }
            FpSimdKind::SimdIndexed => {
                self.b.call_helper(HelperId::SimdIndexed as u16, word, zero, zero);
            }
            FpSimdKind::SimdAcrossLanes => {
                self.b.call_helper(HelperId::SimdAcrossLanes as u16, word, zero, zero);
            }
            FpSimdKind::SimdPermute => {
                self.b.call_helper(HelperId::SimdPermute as u16, word, zero, zero);
            }
            FpSimdKind::SimdExt => {
                self.b.call_helper(HelperId::SimdExt as u16, word, zero, zero);
            }
            FpSimdKind::SimdTbl => {
                self.b.call_helper(HelperId::SimdTbl as u16, word, zero, zero);
            }
            FpSimdKind::SimdScalarPairwise => {
                self.b
                    .call_helper(HelperId::SimdScalarPairwise as u16, word, zero, zero);
            }
            FpSimdKind::SimdScalarThreeSame => {
                self.b
                    .call_helper(HelperId::SimdScalarThreeSame as u16, word, zero, zero);
            }
            FpSimdKind::SimdScalarTwoRegMisc => {
                self.b
                    .call_helper(HelperId::SimdScalarTwoRegMisc as u16, word, zero, zero);
            }
            FpSimdKind::SimdScalarShiftImm => {
                self.b
                    .call_helper(HelperId::SimdScalarShiftImm as u16, word, zero, zero);
            }
            FpSimdKind::SimdScalarIndexed => {
                self.b.call_helper(HelperId::SimdScalarIndexed as u16, word, zero, zero);
            }
            FpSimdKind::Aes => {
                let rd = word & 31;
                let rn = (word >> 5) & 31;
                let op = ((word >> 12) & 0x1F) - 0b00100;
                let imm = rd | (rn << 5) | (op << 10);
                self.b.call_helper(HelperId::Aes as u16, imm, zero, zero);
            }
            FpSimdKind::Sha1 => {
                let rd = word & 31;
                let rn = (word >> 5) & 31;
                let rm = (word >> 16) & 31;
                let op = if ((word >> 21) & 1) == 0 {
                    // SHA1C=0, SHA1P=1, SHA1M=2, SHA1SU0=3
                    (word >> 12) & 3
                } else {
                    // SHA1H=4, SHA1SU1=5
                    4 + ((word >> 12) & 1)
                };
                let imm = rd | (rn << 5) | (rm << 10) | (op << 15);
                self.b.call_helper(HelperId::Sha1 as u16, imm, zero, zero);
            }
            FpSimdKind::Sha256 => {
                let rd = word & 31;
                let rn = (word >> 5) & 31;
                let rm = (word >> 16) & 31;
                let op = if ((word >> 21) & 1) == 0 {
                    match (word >> 12) & 0xF {
                        0b0100 => 0u32, // SHA256H
                        0b0101 => 1u32, // SHA256H2
                        _ => 3u32,      // SHA256SU1
                    }
                } else {
                    2u32 // SHA256SU0
                };
                let imm = rd | (rn << 5) | (rm << 10) | (op << 15);
                self.b.call_helper(HelperId::Sha256 as u16, imm, zero, zero);
            }
        }
    }
}

const fn mem_type(size: u8) -> Type {
    match size {
        0 => Type::I8,
        1 => Type::I16,
        2 => Type::I32,
        _ => Type::I64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use luigi_ir::{Block, Inst, verify};

    const ADD_X0_X0_X1: u32 = 0x8b01_0000;
    const ADD_X2_X2_X3: u32 = 0x8b03_0042;
    const ADD_X1_X1_X1: u32 = 0x8b01_0021;
    const CMP_X1_X2: u32 = 0xeb02_003f;
    const B_PLUS_8: u32 = 0x1400_0002;
    const B_EQUALS_PLUS_8: u32 = 0x5400_0040;
    const RET: u32 = 0xd65f_03c0;

    fn lift_words(pc: u64, words: &[u32], max_insns: usize) -> Region {
        let region = lift_block(pc, max_insns, &mut |at| {
            let off = at.checked_sub(pc)?;
            words.get((off / 4) as usize).copied()
        });
        verify(&region).unwrap_or_else(|e| panic!("{e}\n{}", luigi_ir::text::print(&region)));
        region
    }

    fn terminator_is_exit_direct_to(region: &Region, block: Block, target: u64) -> bool {
        matches!(
            region.terminator(block),
            Some(Inst::ExitDirect { pc }) if region.resolve_pc(region.entry_pc, *pc) == target
        )
    }

    #[test]
    fn unconditional_branch_continues_in_the_same_block() {
        // add x0, x0, x1 ; b .+8 ; add x2, x2, x3 ; ret
        let words = [ADD_X0_X0_X1, B_PLUS_8, ADD_X2_X2_X3, RET];
        let region = lift_words(0x1000, &words, 8);
        assert_eq!(region.num_blocks(), 1);
        let block = Block::ENTRY;
        assert!(matches!(region.terminator(block), Some(Inst::ExitIndirect { .. })));
        assert!(
            region.block_insts(block).iter().any(|&v| region.inst_pc(v) == 0x100c),
            "the branch target was lifted"
        );
    }

    #[test]
    fn backward_branch_to_lifted_code_ends_the_region() {
        // add x0, x0, x1 ; b .-4 (back to the add)
        let words = [ADD_X0_X0_X1, 0x17ff_ffff];
        let region = lift_words(0x1000, &words, 8);
        assert_eq!(region.num_blocks(), 1);
        assert!(terminator_is_exit_direct_to(&region, Block::ENTRY, 0x1000));
    }

    #[test]
    fn branch_to_another_page_ends_the_region() {
        let region = lift_words(0x1ffc, &[B_PLUS_8], 8);
        assert_eq!(region.num_blocks(), 1);
        assert!(terminator_is_exit_direct_to(&region, Block::ENTRY, 0x2004));
    }

    #[test]
    fn conditional_branch_continues_fallthrough_with_a_side_exit() {
        // cmp x1, x2 ; b.eq .+8 ; add x0, x0, x1 ; add x2, x2, x3 ; ret
        let words = [CMP_X1_X2, B_EQUALS_PLUS_8, ADD_X0_X0_X1, ADD_X2_X2_X3, RET];
        let region = lift_words(0x1000, &words, 16);
        assert!(region.num_blocks() >= 3);
        let entry_terms: Vec<Block> = region.successors(Block::ENTRY).collect();
        assert_eq!(entry_terms.len(), 2);
        let side = entry_terms[0];
        let cont = entry_terms[1];
        assert!(terminator_is_exit_direct_to(&region, side, 0x100c));
        assert!(matches!(region.terminator(cont), Some(Inst::ExitIndirect { .. })));
        let pcs: Vec<u64> = region.block_insts(cont).iter().map(|&v| region.inst_pc(v)).collect();
        assert!(pcs.contains(&0x1008), "{pcs:?}");
        assert!(pcs.contains(&0x100c), "{pcs:?}");
        let exits = region
            .blocks()
            .filter(|&b| matches!(region.terminator(b), Some(Inst::ExitDirect { .. })))
            .count();
        assert_eq!(exits, 1, "the taken path is one side exit");
    }

    #[test]
    fn backward_conditional_branch_stays_a_side_exit() {
        // cmp x1, x2 ; b.eq .-4 (back to the cmp) ; add x0, x0, x1 ; ret
        let words = [CMP_X1_X2, 0x54ff_ffe0, ADD_X0_X0_X1, RET];
        let region = lift_words(0x1000, &words, 8);
        let mut succs = region.successors(Block::ENTRY);
        let side = succs.next().unwrap();
        let cont = succs.next().unwrap();
        assert!(terminator_is_exit_direct_to(&region, side, 0x1000));
        assert!(matches!(region.terminator(cont), Some(Inst::ExitIndirect { .. })));
        assert!(
            !region.successors(Block::ENTRY).any(|b| b == Block::ENTRY),
            "the backward branch is not an internal loop"
        );
    }

    #[test]
    fn conditional_branch_at_page_end_ends_the_region() {
        let words = [CMP_X1_X2, B_EQUALS_PLUS_8];
        let region = lift_words(0x1ff8, &words, 16);
        assert_eq!(region.num_blocks(), 3);
        let mut targets: Vec<u64> = region
            .blocks()
            .filter_map(|b| match region.terminator(b) {
                Some(Inst::ExitDirect { pc }) => Some(region.resolve_pc(region.entry_pc, *pc)),
                _ => None,
            })
            .collect();
        targets.sort_unstable();
        assert_eq!(targets, vec![0x2000, 0x2004]);
    }

    #[test]
    fn max_insns_one_lifts_one_instruction() {
        // add x0, x0, x1 ; add x1, x1, x1
        let words = [ADD_X0_X0_X1, ADD_X1_X1_X1];
        let region = lift_words(0x1000, &words, 1);
        assert_eq!(region.num_blocks(), 1);
        assert!(terminator_is_exit_direct_to(&region, Block::ENTRY, 0x1004));
        for b in region.blocks() {
            for &v in region.block_insts(b) {
                assert_ne!(region.inst_pc(v), 0x1004, "second instruction was lifted");
            }
        }
    }

    #[test]
    fn side_exit_budget_ends_the_superblock() {
        let mut words = Vec::new();
        for _ in 0..(MAX_SIDE_EXITS + 4) {
            words.push(CMP_X1_X2);
            words.push(B_EQUALS_PLUS_8);
        }
        words.push(RET);
        let region = lift_words(0x1000, &words, 256);
        assert_eq!(region.num_blocks(), 1 + 2 * MAX_SIDE_EXITS + 2);
        let exits = region
            .blocks()
            .filter(|&b| matches!(region.terminator(b), Some(Inst::ExitDirect { .. })))
            .count();
        assert_eq!(exits, MAX_SIDE_EXITS + 2);
    }

    #[test]
    fn bl_continues_into_the_callee_and_stops_at_ret() {
        // bl .+4 ; ret
        let words = [0x9400_0001, RET];
        let region = lift_words(0x1000, &words, 8);
        assert_eq!(region.num_blocks(), 1);
        assert!(matches!(
            region.terminator(Block::ENTRY),
            Some(Inst::ExitIndirect { .. })
        ));
        assert!(
            region.block_insts(Block::ENTRY).iter().any(|&v| matches!(
                region.inst(v),
                Inst::SetReg {
                    reg: GuestReg::X(30),
                    ..
                }
            )),
            "BL writes the link register"
        );
    }

    /// The checks and accesses of `words` in order, as they appear in the text format.
    fn checks(words: &[u32], config: LiftConfig) -> Vec<String> {
        let pc = 0x1000;
        let region = lift_block_with(pc, words.len(), config, &mut |at| {
            words.get((at.wrapping_sub(pc) / 4) as usize).copied()
        });
        verify(&region).unwrap_or_else(|e| panic!("{e}\n{}", luigi_ir::text::print(&region)));
        region
            .blocks()
            .flat_map(|b| region.block_insts(b))
            .filter_map(|&v| match region.inst(v) {
                Inst::CheckAlign { check, .. } => Some(check.to_string()),
                _ => None,
            })
            .collect()
    }

    const LDR_X0_X1: u32 = 0xf940_0020;
    const LDR_Q0_X1: u32 = 0x3dc0_0020;
    const LDP_X0_X2_X1: u32 = 0xa940_0820;
    const LD1_V0_4S_X1: u32 = 0x4c40_7820;
    const LDXR_X0_X1: u32 = 0xc85f_7c20;
    const LDAXP_X0_X2_X1: u32 = 0xc87f_8820;
    const LDAR_X0_X1: u32 = 0xc8df_fc20;
    const STLRB_W0_X1: u32 = 0x089f_fc20;
    const STP_X29_X30_SP_PRE: u32 = 0xa9bf_7bfd;
    const LDR_X0_SP: u32 = 0xf940_03e0;
    const ADD_SP_SP_16: u32 = 0x9100_43ff;
    const ADD_SP_SP_8: u32 = 0x9100_23ff;

    #[test]
    fn only_exclusive_and_ordered_accesses_are_always_checked() {
        let config = LiftConfig::default();
        let plain = [LDR_X0_X1, LDR_Q0_X1, LDP_X0_X2_X1, LD1_V0_4S_X1, LDR_X0_SP, STLRB_W0_X1];
        assert_eq!(checks(&plain, config), [""; 0]);
        assert_eq!(
            checks(&[LDXR_X0_X1, LDAXP_X0_X2_X1, LDAR_X0_X1], config),
            ["r8", "r16", "r8"]
        );
    }

    #[test]
    fn sctlr_a_checks_the_element_of_every_access() {
        let config = LiftConfig {
            check_align: true,
            ..LiftConfig::default()
        };
        let words = [LDR_X0_X1, LDR_Q0_X1, LDP_X0_X2_X1, LD1_V0_4S_X1];
        assert_eq!(checks(&words, config), ["r8", "r16", "r8", "r4"]);
    }

    #[test]
    fn sp_is_checked_again_only_after_it_may_have_become_unaligned() {
        let config = LiftConfig {
            check_sp: true,
            ..LiftConfig::default()
        };
        let words = [STP_X29_X30_SP_PRE, LDR_X0_SP, ADD_SP_SP_16, LDR_X0_SP];
        assert_eq!(checks(&words, config), ["sp"]);
        let words = [LDR_X0_SP, ADD_SP_SP_8, LDR_X0_SP, LDR_X0_X1];
        assert_eq!(checks(&words, config), ["sp", "sp"]);
    }
}
