//! Lifter: decoded A64 instructions to Luigi IR.

use luigi_ir::{
    BinaryOp, Builder, Cond, ExceptionKind, FenceKind, GuestReg, IntCC, Ordering, Region, Type, UnaryOp, Value,
};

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
    let mut lifter = Lifter { b: Builder::new(pc) };
    let mut pc = pc;
    for i in 0..max_insns.max(1) {
        if i > 0 && pc.is_multiple_of(PAGE_SIZE) {
            break;
        }
        lifter.b.set_current_pc(pc);
        let Some(word) = fetch(pc) else {
            lifter.b.exit_exception(ExceptionKind::InsnAbort, pc, 0);
            return lifter.b.finish();
        };
        if lifter.insn(decode(word), word, pc) {
            return lifter.b.finish();
        }
        pc = pc.wrapping_add(4);
    }
    lifter.b.exit_direct(pc);
    lifter.b.finish()
}

struct Lifter {
    b: Builder,
}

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
            (31, true) => self.b.set_reg(GuestReg::Sp, v),
            (31, false) => {}
            _ => self.b.set_reg(GuestReg::X(r), v),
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

    /// Ends the region with a two-way branch on `cond` to `taken` / `not_taken`.
    fn branch(&mut self, cond: Value, taken: u64, not_taken: u64) {
        let (t, f) = (self.b.create_block(), self.b.create_block());
        self.b.cond_br(cond, t, f);
        self.b.switch_to(t);
        self.b.exit_direct(taken);
        self.b.switch_to(f);
        self.b.exit_direct(not_taken);
    }

    fn undef(&mut self, pc: u64, word: u32) {
        self.b.exit_exception(ExceptionKind::Undef, pc, word);
    }

    /// Lifts one instruction at `pc`. Returns true if it ended the region.
    fn insn(&mut self, insn: Insn, word: u32, pc: u64) -> bool {
        let next = pc.wrapping_add(4);
        match insn {
            Insn::Adr { rd, offset } => {
                let v = self.b.i64(pc.wrapping_add(offset as u64));
                self.set(rd, v, false);
            }
            Insn::Adrp { rd, offset } => {
                let v = self.b.i64((pc & !0xfff).wrapping_add(offset as u64));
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
                self.add_sub(sub, set_flags, rd, n, m, !set_flags);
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
                self.b.exit_direct(pc.wrapping_add(offset as u64));
                return true;
            }
            Insn::Bl { offset } => {
                let ret = self.b.i64(next);
                self.b.set_reg(GuestReg::X(30), ret);
                self.b.exit_direct(pc.wrapping_add(offset as u64));
                return true;
            }
            Insn::BCond { cond, offset } => {
                let target = pc.wrapping_add(offset as u64);
                match self.nzcv_cond(cond) {
                    Some(c) => self.branch(c, target, next),
                    None => self.b.exit_direct(target),
                }
                return true;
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
                self.branch(c, pc.wrapping_add(offset as u64), next);
                return true;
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
                self.branch(c, pc.wrapping_add(offset as u64), next);
                return true;
            }
            Insn::BranchReg { op, rn } => {
                let target = self.x(rn, false);
                if op == BranchRegOp::Blr {
                    let ret = self.b.i64(next);
                    self.b.set_reg(GuestReg::X(30), ret);
                }
                self.b.exit_indirect(target);
                return true;
            }
            Insn::Exception { op, imm } => {
                let kind = match op {
                    ExceptionOp::Svc => ExceptionKind::Svc,
                    ExceptionOp::Hvc => ExceptionKind::Hvc,
                    ExceptionOp::Smc => ExceptionKind::Smc,
                    ExceptionOp::Brk => ExceptionKind::Brk,
                    ExceptionOp::Hlt => ExceptionKind::Hlt,
                };
                self.b.exit_exception(kind, pc, imm as u32);
                return true;
            }
            Insn::Hint { op } => {
                if matches!(op, 2 | 3) {
                    self.b.exit_exception(ExceptionKind::Wfi, pc, op as u32);
                    return true;
                }
            }
            Insn::Barrier { op, crm } => match op {
                BarrierOp::Clrex => {}
                BarrierOp::Dmb => self.b.fence(match crm & 3 {
                    1 => FenceKind::Load,
                    2 => FenceKind::Store,
                    _ => FenceKind::Full,
                }),
                BarrierOp::Dsb => self.b.fence(FenceKind::Full),
                BarrierOp::Isb => {
                    self.b.fence(FenceKind::Isb);
                    self.b.exit_direct(next);
                    return true;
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
            Insn::Mrs { rt, reg } => {
                let imm = ((reg.0 as u32) << 5) | rt as u32;
                self.b.exit_exception(ExceptionKind::Mrs, pc, imm);
                return true;
            }
            Insn::Msr { reg, rt } => {
                let imm = ((reg.0 as u32) << 5) | rt as u32;
                self.b.exit_exception(ExceptionKind::Msr, pc, imm);
                return true;
            }
            Insn::MsrImm { op1, crm, op2 } => {
                let imm = ((op1 as u32) << 7) | ((crm as u32) << 3) | op2 as u32;
                self.b.exit_exception(ExceptionKind::MsrImm, pc, imm);
                return true;
            }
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
                return true;
            }
            Insn::Eret => {
                self.b.exit_exception(ExceptionKind::Eret, pc, 0);
                return true;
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
                    self.set(rn, moved, true);
                }
            }
            Insn::LoadLiteral { kind, rt, offset } => {
                let addr = self.b.i64(pc.wrapping_add(offset as u64));
                let v = match kind {
                    LiteralKind::Prefetch => return false,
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
                if load {
                    let v = self.b.load(t, addr, Ordering::Acquire);
                    self.set(rt, v, false);
                } else {
                    let v = self.x(rt, false);
                    let v = self.b.trunc(v, t);
                    self.b.store(addr, v, Ordering::Release);
                }
            }
            Insn::Udf { .. } | Insn::Undefined | Insn::Unsupported => {
                self.undef(pc, word);
                return true;
            }
        }
        false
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
            AddrMode::PreIndex(off) => {
                let off = self.b.i64(off as u64);
                let a = self.b.add(base, off);
                (a, Some(a))
            }
            AddrMode::PostIndex(off) => {
                let off = self.b.i64(off as u64);
                let a = self.b.add(base, off);
                (base, Some(a))
            }
            AddrMode::Register { rm, extend, shift } => {
                let off = self.extended(true, rm, extend, shift);
                (self.b.add(base, off), None)
            }
        };
        let t = mem_type(size);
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
        if let Some(a) = writeback {
            self.set(rn, a, true);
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
