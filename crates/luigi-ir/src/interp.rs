//! Reference interpreter: executes a region directly on a [`GuestState`] and a [`Memory`].
//!
//! It is the oracle for the lifter (vectors run through it) and for the backend (JIT results must match it).
//! Clarity beats speed here.

use crate::inst::{Block, Inst, Value};
use crate::region::Region;
use crate::state::GuestState;
use crate::types::{AtomicOp, BinaryOp, ExceptionKind, ExtOp, Type, UnaryOp, mask, sign_extend};

/// A guest memory access that could not be completed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Fault {
    pub addr: u64,
    pub size: u32,
    pub write: bool,
}

/// Guest memory as the interpreter sees it.
pub trait Memory {
    fn read(&mut self, addr: u64, buf: &mut [u8]) -> Result<(), Fault>;
    fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), Fault>;
}

/// How a region was left.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Exit {
    /// `exit_direct` or `exit_indirect`: `pc` holds the next guest address.
    Jump { indirect: bool },
    /// `exit_exception`: `pc` holds the address of the instruction that caused it.
    Exception { kind: ExceptionKind, imm: u32 },
    /// A load or store faulted. Guest state is as of the faulting access; `pc` is not updated.
    Fault(Fault),
}

/// Runs `region` from its entry block until it exits.
///
/// The region must pass [`crate::verify`]; the interpreter panics on malformed IR.
pub fn run(region: &Region, state: &mut GuestState, mem: &mut dyn Memory) -> Exit {
    let mut vals = vec![0u128; region.num_insts()];
    let mut block = Block::ENTRY;
    loop {
        let mut next = None;
        for &v in region.block_insts(block) {
            match step(region, v, &mut vals, state, mem) {
                Step::Next => {}
                Step::Goto(b) => {
                    next = Some(b);
                    break;
                }
                Step::Exit(exit) => return exit,
            }
        }
        block = next.expect("block without terminator");
    }
}

enum Step {
    Next,
    Goto(Block),
    Exit(Exit),
}

/// arm64 `AddWithCarry` on `bits`-bit operands, returning (result, NZCV).
pub fn add_with_carry(x: u128, y: u128, carry: bool, bits: u32) -> (u128, u8) {
    let m = mask(bits);
    let (x, y) = (x & m, y & m);
    let unsigned = x + y + carry as u128;
    let signed = sign_extend(x, bits) + sign_extend(y, bits) + carry as i128;
    let result = unsigned & m;
    let n = (result >> (bits - 1)) & 1 == 1;
    let z = result == 0;
    let c = result != unsigned;
    let v = sign_extend(result, bits) != signed;
    (result, nzcv(n, z, c, v))
}

const fn nzcv(n: bool, z: bool, c: bool, v: bool) -> u8 {
    (n as u8) << 3 | (z as u8) << 2 | (c as u8) << 1 | v as u8
}

/// Evaluates a unary operation on a `bits`-bit value.
pub fn eval_unary(op: UnaryOp, a: u128, bits: u32) -> u128 {
    let m = mask(bits);
    let r = match op {
        UnaryOp::Not => !a,
        UnaryOp::Neg => a.wrapping_neg(),
        UnaryOp::Clz => (a.leading_zeros() - (128 - bits)) as u128,
        UnaryOp::Ctz => {
            if a == 0 {
                bits as u128
            } else {
                a.trailing_zeros() as u128
            }
        }
        UnaryOp::Popcnt => a.count_ones() as u128,
        UnaryOp::Bswap => a.swap_bytes() >> (128 - bits),
        UnaryOp::Rbit => a.reverse_bits() >> (128 - bits),
    };
    r & m
}

/// Evaluates a binary operation on `bits`-bit values.
pub fn eval_binary(op: BinaryOp, a: u128, b: u128, bits: u32) -> u128 {
    let m = mask(bits);
    let (sa, sb) = (sign_extend(a, bits), sign_extend(b, bits));
    let amt = (b % bits as u128) as u32;
    let r = match op {
        BinaryOp::Add => a.wrapping_add(b),
        BinaryOp::Sub => a.wrapping_sub(b),
        BinaryOp::Mul => a.wrapping_mul(b),
        BinaryOp::Umulh => (a * b) >> bits,
        BinaryOp::Smulh => ((sa * sb) >> bits) as u128,
        BinaryOp::Udiv => a.checked_div(b).unwrap_or(0),
        BinaryOp::Sdiv => {
            if b == 0 {
                0
            } else {
                sa.wrapping_div(sb) as u128
            }
        }
        BinaryOp::And => a & b,
        BinaryOp::Or => a | b,
        BinaryOp::Xor => a ^ b,
        BinaryOp::Andn => a & !b,
        BinaryOp::Shl => a << amt,
        BinaryOp::Lshr => a >> amt,
        BinaryOp::Ashr => (sa >> amt) as u128,
        BinaryOp::Ror => {
            if amt == 0 {
                a
            } else {
                (a >> amt) | (a << (bits - amt))
            }
        }
    };
    r & m
}

/// Evaluates a pure instruction (no guest state, memory or control flow) given its operand values.
/// Returns `None` for instructions that are not pure.
pub fn eval_pure(region: &Region, v: Value, get: impl Fn(Value) -> u128) -> Option<u128> {
    let bits = |x: Value| region.ty(x).bits();
    let result_ty = region.data(v).ty;
    Some(match *region.inst(v) {
        Inst::Const { value } => value.get(),
        Inst::Unary { op, arg } => eval_unary(op, get(arg), bits(arg)),
        Inst::Binary { op, lhs, rhs } => eval_binary(op, get(lhs), get(rhs), bits(lhs)),
        Inst::Icmp { cc, lhs, rhs } => cc.eval(get(lhs), get(rhs), bits(lhs)) as u128,
        Inst::Ext { op, arg } => {
            let to = result_ty?.mask();
            match op {
                ExtOp::Zext | ExtOp::Trunc => get(arg) & to,
                ExtOp::Sext => sign_extend(get(arg), bits(arg)) as u128 & to,
            }
        }
        Inst::Extract {
            arg,
            lsb,
            width,
            signed,
        } => {
            let field = (get(arg) >> lsb) & mask(width as u32);
            if signed {
                sign_extend(field, width as u32) as u128 & mask(bits(arg))
            } else {
                field
            }
        }
        Inst::Deposit { dst, src, lsb, width } => {
            let m = mask(width as u32) << lsb;
            ((get(dst) & !m) | ((get(src) << lsb) & m)) & mask(bits(dst))
        }
        Inst::Select { cond, then, els } => {
            if get(cond) != 0 {
                get(then)
            } else {
                get(els)
            }
        }
        Inst::Adc { lhs, rhs, carry } => add_with_carry(get(lhs), get(rhs), get(carry) != 0, bits(lhs)).0,
        Inst::Sbc { lhs, rhs, carry } => add_with_carry(get(lhs), !get(rhs), get(carry) != 0, bits(lhs)).0,
        Inst::AddFlags { lhs, rhs } => add_with_carry(get(lhs), get(rhs), false, bits(lhs)).1 as u128,
        Inst::SubFlags { lhs, rhs } => add_with_carry(get(lhs), !get(rhs), true, bits(lhs)).1 as u128,
        Inst::AdcFlags { lhs, rhs, carry } => add_with_carry(get(lhs), get(rhs), get(carry) != 0, bits(lhs)).1 as u128,
        Inst::SbcFlags { lhs, rhs, carry } => add_with_carry(get(lhs), !get(rhs), get(carry) != 0, bits(lhs)).1 as u128,
        Inst::LogicFlags { arg } => {
            let n = bits(arg);
            let a = get(arg);
            nzcv((a >> (n - 1)) & 1 == 1, a == 0, false, false) as u128
        }
        Inst::Cond { flags, cc } => cc.holds(get(flags) as u8) as u128,
        Inst::FlagsPack { flags } => (get(flags) & 0xF) << 28,
        Inst::FlagsUnpack { arg } => (get(arg) >> 28) & 0xF,
        _ => return None,
    })
}

fn step(region: &Region, v: Value, vals: &mut [u128], state: &mut GuestState, mem: &mut dyn Memory) -> Step {
    let get = |vals: &[u128], x: Value| vals[x.index()];
    let bits = |x: Value| region.ty(x).bits();
    let result_ty = region.data(v).ty;
    if let Some(r) = eval_pure(region, v, |x| vals[x.index()]) {
        vals[v.index()] = r;
        return Step::Next;
    }
    let r: u128 = match *region.inst(v) {
        Inst::GetReg { reg } => state.reg(reg) as u128,
        Inst::SetReg { reg, value } => {
            state.set_reg(reg, get(vals, value) as u64);
            return Step::Next;
        }
        Inst::GetFlags => state.flags() as u128,
        Inst::SetFlags { flags } => {
            state.set_flags(get(vals, flags) as u8);
            return Step::Next;
        }
        Inst::GetVregHalf { reg, hi } => state.vregs[reg as usize][hi as usize] as u128,
        Inst::SetVregHalf { reg, hi, value } => {
            state.vregs[reg as usize][hi as usize] = get(vals, value) as u64;
            return Step::Next;
        }
        // `state.pc` keeps the entry address until the region exits.
        Inst::GetPcPage => (state.pc & !0xFFF) as u128,
        Inst::GetFpcr => state.fpcr as u128,
        Inst::SetFpcr { value } => {
            state.fpcr = get(vals, value) as u32;
            return Step::Next;
        }
        Inst::GetFpsr => state.fpsr as u128,
        Inst::SetFpsr { value } => {
            state.fpsr = get(vals, value) as u32;
            return Step::Next;
        }
        Inst::GetCasOld { hi } => (if hi { state.cas_old_hi } else { state.cas_old_lo }) as u128,
        Inst::CallHelper { id, imm, arg0, arg1 } => {
            let mut flags = state.flags();
            let mut fp = luigi_helpers::FpState {
                vregs: &mut state.vregs,
                flags: &mut flags,
                fpcr: &mut state.fpcr,
                fpsr: &mut state.fpsr,
            };
            let ret = luigi_helpers::exec_helper_raw(&mut fp, id, imm, get(vals, arg0) as u64, get(vals, arg1) as u64);
            state.set_flags(flags);
            ret as u128
        }
        Inst::SetExcl {
            addr,
            val_lo,
            val_hi,
            size,
        } => {
            state.excl_addr = get(vals, addr) as u64;
            state.excl_val_lo = get(vals, val_lo) as u64;
            state.excl_val_hi = get(vals, val_hi) as u64;
            state.excl_size = size;
            return Step::Next;
        }
        // Only `WFE` reads the event register, and it leaves the interpreter; losing an event is not observable here.
        Inst::Sev => return Step::Next,
        Inst::Clrex => {
            state.excl_addr = u64::MAX;
            return Step::Next;
        }
        Inst::StoreExcl {
            addr,
            val_lo,
            val_hi,
            size,
            ..
        } => {
            let a = get(vals, addr) as u64;
            if size > 1 && (a & (size as u64 - 1)) != 0 {
                return Step::Exit(Exit::Fault(Fault {
                    addr: a,
                    size: size as u32,
                    write: true,
                }));
            }
            let matches_mon = state.excl_addr == a && state.excl_size == size;
            let exp_lo = state.excl_val_lo;
            let exp_hi = state.excl_val_hi;
            state.excl_addr = u64::MAX;
            if !matches_mon {
                1u128
            } else {
                let mut cur = [0u8; 16];
                if let Err(fault) = mem.read(a, &mut cur[..size as usize]) {
                    return Step::Exit(Exit::Fault(fault));
                }
                let cur_lo = u64::from_le_bytes(cur[..8].try_into().unwrap());
                let cur_hi = u64::from_le_bytes(cur[8..].try_into().unwrap());
                let ok = if size == 16 {
                    cur_lo == exp_lo && cur_hi == exp_hi
                } else {
                    let m = mask(size as u32 * 8) as u64;
                    (cur_lo & m) == (exp_lo & m)
                };
                if ok {
                    let mut out = [0u8; 16];
                    out[..8].copy_from_slice(&(get(vals, val_lo) as u64).to_le_bytes());
                    out[8..].copy_from_slice(&(get(vals, val_hi) as u64).to_le_bytes());
                    if let Err(fault) = mem.write(a, &out[..size as usize]) {
                        return Step::Exit(Exit::Fault(fault));
                    }
                    0u128
                } else {
                    1u128
                }
            }
        }
        Inst::AtomicRmw { op, addr, value, .. } => {
            let t = result_ty.expect("atomic_rmw has a result");
            let size = (t.bits() / 8) as usize;
            let a = get(vals, addr) as u64;
            let mut buf = [0u8; 16];
            if let Err(fault) = mem.read(a, &mut buf[..size]) {
                return Step::Exit(Exit::Fault(fault));
            }
            let old = u128::from_le_bytes(buf) & t.mask();
            let v = get(vals, value) & t.mask();
            let new_val = match op {
                AtomicOp::Add => old.wrapping_add(v),
                AtomicOp::Clr => old & !v,
                AtomicOp::Eor => old ^ v,
                AtomicOp::Set => old | v,
                AtomicOp::Smax => sign_extend(old, t.bits()).max(sign_extend(v, t.bits())) as u128,
                AtomicOp::Smin => sign_extend(old, t.bits()).min(sign_extend(v, t.bits())) as u128,
                AtomicOp::Umax => old.max(v),
                AtomicOp::Umin => old.min(v),
                AtomicOp::Swp => v,
            } & t.mask();
            let bytes = new_val.to_le_bytes();
            if let Err(fault) = mem.write(a, &bytes[..size]) {
                return Step::Exit(Exit::Fault(fault));
            }
            old
        }
        Inst::CmpXchg {
            addr,
            expected,
            desired,
            ..
        } => {
            let t = result_ty.expect("cmpxchg has a result");
            let size = (t.bits() / 8) as usize;
            let a = get(vals, addr) as u64;
            let mut buf = [0u8; 16];
            if let Err(fault) = mem.read(a, &mut buf[..size]) {
                return Step::Exit(Exit::Fault(fault));
            }
            let old = u128::from_le_bytes(buf) & t.mask();
            if old == (get(vals, expected) & t.mask()) {
                let bytes = (get(vals, desired) & t.mask()).to_le_bytes();
                if let Err(fault) = mem.write(a, &bytes[..size]) {
                    return Step::Exit(Exit::Fault(fault));
                }
            }
            old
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
            let a = get(vals, addr) as u64;
            if (a & (size as u64 - 1)) != 0 {
                return Step::Exit(Exit::Fault(Fault {
                    addr: a,
                    size: size as u32,
                    write: true,
                }));
            }
            let mut buf = [0u8; 16];
            if let Err(fault) = mem.read(a, &mut buf[..size as usize]) {
                return Step::Exit(Exit::Fault(fault));
            }
            let (old_lo, old_hi, eq) = if size == 8 {
                let olo = u32::from_le_bytes(buf[..4].try_into().unwrap()) as u64;
                let ohi = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as u64;
                let eq = olo == (get(vals, exp_lo) as u32 as u64) && ohi == (get(vals, exp_hi) as u32 as u64);
                (olo, ohi, eq)
            } else {
                let olo = u64::from_le_bytes(buf[..8].try_into().unwrap());
                let ohi = u64::from_le_bytes(buf[8..16].try_into().unwrap());
                let eq = olo == get(vals, exp_lo) as u64 && ohi == get(vals, exp_hi) as u64;
                (olo, ohi, eq)
            };
            state.cas_old_lo = old_lo;
            state.cas_old_hi = old_hi;
            if eq {
                if size == 8 {
                    buf[..4].copy_from_slice(&(get(vals, des_lo) as u32).to_le_bytes());
                    buf[4..8].copy_from_slice(&(get(vals, des_hi) as u32).to_le_bytes());
                } else {
                    buf[..8].copy_from_slice(&(get(vals, des_lo) as u64).to_le_bytes());
                    buf[8..16].copy_from_slice(&(get(vals, des_hi) as u64).to_le_bytes());
                }
                if let Err(fault) = mem.write(a, &buf[..size as usize]) {
                    return Step::Exit(Exit::Fault(fault));
                }
                1u128
            } else {
                0u128
            }
        }
        Inst::Load { addr, .. } => {
            let ty = result_ty.expect("load has a result");
            let size = (ty.bits() / 8) as usize;
            let mut buf = [0u8; 16];
            if let Err(fault) = mem.read(get(vals, addr) as u64, &mut buf[..size]) {
                return Step::Exit(Exit::Fault(fault));
            }
            u128::from_le_bytes(buf)
        }
        Inst::Store { addr, value, .. } => {
            let size = (bits(value) / 8) as usize;
            let bytes = get(vals, value).to_le_bytes();
            if let Err(fault) = mem.write(get(vals, addr) as u64, &bytes[..size]) {
                return Step::Exit(Exit::Fault(fault));
            }
            return Step::Next;
        }
        Inst::Fence { .. } => return Step::Next,
        // The interpreter has no system registers and no way to raise the exception.
        Inst::CheckAlign { .. } => return Step::Next,
        Inst::Br { target } => return Step::Goto(target),
        Inst::CondBr { cond, then, els } => return Step::Goto(if get(vals, cond) != 0 { then } else { els }),
        Inst::ExitDirect { pc } => {
            state.pc = region.resolve_pc(state.pc, pc);
            return Step::Exit(Exit::Jump { indirect: false });
        }
        Inst::ExitIndirect { target } => {
            state.pc = get(vals, target) as u64;
            return Step::Exit(Exit::Jump { indirect: true });
        }
        Inst::ExitException { kind, pc, imm } => {
            state.pc = region.resolve_pc(state.pc, pc);
            return Step::Exit(Exit::Exception { kind, imm });
        }
        _ => unreachable!("pure instructions are handled by eval_pure"),
    };
    debug_assert!(
        result_ty.is_some_and(|t: Type| r & !t.mask() == 0),
        "{v:?} produced out-of-range value"
    );
    vals[v.index()] = r;
    Step::Next
}
