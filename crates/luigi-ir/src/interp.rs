//! Reference interpreter: executes a region directly on a [`GuestState`] and a [`Memory`].
//!
//! It is the oracle for the lifter (vectors run through it) and for the backend (JIT results must match it).
//! Clarity beats speed here.

use crate::inst::{Block, Inst, Value};
use crate::region::Region;
use crate::state::GuestState;
use crate::types::{BinaryOp, ExceptionKind, ExtOp, Type, UnaryOp, mask, sign_extend};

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
        Inst::Const { value } => value,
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
        Inst::GetReg { reg } => state.regs[reg.index()] as u128,
        Inst::SetReg { reg, value } => {
            state.regs[reg.index()] = get(vals, value) as u64;
            return Step::Next;
        }
        Inst::GetFlags => state.flags() as u128,
        Inst::SetFlags { flags } => {
            state.set_flags(get(vals, flags) as u8);
            return Step::Next;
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
        Inst::Br { target } => return Step::Goto(target),
        Inst::CondBr { cond, then, els } => return Step::Goto(if get(vals, cond) != 0 { then } else { els }),
        Inst::ExitDirect { pc } => {
            state.pc = pc;
            return Step::Exit(Exit::Jump { indirect: false });
        }
        Inst::ExitIndirect { target } => {
            state.pc = get(vals, target) as u64;
            return Step::Exit(Exit::Jump { indirect: true });
        }
        Inst::ExitException { kind, pc, imm } => {
            state.pc = pc;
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
