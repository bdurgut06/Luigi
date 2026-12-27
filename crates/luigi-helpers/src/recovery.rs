//! Recovery records: how to complete the guest state when an access in the middle of a translated block faults.
//!
//! Translated code does not store a guest register or the flags if it overwrites them later on its straight path. The
//! values are still in host registers, and each access that may fault in between has a record that says where. The
//! stub applies it before anything looks at the guest state. Side exits store the values themselves.
//!
//! A record is a count and that many items, in the bytes behind the code of the block.

use crate::flags::pack_nzcv;

/// Where a value is at the faulting instruction.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Source {
    /// x86 register index `0..=15`.
    Reg(u8),
    /// Spill slot index (`[rsp + 8 * n]`).
    Slot(u8),
    /// Guest register `0..=31` in the context block. The same record does not write it.
    Guest(u8),
    Imm(u64),
}

/// How the flags follow from two values.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FlagsOp {
    /// `a + b`.
    Add,
    /// `a - b`.
    Sub,
    /// `(a - b) + b`: the sum `a` is still there, its first operand is not.
    AddResult,
    /// `(a + b) - b`: the difference `a` is still there, its first operand is not.
    SubResult,
    /// N and Z of `a`; C and V are clear.
    Logic,
}

const FLAGS_OPS: [FlagsOp; 5] = [
    FlagsOp::Add,
    FlagsOp::Sub,
    FlagsOp::AddResult,
    FlagsOp::SubResult,
    FlagsOp::Logic,
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Item {
    /// `X0`–`X30`, or `SP` as 31.
    Reg { reg: u8, value: Source },
    /// The flags are this NZCV nibble.
    ConstFlags(u8),
    /// The flags of an operation on 64 (`wide`) or 32 bits.
    Flags {
        op: FlagsOp,
        wide: bool,
        a: Source,
        b: Source,
    },
}

const TAG_FLAGS: u8 = 0x40;
const TAG_WIDE: u8 = 0x08;
const TAG_CONST_FLAGS: u8 = 0x80;
const SRC_IMM32: u8 = 0x10;
const SRC_IMM64: u8 = 0x11;
const SRC_SLOT: u8 = 0x12;
const SRC_GUEST: u8 = 0x13;

fn encode_source(source: Source, out: &mut impl Extend<u8>) {
    match source {
        Source::Reg(reg) => out.extend([reg]),
        Source::Slot(slot) => out.extend([SRC_SLOT, slot]),
        Source::Guest(reg) => out.extend([SRC_GUEST, reg]),
        Source::Imm(value) => match i32::try_from(value as i64) {
            Ok(small) => {
                out.extend([SRC_IMM32]);
                out.extend(small.to_le_bytes());
            }
            Err(_) => {
                out.extend([SRC_IMM64]);
                out.extend(value.to_le_bytes());
            }
        },
    }
}

/// Appends the record of `items` (at most 32, one for each register and the flags) to `out`.
pub fn encode(items: &[Item], out: &mut impl Extend<u8>) {
    debug_assert!(items.len() <= 33);
    out.extend([items.len() as u8]);
    for item in items {
        match *item {
            Item::Reg { reg, value } => {
                out.extend([reg]);
                encode_source(value, out);
            }
            Item::ConstFlags(nzcv) => out.extend([TAG_CONST_FLAGS | nzcv]),
            Item::Flags { op, wide, a, b } => {
                let op = FLAGS_OPS.iter().position(|&o| o == op).unwrap_or(0) as u8;
                out.extend([TAG_FLAGS | op | if wide { TAG_WIDE } else { 0 }]);
                encode_source(a, out);
                encode_source(b, out);
            }
        }
    }
}

fn bytes<const N: usize>(next: &mut impl FnMut() -> u8) -> [u8; N] {
    let mut out = [0; N];
    for byte in &mut out {
        *byte = next();
    }
    out
}

fn decode_source(next: &mut impl FnMut() -> u8) -> Source {
    match next() {
        SRC_IMM32 => Source::Imm(i32::from_le_bytes(bytes(next)) as i64 as u64),
        SRC_IMM64 => Source::Imm(u64::from_le_bytes(bytes(next))),
        SRC_SLOT => Source::Slot(next()),
        SRC_GUEST => Source::Guest(next()),
        reg => Source::Reg(reg),
    }
}

/// Reads a record from the bytes that `next` returns and calls `f` on each item.
pub fn decode(mut next: impl FnMut() -> u8, mut f: impl FnMut(Item)) {
    for _ in 0..next() {
        let tag = next();
        f(if tag & TAG_CONST_FLAGS != 0 {
            Item::ConstFlags(tag & 0xF)
        } else if tag & TAG_FLAGS != 0 {
            Item::Flags {
                op: FLAGS_OPS[usize::from(tag & 7).min(FLAGS_OPS.len() - 1)],
                wide: tag & TAG_WIDE != 0,
                a: decode_source(&mut next),
                b: decode_source(&mut next),
            }
        } else {
            Item::Reg {
                reg: tag & 31,
                value: decode_source(&mut next),
            }
        });
    }
}

/// The NZCV nibble of `op`.
pub fn nzcv(op: FlagsOp, wide: bool, a: u64, b: u64) -> u8 {
    // 32-bit operands move to the upper half, where the carry and the sign are those of 64-bit operations.
    let shift = if wide { 0 } else { 32 };
    let (a, b) = (a << shift, b << shift);
    let (result, carry, overflow) = match op {
        FlagsOp::Add | FlagsOp::AddResult => {
            let a = if op == FlagsOp::Add { a } else { a.wrapping_sub(b) };
            (
                a.wrapping_add(b),
                a.checked_add(b).is_none(),
                (a as i64).checked_add(b as i64).is_none(),
            )
        }
        FlagsOp::Sub | FlagsOp::SubResult => {
            let a = if op == FlagsOp::Sub { a } else { a.wrapping_add(b) };
            (a.wrapping_sub(b), a >= b, (a as i64).checked_sub(b as i64).is_none())
        }
        FlagsOp::Logic => (a, false, false),
    };
    let (n, z) = ((result as i64) < 0, result == 0);
    ((n as u8) << 3) | ((z as u8) << 2) | ((carry as u8) << 1) | overflow as u8
}

/// Applies a record: `next` returns its bytes, `read` the value of a source other than an immediate, and `set_reg` and `set_flags`
/// (in the packed format of `Context::flags`) write the guest state.
pub fn apply(
    next: impl FnMut() -> u8,
    read: impl Fn(Source) -> u64,
    mut set_reg: impl FnMut(u8, u64),
    mut set_flags: impl FnMut(u16),
) {
    let value = |source| match source {
        Source::Imm(value) => value,
        other => read(other),
    };
    decode(next, |item| match item {
        Item::Reg { reg, value: source } => set_reg(reg, value(source)),
        Item::ConstFlags(nzcv) => set_flags(pack_nzcv(nzcv)),
        Item::Flags { op, wide, a, b } => set_flags(pack_nzcv(nzcv(op, wide, value(a), value(b)))),
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_survive_encoding() {
        let items = [
            Item::Reg {
                reg: 31,
                value: Source::Reg(15),
            },
            Item::Reg {
                reg: 0,
                value: Source::Imm(-5i64 as u64),
            },
            Item::Reg {
                reg: 7,
                value: Source::Imm(0xFFFF_FFFF),
            },
            Item::Reg {
                reg: 30,
                value: Source::Slot(251),
            },
            Item::Reg {
                reg: 29,
                value: Source::Guest(31),
            },
            Item::ConstFlags(0b1010),
            Item::Flags {
                op: FlagsOp::Logic,
                wide: true,
                a: Source::Slot(3),
                b: Source::Imm(0),
            },
            Item::Flags {
                op: FlagsOp::Add,
                wide: false,
                a: Source::Reg(0),
                b: Source::Imm(u64::MAX / 3),
            },
        ];
        let mut record = Vec::new();
        encode(&items, &mut record);
        let mut decoded = Vec::new();
        let mut at = record.iter().copied();
        decode(|| at.next().expect("inside the record"), |item| decoded.push(item));
        assert_eq!(decoded, items);
        assert_eq!(at.next(), None);
    }

    #[test]
    fn flags_follow_the_architecture() {
        let edge = [
            0u64,
            1,
            2,
            0x7FFF_FFFF,
            0x8000_0000,
            0xFFFF_FFFF,
            0x1_0000_0000,
            0x7FFF_FFFF_FFFF_FFFF,
            0x8000_0000_0000_0000,
            u64::MAX,
        ];
        for a in edge {
            for b in edge {
                for wide in [false, true] {
                    // `AddWithCarry` of the Arm ARM, in wider integers.
                    let add_with_carry = |x: u64, y: u64, carry: u64| {
                        let (bits, x, y) = if wide {
                            (64, x, y)
                        } else {
                            (32, x & 0xFFFF_FFFF, y & 0xFFFF_FFFF)
                        };
                        let signed = |v: u64| i128::from(v) - (i128::from(v >> (bits - 1) & 1) << bits);
                        let unsigned_sum = u128::from(x) + u128::from(y) + u128::from(carry);
                        let signed_sum = signed(x) + signed(y) + i128::from(carry);
                        let result = unsigned_sum & ((1 << bits) - 1);
                        let n = (result >> (bits - 1) & 1) as u8;
                        let z = (result == 0) as u8;
                        let c = (unsigned_sum != result) as u8;
                        let v = (signed(result as u64) != signed_sum) as u8;
                        (result as u64, n << 3 | z << 2 | c << 1 | v)
                    };
                    let (sum, add) = add_with_carry(a, b, 0);
                    let (difference, sub) = add_with_carry(a, !b, 1);
                    let what = format!("{a:#x} {b:#x} wide={wide}");
                    assert_eq!(nzcv(FlagsOp::Add, wide, a, b), add, "add {what}");
                    assert_eq!(nzcv(FlagsOp::AddResult, wide, sum, b), add, "add result {what}");
                    assert_eq!(nzcv(FlagsOp::Sub, wide, a, b), sub, "sub {what}");
                    assert_eq!(nzcv(FlagsOp::SubResult, wide, difference, b), sub, "sub result {what}");
                    let (_, logic) = add_with_carry(a, 0, 0);
                    assert_eq!(nzcv(FlagsOp::Logic, wide, a, b), logic & 0b1100, "logic {what}");
                }
            }
        }
    }

    #[test]
    fn applying_writes_registers_and_packed_flags() {
        let mut record = Vec::new();
        encode(
            &[
                Item::Reg {
                    reg: 3,
                    value: Source::Reg(9),
                },
                Item::Flags {
                    op: FlagsOp::Sub,
                    wide: false,
                    a: Source::Slot(2),
                    b: Source::Imm(5),
                },
            ],
            &mut record,
        );
        let mut at = record.iter().copied();
        let (mut regs, mut flags) = (Vec::new(), None);
        apply(
            || at.next().expect("inside the record"),
            |source| match source {
                Source::Reg(r) => 100 + u64::from(r),
                Source::Slot(s) => 3 + u64::from(s),
                Source::Guest(_) | Source::Imm(_) => unreachable!("not in this record"),
            },
            |reg, value| regs.push((reg, value)),
            |packed| flags = Some(packed),
        );
        assert_eq!(regs, [(3, 109)]);
        assert_eq!(flags, Some(pack_nzcv(0b0110)));
    }
}
