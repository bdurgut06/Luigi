//! Guest registers and flags that are overwritten later on the straight path are not stored there: side exits store
//! them, and accesses that may fault have recovery records.

use iced_x86::{Decoder, DecoderOptions, Formatter, Instruction, IntelFormatter, Mnemonic};
use luigi_helpers::recovery::{self, FlagsOp, Item, Source};
use luigi_ir::{Builder, Cond, GuestReg, Ordering, Region, Type};
use luigi_x86::{Compiled, Config, MemMode};

fn compile(region: &Region, max_regs: usize) -> Compiled {
    luigi_ir::verify(region).unwrap();
    let config = Config {
        mem_mode: MemMode::KernelView,
        max_regs,
        ..Default::default()
    };
    luigi_x86::compile(region, &config).unwrap()
}

/// The instructions up to the first jump that is always taken, and all others.
fn listing(c: &Compiled) -> (Vec<String>, Vec<String>) {
    let code: Vec<Instruction> = Decoder::with_ip(64, &c.code[..c.text_size], 0, DecoderOptions::NONE)
        .into_iter()
        .collect();
    let mut formatter = IntelFormatter::new();
    let mut text = |i: &Instruction| {
        let mut out = String::new();
        formatter.format(i, &mut out);
        out
    };
    let straight = code.iter().position(|i| i.mnemonic() == Mnemonic::Jmp).unwrap() + 1;
    let (hot, cold) = code.split_at(straight);
    (
        hot.iter().map(&mut text).collect(),
        cold.iter().map(&mut text).collect(),
    )
}

fn record(c: &Compiled, site: usize) -> Vec<Item> {
    let at = c.fault_sites[site].recovery as usize;
    if at == 0 {
        return Vec::new();
    }
    assert!(at >= c.text_size);
    let mut bytes = c.code[at..].iter().copied();
    let mut items = Vec::new();
    recovery::decode(|| bytes.next().unwrap(), |item| items.push(item));
    items
}

fn stores(lines: &[String], slot: &str) -> usize {
    lines
        .iter()
        .filter(|l| l.starts_with("mov") && l.contains(&format!("{slot},")))
        .count()
}

const X1: &str = "[r15+8]";
const FLAGS: &str = "[r15+108h]";

/// `subs x1, x2, x3; b.eq exit; ldr x4, [x5]; subs x1, x4, #1; b.eq exit`, in the EL1 half of the address space.
fn two_compares(exit: u64) -> Region {
    let pc = 0xFFFF_8000_0000_1000;
    let mut b = Builder::new(pc);
    let (x2, x3) = (b.get_reg(GuestReg::X(2)), b.get_reg(GuestReg::X(3)));
    let compare = |b: &mut Builder, at: u64, lhs, rhs| {
        b.set_current_pc(at);
        let difference = b.sub(lhs, rhs);
        let flags = b.sub_flags(lhs, rhs);
        b.set_reg(GuestReg::X(1), difference);
        b.set_flags(flags);
        b.set_current_pc(at + 4);
        let equal = b.cond(flags, Cond::Eq);
        let (side, next) = (b.create_block(), b.create_block());
        b.cond_br(equal, side, next);
        b.switch_to(side);
        b.exit_direct(exit);
        b.switch_to(next);
    };
    compare(&mut b, pc, x2, x3);
    b.set_current_pc(pc + 8);
    let x5 = b.get_reg(GuestReg::X(5));
    let x4 = b.load(Type::I64, x5, Ordering::Plain);
    b.set_reg(GuestReg::X(4), x4);
    let one = b.i64(1);
    compare(&mut b, pc + 12, x4, one);
    b.exit_direct(pc + 20);
    b.finish()
}

#[test]
fn overwritten_state_moves_to_side_exits_and_records() {
    let c = compile(&two_compares(0xFFFF_8000_0000_1800), 9);
    let (hot, cold) = listing(&c);
    assert_eq!((stores(&hot, X1), stores(&hot, FLAGS)), (1, 1), "{hot:#?}");
    // The first side exit stores the first difference and its flags, straight from EFLAGS.
    assert_eq!((stores(&cold, X1), stores(&cold, FLAGS)), (1, 1), "{cold:#?}");
    assert!(!cold.iter().any(|l| l.starts_with("cmp")), "{cold:#?}");

    let items = record(&c, 0);
    let [
        Item::Flags {
            op: FlagsOp::SubResult,
            wide: true,
            a: Source::Reg(a),
            b: Source::Reg(b),
        },
        Item::Reg {
            reg: 1,
            value: Source::Reg(difference),
        },
    ] = items[..]
    else {
        panic!("{items:?}");
    };
    assert_eq!(a, difference);
    assert_ne!(a, b);
}

#[test]
fn state_that_a_loop_needs_every_time_is_stored_once_on_the_straight_path() {
    let c = compile(&two_compares(0xFFFF_8000_0000_1000), 9);
    let (hot, cold) = listing(&c);
    assert_eq!((stores(&hot, X1), stores(&hot, FLAGS)), (2, 2), "{hot:#?}");
    assert_eq!((stores(&cold, X1), stores(&cold, FLAGS)), (0, 0), "{cold:#?}");
    assert_eq!(record(&c, 0), []);
}

#[test]
fn deferring_gives_way_when_registers_run_out() {
    let c = compile(&two_compares(0xFFFF_8000_0000_1800), 2);
    let (hot, _) = listing(&c);
    assert_eq!(stores(&hot, FLAGS), 2, "{hot:#?}");
    assert!(!hot.iter().any(|l| l.contains("[rsp")), "deferring spilled: {hot:#?}");
}
