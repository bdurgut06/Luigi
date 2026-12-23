use crate::interp::{self, Exit, Fault, Memory};
use crate::*;

/// Byte-addressed memory over a small window at `base`.
struct Ram {
    base: u64,
    bytes: Vec<u8>,
}

impl Memory for Ram {
    fn read(&mut self, addr: u64, buf: &mut [u8]) -> Result<(), Fault> {
        let off = addr.wrapping_sub(self.base) as usize;
        let src = self.bytes.get(off..off + buf.len()).ok_or(Fault {
            addr,
            size: buf.len() as u32,
            write: false,
        })?;
        buf.copy_from_slice(src);
        Ok(())
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), Fault> {
        let off = addr.wrapping_sub(self.base) as usize;
        let dst = self.bytes.get_mut(off..off + data.len()).ok_or(Fault {
            addr,
            size: data.len() as u32,
            write: true,
        })?;
        dst.copy_from_slice(data);
        Ok(())
    }
}

const SAMPLE: &str = "\
region 0x40000000
b0:
  v0:i64 = get_reg x1
  v1:i64 = const 0x10
  v2:i64 = add v0, v1
  set_reg x0, v2
  v3:flags = sub_flags v0, v1
  v4:i1 = cond v3, eq
  cond_br v4, b1, b2
b1:
  v5:i32 = load.acquire v0
  v6:i32 = sextract v5, 4, 8
  v7:i64 = zext v6
  store.release v2, v7
  exit_direct 0x40000010
b2:
  exit_exception svc, 0x40000004, 0x0
";

#[test]
fn text_round_trip() {
    let region = text::parse(SAMPLE).unwrap();
    verify(&region).unwrap();
    assert_eq!(text::print(&region), SAMPLE);
}

#[test]
fn parse_errors_carry_line_numbers() {
    let err = text::parse("region 0x0\nb0:\n  v0:i64 = bogus v1\n").unwrap_err();
    assert_eq!(err.line, 3);
    let err = text::parse("region 0x0\nb0:\n  v0:i64 = add v0, v9\n").unwrap_err();
    assert!(err.message.contains("v9"), "{err}");
}

#[test]
fn interpreter_runs_sample() {
    let region = text::parse(SAMPLE).unwrap();
    let mut mem = Ram {
        base: 0x1000,
        bytes: vec![0; 64],
    };
    mem.bytes[..4].copy_from_slice(&0x0000_0A50u32.to_le_bytes());

    // x1 != 0x10: takes b2.
    let mut state = GuestState::default();
    state.regs[1] = 0x1000;
    assert_eq!(
        interp::run(&region, &mut state, &mut mem),
        Exit::Exception {
            kind: ExceptionKind::Svc,
            imm: 0
        }
    );
    assert_eq!(state.regs[0], 0x1010);
    assert_eq!(state.pc, 0x40000004);

    // x1 == 0x10: takes b1 and loads from address 0x10, which faults.
    state.regs[1] = 0x10;
    assert_eq!(
        interp::run(&region, &mut state, &mut mem),
        Exit::Fault(Fault {
            addr: 0x10,
            size: 4,
            write: false
        })
    );
}

#[test]
fn verifier_rejects_bad_regions() {
    let cases = [
        ("region 0x0\nb0:\n  v0:i64 = const 0x1\n", "terminator"),
        (
            "region 0x0\nb0:\n  v0:i32 = const 0x1\n  set_reg x0, v0\n  exit_direct 0x0\n",
            "expected i64",
        ),
        ("region 0x0\nb0:\n  br b1\nb1:\n  br b0\n", "cycle"),
        (
            "region 0x0\nb0:\n  v0:i1 = const 0x1\n  cond_br v0, b1, b2\nb1:\n  v1:i64 = const 0x2\n  exit_direct 0x0\n\
             b2:\n  exit_indirect v1\n",
            "dominated",
        ),
        (
            "region 0x0\nb0:\n  v0:i64 = const 0x1\n  v1:i32 = const 0x1\n  v2:i64 = add v0, v1\n  exit_direct 0x0\n",
            "differ",
        ),
        (
            "region 0x0\nb0:\n  v0:i8 = const 0x100\n  exit_direct 0x0\n",
            "out of range",
        ),
    ];
    for (text, want) in cases {
        let region = text::parse(text).unwrap();
        let err = verify(&region).expect_err(text);
        assert!(err.to_string().contains(want), "{text}: {err}");
    }
}

#[test]
fn add_with_carry_matches_the_architecture() {
    use interp::add_with_carry;
    // 0x7fffffff + 1: signed overflow, negative.
    assert_eq!(add_with_carry(0x7fff_ffff, 1, false, 32), (0x8000_0000, 0b1001));
    // 1 - 1 = 0 with no borrow: Z and C.
    assert_eq!(add_with_carry(1, !1u128, true, 32), (0, 0b0110));
    // 0 - 1: borrow (C clear), negative.
    assert_eq!(add_with_carry(0, !1u128, true, 64), (u64::MAX as u128, 0b1000));
    // u64::MAX + 1: carry, zero.
    assert_eq!(add_with_carry(u64::MAX as u128, 1, false, 64), (0, 0b0110));
}

#[test]
fn binary_and_unary_edge_cases() {
    use interp::{eval_binary as b, eval_unary as u};
    assert_eq!(b(BinaryOp::Sdiv, 0x8000_0000, 0xffff_ffff, 32), 0x8000_0000);
    assert_eq!(b(BinaryOp::Udiv, 5, 0, 64), 0);
    assert_eq!(b(BinaryOp::Sdiv, 5, 0, 64), 0);
    assert_eq!(b(BinaryOp::Shl, 1, 65, 64), 2);
    assert_eq!(b(BinaryOp::Ashr, 0x8000_0000, 31, 32), 0xffff_ffff);
    assert_eq!(b(BinaryOp::Ror, 1, 1, 32), 0x8000_0000);
    assert_eq!(b(BinaryOp::Smulh, u64::MAX as u128, 2, 64), u64::MAX as u128);
    assert_eq!(b(BinaryOp::Umulh, u64::MAX as u128, 2, 64), 1);
    assert_eq!(u(UnaryOp::Clz, 0, 32), 32);
    assert_eq!(u(UnaryOp::Clz, 1, 64), 63);
    assert_eq!(u(UnaryOp::Rbit, 1, 32), 0x8000_0000);
    assert_eq!(u(UnaryOp::Bswap, 0x1122, 16), 0x2211);
    assert_eq!(u(UnaryOp::Neg, 1, 8), 0xff);
}

#[test]
fn conditions() {
    // N=1, V=0: LT holds, GE does not.
    assert!(Cond::Lt.holds(0b1000) && !Cond::Ge.holds(0b1000));
    // C=1, Z=0: HI.
    assert!(Cond::Hi.holds(0b0010) && !Cond::Ls.holds(0b0010));
    for c in Cond::ALL.iter().copied().filter(|c| !matches!(c, Cond::Al | Cond::Nv)) {
        for f in 0..16 {
            assert_ne!(c.holds(f), c.invert().holds(f), "{c} with {f:04b}");
        }
    }
}

#[test]
fn builder_builds_verifiable_ir() {
    let mut b = Builder::new(0x1000);
    let x = b.get_reg(GuestReg::X(2));
    let w = b.trunc(x, Type::I32);
    let one = b.i32(1);
    let sum = b.add(w, one);
    let f = b.add_flags(w, one);
    let wide = b.zext(sum, Type::I64);
    b.set_reg(GuestReg::X(0), wide);
    b.set_flags(f);
    b.exit_direct(0x1004);
    let region = b.finish();
    verify(&region).unwrap();

    let mut state = GuestState::default();
    state.regs[2] = 0xffff_ffff_7fff_ffff;
    let mut mem = Ram {
        base: 0,
        bytes: Vec::new(),
    };
    assert_eq!(
        interp::run(&region, &mut state, &mut mem),
        Exit::Jump { indirect: false }
    );
    assert_eq!(state.regs[0], 0x8000_0000);
    assert_eq!(state.flags(), 0b1001);
    assert_eq!(state.pc, 0x1004);
}

struct NoMemory;

impl Memory for NoMemory {
    fn read(&mut self, _: u64, _: &mut [u8]) -> Result<(), Fault> {
        unreachable!()
    }
    fn write(&mut self, _: u64, _: &[u8]) -> Result<(), Fault> {
        unreachable!()
    }
}

#[test]
fn relocatable_region() {
    let mut b = Builder::new_relocatable(0x10);
    let v = b.pc_value(0x1ff8);
    b.set_reg(GuestReg::X(0), v);
    b.exit_direct(0u64.wrapping_sub(4));
    let r = b.finish();
    verify(&r).unwrap();
    let text = text::print(&r);
    assert!(text.starts_with("region 0x10 relocatable\n"), "{text}");
    assert_eq!(text::print(&text::parse(&text).unwrap()), text);

    for page in [0x5000u64, 0xAAAA_0000_1000] {
        let mut state = GuestState {
            pc: page + 0x10,
            ..GuestState::default()
        };
        interp::run(&r, &mut state, &mut NoMemory);
        assert_eq!(state.regs[0], page + 0x1ff8);
        assert_eq!(state.pc, page - 4);
    }

    let mut absolute = r.clone();
    absolute.relocatable = false;
    assert!(verify(&absolute).is_err());
}
