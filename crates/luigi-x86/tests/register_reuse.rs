//! A result takes over the register of an operand that is not used again, so two-operand x86 instructions need no
//! move first.

use iced_x86::{Decoder, DecoderOptions, Formatter, IntelFormatter, Mnemonic, OpKind};

/// Register-to-register moves in the code of `body`, and the whole listing for messages.
fn register_moves(body: &str) -> (usize, String) {
    let region = luigi_ir::text::parse(&format!("region 0x0\nb0:\n{body}  exit_direct 0x4\n")).unwrap();
    let code = luigi_x86::compile(&region, &luigi_x86::Config::default()).unwrap().code;
    let mut decoder = Decoder::with_ip(64, &code, 0, DecoderOptions::NONE);
    let mut formatter = IntelFormatter::new();
    let (mut moves, mut listing) = (0, String::new());
    while decoder.can_decode() {
        let i = decoder.decode();
        if i.mnemonic() == Mnemonic::Mov && i.op0_kind() == OpKind::Register && i.op1_kind() == OpKind::Register {
            moves += 1;
        }
        formatter.format(&i, &mut listing);
        listing.push('\n');
    }
    (moves, listing)
}

#[test]
fn last_use_of_an_operand_needs_no_move() {
    for op in ["add", "sub", "and", "or", "xor", "mul"] {
        let (moves, listing) = register_moves(&format!(
            "  v0:i64 = get_reg x1\n  v1:i64 = get_reg x2\n  v2:i64 = {op} v0, v1\n  set_reg x0, v2\n"
        ));
        assert_eq!(moves, 0, "{op}:\n{listing}");
    }
}

#[test]
fn commutative_operations_reuse_the_right_operand() {
    // v0 is needed afterwards, v1 is not.
    let body = |op: &str| {
        format!(
            "  v0:i64 = get_reg x1\n  v1:i64 = get_reg x2\n  v2:i64 = {op} v0, v1\n  set_reg x0, v2\n  set_reg x3, v0\n"
        )
    };
    let (moves, listing) = register_moves(&body("xor"));
    assert_eq!(moves, 0, "{listing}");
    let (moves, listing) = register_moves(&body("sub"));
    assert_eq!(moves, 1, "a subtraction must keep v0:\n{listing}");
}

#[test]
fn truncation_is_one_move() {
    let (moves, listing) = register_moves(
        "  v0:i64 = get_reg x1\n  v1:i32 = trunc v0\n  v2:i64 = zext v1\n  set_reg x0, v2\n  set_reg x3, v0\n",
    );
    assert_eq!(moves, 1, "{listing}");
}
