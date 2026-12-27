//! Fused flags and conditions: the generated code must not recompute flags or a boolean.

use iced_x86::{Decoder, DecoderOptions, Formatter, IntelFormatter};

fn disassemble(src: &str) -> Vec<String> {
    let region = luigi_ir::text::parse(src).unwrap();
    luigi_ir::verify(&region).unwrap();
    let c = luigi_x86::compile(&region, &luigi_x86::Config::default()).unwrap();
    let mut dec = Decoder::with_ip(64, &c.code, 0, DecoderOptions::NONE);
    let mut fmt = IntelFormatter::new();
    let mut out = Vec::new();
    while dec.can_decode() {
        let i = dec.decode();
        let mut s = String::new();
        fmt.format(&i, &mut s);
        out.push(s);
    }
    out
}

fn mnemonic(line: &str) -> &str {
    line.split_whitespace().next().unwrap_or("")
}

fn count(lines: &[String], m: &str) -> usize {
    lines.iter().filter(|l| mnemonic(l) == m).count()
}

fn count_prefix(lines: &[String], prefix: &str) -> usize {
    lines.iter().filter(|l| mnemonic(l).starts_with(prefix)).count()
}

#[test]
fn adds_and_subs_do_not_recompute_flags() {
    for (op, flags) in [("add", "add_flags"), ("sub", "sub_flags")] {
        let src = format!(
            "region 0x1000\nb0:\n  v0:i64 = get_reg x1\n  v1:i64 = get_reg x2\n  v2:i64 = {op} v0, v1\n\
             v3:flags = {flags} v0, v1\n  set_flags v3\n  set_reg x0, v2\n  v4:i1 = cond v3, eq\n\
             cond_br v4, b1, b2\nb1:\n  exit_direct 0x1008\nb2:\n  exit_direct 0x100c\n"
        );
        let lines = disassemble(&src);
        assert_eq!(count(&lines, op), 1, "{lines:#?}");
        // The only compare is the pending-work check.
        assert_eq!(count(&lines, "cmp"), 1, "{lines:#?}");
    }
}

#[test]
fn tst_does_not_emit_test() {
    let src = "region 0x1000\nb0:\n  v0:i64 = get_reg x1\n  v1:i64 = get_reg x2\n  v2:i64 = and v0, v1\n\
               v3:flags = logic_flags v2\n  set_flags v3\n  exit_direct 0x1004\n";
    let lines = disassemble(src);
    assert_eq!(count(&lines, "and"), 1, "{lines:#?}");
    assert_eq!(count(&lines, "test"), 0, "{lines:#?}");
}

#[test]
fn cbz_of_just_computed_value_uses_zf() {
    let src = "region 0x1000\nb0:\n  v0:i64 = get_reg x1\n  v1:i64 = get_reg x2\n  v2:i64 = sub v0, v1\n\
               v3:flags = sub_flags v0, v1\n  set_flags v3\n  set_reg x0, v2\n  v4:i64 = const 0x0\n\
               v5:i1 = icmp eq, v2, v4\n  cond_br v5, b1, b2\nb1:\n  exit_direct 0x1008\nb2:\n  exit_direct 0x100c\n";
    let lines = disassemble(src);
    assert_eq!(count(&lines, "sub"), 1, "{lines:#?}");
    assert_eq!(count(&lines, "cmp"), 1, "{lines:#?}");
    assert_eq!(count(&lines, "je"), 1, "{lines:#?}");
}

#[test]
fn cbz_does_not_reuse_flags_across_a_clobber() {
    let src = "region 0x1000\nb0:\n  v0:i64 = get_reg x1\n  v1:i64 = get_reg x2\n  v2:i64 = add v0, v1\n\
               v3:i64 = add v0, v1\n  v4:i64 = const 0x0\n  v5:i1 = icmp eq, v2, v4\n\
               cond_br v5, b1, b2\nb1:\n  exit_direct 0x1008\nb2:\n  exit_direct 0x100c\n";
    let lines = disassemble(src);
    // The second sum, whose flags nothing reads, is an `lea`.
    assert_eq!(count(&lines, "add"), 1, "{lines:#?}");
    assert!(lines.iter().any(|l| l == "lea rdi,[rbx+rsi]"), "{lines:#?}");
    assert_eq!(count(&lines, "test"), 1, "the needed zero compare: {lines:#?}");
}

#[test]
fn tbz_uses_bt_not_and_cmp() {
    let src = "region 0x1000\nb0:\n  v0:i64 = get_reg x0\n  v1:i64 = const 0x20\n  v2:i64 = and v0, v1\n\
               v3:i64 = const 0x0\n  v4:i1 = icmp eq, v2, v3\n  cond_br v4, b1, b2\nb1:\n  exit_direct 0x1008\n\
               b2:\n  exit_direct 0x100c\n";
    let lines = disassemble(src);
    assert_eq!(count(&lines, "bt"), 1, "{lines:#?}");
    assert_eq!(count(&lines, "and"), 0, "{lines:#?}");
    assert_eq!(count(&lines, "cmp"), 1, "{lines:#?}");
}

#[test]
fn cset_uses_setcc_not_cmov() {
    let src = "region 0x1000\nb0:\n  v0:i64 = get_reg x1\n  v1:i64 = get_reg x2\n\
               v2:flags = sub_flags v0, v1\n  set_flags v2\n  v3:i64 = const 0x0\n\
               v4:i64 = const 0x1\n  v5:i1 = cond v2, ne\n  v6:i64 = select v5, v3, v4\n\
               set_reg x0, v6\n  exit_direct 0x1004\n";
    let lines = disassemble(src);
    assert_eq!(count_prefix(&lines, "cmov"), 0, "{lines:#?}");
    assert!(count_prefix(&lines, "set") >= 2, "{lines:#?}");
    assert!(count(&lines, "movzx") >= 1, "{lines:#?}");
}

#[test]
fn adcs_and_sbcs_do_not_recompute_carry() {
    for (op, flags, x86) in [("adc", "adc_flags", "adc"), ("sbc", "sbc_flags", "sbb")] {
        let src = format!(
            "region 0x1000\nb0:\n  v0:i64 = get_reg x1\n  v1:i64 = get_reg x2\n\
             v2:flags = get_flags\n  v3:i1 = cond v2, cs\n  v4:i64 = {op} v0, v1, v3\n\
             v5:flags = {flags} v0, v1, v3\n  set_flags v5\n  set_reg x0, v4\n\
             v6:i1 = cond v5, cs\n  cond_br v6, b1, b2\nb1:\n  exit_direct 0x1008\n\
             b2:\n  exit_direct 0x100c\n"
        );
        let lines = disassemble(&src);
        assert_eq!(count(&lines, x86), 1, "{op}: {lines:#?}");
    }
}

#[test]
fn stored_flags_take_one_store_and_one_test() {
    for (producer, cmcs) in [("sub_flags v0, v1", 0), ("add_flags v0, v1", 2), ("logic_flags v0", 0)] {
        let src = format!(
            "region 0x1000\nb0:\n  v0:i64 = get_reg x1\n  v1:i64 = get_reg x2\n\
             v2:flags = {producer}\n  set_flags v2\n  exit_direct 0x1004\n"
        );
        let lines = disassemble(&src);
        assert_eq!(count(&lines, "lahf"), 1, "{lines:#?}");
        assert_eq!(count_prefix(&lines, "set"), 1, "{lines:#?}");
        assert_eq!(count(&lines, "cmc"), cmcs, "{lines:#?}");
    }
    for (cc, sahf) in [("ne", 0), ("cs", 0), ("hi", 0), ("mi", 0), ("lt", 1), ("gt", 1)] {
        let src = format!(
            "region 0x1000\nb0:\n  v0:flags = get_flags\n  v1:i1 = cond v0, {cc}\n  cond_br v1, b1, b2\n\
             b1:\n  exit_direct 0x1008\nb2:\n  exit_direct 0x100c\n"
        );
        let lines = disassemble(&src);
        assert_eq!(count(&lines, "sahf"), sahf, "{cc}: {lines:#?}");
        assert_eq!(count(&lines, "test"), 1 - sahf, "{cc}: {lines:#?}");
    }
}

#[test]
fn ccmp_chain_branches_on_booleans_and_stores_one_word() {
    let src = "region 0x1000\nb0:\n  v0:i64 = get_reg x1\n  v1:i64 = get_reg x2\n  v2:flags = sub_flags v0, v1\n\
               v3:i1 = cond v2, ne\n  v4:i64 = get_reg x3\n  v5:flags = sub_flags v4, v1\n  v6:i1 = cond v5, eq\n\
               v7:flags = const 0x0\n  v8:flags = select v3, v5, v7\n  set_flags v8\n  v9:i1 = and v3, v6\n\
               cond_br v9, b1, b2\nb1:\n  exit_direct 0x1008\nb2:\n  exit_direct 0x100c\n";
    let lines = disassemble(src);
    assert_eq!(
        count(&lines, "pext") + count(&lines, "pdep") + count(&lines, "imul"),
        0,
        "{lines:#?}"
    );
    // The pending-work check is the only other compare, and the `and` of the branch is a `test`.
    assert_eq!(count(&lines, "cmp"), 3, "{lines:#?}");
    assert_eq!(count(&lines, "test"), 2, "{lines:#?}");
    assert_eq!(count(&lines, "and"), 0, "{lines:#?}");
}

#[test]
fn bit_fields_and_scaled_adds() {
    let src = "region 0x1000\nb0:\n  v0:i64 = get_reg x1\n  v1:i64 = get_reg x2\n  v2:i64 = extract v0, 3, 5\n\
               v3:i64 = const 0x2\n  v4:i64 = shl v1, v3\n  v5:i64 = add v0, v4\n  set_reg x3, v2\n\
               set_reg x4, v5\n  set_reg x5, v0\n  set_reg x6, v1\n  exit_direct 0x1004\n";
    let lines = disassemble(src);
    assert_eq!(count(&lines, "rorx"), 1, "{lines:#?}");
    assert_eq!(count(&lines, "shl") + count(&lines, "shr"), 0, "{lines:#?}");
    assert!(
        lines.iter().any(|l| l.starts_with("lea ") && l.ends_with("*4]")),
        "{lines:#?}"
    );
}
