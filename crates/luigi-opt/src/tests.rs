use luigi_ir::interp::{self, Exit};
use luigi_ir::{Region, UnaryOp, text, verify};

use crate::*;

fn run_pass(src: &str, pass: fn(&mut Region)) -> String {
    let mut r = text::parse(src).unwrap();
    verify(&r).unwrap();
    pass(&mut r);
    verify(&r).unwrap();
    text::print(&r)
}

#[test]
fn forwarding_reuses_values_and_drops_overwritten_sets() {
    let out = run_pass(
        "region 0x0\nb0:\n  v0:i64 = get_reg x1\n  v1:i64 = get_reg x1\n  v2:i64 = add v0, v1\n  set_reg x0, v2\n\
         v3:i64 = get_reg x0\n  set_reg x0, v3\n  set_reg x2, v3\n  exit_direct 0x4\n",
        forward_guest_state,
    );
    assert_eq!(
        out,
        "region 0x0\nb0:\n  v0:i64 = get_reg x1\n  v1:i64 = add v0, v0\n  set_reg x0, v1\n  set_reg x2, v1\n  exit_direct 0x4\n"
    );
}

#[test]
fn forwarding_keeps_sets_before_possible_faults() {
    let src = "region 0x0\nb0:\n  v0:i64 = const 0x1\n  set_reg x0, v0\n  v1:i64 = get_reg x5\n  v2:i64 = load v1\n\
               set_reg x0, v2\n  exit_direct 0x4\n";
    let out = run_pass(src, forward_guest_state);
    assert_eq!(out.matches("set_reg x0").count(), 2, "{out}");
}

#[test]
fn forwarding_follows_single_predecessors() {
    let out = run_pass(
        "region 0x0\nb0:\n  v0:flags = get_flags\n  v1:i1 = cond v0, eq\n  cond_br v1, b1, b2\nb1:\n  v2:flags = get_flags\n\
         v3:i64 = flags_pack v2\n  set_reg x0, v3\n  exit_direct 0x4\nb2:\n  exit_direct 0x8\n",
        forward_guest_state,
    );
    assert_eq!(out.matches("get_flags").count(), 1, "{out}");
}

#[test]
fn folding_and_dce() {
    let mut r = text::parse(
        "region 0x0\nb0:\n  v0:i64 = const 0x3\n  v1:i64 = const 0x4\n  v2:i64 = add v0, v1\n  v3:i64 = get_reg x1\n\
         v4:i64 = const 0x0\n  v5:i64 = add v3, v4\n  v6:i32 = trunc v5\n  v7:i64 = zext v6\n  v8:i32 = trunc v7\n\
         v9:i64 = zext v8\n  set_reg x0, v9\n  v10:i1 = icmp ult, v0, v1\n  set_reg x2, v2\n  cond_br v10, b1, b2\n\
         b1:\n  exit_direct 0x4\nb2:\n  exit_direct 0x8\n",
    )
    .unwrap();
    optimize(&mut r);
    let out = text::print(&r);
    assert_eq!(
        out,
        "\
region 0x0
b0:
  v0:i64 = const 0x7
  v1:i64 = get_reg x1
  v2:i32 = trunc v1
  v3:i64 = zext v2
  set_reg x0, v3
  set_reg x2, v0
  br b1
b1:
  exit_direct 0x4
b2:
  exit_direct 0x8
"
    );
}

#[test]
fn repeated_narrowing_is_shared_within_a_block() {
    let out = run_pass(
        "region 0x0\nb0:\n  v0:i64 = get_reg x1\n  v1:i32 = trunc v0\n  v2:i32 = trunc v0\n  v3:i8 = trunc v0\n\
         v4:i32 = add v1, v2\n  v5:i64 = zext v4\n  v6:i64 = zext v3\n  set_reg x0, v5\n  set_reg x2, v6\n  br b1\n\
         b1:\n  v7:i32 = trunc v0\n  v8:i64 = zext v7\n  set_reg x3, v8\n  exit_direct 0x4\n",
        |r| {
            fold_constants(r);
            eliminate_dead_code(r);
        },
    );
    assert_eq!(out.matches("i32 = trunc").count(), 2, "one per block: {out}");
    assert_eq!(
        out.matches("i8 = trunc").count(),
        1,
        "another width is another value: {out}"
    );
    assert!(out.contains("add v1, v1"), "{out}");
}

#[test]
fn flags_of_constants_fold() {
    let out = run_pass(
        "region 0x0\nb0:\n  v0:i32 = const 0x0\n  v1:i32 = const 0x1\n  v2:flags = sub_flags v0, v1\n  set_flags v2\n  exit_direct 0x4\n",
        fold_constants,
    );
    assert!(out.contains("v2:flags = const 0x8"), "{out}");
}

/// Optimized and unoptimized regions agree on every shipped vector.
#[test]
fn vectors_pass_after_optimization() {
    let mut failures = Vec::new();
    for v in luigi_testvec::shipped_vectors() {
        let mut mem = v.memory();
        let mut region = luigi_a64::lift_block(luigi_testvec::SLOT, 1, &mut |pc| mem.fetch(pc));
        optimize(&mut region);
        let mut state = v.input().guest_state();
        if !matches!(interp::run(&region, &mut state, &mut mem), Exit::Jump { .. }) {
            failures.push(format!("{}: unexpected exit", v.asm));
        } else if let Err(e) = v.check(&state, &mem.data) {
            failures.push(e);
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures[..failures.len().min(20)].join("\n")
    );
}

/// Memory operations keep their order and are never forwarded, merged or removed across acquires, fences or
/// atomics: the optimizer only forwards guest registers/flags and folds pure integer values.
#[test]
fn memory_operations_are_never_reordered_or_merged() {
    let src = "region 0x0
b0:
  v0:i64 = const 0x1000
  v1:i64 = get_reg x0
  v2:i32 = trunc v1
  store v0, v2
  v3:i32 = load v0
  v4:i32 = load.acquire v0
  fence full
  v5:i32 = atomic_rmw.acquire add, v0, v2
  v6:i32 = load v0
  v7:i32 = load.acquire v0
  v8:i32 = add v3, v4
  v9:i32 = add v5, v6
  v10:i32 = add v8, v9
  v11:i32 = add v10, v7
  v12:i64 = zext v11
  set_reg x1, v12
  exit_direct 0x4
";
    let mut r = text::parse(src).unwrap();
    verify(&r).unwrap();
    optimize(&mut r);
    verify(&r).unwrap();
    let out = text::print(&r);
    let ops: Vec<String> = out
        .lines()
        .filter_map(|l| {
            let l = l.trim();
            let m = l
                .split_whitespace()
                .find(|w| matches!(*w, "store" | "load" | "load.acquire" | "fence" | "atomic_rmw.acquire"))?;
            Some(m.to_string())
        })
        .collect();
    assert_eq!(
        ops,
        [
            "store",
            "load",
            "load.acquire",
            "fence",
            "atomic_rmw.acquire",
            "load",
            "load.acquire"
        ],
        "{out}"
    );
}

#[test]
fn side_exit_keeps_each_paths_guest_state() {
    let out = run_pass(
        "region 0x0\nb0:\n  v0:i64 = const 0x1\n  set_reg x0, v0\n  v1:flags = sub_flags v0, v0\n  set_flags v1\n\
         v2:i1 = icmp eq, v0, v0\n  cond_br v2, b1, b2\nb1:\n  exit_direct 0x4\nb2:\n  v3:i64 = const 0x2\n\
         set_reg x0, v3\n  v4:flags = add_flags v0, v0\n  set_flags v4\n  exit_direct 0x8\n",
        forward_guest_state,
    );
    assert_eq!(out.matches("set_reg x0").count(), 2, "{out}");
    assert_eq!(out.matches("set_flags").count(), 2, "{out}");
}

#[test]
fn flags_overwritten_before_use_are_dropped() {
    let out = run_pass(
        "region 0x0\nb0:\n  v0:i64 = const 0x0\n  v1:i64 = const 0x1\n  v2:flags = sub_flags v0, v1\n\
         set_flags v2\n  v3:flags = add_flags v0, v1\n  set_flags v3\n  exit_direct 0x4\n",
        forward_guest_state,
    );
    assert_eq!(out.matches("set_flags").count(), 1, "{out}");
}

#[test]
fn flags_and_registers_before_a_load_in_the_middle_are_kept() {
    let src = "region 0x0\nb0:\n  v0:i64 = const 0x1\n  set_reg x0, v0\n  v1:flags = sub_flags v0, v0\n\
               set_flags v1\n  v2:i64 = const 0x8\n  v3:i64 = load v2\n  set_reg x0, v3\n\
               v4:flags = add_flags v0, v0\n  set_flags v4\n  exit_direct 0x4\n";
    let out = run_pass(src, forward_guest_state);
    assert_eq!(out.matches("set_reg x0").count(), 2, "{out}");
    assert_eq!(out.matches("set_flags").count(), 2, "{out}");
}

#[test]
fn clz_of_rbit_counts_trailing_zeros() {
    for ty in ["i32", "i64"] {
        let src = format!(
            "region 0x0\nb0:\n  v0:i64 = get_reg x1\n  v1:{ty} = {}\n  v2:{ty} = rbit v1\n  v3:{ty} = clz v2\n\
             {}  exit_direct 0x4\n",
            if ty == "i32" { "trunc v0" } else { "add v0, v0" },
            if ty == "i32" {
                "  v4:i64 = zext v3\n  set_reg x0, v4\n"
            } else {
                "  set_reg x0, v3\n"
            },
        );
        let mut r = text::parse(&src).unwrap();
        optimize(&mut r);
        let out = text::print(&r);
        assert!(
            out.contains("ctz v") && !out.contains("rbit") && !out.contains("clz"),
            "{out}"
        );
    }
    for bits in [32, 64] {
        assert_eq!(interp::eval_unary(UnaryOp::Ctz, 0, bits), u128::from(bits));
    }
}

/// `cond(select(c, F, K), cc)` must mean the same before and after the rewrite, whether or not `K` satisfies `cc`.
#[test]
fn conditional_compares_become_boolean_logic() {
    for nzcv in 0..16u8 {
        for cc in ["eq", "cs", "mi", "vs", "hi", "ge", "gt", "le"] {
            let src = format!(
                "region 0x0\nb0:\n  v0:i64 = get_reg x1\n  v1:i64 = get_reg x2\n  v2:flags = sub_flags v0, v1\n\
                 v3:i1 = cond v2, ne\n  v4:i64 = get_reg x3\n  v5:flags = sub_flags v4, v1\n\
                 v6:flags = const 0x{nzcv:x}\n  v7:flags = select v3, v5, v6\n  set_flags v7\n\
                 v8:i1 = cond v7, {cc}\n  v9:i64 = zext v8\n  set_reg x0, v9\n  exit_direct 0x4\n"
            );
            let before = text::parse(&src).unwrap();
            let mut after = before.clone();
            optimize(&mut after);
            let out = text::print(&after);
            assert!(out.contains(":i1 = and v") || out.contains(":i1 = or v"), "{out}");
            for (x1, x2, x3) in [(1, 1, 1), (1, 2, 3), (2, 1, 0), (0, 1, 1), (u64::MAX, 1, 1 << 63)] {
                let run = |r: &Region| {
                    let mut state = luigi_ir::GuestState::default();
                    (state.regs[1], state.regs[2], state.regs[3]) = (x1, x2, x3);
                    let exit: Exit = interp::run(r, &mut state, &mut NoMemory);
                    (exit, state)
                };
                assert_eq!(run(&before), run(&after), "{out}");
            }
        }
    }
}

struct NoMemory;

impl interp::Memory for NoMemory {
    fn read(&mut self, _: u64, _: &mut [u8]) -> Result<(), interp::Fault> {
        unreachable!()
    }
    fn write(&mut self, _: u64, _: &[u8]) -> Result<(), interp::Fault> {
        unreachable!()
    }
}

#[test]
fn unreachable_blocks_stay_valid() {
    // `b2` is never entered. It still uses a value that forwarding replaces and one that would be dead without it.
    let out = run_pass(
        "region 0x0\nb0:\n  v0:i64 = get_reg x1\n  v1:i64 = get_reg x1\n  v2:i64 = add v1, v1\n  v3:i1 = const 0x1\n\
         cond_br v3, b1, b2\nb1:\n  exit_direct 0x4\nb2:\n  set_reg x0, v2\n  set_reg x2, v1\n  exit_direct 0x8\n",
        optimize,
    );
    assert_eq!(
        out,
        "region 0x0\nb0:\n  v0:i64 = get_reg x1\n  v1:i64 = add v0, v0\n  br b1\nb1:\n  exit_direct 0x4\nb2:\n  \
         set_reg x0, v1\n  set_reg x2, v0\n  exit_direct 0x8\n"
    );
}
