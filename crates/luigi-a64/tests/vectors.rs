//! M1 exit criterion: every per-instruction vector passes through decoder → lifter → IR interpreter.

use luigi_a64::lift_block;
use luigi_ir::interp::{self, Exit};
use luigi_ir::verify;
use luigi_testvec::{SLOT, shipped_vectors};

#[test]
fn vectors_pass_in_the_interpreter() {
    let vectors = shipped_vectors();
    assert!(vectors.len() > 3000, "only {} vectors", vectors.len());
    let mut failures = Vec::new();
    for v in &vectors {
        let mut mem = v.memory();
        let region = lift_block(SLOT, 1, &mut |pc| mem.fetch(pc));
        if let Err(e) = verify(&region) {
            failures.push(format!(
                "{}: invalid IR: {e}\n{}",
                v.asm,
                luigi_ir::text::print(&region)
            ));
            continue;
        }
        let mut state = v.input().guest_state();
        match interp::run(&region, &mut state, &mut mem) {
            Exit::Jump { .. } => {}
            other => {
                failures.push(format!("{}: unexpected exit {other:?}", v.asm));
                continue;
            }
        }
        if let Err(e) = v.check(&state, &mem.data) {
            failures.push(e);
        }
    }
    let shown: Vec<&String> = failures.iter().take(40).collect();
    assert!(
        failures.is_empty(),
        "{} of {} vectors failed:\n{}",
        failures.len(),
        vectors.len(),
        shown.iter().map(|s| s.as_str()).collect::<Vec<_>>().join("\n")
    );
}
