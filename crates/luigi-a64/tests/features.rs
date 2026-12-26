//! Vectors of every instruction form (`tests/a64/features`) in the IR interpreter, and the instructions that must be
//! UNDEFINED because Luigi does not advertise their feature.

use luigi_a64::lift_block;
use luigi_ir::interp::{self, Exit};
use luigi_ir::{ExceptionKind, verify};
use luigi_testvec::SLOT;
use luigi_testvec::features::{RUNS_BUT_UNDEFINED, check_advertised, feature_vectors};

#[test]
fn advertised_features_pass_in_the_interpreter() {
    check_advertised(
        || (),
        |(), v| {
            let mut mem = v.memory();
            let region = lift_block(SLOT, 1, &mut |pc| mem.fetch(pc));
            verify(&region).map_err(|e| format!("line {}: {}: invalid IR: {e}", v.line, v.asm))?;
            let mut state = v.input().guest_state();
            match interp::run(&region, &mut state, &mut mem) {
                Exit::Jump { .. } => v.check(&state, &mem.data),
                other => Err(format!("line {}: {}: unexpected exit {other:?}", v.line, v.asm)),
            }
        },
    );
}

fn is_undefined(insn: u32) -> bool {
    let region = lift_block(SLOT, 1, &mut |pc| (pc == SLOT).then_some(insn));
    let mut mem = luigi_testvec::VecMemory::new(insn, vec![0; luigi_testvec::DATA_SIZE as usize]);
    let mut state = luigi_testvec::Input::from_seed(1).guest_state();
    matches!(
        interp::run(&region, &mut state, &mut mem),
        Exit::Exception {
            kind: ExceptionKind::Undef,
            ..
        }
    )
}

/// Software may probe for a feature by running one of its instructions, so what is not advertised must not run.
/// `MSR (immediate)` is decided by the stub, not by the decoder; the architecture suite tests it (`v82.cfinv`).
#[test]
fn features_that_are_not_advertised_are_undefined() {
    let mut wrong = Vec::new();
    for f in feature_vectors().iter().filter(|f| !f.feature.advertised()) {
        for v in &f.vectors {
            let msr_immediate = v.insn & 0xfff8_f01f == 0xd500_401f;
            if !msr_immediate && !is_undefined(v.insn) {
                wrong.push(format!("{}: {} [{:08x}]", f.feature.name, v.asm, v.insn));
            }
        }
    }
    wrong.dedup();
    assert!(wrong.is_empty(), "not UNDEFINED:\n{}", wrong.join("\n"));
}

/// Each entry is a mistake in the decoder.
#[test]
fn known_encodings_that_run_but_should_be_undefined() {
    for &(insn, why) in RUNS_BUT_UNDEFINED {
        assert!(
            !is_undefined(insn),
            "{insn:08x} ({why}) is UNDEFINED now; remove it from RUNS_BUT_UNDEFINED"
        );
    }
}
