//! M2 exit criterion (part): every per-instruction vector gives the expected result when translated to x86-64
//! and run hosted, in several backend configurations.

use luigi_jit::{Context, Exit, FlatMemory, Jit, Options};
use luigi_testvec::{CODE_BASE, DATA_BASE, DATA_SIZE, SLOT, shipped_vectors};
use luigi_x86::Config;

fn run_vectors(options: Options) {
    let vectors = shipped_vectors();
    let mem = FlatMemory::new().unwrap();
    let mut jit = Jit::new(Options {
        max_insns: 1,
        ..options
    })
    .unwrap();
    let mut failures = Vec::new();
    for v in &vectors {
        let vm = v.memory();
        mem.write_bytes(CODE_BASE, &vm.code);
        mem.write_bytes(DATA_BASE, &vm.data);
        jit.flush();
        let mut ctx = Context::from_state(&v.input().guest_state());
        assert_eq!(ctx.pc, SLOT);
        match jit.run_once(&mut ctx, &mem) {
            Ok(Exit::Direct | Exit::Indirect) => {}
            other => {
                failures.push(format!("{}: unexpected exit {other:?}", v.asm));
                continue;
            }
        }
        if let Err(e) = v.check(&ctx.to_state(), &mem.read_vec(DATA_BASE, DATA_SIZE as usize)) {
            failures.push(e);
        }
    }
    let shown: Vec<&str> = failures.iter().take(40).map(String::as_str).collect();
    assert!(
        failures.is_empty(),
        "{} of {} vectors failed:\n{}",
        failures.len(),
        vectors.len(),
        shown.join("\n")
    );
}

#[test]
fn vectors_optimized() {
    run_vectors(Options::default());
}

#[test]
fn vectors_unoptimized() {
    run_vectors(Options {
        optimize: false,
        ..Options::default()
    });
}

#[test]
fn vectors_one_register() {
    run_vectors(Options {
        codegen: Config {
            max_regs: 1,
            ..Config::default()
        },
        ..Options::default()
    });
}

#[test]
fn vectors_three_registers_unoptimized() {
    run_vectors(Options {
        optimize: false,
        codegen: Config {
            max_regs: 3,
            ..Config::default()
        },
        ..Options::default()
    });
}
