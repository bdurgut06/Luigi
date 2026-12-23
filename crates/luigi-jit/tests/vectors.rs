//! M2 exit criterion (part): every per-instruction vector gives the expected result when translated to x86-64
//! and run hosted, in several backend configurations.

use luigi_jit::{Context, Exit, FlatMemory, Jit, Options};
use luigi_testvec::{CODE_BASE, DATA_BASE, DATA_SIZE, SLOT, shipped_vectors};
use luigi_x86::{Config, HostFeatures, MemMode};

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

/// The tiers to test: v3 always, and v4 too when the host supports it. The tier is passed explicitly, so
/// `LUIGI_HOST_TIER` does not hide one of them.
fn tiers() -> Vec<HostFeatures> {
    let mut tiers = vec![HostFeatures::v3_host()];
    if let Ok(v4) = HostFeatures::v4_host() {
        tiers.push(v4);
    }
    tiers
}

fn run_vectors_tiers(options: Options) {
    for host in tiers() {
        let mut o = options.clone();
        o.codegen.host = host;
        run_vectors(o);
    }
}

#[test]
fn vectors_optimized() {
    run_vectors_tiers(Options::default());
}

#[test]
fn vectors_unoptimized() {
    run_vectors_tiers(Options {
        optimize: false,
        ..Options::default()
    });
}

#[test]
fn non_atomic_fault_sites_are_at_most_8_bytes() {
    let configs = [
        Config {
            mem_mode: MemMode::KernelView,
            ..Config::default()
        },
        Config {
            mem_mode: MemMode::UserView { tbi: true },
            ..Config::default()
        },
    ];
    for v in shipped_vectors() {
        let mem = v.memory();
        let region = luigi_a64::lift_block(SLOT, 1, &mut |pc| mem.fetch(pc));
        for cfg in &configs {
            let compiled = luigi_x86::compile(&region, cfg).unwrap_or_else(|e| panic!("{}: {e}", v.asm));
            for site in &compiled.fault_sites {
                assert!(
                    site.atomic_op != 0 || site.size <= 8,
                    "{}: {:?} has a non-atomic fault site of {} bytes",
                    v.asm,
                    cfg.mem_mode,
                    site.size
                );
            }
        }
    }
}

#[test]
fn vectors_without_host_crypto() {
    run_vectors(Options {
        codegen: Config {
            host: HostFeatures::NONE,
            ..Config::default()
        },
        ..Options::default()
    });
}

#[test]
fn vectors_one_register() {
    run_vectors_tiers(Options {
        codegen: Config {
            max_regs: 1,
            ..Config::default()
        },
        ..Options::default()
    });
}

#[test]
fn vectors_three_registers_unoptimized() {
    run_vectors_tiers(Options {
        optimize: false,
        codegen: Config {
            max_regs: 3,
            ..Config::default()
        },
        ..Options::default()
    });
}

#[test]
fn vectors_relocatable() {
    for optimize in [true, false] {
        run_vectors_tiers(Options {
            optimize,
            relocatable: true,
            ..Options::default()
        });
    }
}
