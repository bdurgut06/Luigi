//! Vectors of every instruction form (`tests/a64/features`), translated to x86-64 and run hosted.

use luigi_jit::{Context, Exit, FlatMemory, Jit, Options};
use luigi_testvec::features::check_advertised;
use luigi_testvec::{CODE_BASE, DATA_BASE, DATA_SIZE};
use luigi_x86::{Config, HostFeatures};

fn run(options: Options) {
    check_advertised(
        || {
            let jit = Jit::new(Options {
                max_insns: 1,
                ..options.clone()
            });
            (jit.unwrap(), FlatMemory::new().unwrap())
        },
        |(jit, mem), v| {
            let vm = v.memory();
            mem.write_bytes(CODE_BASE, &vm.code);
            mem.write_bytes(DATA_BASE, &vm.data);
            jit.flush();
            let mut ctx = Context::from_state(&v.input().guest_state());
            match jit.run_once(&mut ctx, mem) {
                Ok(Exit::Direct | Exit::Indirect) => {}
                other => return Err(format!("line {}: {}: unexpected exit {other:?}", v.line, v.asm)),
            }
            v.check(&ctx.to_state(), &mem.read_vec(DATA_BASE, DATA_SIZE as usize))
        },
    );
}

fn with_host(host: HostFeatures) -> Options {
    Options {
        codegen: Config {
            host,
            ..Config::default()
        },
        ..Options::default()
    }
}

#[test]
fn optimized_v3() {
    run(with_host(HostFeatures::v3_host()));
}

/// Passes without a check on hosts that are not x86-64-v4.
#[test]
fn optimized_v4() {
    if let Ok(host) = HostFeatures::v4_host() {
        run(with_host(host));
    }
}

#[test]
fn without_host_features() {
    run(with_host(HostFeatures::NONE));
}

#[test]
fn unoptimized_one_register() {
    let mut options = with_host(HostFeatures::v3_host());
    options.optimize = false;
    options.codegen.max_regs = 1;
    run(options);
}
