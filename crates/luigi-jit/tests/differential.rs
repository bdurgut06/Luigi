//! The JIT against the IR interpreter: multi-instruction regions, chaining, the lookup table, and spilling.

use luigi_ir::interp::{self, Exit as IExit};
use luigi_ir::{ExceptionKind, GuestState};
use luigi_jit::{Context, Exit, FlatMemory, Jit, Options};
use luigi_testvec::{BRK, CODE_BASE, DATA_BASE, DATA_SIZE, Input, Rng, SLOT, shipped_vectors};
use luigi_x86::Config;

/// A loop, an indirect call and a direct call, ending at `BRK #0`.
const LOOP: [u32; 11] = [
    0xd2800000, // mov x0, #0
    0xd2800c81, // mov x1, #100
    0x8b010000, // loop: add x0, x0, x1
    0xf1000421, // subs x1, x1, #1
    0x54ffffc1, // b.ne loop
    0x10000082, // adr x2, func
    0xd63f0040, // blr x2
    0x94000002, // bl func
    0xd4200000, // brk #0
    0x91000400, // func: add x0, x0, #1
    0xd65f03c0, // ret
];

fn load_code(mem: &FlatMemory, at: u64, words: &[u32]) {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    mem.write_bytes(at, &bytes);
}

#[test]
fn loop_with_calls_chains() {
    for options in [
        Options::default(),
        Options {
            chain: false,
            lookup: false,
            ..Options::default()
        },
    ] {
        let mem = FlatMemory::new().unwrap();
        load_code(&mem, CODE_BASE, &LOOP);
        let mut jit = Jit::new(options.clone()).unwrap();
        let mut ctx = Context::new();
        ctx.pc = CODE_BASE;
        assert_eq!(
            jit.run(&mut ctx, &mem).unwrap(),
            Exit::Exception {
                kind: ExceptionKind::Brk,
                imm: 0
            }
        );
        assert_eq!(ctx.pc, CODE_BASE + 0x20);
        assert_eq!(ctx.regs[0], 5050 + 2);
        assert_eq!(ctx.regs[1], 0);
        assert_eq!(ctx.regs[30], CODE_BASE + 0x20);
        assert_eq!(ctx.nzcv(), 0b0110, "Z and C from the last subs");
        if options.chain {
            assert!(jit.stats.chained > 0);
            // 100 loop iterations, but only a handful of trips through the dispatcher.
            assert!(jit.stats.dispatches < 20, "{:?}", jit.stats);
        } else {
            assert!(jit.stats.dispatches > 100);
        }
    }
}

#[test]
fn chain_exit_imm_marks_page_crossing() {
    let mem = FlatMemory::new().unwrap();
    let mut jit = Jit::new(Options::default()).unwrap();
    for (word, target, imm) in [
        (0x14000001u32, CODE_BASE + 4, 0u32),      // b +4: same page
        (0x14000400u32, CODE_BASE + 0x1000, 1u32), // b +0x1000: next page
    ] {
        jit.flush();
        load_code(&mem, CODE_BASE, &[word]);
        let mut ctx = Context::new();
        ctx.pc = CODE_BASE;
        assert_eq!(jit.run_once(&mut ctx, &mem).unwrap(), Exit::Direct, "b to {target:#x}");
        assert_eq!(ctx.pc, target);
        assert_eq!(ctx.exit_imm, imm, "b to {target:#x}");
    }
}

#[test]
fn stop_request_returns_at_block_entry() {
    let mem = FlatMemory::new().unwrap();
    load_code(&mem, CODE_BASE, &[0x14000000]); // b .
    let mut jit = Jit::new(Options::default()).unwrap();
    let mut ctx = Context::new();
    ctx.pc = CODE_BASE;
    ctx.request_stop();
    assert_eq!(jit.run(&mut ctx, &mem).unwrap(), Exit::Pending);
    assert_eq!(ctx.pc, CODE_BASE);
}

enum Outcome {
    Same,
    /// The interpreter faulted or left early: not a usable case.
    Skip,
    Differs(String),
}

/// Runs `code` (followed by `BRK #0`) at `SLOT` from `input`, in the JIT and in the interpreter.
fn compare(jit: &mut Jit, code: &[u32], input: &Input) -> Outcome {
    // Fresh memory each time, so earlier cases cannot leave anything behind.
    let jit_mem = FlatMemory::new().unwrap();
    let int_mem = FlatMemory::new().unwrap();
    let mut words = code.to_vec();
    words.push(BRK);
    for mem in [&jit_mem, &int_mem] {
        mem.write_bytes(DATA_BASE, &input.mem);
        load_code(mem, SLOT, &words);
    }
    let start = input.guest_state();

    let mut want = start.clone();
    loop {
        let region = luigi_a64::lift_block(want.pc, 64, &mut |pc| int_mem.fetch(pc));
        match interp::run(&region, &mut want, &mut &int_mem) {
            IExit::Jump { .. } => {}
            IExit::Exception {
                kind: ExceptionKind::Brk,
                ..
            } if want.pc == SLOT + 4 * code.len() as u64 => break,
            _ => return Outcome::Skip,
        }
    }
    jit.flush();
    let mut ctx = Context::from_state(&start);
    let exit = jit.run(&mut ctx, &jit_mem);
    let got: GuestState = ctx.to_state();
    let read = |m: &FlatMemory| m.read_vec(DATA_BASE, DATA_SIZE as usize);
    let same_mem = read(&jit_mem) == read(&int_mem);
    if exit.as_ref().ok()
        == Some(&Exit::Exception {
            kind: ExceptionKind::Brk,
            imm: 0,
        })
        && got == want
        && same_mem
    {
        return Outcome::Same;
    }
    let regs: Vec<String> = (0..32)
        .filter(|&i| got.regs[i] != want.regs[i])
        .map(|i| format!("r{i}={:#x} (want {:#x})", got.regs[i], want.regs[i]))
        .collect();
    Outcome::Differs(format!(
        "exit {exit:?}, pc {:#x}/{:#x}, nzcv {:x}/{:x}, {} mem, {}",
        got.pc,
        want.pc,
        got.flags(),
        want.flags(),
        if same_mem { "same" } else { "different" },
        regs.join(" ")
    ))
}

/// Drops instructions from a differing sequence while it keeps differing.
fn minimize(jit: &mut Jit, mut code: Vec<u32>, input: &Input) -> Vec<u32> {
    let mut i = 0;
    while i < code.len() {
        let mut shorter = code.clone();
        shorter.remove(i);
        if matches!(compare(jit, &shorter, input), Outcome::Differs(_)) {
            code = shorter;
        } else {
            i += 1;
        }
    }
    code
}

/// Straight-line sequences of random vector instructions (no branches), run as one region by the JIT and by
/// the interpreter on identical memory.
fn random_sequences(options: Options, cases: usize) {
    let vectors = shipped_vectors();
    let pool: Vec<u32> = vectors
        .iter()
        .map(|v| v.insn)
        .filter(|&w| {
            let insn = luigi_a64::decode(w);
            !insn.ends_block() && !matches!(insn, luigi_a64::Insn::Unsupported | luigi_a64::Insn::Undefined)
        })
        .collect();
    assert!(pool.len() > 2000);
    let mut rng = Rng(0x6469_6666);
    let mut jit = Jit::new(options.clone()).unwrap();
    let (mut ran, mut skipped) = (0, 0);
    let mut failures = Vec::new();
    for case in 0..cases {
        let len = 2 + rng.below(30) as usize;
        let code: Vec<u32> = (0..len).map(|_| pool[rng.below(pool.len() as u64) as usize]).collect();
        let mut input = Input::from_seed(rng.next_u64());
        // Half the registers point into the data buffer, so loads and stores mostly hit it.
        for r in input.regs.iter_mut().take(31) {
            if rng.below(2) == 0 {
                *r = DATA_BASE + 256 + rng.below(DATA_SIZE - 512);
            }
        }
        match compare(&mut jit, &code, &input) {
            Outcome::Same => ran += 1,
            Outcome::Skip => skipped += 1,
            Outcome::Differs(_) => {
                ran += 1;
                if failures.len() < 3 {
                    let small = minimize(&mut jit, code, &input);
                    let Outcome::Differs(how) = compare(&mut jit, &small, &input) else {
                        unreachable!()
                    };
                    let mut words = small.clone();
                    words.push(BRK);
                    let fetch = &mut |pc: u64| words.get(((pc - SLOT) / 4) as usize).copied();
                    let mut region = luigi_a64::lift_block(SLOT, 64, fetch);
                    if options.optimize {
                        luigi_opt::optimize(&mut region);
                    }
                    let asm: Vec<String> = small
                        .iter()
                        .map(|w| format!("{w:08x} {:?}", luigi_a64::decode(*w)))
                        .collect();
                    failures.push(format!(
                        "case {case}: {how}\n  {}\n{}",
                        asm.join("\n  "),
                        luigi_ir::text::print(&region)
                    ));
                } else {
                    failures.push(String::new());
                }
            }
        }
    }
    assert!(
        ran > cases / 2,
        "only {ran} of {cases} sequences ran ({skipped} skipped)"
    );
    let shown: Vec<&str> = failures.iter().filter(|f| !f.is_empty()).map(String::as_str).collect();
    assert!(
        failures.is_empty(),
        "{} of {ran} sequences differ:\n{}",
        failures.len(),
        shown.join("\n")
    );
}

#[test]
fn random_sequences_optimized() {
    random_sequences(Options::default(), 3000);
}

#[test]
fn random_sequences_unoptimized() {
    random_sequences(
        Options {
            optimize: false,
            ..Options::default()
        },
        1500,
    );
}

#[test]
fn random_sequences_two_registers() {
    random_sequences(
        Options {
            codegen: Config {
                max_regs: 2,
                ..Config::default()
            },
            ..Options::default()
        },
        1500,
    );
}
