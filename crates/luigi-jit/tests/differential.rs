//! The JIT against the IR interpreter: multi-instruction regions, chaining, the lookup table, and spilling.

use luigi_ir::interp::{self, Exit as IExit};
use luigi_ir::{ExceptionKind, GuestState};
use luigi_jit::{Context, Exit, FlatMemory, Jit, Options};
use luigi_testvec::{BRK, CODE_BASE, DATA_BASE, DATA_SIZE, Input, Rng, SLOT, shipped_vectors};
use luigi_x86::{Config, HostFeatures};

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
        Options {
            relocatable: true,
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
    let mut regs: Vec<String> = (0..32)
        .filter(|&i| got.regs[i] != want.regs[i])
        .map(|i| format!("r{i}={:#x} (want {:#x})", got.regs[i], want.regs[i]))
        .collect();
    regs.extend(
        (0..32)
            .filter(|&i| got.vregs[i] != want.vregs[i])
            .map(|i| format!("v{i}={:x?} (want {:x?})", got.vregs[i], want.vregs[i])),
    );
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

/// Straight-line sequences of instructions from the test vectors (no branches).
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
    run_sequences(options, cases, |rng| pool[rng.below(pool.len() as u64) as usize]);
}

/// Sequences of instructions from `next_insn`, run as one region by the JIT and by the interpreter on identical
/// memory.
fn run_sequences(options: Options, cases: usize, mut next_insn: impl FnMut(&mut Rng) -> u32) {
    let mut rng = Rng(0x6469_6666);
    let mut jit = Jit::new(options.clone()).unwrap();
    let (mut ran, mut skipped) = (0, 0);
    let mut failures = Vec::new();
    for case in 0..cases {
        let len = 2 + rng.below(30) as usize;
        let code: Vec<u32> = (0..len).map(|_| next_insn(&mut rng)).collect();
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
fn random_sequences_relocatable() {
    random_sequences(
        Options {
            relocatable: true,
            ..Options::default()
        },
        3000,
    );
}

/// The point of relocatable code: the same instructions give the same host code at any page.
#[test]
fn relocatable_code_does_not_depend_on_the_page() {
    let compile = |pc: u64| {
        let mut region = luigi_a64::lift_block_relocatable(pc, 64, Default::default(), &mut |a| {
            LOOP.get((a.checked_sub(pc)? / 4) as usize).copied()
        });
        luigi_opt::optimize(&mut region);
        luigi_x86::compile(&region, &Config::default()).unwrap().code
    };
    for offset in [0x0u64, 0x8, 0x14, 0x1c] {
        assert_eq!(compile(0x40_0000 + offset), compile(0xFFFF_AAAA_1234_5000 + offset));
    }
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

const D: u32 = 31;
const DN: u32 = D | 31 << 5;
const DNM: u32 = DN | 31 << 16;

/// Instructions with inline SSE code, and a few that read or write vector registers in other ways: (encoding, mask
/// of immediate and size bits to randomize, register fields).
const CRYPTO: [(u32, u32, u32); 85] = [
    (0x0EA0_C000, 1 << 30 | 1 << 29, DNM),                     // smull, umull (.2d)
    (0x0EA0_8000, 1 << 30 | 1 << 29, DNM),                     // smlal, umlal (.2d)
    (0x0EA0_A000, 1 << 30 | 1 << 29, DNM),                     // smlsl, umlsl (.2d)
    (0x0F80_A000, 1 << 30 | 1 << 29 | 1 << 21 | 1 << 11, DNM), // smull, umull (.2d, by element)
    (0x0F80_2000, 1 << 30 | 1 << 29 | 1 << 21 | 1 << 11, DNM), // smlal, umlal (.2d, by element)
    (0x0F80_6000, 1 << 30 | 1 << 29 | 1 << 21 | 1 << 11, DNM), // smlsl, umlsl (.2d, by element)
    (0x0E21_2800, 1 << 30 | 1 << 22, DN),                      // xtn, xtn2 (.8b, .4h)
    (0x0EA1_2800, 1 << 30, DN),                                // xtn, xtn2 (.2s)
    (0x0F08_8400, 1 << 30 | 0x7 << 16, DN),                    // shrn (.8b)
    (0x0F10_8400, 1 << 30 | 0xF << 16, DN),                    // shrn (.4h)
    (0x0F20_8400, 1 << 30 | 0x1F << 16, DN),                   // shrn (.2s)
    (0x0F08_A400, 1 << 30 | 1 << 29 | 0x7 << 16, DN),          // sshll, ushll (.8h)
    (0x0F10_A400, 1 << 30 | 1 << 29 | 0xF << 16, DN),          // sshll, ushll (.4s)
    (0x0F20_A400, 1 << 30 | 1 << 29 | 0x1F << 16, DN),         // sshll, ushll (.2d)
    (0x4E20_BC00, 3 << 22, DNM),                               // addp (.16b, .8h, .4s, .2d)
    (0x0E20_BC00, 1 << 22, DNM),                               // addp (.8b, .4h)
    (0x0EA0_BC00, 0, DNM),                                     // addp (.2s)
    (0x5EF1_B800, 0, DN),                                      // addp d
    (0x4E28_4800, 0, DN),                                      // aese
    (0x4E28_5800, 0, DN),                                      // aesd
    (0x4E28_6800, 0, DN),                                      // aesmc
    (0x4E28_7800, 0, DN),                                      // aesimc
    (0x5E00_0000, 0, DNM),                                     // sha1c
    (0x5E00_1000, 0, DNM),                                     // sha1p
    (0x5E00_2000, 0, DNM),                                     // sha1m
    (0x5E00_3000, 0, DNM),                                     // sha1su0
    (0x5E28_0800, 0, DN),                                      // sha1h
    (0x5E28_1800, 0, DN),                                      // sha1su1
    (0x5E00_4000, 0, DNM),                                     // sha256h
    (0x5E00_5000, 0, DNM),                                     // sha256h2
    (0x5E00_6000, 0, DNM),                                     // sha256su1
    (0x5E28_2800, 0, DN),                                      // sha256su0
    (0x0EE0_E000, 1 << 30, DNM),                               // pmull, pmull2 (1q)
    (0x0E20_E000, 1 << 30, DNM),                               // pmull, pmull2 (8h)
    (0x1AC0_4000, 0, DNM),                                     // crc32b
    (0x1AC0_4400, 0, DNM),                                     // crc32h
    (0x1AC0_4800, 0, DNM),                                     // crc32w
    (0x9AC0_4C00, 0, DNM),                                     // crc32x
    (0x1AC0_5000, 0, DNM),                                     // crc32cb
    (0x1AC0_5400, 0, DNM),                                     // crc32ch
    (0x1AC0_5800, 0, DNM),                                     // crc32cw
    (0x9AC0_5C00, 0, DNM),                                     // crc32cx
    (0x0E20_1C00, 1 << 30, DNM),                               // and
    (0x0E60_1C00, 1 << 30, DNM),                               // bic
    (0x0EA0_1C00, 1 << 30, DNM),                               // orr
    (0x0EE0_1C00, 1 << 30, DNM),                               // orn
    (0x2E20_1C00, 1 << 30, DNM),                               // eor
    (0x2E60_1C00, 1 << 30, DNM),                               // bsl
    (0x2EA0_1C00, 1 << 30, DNM),                               // bit
    (0x2EE0_1C00, 1 << 30, DNM),                               // bif
    (0x4E20_8400, 3 << 22, DNM),                               // add
    (0x6E20_8400, 3 << 22, DNM),                               // sub
    (0x0E20_8400, 1 << 22, DNM),                               // add (64-bit)
    (0x0E20_0800, 1 << 30 | 1 << 22, DN),                      // rev64
    (0x0EA0_0800, 1 << 30, DN),                                // rev64 (.2s, .4s)
    (0x2E20_0800, 1 << 30 | 1 << 22, DN),                      // rev32
    (0x0E20_1800, 1 << 30, DN),                                // rev16
    (0x6E00_0000, 0xF << 11, DNM),                             // ext (.16b)
    (0x2E00_0000, 0x7 << 11, DNM),                             // ext (.8b)
    (0x0E00_0000, 1 << 30, DNM),                               // tbl (one register)
    (0x0E00_3800, 1 << 30 | 1 << 22 | 1 << 14, DNM),           // zip1, zip2 (.8b, .16b, .4h, .8h)
    (0x0E80_3800, 1 << 30 | 1 << 14, DNM),                     // zip1, zip2 (.2s, .4s)
    (0x4E80_1800, 1 << 14 | 1 << 13, DNM),                     // uzp1, uzp2, zip1, zip2 (.4s)
    (0x0F20_5400, 1 << 30 | 0x1F << 16, DN),                   // shl (.2s, .4s)
    (0x4F40_5400, 0x3F << 16, DN),                             // shl (.2d)
    (0x2F10_5400, 1 << 30 | 0xF << 16, DN),                    // sli (.4h, .8h)
    (0x2F20_5400, 1 << 30 | 0x1F << 16, DN),                   // sli (.2s, .4s)
    (0x2F20_4400, 1 << 30 | 0x1F << 16, DN),                   // sri (.2s, .4s)
    (0x6F40_4400, 0x3F << 16, DN),                             // sri (.2d)
    (0x2F08_0400, 1 << 30 | 0x7 << 16, DN),                    // ushr (.8b, .16b)
    (0x2F10_0400, 1 << 30 | 0xF << 16, DN),                    // ushr (.4h, .8h)
    (0x2F20_0400, 1 << 30 | 0x1F << 16, DN),                   // ushr (.2s, .4s)
    (0x6F40_0400, 0x3F << 16, DN),                             // ushr (.2d)
    (0x5F40_5400, 0x3F << 16, DN),                             // shl d
    (0x7F40_0400, 0x3F << 16, DN),                             // ushr d
    (0x7F40_5400, 0x3F << 16, DN),                             // sli d
    (0x4EC0_1800, 3 << 13, DNM),                               // uzp1, uzp2, zip1, zip2 (.2d)
    (0x4EC0_2800, 1 << 14, DNM),                               // trn1, trn2 (.2d)
    (0x9EAF_0000, 0, DN),                                      // fmov vd.d[1], xn
    (0x9E66_0000, 0, DN),                                      // fmov xd, dn
    (0x0E20_5800, 1 << 30, DN),                                // cnt
    (0x0C40_73E0, 1 << 30 | 3 << 10, D),                       // ld1 { vt }, [sp]
    (0x0C00_A3E0, 1 << 30 | 3 << 10, D),                       // st1 { vt, vt2 }, [sp]
    (0x3DC0_03E0, 7 << 10, D),                                 // ldr qt, [sp, #imm]
    (0x3D80_03E0, 7 << 10, D),                                 // str qt, [sp, #imm]
];

fn crypto_insn(rng: &mut Rng) -> u32 {
    let (base, random, fields) = CRYPTO[rng.below(CRYPTO.len() as u64) as usize];
    // Few registers make instructions depend on each other; many make host registers run out.
    let regs = if rng.below(4) == 0 { 32 } else { 4 };
    let mut reg = || rng.below(regs) as u32;
    let operands = (reg() | reg() << 5 | reg() << 16) & fields;
    base | operands | (rng.next_u64() as u32 & random)
}

#[test]
fn crypto_encodings_are_valid() {
    let mut rng = Rng(0x6372_7970);
    for _ in 0..5000 {
        let w = crypto_insn(&mut rng);
        let insn = luigi_a64::decode(w);
        assert!(
            !matches!(insn, luigi_a64::Insn::Unsupported | luigi_a64::Insn::Undefined),
            "{w:08x}"
        );
    }
}

#[test]
fn crypto_sequences() {
    run_sequences(Options::default(), 10000, crypto_insn);
}

#[test]
fn crypto_sequences_unoptimized() {
    run_sequences(
        Options {
            optimize: false,
            ..Options::default()
        },
        3000,
        crypto_insn,
    );
}

#[test]
fn crypto_sequences_without_host_crypto() {
    run_sequences(
        Options {
            codegen: Config {
                host: HostFeatures::NONE,
                ..Config::default()
            },
            ..Options::default()
        },
        3000,
        crypto_insn,
    );
}
