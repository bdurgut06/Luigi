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

/// The tiers to test: v3 always, and v4 too when the host supports it. The tier is passed explicitly, so
/// `LUIGI_HOST_TIER` does not hide one of them.
fn tiers() -> Vec<HostFeatures> {
    let mut tiers = vec![HostFeatures::v3_host()];
    if let Ok(v4) = HostFeatures::v4_host() {
        tiers.push(v4);
    }
    tiers
}

fn with_host(mut options: Options, host: HostFeatures) -> Options {
    options.codegen.host = host;
    options
}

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
    for (words, target, imm) in [
        // b +4 continues into the b . at the target, which exits direct to the same page.
        (&[0x14000001u32, 0x14000000][..], CODE_BASE + 4, 0u32),
        (&[0x14000400u32][..], CODE_BASE + 0x1000, 1u32), // b +0x1000: next page
    ] {
        jit.flush();
        load_code(&mem, CODE_BASE, words);
        let mut ctx = Context::new();
        ctx.pc = CODE_BASE;
        assert_eq!(jit.run_once(&mut ctx, &mem).unwrap(), Exit::Direct, "b to {target:#x}");
        assert_eq!(ctx.pc, target);
        assert_eq!(ctx.exit_imm, imm, "b to {target:#x}");
    }
}

#[test]
fn block_counter_increments_at_region_entry() {
    use std::sync::atomic::{AtomicU64, Ordering};

    let mem = FlatMemory::new().unwrap();
    load_code(&mem, CODE_BASE, &[0x14000000]); // b .
    let counter = Box::new(AtomicU64::new(0));
    let addr = std::ptr::from_ref(&*counter) as usize as u64;
    let mut jit = Jit::new(Options {
        codegen: Config {
            counter: Some(addr),
            ..Config::default()
        },
        ..Options::default()
    })
    .unwrap();
    let mut ctx = Context::new();
    ctx.pc = CODE_BASE;
    assert_eq!(jit.run_once(&mut ctx, &mem).unwrap(), Exit::Direct);
    assert_eq!(counter.load(Ordering::Relaxed), 1);
    assert_eq!(jit.run_once(&mut ctx, &mem).unwrap(), Exit::Direct);
    assert_eq!(counter.load(Ordering::Relaxed), 2, "the cached block still counts");
    assert_eq!(ctx.pc, CODE_BASE);

    let plain = luigi_x86::compile(
        &luigi_a64::lift_block(CODE_BASE, 1, &mut |pc| mem.fetch(pc)),
        &Config::default(),
    )
    .unwrap();
    let counted = luigi_x86::compile(
        &luigi_a64::lift_block(CODE_BASE, 1, &mut |pc| mem.fetch(pc)),
        &Config {
            counter: Some(addr),
            ..Config::default()
        },
    )
    .unwrap();
    assert!(counted.code.len() > plain.code.len());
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

/// Encodings for the multi-block generator, written from the Arm ARM encoding index.
fn enc_add_sub(sf: bool, sub: bool, set_flags: bool, rd: u8, rn: u8, rm: u8) -> u32 {
    let base = if sf { 0x8b00_0000u32 } else { 0x0b00_0000 };
    base | (sub as u32) << 30 | (set_flags as u32) << 29 | (rm as u32) << 16 | (rn as u32) << 5 | rd as u32
}

fn enc_logic(sf: bool, opc: u32, invert: bool, rd: u8, rn: u8, rm: u8) -> u32 {
    let base = 0x0a00_0000u32 | opc << 29 | (invert as u32) << 21 | (sf as u32) << 31;
    base | (rm as u32) << 16 | (rn as u32) << 5 | rd as u32
}

fn enc_carry(sf: bool, sub: bool, set_flags: bool, rd: u8, rn: u8, rm: u8) -> u32 {
    let base = 0x1a00_0000u32 | (sf as u32) << 31 | (sub as u32) << 30 | (set_flags as u32) << 29;
    base | (rm as u32) << 16 | (rn as u32) << 5 | rd as u32
}

/// `CSEL`, `CSINC`, `CSINV` or `CSNEG`.
fn enc_select(sf: bool, op: u32, cond: u32, rd: u8, rn: u8, rm: u8) -> u32 {
    let op30 = op >> 1;
    let op10 = op & 1;
    let base = 0x1a80_0000u32 | (sf as u32) << 31 | op30 << 30 | op10 << 10;
    base | (rm as u32) << 16 | (cond & 0xf) << 12 | (rn as u32) << 5 | rd as u32
}

fn enc_ccmp(sf: bool, cmn: bool, cond: u32, nzcv: u8, rn: u8, rm: u8) -> u32 {
    let base = 0x3a40_0000u32 | (sf as u32) << 31 | (!cmn as u32) << 30;
    base | (rm as u32) << 16 | (cond & 0xf) << 12 | (rn as u32) << 5 | nzcv as u32
}

fn enc_b(offset: i32) -> u32 {
    0x1400_0000 | (offset as u32 & 0x03ff_ffff)
}

fn enc_b_cond(cond: u32, offset: i32) -> u32 {
    0x5400_0000 | (offset as u32 & 0x7ffff) << 5 | (cond & 0xf)
}

fn enc_cbz(sf: bool, nonzero: bool, rt: u8, offset: i32) -> u32 {
    let base = 0x3400_0000u32 | (sf as u32) << 31 | (nonzero as u32) << 24;
    base | (offset as u32 & 0x7ffff) << 5 | rt as u32
}

fn enc_tbz(_sf: bool, nonzero: bool, rt: u8, bit: u8, offset: i32) -> u32 {
    let base = 0x3600_0000u32 | (nonzero as u32) << 24 | ((bit >> 5) as u32) << 31 | ((bit & 31) as u32) << 19;
    base | (offset as u32 & 0x3fff) << 5 | rt as u32
}

fn enc_mem(sf: bool, load: bool, rt: u8, off: u32) -> u32 {
    // Unsigned-offset `LDR`/`STR` with SP as the base.
    let base = if load { 0xf940_0000u32 } else { 0xf900_0000u32 } | (sf as u32) << 31;
    let imm12 = if sf { off / 8 } else { off / 4 };
    base | (imm12 & 0xfff) << 10 | 31 << 5 | rt as u32
}

fn reg(rng: &mut Rng) -> u8 {
    rng.below(31) as u8
}

fn flag_setter(rng: &mut Rng) -> u32 {
    let sf = rng.below(2) == 0;
    match rng.below(8) {
        0 | 1 => enc_add_sub(sf, rng.below(2) == 0, true, reg(rng), reg(rng), reg(rng)),
        2 => {
            // CMP or CMN.
            enc_add_sub(sf, rng.below(2) == 0, true, 31, reg(rng), reg(rng))
        }
        3 | 4 => {
            let invert = rng.below(3) == 0;
            let rd = if !invert && rng.below(4) == 0 { 31 } else { reg(rng) };
            enc_logic(sf, 3, invert, rd, reg(rng), reg(rng))
        }
        5 => enc_carry(sf, rng.below(2) == 0, true, reg(rng), reg(rng), reg(rng)),
        _ => {
            let c = rng.below(14) as u32;
            enc_ccmp(sf, rng.below(2) == 0, c, rng.below(16) as u8, reg(rng), reg(rng))
        }
    }
}

fn flag_consumer(rng: &mut Rng) -> u32 {
    let sf = rng.below(2) == 0;
    let c = rng.below(14) as u32;
    match rng.below(5) {
        0..=2 => {
            let op = rng.below(4) as u32;
            enc_select(sf, op, c, reg(rng), reg(rng), reg(rng))
        }
        3 => {
            // CSET or CSETM: the inverse condition selects 1 (or all ones) when the original one holds.
            let op = if rng.below(2) == 0 { 1 } else { 2 };
            enc_select(sf, op, (c ^ 1) & 0xf, reg(rng), 31, 31)
        }
        _ => {
            let cc = c;
            enc_select(sf, 0, cc, reg(rng), reg(rng), reg(rng))
        }
    }
}

fn random_program(rng: &mut Rng, cond: &mut u32, pool: &[u32]) -> Vec<u32> {
    let len = 6 + rng.below(25) as usize;
    let mut words = Vec::with_capacity(len);
    let mut consumers_left = 0u32;
    for i in 0..len {
        if consumers_left > 0 {
            if rng.below(5) == 0 {
                let sf = rng.below(2) == 0;
                let off = if sf {
                    (rng.below(128) * 8) as u32
                } else {
                    (rng.below(256) * 4) as u32
                };
                words.push(enc_mem(sf, rng.below(2) == 0, reg(rng), off));
                continue;
            }
            if rng.below(4) != 0 {
                words.push(flag_consumer(rng));
                consumers_left -= 1;
                continue;
            }
        }
        match rng.below(20) {
            0..=5 => {
                let setter = flag_setter(rng);
                words.push(setter);
                consumers_left = 1 + rng.below(3) as u32;
            }
            6..=10 => words.push(flag_consumer(rng)),
            11..=13 => {
                let w = pool[rng.below(pool.len() as u64) as usize];
                words.push(w);
            }
            14..=16 => {
                // A branch to another instruction of the program, mostly forward.
                let forward = rng.below(4) != 0 || i + 1 >= len;
                let target = if forward && i + 1 < len {
                    i + 1 + rng.below((len - i - 1) as u64) as usize
                } else if i > 0 {
                    rng.below(i as u64) as usize
                } else {
                    (i + 1).min(len - 1)
                };
                let delta = target as i32 - i as i32;
                let choose = rng.below(4);
                let word = match choose {
                    0 => {
                        if i + 1 < len {
                            let fwd = i + 1 + rng.below((len - i - 1) as u64) as usize;
                            enc_b(fwd as i32 - i as i32)
                        } else {
                            flag_consumer(rng)
                        }
                    }
                    1 => {
                        let c = *cond % 14;
                        *cond += 1;
                        enc_b_cond(c, delta)
                    }
                    2 => enc_cbz(rng.below(2) == 0, rng.below(2) == 0, reg(rng), delta),
                    _ => {
                        let sf = rng.below(2) == 0;
                        let bit = if sf { rng.below(64) as u8 } else { rng.below(32) as u8 };
                        enc_tbz(sf, rng.below(2) == 0, reg(rng), bit, delta)
                    }
                };
                words.push(word);
                consumers_left = 0;
            }
            _ => {
                let sf = rng.below(2) == 0;
                let off = if sf {
                    (rng.below(128) * 8) as u32
                } else {
                    (rng.below(256) * 4) as u32
                };
                words.push(enc_mem(sf, rng.below(2) == 0, reg(rng), off));
            }
        }
    }
    words
}

fn compare_bounded(jit: &mut Jit, code: &[u32], input: &Input, max_steps: usize) -> Outcome {
    let jit_mem = FlatMemory::new().unwrap();
    let int_mem = FlatMemory::new().unwrap();
    let mut words = code.to_vec();
    words.push(BRK);
    for mem in [&jit_mem, &int_mem] {
        mem.write_bytes(DATA_BASE, &input.mem);
        load_code(mem, SLOT, &words);
    }
    let start = input.guest_state();
    let end_pc = SLOT + 4 * code.len() as u64;

    let mut want = start.clone();
    let mut steps = 0;
    loop {
        if steps >= max_steps {
            return Outcome::Skip;
        }
        steps += 1;
        let region = luigi_a64::lift_block(want.pc, 64, &mut |pc| int_mem.fetch(pc));
        match interp::run(&region, &mut want, &mut &int_mem) {
            IExit::Jump { .. } => {}
            IExit::Exception {
                kind: ExceptionKind::Brk,
                ..
            } if want.pc == end_pc => break,
            _ => return Outcome::Skip,
        }
    }

    jit.flush();
    let mut ctx = Context::from_state(&start);
    let mut jsteps = 0;
    let exit = loop {
        if jsteps >= max_steps {
            return Outcome::Differs(format!("JIT did not terminate in {max_steps} steps (interpreter did)"));
        }
        jsteps += 1;
        match jit.run_once(&mut ctx, &jit_mem) {
            Ok(Exit::Direct | Exit::Indirect) => {}
            Ok(exit @ Exit::Exception { .. }) => break Ok::<Exit, String>(exit),
            Ok(Exit::Pending) => return Outcome::Differs("unexpected pending".into()),
            Err(e) => return Outcome::Differs(format!("JIT error: {e}")),
        }
    };
    let got: GuestState = ctx.to_state();
    let read = |m: &FlatMemory| m.read_vec(DATA_BASE, DATA_SIZE as usize);
    let same_mem = read(&jit_mem) == read(&int_mem);
    if matches!(
        &exit,
        Ok(Exit::Exception {
            kind: ExceptionKind::Brk,
            imm: 0,
        })
    ) && got == want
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

fn multi_block_sequences(options: Options, cases: usize) {
    let vectors = shipped_vectors();
    let pool: Vec<u32> = vectors
        .iter()
        .map(|v| v.insn)
        .filter(|&w| {
            let insn = luigi_a64::decode(w);
            !insn.ends_block() && !matches!(insn, luigi_a64::Insn::Unsupported | luigi_a64::Insn::Undefined)
        })
        .collect();
    programs_from(options, cases, &pool);
}

/// [`multi_block_sequences`] with the straight-line instructions taken from `pool`.
fn programs_from(options: Options, cases: usize, pool: &[u32]) {
    let mut rng = Rng(0x6d75_6c74);
    let mut cond = 0u32;
    let mut jit = Jit::new(options.clone()).unwrap();
    let (mut ran, mut skipped) = (0, 0);
    let mut failures = Vec::new();
    for case in 0..cases {
        let code = random_program(&mut rng, &mut cond, pool);
        let mut input = Input::from_seed(rng.next_u64());
        for r in input.regs.iter_mut().take(31) {
            if rng.below(2) == 0 {
                *r = DATA_BASE + 256 + rng.below(DATA_SIZE - 512);
            }
        }
        match compare_bounded(&mut jit, &code, &input, 128) {
            Outcome::Same => ran += 1,
            Outcome::Skip => skipped += 1,
            Outcome::Differs(how) => {
                ran += 1;
                if failures.len() < 3 {
                    let asm: Vec<String> = code
                        .iter()
                        .map(|w| format!("{w:08x} {:?}", luigi_a64::decode(*w)))
                        .collect();
                    failures.push(format!("case {case}: {how}\n  {}", asm.join("\n  ")));
                }
            }
        }
    }
    let shown: Vec<&str> = failures.iter().map(String::as_str).collect();
    assert!(
        failures.is_empty(),
        "{} differing programs ({ran} ran, {skipped} skipped):\n{}",
        failures.len(),
        shown.join("\n")
    );
    assert!(
        ran > cases / 2,
        "only {ran} of {cases} programs ran ({skipped} skipped)"
    );
}

/// Conditional compares and selects, bit fields, `RBIT`/`CLZ` and shifted sums on a few registers, so that they
/// feed each other: what the backend has special forms for.
#[test]
fn local_codegen_sequences() {
    let mut rng = Rng(0x6363_6d70);
    let pool: Vec<u32> = (0..6000)
        .map(|_| {
            let sf = (rng.below(2) as u32) << 31;
            let (rd, rn, rm) = (rng.below(5) as u32, rng.below(5) as u32, rng.below(5) as u32);
            let cond = (rng.below(14) as u32) << 12;
            let bits: u64 = if sf == 0 { 32 } else { 64 };
            let regs = rm << 16 | rn << 5 | rd;
            match rng.below(9) {
                // SUBS, ADDS, ANDS
                0 => sf | [0x6B00_0000, 0x2B00_0000, 0x6A00_0000][rng.below(3) as usize] | regs,
                // CCMP, CCMN with a register or an immediate
                1 | 2 => {
                    let op = [0x7A40_0000u32, 0x3A40_0000][rng.below(2) as usize];
                    let imm = (rng.below(2) as u32) << 11;
                    sf | op | imm | cond | rm << 16 | rn << 5 | rng.below(16) as u32
                }
                // CSEL, CSINC
                3 => sf | 0x1A80_0000 | (rng.below(2) as u32) << 10 | cond | regs,
                // RBIT, CLZ
                4 => sf | 0x5AC0_0000 | (rng.below(2) as u32) << 12 | rn << 5 | rd,
                // SBFM, BFM, UBFM
                5 | 6 => {
                    let op = [0x1300_0000u32, 0x3300_0000, 0x5300_0000][rng.below(3) as usize];
                    let n = if sf == 0 { 0 } else { 0x0040_0000 };
                    let pick = |rng: &mut Rng| {
                        let any = rng.below(bits) as u32;
                        [any, 0, 7, 8, 15, 16, 31][rng.below(7) as usize]
                    };
                    let (immr, imms) = (pick(&mut rng), pick(&mut rng));
                    sf | op | n | immr << 16 | imms << 10 | rn << 5 | rd
                }
                // ADD (shifted register), with LSL 0..3
                7 => sf | 0x0B00_0000 | (rng.below(4) as u32) << 10 | regs,
                // ADD, SUB (immediate)
                _ => {
                    let op = [0x1100_0000u32, 0x5100_0000][rng.below(2) as usize];
                    sf | op | (rng.below(4096) as u32) << 10 | rn << 5 | rd
                }
            }
        })
        .collect();
    let mut hosts = tiers();
    hosts.push(HostFeatures {
        gfni: false,
        fast_pext: false,
        ..HostFeatures::v3_host()
    });
    for host in hosts {
        for max_regs in [None, Some(1), Some(3)] {
            let mut options = with_host(Options::default(), host);
            if let Some(n) = max_regs {
                options.codegen.max_regs = n;
            }
            programs_from(options.clone(), 1500, &pool);
            run_sequences(options, 1500, |rng| pool[rng.below(pool.len() as u64) as usize]);
        }
    }
}

/// Every immediate of `SBFM`, `BFM` and `UBFM`, into another register and in place.
#[test]
fn every_bit_field() {
    let mut jit = Jit::new(Options::default()).unwrap();
    let input = Input::from_seed(0x6266_6d00);
    for (op, bits, n) in [
        (0x1300_0000u32, 32, 0),
        (0x3300_0000, 32, 0),
        (0x5300_0000, 32, 0),
        (0x9300_0000, 64, 0x0040_0000),
        (0xB300_0000, 64, 0x0040_0000),
        (0xD300_0000, 64, 0x0040_0000),
    ] {
        for immr in 0..bits {
            // Every `imms` in one region: into x2 from x1, then in place in another register.
            for in_place in [false, true] {
                for chunk in (0..bits).collect::<Vec<u32>>().chunks(8) {
                    let code: Vec<u32> = chunk
                        .iter()
                        .enumerate()
                        .map(|(i, &imms)| {
                            let rd = 2 + 3 * i as u32;
                            let rn = if in_place { rd } else { 1 };
                            op | n | immr << 16 | imms << 10 | rn << 5 | rd
                        })
                        .collect();
                    if let Outcome::Differs(how) = compare(&mut jit, &code, &input) {
                        panic!("{code:08x?}: {how}");
                    }
                }
            }
        }
    }
}

#[test]
fn multi_block_sequences_optimized() {
    multi_block_sequences(Options::default(), 2000);
}

#[test]
fn multi_block_sequences_unoptimized() {
    multi_block_sequences(
        Options {
            optimize: false,
            ..Options::default()
        },
        600,
    );
}

#[test]
fn generated_branch_encodings_decode() {
    let vectors = shipped_vectors();
    let pool: Vec<u32> = vectors
        .iter()
        .map(|v| v.insn)
        .filter(|&w| !luigi_a64::decode(w).ends_block())
        .collect();
    let mut rng = Rng(0x6272_616e);
    let mut cond = 0;
    for _ in 0..1000 {
        let code = random_program(&mut rng, &mut cond, &pool);
        for w in code {
            let insn = luigi_a64::decode(w);
            assert!(
                !matches!(insn, luigi_a64::Insn::Unsupported | luigi_a64::Insn::Undefined),
                "{w:08x} {insn:?}"
            );
        }
    }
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
    for host in tiers() {
        random_sequences(with_host(Options::default(), host), 3000);
    }
}

#[test]
fn random_sequences_unoptimized() {
    for host in tiers() {
        random_sequences(
            with_host(
                Options {
                    optimize: false,
                    ..Options::default()
                },
                host,
            ),
            1500,
        );
    }
}

#[test]
fn random_sequences_relocatable() {
    for host in tiers() {
        random_sequences(
            with_host(
                Options {
                    relocatable: true,
                    ..Options::default()
                },
                host,
            ),
            3000,
        );
    }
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
    for host in tiers() {
        random_sequences(
            with_host(
                Options {
                    codegen: Config {
                        max_regs: 2,
                        ..Config::default()
                    },
                    ..Options::default()
                },
                host,
            ),
            1500,
        );
    }
}

const D: u32 = 31;
const DN: u32 = D | 31 << 5;
const DNM: u32 = DN | 31 << 16;

/// Instructions with inline SSE code, and a few that read or write vector registers in other ways: (encoding, mask
/// of immediate and size bits to randomize, register fields).
const CRYPTO: [(u32, u32, u32); 139] = [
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
    // AdvSIMD two-register misc, across lanes, compares, multiply, pairwise, shifts and TBL/TBX.
    (0x0E20_B800, 0x6040_0000, DN),  // abs, neg (.8b/.4h)
    (0x0EA0_B800, 0x6000_0000, DN),  // abs, neg (.2s)
    (0x4EE0_B800, 0x2000_0000, DN),  // abs, neg (.2d)
    (0x0E21_4800, 0x6040_0000, DN),  // sqxtn, uqxtn (.8b/.4h)
    (0x0EA1_4800, 0x6000_0000, DN),  // sqxtn, uqxtn (.2s)
    (0x0E21_2800, 0x6040_0000, DN),  // xtn, sqxtun (.8b/.4h)
    (0x0EA1_2800, 0x6000_0000, DN),  // xtn, sqxtun (.2s)
    (0x0E20_2800, 0x6040_0000, DN),  // saddlp, uaddlp (.8b/.4h)
    (0x0EA0_2800, 0x6000_0000, DN),  // saddlp, uaddlp (.2s)
    (0x0E20_6800, 0x6040_0000, DN),  // sadalp, uadalp (.8b/.4h)
    (0x0EA0_6800, 0x6000_0000, DN),  // sadalp, uadalp (.2s)
    (0x2E21_3800, 0x4000_0000, DN),  // shll, shll2 (.8b)
    (0x2E61_3800, 0x4000_0000, DN),  // shll, shll2 (.4h)
    (0x2EA1_3800, 0x4000_0000, DN),  // shll, shll2 (.2s)
    (0x0E30_A800, 0x6040_0000, DN),  // smaxv, umaxv, sminv, uminv (.8b/.4h)
    (0x4EB0_A800, 0x2000_0000, DN),  // smaxv, umaxv, sminv, uminv (.4s)
    (0x0E31_B800, 0x4040_0000, DN),  // addv (.8b/.4h)
    (0x4EB1_B800, 0x0000_0000, DN),  // addv (.4s)
    (0x0E30_3800, 0x6040_0000, DN),  // saddlv, uaddlv (.8b/.4h)
    (0x4EB0_3800, 0x2000_0000, DN),  // saddlv, uaddlv (.4s)
    (0x0E20_3400, 0x6040_0000, DNM), // cmgt, cmhi (.8b/.4h)
    (0x0EA0_3400, 0x6000_0000, DNM), // cmgt, cmhi (.2s)
    (0x4EE0_3400, 0x2000_0000, DNM), // cmgt, cmhi (.2d)
    (0x0E20_3C00, 0x6040_0000, DNM), // cmge, cmhs (.8b/.4h)
    (0x0EA0_3C00, 0x6000_0000, DNM), // cmge, cmhs (.2s)
    (0x4EE0_3C00, 0x2000_0000, DNM), // cmge, cmhs (.2d)
    (0x0E20_8C00, 0x6040_0000, DNM), // cmeq, cmtst (.8b/.4h)
    (0x0EA0_8C00, 0x6000_0000, DNM), // cmeq, cmtst (.2s)
    (0x4EE0_8C00, 0x2000_0000, DNM), // cmeq, cmtst (.2d)
    (0x0E20_9C00, 0x4040_0000, DNM), // mul (.8b/.4h)
    (0x0EA0_9C00, 0x4000_0000, DNM), // mul (.2s)
    (0x2E20_9C00, 0x4000_0000, DNM), // pmul (.8b/.16b)
    (0x0E20_9400, 0x6040_0000, DNM), // mla, mls (.8b/.4h)
    (0x0EA0_9400, 0x6000_0000, DNM), // mla, mls (.2s)
    (0x0E20_A400, 0x6040_0000, DNM), // smaxp, umaxp (.8b/.4h)
    (0x0EA0_A400, 0x6000_0000, DNM), // smaxp, umaxp (.2s)
    (0x0E20_AC00, 0x6040_0000, DNM), // sminp, uminp (.8b/.4h)
    (0x0EA0_AC00, 0x6000_0000, DNM), // sminp, uminp (.2s)
    (0x0E20_4400, 0x6040_0000, DNM), // sshl, ushl (.8b/.4h)
    (0x0EA0_4400, 0x6000_0000, DNM), // sshl, ushl (.2s)
    (0x4EE0_4400, 0x2000_0000, DNM), // sshl, ushl (.2d)
    (0x0E00_2000, 0x4000_1000, DNM), // tbl, tbx (two registers)
    (0x0F08_0400, 0x4007_0000, DN),  // sshr (.8b, .16b)
    (0x0F10_0400, 0x400F_0000, DN),  // sshr (.4h, .8h)
    (0x0F20_0400, 0x401F_0000, DN),  // sshr (.2s, .4s)
    (0x4F40_0400, 0x003F_0000, DN),  // sshr (.2d)
    (0x2F08_1400, 0x4007_0000, DN),  // usra (.8b, .16b)
    (0x2F10_1400, 0x400F_0000, DN),  // usra (.4h, .8h)
    (0x2F20_1400, 0x401F_0000, DN),  // usra (.2s, .4s)
    (0x6F40_1400, 0x003F_0000, DN),  // usra (.2d)
    (0x0F08_1400, 0x4007_0000, DN),  // ssra (.8b, .16b)
    (0x0F10_1400, 0x400F_0000, DN),  // ssra (.4h, .8h)
    (0x0F20_1400, 0x401F_0000, DN),  // ssra (.2s, .4s)
    (0x4F40_1400, 0x003F_0000, DN),  // ssra (.2d)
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
    for host in tiers() {
        run_sequences(with_host(Options::default(), host), 10000, crypto_insn);
    }
}

#[test]
fn crypto_sequences_unoptimized() {
    for host in tiers() {
        run_sequences(
            with_host(
                Options {
                    optimize: false,
                    ..Options::default()
                },
                host,
            ),
            3000,
            crypto_insn,
        );
    }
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
