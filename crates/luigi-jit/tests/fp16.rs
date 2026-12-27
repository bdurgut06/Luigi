//! Inline half precision (FEAT_FP16) against the helpers (through the IR interpreter), `FPSR` included.

use iced_x86::{Decoder, DecoderOptions, Mnemonic};
use luigi_ir::{GuestState, interp};
use luigi_jit::{Context, Exit, FlatMemory, Jit, Options};
use luigi_testvec::SLOT;

/// Assembled with `llvm-mc -triple=aarch64 -mattr=+fullfp16`. Destination `V0`/`X0`, sources `V1`, `V2`, `V3`/`X1`.
const INSNS: &[(u32, &str)] = &[
    (0x1ee22820, "fadd h0, h1, h2"),
    (0x1ee23820, "fsub h0, h1, h2"),
    (0x1ee20820, "fmul h0, h1, h2"),
    (0x1ee21820, "fdiv h0, h1, h2"),
    (0x1ee28820, "fnmul h0, h1, h2"),
    (0x1ee24820, "fmax h0, h1, h2"),
    (0x1ee25820, "fmin h0, h1, h2"),
    (0x1ee26820, "fmaxnm h0, h1, h2"),
    (0x1ee27820, "fminnm h0, h1, h2"),
    (0x1ee1c020, "fsqrt h0, h1"),
    (0x1ee24020, "fcvt s0, h1"),
    (0x1ee2c020, "fcvt d0, h1"),
    (0x1e23c020, "fcvt h0, s1"),
    (0x1e63c020, "fcvt h0, d1"),
    (0x1fc20c20, "fmadd h0, h1, h2, h3"),
    (0x1fc28c20, "fmsub h0, h1, h2, h3"),
    (0x1fe20c20, "fnmadd h0, h1, h2, h3"),
    (0x1fe28c20, "fnmsub h0, h1, h2, h3"),
    (0x1ee22020, "fcmp h1, h2"),
    (0x1ee22030, "fcmpe h1, h2"),
    (0x1ee02028, "fcmp h1, #0.0"),
    (0x1ef80020, "fcvtzs w0, h1"),
    (0x9ef80020, "fcvtzs x0, h1"),
    (0x1ef90020, "fcvtzu w0, h1"),
    (0x9ef90020, "fcvtzu x0, h1"),
    (0x1ee20020, "scvtf h0, w1"),
    (0x9ee20020, "scvtf h0, x1"),
    (0x1ee30020, "ucvtf h0, w1"),
    (0x9ee30020, "ucvtf h0, x1"),
    (0x0e421420, "fadd v0.4h, v1.4h, v2.4h"),
    (0x0ec21420, "fsub v0.4h, v1.4h, v2.4h"),
    (0x2e421c20, "fmul v0.4h, v1.4h, v2.4h"),
    (0x2e423c20, "fdiv v0.4h, v1.4h, v2.4h"),
    (0x0e423420, "fmax v0.4h, v1.4h, v2.4h"),
    (0x0ec23420, "fmin v0.4h, v1.4h, v2.4h"),
    (0x0e420420, "fmaxnm v0.4h, v1.4h, v2.4h"),
    (0x0ec20420, "fminnm v0.4h, v1.4h, v2.4h"),
    (0x0e420c20, "fmla v0.4h, v1.4h, v2.4h"),
    (0x0ec20c20, "fmls v0.4h, v1.4h, v2.4h"),
    (0x0e422420, "fcmeq v0.4h, v1.4h, v2.4h"),
    (0x2e422420, "fcmge v0.4h, v1.4h, v2.4h"),
    (0x2ec22420, "fcmgt v0.4h, v1.4h, v2.4h"),
    (0x2e422c20, "facge v0.4h, v1.4h, v2.4h"),
    (0x2ec22c20, "facgt v0.4h, v1.4h, v2.4h"),
    (0x0ef8d820, "fcmeq v0.4h, v1.4h, #0.0"),
    (0x2ef8c820, "fcmge v0.4h, v1.4h, #0.0"),
    (0x0ef8c820, "fcmgt v0.4h, v1.4h, #0.0"),
    (0x2ef8d820, "fcmle v0.4h, v1.4h, #0.0"),
    (0x0ef8e820, "fcmlt v0.4h, v1.4h, #0.0"),
    (0x2ef9f820, "fsqrt v0.4h, v1.4h"),
    (0x0ef8f820, "fabs v0.4h, v1.4h"),
    (0x2ef8f820, "fneg v0.4h, v1.4h"),
    (0x0e79d820, "scvtf v0.4h, v1.4h"),
    (0x2e79d820, "ucvtf v0.4h, v1.4h"),
    (0x0ef9b820, "fcvtzs v0.4h, v1.4h"),
    (0x2ef9b820, "fcvtzu v0.4h, v1.4h"),
    (0x0e217820, "fcvtl v0.4s, v1.4h"),
    (0x4e217820, "fcvtl2 v0.4s, v1.8h"),
    (0x0e216820, "fcvtn v0.4h, v1.4s"),
    (0x4e216820, "fcvtn2 v0.8h, v1.4s"),
    (0x0f029020, "fmul v0.4h, v1.4h, v2.h[0]"),
    (0x0f129820, "fmul v0.4h, v1.4h, v2.h[5]"),
    (0x0f321020, "fmla v0.4h, v1.4h, v2.h[3]"),
    (0x0f321820, "fmla v0.4h, v1.4h, v2.h[7]"),
    (0x0f225820, "fmls v0.4h, v1.4h, v2.h[6]"),
    (0x0e401400, "fadd v0.4h, v0.4h, v0.4h"),
    (0x0e400c00, "fmla v0.4h, v0.4h, v0.4h"),
    (0x0f125021, "fmls v1.4h, v1.4h, v2.h[1]"),
    (0x4e421420, "fadd v0.8h, v1.8h, v2.8h"),
    (0x4ec21420, "fsub v0.8h, v1.8h, v2.8h"),
    (0x6e421c20, "fmul v0.8h, v1.8h, v2.8h"),
    (0x6e423c20, "fdiv v0.8h, v1.8h, v2.8h"),
    (0x4e423420, "fmax v0.8h, v1.8h, v2.8h"),
    (0x4ec23420, "fmin v0.8h, v1.8h, v2.8h"),
    (0x4e420420, "fmaxnm v0.8h, v1.8h, v2.8h"),
    (0x4ec20420, "fminnm v0.8h, v1.8h, v2.8h"),
    (0x4e420c20, "fmla v0.8h, v1.8h, v2.8h"),
    (0x4ec20c20, "fmls v0.8h, v1.8h, v2.8h"),
    (0x4e422420, "fcmeq v0.8h, v1.8h, v2.8h"),
    (0x6e422420, "fcmge v0.8h, v1.8h, v2.8h"),
    (0x6ec22420, "fcmgt v0.8h, v1.8h, v2.8h"),
    (0x6e422c20, "facge v0.8h, v1.8h, v2.8h"),
    (0x6ec22c20, "facgt v0.8h, v1.8h, v2.8h"),
    (0x4ef8d820, "fcmeq v0.8h, v1.8h, #0.0"),
    (0x6ef8c820, "fcmge v0.8h, v1.8h, #0.0"),
    (0x4ef8c820, "fcmgt v0.8h, v1.8h, #0.0"),
    (0x6ef8d820, "fcmle v0.8h, v1.8h, #0.0"),
    (0x4ef8e820, "fcmlt v0.8h, v1.8h, #0.0"),
    (0x6ef9f820, "fsqrt v0.8h, v1.8h"),
    (0x4ef8f820, "fabs v0.8h, v1.8h"),
    (0x6ef8f820, "fneg v0.8h, v1.8h"),
    (0x4e79d820, "scvtf v0.8h, v1.8h"),
    (0x6e79d820, "ucvtf v0.8h, v1.8h"),
    (0x4ef9b820, "fcvtzs v0.8h, v1.8h"),
    (0x6ef9b820, "fcvtzu v0.8h, v1.8h"),
    (0x4f029020, "fmul v0.8h, v1.8h, v2.h[0]"),
    (0x4f129820, "fmul v0.8h, v1.8h, v2.h[5]"),
    (0x4f321020, "fmla v0.8h, v1.8h, v2.h[3]"),
    (0x4f321820, "fmla v0.8h, v1.8h, v2.h[7]"),
    (0x4f225820, "fmls v0.8h, v1.8h, v2.h[6]"),
    (0x4e401400, "fadd v0.8h, v0.8h, v0.8h"),
    (0x4e400c00, "fmla v0.8h, v0.8h, v0.8h"),
    (0x4f125021, "fmls v1.8h, v1.8h, v2.h[1]"),
];

struct Harness {
    jit: Jit,
    mem: FlatMemory,
    region: luigi_ir::Region,
    name: &'static str,
}

impl Harness {
    fn new((word, name): (u32, &'static str)) -> Harness {
        let options = Options {
            max_insns: 1,
            ..Options::default()
        };
        let jit = Jit::new(options).unwrap();
        let mem = FlatMemory::new().unwrap();
        mem.write_bytes(SLOT, &word.to_le_bytes());
        let region = luigi_a64::lift_block(SLOT, 1, &mut |pc| mem.fetch(pc));
        Harness { jit, mem, region, name }
    }

    /// Runs the instruction both ways from the registers given, and compares all the state.
    fn check(&mut self, vregs: [[u64; 2]; 4], x1: u64) {
        let mut input = luigi_testvec::Input::from_seed(0);
        input.fpcr = 0;
        input.fpsr = 0;
        input.nzcv = 0;
        input.regs = [0; 32];
        input.vregs[..4].copy_from_slice(&vregs);
        input.regs[1] = x1;
        let mut want: GuestState = input.guest_state();
        match interp::run(&self.region, &mut want, &mut &self.mem) {
            interp::Exit::Jump { .. } => {}
            other => panic!("{}: interpreter exit {other:?}", self.name),
        }
        let mut ctx = Context::from_state(&input.guest_state());
        match self.jit.run_once(&mut ctx, &self.mem) {
            Ok(Exit::Direct | Exit::Indirect) => {}
            other => panic!("{}: jit exit {other:?}", self.name),
        }
        let got = ctx.to_state();
        let what = || format!("{}: v0-v3 {vregs:x?} x1 {x1:#x}", self.name);
        assert_eq!(got.vregs, want.vregs, "vregs, {}", what());
        assert_eq!(got.fpsr, want.fpsr, "fpsr, {}", what());
        assert_eq!(got.flags(), want.flags(), "flags, {}", what());
        assert_eq!(got.regs, want.regs, "regs, {}", what());
    }
}

const SPECIAL: [u16; 28] = [
    0x0000, 0x8000, 0x3C00, 0xBC00, 0x0001, 0x8001, 0x03FF, 0x0400, 0x8400, 0x0401, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00,
    0x7E00, 0xFE01, 0x7C01, 0xFD55, 0x3800, 0x3E00, 0x4100, 0x0200, 0x1400, 0x1000, 0x7800, 0x6800, 0x3BFF, 0x3C01,
];

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A half value; NaNs only if `nan`, so that most vectors stay on the inline path.
    fn half(&mut self, nan: bool) -> u16 {
        loop {
            let r = self.next();
            let bits = (r >> 16) as u16;
            let v = match r % 8 {
                0 => SPECIAL[(r >> 8) as usize % SPECIAL.len()],
                // Around the underflow boundary.
                1 => bits & 0x87FF,
                // Around one, where operands cancel and tie.
                2 => 0x3C00 | (bits & 0x83FF),
                _ => bits,
            };
            if nan || v & 0x7FFF <= 0x7C00 {
                return v;
            }
        }
    }

    /// A single or double near a half value: exact, a tie or one unit off a tie, or anything.
    fn near_half(&mut self, double: bool) -> u64 {
        let h = self.half(true);
        let r = self.next();
        let (frac_bits, bias) = if double { (52, 1023) } else { (23, 127) };
        if r.is_multiple_of(4) {
            return self.next();
        }
        let sign = u64::from(h >> 15) << if double { 63 } else { 31 };
        let exp = i64::from(h >> 10 & 31);
        let frac = u64::from(h & 0x3FF);
        let biased = match exp {
            31 => (1 << if double { 11 } else { 8 }) - 1,
            // Halves below the normal range, and far below the smallest one.
            0 => bias - 15 - (r >> 8) as i64 % 14,
            _ => exp - 15 + bias,
        };
        let tail = match (r >> 16) % 6 {
            0 => 0,
            1 => 1 << (frac_bits - 11),
            2 => (1 << (frac_bits - 11)) - 1,
            3 => (1 << (frac_bits - 11)) + 1,
            4 => (1 << (frac_bits - 10)) - 1,
            _ => r >> 30 & ((1 << (frac_bits - 10)) - 1),
        };
        sign | (biased as u64) << frac_bits | (frac << (frac_bits - 10)) | tail
    }

    fn halves(&mut self, nan: bool) -> [u64; 2] {
        let mut v = [0u64; 2];
        for (i, lane) in (0..8).map(|i| (i, self.half(nan))) {
            v[i / 4] |= u64::from(lane) << (i % 4 * 16);
        }
        v
    }

    fn register(&mut self, nan: bool) -> [u64; 2] {
        match self.next() % 6 {
            0 => [
                self.near_half(false) | self.near_half(false) << 32,
                self.near_half(false) | self.near_half(false) << 32,
            ],
            1 => [self.near_half(true), self.near_half(true)],
            // The same value in every lane: the flags are then those of one operation.
            2 => {
                let h = u64::from(self.half(nan)) * 0x0001_0001_0001_0001;
                [h, h]
            }
            _ => self.halves(nan),
        }
    }

    fn integer(&mut self) -> u64 {
        let r = self.next();
        match r % 4 {
            0 => r >> 32 & 0x1_FFFF,
            1 => (r >> 32 & 0x1_FFFF).wrapping_neg(),
            2 => r >> (r % 61),
            _ => r,
        }
    }
}

fn random(iterations: usize, seed: u64) {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    std::thread::scope(|scope| {
        for t in 0..threads {
            scope.spawn(move || {
                for (i, &insn) in INSNS.iter().enumerate().skip(t).step_by(threads) {
                    let mut h = Harness::new(insn);
                    let mut rng = Rng(seed + i as u64 * 0x9E37_79B9 + 1);
                    for round in 0..iterations {
                        let nan = round % 8 == 0;
                        let v = [
                            rng.register(nan),
                            rng.register(nan),
                            rng.register(nan),
                            rng.register(nan),
                        ];
                        h.check(v, rng.integer());
                    }
                }
            });
        }
    });
}

#[test]
fn random_operands() {
    random(1500, 0x0123_4567);
}

/// The comparisons above also pass when every instruction calls its helper, so look for the F16C conversions.
#[test]
fn inline_code_is_emitted() {
    let mem = FlatMemory::new().unwrap();
    for &(word, name) in INSNS {
        if name.starts_with("fabs") || name.starts_with("fneg") {
            continue;
        }
        mem.write_bytes(SLOT, &word.to_le_bytes());
        let mut region = luigi_a64::lift_block(SLOT, 1, &mut |pc| mem.fetch(pc));
        luigi_opt::optimize(&mut region);
        let code = luigi_x86::compile(&region, &luigi_x86::Config::default()).unwrap().code;
        let mut decoder = Decoder::new(64, &code, DecoderOptions::NONE);
        let mut inline = false;
        while decoder.can_decode() {
            inline |= matches!(decoder.decode().mnemonic(), Mnemonic::Vcvtph2ps | Mnemonic::Vcvtps2ph);
        }
        assert!(inline, "{name} calls its helper");
    }
}

/// `cargo test --release -p luigi-jit --test fp16 -- --ignored`
#[test]
#[ignore = "long"]
fn many_random_operands() {
    random(2_000_000, 0x7654_3210);
}

fn named(name: &str) -> Harness {
    Harness::new(*INSNS.iter().find(|i| i.1 == name).expect("listed"))
}

/// Puts `h` in every lane, with other bits above a scalar.
fn splat(h: u16) -> [u64; 2] {
    let v = u64::from(h) * 0x0001_0001_0001_0001;
    [v, v]
}

#[test]
fn every_half_in_unary_operations() {
    let names = [
        "fsqrt h0, h1",
        "fcvt s0, h1",
        "fcvt d0, h1",
        "fcvtzs w0, h1",
        "fcvtzs x0, h1",
        "fcvtzu w0, h1",
        "fcvtzu x0, h1",
        "fsqrt v0.8h, v1.8h",
        "fcvtzs v0.8h, v1.8h",
        "fcvtzu v0.8h, v1.8h",
        "scvtf v0.8h, v1.8h",
        "ucvtf v0.8h, v1.8h",
    ];
    for name in names {
        let mut h = named(name);
        for x in 0..=u16::MAX {
            h.check([splat(0), splat(x), splat(0), splat(0)], 0);
        }
    }
}

/// Every exponent with the fractions that matter for rounding.
fn dense() -> Vec<u16> {
    let mut v = Vec::new();
    for sign in [0, 0x8000] {
        for exp in 0..32 {
            for frac in [0, 1, 0x200, 0x3FF] {
                v.push(sign | exp << 10 | frac);
            }
        }
    }
    v
}

#[test]
fn dense_pairs() {
    let names = [
        "fadd h0, h1, h2",
        "fsub h0, h1, h2",
        "fmul h0, h1, h2",
        "fdiv h0, h1, h2",
    ];
    let values = dense();
    for name in names {
        let mut h = named(name);
        for &a in &values {
            for &b in &values {
                h.check([splat(0), splat(a), splat(b), splat(0)], 0);
            }
        }
    }
}

/// Fused results at and next to a rounding tie, which a sum in single precision would get wrong.
#[test]
fn fma_ties() {
    let mut h = named("fmadd h0, h1, h2, h3");
    let values = dense();
    let mut rng = Rng(99);
    for &n in &values {
        for &m in &values {
            // An addend that is tiny against the product, and one that is large.
            for a in [
                0x0001,
                0x8001,
                0x0400,
                0x7BFF,
                values[rng.next() as usize % values.len()],
            ] {
                h.check([splat(0), splat(n), splat(m), splat(a)], 0);
            }
        }
    }
}
