//! Inline scalar and AdvSIMD FP against the helpers (through the IR interpreter).

use luigi_ir::interp;
use luigi_ir::{ExceptionKind, GuestState};
use luigi_jit::{Context, Exit, FlatMemory, Jit, Options};
use luigi_testvec::{CODE_BASE, SLOT};
use luigi_x86::HostFeatures;

const FPCR_DN: u32 = 1 << 25;
const FPCR_FZ: u32 = 1 << 24;
const BRK: u32 = 0xd420_0000;
const MRS_X0_FPSR: u32 = 0xd53b_4420;
const MSR_FPSR_X1: u32 = 0xd51b_4421;
const MSR_FPCR_X1: u32 = 0xd51b_4401;

const F32_SPECIAL: [u32; 24] = [
    0x0000_0000,
    0x8000_0000,
    0x3f80_0000,
    0xbf80_0000,
    0x0000_0001,
    0x007f_ffff,
    0x0080_0000,
    0x8080_0000,
    0x7f7f_ffff,
    0xff7f_ffff,
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_0000,
    0x7fc1_2345,
    0xffc0_0001,
    0x7f80_0001,
    0xff80_0002,
    0x3f00_0000,
    0x3fc0_0000,
    0x4020_0000,
    0x4f00_0000,
    0xcf00_0000,
    0x4f80_0000,
    0x5f80_0000,
];

const F64_SPECIAL: [u64; 26] = [
    0x0000_0000_0000_0000,
    0x8000_0000_0000_0000,
    0x3ff0_0000_0000_0000,
    0xbff0_0000_0000_0000,
    0x0000_0000_0000_0001,
    0x000f_ffff_ffff_ffff,
    0x0010_0000_0000_0000,
    0x8010_0000_0000_0000,
    0x7fef_ffff_ffff_ffff,
    0xffef_ffff_ffff_ffff,
    0x7ff0_0000_0000_0000,
    0xfff0_0000_0000_0000,
    0x7ff8_0000_0000_0000,
    0x7ff8_1234_5678_9abc,
    0xfff8_0000_0000_0001,
    0x7ff0_0000_0000_0001,
    0xfff0_0000_0000_0002,
    0x3fe0_0000_0000_0000,
    0x3ff8_0000_0000_0000,
    0x4004_0000_0000_0000,
    0x41e0_0000_0000_0000,
    0xc1e0_0000_0000_0000,
    0x41f0_0000_0000_0000,
    0x43e0_0000_0000_0000,
    0xc3e0_0000_0000_0000,
    0x43f0_0000_0000_0000,
];

const INT_SPECIAL: [u64; 16] = [
    0,
    1,
    u64::MAX,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_ffff,
    0x1_0000_0000,
    0x1_0000_0001,
    0x7fff_ffff_ffff_ffff,
    0x8000_0000_0000_0000,
    0x8000_0000_0000_0001,
    0xffff_fffe_0000_0000,
    0x0000_0000_8000_0000,
    0x0000_0000_ffff_ffff,
    0x0000_0001_0000_0000,
    0x001f_ffff_ffff_ffff,
];

fn fpcrs() -> Vec<u32> {
    vec![
        0,
        FPCR_DN,
        FPCR_FZ,
        1 << 22,
        2 << 22,
        3 << 22,
        FPCR_DN | FPCR_FZ | (2 << 22),
    ]
}

fn apply_u32(bits: u32) -> u64 {
    bits as u64
}

fn apply_u64(bits: u64) -> u64 {
    bits
}

struct Harness {
    jit: Jit,
    mem: FlatMemory,
    word: u32,
    region: Option<luigi_ir::Region>,
}

impl Harness {
    fn new() -> Harness {
        Harness::with_host(HostFeatures::detect())
    }

    fn with_host(host: HostFeatures) -> Harness {
        let mut options = Options {
            max_insns: 1,
            ..Options::default()
        };
        options.codegen.host = host;
        Harness {
            jit: Jit::new(options).unwrap(),
            mem: FlatMemory::new().unwrap(),
            word: 0,
            region: None,
        }
    }

    fn set_insn(&mut self, word: u32) {
        if self.word == word && self.region.is_some() {
            return;
        }
        self.word = word;
        self.mem.write_bytes(SLOT, &word.to_le_bytes());
        self.jit.flush();
        let mem = &self.mem;
        let region = luigi_a64::lift_block(SLOT, 1, &mut |pc| mem.fetch(pc));
        self.region = Some(region);
    }

    fn check(&mut self, input: &luigi_testvec::Input) {
        let region = self.region.as_ref().unwrap();
        let mut want: GuestState = input.guest_state();
        match interp::run(region, &mut want, &mut &self.mem) {
            interp::Exit::Jump { .. } => {}
            other => panic!("interpreter exit {other:?}"),
        }
        let mut ctx = Context::from_state(&input.guest_state());
        match self.jit.run_once(&mut ctx, &self.mem) {
            Ok(Exit::Direct | Exit::Indirect) => {}
            other => panic!("jit exit {other:?} for {:#x}", self.word),
        }
        let got = ctx.to_state();
        assert_eq!(got.regs, want.regs, "regs insn {:#x} fpcr {:#x}", self.word, input.fpcr);
        assert_eq!(
            got.vregs, want.vregs,
            "vregs insn {:#x} fpcr {:#x} state {:?}",
            self.word, input.fpcr, input.vregs
        );
        assert_eq!(
            got.flags(),
            want.flags(),
            "flags insn {:#x} fpcr {:#x}",
            self.word,
            input.fpcr
        );
        assert_eq!(got.fpsr, want.fpsr, "fpsr insn {:#x} fpcr {:#x}", self.word, input.fpcr);
        assert_eq!(got.fpcr, want.fpcr, "fpcr insn {:#x}", self.word);
        assert_eq!(got.pc, want.pc, "pc insn {:#x}", self.word);
    }
}

fn base_input(fpcr: u32, fpsr: u32, nzcv: u8) -> luigi_testvec::Input {
    let mut input = luigi_testvec::Input::from_seed(0x1234_5678_9abc_def0);
    input.fpcr = fpcr;
    input.fpsr = fpsr;
    input.nzcv = nzcv;
    input.regs = [0; 32];
    input
}

fn scalar_vregs32(a: u32, b: u32, c: u32, ra: u32) -> [[u64; 2]; 32] {
    let mut v = [[0xdead_beef_cafe_babeu64, 0x1111_2222_3333_4444u64]; 32];
    v[1] = [a as u64 | 0x5555_0000_0000_0000, 0x1234];
    v[2] = [b as u64 | 0x6666_0000_0000_0000, 0x5678];
    v[3] = [c as u64 | 0x7777_0000_0000_0000, 0x9abc];
    v[4] = [ra as u64 | 0x8888_0000_0000_0000, 0xdef0];
    v
}

fn scalar_vregs64(a: u64, b: u64, c: u64, ra: u64) -> [[u64; 2]; 32] {
    let mut v = [[0xdead_beef_cafe_babeu64, 0x1111_2222_3333_4444u64]; 32];
    v[1] = [a, 0x1234_5678_9abc_def0];
    v[2] = [b, 0x0fed_cba9_8765_4321];
    v[3] = [c, 0xa5a5_5a5a_1234_5678];
    v[4] = [ra, 0xffff_ffff_ffff_ffff];
    v
}

fn vector_vregs32(seed: usize) -> [[u64; 2]; 32] {
    let mut v = [[0x0102_0304_0506_0708u64, 0x090a_0b0c_0d0e_0f10u64]; 32];
    for reg in 1..=4 {
        let mut lanes = [0u32; 4];
        for (i, lane) in lanes.iter_mut().enumerate() {
            *lane = F32_SPECIAL[(seed + reg * 7 + i * 5) % F32_SPECIAL.len()];
        }
        v[reg][0] = lanes[0] as u64 | (lanes[1] as u64) << 32;
        v[reg][1] = lanes[2] as u64 | (lanes[3] as u64) << 32;
    }
    v
}

fn vector_vregs64(seed: usize) -> [[u64; 2]; 32] {
    let mut v = [[0x0102_0304_0506_0708u64, 0x090a_0b0c_0d0e_0f10u64]; 32];
    for reg in 1..=4 {
        let a = F64_SPECIAL[(seed + reg * 5) % F64_SPECIAL.len()];
        let b = F64_SPECIAL[(seed + reg * 11 + 3) % F64_SPECIAL.len()];
        v[reg] = [a, b];
    }
    v
}

fn vector_int_vregs32(seed: usize) -> [[u64; 2]; 32] {
    let mut v = vector_vregs32(seed);
    for reg in 1..=4 {
        let a = INT_SPECIAL[(seed + reg * 3) % INT_SPECIAL.len()] as u32;
        let b = INT_SPECIAL[(seed + reg * 3 + 1) % INT_SPECIAL.len()] as u32;
        let c = INT_SPECIAL[(seed + reg * 3 + 2) % INT_SPECIAL.len()] as u32;
        let d = INT_SPECIAL[(seed + reg * 3 + 3) % INT_SPECIAL.len()] as u32;
        v[reg][0] = a as u64 | (b as u64) << 32;
        v[reg][1] = c as u64 | (d as u64) << 32;
    }
    v
}

fn vector_int_vregs64(seed: usize) -> [[u64; 2]; 32] {
    let mut v = vector_vregs64(seed);
    for reg in 1..=4 {
        v[reg][0] = INT_SPECIAL[(seed + reg * 5) % INT_SPECIAL.len()];
        v[reg][1] = INT_SPECIAL[(seed + reg * 7 + 2) % INT_SPECIAL.len()];
    }
    v
}

#[test]
fn scalar_binary_ops() {
    let mut h = Harness::new();
    let ops32 = [
        0x1e22_2820u32, // fadd s
        0x1e22_3820,    // fsub s
        0x1e22_0820,    // fmul s
        0x1e22_1820,    // fdiv s
        0x1e22_8820,    // fnmul s
        0x1e22_4820,    // fmax s
        0x1e22_5820,    // fmin s
        0x1e22_6820,    // fmaxnm s
        0x1e22_7820,    // fminnm s
    ];
    let ops64 = [
        0x1e62_2820u32, // fadd d
        0x1e62_3820,
        0x1e62_0820,
        0x1e62_1820,
        0x1e62_8820,
        0x1e62_4820,
        0x1e62_5820,
        0x1e62_6820,
        0x1e62_7820,
    ];
    for fpcr in fpcrs() {
        for &word in &ops32 {
            h.set_insn(word);
            for &a in &F32_SPECIAL {
                for &b in &F32_SPECIAL {
                    let mut input = base_input(fpcr, 0, 5);
                    input.vregs = scalar_vregs32(a, b, 0, 0);
                    h.check(&input);
                }
            }
        }
        for &word in &ops64 {
            h.set_insn(word);
            for (i, &a) in F64_SPECIAL.iter().enumerate() {
                for &b in &F64_SPECIAL {
                    let mut input = base_input(fpcr, 0, 5);
                    input.vregs = scalar_vregs64(a, b, 0, 0);
                    let _ = i;
                    h.check(&input);
                }
            }
        }
    }
}

#[test]
fn scalar_unary_and_conversions() {
    let mut h = Harness::new();
    let ops_s = [
        0x1e21_c020u32, // fsqrt s
        0x1e24_4020,    // frintn s
        0x1e24_c020,    // frintp s
        0x1e25_4020,    // frintm s
        0x1e25_c020,    // frintz s
        0x1e26_4020,    // frinta s
        0x1e27_4020,    // frintx s
        0x1e27_c020,    // frinti s
        0x1e22_c020,    // fcvt d0, s1
        0x1e20_c020,    // fabs s
        0x1e21_4020,    // fneg s
        0x1e20_4020,    // fmov s1
    ];
    let ops_d = [
        0x1e61_c020u32, // fsqrt d
        0x1e64_4020,
        0x1e64_c020,
        0x1e65_4020,
        0x1e65_c020,
        0x1e66_4020,
        0x1e67_4020,
        0x1e67_c020,
        0x1e62_4020, // fcvt s0, d1
        0x1e60_c020,
        0x1e61_4020,
        0x1e60_4020,
    ];
    for fpcr in fpcrs() {
        for &word in &ops_s {
            h.set_insn(word);
            for &a in &F32_SPECIAL {
                let mut input = base_input(fpcr, 0, 3);
                input.vregs = scalar_vregs32(a, 0, 0, 0);
                h.check(&input);
            }
        }
        for &word in &ops_d {
            h.set_insn(word);
            for &a in &F64_SPECIAL {
                let mut input = base_input(fpcr, 0, 3);
                input.vregs = scalar_vregs64(a, 0, 0, 0);
                h.check(&input);
            }
        }
    }
}

#[test]
fn scalar_fma() {
    let mut h = Harness::new();
    let ops32 = [0x1f02_0c20u32, 0x1f02_8c20, 0x1f22_0c20, 0x1f22_8c20];
    let ops64 = [0x1f42_0c20u32, 0x1f42_8c20, 0x1f62_0c20, 0x1f62_8c20];
    for fpcr in fpcrs() {
        for &word in &ops32 {
            h.set_insn(word);
            for i in 0..F32_SPECIAL.len() {
                let a = F32_SPECIAL[i];
                let b = F32_SPECIAL[(i * 5 + 1) % F32_SPECIAL.len()];
                let c = F32_SPECIAL[(i * 7 + 2) % F32_SPECIAL.len()];
                let ra = F32_SPECIAL[(i * 11 + 3) % F32_SPECIAL.len()];
                let mut input = base_input(fpcr, 0, 1);
                input.vregs = scalar_vregs32(a, b, c, ra);
                h.check(&input);
            }
        }
        for &word in &ops64 {
            h.set_insn(word);
            for i in 0..F64_SPECIAL.len() {
                let a = F64_SPECIAL[i];
                let b = F64_SPECIAL[(i * 5 + 1) % F64_SPECIAL.len()];
                let c = F64_SPECIAL[(i * 7 + 2) % F64_SPECIAL.len()];
                let ra = F64_SPECIAL[(i * 11 + 3) % F64_SPECIAL.len()];
                let mut input = base_input(fpcr, 0, 1);
                input.vregs = scalar_vregs64(a, b, c, ra);
                h.check(&input);
            }
        }
    }
}

#[test]
fn scalar_compare_and_select() {
    let mut h = Harness::new();
    let ops32 = [
        0x1e22_2020u32, // fcmp s1, s2
        0x1e22_2030,    // fcmpe s1, s2
        0x1e20_2028,    // fcmp s1, #0
        0x1e22_cc20,    // fcsel s0, s1, s2, gt
    ];
    let ops64 = [0x1e62_2020u32, 0x1e62_2030, 0x1e60_2028, 0x1e62_1c20];
    for fpcr in fpcrs() {
        for &word in &ops32 {
            h.set_insn(word);
            for (i, &a) in F32_SPECIAL.iter().enumerate() {
                for (j, &b) in F32_SPECIAL.iter().enumerate() {
                    let mut input = base_input(fpcr, 0, (i + j) as u8 & 0xf);
                    input.vregs = scalar_vregs32(a, b, 0, 0);
                    h.check(&input);
                }
            }
        }
        for &word in &ops64 {
            h.set_insn(word);
            for (i, &a) in F64_SPECIAL.iter().enumerate() {
                for (j, &b) in F64_SPECIAL.iter().enumerate() {
                    let mut input = base_input(fpcr, 0, (i + j) as u8 & 0xf);
                    input.vregs = scalar_vregs64(a, b, 0, 0);
                    h.check(&input);
                }
            }
        }
    }
}

#[test]
fn scalar_int_conversions() {
    let mut h = Harness::new();
    let to_int = [
        0x1e38_0020u32, // fcvtzs w0, s1
        0x9e78_0020,    // fcvtzs x0, d1
        0x1e79_0020,    // fcvtzu w0, d1
        0x9e39_0020,    // fcvtzu x0, s1
    ];
    let from_int = [
        0x1e22_0020u32, // scvtf s0, w1
        0x9e62_0020,    // scvtf d0, x1
        0x1e23_0020,    // ucvtf s0, w1
        0x9e63_0020,    // ucvtf d0, x1
    ];
    for fpcr in fpcrs() {
        for &word in &to_int {
            h.set_insn(word);
            for (i, &a) in F64_SPECIAL.iter().enumerate() {
                let mut input = base_input(fpcr, 0x10, 2);
                input.vregs = scalar_vregs64(a, 0, 0, 0);
                // Also try the single-precision value in the low half.
                input.vregs[1][0] = F32_SPECIAL[i % F32_SPECIAL.len()] as u64;
                h.check(&input);
            }
        }
        for &word in &from_int {
            h.set_insn(word);
            for &a in &INT_SPECIAL {
                let mut input = base_input(fpcr, 0, 2);
                input.regs[1] = a;
                h.check(&input);
            }
        }
    }
}

#[test]
fn vector_binary_ops() {
    let mut h = Harness::new();
    // FADD/FSUB/FMUL/FDIV/FMLA/FMLS in 4S, 2D, and 2S forms.
    let ops32 = [
        0x4e22_d420u32, // fadd v0.4s
        0x0e22_d420u32, // fadd v0.2s
        0x4ea2_d420u32, // fsub v0.4s
        0x0ea2_d420u32, // fsub v0.2s
        0x6e22_dc20u32, // fmul v0.4s
        0x2e22_dc20u32, // fmul v0.2s
        0x6e22_fc20u32, // fdiv v0.4s
        0x2e22_fc20u32, // fdiv v0.2s
        0x4e22_cc20u32, // fmla v0.4s
        0x0e22_cc20u32, // fmla v0.2s
        0x4ea2_cc20u32, // fmls v0.4s
        0x0ea2_cc20u32, // fmls v0.2s
        0x4ea0_f820u32, // fabs v0.4s
        0x0ea0_f820u32, // fabs v0.2s
        0x6ea0_f820u32, // fneg v0.4s
        0x2ea0_f820u32, // fneg v0.2s
        0x4e22_e420u32, // fcmeq v0.4s
        0x0e22_e420u32, // fcmeq v0.2s
        0x6e22_e420u32, // fcmge v0.4s
        0x2e22_e420u32, // fcmge v0.2s
        0x6ea2_e420u32, // fcmgt v0.4s
        0x2ea2_e420u32, // fcmgt v0.2s
        0x6e22_ec20u32, // facge v0.4s
        0x2e22_ec20u32, // facge v0.2s
        0x6ea2_ec20u32, // facgt v0.4s
        0x2ea2_ec20u32, // facgt v0.2s
        0x4e21_2820u32, // fcvtns v0.4s (not inlined)
        0x4e22_c420u32, // fmaxnm v0.4s
        0x0e22_c420u32, // fmaxnm v0.2s
        0x4ea2_c420u32, // fminnm v0.4s
        0x0ea2_c420u32, // fminnm v0.2s
        0x4e22_f420u32, // fmax v0.4s
        0x0e22_f420u32, // fmax v0.2s
        0x4ea2_f420u32, // fmin v0.4s
        0x0ea2_f420u32, // fmin v0.2s
    ];
    let ops64 = [
        0x4ee2_d420u32, // fsub v0.2d
        0x6e62_dc20u32, // fmul v0.2d
        0x6e62_fc20u32, // fdiv v0.2d
        0x4e62_cc20u32, // fmla v0.2d
        0x4ee2_cc20u32, // fmls v0.2d
        0x4ee0_f820u32, // fabs v0.2d
        0x6ee0_f820u32, // fneg v0.2d
        0x4e62_e420u32, // fcmeq v0.2d
        0x6e62_e420u32, // fcmge v0.2d
        0x6ee2_e420u32, // fcmgt v0.2d
        0x4e62_c420u32, // fmaxnm v0.2d
        0x4ee2_c420u32, // fminnm v0.2d
        0x4e62_f420u32, // fmax v0.2d
        0x4ee2_f420u32, // fmin v0.2d
    ];
    for fpcr in fpcrs() {
        for &word in &ops32 {
            h.set_insn(word);
            for seed in 0..20 {
                let mut input = base_input(fpcr, 0, 7);
                input.vregs = vector_vregs32(seed);
                h.check(&input);
            }
        }
        for &word in &ops64 {
            h.set_insn(word);
            for seed in 0..20 {
                let mut input = base_input(fpcr, 0, 7);
                input.vregs = vector_vregs64(seed);
                h.check(&input);
            }
        }
    }
}

#[test]
fn vector_conversions_and_zero_compare() {
    let mut h = Harness::new();
    let conv32 = [
        0x4ea1_b820u32, // fcvtzs v0.4s, v1.4s
        0x0ea1_b820u32, // fcvtzs v0.2s
        0x6ea1_b820u32, // fcvtzu v0.4s, v1.4s
        0x2ea1_b820u32, // fcvtzu v0.2s
        0x4e21_d820u32, // scvtf v0.4s, v1.4s
        0x0e21_d820u32, // scvtf v0.2s
        0x6e21_d820u32, // ucvtf v0.4s, v1.4s
        0x2e21_d820u32, // ucvtf v0.2s
        0x6ea0_c820u32, // fcmge v0.4s, v1.4s, #0
        0x2ea0_c820u32, // fcmge v0.2s, v1.2s, #0
    ];
    let conv64 = [
        0x4ee1_b820u32, // fcvtzs v0.2d, v1.2d
        0x6ee1_b820u32, // fcvtzu v0.2d, v1.2d
        0x4e61_d820u32, // scvtf v0.2d, v1.2d
        0x6e61_d820u32, // ucvtf v0.2d, v1.2d
    ];
    let _ = conv64;
    for fpcr in fpcrs() {
        for &word in &conv32 {
            h.set_insn(word);
            let is_int_in = matches!(word, 0x4e21_d820 | 0x0e21_d820 | 0x6e21_d820 | 0x2e21_d820);
            for seed in 0..20 {
                let mut input = base_input(fpcr, 0x10, 4);
                input.vregs = if is_int_in {
                    vector_int_vregs32(seed)
                } else {
                    vector_vregs32(seed)
                };
                h.check(&input);
            }
        }
        for &word in &conv64 {
            h.set_insn(word);
            let is_int_in = matches!(word, 0x4e61_d820 | 0x6e61_d820);
            for seed in 0..20 {
                let mut input = base_input(fpcr, 0x10, 4);
                input.vregs = if is_int_in {
                    vector_int_vregs64(seed)
                } else {
                    vector_vregs64(seed)
                };
                h.check(&input);
            }
        }
    }
    let _ = CODE_BASE;
    let _ = apply_u32;
    let _ = apply_u64;
}

#[test]
fn sequences_fold_mxcsr_and_fpcr() {
    let sequences: [(&[u32], bool); 4] = [
        (&[0x1e22_2820, 0x1e62_1820, MRS_X0_FPSR, BRK], false),
        (&[0x1e22_2820, 0x1e62_1820, BRK], false),
        (&[0x1e22_2820, MSR_FPSR_X1, 0x1e62_1820, MRS_X0_FPSR, BRK], true),
        (&[MSR_FPCR_X1, 0x1e22_2820, MRS_X0_FPSR, BRK], true),
    ];
    for (words, uses_x1) in sequences {
        let mut jit = Jit::new(Options {
            max_insns: 8,
            ..Options::default()
        })
        .unwrap();
        let mem = FlatMemory::new().unwrap();
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        mem.write_bytes(SLOT, &bytes);
        let region = luigi_a64::lift_block(SLOT, 8, &mut |pc| mem.fetch(pc));
        let inputs: [(u32, u32); 4] = if uses_x1 && words[0] == MSR_FPCR_X1 {
            [(0, 0), (FPCR_DN, 0), (FPCR_FZ | (2 << 22), 0), (3 << 22, 0)]
        } else {
            [(0, 0), (0, 0), (0, 0x15), (0, 0x1)]
        };
        for (fpcr, x1) in inputs {
            for i in 0..F32_SPECIAL.len() {
                let mut input = base_input(fpcr, 0x10, 6);
                input.regs[1] = if uses_x1 && words[0] == MSR_FPCR_X1 {
                    fpcr as u64
                } else {
                    x1 as u64
                };
                let a = F32_SPECIAL[i];
                let b = F32_SPECIAL[(i * 5 + 3) % F32_SPECIAL.len()];
                let c = F32_SPECIAL[(i * 7 + 1) % F32_SPECIAL.len()];
                let d = F32_SPECIAL[(i * 11 + 2) % F32_SPECIAL.len()];
                input.vregs = scalar_vregs32(a, b, c, 0);
                input.vregs[4] = [d as u64 | 0x7777_0000_0000_0000, 0x4444];
                input.vregs[5] = [F32_SPECIAL[(i + 4) % F32_SPECIAL.len()] as u64, 0x8888];
                let mut want = input.guest_state();
                match interp::run(&region, &mut want, &mut &mem) {
                    interp::Exit::Exception {
                        kind: ExceptionKind::Brk,
                        ..
                    } => {}
                    other => panic!("interpreter {other:?}"),
                }
                jit.flush();
                let mut ctx = Context::from_state(&input.guest_state());
                match jit.run_once(&mut ctx, &mem) {
                    Ok(Exit::Exception {
                        kind: ExceptionKind::Brk,
                        ..
                    }) => {}
                    other => panic!("jit {other:?}"),
                }
                let got = ctx.to_state();
                assert_eq!(got.vregs, want.vregs, "seq vregs fpcr {fpcr:#x}");
                assert_eq!(got.fpsr, want.fpsr, "seq fpsr fpcr {fpcr:#x}");
                assert_eq!(got.flags(), want.flags(), "seq flags fpcr {fpcr:#x}");
                assert_eq!(got.regs, want.regs, "seq regs fpcr {fpcr:#x}");
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Vvv,
    Vvva,
    Vv,
    Cmp,
    Vx,
    Xv,
    Xxx,
}

/// FP, AdvSIMD and a few integer instructions with all register fields zero.
#[rustfmt::skip]
const TEMPLATES: &[(Kind, u32)] = &[
    (Kind::Vvv, 0x1e20_2800), // fadd s0, s0, s0
    (Kind::Vvv, 0x1e60_2800), // fadd d0, d0, d0
    (Kind::Vvv, 0x1e60_3800), // fsub d0, d0, d0
    (Kind::Vvv, 0x1e20_0800), // fmul s0, s0, s0
    (Kind::Vvv, 0x1e60_1800), // fdiv d0, d0, d0
    (Kind::Vvv, 0x1e60_8800), // fnmul d0, d0, d0
    (Kind::Vvv, 0x1e60_4800), // fmax d0, d0, d0
    (Kind::Vvv, 0x1e20_7800), // fminnm s0, s0, s0
    (Kind::Vvva, 0x1f40_0000), // fmadd d0, d0, d0, d0
    (Kind::Vvva, 0x1f20_8000), // fnmsub s0, s0, s0, s0
    (Kind::Vv, 0x1e61_c000), // fsqrt d0, d0
    (Kind::Vv, 0x1e27_4000), // frintx s0, s0
    (Kind::Vv, 0x1e65_4000), // frintm d0, d0
    (Kind::Vv, 0x1e22_c000), // fcvt d0, s0
    (Kind::Vv, 0x1e62_4000), // fcvt s0, d0
    (Kind::Vv, 0x1e61_4000), // fneg d0, d0
    (Kind::Vv, 0x1e20_c000), // fabs s0, s0
    (Kind::Cmp, 0x1e60_2000), // fcmp d0, d0
    (Kind::Cmp, 0x1e20_2010), // fcmpe s0, s0
    (Kind::Vx, 0x9e63_0000), // ucvtf d0, x0
    (Kind::Vx, 0x9e23_0000), // ucvtf s0, x0
    (Kind::Vx, 0x1e62_0000), // scvtf d0, w0
    (Kind::Vx, 0x1e23_0000), // ucvtf s0, w0
    (Kind::Vx, 0x9e22_0000), // scvtf s0, x0
    (Kind::Xv, 0x9e78_0000), // fcvtzs x0, d0
    (Kind::Xv, 0x1e79_0000), // fcvtzu w0, d0
    (Kind::Xv, 0x9e39_0000), // fcvtzu x0, s0
    (Kind::Xv, 0x1e38_0000), // fcvtzs w0, s0
    (Kind::Vvv, 0x4e60_d400), // fadd v0.2d, v0.2d, v0.2d
    (Kind::Vvv, 0x4e20_d400), // fadd v0.4s, v0.4s, v0.4s
    (Kind::Vvv, 0x0ea0_d400), // fsub v0.2s, v0.2s, v0.2s
    (Kind::Vvv, 0x6e60_dc00), // fmul v0.2d, v0.2d, v0.2d
    (Kind::Vvv, 0x6e20_fc00), // fdiv v0.4s, v0.4s, v0.4s
    (Kind::Vvv, 0x4e60_cc00), // fmla v0.2d, v0.2d, v0.2d
    (Kind::Vvv, 0x4ea0_cc00), // fmls v0.4s, v0.4s, v0.4s
    (Kind::Vvv, 0x0e20_cc00), // fmla v0.2s, v0.2s, v0.2s
    (Kind::Vvv, 0x4e20_c400), // fmaxnm v0.4s, v0.4s, v0.4s
    (Kind::Vvv, 0x4ee0_f400), // fmin v0.2d, v0.2d, v0.2d
    (Kind::Vvv, 0x6ea0_e400), // fcmgt v0.4s, v0.4s, v0.4s
    (Kind::Vvv, 0x6e60_ec00), // facge v0.2d, v0.2d, v0.2d
    (Kind::Vvv, 0x0e20_e400), // fcmeq v0.2s, v0.2s, v0.2s
    (Kind::Vv, 0x4ee0_f800), // fabs v0.2d, v0.2d
    (Kind::Vv, 0x6ea0_f800), // fneg v0.4s, v0.4s
    (Kind::Vv, 0x4ea0_f800), // fabs v0.4s, v0.4s
    (Kind::Vv, 0x4e61_d800), // scvtf v0.2d, v0.2d
    (Kind::Vv, 0x6e21_d800), // ucvtf v0.4s, v0.4s
    (Kind::Vv, 0x4ea1_b800), // fcvtzs v0.4s, v0.4s
    (Kind::Vv, 0x6ee1_b800), // fcvtzu v0.2d, v0.2d
    (Kind::Vv, 0x4ee1_b800), // fcvtzs v0.2d, v0.2d
    (Kind::Vvv, 0x6e20_1c00), // eor v0.16b, v0.16b, v0.16b
    (Kind::Vvv, 0x4ea0_8400), // add v0.4s, v0.4s, v0.4s
    (Kind::Xxx, 0x8b00_0000), // add x0, x0, x0
    (Kind::Xxx, 0xca00_0000), // eor x0, x0, x0
];

/// Random blocks: cold paths must leave cached vector registers, constants and spilled values as the fast path does.
#[test]
fn random_sequences_match_interpreter() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) as usize % n
    };
    for max_regs in [luigi_x86::ALLOCATABLE.len(), 3] {
        let mut options = Options {
            max_insns: 16,
            ..Options::default()
        };
        options.codegen.max_regs = max_regs;
        let mut jit = Jit::new(options).unwrap();
        let mem = FlatMemory::new().unwrap();
        for _ in 0..4000 {
            let mut words: Vec<u32> = (0..2 + next(9))
                .map(|_| {
                    let (kind, word) = TEMPLATES[next(TEMPLATES.len())];
                    let (v, x) = (|n: usize| n as u32 % 5, |n: usize| 1 + n as u32 % 5);
                    let (d, n, m, a) = (next(5), next(5), next(5), next(5));
                    word | match kind {
                        Kind::Vvv => v(d) | v(n) << 5 | v(m) << 16,
                        Kind::Vvva => v(d) | v(n) << 5 | v(m) << 16 | v(a) << 10,
                        Kind::Vv => v(d) | v(n) << 5,
                        Kind::Cmp => v(n) << 5 | v(m) << 16,
                        Kind::Vx => v(d) | x(n) << 5,
                        Kind::Xv => x(d) | v(n) << 5,
                        Kind::Xxx => x(d) | x(n) << 5 | x(m) << 16,
                    }
                })
                .collect();
            words.extend([BRK]);
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            mem.write_bytes(SLOT, &bytes);
            jit.flush();
            let mut region = luigi_a64::lift_block(SLOT, 16, &mut |pc| mem.fetch(pc));
            luigi_opt::optimize(&mut region);
            for _ in 0..4 {
                let mut input = base_input(if next(8) == 0 { FPCR_DN } else { 0 }, 0, 0);
                for reg in &mut input.regs[1..6] {
                    *reg = INT_SPECIAL[next(INT_SPECIAL.len())];
                }
                for vreg in &mut input.vregs[..5] {
                    *vreg = std::array::from_fn(|_| {
                        if next(2) == 0 {
                            F64_SPECIAL[next(F64_SPECIAL.len())]
                        } else {
                            let half = |i: usize| F32_SPECIAL[i % F32_SPECIAL.len()] as u64;
                            half(next(24)) | half(next(24)) << 32
                        }
                    });
                }
                let mut want = input.guest_state();
                interp::run(&region, &mut want, &mut &mem);
                let mut ctx = Context::from_state(&input.guest_state());
                jit.run_once(&mut ctx, &mem).unwrap();
                let got = ctx.to_state();
                let case = format!(
                    "max_regs {max_regs} words {words:08x?} regs {:x?} vregs {:x?}",
                    input.regs, input.vregs
                );
                assert_eq!(got.vregs, want.vregs, "vregs: {case}");
                assert_eq!(got.regs, want.regs, "regs: {case}");
                assert_eq!(got.flags(), want.flags(), "flags: {case}");
                assert_eq!(got.fpsr, want.fpsr, "fpsr: {case}");
            }
        }
    }
}

#[test]
fn dotprod_inline_matches_helper() {
    const WORDS: [u32; 12] = [
        0x0e82_9420, // sdot v0.2s, v1.8b, v2.8b
        0x4e82_9420, // sdot v0.4s, v1.16b, v2.16b
        0x2e82_9420, // udot v0.2s, v1.8b, v2.8b
        0x6e82_9420, // udot v0.4s, v1.16b, v2.16b
        0x0fa2_e020, // sdot v0.2s, v1.8b, v2.4b[1]
        0x6f82_e820, // udot v0.4s, v1.16b, v2.4b[2]
        0x4e82_9421, // sdot v1.4s, v1.16b, v2.16b
        0x2e82_9422, // udot v2.2s, v1.8b, v2.8b
        0x4fa2_e021, // sdot v1.4s, v1.16b, v2.4b[1]
        0x6f82_e822, // udot v2.4s, v1.16b, v2.4b[2]
        0x0f82_e820, // sdot v0.2s, v1.8b, v2.4b[2]
        0x6fa2_e820, // udot v0.4s, v1.16b, v2.4b[3]
    ];
    let mut hosts = vec![HostFeatures::v3_host()];
    if let Ok(v4) = HostFeatures::v4_host() {
        hosts.push(v4);
    }
    let mut seed = 0xD070_9D0D_1234_5678u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for host in hosts {
        let mut h = Harness::with_host(host);
        for &word in &WORDS {
            h.set_insn(word);
            for _ in 0..64 {
                let mut input = base_input(0, 0, 0);
                for v in &mut input.vregs {
                    for half in v.iter_mut() {
                        let mut x = 0u64;
                        for b in 0..8 {
                            let byte = match next() % 8 {
                                0 => 0x80,
                                1 => 0xff,
                                2 => 0x7f,
                                3 => 0x00,
                                4 => 0x01,
                                _ => (next() & 0xff) as u8,
                            };
                            x |= (byte as u64) << (8 * b);
                        }
                        *half = x;
                    }
                }
                h.check(&input);
            }
        }
    }
}
