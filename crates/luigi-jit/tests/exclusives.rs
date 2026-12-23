//! LDXR/STXR and LDXP/STXP vectors for every size: success, changed-value failure, and address-mismatch failure.
//! Each case runs in both the IR interpreter and the JIT on identical memory and requires the same final state.

use luigi_ir::interp::{self, Exit as IExit};
use luigi_ir::{ExceptionKind, GuestState};
use luigi_jit::{Context, Exit, FlatMemory, Jit, Options};

const CODE: u64 = 0x1000;
const DATA: u64 = 0x1_0000;
const ALT: u64 = 0x1_0040;

const BRK: u32 = 0xd420_0000;
const LDXRB_X0_X1: u32 = 0x085f_7c20;
const STXRB_W2_W3_X1: u32 = 0x0802_7c23;
const STRB_W4_X1: u32 = 0x3900_0024;
const STXRB_W2_W3_X5: u32 = 0x0802_7ca3;
const LDXRH_X0_X1: u32 = 0x485f_7c20;
const STXRH_W2_W3_X1: u32 = 0x4802_7c23;
const STRH_W4_X1: u32 = 0x7900_0024;
const STXRH_W2_W3_X5: u32 = 0x4802_7ca3;
const LDXRW_X0_X1: u32 = 0x885f_7c20;
const STXRW_W2_W3_X1: u32 = 0x8802_7c23;
const STRW_W4_X1: u32 = 0xb900_0024;
const STXRW_W2_W3_X5: u32 = 0x8802_7ca3;
const LDXRX_X0_X1: u32 = 0xc85f_7c20;
const STXRX_W2_X3_X1: u32 = 0xc802_7c23;
const STRX_X4_X1: u32 = 0xf900_0024;
const STXRX_W2_X3_X5: u32 = 0xc802_7ca3;
const LDXPW_X0_X1_X2: u32 = 0x887f_0440;
const STXPW_W3_W4_W5_X2: u32 = 0x8823_1444;
const STRW_W6_X2: u32 = 0xb900_0046;
const STXPW_W3_W4_W5_X6: u32 = 0x8823_14c4;
const LDXPX_X0_X1_X2: u32 = 0xc87f_0440;
const STXPX_W3_X4_X5_X2: u32 = 0xc823_1444;
const STRX_X6_X2: u32 = 0xf900_0046;
const STXPX_W3_X4_X5_X6: u32 = 0xc823_14c4;
const LDAXRX_X0_X1: u32 = 0xc85f_fc20;
const STLXRX_W2_X3_X1: u32 = 0xc802_fc23;

const PATTERN: [u8; 16] = [
    0xef, 0xcd, 0xab, 0x89, 0x67, 0x45, 0x23, 0x01, 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe,
];

fn initial_data() -> [u8; 128] {
    let mut data = [0u8; 128];
    data[..16].copy_from_slice(&PATTERN);
    data[64..80].copy_from_slice(&PATTERN);
    data
}

fn base_regs() -> [u64; 32] {
    let mut regs = [0u64; 32];
    regs[1] = DATA;
    regs[2] = DATA;
    regs[5] = ALT;
    regs[6] = ALT;
    regs
}

fn check(name: &str, words: &[u32], regs: [u64; 32], want_status: (usize, u64), want_data: &[u8; 128]) {
    let mut code = Vec::with_capacity(words.len() * 4);
    for w in words {
        code.extend_from_slice(&w.to_le_bytes());
    }

    // Interpreter.
    let int_mem = FlatMemory::new().unwrap();
    int_mem.write_bytes(CODE, &code);
    int_mem.write_bytes(DATA, &initial_data());
    let mut int_state = GuestState {
        pc: CODE,
        ..GuestState::default()
    };
    int_state.regs = regs;
    let region = luigi_a64::lift_block(CODE, 64, &mut |pc| int_mem.fetch(pc));
    luigi_ir::verify(&region).unwrap();
    match interp::run(&region, &mut int_state, &mut &int_mem) {
        IExit::Exception {
            kind: ExceptionKind::Brk,
            ..
        } => {}
        other => panic!("{name}: interpreter exit {other:?}"),
    }
    let int_data = int_mem.read_vec(DATA, 128);

    // JIT.
    let jit_mem = FlatMemory::new().unwrap();
    jit_mem.write_bytes(CODE, &code);
    jit_mem.write_bytes(DATA, &initial_data());
    let mut jit = Jit::new(Options::default()).unwrap();
    let mut ctx = Context::from_state(&int_state);
    ctx.pc = CODE;
    ctx.regs = regs;
    ctx.excl_addr = u64::MAX;
    match jit.run_once(&mut ctx, &jit_mem).unwrap() {
        Exit::Exception {
            kind: ExceptionKind::Brk,
            ..
        } => {}
        other => panic!("{name}: JIT exit {other:?}"),
    }
    let jit_state = ctx.to_state();
    let jit_data = jit_mem.read_vec(DATA, 128);

    assert_eq!(jit_state, int_state, "{name}: JIT state differs from interpreter");
    assert_eq!(jit_data, int_data, "{name}: JIT memory differs from interpreter");
    assert_eq!(jit_state.regs[want_status.0], want_status.1, "{name}: status");
    assert_eq!(&jit_data[..], &want_data[..], "{name}: memory");
}

fn patched(size: usize, bytes: &[u8]) -> [u8; 128] {
    let mut d = initial_data();
    d[..size].copy_from_slice(&bytes[..size]);
    d
}

#[test]
fn ldxr_stxr_every_size() {
    let desired = 0x1122_3344_5566_7788u64;
    let override_val = 0x0000_0000_a1b2_c3d4u64;
    let override_bytes = override_val.to_le_bytes();
    let desired_bytes = desired.to_le_bytes();

    // (name, size, ldxr, stxr, store, stxr_alt)
    let cases = [
        ("byte", 1usize, LDXRB_X0_X1, STXRB_W2_W3_X1, STRB_W4_X1, STXRB_W2_W3_X5),
        ("half", 2, LDXRH_X0_X1, STXRH_W2_W3_X1, STRH_W4_X1, STXRH_W2_W3_X5),
        ("word", 4, LDXRW_X0_X1, STXRW_W2_W3_X1, STRW_W4_X1, STXRW_W2_W3_X5),
        ("double", 8, LDXRX_X0_X1, STXRX_W2_X3_X1, STRX_X4_X1, STXRX_W2_X3_X5),
    ];

    for (name, size, ldxr, stxr, store, stxr_alt) in cases {
        let mut regs = base_regs();
        regs[3] = desired;
        regs[4] = override_val;

        // Success: the STXR value comes from x3/w3.
        let want = patched(size, &desired_bytes);
        check(&format!("{name} success"), &[ldxr, stxr, BRK], regs, (2, 0), &want);

        // Failure because the memory value changed after the LDXR.
        let want = patched(size, &override_bytes);
        check(
            &format!("{name} changed"),
            &[ldxr, store, stxr, BRK],
            regs,
            (2, 1),
            &want,
        );

        // Failure because the STXR address differs, even though the value there matches.
        check(
            &format!("{name} address mismatch"),
            &[ldxr, stxr_alt, BRK],
            regs,
            (2, 1),
            &initial_data(),
        );
    }
}

#[test]
fn ldxp_stxp_pairs() {
    let mut regs = base_regs();
    regs[4] = 0x1111_2222_3333_4444;
    regs[5] = 0x5555_6666_7777_8888;
    regs[6] = 0x0000_0000_a1b2_c3d4;
    let des4 = regs[4].to_le_bytes();
    let des5 = regs[5].to_le_bytes();
    let over = regs[6].to_le_bytes();

    // W pair (8 bytes): desired low word from w4, high word from w5.
    let mut want8 = initial_data();
    want8[0..4].copy_from_slice(&des4[..4]);
    want8[4..8].copy_from_slice(&des5[..4]);
    check(
        "pair W success",
        &[LDXPW_X0_X1_X2, STXPW_W3_W4_W5_X2, BRK],
        regs,
        (3, 0),
        &want8,
    );
    let mut changed4 = initial_data();
    changed4[0..4].copy_from_slice(&over[..4]);
    check(
        "pair W changed",
        &[LDXPW_X0_X1_X2, STRW_W6_X2, STXPW_W3_W4_W5_X2, BRK],
        regs,
        (3, 1),
        &changed4,
    );
    let mut regs_addr = regs;
    regs_addr[6] = ALT;
    check(
        "pair W address mismatch",
        &[LDXPW_X0_X1_X2, STXPW_W3_W4_W5_X6, BRK],
        regs_addr,
        (3, 1),
        &initial_data(),
    );

    // X pair (16 bytes): desired x4 and x5.
    let mut want16 = initial_data();
    want16[0..8].copy_from_slice(&des4);
    want16[8..16].copy_from_slice(&des5);
    check(
        "pair X success",
        &[LDXPX_X0_X1_X2, STXPX_W3_X4_X5_X2, BRK],
        regs,
        (3, 0),
        &want16,
    );
    let mut changed8 = initial_data();
    changed8[0..8].copy_from_slice(&over);
    check(
        "pair X changed",
        &[LDXPX_X0_X1_X2, STRX_X6_X2, STXPX_W3_X4_X5_X2, BRK],
        regs,
        (3, 1),
        &changed8,
    );
    check(
        "pair X address mismatch",
        &[LDXPX_X0_X1_X2, STXPX_W3_X4_X5_X6, BRK],
        regs_addr,
        (3, 1),
        &initial_data(),
    );
}

#[test]
fn ldaxr_stlxr() {
    let mut regs = base_regs();
    regs[3] = 0xdead_beef_cafe_babe;
    let want = patched(8, &regs[3].to_le_bytes());
    check(
        "ldaxr/stlxr success",
        &[LDAXRX_X0_X1, STLXRX_W2_X3_X1, BRK],
        regs,
        (2, 0),
        &want,
    );
}
