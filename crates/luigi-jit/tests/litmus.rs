//! Multi-vCPU memory-ordering litmus tests: several host threads run translated arm64 snippets over one shared
//! [`FlatMemory`], each with its own [`Jit`] and [`Context`]. Forbidden outcomes are counted over many rounds.

use std::sync::Barrier;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::thread;

use luigi_jit::{Context, Exit, FlatMemory, Jit, Options};

const CODE_BASE: u64 = 0x10_000;
const CODE_STRIDE: u64 = 0x100;
const X: u64 = 0x20_000;
const Y: u64 = 0x20_040;
const FLAG: u64 = 0x20_080;
const DATA: u64 = 0x20_0c0;
const PAIR: u64 = 0x20_100;

fn code_pc(role: usize) -> u64 {
    CODE_BASE + role as u64 * CODE_STRIDE
}

struct Results {
    vals: [AtomicU64; 8],
}

impl Results {
    fn new() -> Results {
        Results {
            vals: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }

    fn set(&self, i: usize, v: u64) {
        self.vals[i].store(v, AtomicOrdering::SeqCst);
    }

    fn get(&self, i: usize) -> u64 {
        self.vals[i].load(AtomicOrdering::SeqCst)
    }
}

fn run_litmus(
    codes: &[&[u32]],
    rounds: usize,
    reset: impl Fn(&FlatMemory) + Sync,
    init: impl Fn(usize, &mut Context) + Sync,
    run: impl Fn(usize, &mut Jit, &mut Context, &FlatMemory, &Results) + Sync,
    forbidden: impl Fn(&FlatMemory, &Results) -> bool + Sync,
) -> usize {
    let mem = FlatMemory::new().unwrap();
    for (role, code) in codes.iter().enumerate() {
        let mut bytes = Vec::with_capacity(code.len() * 4);
        for w in *code {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        mem.write_bytes(code_pc(role), &bytes);
    }
    let results = Results::new();
    let start = Barrier::new(codes.len() + 1);
    let done = Barrier::new(codes.len() + 1);
    let mut forbidden_count = 0;
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for role in 0..codes.len() {
            let mem = &mem;
            let start = &start;
            let done = &done;
            let results = &results;
            let init = &init;
            let run = &run;
            handles.push(scope.spawn(move || {
                let mut jit = Jit::new(Options {
                    cache_size: 1 << 20,
                    ..Options::default()
                })
                .unwrap();
                let mut ctx = Context::new();
                for _ in 0..rounds {
                    ctx.regs = [0; 32];
                    init(role, &mut ctx);
                    ctx.pc = code_pc(role);
                    ctx.excl_addr = u64::MAX;
                    start.wait();
                    run(role, &mut jit, &mut ctx, mem, results);
                    done.wait();
                }
            }));
        }
        for _ in 0..rounds {
            reset(&mem);
            for v in &results.vals {
                v.store(0, AtomicOrdering::SeqCst);
            }
            start.wait();
            done.wait();
            if forbidden(&mem, &results) {
                forbidden_count += 1;
            }
        }
        for h in handles {
            h.join().unwrap();
        }
    });
    forbidden_count
}

fn run_once_brk(jit: &mut Jit, ctx: &mut Context, mem: &FlatMemory) {
    match jit.run_once(ctx, mem).unwrap() {
        Exit::Exception {
            kind: luigi_ir::ExceptionKind::Brk,
            ..
        } => {}
        other => panic!("unexpected exit {other:?}"),
    }
}

const BRK: u32 = 0xd420_0000;
const DMB_ISH: u32 = 0xd503_3bbf;

// str w2, [x3]
const STR_W2_X3: u32 = 0xb900_0062;
// str w2, [x0] / str w2, [x1]
const STR_W2_X0: u32 = 0xb900_0002;
const STR_W2_X1: u32 = 0xb900_0022;
// ldr w0, [x1] / ldr w3, [x0] / ldr w4, [x3]
const LDR_W0_X1: u32 = 0xb940_0020;
const LDR_W3_X0: u32 = 0xb940_0003;
const LDR_W3_X1: u32 = 0xb940_0023;
const LDR_W4_X0: u32 = 0xb940_0004;
const LDR_W4_X3: u32 = 0xb940_0064;
// stlr/ldar
const STLR_W2_X1: u32 = 0x889f_fc22;
const STLR_W2_X0: u32 = 0x889f_fc02;
const LDAR_W0_X1: u32 = 0x88df_fc20;
const LDAR_W3_X1: u32 = 0x88df_fc23;
// ldapr w0, [x1]
const LDAPR_W0_X1: u32 = 0xb8bf_c020;
// ldar w0, [x0], ldar w1, [x1]
const LDAR_W0_X0: u32 = 0x88df_fc00;
const LDAR_W1_X1: u32 = 0x88df_fc21;
// ldxr w1, [x0]; add w2, w1, w3; stxr w4, w2, [x0]
const LDXR_W1_X0: u32 = 0x885f_7c01;
const ADD_W2_W1_W3: u32 = 0x0b03_0022;
const STXR_W4_W2_X0: u32 = 0x8804_7c02;
// ldadd w2, w1, [x0]
const LDADD_W2_W1_X0: u32 = 0xb822_0001;
// cas w1, w2, [x0]
const CAS_W1_W2_X0: u32 = 0x88a1_7c02;
// casp w0, w1, w2, w3, [x8] / casp x0, x1, x2, x3, [x8]
const CASP_W: u32 = 0x0820_7d02;
const CASP_X: u32 = 0x4820_7d02;

fn store_w32(mem: &FlatMemory, addr: u64, v: u32) {
    mem.write_bytes(addr, &v.to_le_bytes());
}

fn load_w32(mem: &FlatMemory, addr: u64) -> u32 {
    let mut b = [0u8; 4];
    mem.read_bytes(addr, &mut b);
    u32::from_le_bytes(b)
}

#[test]
fn message_passing_dmb() {
    let writer = [STR_W2_X3, DMB_ISH, STR_W2_X1, BRK];
    let reader = [LDR_W0_X1, LDR_W4_X3, BRK];
    let forbidden = run_litmus(
        &[&writer, &reader],
        2000,
        |mem| {
            store_w32(mem, FLAG, 0);
            store_w32(mem, DATA, 0);
        },
        |role, ctx| {
            if role == 0 {
                ctx.regs[1] = FLAG;
                ctx.regs[2] = 1;
                ctx.regs[3] = DATA;
            } else {
                ctx.regs[1] = FLAG;
                ctx.regs[3] = DATA;
            }
        },
        |role, jit, ctx, mem, results| {
            run_once_brk(jit, ctx, mem);
            if role == 1 {
                results.set(0, ctx.regs[0]);
                results.set(1, ctx.regs[4]);
            }
        },
        |_mem, r| r.get(0) == 1 && r.get(1) == 0,
    );
    assert_eq!(forbidden, 0, "message passing with DMB violated");
}

#[test]
fn message_passing_ldar_stlr() {
    let writer = [STR_W2_X3, STLR_W2_X1, BRK];
    let reader = [LDAR_W0_X1, LDR_W4_X3, BRK];
    let forbidden = run_litmus(
        &[&writer, &reader],
        2000,
        |mem| {
            store_w32(mem, FLAG, 0);
            store_w32(mem, DATA, 0);
        },
        |role, ctx| {
            if role == 0 {
                ctx.regs[1] = FLAG;
                ctx.regs[2] = 1;
                ctx.regs[3] = DATA;
            } else {
                ctx.regs[1] = FLAG;
                ctx.regs[3] = DATA;
            }
        },
        |role, jit, ctx, mem, results| {
            run_once_brk(jit, ctx, mem);
            if role == 1 {
                results.set(0, ctx.regs[0]);
                results.set(1, ctx.regs[4]);
            }
        },
        |_mem, r| r.get(0) == 1 && r.get(1) == 0,
    );
    assert_eq!(forbidden, 0, "message passing with LDAR/STLR violated");
}

#[test]
fn message_passing_ldapr_stlr() {
    let writer = [STR_W2_X3, STLR_W2_X1, BRK];
    let reader = [LDAPR_W0_X1, LDR_W4_X3, BRK];
    let forbidden = run_litmus(
        &[&writer, &reader],
        2000,
        |mem| {
            store_w32(mem, FLAG, 0);
            store_w32(mem, DATA, 0);
        },
        |role, ctx| {
            if role == 0 {
                ctx.regs[1] = FLAG;
                ctx.regs[2] = 1;
                ctx.regs[3] = DATA;
            } else {
                ctx.regs[1] = FLAG;
                ctx.regs[3] = DATA;
            }
        },
        |role, jit, ctx, mem, results| {
            run_once_brk(jit, ctx, mem);
            if role == 1 {
                results.set(0, ctx.regs[0]);
                results.set(1, ctx.regs[4]);
            }
        },
        |_mem, r| r.get(0) == 1 && r.get(1) == 0,
    );
    assert_eq!(forbidden, 0, "message passing with LDAPR/STLR violated");
}

#[test]
fn store_buffering_dmb() {
    let code = [STR_W2_X0, DMB_ISH, LDR_W3_X1, BRK];
    let forbidden = run_litmus(
        &[&code, &code],
        2000,
        |mem| {
            store_w32(mem, X, 0);
            store_w32(mem, Y, 0);
        },
        |role, ctx| {
            ctx.regs[0] = if role == 0 { X } else { Y };
            ctx.regs[1] = if role == 0 { Y } else { X };
            ctx.regs[2] = 1;
        },
        |role, jit, ctx, mem, results| {
            run_once_brk(jit, ctx, mem);
            results.set(role, ctx.regs[3]);
        },
        |_mem, r| r.get(0) == 0 && r.get(1) == 0,
    );
    assert_eq!(forbidden, 0, "store buffering with DMB violated");
}

#[test]
fn store_buffering_ldar_stlr() {
    let code = [STLR_W2_X0, LDAR_W3_X1, BRK];
    let forbidden = run_litmus(
        &[&code, &code],
        2000,
        |mem| {
            store_w32(mem, X, 0);
            store_w32(mem, Y, 0);
        },
        |role, ctx| {
            ctx.regs[0] = if role == 0 { X } else { Y };
            ctx.regs[1] = if role == 0 { Y } else { X };
            ctx.regs[2] = 1;
        },
        |role, jit, ctx, mem, results| {
            run_once_brk(jit, ctx, mem);
            results.set(role, ctx.regs[3]);
        },
        |_mem, r| r.get(0) == 0 && r.get(1) == 0,
    );
    assert_eq!(forbidden, 0, "store buffering with LDAR/STLR violated");
}

#[test]
fn load_buffering() {
    let code = [LDR_W3_X0, STR_W2_X1, BRK];
    let forbidden = run_litmus(
        &[&code, &code],
        2000,
        |mem| {
            store_w32(mem, X, 0);
            store_w32(mem, Y, 0);
        },
        |role, ctx| {
            ctx.regs[0] = if role == 0 { X } else { Y };
            ctx.regs[1] = if role == 0 { Y } else { X };
            ctx.regs[2] = 1;
        },
        |role, jit, ctx, mem, results| {
            run_once_brk(jit, ctx, mem);
            results.set(role, ctx.regs[3]);
        },
        |_mem, r| r.get(0) == 1 && r.get(1) == 1,
    );
    assert_eq!(forbidden, 0, "load buffering violated");
}

#[test]
fn iriw_ldar() {
    let writer = [STR_W2_X0, BRK];
    let reader = [LDAR_W0_X0, LDAR_W1_X1, BRK];
    let forbidden = run_litmus(
        &[&writer, &writer, &reader, &reader],
        1000,
        |mem| {
            store_w32(mem, X, 0);
            store_w32(mem, Y, 0);
        },
        |role, ctx| match role {
            0 => {
                ctx.regs[0] = X;
                ctx.regs[2] = 1;
            }
            1 => {
                ctx.regs[0] = Y;
                ctx.regs[2] = 1;
            }
            2 => {
                ctx.regs[0] = X;
                ctx.regs[1] = Y;
            }
            _ => {
                ctx.regs[0] = Y;
                ctx.regs[1] = X;
            }
        },
        |role, jit, ctx, mem, results| {
            run_once_brk(jit, ctx, mem);
            if role >= 2 {
                results.set(role * 2, ctx.regs[0]);
                results.set(role * 2 + 1, ctx.regs[1]);
            }
        },
        |_mem, r| {
            let (rx1, ry1, ry2, rx2) = (r.get(4), r.get(5), r.get(6), r.get(7));
            (rx1 == 1 && ry1 == 0 && ry2 == 1 && rx2 == 0) || (rx1 == 0 && ry1 == 1 && ry2 == 0 && rx2 == 1)
        },
    );
    assert_eq!(forbidden, 0, "IRIW with LDAR violated");
}

#[test]
fn coherence_of_reads() {
    let writer = [STR_W2_X0, BRK];
    let reader = [LDR_W3_X0, LDR_W4_X0, BRK];
    let forbidden = run_litmus(
        &[&writer, &reader],
        2000,
        |mem| store_w32(mem, X, 0),
        |role, ctx| {
            ctx.regs[0] = X;
            if role == 0 {
                ctx.regs[2] = 1;
            }
        },
        |role, jit, ctx, mem, results| {
            run_once_brk(jit, ctx, mem);
            if role == 1 {
                results.set(0, ctx.regs[3]);
                results.set(1, ctx.regs[4]);
            }
        },
        |_mem, r| r.get(0) == 1 && r.get(1) == 0,
    );
    assert_eq!(forbidden, 0, "read-read coherence violated");
}

#[test]
fn atomic_counter_ldxr_stxr() {
    let code = [LDXR_W1_X0, ADD_W2_W1_W3, STXR_W4_W2_X0, BRK];
    let forbidden = run_litmus(
        &[&code, &code],
        1500,
        |mem| store_w32(mem, X, 0),
        |_role, ctx| {
            ctx.regs[0] = X;
            ctx.regs[3] = 1;
        },
        |role, jit, ctx, mem, _results| {
            loop {
                ctx.regs[0] = X;
                ctx.regs[3] = 1;
                ctx.regs[4] = 0;
                ctx.pc = code_pc(role);
                ctx.excl_addr = u64::MAX;
                run_once_brk(jit, ctx, mem);
                if ctx.regs[4] == 0 {
                    break;
                }
            }
        },
        |mem, _| load_w32(mem, X) != 2,
    );
    assert_eq!(forbidden, 0, "LDXR/STXR counter lost an update");
}

#[test]
fn atomic_counter_ldadd() {
    let code = [LDADD_W2_W1_X0, BRK];
    let forbidden = run_litmus(
        &[&code, &code],
        2000,
        |mem| store_w32(mem, X, 0),
        |_role, ctx| {
            ctx.regs[0] = X;
            ctx.regs[2] = 1;
        },
        |role, jit, ctx, mem, results| {
            run_once_brk(jit, ctx, mem);
            results.set(role, ctx.regs[1]);
        },
        |mem, r| {
            let olds = (r.get(0), r.get(1));
            load_w32(mem, X) != 2 || !(olds == (0, 1) || olds == (1, 0))
        },
    );
    assert_eq!(forbidden, 0, "LDADD counter incorrect");
}

#[test]
fn atomic_counter_cas() {
    let code = [CAS_W1_W2_X0, BRK];
    let forbidden = run_litmus(
        &[&code, &code],
        1500,
        |mem| store_w32(mem, X, 0),
        |_role, ctx| {
            ctx.regs[0] = X;
        },
        |role, jit, ctx, mem, _results| {
            let mut expected = 0u64;
            loop {
                ctx.regs[0] = X;
                ctx.regs[1] = expected;
                ctx.regs[2] = expected + 1;
                ctx.pc = code_pc(role);
                run_once_brk(jit, ctx, mem);
                let old = ctx.regs[1];
                if old == expected {
                    break;
                }
                expected = old;
            }
        },
        |mem, _| load_w32(mem, X) != 2,
    );
    assert_eq!(forbidden, 0, "CAS counter lost an update");
}

fn casp_forbidden_u32(mem: &FlatMemory, r: &Results) -> bool {
    let a = (r.get(0), r.get(1));
    let b = (r.get(2), r.get(3));
    let m = (load_w32(mem, PAIR) as u64, load_w32(mem, PAIR + 4) as u64);
    !((a == (0, 0) && b == (1, 1) && m == (1, 1)) || (b == (0, 0) && a == (2, 2) && m == (2, 2)))
}

fn casp_forbidden_u64(mem: &FlatMemory, r: &Results) -> bool {
    let mut b = [0u8; 16];
    mem.read_bytes(PAIR, &mut b);
    let lo = u64::from_le_bytes(b[..8].try_into().unwrap());
    let hi = u64::from_le_bytes(b[8..].try_into().unwrap());
    let a = (r.get(0), r.get(1));
    let bpair = (r.get(2), r.get(3));
    let m = (lo, hi);
    !((a == (0, 0) && bpair == (1, 1) && m == (1, 1)) || (bpair == (0, 0) && a == (2, 2) && m == (2, 2)))
}

#[test]
fn casp_pair() {
    let code_w = [CASP_W, BRK];
    let forbidden_w = run_litmus(
        &[&code_w, &code_w],
        1000,
        |mem| mem.write_bytes(PAIR, &[0u8; 8]),
        |role, ctx| {
            ctx.regs[0] = 0;
            ctx.regs[1] = 0;
            ctx.regs[2] = role as u64 + 1;
            ctx.regs[3] = role as u64 + 1;
            ctx.regs[8] = PAIR;
        },
        |role, jit, ctx, mem, results| {
            run_once_brk(jit, ctx, mem);
            results.set(role * 2, ctx.regs[0]);
            results.set(role * 2 + 1, ctx.regs[1]);
        },
        casp_forbidden_u32,
    );
    assert_eq!(forbidden_w, 0, "CASP W pair was not atomic");

    let code_x = [CASP_X, BRK];
    let forbidden_x = run_litmus(
        &[&code_x, &code_x],
        1000,
        |mem| mem.write_bytes(PAIR, &[0u8; 16]),
        |role, ctx| {
            ctx.regs[0] = 0;
            ctx.regs[1] = 0;
            ctx.regs[2] = role as u64 + 1;
            ctx.regs[3] = role as u64 + 1;
            ctx.regs[8] = PAIR;
        },
        |role, jit, ctx, mem, results| {
            run_once_brk(jit, ctx, mem);
            results.set(role * 2, ctx.regs[0]);
            results.set(role * 2 + 1, ctx.regs[1]);
        },
        casp_forbidden_u64,
    );
    assert_eq!(forbidden_x, 0, "CASP X pair was not atomic");
}
