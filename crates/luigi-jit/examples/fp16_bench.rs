//! Times FP16 instructions in a guest loop: the helper call, the inline code and the single-precision equivalent.
//!
//! `cargo run --release -p luigi-jit --example fp16_bench`
//!
//! The helper column runs the same block with `FPCR.DN` set, which takes the slow copy of the block. Times are in
//! nanoseconds per guest instruction, loop overhead included.

use std::time::Instant;

use luigi_jit::{Context, Exit, FlatMemory, Jit, Options};

const CODE: u64 = 0x1_0000;
const FPCR_DN: u32 = 1 << 25;
/// `subs x2, x2, #1`
const SUBS: u32 = 0xf100_0442;
const BRK: u32 = 0xd420_0000;
/// Instructions timed in each turn of the loop.
const PER_TURN: u32 = 8;

/// A pair is alternated, so that an accumulator stays bounded.
struct Row {
    name: &'static str,
    scalar_h: Option<[u32; 2]>,
    scalar_s: Option<[u32; 2]>,
    vector_h: Option<[u32; 2]>,
    vector_s: Option<[u32; 2]>,
}

const ROWS: &[Row] = &[
    Row {
        name: "fadd",
        scalar_h: Some([0x1ee22820, 0x1ee22820]),
        scalar_s: Some([0x1e222820, 0x1e222820]),
        vector_h: Some([0x4e421420, 0x4e421420]),
        vector_s: Some([0x4e22d420, 0x4e22d420]),
    },
    Row {
        name: "fsub",
        scalar_h: Some([0x1ee23820, 0x1ee23820]),
        scalar_s: Some([0x1e223820, 0x1e223820]),
        vector_h: Some([0x4ec21420, 0x4ec21420]),
        vector_s: Some([0x4ea2d420, 0x4ea2d420]),
    },
    Row {
        name: "fmul",
        scalar_h: Some([0x1ee20820, 0x1ee20820]),
        scalar_s: Some([0x1e220820, 0x1e220820]),
        vector_h: Some([0x6e421c20, 0x6e421c20]),
        vector_s: Some([0x6e22dc20, 0x6e22dc20]),
    },
    Row {
        name: "fdiv",
        scalar_h: Some([0x1ee21820, 0x1ee21820]),
        scalar_s: Some([0x1e221820, 0x1e221820]),
        vector_h: Some([0x6e423c20, 0x6e423c20]),
        vector_s: Some([0x6e22fc20, 0x6e22fc20]),
    },
    Row {
        name: "fnmul",
        scalar_h: Some([0x1ee28820, 0x1ee28820]),
        scalar_s: Some([0x1e228820, 0x1e228820]),
        vector_h: None,
        vector_s: None,
    },
    Row {
        name: "fmax",
        scalar_h: Some([0x1ee24820, 0x1ee24820]),
        scalar_s: Some([0x1e224820, 0x1e224820]),
        vector_h: Some([0x4e423420, 0x4e423420]),
        vector_s: Some([0x4e22f420, 0x4e22f420]),
    },
    Row {
        name: "fmin",
        scalar_h: Some([0x1ee25820, 0x1ee25820]),
        scalar_s: Some([0x1e225820, 0x1e225820]),
        vector_h: Some([0x4ec23420, 0x4ec23420]),
        vector_s: Some([0x4ea2f420, 0x4ea2f420]),
    },
    Row {
        name: "fmaxnm",
        scalar_h: Some([0x1ee26820, 0x1ee26820]),
        scalar_s: Some([0x1e226820, 0x1e226820]),
        vector_h: Some([0x4e420420, 0x4e420420]),
        vector_s: Some([0x4e22c420, 0x4e22c420]),
    },
    Row {
        name: "fminnm",
        scalar_h: Some([0x1ee27820, 0x1ee27820]),
        scalar_s: Some([0x1e227820, 0x1e227820]),
        vector_h: Some([0x4ec20420, 0x4ec20420]),
        vector_s: Some([0x4ea2c420, 0x4ea2c420]),
    },
    Row {
        name: "fsqrt",
        scalar_h: Some([0x1ee1c020, 0x1ee1c020]),
        scalar_s: Some([0x1e21c020, 0x1e21c020]),
        vector_h: Some([0x6ef9f820, 0x6ef9f820]),
        vector_s: Some([0x6ea1f820, 0x6ea1f820]),
    },
    Row {
        name: "fabs",
        scalar_h: None,
        scalar_s: None,
        vector_h: Some([0x4ef8f820, 0x4ef8f820]),
        vector_s: Some([0x4ea0f820, 0x4ea0f820]),
    },
    Row {
        name: "fneg",
        scalar_h: None,
        scalar_s: None,
        vector_h: Some([0x6ef8f820, 0x6ef8f820]),
        vector_s: Some([0x6ea0f820, 0x6ea0f820]),
    },
    Row {
        name: "fmadd",
        scalar_h: Some([0x1fc20c20, 0x1fc20c20]),
        scalar_s: Some([0x1f020c20, 0x1f020c20]),
        vector_h: None,
        vector_s: None,
    },
    Row {
        name: "fmsub",
        scalar_h: Some([0x1fc28c20, 0x1fc28c20]),
        scalar_s: Some([0x1f028c20, 0x1f028c20]),
        vector_h: None,
        vector_s: None,
    },
    Row {
        name: "fmla/fmls",
        scalar_h: None,
        scalar_s: None,
        vector_h: Some([0x4e420c20, 0x4ec20c20]),
        vector_s: Some([0x4e22cc20, 0x4ea2cc20]),
    },
    Row {
        name: "fmla/fmls (element)",
        scalar_h: None,
        scalar_s: None,
        vector_h: Some([0x4f121020, 0x4f125020]),
        vector_s: Some([0x4fa21020, 0x4fa25020]),
    },
    Row {
        name: "fmul (element)",
        scalar_h: None,
        scalar_s: None,
        vector_h: Some([0x4f129020, 0x4f129020]),
        vector_s: Some([0x4fa29020, 0x4fa29020]),
    },
    Row {
        name: "fcmp",
        scalar_h: Some([0x1ee22020, 0x1ee22020]),
        scalar_s: Some([0x1e222020, 0x1e222020]),
        vector_h: None,
        vector_s: None,
    },
    Row {
        name: "fcmeq",
        scalar_h: None,
        scalar_s: None,
        vector_h: Some([0x4e422420, 0x4e422420]),
        vector_s: Some([0x4e22e420, 0x4e22e420]),
    },
    Row {
        name: "fcmge",
        scalar_h: None,
        scalar_s: None,
        vector_h: Some([0x6e422420, 0x6e422420]),
        vector_s: Some([0x6e22e420, 0x6e22e420]),
    },
    Row {
        name: "fcmgt",
        scalar_h: None,
        scalar_s: None,
        vector_h: Some([0x6ec22420, 0x6ec22420]),
        vector_s: Some([0x6ea2e420, 0x6ea2e420]),
    },
    Row {
        name: "facge",
        scalar_h: None,
        scalar_s: None,
        vector_h: Some([0x6e422c20, 0x6e422c20]),
        vector_s: Some([0x6e22ec20, 0x6e22ec20]),
    },
    Row {
        name: "fcmgt #0",
        scalar_h: None,
        scalar_s: None,
        vector_h: Some([0x4ef8c820, 0x4ef8c820]),
        vector_s: Some([0x4ea0c820, 0x4ea0c820]),
    },
    Row {
        name: "fcvt to s/d",
        scalar_h: Some([0x1ee24020, 0x1ee24020]),
        scalar_s: Some([0x1e22c020, 0x1e22c020]),
        vector_h: None,
        vector_s: None,
    },
    Row {
        name: "fcvt from s/d",
        scalar_h: Some([0x1e23c020, 0x1e23c020]),
        scalar_s: Some([0x1e624020, 0x1e624020]),
        vector_h: None,
        vector_s: None,
    },
    Row {
        name: "fcvtl",
        scalar_h: None,
        scalar_s: None,
        vector_h: Some([0x0e217820, 0x0e217820]),
        vector_s: Some([0x0e617820, 0x0e617820]),
    },
    Row {
        name: "fcvtn",
        scalar_h: None,
        scalar_s: None,
        vector_h: Some([0x0e216820, 0x0e216820]),
        vector_s: Some([0x0e616820, 0x0e616820]),
    },
    Row {
        name: "scvtf",
        scalar_h: Some([0x1ee20020, 0x1ee20020]),
        scalar_s: Some([0x1e220020, 0x1e220020]),
        vector_h: Some([0x4e79d820, 0x4e79d820]),
        vector_s: Some([0x4e21d820, 0x4e21d820]),
    },
    Row {
        name: "ucvtf",
        scalar_h: Some([0x1ee30020, 0x1ee30020]),
        scalar_s: Some([0x1e230020, 0x1e230020]),
        vector_h: Some([0x6e79d820, 0x6e79d820]),
        vector_s: Some([0x6e21d820, 0x6e21d820]),
    },
    Row {
        name: "fcvtzs",
        scalar_h: Some([0x1ef80020, 0x1ef80020]),
        scalar_s: Some([0x1e380020, 0x1e380020]),
        vector_h: Some([0x4ef9b820, 0x4ef9b820]),
        vector_s: Some([0x4ea1b820, 0x4ea1b820]),
    },
    Row {
        name: "fcvtzu",
        scalar_h: Some([0x1ef90020, 0x1ef90020]),
        scalar_s: Some([0x1e390020, 0x1e390020]),
        vector_h: Some([0x6ef9b820, 0x6ef9b820]),
        vector_s: Some([0x6ea1b820, 0x6ea1b820]),
    },
];

/// 1.5, 1.25 and 2.0 in every lane; `fcvt` from a wider type reads `V1` in that type.
fn registers(context: &mut Context, half: bool) {
    let values: [u64; 3] = if half {
        [0x3E00_3E00_3E00_3E00, 0x3D00_3D00_3D00_3D00, 0x4000_4000_4000_4000]
    } else {
        [0x3FC0_0000_3FC0_0000, 0x3FA0_0000_3FA0_0000, 0x4000_0000_4000_0000]
    };
    for (reg, v) in values.into_iter().enumerate() {
        context.vregs[reg + 1] = [v, v];
    }
    context.regs[1] = 12345;
}

fn measure(words: [u32; 2], half: bool, fpcr: u32, turns: u64) -> f64 {
    let mut jit = Jit::new(Options::default()).unwrap();
    let mem = FlatMemory::new().unwrap();
    let mut code: Vec<u32> = (0..PER_TURN).map(|i| words[i as usize % 2]).collect();
    code.push(SUBS);
    // `b.ne` back to the start.
    let back = -(code.len() as i32);
    code.push(0x5400_0001 | ((back as u32 & 0x7_FFFF) << 5));
    code.push(BRK);
    for (i, w) in code.iter().enumerate() {
        mem.write_bytes(CODE + 4 * i as u64, &w.to_le_bytes());
    }
    let mut best = f64::MAX;
    for _ in 0..3 {
        let mut context = Context::default();
        context.pc = CODE;
        context.fpcr = fpcr;
        context.regs[2] = turns;
        registers(&mut context, half);
        let start = Instant::now();
        match jit.run(&mut context, &mem) {
            Ok(Exit::Exception { .. }) => {}
            other => panic!("exit {other:?}"),
        }
        best = best.min(start.elapsed().as_secs_f64() * 1e9 / (turns * u64::from(PER_TURN)) as f64);
    }
    best
}

fn main() {
    println!("| operation | H helper | H inline | S | 8H helper | 8H inline | 4S |");
    println!("|---|---:|---:|---:|---:|---:|---:|");
    for row in ROWS {
        let time = |words: Option<[u32; 2]>, half, fpcr| {
            words.map_or("-".to_string(), |w| format!("{:.2}", measure(w, half, fpcr, 1_000_000)))
        };
        // The wide source of `fcvt h, s` and `fcvtn` is in single precision.
        let narrowing = matches!(row.name, "fcvt from s/d" | "fcvtn");
        println!(
            "| {} | {} | {} | {} | {} | {} | {} |",
            row.name,
            time(row.scalar_h, !narrowing, FPCR_DN),
            time(row.scalar_h, !narrowing, 0),
            time(row.scalar_s, false, 0),
            time(row.vector_h, !narrowing, FPCR_DN),
            time(row.vector_h, !narrowing, 0),
            time(row.vector_s, false, 0),
        );
    }
}
