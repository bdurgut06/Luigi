//! `cargo run --release -p luigi-jit --example profile_code -- [--dump N | --time] PROFILE...` compiles the blocks of
//! `LUIGI_BLOCK_PROFILE` reports again and counts the x86 instructions on their straight paths, weighted by how often
//! each block ran. It needs no VM, so it shows quickly what a change to the lifter, optimizer or backend does to the
//! code of a real workload. `--dump N` also prints the IR and the code of the N heaviest blocks, `--time` measures the
//! translator instead.
//!
//! Side exits are not followed and a block counts as if it always ran to its end, so the totals are only good for
//! comparing builds.

use std::collections::BTreeMap;

use iced_x86::{Decoder, DecoderOptions, Formatter, Instruction, IntelFormatter, Mnemonic, OpKind, Register};
use luigi_x86::{Config, MemMode, abi};

struct Block {
    pc: u64,
    el: u8,
    count: u64,
    words: Vec<u32>,
}

fn parse(text: &str) -> Vec<Block> {
    text.lines()
        .filter_map(|line| {
            let mut fields = line.split_whitespace();
            let pc = u64::from_str_radix(fields.next().filter(|f| f.len() == 16)?, 16).ok()?;
            let el = fields.next()?.strip_prefix("el")?.parse().ok()?;
            let count = fields.next()?.parse().ok()?;
            let words = fields
                .skip(3)
                .map(|w| u32::from_str_radix(w, 16).ok())
                .collect::<Option<_>>()?;
            Some(Block { pc, el, count, words })
        })
        .collect()
}

fn compile(block: &Block) -> (String, Vec<u8>) {
    let region = optimized(block);
    let ir = luigi_ir::text::print(&region);
    (ir, generate(block, region))
}

fn optimized(block: &Block) -> luigi_ir::Region {
    let config = luigi_a64::LiftConfig {
        fp_enabled: true,
        el: Some(block.el),
        sp_el0_in_use: false,
        smp: false,
        dc_zva: true,
        dc_clean: true,
        check_align: false,
        check_sp: true,
        zva_faults: false,
    };
    // The report lists the words in the order in which the lifter fetched them, across branches.
    let mut words = block.words.iter().copied();
    let fetch = &mut |_: u64| words.next();
    let mut region = if block.el == 0 {
        luigi_a64::lift_block_relocatable(block.pc, block.words.len(), config, fetch)
    } else {
        luigi_a64::lift_block_with(block.pc, block.words.len(), config, fetch)
    };
    luigi_opt::optimize(&mut region);
    region
}

fn generate(block: &Block, region: luigi_ir::Region) -> Vec<u8> {
    let mem_mode = if block.el == 0 {
        MemMode::UserDirect
    } else {
        MemMode::KernelView
    };
    let config = Config {
        mem_mode,
        ..Config::default()
    };
    luigi_x86::compile_owned(region, &config).expect("codegen").code
}

/// Prints the time that the lifter and optimizer, and the backend, take for each guest instruction. The best of many
/// rounds counts.
fn time(path: &str, blocks: &[Block]) {
    let guest: usize = blocks.iter().map(|b| b.words.len()).sum();
    let mut best = [f64::MAX; 2];
    for _ in 0..200 {
        let start = std::time::Instant::now();
        let regions: Vec<_> = blocks.iter().map(optimized).collect();
        let lifted = start.elapsed();
        for (block, region) in blocks.iter().zip(regions) {
            std::hint::black_box(generate(block, region));
        }
        let total = start.elapsed();
        for (best, t) in best.iter_mut().zip([lifted, total - lifted]) {
            *best = best.min(t.as_nanos() as f64 / guest as f64);
        }
    }
    println!(
        "{path}: lift+optimize {:.0} ns, backend {:.0} ns per guest instruction",
        best[0], best[1]
    );
}

/// The instructions up to the first unconditional jump: the path on which no side exit is taken.
fn straight_path(code: &[u8]) -> Vec<Instruction> {
    let mut path = Vec::new();
    for inst in Decoder::with_ip(64, code, 0, DecoderOptions::NONE) {
        path.push(inst);
        if inst.mnemonic() == Mnemonic::Jmp {
            break;
        }
    }
    path
}

fn category(inst: &Instruction) -> &'static str {
    let memory = (0..inst.op_count()).any(|i| inst.op_kind(i) == OpKind::Memory);
    let writes = inst.op_count() > 0 && inst.op0_kind() == OpKind::Memory;
    let context = memory && inst.memory_base() == Register::R15;
    let offset = inst.memory_displacement64() as i32;
    let flags = offset == abi::ctx::FLAGS || offset == abi::ctx::FLAGS + 1;
    match inst.mnemonic() {
        Mnemonic::Nop => "nop",
        Mnemonic::Lahf | Mnemonic::Sahf | Mnemonic::Seto | Mnemonic::Cmc | Mnemonic::Pext | Mnemonic::Pdep => {
            "flags: convert"
        }
        _ if context && flags && writes && inst.mnemonic() == Mnemonic::Mov => "flags: save",
        _ if context && flags => "flags: load/test",
        Mnemonic::Mov if context && writes => "register: save",
        Mnemonic::Mov if context => "register: load",
        _ if context && inst.mnemonic() == Mnemonic::Cmp => "context: check",
        _ if context => "context: other",
        Mnemonic::Mov if memory && inst.memory_base() == Register::RSP => "spill",
        _ if memory && inst.memory_index() == Register::R14 => "guest memory",
        Mnemonic::Lea if inst.memory_displacement64() == 0x100 && inst.op0_register() == Register::EAX => {
            "flags: convert"
        }
        Mnemonic::Mov if inst.op1_kind() == OpKind::Register => "register move",
        Mnemonic::Jmp => "jmp",
        _ if inst.op_count() == 1 && matches!(inst.op0_kind(), OpKind::NearBranch64) => "jcc",
        _ => "other",
    }
}

fn main() {
    let mut args = std::env::args().skip(1).peekable();
    let dump: usize = match args.next_if(|a| a == "--dump") {
        Some(_) => args.next().and_then(|n| n.parse().ok()).expect("--dump N"),
        None => 0,
    };
    let timed = args.next_if(|a| a == "--time").is_some();
    for path in args {
        let mut blocks = parse(&std::fs::read_to_string(&path).expect("readable profile"));
        if timed {
            time(&path, &blocks);
            continue;
        }
        blocks.sort_by_key(|b| std::cmp::Reverse(b.count * b.words.len() as u64));
        let (mut guest, mut host, mut bytes) = (0u64, 0u64, 0u64);
        let mut by_category: BTreeMap<&str, u64> = BTreeMap::new();
        for (i, block) in blocks.iter().enumerate() {
            let (ir, code) = compile(block);
            let path = straight_path(&code);
            guest += block.count * block.words.len() as u64;
            host += block.count * path.len() as u64;
            bytes += code.len() as u64;
            for inst in &path {
                *by_category.entry(category(inst)).or_default() += block.count;
            }
            if i < dump {
                println!(
                    "---- {:x} el{} count {} insns {}\n{ir}",
                    block.pc,
                    block.el,
                    block.count,
                    block.words.len()
                );
                let mut formatter = IntelFormatter::new();
                for inst in &path {
                    let mut text = String::new();
                    formatter.format(inst, &mut text);
                    println!("{:4x}: {text:<44} ; {}", inst.ip(), category(inst));
                }
            }
        }
        println!(
            "{path}: {} blocks, {:.3} host instructions per guest instruction, {bytes} bytes of code",
            blocks.len(),
            host as f64 / guest as f64
        );
        let mut rows: Vec<_> = by_category.into_iter().collect();
        rows.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        for (name, n) in rows {
            println!(
                "  {name:<18} {:.3}  {:5.1} %",
                n as f64 / guest as f64,
                100.0 * n as f64 / host as f64
            );
        }
    }
}
