//! Measures the translator alone: `cargo run --release -p luigi-jit --example translate_bench -- IMAGE [BLOCKS]`
//! translates blocks from a raw arm64 image (for example a decompressed kernel `Image`) one after the other. It prints
//! the time per block and a hash of all generated code, which shows whether a change that should only make translation
//! faster also changed its output.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::time::{Duration, Instant};

use luigi_x86::{Config, HostFeatures, MemMode};

const MAX_INSNS: usize = 64;

/// Where the image is mapped: in the kernel's half of the address space.
const BASE: u64 = 0xFFFF_8000_0000_0000;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: translate_bench IMAGE [BLOCKS]");
    let blocks: usize = args.next().map_or(100_000, |n| n.parse().expect("block count"));
    let image = std::fs::read(path).expect("cannot read the image");
    let fetch = |pc: u64| {
        let at = (pc - BASE) as usize;
        image
            .get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
    };
    let host = HostFeatures::detect();
    let mut hash = DefaultHasher::new();
    let (mut pc, mut insns, mut code, mut translated, mut skipped) = (BASE + 0x1_0000, 0u64, 0, 0, 0u32);
    let (mut lift, mut opt, mut gen_) = (Duration::ZERO, Duration::ZERO, Duration::ZERO);
    while translated < blocks && ((pc - BASE) as usize) < image.len() {
        let el = (translated % 4 != 0) as u8; // a quarter of the blocks as user code
        let config = luigi_a64::LiftConfig {
            fp_enabled: true,
            el: Some(el),
            sp_el0_in_use: false,
            smp: false,
            dc_zva: true,
            dc_clean: true,
            check_align: false,
            check_sp: false,
            zva_faults: false,
        };
        let mut len = 0;
        let mut counted = |at: u64| {
            len = len.max(at + 4 - pc);
            fetch(at)
        };
        let page_left = ((0x1000 - (pc & 0xFFF)) / 4) as usize;
        let max = MAX_INSNS.min(page_left);
        let t0 = Instant::now();
        let mut region = if el == 0 {
            luigi_a64::lift_block_relocatable(pc, max, config, &mut counted)
        } else {
            luigi_a64::lift_block_with(pc, max, config, &mut counted)
        };
        let t1 = Instant::now();
        luigi_opt::optimize(&mut region);
        let t2 = Instant::now();
        let mem_mode = if el == 0 {
            MemMode::UserView { tbi: true }
        } else {
            MemMode::KernelView
        };
        let compiled = luigi_x86::compile_owned(
            region,
            &Config {
                mem_mode,
                max_regs: luigi_x86::ALLOCATABLE.len(),
                host,
                chain_cross_page: true,
                counter: None,
            },
        );
        let t3 = Instant::now();
        lift += t1 - t0;
        opt += t2 - t1;
        gen_ += t3 - t2;
        match compiled {
            Ok(c) => {
                c.code.hash(&mut hash);
                format!("{:?}{:?}", c.chain_sites, c.fault_sites).hash(&mut hash);
                code += c.code.len();
            }
            Err(_) => skipped += 1,
        }
        translated += 1;
        insns += len / 4;
        pc += len.max(4);
    }
    let us = |d: Duration| d.as_secs_f64() * 1e6 / translated as f64;
    println!(
        "{translated} blocks ({skipped} not compiled), {:.1} instructions and {:.0} code bytes each",
        insns as f64 / translated as f64,
        code as f64 / translated as f64
    );
    println!(
        "{:.2} us per block: lift {:.2}, optimize {:.2}, compile {:.2}",
        us(lift + opt + gen_),
        us(lift),
        us(opt),
        us(gen_)
    );
    println!("output hash {:016x}", hash.finish());
}
