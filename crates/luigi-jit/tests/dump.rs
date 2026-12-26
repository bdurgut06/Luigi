//! `LUIGI_DUMP_A64="8b2140e4 2a0103ee ..." [LUIGI_EL=0|1] cargo test -p luigi-jit --test dump -- --nocapture` prints
//! the code that the VM would run for a block of arm64 instruction words (for example from a block profile).

use iced_x86::{Decoder, DecoderOptions, Formatter, IntelFormatter};
use luigi_x86::{Config, MemMode};

#[test]
fn dump() {
    let Ok(words) = std::env::var("LUIGI_DUMP_A64") else {
        return;
    };
    let words: Vec<u32> = words
        .split_whitespace()
        .map(|w| u32::from_str_radix(w, 16).expect("hexadecimal instruction words"))
        .collect();
    let el: u8 = std::env::var("LUIGI_EL").map_or(0, |s| s.parse().expect("0 or 1"));
    let pc = if el == 0 { 0x40_0400 } else { 0xFFFF_8000_0800_0400 };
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
    let fetch = &mut |at: u64| words.get((at.wrapping_sub(pc) / 4) as usize).copied();
    let mut region = if el == 0 {
        luigi_a64::lift_block_relocatable(pc, words.len(), config, fetch)
    } else {
        luigi_a64::lift_block_with(pc, words.len(), config, fetch)
    };
    luigi_opt::optimize(&mut region);
    println!("{}", luigi_ir::text::print(&region));
    let mem_mode = if el == 0 {
        MemMode::UserDirect
    } else {
        MemMode::KernelView
    };
    let compiled = luigi_x86::compile(
        &region,
        &Config {
            mem_mode,
            ..Config::default()
        },
    )
    .expect("codegen");
    let mut decoder = Decoder::with_ip(64, &compiled.code, 0, DecoderOptions::NONE);
    let mut formatter = IntelFormatter::new();
    while decoder.can_decode() {
        let inst = decoder.decode();
        let mut text = String::new();
        formatter.format(&inst, &mut text);
        println!("{:4x}: {text}", inst.ip());
    }
}
