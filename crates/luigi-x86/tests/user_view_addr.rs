//! Checks the user-view address transform emitted for EL0 memory accesses.

use iced_x86::{Decoder, DecoderOptions, Mnemonic, Register};

use luigi_x86::{ALLOCATABLE, Config, MemMode, compile};

const LOAD_REGION: &str = "\
region 0x40000000
b0:
  v0:i64 = get_reg x1
  v1:i64 = load v0
  set_reg x0, v1
  exit_direct 0x40000004
";

fn compile_load(tbi: bool) -> Vec<u8> {
    let region = luigi_ir::text::parse(LOAD_REGION).expect("parse load region");
    compile(
        &region,
        &Config {
            mem_mode: MemMode::UserView { tbi },
            max_regs: ALLOCATABLE.len() - 1,
            ..Config::default()
        },
    )
    .expect("compile user-view load")
    .code
}

fn check_transform(tbi: bool) {
    let code = compile_load(tbi);
    let mut dec = Decoder::with_ip(64, &code, 0, DecoderOptions::NONE);
    let mut insns = Vec::new();
    while dec.can_decode() {
        let i = dec.decode();
        insns.push((i.mnemonic(), i.memory_segment() == Register::GS));
    }

    let btc = insns.iter().position(|&(m, _)| m == Mnemonic::Btc).expect("btc 47");
    let sub = insns.iter().position(|&(m, _)| m == Mnemonic::Sub).expect("sub 2^47");
    let gs = insns.iter().position(|&(_, gs)| gs).expect("gs memory access");
    assert!(sub > btc, "sub must follow btc");
    if !tbi {
        let or = insns.iter().position(|&(m, _)| m == Mnemonic::Or).expect("poison or");
        assert!(sub > or, "sub must follow the !tbi poison or");
    }
    assert_eq!(sub + 1, gs, "sub must be directly before the gs access");
}

#[test]
fn user_view_addr_subtracts_after_btc_and_poison() {
    check_transform(false);
    check_transform(true);
}
