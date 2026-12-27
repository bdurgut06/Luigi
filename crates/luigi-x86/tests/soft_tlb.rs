//! The inline software-TLB lookup for `LDTR`/`STTR` must compare all 64 bits of the tag.

use iced_x86::{Decoder, DecoderOptions, Mnemonic, OpKind, Register};
use luigi_x86::{Config, MemMode, abi, compile};

const LOAD: &str = "region 0x40000000
b0:
  v0:i64 = get_reg x1
  v1:i64 = load.unpriv v0
  set_reg x0, v1
  exit_direct 0x40000004
";

const STORE: &str = "region 0x40000000
b0:
  v0:i64 = get_reg x1
  v1:i64 = get_reg x0
  store.unpriv v0, v1
  exit_direct 0x40000004
";

/// Entries hold the full page address, so a 32-bit instruction, which clears bits 63:32 of the tag register, makes
/// every access above 4 GiB miss. That is invisible except in speed.
fn check_tag(text: &str) {
    let region = luigi_ir::text::parse(text).expect("parse region");
    let cfg = Config {
        mem_mode: MemMode::KernelView,
        ..Config::default()
    };
    let code = compile(&region, &cfg).expect("compile").code;
    let insns: Vec<_> = Decoder::with_ip(64, &code, 0, DecoderOptions::NONE)
        .into_iter()
        .collect();
    let compare = insns
        .iter()
        .position(|i| {
            i.mnemonic() == Mnemonic::Cmp && i.op0_register() == Register::RAX && i.op1_kind() == OpKind::Memory
        })
        .expect("64-bit tag compare with the entry");
    let start = insns[..compare]
        .iter()
        .rposition(|i| i.mnemonic() == Mnemonic::Mov && matches!(i.op0_register(), Register::RAX | Register::EAX))
        .expect("address copied to the tag register");
    for i in &insns[start..compare] {
        assert_eq!(i.op0_register(), Register::RAX, "{:?} truncates the tag", i.mnemonic());
    }
}

#[test]
fn soft_tlb_tag_is_64_bits() {
    check_tag(LOAD);
    check_tag(STORE);
}

/// Whether a plain EL1 load at `pc` looks up the software TLB, and the tag bits it asks for.
fn tag_bits_of_plain_load(pc: u64) -> Option<u64> {
    let text = LOAD
        .replace("load.unpriv", "load")
        .replace("0x40000000", &format!("{pc:#x}"))
        .replace("0x40000004", &format!("{:#x}", pc + 4));
    let region = luigi_ir::text::parse(&text).expect("parse region");
    let cfg = Config {
        mem_mode: MemMode::KernelView,
        ..Config::default()
    };
    let code = compile(&region, &cfg).expect("compile").code;
    Decoder::with_ip(64, &code, 0, DecoderOptions::NONE)
        .into_iter()
        .find(|i| i.mnemonic() == Mnemonic::Or && i.op0_register() == Register::RAX)
        .map(|i| i.immediate(1))
}

#[test]
fn only_low_half_kernel_code_uses_it_for_plain_accesses() {
    assert_eq!(
        tag_bits_of_plain_load(0x4000_0000),
        Some(0b101),
        "valid, privileged, read"
    );
    assert_eq!(tag_bits_of_plain_load(0xFFFF_8000_0000_0000), None);
}

/// If translated code and the stub disagreed about the entry of a page, every access would still work, but miss.
#[test]
fn loads_and_stores_use_their_own_entries() {
    let entries = abi::SOFT_TLB_ENTRIES as u64;
    for (text, flip) in [(LOAD, None), (STORE, Some(entries / 2))] {
        let region = luigi_ir::text::parse(text).expect("parse region");
        let cfg = Config {
            mem_mode: MemMode::KernelView,
            ..Config::default()
        };
        let code = compile(&region, &cfg).expect("compile").code;
        let immediate = |mnemonic| {
            Decoder::with_ip(64, &code, 0, DecoderOptions::NONE)
                .into_iter()
                .find(|i| i.mnemonic() == mnemonic && i.op0_register() == Register::ECX)
                .map(|i| i.immediate(1))
        };
        assert_eq!(immediate(Mnemonic::And), Some(entries - 1));
        assert_eq!(immediate(Mnemonic::Xor), flip);
    }
}
