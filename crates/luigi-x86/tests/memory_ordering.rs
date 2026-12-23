//! Codegen checks for containment, the DSB wait bytes, cross-page chain policy, full barriers, and alignment.

use iced_x86::{Decoder, DecoderOptions, Instruction, Mnemonic, OpKind, Register};
use luigi_x86::{Config, MemMode, compile};

fn decode(code: &[u8]) -> Vec<Instruction> {
    Decoder::with_ip(64, code, 0, DecoderOptions::NONE)
        .into_iter()
        .collect()
}

fn compile_text(text: &str, cfg: &Config) -> (Vec<Instruction>, Vec<(usize, u64)>, Vec<luigi_x86::FaultSite>) {
    let region = luigi_ir::text::parse(text).expect("parse");
    let c = compile(&region, cfg).expect("compile");
    (decode(&c.code), c.chain_sites, c.fault_sites)
}

const FENCE_FULL: &str = "region 0x40000000\nb0:\n  fence full\n  exit_direct 0x40000004\n";
const FENCE_TWICE: &str = "region 0x40000000\nb0:\n  fence full\n  fence full\n  exit_direct 0x40000004\n";
const FENCE_DSB: &str = "region 0x40000000\nb0:\n  fence dsb\n  exit_direct 0x40000004\n";

#[test]
fn full_fence_is_a_locked_or_not_mfence() {
    let (insns, _, _) = compile_text(FENCE_FULL, &Config::default());
    assert!(!insns.iter().any(|i| i.mnemonic() == Mnemonic::Mfence));
    let locked: Vec<_> = insns.iter().filter(|i| i.has_lock_prefix()).collect();
    assert_eq!(locked.len(), 1);
    assert_eq!(locked[0].mnemonic(), Mnemonic::Or);
    assert_eq!(locked[0].op0_kind(), OpKind::Memory);
    assert_eq!(locked[0].memory_base(), Register::RSP);
    assert_eq!(locked[0].immediate32(), 0);
}

#[test]
fn a_full_fence_after_a_full_fence_is_elided() {
    let (one, _, _) = compile_text(FENCE_FULL, &Config::default());
    let (two, _, _) = compile_text(FENCE_TWICE, &Config::default());
    assert_eq!(
        one.iter().filter(|i| i.has_lock_prefix()).count(),
        two.iter().filter(|i| i.has_lock_prefix()).count(),
        "two adjacent full fences emit one barrier"
    );
}

#[test]
fn dsb_sets_the_wait_bytes_only_under_the_flag_test() {
    for cfg in [
        Config::default(),
        Config {
            mem_mode: MemMode::KernelView,
            ..Config::default()
        },
    ] {
        let (insns, _, _) = compile_text(FENCE_DSB, &cfg);
        let cmp = insns
            .iter()
            .position(|i| {
                i.mnemonic() == Mnemonic::Cmp
                    && i.op0_kind() == OpKind::Memory
                    && i.memory_base() == Register::R15
                    && i.memory_displacement64() == luigi_x86::abi::ctx::DSB_WAIT as u64
                    && i.op1_kind() == OpKind::Immediate8
                    && i.immediate8() == 0
            })
            .expect("test of dsb_wait against 0");
        let branch = &insns[cmp + 1];
        assert_eq!(branch.mnemonic(), Mnemonic::Je);
        let target = branch.near_branch_target();
        let stores: Vec<_> = insns
            .iter()
            .filter(|i| {
                i.mnemonic() == Mnemonic::Mov
                    && i.op0_kind() == OpKind::Memory
                    && i.memory_base() == Register::R15
                    && matches!(
                        i.memory_displacement64() as i32,
                        luigi_x86::abi::ctx::DSB_WAIT | luigi_x86::abi::ctx::PENDING
                    )
            })
            .collect();
        assert_eq!(stores.len(), 2, "sets dsb_wait and pending");
        assert_eq!(insns[cmp + 2].ip(), branch.ip() + branch.len() as u64);
        // Both stores are after the conditional branch and before its target.
        for s in &stores {
            assert!(s.ip() >= branch.ip() + branch.len() as u64);
            assert!(s.ip() < target);
            assert_eq!(s.op1_kind(), OpKind::Immediate8);
            assert_eq!(
                s.immediate8(),
                if s.memory_displacement64() as i32 == luigi_x86::abi::ctx::DSB_WAIT {
                    2
                } else {
                    1
                }
            );
        }
        let after = insns
            .iter()
            .filter(|i| {
                i.ip() >= target
                    && i.mnemonic() == Mnemonic::Mov
                    && i.op0_kind() == OpKind::Memory
                    && i.memory_base() == Register::R15
                    && matches!(
                        i.memory_displacement64() as i32,
                        luigi_x86::abi::ctx::DSB_WAIT | luigi_x86::abi::ctx::PENDING
                    )
            })
            .count();
        assert_eq!(after, 0, "the stores are only on the dsb_wait != 0 path");
        // The branch target is the exit code after the wait block.
        assert!(target > stores[1].ip());
    }
}

#[test]
fn chain_cross_page_false_never_emits_a_chain_site() {
    let far = "region 0x40000000\nb0:\n  exit_direct 0x40001004\n";
    let near = "region 0x40000000\nb0:\n  exit_direct 0x40000004\n";
    let off = Config {
        chain_cross_page: false,
        ..Config::default()
    };
    let (_, sites, _) = compile_text(far, &off);
    assert!(sites.is_empty());
    let (_, sites, _) = compile_text(near, &off);
    assert_eq!(sites.len(), 1);
    let (_, sites, _) = compile_text(far, &Config::default());
    assert_eq!(sites.len(), 1);
    let (insns, _, _) = compile_text(far, &off);
    assert!(
        !insns
            .iter()
            .any(|i| i.mnemonic() == Mnemonic::Jmp && i.op0_kind() == OpKind::NearBranch64)
    );
}

const STORE_EXCL8: &str = "region 0x0
b0:
  v0:i64 = get_reg x1
  v1:i64 = const 0x1
  v2:i64 = const 0x0
  v3:i32 = store_excl v0, v1, v2, 8
  set_reg x0, v3
  exit_direct 0x4
";

#[test]
fn aligned_atomics_check_alignment_before_lock() {
    let cfg = Config {
        mem_mode: MemMode::KernelView,
        ..Config::default()
    };
    let (insns, _, sites) = compile_text(STORE_EXCL8, &cfg);
    let test = insns
        .iter()
        .position(|i| {
            i.mnemonic() == Mnemonic::Test
                && i.op0_kind() == OpKind::Register
                && i.op0_register() == Register::RDX
                && i.immediate32() == 7
        })
        .expect("alignment test on rdx");
    let lock = insns
        .iter()
        .position(|i| i.has_lock_prefix() && i.mnemonic() == Mnemonic::Cmpxchg)
        .expect("locked cmpxchg");
    assert!(test < lock, "the alignment test precedes the lock");
    assert!(insns[test + 1].mnemonic() == Mnemonic::Jne);
    assert!(insns[test + 1].near_branch_target() > insns[lock].ip());
    assert!(
        sites
            .iter()
            .any(|s| s.va_in_rdx && s.atomic_op == 1 && s.size == 8 && s.is_write),
        "cold alignment fault site"
    );
    // Hosted mode has no fault handler, so it does not emit the check.
    let (hosted, _, _) = compile_text(STORE_EXCL8, &Config::default());
    assert!(
        !hosted
            .iter()
            .any(|i| i.mnemonic() == Mnemonic::Test && i.op0_register() == Register::RDX)
    );
}
