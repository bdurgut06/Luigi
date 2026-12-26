//! M4 exit criterion: bare-metal AArch64 kernels covering EL0/EL1 transitions, exceptions, ID registers,
//! TTBR0/TTBR1 views, `#GP` holes, TBI0, faults, `AT`/`PAR_EL1`, `DC ZVA`, ASID/`TLBI`, P-1 permissions
//! (`PXN`/`UXN`/implicit PXN/`WXN`/`PAN`/`LDTR`/`STTR` soft-TLB/ring-3 EL0), PL011 UART, generic timer, `WFI`,
//! GICv2 PPI/SGI, and PSCI `SYSTEM_OFF` execute inside KVM via `luigi-vmm` + `luigi-harness`.

use std::path::{Path, PathBuf};
use std::process::Command;

use luigi_harness::devices::HarnessDevices;
use luigi_harness::elf;
use luigi_testvec::watchdog::Watchdog;
use luigi_vmm::{Machine, MachineConfig, StopReason};

const RAM_BASE: u64 = 0x4000_0000;
const RAM_SIZE: usize = 64 << 20;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn build_kernel(name: &str) -> PathBuf {
    let root = workspace_root();
    let out_dir = root.join("target/luigi/m4-tests");
    std::fs::create_dir_all(&out_dir).expect("cannot create m4 test dir");
    let out_elf = out_dir.join(format!("{name}.elf"));

    let status = Command::new("clang")
        .args([
            "--target=aarch64-none-elf",
            "-march=armv8.1-a",
            "-mgeneral-regs-only",
            // The programs start with the MMU off, where unaligned accesses fault.
            "-mstrict-align",
            "-ffreestanding",
            "-fno-builtin",
            "-nostdlib",
            "-static",
            "-fno-pic",
            "-fno-stack-protector",
            "-O2",
            "-fuse-ld=lld",
            "-I",
        ])
        .arg(root.join("tests/baremetal/m4"))
        .arg("-T")
        .arg(root.join("tests/baremetal/common/link.ld"))
        .arg(root.join("tests/baremetal/common/crt0.S"))
        .arg(root.join("tests/baremetal/m4/vectors.S"))
        .arg(root.join(format!("tests/baremetal/m4/{name}.c")))
        .arg("-o")
        .arg(&out_elf)
        .status()
        .expect("failed to invoke clang");
    assert!(status.success(), "clang failed building {name}.elf");
    out_elf
}

fn run_kernel(name: &str, expected_banner: &str) -> String {
    let _watchdog = Watchdog::new(name);
    let elf_path = build_kernel(name);
    let bytes = std::fs::read(&elf_path).expect("cannot read compiled kernel ELF");
    let image = elf::parse(&bytes).expect("invalid ELF");

    let mut vm = Machine::new(MachineConfig {
        ram_base: RAM_BASE,
        ram_size: RAM_SIZE,
        max_insns: 64,
        optimize: true,
        max_regs: luigi_x86::ALLOCATABLE.len(),
        trap_brk_to_host: false,
        trap_hvc_to_host: true,
        ..MachineConfig::default()
    })
    .expect("cannot create KVM machine");

    for seg in &image.segments {
        vm.write_ram(seg.vaddr, &seg.data);
    }
    vm.context_mut().pc = image.entry;

    let mut devices = HarnessDevices::new(false);
    let stop = vm.run(&mut devices).expect("VM execution failed");
    let uart = String::from_utf8_lossy(devices.uart.output()).into_owned();
    assert_eq!(stop, StopReason::Stop, "unexpected stop {stop:?}; UART:\n{uart}");
    assert_eq!(
        devices.exit_code,
        Some(0),
        "{name} exited with {:?}; UART:\n{uart}",
        devices.exit_code
    );
    assert!(
        uart.contains(expected_banner),
        "{name} missing `{expected_banner}`; UART:\n{uart}"
    );
    uart
}

#[test]
#[ignore = "requires /dev/kvm and clang+lld"]
fn m4_asid_a1_cow() {
    run_kernel("asid_a1_cow", "ASID_A1_COW_PASS");
}

#[test]
#[ignore = "requires /dev/kvm and clang+lld"]
fn m4_el_exceptions() {
    run_kernel("el_exceptions", "EL_EXC_PASS");
}

#[test]
#[ignore = "requires /dev/kvm and clang+lld"]
fn m4_mmu_views_and_faults() {
    let out = run_kernel("mmu_views_and_faults", "MMU_VIEWS_PASS");
    assert!(out.contains("MMU_ON"), "missing MMU_ON banner:\n{out}");
}

#[test]
#[ignore = "requires /dev/kvm and clang+lld"]
fn m4_el0_low_shadow() {
    run_kernel("el0_low_shadow", "EL0_LOW_SHADOW_PASS");
}

#[test]
#[ignore = "requires /dev/kvm and clang+lld"]
fn m4_el0_wild_pointers() {
    run_kernel("el0_wild_pointers", "WILD_POINTERS_PASS");
}

#[test]
#[ignore = "requires /dev/kvm and clang+lld"]
fn m4_permissions_p1() {
    run_kernel("permissions_p1", "PERM_P1_PASS");
}

#[test]
#[ignore = "requires /dev/kvm and clang+lld"]
fn m4_shared_code() {
    run_kernel("shared_code", "SHARED_CODE_PASS");
}

#[test]
#[ignore = "requires /dev/kvm and clang+lld"]
fn m4_soft_tlb() {
    run_kernel("soft_tlb", "SOFT_TLB_PASS");
}

#[test]
#[ignore = "requires /dev/kvm and clang+lld"]
fn m4_tlbi_va() {
    run_kernel("tlbi_va", "TLBI_VA_PASS");
}

#[test]
#[ignore = "requires /dev/kvm and clang+lld"]
fn m4_inline_sysregs() {
    run_kernel("inline_sysregs", "INLINE_SYSREGS_PASS");
}

#[test]
#[ignore = "requires /dev/kvm and clang+lld"]
fn m4_timer_uart_gic() {
    run_kernel("timer_uart_gic", "TIMER_UART_GIC_PASS");
}

#[test]
#[ignore = "requires /dev/kvm and clang+lld"]
fn m5_fp_atomics() {
    run_kernel("m5_fp_atomics", "M5_FP_ATOMICS_PASS");
}

#[test]
#[ignore = "requires /dev/kvm and clang+lld"]
fn m6_timer_seq() {
    run_kernel("m6_timer_seq", "M6_TIMER_SEQ_PASS");
}
