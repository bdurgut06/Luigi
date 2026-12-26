//! M3 exit criterion: M2 per-instruction vectors, loop+chaining, trace ring, and panic reporting execute
//! correctly inside a KVM virtual machine via `luigi-stub` and the host JIT.

use luigi_testvec::watchdog::Watchdog;
use luigi_testvec::{CODE_BASE, DATA_BASE, DATA_SIZE, SLOT, shipped_vectors};
use luigi_vmm::{Machine, MachineConfig, NoDevices, StopReason, VmmError};

const RAM_BASE: u64 = 0x4000_0000;
const RAM_SIZE: usize = 300 << 20; // covers CODE_BASE (0x4000_0000) through DATA_BASE + DATA_SIZE (0x5000_2000)

fn m3_machine(max_insns: usize, optimize: bool, max_regs: usize) -> Machine {
    m3_machine_with_cpacr(max_insns, optimize, max_regs, 3 << 20)
}

fn m3_machine_with_cpacr(max_insns: usize, optimize: bool, max_regs: usize, cpacr_el1: u64) -> Machine {
    Machine::new(MachineConfig {
        ram_base: RAM_BASE,
        ram_size: RAM_SIZE,
        max_insns,
        optimize,
        max_regs,
        trap_brk_to_host: true,
        trap_hvc_to_host: true,
        cpacr_el1,
        ..MachineConfig::default()
    })
    .expect("failed to create KVM machine")
}

/// An [`m3_machine`] with the MMU on and the RAM mapped as Normal memory. Some vectors access unaligned addresses, which
/// fault with the MMU off.
fn vector_machine(optimize: bool, max_regs: usize) -> Machine {
    /// Level 1 and level 2 tables, in RAM that the vectors do not use.
    const TABLES: u64 = 0x5200_0000;
    let mut vm = m3_machine(1, optimize, max_regs);
    let level2 = TABLES + 0x1000;
    vm.write_ram(TABLES + (RAM_BASE >> 30) * 8, &(level2 | 0b11).to_le_bytes());
    for i in 0..512 {
        let pa = RAM_BASE + (i << 21);
        // `LDTR` and `STTR` need data that EL0 can access, and EL1 cannot run code that EL0 can write.
        let el0 = (pa >= DATA_BASE) as u64;
        let block = pa | 1 << 10 | 0b11 << 8 | el0 << 6 | 0b01; // AF, Inner Shareable, AP[1], `AttrIndx` 0
        vm.write_ram(level2 + i * 8, &block.to_le_bytes());
    }
    let ps = vm.priv_state_mut();
    ps.mair_el1 = 0xFF;
    ps.tcr_el1 = 25 | 1 << 23; // T0SZ: 39 bits, so level 1 is the root. EPD1.
    ps.ttbr0_el1 = TABLES;
    ps.sctlr_el1 |= 1;
    vm
}

#[test]
#[ignore = "requires /dev/kvm"]
fn m3_vectors_in_kvm_optimized() {
    run_vectors_in_kvm("m3_vectors_in_kvm_optimized", true, luigi_x86::ALLOCATABLE.len());
}

#[test]
#[ignore = "requires /dev/kvm"]
fn m3_vectors_in_kvm_unoptimized() {
    run_vectors_in_kvm("m3_vectors_in_kvm_unoptimized", false, luigi_x86::ALLOCATABLE.len());
}

#[test]
#[ignore = "requires /dev/kvm"]
fn m3_vectors_in_kvm_one_register() {
    run_vectors_in_kvm("m3_vectors_in_kvm_one_register", true, 1);
}

fn run_vectors_in_kvm(name: &str, optimize: bool, max_regs: usize) {
    let watchdog = Watchdog::new(name);
    let vectors = shipped_vectors();
    let mut vm = vector_machine(optimize, max_regs);
    let mut data_out = vec![0u8; DATA_SIZE as usize];
    let mut failures = Vec::new();

    for (idx, v) in vectors.iter().enumerate() {
        watchdog.set_index(idx);
        let mem = v.memory();
        vm.write_ram(CODE_BASE, &mem.code);
        vm.write_ram(DATA_BASE, &mem.data);
        vm.flush_jit();

        let state = v.input().guest_state();
        vm.context_mut().load(&state);
        assert_eq!(vm.context().pc, SLOT);

        match vm.run(&mut NoDevices) {
            Ok(StopReason::Brk { imm: 0, .. }) => {}
            other => {
                failures.push(format!("[{idx}] {}: unexpected exit {other:?}", v.asm));
                if failures.len() >= 10 {
                    break;
                }
                continue;
            }
        }
        vm.read_ram(DATA_BASE, &mut data_out);
        if let Err(e) = v.check(&vm.context().to_state(), &data_out) {
            failures.push(format!("[{idx}] {e}"));
            if failures.len() >= 20 {
                break;
            }
        }
    }

    assert!(
        failures.is_empty(),
        "{} of {} vectors failed in KVM:\n{}",
        failures.len(),
        vectors.len(),
        failures.join("\n")
    );
}

/// The vectors of every instruction form (`tests/a64/features`), on several VMs at once.
#[test]
#[ignore = "requires /dev/kvm"]
fn m3_feature_vectors_in_kvm() {
    let _watchdog = Watchdog::new("m3_feature_vectors_in_kvm");
    luigi_testvec::features::check_advertised(
        || {
            (
                vector_machine(true, luigi_x86::ALLOCATABLE.len()),
                vec![0u8; DATA_SIZE as usize],
            )
        },
        |(vm, data_out), v| {
            let mem = v.memory();
            vm.write_ram(CODE_BASE, &mem.code);
            vm.write_ram(DATA_BASE, &mem.data);
            vm.flush_jit();
            vm.context_mut().load(&v.input().guest_state());
            match vm.run(&mut NoDevices) {
                Ok(StopReason::Brk { imm: 0, .. }) => {}
                other => return Err(format!("line {}: {}: unexpected exit {other:?}", v.line, v.asm)),
            }
            vm.read_ram(DATA_BASE, data_out);
            v.check(&vm.context().to_state(), data_out)
        },
    );
}

/// Same loop + indirect call + direct call program as M2's differential test.
const LOOP: [u32; 11] = [
    0xd2800000, // mov x0, #0
    0xd2800c81, // mov x1, #100
    0x8b010000, // loop: add x0, x0, x1
    0xf1000421, // subs x1, x1, #1
    0x54ffffc1, // b.ne loop
    0x10000082, // adr x2, func
    0xd63f0040, // blr x2
    0x94000002, // bl func
    0xd4200000, // brk #0
    0x91000400, // func: add x0, x0, #1
    0xd65f03c0, // ret
];

#[test]
#[ignore = "requires /dev/kvm"]
fn m3_loop_with_calls_and_trace_in_kvm() {
    let _watchdog = Watchdog::new("m3_loop_with_calls_and_trace_in_kvm");
    let mut vm = m3_machine(64, true, luigi_x86::ALLOCATABLE.len());
    let code: Vec<u8> = LOOP.iter().flat_map(|w| w.to_le_bytes()).collect();
    vm.write_ram(CODE_BASE, &code);
    vm.context_mut().pc = CODE_BASE;

    let stop = vm.run(&mut NoDevices).expect("VM run failed");
    assert_eq!(
        stop,
        StopReason::Brk {
            imm: 0,
            pc: CODE_BASE + 0x20
        }
    );
    let ctx = vm.context();
    assert_eq!(ctx.regs[0], 5050 + 2);
    assert_eq!(ctx.regs[1], 0);
    assert_eq!(ctx.regs[30], CODE_BASE + 0x20);
    assert_eq!(ctx.nzcv(), 0b0110, "Z and C from last subs");

    let trace = vm.drain_trace();
    assert!(!trace.is_empty(), "expected translation events in trace ring");
    assert!(vm.jit_stats().translations >= 3);
}

#[test]
#[ignore = "requires /dev/kvm"]
fn m3_panic_reporting_in_kvm() {
    let _watchdog = Watchdog::new("m3_panic_reporting_in_kvm");
    // Load from an unmapped address inside the Luigi window: stub `#PF` handler detects
    // `in_window(cr2)` and panics cleanly through `ExitCmd::Panic`.
    let mut vm = m3_machine(64, true, luigi_x86::ALLOCATABLE.len());
    let code: Vec<u8> = [0xf9400020u32, 0xd4200000u32] // ldr x0, [x1]; brk #0
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    vm.write_ram(CODE_BASE, &code);
    vm.context_mut().pc = CODE_BASE;
    vm.context_mut().regs[1] = 0xFFFF_8000_7800_0000;
    let err = vm.run(&mut NoDevices).expect_err("expected stub panic");
    match err {
        VmmError::StubPanic(msg) => {
            assert!(msg.contains("Luigi window"), "unexpected panic message: {msg}");
        }
        other => panic!("expected StubPanic, got {other:?}"),
    }
}

#[test]
#[ignore = "requires /dev/kvm"]
fn m3_undeliverable_exception_stops_in_kvm() {
    let _watchdog = Watchdog::new("m3_undeliverable_exception_stops_in_kvm");
    let mut vm = m3_machine_with_cpacr(64, true, luigi_x86::ALLOCATABLE.len(), 0);
    // `fadd s0, s1, s2` with CPACR_EL1.FPEN = 0 traps to VBAR_EL1 + 0x200 = 0x200, where no RAM is mapped.
    let code: Vec<u8> = [0x1e22_2820u32, 0xd420_0000u32]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    vm.write_ram(CODE_BASE, &code);
    vm.context_mut().pc = CODE_BASE;

    let stop = vm.run(&mut NoDevices).expect("VM run failed");
    assert_eq!(
        stop,
        StopReason::Undeliverable {
            pc: CODE_BASE,
            esr: (0x07u64 << 26) | (1 << 25) | 0x01E0_0000,
            elr: CODE_BASE,
        }
    );
}
