//! KVM regression tests for how an external VMM (QEMU) drives the C ABI: vCPU reset, refused exits, memory-map changes
//! during an exit, pausing the clock, dirty logging, and the synchronized register state.

use std::ffi::CStr;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::thread;
use std::time::Duration;

use luigi::*;
use luigi_mmu::el0::{
    CNTKCTL_EL0PCTEN, CNTKCTL_EL0PTEN, CNTKCTL_EL0VCTEN, CNTKCTL_EL0VTEN, SCTLR_DZE, SCTLR_NTWE, SCTLR_NTWI, SCTLR_UCI,
    SCTLR_UCT, SCTLR_UMA,
};
use luigi_mmu::proto::{PSTATE_DAIF_MASK, PSTATE_EL0T, PSTATE_EL1H};
use luigi_mmu::walk::{SCTLR_M, TCR_EPD1};
use luigi_testvec::watchdog::Watchdog;
use luigi_vmm::{ExternalConfig, ExternalMachine, VmmExit};

/// Main RAM: code at the start, exception vectors at `VBAR`, data from `DATA` on.
const RAM: u64 = 0x4000_0000;
const VBAR: u64 = RAM + 0x1_0000;
const DATA: u64 = RAM + 0x10_0000;
/// Second RAM region, in another 1 GiB so that it needs its own page tables.
const RAM2: u64 = 0x8000_0000;
const REGION_SIZE: usize = 4 << 20;
const MMIO: u64 = 0x0900_0000;
const ROM: u64 = 0x9000_0000;

const TWO_MIB: usize = 2 << 20;
/// `HVC #7` in the exception handler reports a taken exception.
const HANDLER_IMM: u64 = 7;

const HVC0: u32 = 0xD400_0002;
const EXCEPTION_HANDLER: &[u32] = &[
    0xD538_520A, // mrs x10, esr_el1
    0xD538_600B, // mrs x11, far_el1
    0xD538_402C, // mrs x12, elr_el1
    0xD400_00E2, // hvc #7
    0x1400_0000, // b .
];

const EC_DATA_ABORT_EL1: u64 = 0x25;
const ESR_IL: u64 = 1 << 25;
const ESR_WNR: u64 = 1 << 6;

/// A 2 MiB aligned anonymous mapping that stays alive for the whole test process.
fn alloc_region() -> *mut u8 {
    // SAFETY: fresh anonymous RW mapping, checked below.
    let p = unsafe {
        libc::mmap(
            ptr::null_mut(),
            REGION_SIZE + TWO_MIB,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    assert_ne!(p, libc::MAP_FAILED, "mmap failed");
    (p as usize).next_multiple_of(TWO_MIB) as *mut u8
}

struct TestVm {
    vm: *mut LuigiVm,
    vcpu: *mut LuigiVcpu,
    ram: *mut u8,
    ram2: *mut u8,
    _watchdog: Watchdog,
}

impl TestVm {
    fn new() -> TestVm {
        let cfg = LuigiVmConfig {
            max_insns: 32,
            optimize: 1,
            max_regs: 0,
            trap_brk: 0,
            trap_hvc: 1,
            cntfrq_hz: 62_500_000,
            max_vcpus: 1,
            default_cache: 0,
        };
        // SAFETY: valid config pointer.
        let vm = unsafe { luigi_vm_create(&cfg) };
        assert!(!vm.is_null(), "luigi_vm_create: {}", last_err());
        // SAFETY: valid `vm`.
        let vcpu = unsafe { luigi_vcpu_create(vm, 0) };
        assert!(!vcpu.is_null(), "luigi_vcpu_create: {}", last_err());
        let t = TestVm {
            vm,
            vcpu,
            ram: alloc_region(),
            ram2: alloc_region(),
            _watchdog: Watchdog::new(std::thread::current().name().unwrap_or("external_vmm_kvm")),
        };
        t.map(RAM, t.ram);
        t.map(RAM2, t.ram2);
        for vector in (0..0x800).step_by(0x80) {
            t.code(VBAR + vector, EXCEPTION_HANDLER);
        }
        t
    }

    fn map(&self, pa: u64, host: *mut u8) {
        // SAFETY: `host` points to `REGION_SIZE` bytes that are never unmapped.
        check(unsafe { luigi_mem_map(self.vm, pa, host, REGION_SIZE as u64, 0) });
    }

    fn unmap(&self, pa: u64) {
        // SAFETY: valid `vm`.
        check(unsafe { luigi_mem_unmap(self.vm, pa, REGION_SIZE as u64) });
    }

    fn host_ptr(&self, pa: u64) -> *mut u8 {
        let (base, start) = if pa >= RAM2 { (self.ram2, RAM2) } else { (self.ram, RAM) };
        let off = (pa - start) as usize;
        assert!(off < REGION_SIZE);
        // SAFETY: `off` is inside the region.
        unsafe { base.add(off) }
    }

    fn write64(&self, pa: u64, val: u64) {
        // SAFETY: inside guest RAM, and the vCPU is not running.
        unsafe { self.host_ptr(pa).cast::<u64>().write_volatile(val) };
    }

    fn read64(&self, pa: u64) -> u64 {
        // SAFETY: inside guest RAM, and the vCPU is not running.
        unsafe { self.host_ptr(pa).cast::<u64>().read_volatile() }
    }

    fn code(&self, pa: u64, words: &[u32]) {
        for (i, w) in words.iter().enumerate() {
            // SAFETY: inside guest RAM, and the vCPU is not running.
            unsafe { self.host_ptr(pa + i as u64 * 4).cast::<u32>().write_volatile(*w) };
        }
    }

    fn state(&self) -> LuigiVcpuState {
        let mut st = LuigiVcpuState::default();
        // SAFETY: valid pointers.
        check(unsafe { luigi_vcpu_get_state(self.vcpu, &mut st) });
        st
    }

    fn set_state(&self, st: &LuigiVcpuState) {
        // SAFETY: valid pointers.
        check(unsafe { luigi_vcpu_set_state(self.vcpu, st) });
    }

    /// Points the vCPU at `pc` in EL1 with interrupts masked and `x[r] = v` for every pair in `regs`.
    fn start_at(&self, pc: u64, regs: &[(usize, u64)]) {
        let mut st = self.state();
        st.pc = pc;
        st.sp = RAM + 0x8000;
        st.vbar_el1 = VBAR;
        st.pstate = PSTATE_EL1H | PSTATE_DAIF_MASK;
        for &(r, v) in regs {
            st.x[r] = v;
        }
        self.set_state(&st);
    }

    fn run(&self) -> LuigiExit {
        let mut exit = LuigiExit::default();
        // SAFETY: valid pointers.
        let r = unsafe { luigi_vcpu_run(self.vcpu, &mut exit) };
        assert_eq!(r, 0, "luigi_vcpu_run: {}", last_err());
        exit
    }

    /// Runs to the next exit, which must be `HVC #imm`, and returns the registers at that point.
    fn run_to_hvc(&self, imm: u64) -> LuigiVcpuState {
        let exit = self.run();
        assert_eq!(exit.kind, LuigiExitKind::Psci, "{exit:?}");
        let st = self.state();
        assert_eq!(
            exit.addr_or_reg, imm,
            "esr={:#x} far={:#x} elr={:#x}",
            st.x[10], st.x[11], st.x[12]
        );
        st
    }

    fn complete(&self, value: u64) {
        // SAFETY: valid handle.
        check(unsafe { luigi_vcpu_complete_exit(self.vcpu, value) });
    }

    /// Resumes after an `HVC` exit and stops again right behind the instruction, where the state may be replaced.
    fn finish_hvc(&self) {
        self.complete(0);
        // SAFETY: valid handle.
        unsafe { luigi_vcpu_kick(self.vcpu) };
        assert_eq!(self.run().kind, LuigiExitKind::Kick);
    }

    fn fail(&self, esr: u64) {
        // SAFETY: valid handle.
        check(unsafe { luigi_vcpu_fail_exit(self.vcpu, esr) });
    }

    fn reset(&self) {
        // SAFETY: valid handle.
        check(unsafe { luigi_vcpu_reset(self.vcpu) });
    }

    /// Runs the single instruction `insn` until its exit, refuses that exit, and returns `(ESR, FAR)` as seen by the
    /// guest's exception handler.
    fn refuse(&self, insn: u32, regs: &[(usize, u64)], kind: LuigiExitKind, esr: u64) -> (u64, u64) {
        self.reset();
        self.code(RAM, &[insn, HVC0]);
        self.start_at(RAM, regs);
        let exit = self.run();
        assert_eq!(exit.kind, kind, "{exit:?}");
        self.fail(esr);
        let st = self.run_to_hvc(HANDLER_IMM);
        assert_eq!(st.x[12], RAM, "ELR must point at the refused instruction");
        (st.x[10], st.x[11])
    }
}

impl Drop for TestVm {
    fn drop(&mut self) {
        // SAFETY: valid handles, transferred back to Rust exactly once.
        unsafe {
            luigi_vcpu_destroy(self.vcpu);
            luigi_vm_destroy(self.vm);
        }
    }
}

fn last_err() -> String {
    // SAFETY: `luigi_last_error` returns a valid thread-local NUL-terminated string.
    unsafe { CStr::from_ptr(luigi_last_error()) }
        .to_string_lossy()
        .into_owned()
}

#[track_caller]
fn check(r: i32) {
    assert_eq!(r, 0, "{}", last_err());
}

#[test]
#[ignore = "requires /dev/kvm"]
fn reset_with_mmu_off_drops_old_page_tables() {
    let t = TestVm::new();
    t.code(RAM, &[0xF940_0045, HVC0]); // ldr x5, [x2]
    t.code(
        RAM + 0x100,
        &[
            0xF940_0024, // ldr x4, [x1]
            0xF940_0045, // ldr x5, [x2]
            0xF940_0066, // ldr x6, [x3]
            0xF940_00E7, // ldr x7, [x7]
            0xF940_0108, // ldr x8, [x8]
            HVC0,
        ],
    );
    let (a, b) = (DATA, DATA + 0x1000);
    let (c, d) = (RAM2, RAM2 + 0x20_0000);
    for (pa, v) in [(a, 0xAAAA), (b, 0xBBBB), (c, 0xCCCC), (d, 0xDDDD)] {
        t.write64(pa, v);
    }

    t.start_at(RAM, &[(2, a)]);
    assert_eq!(t.run_to_hvc(0).x[5], 0xAAAA);

    for _ in 0..3 {
        t.reset();
        // The last load is just past the second region, so it must reach the VMM as MMIO.
        t.start_at(
            RAM + 0x100,
            &[(1, c), (2, a), (3, d), (7, b), (8, RAM2 + REGION_SIZE as u64)],
        );
        let exit = t.run();
        assert_eq!(exit.kind, LuigiExitKind::Mmio, "{exit:?}");
        assert_eq!(exit.addr_or_reg, RAM2 + REGION_SIZE as u64);
        t.complete(0xEEEE);
        let st = t.run_to_hvc(0);
        assert_eq!(st.x[4..9], [0xCCCC, 0xAAAA, 0xDDDD, 0xBBBB, 0xEEEE]);
    }
}

#[test]
#[ignore = "requires /dev/kvm"]
fn reset_forgets_chained_blocks() {
    let t = TestVm::new();
    // Counts even and odd values of x0 down to 0, through enough small blocks to get them chained.
    let count_loop = [
        0xF100_0400, // loop: subs x0, x0, #1
        0x5400_00C0, // b.eq done
        0x3600_0060, // tbz w0, #0, even
        0x9100_0484, // add x4, x4, #1
        0x17FF_FFFC, // b loop
        0x9100_04A5, // even: add x5, x5, #1
        0x17FF_FFFA, // b loop
    ];
    let mut first = count_loop.to_vec();
    first.push(HVC0);
    t.code(RAM, &first);

    // Same loop three times with a TLBI in between, which makes the stub undo its chain patches.
    let mut second = vec![
        0xD280_0074, // mov x20, #3
        0xD280_1900, // again: mov x0, #200
        0x9400_0007, // bl loop
        0xD508_871F, // tlbi vmalle1
        0xD503_3F9F, // dsb sy
        0xD503_3FDF, // isb
        0xF100_0694, // subs x20, x20, #1
        0x54FF_FF41, // b.ne again
        HVC0,
    ];
    second.extend_from_slice(&count_loop);
    second.push(0xD65F_03C0); // done: ret
    t.code(RAM + 0x1000, &second);

    t.start_at(RAM, &[(0, 200), (4, 0), (5, 0)]);
    let st = t.run_to_hvc(0);
    assert_eq!((st.x[4], st.x[5]), (100, 99));
    for _ in 0..3 {
        t.reset();
        t.start_at(RAM + 0x1000, &[(4, 0), (5, 0)]);
        let st = t.run_to_hvc(0);
        assert_eq!((st.x[4], st.x[5]), (300, 297));
    }
}

#[test]
#[ignore = "requires /dev/kvm"]
fn refused_mmio_raises_external_abort() {
    let t = TestVm::new();
    let abort = EC_DATA_ABORT_EL1 << 26 | ESR_IL | 0x10;
    let load = t.refuse(0xF940_0024, &[(1, MMIO + 8)], LuigiExitKind::Mmio, 0); // ldr x4, [x1]
    assert_eq!(load, (abort, MMIO + 8));
    let store = t.refuse(0xB900_0024, &[(1, MMIO)], LuigiExitKind::Mmio, 0); // str w4, [x1]
    assert_eq!(store, (abort | ESR_WNR, MMIO));
}

#[test]
#[ignore = "requires /dev/kvm"]
fn refused_sysreg_and_calls_raise_exceptions() {
    let t = TestVm::new();
    let undef = ESR_IL;
    let trap = 0x18 << 26 | ESR_IL | 0x1234;

    let mrs = 0xD538_CCA9; // mrs x9, icc_sre_el1
    assert_eq!(t.refuse(mrs, &[], LuigiExitKind::Sysreg, 0).0, undef);
    assert_eq!(t.refuse(mrs, &[], LuigiExitKind::Sysreg, trap).0, trap);
    let msr = 0xD518_4609; // msr icc_pmr_el1, x9
    assert_eq!(t.refuse(msr, &[], LuigiExitKind::Sysreg, 0).0, undef);
    assert_eq!(t.refuse(HVC0, &[], LuigiExitKind::Psci, 0).0, undef);
    let smc = 0xD400_0003; // smc #0
    assert_eq!(t.refuse(smc, &[], LuigiExitKind::Psci, 0).0, undef);

    // The exit names the transfer register, so the VMM can build a full syndrome.
    t.reset();
    t.code(RAM, &[mrs, HVC0]);
    t.start_at(RAM, &[]);
    assert_eq!(t.run().extra, 9);
    t.complete(0x55);
    assert_eq!(t.run_to_hvc(0).x[9], 0x55);

    // With nothing pending there is nothing to refuse.
    t.complete(0);
    // SAFETY: valid handle.
    assert_ne!(unsafe { luigi_vcpu_fail_exit(t.vcpu, 0) }, 0);
}

#[test]
#[ignore = "requires /dev/kvm"]
fn el0_cannot_reach_the_vmm_with_hvc_or_smc() {
    let t = TestVm::new();
    for insn in [HVC0, 0xD400_0003] {
        t.reset();
        t.code(RAM, &[insn]);
        t.start_at(RAM, &[]);
        let mut st = t.state();
        st.pstate = PSTATE_EL0T | PSTATE_DAIF_MASK;
        t.set_state(&st);
        let st = t.run_to_hvc(HANDLER_IMM);
        assert_eq!((st.x[10], st.x[12]), (ESR_IL, RAM));
    }
}

/// Points `st` at page tables for EL0 code: `RAM` is executable and read-only, `RAM2` writable, both at EL0 and EL1.
fn map_for_el0(t: &TestVm, st: &mut LuigiVcpuState) {
    const BLOCK: u64 = 0b01 | 0b11 << 8 | 1 << 10; // 1 GiB block, inner shareable, AF
    const AP_EL0: u64 = 1 << 6;
    const AP_RO: u64 = 1 << 7;
    t.write64(DATA + (RAM >> 30) * 8, RAM | BLOCK | AP_EL0 | AP_RO);
    t.write64(DATA + (RAM2 >> 30) * 8, RAM2 | BLOCK | AP_EL0);
    st.ttbr0_el1 = DATA;
    st.tcr_el1 = 25 | TCR_EPD1; // 39-bit addresses: the walk starts at level 1
    st.mair_el1 = 0xFF;
}

/// Runs `insn` at EL0 with the MMU on and `x1 = RAM2`. Returns the `ESR_EL1` of its exception, or `None` if it
/// completed: the `HVC` behind it is UNDEFINED at EL0.
fn run_at_el0(t: &TestVm, insn: u32, sctlr: u64, cntkctl: u64) -> Option<u64> {
    run_last_at_el0(t, &[insn], sctlr, cntkctl)
}

/// [`run_at_el0`] for the last instruction of `code`; the ones before it must not trap.
fn run_last_at_el0(t: &TestVm, code: &[u32], sctlr: u64, cntkctl: u64) -> Option<u64> {
    let (insn, at) = (code[code.len() - 1], RAM + 4 * (code.len() as u64 - 1));
    t.reset();
    t.code(RAM, code);
    t.code(at + 4, &[HVC0]);
    t.start_at(RAM, &[(1, RAM2)]);
    let mut st = t.state();
    map_for_el0(t, &mut st);
    st.pstate = PSTATE_EL0T | PSTATE_DAIF_MASK;
    st.sctlr_el1 = sctlr | SCTLR_M;
    st.cntkctl_el1 = cntkctl;
    t.set_state(&st);
    let mut exit = t.run();
    while exit.kind == LuigiExitKind::TimerSync {
        exit = t.run();
    }
    assert_eq!(
        (exit.kind, exit.addr_or_reg),
        (LuigiExitKind::Psci, HANDLER_IMM),
        "{insn:#x}: {exit:?}"
    );
    let st = t.state();
    let (esr, elr) = (st.x[10], st.x[12]);
    if elr == at + 4 {
        assert_eq!(esr, ESR_IL, "{insn:#x}");
        return None;
    }
    assert_eq!(elr, at, "{insn:#x}");
    Some(esr)
}

#[test]
#[ignore = "requires /dev/kvm"]
fn el0_needs_permission_for_interrupt_masks_timers_and_caches() {
    let t = TestVm::new();
    const VTEN: u64 = CNTKCTL_EL0VTEN;
    const PTEN: u64 = CNTKCTL_EL0PTEN;
    // (instruction, ISS of its trap, `SCTLR_EL1` bit, `CNTKCTL_EL1` bit)
    for (insn, iss, sctlr, cntkctl) in [
        (0xD53B_4229, 0x32_D125, SCTLR_UMA, 0),        // mrs x9, daif
        (0xD51B_4229, 0x32_D124, SCTLR_UMA, 0),        // msr daif, x9
        (0xD503_42DF, 0x0C_D3E4, SCTLR_UMA, 0),        // msr daifset, #2
        (0xD503_4FFF, 0x0E_D3FE, SCTLR_UMA, 0),        // msr daifclr, #15
        (0xD53B_E009, 0x30_F921, 0, CNTKCTL_EL0VCTEN), // mrs x9, cntfrq_el0
        (0xD53B_E029, 0x32_F921, 0, CNTKCTL_EL0PCTEN), // mrs x9, cntpct_el0
        (0xD53B_E049, 0x34_F921, 0, CNTKCTL_EL0VCTEN), // mrs x9, cntvct_el0
        (0xD53B_E329, 0x32_F927, 0, VTEN),             // mrs x9, cntv_ctl_el0
        (0xD51B_E329, 0x32_F926, 0, VTEN),             // msr cntv_ctl_el0, x9
        (0xD51B_E349, 0x34_F926, 0, VTEN),             // msr cntv_cval_el0, x9
        (0xD51B_E309, 0x30_F926, 0, VTEN),             // msr cntv_tval_el0, x9
        (0xD53B_E229, 0x32_F925, 0, PTEN),             // mrs x9, cntp_ctl_el0
        (0xD51B_E249, 0x34_F924, 0, PTEN),             // msr cntp_cval_el0, x9
        (0xD53B_0029, 0x32_C121, SCTLR_UCT, 0),        // mrs x9, ctr_el0
        (0xD50B_7421, 0x12_DC28, SCTLR_DZE, 0),        // dc zva, x1
        (0xD50B_7A21, 0x12_DC34, SCTLR_UCI, 0),        // dc cvac, x1
        (0xD50B_7B21, 0x12_DC36, SCTLR_UCI, 0),        // dc cvau, x1
        (0xD50B_7E21, 0x12_DC3C, SCTLR_UCI, 0),        // dc civac, x1
        (0xD50B_7521, 0x12_DC2A, SCTLR_UCI, 0),        // ic ivau, x1
    ] {
        let trap = 0x18 << 26 | ESR_IL | iss;
        // Setting every other bit must not help.
        assert_eq!(
            run_at_el0(&t, insn, !sctlr, !cntkctl_group(cntkctl)),
            Some(trap),
            "{insn:#x}"
        );
        assert_eq!(run_at_el0(&t, insn, sctlr, cntkctl), None, "{insn:#x}");
    }
}

/// `CNTFRQ_EL0` is readable with either counter bit, so both have to be off for a trap.
fn cntkctl_group(bit: u64) -> u64 {
    match bit {
        CNTKCTL_EL0VCTEN => CNTKCTL_EL0VCTEN | CNTKCTL_EL0PCTEN,
        bit => bit,
    }
}

#[test]
#[ignore = "requires /dev/kvm"]
fn el1_registers_and_the_pmu_are_undefined_at_el0() {
    let t = TestVm::new();
    for insn in [
        0xD538_0009, // mrs x9, midr_el1
        0xD518_1009, // msr sctlr_el1, x9
        0xD51B_D069, // msr tpidrro_el0, x9
        0xD53B_9D09, // mrs x9, pmccntr_el0
        0xD51B_9E09, // msr pmuserenr_el0, x9
        0xD500_41BF, // msr spsel, #1
        0xD508_751F, // ic iallu
        0xD508_7641, // dc isw, x1
        0xD508_871F, // tlbi vmalle1
    ] {
        assert_eq!(run_at_el0(&t, insn, !0, !0), Some(ESR_IL), "{insn:#x}");
    }
    // Without a PMU (`ID_AA64DFR0_EL1.PMUVer` = 0) its registers do not exist at EL1 either.
    t.reset();
    t.code(RAM, &[0xD53B_9D09]);
    t.start_at(RAM, &[]);
    let st = t.run_to_hvc(HANDLER_IMM);
    assert_eq!((st.x[10], st.x[12]), (ESR_IL, RAM));
}

#[test]
#[ignore = "requires /dev/kvm"]
fn wfi_and_wfe_at_el0_trap_unless_allowed() {
    let t = TestVm::new();
    // The event register is set after `set_state`, so only the second `WFE` waits.
    let cases: [(&[u32], u64, u64); 2] = [
        (&[0xD503_207F], SCTLR_NTWI, 0),
        (&[0xD503_205F, 0xD503_205F], SCTLR_NTWE, 1),
    ];
    for (code, bit, ti) in cases {
        let insn = code[0];
        let trap = 0x01 << 26 | ESR_IL | 0x1E0_0000 | ti;
        assert_eq!(run_last_at_el0(&t, code, !bit, 0), Some(trap), "{insn:#x}");

        t.reset();
        t.code(RAM, code);
        t.code(RAM + 4 * code.len() as u64, &[HVC0]);
        t.start_at(RAM, &[]);
        let mut st = t.state();
        st.pstate = PSTATE_EL0T | PSTATE_DAIF_MASK;
        st.sctlr_el1 = bit;
        t.set_state(&st);
        assert_eq!(t.run().kind, LuigiExitKind::Wfi, "{insn:#x}");
    }
}

#[test]
#[ignore = "requires /dev/kvm"]
fn clearing_dze_stops_translated_dc_zva() {
    let t = TestVm::new();
    let user = RAM + 0x1000;
    t.code(RAM, &[0xD518_1002, 0xD69F_03E0]); // msr sctlr_el1, x2; eret
    t.code(user, &[0xD50B_7421, HVC0]); // dc zva, x1; hvc #0
    // Runs the user code twice with `DZE` set, since the first store changes the form of the user view and with it the
    // translation. Then clears `DZE`, runs it again, and reports the last two syndromes.
    t.code(
        VBAR + 0x400,
        &[
            0xAA04_03E3, // mov x3, x4
            0xD538_5204, // mrs x4, esr_el1
            0xB400_00C5, // cbz x5, 2f
            0xD100_04A5, // sub x5, x5, #1
            0xB500_0045, // cbnz x5, 1f
            0xD518_1006, // msr sctlr_el1, x6
            0xD518_4027, // 1: msr elr_el1, x7
            0xD69F_03E0, // eret
            0xD400_00E2, // 2: hvc #7
        ],
    );
    t.start_at(
        RAM,
        &[(1, RAM2), (2, SCTLR_M | SCTLR_DZE), (5, 2), (6, SCTLR_M), (7, user)],
    );
    let mut st = t.state();
    map_for_el0(&t, &mut st);
    st.elr_el1 = user;
    st.spsr_el1 = PSTATE_EL0T | PSTATE_DAIF_MASK;
    t.set_state(&st);
    t.write64(RAM2, 0x1111);
    let st = t.run_to_hvc(HANDLER_IMM);
    assert_eq!(t.read64(RAM2), 0);
    assert_eq!(st.x[3], ESR_IL, "`DC ZVA` was allowed, and `HVC` is UNDEFINED at EL0");
    assert_eq!(st.x[4], 0x18 << 26 | ESR_IL | 0x12_DC28);
}

#[test]
#[ignore = "requires /dev/kvm"]
fn atomics_on_mmio_abort_instead_of_storing() {
    let t = TestVm::new();
    let ldadd = 0xF824_0025; // ldadd x4, x5, [x1]
    let casp = 0x4824_7C26; // casp x4, x5, x6, x7, [x1]
    for insn in [ldadd, casp] {
        t.reset();
        t.code(RAM, &[insn, HVC0]);
        t.start_at(RAM, &[(1, MMIO)]);
        let st = t.run_to_hvc(HANDLER_IMM);
        assert_eq!(st.x[10] & 0x3F, 0x35, "esr={:#x}", st.x[10]);
        assert_eq!((st.x[11], st.x[12]), (MMIO, RAM));
    }
}

#[test]
#[ignore = "requires /dev/kvm"]
fn atomics_must_be_aligned_and_writable() {
    let t = TestVm::new();
    let rom = alloc_region();
    let sentinel = 0xAAAA_BBBB_CCCC_DDDD;
    // SAFETY: `rom` is a live RW mapping owned by this test, and the vCPU is not running.
    unsafe { rom.cast::<u64>().write_volatile(sentinel) };
    // SAFETY: valid vm, and `rom` stays mapped for the whole test.
    check(unsafe { luigi_mem_map(t.vm, ROM, rom, REGION_SIZE as u64, LUIGI_MEM_READONLY) });

    let ldadd = 0xF824_0025; // ldadd x4, x5, [x1]
    let casp = 0x4824_7C26; // casp x4, x5, x6, x7, [x1]

    // An LSE atomic crossing a page boundary faults on alignment and stores nothing.
    let cross = DATA + 0xFFC;
    let before_lo = 0x1111_1111_1111_1111;
    let before_hi = 0x2222_2222_2222_2222;
    t.write64(DATA + 0xFF8, before_lo);
    t.write64(DATA + 0x1000, before_hi);
    t.reset();
    t.code(RAM, &[ldadd, HVC0]);
    t.start_at(RAM, &[(1, cross), (4, 1), (5, 1)]);
    let st = t.run_to_hvc(HANDLER_IMM);
    assert_eq!((st.x[10] >> 26) & 0x3F, 0x25, "esr={:#x}", st.x[10]);
    assert_eq!(st.x[10] & 0x3F, 0x21, "esr={:#x}", st.x[10]);
    assert_eq!((st.x[11], st.x[12]), (cross, RAM));
    assert_eq!(t.read64(DATA + 0xFF8), before_lo);
    assert_eq!(t.read64(DATA + 0x1000), before_hi);

    // Misaligned atomics on device memory fault on alignment without an MMIO exit.
    for (insn, addr) in [(ldadd, MMIO + 4), (casp, MMIO + 8)] {
        t.reset();
        t.code(RAM, &[insn, HVC0]);
        t.start_at(RAM, &[(1, addr), (4, 1), (5, 1)]);
        let st = t.run_to_hvc(HANDLER_IMM);
        assert_eq!((st.x[10] >> 26) & 0x3F, 0x25, "esr={:#x}", st.x[10]);
        assert_eq!(st.x[10] & 0x3F, 0x21, "esr={:#x}", st.x[10]);
        assert_eq!((st.x[11], st.x[12]), (addr, RAM));
    }

    // An aligned atomic on read-only RAM aborts and leaves it unchanged.
    for insn in [ldadd, casp] {
        t.reset();
        t.code(RAM, &[insn, HVC0]);
        t.start_at(RAM, &[(1, ROM), (4, 1), (5, 1)]);
        let st = t.run_to_hvc(HANDLER_IMM);
        assert_eq!((st.x[10] >> 26) & 0x3F, 0x25, "esr={:#x}", st.x[10]);
        assert_eq!(st.x[10] & 0x3F, 0x35, "esr={:#x}", st.x[10]);
        assert_eq!((st.x[11], st.x[12]), (ROM, RAM));
        // SAFETY: `rom` is still mapped and exclusively owned by this test.
        assert_eq!(unsafe { rom.cast::<u64>().read_volatile() }, sentinel);
    }
}

#[test]
#[ignore = "requires /dev/kvm"]
fn unmap_during_mmio_exit() {
    let t = TestVm::new();
    t.write64(DATA, 0x1111);
    t.write64(RAM2, 0x2222);
    t.code(
        RAM,
        &[
            0xF940_0066, // ldr x6, [x3]
            0xF900_0024, // str x4, [x1]
            0xF940_0045, // ldr x5, [x2]
            0xF940_0066, // ldr x6, [x3]
            HVC0,
        ],
    );
    // The store unmaps the second region (as switching flash to command mode does). The rest of the block still has
    // to run, and must see the region as MMIO although it was mapped a moment ago.
    t.start_at(RAM, &[(1, MMIO), (2, DATA), (3, RAM2)]);
    assert_eq!(t.run().addr_or_reg, MMIO);
    assert_eq!(t.state().pc, RAM);
    t.unmap(RAM2);
    t.complete(0);
    let exit = t.run();
    assert_eq!((exit.kind, exit.addr_or_reg), (LuigiExitKind::Mmio, RAM2));
    t.complete(0x3333);
    let st = t.run_to_hvc(0);
    assert_eq!((st.x[5], st.x[6]), (0x1111, 0x3333));

    // Mapping it again brings the RAM back.
    t.finish_hvc();
    t.map(RAM2, t.ram2);
    t.code(RAM + 0x100, &[0xF940_0066, HVC0]);
    t.start_at(RAM + 0x100, &[]);
    assert_eq!(t.run_to_hvc(0).x[6], 0x2222);
}

#[test]
#[ignore = "requires /dev/kvm"]
fn paused_clock_stands_still() {
    let t = TestVm::new();
    t.code(RAM, &[0xD53B_E024, HVC0]); // mrs x4, cntpct_el0
    let read = || {
        t.start_at(RAM, &[]);
        let v = t.run_to_hvc(0).x[4];
        t.finish_hvc();
        v
    };
    let set_running = |running| {
        // SAFETY: valid handle, and the vCPU is not running.
        check(unsafe { luigi_vm_set_clock_running(t.vm, running) });
    };
    // 62.5 MHz: 200 ms are 12.5 M ticks.
    let before = read();
    set_running(false);
    set_running(false);
    thread::sleep(Duration::from_millis(200));
    set_running(true);
    set_running(true);
    let after = read();
    assert!(after > before);
    assert!(
        after - before < 6_250_000,
        "guest time ran while paused: {}",
        after - before
    );
    thread::sleep(Duration::from_millis(200));
    assert!(read() - after >= 12_000_000, "guest time must run again after resuming");
}

#[test]
#[ignore = "requires /dev/kvm"]
fn dirty_log_reports_guest_writes() {
    let t = TestVm::new();
    let pages = REGION_SIZE / 4096;
    let set = |enable| {
        // SAFETY: valid handle.
        unsafe { luigi_mem_set_dirty_log(t.vm, RAM2, REGION_SIZE as u64, enable) }
    };
    let get = |words: usize| {
        let mut bits = vec![0u64; words];
        // SAFETY: valid handle and `words` writable words.
        let r = unsafe { luigi_mem_get_dirty_log(t.vm, RAM2, REGION_SIZE as u64, bits.as_mut_ptr(), words) };
        let dirty: Vec<usize> = (0..words * 64).filter(|p| bits[p / 64] >> (p % 64) & 1 != 0).collect();
        (r, dirty)
    };
    let words = pages.div_ceil(64);
    let write = |a: u64, b: u64| {
        t.start_at(RAM, &[(1, a), (2, b), (4, 1)]);
        t.run_to_hvc(0);
        t.finish_hvc();
    };
    t.code(RAM, &[0xF900_0024, 0xF900_0044, HVC0]); // str x4, [x1]; str x4, [x2]

    assert_ne!(get(words).0, 0, "tracking is off");
    // Map both pages writable first: tracking must also catch writes through existing mappings.
    write(RAM2 + 0x3000, RAM2 + 0x20_5000);
    check(set(true));
    assert_ne!(get(words - 1).0, 0, "bitmap too small");
    assert_eq!(get(words), (0, vec![]));
    write(RAM2 + 0x3000, RAM2 + 0x20_5000);
    assert_eq!(get(words), (0, vec![3, 0x205]));
    assert_eq!(get(words), (0, vec![]), "fetching clears the log");
    write(RAM2 + 0x3000, DATA);
    assert_eq!(get(words), (0, vec![3]));
    check(set(false));
    assert_ne!(get(words).0, 0);
}

#[test]
#[ignore = "requires /dev/kvm"]
fn el1_registers_reach_the_guest_and_back() {
    let t = TestVm::new();
    t.code(
        RAM,
        &[
            0xD538_D020, // mrs x0, contextidr_el1
            0xD538_7401, // mrs x1, par_el1
            0xD538_A302, // mrs x2, amair_el1
            0xD53A_0003, // mrs x3, csselr_el1
            0xD538_E104, // mrs x4, cntkctl_el1
            0xD530_0245, // mrs x5, mdscr_el1
            0xD530_1186, // mrs x6, oslsr_el1
            0xD538_5107, // mrs x7, afsr0_el1
            0xD538_5128, // mrs x8, afsr1_el1
            HVC0,
        ],
    );
    t.start_at(RAM, &[]);
    let mut st = t.state();
    st.contextidr_el1 = 0x101;
    st.par_el1 = 0x102;
    st.amair_el1 = 0x103;
    st.csselr_el1 = 0x2;
    st.cntkctl_el1 = 0x105;
    st.mdscr_el1 = 0x1000;
    st.oslsr_el1 = 0xA;
    st.afsr0_el1 = 0x108;
    st.afsr1_el1 = 0x109;
    t.set_state(&st);
    assert_eq!(t.state(), st);
    let st = t.run_to_hvc(0);
    assert_eq!(st.x[..9], [0x101, 0x102, 0x103, 0x2, 0x105, 0x1000, 0xA, 0x108, 0x109]);

    t.reset();
    let st = t.state();
    assert_eq!(
        (st.amair_el1, st.csselr_el1, st.mdscr_el1, st.oslsr_el1),
        (0, 0, 0, 0x8)
    );
}

#[test]
#[ignore = "requires /dev/kvm"]
fn kick_stops_at_a_consistent_state() {
    let t = TestVm::new();
    t.code(
        RAM,
        &[
            0x9100_0400, // loop: add x0, x0, #1
            0x9100_0421, // add x1, x1, #1
            0x9100_0442, // add x2, x2, #1
            0x9100_0463, // add x3, x3, #1
            0x17FF_FFFC, // b loop
        ],
    );
    t.start_at(RAM, &[(0, 0), (1, 0), (2, 0), (3, 0)]);
    let vcpu = t.vcpu as usize;
    let mut last = 0;
    for i in 0..200 {
        let kicker = thread::spawn(move || {
            thread::sleep(Duration::from_micros(100 + i * 7));
            // SAFETY: the vCPU outlives this thread, which is joined below; kicking is allowed from any thread.
            unsafe { luigi_vcpu_kick(vcpu as *mut LuigiVcpu) };
        });
        let exit = t.run();
        // Join before any assertion: a failure drops the vCPU, which the kicker still uses.
        kicker.join().expect("kicker panicked");
        assert_eq!(exit.kind, LuigiExitKind::Kick);
        let x = t.state().x;
        assert!(
            x[0] == x[1] && x[1] == x[2] && x[2] == x[3],
            "torn state: {:?}",
            &x[..4]
        );
        assert!(x[0] >= last);
        last = x[0];
    }
    assert!(last > 0);
}

/// A kick raises the stop flag and then sends a signal. If the stub takes the flag just before the signal arrives, the
/// host raises it again, and it is still set after the kick was reported.
#[test]
#[ignore = "requires /dev/kvm"]
fn leftover_stop_flag_is_not_a_shutdown() {
    let _watchdog = Watchdog::new("leftover_stop_flag_is_not_a_shutdown");
    let mut m = ExternalMachine::new(ExternalConfig::default()).expect("cannot create KVM machine");
    let ram = alloc_region();
    // SAFETY: `ram` points to `REGION_SIZE` bytes that are never unmapped, and no vCPU is running.
    unsafe {
        m.map_memory(RAM, ram, REGION_SIZE as u64, false).expect("map");
        ram.cast::<u32>().write_volatile(HVC0);
    }
    m.context_mut().pc = RAM;
    let kick = m.kick_handle();
    kick.kick();
    assert_eq!(m.run_until_exit().expect("run"), VmmExit::Kick);
    m.priv_state().host_stop.store(1, Ordering::Release);
    let exit = m.run_until_exit().expect("run");
    assert!(matches!(exit, VmmExit::Psci { imm: 0, .. }), "{exit:?}");
    // A later kick is still reported.
    kick.kick();
    assert_eq!(m.run_until_exit().expect("run"), VmmExit::Kick);
}

#[test]
#[ignore = "requires /dev/kvm"]
fn undeliverable_exception_idles_until_reset() {
    let t = TestVm::new();
    t.code(RAM, &[0xD420_0000, HVC0]); // brk #0
    t.start_at(RAM, &[]);
    // No memory at address 0, so neither the exception nor the resulting fetch abort can be delivered.
    let mut st = t.state();
    st.vbar_el1 = 0;
    t.set_state(&st);
    for _ in 0..2 {
        let exit = t.run();
        assert_eq!((exit.kind, exit.value), (LuigiExitKind::Wfi, u64::MAX), "{exit:?}");
    }
    // SAFETY: valid handle.
    unsafe { luigi_vcpu_kick(t.vcpu) };
    assert_eq!(t.run().kind, LuigiExitKind::Kick);

    t.reset();
    t.start_at(RAM + 4, &[]);
    t.run_to_hvc(0);
}

#[test]
#[ignore = "requires /dev/kvm"]
fn flush_guest_state_sees_rewritten_code() {
    let t = TestVm::new();
    t.code(RAM, &[0xD280_0024, HVC0]); // mov x4, #1; hvc #0
    t.start_at(RAM, &[]);
    assert_eq!(t.run_to_hvc(0).x[4], 1);
    t.finish_hvc();

    // The host rewrites guest RAM without the guest doing an IC.
    t.code(RAM, &[0xD280_0044, HVC0]); // mov x4, #2; hvc #0
    // SAFETY: valid vm handle, and every vCPU is stopped.
    check(unsafe { luigi_vm_flush(t.vm) });
    t.start_at(RAM, &[]);
    assert_eq!(t.run_to_hvc(0).x[4], 2);
    t.finish_hvc();
}

#[test]
#[ignore = "requires /dev/kvm"]
fn single_step_stops_after_exactly_one_instruction() {
    let t = TestVm::new();
    let step = || {
        // SAFETY: valid vcpu handle.
        check(unsafe { luigi_vcpu_set_debug(t.vcpu, true, false) });
        let exit = t.run();
        // SAFETY: valid vcpu handle, vCPU is stopped at the Debug exit.
        check(unsafe { luigi_vcpu_set_debug(t.vcpu, false, false) });
        exit
    };

    // Plain add.
    t.code(RAM, &[0x9100_0400, HVC0]); // add x0, x0, #1; hvc #0
    t.start_at(RAM, &[(0, 0)]);
    let exit = step();
    assert_eq!((exit.kind, exit.pc), (LuigiExitKind::Debug, RAM + 4), "{exit:?}");
    assert_eq!(t.state().x[0], 1);
    assert_eq!(t.run_to_hvc(0).x[0], 1);
    t.finish_hvc();

    // Taken branch: the target must not run yet, and the skipped instruction must not run at all.
    t.reset();
    t.code(
        RAM,
        &[
            0x1400_0004, // b RAM + 0x10
            0x9100_04A5, // add x5, x5, #1 (skipped)
            0x9100_04A5, // add x5, x5, #1 (skipped)
            0x9100_04A5, // add x5, x5, #1 (skipped)
            0x9100_04C6, // RAM + 0x10: add x6, x6, #1
            HVC0,
        ],
    );
    t.start_at(RAM, &[(5, 0), (6, 0)]);
    let exit = step();
    assert_eq!((exit.kind, exit.pc), (LuigiExitKind::Debug, RAM + 0x10), "{exit:?}");
    let st = t.state();
    assert_eq!((st.x[5], st.x[6]), (0, 0));
    let exit = step();
    assert_eq!((exit.kind, exit.pc), (LuigiExitKind::Debug, RAM + 0x14), "{exit:?}");
    assert_eq!(t.state().x[6], 1);
    assert_eq!(t.run_to_hvc(0).x[6], 1);
    t.finish_hvc();

    // A branch to itself stops after every pass, although translated loops normally stay inside their block.
    t.reset();
    t.code(RAM, &[0xB500_0000, HVC0]); // cbnz x0, RAM; hvc #0
    t.start_at(RAM, &[(0, 1)]);
    for _ in 0..2 {
        let exit = step();
        assert_eq!((exit.kind, exit.pc), (LuigiExitKind::Debug, RAM), "{exit:?}");
    }

    // SVC: one instruction, taking the guest's synchronous exception, before any handler instruction.
    t.reset();
    t.code(RAM, &[0xD400_0001, HVC0]); // svc #0; hvc #0
    t.start_at(RAM, &[(10, 0)]);
    let exit = step();
    assert_eq!((exit.kind, exit.pc), (LuigiExitKind::Debug, VBAR + 0x200), "{exit:?}");
    let st = t.state();
    assert_eq!((st.x[10], st.elr_el1), (0, RAM + 4));
    assert_eq!((st.esr_el1 >> 26) & 0x3F, 0x15);
    assert_eq!(t.run().addr_or_reg, HANDLER_IMM);
    t.finish_hvc();
}

// `MDSCR_EL1` values, and `ESR_EL1` of debug exceptions taken from EL1 (`IL` and `IFSC` = 0x22 included).
const MDSCR_SS: u64 = 1;
const MDSCR_KDE_MDE: u64 = 1 << 13 | 1 << 15;
const ESR_BREAKPOINT_EL1: u64 = 0x31 << 26 | ESR_IL | 0x22;
const ESR_WATCHPOINT_EL1: u64 = 0x35 << 26 | ESR_IL | 0x22;

#[test]
#[ignore = "requires /dev/kvm"]
fn software_step_over_svc_saves_spsr_ss_clear() {
    let t = TestVm::new();
    t.code(RAM, &[0xD400_0001, HVC0]); // svc #0; hvc #0
    t.start_at(RAM, &[]);
    let mut st = t.state();
    st.mdscr_el1 = MDSCR_SS;
    st.pstate = PSTATE_EL0T | 1 << 21; // PSTATE.SS: one instruction may run.
    t.set_state(&st);
    // The SVC completes, so the handler sees `SPSR_EL1.SS` = 0 and no step exception comes first.
    let st = t.run_to_hvc(HANDLER_IMM);
    assert_eq!(((st.x[10] >> 26) & 0x3F, st.x[12]), (0x15, RAM + 4));
    assert_eq!(st.spsr_el1 >> 21 & 1, 0);
}

#[test]
#[ignore = "requires /dev/kvm"]
fn el1_breakpoint_stops_in_code_that_already_ran() {
    let t = TestVm::new();
    t.code(
        RAM,
        &[
            0x9400_0400, // bl f
            0x9400_03FF, // bl f
            HVC0,
            0xD510_0081, // msr dbgbvr0_el1, x1
            0xD510_00A2, // msr dbgbcr0_el1, x2
            0xD510_0243, // msr mdscr_el1, x3
            0xD503_48FF, // msr daifclr, #8
            0x9400_03F9, // bl f
            HVC0,
        ],
    );
    let f = RAM + 0x1000;
    t.code(f, &[0x9100_0400, 0x9100_0400, 0xD65F_03C0]); // f: add x0, x0, #1 (twice); ret
    let bcr = 0xF << 5 | 1 << 1 | 1; // EL1, all bytes, enabled
    t.start_at(RAM, &[(0, 0), (1, f + 4), (2, bcr), (3, MDSCR_KDE_MDE)]);
    assert_eq!(t.run_to_hvc(0).x[0], 4);
    t.complete(0);
    let st = t.run_to_hvc(HANDLER_IMM);
    assert_eq!((st.x[10], st.x[12], st.x[0]), (ESR_BREAKPOINT_EL1, f + 4, 5));
}

#[test]
#[ignore = "requires /dev/kvm"]
fn watchpoint_on_a_mapped_page_stops_only_accesses_to_its_bytes() {
    let t = TestVm::new();
    t.code(
        RAM,
        &[
            0xF900_0020, // str x0, [x1]
            0xF940_0425, // ldr x5, [x1, #8]
            0xD510_00C4, // msr dbgwvr0_el1, x4
            0xD510_00E2, // msr dbgwcr0_el1, x2
            0xD510_0243, // msr mdscr_el1, x3
            0xD503_48FF, // msr daifclr, #8
            0xF900_0426, // str x6, [x1, #8]
            0xF900_0026, // str x6, [x1]
            HVC0,
        ],
    );
    let wcr = 0xFF << 5 | 2 << 3 | 1 << 1 | 1; // EL1, stores, 8 bytes, enabled
    t.start_at(
        RAM,
        &[(0, 1), (1, DATA), (2, wcr), (3, MDSCR_KDE_MDE), (4, DATA), (6, 2)],
    );
    let st = t.run_to_hvc(HANDLER_IMM);
    assert_eq!(
        (st.x[10], st.x[11], st.x[12]),
        (ESR_WATCHPOINT_EL1 | ESR_WNR, DATA, RAM + 0x1C)
    );
    assert_eq!((t.read64(DATA), t.read64(DATA + 8)), (1, 2));
}

#[test]
#[ignore = "requires /dev/kvm"]
fn host_breakpoint_and_watchpoint_stop_without_a_guest_exception() {
    let t = TestVm::new();
    let set = |breakpoints: &[u64], watchpoints: &[LuigiWatchpoint]| {
        // SAFETY: valid vcpu handle and slices.
        check(unsafe {
            luigi_vcpu_set_hw_debug(
                t.vcpu,
                breakpoints.as_ptr(),
                breakpoints.len(),
                watchpoints.as_ptr(),
                watchpoints.len(),
            )
        });
    };
    t.code(
        RAM,
        &[
            0x9100_0400, // add x0, x0, #1
            0xF900_0420, // str x0, [x1, #8]
            0xF900_0020, // str x0, [x1]
            HVC0,
        ],
    );
    let watch = LuigiWatchpoint {
        addr: DATA + 4,
        len: 4,
        flags: LUIGI_WATCH_WRITE,
        _pad: 0,
    };
    set(&[RAM + 4], &[watch]);
    t.start_at(RAM, &[(0, 0), (1, DATA)]);
    let exit = t.run();
    assert_eq!(
        (exit.kind, exit.pc, exit.extra),
        (LuigiExitKind::Debug, RAM + 4, 0),
        "{exit:?}"
    );
    assert_eq!(t.state().x[0], 1);

    // Without the breakpoint the store next to the watched bytes runs, and the one over them stops.
    set(&[], &[watch]);
    let exit = t.run();
    assert_eq!(
        (exit.kind, exit.pc, exit.addr_or_reg, exit.value),
        (LuigiExitKind::Debug, RAM + 8, DATA + 4, DATA + 4),
        "{exit:?}"
    );
    assert_eq!((exit.extra, exit.is_write), (LUIGI_WATCH_WRITE as u64, 1));
    assert_eq!((t.read64(DATA), t.read64(DATA + 8)), (0, 1));

    set(&[], &[]);
    t.run_to_hvc(0);
    assert_eq!(t.read64(DATA), 1);
}

#[test]
#[ignore = "requires /dev/kvm"]
fn breakpoint_brk_is_debug_and_guest_brk_is_an_exception() {
    let t = TestVm::new();

    // A BRK at an inserted breakpoint address exits to the VMM, which turns it into EXCP_DEBUG and keeps the PC.
    t.code(RAM, &[0x9100_0400, 0x9100_0800, HVC0]); // x0 += 1; x0 += 2; hvc #0
    t.code(RAM + 4, &[0xD420_0000]); // breakpoint: BRK #0
    // SAFETY: valid vm, guest physical page of the patched instruction.
    check(unsafe { luigi_vm_drop_guest_page(t.vm, RAM + 4) });
    // SAFETY: valid vcpu handle; breakpoints are installed without single-stepping.
    check(unsafe { luigi_vcpu_set_debug(t.vcpu, false, true) });
    t.start_at(RAM, &[(0, 0)]);
    let exit = t.run();
    assert_eq!(
        (exit.kind, exit.pc, exit.addr_or_reg),
        (LuigiExitKind::Brk, RAM + 4, 0),
        "{exit:?}"
    );
    assert_eq!(t.state().x[0], 1);
    t.complete(0); // the VMM handled the breakpoint: resume at the same PC

    // Remove the breakpoint and invalidate the page as the C shim does.
    t.code(RAM + 4, &[0x9100_0800]); // add x0, x0, #2
    // SAFETY: valid vm handle, vCPU stopped at the Brk exit.
    check(unsafe { luigi_vm_drop_guest_page(t.vm, RAM) });
    assert_eq!(t.run_to_hvc(0).x[0], 3);
    t.finish_hvc();

    // A guest BRK with debug enabled but not at a breakpoint is reinjected as a guest exception.
    t.reset();
    t.code(RAM, &[0xD420_00A0, HVC0]); // brk #5; hvc #0
    t.start_at(RAM, &[]);
    let exit = t.run();
    assert_eq!(
        (exit.kind, exit.pc, exit.addr_or_reg),
        (LuigiExitKind::Brk, RAM, 5),
        "{exit:?}"
    );
    t.complete(1);
    let st = t.run_to_hvc(HANDLER_IMM);
    assert_eq!((st.x[10] >> 26) & 0x3F, 0x3C);
    assert_eq!(st.x[10] & 0xFFFF, 5);
    assert_eq!(st.x[12], RAM);
    t.finish_hvc();

    // Without debug enabled the stub takes the guest exception directly, with no Brk exit.
    t.reset();
    // SAFETY: valid vcpu handle.
    check(unsafe { luigi_vcpu_set_debug(t.vcpu, false, false) });
    t.code(RAM, &[0xD420_00A0, HVC0]); // brk #5; hvc #0
    t.start_at(RAM, &[]);
    let st = t.run_to_hvc(HANDLER_IMM);
    assert_eq!((st.x[10] >> 26) & 0x3F, 0x3C);
    assert_eq!(st.x[12], RAM);
    t.finish_hvc();
}

/// Translated code writes `DAIF` itself, so it must notice an interrupt that was raised while masked.
#[test]
#[ignore = "requires /dev/kvm"]
fn an_interrupt_raised_while_masked_is_taken_right_at_the_unmask() {
    const DAIFCLR_I: u32 = 0xD503_42FF; // msr daifclr, #2
    const MSR_DAIF_X9: u32 = 0xD51B_4229; // msr daif, x9
    const STORE: u32 = 0xB900_0020; // str w0, [x1]
    const NOP: u32 = 0xD503_201F;
    const ISB: u32 = 0xD503_3FDF;
    let t = TestVm::new();
    // SAFETY: valid handle.
    let set_irq = |up| unsafe { luigi_vcpu_set_irq(t.vcpu, up, false) };
    for unmask in [DAIFCLR_I, MSR_DAIF_X9] {
        // The unmask is in the block of the MMIO access, or in a later one.
        for between in [&[][..], &[NOP][..], &[ISB][..], &[ISB, NOP, ISB][..]] {
            let mut code = vec![STORE];
            code.extend_from_slice(between);
            let after = RAM + 4 * (code.len() as u64 + 1);
            code.extend_from_slice(&[unmask, NOP, NOP, HVC0]);
            t.reset();
            t.code(RAM, &code);
            // SAFETY: valid vm handle, and its only vCPU is stopped.
            check(unsafe { luigi_vm_flush(t.vm) });
            for round in 0..3 {
                t.start_at(RAM, &[(1, MMIO), (9, 0x340)]);
                let exit = t.run();
                assert_eq!(exit.kind, LuigiExitKind::Mmio, "{exit:?}");
                // No kick: the line alone has to do.
                set_irq(true);
                t.complete(0);
                let st = t.run_to_hvc(HANDLER_IMM);
                assert_eq!(st.x[12], after, "unmask {unmask:#x} behind {between:x?}, round {round}");
                assert_eq!(st.spsr_el1 & PSTATE_DAIF_MASK, 0x340);
                set_irq(false);
                t.finish_hvc();
                // The same code without an interrupt.
                t.start_at(RAM, &[(1, MMIO), (9, 0x340)]);
                assert_eq!(t.run().kind, LuigiExitKind::Mmio);
                t.complete(0);
                assert_eq!(t.run_to_hvc(0).pstate & PSTATE_DAIF_MASK, 0x340);
                t.finish_hvc();
            }
        }
    }
}

/// The same with a line that another thread raises while the guest spins with interrupts masked.
#[test]
#[ignore = "requires /dev/kvm"]
fn an_interrupt_from_another_thread_waits_for_the_unmask() {
    let t = TestVm::new();
    t.code(
        RAM,
        &[
            0xB940_0040, // spin: ldr w0, [x2]
            0x34FF_FFE0, // cbz w0, spin
            0xD503_3FDF, // isb
            0xD503_42FF, // msr daifclr, #2
            0xD503_201F, // nop
            HVC0,
        ],
    );
    for _ in 0..50 {
        t.write64(DATA, 0);
        t.start_at(RAM, &[(2, DATA)]);
        let (vcpu, flag) = (t.vcpu as usize, t.host_ptr(DATA) as usize);
        let raiser = thread::spawn(move || {
            thread::sleep(Duration::from_micros(300));
            // SAFETY: the vCPU outlives this thread, and its interrupt lines may be set from any thread.
            unsafe { luigi_vcpu_set_irq(vcpu as *mut LuigiVcpu, true, false) };
            // SAFETY: `flag` points to 4 aligned bytes of guest RAM that live as long as the process.
            unsafe { AtomicU32::from_ptr(flag as *mut u32) }.store(1, Ordering::Release);
        });
        assert_eq!(t.run_to_hvc(HANDLER_IMM).x[12], RAM + 16);
        raiser.join().unwrap();
        // SAFETY: valid handle.
        unsafe { luigi_vcpu_set_irq(t.vcpu, false, false) };
        t.finish_hvc();
    }
}

#[test]
#[ignore = "requires /dev/kvm"]
fn counter_round_trips_while_stopped_and_continues() {
    let t = TestVm::new();
    let set_running = |running| {
        // SAFETY: valid vm handle, vCPU stopped.
        check(unsafe { luigi_vm_set_clock_running(t.vm, running) });
    };
    let set = |v: u64| {
        // SAFETY: valid vm handle, vCPU stopped.
        check(unsafe { luigi_vm_set_counter(t.vm, v) });
    };
    let get = || {
        let mut v = 0u64;
        // SAFETY: valid vm handle and writable out.
        check(unsafe { luigi_vm_get_counter(t.vm, &mut v) });
        v
    };

    set_running(false);
    let before = get();
    thread::sleep(Duration::from_millis(50));
    assert_eq!(get(), before, "the counter must stand still while stopped");

    let target = 123_456_789u64;
    set(target);
    let got = get();
    assert!(
        got.abs_diff(target) <= 2,
        "restored counter {got} differs from {target}"
    );

    set_running(true);
    thread::sleep(Duration::from_millis(100));
    set_running(false);
    let after = get();
    // 62.5 MHz: 100 ms is 6.25 M ticks.
    assert!(
        after > target + 3_000_000 && after < target + 30_000_000,
        "counter did not continue from {target}: {after}"
    );
}
