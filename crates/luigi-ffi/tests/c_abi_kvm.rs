//! End-to-end KVM test exercising the `luigi-ffi` C ABI (`LUIGI_ABI_VERSION = 3`).

use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use luigi::{
    LUIGI_ABI_VERSION, LUIGI_MEM_READONLY, LuigiExit, LuigiExitKind, LuigiVcpu, LuigiVcpuState, LuigiVm, LuigiVmConfig,
    luigi_abi_version, luigi_last_error, luigi_mem_get_dirty_log, luigi_mem_map, luigi_mem_set_dirty_log,
    luigi_mem_unmap, luigi_vcpu_complete_exit, luigi_vcpu_create, luigi_vcpu_destroy, luigi_vcpu_fail_exit,
    luigi_vcpu_get_state, luigi_vcpu_kick, luigi_vcpu_reset, luigi_vcpu_run, luigi_vcpu_set_irq, luigi_vcpu_set_state,
    luigi_vcpu_timer_state, luigi_vm_create, luigi_vm_destroy, luigi_vm_set_clock_running,
};
use luigi_mmu::proto::{PSTATE_DAIF_MASK, PSTATE_EL1H, sysreg};

fn last_err() -> String {
    // SAFETY: `luigi_last_error` returns a valid thread-local NUL-terminated string.
    let c = unsafe { std::ffi::CStr::from_ptr(luigi_last_error()) };
    c.to_string_lossy().into_owned()
}

fn emit_u32s(dst: &mut [u8], words: &[u32]) {
    for (i, w) in words.iter().enumerate() {
        dst[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
}

/// Allocates a page-aligned anonymous RW buffer via `mmap`.
struct PageBuf {
    ptr: *mut u8,
    len: usize,
}

impl PageBuf {
    fn new(len: usize) -> PageBuf {
        // SAFETY: fresh anonymous RW mapping.
        let p = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(p, libc::MAP_FAILED, "mmap failed");
        PageBuf {
            ptr: p.cast::<u8>(),
            len,
        }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: exclusively owned `mmap` region of `self.len` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for PageBuf {
    fn drop(&mut self) {
        // SAFETY: matches `mmap` allocation in `new`.
        unsafe { libc::munmap(self.ptr.cast(), self.len) };
    }
}

#[test]
#[ignore = "requires /dev/kvm"]
fn c_abi_lifecycle_mmio_sysreg_irq_psci() {
    let _watchdog = luigi_testvec::watchdog::Watchdog::new("c_abi_kvm");
    assert_eq!(luigi_abi_version(), LUIGI_ABI_VERSION);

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
    // SAFETY: valid `LuigiVmConfig` pointer.
    let vm = unsafe { luigi_vm_create(&cfg) };
    assert!(!vm.is_null(), "luigi_vm_create failed: {}", last_err());

    let mut ram = PageBuf::new(2 << 20);
    let rom = PageBuf::new(64 << 10);
    let ram_base = 0x4000_0000u64;
    let rom_base = 0x0000_0000u64;
    let mmio_pa = 0x0900_0000u64;
    let vbar = 0x4000_1000u64;

    // Guest program at 0x4000_0000:
    //   x1 = 0x0900_0000 (MMIO base)
    //   str w0, [x1]           (MMIO write 0x42)
    //   ldr w2, [x1, #4]       (MMIO read -> returns 0x1234)
    //   mrs x3, icc_pmr_el1    (Sysreg read -> returns 0xFF)
    //   msr icc_pmr_el1, x3    (Sysreg write 0xFF)
    //   msr daifclr, #2        (unmask IRQ -> jumps to vbar + 0x280 where x4=0xCAFE is set & eret)
    //   nop; hvc #0            (PSCI shutdown)
    let code: &[u32] = &[
        0xB900_0020, // str w0, [x1]
        0xB940_0422, // ldr w2, [x1, #4]
        0xD538_4603, // mrs x3, icc_pmr_el1
        0xD518_4603, // msr icc_pmr_el1, x3
        0xD503_42FF, // msr daifclr, #2
        0xD503_201F, // nop
        0xD400_0002, // hvc #0
    ];
    emit_u32s(&mut ram.as_mut_slice()[0..code.len() * 4], code);

    // IRQ handler at vbar + 0x280: mov x4, #0x123; str w4, [x1]; eret
    // (MMIO write acks/deasserts the level-triggered IRQ line.)
    let irq_handler: &[u32] = &[
        0xD280_2464, // movz x4, #0x123
        0xB900_0024, // str w4, [x1]
        0xD69F_03E0, // eret
    ];
    emit_u32s(
        &mut ram.as_mut_slice()[0x1280..0x1280 + irq_handler.len() * 4],
        irq_handler,
    );

    assert_eq!(
        // SAFETY: `vm` is live, and `ram.ptr` points to `ram.len` mapped bytes that outlive the VM.
        unsafe { luigi_mem_map(vm, ram_base, ram.ptr, ram.len as u64, 0) },
        0,
        "mem_map ram failed: {}",
        last_err()
    );
    assert_eq!(
        // SAFETY: `vm` is live, and `rom.ptr` points to `rom.len` mapped bytes that outlive the VM.
        unsafe { luigi_mem_map(vm, rom_base, rom.ptr, rom.len as u64, LUIGI_MEM_READONLY) },
        0,
        "mem_map rom failed: {}",
        last_err()
    );

    // Reject vcpu index != 0.
    // SAFETY: valid `vm`.
    assert!(unsafe { luigi_vcpu_create(vm, 1) }.is_null());

    // SAFETY: valid `vm`.
    let vcpu = unsafe { luigi_vcpu_create(vm, 0) };
    assert!(!vcpu.is_null(), "luigi_vcpu_create failed: {}", last_err());

    let mut st = LuigiVcpuState::default();
    // SAFETY: valid pointers.
    assert_eq!(unsafe { luigi_vcpu_get_state(vcpu, &mut st) }, 0);
    st.x[0] = 0x42;
    st.x[1] = mmio_pa;
    st.pc = ram_base;
    st.sp = ram_base + 0x8000;
    st.vbar_el1 = vbar;
    st.pstate = PSTATE_EL1H | 0x3C0; // DAIF masked initially
    st.vregs[0] = [0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF00];
    // SAFETY: valid pointers.
    assert_eq!(unsafe { luigi_vcpu_set_state(vcpu, &st) }, 0);

    let mut out = LuigiVcpuState::default();
    // SAFETY: valid pointers.
    assert_eq!(unsafe { luigi_vcpu_get_state(vcpu, &mut out) }, 0);
    assert_eq!(out.x[0], 0x42);
    assert_eq!(out.vregs[0], [0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF00]);

    let mut saw_mmio_write = false;
    let mut saw_mmio_read = false;
    let mut saw_sysreg_read = false;
    let mut saw_sysreg_write = false;
    let mut saw_psci = false;
    let mut saw_shutdown = false;

    let mut exit = LuigiExit::default();
    for _ in 0..16 {
        assert_eq!(
            // SAFETY: `vcpu` and `exit` are valid pointers that outlive the call.
            unsafe { luigi_vcpu_run(vcpu, &mut exit) },
            0,
            "luigi_vcpu_run failed: {}",
            last_err()
        );
        match exit.kind {
            LuigiExitKind::Mmio => {
                if exit.is_write != 0 {
                    assert_eq!(exit.addr_or_reg, mmio_pa);
                    assert_eq!(exit.size, 4);
                    if !saw_mmio_write {
                        assert_eq!(exit.value, 0x42);
                        saw_mmio_write = true;
                    } else {
                        assert_eq!(exit.value, 0x123);
                        // Ack/deassert level-triggered IRQ line from IRQ handler.
                        // SAFETY: valid handle.
                        unsafe { luigi_vcpu_set_irq(vcpu, false, false) };
                    }
                } else {
                    assert_eq!(exit.addr_or_reg, mmio_pa + 4);
                    assert_eq!(exit.size, 4);
                    saw_mmio_read = true;
                    // SAFETY: valid handle.
                    assert_eq!(unsafe { luigi_vcpu_complete_exit(vcpu, 0x1234) }, 0);
                }
            }
            LuigiExitKind::Sysreg => {
                let reg = exit.addr_or_reg as u16;
                assert_eq!(reg, sysreg::enc(3, 0, 4, 6, 0), "expected ICC_PMR_EL1");
                if exit.is_write == 0 {
                    saw_sysreg_read = true;
                    // SAFETY: valid handle.
                    assert_eq!(unsafe { luigi_vcpu_complete_exit(vcpu, 0xFF) }, 0);
                } else {
                    assert_eq!(exit.value, 0xFF);
                    saw_sysreg_write = true;
                    // Assert IRQ right before guest executes `msr daifclr, #2`.
                    // SAFETY: valid handle.
                    unsafe { luigi_vcpu_set_irq(vcpu, true, false) };
                }
            }
            LuigiExitKind::Psci => {
                saw_psci = true;
                // SAFETY: valid handle.
                unsafe { luigi_vcpu_set_irq(vcpu, false, false) };
                // Stop VM cleanly (1).
                // SAFETY: valid handle.
                assert_eq!(unsafe { luigi_vcpu_complete_exit(vcpu, 1) }, 0);
            }
            LuigiExitKind::Shutdown => {
                saw_shutdown = true;
                break;
            }
            other => panic!("unexpected exit: {other:?} ({exit:?})"),
        }
    }

    assert!(saw_mmio_write, "missing MMIO write");
    assert!(saw_mmio_read, "missing MMIO read");
    assert!(saw_sysreg_read, "missing ICC_PMR_EL1 read");
    assert!(saw_sysreg_write, "missing ICC_PMR_EL1 write");
    assert!(saw_psci, "missing PSCI HVC");
    assert!(saw_shutdown, "missing shutdown exit");

    // SAFETY: valid pointers.
    assert_eq!(unsafe { luigi_vcpu_get_state(vcpu, &mut out) }, 0);
    assert_eq!(out.x[2], 0x1234, "MMIO read value mismatch");
    assert_eq!(out.x[3], 0xFF, "ICC_PMR_EL1 read value mismatch");
    assert_eq!(out.x[4], 0x123, "IRQ handler did not run!");

    // Exercise reset and unmap.
    // SAFETY: valid handle.
    assert_eq!(unsafe { luigi_vcpu_reset(vcpu) }, 0);
    // SAFETY: valid handle.
    assert_eq!(unsafe { luigi_mem_unmap(vm, rom_base, rom.len as u64) }, 0);
    // SAFETY: valid handle.
    assert_eq!(unsafe { luigi_mem_unmap(vm, ram_base, ram.len as u64) }, 0);

    // SAFETY: valid handles transferred back to Rust.
    unsafe {
        luigi_vcpu_destroy(vcpu);
        luigi_vm_destroy(vm);
    }
}

#[test]
fn argument_errors_need_no_kvm() {
    let cfg = LuigiVmConfig {
        max_insns: 0,
        optimize: 0,
        max_regs: 0,
        trap_brk: 0,
        trap_hvc: 0,
        cntfrq_hz: 0,
        max_vcpus: 65,
        default_cache: 0,
    };
    // Too many vCPUs is rejected before the KVM device is opened.
    // SAFETY: valid config pointer.
    assert!(unsafe { luigi_vm_create(&cfg) }.is_null());
    assert!(last_err().contains("max_vcpus"), "error: {}", last_err());

    let null_vm = ptr::null_mut::<LuigiVm>();
    let null_vcpu = ptr::null_mut::<LuigiVcpu>();
    let mut exit = LuigiExit::default();
    let mut state = LuigiVcpuState::default();
    let mut bitmap = [0u64; 1];
    let mut wait = 0u64;
    // SAFETY: every pointer is null, which each function checks before dereferencing.
    unsafe {
        assert!(luigi_vcpu_create(null_vm, 0).is_null());
        assert!(last_err().contains("null vm"), "error: {}", last_err());
        assert_eq!(luigi_mem_map(null_vm, 0, ptr::null_mut(), 0, 0), -1);
        assert_eq!(luigi_mem_unmap(null_vm, 0, 0), -1);
        assert_eq!(luigi_mem_set_dirty_log(null_vm, 0, 0, true), -1);
        assert_eq!(luigi_mem_get_dirty_log(null_vm, 0, 0, bitmap.as_mut_ptr(), 1), -1);
        assert_eq!(luigi_vm_set_clock_running(null_vm, true), -1);
        assert_eq!(luigi_vcpu_run(null_vcpu, &mut exit), -1);
        assert_eq!(luigi_vcpu_run(null_vcpu, ptr::null_mut()), -1);
        assert_eq!(luigi_vcpu_complete_exit(null_vcpu, 0), -1);
        assert_eq!(luigi_vcpu_fail_exit(null_vcpu, 0), -1);
        assert_eq!(luigi_vcpu_get_state(null_vcpu, &mut state), -1);
        assert_eq!(luigi_vcpu_set_state(null_vcpu, &state), -1);
        assert_eq!(luigi_vcpu_reset(null_vcpu), -1);
        luigi_vcpu_set_irq(null_vcpu, true, false);
        luigi_vcpu_kick(null_vcpu);
        assert_eq!(luigi_vcpu_timer_state(null_vcpu, &mut wait), 0);
        assert_eq!(wait, u64::MAX);
        luigi_vcpu_destroy(null_vcpu);
        luigi_vm_destroy(null_vm);
    }
    // SAFETY: destroying null is explicitly allowed.
    unsafe {
        luigi_vm_destroy(ptr::null_mut());
        luigi_vcpu_destroy(ptr::null_mut());
    }
}

/// Raw pointer shared with the vCPU threads; the handle outlives every thread (joined before destroy).
struct SendPtr(usize);
// SAFETY: `luigi_vcpu_run` and `luigi_vcpu_kick` are safe to call from the vCPU thread and any other thread, and the
// handle is not destroyed until all threads are joined.
unsafe impl Send for SendPtr {}
// SAFETY: same as `Send`.
unsafe impl Sync for SendPtr {}

#[test]
#[ignore = "requires /dev/kvm"]
fn two_vcpus_run_while_memory_maps_change() {
    let _watchdog = luigi_testvec::watchdog::Watchdog::new("two_vcpus_run_while_memory_maps_change");
    let cfg = LuigiVmConfig {
        max_insns: 32,
        optimize: 1,
        max_regs: 0,
        trap_brk: 0,
        trap_hvc: 1,
        cntfrq_hz: 62_500_000,
        max_vcpus: 2,
        default_cache: 0,
    };
    // SAFETY: valid config pointer.
    let vm = unsafe { luigi_vm_create(&cfg) };
    assert!(!vm.is_null(), "luigi_vm_create failed: {}", last_err());

    // SAFETY: valid vm handle.
    assert!(unsafe { luigi_vcpu_create(vm, 2) }.is_null(), "index above max_vcpus");
    // SAFETY: valid vm handle.
    let vcpu0 = unsafe { luigi_vcpu_create(vm, 0) };
    assert!(!vcpu0.is_null(), "luigi_vcpu_create(0) failed: {}", last_err());
    // The same index can only be created once.
    // SAFETY: valid vm handle.
    assert!(unsafe { luigi_vcpu_create(vm, 0) }.is_null(), "duplicate vCPU 0");
    // SAFETY: valid vm handle.
    let vcpu1 = unsafe { luigi_vcpu_create(vm, 1) };
    assert!(!vcpu1.is_null(), "luigi_vcpu_create(1) failed: {}", last_err());

    let mut ram = PageBuf::new(2 << 20);
    let extra = PageBuf::new(1 << 20);
    let ram_base = 0x4000_0000u64;
    let extra_base = 0x8000_0000u64;
    // loop: add x0, x0, #1; str x0, [x1]; b loop
    emit_u32s(&mut ram.as_mut_slice()[..12], &[0x9100_0400, 0xF900_0020, 0x17FF_FFFE]);
    let counter_offset = |index: usize| 0x1000 + 8 * index;
    assert_eq!(
        // SAFETY: `vm` is live and `ram` outlives the VM.
        unsafe { luigi_mem_map(vm, ram_base, ram.ptr, ram.len as u64, 0) },
        0,
        "mem_map ram failed: {}",
        last_err()
    );

    for (index, vcpu) in [vcpu0, vcpu1].into_iter().enumerate() {
        let mut st = LuigiVcpuState::default();
        // SAFETY: valid handle and writable state pointer.
        assert_eq!(unsafe { luigi_vcpu_get_state(vcpu, &mut st) }, 0);
        st.pc = ram_base;
        st.x[1] = ram_base + counter_offset(index) as u64;
        st.sp = ram_base + 0x10_000;
        st.pstate = PSTATE_EL1H | PSTATE_DAIF_MASK;
        // SAFETY: valid handle and readable state pointer.
        assert_eq!(unsafe { luigi_vcpu_set_state(vcpu, &st) }, 0);
    }

    let stop = Arc::new(AtomicBool::new(false));
    let handles = [SendPtr(vcpu0 as usize), SendPtr(vcpu1 as usize)];
    let threads: Vec<_> = handles
        .into_iter()
        .map(|h| {
            let stop = Arc::clone(&stop);
            let vcpu_addr = h.0;
            thread::spawn(move || {
                let vcpu = vcpu_addr as *mut LuigiVcpu;
                while !stop.load(Ordering::Acquire) {
                    let mut exit = LuigiExit::default();
                    // SAFETY: valid handle and exit pointer, only this thread runs this vCPU.
                    let r = unsafe { luigi_vcpu_run(vcpu, &mut exit) };
                    assert_eq!(r, 0, "luigi_vcpu_run failed: {}", last_err());
                    if exit.kind == LuigiExitKind::Kick && stop.load(Ordering::Acquire) {
                        break;
                    }
                }
            })
        })
        .collect();

    // On a slow host the vCPUs may need longer than that to start, so also wait until both have run.
    let started = |index: usize| {
        // SAFETY: the counter is an aligned word inside `ram`, which the guest writes concurrently.
        unsafe { ram.ptr.add(counter_offset(index)).cast::<u64>().read_volatile() != 0 }
    };
    let begin = Instant::now();
    while begin.elapsed() < Duration::from_millis(300)
        || (begin.elapsed() < Duration::from_secs(20) && !(started(0) && started(1)))
    {
        assert_eq!(
            // SAFETY: `vm` is live and `extra` outlives the VM.
            unsafe { luigi_mem_map(vm, extra_base, extra.ptr, extra.len as u64, 0) },
            0,
            "mem_map extra failed: {}",
            last_err()
        );
        assert_eq!(
            // SAFETY: `vm` is live and the region was just mapped.
            unsafe { luigi_mem_unmap(vm, extra_base, extra.len as u64) },
            0,
            "mem_unmap extra failed: {}",
            last_err()
        );
    }

    stop.store(true, Ordering::Release);
    // SAFETY: valid handles; kicking from any thread is allowed.
    unsafe {
        luigi_vcpu_kick(vcpu0);
        luigi_vcpu_kick(vcpu1);
    }
    for t in threads {
        t.join().expect("vCPU thread panicked");
    }

    for vcpu in [vcpu0, vcpu1] {
        let mut st = LuigiVcpuState::default();
        // SAFETY: threads are joined and handle is valid.
        assert_eq!(unsafe { luigi_vcpu_get_state(vcpu, &mut st) }, 0);
        assert!(st.x[0] > 0, "vCPU did not run its loop: x0={}", st.x[0]);
    }

    // Handles may be destroyed in any order, and a vCPU handle may outlive the VM handle.
    // SAFETY: threads are joined and pointers are live handles.
    unsafe {
        luigi_vcpu_destroy(vcpu0);
        luigi_vm_destroy(vm);
        luigi_vcpu_destroy(vcpu1);
    }
}
