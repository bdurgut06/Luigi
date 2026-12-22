//! End-to-end KVM test exercising the `luigi-ffi` C ABI (`LUIGI_ABI_VERSION = 2`).

use std::ptr;

use luigi::{
    LUIGI_ABI_VERSION, LUIGI_MEM_READONLY, LuigiExit, LuigiExitKind, LuigiVcpuState, LuigiVmConfig, luigi_abi_version,
    luigi_last_error, luigi_mem_map, luigi_mem_unmap, luigi_vcpu_complete_exit, luigi_vcpu_create, luigi_vcpu_destroy,
    luigi_vcpu_get_state, luigi_vcpu_reset, luigi_vcpu_run, luigi_vcpu_set_irq, luigi_vcpu_set_state, luigi_vm_create,
    luigi_vm_destroy,
};
use luigi_mmu::proto::{PSTATE_EL1H, sysreg};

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
