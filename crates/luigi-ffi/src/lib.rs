//! Stable C ABI used by QEMU's `accel/luigi` (`libluigi.so` / `libluigi.a`).
//!
//! The header `luigi.h` is generated from this crate by `cargo xtask build`. No Rust types or panics cross this
//! boundary.

use std::cell::RefCell;
use std::ffi::{CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex};

use luigi_vmm::{ExternalConfig, ExternalMachine, KickHandle, VcpuState, VmmExit};

/// Version of the C ABI described by `luigi.h`. Bump it on every incompatible change.
pub const LUIGI_ABI_VERSION: u32 = 1;

/// Flag for [`luigi_mem_map`] indicating a read-only RAM/ROM region.
pub const LUIGI_MEM_READONLY: u32 = 1 << 0;

/// Mask bit returned by [`luigi_vcpu_timer_state`] when the vCPU state lock is busy.
pub const LUIGI_TIMER_STATE_BUSY: u64 = 0x8000_0000_0000_0000;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_last_error(msg: impl Into<String>) {
    let s = msg.into().replace('\0', "?");
    let c = CString::new(s).unwrap_or_default();
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = c;
    });
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = CString::default();
    });
}

fn catch_i32<F: FnOnce() -> Result<(), String>>(f: F) -> i32 {
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => 0,
        Ok(Err(msg)) => {
            set_last_error(msg);
            -1
        }
        Err(_) => {
            set_last_error("panic inside luigi-ffi");
            -1
        }
    }
}

struct VmInner {
    machine: Mutex<ExternalMachine>,
    kick: KickHandle,
}

/// Opaque VM handle owned by the external VMM.
pub struct LuigiVm {
    inner: Arc<VmInner>,
}

/// Opaque vCPU handle owned by the external VMM (single-vCPU vCPU 0 in M6).
pub struct LuigiVcpu {
    inner: Arc<VmInner>,
    index: u32,
}

/// VM creation parameters passed to [`luigi_vm_create`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LuigiVmConfig {
    /// Maximum guest instructions per translated region (0 uses default).
    pub max_insns: u32,
    /// Non-zero to enable IR optimizations.
    pub optimize: u8,
    /// Maximum allocatable host GPRs (0 uses default).
    pub max_regs: u8,
    /// Non-zero to forward `BRK` instructions to the host.
    pub trap_brk: u8,
    /// Non-zero to forward `HVC` instructions to the host (for PSCI).
    pub trap_hvc: u8,
    /// Guest `CNTFRQ_EL0` in Hz (0 uses default 62.5 MHz).
    pub cntfrq_hz: u64,
}

/// Exit reason returned by [`luigi_vcpu_run`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LuigiExitKind {
    Mmio = 0,
    Sysreg = 1,
    Psci = 2,
    Wfi = 3,
    TimerSync = 4,
    Shutdown = 5,
    Kick = 6,
    Brk = 7,
    Hlt = 8,
    Error = 9,
}

/// Exit payload populated by [`luigi_vcpu_run`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LuigiExit {
    pub kind: LuigiExitKind,
    pub is_write: u8,
    pub size: u8,
    pub _pad: [u8; 2],
    pub addr_or_reg: u64,
    pub value: u64,
    pub pc: u64,
    pub extra: u64,
}

impl Default for LuigiExit {
    fn default() -> LuigiExit {
        LuigiExit {
            kind: LuigiExitKind::Error,
            is_write: 0,
            size: 0,
            _pad: [0; 2],
            addr_or_reg: 0,
            value: 0,
            pc: 0,
            extra: 0,
        }
    }
}

/// Architectural arm64 vCPU state synchronized with QEMU's `CPUARMState`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct LuigiVcpuState {
    pub x: [u64; 31],
    pub sp: u64,
    pub pc: u64,
    pub pstate: u64,
    pub vregs: [[u64; 2]; 32],
    pub fpcr: u32,
    pub fpsr: u32,
    pub sctlr_el1: u64,
    pub tcr_el1: u64,
    pub ttbr0_el1: u64,
    pub ttbr1_el1: u64,
    pub mair_el1: u64,
    pub vbar_el1: u64,
    pub cpacr_el1: u64,
    pub elr_el1: u64,
    pub spsr_el1: u64,
    pub esr_el1: u64,
    pub far_el1: u64,
    pub sp_el0: u64,
    pub sp_el1: u64,
    pub tpidr_el0: u64,
    pub tpidrro_el0: u64,
    pub tpidr_el1: u64,
    pub cntv_ctl_el0: u64,
    pub cntv_cval_el0: u64,
    pub cntp_ctl_el0: u64,
    pub cntp_cval_el0: u64,
    pub cntfrq_el0: u64,
}

impl From<VcpuState> for LuigiVcpuState {
    fn from(s: VcpuState) -> LuigiVcpuState {
        LuigiVcpuState {
            x: s.x,
            sp: s.sp,
            pc: s.pc,
            pstate: s.pstate,
            vregs: s.vregs,
            fpcr: s.fpcr,
            fpsr: s.fpsr,
            sctlr_el1: s.sctlr_el1,
            tcr_el1: s.tcr_el1,
            ttbr0_el1: s.ttbr0_el1,
            ttbr1_el1: s.ttbr1_el1,
            mair_el1: s.mair_el1,
            vbar_el1: s.vbar_el1,
            cpacr_el1: s.cpacr_el1,
            elr_el1: s.elr_el1,
            spsr_el1: s.spsr_el1,
            esr_el1: s.esr_el1,
            far_el1: s.far_el1,
            sp_el0: s.sp_el0,
            sp_el1: s.sp_el1,
            tpidr_el0: s.tpidr_el0,
            tpidrro_el0: s.tpidrro_el0,
            tpidr_el1: s.tpidr_el1,
            cntv_ctl_el0: s.cntv_ctl_el0,
            cntv_cval_el0: s.cntv_cval_el0,
            cntp_ctl_el0: s.cntp_ctl_el0,
            cntp_cval_el0: s.cntp_cval_el0,
            cntfrq_el0: s.cntfrq_el0,
        }
    }
}

impl From<LuigiVcpuState> for VcpuState {
    fn from(s: LuigiVcpuState) -> VcpuState {
        VcpuState {
            x: s.x,
            sp: s.sp,
            pc: s.pc,
            pstate: s.pstate,
            vregs: s.vregs,
            fpcr: s.fpcr,
            fpsr: s.fpsr,
            sctlr_el1: s.sctlr_el1,
            tcr_el1: s.tcr_el1,
            ttbr0_el1: s.ttbr0_el1,
            ttbr1_el1: s.ttbr1_el1,
            mair_el1: s.mair_el1,
            vbar_el1: s.vbar_el1,
            cpacr_el1: s.cpacr_el1,
            elr_el1: s.elr_el1,
            spsr_el1: s.spsr_el1,
            esr_el1: s.esr_el1,
            far_el1: s.far_el1,
            sp_el0: s.sp_el0,
            sp_el1: s.sp_el1,
            tpidr_el0: s.tpidr_el0,
            tpidrro_el0: s.tpidrro_el0,
            tpidr_el1: s.tpidr_el1,
            cntv_ctl_el0: s.cntv_ctl_el0,
            cntv_cval_el0: s.cntv_cval_el0,
            cntp_ctl_el0: s.cntp_ctl_el0,
            cntp_cval_el0: s.cntp_cval_el0,
            cntfrq_el0: s.cntfrq_el0,
        }
    }
}

/// Returns the ABI version this library was built with.
#[unsafe(no_mangle)]
pub extern "C" fn luigi_abi_version() -> u32 {
    LUIGI_ABI_VERSION
}

/// Returns the last error string recorded on the calling thread (empty string if none).
#[unsafe(no_mangle)]
pub extern "C" fn luigi_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}

/// Creates a new Luigi VM instance. Returns NULL on error (details in [`luigi_last_error`]).
///
/// # Safety
/// `cfg` must be either null (defaults used) or point to a valid [`LuigiVmConfig`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vm_create(cfg: *const LuigiVmConfig) -> *mut LuigiVm {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| {
        let mut ext = ExternalConfig::default();
        if !cfg.is_null() {
            // SAFETY: caller guarantees non-null `cfg` points to a readable `LuigiVmConfig`.
            let c = unsafe { *cfg };
            if c.max_insns != 0 {
                ext.max_insns = c.max_insns as usize;
            }
            ext.optimize = c.optimize != 0;
            if c.max_regs != 0 {
                ext.max_regs = c.max_regs as usize;
            }
            ext.trap_brk_to_host = c.trap_brk != 0;
            ext.trap_hvc_to_host = c.trap_hvc != 0;
            if c.cntfrq_hz != 0 {
                ext.cntfrq_hz = c.cntfrq_hz;
            }
        }
        let machine = ExternalMachine::new(ext).map_err(|e| e.to_string())?;
        let kick = machine.kick_handle();
        let vm = Box::new(LuigiVm {
            inner: Arc::new(VmInner {
                machine: Mutex::new(machine),
                kick,
            }),
        });
        Ok::<*mut LuigiVm, String>(Box::into_raw(vm))
    }));
    match res {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(msg)) => {
            set_last_error(msg);
            std::ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic in luigi_vm_create");
            std::ptr::null_mut()
        }
    }
}

/// Destroys a VM created by [`luigi_vm_create`]. Safe to call with NULL.
///
/// # Safety
/// `vm` must be null or a live pointer returned by [`luigi_vm_create`] not yet destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vm_destroy(vm: *mut LuigiVm) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !vm.is_null() {
            // SAFETY: caller transfers ownership of a live `LuigiVm` pointer back to Rust.
            drop(unsafe { Box::from_raw(vm) });
        }
    }));
}

/// Maps host memory `[host_va, host_va + size)` into guest physical address `guest_pa`.
///
/// # Safety
/// `vm` must be a valid handle, and `host_va` must remain mapped and valid until unmapped or destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_mem_map(
    vm: *mut LuigiVm,
    guest_pa: u64,
    host_va: *mut u8,
    size: u64,
    flags: u32,
) -> i32 {
    catch_i32(|| {
        if vm.is_null() {
            return Err("luigi_mem_map: null vm".into());
        }
        if host_va.is_null() {
            return Err("luigi_mem_map: null host_va".into());
        }
        // SAFETY: checked non-null; caller guarantees valid `LuigiVm`.
        let vm_ref = unsafe { &*vm };
        let readonly = (flags & LUIGI_MEM_READONLY) != 0;
        let mut machine = match vm_ref.inner.machine.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::WouldBlock) => {
                vm_ref.inner.kick.kick();
                vm_ref.inner.machine.lock().map_err(|_| "vm mutex poisoned".to_string())?
            }
            Err(std::sync::TryLockError::Poisoned(_)) => return Err("vm mutex poisoned".to_string()),
        };
        // SAFETY: caller guarantees `host_va` remains valid for `size` bytes while mapped.
        unsafe { machine.map_memory(guest_pa, host_va, size, readonly) }.map_err(|e| e.to_string())
    })
}

/// Unmaps a previously mapped guest physical memory region.
///
/// # Safety
/// `vm` must be a valid handle returned by [`luigi_vm_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_mem_unmap(vm: *mut LuigiVm, guest_pa: u64, size: u64) -> i32 {
    catch_i32(|| {
        if vm.is_null() {
            return Err("luigi_mem_unmap: null vm".into());
        }
        // SAFETY: checked non-null; caller guarantees valid `LuigiVm`.
        let vm_ref = unsafe { &*vm };
        let mut machine = match vm_ref.inner.machine.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::WouldBlock) => {
                vm_ref.inner.kick.kick();
                vm_ref.inner.machine.lock().map_err(|_| "vm mutex poisoned".to_string())?
            }
            Err(std::sync::TryLockError::Poisoned(_)) => return Err("vm mutex poisoned".to_string()),
        };
        machine.unmap_memory(guest_pa, size).map_err(|e| e.to_string())
    })
}

/// Creates a vCPU handle for `index` (only `index == 0` is supported in M6).
///
/// # Safety
/// `vm` must be a valid handle returned by [`luigi_vm_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vcpu_create(vm: *mut LuigiVm, index: u32) -> *mut LuigiVcpu {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| {
        if vm.is_null() {
            return Err("luigi_vcpu_create: null vm".into());
        }
        if index != 0 {
            return Err(format!("luigi_vcpu_create: only vcpu 0 supported (got {index})"));
        }
        // SAFETY: checked non-null; caller guarantees valid `LuigiVm`.
        let vm_ref = unsafe { &*vm };
        let vcpu = Box::new(LuigiVcpu {
            inner: Arc::clone(&vm_ref.inner),
            index,
        });
        Ok::<*mut LuigiVcpu, String>(Box::into_raw(vcpu))
    }));
    match res {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(msg)) => {
            set_last_error(msg);
            std::ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic in luigi_vcpu_create");
            std::ptr::null_mut()
        }
    }
}

/// Destroys a vCPU handle created by [`luigi_vcpu_create`]. Safe to call with NULL.
///
/// # Safety
/// `vcpu` must be null or a live pointer returned by [`luigi_vcpu_create`] not yet destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vcpu_destroy(vcpu: *mut LuigiVcpu) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !vcpu.is_null() {
            // SAFETY: caller transfers ownership of a live `LuigiVcpu` pointer back to Rust.
            let _v = unsafe { Box::from_raw(vcpu) };
            let _ = _v.index;
        }
    }));
}

/// Runs the vCPU until QEMU must service an exit, writing the details to `out_exit`.
///
/// # Safety
/// `vcpu` and `out_exit` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vcpu_run(vcpu: *mut LuigiVcpu, out_exit: *mut LuigiExit) -> i32 {
    catch_i32(|| {
        if vcpu.is_null() || out_exit.is_null() {
            return Err("luigi_vcpu_run: null pointer".into());
        }
        // SAFETY: checked non-null; caller guarantees valid `LuigiVcpu`.
        let vcpu_ref = unsafe { &*vcpu };
        let mut machine = vcpu_ref
            .inner
            .machine
            .lock()
            .map_err(|_| "vm mutex poisoned".to_string())?;
        let exit = match machine.run_until_exit() {
            Ok(e) => e,
            Err(err) => {
                // SAFETY: checked non-null writable `out_exit`.
                unsafe {
                    *out_exit = LuigiExit {
                        kind: LuigiExitKind::Error,
                        ..LuigiExit::default()
                    };
                }
                return Err(err.to_string());
            }
        };
        let c_exit = match exit {
            VmmExit::Mmio {
                pa,
                size,
                is_write,
                val,
            } => LuigiExit {
                kind: LuigiExitKind::Mmio,
                is_write: is_write as u8,
                size,
                addr_or_reg: pa,
                value: val,
                ..LuigiExit::default()
            },
            VmmExit::Sysreg { reg, is_write, val } => LuigiExit {
                kind: LuigiExitKind::Sysreg,
                is_write: is_write as u8,
                addr_or_reg: reg as u64,
                value: val,
                ..LuigiExit::default()
            },
            VmmExit::Psci { imm, pc, is_smc } => LuigiExit {
                kind: LuigiExitKind::Psci,
                is_write: is_smc as u8,
                addr_or_reg: imm as u64,
                pc,
                ..LuigiExit::default()
            },
            VmmExit::Wfi {
                wait_ns,
                timer_ppi_mask,
            } => LuigiExit {
                kind: LuigiExitKind::Wfi,
                value: wait_ns,
                extra: timer_ppi_mask,
                ..LuigiExit::default()
            },
            VmmExit::TimerSync {
                wait_ns,
                timer_ppi_mask,
            } => LuigiExit {
                kind: LuigiExitKind::TimerSync,
                value: wait_ns,
                extra: timer_ppi_mask,
                ..LuigiExit::default()
            },
            VmmExit::Shutdown => LuigiExit {
                kind: LuigiExitKind::Shutdown,
                ..LuigiExit::default()
            },
            VmmExit::Kick => LuigiExit {
                kind: LuigiExitKind::Kick,
                ..LuigiExit::default()
            },
            VmmExit::Brk { imm, pc } => LuigiExit {
                kind: LuigiExitKind::Brk,
                addr_or_reg: imm as u64,
                pc,
                ..LuigiExit::default()
            },
            VmmExit::Hlt { imm, pc } => LuigiExit {
                kind: LuigiExitKind::Hlt,
                addr_or_reg: imm as u64,
                pc,
                ..LuigiExit::default()
            },
        };
        // SAFETY: checked non-null writable `out_exit`.
        unsafe { *out_exit = c_exit };
        Ok(())
    })
}

/// Supplies the result value for the pending MMIO read, sysreg read, or PSCI exit (0 = resume, 1 = stop).
///
/// # Safety
/// `vcpu` must be a valid non-null handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vcpu_complete_exit(vcpu: *mut LuigiVcpu, value: u64) -> i32 {
    catch_i32(|| {
        if vcpu.is_null() {
            return Err("luigi_vcpu_complete_exit: null vcpu".into());
        }
        // SAFETY: checked non-null.
        let vcpu_ref = unsafe { &*vcpu };
        let mut machine = vcpu_ref
            .inner
            .machine
            .lock()
            .map_err(|_| "vm mutex poisoned".to_string())?;
        machine.complete_exit(value);
        Ok(())
    })
}

/// Reads the architectural arm64 vCPU state into `out_state`.
///
/// # Safety
/// `vcpu` and `out_state` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vcpu_get_state(vcpu: *mut LuigiVcpu, out_state: *mut LuigiVcpuState) -> i32 {
    catch_i32(|| {
        if vcpu.is_null() || out_state.is_null() {
            return Err("luigi_vcpu_get_state: null pointer".into());
        }
        // SAFETY: checked non-null.
        let vcpu_ref = unsafe { &*vcpu };
        let machine = vcpu_ref
            .inner
            .machine
            .lock()
            .map_err(|_| "vm mutex poisoned".to_string())?;
        let state = LuigiVcpuState::from(machine.get_vcpu_state());
        // SAFETY: checked non-null writable `out_state`.
        unsafe { *out_state = state };
        Ok(())
    })
}

/// Writes architectural arm64 vCPU state from `state` into Luigi.
///
/// # Safety
/// `vcpu` and `state` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vcpu_set_state(vcpu: *mut LuigiVcpu, state: *const LuigiVcpuState) -> i32 {
    catch_i32(|| {
        if vcpu.is_null() || state.is_null() {
            return Err("luigi_vcpu_set_state: null pointer".into());
        }
        // SAFETY: checked non-null.
        let vcpu_ref = unsafe { &*vcpu };
        // SAFETY: checked non-null readable `state`.
        let rust_state = VcpuState::from(unsafe { *state });
        let mut machine = vcpu_ref
            .inner
            .machine
            .lock()
            .map_err(|_| "vm mutex poisoned".to_string())?;
        machine.set_vcpu_state(&rust_state);
        Ok(())
    })
}

/// Resets vCPU state and restarts the in-VM stub cleanly.
///
/// # Safety
/// `vcpu` must be a valid non-null handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vcpu_reset(vcpu: *mut LuigiVcpu) -> i32 {
    catch_i32(|| {
        if vcpu.is_null() {
            return Err("luigi_vcpu_reset: null vcpu".into());
        }
        // SAFETY: checked non-null.
        let vcpu_ref = unsafe { &*vcpu };
        let mut machine = vcpu_ref
            .inner
            .machine
            .lock()
            .map_err(|_| "vm mutex poisoned".to_string())?;
        machine.reset_vcpu().map_err(|e| e.to_string())
    })
}

/// Updates the vCPU's external IRQ and FIQ lines atomically (safe to call from any thread).
///
/// # Safety
/// `vcpu` must be a valid non-null handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vcpu_set_irq(vcpu: *mut LuigiVcpu, irq: bool, fiq: bool) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !vcpu.is_null() {
            // SAFETY: checked non-null.
            let vcpu_ref = unsafe { &*vcpu };
            vcpu_ref.inner.kick.set_irq_lines(irq, fiq, 0);
        }
    }));
}

/// Interrupts a running [`luigi_vcpu_run`] from any thread (safe to call from any thread).
///
/// # Safety
/// `vcpu` must be a valid non-null handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vcpu_kick(vcpu: *mut LuigiVcpu) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !vcpu.is_null() {
            // SAFETY: checked non-null.
            let vcpu_ref = unsafe { &*vcpu };
            vcpu_ref.inner.kick.kick();
        }
    }));
}

/// Returns the asserted timer PPI bitmask (bit 0 = virtual PPI 27, bit 1 = physical PPI 30) and writes the earliest
/// remaining timer delay in nanoseconds (`u64::MAX` if no timer is armed) to `out_wait_ns` (if non-null).
///
/// # Safety
/// `vcpu` must be a valid non-null handle; `out_wait_ns` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vcpu_timer_state(vcpu: *mut LuigiVcpu, out_wait_ns: *mut u64) -> u64 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if vcpu.is_null() {
            return (0u64, u64::MAX);
        }
        // SAFETY: checked non-null.
        let vcpu_ref = unsafe { &*vcpu };
        let machine = match vcpu_ref.inner.machine.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::WouldBlock) => {
                vcpu_ref.inner.kick.kick();
                return (LUIGI_TIMER_STATE_BUSY, 1_000_000);
            }
            Err(std::sync::TryLockError::Poisoned(_)) => return (0u64, u64::MAX),
        };
        machine.timer_state()
    }));
    let (mask, wait_ns) = res.unwrap_or((0, u64::MAX));
    if !out_wait_ns.is_null() {
        // SAFETY: checked non-null writable pointer.
        unsafe { *out_wait_ns = wait_ns };
    }
    mask
}
