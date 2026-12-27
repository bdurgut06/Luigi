//! Stable C ABI used by QEMU's `accel/luigi` (`libluigi.so` / `libluigi.a`).
//!
//! The header `luigi.h` is generated from this crate by `cargo xtask build`. No Rust types or panics cross this
//! boundary.

use std::cell::RefCell;
use std::ffi::{CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Mutex, MutexGuard, TryLockError};

use luigi_vmm::{ExternalConfig, ExternalVcpu, ExternalVm, HostWatch, KickHandle, MAX_HOST_POINTS, VcpuState, VmmExit};

/// Version of the C ABI described by `luigi.h`. Bump it on every incompatible change.
pub const LUIGI_ABI_VERSION: u32 = 4;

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

/// Most hardware breakpoints of [`luigi_vcpu_set_hw_debug`].
pub const LUIGI_MAX_HW_BREAKPOINTS: usize = 16;
/// Most hardware watchpoints of [`luigi_vcpu_set_hw_debug`].
pub const LUIGI_MAX_HW_WATCHPOINTS: usize = 16;
/// [`LuigiWatchpoint::flags`]: stop before loads.
pub const LUIGI_WATCH_READ: u32 = 1 << 0;
/// [`LuigiWatchpoint::flags`]: stop before stores.
pub const LUIGI_WATCH_WRITE: u32 = 1 << 1;

const _: () = assert!(LUIGI_MAX_HW_BREAKPOINTS == MAX_HOST_POINTS && LUIGI_MAX_HW_WATCHPOINTS == MAX_HOST_POINTS);

/// A range watched by [`luigi_vcpu_set_hw_debug`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LuigiWatchpoint {
    pub addr: u64,
    pub len: u64,
    /// `LUIGI_WATCH_READ`, `LUIGI_WATCH_WRITE` or both.
    pub flags: u32,
    pub _pad: u32,
}

/// Opaque VM handle owned by the external VMM.
pub struct LuigiVm {
    vm: ExternalVm,
}

/// Opaque handle for one vCPU. May be called from any thread except where a function says otherwise.
pub struct LuigiVcpu {
    // `vcpu` is dropped before `kick` so the vCPU unregisters its kick target before the handle goes away.
    vcpu: Mutex<ExternalVcpu>,
    kick: KickHandle,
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
    /// How many vCPUs the VM may have (0 means 1, at most 64).
    pub max_vcpus: u32,
    /// Non-zero to use the per-user persistent translation cache (`$XDG_CACHE_HOME/luigi`, else
    /// `$HOME/.cache/luigi`) when `LUIGI_CACHE_DIR` is unset. With 0, only that variable enables a cache.
    pub default_cache: u32,
}

fn external_config(c: &LuigiVmConfig) -> Result<ExternalConfig, String> {
    let mut ext = ExternalConfig::default();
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
    if c.max_vcpus != 0 {
        if c.max_vcpus > 64 {
            return Err(format!(
                "luigi_vm_create: max_vcpus {} out of range 1..=64",
                c.max_vcpus
            ));
        }
        ext.max_vcpus = c.max_vcpus as usize;
    }
    ext.default_cache = c.default_cache != 0;
    Ok(ext)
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
    /// Reserved and never returned: `HLT` is UNDEFINED in the guest.
    Hlt = 8,
    Error = 9,
    /// A single step, breakpoint or watchpoint of the VMM's debugger. For a watchpoint, `extra` holds its
    /// `LUIGI_WATCH_*` flags (else 0), `value` the start of its range, `addr_or_reg` an address in the range that was
    /// accessed, and `is_write` whether the access stores.
    Debug = 10,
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
    /// `Sysreg`: the `Rt` register number. `Wfi`/`TimerSync`: the asserted timer PPI mask.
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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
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
    pub cntvoff_el2: u64,
    pub contextidr_el1: u64,
    pub par_el1: u64,
    pub amair_el1: u64,
    pub afsr0_el1: u64,
    pub afsr1_el1: u64,
    pub csselr_el1: u64,
    pub cntkctl_el1: u64,
    pub mdscr_el1: u64,
    pub oslsr_el1: u64,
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
            cntvoff_el2: s.cntvoff_el2,
            contextidr_el1: s.contextidr_el1,
            par_el1: s.par_el1,
            amair_el1: s.amair_el1,
            afsr0_el1: s.afsr0_el1,
            afsr1_el1: s.afsr1_el1,
            csselr_el1: s.csselr_el1,
            cntkctl_el1: s.cntkctl_el1,
            mdscr_el1: s.mdscr_el1,
            oslsr_el1: s.oslsr_el1,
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
            cntvoff_el2: s.cntvoff_el2,
            contextidr_el1: s.contextidr_el1,
            par_el1: s.par_el1,
            amair_el1: s.amair_el1,
            afsr0_el1: s.afsr0_el1,
            afsr1_el1: s.afsr1_el1,
            csselr_el1: s.csselr_el1,
            cntkctl_el1: s.cntkctl_el1,
            mdscr_el1: s.mdscr_el1,
            oslsr_el1: s.oslsr_el1,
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

/// Creates a new Luigi VM instance with `max_vcpus` vCPUs (`0` means 1, at most 64). Returns NULL on error (details
/// in [`luigi_last_error`]). May be called from any thread.
///
/// # Safety
/// `cfg` must be either null (defaults used) or point to a valid [`LuigiVmConfig`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vm_create(cfg: *const LuigiVmConfig) -> *mut LuigiVm {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| {
        let ext = if cfg.is_null() {
            ExternalConfig::default()
        } else {
            // SAFETY: caller guarantees non-null `cfg` points to a readable `LuigiVmConfig`.
            external_config(&unsafe { *cfg })?
        };
        let vm = ExternalVm::new(ext).map_err(|e| e.to_string())?;
        let vm = Box::new(LuigiVm { vm });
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
/// Call it after every vCPU thread has stopped using the VM. vCPU handles created from it may still be destroyed
/// afterwards, in any order.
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
/// Takes no vCPU lock and may be called from any thread; running vCPUs are stopped around the change.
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
        // SAFETY: caller guarantees `host_va` remains valid for `size` bytes while mapped.
        unsafe { vm_ref.vm.map_memory(guest_pa, host_va, size, readonly) }.map_err(|e| e.to_string())
    })
}

/// Unmaps a previously mapped guest physical memory region. Takes no vCPU lock and may be called from any thread.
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
        vm_ref.vm.unmap_memory(guest_pa, size).map_err(|e| e.to_string())
    })
}

/// Locks a vCPU, kicking it out of [`luigi_vcpu_run`] first if another thread is running it.
fn lock_vcpu(vcpu: &LuigiVcpu) -> Result<MutexGuard<'_, ExternalVcpu>, String> {
    match vcpu.vcpu.try_lock() {
        Ok(g) => Ok(g),
        Err(TryLockError::WouldBlock) => {
            vcpu.kick.kick();
            vcpu.vcpu.lock().map_err(|_| "vcpu mutex poisoned".to_string())
        }
        Err(TryLockError::Poisoned(_)) => Err("vcpu mutex poisoned".to_string()),
    }
}

/// Starts (`enable = true`) or stops tracking guest writes to a region previously mapped with [`luigi_mem_map`].
/// `guest_pa` and `size` must match the mapping exactly. May be called from any thread; takes no vCPU lock.
///
/// # Safety
/// `vm` must be a valid handle returned by [`luigi_vm_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_mem_set_dirty_log(vm: *mut LuigiVm, guest_pa: u64, size: u64, enable: bool) -> i32 {
    catch_i32(|| {
        if vm.is_null() {
            return Err("luigi_mem_set_dirty_log: null vm".into());
        }
        // SAFETY: checked non-null; caller guarantees valid `LuigiVm`.
        let vm_ref = unsafe { &*vm };
        vm_ref
            .vm
            .set_dirty_log(guest_pa, size, enable)
            .map_err(|e| e.to_string())
    })
}

/// Fetches and clears the dirty bitmap of a mapped region that has dirty tracking enabled.
///
/// `bitmap` receives one bit per 4 KiB page (bit `n % 64` of word `n / 64` is page `n`) and must hold `words` words,
/// at least `size / 4096` bits. May be called from any thread; takes no vCPU lock.
///
/// # Safety
/// `vm` must be a valid handle returned by [`luigi_vm_create`], and `bitmap` must be writable for `words` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_mem_get_dirty_log(
    vm: *mut LuigiVm,
    guest_pa: u64,
    size: u64,
    bitmap: *mut u64,
    words: usize,
) -> i32 {
    catch_i32(|| {
        if vm.is_null() || bitmap.is_null() {
            return Err("luigi_mem_get_dirty_log: null pointer".into());
        }
        // SAFETY: checked non-null; caller guarantees valid `LuigiVm`.
        let vm_ref = unsafe { &*vm };
        // SAFETY: checked non-null; caller guarantees `words` writable words.
        let bitmap = unsafe { std::slice::from_raw_parts_mut(bitmap, words) };
        vm_ref
            .vm
            .get_dirty_log(guest_pa, size, bitmap)
            .map_err(|e| e.to_string())
    })
}

/// Freezes (`running = false`) or resumes the guest counter and timers, so that guest time stands still while the
/// VMM has the machine paused. Call it only while no vCPU is inside [`luigi_vcpu_run`]; it takes no vCPU lock. May
/// be called from any thread. The counter starts running.
///
/// # Safety
/// `vm` must be a valid handle returned by [`luigi_vm_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vm_set_clock_running(vm: *mut LuigiVm, running: bool) -> i32 {
    catch_i32(|| {
        if vm.is_null() {
            return Err("luigi_vm_set_clock_running: null vm".into());
        }
        // SAFETY: checked non-null; caller guarantees valid `LuigiVm`.
        let vm_ref = unsafe { &*vm };
        vm_ref.vm.set_clock_running(running);
        Ok(())
    })
}

/// Drops all translated code, shadow page tables, TLBs, lookup tables, block map and exclusive monitors before a
/// loadvm restores guest memory. Call it with every vCPU stopped. May be called from any thread.
///
/// # Safety
/// `vm` must be a valid handle returned by [`luigi_vm_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vm_flush(vm: *mut LuigiVm) -> i32 {
    catch_i32(|| {
        if vm.is_null() {
            return Err("luigi_vm_flush: null vm".into());
        }
        // SAFETY: checked non-null; caller guarantees valid `LuigiVm`.
        let vm_ref = unsafe { &*vm };
        vm_ref.vm.flush_guest_state().map_err(|e| e.to_string())
    })
}

/// Drops the translations of the guest physical page containing `guest_pa` and clears lookup tables.
///
/// # Safety
/// `vm` must be a valid handle returned by [`luigi_vm_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vm_drop_guest_page(vm: *mut LuigiVm, guest_pa: u64) -> i32 {
    catch_i32(|| {
        if vm.is_null() {
            return Err("luigi_vm_drop_guest_page: null vm".into());
        }
        // SAFETY: checked non-null; caller guarantees valid `LuigiVm`.
        let vm_ref = unsafe { &*vm };
        vm_ref.vm.drop_guest_page(guest_pa).map_err(|e| e.to_string())
    })
}

/// Reads the current guest physical counter (`CNTPCT_EL0`) into `out`.
///
/// # Safety
/// `vm` must be a valid handle returned by [`luigi_vm_create`] and `out` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vm_get_counter(vm: *mut LuigiVm, out: *mut u64) -> i32 {
    catch_i32(|| {
        if vm.is_null() || out.is_null() {
            return Err("luigi_vm_get_counter: null pointer".into());
        }
        // SAFETY: checked non-null; caller guarantees valid `LuigiVm`.
        let vm_ref = unsafe { &*vm };
        // SAFETY: checked non-null writable `out`.
        unsafe { *out = vm_ref.vm.current_cntpct() };
        Ok(())
    })
}

/// Sets the guest physical counter value while the VM is stopped, so guest time continues after loadvm.
///
/// # Safety
/// `vm` must be a valid handle returned by [`luigi_vm_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vm_set_counter(vm: *mut LuigiVm, cntpct: u64) -> i32 {
    catch_i32(|| {
        if vm.is_null() {
            return Err("luigi_vm_set_counter: null vm".into());
        }
        // SAFETY: checked non-null; caller guarantees valid `LuigiVm`.
        let vm_ref = unsafe { &*vm };
        vm_ref.vm.set_cntpct(cntpct);
        Ok(())
    })
}

/// Tells a vCPU whether to single-step and whether software breakpoints are installed.
///
/// # Safety
/// `vcpu` must be a valid handle returned by [`luigi_vcpu_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vcpu_set_debug(vcpu: *mut LuigiVcpu, single_step: bool, breakpoints: bool) -> i32 {
    catch_i32(|| {
        if vcpu.is_null() {
            return Err("luigi_vcpu_set_debug: null vcpu".into());
        }
        // SAFETY: checked non-null; caller guarantees valid `LuigiVcpu`.
        let vcpu_ref = unsafe { &*vcpu };
        let vcpu_state = lock_vcpu(vcpu_ref)?;
        vcpu_state.set_debug_flags(single_step, breakpoints);
        Ok(())
    })
}

/// Replaces the hardware breakpoints and watchpoints of the VMM's debugger on one vCPU; `(NULL, 0)` removes them. They
/// match virtual addresses at EL0 and EL1, independently of the guest's own debug registers, and stop the vCPU with
/// [`LuigiExitKind::Debug`] before the instruction runs or the access happens. To resume past one, remove it and
/// single-step, as GDB does for Arm targets. While single-stepping, breakpoints do not stop.
///
/// At most [`LUIGI_MAX_HW_BREAKPOINTS`] breakpoints and [`LUIGI_MAX_HW_WATCHPOINTS`] watchpoints of 1 byte to 4 GiB.
/// Returns -1 and changes nothing for longer lists or an invalid watchpoint.
///
/// # Safety
/// `vcpu` must be a valid handle returned by [`luigi_vcpu_create`], and `breakpoints` and `watchpoints` must be
/// readable for `num_breakpoints` and `num_watchpoints` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vcpu_set_hw_debug(
    vcpu: *mut LuigiVcpu,
    breakpoints: *const u64,
    num_breakpoints: usize,
    watchpoints: *const LuigiWatchpoint,
    num_watchpoints: usize,
) -> i32 {
    catch_i32(|| {
        if vcpu.is_null()
            || (breakpoints.is_null() && num_breakpoints != 0)
            || (watchpoints.is_null() && num_watchpoints != 0)
        {
            return Err("luigi_vcpu_set_hw_debug: null pointer".into());
        }
        if num_breakpoints > LUIGI_MAX_HW_BREAKPOINTS || num_watchpoints > LUIGI_MAX_HW_WATCHPOINTS {
            return Err("luigi_vcpu_set_hw_debug: too many breakpoints or watchpoints".into());
        }
        let breakpoints = if num_breakpoints == 0 {
            &[]
        } else {
            // SAFETY: checked non-null; the caller guarantees `num_breakpoints` readable elements.
            unsafe { std::slice::from_raw_parts(breakpoints, num_breakpoints) }
        };
        let watchpoints = if num_watchpoints == 0 {
            &[]
        } else {
            // SAFETY: checked non-null; the caller guarantees `num_watchpoints` readable elements.
            unsafe { std::slice::from_raw_parts(watchpoints, num_watchpoints) }
        };
        let watchpoints: Vec<HostWatch> = watchpoints
            .iter()
            .map(|w| HostWatch {
                addr: w.addr,
                len: w.len,
                load: w.flags & LUIGI_WATCH_READ != 0,
                store: w.flags & LUIGI_WATCH_WRITE != 0,
            })
            .collect();
        // SAFETY: checked non-null; caller guarantees valid `LuigiVcpu`.
        let vcpu_ref = unsafe { &*vcpu };
        let mut vcpu_state = lock_vcpu(vcpu_ref)?;
        if !vcpu_state.set_hw_debug(breakpoints, &watchpoints) {
            return Err("luigi_vcpu_set_hw_debug: invalid watchpoint".into());
        }
        Ok(())
    })
}

/// Creates a vCPU handle for `index`, which must be below `max_vcpus` and not created before. Each index can be
/// created once; errors are reported through [`luigi_last_error`] and return NULL. May be called from any thread.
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
        // SAFETY: checked non-null; caller guarantees valid `LuigiVm`.
        let vm_ref = unsafe { &*vm };
        let vcpu = vm_ref
            .vm
            .create_vcpu(index as usize)
            .map_err(|e| format!("luigi_vcpu_create: {e}"))?;
        let kick = vcpu.kick_handle();
        let vcpu = Box::new(LuigiVcpu {
            vcpu: Mutex::new(vcpu),
            kick,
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

/// Destroys a vCPU handle created by [`luigi_vcpu_create`]. Safe to call with NULL. Call it after this vCPU's
/// `luigi_vcpu_run` has returned. Handles may be destroyed in any order, also after [`luigi_vm_destroy`].
///
/// # Safety
/// `vcpu` must be null or a live pointer returned by [`luigi_vcpu_create`] not yet destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vcpu_destroy(vcpu: *mut LuigiVcpu) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !vcpu.is_null() {
            // SAFETY: caller transfers ownership of a live `LuigiVcpu` pointer back to Rust.
            drop(unsafe { Box::from_raw(vcpu) });
        }
    }));
}

/// Runs the vCPU until QEMU must service an exit, writing the details to `out_exit`. Must be called by the single
/// thread that drives this vCPU, and not concurrently with another call on the same handle. Different vCPUs may run
/// on different threads at the same time. Locks only this vCPU.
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
        let mut vcpu_state = vcpu_ref.vcpu.lock().map_err(|_| "vcpu mutex poisoned".to_string())?;
        let exit = match vcpu_state.run_until_exit() {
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
            VmmExit::Sysreg { reg, rt, is_write, val } => LuigiExit {
                kind: LuigiExitKind::Sysreg,
                is_write: is_write as u8,
                addr_or_reg: reg as u64,
                value: val,
                extra: rt as u64,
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
            VmmExit::Debug { pc, watch: None } => LuigiExit {
                kind: LuigiExitKind::Debug,
                pc,
                ..LuigiExit::default()
            },
            VmmExit::Debug { pc, watch: Some(w) } => LuigiExit {
                kind: LuigiExitKind::Debug,
                is_write: w.is_store as u8,
                addr_or_reg: w.addr,
                value: w.start,
                pc,
                extra: (if w.load { LUIGI_WATCH_READ } else { 0 } | if w.store { LUIGI_WATCH_WRITE } else { 0 }) as u64,
                ..LuigiExit::default()
            },
        };
        // SAFETY: checked non-null writable `out_exit`.
        unsafe { *out_exit = c_exit };
        Ok(())
    })
}

/// Supplies the result value for the pending MMIO read, sysreg read, or PSCI exit (0 = resume, 1 = stop). Call it
/// on the vCPU's own thread between two [`luigi_vcpu_run`] calls.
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
        let mut vcpu_state = vcpu_ref.vcpu.lock().map_err(|_| "vcpu mutex poisoned".to_string())?;
        vcpu_state.complete_exit(value);
        Ok(())
    })
}

/// Refuses the pending exit instead of completing it, so the guest takes an exception on that instruction:
/// a synchronous external abort for MMIO, a synchronous exception with `ESR_EL1 = esr` for a system register access
/// (`esr = 0` means Undefined Instruction), and Undefined Instruction for a PSCI exit. `esr` is only used for
/// system registers. Call it on the vCPU's own thread between two [`luigi_vcpu_run`] calls.
///
/// # Safety
/// `vcpu` must be a valid non-null handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vcpu_fail_exit(vcpu: *mut LuigiVcpu, esr: u64) -> i32 {
    catch_i32(|| {
        if vcpu.is_null() {
            return Err("luigi_vcpu_fail_exit: null vcpu".into());
        }
        // SAFETY: checked non-null.
        let vcpu_ref = unsafe { &*vcpu };
        let mut vcpu_state = vcpu_ref.vcpu.lock().map_err(|_| "vcpu mutex poisoned".to_string())?;
        vcpu_state.fail_exit(esr).map_err(|e| e.to_string())
    })
}

/// Reads the architectural arm64 vCPU state into `out_state`.
///
/// The state is only precise when the vCPU stands between two instructions: after a `Kick` or `Wfi` exit, after a
/// reset, or before the first run. Other exits happen in the middle of an instruction (and MMIO in the middle of a
/// translated block), so complete them, call [`luigi_vcpu_kick`] and run until the `Kick` exit first. The same
/// applies to [`luigi_vcpu_set_state`]. At a PSCI exit the general-purpose registers are up to date as well.
///
/// May be called on the vCPU's own thread between runs, or from another thread while it is stopped. If the vCPU is
/// running in another thread, this kicks it and waits for [`luigi_vcpu_run`] to return.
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
        let vcpu_state = lock_vcpu(vcpu_ref)?;
        let state = LuigiVcpuState::from(vcpu_state.get_vcpu_state());
        // SAFETY: checked non-null writable `out_state`.
        unsafe { *out_state = state };
        Ok(())
    })
}

/// Writes architectural arm64 vCPU state from `state` into Luigi. Call it on the vCPU's own thread between runs, or
/// from another thread while it is stopped; a running vCPU is kicked and waited for like [`luigi_vcpu_get_state`].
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
        let mut vcpu_state = lock_vcpu(vcpu_ref)?;
        vcpu_state.set_vcpu_state(&rust_state);
        Ok(())
    })
}

/// Resets vCPU state and restarts the in-VM stub cleanly. Call it on the vCPU's own thread between runs, or from
/// another thread while it is stopped; a running vCPU is kicked and waited for like [`luigi_vcpu_get_state`].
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
        let mut vcpu_state = lock_vcpu(vcpu_ref)?;
        vcpu_state.reset_vcpu().map_err(|e| e.to_string())
    })
}

/// Updates the vCPU's external IRQ and FIQ lines atomically. May be called from any thread; it never waits for the
/// vCPU to stop.
///
/// # Safety
/// `vcpu` must be a valid non-null handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vcpu_set_irq(vcpu: *mut LuigiVcpu, irq: bool, fiq: bool) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !vcpu.is_null() {
            // SAFETY: checked non-null.
            let vcpu_ref = unsafe { &*vcpu };
            vcpu_ref.kick.set_irq_lines(irq, fiq, 0);
        }
    }));
}

/// Interrupts a running [`luigi_vcpu_run`] from any thread. It never waits for the vCPU to stop.
///
/// # Safety
/// `vcpu` must be a valid non-null handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn luigi_vcpu_kick(vcpu: *mut LuigiVcpu) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !vcpu.is_null() {
            // SAFETY: checked non-null.
            let vcpu_ref = unsafe { &*vcpu };
            vcpu_ref.kick.kick();
        }
    }));
}

/// Returns the asserted timer PPI bitmask (bit 0 = virtual PPI 27, bit 1 = physical PPI 30) and writes the earliest
/// remaining timer delay in nanoseconds (`u64::MAX` if no timer is armed) to `out_wait_ns` (if non-null).
///
/// May be called from any thread. If the vCPU is busy running, it kicks it and returns [`LUIGI_TIMER_STATE_BUSY`]
/// instead of waiting.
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
        let vcpu_state = match vcpu_ref.vcpu.try_lock() {
            Ok(g) => g,
            Err(TryLockError::WouldBlock) => {
                vcpu_ref.kick.kick();
                return (LUIGI_TIMER_STATE_BUSY, 1_000_000);
            }
            Err(TryLockError::Poisoned(_)) => return (0u64, u64::MAX),
        };
        vcpu_state.timer_state()
    }));
    let (mask, wait_ns) = res.unwrap_or((0, u64::MAX));
    if !out_wait_ns.is_null() {
        // SAFETY: checked non-null writable pointer.
        unsafe { *out_wait_ns = wait_ns };
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_cache_is_off_unless_the_vmm_asks_for_it() {
        let mut c = LuigiVmConfig {
            max_insns: 0,
            optimize: 1,
            max_regs: 0,
            trap_brk: 0,
            trap_hvc: 1,
            cntfrq_hz: 0,
            max_vcpus: 0,
            default_cache: 0,
        };
        assert!(!external_config(&c).unwrap().default_cache);
        assert!(!ExternalConfig::default().default_cache);
        c.default_cache = 1;
        assert!(external_config(&c).unwrap().default_cache);
    }
}
