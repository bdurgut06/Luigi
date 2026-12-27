//! Shared KVM VM state and per-vCPU objects for several vCPUs (`docs/smp.md`).

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once, RwLock, TryLockError, Weak};

use luigi_ir::PlainSysReg;
use luigi_jit::Context;
use luigi_mmu::debug::{DBG_HOST_STEP, HostDebug, HostWatch};
use luigi_mmu::proto::{
    CALL_UNDEF, CODE_FLUSH, CTX_OFF_SYS, DEBUG_STOP_WATCHPOINT, ESR_UNDEF, ExitCmd, FEAT_FSGSBASE, FEAT_INVPCID,
    FEAT_PCID, FEAT_SMEP, LUIGI_EXIT_PORT, MAX_VCPUS, PHYSMAP_FLUSH, PHYSMAP_SYNC, PSTATE_DAIF_MASK, PSTATE_EL1H,
    PSTATE_NZCV_MASK, PlainSysRegs, RAM_FLAG_READONLY, RamRegion, TRANSLATE_ERROR, TRANSLATE_INSN_ABORT, TRANSLATE_OK,
    TRANSLATE_RETRY, VcpuPrivState, sysreg,
};
use luigi_mmu::views::{
    CODE_EL1_SIZE, CODE_GPA_BASE, CODE_RW_SIZE, CTRL_GPA_BASE, CTRL_OFF_CTX, CTRL_OFF_PRIV, CTRL_OFF_PT_POOL,
    CTRL_OFF_SHARED, CTRL_PT_POOL_SIZE, CTRL_SIZE, CTX_VA, EL0_EPILOGUE_VA, EL0_LOOKUP_VA, EL0_STACK_TOP_VA,
    EL1_LOOKUP_VA, FAULT_TABLE_VA, PT_POOL_VA, SOFT_TLB_VA, STUB_ENTRY_RSP, STUB_GPA_BASE, STUB_SIZE, ctrl_gpa,
    stub_gpa,
};
use luigi_mmu::walk::PhysReader;

use crate::jit_service::{
    BlockMode, GuestMemory, GuestPage, JitService, LOOKAHEAD, PhysMem, PreparedResult, PrivateCtrl, PublishOutcome,
    SharedMem, TransRegs, Translated, WorkerPool, clear_lookups, worker_threads_from_env,
};
use crate::kvm::{
    KVM_MEM_LOG_DIRTY_PAGES, KVM_MEM_READONLY, Kvm, KvmCpuid2, KvmExit, KvmRegs, KvmSegment, KvmUserspaceMemoryRegion,
    KvmXcr, KvmXcrs, Vcpu, Vm,
};
use crate::memmap::{MappedRegion, MemMap};
use crate::pagetable::{self, HOST_PT_POOL_PAGES};
use crate::profile::{self, ExitStats};
use crate::{MmapBuf, STUB_IMAGE, VmmError, code_seg, data_seg, elf};

/// Architectural arm64 vCPU state synchronized between Luigi and an external VMM (QEMU `CPUARMState`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VcpuState {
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

/// The watchpoint of [`ExternalVcpu::set_hw_debug`] that a [`VmmExit::Debug`] stopped for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WatchStop {
    /// An address that the access and the watched range share.
    pub addr: u64,
    /// Start of the watched range.
    pub start: u64,
    /// The watchpoint watches loads.
    pub load: bool,
    /// The watchpoint watches stores.
    pub store: bool,
    /// The access that hit it was a store.
    pub is_store: bool,
}

/// Reason [`crate::ExternalVcpu::run_until_exit`] returned control to the external VMM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VmmExit {
    Mmio {
        pa: u64,
        size: u8,
        is_write: bool,
        val: u64,
    },
    Sysreg {
        reg: u16,
        rt: u8,
        is_write: bool,
        val: u64,
    },
    Psci {
        imm: u16,
        pc: u64,
        is_smc: bool,
    },
    Wfi {
        wait_ns: u64,
        timer_ppi_mask: u64,
    },
    TimerSync {
        wait_ns: u64,
        timer_ppi_mask: u64,
    },
    Shutdown,
    Kick,
    Brk {
        imm: u16,
        pc: u64,
    },
    /// The host's debugger has the vCPU stopped at `pc`: after a single step, or before the instruction of a
    /// breakpoint or (with `watch`) of an access to a watched range.
    Debug {
        pc: u64,
        watch: Option<WatchStop>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PendingExit {
    Mmio,
    Sysreg,
    Psci,
    Brk,
}

struct KickTargets {
    ctx_pending: *const AtomicU8,
    host_stop: *const AtomicU32,
    irq_pending: *const AtomicU32,
    running_tid: Option<libc::pthread_t>,
    kicked: bool,
}

// SAFETY: atomic pointers point into the vCPU's control memory, cleared under the mutex before it is dropped.
unsafe impl Send for KickTargets {}

/// Thread-safe handle allowing another host thread to interrupt one vCPU or update its IRQ lines.
#[derive(Clone)]
pub struct KickHandle {
    inner: Arc<Mutex<Option<KickTargets>>>,
}

impl KickHandle {
    /// Marks the vCPU to exit at the next block boundary and sends `SIGUSR1` if it is currently in `KVM_RUN`.
    pub fn kick(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = guard.as_mut() {
            t.kicked = true;
            // SAFETY: the mutex guarantees the control memory is still alive while the slot is `Some`.
            unsafe {
                (*t.host_stop).store(1, Ordering::Release);
                (*t.ctx_pending).store(1, Ordering::Release);
            }
            if let Some(tid) = t.running_tid {
                // SAFETY: `tid` is the host thread currently executing `run_until_exit`.
                unsafe { libc::pthread_kill(tid, libc::SIGUSR1) };
            }
        }
    }

    /// Updates the pending IRQ/FIQ/timer-enable mask atomically without acquiring the vCPU run lock.
    pub fn set_irq_lines(&self, irq: bool, fiq: bool, timer_en_mask: u64) {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = guard.as_ref() {
            let word = (irq as u32) | ((fiq as u32) << 1) | (((timer_en_mask & 3) as u32) << 8);
            // SAFETY: the mutex guarantees the control memory is still alive while the slot is `Some`.
            unsafe {
                if (*t.irq_pending).swap(word, Ordering::AcqRel) != word {
                    (*t.ctx_pending).store(1, Ordering::Release);
                }
            }
        }
    }
}

fn interrupt_kick_slot(slot: &Arc<Mutex<Option<KickTargets>>>) {
    let guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(t) = guard.as_ref() {
        // SAFETY: the mutex guarantees the control memory is still alive while the slot is `Some`.
        unsafe {
            (*t.host_stop).store(1, Ordering::Release);
            (*t.ctx_pending).store(1, Ordering::Release);
        }
        if let Some(tid) = t.running_tid {
            // SAFETY: `tid` is the host thread currently executing `run_until_exit`.
            unsafe { libc::pthread_kill(tid, libc::SIGUSR1) };
        }
    }
}

extern "C" fn noop_sigusr1(_sig: libc::c_int) {}

fn ensure_sigusr1_handler() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        // SAFETY: inspect the current SIGUSR1 disposition; only install a no-op handler if still SIG_DFL so we do
        // not clobber QEMU's own SIG_IPI handler.
        unsafe {
            let mut old: libc::sigaction = std::mem::zeroed();
            if libc::sigaction(libc::SIGUSR1, std::ptr::null(), &mut old) == 0 && old.sa_sigaction == libc::SIG_DFL {
                let mut sa: libc::sigaction = std::mem::zeroed();
                sa.sa_sigaction = noop_sigusr1 as *const () as usize;
                sa.sa_flags = 0; // no SA_RESTART so KVM_RUN returns EINTR
                libc::sigemptyset(&mut sa.sa_mask);
                libc::sigaction(libc::SIGUSR1, &sa, std::ptr::null_mut());
            }
        }
    });
}

/// Configuration for [`ExternalVm`] and [`crate::ExternalMachine`].
#[derive(Clone, Debug)]
pub struct ExternalConfig {
    pub max_insns: usize,
    pub optimize: bool,
    pub max_regs: usize,
    pub trap_brk_to_host: bool,
    pub trap_hvc_to_host: bool,
    pub cntfrq_hz: u64,
    pub max_vcpus: usize,
    /// Use the per-user persistent translation cache when `LUIGI_CACHE_DIR` is unset (QEMU does; tests must not).
    pub default_cache: bool,
}

impl Default for ExternalConfig {
    fn default() -> ExternalConfig {
        ExternalConfig {
            max_insns: 64,
            optimize: true,
            max_regs: luigi_x86::ALLOCATABLE.len(),
            trap_brk_to_host: false,
            trap_hvc_to_host: true,
            cntfrq_hz: crate::DEFAULT_CNTFRQ_HZ,
            max_vcpus: 1,
            default_cache: false,
        }
    }
}

// ---- World stopping (docs/smp.md 2.3) --------------------------------------------------------------------------------

const VCPU_OUTSIDE: u32 = 0;
const VCPU_OUTSIDE_MID: u32 = 1;
const VCPU_RUNNING: u32 = 2;

/// How often a waiting capacity flush checks whether its own vCPU was kicked.
const KICK_POLL: std::time::Duration = std::time::Duration::from_millis(1);

const STOP_FLUSH: u32 = 1;
const STOP_MEMORY: u32 = 2;

/// Per-vCPU host-side state plus the stop protocol (docs/smp.md 2.3), with no KVM dependency.
///
/// `enter`/`leave` publish state changes with `SeqCst`; a stopper sets the stop flag and then reads the states, so
/// one side always sees the other. `interrupt(vcpu)` sets `host_stop` and `pending` on a running (or mid-block) vCPU
/// and signals its thread.
struct WorldGate {
    states: Vec<AtomicU32>,
    stop: AtomicU32,
    mu: Mutex<()>,
    cv: Condvar,
    interrupt: Box<dyn Fn(usize) + Send + Sync>,
}

struct WorldGuard<'a> {
    gate: &'a WorldGate,
    bit: u32,
}

impl WorldGate {
    fn new(nr_vcpus: usize, interrupt: Box<dyn Fn(usize) + Send + Sync>) -> WorldGate {
        WorldGate {
            states: (0..nr_vcpus).map(|_| AtomicU32::new(VCPU_OUTSIDE)).collect(),
            stop: AtomicU32::new(0),
            mu: Mutex::new(()),
            cv: Condvar::new(),
            interrupt,
        }
    }

    /// Marks the vCPU as running, then checks for a stop request. Fast path: one store and one load.
    fn enter(&self, vcpu: usize, mid_block: bool) {
        self.states[vcpu].store(VCPU_RUNNING, Ordering::SeqCst);
        if self.stop.load(Ordering::SeqCst) == 0 {
            return;
        }
        let mut guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let flags = self.stop.load(Ordering::SeqCst);
            if flags == 0 {
                self.states[vcpu].store(VCPU_RUNNING, Ordering::SeqCst);
                if self.stop.load(Ordering::SeqCst) == 0 {
                    return;
                }
                continue;
            }
            if mid_block {
                if flags & STOP_MEMORY == 0 {
                    // Only a flush stopper, which needs a block boundary: run to the next one, with host_stop/pending
                    // set. If a memory stopper is there as well, it already counts this vCPU as outside, so it must
                    // stay there; the flush gives way. `stop` cannot change here, because `mu` is held.
                    self.states[vcpu].store(VCPU_RUNNING, Ordering::SeqCst);
                    return;
                }
                // A memory stop accepts mid-block vCPUs as outside, so wait here without entering the guest.
                self.states[vcpu].store(VCPU_OUTSIDE_MID, Ordering::SeqCst);
                self.cv.notify_all();
                while self.stop.load(Ordering::SeqCst) & STOP_MEMORY != 0 {
                    guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                continue;
            }
            // At a block boundary: be outside and wait for the world to resume.
            self.states[vcpu].store(VCPU_OUTSIDE, Ordering::SeqCst);
            self.cv.notify_all();
            while self.stop.load(Ordering::SeqCst) != 0 {
                guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
        }
    }

    /// Marks the vCPU outside (or outside mid-block). Fast path: one store and one load.
    fn leave(&self, vcpu: usize, mid_block: bool) {
        let state = if mid_block { VCPU_OUTSIDE_MID } else { VCPU_OUTSIDE };
        self.states[vcpu].store(state, Ordering::SeqCst);
        if self.stop.load(Ordering::SeqCst) != 0 {
            let _guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
            self.cv.notify_all();
        }
    }

    /// Marks a destroyed or reset vCPU outside forever.
    fn mark_outside(&self, vcpu: usize) {
        self.leave(vcpu, false);
    }

    /// Stops every other vCPU at a block boundary for a capacity flush. Returns `None` if the caller was kicked
    /// or a memory-map stop was requested, in which case the caller gives way and retries later.
    fn stop_for_flush<'a>(&'a self, vcpu: usize, kicked: impl Fn() -> bool) -> Option<WorldGuard<'a>> {
        let mut guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        if (self.stop.load(Ordering::SeqCst) & (STOP_FLUSH | STOP_MEMORY)) != 0 {
            return None;
        }
        self.stop.fetch_or(STOP_FLUSH, Ordering::SeqCst);
        self.cv.notify_all();
        loop {
            if (self.stop.load(Ordering::SeqCst) & STOP_MEMORY) != 0 || kicked() {
                self.stop.fetch_and(!STOP_FLUSH, Ordering::SeqCst);
                self.cv.notify_all();
                return None;
            }
            let mut all_outside = true;
            for v in 0..self.states.len() {
                if v == vcpu {
                    continue;
                }
                if self.states[v].load(Ordering::SeqCst) != VCPU_OUTSIDE {
                    all_outside = false;
                    (self.interrupt)(v);
                }
            }
            if all_outside {
                return Some(WorldGuard {
                    gate: self,
                    bit: STOP_FLUSH,
                });
            }
            // A kick does not signal `cv`, so look at `kicked` from time to time.
            let (g, _) = self
                .cv
                .wait_timeout(guard, KICK_POLL)
                .unwrap_or_else(|e| e.into_inner());
            guard = g;
        }
    }

    /// Stops the world for a memory-map change, accepting other vCPUs that are outside mid-block. `caller` is the
    /// vCPU whose host thread requested the change, if any; it is already outside and does not count.
    fn stop_for_memory<'a>(&'a self, caller: Option<usize>) -> WorldGuard<'a> {
        let mut guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        while (self.stop.load(Ordering::SeqCst) & STOP_MEMORY) != 0 {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        self.stop.fetch_or(STOP_MEMORY, Ordering::SeqCst);
        self.cv.notify_all();
        loop {
            let mut all_outside = true;
            for v in 0..self.states.len() {
                if Some(v) == caller {
                    continue;
                }
                if self.states[v].load(Ordering::SeqCst) == VCPU_RUNNING {
                    all_outside = false;
                    (self.interrupt)(v);
                }
            }
            if all_outside {
                return WorldGuard {
                    gate: self,
                    bit: STOP_MEMORY,
                };
            }
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }
}

impl Drop for WorldGuard<'_> {
    fn drop(&mut self) {
        let _guard = self.gate.mu.lock().unwrap_or_else(|e| e.into_inner());
        self.gate.stop.fetch_and(!self.bit, Ordering::SeqCst);
        self.gate.cv.notify_all();
    }
}

// ---- Shared VM state -------------------------------------------------------------------------------------------------

struct VcpuSlotInfo {
    /// Pointer to this vCPU's private `VcpuPrivState`.
    ps: usize,
}

struct VmShared {
    _kvm: Kvm,
    vm: Vm,
    max_vcpus: usize,
    cpuid: KvmCpuid2,
    has_xsave: bool,
    xcr0_mask: u64,
    host: luigi_x86::HostFeatures,
    features: AtomicU64,
    stub_entry: u64,
    cntfrq_hz: u64,
    trap_brk_to_host: u8,
    trap_hvc_to_host: u8,
    tsc_freq_hz: AtomicU64,
    tsc_boot: AtomicU64,
    clock_stopped_at: Mutex<Option<u64>>,
    _stub0_mem: MmapBuf,
    ctrl0_mem: MmapBuf,
    code_mem: MmapBuf,
    vcpu0_flat_pml4_pa: u64,
    vcpu0_window_pdpt_pa: u64,
    host_pt_used: AtomicU32,
    memmap: Arc<RwLock<MemMap>>,
    jit: Arc<Mutex<JitService>>,
    jit_worker: Option<WorkerPool>,
    physmap_edit: Mutex<()>,
    vcpus: Mutex<Vec<Option<VcpuSlotInfo>>>,
    tids: Vec<AtomicU64>,
    kick: Vec<Arc<Mutex<Option<KickTargets>>>>,
    gate: WorldGate,
    stats: ExitStats,
    reported: AtomicBool,
    /// Block map hits and misses of vCPUs that were destroyed.
    ended_block_map: [AtomicU64; 2],
    create_lock: Mutex<()>,
    claimed: Vec<AtomicBool>,
}

// SAFETY: the memory mappings are read by guest vCPUs and the host; shared writes follow `docs/smp.md` 2.1/2.2 and
// host-side mutations of page tables/`ram_regions` happen with the world stopped and the physmap edit lock held.
unsafe impl Sync for VmShared {}

impl VmShared {
    fn shared_mem(&self) -> SharedMem {
        // SAFETY: `ctrl0_mem` and `code_mem` live in `VmShared` for `SharedMem`'s lifetime, and `ctrl0_mem` holds
        // the shared part of control memory.
        unsafe { SharedMem::new(self.ctrl0_mem.as_ptr(), self.code_mem.as_ptr()) }
    }

    /// vCPU 0's control memory. Forming a reference to it needs the world stopped and the physmap edit lock held, because
    /// it contains the page tables that every vCPU walks.
    fn ctrl0_slice(&self) -> *mut [u8] {
        std::ptr::slice_from_raw_parts_mut(self.ctrl0_mem.as_ptr(), CTRL_SIZE)
    }

    fn current_vcpu_caller(&self) -> Option<usize> {
        // SAFETY: `pthread_self` returns the current thread identifier.
        let tid = unsafe { libc::pthread_self() } as u64;
        for (i, t) in self.tids.iter().enumerate() {
            if t.load(Ordering::Acquire) == tid {
                return Some(i);
            }
        }
        None
    }

    fn sync_ram_regions(&self, regions: &[RamRegion], dirty_bits: u32) {
        let vcpus = self.vcpus.lock().unwrap_or_else(|e| e.into_inner());
        for slot in vcpus.iter().flatten() {
            // SAFETY: the registry keeps the vCPU's control memory alive; map/unmap hold the world-stop guard
            // while the guest is not using its private state.
            let ps = unsafe { &mut *(slot.ps as *mut VcpuPrivState) };
            ps.num_ram_regions = regions.len() as u32;
            for (i, region) in regions.iter().enumerate() {
                ps.ram_regions[i] = *region;
            }
            ps.physmap_dirty.fetch_or(dirty_bits, Ordering::AcqRel);
        }
    }

    fn set_code_flush_others(&self, skip: usize) {
        let vcpus = self.vcpus.lock().unwrap_or_else(|e| e.into_inner());
        for (i, slot) in vcpus.iter().enumerate() {
            if i == skip {
                continue;
            }
            if let Some(slot) = slot {
                // SAFETY: the registry keeps the vCPU's control memory alive and its state is outside.
                let ps = unsafe { &mut *(slot.ps as *mut VcpuPrivState) };
                ps.physmap_dirty.fetch_or(CODE_FLUSH, Ordering::AcqRel);
            }
        }
    }

    fn write_ram_regions(&self, memmap: &MemMap, dirty_bits: u32) {
        let regions: Vec<RamRegion> = memmap.regions().iter().map(region_to_ram).collect();
        self.sync_ram_regions(&regions, dirty_bits);
    }

    /// # Safety
    /// The caller must ensure `host_va` remains valid and mapped for `size` bytes until the region is unmapped or
    /// the VM is dropped.
    unsafe fn map_memory(&self, guest_pa: u64, host_va: *mut u8, size: u64, readonly: bool) -> Result<(), VmmError> {
        if (guest_pa | host_va as u64 | size) & 0xFFF != 0 {
            return Err(VmmError::Invalid(format!(
                "memory region is not page-aligned: guest {guest_pa:#x}, host {host_va:p}, size {size:#x}"
            )));
        }
        let _edit = self.physmap_edit.lock().unwrap_or_else(|e| e.into_inner());
        let caller = self.current_vcpu_caller();
        let _world = self.gate.stop_for_memory(caller);
        let _jit = self.jit.lock().unwrap_or_else(|e| e.into_inner());
        let mut memmap = self.memmap.write().unwrap_or_else(|e| e.into_inner());
        let region = memmap
            .insert(guest_pa, host_va as usize, size, readonly)
            .map_err(|e| VmmError::Invalid(e.into()))?;

        let kvm_region = kvm_region(&region);
        // SAFETY: caller guarantees `host_va` stays valid until unmapped or dropped.
        if let Err(e) = unsafe { self.vm.set_user_memory_region(&kvm_region) } {
            memmap.remove(region.guest_pa, region.size);
            return Err(VmmError::Io(e));
        }

        let new_used = {
            // SAFETY: the world is stopped and the physmap edit lock is held.
            let ctrl = unsafe { &mut *self.ctrl0_slice() };
            match pagetable::map_physmap_region(
                ctrl,
                self.host_pt_used.load(Ordering::Acquire),
                HOST_PT_POOL_PAGES,
                self.vcpu0_flat_pml4_pa,
                region.guest_pa,
                region.x86_gpa,
                region.size,
                !readonly,
            ) {
                Ok(used) => used,
                Err(e) => {
                    let empty = empty_region(region.slot, region.x86_gpa);
                    // SAFETY: removing the slot we just added on rollback; its backing memory is still live.
                    let _ = unsafe { self.vm.set_user_memory_region(&empty) };
                    memmap.remove(region.guest_pa, region.size);
                    return Err(VmmError::Invalid(e.into()));
                }
            }
        };
        self.host_pt_used.store(new_used, Ordering::Release);
        self.write_ram_regions(&memmap, PHYSMAP_SYNC);
        Ok(())
    }

    fn unmap_memory(&self, guest_pa: u64, size: u64) -> Result<(), VmmError> {
        let _edit = self.physmap_edit.lock().unwrap_or_else(|e| e.into_inner());
        let caller = self.current_vcpu_caller();
        let _world = self.gate.stop_for_memory(caller);
        let mut jit = self.jit.lock().unwrap_or_else(|e| e.into_inner());
        let mut memmap = self.memmap.write().unwrap_or_else(|e| e.into_inner());
        let Some(region) = memmap.remove(guest_pa, size) else {
            return Err(no_region(guest_pa, size));
        };

        let new_used = {
            // SAFETY: the world is stopped and the physmap edit lock is held.
            let ctrl = unsafe { &mut *self.ctrl0_slice() };
            pagetable::unmap_physmap_region(
                ctrl,
                self.host_pt_used.load(Ordering::Acquire),
                HOST_PT_POOL_PAGES,
                self.vcpu0_flat_pml4_pa,
                region.guest_pa,
                region.size,
            )
            .map_err(|e| VmmError::Invalid(e.into()))?
        };
        self.host_pt_used.store(new_used, Ordering::Release);

        let empty = empty_region(region.slot, region.x86_gpa);
        // SAFETY: unmapping the slot removes KVM's reference to the host memory.
        unsafe { self.vm.set_user_memory_region(&empty)? };

        self.write_ram_regions(&memmap, PHYSMAP_SYNC | PHYSMAP_FLUSH | CODE_FLUSH);
        let smem = self.shared_mem();
        jit.drop_all(smem);
        Ok(())
    }

    fn set_dirty_log(&self, guest_pa: u64, size: u64, enable: bool) -> Result<(), VmmError> {
        let _edit = self.physmap_edit.lock().unwrap_or_else(|e| e.into_inner());
        let mut memmap = self.memmap.write().unwrap_or_else(|e| e.into_inner());
        let idx = memmap
            .regions()
            .iter()
            .position(|r| r.guest_pa == guest_pa && r.size == size)
            .ok_or_else(|| no_region(guest_pa, size))?;
        if memmap.regions()[idx].dirty_log == enable {
            return Ok(());
        }
        let updated = MappedRegion {
            dirty_log: enable,
            ..memmap.regions()[idx]
        };
        // SAFETY: only the flags of an existing slot change; its host mapping stays the same.
        unsafe { self.vm.set_user_memory_region(&kvm_region(&updated))? };
        memmap.regions_mut()[idx] = updated;
        Ok(())
    }

    fn get_dirty_log(&self, guest_pa: u64, size: u64, bitmap: &mut [u64]) -> Result<(), VmmError> {
        let _edit = self.physmap_edit.lock().unwrap_or_else(|e| e.into_inner());
        let region = {
            let memmap = self.memmap.read().unwrap_or_else(|e| e.into_inner());
            *memmap
                .regions()
                .iter()
                .find(|r| r.guest_pa == guest_pa && r.size == size)
                .ok_or_else(|| no_region(guest_pa, size))?
        };
        if !region.dirty_log {
            return Err(VmmError::Invalid(format!(
                "dirty logging is off for guest_pa={guest_pa:#x} size={size:#x}"
            )));
        }
        // A mismatch with the mapped region would clear KVM's log for pages the caller does not store.
        let pages = region.size / 4096;
        if (bitmap.len() as u64) * 64 < pages {
            return Err(VmmError::Invalid(format!(
                "dirty log bitmap holds {} bits, {pages} pages need at least {} words",
                bitmap.len() * 64,
                pages.div_ceil(64)
            )));
        }
        self.vm.get_dirty_log(region.slot, pages, bitmap)?;
        Ok(())
    }

    /// Drops every translation and shadow/TLB state before a loadvm restores guest memory.
    fn flush_guest_state(&self) -> Result<(), VmmError> {
        let _edit = self.physmap_edit.lock().unwrap_or_else(|e| e.into_inner());
        let caller = self.current_vcpu_caller();
        let _world = self.gate.stop_for_memory(caller);
        let mut jit = self.jit.lock().unwrap_or_else(|e| e.into_inner());
        let smem = self.shared_mem();
        jit.drop_all(smem);
        let vcpus = self.vcpus.lock().unwrap_or_else(|e| e.into_inner());
        for slot in vcpus.iter().flatten() {
            // SAFETY: the registry keeps the vCPU's control memory alive and it is outside the guest.
            let ps = unsafe { &mut *(slot.ps as *mut VcpuPrivState) };
            ps.physmap_dirty
                .fetch_or(PHYSMAP_SYNC | PHYSMAP_FLUSH | CODE_FLUSH, Ordering::AcqRel);
            // The boundary between vCPUs' control memory: `VcpuPrivState` is at `CTRL_OFF_PRIV`.
            // SAFETY: `slot.ps` points at `ctrl + CTRL_OFF_PRIV`, and the whole control page is live.
            let base = unsafe { (slot.ps as *mut u8).sub(CTRL_OFF_PRIV) };
            // SAFETY: `CTRL_OFF_CTX` is inside that control page, page-aligned.
            let ctx = unsafe { &mut *base.add(CTRL_OFF_CTX).cast::<Context>() };
            ctx.excl_addr = u64::MAX;
            ctx.excl_val_lo = 0;
            ctx.excl_val_hi = 0;
            ctx.excl_size = 0;
        }
        Ok(())
    }

    /// Drops translations of one guest physical page and forces every vCPU to forget its lookup tables and chains.
    fn drop_guest_page(&self, guest_pa: u64) -> Result<(), VmmError> {
        let _edit = self.physmap_edit.lock().unwrap_or_else(|e| e.into_inner());
        let caller = self.current_vcpu_caller();
        let _world = self.gate.stop_for_memory(caller);
        let mut jit = self.jit.lock().unwrap_or_else(|e| e.into_inner());
        let smem = self.shared_mem();
        jit.drop_page(guest_pa & !0xFFF, smem);
        self.set_code_flush_others(usize::MAX);
        Ok(())
    }

    fn current_cntpct(&self) -> u64 {
        let freq = self.tsc_freq_hz.load(Ordering::Acquire);
        if freq == 0 {
            return 0;
        }
        let stopped = *self.clock_stopped_at.lock().unwrap_or_else(|e| e.into_inner());
        let tsc = stopped.unwrap_or_else(host_tsc);
        let delta = tsc.wrapping_sub(self.tsc_boot.load(Ordering::Acquire)) as u128;
        ((delta * self.cntfrq_hz as u128) / freq as u128) as u64
    }

    fn set_cntpct(&self, cntpct: u64) {
        let freq = self.tsc_freq_hz.load(Ordering::Acquire);
        if freq == 0 {
            return;
        }
        let stopped = *self.clock_stopped_at.lock().unwrap_or_else(|e| e.into_inner());
        let tsc = stopped.unwrap_or_else(host_tsc);
        let ticks = (cntpct as u128 * freq as u128) / self.cntfrq_hz.max(1) as u128;
        let new_boot = tsc.wrapping_sub(ticks as u64);
        self.tsc_boot.store(new_boot, Ordering::Release);
        let vcpus = self.vcpus.lock().unwrap_or_else(|e| e.into_inner());
        for slot in vcpus.iter().flatten() {
            // SAFETY: the registry keeps the vCPU's control memory alive; the VM is stopped.
            let ps = unsafe { &mut *(slot.ps as *mut VcpuPrivState) };
            ps.tsc_boot = new_boot;
        }
    }
}

impl VmShared {
    /// Prints the statistics of this VM, once.
    fn report(&self) {
        if self.reported.swap(true, Ordering::AcqRel) {
            return;
        }
        // At process exit a vCPU thread may still hold the lock, and it may never run again: do not wait for it.
        let jit = match self.jit.try_lock() {
            Ok(jit) => jit,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => return,
        };
        let mut hits = self.ended_block_map[0].load(Ordering::Relaxed);
        let mut misses = self.ended_block_map[1].load(Ordering::Relaxed);
        if let Ok(vcpus) = self.vcpus.try_lock() {
            for slot in vcpus.iter().flatten() {
                let ps = slot.ps as *const VcpuPrivState;
                // SAFETY: the registry keeps the vCPU's control memory alive. A running stub may still count, so these are
                // volatile reads of single words.
                let (h, m) = unsafe {
                    (
                        (&raw const (*ps).block_map_hits).read_volatile(),
                        (&raw const (*ps).block_map_misses).read_volatile(),
                    )
                };
                hits += h;
                misses += m;
            }
        }
        profile::finish_vm(&jit, &self.stats, (hits, misses));
    }
}

/// VMs that still exist, for the report at process exit.
static LIVE_VMS: Mutex<Vec<Weak<VmShared>>> = Mutex::new(Vec::new());

/// QEMU exits without destroying its VM, so [`VmShared::drop`] alone would never print the statistics.
fn report_at_exit(shared: &Arc<VmShared>) {
    extern "C" fn report_live_vms() {
        let Ok(vms) = LIVE_VMS.try_lock() else { return };
        for vm in vms.iter().filter_map(Weak::upgrade) {
            vm.report();
            // Not dropped: this could be the last reference, and nothing should be torn down at this point.
            std::mem::forget(vm);
        }
    }
    static HOOK: Once = Once::new();
    let has_cache = shared
        .jit
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .cache_stats()
        .is_some();
    if !profile::stats_enabled() && !has_cache {
        return;
    }
    // SAFETY: the hook only takes locks without waiting and reads memory owned by the VMs that it keeps alive.
    HOOK.call_once(|| unsafe {
        libc::atexit(report_live_vms);
    });
    let mut vms = LIVE_VMS.lock().unwrap_or_else(|e| e.into_inner());
    vms.retain(|vm| vm.strong_count() > 0);
    vms.push(Arc::downgrade(shared));
}

impl Drop for VmShared {
    fn drop(&mut self) {
        // Stop the background translators before the shared memory and memory map go away.
        drop(self.jit_worker.take());
        self.report();
    }
}

/// Guest memory reader for the background translation workers. It takes the memory map read lock only while copying
/// the page, so unmap can proceed while a worker lifts or compiles the copy.
struct SharedMemReader {
    memmap: Arc<RwLock<MemMap>>,
}

impl GuestMemory for SharedMemReader {
    fn read_page(&self, page_pa: u64) -> GuestPage {
        let memmap = self.memmap.read().unwrap_or_else(|e| e.into_inner());
        read_memmap_page(&memmap, page_pa)
    }
}

fn read_memmap_page(memmap: &MemMap, page_pa: u64) -> GuestPage {
    let Some(page_end) = page_pa.checked_add(4096) else {
        return GuestPage::new();
    };
    for region in memmap.regions() {
        let region_end = region.guest_pa + region.size;
        if page_pa >= region.guest_pa && page_end <= region_end {
            let off = (page_pa - region.guest_pa) as usize;
            // SAFETY: the memory-map read lock keeps the region mapped, and regions are page-aligned.
            return unsafe { GuestPage::copy_from((region.host_ptr as *const u8).add(off)) };
        }
    }
    GuestPage::new()
}

/// The memory map wrapper used while preparing a translation under the memory map read lock. Its `read_page` copies
/// a whole page in one pass instead of walking the region list for every word.
struct LockedMem<'a>(&'a MemMap);

impl PhysReader for LockedMem<'_> {
    fn read_u64(&self, pa: u64) -> Option<u64> {
        self.0.read_u64(pa)
    }
}

impl PhysMem for LockedMem<'_> {
    fn read_u32(&self, pa: u64) -> Option<u32> {
        self.0.read_u32(pa)
    }

    fn read_page(&self, page_pa: u64) -> GuestPage {
        read_memmap_page(self.0, page_pa)
    }
}

/// A KVM-hosted Luigi VM with one shared VM object and one private [`ExternalVcpu`] per vCPU.
#[derive(Clone)]
pub struct ExternalVm {
    shared: Arc<VmShared>,
}

impl ExternalVm {
    pub fn new(config: ExternalConfig) -> Result<ExternalVm, VmmError> {
        if !(1..=MAX_VCPUS).contains(&config.max_vcpus) {
            return Err(VmmError::Invalid(format!(
                "max_vcpus {} out of range 1..={MAX_VCPUS}",
                config.max_vcpus
            )));
        }
        ensure_sigusr1_handler();

        let host = luigi_x86::HostFeatures::detect_checked().map_err(VmmError::Invalid)?;
        let kvm = Kvm::open()?;
        let cpuid = kvm.get_supported_cpuid()?;

        let mut features = 0u64;
        let mut has_xsave = false;
        let mut xcr0_mask = 0u64;
        let mut cpuid_pcid = false;
        for entry in &cpuid.entries[..cpuid.nent as usize] {
            if entry.function == 1 && entry.index == 0 {
                cpuid_pcid = (entry.ecx & (1 << 17)) != 0;
                if (entry.ecx & (1 << 26)) != 0 {
                    has_xsave = true;
                }
            } else if entry.function == 7 && entry.index == 0 {
                if (entry.ebx & (1 << 0)) != 0 {
                    features |= FEAT_FSGSBASE;
                }
                if (entry.ebx & (1 << 7)) != 0 {
                    features |= FEAT_SMEP;
                }
                if (entry.ebx & (1 << 10)) != 0 {
                    features |= FEAT_INVPCID;
                }
            } else if entry.function == 0xD && entry.index == 0 {
                xcr0_mask = entry.eax as u64 | ((entry.edx as u64) << 32);
            }
        }
        if crate::hostcpu::pcid_supported(cpuid_pcid) {
            features |= FEAT_PCID;
        }

        let max_vcpus = config.max_vcpus;
        let vm = kvm.create_vm()?;

        let mut stub_mem = MmapBuf::anon(STUB_SIZE)?;
        let mut ctrl_mem = MmapBuf::anon(CTRL_SIZE)?;
        let mut code_mem = MmapBuf::anon(CODE_RW_SIZE)?;

        let stub_elf = elf::parse(STUB_IMAGE).map_err(VmmError::Elf)?;
        load_stub(&mut stub_mem, &stub_elf)?;

        // Write ring-3 EL0 epilogue (`syscall; ud2`) and helper trampoline (`int 0x81; ret; ud2`).
        code_mem.as_slice_mut()[CODE_EL1_SIZE..CODE_EL1_SIZE + 4].copy_from_slice(&[0x0F, 0x05, 0x0F, 0x0B]);
        code_mem.as_slice_mut()[CODE_EL1_SIZE + 16..CODE_EL1_SIZE + 21]
            .copy_from_slice(&[0xCD, 0x81, 0xC3, 0x0F, 0x0B]);

        // Build the base page tables of vCPU 0, including the shared physmap PDs, with no RAM mapped yet.
        let init_pt = pagetable::build(
            ctrl_mem.as_slice_mut(),
            &stub_elf,
            0,
            0,
            profile::block_profile_enabled(),
            0,
            max_vcpus,
        );
        if init_pt.pt_pool_used > HOST_PT_POOL_PAGES {
            return Err(VmmError::Elf("initial page tables exceed HOST_PT_POOL_PAGES".into()));
        }

        let slots = [
            KvmUserspaceMemoryRegion {
                slot: 0,
                flags: 0,
                guest_phys_addr: STUB_GPA_BASE,
                memory_size: STUB_SIZE as u64,
                userspace_addr: stub_mem.as_ptr() as u64,
            },
            KvmUserspaceMemoryRegion {
                slot: 1,
                flags: 0,
                guest_phys_addr: CTRL_GPA_BASE,
                memory_size: CTRL_SIZE as u64,
                userspace_addr: ctrl_mem.as_ptr() as u64,
            },
            KvmUserspaceMemoryRegion {
                slot: 2,
                flags: 0,
                guest_phys_addr: CODE_GPA_BASE,
                memory_size: CODE_RW_SIZE as u64,
                userspace_addr: code_mem.as_ptr() as u64,
            },
        ];
        for slot in &slots {
            // SAFETY: `stub_mem`, `ctrl_mem`, and `code_mem` live inside the VM struct alongside `vm`.
            unsafe { vm.set_user_memory_region(slot)? };
        }
        if let Some(region) = profile::kvm_region() {
            // SAFETY: the profiling counters live in a leaked static allocation that outlives the VM.
            unsafe { vm.set_user_memory_region(&region)? };
        }

        // SharedState lives in the shared part of vCPU 0's control memory.
        // SAFETY: `CTRL_OFF_SHARED` is page-aligned inside `ctrl_mem`, which outlives the VM.
        unsafe {
            let state = &*ctrl_mem
                .as_ptr()
                .add(CTRL_OFF_SHARED)
                .cast::<luigi_mmu::proto::SharedState>();
            state.nr_vcpus.store(max_vcpus as u32, Ordering::Release);
        }

        let kick: Vec<Arc<Mutex<Option<KickTargets>>>> = (0..max_vcpus).map(|_| Arc::new(Mutex::new(None))).collect();
        let kick_for_gate = kick.clone();
        let gate = WorldGate::new(max_vcpus, Box::new(move |i| interrupt_kick_slot(&kick_for_gate[i])));

        let memmap = Arc::new(RwLock::new(MemMap::new()));
        let jit = Arc::new(Mutex::new(JitService::with_default_cache(
            config.max_insns,
            config.optimize,
            config.max_regs,
            max_vcpus > 1,
            config.default_cache,
        )));
        let worker_threads = worker_threads_from_env(max_vcpus);
        let jit_worker = if worker_threads > 0 {
            // SAFETY: `ctrl_mem` and `code_mem` live inside `VmShared`, whose `Drop` stops and joins the workers
            // before either mapping is freed.
            let smem = unsafe { SharedMem::new(ctrl_mem.as_ptr(), code_mem.as_ptr()) };
            let mem: Arc<dyn GuestMemory> = Arc::new(SharedMemReader {
                memmap: Arc::clone(&memmap),
            });
            Some(WorkerPool::spawn(&jit, mem, smem, worker_threads))
        } else {
            None
        };

        let shared = Arc::new(VmShared {
            _kvm: kvm,
            vm,
            max_vcpus,
            cpuid,
            has_xsave,
            xcr0_mask,
            host,
            features: AtomicU64::new(features),
            stub_entry: stub_elf.entry,
            cntfrq_hz: config.cntfrq_hz,
            trap_brk_to_host: config.trap_brk_to_host as u8,
            trap_hvc_to_host: config.trap_hvc_to_host as u8,
            tsc_freq_hz: AtomicU64::new(0),
            tsc_boot: AtomicU64::new(host_tsc()),
            clock_stopped_at: Mutex::new(None),
            _stub0_mem: stub_mem,
            ctrl0_mem: ctrl_mem,
            code_mem,
            vcpu0_flat_pml4_pa: init_pt.flat_pml4_pa,
            vcpu0_window_pdpt_pa: init_pt.window_pdpt_pa,
            host_pt_used: AtomicU32::new(init_pt.pt_pool_used),
            memmap,
            jit,
            jit_worker,
            physmap_edit: Mutex::new(()),
            vcpus: Mutex::new((0..max_vcpus).map(|_| None).collect()),
            tids: (0..max_vcpus).map(|_| AtomicU64::new(0)).collect(),
            kick,
            gate,
            stats: ExitStats::new(),
            reported: AtomicBool::new(false),
            ended_block_map: Default::default(),
            create_lock: Mutex::new(()),
            claimed: (0..max_vcpus).map(|_| AtomicBool::new(false)).collect(),
        });

        report_at_exit(&shared);
        Ok(ExternalVm { shared })
    }

    pub fn create_vcpu(&self, index: usize) -> Result<ExternalVcpu, VmmError> {
        let shared = &self.shared;
        if index >= shared.max_vcpus {
            return Err(VmmError::Invalid(format!(
                "vCPU index {index} out of range 0..{}",
                shared.max_vcpus
            )));
        }
        let _create = shared.create_lock.lock().unwrap_or_else(|e| e.into_inner());
        if shared.claimed[index].load(Ordering::Acquire) {
            return Err(VmmError::Invalid(format!("vCPU {index} already created")));
        }

        let stub_elf = elf::parse(STUB_IMAGE).map_err(VmmError::Elf)?;
        let mut stub_mem = None;
        let mut ctrl_mem = None;
        let mut slot_pair = None;
        let (ctrl_ptr, flat_pml4_pa, window_pdpt_pa) = if index == 0 {
            (
                shared.ctrl0_mem.as_ptr(),
                shared.vcpu0_flat_pml4_pa,
                shared.vcpu0_window_pdpt_pa,
            )
        } else {
            let mut sm = MmapBuf::anon(STUB_SIZE)?;
            load_stub(&mut sm, &stub_elf)?;
            let mut cm = MmapBuf::anon(CTRL_SIZE)?;
            let init_pt = pagetable::build(
                cm.as_slice_mut(),
                &stub_elf,
                0,
                0,
                profile::block_profile_enabled(),
                index,
                shared.max_vcpus,
            );
            if init_pt.pt_pool_used > HOST_PT_POOL_PAGES {
                return Err(VmmError::Elf("initial page tables exceed HOST_PT_POOL_PAGES".into()));
            }
            let stub_slot = 128 + 2 * index;
            let ctrl_slot = 129 + 2 * index;
            let slot_stub = KvmUserspaceMemoryRegion {
                slot: stub_slot as u32,
                flags: 0,
                guest_phys_addr: stub_gpa(index),
                memory_size: STUB_SIZE as u64,
                userspace_addr: sm.as_ptr() as u64,
            };
            let slot_ctrl = KvmUserspaceMemoryRegion {
                slot: ctrl_slot as u32,
                flags: 0,
                guest_phys_addr: ctrl_gpa(index),
                memory_size: CTRL_SIZE as u64,
                userspace_addr: cm.as_ptr() as u64,
            };
            // SAFETY: `sm` and `cm` are moved into the vCPU or dropped only after the slots are removed.
            if let Err(e) = unsafe { shared.vm.set_user_memory_region(&slot_stub) } {
                return Err(VmmError::Io(e));
            }
            // SAFETY: same as above.
            if let Err(e) = unsafe { shared.vm.set_user_memory_region(&slot_ctrl) } {
                let empty = empty_region(stub_slot as u32, stub_gpa(index));
                // SAFETY: removing the slot registered just above on rollback.
                let _ = unsafe { shared.vm.set_user_memory_region(&empty) };
                return Err(VmmError::Io(e));
            }
            slot_pair = Some((stub_slot as u32, ctrl_slot as u32));
            let ctrl_ptr = cm.as_ptr();
            stub_mem = Some(sm);
            ctrl_mem = Some(cm);
            (ctrl_ptr, init_pt.flat_pml4_pa, init_pt.window_pdpt_pa)
        };

        let setup = (|| -> Result<(Vcpu, u64, u64), VmmError> {
            let vcpu = shared.vm.create_vcpu(index as u32)?;
            vcpu.set_cpuid2(&shared.cpuid)?;
            // Guest stub derives CNTPCT from guest TSC while host timer state uses host TSC.
            // Make guest TSC equal host TSC so both sides agree instead of guest TSC starting near 0.
            if let Err(e) = vcpu.set_tsc_offset_zero() {
                if matches!(e.raw_os_error(), Some(libc::ENXIO) | Some(libc::EINVAL)) {
                    // Older kernels lack TSC offset device attr; set IA32_TSC directly.
                    // SAFETY: `rdtsc` is always available on x86-64.
                    let now = unsafe { core::arch::x86_64::_rdtsc() };
                    vcpu.set_msr(0x10, now)?;
                } else {
                    return Err(e.into());
                }
            }
            let mut features = shared.features.load(Ordering::Acquire);
            init_vcpu_sregs_regs(
                &vcpu,
                flat_pml4_pa,
                shared.stub_entry,
                &mut features,
                shared.has_xsave,
                shared.xcr0_mask,
                &shared.host,
            )?;
            shared.features.store(features, Ordering::Release);

            let khz = vcpu.get_tsc_khz().map(|k| k * 1000).unwrap_or(2_400_000_000);
            let _ = shared
                .tsc_freq_hz
                .compare_exchange(0, khz, Ordering::AcqRel, Ordering::Acquire);
            let tsc_freq_hz = shared.tsc_freq_hz.load(Ordering::Acquire);
            Ok((vcpu, features, tsc_freq_hz))
        })();

        if setup.is_err() {
            if let Some((stub_slot, ctrl_slot)) = slot_pair {
                let empty_stub = empty_region(stub_slot, stub_gpa(index));
                let empty_ctrl = empty_region(ctrl_slot, ctrl_gpa(index));
                // SAFETY: removing slots registered above after a later step failed; memory is still alive.
                let _ = unsafe { shared.vm.set_user_memory_region(&empty_stub) };
                // SAFETY: same as above.
                let _ = unsafe { shared.vm.set_user_memory_region(&empty_ctrl) };
            }
            return setup.map(|_| unreachable!());
        }
        let (vcpu, features, tsc_freq_hz) = setup.expect("checked above");

        // SAFETY: `CTRL_OFF_PRIV` is page-aligned inside this vCPU's live control memory.
        let ps_ptr = unsafe { ctrl_ptr.add(CTRL_OFF_PRIV).cast::<VcpuPrivState>() };
        let ps = {
            // SAFETY: `ps_ptr` points to the zero-initialized private state page of this vCPU.
            let ps = unsafe { &mut *ps_ptr };
            ps.ctx_va = CTX_VA;
            ps.vcpu_index = index as u32;
            ps.el0_stack_top = EL0_STACK_TOP_VA;
            ps.el0_epilogue_va = EL0_EPILOGUE_VA;
            ps.el1_lookup_va = EL1_LOOKUP_VA;
            ps.el0_lookup_va = EL0_LOOKUP_VA;
            ps.soft_tlb_va = SOFT_TLB_VA;
            ps.fault_table_va = FAULT_TABLE_VA;
            ps.num_ram_regions = 0;
            ps.pt_pool_va = PT_POOL_VA;
            ps.pt_pool_pa = ctrl_gpa(index) + CTRL_OFF_PT_POOL as u64;
            ps.pt_pool_pages = (CTRL_PT_POOL_SIZE / 4096) as u32;
            ps.pt_pool_used = HOST_PT_POOL_PAGES;
            ps.flat_pml4_pa = flat_pml4_pa;
            ps.window_pdpt_pa = window_pdpt_pa;
            ps.features = features;
            ps.tsc_freq_hz = tsc_freq_hz;
            ps.tsc_boot = shared.tsc_boot.load(Ordering::Acquire);
            ps.trap_brk_to_host = shared.trap_brk_to_host;
            ps.trap_hvc_to_host = shared.trap_hvc_to_host;
            ps.pstate = PSTATE_EL1H | PSTATE_DAIF_MASK;
            ps.active_el = 1;
            ps.active_mmu = 0;
            ps.midr_el1 = sysreg::VAL_MIDR_EL1;
            let n = index as u64;
            ps.mpidr_el1 = 0x8000_0000 | (n & 0xF) | ((n >> 4) << 8);
            ps.cntfrq_el0 = shared.cntfrq_hz;
            ps.stats_enabled = profile::stats_enabled() as u8;
            ps
        };
        {
            // SAFETY: `CTRL_OFF_CTX` is page-aligned inside this vCPU's control memory.
            let ctx = unsafe { &mut *ctrl_ptr.add(CTRL_OFF_CTX).cast::<Context>() };
            ctx.excl_addr = u64::MAX;
        }

        // Copy the current RAM map while holding the read lock, and insert into the registry under it so a
        // concurrent map/unmap either runs before or sees this vCPU in its pass.
        let memmap = shared.memmap.read().unwrap_or_else(|e| e.into_inner());
        let regions: Vec<RamRegion> = memmap.regions().iter().map(region_to_ram).collect();
        ps.num_ram_regions = regions.len() as u32;
        for (i, region) in regions.iter().enumerate() {
            ps.ram_regions[i] = *region;
        }

        // Install the interrupt targets before making the vCPU visible to world stops.
        // SAFETY: `CTRL_OFF_CTX` is page-aligned inside this vCPU's live control memory.
        let ctx_pending = unsafe { ctrl_ptr.add(CTRL_OFF_CTX).cast::<Context>() };
        let (pending_ptr, host_stop_ptr, irq_ptr) = {
            // SAFETY: the pointers point into this vCPU's control memory, kept alive by its `MmapBuf`.
            unsafe {
                let ctx = &*ctx_pending;
                let ps = &*ps_ptr;
                (
                    &ctx.pending as *const AtomicU8,
                    &ps.host_stop as *const AtomicU32,
                    &ps.irq_pending as *const AtomicU32,
                )
            }
        };
        {
            let mut guard = shared.kick[index].lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some(KickTargets {
                ctx_pending: pending_ptr,
                host_stop: host_stop_ptr,
                irq_pending: irq_ptr,
                running_tid: None,
                kicked: false,
            });
        }
        {
            let mut vcpus = shared.vcpus.lock().unwrap_or_else(|e| e.into_inner());
            vcpus[index] = Some(VcpuSlotInfo { ps: ps_ptr as usize });
        }
        shared.tids[index].store(0, Ordering::Release);
        drop(memmap);
        shared.claimed[index].store(true, Ordering::Release);

        Ok(ExternalVcpu {
            shared: Arc::clone(shared),
            index,
            vcpu,
            _stub_mem: stub_mem,
            ctrl_mem,
            flat_pml4_pa,
            pending_exit: None,
            mid_block: false,
            undeliverable_reported: false,
        })
    }

    /// # Safety
    /// The caller must ensure `host_va` remains valid and mapped for `size` bytes until [`Self::unmap_memory`] is
    /// called or the VM is dropped.
    pub unsafe fn map_memory(
        &self,
        guest_pa: u64,
        host_va: *mut u8,
        size: u64,
        readonly: bool,
    ) -> Result<(), VmmError> {
        // SAFETY: the caller's guarantee is forwarded to the shared VM.
        unsafe { self.shared.map_memory(guest_pa, host_va, size, readonly) }
    }

    pub fn unmap_memory(&self, guest_pa: u64, size: u64) -> Result<(), VmmError> {
        self.shared.unmap_memory(guest_pa, size)
    }

    pub fn set_dirty_log(&self, guest_pa: u64, size: u64, enable: bool) -> Result<(), VmmError> {
        self.shared.set_dirty_log(guest_pa, size, enable)
    }

    pub fn get_dirty_log(&self, guest_pa: u64, size: u64, bitmap: &mut [u64]) -> Result<(), VmmError> {
        self.shared.get_dirty_log(guest_pa, size, bitmap)
    }

    /// Drops translations, shadow page tables, TLBs, lookup tables, block map and exclusive monitors.
    pub fn flush_guest_state(&self) -> Result<(), VmmError> {
        self.shared.flush_guest_state()
    }

    /// Drops the translations of the guest physical page containing `guest_pa`.
    pub fn drop_guest_page(&self, guest_pa: u64) -> Result<(), VmmError> {
        self.shared.drop_guest_page(guest_pa)
    }

    /// Current guest physical counter value (`CNTPCT_EL0`), frozen while the clock is stopped.
    pub fn current_cntpct(&self) -> u64 {
        self.shared.current_cntpct()
    }

    /// Sets the guest physical counter value once the VM is loaded and stopped.
    pub fn set_cntpct(&self, cntpct: u64) {
        self.shared.set_cntpct(cntpct);
    }

    /// Freezes or resumes the guest counter of every vCPU. Must not be called while a vCPU runs.
    pub fn set_clock_running(&self, running: bool) {
        let shared = &self.shared;
        let mut stopped = shared.clock_stopped_at.lock().unwrap_or_else(|e| e.into_inner());
        match (running, *stopped) {
            (false, None) => {
                *stopped = Some(host_tsc());
            }
            (true, Some(stopped_at)) => {
                let paused = host_tsc().wrapping_sub(stopped_at);
                *stopped = None;
                let new_boot = shared.tsc_boot.load(Ordering::Acquire).wrapping_add(paused);
                shared.tsc_boot.store(new_boot, Ordering::Release);
                let vcpus = shared.vcpus.lock().unwrap_or_else(|e| e.into_inner());
                for slot in vcpus.iter().flatten() {
                    // SAFETY: the registry keeps the vCPU's control memory alive and none runs.
                    let ps = unsafe { &mut *(slot.ps as *mut VcpuPrivState) };
                    ps.tsc_boot = new_boot;
                }
            }
            _ => {}
        }
    }
}

fn load_stub(stub_mem: &mut MmapBuf, stub_elf: &elf::Elf<'_>) -> Result<(), VmmError> {
    for seg in &stub_elf.segments {
        let off = (seg.vaddr - luigi_mmu::views::STUB_VA_BASE) as usize;
        let end = off + seg.data.len();
        if end > STUB_SIZE {
            return Err(VmmError::Elf("stub segment exceeds STUB_SIZE".into()));
        }
        stub_mem.as_slice_mut()[off..end].copy_from_slice(seg.data);
    }
    Ok(())
}

fn init_vcpu_sregs_regs(
    vcpu: &Vcpu,
    flat_pml4_pa: u64,
    stub_entry: u64,
    features: &mut u64,
    has_xsave: bool,
    xcr0_mask: u64,
    host: &luigi_x86::HostFeatures,
) -> Result<(), VmmError> {
    let mut sregs = vcpu.get_sregs()?;
    sregs.cs = code_seg(0x08);
    sregs.ds = data_seg(0x10);
    sregs.es = data_seg(0x10);
    sregs.fs = data_seg(0x10);
    sregs.gs = data_seg(0x10);
    sregs.ss = data_seg(0x10);
    sregs.tr = KvmSegment {
        base: 0,
        limit: 0x67,
        selector: 0x30,
        type_: 0x0B,
        present: 1,
        dpl: 0,
        db: 0,
        s: 0,
        l: 0,
        g: 0,
        avl: 0,
        unusable: 0,
        padding: 0,
    };
    sregs.cr0 = (1 << 0) | (1 << 1) | (1 << 4) | (1 << 5) | (1 << 16) | (1 << 31);
    sregs.cr3 = flat_pml4_pa;
    let mut cr4 = (1 << 5) | (1 << 7) | (1 << 9) | (1 << 10);
    if (*features & FEAT_FSGSBASE) != 0 {
        cr4 |= 1 << 16;
    }
    if (*features & FEAT_PCID) != 0 {
        cr4 |= 1 << 17;
    }
    if has_xsave {
        cr4 |= 1 << 18;
    }
    if (*features & FEAT_SMEP) != 0 {
        cr4 |= 1 << 20;
    }
    sregs.cr4 = cr4;
    sregs.efer = (1 << 0) | (1 << 8) | (1 << 10) | (1 << 11);
    crate::hostcpu::set_initial_sregs(vcpu, &mut sregs, features)?;

    if has_xsave && (xcr0_mask & 0x3) == 0x3 {
        let mut xcrs = KvmXcrs {
            nr_xcrs: 1,
            ..KvmXcrs::default()
        };
        xcrs.xcrs[0] = KvmXcr {
            xcr: 0,
            reserved: 0,
            value: crate::hostcpu::xcr0_value(xcr0_mask, host),
        };
        if let Err(e) = vcpu.set_xcrs(&xcrs)
            && host.avx512
        {
            return Err(VmmError::Invalid(format!(
                "KVM rejected the AVX-512 XCR0 state for the v4 tier: {e}"
            )));
        }
    }

    let regs = KvmRegs {
        rip: stub_entry,
        rsp: STUB_ENTRY_RSP,
        rflags: 0x2,
        ..KvmRegs::default()
    };
    vcpu.set_regs(&regs)?;
    Ok(())
}

/// One vCPU of an [`ExternalVm`], owning its private memory (except vCPU 0, whose memory lives in the VM) and
/// its KVM vCPU descriptor.
pub struct ExternalVcpu {
    index: usize,
    vcpu: Vcpu,
    _stub_mem: Option<MmapBuf>,
    ctrl_mem: Option<MmapBuf>,
    flat_pml4_pa: u64,
    pending_exit: Option<PendingExit>,
    /// Whether the next entry continues a translated block after an `ExitCmd::Mmio` exit.
    mid_block: bool,
    undeliverable_reported: bool,
    // Declared last so `Arc<VmShared>` drops after the KVM vCPU and private mappings.
    shared: Arc<VmShared>,
}

impl ExternalVcpu {
    fn ctrl_ptr(&self) -> *mut u8 {
        if self.index == 0 {
            self.shared.ctrl0_mem.as_ptr()
        } else {
            self.ctrl_mem
                .as_ref()
                .expect("non-zero vCPU has private control memory")
                .as_ptr()
        }
    }

    fn kick_slot(&self) -> &Arc<Mutex<Option<KickTargets>>> {
        &self.shared.kick[self.index]
    }

    fn is_kicked(&self) -> bool {
        let guard = self.kick_slot().lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().is_some_and(|t| t.kicked)
    }

    fn take_kicked(&self) -> bool {
        let mut guard = self.kick_slot().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = guard.as_mut() {
            let kicked = t.kicked;
            t.kicked = false;
            kicked
        } else {
            false
        }
    }

    /// Sets `host_stop` and `pending` without marking a user kick, so a world-stop request is not reported.
    fn request_stop_flags(&self) {
        let guard = self.kick_slot().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = guard.as_ref() {
            // SAFETY: the mutex guarantees the control memory is still alive while the slot is `Some`.
            unsafe {
                (*t.host_stop).store(1, Ordering::Release);
                (*t.ctx_pending).store(1, Ordering::Release);
            }
        }
    }

    /// Returns `true` if the vCPU is running with `CR4.PCIDE` enabled.
    pub fn has_pcid(&self) -> bool {
        (self.shared.features.load(Ordering::Acquire) & FEAT_PCID) != 0
    }

    pub fn kick_handle(&self) -> KickHandle {
        KickHandle {
            inner: Arc::clone(self.kick_slot()),
        }
    }

    pub fn timer_state(&self) -> (u64, u64) {
        let ps = self.priv_state();
        let now = self.current_cntpct();
        let virt_now = now.wrapping_sub(ps.cntvoff_el2);
        let cnt_freq = ps.cntfrq_el0.max(1) as u128;
        let mut mask = 0u64;
        let mut best = u64::MAX;
        if (ps.cntv_ctl_el0 & 1) != 0 && (ps.cntv_ctl_el0 & 2) == 0 {
            if virt_now >= ps.cntv_cval_el0 {
                mask |= 1;
                best = 0;
            } else {
                let ticks = (ps.cntv_cval_el0 - virt_now) as u128;
                let ns = (ticks * 1_000_000_000) / cnt_freq;
                best = best.min(ns as u64);
            }
        }
        if (ps.cntp_ctl_el0 & 1) != 0 && (ps.cntp_ctl_el0 & 2) == 0 {
            if now >= ps.cntp_cval_el0 {
                mask |= 2;
                best = 0;
            } else {
                let ticks = (ps.cntp_cval_el0 - now) as u128;
                let ns = (ticks * 1_000_000_000) / cnt_freq;
                best = best.min(ns as u64);
            }
        }
        (mask, best)
    }

    pub fn timer_ppi_mask(&self) -> u64 {
        self.timer_state().0
    }

    pub fn current_cntpct(&self) -> u64 {
        let ps = self.priv_state();
        if ps.tsc_freq_hz == 0 {
            return 0;
        }
        let stopped = *self.shared.clock_stopped_at.lock().unwrap_or_else(|e| e.into_inner());
        let tsc = stopped.unwrap_or_else(host_tsc);
        let delta = tsc.wrapping_sub(ps.tsc_boot) as u128;
        ((delta * ps.cntfrq_el0 as u128) / ps.tsc_freq_hz as u128) as u64
    }

    pub fn context(&self) -> &Context {
        // SAFETY: `CTRL_OFF_CTX` is a page-aligned `Context` inside this vCPU's control memory.
        unsafe { &*(self.ctrl_ptr().add(CTRL_OFF_CTX).cast::<Context>()) }
    }

    pub fn context_mut(&mut self) -> &mut Context {
        let ptr = self.ctrl_ptr();
        // SAFETY: `CTRL_OFF_CTX` is a page-aligned `Context` inside this vCPU's control memory, and `&mut self`
        // excludes other users.
        unsafe { &mut *(ptr.add(CTRL_OFF_CTX).cast::<Context>()) }
    }

    pub fn priv_state(&self) -> &VcpuPrivState {
        // SAFETY: `CTRL_OFF_PRIV` is a page-aligned `VcpuPrivState` inside this vCPU's control memory.
        unsafe { &*(self.ctrl_ptr().add(CTRL_OFF_PRIV).cast::<VcpuPrivState>()) }
    }

    pub fn priv_state_mut(&mut self) -> &mut VcpuPrivState {
        let ptr = self.ctrl_ptr();
        // SAFETY: `CTRL_OFF_PRIV` is a page-aligned `VcpuPrivState` inside this vCPU's control memory, and
        // `&mut self` excludes other users.
        unsafe { &mut *(ptr.add(CTRL_OFF_PRIV).cast::<VcpuPrivState>()) }
    }

    pub fn set_irq_lines(&self, irq: bool, fiq: bool, timer_en_mask: u64) {
        let word = (irq as u32) | ((fiq as u32) << 1) | (((timer_en_mask & 3) as u32) << 8);
        // Translated code only looks for a new interrupt between blocks, and only if `pending` is set.
        if self.priv_state().irq_pending.swap(word, Ordering::AcqRel) != word {
            self.context().pending.store(1, Ordering::Release);
        }
    }

    /// Replaces the breakpoints and watchpoints of the host's debugger. Returns false and changes nothing if the lists
    /// are longer than [`MAX_HOST_POINTS`] or a watchpoint is invalid.
    pub fn set_hw_debug(&mut self, breakpoints: &[u64], watchpoints: &[HostWatch]) -> bool {
        let Some(host) = HostDebug::new(breakpoints, watchpoints) else {
            return false;
        };
        let ps = self.priv_state_mut();
        if ps.host_debug == host {
            return true;
        }
        ps.host_debug = host;
        ps.update_debug_flags();
        // As after a change of translation: watched pages lose their mappings, and nothing may chain or look up into a
        // page with a breakpoint.
        ps.physmap_dirty
            .fetch_or(PHYSMAP_SYNC | PHYSMAP_FLUSH | CODE_FLUSH, Ordering::AcqRel);
        let pctrl = {
            // SAFETY: the vCPU is not running and `&mut self` excludes other writers.
            unsafe { PrivateCtrl::new(self.ctrl_ptr()) }
        };
        clear_lookups(pctrl);
        true
    }

    /// Tells the stub whether to single-step and whether software breakpoints are installed.
    pub fn set_debug_flags(&self, single_step: bool, breakpoints: bool) {
        let ps = self.priv_state();
        if single_step {
            ps.debug_flags.fetch_or(DBG_HOST_STEP, Ordering::AcqRel);
        } else {
            ps.debug_flags.fetch_and(!DBG_HOST_STEP, Ordering::AcqRel);
        }
        ps.debug_brk.store(breakpoints as u32, Ordering::Release);
    }

    pub fn get_vcpu_state(&self) -> VcpuState {
        let ctx = self.context();
        let ps = self.priv_state();
        let mut x = [0u64; 31];
        x.copy_from_slice(&ctx.regs[..31]);
        let pstate = (ps.pstate & !PSTATE_NZCV_MASK) | ((ctx.nzcv() as u64) << 28);
        let (sp_el0, sp_el1) = if (pstate & 0xF) == 0 || (pstate & 1) == 0 {
            (ctx.regs[31], ps.sp_el1)
        } else {
            (ctx.sys[PlainSysReg::SpEl0 as usize], ctx.regs[31])
        };
        VcpuState {
            x,
            sp: ctx.regs[31],
            pc: ctx.pc,
            pstate,
            vregs: ctx.vregs,
            fpcr: ctx.fpcr,
            fpsr: ctx.fpsr,
            sctlr_el1: ps.sctlr_el1,
            tcr_el1: ps.tcr_el1,
            ttbr0_el1: ps.ttbr0_el1,
            ttbr1_el1: ps.ttbr1_el1,
            mair_el1: ps.mair_el1,
            vbar_el1: ps.vbar_el1,
            cpacr_el1: ps.cpacr_el1,
            elr_el1: ctx.sys[PlainSysReg::ElrEl1 as usize],
            spsr_el1: ctx.sys[PlainSysReg::SpsrEl1 as usize],
            esr_el1: ctx.sys[PlainSysReg::EsrEl1 as usize],
            far_el1: ctx.sys[PlainSysReg::FarEl1 as usize],
            sp_el0,
            sp_el1,
            tpidr_el0: ctx.sys[PlainSysReg::TpidrEl0 as usize],
            tpidrro_el0: ctx.sys[PlainSysReg::TpidrroEl0 as usize],
            tpidr_el1: ctx.sys[PlainSysReg::TpidrEl1 as usize],
            cntv_ctl_el0: ps.cntv_ctl_el0,
            cntv_cval_el0: ps.cntv_cval_el0,
            cntp_ctl_el0: ps.cntp_ctl_el0,
            cntp_cval_el0: ps.cntp_cval_el0,
            cntfrq_el0: ps.cntfrq_el0,
            cntvoff_el2: ps.cntvoff_el2,
            contextidr_el1: ps.contextidr_el1,
            par_el1: ps.par_el1,
            amair_el1: ps.amair_el1,
            afsr0_el1: ps.afsr0_el1,
            afsr1_el1: ps.afsr1_el1,
            csselr_el1: ps.csselr_el1,
            cntkctl_el1: ps.cntkctl_el1,
            mdscr_el1: ps.mdscr_el1,
            oslsr_el1: OSLSR_OSLM | ((ps.oslk as u64 & 1) << 1),
        }
    }

    pub fn set_vcpu_state(&mut self, state: &VcpuState) {
        let ctx = self.context_mut();
        ctx.regs[..31].copy_from_slice(&state.x);
        ctx.regs[31] = state.sp;
        ctx.pc = state.pc;
        ctx.set_nzcv(((state.pstate >> 28) & 0xF) as u8);
        ctx.vregs = state.vregs;
        ctx.fpcr = state.fpcr;
        ctx.fpsr = state.fpsr;
        // Not part of the saved state. A restored guest may have sent an event that it has not consumed yet.
        ctx.event = 1;
        ctx.sys[PlainSysReg::SpEl0 as usize] = state.sp_el0;
        ctx.sys[PlainSysReg::TpidrEl0 as usize] = state.tpidr_el0;
        ctx.sys[PlainSysReg::TpidrroEl0 as usize] = state.tpidrro_el0;
        ctx.sys[PlainSysReg::TpidrEl1 as usize] = state.tpidr_el1;
        ctx.sys[PlainSysReg::ElrEl1 as usize] = state.elr_el1;
        ctx.sys[PlainSysReg::SpsrEl1 as usize] = state.spsr_el1;
        ctx.sys[PlainSysReg::EsrEl1 as usize] = state.esr_el1;
        ctx.sys[PlainSysReg::FarEl1 as usize] = state.far_el1;

        let ps = self.priv_state_mut();
        let needs_flush = ps.sctlr_el1 != state.sctlr_el1
            || ps.tcr_el1 != state.tcr_el1
            || ps.ttbr0_el1 != state.ttbr0_el1
            || ps.ttbr1_el1 != state.ttbr1_el1
            || ps.cpacr_el1 != state.cpacr_el1
            || (ps.pstate & 0xF) != (state.pstate & 0xF);
        let old_debug = ps.active_debug();
        ps.pstate = state.pstate;
        ps.sctlr_el1 = state.sctlr_el1;
        ps.tcr_el1 = state.tcr_el1;
        ps.ttbr0_el1 = state.ttbr0_el1;
        ps.ttbr1_el1 = state.ttbr1_el1;
        ps.mair_el1 = state.mair_el1;
        ps.vbar_el1 = state.vbar_el1;
        ps.cpacr_el1 = state.cpacr_el1;
        ps.sp_el1 = state.sp_el1;
        ps.cntv_ctl_el0 = state.cntv_ctl_el0;
        ps.cntv_cval_el0 = state.cntv_cval_el0;
        ps.cntp_ctl_el0 = state.cntp_ctl_el0;
        ps.cntp_cval_el0 = state.cntp_cval_el0;
        ps.cntvoff_el2 = state.cntvoff_el2;
        if state.cntfrq_el0 != 0 {
            ps.cntfrq_el0 = state.cntfrq_el0;
        }
        ps.contextidr_el1 = state.contextidr_el1;
        ps.par_el1 = state.par_el1;
        ps.amair_el1 = state.amair_el1;
        ps.afsr0_el1 = state.afsr0_el1;
        ps.afsr1_el1 = state.afsr1_el1;
        ps.csselr_el1 = state.csselr_el1;
        ps.cntkctl_el1 = state.cntkctl_el1;
        ps.mdscr_el1 = state.mdscr_el1;
        ps.oslk = ((state.oslsr_el1 >> 1) & 1) as u32;
        ps.update_debug_flags();
        // Watched pages must not stay mapped, and chains must not lead into a page with a breakpoint.
        let needs_flush = needs_flush || ps.active_debug() != old_debug;
        if needs_flush {
            // The stub discards its lookup tables, chains and shadow mappings when it sees these bits; the host
            // clears its own lookup table directly below.
            ps.physmap_dirty
                .fetch_or(PHYSMAP_SYNC | PHYSMAP_FLUSH | CODE_FLUSH, Ordering::AcqRel);
        }
        if needs_flush {
            let pctrl = {
                // SAFETY: the vCPU is not running and `&mut self` excludes other writers.
                unsafe { PrivateCtrl::new(self.ctrl_ptr()) }
            };
            clear_lookups(pctrl);
            self.context().request_stop();
        }
    }

    pub fn reset_vcpu(&mut self) -> Result<(), VmmError> {
        self.pending_exit = None;
        self.undeliverable_reported = false;
        self.mid_block = false;
        self.shared.gate.mark_outside(self.index);
        let ctx = self.context_mut();
        ctx.regs = [0; 32];
        ctx.pc = 0;
        ctx.set_nzcv(0);
        ctx.clear_stop();
        ctx.event = 1;
        ctx.exit_reason = 0;
        ctx.exit_imm = 0;
        ctx.vregs = [[0; 2]; 32];
        ctx.fpcr = 0;
        ctx.fpsr = 0;
        ctx.excl_addr = u64::MAX;
        ctx.excl_val_lo = 0;
        ctx.excl_val_hi = 0;
        ctx.excl_size = 0;
        ctx.sys = Default::default();

        let cntfrq = self.shared.cntfrq_hz;
        let ps = self.priv_state_mut();
        ps.pstate = PSTATE_EL1H | PSTATE_DAIF_MASK;
        ps.active_el = 1;
        ps.active_mmu = 0;
        ps.sp_el1 = 0;
        ps.vbar_el1 = 0;
        ps.sctlr_el1 = 0;
        ps.tcr_el1 = 0;
        ps.ttbr0_el1 = 0;
        ps.ttbr1_el1 = 0;
        ps.mair_el1 = 0;
        ps.cpacr_el1 = 0;
        ps.contextidr_el1 = 0;
        ps.par_el1 = 0;
        ps.amair_el1 = 0;
        ps.afsr0_el1 = 0;
        ps.afsr1_el1 = 0;
        ps.csselr_el1 = 0;
        ps.mdscr_el1 = 0;
        ps.cntfrq_el0 = cntfrq;
        ps.cntkctl_el1 = 0;
        ps.cntv_ctl_el0 = 0;
        ps.cntv_cval_el0 = 0;
        ps.cntp_ctl_el0 = 0;
        ps.cntp_cval_el0 = 0;
        ps.cntvoff_el2 = 0;
        ps.oslk = 0;
        ps.debug_regs = Default::default();
        ps.update_debug_flags();
        ps.irq_pending.store(0, Ordering::Release);
        ps.host_stop.store(0, Ordering::Release);
        ps.pt_pool_used = HOST_PT_POOL_PAGES;
        ps.physmap_dirty.fetch_or(PHYSMAP_SYNC, Ordering::AcqRel);

        // Only this vCPU's own lookup tables are cleared; the shared code cache and JIT stay as they are.
        let pctrl = {
            // SAFETY: the vCPU is not running and `&mut self` excludes other writers.
            unsafe { PrivateCtrl::new(self.ctrl_ptr()) }
        };
        clear_lookups(pctrl);
        if self.index == 0 {
            // A system reset loads new guest code without any `IC`. It always resets vCPU 0, while PSCI `CPU_ON` resets
            // the others and must not throw away everybody's translations.
            let smem = self.shared.shared_mem();
            self.shared.jit.lock().unwrap_or_else(|e| e.into_inner()).drop_all(smem);
        }

        // A restarted stub has no cached state, so pending shootdowns need not be delivered.
        {
            let smem = self.shared.shared_mem();
            let state = smem.state();
            state.vcpus[self.index].in_guest.store(0, Ordering::SeqCst);
            for ring in &state.rings[self.index][..self.shared.max_vcpus] {
                let posted = ring.posted.load(Ordering::Acquire);
                ring.done.store(posted, Ordering::Release);
                ring.overflow.store(0, Ordering::Release);
            }
        }

        let features = self.shared.features.load(Ordering::Acquire);
        let mut sregs = self.vcpu.get_sregs()?;
        sregs.cr3 = self.flat_pml4_pa;
        let mut cr4 = (1 << 5) | (1 << 7) | (1 << 9) | (1 << 10);
        if (features & FEAT_FSGSBASE) != 0 {
            cr4 |= 1 << 16;
        }
        if (features & FEAT_PCID) != 0 {
            cr4 |= 1 << 17;
        }
        if (features & FEAT_SMEP) != 0 {
            cr4 |= 1 << 20;
        }
        if (sregs.cr4 & (1 << 18)) != 0 {
            cr4 |= 1 << 18;
        }
        sregs.cr4 = cr4;
        self.vcpu.set_sregs(&sregs)?;

        let regs = KvmRegs {
            rip: self.shared.stub_entry,
            rsp: STUB_ENTRY_RSP,
            rflags: 0x2,
            ..KvmRegs::default()
        };
        self.vcpu.set_regs(&regs)?;
        Ok(())
    }

    /// Provides the host's response value for the last exit (MMIO read, sysreg read, or PSCI stop flag).
    pub fn complete_exit(&mut self, value: u64) {
        if self.pending_exit.take().is_some() {
            self.priv_state_mut().exit_res[0] = value;
        }
    }

    /// Refuses the last exit instead of completing it, so that the guest takes an exception on that instruction:
    ///
    /// - MMIO: a synchronous external abort (`esr` is ignored).
    /// - System register: a synchronous exception with `ESR_EL1 = esr`, or Undefined Instruction if `esr == 0`.
    /// - `HVC`/`SMC`: Undefined Instruction (`esr` is ignored).
    pub fn fail_exit(&mut self, esr: u64) -> Result<(), VmmError> {
        let Some(kind) = self.pending_exit.take() else {
            return Err(VmmError::Invalid("no exit is waiting for a response".into()));
        };
        let res = &mut self.priv_state_mut().exit_res;
        match kind {
            PendingExit::Mmio => res[1] = 1,
            PendingExit::Sysreg => res[1] = if esr == 0 { ESR_UNDEF } else { esr },
            PendingExit::Psci => res[0] = CALL_UNDEF,
            PendingExit::Brk => res[0] = 1,
        }
        Ok(())
    }

    /// Runs the vCPU until an external exit event occurs (handling `Translate`, `Invalidate`, and `TraceFlush`
    /// internally).
    pub fn run_until_exit(&mut self) -> Result<VmmExit, VmmError> {
        // SAFETY: `pthread_self` returns the current thread identifier.
        let self_tid = unsafe { libc::pthread_self() };
        self.shared.tids[self.index].store(self_tid as u64, Ordering::Release);
        {
            let mut guard = self.kick_slot().lock().unwrap_or_else(|e| e.into_inner());
            if let Some(t) = guard.as_mut() {
                t.running_tid = Some(self_tid);
            }
        }
        let result = self.run_loop();
        {
            let mut guard = self.kick_slot().lock().unwrap_or_else(|e| e.into_inner());
            if let Some(t) = guard.as_mut() {
                t.running_tid = None;
            }
        }
        result
    }

    fn translate_exit(&mut self) -> (u64, u64) {
        let (pc, el) = {
            let ps = self.priv_state();
            (ps.exit_arg[0], ps.exit_arg[1] as u8)
        };
        let regs = TransRegs::from_priv(self.priv_state());
        let smem = self.shared.shared_mem();
        let pctrl = {
            // SAFETY: this vCPU is in an exit and its private lookup tables may be written by the host.
            unsafe { PrivateCtrl::new(self.ctrl_ptr()) }
        };
        // Single stepping and pages with breakpoints run one instruction at a time.
        let one = self.priv_state().exit_arg[2] != 0;
        let translate = |this: &Self, pc, el, regs, smem, pctrl| {
            if one {
                this.translate_single_requested(pc, el, regs, smem)
            } else {
                this.translate_requested(pc, el, regs, smem, pctrl)
            }
        };
        let mut result = translate(self, pc, el, &regs, smem, pctrl);
        if result == Translated::Full {
            let gave_way = match self.shared.gate.stop_for_flush(self.index, || self.is_kicked()) {
                None => true,
                Some(world) => {
                    {
                        let mut jit = self.shared.jit.lock().unwrap_or_else(|e| e.into_inner());
                        jit.flush_all(smem);
                    }
                    self.shared.set_code_flush_others(self.index);
                    clear_lookups(pctrl);
                    result = translate(self, pc, el, &regs, smem, pctrl);
                    drop(world);
                    false
                }
            };
            if gave_way {
                return (TRANSLATE_RETRY, 0);
            }
        }
        match result {
            Translated::Ok(entry_va) => (TRANSLATE_OK, entry_va),
            Translated::InsnAbort(fsc) => (TRANSLATE_INSN_ABORT, fsc),
            Translated::Error | Translated::Full => (TRANSLATE_ERROR, 0),
        }
    }

    /// Translates one requested block. Compilation runs without the JIT or memory-map lock; publication retries
    /// if an invalidation raced it.
    fn translate_requested(
        &self,
        pc: u64,
        el: u8,
        regs: &TransRegs,
        smem: SharedMem,
        pctrl: PrivateCtrl,
    ) -> Translated {
        loop {
            let (prep, pa, mode) = {
                let mut jit = self.shared.jit.lock().unwrap_or_else(|e| e.into_inner());
                let memmap = self.shared.memmap.read().unwrap_or_else(|e| e.into_inner());
                let mem = LockedMem(&memmap);
                match jit.prepare(pc, el, regs, smem, &mem) {
                    PreparedResult::Ready(t) => {
                        if let Translated::Ok(entry_va) = t {
                            pctrl.write_lookup_entry(el, pc, entry_va);
                        }
                        return t;
                    }
                    PreparedResult::Pending(prep) => {
                        let pa = prep.pa();
                        let mode = prep.mode();
                        (prep, pa, mode)
                    }
                }
            };
            let compiled = match prep.compile() {
                Ok(compiled) => compiled,
                Err(t) => return t,
            };
            let outcome = {
                let mut jit = self.shared.jit.lock().unwrap_or_else(|e| e.into_inner());
                jit.publish_request(*prep, compiled, smem)
            };
            match outcome {
                PublishOutcome::Retry => continue,
                PublishOutcome::Done(t, exits) => {
                    if let Translated::Ok(entry_va) = t {
                        pctrl.write_lookup_entry(el, pc, entry_va);
                        if !exits.is_empty() {
                            self.lookahead_sync_external(pc, pa, mode, exits, smem);
                        }
                    }
                    return t;
                }
            }
        }
    }

    /// Translates exactly one guest instruction without touching the cache, block map or lookup tables.
    fn translate_single_requested(&self, pc: u64, el: u8, regs: &TransRegs, smem: SharedMem) -> Translated {
        let mut jit = self.shared.jit.lock().unwrap_or_else(|e| e.into_inner());
        let memmap = self.shared.memmap.read().unwrap_or_else(|e| e.into_inner());
        let mem = LockedMem(&memmap);
        jit.translate_one(pc, el, regs, smem, &mem)
    }

    /// Synchronous lookahead for a VM without background workers. Each target is prepared, compiled and published
    /// separately, leaving the locks free while it compiles.
    fn lookahead_sync_external(&self, pc: u64, pa: u64, mode: BlockMode, initial: Vec<u64>, smem: SharedMem) {
        let mut ahead = initial;
        let mut next = 0usize;
        let mut budget = LOOKAHEAD;
        while budget > 0 && next < ahead.len() {
            let target = ahead[next];
            next += 1;
            if (target ^ pc) & !0xFFF != 0 || !target.is_multiple_of(4) {
                continue;
            }
            let target_pa = (pa & !0xFFF) | (target & 0xFFF);
            let prep = {
                let mut jit = self.shared.jit.lock().unwrap_or_else(|e| e.into_inner());
                let memmap = self.shared.memmap.read().unwrap_or_else(|e| e.into_inner());
                let mem = LockedMem(&memmap);
                match jit.prepare_known(target, target_pa, mode, smem, &mem) {
                    PreparedResult::Ready(_) => continue,
                    PreparedResult::Pending(prep) => prep,
                }
            };
            if !prep.word_present((target & 0xFFF) as usize) {
                continue;
            }
            budget -= 1;
            let compiled = match prep.compile() {
                Ok(compiled) => compiled,
                Err(_) => break,
            };
            let outcome = {
                let mut jit = self.shared.jit.lock().unwrap_or_else(|e| e.into_inner());
                jit.publish_request(*prep, compiled, smem)
            };
            match outcome {
                PublishOutcome::Retry => continue,
                PublishOutcome::Done(Translated::Ok(_), exits) => ahead.extend(exits),
                PublishOutcome::Done(_, _) => break,
            }
        }
    }

    fn run_loop(&mut self) -> Result<VmmExit, VmmError> {
        loop {
            let mid = self.mid_block;
            self.shared.gate.enter(self.index, mid);
            let exit = loop {
                match self.vcpu.run() {
                    Ok(KvmExit::Intr) => {
                        // The signal can land in the middle of a block, where guest registers still live in host
                        // registers. Stay "running" (do not leave the world) and keep going to the next block
                        // boundary, where the pending/host_stop flags set before the signal make the stub exit.
                        // KVM_RUN may also miss a signal that arrives before it starts; the same flags make the
                        // guest leave at the next block boundary or dispatch-loop check, so no immediate_exit is
                        // needed.
                        self.request_stop_flags();
                    }
                    Ok(other) => break other,
                    Err(e) => {
                        self.shared.gate.leave(self.index, false);
                        self.mid_block = false;
                        return Err(e.into());
                    }
                }
            };

            let cmd = match exit {
                KvmExit::IoOut {
                    port: LUIGI_EXIT_PORT,
                    data,
                } => match ExitCmd::from_u8(data) {
                    Some(cmd) => cmd,
                    None => {
                        self.shared.gate.leave(self.index, false);
                        self.mid_block = false;
                        return Err(VmmError::StubPanic(format!("unknown ExitCmd {data}")));
                    }
                },
                KvmExit::Shutdown | KvmExit::Hlt => {
                    self.shared.gate.leave(self.index, false);
                    self.mid_block = false;
                    return Ok(VmmExit::Shutdown);
                }
                other => {
                    self.shared.gate.leave(self.index, false);
                    self.mid_block = false;
                    return Err(VmmError::UnexpectedExit(other));
                }
            };

            // Only an MMIO exit resumes in the middle of a translated block.
            let mid_exit = cmd == ExitCmd::Mmio;
            self.shared.gate.leave(self.index, mid_exit);
            self.mid_block = mid_exit;
            self.shared.stats.record(cmd, self.priv_state().exit_arg[0]);
            match cmd {
                ExitCmd::Translate => {
                    let (status, val) = self.translate_exit();
                    let ps = self.priv_state_mut();
                    ps.exit_res[0] = status;
                    ps.exit_res[1] = val;
                }
                ExitCmd::Invalidate => {
                    let (is_all, val) = {
                        let ps = self.priv_state();
                        (ps.exit_arg[0] != 0, ps.exit_arg[1])
                    };
                    let smem = self.shared.shared_mem();
                    let invalidated = {
                        let mut jit = self.shared.jit.lock().unwrap_or_else(|e| e.into_inner());
                        if is_all {
                            jit.drop_all(smem);
                            true
                        } else {
                            jit.drop_page(val, smem)
                        }
                    };
                    // The stub then empties its lookup tables itself, which is cheaper because it knows the used entries.
                    self.priv_state_mut().exit_res[0] = invalidated as u64;
                }
                ExitCmd::TraceFlush => {
                    let ptr = self.ctrl_ptr();
                    // SAFETY: `CTRL_OFF_PRIV` is owned by this vCPU's control memory.
                    let ps = unsafe { &mut *(ptr.add(CTRL_OFF_PRIV).cast::<VcpuPrivState>()) };
                    while ps.trace.pop().is_some() {}
                }
                ExitCmd::Mmio => {
                    let ps = self.priv_state();
                    let pa = ps.exit_arg[0];
                    let size = ps.exit_arg[1] as u8;
                    let is_write = ps.exit_arg[2] != 0;
                    let val = ps.exit_arg[3];
                    self.pending_exit = Some(PendingExit::Mmio);
                    return Ok(VmmExit::Mmio {
                        pa,
                        size,
                        is_write,
                        val,
                    });
                }
                ExitCmd::SysReg => {
                    let ps = self.priv_state();
                    let reg = ps.exit_arg[0] as u16;
                    let is_write = ps.exit_arg[1] != 0;
                    let val = ps.exit_arg[2];
                    let rt = ps.exit_arg[3] as u8;
                    self.pending_exit = Some(PendingExit::Sysreg);
                    return Ok(VmmExit::Sysreg { reg, rt, is_write, val });
                }
                ExitCmd::Hvc => {
                    let ps = self.priv_state();
                    let imm = ps.exit_arg[0] as u16;
                    let pc = ps.exit_arg[1];
                    self.pending_exit = Some(PendingExit::Psci);
                    return Ok(VmmExit::Psci { imm, pc, is_smc: false });
                }
                ExitCmd::Smc => {
                    let ps = self.priv_state();
                    let imm = ps.exit_arg[0] as u16;
                    let pc = ps.exit_arg[1];
                    self.pending_exit = Some(PendingExit::Psci);
                    return Ok(VmmExit::Psci { imm, pc, is_smc: true });
                }
                ExitCmd::Wfi => {
                    let ps = self.priv_state();
                    return Ok(VmmExit::Wfi {
                        wait_ns: ps.exit_arg[0],
                        timer_ppi_mask: ps.exit_arg[2],
                    });
                }
                ExitCmd::TimerSync => {
                    let ps = self.priv_state();
                    return Ok(VmmExit::TimerSync {
                        wait_ns: ps.exit_arg[0],
                        timer_ppi_mask: ps.exit_arg[2],
                    });
                }
                ExitCmd::Brk => {
                    let (imm, pc) = {
                        let ps = self.priv_state();
                        (ps.exit_arg[0] as u16, ps.exit_arg[1])
                    };
                    self.pending_exit = Some(PendingExit::Brk);
                    return Ok(VmmExit::Brk { imm, pc });
                }
                ExitCmd::Debug => {
                    let [pc, kind, addr, start, lsc, is_store, ..] = self.priv_state().exit_arg;
                    let watch = (kind == DEBUG_STOP_WATCHPOINT as u64).then_some(WatchStop {
                        addr,
                        start,
                        load: lsc & 1 != 0,
                        store: lsc & 2 != 0,
                        is_store: is_store != 0,
                    });
                    return Ok(VmmExit::Debug { pc, watch });
                }
                ExitCmd::Panic => {
                    let ps = self.priv_state();
                    let len = (ps.panic_len as usize).min(ps.panic_buf.len());
                    let msg = String::from_utf8_lossy(&ps.panic_buf[..len]).into_owned();
                    return Err(VmmError::StubPanic(msg));
                }
                ExitCmd::Stop => return Ok(VmmExit::Shutdown),
                ExitCmd::Kick => {
                    // One kick can raise `host_stop` twice: `KickHandle::kick` does, and so does its signal
                    // (`KvmExit::Intr`) if it arrives after the stub took the flag. A world-stop request also
                    // produces `ExitCmd::Kick`, but it is not reported to the VMM.
                    if self.take_kicked() {
                        return Ok(VmmExit::Kick);
                    }
                }
                ExitCmd::Undeliverable => {
                    if !self.undeliverable_reported {
                        self.undeliverable_reported = true;
                        let ps = self.priv_state();
                        eprintln!(
                            "luigi: undeliverable exception pc={:#x} esr={:#x} elr={:#x}",
                            ps.exit_arg[0], ps.exit_arg[1], ps.exit_arg[2]
                        );
                    }
                    // Wait like WFI without a timer until a kick or reset changes the state.
                    return Ok(VmmExit::Wfi {
                        wait_ns: u64::MAX,
                        timer_ppi_mask: 0,
                    });
                }
            }
        }
    }
}

impl Drop for ExternalVcpu {
    fn drop(&mut self) {
        let shared = &self.shared;
        shared.gate.mark_outside(self.index);
        shared.tids[self.index].store(0, Ordering::Release);
        {
            let mut guard = shared.kick[self.index].lock().unwrap_or_else(|e| e.into_inner());
            *guard = None;
        }
        {
            let ps = self.priv_state();
            let mut vcpus = shared.vcpus.lock().unwrap_or_else(|e| e.into_inner());
            vcpus[self.index] = None;
            shared.ended_block_map[0].fetch_add(ps.block_map_hits, Ordering::Relaxed);
            shared.ended_block_map[1].fetch_add(ps.block_map_misses, Ordering::Relaxed);
        }
        {
            let smem = shared.shared_mem();
            smem.state().vcpus[self.index].in_guest.store(0, Ordering::SeqCst);
        }
        if self.index > 0 {
            let stub_slot = (128 + 2 * self.index) as u32;
            let ctrl_slot = (129 + 2 * self.index) as u32;
            let empty_stub = empty_region(stub_slot, stub_gpa(self.index));
            let empty_ctrl = empty_region(ctrl_slot, ctrl_gpa(self.index));
            // SAFETY: removing this vCPU's slots before its private mappings drop.
            let _ = unsafe { shared.vm.set_user_memory_region(&empty_stub) };
            // SAFETY: same as above.
            let _ = unsafe { shared.vm.set_user_memory_region(&empty_ctrl) };
        }
    }
}

// The stub and translated code agree on where the plain system registers are.
const _: () = {
    use std::mem::offset_of;
    assert!(offset_of!(Context, sys) == CTX_OFF_SYS);
    assert!(std::mem::size_of::<PlainSysRegs>() == PlainSysReg::ALL.len() * 8);
    assert!(offset_of!(PlainSysRegs, sp_el0) == PlainSysReg::SpEl0 as usize * 8);
    assert!(offset_of!(PlainSysRegs, tpidr_el0) == PlainSysReg::TpidrEl0 as usize * 8);
    assert!(offset_of!(PlainSysRegs, tpidrro_el0) == PlainSysReg::TpidrroEl0 as usize * 8);
    assert!(offset_of!(PlainSysRegs, tpidr_el1) == PlainSysReg::TpidrEl1 as usize * 8);
    assert!(offset_of!(PlainSysRegs, elr_el1) == PlainSysReg::ElrEl1 as usize * 8);
    assert!(offset_of!(PlainSysRegs, spsr_el1) == PlainSysReg::SpsrEl1 as usize * 8);
    assert!(offset_of!(PlainSysRegs, esr_el1) == PlainSysReg::EsrEl1 as usize * 8);
    assert!(offset_of!(PlainSysRegs, far_el1) == PlainSysReg::FarEl1 as usize * 8);
    assert!(offset_of!(PlainSysRegs, daif) == PlainSysReg::Daif as usize * 8);
    assert!(offset_of!(PlainSysRegs, waiting) == PlainSysReg::Waiting as usize * 8);
};

/// `OSLSR_EL1.OSLM` value for "OS lock implemented".
const OSLSR_OSLM: u64 = 0x8;

fn host_tsc() -> u64 {
    // SAFETY: `rdtsc` is always available on x86-64.
    unsafe { core::arch::x86_64::_rdtsc() }
}

fn no_region(guest_pa: u64, size: u64) -> VmmError {
    VmmError::Invalid(format!("no mapped region at guest_pa={guest_pa:#x} size={size:#x}"))
}

fn empty_region(slot: u32, guest_phys_addr: u64) -> KvmUserspaceMemoryRegion {
    KvmUserspaceMemoryRegion {
        slot,
        flags: 0,
        guest_phys_addr,
        memory_size: 0,
        userspace_addr: 0,
    }
}

fn region_to_ram(r: &MappedRegion) -> RamRegion {
    RamRegion {
        guest_pa: r.guest_pa,
        size: r.size,
        x86_gpa: r.x86_gpa,
        flags: if r.readonly { RAM_FLAG_READONLY } else { 0 },
        _pad: 0,
    }
}

fn kvm_region(region: &MappedRegion) -> KvmUserspaceMemoryRegion {
    let mut flags = 0;
    if region.readonly {
        flags |= KVM_MEM_READONLY;
    }
    if region.dirty_log {
        flags |= KVM_MEM_LOG_DIRTY_PAGES;
    }
    KvmUserspaceMemoryRegion {
        slot: region.slot,
        flags,
        guest_phys_addr: region.x86_gpa,
        memory_size: region.size,
        userspace_addr: region.host_ptr as u64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    fn gate(n: usize, interrupt: impl Fn(usize) + Send + Sync + 'static) -> WorldGate {
        WorldGate::new(n, Box::new(interrupt))
    }

    #[test]
    fn gate_stop_checks() {
        let g = gate(2, |_| {});
        g.enter(0, false);
        g.leave(0, false);
        g.enter(1, false);
        g.leave(1, true);
        assert_eq!(g.states[0].load(Ordering::SeqCst), VCPU_OUTSIDE);
        assert_eq!(g.states[1].load(Ordering::SeqCst), VCPU_OUTSIDE_MID);

        // A flush waits for a mid-block vCPU to become a plain outside one.
        let flush_gate = gate(2, |_| {});
        flush_gate.states[1].store(VCPU_OUTSIDE_MID, Ordering::SeqCst);
        let guard = std::thread::scope(|s| {
            let g = &flush_gate;
            let t = s.spawn(move || {
                thread::sleep(Duration::from_millis(20));
                g.leave(1, false);
            });
            let guard = g.stop_for_flush(0, || false).expect("flush stop");
            assert_eq!(g.states[1].load(Ordering::SeqCst), VCPU_OUTSIDE);
            t.join().unwrap();
            guard
        });
        drop(guard);

        // A memory stop accepts mid-block.
        let mem_gate = gate(2, |_| {});
        mem_gate.states[1].store(VCPU_OUTSIDE_MID, Ordering::SeqCst);
        let guard = mem_gate.stop_for_memory(None);
        assert_eq!(mem_gate.states[1].load(Ordering::SeqCst), VCPU_OUTSIDE_MID);
        drop(guard);
    }

    #[test]
    fn flush_gives_way_to_memory_stop() {
        // A flush stop waits for a mid-block vCPU; the memory stopper holds a lock that the mid-block vCPU needs
        // to reach its boundary, so the flush must give way instead of waiting.
        let g = Arc::new(gate(2, |_| {}));
        g.states[1].store(VCPU_OUTSIDE_MID, Ordering::SeqCst);
        let host_lock = Arc::new(Mutex::new(()));
        let (flush_tx, flush_rx) = mpsc::channel();
        let (ready_tx, ready_rx) = mpsc::channel();
        let g1 = Arc::clone(&g);
        let host_lock1 = Arc::clone(&host_lock);
        let mid = thread::spawn(move || {
            // Wait until the memory stopper holds the lock, like a mid-block vCPU needing the BQL.
            ready_rx.recv().unwrap();
            let _lock = host_lock1.lock().unwrap_or_else(|e| e.into_inner());
            g1.enter(1, true);
            g1.leave(1, false);
        });
        let g2 = Arc::clone(&g);
        let flush = thread::spawn(move || {
            let res = g2.stop_for_flush(0, || false).map(|guard| {
                drop(guard);
            });
            flush_tx.send(res.is_some()).unwrap();
        });
        // Wait until the flush is waiting for the mid-block vCPU.
        thread::sleep(Duration::from_millis(30));
        let lock = host_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mem_guard = g.stop_for_memory(None);
        ready_tx.send(()).unwrap();
        let result = flush_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("flush did not give way to memory stop");
        assert!(!result, "flush should give way");
        drop(mem_guard);
        drop(lock);
        mid.join().unwrap();
        flush.join().unwrap();
    }

    #[test]
    fn gate_threads_stop_and_stay_out() {
        // Run random enter/leave/mid-block activity and flush/memory stops for about a second. A stopper checks
        // that no vCPU reports itself inside the guest while the world is stopped, and a watchdog catches a
        // deadlock.
        let n = 4;
        let g = Arc::new(gate(n, |_| {}));
        let inside = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(AtomicBool::new(false));
        let (result_tx, result_rx) = mpsc::channel();
        let mut handles = Vec::new();
        for v in 0..n {
            let g = Arc::clone(&g);
            let inside = Arc::clone(&inside);
            let done = Arc::clone(&done);
            handles.push(thread::spawn(move || {
                let mut seed = 0x9E37_79B9u64.wrapping_mul(v as u64 + 1);
                let mut enter_mid = false;
                while !done.load(Ordering::Relaxed) {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    g.enter(v, enter_mid);
                    inside.fetch_add(1, Ordering::SeqCst);
                    // Tiny work so a stop can overlap.
                    if (seed >> 40) & 3 == 0 {
                        std::hint::spin_loop();
                    }
                    inside.fetch_sub(1, Ordering::SeqCst);
                    // The exit can be another mid-block MMIO or a block boundary.
                    enter_mid = (seed >> 50) & 1 != 0;
                    g.leave(v, enter_mid);
                    if (seed >> 45) & 7 == 0 {
                        thread::yield_now();
                    }
                }
                // A worker that stops in mid-block must not keep a flush stop waiting forever.
                g.mark_outside(v);
            }));
        }
        // Two stoppers, so that flush and memory stops also overlap.
        let mut stoppers = Vec::new();
        for id in 0..2u64 {
            let g = Arc::clone(&g);
            let inside = Arc::clone(&inside);
            let done = Arc::clone(&done);
            let result_tx = result_tx.clone();
            stoppers.push(thread::spawn(move || {
                let mut seed = 0xD1B5_4A32_D192_ED03u64 ^ id;
                while !done.load(Ordering::Relaxed) {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    // `vcpu = n` is not a real vCPU, so every worker counts as "other".
                    let guard = if (seed >> 60) & 1 == 0 {
                        g.stop_for_flush(n, || false)
                    } else {
                        Some(g.stop_for_memory(None))
                    };
                    if guard.is_some() {
                        for _ in 0..200 {
                            if inside.load(Ordering::SeqCst) != 0 {
                                let _ = result_tx.send(Err("a vCPU is inside while the world is stopped".to_string()));
                                return;
                            }
                            std::hint::spin_loop();
                        }
                    }
                }
                let _ = result_tx.send(Ok(()));
            }));
        }
        thread::sleep(Duration::from_secs(1));
        done.store(true, Ordering::Relaxed);
        let outcomes: Vec<Result<(), String>> = (0..2)
            .map(|_| {
                result_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("watchdog: gate deadlocked")
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        for s in stoppers {
            s.join().unwrap();
        }
        assert!(outcomes.iter().all(Result::is_ok), "{outcomes:?}");
    }
}
