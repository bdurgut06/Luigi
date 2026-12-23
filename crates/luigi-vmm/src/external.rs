//! External-VMM-driven single-vCPU machine API (used by `luigi-ffi` and QEMU's `accel/luigi`).

use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, Once};

use luigi_ir::PlainSysReg;
use luigi_jit::Context;
use luigi_mmu::proto::{
    CALL_UNDEF, CTX_OFF_SYS, ESR_UNDEF, ExitCmd, FEAT_FSGSBASE, FEAT_INVPCID, FEAT_PCID, FEAT_SMEP, LUIGI_EXIT_PORT,
    PHYSMAP_FLUSH, PHYSMAP_SYNC, PSTATE_DAIF_MASK, PSTATE_EL1H, PSTATE_NZCV_MASK, PlainSysRegs, RAM_FLAG_READONLY,
    RamRegion, VcpuPrivState, sysreg,
};
use luigi_mmu::views::{
    CODE_EL1_SIZE, CODE_GPA_BASE, CODE_RW_SIZE, CTRL_GPA_BASE, CTRL_OFF_CTX, CTRL_OFF_PRIV, CTRL_OFF_PT_POOL,
    CTRL_PT_POOL_SIZE, CTRL_SIZE, CTX_VA, EL0_EPILOGUE_VA, EL0_LOOKUP_VA, EL0_STACK_TOP_VA, EL1_LOOKUP_VA,
    FAULT_TABLE_VA, PT_POOL_VA, SOFT_TLB_VA, STUB_GPA_BASE, STUB_SIZE, STUB_STACK_TOP_VA,
};

use crate::jit_service::JitService;
use crate::kvm::{
    KVM_MEM_LOG_DIRTY_PAGES, KVM_MEM_READONLY, Kvm, KvmExit, KvmRegs, KvmSegment, KvmUserspaceMemoryRegion, KvmXcr,
    KvmXcrs, Vcpu, Vm,
};
use crate::memmap::{MappedRegion, MemMap};
use crate::pagetable::{self, HOST_PT_POOL_PAGES};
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

/// Reason [`ExternalMachine::run_until_exit`] returned control to the external VMM.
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
    Hlt {
        imm: u16,
        pc: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PendingExit {
    Mmio,
    Sysreg,
    Psci,
}

struct KickTargets {
    ctx_pending: *const AtomicU8,
    host_stop: *const AtomicU32,
    irq_pending: *const AtomicU32,
    running_tid: Option<libc::pthread_t>,
    kicked: bool,
}

// SAFETY: atomic pointers point into `ctrl_mem`, cleared under the mutex before `ctrl_mem` is dropped.
unsafe impl Send for KickTargets {}

/// Thread-safe handle allowing another host thread to interrupt [`ExternalMachine::run_until_exit`] or update IRQ
/// lines without blocking on `KVM_RUN`.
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
            // SAFETY: mutex guarantees `ctrl_mem` is still alive while `Some`.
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
            // SAFETY: mutex guarantees `ctrl_mem` is still alive while `Some`.
            unsafe { (*t.irq_pending).store(word, Ordering::Release) };
        }
    }
}

extern "C" fn noop_sigusr1(_sig: libc::c_int) {}

fn ensure_sigusr1_handler() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        // SAFETY: inspect current SIGUSR1 disposition; only install a no-op handler if still SIG_DFL
        // so we do not clobber QEMU's own SIG_IPI handler.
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

/// Configuration for [`ExternalMachine`].
#[derive(Clone, Debug)]
pub struct ExternalConfig {
    pub max_insns: usize,
    pub optimize: bool,
    pub max_regs: usize,
    pub trap_brk_to_host: bool,
    pub trap_hvc_to_host: bool,
    pub cntfrq_hz: u64,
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
        }
    }
}

/// A single-vCPU KVM-hosted Luigi VM driven by an external VMM via dynamic memory maps and pull-style exits.
pub struct ExternalMachine {
    _kvm: Kvm,
    vm: Vm,
    vcpu: Vcpu,
    _stub_mem: MmapBuf,
    ctrl_mem: MmapBuf,
    code_mem: MmapBuf,
    memmap: MemMap,
    jit: JitService,
    stub_entry: u64,
    flat_pml4_pa: u64,
    host_pt_used: u32,
    features: u64,
    cntfrq_hz: u64,
    pending_exit: Option<PendingExit>,
    /// Host TSC at which the guest counter was frozen by [`ExternalMachine::set_clock_running`].
    clock_stopped_at: Option<u64>,
    kick_state: Arc<Mutex<Option<KickTargets>>>,
    undeliverable_reported: bool,
}

impl ExternalMachine {
    pub fn new(config: ExternalConfig) -> Result<ExternalMachine, VmmError> {
        ensure_sigusr1_handler();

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

        let vm = kvm.create_vm()?;

        let mut stub_mem = MmapBuf::anon(STUB_SIZE)?;
        let mut ctrl_mem = MmapBuf::anon(CTRL_SIZE)?;
        let mut code_mem = MmapBuf::memfd(c"luigi-code-ext", CODE_RW_SIZE)?;

        let stub_elf = elf::parse(STUB_IMAGE).map_err(VmmError::Elf)?;
        for seg in &stub_elf.segments {
            let off = (seg.vaddr - luigi_mmu::views::STUB_VA_BASE) as usize;
            let end = off + seg.data.len();
            if end > STUB_SIZE {
                return Err(VmmError::Elf("stub segment exceeds STUB_SIZE".into()));
            }
            stub_mem.as_slice_mut()[off..end].copy_from_slice(seg.data);
        }

        // Write ring-3 EL0 epilogue (`syscall; ud2`) and helper trampoline (`int 0x81; ret; ud2`).
        code_mem.as_slice_mut()[CODE_EL1_SIZE..CODE_EL1_SIZE + 4].copy_from_slice(&[0x0F, 0x05, 0x0F, 0x0B]);
        code_mem.as_slice_mut()[CODE_EL1_SIZE + 16..CODE_EL1_SIZE + 21]
            .copy_from_slice(&[0xCD, 0x81, 0xC3, 0x0F, 0x0B]);

        // Build base page tables with no RAM mapped yet; dynamic regions are added via `map_memory`.
        let init_pt = pagetable::build(ctrl_mem.as_slice_mut(), &stub_elf, 0, 0);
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
            // SAFETY: `stub_mem`, `ctrl_mem`, and `code_mem` live inside `ExternalMachine` alongside `vm`.
            unsafe { vm.set_user_memory_region(slot)? };
        }

        let vcpu = vm.create_vcpu(0)?;
        vcpu.set_cpuid2(&cpuid)?;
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
        Self::init_vcpu_sregs_regs(
            &vcpu,
            init_pt.flat_pml4_pa,
            stub_elf.entry,
            &mut features,
            has_xsave,
            xcr0_mask,
        )?;

        let tsc_freq_hz = vcpu.get_tsc_khz().map(|khz| khz * 1000).unwrap_or(2_400_000_000);
        // SAFETY: `rdtsc` is always available on x86-64.
        let tsc_boot = unsafe { core::arch::x86_64::_rdtsc() };

        // SAFETY: `CTRL_OFF_CTX` and `CTRL_OFF_PRIV` are page-aligned inside `ctrl_mem`.
        let (ctx_pending, host_stop, irq_pending) = unsafe {
            let ctx = ctrl_mem.as_ptr().add(CTRL_OFF_CTX).cast::<Context>();
            let ps = ctrl_mem.as_ptr().add(CTRL_OFF_PRIV).cast::<VcpuPrivState>();
            (
                &(*ctx).pending as *const AtomicU8,
                &(*ps).host_stop as *const AtomicU32,
                &(*ps).irq_pending as *const AtomicU32,
            )
        };
        let kick_state = Arc::new(Mutex::new(Some(KickTargets {
            ctx_pending,
            host_stop,
            irq_pending,
            running_tid: None,
            kicked: false,
        })));

        let mut machine = ExternalMachine {
            _kvm: kvm,
            vm,
            vcpu,
            _stub_mem: stub_mem,
            ctrl_mem,
            code_mem,
            memmap: MemMap::new(),
            jit: JitService::new(config.max_insns, config.optimize, config.max_regs),
            stub_entry: stub_elf.entry,
            flat_pml4_pa: init_pt.flat_pml4_pa,
            host_pt_used: init_pt.pt_pool_used,
            features,
            cntfrq_hz: config.cntfrq_hz,
            pending_exit: None,
            clock_stopped_at: None,
            kick_state,
            undeliverable_reported: false,
        };

        let ps = machine.priv_state_mut();
        ps.ctx_va = CTX_VA;
        ps.el0_stack_top = EL0_STACK_TOP_VA;
        ps.el0_epilogue_va = EL0_EPILOGUE_VA;
        ps.el1_lookup_va = EL1_LOOKUP_VA;
        ps.el0_lookup_va = EL0_LOOKUP_VA;
        ps.soft_tlb_va = SOFT_TLB_VA;
        ps.fault_table_va = FAULT_TABLE_VA;
        ps.num_ram_regions = 0;
        ps.pt_pool_va = PT_POOL_VA;
        ps.pt_pool_pa = CTRL_GPA_BASE + CTRL_OFF_PT_POOL as u64;
        ps.pt_pool_pages = (CTRL_PT_POOL_SIZE / 4096) as u32;
        ps.pt_pool_used = HOST_PT_POOL_PAGES;
        ps.flat_pml4_pa = init_pt.flat_pml4_pa;
        ps.window_pdpt_pa = init_pt.window_pdpt_pa;
        ps.features = features;
        ps.tsc_freq_hz = tsc_freq_hz;
        ps.tsc_boot = tsc_boot;
        ps.trap_brk_to_host = config.trap_brk_to_host as u8;
        ps.trap_hvc_to_host = config.trap_hvc_to_host as u8;
        ps.pstate = PSTATE_EL1H | PSTATE_DAIF_MASK;
        ps.active_el = 1;
        ps.active_mmu = 0;
        ps.midr_el1 = sysreg::VAL_MIDR_EL1;
        ps.mpidr_el1 = 0x8000_0000;
        ps.cntfrq_el0 = config.cntfrq_hz;

        machine.context_mut().excl_addr = u64::MAX;

        Ok(machine)
    }

    fn init_vcpu_sregs_regs(
        vcpu: &Vcpu,
        flat_pml4_pa: u64,
        stub_entry: u64,
        features: &mut u64,
        has_xsave: bool,
        xcr0_mask: u64,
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
                value: xcr0_mask & 0x7,
            };
            let _ = vcpu.set_xcrs(&xcrs);
        }

        let regs = KvmRegs {
            rip: stub_entry,
            rsp: STUB_STACK_TOP_VA,
            rflags: 0x2,
            ..KvmRegs::default()
        };
        vcpu.set_regs(&regs)?;
        Ok(())
    }

    /// Returns `true` if the vCPU is running with `CR4.PCIDE` enabled.
    pub fn has_pcid(&self) -> bool {
        (self.features & FEAT_PCID) != 0
    }

    pub fn kick_handle(&self) -> KickHandle {
        KickHandle {
            inner: Arc::clone(&self.kick_state),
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
        let tsc = self.clock_stopped_at.unwrap_or_else(host_tsc);
        let delta = tsc.wrapping_sub(ps.tsc_boot) as u128;
        ((delta * ps.cntfrq_el0 as u128) / ps.tsc_freq_hz as u128) as u64
    }

    /// Freezes or resumes the guest counter (`CNTPCT_EL0`/`CNTVCT_EL0`), so that guest time does not advance while
    /// the VMM has the machine paused. Must not be called while the vCPU runs. Repeated calls have no effect.
    pub fn set_clock_running(&mut self, running: bool) {
        match (running, self.clock_stopped_at) {
            (false, None) => self.clock_stopped_at = Some(host_tsc()),
            (true, Some(stopped_at)) => {
                let paused = host_tsc().wrapping_sub(stopped_at);
                let ps = self.priv_state_mut();
                ps.tsc_boot = ps.tsc_boot.wrapping_add(paused);
                self.clock_stopped_at = None;
            }
            _ => {}
        }
    }

    pub fn context(&self) -> &Context {
        // SAFETY: `CTRL_OFF_CTX` is a page-aligned `Context` inside `ctrl_mem`.
        unsafe { &*(self.ctrl_mem.as_ptr().add(CTRL_OFF_CTX).cast::<Context>()) }
    }

    pub fn context_mut(&mut self) -> &mut Context {
        // SAFETY: `CTRL_OFF_CTX` is a page-aligned `Context` inside `ctrl_mem`.
        unsafe { &mut *(self.ctrl_mem.as_ptr().add(CTRL_OFF_CTX).cast::<Context>()) }
    }

    pub fn priv_state(&self) -> &VcpuPrivState {
        // SAFETY: `CTRL_OFF_PRIV` is a page-aligned `VcpuPrivState` inside `ctrl_mem`.
        unsafe { &*(self.ctrl_mem.as_ptr().add(CTRL_OFF_PRIV).cast::<VcpuPrivState>()) }
    }

    pub fn priv_state_mut(&mut self) -> &mut VcpuPrivState {
        // SAFETY: `CTRL_OFF_PRIV` is a page-aligned `VcpuPrivState` inside `ctrl_mem`.
        unsafe { &mut *(self.ctrl_mem.as_ptr().add(CTRL_OFF_PRIV).cast::<VcpuPrivState>()) }
    }

    /// Maps host memory `[host_va, host_va + size)` at guest physical address `guest_pa`.
    ///
    /// # Safety
    /// The caller must ensure `host_va` remains valid and mapped for `size` bytes until [`Self::unmap_memory`] is
    /// called or this `ExternalMachine` is dropped.
    pub unsafe fn map_memory(
        &mut self,
        guest_pa: u64,
        host_va: *mut u8,
        size: u64,
        readonly: bool,
    ) -> Result<(), VmmError> {
        let region = self
            .memmap
            .insert(guest_pa, host_va as usize, size, readonly)
            .map_err(|e| VmmError::Invalid(e.into()))?;

        let kvm_region = kvm_region(&region);
        // SAFETY: caller guarantees `host_va` remains valid until unmapped or dropped.
        if let Err(e) = unsafe { self.vm.set_user_memory_region(&kvm_region) } {
            self.memmap.remove(region.guest_pa, region.size);
            return Err(VmmError::Io(e));
        }

        let new_used = pagetable::map_physmap_region(
            self.ctrl_mem.as_slice_mut(),
            self.host_pt_used,
            HOST_PT_POOL_PAGES,
            self.flat_pml4_pa,
            region.guest_pa,
            region.x86_gpa,
            region.size,
            !readonly,
        )
        .map_err(|e| {
            let empty = KvmUserspaceMemoryRegion {
                slot: region.slot,
                flags: 0,
                guest_phys_addr: 0,
                memory_size: 0,
                userspace_addr: 0,
            };
            // SAFETY: removing the slot we just added on error rollback.
            let _ = unsafe { self.vm.set_user_memory_region(&empty) };
            self.memmap.remove(region.guest_pa, region.size);
            VmmError::Invalid(e.into())
        })?;
        self.host_pt_used = new_used;
        self.sync_ram_regions_to_priv();
        Ok(())
    }

    /// Unmaps a previously mapped guest physical memory region.
    pub fn unmap_memory(&mut self, guest_pa: u64, size: u64) -> Result<(), VmmError> {
        let Some(region) = self.memmap.remove(guest_pa, size) else {
            return Err(no_region(guest_pa, size));
        };

        let new_used = pagetable::unmap_physmap_region(
            self.ctrl_mem.as_slice_mut(),
            self.host_pt_used,
            HOST_PT_POOL_PAGES,
            self.flat_pml4_pa,
            region.guest_pa,
            region.size,
        )
        .map_err(|e| VmmError::Invalid(e.into()))?;
        self.host_pt_used = new_used;

        let empty = KvmUserspaceMemoryRegion {
            slot: region.slot,
            flags: 0,
            guest_phys_addr: region.x86_gpa,
            memory_size: 0,
            userspace_addr: 0,
        };
        // SAFETY: unmapping a slot removes KVM's reference to `userspace_addr`.
        unsafe { self.vm.set_user_memory_region(&empty)? };

        self.sync_ram_regions_to_priv();
        // Shadow leaves may still map the region, and the vCPU may be stopped inside a block (e.g. an MMIO exit).
        self.priv_state()
            .physmap_dirty
            .fetch_or(PHYSMAP_FLUSH, Ordering::AcqRel);
        self.request_jit_flush();
        Ok(())
    }

    /// Starts or stops tracking guest writes to the mapped region `[guest_pa, guest_pa + size)`.
    pub fn set_dirty_log(&mut self, guest_pa: u64, size: u64, enable: bool) -> Result<(), VmmError> {
        let region = self
            .memmap
            .find_mut(guest_pa, size)
            .ok_or_else(|| no_region(guest_pa, size))?;
        if region.dirty_log == enable {
            return Ok(());
        }
        let updated = MappedRegion {
            dirty_log: enable,
            ..*region
        };
        // SAFETY: only the flags of an existing slot change; its host mapping stays the same.
        unsafe { self.vm.set_user_memory_region(&kvm_region(&updated))? };
        *region = updated;
        Ok(())
    }

    /// Fetches and clears the dirty bitmap (one bit per 4 KiB page, little-endian `u64` words) of the mapped region
    /// `[guest_pa, guest_pa + size)`. Dirty logging must be enabled for it.
    pub fn get_dirty_log(&mut self, guest_pa: u64, size: u64, bitmap: &mut [u64]) -> Result<(), VmmError> {
        let region = *self
            .memmap
            .find_mut(guest_pa, size)
            .ok_or_else(|| no_region(guest_pa, size))?;
        if !region.dirty_log {
            return Err(VmmError::Invalid(format!(
                "dirty logging is off for guest_pa={guest_pa:#x} size={size:#x}"
            )));
        }
        self.vm.get_dirty_log(region.slot, region.size / 4096, bitmap)?;
        Ok(())
    }

    fn sync_ram_regions_to_priv(&mut self) {
        let regions: Vec<RamRegion> = self
            .memmap
            .regions()
            .iter()
            .map(|r| RamRegion {
                guest_pa: r.guest_pa,
                size: r.size,
                x86_gpa: r.x86_gpa,
                flags: if r.readonly { RAM_FLAG_READONLY } else { 0 },
                _pad: 0,
            })
            .collect();
        let ps = self.priv_state_mut();
        ps.num_ram_regions = regions.len() as u32;
        for (i, r) in regions.iter().enumerate() {
            ps.ram_regions[i] = *r;
        }
        ps.physmap_dirty.fetch_or(PHYSMAP_SYNC, Ordering::AcqRel);
    }

    /// Drops all translated code. Only for a vCPU that is about to restart; see [`Self::request_jit_flush`].
    fn flush_jit(&mut self) {
        let ctrl = self.ctrl_mem.as_slice_mut();
        // SAFETY: disjoint offsets `CTRL_OFF_PRIV` vs lookup/fault tables inside `ctrl`.
        let ps = unsafe { &mut *(ctrl.as_mut_ptr().add(CTRL_OFF_PRIV).cast::<VcpuPrivState>()) };
        self.jit.flush_all(ctrl, ps);
    }

    /// Makes the vCPU leave its current block early and translate everything it runs after that again.
    fn request_jit_flush(&mut self) {
        self.jit.request_flush(self.ctrl_mem.as_slice_mut());
        self.context().request_stop();
    }

    pub fn set_irq_lines(&self, irq: bool, fiq: bool, timer_en_mask: u64) {
        let word = (irq as u32) | ((fiq as u32) << 1) | (((timer_en_mask & 3) as u32) << 8);
        self.priv_state().irq_pending.store(word, Ordering::Release);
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
        if needs_flush {
            ps.physmap_dirty
                .fetch_or(PHYSMAP_SYNC | PHYSMAP_FLUSH, Ordering::AcqRel);
            self.request_jit_flush();
        }
    }

    pub fn reset_vcpu(&mut self) -> Result<(), VmmError> {
        self.pending_exit = None;
        self.undeliverable_reported = false;
        let ctx = self.context_mut();
        ctx.regs = [0; 32];
        ctx.pc = 0;
        ctx.flags = [0; 4];
        ctx.clear_stop();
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

        let cntfrq = self.cntfrq_hz;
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
        ps.oslk = 0;
        ps.irq_pending.store(0, Ordering::Release);
        ps.host_stop.store(0, Ordering::Release);
        ps.pt_pool_used = HOST_PT_POOL_PAGES;
        ps.physmap_dirty.fetch_or(PHYSMAP_SYNC, Ordering::AcqRel);

        self.flush_jit();

        let mut sregs = self.vcpu.get_sregs()?;
        sregs.cr3 = self.flat_pml4_pa;
        let mut cr4 = (1 << 5) | (1 << 7) | (1 << 9) | (1 << 10);
        if (self.features & FEAT_FSGSBASE) != 0 {
            cr4 |= 1 << 16;
        }
        if (self.features & FEAT_PCID) != 0 {
            cr4 |= 1 << 17;
        }
        if (self.features & FEAT_SMEP) != 0 {
            cr4 |= 1 << 20;
        }
        if (sregs.cr4 & (1 << 18)) != 0 {
            cr4 |= 1 << 18;
        }
        sregs.cr4 = cr4;
        self.vcpu.set_sregs(&sregs)?;

        let regs = KvmRegs {
            rip: self.stub_entry,
            rsp: STUB_STACK_TOP_VA,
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
        }
        Ok(())
    }

    /// Runs the vCPU until an external exit event occurs (handling `Translate`, `Invalidate`, and `TraceFlush`
    /// internally).
    pub fn run_until_exit(&mut self) -> Result<VmmExit, VmmError> {
        // SAFETY: `pthread_self` returns the current thread identifier.
        let self_tid = unsafe { libc::pthread_self() };
        {
            let mut guard = self.kick_state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(t) = guard.as_mut() {
                t.running_tid = Some(self_tid);
            }
        }
        let result = self.run_loop();
        {
            let mut guard = self.kick_state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(t) = guard.as_mut() {
                t.running_tid = None;
            }
        }
        result
    }

    /// Makes the stub exit with `ExitCmd::Kick` at the next block boundary, reported as [`VmmExit::Kick`].
    fn request_kick_exit(&self) {
        let mut guard = self.kick_state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = guard.as_mut() {
            t.kicked = true;
        }
        self.priv_state().host_stop.store(1, Ordering::Release);
        self.context().request_stop();
    }

    fn take_kicked(&self) -> bool {
        let mut guard = self.kick_state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = guard.as_mut() {
            let k = t.kicked;
            t.kicked = false;
            return k;
        }
        false
    }

    fn run_loop(&mut self) -> Result<VmmExit, VmmError> {
        loop {
            match self.vcpu.run()? {
                KvmExit::Intr => {
                    // The signal can land in the middle of a block, where guest registers still live in host
                    // registers. Keep going to the next block boundary (`ExitCmd::Kick` below), so that the VMM always sees a
                    // consistent state.
                    self.request_kick_exit();
                }
                KvmExit::IoOut {
                    port: LUIGI_EXIT_PORT,
                    data,
                } => {
                    let Some(cmd) = ExitCmd::from_u8(data) else {
                        return Err(VmmError::StubPanic(format!("unknown ExitCmd {data}")));
                    };
                    match cmd {
                        ExitCmd::Translate => {
                            let ctrl = self.ctrl_mem.as_slice_mut();
                            // SAFETY: `CTRL_OFF_PRIV` is disjoint from lookup and fault tables inside `ctrl`.
                            let ps = unsafe { &mut *(ctrl.as_mut_ptr().add(CTRL_OFF_PRIV).cast::<VcpuPrivState>()) };
                            let pc = ps.exit_arg[0];
                            let el = ps.exit_arg[1] as u8;
                            let (status, val) =
                                self.jit
                                    .translate(pc, el, self.code_mem.as_slice_mut(), ctrl, &self.memmap, ps);
                            ps.exit_res[0] = status;
                            ps.exit_res[1] = val;
                        }
                        ExitCmd::Invalidate => {
                            let ctrl = self.ctrl_mem.as_slice_mut();
                            // SAFETY: `CTRL_OFF_PRIV` is disjoint from lookup and fault tables inside `ctrl`.
                            let ps = unsafe { &mut *(ctrl.as_mut_ptr().add(CTRL_OFF_PRIV).cast::<VcpuPrivState>()) };
                            let is_all = ps.exit_arg[0] != 0;
                            let val = ps.exit_arg[1];
                            ps.exit_res[0] = self.jit.invalidate(is_all, val, ctrl, ps) as u64;
                        }
                        ExitCmd::TraceFlush => {
                            // SAFETY: `CTRL_OFF_PRIV` is owned by `self.ctrl_mem`.
                            let ps =
                                unsafe { &mut *(self.ctrl_mem.as_ptr().add(CTRL_OFF_PRIV).cast::<VcpuPrivState>()) };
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
                            let ps = self.priv_state();
                            return Ok(VmmExit::Brk {
                                imm: ps.exit_arg[0] as u16,
                                pc: ps.exit_arg[1],
                            });
                        }
                        ExitCmd::Hlt => {
                            let ps = self.priv_state();
                            return Ok(VmmExit::Hlt {
                                imm: ps.exit_arg[0] as u16,
                                pc: ps.exit_arg[1],
                            });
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
                            // (`KvmExit::Intr`) if it arrives after the stub took the flag. The first `Kick` answers
                            // the request; ignore the second.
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
                KvmExit::Shutdown | KvmExit::Hlt => return Ok(VmmExit::Shutdown),
                other => return Err(VmmError::UnexpectedExit(other)),
            }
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

impl Drop for ExternalMachine {
    fn drop(&mut self) {
        let mut guard = self.kick_state.lock().unwrap_or_else(|e| e.into_inner());
        *guard = None;
    }
}
