//! Host KVM side: VM setup, memslots, stub loading, host JIT serving `TRANSLATE` exits, and vCPU exit loop.

use std::fmt;
use std::io;
use std::ptr::NonNull;
use std::sync::atomic::Ordering;
use std::time::Duration;

use luigi_jit::Context;
use luigi_mmu::proto::{
    ExitCmd, FEAT_FSGSBASE, FEAT_INVPCID, FEAT_PCID, FEAT_SMEP, LUIGI_EXIT_PORT, PSTATE_DAIF_MASK, PSTATE_EL1H,
    RamRegion, SharedState, TRANSLATE_ERROR, TRANSLATE_INSN_ABORT, TRANSLATE_OK, TraceEvent, VcpuPrivState, sysreg,
};
use luigi_mmu::views::{
    CODE_EL1_SIZE, CODE_GPA_BASE, CODE_RW_SIZE, CTRL_GPA_BASE, CTRL_OFF_CTX, CTRL_OFF_PRIV, CTRL_OFF_SHARED,
    CTRL_PT_POOL_SIZE, CTRL_SIZE, CTX_VA, EL0_EPILOGUE_VA, EL0_LOOKUP_VA, EL0_STACK_TOP_VA, EL1_LOOKUP_VA,
    FAULT_TABLE_VA, PT_POOL_VA, RAM_GPA_BASE, SOFT_TLB_VA, STUB_ENTRY_RSP, STUB_GPA_BASE, STUB_SIZE,
};

mod elf;
mod external;
mod hostcpu;
mod jit_service;
mod kvm;
mod memmap;
mod pagetable;
mod pcache;
pub mod profile;
mod shared;

pub use external::ExternalMachine;
use jit_service::{JitService, PrivateCtrl, SharedMem, TransRegs, Translated, clear_lookups};
use kvm::{Kvm, KvmExit, KvmRegs, KvmSegment, KvmUserspaceMemoryRegion, KvmXcr, KvmXcrs, Vcpu, Vm};
pub use luigi_mmu::debug::{HostWatch, MAX_HOST_POINTS};
pub use profile::ExitStats;
pub use shared::{ExternalConfig, ExternalVcpu, ExternalVm, KickHandle, VcpuState, VmmExit, WatchStop};

/// The in-VM stub (`luigi-stub`) as an ELF64 x86-64 image, built by this crate's build script.
pub static STUB_IMAGE: &[u8] = include_bytes!(env!("LUIGI_STUB_IMAGE"));

/// Default `CNTFRQ_EL0` advertised to the guest (62.5 MHz, matching QEMU's `virt` machine).
pub const DEFAULT_CNTFRQ_HZ: u64 = 62_500_000;

/// Configuration for creating a [`Machine`].
#[derive(Clone, Debug)]
pub struct MachineConfig {
    /// Guest physical address of RAM (e.g. `0x4000_0000` for QEMU `virt` / bare-metal kernels).
    pub ram_base: u64,
    /// Guest RAM size in bytes (must be a multiple of 4 KiB).
    pub ram_size: usize,
    /// Maximum guest instructions per translated region.
    pub max_insns: usize,
    /// Run IR optimization passes.
    pub optimize: bool,
    /// Maximum allocatable host GPRs (1..=10).
    pub max_regs: usize,
    /// Forward `BRK` instructions to the host instead of taking an arm64 exception.
    pub trap_brk_to_host: bool,
    /// Forward `HVC` instructions to the host instead of taking an arm64 exception.
    pub trap_hvc_to_host: bool,
    /// Initial `CNTFRQ_EL0` value.
    pub cntfrq_hz: u64,
    /// Disable `CR4.PCIDE` even when supported (for A/B benchmarking; also honored via `LUIGI_NO_PCID=1`).
    pub disable_pcid: bool,
    /// Initial `CPACR_EL1` value.
    pub cpacr_el1: u64,
}

impl Default for MachineConfig {
    fn default() -> MachineConfig {
        MachineConfig {
            ram_base: 0x4000_0000,
            ram_size: 256 << 20,
            max_insns: 64,
            optimize: true,
            max_regs: luigi_x86::ALLOCATABLE.len(),
            trap_brk_to_host: false,
            trap_hvc_to_host: true,
            cntfrq_hz: DEFAULT_CNTFRQ_HZ,
            disable_pcid: false,
            cpacr_el1: 0,
        }
    }
}

#[derive(Debug)]
pub enum VmmError {
    Io(io::Error),
    Elf(String),
    /// The VMM asked for something invalid, e.g. an unusable memory region.
    Invalid(String),
    StubPanic(String),
    UnexpectedExit(KvmExit),
}

impl fmt::Display for VmmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VmmError::Io(e) => write!(f, "KVM I/O error: {e}"),
            VmmError::Elf(e) => write!(f, "stub ELF error: {e}"),
            VmmError::Invalid(msg) => write!(f, "{msg}"),
            VmmError::StubPanic(msg) => write!(f, "luigi-stub panic: {msg}"),
            VmmError::UnexpectedExit(exit) => write!(f, "unexpected KVM exit: {exit:?}"),
        }
    }
}

impl std::error::Error for VmmError {}

impl From<io::Error> for VmmError {
    fn from(e: io::Error) -> VmmError {
        VmmError::Io(e)
    }
}

/// Reason [`Machine::run`] stopped and returned control to the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    Stop,
    Brk {
        imm: u16,
        pc: u64,
    },
    /// An exception could not be delivered: fetching its vector aborted to that same vector.
    Undeliverable {
        pc: u64,
        esr: u64,
        elr: u64,
    },
    Debug {
        pc: u64,
    },
}

/// Host device callback interface invoked by [`Machine::run`].
pub trait DeviceHandler {
    fn mmio_read(&mut self, _pa: u64, _size: u8) -> u64 {
        0
    }
    fn mmio_write(&mut self, _pa: u64, _size: u8, _val: u64) {}
    fn sysreg_read(&mut self, _reg: u16) -> u64 {
        0
    }
    fn sysreg_write(&mut self, _reg: u16, _val: u64) {}
    /// Returns `true` to stop the VM cleanly.
    fn hvc(&mut self, _imm: u16, _pc: u64, _ctx: &mut Context) -> bool {
        false
    }
    /// Returns `true` to stop the VM cleanly.
    fn smc(&mut self, _imm: u16, _pc: u64, _ctx: &mut Context) -> bool {
        false
    }
    /// Returns `true` if an external IRQ line is currently asserted (bit 0).
    fn poll_irq(&mut self, _timer_ppi_mask: u64) -> bool {
        false
    }
    /// Bitmask of timer PPIs enabled by the interrupt controller (bit 0 = PPI 27, bit 1 = PPI 30).
    fn timer_ppi_enabled_mask(&self) -> u64 {
        0
    }
    /// Called on `WFI` with the earliest timer wait in ns (`u64::MAX` if no timer armed).
    fn on_wfi(&mut self, wait_ns: u64) {
        if wait_ns == 0 {
            return;
        }
        let capped = wait_ns.min(5_000_000);
        std::thread::sleep(Duration::from_nanos(capped));
    }
}

/// Default no-op device handler (used for M3 vector/differential tests).
pub struct NoDevices;
impl DeviceHandler for NoDevices {}

struct MmapBuf {
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: `MmapBuf` owns its mapping exclusively.
unsafe impl Send for MmapBuf {}

impl MmapBuf {
    /// Private zeroed memory, never executable in the host. From 2 MiB on it is aligned to 2 MiB and asks for huge
    /// pages: with nested paging the CPU caches translations in the smaller of the guest's and the host's page size, so
    /// the VM's 2 MiB mappings are worth nothing without them. Translated code needs them most.
    fn anon(len: usize) -> io::Result<MmapBuf> {
        const HUGE: usize = 2 << 20;
        let padding = if len >= HUGE { HUGE } else { 0 };
        // SAFETY: fresh anonymous RW mapping.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len + padding,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let mut start = p.cast::<u8>();
        if padding != 0 {
            let before = start.align_offset(HUGE);
            // SAFETY: `before < HUGE` and `len` is a multiple of the page size, so both ranges are unused whole pages of
            // the mapping. The advice does not change the contents, and a kernel without huge pages may refuse it.
            unsafe {
                if before != 0 {
                    libc::munmap(p, before);
                }
                start = start.add(before);
                libc::munmap(start.add(len).cast(), padding - before);
                libc::madvise(start.cast(), len, libc::MADV_HUGEPAGE);
            }
        }
        Ok(MmapBuf {
            ptr: NonNull::new(start).expect("mmap does not return null"),
            len,
        })
    }

    fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: mapping is exclusively owned for `self.len` bytes.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    fn as_slice_mut(&mut self) -> &mut [u8] {
        // SAFETY: mapping is exclusively owned for `self.len` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for MmapBuf {
    fn drop(&mut self) {
        // SAFETY: mapping was created with `self.len` bytes and is no longer referenced.
        unsafe { libc::munmap(self.ptr.as_ptr().cast(), self.len) };
    }
}

pub struct JitStats {
    pub translations: u64,
    pub host_bytes: u64,
    pub invalidations: u64,
}

/// A single-vCPU KVM-hosted Luigi virtual machine.
pub struct Machine {
    _kvm: Kvm,
    _vm: Vm,
    vcpu: Vcpu,
    _stub_mem: MmapBuf,
    ctrl_mem: MmapBuf,
    code_mem: MmapBuf,
    ram_mem: MmapBuf,
    config: MachineConfig,
    jit: JitService,
    stats: ExitStats,
    trace_log: Vec<TraceEvent>,
}

pub(crate) fn code_seg(selector: u16) -> KvmSegment {
    KvmSegment {
        base: 0,
        limit: 0xFFFF_FFFF,
        selector,
        type_: 0x0B, // Execute/Read, Accessed
        present: 1,
        dpl: 0,
        db: 0,
        s: 1,
        l: 1,
        g: 1,
        avl: 0,
        unusable: 0,
        padding: 0,
    }
}

pub(crate) fn data_seg(selector: u16) -> KvmSegment {
    KvmSegment {
        base: 0,
        limit: 0xFFFF_FFFF,
        selector,
        type_: 0x03, // Read/Write, Accessed
        present: 1,
        dpl: 0,
        db: 1,
        s: 1,
        l: 0,
        g: 1,
        avl: 0,
        unusable: 0,
        padding: 0,
    }
}

impl Machine {
    pub fn new(config: MachineConfig) -> Result<Machine, VmmError> {
        let host = luigi_x86::HostFeatures::detect_checked().map_err(VmmError::Invalid)?;
        let kvm = Kvm::open()?;
        let cpuid = kvm.get_supported_cpuid()?;

        // Inspect host CPUID capabilities. PCID follows `hostcpu::pcid_supported`.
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
        if !config.disable_pcid && crate::hostcpu::pcid_supported(cpuid_pcid) {
            features |= FEAT_PCID;
        }

        let vm = kvm.create_vm()?;

        let mut stub_mem = MmapBuf::anon(STUB_SIZE)?;
        let mut ctrl_mem = MmapBuf::anon(CTRL_SIZE)?;
        let mut code_mem = MmapBuf::anon(CODE_RW_SIZE)?;
        let ram_mem = MmapBuf::anon(config.ram_size)?;

        // Load embedded `luigi-stub` ELF into stub_mem.
        let stub_elf = elf::parse(STUB_IMAGE).map_err(VmmError::Elf)?;
        for seg in &stub_elf.segments {
            let off = (seg.vaddr - luigi_mmu::views::STUB_VA_BASE) as usize;
            let end = off + seg.data.len();
            if end > STUB_SIZE {
                return Err(VmmError::Elf("stub segment exceeds STUB_SIZE".into()));
            }
            stub_mem.as_slice_mut()[off..end].copy_from_slice(seg.data);
        }

        // Write ring-3 EL0 epilogue (`syscall; ud2`) at offset 0 and helper trampoline (`int 0x81; ret; ud2`)
        // at offset 16 of CODE_EL0.
        let el0_epilogue = &mut code_mem.as_slice_mut()[CODE_EL1_SIZE..CODE_EL1_SIZE + 4];
        el0_epilogue.copy_from_slice(&[0x0F, 0x05, 0x0F, 0x0B]);
        let el0_helper = &mut code_mem.as_slice_mut()[CODE_EL1_SIZE + 16..CODE_EL1_SIZE + 21];
        el0_helper.copy_from_slice(&[0xCD, 0x81, 0xC3, 0x0F, 0x0B]);

        // Build initial 4-level x86-64 page tables covering the 128 GiB window.
        let init_pt = pagetable::build(
            ctrl_mem.as_slice_mut(),
            &stub_elf,
            config.ram_base,
            config.ram_size as u64,
            profile::block_profile_enabled(),
            0,
            1,
        );
        // SAFETY: `CTRL_OFF_SHARED` is page-aligned inside `ctrl_mem` and outlives the VM.
        unsafe {
            let state = &*ctrl_mem.as_ptr().add(CTRL_OFF_SHARED).cast::<SharedState>();
            state.nr_vcpus.store(1, Ordering::Release);
        }

        // Register KVM memslots.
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
            KvmUserspaceMemoryRegion {
                slot: 3,
                flags: 0,
                guest_phys_addr: RAM_GPA_BASE,
                memory_size: config.ram_size as u64,
                userspace_addr: ram_mem.as_ptr() as u64,
            },
        ];
        for slot in &slots {
            // SAFETY: all four `MmapBuf` allocations live inside `Machine` alongside `_vm`.
            unsafe { vm.set_user_memory_region(slot)? };
        }
        if let Some(region) = profile::kvm_region() {
            // SAFETY: the profiling counters live in a leaked static allocation that outlives the VM.
            unsafe { vm.set_user_memory_region(&region)? };
        }

        let vcpu = vm.create_vcpu(0)?;
        vcpu.set_cpuid2(&cpuid)?;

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
        // CR0: PE | MP | ET | NE | WP | PG (WP enforces RO even in ring 0).
        sregs.cr0 = (1 << 0) | (1 << 1) | (1 << 4) | (1 << 5) | (1 << 16) | (1 << 31);
        sregs.cr3 = init_pt.flat_pml4_pa;
        // CR4: PAE | PGE | OSFXSR | OSXMMEXCPT (+ FSGSBASE, SMEP, OSXSAVE, PCIDE only when supported).
        let mut cr4 = (1 << 5) | (1 << 7) | (1 << 9) | (1 << 10);
        if (features & FEAT_FSGSBASE) != 0 {
            cr4 |= 1 << 16;
        }
        if (features & FEAT_PCID) != 0 {
            cr4 |= 1 << 17;
        }
        if has_xsave {
            cr4 |= 1 << 18;
        }
        if (features & FEAT_SMEP) != 0 {
            cr4 |= 1 << 20;
        }
        sregs.cr4 = cr4;
        // EFER: SCE | LME | LMA | NXE.
        sregs.efer = (1 << 0) | (1 << 8) | (1 << 10) | (1 << 11);
        hostcpu::set_initial_sregs(&vcpu, &mut sregs, &mut features)?;

        // Configure XCR0 (x87 + SSE + AVX when supported, plus AVX-512 state on the v4 tier).
        if has_xsave && (xcr0_mask & 0x3) == 0x3 {
            let mut xcrs = KvmXcrs {
                nr_xcrs: 1,
                ..KvmXcrs::default()
            };
            xcrs.xcrs[0] = KvmXcr {
                xcr: 0,
                reserved: 0,
                value: hostcpu::xcr0_value(xcr0_mask, &host),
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
            rip: stub_elf.entry,
            rsp: STUB_ENTRY_RSP,
            rflags: 0x2,
            ..KvmRegs::default()
        };
        vcpu.set_regs(&regs)?;

        let tsc_freq_hz = vcpu.get_tsc_khz().map(|khz| khz * 1000).unwrap_or(2_400_000_000);
        // SAFETY: `rdtsc` is always available on x86-64.
        let tsc_boot = unsafe { core::arch::x86_64::_rdtsc() };

        // Populate `VcpuPrivState` in `ctrl_mem`.
        let mut machine = Machine {
            _kvm: kvm,
            _vm: vm,
            vcpu,
            _stub_mem: stub_mem,
            ctrl_mem,
            code_mem,
            ram_mem,
            jit: JitService::new(config.max_insns, config.optimize, config.max_regs, false),
            config,
            stats: ExitStats::new(),
            trace_log: Vec::new(),
        };

        let ram_base = machine.config.ram_base;
        let ram_size = machine.config.ram_size as u64;
        let trap_brk = machine.config.trap_brk_to_host as u8;
        let trap_hvc = machine.config.trap_hvc_to_host as u8;
        let cntfrq = machine.config.cntfrq_hz;
        let cpacr_el1 = machine.config.cpacr_el1;
        let ps = machine.priv_state_mut();
        ps.ctx_va = CTX_VA;
        ps.vcpu_index = 0;
        ps.el0_stack_top = EL0_STACK_TOP_VA;
        ps.el0_epilogue_va = EL0_EPILOGUE_VA;
        ps.el1_lookup_va = EL1_LOOKUP_VA;
        ps.el0_lookup_va = EL0_LOOKUP_VA;
        ps.soft_tlb_va = SOFT_TLB_VA;
        ps.fault_table_va = FAULT_TABLE_VA;
        ps.num_ram_regions = 1;
        ps.ram_regions[0] = RamRegion {
            guest_pa: ram_base,
            size: ram_size,
            x86_gpa: RAM_GPA_BASE,
            flags: 0,
            _pad: 0,
        };
        ps.pt_pool_va = PT_POOL_VA;
        ps.pt_pool_pa = CTRL_GPA_BASE + luigi_mmu::views::CTRL_OFF_PT_POOL as u64;
        ps.pt_pool_pages = (CTRL_PT_POOL_SIZE / 4096) as u32;
        ps.pt_pool_used = init_pt.pt_pool_used;
        ps.flat_pml4_pa = init_pt.flat_pml4_pa;
        ps.window_pdpt_pa = init_pt.window_pdpt_pa;
        ps.features = features;
        ps.tsc_freq_hz = tsc_freq_hz;
        ps.tsc_boot = tsc_boot;
        ps.trap_brk_to_host = trap_brk;
        ps.trap_hvc_to_host = trap_hvc;
        ps.pstate = PSTATE_EL1H | PSTATE_DAIF_MASK;
        ps.active_el = 1;
        ps.active_mmu = 0;
        ps.midr_el1 = sysreg::VAL_MIDR_EL1;
        ps.mpidr_el1 = 0x8000_0000;
        ps.cntfrq_el0 = cntfrq;
        ps.cpacr_el1 = cpacr_el1;
        ps.stats_enabled = profile::stats_enabled() as u8;

        Ok(machine)
    }

    pub fn config(&self) -> &MachineConfig {
        &self.config
    }

    /// Returns `true` if the vCPU is running with `CR4.PCIDE` enabled.
    pub fn has_pcid(&self) -> bool {
        (self.priv_state().features & FEAT_PCID) != 0
    }

    pub fn jit_stats(&self) -> JitStats {
        JitStats {
            translations: self.jit.translations,
            host_bytes: self.jit.host_bytes,
            invalidations: self.jit.invalidations,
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

    pub fn set_irq(&self, asserted: bool) {
        self.set_irq_state(asserted, 0);
    }

    pub fn set_irq_state(&self, external_irq: bool, timer_en_mask: u64) {
        let word = (external_irq as u32) | (((timer_en_mask & 3) as u32) << 8);
        // Translated code only looks for a new interrupt between blocks, and only if `pending` is set.
        if self.priv_state().irq_pending.swap(word, Ordering::AcqRel) != word {
            self.context().pending.store(1, Ordering::Release);
        }
    }

    pub fn write_ram(&mut self, guest_pa: u64, bytes: &[u8]) {
        let off = (guest_pa - self.config.ram_base) as usize;
        self.ram_mem.as_slice_mut()[off..off + bytes.len()].copy_from_slice(bytes);
    }

    pub fn read_ram(&self, guest_pa: u64, buf: &mut [u8]) {
        let off = (guest_pa - self.config.ram_base) as usize;
        buf.copy_from_slice(&self.ram_mem.as_slice()[off..off + buf.len()]);
    }

    /// Flushes all cached translations and lookup tables.
    pub fn flush_jit(&mut self) {
        // SAFETY: `ctrl_mem` and `code_mem` live in `self` for the duration of the call, and the vCPU is not running.
        let smem = unsafe { SharedMem::new(self.ctrl_mem.as_ptr(), self.code_mem.as_ptr()) };
        // SAFETY: single vCPU in the host, so its private lookup tables may be written.
        let pctrl = unsafe { PrivateCtrl::new(self.ctrl_mem.as_ptr()) };
        self.jit.flush_all(smem);
        clear_lookups(pctrl);
    }

    /// Drains trace events from the stub's ring buffer into the host log and returns them.
    pub fn drain_trace(&mut self) -> Vec<TraceEvent> {
        // SAFETY: `CTRL_OFF_PRIV` is owned by `self.ctrl_mem`, disjoint from `self.trace_log`.
        let ps = unsafe { &mut *(self.ctrl_mem.as_ptr().add(CTRL_OFF_PRIV).cast::<VcpuPrivState>()) };
        while let Some(ev) = ps.trace.pop() {
            self.trace_log.push(ev);
        }
        std::mem::take(&mut self.trace_log)
    }

    /// Runs the VM until it stops (`Stop`, `Brk`), panics, or encounters an unexpected KVM exit.
    pub fn run(&mut self, devices: &mut dyn DeviceHandler) -> Result<StopReason, VmmError> {
        loop {
            match self.vcpu.run()? {
                KvmExit::IoOut {
                    port: LUIGI_EXIT_PORT,
                    data,
                } => {
                    let Some(cmd) = ExitCmd::from_u8(data) else {
                        return Err(VmmError::StubPanic(format!("unknown ExitCmd {data}")));
                    };
                    self.stats.record(cmd, self.priv_state().exit_arg[0]);
                    match cmd {
                        ExitCmd::Translate => {
                            let (pc, el, one) = {
                                let ps = self.priv_state();
                                (ps.exit_arg[0], ps.exit_arg[1] as u8, ps.exit_arg[2] != 0)
                            };
                            let regs = TransRegs::from_priv(self.priv_state());
                            let (status, val) = {
                                let mem = jit_service::SlicePhysMem {
                                    ram: self.ram_mem.as_slice(),
                                    ram_base: self.config.ram_base,
                                };
                                // SAFETY: `ctrl_mem` and `code_mem` live in `self` for the duration of the call.
                                let smem = unsafe { SharedMem::new(self.ctrl_mem.as_ptr(), self.code_mem.as_ptr()) };
                                // SAFETY: this vCPU is in an exit, so the host may write its lookup tables.
                                let pctrl = unsafe { PrivateCtrl::new(self.ctrl_mem.as_ptr()) };
                                let translate = |jit: &mut JitService| {
                                    if one {
                                        jit.translate_one(pc, el, &regs, smem, &mem)
                                    } else {
                                        jit.translate(pc, el, &regs, smem, pctrl, &mem)
                                    }
                                };
                                let mut result = translate(&mut self.jit);
                                if result == Translated::Full {
                                    // A single vCPU in an exit can flush and retry without stopping the world.
                                    self.jit.flush_all(smem);
                                    clear_lookups(pctrl);
                                    result = translate(&mut self.jit);
                                }
                                match result {
                                    Translated::Ok(entry_va) => (TRANSLATE_OK, entry_va),
                                    Translated::InsnAbort(fsc) => (TRANSLATE_INSN_ABORT, fsc),
                                    Translated::Error | Translated::Full => (TRANSLATE_ERROR, 0),
                                }
                            };
                            let ps = self.priv_state_mut();
                            ps.exit_res[0] = status;
                            ps.exit_res[1] = val;
                        }
                        ExitCmd::Invalidate => {
                            let (is_all, val) = {
                                let ps = self.priv_state();
                                (ps.exit_arg[0] != 0, ps.exit_arg[1])
                            };
                            // SAFETY: `ctrl_mem` and `code_mem` live in `self` for the duration of the call.
                            let smem = unsafe { SharedMem::new(self.ctrl_mem.as_ptr(), self.code_mem.as_ptr()) };
                            let invalidated = if is_all {
                                self.jit.drop_all(smem);
                                true
                            } else {
                                self.jit.drop_page(val, smem)
                            };
                            // The stub then empties its lookup tables itself, which is cheaper because it knows the used entries.
                            self.priv_state_mut().exit_res[0] = invalidated as u64;
                        }
                        ExitCmd::Mmio => {
                            let (pa, size, is_write, val, timer_mask) = {
                                let ps = self.priv_state();
                                (
                                    ps.exit_arg[0],
                                    ps.exit_arg[1] as u8,
                                    ps.exit_arg[2] != 0,
                                    ps.exit_arg[3],
                                    ps.exit_arg[4],
                                )
                            };
                            let _ = devices.poll_irq(timer_mask);
                            if is_write {
                                devices.mmio_write(pa, size, val);
                            } else {
                                let res = devices.mmio_read(pa, size);
                                self.priv_state_mut().exit_res[0] = res;
                            }
                            let irq = devices.poll_irq(timer_mask);
                            self.set_irq_state(irq, devices.timer_ppi_enabled_mask());
                        }
                        ExitCmd::SysReg => {
                            let (reg, is_write, val, timer_mask) = {
                                let ps = self.priv_state();
                                (
                                    ps.exit_arg[0] as u16,
                                    ps.exit_arg[1] != 0,
                                    ps.exit_arg[2],
                                    ps.exit_arg[4],
                                )
                            };
                            let _ = devices.poll_irq(timer_mask);
                            if is_write {
                                devices.sysreg_write(reg, val);
                            } else {
                                let res = devices.sysreg_read(reg);
                                self.priv_state_mut().exit_res[0] = res;
                            }
                            let irq = devices.poll_irq(timer_mask);
                            self.set_irq_state(irq, devices.timer_ppi_enabled_mask());
                        }
                        ExitCmd::Hvc => {
                            let (imm, pc, timer_mask) = {
                                let ps = self.priv_state();
                                (ps.exit_arg[0] as u16, ps.exit_arg[1], ps.exit_arg[2])
                            };
                            let ctx = self.context_mut();
                            let stop = devices.hvc(imm, pc, ctx);
                            let irq = devices.poll_irq(timer_mask);
                            self.set_irq_state(irq, devices.timer_ppi_enabled_mask());
                            self.priv_state_mut().exit_res[0] = stop as u64;
                        }
                        ExitCmd::Smc => {
                            let (imm, pc) = {
                                let ps = self.priv_state();
                                (ps.exit_arg[0] as u16, ps.exit_arg[1])
                            };
                            let ctx = self.context_mut();
                            let stop = devices.smc(imm, pc, ctx);
                            self.priv_state_mut().exit_res[0] = stop as u64;
                        }
                        ExitCmd::Brk => {
                            let ps = self.priv_state();
                            return Ok(StopReason::Brk {
                                imm: ps.exit_arg[0] as u16,
                                pc: ps.exit_arg[1],
                            });
                        }
                        ExitCmd::Debug => {
                            let pc = self.priv_state().exit_arg[0];
                            return Ok(StopReason::Debug { pc });
                        }
                        ExitCmd::Wfi => {
                            let (wait_ns, timer_mask) = {
                                let ps = self.priv_state();
                                (ps.exit_arg[0], ps.exit_arg[2])
                            };
                            devices.on_wfi(wait_ns);
                            let irq = devices.poll_irq(timer_mask);
                            self.set_irq_state(irq, devices.timer_ppi_enabled_mask());
                        }
                        ExitCmd::TimerSync => {
                            let timer_mask = self.priv_state().exit_arg[2];
                            let irq = devices.poll_irq(timer_mask);
                            self.set_irq_state(irq, devices.timer_ppi_enabled_mask());
                        }
                        ExitCmd::TraceFlush => {
                            // SAFETY: `CTRL_OFF_PRIV` is owned by `self.ctrl_mem`, disjoint from `self.trace_log`.
                            let ps =
                                unsafe { &mut *(self.ctrl_mem.as_ptr().add(CTRL_OFF_PRIV).cast::<VcpuPrivState>()) };
                            while let Some(ev) = ps.trace.pop() {
                                self.trace_log.push(ev);
                            }
                        }
                        ExitCmd::Panic => {
                            let ps = self.priv_state();
                            let len = (ps.panic_len as usize).min(ps.panic_buf.len());
                            let msg = String::from_utf8_lossy(&ps.panic_buf[..len]).into_owned();
                            return Err(VmmError::StubPanic(msg));
                        }
                        ExitCmd::Stop | ExitCmd::Kick => return Ok(StopReason::Stop),
                        ExitCmd::Undeliverable => {
                            let ps = self.priv_state();
                            return Ok(StopReason::Undeliverable {
                                pc: ps.exit_arg[0],
                                esr: ps.exit_arg[1],
                                elr: ps.exit_arg[2],
                            });
                        }
                    }
                }
                other => return Err(VmmError::UnexpectedExit(other)),
            }
        }
    }
}

impl Drop for Machine {
    fn drop(&mut self) {
        let ps = self.priv_state();
        profile::finish_vm(&self.jit, &self.stats, (ps.block_map_hits, ps.block_map_misses));
    }
}

#[cfg(test)]
mod tests {
    use super::STUB_IMAGE;

    #[test]
    fn stub_image_is_elf64_x86_64() {
        assert!(STUB_IMAGE.len() > 64, "stub image is smaller than an ELF header");
        assert_eq!(&STUB_IMAGE[..4], b"\x7fELF", "magic");
        assert_eq!(STUB_IMAGE[4], 2, "EI_CLASS: ELFCLASS64");
        assert_eq!(STUB_IMAGE[5], 1, "EI_DATA: little-endian");
        let machine = u16::from_le_bytes([STUB_IMAGE[18], STUB_IMAGE[19]]);
        assert_eq!(machine, 62, "e_machine: EM_X86_64");
    }
}
