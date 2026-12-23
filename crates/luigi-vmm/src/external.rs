//! Single-vCPU wrapper around the shared external VM, kept for existing callers and tests.

use crate::VmmError;
use crate::shared::{ExternalConfig, ExternalVcpu, ExternalVm, KickHandle, VcpuState, VmmExit};

/// A single-vCPU KVM-hosted Luigi VM driven by an external VMM via dynamic memory maps and pull-style exits.
pub struct ExternalMachine {
    vm: ExternalVm,
    vcpu: ExternalVcpu,
}

impl ExternalMachine {
    pub fn new(config: ExternalConfig) -> Result<ExternalMachine, VmmError> {
        if config.max_vcpus != 1 {
            return Err(VmmError::Invalid(format!(
                "ExternalMachine is a single-vCPU wrapper, not max_vcpus={}",
                config.max_vcpus
            )));
        }
        let vm = ExternalVm::new(config)?;
        let vcpu = vm.create_vcpu(0)?;
        Ok(ExternalMachine { vm, vcpu })
    }

    /// Returns `true` if the vCPU is running with `CR4.PCIDE` enabled.
    pub fn has_pcid(&self) -> bool {
        self.vcpu.has_pcid()
    }

    pub fn kick_handle(&self) -> KickHandle {
        self.vcpu.kick_handle()
    }

    pub fn timer_state(&self) -> (u64, u64) {
        self.vcpu.timer_state()
    }

    pub fn timer_ppi_mask(&self) -> u64 {
        self.vcpu.timer_ppi_mask()
    }

    pub fn current_cntpct(&self) -> u64 {
        self.vcpu.current_cntpct()
    }

    /// Freezes or resumes the guest counter (`CNTPCT_EL0`/`CNTVCT_EL0`), so that guest time does not advance while
    /// the VMM has the machine paused. Must not be called while the vCPU runs. Repeated calls have no effect.
    pub fn set_clock_running(&mut self, running: bool) {
        self.vm.set_clock_running(running);
    }

    pub fn context(&self) -> &luigi_jit::Context {
        self.vcpu.context()
    }

    pub fn context_mut(&mut self) -> &mut luigi_jit::Context {
        self.vcpu.context_mut()
    }

    pub fn priv_state(&self) -> &luigi_mmu::proto::VcpuPrivState {
        self.vcpu.priv_state()
    }

    pub fn priv_state_mut(&mut self) -> &mut luigi_mmu::proto::VcpuPrivState {
        self.vcpu.priv_state_mut()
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
        // SAFETY: the caller's guarantee is forwarded unchanged.
        unsafe { self.vm.map_memory(guest_pa, host_va, size, readonly) }
    }

    /// Unmaps a previously mapped guest physical memory region.
    pub fn unmap_memory(&mut self, guest_pa: u64, size: u64) -> Result<(), VmmError> {
        self.vm.unmap_memory(guest_pa, size)
    }

    /// Starts or stops tracking guest writes to the mapped region `[guest_pa, guest_pa + size)`.
    pub fn set_dirty_log(&mut self, guest_pa: u64, size: u64, enable: bool) -> Result<(), VmmError> {
        self.vm.set_dirty_log(guest_pa, size, enable)
    }

    /// Fetches and clears the dirty bitmap (one bit per 4 KiB page, little-endian `u64` words) of the mapped region
    /// `[guest_pa, guest_pa + size)`. Dirty logging must be enabled for it.
    pub fn get_dirty_log(&mut self, guest_pa: u64, size: u64, bitmap: &mut [u64]) -> Result<(), VmmError> {
        self.vm.get_dirty_log(guest_pa, size, bitmap)
    }

    pub fn set_irq_lines(&self, irq: bool, fiq: bool, timer_en_mask: u64) {
        self.vcpu.set_irq_lines(irq, fiq, timer_en_mask);
    }

    pub fn get_vcpu_state(&self) -> VcpuState {
        self.vcpu.get_vcpu_state()
    }

    pub fn set_vcpu_state(&mut self, state: &VcpuState) {
        self.vcpu.set_vcpu_state(state);
    }

    pub fn reset_vcpu(&mut self) -> Result<(), VmmError> {
        self.vcpu.reset_vcpu()
    }

    /// Provides the host's response value for the last exit (MMIO read, sysreg read, or PSCI stop flag).
    pub fn complete_exit(&mut self, value: u64) {
        self.vcpu.complete_exit(value);
    }

    /// Refuses the last exit instead of completing it, so that the guest takes an exception on that instruction.
    pub fn fail_exit(&mut self, esr: u64) -> Result<(), VmmError> {
        self.vcpu.fail_exit(esr)
    }

    /// Runs the vCPU until an external exit event occurs (handling `Translate`, `Invalidate`, and `TraceFlush`
    /// internally).
    pub fn run_until_exit(&mut self) -> Result<VmmExit, VmmError> {
        self.vcpu.run_until_exit()
    }
}
