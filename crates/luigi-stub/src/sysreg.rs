//! arm64 exception entry/return, system registers (`MRS`/`MSR`/`MSR imm`), `SYS` (`TLBI`/`AT`/`DC`/`IC`),
//! and generic timer calculations.

use core::sync::atomic::Ordering;

use luigi_helpers::flags::{pack_nzcv, unpack_nzcv};
use luigi_mmu::debug::{is_point_register, step_active};
use luigi_mmu::el0::{DcOps, El0Access, el0_access, sysreg_trap_esr};
use luigi_mmu::proto::{
    CTX_OFF_SYS, ESR_UNDEF, ExitCmd, PSTATE_D, PSTATE_DAIF_MASK, PSTATE_EL0T, PSTATE_EL1H, PSTATE_EL1T, PSTATE_F,
    PSTATE_I, PSTATE_IL, PSTATE_M_AARCH32, PSTATE_M_MASK, PSTATE_NZCV_MASK, PSTATE_PAN, PSTATE_SS, PlainSysRegs,
    SHOOTDOWN_ALL, SHOOTDOWN_ASID, SHOOTDOWN_CODE, SHOOTDOWN_VA, TRACE_EXCEPTION, TRACE_SYSREG, TRACE_TLBI, TraceEvent,
    VcpuPrivState, sysreg,
};
use luigi_mmu::sys::{SysOp, TlbiScope, sys_op};
use luigi_mmu::views::pa_to_physmap;
use luigi_mmu::walk::{AccessCtx, AccessKind, AlignChecks, MmuConfig, SCTLR_M, SCTLR_SPAN, TCR_A1, par_el1, walk};

use crate::arch::{host_exit, rdtsc};
use crate::shadow::{self, PhysmapReader};

/// The `SPSR_EL1` bits that this CPU has in `PSTATE`.
const PSTATE_IMPLEMENTED: u64 = PSTATE_NZCV_MASK | PSTATE_PAN | PSTATE_IL | PSTATE_DAIF_MASK | PSTATE_M_MASK;

/// The system registers that translated code accesses itself.
#[inline]
pub fn plain(priv_state: &VcpuPrivState) -> &'static mut PlainSysRegs {
    // SAFETY: `ctx_va` points to the mapped `VcpuContext`, and no translated code runs at the same time.
    unsafe { &mut *((priv_state.ctx_va + CTX_OFF_SYS as u64) as *mut PlainSysRegs) }
}

/// Reads the current physical counter value derived from the host TSC.
#[inline]
pub fn read_cntpct(priv_state: &VcpuPrivState) -> u64 {
    let freq = priv_state.tsc_freq_hz;
    if freq == 0 {
        return rdtsc().wrapping_sub(priv_state.tsc_boot);
    }
    let delta = rdtsc().wrapping_sub(priv_state.tsc_boot) as u128;
    let cnt_freq = priv_state.cntfrq_el0 as u128;
    ((delta * cnt_freq) / freq as u128) as u64
}

#[inline]
pub fn read_cntvct(priv_state: &VcpuPrivState) -> u64 {
    read_cntpct(priv_state).wrapping_sub(priv_state.cntvoff_el2)
}

/// Bitmask of currently asserted timer PPIs: bit 0 = virtual (PPI 27), bit 1 = physical (PPI 30).
///
/// The dispatcher calls this before every block it enters, so it avoids the division of [`read_cntpct`]:
/// `floor(tsc * cntfrq / tsc_freq) >= cval` is the same as `tsc * cntfrq >= cval * tsc_freq`.
pub fn timer_ppi_mask(priv_state: &VcpuPrivState) -> u64 {
    let virt_on = (priv_state.cntv_ctl_el0 & 3) == 1;
    let phys_on = (priv_state.cntp_ctl_el0 & 3) == 1;
    if !virt_on && !phys_on {
        return 0;
    }
    let (count, scale) = match priv_state.tsc_freq_hz {
        0 => (1, 1),
        freq => (priv_state.cntfrq_el0 as u128, freq as u128),
    };
    let now = rdtsc().wrapping_sub(priv_state.tsc_boot) as u128 * count;
    let reached = |cval: u64| now >= cval as u128 * scale;
    let mut mask = 0u64;
    if virt_on {
        let due = if priv_state.cntvoff_el2 == 0 {
            reached(priv_state.cntv_cval_el0)
        } else {
            read_cntvct(priv_state) >= priv_state.cntv_cval_el0
        };
        mask |= due as u64;
    }
    if phys_on {
        mask |= (reached(priv_state.cntp_cval_el0) as u64) << 1;
    }
    mask
}

/// The pending interrupts as `(IRQ, FIQ)`, whether `PSTATE` masks them or not.
pub fn pending_interrupts(priv_state: &VcpuPrivState) -> (bool, bool) {
    let word = priv_state.irq_pending.load(Ordering::Acquire);
    let timer_en = ((word >> 8) & 3) as u64;
    let irq = (word & 1) != 0 || (timer_ppi_mask(priv_state) & timer_en) != 0;
    (irq, (word & 2) != 0)
}

/// Earliest remaining timer delay in nanoseconds (`u64::MAX` if no unmasked timer is armed).
pub fn next_timer_wait_ns(priv_state: &VcpuPrivState) -> u64 {
    let cnt_freq = priv_state.cntfrq_el0.max(1) as u128;
    let mut best = u64::MAX;
    if (priv_state.cntv_ctl_el0 & 1) != 0 && (priv_state.cntv_ctl_el0 & 2) == 0 {
        let now = read_cntvct(priv_state);
        if now >= priv_state.cntv_cval_el0 {
            return 0;
        }
        let ticks = (priv_state.cntv_cval_el0 - now) as u128;
        let ns = (ticks * 1_000_000_000) / cnt_freq;
        best = best.min(ns as u64);
    }
    if (priv_state.cntp_ctl_el0 & 1) != 0 && (priv_state.cntp_ctl_el0 & 2) == 0 {
        let now = read_cntpct(priv_state);
        if now >= priv_state.cntp_cval_el0 {
            return 0;
        }
        let ticks = (priv_state.cntp_cval_el0 - now) as u128;
        let ns = (ticks * 1_000_000_000) / cnt_freq;
        best = best.min(ns as u64);
    }
    best
}

/// Reads `ctx.flags` into `PSTATE_NZCV_MASK`.
pub fn sync_nzcv_from_ctx(priv_state: &mut VcpuPrivState) {
    // SAFETY: `ctx_va` points to the mapped `VcpuContext`.
    let packed = unsafe { ((priv_state.ctx_va + crate::CTX_FLAGS) as *const u16).read() };
    priv_state.pstate = (priv_state.pstate & !PSTATE_NZCV_MASK) | (u64::from(unpack_nzcv(packed)) << 28);
}

/// Copies `DAIF` to where translated code reads and writes it, with the bits that hold something back: `irq` or `fiq`
/// lines that are up, and whatever a debug feature may do when `PSTATE.D` is cleared.
pub fn sync_daif_to_ctx(priv_state: &VcpuPrivState, irq: bool, fiq: bool) {
    // A timer that the stub itself watches may expire at any time.
    let timers = priv_state.irq_pending.load(Ordering::Relaxed) >> 8 & 3 != 0;
    let debug = priv_state.debug_flags.load(Ordering::Relaxed) != 0;
    let sys = plain(priv_state);
    sys.daif = priv_state.pstate & PSTATE_DAIF_MASK;
    sys.waiting = 0;
    for (set, bit) in [(irq || timers, PSTATE_I), (fiq, PSTATE_F), (debug, PSTATE_D)] {
        if set {
            sys.waiting |= bit;
        }
    }
}

/// Copies back the `DAIF` that translated code left.
pub fn sync_daif_from_ctx(priv_state: &mut VcpuPrivState) {
    let daif = plain(priv_state).daif & PSTATE_DAIF_MASK;
    priv_state.pstate = (priv_state.pstate & !PSTATE_DAIF_MASK) | daif;
}

/// Writes `PSTATE_NZCV_MASK` to `ctx.flags`.
pub fn sync_nzcv_to_ctx(priv_state: &VcpuPrivState) {
    let nzcv = ((priv_state.pstate & PSTATE_NZCV_MASK) >> 28) as u8;
    // SAFETY: `ctx_va` points to the mapped `VcpuContext`.
    unsafe { ((priv_state.ctx_va + crate::CTX_FLAGS) as *mut u16).write(pack_nzcv(nzcv)) };
}

#[inline]
pub fn current_el(priv_state: &VcpuPrivState) -> u8 {
    if (priv_state.pstate & 0xC) == 0 { 0 } else { 1 }
}

/// Saves the live `ctx.regs[31]` into `sp_el0` or `sp_el1` according to `pstate`.
pub fn save_active_sp(priv_state: &mut VcpuPrivState) {
    let sp_ptr = (priv_state.ctx_va + 31 * 8) as *const u64;
    // SAFETY: `ctx_va` points to `VcpuContext`.
    let sp = unsafe { sp_ptr.read() };
    if (priv_state.pstate & PSTATE_M_MASK) == PSTATE_EL0T || (priv_state.pstate & 1) == 0 {
        plain(priv_state).sp_el0 = sp;
    } else {
        priv_state.sp_el1 = sp;
    }
}

/// Loads the active `sp_el0` or `sp_el1` into `ctx.regs[31]`.
pub fn load_active_sp(priv_state: &VcpuPrivState) {
    let sp = if (priv_state.pstate & PSTATE_M_MASK) == PSTATE_EL0T || (priv_state.pstate & 1) == 0 {
        plain(priv_state).sp_el0
    } else {
        priv_state.sp_el1
    };
    let sp_ptr = (priv_state.ctx_va + 31 * 8) as *mut u64;
    // SAFETY: `ctx_va` points to `VcpuContext`.
    unsafe { sp_ptr.write(sp) };
}

#[inline]
fn set_pc(priv_state: &VcpuPrivState, pc: u64) {
    let pc_ptr = (priv_state.ctx_va + 256) as *mut u64;
    // SAFETY: `ctx_va` points to `VcpuContext`.
    unsafe { pc_ptr.write(pc) };
}

/// Moves past an instruction that the stub completed.
#[inline]
fn advance(priv_state: &mut VcpuPrivState, pc: u64) {
    crate::debug::completed(priv_state);
    set_pc(priv_state, pc.wrapping_add(4));
}

#[inline]
fn sync_timer_to_host(priv_state: &mut VcpuPrivState) {
    priv_state.exit_arg[0] = next_timer_wait_ns(priv_state);
    priv_state.exit_arg[2] = timer_ppi_mask(priv_state);
    host_exit(priv_state, ExitCmd::TimerSync);
}

#[inline]
fn read_x(priv_state: &VcpuPrivState, rt: u8) -> u64 {
    if rt == 31 {
        return 0;
    }
    let ptr = (priv_state.ctx_va + (rt as u64) * 8) as *const u64;
    // SAFETY: `rt < 31`, inside `VcpuContext::regs`.
    unsafe { ptr.read() }
}

#[inline]
fn write_x(priv_state: &VcpuPrivState, rt: u8, val: u64) {
    if rt == 31 {
        return;
    }
    let ptr = (priv_state.ctx_va + (rt as u64) * 8) as *mut u64;
    // SAFETY: `rt < 31`, inside `VcpuContext::regs`.
    unsafe { ptr.write(val) };
}

#[inline]
fn clear_excl(priv_state: &VcpuPrivState) {
    let ptr = (priv_state.ctx_va + 840) as *mut u64;
    // SAFETY: `ctx_va + 840` is `ctx::EXCL_ADDR`.
    unsafe { ptr.write(u64::MAX) };
}

/// Takes an arm64 exception to `VBAR_EL1 + vec_offset`.
pub fn take_exception(priv_state: &mut VcpuPrivState, vec_offset: u64, esr: u64, ret_pc: u64) {
    sync_nzcv_from_ctx(priv_state);
    save_active_sp(priv_state);
    clear_excl(priv_state);

    plain(priv_state).spsr_el1 = priv_state.pstate;
    plain(priv_state).elr_el1 = ret_pc;
    plain(priv_state).esr_el1 = esr;

    let mut new_pstate = PSTATE_EL1H | PSTATE_DAIF_MASK;
    // ARMv8.1-PAN: set PAN on exception entry to EL1 when SCTLR_EL1.SPAN == 0.
    if (priv_state.sctlr_el1 & SCTLR_SPAN) == 0 {
        new_pstate |= PSTATE_PAN;
    } else {
        new_pstate |= priv_state.pstate & PSTATE_PAN;
    }
    priv_state.pstate = new_pstate;
    priv_state.active_el = 1;
    load_active_sp(priv_state);
    sync_nzcv_to_ctx(priv_state);
    let target = priv_state.vbar_el1.wrapping_add(vec_offset);
    set_pc(priv_state, target);

    priv_state.trace.push(TraceEvent {
        tsc: rdtsc(),
        kind: TRACE_EXCEPTION,
        extra: vec_offset as u32,
        a: esr,
        b: ret_pc,
    });
}

/// Takes an Instruction Abort at `pc`, or reports an exception whose handler vector is itself `pc`.
pub fn take_insn_abort(priv_state: &mut VcpuPrivState, pc: u64, el: u8, fsc: u64) {
    let ec: u64 = if el == 0 { 0x20 } else { 0x21 };
    let esr = (ec << 26) | (1 << 25) | (fsc & 0x3F);
    let off = sync_vec_offset(priv_state);
    if off == 0x200 && priv_state.vbar_el1.wrapping_add(off) == pc {
        // The original exception's vector fetch aborts to the same vector: report it before overwriting
        // `esr_el1`/`elr_el1` with this abort.
        let orig_esr = plain(priv_state).esr_el1;
        let orig_elr = plain(priv_state).elr_el1;
        let orig_pc = match (orig_esr >> 26) & 0x3F {
            0x15..=0x17 => orig_elr.wrapping_sub(4),
            _ => orig_elr,
        };
        priv_state.exit_arg[0] = orig_pc;
        priv_state.exit_arg[1] = orig_esr;
        priv_state.exit_arg[2] = orig_elr;
        host_exit(priv_state, ExitCmd::Undeliverable);
        return;
    }
    plain(priv_state).far_el1 = pc;
    take_exception(priv_state, off, esr, pc);
}

/// Takes a PC alignment fault for the misaligned `pc`.
pub fn take_pc_alignment(priv_state: &mut VcpuPrivState, pc: u64) {
    plain(priv_state).far_el1 = pc;
    let off = sync_vec_offset(priv_state);
    take_exception(priv_state, off, (0x22 << 26) | (1 << 25), pc);
}

/// Takes an Undefined Instruction exception on the instruction at `pc`.
pub fn take_undef(priv_state: &mut VcpuPrivState, pc: u64) {
    let off = sync_vec_offset(priv_state);
    take_exception(priv_state, off, ESR_UNDEF, pc);
}

/// Computes the vector offset for a synchronous exception or IRQ from the current EL.
pub fn sync_vec_offset(priv_state: &VcpuPrivState) -> u64 {
    match priv_state.pstate & PSTATE_M_MASK {
        PSTATE_EL0T => 0x400,
        PSTATE_EL1T => 0x000,
        _ => 0x200,
    }
}

pub fn irq_vec_offset(priv_state: &VcpuPrivState) -> u64 {
    sync_vec_offset(priv_state) + 0x080
}

/// Handles `ERET`.
pub fn handle_eret(priv_state: &mut VcpuPrivState, pc: u64) {
    if current_el(priv_state) == 0 {
        let esr = 1 << 25; // EC = 0 (Unknown / illegal from EL0), IL = 1
        take_exception(priv_state, 0x400, esr, pc);
        return;
    }
    // Software step: whether it was already active before the return.
    let oslk = priv_state.oslk != 0;
    let was_stepping = step_active(current_el(priv_state), priv_state.mdscr_el1, oslk, priv_state.pstate);
    save_active_sp(priv_state);
    clear_excl(priv_state);
    // An exception return is a `WFE` wake-up event.
    crate::ctx_write_u8(priv_state.ctx_va, crate::CTX_EVENT, 1);
    let old_pan = (priv_state.pstate & PSTATE_PAN) != 0;
    let spsr = plain(priv_state).spsr_el1;
    // M[4] selects AArch32, which does not exist here.
    priv_state.pstate = match spsr & (PSTATE_M_MASK | PSTATE_M_AARCH32) {
        PSTATE_EL0T | PSTATE_EL1T | PSTATE_EL1H => spsr & PSTATE_IMPLEMENTED,
        // An illegal return keeps the Exception level and stack pointer selection, and sets `PSTATE.IL`.
        _ => (priv_state.pstate & PSTATE_M_MASK) | (spsr & PSTATE_IMPLEMENTED & !PSTATE_M_MASK) | PSTATE_IL,
    };
    priv_state.active_el = current_el(priv_state);
    // `SPSR_EL1.SS` only counts when the return makes software step active.
    if !was_stepping
        && priv_state.pstate & PSTATE_IL == 0
        && step_active(priv_state.active_el, priv_state.mdscr_el1, oslk, priv_state.pstate)
    {
        priv_state.pstate |= spsr & PSTATE_SS;
        priv_state.stepped_load_excl = 0;
    }
    let new_pan = (priv_state.pstate & PSTATE_PAN) != 0;
    if old_pan != new_pan {
        // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
        let shadow = unsafe { shadow::get() };
        if shadow.ttbr1_el0_count > 0 {
            shadow.flush_kernel();
        }
    }
    load_active_sp(priv_state);
    sync_nzcv_to_ctx(priv_state);
    let target = plain(priv_state).elr_el1;
    set_pc(priv_state, target);
    // With `PSTATE.IL` set, the first instruction faults. Raising that here keeps the test off the dispatch path. A
    // misaligned PC has priority and `resolve_block` reports it. (A fetch abort on `target` should have priority too,
    // but is only seen if the handler returns there.)
    if priv_state.pstate & PSTATE_IL != 0 && target.is_multiple_of(4) {
        let off = sync_vec_offset(priv_state);
        take_exception(priv_state, off, (0x0E << 26) | (1 << 25), target);
    }
}

/// Checks an access to `reg` (see [`el0_access`]) from the current EL. If EL0 may not do it, takes the exception and
/// returns false.
fn check_access(priv_state: &mut VcpuPrivState, reg: u16, rt: u8, write: bool, pc: u64) -> bool {
    if current_el(priv_state) != 0 {
        return true;
    }
    let access = el0_access(
        reg,
        write,
        priv_state.sctlr_el1,
        priv_state.cntkctl_el1,
        priv_state.mdscr_el1,
    );
    match access {
        El0Access::Allowed => return true,
        El0Access::Trapped => {
            let off = sync_vec_offset(priv_state);
            take_exception(priv_state, off, sysreg_trap_esr(reg, rt, write), pc);
        }
        El0Access::Undefined => take_undef(priv_state, pc),
    }
    false
}

/// Forwards a system register access to the host. Returns the read value (0 for writes), or `None` if the host
/// refused the access and the exception it asked for was taken.
fn forward_sysreg(priv_state: &mut VcpuPrivState, reg: u16, rt: u8, write: Option<u64>, pc: u64) -> Option<u64> {
    priv_state.exit_arg[0] = reg as u64;
    priv_state.exit_arg[1] = write.is_some() as u64;
    priv_state.exit_arg[2] = write.unwrap_or(0);
    priv_state.exit_arg[3] = rt as u64;
    priv_state.exit_arg[4] = timer_ppi_mask(priv_state);
    priv_state.exit_res[0] = 0;
    priv_state.exit_res[1] = 0;
    host_exit(priv_state, ExitCmd::SysReg);
    let esr = priv_state.exit_res[1];
    if esr != 0 {
        let off = sync_vec_offset(priv_state);
        take_exception(priv_state, off, esr, pc);
        return None;
    }
    Some(priv_state.exit_res[0])
}

/// Handles `MRS Xt, sysreg` (non-NZCV).
pub fn handle_mrs(priv_state: &mut VcpuPrivState, pc: u64, imm: u32) {
    let reg = (imm >> 5) as u16;
    let rt = (imm & 0x1F) as u8;
    let el = current_el(priv_state);
    if !check_access(priv_state, reg, rt, false, pc) {
        return;
    }

    let val = if sysreg::is_icc(reg) {
        let Some(val) = forward_sysreg(priv_state, reg, rt, None, pc) else {
            return;
        };
        val
    } else {
        match reg {
            sysreg::MIDR_EL1 => priv_state.midr_el1,
            sysreg::MPIDR_EL1 => priv_state.mpidr_el1,
            sysreg::REVIDR_EL1 => 0,
            sysreg::ID_AA64PFR0_EL1 => sysreg::VAL_ID_AA64PFR0,
            sysreg::ID_AA64PFR1_EL1 => 0,
            sysreg::ID_AA64DFR0_EL1 => sysreg::VAL_ID_AA64DFR0,
            sysreg::ID_AA64DFR1_EL1 => 0,
            sysreg::ID_AA64ISAR0_EL1 => sysreg::VAL_ID_AA64ISAR0,
            sysreg::ID_AA64ISAR1_EL1 => sysreg::VAL_ID_AA64ISAR1,
            sysreg::ID_AA64MMFR0_EL1 => sysreg::VAL_ID_AA64MMFR0,
            sysreg::ID_AA64MMFR1_EL1 => sysreg::VAL_ID_AA64MMFR1,
            sysreg::ID_AA64MMFR2_EL1 => sysreg::VAL_ID_AA64MMFR2,
            sysreg::MVFR0_EL1 => sysreg::VAL_MVFR0,
            sysreg::MVFR1_EL1 => sysreg::VAL_MVFR1,
            sysreg::MVFR2_EL1 => sysreg::VAL_MVFR2,
            sysreg::CTR_EL0 => sysreg::VAL_CTR_EL0,
            sysreg::DCZID_EL0 => {
                let prohibited = !DcOps::new(priv_state.sctlr_el1, el).zva;
                sysreg::VAL_DCZID_EL0 | (prohibited as u64) << 4 // DZP
            }
            sysreg::CLIDR_EL1 | sysreg::CCSIDR_EL1 | sysreg::AIDR_EL1 => 0,
            sysreg::CSSELR_EL1 => priv_state.csselr_el1,
            sysreg::FPCR => {
                // SAFETY: `ctx_va + 832` is `ctx::FPCR`.
                unsafe { ((priv_state.ctx_va + 832) as *const u32).read() as u64 }
            }
            sysreg::FPSR => {
                // SAFETY: `ctx_va + 836` is `ctx::FPSR`.
                unsafe { ((priv_state.ctx_va + 836) as *const u32).read() as u64 }
            }
            // Assign unassigned EL1 ID registers (op0=3, op1=0, crn=0, crm=1..=7) to RAZ.
            r if ((r >> 14) & 3) == 3
                && ((r >> 11) & 7) == 0
                && ((r >> 7) & 0xF) == 0
                && (1..=7).contains(&((r >> 3) & 0xF)) =>
            {
                0
            }

            sysreg::SCTLR_EL1 => priv_state.sctlr_el1,
            sysreg::ACTLR_EL1 => 0,
            sysreg::CPACR_EL1 => priv_state.cpacr_el1,
            sysreg::TTBR0_EL1 => priv_state.ttbr0_el1,
            sysreg::TTBR1_EL1 => priv_state.ttbr1_el1,
            sysreg::TCR_EL1 => priv_state.tcr_el1,
            sysreg::MAIR_EL1 => priv_state.mair_el1,
            sysreg::AMAIR_EL1 => priv_state.amair_el1,
            sysreg::AFSR0_EL1 => priv_state.afsr0_el1,
            sysreg::AFSR1_EL1 => priv_state.afsr1_el1,
            sysreg::ESR_EL1 => plain(priv_state).esr_el1,
            sysreg::FAR_EL1 => plain(priv_state).far_el1,
            sysreg::PAR_EL1 => priv_state.par_el1,
            sysreg::VBAR_EL1 => priv_state.vbar_el1,
            sysreg::CONTEXTIDR_EL1 => priv_state.contextidr_el1,
            // Bit 8 (`A`): no SError is ever pending.
            sysreg::ISR_EL1 => {
                let (irq, fiq) = pending_interrupts(priv_state);
                (irq as u64) << 7 | (fiq as u64) << 6
            }
            // EL1 is the highest Exception level, so this exists. The stub is not told the reset address.
            sysreg::RVBAR_EL1 => 0,
            sysreg::TPIDR_EL0 => plain(priv_state).tpidr_el0,
            sysreg::TPIDRRO_EL0 => plain(priv_state).tpidrro_el0,
            sysreg::TPIDR_EL1 => plain(priv_state).tpidr_el1,

            // While `SP_EL0` is the stack pointer in use, it is UNDEFINED as a system register.
            sysreg::SP_EL0 if (priv_state.pstate & 1) != 0 => plain(priv_state).sp_el0,
            sysreg::SPSEL => priv_state.pstate & 1,
            sysreg::CURRENT_EL => (el as u64) << 2,
            sysreg::PAN => priv_state.pstate & PSTATE_PAN,
            sysreg::SPSR_EL1 => plain(priv_state).spsr_el1,
            sysreg::ELR_EL1 => plain(priv_state).elr_el1,
            sysreg::DAIF => priv_state.pstate & PSTATE_DAIF_MASK,

            sysreg::CNTFRQ_EL0 => priv_state.cntfrq_el0,
            sysreg::CNTPCT_EL0 => read_cntpct(priv_state),
            sysreg::CNTVCT_EL0 => read_cntvct(priv_state),
            sysreg::CNTKCTL_EL1 => priv_state.cntkctl_el1,
            sysreg::CNTV_CTL_EL0 => {
                let istatus =
                    if (priv_state.cntv_ctl_el0 & 1) != 0 && read_cntvct(priv_state) >= priv_state.cntv_cval_el0 {
                        4
                    } else {
                        0
                    };
                (priv_state.cntv_ctl_el0 & 3) | istatus
            }
            sysreg::CNTV_CVAL_EL0 => priv_state.cntv_cval_el0,
            sysreg::CNTV_TVAL_EL0 => {
                priv_state.cntv_cval_el0.wrapping_sub(read_cntvct(priv_state)) as i32 as i64 as u64
            }
            sysreg::CNTP_CTL_EL0 => {
                let istatus =
                    if (priv_state.cntp_ctl_el0 & 1) != 0 && read_cntpct(priv_state) >= priv_state.cntp_cval_el0 {
                        4
                    } else {
                        0
                    };
                (priv_state.cntp_ctl_el0 & 3) | istatus
            }
            sysreg::CNTP_CVAL_EL0 => priv_state.cntp_cval_el0,
            sysreg::CNTP_TVAL_EL0 => {
                priv_state.cntp_cval_el0.wrapping_sub(read_cntpct(priv_state)) as i32 as i64 as u64
            }
            sysreg::OSLSR_EL1 => 0x8 | ((priv_state.oslk as u64 & 1) << 1),
            sysreg::MDSCR_EL1 => priv_state.mdscr_el1,
            sysreg::OSDLR_EL1 => 0,
            // There is no external debugger, so the Debug Comms Channel never holds data.
            sysreg::MDCCSR_EL0 | sysreg::DBGDTR_EL0 | sysreg::DBGDTRRX_EL0 => 0,
            r if is_point_register(r) => {
                let Some((val, _)) = priv_state.debug_regs.register(r) else {
                    take_undef(priv_state, pc);
                    return;
                };
                *val
            }
            // Other debug registers (op0=2, op1=0) RAZ at EL1. There is no PMU, so its registers are UNDEFINED.
            r if ((r >> 14) & 3) == 2 && ((r >> 11) & 7) == 0 => 0,
            _ => {
                priv_state.trace.push(TraceEvent {
                    tsc: rdtsc(),
                    kind: TRACE_SYSREG,
                    extra: reg as u32,
                    a: 0,
                    b: pc,
                });
                take_undef(priv_state, pc);
                return;
            }
        }
    };

    write_x(priv_state, rt, val);
    advance(priv_state, pc);
}

/// Changes a register that software step, the breakpoints or the watchpoints depend on.
fn write_debug(priv_state: &mut VcpuPrivState, write: impl FnOnce(&mut VcpuPrivState)) {
    let old = priv_state.active_debug();
    write(priv_state);
    priv_state.update_debug_flags();
    let new = priv_state.active_debug();
    if old.watchpoints != new.watchpoints {
        // Watched pages must lose their mappings. This drops the translations too.
        // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
        unsafe { shadow::get() }.flush_everything(priv_state);
    } else if old.breakpoints != new.breakpoints {
        // Chains and lookup entries must not lead into a page with a breakpoint.
        // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
        unsafe { shadow::get() }.flush_code();
    }
}

/// Handles `MSR sysreg, Xt` (non-NZCV).
pub fn handle_msr(priv_state: &mut VcpuPrivState, pc: u64, imm: u32) {
    let reg = (imm >> 5) as u16;
    let rt = (imm & 0x1F) as u8;
    if !check_access(priv_state, reg, rt, true, pc) {
        return;
    }

    let val = read_x(priv_state, rt);
    if sysreg::is_icc(reg) {
        if forward_sysreg(priv_state, reg, rt, Some(val), pc).is_some() {
            advance(priv_state, pc);
        }
        return;
    }

    match reg {
        sysreg::SCTLR_EL1 => {
            let old_m = (priv_state.sctlr_el1 & SCTLR_M) != 0;
            let old_wxn = (priv_state.sctlr_el1 & (1 << 19)) != 0;
            let old_dc = DcOps::new(priv_state.sctlr_el1, 0);
            let checks = |sctlr| [AlignChecks::new(sctlr, 0), AlignChecks::new(sctlr, 1)];
            let old_checks = checks(priv_state.sctlr_el1);
            priv_state.sctlr_el1 = val;
            let new_m = (val & SCTLR_M) != 0;
            let new_wxn = (val & (1 << 19)) != 0;
            priv_state.active_mmu = new_m as u8;
            if old_m != new_m || old_wxn != new_wxn {
                // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
                let shadow = unsafe { shadow::get() };
                shadow.flush_everything(priv_state);
            } else if old_dc != DcOps::new(val, 0) || old_checks != checks(val) {
                // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
                unsafe { shadow::get() }.flush_code();
            }
        }
        sysreg::CPACR_EL1 => {
            let old_fpen = (priv_state.cpacr_el1 >> 20) & 3;
            priv_state.cpacr_el1 = val;
            let new_fpen = (val >> 20) & 3;
            if old_fpen != new_fpen {
                // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
                let shadow = unsafe { shadow::get() };
                shadow.flush_code();
            }
        }
        sysreg::FPCR => {
            let masked = (val as u32) & 0x07C8_0000;
            // SAFETY: `ctx_va + 832` is `ctx::FPCR`.
            unsafe { ((priv_state.ctx_va + 832) as *mut u32).write(masked) };
        }
        sysreg::FPSR => {
            let masked = (val as u32) & 0x0800_009F;
            // SAFETY: `ctx_va + 836` is `ctx::FPSR`.
            unsafe { ((priv_state.ctx_va + 836) as *mut u32).write(masked) };
        }
        sysreg::TTBR0_EL1 => {
            let old = priv_state.ttbr0_el1;
            priv_state.ttbr0_el1 = val;
            if old != val {
                // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
                unsafe { shadow::get() }.leave_user_space(priv_state);
            }
        }
        sysreg::TTBR1_EL1 => {
            let old = priv_state.ttbr1_el1;
            priv_state.ttbr1_el1 = val;
            if old != val {
                // Compare the base (bits 47:1), ignoring the ASID field (bits 63:48) and the CnP bit (bit 0).
                let old_base = old & 0x0000_FFFF_FFFF_FFFE;
                let new_base = val & 0x0000_FFFF_FFFF_FFFE;
                // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
                let shadow = unsafe { shadow::get() };
                if old_base != new_base {
                    shadow::clear_soft_tlb(priv_state.soft_tlb_va);
                    shadow.flush_kernel();
                    shadow.flush_code();
                }
                if (priv_state.tcr_el1 & TCR_A1) != 0 && ((old ^ val) >> 48) != 0 {
                    // Linux writes TTBR1 on every context switch just to change the ASID when TCR_EL1.A1=1;
                    // treat an ASID-only change like a TTBR0 change.
                    shadow.leave_user_space(priv_state);
                }
            }
        }
        sysreg::TCR_EL1 => {
            priv_state.tcr_el1 = val;
            // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
            let shadow = unsafe { shadow::get() };
            shadow.flush_everything(priv_state);
        }
        sysreg::MAIR_EL1 => priv_state.mair_el1 = val,
        sysreg::AMAIR_EL1 => priv_state.amair_el1 = val,
        sysreg::AFSR0_EL1 => priv_state.afsr0_el1 = val,
        sysreg::AFSR1_EL1 => priv_state.afsr1_el1 = val,
        sysreg::ESR_EL1 => plain(priv_state).esr_el1 = val,
        sysreg::FAR_EL1 => plain(priv_state).far_el1 = val,
        sysreg::PAR_EL1 => priv_state.par_el1 = val,
        sysreg::VBAR_EL1 => priv_state.vbar_el1 = val & !0x7FF,
        sysreg::CONTEXTIDR_EL1 => priv_state.contextidr_el1 = val,
        sysreg::CSSELR_EL1 => priv_state.csselr_el1 = val,
        sysreg::TPIDR_EL0 => plain(priv_state).tpidr_el0 = val,
        sysreg::TPIDRRO_EL0 => plain(priv_state).tpidrro_el0 = val,
        sysreg::TPIDR_EL1 => plain(priv_state).tpidr_el1 = val,
        sysreg::SP_EL0 if (priv_state.pstate & 1) != 0 => plain(priv_state).sp_el0 = val,
        sysreg::SPSEL => {
            save_active_sp(priv_state);
            priv_state.pstate = (priv_state.pstate & !1) | (val & 1);
            load_active_sp(priv_state);
        }
        sysreg::PAN => {
            let old_pan = (priv_state.pstate & PSTATE_PAN) != 0;
            let new_pan = (val & PSTATE_PAN) != 0;
            priv_state.pstate = (priv_state.pstate & !PSTATE_PAN) | (val & PSTATE_PAN);
            if old_pan != new_pan {
                // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
                let shadow = unsafe { shadow::get() };
                if shadow.ttbr1_el0_count > 0 {
                    shadow.flush_kernel();
                }
            }
        }
        sysreg::SPSR_EL1 => plain(priv_state).spsr_el1 = val,
        sysreg::ELR_EL1 => plain(priv_state).elr_el1 = val,
        sysreg::DAIF => priv_state.pstate = (priv_state.pstate & !PSTATE_DAIF_MASK) | (val & PSTATE_DAIF_MASK),
        sysreg::CNTKCTL_EL1 => priv_state.cntkctl_el1 = val,
        sysreg::CNTV_CTL_EL0 => {
            priv_state.cntv_ctl_el0 = val & 3;
            sync_timer_to_host(priv_state);
        }
        sysreg::CNTV_CVAL_EL0 => {
            priv_state.cntv_cval_el0 = val;
            sync_timer_to_host(priv_state);
        }
        sysreg::CNTV_TVAL_EL0 => {
            let tval = val as i32 as i64;
            priv_state.cntv_cval_el0 = read_cntvct(priv_state).wrapping_add(tval as u64);
            sync_timer_to_host(priv_state);
        }
        sysreg::CNTP_CTL_EL0 => {
            priv_state.cntp_ctl_el0 = val & 3;
            sync_timer_to_host(priv_state);
        }
        sysreg::CNTP_CVAL_EL0 => {
            priv_state.cntp_cval_el0 = val;
            sync_timer_to_host(priv_state);
        }
        sysreg::CNTP_TVAL_EL0 => {
            let tval = val as i32 as i64;
            priv_state.cntp_cval_el0 = read_cntpct(priv_state).wrapping_add(tval as u64);
            sync_timer_to_host(priv_state);
        }
        sysreg::OSLAR_EL1 => write_debug(priv_state, |ps| ps.oslk = (val & 1) as u32),
        sysreg::MDSCR_EL1 => write_debug(priv_state, |ps| ps.mdscr_el1 = val),
        sysreg::ACTLR_EL1 => {}
        sysreg::DBGDTR_EL0 | sysreg::DBGDTRRX_EL0 => {}
        r if is_point_register(r) => {
            if priv_state.debug_regs.register(r).is_none() {
                take_undef(priv_state, pc);
                return;
            }
            write_debug(priv_state, |ps| {
                if let Some((reg, mask)) = ps.debug_regs.register(r) {
                    *reg = val & mask;
                }
            });
        }
        r if ((r >> 14) & 3) == 2 && ((r >> 11) & 7) == 0 => {}
        _ => {
            take_undef(priv_state, pc);
            return;
        }
    }
    advance(priv_state, pc);
}

/// Handles `MSR (immediate)` (`SPSel`, `DAIFSet`, `DAIFClr`, `PAN`).
pub fn handle_msr_imm(priv_state: &mut VcpuPrivState, pc: u64, imm: u32) {
    let op1 = (imm >> 7) & 7;
    let crm = (imm >> 3) & 0xF;
    let op2 = imm & 7;
    let reg = sysreg::enc(0, op1 as u16, 4, crm as u16, op2 as u16);
    if !check_access(priv_state, reg, 31, true, pc) {
        return;
    }

    match (op1, op2) {
        (0, 5) => {
            // SPSel
            save_active_sp(priv_state);
            priv_state.pstate = (priv_state.pstate & !1) | (crm as u64 & 1);
            load_active_sp(priv_state);
        }
        (0, 4) => {
            // PAN
            let old_pan = (priv_state.pstate & PSTATE_PAN) != 0;
            let new_pan = (crm & 1) != 0;
            if new_pan {
                priv_state.pstate |= PSTATE_PAN;
            } else {
                priv_state.pstate &= !PSTATE_PAN;
            }
            if old_pan != new_pan {
                // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
                let shadow = unsafe { shadow::get() };
                if shadow.ttbr1_el0_count > 0 {
                    shadow.flush_kernel();
                }
            }
        }
        (3, 6) => {
            // DAIFSet
            let mut bits = 0u64;
            if (crm & 8) != 0 {
                bits |= PSTATE_D;
            }
            if (crm & 4) != 0 {
                bits |= 1 << 8; // A
            }
            if (crm & 2) != 0 {
                bits |= PSTATE_I;
            }
            if (crm & 1) != 0 {
                bits |= PSTATE_F;
            }
            priv_state.pstate |= bits;
        }
        (3, 7) => {
            // DAIFClr
            let mut bits = 0u64;
            if (crm & 8) != 0 {
                bits |= PSTATE_D;
            }
            if (crm & 4) != 0 {
                bits |= 1 << 8; // A
            }
            if (crm & 2) != 0 {
                bits |= PSTATE_I;
            }
            if (crm & 1) != 0 {
                bits |= PSTATE_F;
            }
            priv_state.pstate &= !bits;
        }
        _ => {
            take_undef(priv_state, pc);
            return;
        }
    }
    advance(priv_state, pc);
}

/// Handles `SYS` / `SYSL`: `TLBI`, `AT`, `DC`, `IC`.
pub fn handle_sys(priv_state: &mut VcpuPrivState, pc: u64, imm: u32) {
    let l = ((imm >> 19) & 1) != 0;
    let op1 = ((imm >> 16) & 7) as u8;
    let crn = ((imm >> 12) & 0xF) as u8;
    let crm = ((imm >> 8) & 0xF) as u8;
    let op2 = ((imm >> 5) & 7) as u8;
    let rt = (imm & 0x1F) as u8;
    let el = current_el(priv_state);
    let val = read_x(priv_state, rt);

    let reg = sysreg::enc(1, op1 as u16, crn as u16, crm as u16, op2 as u16);
    if !check_access(priv_state, reg, rt, !l, pc) {
        return;
    }
    // No `SYSL` instruction exists.
    let Some(op) = sys_op(op1, crn, crm, op2).filter(|_| !l) else {
        take_undef(priv_state, pc);
        return;
    };

    match op {
        SysOp::Tlbi { broadcast, scope } => {
            // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
            let shadow = unsafe { shadow::get() };
            let (kind, arg) = match scope {
                TlbiScope::Asid => {
                    let asid = ((val >> 48) & 0xFF) as u8;
                    shadow.leave_user_space(priv_state);
                    shadow.flush_asid(asid);
                    (SHOOTDOWN_ASID, asid as u64)
                }
                // Bits 43:0 hold VA[55:12].
                TlbiScope::Va => {
                    let va = ((val << 20) as i64 >> 8) as u64;
                    shadow.flush_va(priv_state, va);
                    (SHOOTDOWN_VA, va)
                }
                TlbiScope::All => {
                    shadow.flush_everything(priv_state);
                    (SHOOTDOWN_ALL, 0)
                }
            };
            if broadcast {
                crate::shootdown::post(priv_state, kind, arg);
            }
            priv_state.trace.push(TraceEvent {
                tsc: rdtsc(),
                kind: TRACE_TLBI,
                extra: (crm as u32) << 8 | op2 as u32,
                a: val,
                b: pc,
            });
        }
        SysOp::At { el0, write } => {
            let cfg = MmuConfig {
                sctlr: priv_state.sctlr_el1,
                tcr: priv_state.tcr_el1,
                ttbr0: priv_state.ttbr0_el1,
                ttbr1: priv_state.ttbr1_el1,
                mair: priv_state.mair_el1,
            };
            let pan = !el0 && (priv_state.pstate & PSTATE_PAN) != 0;
            let ctx = AccessCtx {
                el: if el0 { 0 } else { 1 },
                unpriv: el0,
                pan,
                kind: if write { AccessKind::Write } else { AccessKind::Read },
            };
            let res = {
                let reader = PhysmapReader { priv_state };
                walk(&cfg, val, ctx, &reader)
            };
            priv_state.par_el1 = par_el1(res);
        }
        SysOp::IcAll | SysOp::IcIvau => {
            let mut is_all = op == SysOp::IcAll;
            let mut target_pa = val;
            if !is_all {
                let cfg = MmuConfig {
                    sctlr: priv_state.sctlr_el1,
                    tcr: priv_state.tcr_el1,
                    ttbr0: priv_state.ttbr0_el1,
                    ttbr1: priv_state.ttbr1_el1,
                    mair: priv_state.mair_el1,
                };
                if cfg.mmu_enabled() {
                    let ctx = AccessCtx {
                        el,
                        unpriv: false,
                        pan: false,
                        kind: AccessKind::Read,
                    };
                    let reader = PhysmapReader { priv_state };
                    match walk(&cfg, val, ctx, &reader) {
                        Ok(w) => target_pa = w.pa,
                        Err(_) => is_all = true,
                    }
                }
            }
            priv_state.exit_arg[0] = is_all as u64;
            priv_state.exit_arg[1] = target_pa;
            host_exit(priv_state, ExitCmd::Invalidate);
            // Another vCPU may have dropped this code a moment ago and not have told the others yet. Then this `IC` found
            // nothing to drop, but its `DSB` must cover the drop all the same.
            if crate::shootdown::code_dropped() || priv_state.exit_res[0] != 0 {
                // Chains and lookups may still lead to the dropped translations.
                // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
                unsafe { shadow::get() }.flush_code();
                crate::shootdown::post(priv_state, SHOOTDOWN_CODE, 0);
            }
            crate::shootdown::require_dsb_wait(priv_state);
        }
        SysOp::DcZva => {
            let line_va = val & !63;
            let cfg = MmuConfig {
                sctlr: priv_state.sctlr_el1,
                tcr: priv_state.tcr_el1,
                ttbr0: priv_state.ttbr0_el1,
                ttbr1: priv_state.ttbr1_el1,
                mair: priv_state.mair_el1,
            };
            let ctx = AccessCtx {
                el,
                unpriv: false,
                pan: (priv_state.pstate & PSTATE_PAN) != 0,
                kind: AccessKind::Write,
            };
            let res = {
                let reader = PhysmapReader { priv_state };
                walk(&cfg, line_va, ctx, &reader)
            };
            match res {
                // The PC stays: the dispatcher exits for the host's debugger.
                Ok(_) if crate::debug::host_watch_hit(priv_state, line_va, 64, false, true) => return,
                Ok(_) if crate::debug::watch_hit(priv_state, el, line_va, 64, false, true) => {
                    let esr = crate::debug::watch_esr(priv_state, true);
                    plain(priv_state).far_el1 = line_va;
                    take_exception(priv_state, sync_vec_offset(priv_state), esr, pc);
                    return;
                }
                Ok(w) if priv_state.is_ram(w.pa, 64) => {
                    // SAFETY: `is_ram` confirmed 64 bytes of guest RAM are mapped at `pa_to_physmap(w.pa)`.
                    unsafe { core::ptr::write_bytes(pa_to_physmap(w.pa) as *mut u8, 0, 64) };
                }
                Err(f) => {
                    let ec: u64 = if el == 0 { 0x24 } else { 0x25 };
                    let esr = (ec << 26) | (1 << 25) | (1 << 6) | (f.fsc() as u64);
                    plain(priv_state).far_el1 = line_va;
                    take_exception(priv_state, sync_vec_offset(priv_state), esr, pc);
                    return;
                }
                _ => {}
            }
        }
        // No-ops under host coherency.
        SysOp::DcClean | SysOp::DcPrivileged => {}
    }
    advance(priv_state, pc);
}
