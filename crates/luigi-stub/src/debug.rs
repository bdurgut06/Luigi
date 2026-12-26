//! Self-hosted debug: the Software Step, Breakpoint and Watchpoint exceptions.
//!
//! All of it is behind `VcpuPrivState::debug_flags`, which the dispatch loop tests once per iteration.

use luigi_mmu::debug::{DBG_GUEST_STEP, DBG_HOST_STEP, dbg_breakpoints, dbg_watchpoints, step_active, unmasked};
use luigi_mmu::proto::{DEBUG_STOP_BREAKPOINT, DEBUG_STOP_WATCHPOINT, DebugStop, ExitCmd, PSTATE_SS, VcpuPrivState};
use luigi_mmu::walk::{AccessCtx, AccessKind, MmuConfig, walk};

use crate::shadow::PhysmapReader;
use crate::sysreg;

/// `IFSC`/`DFSC` of a debug exception.
const FSC_DEBUG: u64 = 0x22;

/// Takes a synchronous debug exception. `ec_lower` is the class from EL0; the one from EL1 is the next.
fn take(ps: &mut VcpuPrivState, ec_lower: u64, iss: u64, ret_pc: u64) {
    let ec = ec_lower + sysreg::current_el(ps) as u64;
    let off = sysreg::sync_vec_offset(ps);
    sysreg::take_exception(ps, off, (ec << 26) | (1 << 25) | iss, ret_pc);
}

fn guest_step_active(ps: &VcpuPrivState, flags: u32) -> bool {
    flags & DBG_GUEST_STEP != 0 && step_active(sysreg::current_el(ps), ps.mdscr_el1, ps.oslk != 0, ps.pstate)
}

/// Takes the Software Step exception if one is pending (active-pending state). It has priority over interrupts.
pub fn take_pending_step(ps: &mut VcpuPrivState, flags: u32, pc: u64) -> bool {
    if !guest_step_active(ps, flags) || ps.pstate & PSTATE_SS != 0 {
        return false;
    }
    // `ISV` is set, so `EX` (bit 6) tells whether the stepped instruction was a load-exclusive.
    let iss = (1 << 24) | ((ps.stepped_load_excl as u64) << 6) | FSC_DEBUG;
    take(ps, 0x32, iss, pc);
    true
}

/// Whether the vCPU must run only the instruction at `pc`: the host or the guest steps, or the page holds a breakpoint,
/// which is compared before each of its instructions.
pub fn one_instruction(ps: &VcpuPrivState, flags: u32, el: u8, pc: u64) -> bool {
    flags & DBG_HOST_STEP != 0
        || guest_step_active(ps, flags)
        || (flags & dbg_breakpoints(el) != 0
            && (ps.active_debug().breakpoint_in_page(el, pc) || ps.host_debug.breakpoint_in_page(pc)))
}

/// Stops for the host if one of its breakpoints is at `pc`. Not while it single-steps: then it wants that instruction
/// to run.
pub fn host_breakpoint(ps: &mut VcpuPrivState, flags: u32, pc: u64) -> bool {
    if flags & DBG_HOST_STEP != 0 || !ps.host_debug.breakpoint_at(pc) {
        return false;
    }
    ps.debug_stop = DebugStop {
        kind: DEBUG_STOP_BREAKPOINT,
        ..DebugStop::default()
    };
    true
}

/// Records the stop if the access hits a watchpoint of the host. The access must not happen then, and the dispatcher
/// has to exit ([`report_stop`]) before the instruction runs again.
pub fn host_watch_hit(ps: &mut VcpuPrivState, va: u64, size: u64, load: bool, store: bool) -> bool {
    let Some(w) = ps.host_debug.watchpoint_hit(va, size, load, store) else {
        return false;
    };
    // The debugger looks the address up in its watched ranges, and the access may start below this one.
    let addr = if (va.wrapping_sub(w.start) & 0x00FF_FFFF_FFFF_FFFF) < w.len {
        va
    } else {
        w.start
    };
    ps.debug_stop = DebugStop {
        kind: DEBUG_STOP_WATCHPOINT,
        lsc: w.lsc,
        is_store: store as u8,
        _pad: [0; 2],
        addr,
        watch_start: w.start,
    };
    true
}

/// Exits to the host: a single step, breakpoint or watchpoint of its debugger.
pub fn report_stop(ps: &mut VcpuPrivState, pc: u64) {
    let stop = core::mem::take(&mut ps.debug_stop);
    ps.exit_arg[0] = pc;
    ps.exit_arg[1] = stop.kind as u64;
    ps.exit_arg[2] = stop.addr;
    ps.exit_arg[3] = stop.watch_start;
    ps.exit_arg[4] = stop.lsc as u64;
    ps.exit_arg[5] = stop.is_store as u64;
    crate::arch::host_exit(ps, ExitCmd::Debug);
}

/// Takes the Breakpoint exception if an enabled breakpoint matches `pc`, before the instruction there runs.
pub fn take_breakpoint(ps: &mut VcpuPrivState, flags: u32, el: u8, pc: u64) -> bool {
    if flags & dbg_breakpoints(el) == 0 || !unmasked(el, ps.pstate) || !ps.active_debug().breakpoint_at(el, pc) {
        return false;
    }
    take(ps, 0x30, FSC_DEBUG, pc);
    true
}

/// Notes what the Software Step exception has to report about the instruction at `pc`, which is about to be stepped.
pub fn before_step(ps: &mut VcpuPrivState, flags: u32, el: u8, pc: u64) {
    if guest_step_active(ps, flags) {
        ps.stepped_load_excl = read_insn(ps, el, pc).is_some_and(is_load_exclusive) as u8;
    }
}

/// The instruction that software step ran has completed: the next state is active-pending.
pub fn completed(ps: &mut VcpuPrivState) {
    ps.pstate &= !PSTATE_SS;
}

/// `LDXR`, `LDAXR`, `LDXP` and `LDAXP`. `CASP`, which shares the bits, has bit 31 clear.
const fn is_load_exclusive(insn: u32) -> bool {
    insn & 0x3FC0_0000 == 0x0840_0000 && (insn & (1 << 21) == 0 || insn & (1 << 31) != 0)
}

fn read_insn(ps: &VcpuPrivState, el: u8, pc: u64) -> Option<u32> {
    let cfg = MmuConfig {
        sctlr: ps.sctlr_el1,
        tcr: ps.tcr_el1,
        ttbr0: ps.ttbr0_el1,
        ttbr1: ps.ttbr1_el1,
        mair: ps.mair_el1,
    };
    let pa = if cfg.mmu_enabled() {
        let ctx = AccessCtx {
            el,
            unpriv: false,
            pan: false,
            kind: AccessKind::Fetch,
        };
        walk(&cfg, pc, ctx, &PhysmapReader { priv_state: ps }).ok()?.pa
    } else {
        pc
    };
    if !ps.is_ram(pa, 4) {
        return None;
    }
    // SAFETY: `is_ram` confirmed that these 4 bytes of guest RAM are mapped in the physmap.
    Some(unsafe { (luigi_mmu::views::pa_to_physmap(pa) as *const u32).read_volatile() })
}

/// Whether the page of `va` needs every access of `el` on the slow path.
pub fn page_watched(ps: &VcpuPrivState, el: u8, va: u64) -> bool {
    let flags = ps.debug_flags.load(core::sync::atomic::Ordering::Relaxed);
    flags & dbg_watchpoints(el) != 0
        && (ps.active_debug().watchpoint_in_page(el, va) || ps.host_debug.watchpoint_in_page(va))
}

/// Whether the access must raise a Watchpoint exception instead of happening. `el` is the one the access is made as
/// (0 for `LDTR`/`STTR`).
pub fn watch_hit(ps: &VcpuPrivState, el: u8, va: u64, size: u64, load: bool, store: bool) -> bool {
    let flags = ps.debug_flags.load(core::sync::atomic::Ordering::Relaxed);
    flags & dbg_watchpoints(el) != 0
        && unmasked(ps.active_el, ps.pstate)
        && ps.active_debug().watchpoint_hit(el, va, size, load, store)
}

/// `ESR_EL1` of a Watchpoint exception from the current EL.
pub fn watch_esr(ps: &VcpuPrivState, store: bool) -> u64 {
    let ec = 0x34 + sysreg::current_el(ps) as u64;
    (ec << 26) | (1 << 25) | ((store as u64) << 6) | FSC_DEBUG
}
