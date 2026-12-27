//! In-VM stub (`luigi-stub`): ring-0 runtime that runs inside the KVM VM, dispatches translated EL1 (ring 0)
//! and EL0 (ring 3) blocks, handles arm64 exceptions, system registers, shadow page-table fills, `#GP` slow
//! paths, `LDTR`/`STTR` soft-TLB misses, and exits to the host for translation/MMIO/PSCI/WFI.

#![no_std]
#![no_main]

use core::fmt::{self, Write as _};
use core::panic::PanicInfo;
use core::sync::atomic::{AtomicU8, Ordering};

use luigi_helpers as _;
use luigi_helpers::flags::{pack_nzcv, unpack_nzcv};
use luigi_mmu::debug::{DBG_GUEST_STEP, DBG_HOST_STEP, dbg_breakpoints};
use luigi_mmu::el0::{CNTKCTL_EVNTEN, DcOps, SCTLR_NTWE, SCTLR_NTWI, wfx_trap_esr};
use luigi_mmu::proto::{
    BLOCK_KEY_DEBUG, BLOCK_KEY_SP_EL0, BlockMapEntry, CALL_RESUME, CALL_UNDEF, DEBUG_STOP_STEP, ExitCmd,
    PANIC_BUF_SIZE, PSTATE_F, PSTATE_I, SharedState, TRACE_TRANSLATE, TRANSLATE_INSN_ABORT, TRANSLATE_OK,
    TRANSLATE_RETRY, TraceEvent, VcpuPrivState, block_key_pc, block_map_index, block_pa_key, fp_enabled,
    unpack_block_host,
};
use luigi_mmu::views::{
    BLOCK_MAP_VA, EL0_HELPER_VA, KERNEL_GS_BASE, LOOKUP_ENTRIES, PRIV_VA, SHARED_VA, USER_GS_BASE, USER_HIGH_BASE,
};
use luigi_mmu::walk::AlignChecks;
use luigi_mmu::walk::{AccessCtx, AccessKind, MmuConfig, walk};

mod arch;
mod debug;
mod mmu_fault;
mod shadow;
mod shootdown;
mod sysreg;
mod trap;

// ABI constants matching `luigi_x86::abi`.
/// `X0`–`X30` and `SP`.
pub(crate) const CTX_REGS: u64 = 0;
const CTX_PC: u64 = 256;
pub(crate) const CTX_PENDING: u64 = 268;
pub(crate) const CTX_DSB_WAIT: u64 = 269;
pub(crate) const CTX_EVENT: u64 = 270;
const CTX_EXIT_REASON: u64 = 272;
const CTX_EXIT_IMM: u64 = 276;
const CTX_CHAIN_SITE: u64 = 280;
const CTX_LOOKUP: u64 = 288;
const CTX_EPILOGUE: u64 = 296;
const CTX_SOFT_TLB: u64 = 304;
const CTX_HELPER_FN: u64 = 312;
const CTX_VREGS: u64 = 320;
const CTX_FPCR: u64 = 832;
const CTX_FPSR: u64 = 836;
pub(crate) const CTX_FLAGS: u64 = 264;
pub(crate) const CTX_PC_PAGE: u64 = 888;

const EXIT_CHAIN: u32 = 1;
const CHAIN_CROSS_PAGE: u32 = 1;
const CHAIN_USER_DIRECT: u32 = 2;
const EXIT_INDIRECT: u32 = 2;
const EXIT_EXCEPTION: u32 = 3;
const EXIT_PENDING: u32 = 4;

// `luigi_ir::ExceptionKind::ALL` indices.
const EXC_SVC: u32 = 0;
const EXC_HVC: u32 = 1;
const EXC_SMC: u32 = 2;
const EXC_BRK: u32 = 3;
const EXC_UNDEF: u32 = 5;
const EXC_WFI: u32 = 6;
const EXC_INSN_ABORT: u32 = 7;
const EXC_ERET: u32 = 8;
const EXC_MRS: u32 = 9;
const EXC_MSR: u32 = 10;
const EXC_MSR_IMM: u32 = 11;
const EXC_SYS: u32 = 12;
const EXC_FP_TRAP: u32 = 13;

/// Helper dispatcher called from EL1 (`luigi_el1_helper_trampoline`) and EL0 (`int 0x81` ISR).
#[unsafe(no_mangle)]
pub extern "sysv64" fn luigi_stub_helper_exec(ctx: u64, packed: u64, arg0: u64, arg1: u64) -> u64 {
    // SAFETY: `ctx` points to the mapped `VcpuContext` page (`CTX_VA`) with `vregs`, `flags`, `fpcr`, `fpsr`
    // at fixed non-overlapping offsets.
    unsafe {
        let fptr = (ctx + CTX_FLAGS) as *mut u16;
        let mut flags = unpack_nzcv(fptr.read());
        let vregs = &mut *((ctx + CTX_VREGS) as *mut [[u64; 2]; 32]);
        let fpcr = &mut *((ctx + CTX_FPCR) as *mut u32);
        let fpsr = &mut *((ctx + CTX_FPSR) as *mut u32);
        let mut fp = luigi_helpers::FpState {
            vregs,
            flags: &mut flags,
            fpcr,
            fpsr,
        };
        let id = (packed >> 32) as u16;
        let imm = packed as u32;
        let ret = luigi_helpers::exec_helper_raw(&mut fp, id, imm, arg0, arg1);
        fptr.write(pack_nzcv(flags));
        ret
    }
}

#[inline]
fn priv_state() -> &'static mut VcpuPrivState {
    // SAFETY: `PRIV_VA` is mapped RW at ring 0 for the whole lifetime of the stub.
    unsafe { &mut *(PRIV_VA as *mut VcpuPrivState) }
}

/// The state shared by all vCPUs.
#[inline]
pub(crate) fn shared() -> &'static SharedState {
    // SAFETY: `SHARED_VA` is mapped RW at ring 0 for the whole lifetime of the stub, and all fields are atomic.
    unsafe { &*(SHARED_VA as *const SharedState) }
}

#[inline]
fn ctx_read_u64(ctx: u64, off: u64) -> u64 {
    // SAFETY: `ctx` points to the mapped `VcpuContext` page.
    unsafe { ((ctx + off) as *const u64).read() }
}

#[inline]
fn ctx_write_u64(ctx: u64, off: u64, val: u64) {
    // SAFETY: `ctx` points to the mapped `VcpuContext` page.
    unsafe { ((ctx + off) as *mut u64).write(val) };
}

#[inline]
fn ctx_read_u32(ctx: u64, off: u64) -> u32 {
    // SAFETY: `ctx` points to the mapped `VcpuContext` page.
    unsafe { ((ctx + off) as *const u32).read() }
}

#[inline]
fn ctx_write_u16(ctx: u64, off: u64, val: u16) {
    // SAFETY: `ctx` points to the mapped `VcpuContext` page.
    unsafe { ((ctx + off) as *mut u16).write(val) };
}

#[inline]
fn ctx_read_u8(ctx: u64, off: u64) -> u8 {
    // SAFETY: `ctx` points to the mapped `VcpuContext` page.
    unsafe { ((ctx + off) as *const u8).read() }
}

#[inline]
fn ctx_write_u8(ctx: u64, off: u64, val: u8) {
    // SAFETY: `ctx` points to the mapped `VcpuContext` page.
    unsafe { ((ctx + off) as *mut u8).write(val) };
}

#[inline]
fn ctx_clear_pending(ctx: u64) {
    // SAFETY: `ctx` points to the mapped `VcpuContext` page; other vCPUs store `pending` through the alias.
    unsafe { AtomicU8::from_ptr((ctx + CTX_PENDING) as *mut u8).store(0, Ordering::SeqCst) };
}

/// Looks up `pc` in the active lookup table; returns `Some(host_entry)` on hit.
fn lookup_pc(lookup_va: u64, pc: u64) -> Option<u64> {
    if !pc.is_multiple_of(4) {
        return None;
    }
    let idx = (pc >> 2) as usize & (LOOKUP_ENTRIES - 1);
    let ptr = lookup_va as *const u64;
    // SAFETY: `lookup_va` holds `LOOKUP_ENTRIES` 16-byte `(pc, host)` entries.
    let (entry_pc, host) = unsafe { (ptr.add(idx * 2).read_volatile(), ptr.add(idx * 2 + 1).read_volatile()) };
    if entry_pc == pc && host != 0 { Some(host) } else { None }
}

/// Looks up `pc`, requesting a translation from the host JIT on miss.
///
/// Returns `Some(code_va)` to execute, or `None` if the caller should re-loop: `aborted` tells whether an exception for
/// the fetch was injected.
fn resolve_block(ps: &mut VcpuPrivState, pc: u64, el: u8, skip_cache: bool, aborted: &mut bool) -> Option<u64> {
    if !skip_cache {
        let lookup_va = if el == 0 { ps.el0_lookup_va } else { ps.el1_lookup_va };
        if let Some(host) = lookup_pc(lookup_va, pc) {
            return Some(host);
        }
    }

    // Checked after the lookup, which never hits a misaligned PC, so that hits do not pay for it.
    if !pc.is_multiple_of(4) {
        sysreg::take_pc_alignment(ps, pc);
        *aborted = true;
        return None;
    }

    // Before exiting, try the shared block map. The walk runs on every hit so execute-permission checks
    // (P-1) are still enforced against the current page tables, exactly as the host translate path does.
    if !skip_cache {
        let cfg = MmuConfig {
            sctlr: ps.sctlr_el1,
            tcr: ps.tcr_el1,
            ttbr0: ps.ttbr0_el1,
            ttbr1: ps.ttbr1_el1,
            mair: ps.mair_el1,
        };
        let mmu_on = cfg.mmu_enabled();
        let tbi = cfg.tbi0();
        let pa = if mmu_on {
            let ctx = AccessCtx {
                el,
                unpriv: false,
                pan: false,
                kind: AccessKind::Fetch,
            };
            let reader = shadow::PhysmapReader { priv_state: ps };
            let page = walk(&cfg, pc, ctx, &reader).ok();
            if let Some(page) = &page {
                // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
                unsafe { shadow::get() }.note_code(el, pc, page);
            }
            page.map(|w| w.pa)
        } else {
            Some(pc & 0x0000_FFFF_FFFF_FFFF)
        };
        if let Some(pa) = pa {
            let fp_en = fp_enabled(ps.cpacr_el1, el);
            let direct = el == 0 && mmu_on && ps.user_direct != 0;
            let mut pa_key = block_pa_key(
                pa,
                el,
                mmu_on,
                tbi,
                fp_en,
                direct,
                DcOps::new(ps.sctlr_el1, el),
                AlignChecks::new(ps.sctlr_el1, el),
            );
            if el != 0 && ps.pstate & 1 == 0 {
                pa_key |= BLOCK_KEY_SP_EL0;
            }
            if ps.debug_flags.load(Ordering::Relaxed) & dbg_breakpoints(el) != 0 {
                pa_key |= BLOCK_KEY_DEBUG;
            }
            let key_pc = block_key_pc(pc, el);
            let first = block_map_index(key_pc, pa_key);
            for idx in [first, first ^ 1] {
                // SAFETY: `BLOCK_MAP_VA` is a page-aligned supervisor-mapped control region with
                // `BLOCK_MAP_ENTRIES` entries, and the host writes its words atomically.
                let entry = unsafe { &*(BLOCK_MAP_VA as *const BlockMapEntry).add(idx) };
                let entry_pc = entry.pc.load(Ordering::Acquire);
                let entry_pa_key = entry.pa_key.load(Ordering::Acquire);
                let host_word = entry.host.load(Ordering::Acquire);
                if entry_pc == key_pc
                    && entry_pa_key == pa_key
                    && let Some(host) = unpack_block_host(host_word, entry_pc, entry_pa_key)
                {
                    if ps.stats_enabled != 0 {
                        ps.block_map_hits += 1;
                    }
                    // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
                    unsafe { shadow::get() }.lookup_store(el, pc, host);
                    return Some(host);
                }
            }
            if ps.stats_enabled != 0 {
                ps.block_map_misses += 1;
            }
        }
    }

    // The host stores the block in the lookup table, even if the result is not used below.
    if !skip_cache {
        // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
        unsafe { shadow::get() }.log_lookup(el, pc);
    }
    ps.exit_arg[0] = pc;
    ps.exit_arg[1] = el as u64;
    // Without the cache the host translates one instruction.
    ps.exit_arg[2] = skip_cache as u64;
    arch::host_exit(ps, ExitCmd::Translate);
    // While this vCPU was in the host, another one may have flushed the code cache (the address in `exit_res` would then
    // point into reused memory) or posted an invalidation. Look the block up again; the dispatcher applies the flush.
    if ps.physmap_dirty.load(Ordering::Acquire) != 0 || shootdown::service(ps) {
        return None;
    }

    let status = ps.exit_res[0];
    match status {
        TRANSLATE_OK => {
            let entry_va = ps.exit_res[1];
            ps.trace.push(TraceEvent {
                tsc: arch::rdtsc(),
                kind: TRACE_TRANSLATE,
                extra: el as u32,
                a: pc,
                b: entry_va,
            });
            Some(entry_va)
        }
        TRANSLATE_INSN_ABORT => {
            let fsc = ps.exit_res[1];
            sysreg::take_insn_abort(ps, pc, el, fsc);
            *aborted = true;
            None
        }
        TRANSLATE_RETRY => None,
        _ => {
            panic!("host translation failed for pc={pc:#x} el={el} status={status}");
        }
    }
}

/// Entry point jumped to in 64-bit long mode by `luigi-vmm`.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start() -> ! {
    // Initialize GDT, TSS (IST1/IST2), SYSCALL/SYSRETQ MSRs, and IDT.
    arch::init_gdt_tss_syscall(trap::luigi_el0_syscall_entry as *const () as usize as u64);
    arch::init_idt(
        trap::luigi_isr_pf as *const () as usize as u64,
        trap::luigi_isr_gp as *const () as usize as u64,
        trap::luigi_isr_ud as *const () as usize as u64,
        trap::luigi_isr_df as *const () as usize as u64,
        trap::luigi_isr_soft_tlb as *const () as usize as u64,
        trap::luigi_isr_helper as *const () as usize as u64,
        trap::luigi_isr_generic as *const () as usize as u64,
    );

    let ps = priv_state();
    shootdown::enter_guest(ps);
    // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
    let shadow = unsafe { shadow::get() };
    shadow.init(ps);
    shadow.clear_lookup(1);
    shadow.clear_lookup(0);
    shadow::clear_soft_tlb(ps.soft_tlb_va);

    // The direct form of the user view keeps EL0 out of the window only if the CPU checks the `gs:` offset. Try exactly
    // what a wild pointer would do: read a window page through an offset that is not canonical.
    shadow.load_gs(USER_GS_BASE);
    sysreg::sync_daif_to_ctx(ps, false, false);
    // SAFETY: the address is mapped, and `handle_gp` continues at `luigi_probe_gs_fault` if the read faults.
    ps.gs_offset_checked = unsafe { trap::luigi_probe_gs(ps.ctx_va.wrapping_sub(USER_GS_BASE)) } as u8;
    ps.user_direct = 0;
    shadow.load_gs(0);

    let ctx = ps.ctx_va;
    ctx_write_u64(ctx, CTX_SOFT_TLB, ps.soft_tlb_va);

    dispatch_loop(ps);
}

fn dispatch_loop(ps: &mut VcpuPrivState) -> ! {
    let ctx = ps.ctx_va;
    let mut next_code_va: Option<u64> = None;
    let mut step_report = false;

    loop {
        // Clear `pending` before reading any request word. A kick stores its request first and `pending` second, so
        // a kick that is missed below leaves `pending` set and the next block exits straight away.
        ctx_clear_pending(ctx);

        // A single step, or a breakpoint or watchpoint of the host's debugger.
        if step_report {
            step_report = false;
            debug::report_stop(ps, ctx_read_u64(ctx, CTX_PC));
            continue;
        }

        // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
        if unsafe { shadow::get() }.apply_physmap_changes(ps) {
            next_code_va = None;
        }
        if shootdown::service(ps) {
            next_code_va = None;
        }
        if ctx_read_u8(ctx, CTX_DSB_WAIT) == 2 {
            // `DSB` found outstanding invalidations: wait for the other vCPUs and clear the request.
            if shootdown::wait(ps) {
                next_code_va = None;
            }
            ctx_write_u8(ctx, CTX_DSB_WAIT, 0);
        }

        if ps.host_stop.swap(0, Ordering::AcqRel) != 0 {
            next_code_va = None;
            arch::host_exit(ps, ExitCmd::Kick);
            continue;
        }

        // What of debugging is on: 0 almost always.
        let debug = ps.debug_flags.load(Ordering::Acquire);
        if debug != 0 && debug::take_pending_step(ps, debug, ctx_read_u64(ctx, CTX_PC)) {
            next_code_va = None;
            continue;
        }

        // Check pending unmasked IRQ, FIQ, or GIC-enabled timer interrupt.
        let (irq, fiq) = sysreg::pending_interrupts(ps);
        if (ps.pstate & PSTATE_I) == 0 && irq {
            let pc = ctx_read_u64(ctx, CTX_PC);
            let off = sysreg::irq_vec_offset(ps);
            sysreg::take_exception(ps, off, 0, pc);
            next_code_va = None;
        } else if (ps.pstate & PSTATE_F) == 0 && fiq {
            let pc = ctx_read_u64(ctx, CTX_PC);
            let off = sysreg::sync_vec_offset(ps) + 0x100;
            sysreg::take_exception(ps, off, 0, pc);
            next_code_va = None;
        }

        let el = sysreg::current_el(ps);
        let mmu_on = (ps.sctlr_el1 & 1) != 0;
        ps.active_el = el;
        ps.active_mmu = mmu_on as u8;

        if mmu_on && el == 0 {
            // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
            unsafe { shadow::get() }.select_user_form(ps);
        } else if el != 0 {
            // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
            unsafe { shadow::get() }.select_kernel_form(ps);
        }

        let stepping = debug & DBG_HOST_STEP != 0;
        let pc = ctx_read_u64(ctx, CTX_PC);
        let one = debug != 0 && debug::one_instruction(ps, debug, el, pc);
        // Whether this block's exits may lead to the next one, or patch a chain, without coming back to the checks above.
        let chain_ok = debug & (DBG_HOST_STEP | DBG_GUEST_STEP | dbg_breakpoints(el)) == 0;
        let mut aborted = false;
        let code_va = match next_code_va.take() {
            Some(va) => va,
            None => match resolve_block(ps, pc, el, one, &mut aborted) {
                Some(va) => va,
                None => {
                    if aborted && stepping {
                        step_report = true;
                    }
                    continue;
                }
            },
        };
        if stepping {
            step_report = true;
        }
        if one {
            // After the translation, so that an Instruction Abort has priority over a breakpoint.
            if debug::host_breakpoint(ps, debug, pc) {
                step_report = true;
                continue;
            }
            if debug::take_breakpoint(ps, debug, el, pc) {
                continue;
            }
            debug::before_step(ps, debug, el, pc);
            // An indirect branch looks its target up in translated code, which must not find one.
            // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
            unsafe { shadow::get() }.clear_lookup(el);
        }

        // Switch CR3 and GS.base for the active address-space view.
        // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
        let shadow = unsafe { shadow::get() };
        let (root_pa, pcid) = shadow.active_root(mmu_on, el, ps.tcr_el1, ps.ttbr0_el1, ps.ttbr1_el1);
        shadow.load_cr3(root_pa, pcid);

        if mmu_on && el == 0 {
            // `USER_GS_BASE` is `WINDOW_SIZE`; the JIT emits the user-view offset as `gs:`.
            shadow.load_gs(USER_GS_BASE);
        } else {
            // `KERNEL_GS_BASE` (0x0000_8020_0000_0000) is non-canonical on 4-level x86-64, so `WRGSBASE`
            // rejects it with `#GP(0)`. Keep GS.base = 0 and pass `KERNEL_GS_BASE` in `r14` instead.
            shadow.load_gs(0);
        }

        sysreg::sync_daif_to_ctx(ps, irq, fiq);
        let run_status = if el == 0 {
            ctx_write_u64(ctx, CTX_PC_PAGE, pc & !0xFFF);
            ctx_write_u64(ctx, CTX_LOOKUP, ps.el0_lookup_va);
            ctx_write_u64(ctx, CTX_EPILOGUE, ps.el0_epilogue_va);
            ctx_write_u64(ctx, CTX_HELPER_FN, EL0_HELPER_VA);
            // Only the direct form of the user view uses r14, but blocks of both forms can run in one go.
            // SAFETY: `ctx`, `code_va`, and `el0_stack_top` are mapped `U=1` for ring-3 EL0 execution.
            unsafe { trap::luigi_enter_el0(ctx, code_va, ps.el0_stack_top, USER_HIGH_BASE) }
        } else {
            ctx_write_u64(ctx, CTX_LOOKUP, ps.el1_lookup_va);
            ctx_write_u64(ctx, CTX_EPILOGUE, trap::luigi_el1_epilogue as *const () as usize as u64);
            ctx_write_u64(
                ctx,
                CTX_HELPER_FN,
                trap::luigi_el1_helper_trampoline as *const () as usize as u64,
            );
            let r14_val = if mmu_on { KERNEL_GS_BASE } else { 0 };
            // SAFETY: `ctx` and `code_va` are valid ring-0 addresses.
            unsafe { trap::luigi_enter_el1(ctx, code_va, r14_val) }
        };

        if run_status == trap::RUN_ABORTED {
            // An arm64 Data Abort was already injected by `#PF`/`#GP`/`int 0x80`, or a watchpoint of the host's
            // debugger hit.
            step_report |= ps.debug_stop.kind != DEBUG_STOP_STEP;
            continue;
        }
        sysreg::sync_daif_from_ctx(ps);

        let raw_reason = ctx_read_u32(ctx, CTX_EXIT_REASON);
        let reason = raw_reason & 0xFF;
        let exc_idx = raw_reason >> 8;
        let imm = ctx_read_u32(ctx, CTX_EXIT_IMM);
        let exit_pc = ctx_read_u64(ctx, CTX_PC);

        // `EXIT_PENDING` leaves before the first instruction.
        if one && reason == EXIT_PENDING {
            step_report = false;
        }
        if debug & DBG_GUEST_STEP != 0 && (reason == EXIT_CHAIN || reason == EXIT_INDIRECT) {
            debug::completed(ps);
        }

        match reason {
            EXIT_CHAIN => {
                let site = ctx_read_u64(ctx, CTX_CHAIN_SITE);
                let epoch = shadow::jit_epoch();
                if !chain_ok {
                    next_code_va = None;
                } else if let Some(target_va) = resolve_block(ps, exit_pc, el, false, &mut aborted) {
                    // Only patch chains when the target stays in the same EL/view, and when translating it did not
                    // reset the code cache (`site` would then point into new code). EL0 code is shared between
                    // processes, so blocks of different forms of the user view must stay apart. Only cross-page chains
                    // need recording for later unlinking.
                    let same_form = el != 0 || !mmu_on || (imm & CHAIN_USER_DIRECT != 0) == (ps.user_direct != 0);
                    if same_form && shadow::jit_epoch() == epoch {
                        // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
                        let shadow = unsafe { shadow::get() };
                        shadow.patch_chain(site, target_va, exit_pc, imm & CHAIN_CROSS_PAGE != 0);
                    }
                    next_code_va = Some(target_va);
                }
            }
            EXIT_INDIRECT => {
                if chain_ok {
                    next_code_va = resolve_block(ps, exit_pc, el, false, &mut aborted);
                }
            }
            EXIT_PENDING => {}
            EXIT_EXCEPTION => match exc_idx {
                // `HVC` and `SMC` are always UNDEFINED at EL0, so user code can never reach PSCI.
                EXC_HVC | EXC_SMC if el == 0 => sysreg::take_undef(ps, exit_pc),
                EXC_SVC => {
                    debug::completed(ps);
                    let esr = (0x15u64 << 26) | (1 << 25) | (imm as u64 & 0xFFFF);
                    let off = sysreg::sync_vec_offset(ps);
                    sysreg::take_exception(ps, off, esr, exit_pc.wrapping_add(4));
                }
                EXC_HVC => {
                    if ps.trap_hvc_to_host != 0 {
                        ps.exit_arg[0] = imm as u64;
                        ps.exit_arg[1] = exit_pc;
                        ps.exit_arg[2] = sysreg::timer_ppi_mask(ps);
                        arch::host_exit(ps, ExitCmd::Hvc);
                        finish_call(ps, ctx, exit_pc);
                    } else {
                        debug::completed(ps);
                        let esr = (0x16u64 << 26) | (1 << 25) | (imm as u64 & 0xFFFF);
                        let off = sysreg::sync_vec_offset(ps);
                        sysreg::take_exception(ps, off, esr, exit_pc.wrapping_add(4));
                    }
                }
                EXC_SMC => {
                    ps.exit_arg[0] = imm as u64;
                    ps.exit_arg[1] = exit_pc;
                    arch::host_exit(ps, ExitCmd::Smc);
                    finish_call(ps, ctx, exit_pc);
                }
                EXC_BRK => {
                    if ps.trap_brk_to_host != 0 {
                        ps.exit_arg[0] = imm as u64;
                        ps.exit_arg[1] = exit_pc;
                        arch::host_exit(ps, ExitCmd::Brk);
                    } else if ps.debug_brk.load(Ordering::Acquire) != 0 {
                        ps.exit_arg[0] = imm as u64;
                        ps.exit_arg[1] = exit_pc;
                        ps.exit_res[0] = 1;
                        arch::host_exit(ps, ExitCmd::Brk);
                        if ps.exit_res[0] != 0 {
                            let esr = (0x3Cu64 << 26) | (1 << 25) | (imm as u64 & 0xFFFF);
                            let off = sysreg::sync_vec_offset(ps);
                            sysreg::take_exception(ps, off, esr, exit_pc);
                        } else {
                            // The host stopped on the breakpoint, not after a step: do not report a second stop
                            // when the debugger resumes.
                            step_report = false;
                        }
                    } else {
                        let esr = (0x3Cu64 << 26) | (1 << 25) | (imm as u64 & 0xFFFF);
                        let off = sysreg::sync_vec_offset(ps);
                        sysreg::take_exception(ps, off, esr, exit_pc);
                    }
                }
                EXC_UNDEF => sysreg::take_undef(ps, exit_pc),
                EXC_WFI => {
                    let wfe = imm == 2;
                    if wfe {
                        // With several vCPUs events are not modelled and `WFE` only pauses (docs/smp.md section 5).
                        let smp = crate::shared().nr_vcpus.load(Ordering::Acquire) > 1;
                        let event = !smp && ctx_read_u8(ctx, CTX_EVENT) != 0;
                        // With the event stream enabled, the next event is at most one period away, and waking early
                        // is allowed, so pause instead of sleeping.
                        if smp || event || ps.cntkctl_el1 & CNTKCTL_EVNTEN != 0 {
                            ctx_write_u8(ctx, CTX_EVENT, 0);
                            ctx_write_u64(ctx, CTX_PC, exit_pc.wrapping_add(4));
                            debug::completed(ps);
                            if !event {
                                arch::pause();
                            }
                            continue;
                        }
                    }
                    let (irq, fiq) = sysreg::pending_interrupts(ps);
                    // Step over the instruction first: the host may read or replace the state while the vCPU waits.
                    ctx_write_u64(ctx, CTX_PC, exit_pc.wrapping_add(4));
                    let no_trap = if wfe { SCTLR_NTWE } else { SCTLR_NTWI };
                    let trapped = !(irq || fiq) && el == 0 && ps.sctlr_el1 & no_trap == 0;
                    if !trapped {
                        debug::completed(ps);
                    }
                    if irq || fiq {
                        // There is something to wake up for already.
                    } else if trapped {
                        let off = sysreg::sync_vec_offset(ps);
                        sysreg::take_exception(ps, off, wfx_trap_esr(wfe), exit_pc);
                    } else {
                        let wait_ns = sysreg::next_timer_wait_ns(ps);
                        ps.exit_arg[0] = wait_ns;
                        ps.exit_arg[1] = exit_pc;
                        ps.exit_arg[2] = sysreg::timer_ppi_mask(ps);
                        arch::host_exit(ps, ExitCmd::Wfi);
                    }
                }
                EXC_INSN_ABORT => {
                    // The page is mapped, but there is no RAM behind it: a synchronous external abort.
                    sysreg::take_insn_abort(ps, exit_pc, el, 0x10);
                }
                EXC_ERET => sysreg::handle_eret(ps, exit_pc),
                EXC_MRS => sysreg::handle_mrs(ps, exit_pc, imm),
                EXC_MSR => sysreg::handle_msr(ps, exit_pc, imm),
                EXC_MSR_IMM => sysreg::handle_msr_imm(ps, exit_pc, imm),
                EXC_SYS => {
                    sysreg::handle_sys(ps, exit_pc, imm);
                    // `DC ZVA` may hit a watchpoint.
                    step_report |= ps.debug_stop.kind != DEBUG_STOP_STEP;
                }
                EXC_FP_TRAP => {
                    let esr = (0x07u64 << 26) | (1 << 25) | 0x01E0_0000;
                    let off = sysreg::sync_vec_offset(ps);
                    sysreg::take_exception(ps, off, esr, exit_pc);
                }
                _ => panic!("unknown exception kind {exc_idx} at pc={exit_pc:#x}"),
            },
            _ => panic!("unknown exit reason {reason} at pc={exit_pc:#x}"),
        }
    }
}

/// Applies the host's response to an `HVC`/`SMC` exit at `pc`.
fn finish_call(ps: &mut VcpuPrivState, ctx: u64, pc: u64) {
    match ps.exit_res[0] {
        CALL_RESUME => {
            debug::completed(ps);
            ctx_write_u64(ctx, CTX_PC, pc.wrapping_add(4));
        }
        CALL_UNDEF => sysreg::take_undef(ps, pc),
        _ => arch::host_exit(ps, ExitCmd::Stop),
    }
}

struct PanicBuf<'a> {
    buf: &'a mut [u8],
    len: usize,
}

impl fmt::Write for PanicBuf<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let bytes = s.as_bytes();
        let avail = self.buf.len().saturating_sub(self.len);
        let n = bytes.len().min(avail);
        self.buf[self.len..self.len + n].copy_from_slice(&bytes[..n]);
        self.len += n;
        Ok(())
    }
}

#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    let ps = priv_state();
    let mut w = PanicBuf {
        buf: &mut ps.panic_buf[..PANIC_BUF_SIZE],
        len: 0,
    };
    let _ = write!(w, "{info}");
    ps.panic_len = w.len as u32;
    arch::host_exit(ps, ExitCmd::Panic);
    loop {
        // SAFETY: `hlt` stops the vCPU after reporting the panic to the host.
        unsafe { core::arch::asm!("hlt", options(nomem, nostack, preserves_flags)) };
    }
}
