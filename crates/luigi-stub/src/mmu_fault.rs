//! `#PF`, `#GP`, and `LDTR`/`STTR` software-TLB miss (`int 0x80`) handlers.

use core::sync::atomic::Ordering;

use luigi_helpers::recovery::{self, Source};
use luigi_mmu::debug::dbg_watchpoints;
use luigi_mmu::proto::{
    ExitCmd, FAULT_ATOMIC_CMPXCHG, FAULT_ATOMIC_CMPXCHG_SET_ZF, FAULT_ATOMIC_CMPXCHG8B, FAULT_ATOMIC_CMPXCHG16B,
    FAULT_ATOMIC_LOAD, FAULT_ATOMIC_NONE, FAULT_ATOMIC_XADD, FAULT_ATOMIC_XCHG, FAULT_IMM, FAULT_NO_REG,
    FAULT_PAIR_VA_IN_SLOT, FAULT_SEXT, FAULT_SEXT32, FAULT_SP_CHECK, FAULT_UNPRIV, FAULT_VA_IN_RDX, FAULT_WRITE,
    FAULT_ZVA_CHECK, FaultEntry, PSTATE_PAN, SoftTlbEntry, TRACE_MMU_FAULT, TraceEvent, VcpuPrivState, soft_tlb_index,
    soft_tlb_tag,
};
use luigi_mmu::views::{
    CODE_EL0_VA_BASE, CTRL_FAULT_HALF_SIZE, code_exec_to_rw, in_window, kernel_va_to_x86, pa_to_physmap,
    user_va_is_direct, user_va_to_x86,
};
use luigi_mmu::walk::{AccessCtx, AccessKind, MmuConfig, WalkFault, WalkFaultKind, walk};

use crate::arch::{SEL_KERNEL_CS, SEL_KERNEL_DS, host_exit, rdtsc, read_cr2};
use crate::debug;
use crate::shadow::{self, PhysmapReader};
use crate::sysreg;
use crate::trap::{self, TrapFrame};

/// Finds the entry of the faulting instruction and completes the guest state in the context block: translated code does
/// not store what it overwrites later. The access may still succeed; then the block goes on with the same registers.
fn take_fault_entry(priv_state: &VcpuPrivState, frame: &TrapFrame) -> Option<FaultEntry> {
    let entry = find_fault_entry(priv_state, frame.rip)?;
    if entry.recovery != 0 {
        let record = entry.host_rip + entry.recovery as u64;
        let Some(mut at) = code_exec_to_rw(record) else {
            panic!("recovery record outside the code cache: {record:#x}");
        };
        let ctx = priv_state.ctx_va;
        let next = || {
            // SAFETY: the host wrote a complete record behind the code of this block before it published the entry, and the
            // supervisor alias of the code cache is mapped.
            let byte = unsafe { (at as *const u8).read() };
            at += 1;
            byte
        };
        let read = |source| match source {
            Source::Reg(reg) => frame.reg(reg),
            // SAFETY: spill slots lie inside the active frame at `frame.rsp`.
            Source::Slot(slot) => unsafe { ((frame.rsp + slot as u64 * 8) as *const u64).read() },
            Source::Guest(reg) => crate::ctx_read_u64(ctx, crate::CTX_REGS + reg as u64 * 8),
            Source::Imm(value) => value,
        };
        recovery::apply(
            next,
            read,
            |reg, value| crate::ctx_write_u64(ctx, crate::CTX_REGS + reg as u64 * 8, value),
            |flags| crate::ctx_write_u16(ctx, crate::CTX_FLAGS, flags),
        );
    }
    Some(entry)
}

fn find_fault_entry(priv_state: &VcpuPrivState, rip: u64) -> Option<FaultEntry> {
    // EL0 code lives at and above `CODE_EL0_VA_BASE`; each EL has its own sorted half.
    let el = if rip >= CODE_EL0_VA_BASE { 0usize } else { 1usize };
    let count = crate::shared().fault_count[el].load(Ordering::Acquire) as usize;
    let base = (priv_state.fault_table_va + (el * CTRL_FAULT_HALF_SIZE) as u64) as *const FaultEntry;
    let mut lo = 0usize;
    let mut hi = count;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        // SAFETY: host writes sorted entries before bumping `fault_count` with Release ordering.
        let mut entry = unsafe { base.add(mid).read() };
        match entry.host_rip.cmp(&rip) {
            core::cmp::Ordering::Equal => {
                if el == 0 {
                    let pc_page = crate::ctx_read_u64(priv_state.ctx_va, crate::CTX_PC_PAGE);
                    entry.guest_pc = pc_page.wrapping_add(entry.guest_pc);
                }
                return Some(entry);
            }
            core::cmp::Ordering::Less => lo = mid + 1,
            core::cmp::Ordering::Greater => hi = mid,
        }
    }
    None
}

fn mmu_cfg(priv_state: &VcpuPrivState) -> MmuConfig {
    MmuConfig {
        sctlr: priv_state.sctlr_el1,
        tcr: priv_state.tcr_el1,
        ttbr0: priv_state.ttbr0_el1,
        ttbr1: priv_state.ttbr1_el1,
        mair: priv_state.mair_el1,
    }
}

fn reconstruct_va(frame: &TrapFrame, entry: &FaultEntry) -> u64 {
    if (entry.flags & FAULT_PAIR_VA_IN_SLOT) != 0 {
        // SAFETY: `SCRATCH_SLOT_VA` (slot 254) lives inside the active spill frame at `frame.rsp`.
        return unsafe { ((frame.rsp + 254 * 8) as *const u64).read() };
    }
    if (entry.flags & FAULT_VA_IN_RDX) != 0 {
        return frame.rdx;
    }
    let base = if entry.base_reg != FAULT_NO_REG {
        frame.reg(entry.base_reg)
    } else {
        0
    };
    let index = if entry.index_reg != FAULT_NO_REG {
        frame.reg(entry.index_reg)
    } else {
        0
    };
    base.wrapping_add(index.wrapping_mul(entry.scale as u64))
        .wrapping_add(entry.disp as i64 as u64)
}

/// `DFSC` of a synchronous external abort that is not on a translation table walk.
const FSC_EXTERNAL_ABORT: u32 = 0x10;
/// `DFSC` of an atomic or exclusive access to memory that does not support it.
const FSC_UNSUPPORTED_ATOMIC: u32 = 0x35;

/// Forwards an MMIO access to the host. Returns the read value, or the `DFSC` to report if the access failed.
fn do_mmio(priv_state: &mut VcpuPrivState, pa: u64, size: u8, is_write: bool, val: u64) -> Result<u64, u32> {
    priv_state.exit_arg[0] = pa;
    priv_state.exit_arg[1] = size as u64;
    priv_state.exit_arg[2] = is_write as u64;
    priv_state.exit_arg[3] = val;
    priv_state.exit_arg[4] = sysreg::timer_ppi_mask(priv_state);
    priv_state.exit_res[0] = 0;
    priv_state.exit_res[1] = 0;
    host_exit(priv_state, ExitCmd::Mmio);
    // The access may have changed the memory map (e.g. flash switching modes), and the rest of this block must not
    // use the old one. Other vCPUs may also have posted invalidations while this one was in the host.
    // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
    unsafe { shadow::get() }.apply_physmap_changes(priv_state);
    crate::shootdown::service(priv_state);
    if priv_state.exit_res[1] != 0 {
        return Err(FSC_EXTERNAL_ABORT);
    }
    Ok(priv_state.exit_res[0])
}

fn store_value_from_frame(frame: &TrapFrame, entry: &FaultEntry) -> u64 {
    let value = if (entry.flags & FAULT_IMM) != 0 {
        entry.imm_val as i64 as u64
    } else {
        // The register can hold anything above the stored bits.
        frame.reg(entry.val_reg)
    };
    match entry.size {
        1 => value as u8 as u64,
        2 => value as u16 as u64,
        4 => value as u32 as u64,
        _ => value,
    }
}

fn finish_load(frame: &mut TrapFrame, entry: &FaultEntry, mut val: u64) {
    let bits = (entry.size as u32) * 8;
    if bits < 64 {
        let mask = (1u64 << bits) - 1;
        val &= mask;
        if (entry.flags & FAULT_SEXT) != 0 && (val >> (bits - 1)) != 0 {
            val |= !mask;
        }
        if (entry.flags & FAULT_SEXT32) != 0 {
            val &= 0xFFFF_FFFF;
        }
    }
    if entry.val_reg != FAULT_NO_REG {
        frame.set_reg(entry.val_reg, val);
    }
}

fn read_physmap(pa: u64, size: u8) -> u64 {
    let va = pa_to_physmap(pa);
    // SAFETY: caller verified `[pa, pa + size)` is mapped guest RAM in the physmap. An aligned access must stay a
    // single load/store, so other vCPUs never see a torn value.
    unsafe {
        match size {
            1 => (va as *const u8).read_volatile() as u64,
            2 if va & 1 == 0 => (va as *const u16).read_volatile() as u64,
            2 => (va as *const u16).read_unaligned() as u64,
            4 if va & 3 == 0 => (va as *const u32).read_volatile() as u64,
            4 => (va as *const u32).read_unaligned() as u64,
            _ if va & 7 == 0 => (va as *const u64).read_volatile(),
            _ => (va as *const u64).read_unaligned(),
        }
    }
}

fn write_physmap(pa: u64, size: u8, val: u64) {
    let va = pa_to_physmap(pa);
    // SAFETY: caller verified `[pa, pa + size)` is mapped guest RAM in the physmap.
    unsafe {
        match size {
            1 => (va as *mut u8).write_volatile(val as u8),
            2 if va & 1 == 0 => (va as *mut u16).write_volatile(val as u16),
            2 => (va as *mut u16).write_unaligned(val as u16),
            4 if va & 3 == 0 => (va as *mut u32).write_volatile(val as u32),
            4 => (va as *mut u32).write_unaligned(val as u32),
            _ if va & 7 == 0 => (va as *mut u64).write_volatile(val),
            _ => (va as *mut u64).write_unaligned(val),
        }
    }
}

fn inject_data_abort(
    priv_state: &mut VcpuPrivState,
    frame: &mut TrapFrame,
    va: u64,
    guest_pc: u64,
    is_write: bool,
    fsc: u32,
) {
    let from_el = priv_state.active_el;
    let ec: u64 = if from_el == 0 { 0x24 } else { 0x25 };
    let esr = (ec << 26) | (1 << 25) | ((is_write as u64) << 6) | (fsc as u64);
    sysreg::plain(priv_state).far_el1 = va;
    priv_state.trace.push(TraceEvent {
        tsc: rdtsc(),
        kind: TRACE_MMU_FAULT,
        extra: (fsc << 8) | ((is_write as u32) << 1) | (from_el as u32),
        a: va,
        b: guest_pc,
    });
    inject_exception(priv_state, frame, esr, guest_pc);
}

/// Abandons the translated block that was running and returns to the dispatch loop.
fn leave_block(priv_state: &VcpuPrivState, frame: &mut TrapFrame) {
    frame.rip = priv_state.abort_rip;
    frame.rsp = priv_state.abort_rsp;
    frame.cs = SEL_KERNEL_CS as u64;
    frame.ss = SEL_KERNEL_DS as u64;
    frame.rflags = 0x002;
}

/// Takes a synchronous exception at `guest_pc` and abandons the translated block that was running.
fn inject_exception(priv_state: &mut VcpuPrivState, frame: &mut TrapFrame, esr: u64, guest_pc: u64) {
    let off = sysreg::sync_vec_offset(priv_state);
    sysreg::take_exception(priv_state, off, esr, guest_pc);

    // Unwind cleanly out of translated code back into the Rust dispatch loop.
    leave_block(priv_state, frame);
}

fn inject_alignment_abort(priv_state: &mut VcpuPrivState, frame: &mut TrapFrame, va: u64, pc: u64, is_write: bool) {
    let fault = WalkFault {
        kind: WalkFaultKind::Alignment,
        level: 1,
    };
    inject_data_abort(priv_state, frame, va, pc, is_write, fault.fsc());
}

/// Raises the exception and returns true if `entry` is a failed check or an unaligned atomic access.
fn abort_unaligned(
    priv_state: &mut VcpuPrivState,
    frame: &mut TrapFrame,
    entry: &FaultEntry,
    va: u64,
    is_write: bool,
) -> bool {
    match entry.atomic_op {
        FAULT_ATOMIC_NONE => return false,
        FAULT_SP_CHECK => {
            // SP alignment fault: EC 0x26, IL, no syndrome, and `FAR_EL1` keeps its value.
            inject_exception(priv_state, frame, 0x26 << 26 | 1 << 25, entry.guest_pc);
            return true;
        }
        FAULT_ZVA_CHECK => {}
        _ if va & (entry.size as u64 - 1) == 0 => return false,
        _ => {}
    }
    inject_alignment_abort(priv_state, frame, va, entry.guest_pc, is_write);
    true
}

/// Abandons the access and returns true if it touches a watched byte: the guest takes the Watchpoint exception, or the
/// vCPU stops for the host's debugger.
fn abort_watched(priv_state: &mut VcpuPrivState, frame: &mut TrapFrame, entry: &FaultEntry, va: u64) -> bool {
    let (load, store) = match entry.atomic_op {
        FAULT_ATOMIC_NONE => (entry.flags & FAULT_WRITE == 0, entry.flags & FAULT_WRITE != 0),
        FAULT_ATOMIC_LOAD => (true, false),
        _ => (true, true),
    };
    if debug::host_watch_hit(priv_state, va, entry.size as u64, load, store) {
        // The instruction has not happened: it runs again when the debugger resumes.
        crate::ctx_write_u64(priv_state.ctx_va, crate::CTX_PC, entry.guest_pc);
        leave_block(priv_state, frame);
        return true;
    }
    let el = if entry.flags & FAULT_UNPRIV != 0 {
        0
    } else {
        priv_state.active_el
    };
    if !debug::watch_hit(priv_state, el, va, entry.size as u64, load, store) {
        return false;
    }
    let esr = debug::watch_esr(priv_state, store);
    sysreg::plain(priv_state).far_el1 = va;
    inject_exception(priv_state, frame, esr, entry.guest_pc);
    true
}

/// Completes a guest memory access byte-by-byte when it crosses a page boundary or hits `#GP`/`int 0x80`.
fn emulate_slow_access(
    priv_state: &mut VcpuPrivState,
    frame: &mut TrapFrame,
    entry: &FaultEntry,
    va: u64,
    el: u8,
    fill_soft_tlb: bool,
) {
    let is_write = (entry.flags & FAULT_WRITE) != 0;
    let unpriv = (entry.flags & FAULT_UNPRIV) != 0;
    let size = entry.size;
    // Alignment faults take priority over translation faults.
    if abort_unaligned(priv_state, frame, entry, va, is_write) {
        return;
    }
    let pan = (priv_state.pstate & PSTATE_PAN) != 0 && !unpriv;
    let cfg = mmu_cfg(priv_state);
    let kind = if is_write { AccessKind::Write } else { AccessKind::Read };
    let ctx = AccessCtx { el, unpriv, pan, kind };

    let same_page = (va & 0xFFF) + size as u64 <= 4096;
    if same_page {
        let res = {
            let reader = PhysmapReader { priv_state };
            walk(&cfg, va, ctx, &reader)
        };
        let walk_res = match res {
            Ok(w) => w,
            Err(fault) => {
                inject_data_abort(priv_state, frame, va, entry.guest_pc, is_write, fault.fsc());
                return;
            }
        };

        // After the walk, so that a fault of the access has priority.
        if abort_watched(priv_state, frame, entry, va) {
            return;
        }

        // The memory type is only known after the walk. Accesses that translated code does not check itself
        // (`SCTLR_EL1.A` clear) get here because no mapping or soft-TLB entry is made for Device memory.
        let device = cfg.mmu_enabled() && walk_res.perms.is_device();
        if device && va & (size as u64 - 1) != 0 {
            inject_alignment_abort(priv_state, frame, va, entry.guest_pc, is_write);
            return;
        }

        let is_writable_ram = priv_state.is_ram_writable(walk_res.pa, size as u64);

        if entry.atomic_op != FAULT_ATOMIC_NONE {
            // Aligned atomics never cross a page. Devices and read-only RAM cannot perform them.
            if !is_writable_ram {
                inject_data_abort(priv_state, frame, va, entry.guest_pc, is_write, FSC_UNSUPPORTED_ATOMIC);
                return;
            }
            if entry.atomic_op == FAULT_ATOMIC_LOAD {
                let val = read_physmap(walk_res.pa, size);
                finish_load(frame, entry, val);
            } else {
                complete_atomic_physmap(frame, entry, walk_res.pa);
            }
            frame.rip = entry.next_rip();
            return;
        }

        let is_any_ram = priv_state.is_ram(walk_res.pa, size as u64);

        // Cache single-page RAM translations in the software TLB. Whether a privileged access to a page that EL0 can
        // access is allowed depends on PAN, which may change at any time, so those are not cached.
        let watch_el = if unpriv { 0 } else { priv_state.active_el };
        let cacheable =
            !device && (unpriv || !walk_res.perms.el0_accessible) && !debug::page_watched(priv_state, watch_el, va);
        if fill_soft_tlb && cacheable && (if is_write { is_writable_ram } else { is_any_ram }) {
            let idx = soft_tlb_index(va, is_write);
            let table = priv_state.soft_tlb_va as *mut SoftTlbEntry;
            let tag = soft_tlb_tag(va, is_write, unpriv);
            let host_page = pa_to_physmap(walk_res.pa & !0xFFF);
            // SAFETY: `idx < SOFT_TLB_ENTRIES`, the size of the dedicated `CTRL_OFF_SOFT_TLB` area.
            unsafe { table.add(idx).write(SoftTlbEntry { tag, host_page }) };
        }

        if if is_write { is_writable_ram } else { is_any_ram } {
            if is_write {
                let val = store_value_from_frame(frame, entry);
                write_physmap(walk_res.pa, size, val);
            } else {
                let val = read_physmap(walk_res.pa, size);
                finish_load(frame, entry, val);
            }
        } else {
            let out = if is_write {
                store_value_from_frame(frame, entry)
            } else {
                0
            };
            match do_mmio(priv_state, walk_res.pa, size, is_write, out) {
                Ok(val) if !is_write => finish_load(frame, entry, val),
                Ok(_) => {}
                Err(fsc) => {
                    inject_data_abort(priv_state, frame, va, entry.guest_pc, is_write, fsc);
                    return;
                }
            }
        }
        frame.rip = entry.next_rip();
        return;
    }

    // Cross-page access: walk and transfer byte-by-byte.
    debug_assert_eq!(entry.atomic_op, FAULT_ATOMIC_NONE);
    // A watched access must not happen at all, but a translation fault has priority.
    let walks = |priv_state: &VcpuPrivState, va| walk(&cfg, va, ctx, &PhysmapReader { priv_state }).is_ok();
    if walks(priv_state, va)
        && walks(priv_state, va.wrapping_add(size as u64 - 1))
        && abort_watched(priv_state, frame, entry, va)
    {
        return;
    }
    let val_out = if is_write {
        store_value_from_frame(frame, entry)
    } else {
        0
    };
    let mut val_in = 0u64;
    for i in 0..size {
        let bva = va.wrapping_add(i as u64);
        let res = {
            let reader = PhysmapReader { priv_state };
            walk(&cfg, bva, ctx, &reader)
        };
        let walk_res = match res {
            Ok(w) => w,
            Err(fault) => {
                inject_data_abort(priv_state, frame, bva, entry.guest_pc, is_write, fault.fsc());
                return;
            }
        };
        // Only unaligned accesses cross a page.
        if cfg.mmu_enabled() && walk_res.perms.is_device() {
            inject_alignment_abort(priv_state, frame, bva, entry.guest_pc, is_write);
            return;
        }
        if priv_state.is_ram(walk_res.pa, 1) && (!is_write || priv_state.is_ram_writable(walk_res.pa, 1)) {
            if is_write {
                write_physmap(walk_res.pa, 1, (val_out >> (i * 8)) & 0xFF);
            } else {
                val_in |= read_physmap(walk_res.pa, 1) << (i * 8);
            }
        } else {
            match do_mmio(priv_state, walk_res.pa, 1, is_write, (val_out >> (i * 8)) & 0xFF) {
                Ok(val) => val_in |= (val & 0xFF) << (i * 8),
                Err(fsc) => {
                    inject_data_abort(priv_state, frame, bva, entry.guest_pc, is_write, fsc);
                    return;
                }
            }
        }
    }
    if !is_write {
        finish_load(frame, entry, val_in);
    }
    frame.rip = entry.next_rip();
}

fn handle_pf(priv_state: &mut VcpuPrivState, frame: &mut TrapFrame) {
    let cr2 = read_cr2();
    if in_window(cr2) {
        panic!(
            "guest fault inside Luigi window: cr2={cr2:#x} rip={:#x} err={:#x}",
            frame.rip, frame.error_code
        );
    }
    let Some(entry) = take_fault_entry(priv_state, frame) else {
        panic!(
            "unregistered #PF: cr2={cr2:#x} rip={:#x} cs={:#x} err={:#x}",
            frame.rip, frame.cs, frame.error_code
        );
    };

    let va = reconstruct_va(frame, &entry);
    let is_write = (entry.flags & FAULT_WRITE) != 0;
    if abort_unaligned(priv_state, frame, &entry, va, is_write) {
        return;
    }
    let mmu_on = priv_state.active_mmu != 0;
    let el = priv_state.active_el;
    let cfg = mmu_cfg(priv_state);

    if !mmu_on {
        let pa = va & 0x0000_FFFF_FFFF_FFFF;
        let ram_ok = priv_state.is_ram(pa, entry.size as u64);
        let ro = priv_state.is_ram_readonly(pa);
        if ram_ok
            && !(is_write && ro)
            && (va & 0xFFF) + entry.size as u64 <= 4096
            && !debug::page_watched(priv_state, el, va)
        {
            let Some(gpa) = priv_state.ram_gpa(pa) else {
                panic!("RAM GPA missing for {pa:#x}");
            };
            // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
            let shadow = unsafe { shadow::get() };
            let (root, pcid) = shadow.active_root(false, 1, 0, 0, 0);
            // Without translation EL0 may use every address too, and it shares this root with EL1.
            shadow.map_leaf(root, va, gpa, !ro, true, false, false, 4096);
            shadow.load_cr3(root, pcid);
            return; // Retry the faulting instruction natively!
        }
        // MMIO, ROM write, or cross-page boundary.
        emulate_slow_access(priv_state, frame, &entry, va, 1, false);
        return;
    }

    // MMU enabled: walk guest page tables.
    let pan = (priv_state.pstate & PSTATE_PAN) != 0;
    let ctx = AccessCtx {
        el,
        unpriv: false,
        pan,
        kind: if is_write { AccessKind::Write } else { AccessKind::Read },
    };
    let res = {
        let reader = PhysmapReader { priv_state };
        walk(&cfg, va, ctx, &reader)
    };
    let walk_res = match res {
        Ok(w) => w,
        Err(fault) => {
            inject_data_abort(priv_state, frame, va, entry.guest_pc, is_write, fault.fsc());
            return;
        }
    };

    // If not RAM (MMIO), write to ROM, Device memory (every access is checked for alignment, so it gets no mapping),
    // or crosses a 4 KiB page boundary, emulate on the slow path.
    let ro = priv_state.is_ram_readonly(walk_res.pa);
    if !priv_state.is_ram(walk_res.pa, entry.size as u64)
        || (is_write && ro)
        || walk_res.perms.is_device()
        || debug::page_watched(priv_state, el, va)
        || (va & 0xFFF) + entry.size as u64 > 4096
    {
        emulate_slow_access(priv_state, frame, &entry, va, el, false);
        return;
    }

    let Some(gpa) = priv_state.ram_gpa(walk_res.pa) else {
        emulate_slow_access(priv_state, frame, &entry, va, el, false);
        return;
    };

    let x86_va = if el == 0 {
        user_va_to_x86(va, cfg.tbi0())
    } else {
        kernel_va_to_x86(va)
    };
    let Some(x86_va) = x86_va else {
        emulate_slow_access(priv_state, frame, &entry, va, el, false);
        return;
    };

    let writable = !ro
        && if el == 0 {
            walk_res.perms.el0_w
        } else {
            walk_res.perms.el1_w
        };
    let el0_acc_in_kernel = el == 1 && walk_res.perms.el0_accessible;

    // Install shadow PTE (always 4 KiB for exact permission tracking & simplicity in M4;
    // 2 MiB optimization only if aligned and completely inside one contiguous RAM region).
    // A 2 MiB leaf could cover a watched page.
    let use_2m = walk_res.page_size >= (2 << 20)
        && priv_state.debug_flags.load(Ordering::Relaxed) & dbg_watchpoints(el) == 0
        && priv_state.is_ram(walk_res.pa & !0x1F_FFFF, 2 << 20)
        && (gpa & 0x1F_FFFF) == 0;

    // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
    let shadow = unsafe { shadow::get() };
    let (root, pcid) = shadow.active_root(true, el, priv_state.tcr_el1, priv_state.ttbr0_el1, priv_state.ttbr1_el1);
    shadow.map_leaf(
        root,
        x86_va,
        gpa,
        writable,
        el == 0,
        use_2m,
        el0_acc_in_kernel,
        walk_res.page_size,
    );
    if el == 1 {
        shadow.note_kernel_leaf(va, &walk_res);
    }
    // A flush earlier in this block invalidates user root slots, so `active_root` may pick a different slot than the
    // one that is loaded. Load it, or the retried access would keep faulting on the old root.
    shadow.load_cr3(root, pcid);
    // Return to retry the guest load/store natively!
}

/// `#GP` and `#SS`: a guest address whose x86 address is not canonical.
fn handle_gp(priv_state: &mut VcpuPrivState, frame: &mut TrapFrame) {
    if frame.rip == trap::luigi_probe_gs as *const () as u64 {
        frame.rip = trap::luigi_probe_gs_fault as *const () as u64;
        return;
    }
    let Some(entry) = take_fault_entry(priv_state, frame) else {
        panic!(
            "unregistered #GP/#SS: rip={:#x} cs={:#x} err={:#x} rdx={:#x} rcx={:#x}",
            frame.rip, frame.cs, frame.error_code, frame.rdx, frame.rcx
        );
    };
    let va = reconstruct_va(frame, &entry);
    let el = priv_state.active_el;
    emulate_slow_access(priv_state, frame, &entry, va, el, false);
    // The access was valid, but the direct form of the user view cannot make it: this process uses low or tagged
    // addresses. Give it code that handles both. (Neither form reaches the user hole.)
    if el == 0
        && priv_state.active_mmu != 0
        && priv_state.user_direct != 0
        && frame.rip == entry.next_rip()
        && !user_va_is_direct(va)
        && user_va_to_x86(va, true).is_some()
    {
        // SAFETY: the shadow state is private to this vCPU and the stub runs with IF=0.
        unsafe { shadow::get() }.leave_direct_form(priv_state);
        // Leave the block at its next boundary: a loop in it would stay on the slow path.
        crate::ctx_write_u8(priv_state.ctx_va, crate::CTX_PENDING, 1);
    }
}

fn handle_soft_tlb_miss(priv_state: &mut VcpuPrivState, frame: &mut TrapFrame) {
    if (frame.cs & 3) != 0 {
        panic!("ring-3 attempted int 0x80: rip={:#x}", frame.rip);
    }
    let Some(entry) = take_fault_entry(priv_state, frame) else {
        panic!("unregistered soft-TLB miss: rip={:#x} rdx={:#x}", frame.rip, frame.rdx);
    };
    let va = reconstruct_va(frame, &entry);
    emulate_slow_access(priv_state, frame, &entry, va, 1, true);
}

fn complete_atomic_physmap(frame: &mut TrapFrame, entry: &FaultEntry, pa: u64) {
    use core::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering as AO};
    let va = pa_to_physmap(pa);
    let src = frame.reg(entry.val_reg);
    let exp = if entry.aux_reg != FAULT_NO_REG {
        frame.reg(entry.aux_reg)
    } else {
        0
    };
    // SAFETY: caller verified `[pa, pa + size)` is writable mapped guest RAM in the physmap.
    unsafe {
        match entry.atomic_op {
            FAULT_ATOMIC_XADD => {
                let old = match entry.size {
                    1 => (*(va as *const AtomicU8)).fetch_add(src as u8, AO::SeqCst) as u64,
                    2 => (*(va as *const AtomicU16)).fetch_add(src as u16, AO::SeqCst) as u64,
                    4 => (*(va as *const AtomicU32)).fetch_add(src as u32, AO::SeqCst) as u64,
                    _ => (*(va as *const AtomicU64)).fetch_add(src, AO::SeqCst),
                };
                frame.set_reg(entry.val_reg, old);
            }
            FAULT_ATOMIC_XCHG => {
                let old = match entry.size {
                    1 => (*(va as *const AtomicU8)).swap(src as u8, AO::SeqCst) as u64,
                    2 => (*(va as *const AtomicU16)).swap(src as u16, AO::SeqCst) as u64,
                    4 => (*(va as *const AtomicU32)).swap(src as u32, AO::SeqCst) as u64,
                    _ => (*(va as *const AtomicU64)).swap(src, AO::SeqCst),
                };
                frame.set_reg(entry.val_reg, old);
            }
            FAULT_ATOMIC_CMPXCHG | FAULT_ATOMIC_CMPXCHG_SET_ZF => {
                let (old, ok) = match entry.size {
                    1 => {
                        match (*(va as *const AtomicU8)).compare_exchange(exp as u8, src as u8, AO::SeqCst, AO::SeqCst)
                        {
                            Ok(v) => (v as u64, true),
                            Err(v) => (v as u64, false),
                        }
                    }
                    2 => match (*(va as *const AtomicU16)).compare_exchange(
                        exp as u16,
                        src as u16,
                        AO::SeqCst,
                        AO::SeqCst,
                    ) {
                        Ok(v) => (v as u64, true),
                        Err(v) => (v as u64, false),
                    },
                    4 => match (*(va as *const AtomicU32)).compare_exchange(
                        exp as u32,
                        src as u32,
                        AO::SeqCst,
                        AO::SeqCst,
                    ) {
                        Ok(v) => (v as u64, true),
                        Err(v) => (v as u64, false),
                    },
                    _ => match (*(va as *const AtomicU64)).compare_exchange(exp, src, AO::SeqCst, AO::SeqCst) {
                        Ok(v) => (v, true),
                        Err(v) => (v, false),
                    },
                };
                frame.set_reg(entry.aux_reg, old);
                if ok {
                    frame.rflags |= 1 << 6; // ZF = 1
                } else {
                    frame.rflags &= !(1 << 6); // ZF = 0
                }
            }
            FAULT_ATOMIC_CMPXCHG8B => {
                let expected = (frame.rax as u32 as u64) | ((frame.rdx as u32 as u64) << 32);
                let desired = (frame.rbx as u32 as u64) | ((frame.rcx as u32 as u64) << 32);
                let (old, ok) =
                    match (*(va as *const AtomicU64)).compare_exchange(expected, desired, AO::SeqCst, AO::SeqCst) {
                        Ok(v) => (v, true),
                        Err(v) => (v, false),
                    };
                frame.rax = old as u32 as u64;
                frame.rdx = old >> 32;
                if ok {
                    frame.rflags |= 1 << 6;
                } else {
                    frame.rflags &= !(1 << 6);
                }
            }
            FAULT_ATOMIC_CMPXCHG16B => {
                let mut old_lo = frame.rax;
                let mut old_hi = frame.rdx;
                let new_lo = frame.rbx;
                let new_hi = frame.rcx;
                let ok: u8;
                core::arch::asm!(
                    "push rbx",
                    "mov rbx, {new_lo}",
                    "lock cmpxchg16b [{ptr}]",
                    "setz {ok}",
                    "pop rbx",
                    ptr = in(reg) va,
                    new_lo = in(reg) new_lo,
                    in("rcx") new_hi,
                    inout("rax") old_lo,
                    inout("rdx") old_hi,
                    ok = out(reg_byte) ok,
                );
                frame.rax = old_lo;
                frame.rdx = old_hi;
                if ok != 0 {
                    frame.rflags |= 1 << 6;
                } else {
                    frame.rflags &= !(1 << 6);
                }
            }
            _ => {}
        }
    }
}

/// Rust entry point invoked by `luigi_isr_common` for all CPU exceptions and `int 0x80`/`0x81`.
#[unsafe(no_mangle)]
pub extern "C" fn luigi_trap_dispatch(frame: &mut TrapFrame) {
    // SAFETY: `PRIV_VA` is mapped RW at supervisor privilege (`U=0`).
    let priv_state = unsafe { &mut *(luigi_mmu::views::PRIV_VA as *mut VcpuPrivState) };
    sysreg::sync_daif_from_ctx(priv_state);
    match frame.vector {
        14 => handle_pf(priv_state, frame),
        13 => handle_gp(priv_state, frame),
        0x80 => handle_soft_tlb_miss(priv_state, frame),
        0x81 => {
            frame.rax = crate::luigi_stub_helper_exec(priv_state.ctx_va, frame.rax, frame.rcx, frame.rdx);
        }
        6 => panic!("#UD in stub/guest: rip={:#x} cs={:#x}", frame.rip, frame.cs),
        8 => panic!("#DF double fault: rip={:#x} err={:#x}", frame.rip, frame.error_code),
        v => panic!(
            "unexpected x86 vector {v:#x}: rip={:#x} err={:#x}",
            frame.rip, frame.error_code
        ),
    }
    // The host may have raised an interrupt line during an exit.
    let (irq, fiq) = sysreg::pending_interrupts(priv_state);
    sysreg::sync_daif_to_ctx(priv_state, irq, fiq);
}
