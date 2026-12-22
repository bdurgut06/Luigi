//! Host-side JIT translation service feeding the shared code-cache memslot (host RW, VM RX).

use std::collections::HashMap;
use std::sync::atomic::Ordering;

use luigi_mmu::proto::{
    FAULT_IMM, FAULT_PAIR_VA_IN_SLOT, FAULT_SEXT, FAULT_UNPRIV, FAULT_VA_IN_RDX, FAULT_WRITE, FaultEntry,
    MAX_FAULT_ENTRIES, TRANSLATE_ERROR, TRANSLATE_INSN_ABORT, TRANSLATE_OK, VcpuPrivState,
};
use luigi_mmu::views::{
    CODE_EL0_ALLOC_START, CODE_EL0_SIZE, CODE_EL0_VA_BASE, CODE_EL1_SIZE, CODE_EL1_VA_BASE, CTRL_OFF_EL0_LOOKUP,
    CTRL_OFF_EL1_LOOKUP, CTRL_OFF_FAULT_TABLE,
};
use luigi_mmu::walk::{AccessCtx, AccessKind, MmuConfig, PhysReader, walk};
use luigi_x86::{Config, MemMode};

/// Translation cache key: `(pc, pa, el, mmu_on, tbi, fp_en)`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct CacheKey {
    pc: u64,
    pa: u64,
    el: u8,
    mmu_on: bool,
    tbi: bool,
    fp_en: bool,
}

#[derive(Clone, Copy, Debug)]
struct CachedBlock {
    entry_va: u64,
    pa_page: u64,
}

pub struct JitService {
    max_insns: usize,
    optimize: bool,
    max_regs: usize,
    el1_used: usize,
    el0_used: usize,
    cache: HashMap<CacheKey, CachedBlock>,
    fault_entries: Vec<FaultEntry>,
    flush_requested: bool,
    pub translations: u64,
    pub host_bytes: u64,
    pub invalidations: u64,
}

/// Trait for reading guest physical memory during page-table walks and instruction fetches.
pub trait PhysMem: PhysReader {
    fn read_u32(&self, pa: u64) -> Option<u32>;
}

pub struct SlicePhysMem<'a> {
    pub ram: &'a [u8],
    pub ram_base: u64,
}

impl PhysReader for SlicePhysMem<'_> {
    fn read_u64(&self, pa: u64) -> Option<u64> {
        let off = pa.checked_sub(self.ram_base)? as usize;
        let slice = self.ram.get(off..off + 8)?;
        Some(u64::from_le_bytes(slice.try_into().unwrap()))
    }
}

impl PhysMem for SlicePhysMem<'_> {
    fn read_u32(&self, pa: u64) -> Option<u32> {
        let off = pa.checked_sub(self.ram_base)? as usize;
        let slice = self.ram.get(off..off + 4)?;
        Some(u32::from_le_bytes(slice.try_into().unwrap()))
    }
}

impl JitService {
    pub fn new(max_insns: usize, optimize: bool, max_regs: usize) -> JitService {
        JitService {
            max_insns: max_insns.max(1),
            optimize,
            max_regs,
            el1_used: 0,
            el0_used: CODE_EL0_ALLOC_START,
            cache: HashMap::new(),
            fault_entries: Vec::new(),
            flush_requested: false,
            translations: 0,
            host_bytes: 0,
            invalidations: 0,
        }
    }

    pub fn flush_all(&mut self, ctrl: &mut [u8], priv_state: &mut VcpuPrivState) {
        self.flush_requested = false;
        priv_state.jit_epoch.fetch_add(1, Ordering::AcqRel);
        self.el1_used = 0;
        self.el0_used = CODE_EL0_ALLOC_START;
        self.cache.clear();
        self.fault_entries.clear();
        priv_state.fault_count.store(0, Ordering::Release);
        clear_lookup_in_ctrl(ctrl, CTRL_OFF_EL1_LOOKUP);
        clear_lookup_in_ctrl(ctrl, CTRL_OFF_EL0_LOOKUP);
    }

    /// Asks for [`Self::flush_all`] at the next translation request.
    ///
    /// Use this while the vCPU may be stopped in the middle of a translated block (for example in an MMIO exit): the
    /// rest of the block still needs its code and fault entries. Lookups miss right away, so every block entered
    /// after this one is translated again.
    pub fn request_flush(&mut self, ctrl: &mut [u8]) {
        self.flush_requested = true;
        clear_lookup_in_ctrl(ctrl, CTRL_OFF_EL1_LOOKUP);
        clear_lookup_in_ctrl(ctrl, CTRL_OFF_EL0_LOOKUP);
    }

    pub fn invalidate(&mut self, is_all: bool, va_or_pa: u64, ctrl: &mut [u8], priv_state: &mut VcpuPrivState) {
        self.invalidations += 1;
        if is_all {
            self.flush_all(ctrl, priv_state);
            return;
        }
        let target_page = va_or_pa & !0xFFF;
        let before = self.cache.len();
        self.cache.retain(|_, b| b.pa_page != target_page);
        if self.cache.len() != before {
            // Clear lookup tables so next fetch re-checks execute permissions and gets fresh code.
            clear_lookup_in_ctrl(ctrl, CTRL_OFF_EL1_LOOKUP);
            clear_lookup_in_ctrl(ctrl, CTRL_OFF_EL0_LOOKUP);
        }
    }

    /// Handles `ExitCmd::Translate` for `(pc, el)`, returning `(status, value)`.
    ///
    /// On `TRANSLATE_OK`, `value` is the executable VM VA in `CODE_EL1_VA_BASE` or `CODE_EL0_VA_BASE`.
    /// On `TRANSLATE_INSN_ABORT`, `value` is the ARMv8 IFSC fault status code.
    #[allow(clippy::too_many_arguments)]
    pub fn translate(
        &mut self,
        pc: u64,
        el: u8,
        code_rw: &mut [u8],
        ctrl: &mut [u8],
        mem: &dyn PhysMem,
        priv_state: &mut VcpuPrivState,
    ) -> (u64, u64) {
        if self.flush_requested {
            self.flush_all(ctrl, priv_state);
        }
        if !pc.is_multiple_of(4) {
            return (TRANSLATE_INSN_ABORT, 0x21); // Alignment fault
        }

        let cfg = MmuConfig {
            sctlr: priv_state.sctlr_el1,
            tcr: priv_state.tcr_el1,
            ttbr0: priv_state.ttbr0_el1,
            ttbr1: priv_state.ttbr1_el1,
            mair: priv_state.mair_el1,
        };
        let mmu_on = cfg.mmu_enabled();
        let tbi = cfg.tbi0();
        let fpen = (priv_state.cpacr_el1 >> 20) & 3;
        let fp_en = if el == 0 {
            fpen == 3
        } else {
            fpen == 1 || fpen == 3
        };

        // Walk guest page tables and check execute permissions (P-1).
        let pa = if mmu_on {
            let ctx = AccessCtx {
                el,
                unpriv: false,
                pan: false,
                kind: AccessKind::Fetch,
            };
            match walk(&cfg, pc, ctx, mem) {
                Ok(w) => w.pa,
                Err(fault) => return (TRANSLATE_INSN_ABORT, fault.fsc() as u64),
            }
        } else {
            pc & 0x0000_FFFF_FFFF_FFFF
        };

        let key = CacheKey {
            pc,
            pa,
            el,
            mmu_on,
            tbi,
            fp_en,
        };
        if let Some(hit) = self.cache.get(&key) {
            write_lookup_entry(ctrl, el, pc, hit.entry_va);
            return (TRANSLATE_OK, hit.entry_va);
        }

        // Fetch A64 instructions from guest RAM starting at `pa` (stopping at the 4 KiB page boundary).
        let page_off = pa & 0xFFF;
        let max_on_page = ((4096 - page_off) / 4) as usize;
        let max_insns = self.max_insns.min(max_on_page).max(1);
        let fetch = &mut |virt_pc: u64| -> Option<u32> {
            let delta = virt_pc.checked_sub(pc)?;
            let word_pa = pa.checked_add(delta)?;
            if (word_pa & !0xFFF) != (pa & !0xFFF) {
                return None;
            }
            mem.read_u32(word_pa)
        };

        let mut region = luigi_a64::lift_block_with_fp(pc, max_insns, fp_en, fetch);
        if self.optimize {
            luigi_opt::optimize(&mut region);
        }

        let mem_mode = if !mmu_on {
            MemMode::Flat64
        } else if el == 0 {
            MemMode::UserView { tbi }
        } else {
            MemMode::KernelView
        };

        let compiled = match luigi_x86::compile(
            &region,
            &Config {
                mem_mode,
                max_regs: self.max_regs,
            },
        ) {
            Ok(c) => c,
            Err(_) => return (TRANSLATE_ERROR, 0),
        };

        // Allocate inside the EL0 or EL1 region of the shared code cache.
        let (entry_va, rw_start) = match self.alloc_code(el, &compiled.code) {
            Some(v) => v,
            None => {
                // Code cache full: flush and re-allocate once.
                self.flush_all(ctrl, priv_state);
                let Some(v) = self.alloc_code(el, &compiled.code) else {
                    return (TRANSLATE_ERROR, 0);
                };
                v
            }
        };

        code_rw[rw_start..rw_start + compiled.code.len()].copy_from_slice(&compiled.code);

        // Insert sorted fault entries into the shared table.
        if !compiled.fault_sites.is_empty() {
            if self.fault_entries.len() + compiled.fault_sites.len() > MAX_FAULT_ENTRIES {
                self.flush_all(ctrl, priv_state);
                let Some((ev, rs)) = self.alloc_code(el, &compiled.code) else {
                    return (TRANSLATE_ERROR, 0);
                };
                code_rw[rs..rs + compiled.code.len()].copy_from_slice(&compiled.code);
                let mut sites = Vec::with_capacity(compiled.fault_sites.len());
                for s in &compiled.fault_sites {
                    sites.push(convert_fault_site(ev, s));
                }
                self.insert_fault_entries(sites, ctrl, priv_state);
                self.cache.insert(
                    key,
                    CachedBlock {
                        entry_va: ev,
                        pa_page: pa & !0xFFF,
                    },
                );
                write_lookup_entry(ctrl, el, pc, ev);
                self.translations += 1;
                self.host_bytes += compiled.code.len() as u64;
                return (TRANSLATE_OK, ev);
            }
            let sites: Vec<FaultEntry> = compiled
                .fault_sites
                .iter()
                .map(|s| convert_fault_site(entry_va, s))
                .collect();
            self.insert_fault_entries(sites, ctrl, priv_state);
        }

        self.cache.insert(
            key,
            CachedBlock {
                entry_va,
                pa_page: pa & !0xFFF,
            },
        );
        write_lookup_entry(ctrl, el, pc, entry_va);
        self.translations += 1;
        self.host_bytes += compiled.code.len() as u64;
        (TRANSLATE_OK, entry_va)
    }

    fn alloc_code(&mut self, el: u8, code: &[u8]) -> Option<(u64, usize)> {
        if el == 0 {
            let start = self.el0_used.next_multiple_of(16);
            let end = start.checked_add(code.len())?;
            if end > CODE_EL0_SIZE {
                return None;
            }
            self.el0_used = end;
            Some((CODE_EL0_VA_BASE + start as u64, CODE_EL1_SIZE + start))
        } else {
            let start = self.el1_used.next_multiple_of(16);
            let end = start.checked_add(code.len())?;
            if end > CODE_EL1_SIZE {
                return None;
            }
            self.el1_used = end;
            Some((CODE_EL1_VA_BASE + start as u64, start))
        }
    }

    fn insert_fault_entries(&mut self, new_entries: Vec<FaultEntry>, ctrl: &mut [u8], priv_state: &mut VcpuPrivState) {
        self.fault_entries.extend(new_entries);
        self.fault_entries.sort_unstable_by_key(|e| e.host_rip);
        let byte_len = self.fault_entries.len() * std::mem::size_of::<FaultEntry>();
        let dst = &mut ctrl[CTRL_OFF_FAULT_TABLE..CTRL_OFF_FAULT_TABLE + byte_len];
        // SAFETY: `FaultEntry` is `#[repr(C)]` plain-old-data with no padding invariants.
        let src = unsafe { std::slice::from_raw_parts(self.fault_entries.as_ptr().cast::<u8>(), byte_len) };
        dst.copy_from_slice(src);
        priv_state
            .fault_count
            .store(self.fault_entries.len() as u32, Ordering::Release);
    }
}

fn convert_fault_site(entry_va: u64, s: &luigi_x86::FaultSite) -> FaultEntry {
    let mut flags = 0u8;
    if s.is_write {
        flags |= FAULT_WRITE;
    }
    if s.sign_extend {
        flags |= FAULT_SEXT;
    }
    if s.va_in_rdx {
        flags |= FAULT_VA_IN_RDX;
    }
    if s.unpriv {
        flags |= FAULT_UNPRIV;
    }
    if s.is_imm {
        flags |= FAULT_IMM;
    }
    if s.pair_va_in_slot {
        flags |= FAULT_PAIR_VA_IN_SLOT;
    }
    FaultEntry {
        host_rip: entry_va + s.rip_offset as u64,
        next_rip: entry_va + s.next_rip_offset as u64,
        guest_pc: s.guest_pc,
        disp: s.disp,
        imm_val: s.imm_val,
        base_reg: s.base_reg,
        index_reg: s.index_reg,
        scale: s.scale,
        val_reg: s.val_reg,
        size: s.size,
        flags,
        atomic_op: s.atomic_op,
        aux_reg: s.aux_reg,
    }
}

fn clear_lookup_in_ctrl(ctrl: &mut [u8], off: usize) {
    for i in 0..4096usize {
        let base = off + i * 16;
        ctrl[base..base + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        ctrl[base + 8..base + 16].copy_from_slice(&0u64.to_le_bytes());
    }
}

fn write_lookup_entry(ctrl: &mut [u8], el: u8, pc: u64, entry_va: u64) {
    let table_off = if el == 0 {
        CTRL_OFF_EL0_LOOKUP
    } else {
        CTRL_OFF_EL1_LOOKUP
    };
    let idx = ((pc >> 2) & 4095) as usize;
    let base = table_off + idx * 16;
    ctrl[base..base + 8].copy_from_slice(&pc.to_le_bytes());
    ctrl[base + 8..base + 16].copy_from_slice(&entry_va.to_le_bytes());
}
