//! Host-side JIT translation service feeding the shared code-cache memslot (host RW, VM RX).

use std::collections::HashMap;
use std::sync::atomic::Ordering;

use luigi_mmu::proto::{
    BLOCK_MAP_SIZE, BlockMapEntry, FAULT_IMM, FAULT_PAIR_VA_IN_SLOT, FAULT_SEXT, FAULT_UNPRIV, FAULT_VA_IN_RDX,
    FAULT_WRITE, FaultEntry, MAX_FAULT_ENTRIES, TRANSLATE_ERROR, TRANSLATE_INSN_ABORT, TRANSLATE_OK, VcpuPrivState,
    block_key_pc, block_map_index, block_pa_key, fp_enabled,
};
use luigi_mmu::views::{
    CODE_EL0_ALLOC_START, CODE_EL0_SIZE, CODE_EL0_VA_BASE, CODE_EL1_SIZE, CODE_EL1_VA_BASE, CTRL_FAULT_HALF_SIZE,
    CTRL_OFF_BLOCK_MAP, CTRL_OFF_EL0_LOOKUP, CTRL_OFF_EL1_LOOKUP, CTRL_OFF_FAULT_TABLE,
};
use luigi_mmu::walk::{AccessCtx, AccessKind, MmuConfig, PhysReader, walk};
use luigi_x86::{Config, HostFeatures, MemMode};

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
    /// Reverse index from a guest page to the cache keys of blocks in it, for cheap page invalidation.
    page_index: HashMap<u64, Vec<CacheKey>>,
    flush_requested: bool,
    pub translations: u64,
    pub host_bytes: u64,
    pub invalidations: u64,
    /// How many blocks to translate beyond a requested one.
    lookahead: usize,
    /// Addresses that recently translated blocks lead to (kept to reuse the allocation).
    ahead: Vec<u64>,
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

/// How many blocks [`JitService::translate`] may translate beyond the requested one.
const LOOKAHEAD: usize = 4;

/// The CPU state that a translation depends on.
#[derive(Clone, Copy)]
struct BlockMode {
    el: u8,
    mmu_on: bool,
    tbi: bool,
    fp_en: bool,
}

impl BlockMode {
    /// The keys of the block at `pc` in the code cache and in the block map.
    fn keys(self, pc: u64, pa: u64) -> (CacheKey, u64) {
        let BlockMode { el, mmu_on, tbi, fp_en } = self;
        let key = CacheKey {
            pc: block_key_pc(pc, el),
            pa,
            el,
            mmu_on,
            tbi,
            fp_en,
        };
        (key, block_pa_key(pa, el, mmu_on, tbi, fp_en))
    }
}

enum BlockError {
    /// The backend cannot compile the block.
    Codegen,
    /// The code cache or the fault table is full.
    Full,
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
            page_index: HashMap::new(),
            flush_requested: false,
            translations: 0,
            host_bytes: 0,
            invalidations: 0,
            lookahead: LOOKAHEAD,
            ahead: Vec::new(),
        }
    }

    pub fn flush_all(&mut self, ctrl: &mut [u8], priv_state: &mut VcpuPrivState) {
        self.flush_requested = false;
        priv_state.jit_epoch.fetch_add(1, Ordering::AcqRel);
        self.el1_used = 0;
        self.el0_used = CODE_EL0_ALLOC_START;
        self.cache.clear();
        self.page_index.clear();
        priv_state.fault_count[0].store(0, Ordering::Release);
        priv_state.fault_count[1].store(0, Ordering::Release);
        clear_block_map(ctrl);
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
        clear_block_map(ctrl);
        clear_lookup_in_ctrl(ctrl, CTRL_OFF_EL1_LOOKUP);
        clear_lookup_in_ctrl(ctrl, CTRL_OFF_EL0_LOOKUP);
    }

    /// Drops the translations of one guest page or, if `is_all`, of everything. Returns whether there were any.
    pub fn invalidate(&mut self, is_all: bool, va_or_pa: u64, ctrl: &mut [u8], priv_state: &mut VcpuPrivState) -> bool {
        self.invalidations += 1;
        if is_all {
            self.flush_all(ctrl, priv_state);
            return true;
        }
        let target_page = va_or_pa & !0xFFF;
        let Some(keys) = self.page_index.remove(&target_page) else {
            return false;
        };
        let mut removed = false;
        for key in keys {
            if self.cache.remove(&key).is_some() {
                let pa_key = block_pa_key(key.pa, key.el, key.mmu_on, key.tbi, key.fp_en);
                clear_block_map_key(ctrl, key.pc, pa_key);
                removed = true;
            }
        }
        if removed {
            // Clear lookup tables so next fetch re-checks execute permissions and gets fresh code.
            clear_lookup_in_ctrl(ctrl, CTRL_OFF_EL1_LOOKUP);
            clear_lookup_in_ctrl(ctrl, CTRL_OFF_EL0_LOOKUP);
        }
        removed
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
        let fp_en = fp_enabled(priv_state.cpacr_el1, el);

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

        let mode = BlockMode { el, mmu_on, tbi, fp_en };
        let (key, pa_key) = mode.keys(pc, pa);
        if let Some(hit) = self.cache.get(&key) {
            write_block_map_entry(ctrl, key.pc, pa_key, hit.entry_va);
            write_lookup_entry(ctrl, el, pc, hit.entry_va);
            return (TRANSLATE_OK, hit.entry_va);
        }

        let mut ahead = std::mem::take(&mut self.ahead);
        ahead.clear();
        let mut result = self.translate_block(pc, pa, mode, code_rw, ctrl, mem, priv_state, &mut ahead);
        if let Err(BlockError::Full) = result {
            // Fault table or code cache full: flush and try once more.
            self.flush_all(ctrl, priv_state);
            ahead.clear();
            result = self.translate_block(pc, pa, mode, code_rw, ctrl, mem, priv_state, &mut ahead);
        }
        let Ok(entry_va) = result else {
            self.ahead = ahead;
            return (TRANSLATE_ERROR, 0);
        };
        write_lookup_entry(ctrl, el, pc, entry_va);

        // Translate the blocks that this one leads to as well, while the translator is in the host's caches: each of
        // them would otherwise cost another VM exit. Only within the page, where the walk above holds. If there is no
        // room, the request that needs them flushes; doing it here would drop `entry_va`.
        let mut next = 0;
        let mut budget = self.lookahead;
        while budget > 0 && next < ahead.len() {
            let target = ahead[next];
            next += 1;
            if (target ^ pc) & !0xFFF != 0 || !target.is_multiple_of(4) {
                continue;
            }
            let target_pa = (pa & !0xFFF) | (target & 0xFFF);
            if mem.read_u32(target_pa).is_none() || self.cache.contains_key(&mode.keys(target, target_pa).0) {
                continue;
            }
            budget -= 1;
            if self
                .translate_block(target, target_pa, mode, code_rw, ctrl, mem, priv_state, &mut ahead)
                .is_err()
            {
                break;
            }
        }
        self.ahead = ahead;
        (TRANSLATE_OK, entry_va)
    }

    /// Translates the block at `pc` (physical address `pa`), publishes it in the cache and the block map, and adds
    /// the addresses of its direct exits to `exits`. Changes nothing if it fails.
    #[allow(clippy::too_many_arguments)]
    fn translate_block(
        &mut self,
        pc: u64,
        pa: u64,
        mode: BlockMode,
        code_rw: &mut [u8],
        ctrl: &mut [u8],
        mem: &dyn PhysMem,
        priv_state: &mut VcpuPrivState,
        exits: &mut Vec<u64>,
    ) -> Result<u64, BlockError> {
        let BlockMode { el, mmu_on, tbi, fp_en } = mode;
        let (key, pa_key) = mode.keys(pc, pa);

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

        // User code is mapped at a different address in every process (ASLR), so its translations are relocatable
        // and shared. The kernel stays where it is, and keeps absolute addresses and chaining across pages.
        let config = luigi_a64::LiftConfig {
            fp_enabled: fp_en,
            el: Some(el),
        };
        let relocatable = el == 0;
        let mut region = if relocatable {
            luigi_a64::lift_block_relocatable(pc, max_insns, config, fetch)
        } else {
            luigi_a64::lift_block_with(pc, max_insns, config, fetch)
        };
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

        let compiled = match luigi_x86::compile_owned(
            region,
            &Config {
                mem_mode,
                max_regs: self.max_regs,
                host: HostFeatures::detect(),
            },
        ) {
            Ok(c) => c,
            Err(_) => return Err(BlockError::Codegen),
        };

        // Check the fault table before allocating, so that a failure changes nothing.
        let half = usize::from(el != 0);
        let used = priv_state.fault_count[half].load(Ordering::Relaxed) as usize;
        if used + compiled.fault_sites.len() > MAX_FAULT_ENTRIES {
            return Err(BlockError::Full);
        }
        let (entry_va, rw_start) = self.alloc_code(el, &compiled.code).ok_or(BlockError::Full)?;

        code_rw[rw_start..rw_start + compiled.code.len()].copy_from_slice(&compiled.code);
        insert_fault_entries(el, entry_va, &compiled.fault_sites, ctrl, priv_state);

        let block = CachedBlock {
            entry_va,
            pa_page: pa & !0xFFF,
        };
        self.page_index.entry(block.pa_page).or_default().push(key);
        self.cache.insert(key, block);
        write_block_map_entry(ctrl, key.pc, pa_key, entry_va);
        self.translations += 1;
        self.host_bytes += compiled.code.len() as u64;
        exits.extend(compiled.chain_sites.iter().map(|&(_, target)| {
            if relocatable {
                (pc & !0xFFF).wrapping_add(target)
            } else {
                target
            }
        }));
        Ok(entry_va)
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
}

fn insert_fault_entries(
    el: u8,
    entry_va: u64,
    sites: &[luigi_x86::FaultSite],
    ctrl: &mut [u8],
    priv_state: &mut VcpuPrivState,
) {
    if sites.is_empty() {
        return;
    }
    let mut entries: Vec<FaultEntry> = sites.iter().map(|s| convert_fault_site(entry_va, s)).collect();
    entries.sort_unstable_by_key(|e| e.host_rip);
    // Half 0 = EL0 at offset 0, half 1 = EL1 at offset `CTRL_FAULT_HALF_SIZE`.
    let half = usize::from(el != 0);
    let start = priv_state.fault_count[half].load(Ordering::Relaxed) as usize;
    let end = start + entries.len();
    assert!(end <= MAX_FAULT_ENTRIES, "fault table half overflow");
    let entry_size = std::mem::size_of::<FaultEntry>();
    let dst_off = CTRL_OFF_FAULT_TABLE + half * CTRL_FAULT_HALF_SIZE + start * entry_size;
    let byte_len = entries.len() * entry_size;
    let dst = &mut ctrl[dst_off..dst_off + byte_len];
    // SAFETY: `FaultEntry` is `#[repr(C)]` plain-old-data with no padding invariants.
    let src = unsafe { std::slice::from_raw_parts(entries.as_ptr().cast::<u8>(), byte_len) };
    dst.copy_from_slice(src);
    priv_state.fault_count[half].store(end as u32, Ordering::Release);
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

fn block_map_entry_off(idx: usize) -> usize {
    CTRL_OFF_BLOCK_MAP + idx * std::mem::size_of::<BlockMapEntry>()
}

fn write_block_map_entry(ctrl: &mut [u8], pc: u64, pa_key: u64, host: u64) {
    let idx = block_map_index(pc, pa_key);
    let off = block_map_entry_off(idx);
    ctrl[off..off + 8].copy_from_slice(&pc.to_le_bytes());
    ctrl[off + 8..off + 16].copy_from_slice(&pa_key.to_le_bytes());
    ctrl[off + 16..off + 24].copy_from_slice(&host.to_le_bytes());
}

fn read_block_map_entry(ctrl: &[u8], idx: usize) -> BlockMapEntry {
    let off = block_map_entry_off(idx);
    BlockMapEntry {
        pc: u64::from_le_bytes(ctrl[off..off + 8].try_into().unwrap()),
        pa_key: u64::from_le_bytes(ctrl[off + 8..off + 16].try_into().unwrap()),
        host: u64::from_le_bytes(ctrl[off + 16..off + 24].try_into().unwrap()),
    }
}

fn clear_block_map_entry(ctrl: &mut [u8], idx: usize) {
    let off = block_map_entry_off(idx);
    ctrl[off..off + std::mem::size_of::<BlockMapEntry>()].fill(0);
}

fn clear_block_map_key(ctrl: &mut [u8], pc: u64, pa_key: u64) {
    let idx = block_map_index(pc, pa_key);
    let entry = read_block_map_entry(ctrl, idx);
    if entry.pc == pc && entry.pa_key == pa_key {
        clear_block_map_entry(ctrl, idx);
    }
}

fn clear_block_map(ctrl: &mut [u8]) {
    ctrl[CTRL_OFF_BLOCK_MAP..CTRL_OFF_BLOCK_MAP + BLOCK_MAP_SIZE].fill(0);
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

#[cfg(test)]
mod tests {
    use super::*;

    use luigi_mmu::views::{CTRL_FAULT_HALF_SIZE, CTRL_OFF_BLOCK_MAP, CTRL_OFF_EL1_LOOKUP, CTRL_OFF_FAULT_TABLE};
    use luigi_x86::FaultSite;

    fn zeroed_priv() -> Box<VcpuPrivState> {
        // SAFETY: `VcpuPrivState` is a plain `#[repr(C)]` data block; all-zero is valid for its fields and atomics.
        Box::new(unsafe { std::mem::zeroed() })
    }

    fn test_ctrl() -> Vec<u8> {
        vec![0u8; CTRL_OFF_BLOCK_MAP + BLOCK_MAP_SIZE]
    }

    fn fault_site(rip_offset: usize, guest_pc: u64) -> FaultSite {
        FaultSite {
            rip_offset,
            next_rip_offset: rip_offset + 4,
            guest_pc,
            disp: 0,
            imm_val: 0,
            base_reg: 0,
            index_reg: 0xFF,
            scale: 1,
            val_reg: 0,
            size: 4,
            is_write: false,
            sign_extend: false,
            va_in_rdx: false,
            pair_va_in_slot: false,
            unpriv: false,
            is_imm: false,
            atomic_op: 0,
            aux_reg: 0xFF,
        }
    }

    fn host_rip_at(ctrl: &[u8], off: usize) -> u64 {
        u64::from_le_bytes(ctrl[off..off + 8].try_into().unwrap())
    }

    #[test]
    fn fault_table_appends_sorted_per_el() {
        let mut ps = zeroed_priv();
        let mut ctrl = test_ctrl();
        let size = std::mem::size_of::<FaultEntry>();

        insert_fault_entries(
            1,
            0x1000,
            &[fault_site(0x20, 0x100), fault_site(0x10, 0x104)],
            &mut ctrl,
            &mut ps,
        );
        insert_fault_entries(1, 0x2000, &[fault_site(0x08, 0x108)], &mut ctrl, &mut ps);
        insert_fault_entries(0, 0x1000, &[fault_site(0x04, 0x200)], &mut ctrl, &mut ps);

        assert_eq!(ps.fault_count[1].load(Ordering::Acquire), 3);
        assert_eq!(ps.fault_count[0].load(Ordering::Acquire), 1);
        let el1_base = CTRL_OFF_FAULT_TABLE + CTRL_FAULT_HALF_SIZE;
        let got: Vec<u64> = (0..3).map(|i| host_rip_at(&ctrl, el1_base + i * size)).collect();
        assert_eq!(got, vec![0x1010, 0x1020, 0x2008]);
        assert_eq!(host_rip_at(&ctrl, CTRL_OFF_FAULT_TABLE), 0x1004);
    }

    #[test]
    fn translate_flushes_when_fault_half_full() {
        let mut ps = zeroed_priv();
        ps.sctlr_el1 = 0; // MMU off
        let mut ctrl = test_ctrl();
        let code = 0xf9400020u32.to_le_bytes(); // ldr x0, [x1]
        let mem = SlicePhysMem {
            ram: &code,
            ram_base: 0,
        };
        let mut code_rw = vec![0u8; 4096];
        let mut jit = JitService::new(1, false, luigi_x86::ALLOCATABLE.len());
        ps.fault_count[1].store(MAX_FAULT_ENTRIES as u32, Ordering::Release);
        ps.fault_count[0].store(7, Ordering::Release);

        let (status, entry_va) = jit.translate(0, 1, &mut code_rw, &mut ctrl, &mem, &mut ps);
        assert_eq!(status, TRANSLATE_OK);
        assert_eq!(ps.jit_epoch.load(Ordering::Acquire), 1, "capacity flush bumps epoch");
        assert_eq!(ps.fault_count[0].load(Ordering::Acquire), 0);
        let count = ps.fault_count[1].load(Ordering::Acquire) as usize;
        assert!(count > 0 && count < MAX_FAULT_ENTRIES, "count={count}");
        assert!(entry_va >= CODE_EL1_VA_BASE);
        let el1_base = CTRL_OFF_FAULT_TABLE + CTRL_FAULT_HALF_SIZE;
        assert!(host_rip_at(&ctrl, el1_base) >= entry_va);
        assert_eq!(jit.cache.len(), 1);
        assert_eq!(jit.page_index.get(&0).map(Vec::len), Some(1));
    }

    /// `ldr x0, [x1]` in every word.
    fn loads(ram_size: usize) -> Vec<u8> {
        let mut ram = vec![0u8; ram_size];
        ram.as_chunks_mut::<4>().0.fill(0xf9400020u32.to_le_bytes());
        ram
    }

    #[test]
    fn blocks_that_follow_are_translated_ahead_within_the_page() {
        let mut ps = zeroed_priv();
        ps.sctlr_el1 = 0; // MMU off
        let mut ctrl = test_ctrl();
        let ram = loads(0x2000);
        let mem = SlicePhysMem { ram: &ram, ram_base: 0 };
        let mut code_rw = vec![0u8; 0x4000];
        let mut jit = JitService::new(1, false, luigi_x86::ALLOCATABLE.len());

        assert_eq!(
            jit.translate(0, 1, &mut code_rw, &mut ctrl, &mem, &mut ps).0,
            TRANSLATE_OK
        );
        assert_eq!(jit.translations, 1 + LOOKAHEAD as u64);
        let map_entry = |ctrl: &[u8], pc: u64| {
            let pa_key = block_pa_key(pc, 1, false, false, false);
            read_block_map_entry(ctrl, block_map_index(pc, pa_key))
        };
        for i in 0..=LOOKAHEAD as u64 {
            assert_ne!(
                map_entry(&ctrl, i * 4).host,
                0,
                "block {i} can be found without an exit"
            );
        }
        let (_, second) = jit.translate(4, 1, &mut code_rw, &mut ctrl, &mem, &mut ps);
        assert_eq!(second, map_entry(&ctrl, 4).host);
        assert_eq!(
            jit.translations,
            1 + LOOKAHEAD as u64,
            "the second block is a cache hit"
        );

        // The last block of a page leads to the next page, whose mapping nobody has checked.
        let before = jit.translations;
        jit.translate(0xFFC, 1, &mut code_rw, &mut ctrl, &mem, &mut ps);
        assert_eq!(jit.translations, before + 1);

        jit.invalidate(false, 0, &mut ctrl, &mut ps);
        assert!(
            jit.cache.is_empty(),
            "blocks translated ahead are invalidated with their page"
        );
    }

    #[test]
    fn translating_ahead_never_flushes() {
        let mut ps = zeroed_priv();
        ps.sctlr_el1 = 0;
        let mut ctrl = test_ctrl();
        let ram = loads(0x1000);
        let mem = SlicePhysMem { ram: &ram, ram_base: 0 };
        let mut code_rw = vec![0u8; 0x4000];
        let mut jit = JitService::new(1, false, luigi_x86::ALLOCATABLE.len());
        // Room for the fault entry of the requested block only.
        ps.fault_count[1].store(MAX_FAULT_ENTRIES as u32 - 1, Ordering::Release);
        let (status, entry_va) = jit.translate(0, 1, &mut code_rw, &mut ctrl, &mem, &mut ps);
        assert_eq!(status, TRANSLATE_OK);
        assert_eq!(
            ps.jit_epoch.load(Ordering::Acquire),
            0,
            "a flush would drop the requested block"
        );
        assert_eq!(jit.cache.len(), 1);
        assert_eq!(jit.cache.values().next().map(|b| b.entry_va), Some(entry_va));
    }

    #[test]
    fn invalidate_page_uses_index_and_clears_lookup_on_removal() {
        let mut ps = zeroed_priv();
        let mut jit = JitService::new(64, false, 10);
        let mut ctrl = test_ctrl();
        let key = |pc, pa| CacheKey {
            pc,
            pa,
            el: 1,
            mmu_on: false,
            tbi: false,
            fp_en: false,
        };
        let page_a = 0x1000u64;
        let page_b = 0x2000u64;
        let k1 = key(0x10, page_a + 0x10);
        let k2 = key(0x20, page_a + 0x20);
        let k3 = key(0x30, page_b + 0x30);
        for k in [k1, k2, k3] {
            let pa_page = k.pa & !0xFFF;
            let pa_key = block_pa_key(k.pa, k.el, k.mmu_on, k.tbi, k.fp_en);
            write_block_map_entry(&mut ctrl, k.pc, pa_key, 0x8000 + k.pc);
            jit.page_index.entry(pa_page).or_default().push(k);
            jit.cache.insert(
                k,
                CachedBlock {
                    entry_va: 0x8000 + k.pc,
                    pa_page,
                },
            );
        }
        let key_of = |k: &CacheKey| block_pa_key(k.pa, k.el, k.mmu_on, k.tbi, k.fp_en);
        let idx1 = block_map_index(k1.pc, key_of(&k1));
        let idx2 = block_map_index(k2.pc, key_of(&k2));
        let idx3 = block_map_index(k3.pc, key_of(&k3));
        assert!(
            idx1 != idx2 && idx1 != idx3 && idx2 != idx3,
            "hash collision in test setup"
        );

        jit.invalidate(false, 0x3000, &mut ctrl, &mut ps);
        assert_eq!(jit.cache.len(), 3);
        assert!(
            ctrl[CTRL_OFF_EL1_LOOKUP..CTRL_OFF_EL1_LOOKUP + 8]
                .iter()
                .all(|&b| b == 0)
        );
        assert_eq!(read_block_map_entry(&ctrl, idx1).host, 0x8000 + k1.pc);

        jit.invalidate(false, page_a + 0x123, &mut ctrl, &mut ps);
        assert!(!jit.cache.contains_key(&k1));
        assert!(!jit.cache.contains_key(&k2));
        assert!(jit.cache.contains_key(&k3));
        assert!(!jit.page_index.contains_key(&page_a));
        assert!(
            ctrl[CTRL_OFF_EL1_LOOKUP..CTRL_OFF_EL1_LOOKUP + 8]
                .iter()
                .all(|&b| b == 0xFF)
        );
        assert_eq!(read_block_map_entry(&ctrl, idx1).host, 0);
        assert_eq!(read_block_map_entry(&ctrl, idx2).host, 0);
        let e3 = read_block_map_entry(&ctrl, idx3);
        assert_eq!(e3.host, 0x8000 + k3.pc);
        assert_eq!(e3.pa_key, key_of(&k3));
        assert_eq!(e3.pc, k3.pc);

        jit.flush_all(&mut ctrl, &mut ps);
        assert!(jit.cache.is_empty());
        assert!(jit.page_index.is_empty());
        assert_eq!(read_block_map_entry(&ctrl, idx3).host, 0);
    }

    #[test]
    fn user_translations_are_shared_between_virtual_addresses() {
        const CODE: usize = 0x5000;
        let mut ram = vec![0u8; 0x6000];
        let mut put = |at: usize, v: u64| ram[at..at + 8].copy_from_slice(&v.to_le_bytes());
        // One table per level, and the code page mapped read-only at 0x7000 and at 0x9000.
        put(0x1000, 0x2003);
        put(0x2000, 0x3003);
        put(0x3000, 0x4003);
        let page = CODE as u64 | 1 << 10 | 3 << 8 | 3 << 6 | 3;
        put(0x4000 + 7 * 8, page);
        put(0x4000 + 9 * 8, page);
        put(CODE + 0x10, 0xd65f_03c0_1000_0000); // adr x0, . ; ret
        let mem = SlicePhysMem { ram: &ram, ram_base: 0 };
        let mut ps = zeroed_priv();
        ps.sctlr_el1 = 1;
        ps.tcr_el1 = 16 | 16 << 16 | 2 << 30;
        ps.ttbr0_el1 = 0x1000;
        let mut ctrl = test_ctrl();
        let mut code_rw = vec![0u8; CODE_EL1_SIZE + CODE_EL0_ALLOC_START + 4096];
        let mut jit = JitService::new(64, true, luigi_x86::ALLOCATABLE.len());

        let first = jit.translate(0x7010, 0, &mut code_rw, &mut ctrl, &mem, &mut ps);
        let second = jit.translate(0x9010, 0, &mut code_rw, &mut ctrl, &mem, &mut ps);
        assert_eq!(first.0, TRANSLATE_OK);
        assert_eq!(first, second);
        assert_eq!(jit.translations, 1);
        // The kernel keeps one translation per address.
        assert_eq!(
            jit.translate(0x7010, 1, &mut code_rw, &mut ctrl, &mem, &mut ps).0,
            TRANSLATE_OK
        );
        assert_eq!(
            jit.translate(0x9010, 1, &mut code_rw, &mut ctrl, &mem, &mut ps).0,
            TRANSLATE_OK
        );
        assert_eq!(jit.translations, 3);

        jit.invalidate(false, CODE as u64, &mut ctrl, &mut ps);
        assert!(jit.cache.is_empty());
    }

    #[test]
    fn block_pa_key_distinguishes_fields() {
        let base_pa = 0x0000_1234_5678_9ABC;
        let mut seen = std::collections::HashSet::new();
        for el in [0u8, 1, 0x5A, 0xFF] {
            for mmu_on in [false, true] {
                for tbi in [false, true] {
                    for fp_en in [false, true] {
                        for pa in [base_pa, base_pa | (1 << 47)] {
                            let key = block_pa_key(pa, el, mmu_on, tbi, fp_en);
                            assert_eq!(key & 0x0000_FFFF_FFFF_FFFF, pa & 0x0000_FFFF_FFFF_FFFF);
                            assert!(seen.insert(key), "duplicate packed key {key:#x}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn translate_fills_block_map_and_resets_clear_it() {
        let mut ps = zeroed_priv();
        ps.sctlr_el1 = 0;
        let mut ctrl = test_ctrl();
        let code = 0xf9400020u32.to_le_bytes(); // ldr x0, [x1]
        let mem = SlicePhysMem {
            ram: &code,
            ram_base: 0,
        };
        let mut code_rw = vec![0u8; 4096];
        let mut jit = JitService::new(1, false, luigi_x86::ALLOCATABLE.len());
        let pa_key = block_pa_key(0, 1, false, false, false);
        let idx = block_map_index(0, pa_key);

        let (status, entry_va) = jit.translate(0, 1, &mut code_rw, &mut ctrl, &mem, &mut ps);
        assert_eq!(status, TRANSLATE_OK);
        let entry = read_block_map_entry(&ctrl, idx);
        assert_eq!(entry.pc, 0);
        assert_eq!(entry.pa_key, pa_key);
        assert_eq!(entry.host, entry_va);

        // A cache hit rewrites the map entry too.
        clear_block_map(&mut ctrl);
        let (status, hit_va) = jit.translate(0, 1, &mut code_rw, &mut ctrl, &mem, &mut ps);
        assert_eq!(status, TRANSLATE_OK);
        assert_eq!(hit_va, entry_va);
        assert_eq!(read_block_map_entry(&ctrl, idx).host, entry_va);

        jit.request_flush(&mut ctrl);
        assert_eq!(read_block_map_entry(&ctrl, idx).host, 0);

        write_block_map_entry(&mut ctrl, 0, pa_key, entry_va);
        jit.flush_all(&mut ctrl, &mut ps);
        assert_eq!(read_block_map_entry(&ctrl, idx).host, 0);
    }
}
