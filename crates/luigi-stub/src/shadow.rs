//! Shadow 4-level x86-64 page-table management, ASID LRU roots, and chain-patch tracking.

use core::sync::atomic::{AtomicU64, Ordering};

use luigi_mmu::proto::{CODE_FLUSH, FEAT_PCID, PHYSMAP_FLUSH, PHYSMAP_SYNC, VcpuPrivState};
use luigi_mmu::views::{
    EL0_LOOKUP_RW_VA, EL1_LOOKUP_VA, LOOKUP_ENTRIES, code_exec_to_rw, kernel_va_to_x86, pa_to_physmap, user_va_to_x86,
};
use luigi_mmu::walk::{TCR_A1, WalkResult};

use crate::arch::{invpcid, read_cr3, wrgsbase, write_cr3};

const PTE_P: u64 = 1 << 0;
const PTE_RW: u64 = 1 << 1;
const PTE_US: u64 = 1 << 2;
const PTE_PS: u64 = 1 << 7;
/// Software bit in a non-leaf entry: some leaf below it is only a piece of a guest block at least as large as the
/// range of this entry. A `TLBI` for any address in the block must drop all pieces, so it drops the whole range.
const PTE_SPLIT: u64 = 1 << 9;
const PTE_NX: u64 = 1 << 63;
const PTE_ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;

const WINDOW_PML4_IDX: usize = 256;
/// Number of PDPT entries inside `PML4[256]` occupied by the 128 GiB Luigi window (`PDPT[0..128]`).
/// Entries `PDPT[128..512]` (384 GiB starting at `0xFFFF_8020_0000_0000`) are guest-mapped!
const WINDOW_PDPT_END: usize = 128;
const USER_ROOT_SLOTS: usize = 16;
const MAX_CHAINS: usize = 65536;
/// How many used entries of a lookup table are remembered. Beyond that the whole table is cleared.
const LOOKUP_LOG: usize = 8192;
const _: () = assert!(LOOKUP_ENTRIES <= 1 << 16, "indices fit in u16");

#[derive(Clone, Copy)]
struct UserRoot {
    asid: u8,
    ttbr0_base: u64,
    pml4_pa: u64,
    pdpt256_pa: u64,
    pcid: u16,
    age: u64,
    valid: bool,
    /// The process used addresses that the direct form of the user view cannot reach. While this is false, the root
    /// maps nothing below guest address 2^47. Kept when the root is flushed, and found again by ASID and table.
    masked: bool,
}

impl UserRoot {
    const fn empty() -> UserRoot {
        UserRoot {
            asid: 0,
            ttbr0_base: 0,
            pml4_pa: 0,
            pdpt256_pa: 0,
            pcid: 0,
            age: 0,
            valid: false,
            masked: false,
        }
    }
}

#[derive(Clone, Copy)]
struct ChainRecord {
    site_va: u64,
    /// Guest address of the page that the branch goes to.
    target_page: u64,
    orig_rel32: u32,
}

/// Guest addresses that lookup entries and chains may lead to, as hashed bitmaps: `contains` can return true for an
/// address that was never inserted, but not the other way round.
struct CodeSet {
    /// 4 KiB pages, by the low bits of the page number.
    pages: [u64; 64],
    /// 2 MiB ranges with code that is mapped by a guest block. A `TLBI` for one address covers the whole block.
    blocks: [u64; 64],
    /// Code in a 1 GiB guest block.
    huge: bool,
    empty: bool,
}

enum CodeHit {
    None,
    Page,
    Block,
}

impl CodeSet {
    const fn new() -> CodeSet {
        CodeSet {
            pages: [0; 64],
            blocks: [0; 64],
            huge: false,
            empty: true,
        }
    }

    fn clear(&mut self) {
        if !self.empty {
            *self = CodeSet::new();
        }
    }

    const fn bit(number: u64) -> (usize, u64) {
        ((number >> 6) as usize & 63, 1 << (number & 63))
    }

    fn insert(&mut self, va: u64, page_size: u64) {
        self.empty = false;
        let (map, (word, mask)) = match page_size {
            0..0x20_0000 => (&mut self.pages, Self::bit(va >> 12)),
            0x20_0000..0x4000_0000 => (&mut self.blocks, Self::bit(va >> 21)),
            _ => {
                self.huge = true;
                return;
            }
        };
        map[word] |= mask;
    }

    fn lookup(&self, va: u64) -> CodeHit {
        let (word, mask) = Self::bit(va >> 21);
        if self.huge || (self.blocks[word] & mask) != 0 {
            return CodeHit::Block;
        }
        let (word, mask) = Self::bit(va >> 12);
        if (self.pages[word] & mask) != 0 {
            CodeHit::Page
        } else {
            CodeHit::None
        }
    }
}

/// True if `va` is translated by `TTBR1_EL1`.
const fn is_high(va: u64) -> bool {
    (va & (1 << 55)) != 0
}

/// Compares the page numbers of two addresses, ignoring the tag byte.
const fn same_page(a: u64, b: u64) -> bool {
    (a ^ b) & 0x00FF_FFFF_FFFF_F000 == 0
}

pub struct ShadowState {
    pool_va: u64,
    pool_pa: u64,
    pool_pages: u32,
    /// Pool watermark right after `flat_root`, `kernel_root`, and `user_roots`'s PML4 pages.
    pool_base_used: u32,
    pool_used: u32,
    flat_pml4_pa: u64,
    flat_pdpt256_pa: u64,
    kernel_pml4_pa: u64,
    kernel_pdpt256_pa: u64,
    kernel_ttbr1_base: u64,
    /// Number of EL0-accessible pages currently installed in `kernel_pml4_pa` (for free PAN toggles).
    pub ttbr1_el0_count: u32,
    /// Set when EL1 mapped a low-half (TTBR0) address into the kernel shadow root; TTBR0/ASID changes must flush it.
    pub kernel_low_used: bool,
    user_roots: [UserRoot; USER_ROOT_SLOTS],
    lru_clock: u64,
    features: u64,
    loaded_cr3: u64,
    loaded_gs: Option<u64>,
    /// Recorded cross-page direct chain patches so `TLBI`/`IC`/`SCTLR.M` can unlink them atomically.
    chains: [ChainRecord; MAX_CHAINS],
    chain_count: usize,
    /// `SharedState::jit_epoch` the chain records belong to.
    chain_epoch: u32,
    /// Code below bit 55 (`TTBR0_EL1`) and above it (`TTBR1_EL1`) that lookup entries and chains may lead to.
    low_code: CodeSet,
    high_code: CodeSet,
    /// EL1 ran code from a `TTBR0_EL1` address, so the EL1 lookup table and chains depend on `TTBR0_EL1` too.
    el1_low_code: bool,
    /// The EL1 lookup table holds blocks translated for `PSTATE.SP = 0`.
    el1_sp_el0: bool,
    /// The kernel root or EL1 code depends on a non-global `TTBR1_EL1` mapping, i.e. on the current ASID.
    kernel_non_global: bool,
    /// Used entries of the lookup tables of EL0 and EL1.
    lookup_logs: [LookupLog; 2],
}

static mut SHADOW: ShadowState = ShadowState {
    pool_va: 0,
    pool_pa: 0,
    pool_pages: 0,
    pool_base_used: 0,
    pool_used: 0,
    flat_pml4_pa: 0,
    flat_pdpt256_pa: 0,
    kernel_pml4_pa: 0,
    kernel_pdpt256_pa: 0,
    kernel_ttbr1_base: 0,
    ttbr1_el0_count: 0,
    kernel_low_used: false,
    user_roots: [UserRoot::empty(); USER_ROOT_SLOTS],
    lru_clock: 0,
    features: 0,
    loaded_cr3: 0,
    loaded_gs: None,
    chains: [ChainRecord {
        site_va: 0,
        target_page: 0,
        orig_rel32: 0,
    }; MAX_CHAINS],
    chain_count: 0,
    chain_epoch: 0,
    low_code: CodeSet::new(),
    high_code: CodeSet::new(),
    el1_low_code: false,
    el1_sp_el0: false,
    kernel_non_global: false,
    lookup_logs: [LookupLog::FULL; 2],
};

/// Returns mutable access to this vCPU's shadow page-table manager.
///
/// # Safety
/// The shadow state is private to this vCPU, and the stub runs with interrupts disabled (`IF = 0`).
pub unsafe fn get() -> &'static mut ShadowState {
    // SAFETY: `SHADOW` is private to this vCPU's stub copy and the stub runs with IF=0.
    unsafe { &mut *core::ptr::addr_of_mut!(SHADOW) }
}

impl ShadowState {
    /// Initializes shadow roots using the page-table pool prepared by `luigi-vmm`.
    pub fn init(&mut self, priv_state: &VcpuPrivState) {
        self.pool_va = priv_state.pt_pool_va;
        self.pool_pa = priv_state.pt_pool_pa;
        self.pool_pages = priv_state.pt_pool_pages;
        self.pool_used = priv_state.pt_pool_used;
        self.flat_pml4_pa = priv_state.flat_pml4_pa;
        self.flat_pdpt256_pa = priv_state.window_pdpt_pa;
        self.features = priv_state.features;
        self.loaded_cr3 = read_cr3() & (PTE_ADDR_MASK | 0xFFF);
        self.loaded_gs = None;

        // After a vCPU reset the flat root still points at tables from the previous run, but `pool_used` was just
        // rewound and those pages are about to be reused. Drop the old entries before allocating anything.
        self.clear_root_guest_entries(self.flat_pml4_pa, self.flat_pdpt256_pa);
        invpcid(self.features, 2, 0, 0);
        self.kernel_ttbr1_base = 0;
        self.ttbr1_el0_count = 0;
        self.kernel_low_used = false;
        self.lru_clock = 0;
        self.chain_count = 0;
        self.chain_epoch = jit_epoch();
        self.low_code.clear();
        self.high_code.clear();
        self.el1_low_code = false;
        self.el1_sp_el0 = false;
        self.kernel_non_global = false;

        let pml4_256_flags = PTE_P | PTE_RW | PTE_US;
        let (k_pml4, k_pdpt) = self.new_root_with_window(pml4_256_flags);
        self.kernel_pml4_pa = k_pml4;
        self.kernel_pdpt256_pa = k_pdpt;

        for i in 0..USER_ROOT_SLOTS {
            let (pa, pdpt) = self.new_root_with_window(pml4_256_flags);
            self.user_roots[i] = UserRoot {
                asid: 0,
                ttbr0_base: 0,
                pml4_pa: pa,
                pdpt256_pa: pdpt,
                pcid: if (self.features & FEAT_PCID) != 0 {
                    (3 + i) as u16
                } else {
                    0
                },
                age: 0,
                valid: false,
                masked: false,
            };
        }
        self.pool_base_used = self.pool_used;
    }

    /// Allocates a new `(pml4_pa, pdpt256_pa)` sharing only the 128 GiB window entries `PDPT[0..128]`.
    fn new_root_with_window(&mut self, pml4_256_flags: u64) -> (u64, u64) {
        let pml4 = self.alloc_page().expect("PT pool too small for PML4");
        let pdpt = self.alloc_page().expect("PT pool too small for PDPT[256]");
        for i3 in 0..WINDOW_PDPT_END {
            let e = self.read_table_entry(self.flat_pdpt256_pa, i3);
            self.write_table_entry(pdpt, i3, e);
        }
        self.write_table_entry(pml4, WINDOW_PML4_IDX, pdpt | pml4_256_flags);
        (pml4, pdpt)
    }

    #[inline]
    fn pa_to_va(&self, pa: u64) -> u64 {
        self.pool_va + (pa - self.pool_pa)
    }

    fn alloc_page(&mut self) -> Option<u64> {
        if self.pool_used >= self.pool_pages {
            return None;
        }
        let idx = self.pool_used;
        self.pool_used += 1;
        let va = self.pool_va + (idx as u64) * 4096;
        let pa = self.pool_pa + (idx as u64) * 4096;
        // SAFETY: `va` is a freshly claimed 4 KiB page inside our mapped PT pool.
        unsafe { core::ptr::write_bytes(va as *mut u8, 0, 4096) };
        Some(pa)
    }

    fn read_table_entry(&self, table_pa: u64, idx: usize) -> u64 {
        let va = self.pa_to_va(table_pa) as *const u64;
        // SAFETY: `table_pa` is a valid page in the PT pool and `idx < 512`.
        unsafe { va.add(idx).read() }
    }

    fn write_table_entry(&mut self, table_pa: u64, idx: usize, val: u64) {
        let va = self.pa_to_va(table_pa) as *mut u64;
        // SAFETY: `table_pa` is a valid page in the PT pool and `idx < 512`.
        unsafe { va.add(idx).write(val) };
    }

    fn clear_root_guest_entries(&mut self, pml4_pa: u64, pdpt256_pa: u64) {
        for idx in 0..512 {
            if idx != WINDOW_PML4_IDX {
                self.write_table_entry(pml4_pa, idx, 0);
            }
        }
        // Clear guest-mapped upper slice of PML4[256] (`0xFFFF_8020_0000_0000..0xFFFF_8080_0000_0000`),
        // preserving the shared 128 GiB window in `PDPT[0..128]`.
        for i3 in WINDOW_PDPT_END..512 {
            self.write_table_entry(pdpt256_pa, i3, 0);
        }
    }

    /// Returns `(root_pml4_pa, pcid)` for the given `(mmu_on, el, ttbr0, ttbr1)`.
    pub fn active_root(&mut self, mmu_on: bool, el: u8, tcr: u64, ttbr0: u64, ttbr1: u64) -> (u64, u16) {
        if !mmu_on {
            let pcid = if (self.features & FEAT_PCID) != 0 { 1 } else { 0 };
            return (self.flat_pml4_pa, pcid);
        }
        if el == 1 {
            let base = ttbr1 & 0x0000_FFFF_FFFF_F000;
            if base != self.kernel_ttbr1_base {
                self.flush_kernel();
                self.kernel_ttbr1_base = base;
            }
            let pcid = if (self.features & FEAT_PCID) != 0 { 2 } else { 0 };
            return (self.kernel_pml4_pa, pcid);
        }
        // EL0: look up or allocate an ASID-tagged user root.
        let asid = current_asid(tcr, ttbr0, ttbr1);
        let base = ttbr0 & 0x0000_FFFF_FFFF_F000;
        self.lru_clock = self.lru_clock.wrapping_add(1);
        let clock = self.lru_clock;

        if let Some(slot) = self
            .user_roots
            .iter_mut()
            .find(|r| r.valid && r.asid == asid && r.ttbr0_base == base)
        {
            slot.age = clock;
            return (slot.pml4_pa, slot.pcid);
        }

        // Take the slot that a flush took away from this address space, an invalid one, or the least recently used one.
        let previous = self
            .user_roots
            .iter()
            .position(|r| !r.valid && r.asid == asid && r.ttbr0_base == base);
        let masked = previous.is_some_and(|i| self.user_roots[i].masked);
        let victim = previous.unwrap_or_else(|| {
            self.user_roots
                .iter()
                .enumerate()
                .min_by_key(|(_, r)| if r.valid { r.age } else { 0 })
                .map_or(0, |(i, _)| i)
        });
        let pml4_pa = self.user_roots[victim].pml4_pa;
        let pdpt256_pa = self.user_roots[victim].pdpt256_pa;
        let pcid = self.user_roots[victim].pcid;
        self.clear_root_guest_entries(pml4_pa, pdpt256_pa);
        invpcid(self.features, 1, pcid, 0);
        self.user_roots[victim] = UserRoot {
            asid,
            ttbr0_base: base,
            pml4_pa,
            pdpt256_pa,
            pcid,
            age: clock,
            valid: true,
            masked,
        };
        (pml4_pa, pcid)
    }

    /// Updates [`VcpuPrivState::user_direct`] for the current address space, before looking up EL0 code.
    pub fn select_user_form(&mut self, priv_state: &mut VcpuPrivState) {
        if priv_state.gs_offset_checked == 0 {
            return;
        }
        let (root, _) = self.active_root(true, 0, priv_state.tcr_el1, priv_state.ttbr0_el1, priv_state.ttbr1_el1);
        let masked = self.user_roots.iter().any(|r| r.pml4_pa == root && r.masked);
        priv_state.user_direct = !masked as u8;
    }

    /// Keeps the EL1 lookup table to blocks translated for the current `PSTATE.SP`, before looking up EL1 code.
    /// Chains never leave a form, because `PSTATE.SP` only changes in the dispatcher.
    pub fn select_kernel_form(&mut self, priv_state: &VcpuPrivState) {
        let sp_el0 = priv_state.pstate & 1 == 0;
        if self.el1_sp_el0 != sp_el0 {
            self.el1_sp_el0 = sp_el0;
            self.clear_lookup(1);
        }
    }

    /// Switches the current address space from the direct form of the user view to the masked one.
    pub fn leave_direct_form(&mut self, priv_state: &mut VcpuPrivState) {
        let (root, _) = self.active_root(true, 0, priv_state.tcr_el1, priv_state.ttbr0_el1, priv_state.ttbr1_el1);
        if let Some(slot) = self.user_roots.iter_mut().find(|r| r.pml4_pa == root) {
            slot.masked = true;
        }
        priv_state.user_direct = 0;
        // Chains only lead to blocks of the same form, so the lookup table is the only way back to the old ones.
        self.clear_lookup(0);
    }

    /// Loads CR3 for `(pml4_pa, pcid)`. Uses bit 63 (no-flush) when PCID is supported and skips redundant writes.
    pub fn load_cr3(&mut self, pml4_pa: u64, pcid: u16) {
        let target = if (self.features & FEAT_PCID) != 0 {
            (pml4_pa & PTE_ADDR_MASK) | (pcid as u64)
        } else {
            pml4_pa & PTE_ADDR_MASK
        };
        if target == self.loaded_cr3 {
            return;
        }
        self.loaded_cr3 = target;
        if (self.features & FEAT_PCID) != 0 {
            write_cr3(target | (1u64 << 63));
        } else {
            write_cr3(target);
        }
    }

    /// Sets `GS.base`, skipping redundant writes.
    pub fn load_gs(&mut self, base: u64) {
        if self.loaded_gs != Some(base) {
            self.loaded_gs = Some(base);
            wrgsbase(base);
        }
    }

    /// Maps a single guest leaf page (4 KiB or 2 MiB) into `pml4_pa`. Always sets `NX = 1` (P-1).
    ///
    /// `guest_size` is the size of the guest page or block that the leaf is (a piece of).
    #[allow(clippy::too_many_arguments)]
    pub fn map_leaf(
        &mut self,
        pml4_pa: u64,
        x86_va: u64,
        gpa: u64,
        writable: bool,
        user: bool,
        large_2m: bool,
        el0_accessible_in_kernel: bool,
        guest_size: u64,
    ) {
        if self
            .try_map_leaf(pml4_pa, x86_va, gpa, writable, user, large_2m, guest_size)
            .is_err()
        {
            // Pool exhausted: flush all non-window shadow roots and retry once.
            self.flush_all();
            let _ = self.try_map_leaf(pml4_pa, x86_va, gpa, writable, user, large_2m, guest_size);
        }
        if pml4_pa == self.kernel_pml4_pa && el0_accessible_in_kernel {
            self.ttbr1_el0_count = self.ttbr1_el0_count.saturating_add(1);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_map_leaf(
        &mut self,
        pml4_pa: u64,
        x86_va: u64,
        gpa: u64,
        writable: bool,
        user: bool,
        large_2m: bool,
        guest_size: u64,
    ) -> Result<(), ()> {
        let i4 = ((x86_va >> 39) & 0x1FF) as usize;
        let i3 = ((x86_va >> 30) & 0x1FF) as usize;
        let i2 = ((x86_va >> 21) & 0x1FF) as usize;
        let i1 = ((x86_va >> 12) & 0x1FF) as usize;
        if i4 == WINDOW_PML4_IDX && i3 < WINDOW_PDPT_END {
            return Err(());
        }

        let pdpt_pa = self.ensure_table(pml4_pa, i4)?;
        let pd_pa = self.ensure_table(pdpt_pa, i3)?;
        if guest_size >= (1 << 30) {
            self.mark_split(pdpt_pa, i3);
        }

        let leaf_flags = PTE_P | if writable { PTE_RW } else { 0 } | if user { PTE_US } else { 0 } | PTE_NX;

        if large_2m {
            let entry = self.read_table_entry(pd_pa, i2);
            // Don't overwrite an existing 4 KiB table with a 2 MiB leaf.
            if (entry & PTE_P) == 0 || (entry & PTE_PS) != 0 {
                self.write_table_entry(pd_pa, i2, (gpa & !0x1F_FFFF) | leaf_flags | PTE_PS);
                if (entry & PTE_P) != 0 {
                    crate::arch::invlpg(x86_va);
                }
                return Ok(());
            }
        }

        let pt_pa = self.ensure_table(pd_pa, i2)?;
        if guest_size >= (2 << 20) {
            self.mark_split(pd_pa, i2);
        }
        let old = self.read_table_entry(pt_pa, i1);
        self.write_table_entry(pt_pa, i1, (gpa & !0xFFF) | leaf_flags);
        if (old & PTE_P) != 0 {
            crate::arch::invlpg(x86_va);
        }
        Ok(())
    }

    fn mark_split(&mut self, table_pa: u64, idx: usize) {
        let entry = self.read_table_entry(table_pa, idx);
        self.write_table_entry(table_pa, idx, entry | PTE_SPLIT);
    }

    /// Removes the leaf that maps `x86_va` from `pml4_pa`, together with all other pieces of the same guest block.
    fn unmap_leaf(&mut self, pml4_pa: u64, pcid: u16, x86_va: u64) {
        let i4 = ((x86_va >> 39) & 0x1FF) as usize;
        let mut table = self.read_table_entry(pml4_pa, i4);
        if (table & PTE_P) == 0 || (i4 == WINDOW_PML4_IDX && ((x86_va >> 30) & 0x1FF) < WINDOW_PDPT_END as u64) {
            return;
        }
        for shift in [30, 21, 12] {
            let table_pa = table & PTE_ADDR_MASK;
            let idx = ((x86_va >> shift) & 0x1FF) as usize;
            let entry = self.read_table_entry(table_pa, idx);
            if (entry & PTE_P) == 0 {
                return;
            }
            if shift == 12 || (entry & PTE_PS) != 0 {
                self.write_table_entry(table_pa, idx, 0);
                invpcid(self.features, 0, pcid, x86_va);
                return;
            }
            if (entry & PTE_SPLIT) != 0 {
                self.write_table_entry(table_pa, idx, 0);
                invpcid(self.features, 1, pcid, 0);
                return;
            }
            table = entry;
        }
    }

    /// `TLBI VAE1` and its variants: drops everything derived from the translation of `va`.
    ///
    /// This ignores the ASID in the operand, because global entries match every ASID.
    pub fn flush_va(&mut self, priv_state: &VcpuPrivState, va: u64) {
        clear_soft_tlb(priv_state.soft_tlb_va);
        let high = is_high(va);
        if high {
            if let Some(x86_va) = kernel_va_to_x86(va) {
                let pcid = if (self.features & FEAT_PCID) != 0 { 2 } else { 0 };
                self.unmap_leaf(self.kernel_pml4_pa, pcid, x86_va);
            }
        } else {
            if let Some(x86_va) = user_va_to_x86(va, true) {
                for i in 0..USER_ROOT_SLOTS {
                    let UserRoot {
                        valid, pml4_pa, pcid, ..
                    } = self.user_roots[i];
                    if valid {
                        self.unmap_leaf(pml4_pa, pcid, x86_va);
                    }
                }
            }
            if self.kernel_low_used {
                self.flush_kernel();
            }
        }

        let code = if high { &self.high_code } else { &self.low_code };
        match code.lookup(va) {
            CodeHit::None => {}
            CodeHit::Page => {
                clear_lookup_page(1, va);
                if !high {
                    clear_lookup_page(0, va);
                }
                self.unpatch_chains_to(va);
            }
            CodeHit::Block => self.flush_code(),
        }
    }

    /// `TLBI VMALLE1`: drops everything derived from any translation.
    pub fn flush_everything(&mut self, priv_state: &VcpuPrivState) {
        self.flush_all();
        clear_soft_tlb(priv_state.soft_tlb_va);
        self.flush_code();
        self.kernel_non_global = false;
    }

    /// Drops what depends on the current user address space (`TTBR0_EL1` and the ASID) and is not tagged with it.
    pub fn leave_user_space(&mut self, priv_state: &VcpuPrivState) {
        clear_soft_tlb(priv_state.soft_tlb_va);
        if self.kernel_low_used || self.kernel_non_global {
            self.flush_kernel();
        }
        if self.el1_low_code || self.kernel_non_global {
            self.flush_code();
        } else if !self.low_code.empty {
            // Only EL0 ran this code, and EL0 code has no recorded chains.
            self.clear_lookup(0);
            self.low_code.clear();
        }
    }

    /// Notes that the entry for `pc` in the lookup table of `el` is about to be used.
    pub fn log_lookup(&mut self, el: u8, pc: u64) {
        let log = &mut self.lookup_logs[(el != 0) as usize];
        if log.len < LOOKUP_LOG {
            log.entries[log.len] = ((pc >> 2) as usize & (LOOKUP_ENTRIES - 1)) as u16;
            log.len += 1;
        } else {
            log.len = LOOKUP_LOG + 1;
        }
    }

    /// Enters the block of `pc` (a multiple of 4) at `host` into the lookup table of `el`.
    pub fn lookup_store(&mut self, el: u8, pc: u64, host: u64) {
        self.log_lookup(el, pc);
        write_lookup(el, (pc >> 2) as usize & (LOOKUP_ENTRIES - 1), pc, host);
    }

    /// Empties the lookup table of `el`.
    pub fn clear_lookup(&mut self, el: u8) {
        let log = &mut self.lookup_logs[(el != 0) as usize];
        if log.len <= LOOKUP_LOG {
            for &idx in &log.entries[..log.len] {
                write_lookup(el, idx as usize, u64::MAX, 0);
            }
        } else {
            for idx in 0..LOOKUP_ENTRIES {
                write_lookup(el, idx, u64::MAX, 0);
            }
        }
        log.len = 0;
    }

    /// Unlinks all recorded chains and empties both lookup tables, so that every page entered from now on is walked
    /// and checked again.
    pub fn flush_code(&mut self) {
        self.unpatch_all_chains();
        self.clear_lookup(1);
        self.clear_lookup(0);
        self.low_code.clear();
        self.high_code.clear();
        self.el1_low_code = false;
    }

    /// Records that lookup entries or chains may lead to `pc`, which `page` translates.
    pub fn note_code(&mut self, el: u8, pc: u64, page: &WalkResult) {
        if is_high(pc) {
            self.high_code.insert(pc, page.page_size);
            self.kernel_non_global |= !page.global;
        } else {
            self.low_code.insert(pc, page.page_size);
            self.el1_low_code |= el != 0;
        }
    }

    /// Records that the kernel root maps `va`, which `page` translates.
    pub fn note_kernel_leaf(&mut self, va: u64, page: &WalkResult) {
        if is_high(va) {
            self.kernel_non_global |= !page.global;
        } else {
            self.kernel_low_used = true;
        }
    }

    fn ensure_table(&mut self, parent_pa: u64, idx: usize) -> Result<u64, ()> {
        let entry = self.read_table_entry(parent_pa, idx);
        if (entry & PTE_P) != 0 && (entry & PTE_PS) == 0 {
            return Ok(entry & PTE_ADDR_MASK);
        }
        let child_pa = self.alloc_page().ok_or(())?;
        self.write_table_entry(parent_pa, idx, child_pa | PTE_P | PTE_RW | PTE_US);
        if (entry & PTE_PS) != 0 {
            invpcid(self.features, 2, 0, 0);
        }
        Ok(child_pa)
    }

    /// Re-copies the shared window `PDPT[0..128]` into kernel and user shadow roots after host RAM map/unmap.
    pub fn sync_window_pdpt(&mut self) {
        for i3 in 0..WINDOW_PDPT_END {
            let e = self.read_table_entry(self.flat_pdpt256_pa, i3);
            self.write_table_entry(self.kernel_pdpt256_pa, i3, e);
            for i in 0..USER_ROOT_SLOTS {
                let pdpt = self.user_roots[i].pdpt256_pa;
                self.write_table_entry(pdpt, i3, e);
            }
        }
        invpcid(self.features, 2, 0, 0);
    }

    /// Applies pending host memory-map changes (`VcpuPrivState::physmap_dirty`). Returns true if there were any.
    ///
    /// This may drop the currently loaded root's mappings; the next guest access faults and maps them again.
    pub fn apply_physmap_changes(&mut self, priv_state: &VcpuPrivState) -> bool {
        let dirty = priv_state.physmap_dirty.swap(0, Ordering::AcqRel);
        if dirty == 0 {
            return false;
        }
        if (dirty & (PHYSMAP_SYNC | PHYSMAP_FLUSH)) != 0 {
            self.sync_window_pdpt();
        }
        if (dirty & PHYSMAP_FLUSH) != 0 {
            self.flush_all();
            clear_soft_tlb(priv_state.soft_tlb_va);
        }
        if (dirty & CODE_FLUSH) != 0 {
            self.flush_code();
            clear_soft_tlb(priv_state.soft_tlb_va);
        }
        true
    }

    /// Flushes `flat`, `kernel`, and all `user` shadow roots and resets the PT pool.
    pub fn flush_all(&mut self) {
        self.clear_root_guest_entries(self.flat_pml4_pa, self.flat_pdpt256_pa);
        self.clear_root_guest_entries(self.kernel_pml4_pa, self.kernel_pdpt256_pa);
        self.ttbr1_el0_count = 0;
        self.kernel_low_used = false;
        for i in 0..USER_ROOT_SLOTS {
            let pa = self.user_roots[i].pml4_pa;
            let pdpt = self.user_roots[i].pdpt256_pa;
            self.clear_root_guest_entries(pa, pdpt);
            self.user_roots[i].valid = false;
        }
        self.pool_used = self.pool_base_used;
        invpcid(self.features, 2, 0, 0);
    }

    /// Flushes the kernel (TTBR1) shadow root.
    pub fn flush_kernel(&mut self) {
        self.clear_root_guest_entries(self.kernel_pml4_pa, self.kernel_pdpt256_pa);
        self.ttbr1_el0_count = 0;
        self.kernel_low_used = false;
        let pcid = if (self.features & FEAT_PCID) != 0 { 2 } else { 0 };
        invpcid(self.features, 1, pcid, 0);
    }

    /// Flushes all user-view shadow roots matching `asid`.
    pub fn flush_asid(&mut self, asid: u8) {
        for i in 0..USER_ROOT_SLOTS {
            if self.user_roots[i].valid && self.user_roots[i].asid == asid {
                let pa = self.user_roots[i].pml4_pa;
                let pdpt = self.user_roots[i].pdpt256_pa;
                let pcid = self.user_roots[i].pcid;
                self.clear_root_guest_entries(pa, pdpt);
                self.user_roots[i].valid = false;
                invpcid(self.features, 1, pcid, 0);
            }
        }
    }

    /// Patches a direct branch's `rel32` field through `CODE_RW_VA_BASE`.
    ///
    /// `cross_page` records the patch in `chains` so `TLBI`/`IC`/permission changes to the page of the guest address
    /// `target_pc` can unlink it. Same-page chains
    /// stay patched: both ends share the page's translation and permissions, and entry into the page re-checks at
    /// the dispatcher, so they never need unlinking.
    pub fn patch_chain(&mut self, site_va: u64, target_va: u64, target_pc: u64, cross_page: bool) {
        let Some(rw_va) = code_exec_to_rw(site_va) else {
            return;
        };
        self.drop_stale_chains();
        if cross_page && self.chain_count >= MAX_CHAINS {
            // Table full: unlink the old cross-page chains, then record this one instead of giving up.
            self.unpatch_all_chains();
        }
        let rel = (target_va as i64 - (site_va as i64 + 4)) as i32 as u32;
        let orig = write_rel32(rw_va, rel);
        if cross_page {
            self.chains[self.chain_count] = ChainRecord {
                site_va,
                target_page: target_pc & !0xFFF,
                orig_rel32: orig,
            };
            self.chain_count += 1;
            self.el1_low_code |= !is_high(target_pc);
        }
    }

    /// Unlinks the recorded chains that lead to the page of `va`.
    fn unpatch_chains_to(&mut self, va: u64) {
        self.drop_stale_chains();
        let mut i = 0;
        while i < self.chain_count {
            if same_page(self.chains[i].target_page, va) {
                unpatch(&self.chains[i]);
                self.chain_count -= 1;
                self.chains[i] = self.chains[self.chain_count];
            } else {
                i += 1;
            }
        }
    }

    /// Unlinks every patched chain slot so subsequent branches re-enter the dispatcher and re-check permissions.
    pub fn unpatch_all_chains(&mut self) {
        self.drop_stale_chains();
        for i in (0..self.chain_count).rev() {
            unpatch(&self.chains[i]);
        }
        self.chain_count = 0;
    }

    /// Forgets chain records from before the last code-cache reset: their sites now hold unrelated new code.
    fn drop_stale_chains(&mut self) {
        let epoch = jit_epoch();
        if self.chain_epoch != epoch {
            self.chain_epoch = epoch;
            self.chain_count = 0;
        }
    }
}

/// Restores the original jump of a patched chain.
fn unpatch(rec: &ChainRecord) {
    if let Some(rw_va) = code_exec_to_rw(rec.site_va) {
        write_rel32(rw_va, rec.orig_rel32);
    }
}

/// Replaces the `rel32` field at `rw_va` and returns its old value. The code generator keeps the field within one
/// aligned 8-byte word, which is stored as a whole, so that other vCPUs see the old or the new jump.
fn write_rel32(rw_va: u64, rel: u32) -> u32 {
    let shift = 8 * (rw_va % 8);
    // SAFETY: `rw_va` is the supervisor-writable alias of a `rel32` field, whose aligned 8-byte word is in the same
    // page. Only the field changes; concurrent patches of this word are patches of this field.
    let word = unsafe { AtomicU64::from_ptr((rw_va & !7) as *mut u64) };
    let old = word.load(Ordering::Relaxed);
    let mask = u64::from(u32::MAX) << shift;
    word.store((old & !mask) | u64::from(rel) << shift, Ordering::Release);
    (old >> shift) as u32
}

/// The current ASID. `TCR_EL1.A1` selects which `TTBRx_EL1` holds it (Linux uses `TTBR1_EL1`).
fn current_asid(tcr: u64, ttbr0: u64, ttbr1: u64) -> u8 {
    let ttbr = if (tcr & TCR_A1) != 0 { ttbr1 } else { ttbr0 };
    (ttbr >> 48) as u8
}

/// Current code-cache generation, bumped by the host on every reset of the cache.
pub fn jit_epoch() -> u32 {
    crate::shared().jit_epoch.load(Ordering::Acquire)
}

/// `PhysReader` reading guest physical memory through the window's linear physmap.
pub struct PhysmapReader<'a> {
    pub priv_state: &'a VcpuPrivState,
}

impl luigi_mmu::PhysReader for PhysmapReader<'_> {
    fn read_u64(&self, pa: u64) -> Option<u64> {
        if !self.priv_state.is_ram(pa, 8) {
            return None;
        }
        let va = pa_to_physmap(pa) as *const u64;
        // SAFETY: `is_ram` confirmed `[pa, pa + 8)` is backed guest RAM mapped in `PHYSMAP_VA_BASE`. Guest page
        // tables are shared with other vCPUs, so an aligned descriptor must be read in one 8-byte load.
        Some(unsafe {
            if pa.is_multiple_of(8) {
                va.read_volatile()
            } else {
                va.read_unaligned()
            }
        })
    }
}

/// Invalidates all entries in the `LDTR`/`STTR` software TLB.
pub fn clear_soft_tlb(soft_tlb_va: u64) {
    // SAFETY: `soft_tlb_va` is the dedicated area at `CTRL_OFF_SOFT_TLB`, of this size.
    unsafe { core::ptr::write_bytes(soft_tlb_va as *mut u8, 0, luigi_mmu::views::CTRL_SOFT_TLB_SIZE) };
}

/// The supervisor-writable address of the lookup table of `el`.
fn lookup_rw(el: u8) -> *mut u64 {
    if el == 0 {
        EL0_LOOKUP_RW_VA as *mut u64
    } else {
        EL1_LOOKUP_VA as *mut u64
    }
}

/// Writes entry `idx` of the lookup table of `el`.
fn write_lookup(el: u8, idx: usize, pc: u64, host: u64) {
    assert!(idx < LOOKUP_ENTRIES);
    let entry = lookup_rw(el).wrapping_add(idx * 2);
    // SAFETY: `entry` is one of the `LOOKUP_ENTRIES` 16-byte `(pc, host)` entries, through a supervisor-writable mapping.
    unsafe {
        entry.write_volatile(pc);
        entry.add(1).write_volatile(host);
    }
}

/// Clears the entries of a lookup table for code in the page of `va`.
fn clear_lookup_page(el: u8, va: u64) {
    // The index is the low bits of the instruction number, so a page has 1024 consecutive entries.
    let first = ((va >> 12) as usize * 1024) & (LOOKUP_ENTRIES - 1);
    for i in first..first + 1024 {
        // SAFETY: `i` is below `LOOKUP_ENTRIES`, a multiple of 1024.
        if same_page(unsafe { lookup_rw(el).add(i * 2).read_volatile() }, va) {
            write_lookup(el, i, u64::MAX, 0);
        }
    }
}

/// Which entries of a lookup table may be in use, so that clearing it costs no more than filling it did.
struct LookupLog {
    entries: [u16; LOOKUP_LOG],
    /// Number of logged entries; `LOOKUP_LOG + 1` if there were too many to log.
    len: usize,
}

impl LookupLog {
    /// Everything has to be cleared, as at boot.
    const FULL: Self = Self {
        entries: [0; LOOKUP_LOG],
        len: LOOKUP_LOG + 1,
    };
}
