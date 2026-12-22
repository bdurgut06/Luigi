//! Shadow 4-level x86-64 page-table management, ASID LRU roots, and chain-patch tracking.

use core::sync::atomic::{AtomicU32, Ordering};

use luigi_mmu::proto::{FEAT_PCID, PHYSMAP_FLUSH, VcpuPrivState};
use luigi_mmu::views::{PRIV_VA, code_exec_to_rw, pa_to_physmap};
use luigi_mmu::walk::TCR_A1;

use crate::arch::{invpcid, read_cr3, write_cr3};

const PTE_P: u64 = 1 << 0;
const PTE_RW: u64 = 1 << 1;
const PTE_US: u64 = 1 << 2;
const PTE_PS: u64 = 1 << 7;
const PTE_NX: u64 = 1 << 63;
const PTE_ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;

const WINDOW_PML4_IDX: usize = 256;
/// Number of PDPT entries inside `PML4[256]` occupied by the 128 GiB Luigi window (`PDPT[0..128]`).
/// Entries `PDPT[128..512]` (384 GiB starting at `0xFFFF_8020_0000_0000`) are guest-mapped!
const WINDOW_PDPT_END: usize = 128;
const USER_ROOT_SLOTS: usize = 16;
const MAX_CHAINS: usize = 65536;

#[derive(Clone, Copy)]
struct UserRoot {
    asid: u8,
    ttbr0_base: u64,
    pml4_pa: u64,
    pdpt256_pa: u64,
    pcid: u16,
    age: u64,
    valid: bool,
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
        }
    }
}

#[derive(Clone, Copy)]
struct ChainRecord {
    site_va: u64,
    orig_rel32: u32,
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
    /// Recorded cross-page direct chain patches so `TLBI`/`IC`/`SCTLR.M` can unlink them atomically.
    chains: [ChainRecord; MAX_CHAINS],
    chain_count: usize,
    /// `VcpuPrivState::jit_epoch` the chain records belong to.
    chain_epoch: u32,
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
    chains: [ChainRecord {
        site_va: 0,
        orig_rel32: 0,
    }; MAX_CHAINS],
    chain_count: 0,
    chain_epoch: 0,
};

/// Returns mutable access to the single-vCPU shadow page-table manager.
///
/// # Safety
/// The stub runs single-threaded per vCPU with interrupts disabled (`IF = 0`).
pub unsafe fn get() -> &'static mut ShadowState {
    // SAFETY: single-vCPU stub with IF=0.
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

        // Pick an invalid slot or the least-recently-used slot.
        let victim = self
            .user_roots
            .iter()
            .enumerate()
            .min_by_key(|(_, r)| if r.valid { r.age } else { 0 })
            .map(|(i, _)| i)
            .unwrap_or(0);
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
        };
        (pml4_pa, pcid)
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

    /// Maps a single guest leaf page (4 KiB or 2 MiB) into `pml4_pa`. Always sets `NX = 1` (P-1).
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
    ) {
        if self
            .try_map_leaf(pml4_pa, x86_va, gpa, writable, user, large_2m)
            .is_err()
        {
            // Pool exhausted: flush all non-window shadow roots and retry once.
            self.flush_all();
            let _ = self.try_map_leaf(pml4_pa, x86_va, gpa, writable, user, large_2m);
        }
        if pml4_pa == self.kernel_pml4_pa && el0_accessible_in_kernel {
            self.ttbr1_el0_count = self.ttbr1_el0_count.saturating_add(1);
        }
    }

    fn try_map_leaf(
        &mut self,
        pml4_pa: u64,
        x86_va: u64,
        gpa: u64,
        writable: bool,
        user: bool,
        large_2m: bool,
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
        let old = self.read_table_entry(pt_pa, i1);
        self.write_table_entry(pt_pa, i1, (gpa & !0xFFF) | leaf_flags);
        if (old & PTE_P) != 0 {
            crate::arch::invlpg(x86_va);
        }
        Ok(())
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

    /// Applies pending host memory-map changes (`VcpuPrivState::physmap_dirty`).
    ///
    /// This may drop the currently loaded root's mappings; the next guest access faults and maps them again.
    pub fn apply_physmap_changes(&mut self, priv_state: &VcpuPrivState) {
        let dirty = priv_state.physmap_dirty.swap(0, Ordering::AcqRel);
        if dirty == 0 {
            return;
        }
        self.sync_window_pdpt();
        if (dirty & PHYSMAP_FLUSH) != 0 {
            self.flush_all();
            clear_soft_tlb(priv_state.soft_tlb_va);
        }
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
    /// `cross_page` records the patch in `chains` so `TLBI`/`IC`/permission changes can unlink it. Same-page chains
    /// stay patched: both ends share the page's translation and permissions, and entry into the page re-checks at
    /// the dispatcher, so they never need unlinking.
    pub fn patch_chain(&mut self, site_va: u64, target_va: u64, cross_page: bool) {
        let Some(rw_va) = code_exec_to_rw(site_va) else {
            return;
        };
        self.drop_stale_chains();
        if cross_page && self.chain_count >= MAX_CHAINS {
            // Table full: unlink the old cross-page chains, then record this one instead of giving up.
            self.unpatch_all_chains();
        }
        // SAFETY: `rw_va` is the supervisor-writable alias of the 4-byte aligned `rel32` field.
        let field = unsafe { AtomicU32::from_ptr(rw_va as *mut u32) };
        let orig = field.load(Ordering::Relaxed);
        let rel = (target_va as i64 - (site_va as i64 + 4)) as i32 as u32;
        field.store(rel, Ordering::Release);
        if cross_page {
            self.chains[self.chain_count] = ChainRecord {
                site_va,
                orig_rel32: orig,
            };
            self.chain_count += 1;
        }
    }

    /// Unlinks every patched chain slot so subsequent branches re-enter the dispatcher and re-check permissions.
    pub fn unpatch_all_chains(&mut self) {
        self.drop_stale_chains();
        for i in (0..self.chain_count).rev() {
            let rec = self.chains[i];
            if let Some(rw_va) = code_exec_to_rw(rec.site_va) {
                // SAFETY: `rw_va` is the supervisor-writable alias of the 4-byte aligned `rel32` field.
                let field = unsafe { AtomicU32::from_ptr(rw_va as *mut u32) };
                field.store(rec.orig_rel32, Ordering::Release);
            }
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

/// The current ASID. `TCR_EL1.A1` selects which `TTBRx_EL1` holds it (Linux uses `TTBR1_EL1`).
fn current_asid(tcr: u64, ttbr0: u64, ttbr1: u64) -> u8 {
    let ttbr = if (tcr & TCR_A1) != 0 { ttbr1 } else { ttbr0 };
    (ttbr >> 48) as u8
}

/// Current code-cache generation, bumped by the host on every reset of the cache.
pub fn jit_epoch() -> u32 {
    // SAFETY: `PRIV_VA` is mapped for the whole lifetime of the stub, and the field is atomic.
    unsafe { (*core::ptr::addr_of!((*(PRIV_VA as *const VcpuPrivState)).jit_epoch)).load(Ordering::Acquire) }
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
        // SAFETY: `is_ram` confirmed `[pa, pa + 8)` is backed guest RAM mapped in `PHYSMAP_VA_BASE`.
        Some(unsafe { va.read_unaligned() })
    }
}

/// Invalidates all entries in the `LDTR`/`STTR` software TLB.
pub fn clear_soft_tlb(soft_tlb_va: u64) {
    // SAFETY: `soft_tlb_va` is a dedicated 4 KiB page (`CTRL_OFF_SOFT_TLB`).
    unsafe { core::ptr::write_bytes(soft_tlb_va as *mut u8, 0, luigi_mmu::views::CTRL_SOFT_TLB_SIZE) };
}

/// Clears all entries in a lookup table (setting `pc = u64::MAX`).
pub fn clear_lookup(lookup_va: u64) {
    let target = if lookup_va == luigi_mmu::views::EL0_LOOKUP_VA {
        luigi_mmu::views::EL0_LOOKUP_RW_VA
    } else {
        lookup_va
    };
    let entries = target as *mut u64;
    for i in 0..4096usize {
        // SAFETY: `target` is a supervisor-writable 64 KiB alias holding 4096 `(pc, host)` 16-byte entries.
        unsafe {
            entries.add(i * 2).write(u64::MAX);
            entries.add(i * 2 + 1).write(0);
        }
    }
}
