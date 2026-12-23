//! Builds the initial 4-level x86-64 page tables covering the 128 GiB Luigi window before KVM entry.

use luigi_mmu::views::{
    CODE_EL0_SIZE, CODE_EL0_VA_BASE, CODE_EL1_SIZE, CODE_EL1_VA_BASE, CODE_GPA_BASE, CODE_RW_SIZE, CODE_RW_VA_BASE,
    CTRL_CTX_SIZE, CTRL_EL0_STACK_SIZE, CTRL_GPA_BASE, CTRL_LOOKUP_SIZE, CTRL_OFF_CTX, CTRL_OFF_EL0_LOOKUP,
    CTRL_OFF_EL0_STACK, CTRL_OFF_PT_POOL, CTRL_PT_POOL_SIZE, CTRL_SIZE, CTRL_VA_BASE, CTX_ALIAS_VA_BASE,
    EL0_LOOKUP_RW_VA, PHYSMAP_MAX_SIZE, PHYSMAP_VA_BASE, PROFILE_GPA_BASE, PROFILE_SIZE, PROFILE_VA_BASE, RAM_GPA_BASE,
    STUB_SIZE, STUB_VA_BASE, ctrl_gpa, ctrl_page_is_shared, stub_gpa,
};

/// Number of 4 KiB pages at the start of the PT pool reserved exclusively for host-side page tables
/// (`flat_pml4_pa`, `window_pdpt_pa`, and dynamic physmap mappings) in [`crate::ExternalMachine`].
///
/// The in-VM stub's shadow page-table allocator starts at `HOST_PT_POOL_PAGES` so late host `map_memory`
/// or `unmap_memory` calls never collide with stub allocations.
pub const HOST_PT_POOL_PAGES: u32 = 1024;

use crate::elf::{Elf, PF_W, PF_X};

const PTE_P: u64 = 1 << 0;
const PTE_RW: u64 = 1 << 1;
const PTE_US: u64 = 1 << 2;
const PTE_PS: u64 = 1 << 7;
const PTE_G: u64 = 1 << 8;
const PTE_NX: u64 = 1 << 63;
const PTE_ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;

struct Pool<'a> {
    ctrl: &'a mut [u8],
    pool_gpa: u64,
    used: u32,
    cap: u32,
}

impl Pool<'_> {
    fn try_alloc_page(&mut self) -> Result<u64, &'static str> {
        if self.used >= self.cap {
            return Err("host PT pool exhausted");
        }
        let idx = self.used;
        self.used += 1;
        let off = CTRL_OFF_PT_POOL + (idx as usize) * 4096;
        self.ctrl[off..off + 4096].fill(0);
        Ok(self.pool_gpa + (idx as u64) * 4096)
    }

    fn alloc_page(&mut self) -> u64 {
        self.try_alloc_page().expect("initial PT pool exhausted")
    }

    fn read_entry(&self, table_gpa: u64, idx: usize) -> u64 {
        let off = CTRL_OFF_PT_POOL + (table_gpa - self.pool_gpa) as usize + idx * 8;
        u64::from_le_bytes(self.ctrl[off..off + 8].try_into().unwrap())
    }

    fn write_entry(&mut self, table_gpa: u64, idx: usize, val: u64) {
        let off = CTRL_OFF_PT_POOL + (table_gpa - self.pool_gpa) as usize + idx * 8;
        self.ctrl[off..off + 8].copy_from_slice(&val.to_le_bytes());
    }

    fn ensure_table(&mut self, parent_gpa: u64, idx: usize, user: bool) -> u64 {
        let entry = self.read_entry(parent_gpa, idx);
        if (entry & PTE_P) != 0 && (entry & PTE_PS) == 0 {
            if user && (entry & PTE_US) == 0 {
                self.write_entry(parent_gpa, idx, entry | PTE_US);
            }
            return entry & PTE_ADDR_MASK;
        }
        let child = self.alloc_page();
        let flags = PTE_P | PTE_RW | if user { PTE_US } else { 0 };
        self.write_entry(parent_gpa, idx, child | flags);
        child
    }

    #[allow(clippy::too_many_arguments)]
    fn map_4k(&mut self, pml4: u64, va: u64, gpa: u64, writable: bool, user: bool, exec: bool, global: bool) {
        let i4 = ((va >> 39) & 0x1FF) as usize;
        let i3 = ((va >> 30) & 0x1FF) as usize;
        let i2 = ((va >> 21) & 0x1FF) as usize;
        let i1 = ((va >> 12) & 0x1FF) as usize;
        let pdpt = self.ensure_table(pml4, i4, user);
        let pd = self.ensure_table(pdpt, i3, user);
        let pt = self.ensure_table(pd, i2, user);
        let flags = PTE_P
            | if writable { PTE_RW } else { 0 }
            | if user { PTE_US } else { 0 }
            | if global { PTE_G } else { 0 }
            | if exec { 0 } else { PTE_NX };
        self.write_entry(pt, i1, (gpa & !0xFFF) | flags);
    }

    #[allow(clippy::too_many_arguments)]
    fn map_2m(&mut self, pml4: u64, va: u64, gpa: u64, writable: bool, user: bool, exec: bool, global: bool) {
        let i4 = ((va >> 39) & 0x1FF) as usize;
        let i3 = ((va >> 30) & 0x1FF) as usize;
        let i2 = ((va >> 21) & 0x1FF) as usize;
        let pdpt = self.ensure_table(pml4, i4, user);
        let pd = self.ensure_table(pdpt, i3, user);
        let flags = PTE_P
            | PTE_PS
            | if writable { PTE_RW } else { 0 }
            | if user { PTE_US } else { 0 }
            | if global { PTE_G } else { 0 }
            | if exec { 0 } else { PTE_NX };
        self.write_entry(pd, i2, (gpa & !0x1F_FFFF) | flags);
    }

    fn try_ensure_table(&mut self, parent_gpa: u64, idx: usize, user: bool) -> Result<u64, &'static str> {
        let entry = self.read_entry(parent_gpa, idx);
        if (entry & PTE_P) != 0 && (entry & PTE_PS) == 0 {
            if user && (entry & PTE_US) == 0 {
                self.write_entry(parent_gpa, idx, entry | PTE_US);
            }
            return Ok(entry & PTE_ADDR_MASK);
        }
        if (entry & PTE_P) != 0 && (entry & PTE_PS) != 0 {
            // Split an existing 2 MiB leaf into 512 4 KiB entries preserving its mapping and flags.
            let child = self.try_alloc_page()?;
            let base_gpa = entry & !0x1F_FFFF;
            let leaf_flags = entry & !PTE_PS & !PTE_ADDR_MASK;
            for i in 0..512usize {
                self.write_entry(child, i, (base_gpa + (i as u64) * 4096) | leaf_flags);
            }
            let dir_flags = PTE_P | PTE_RW | if user || (entry & PTE_US) != 0 { PTE_US } else { 0 };
            self.write_entry(parent_gpa, idx, child | dir_flags);
            return Ok(child);
        }
        let child = self.try_alloc_page()?;
        let flags = PTE_P | PTE_RW | if user { PTE_US } else { 0 };
        self.write_entry(parent_gpa, idx, child | flags);
        Ok(child)
    }

    fn try_map_4k(
        &mut self,
        pml4: u64,
        va: u64,
        gpa: u64,
        writable: bool,
        user: bool,
        exec: bool,
    ) -> Result<(), &'static str> {
        let i4 = ((va >> 39) & 0x1FF) as usize;
        let i3 = ((va >> 30) & 0x1FF) as usize;
        let i2 = ((va >> 21) & 0x1FF) as usize;
        let i1 = ((va >> 12) & 0x1FF) as usize;
        let pdpt = self.try_ensure_table(pml4, i4, user)?;
        let pd = self.try_ensure_table(pdpt, i3, user)?;
        let pt = self.try_ensure_table(pd, i2, user)?;
        let flags =
            PTE_P | if writable { PTE_RW } else { 0 } | if user { PTE_US } else { 0 } | if exec { 0 } else { PTE_NX };
        self.write_entry(pt, i1, (gpa & !0xFFF) | flags);
        Ok(())
    }

    fn try_map_2m(
        &mut self,
        pml4: u64,
        va: u64,
        gpa: u64,
        writable: bool,
        user: bool,
        exec: bool,
    ) -> Result<bool, &'static str> {
        let i4 = ((va >> 39) & 0x1FF) as usize;
        let i3 = ((va >> 30) & 0x1FF) as usize;
        let i2 = ((va >> 21) & 0x1FF) as usize;
        let pdpt = self.try_ensure_table(pml4, i4, user)?;
        let pd = self.try_ensure_table(pdpt, i3, user)?;
        let existing = self.read_entry(pd, i2);
        if (existing & PTE_P) != 0 && (existing & PTE_PS) == 0 {
            return Ok(false);
        }
        let flags = PTE_P
            | PTE_PS
            | if writable { PTE_RW } else { 0 }
            | if user { PTE_US } else { 0 }
            | if exec { 0 } else { PTE_NX };
        self.write_entry(pd, i2, (gpa & !0x1F_FFFF) | flags);
        Ok(true)
    }

    fn try_unmap_2m(&mut self, pml4: u64, va: u64) -> bool {
        let i4 = ((va >> 39) & 0x1FF) as usize;
        let i3 = ((va >> 30) & 0x1FF) as usize;
        let i2 = ((va >> 21) & 0x1FF) as usize;
        let pdpt_e = self.read_entry(pml4, i4);
        if (pdpt_e & PTE_P) == 0 || (pdpt_e & PTE_PS) != 0 {
            return true;
        }
        let pdpt = pdpt_e & PTE_ADDR_MASK;
        let pd_e = self.read_entry(pdpt, i3);
        if (pd_e & PTE_P) == 0 || (pd_e & PTE_PS) != 0 {
            return true;
        }
        let pd = pd_e & PTE_ADDR_MASK;
        let entry = self.read_entry(pd, i2);
        if (entry & PTE_P) == 0 {
            return true;
        }
        if (entry & PTE_PS) != 0 {
            self.write_entry(pd, i2, 0);
            return true;
        }
        false
    }

    fn try_unmap_4k(&mut self, pml4: u64, va: u64) -> Result<(), &'static str> {
        let i4 = ((va >> 39) & 0x1FF) as usize;
        let i3 = ((va >> 30) & 0x1FF) as usize;
        let i2 = ((va >> 21) & 0x1FF) as usize;
        let i1 = ((va >> 12) & 0x1FF) as usize;
        let pdpt_e = self.read_entry(pml4, i4);
        if (pdpt_e & PTE_P) == 0 || (pdpt_e & PTE_PS) != 0 {
            return Ok(());
        }
        let pdpt = pdpt_e & PTE_ADDR_MASK;
        let pd_e = self.read_entry(pdpt, i3);
        if (pd_e & PTE_P) == 0 || (pd_e & PTE_PS) != 0 {
            return Ok(());
        }
        let pd = pd_e & PTE_ADDR_MASK;
        let entry = self.read_entry(pd, i2);
        if (entry & PTE_P) == 0 {
            return Ok(());
        }
        let pt = if (entry & PTE_PS) != 0 {
            self.try_ensure_table(pd, i2, false)?
        } else {
            entry & PTE_ADDR_MASK
        };
        self.write_entry(pt, i1, 0);
        Ok(())
    }
}

/// Maps `[PHYSMAP_VA_BASE + guest_pa, +size)` to `[x86_gpa, +size)` in `flat_pml4_pa` (`U=0, NX=1`).
#[allow(clippy::too_many_arguments)]
pub fn map_physmap_region(
    ctrl: &mut [u8],
    pool_used: u32,
    pool_cap: u32,
    flat_pml4_pa: u64,
    guest_pa: u64,
    x86_gpa: u64,
    size: u64,
    writable: bool,
) -> Result<u32, &'static str> {
    if (guest_pa & 0xFFF) != 0 || (x86_gpa & 0xFFF) != 0 || (size & 0xFFF) != 0 {
        return Err("physmap region must be 4 KiB aligned");
    }
    let end = guest_pa.checked_add(size).ok_or("physmap region address overflow")?;
    if end > PHYSMAP_MAX_SIZE {
        return Err("physmap region exceeds 120 GiB window limit");
    }
    let pool_gpa = CTRL_GPA_BASE + CTRL_OFF_PT_POOL as u64;
    let mut pool = Pool {
        ctrl,
        pool_gpa,
        used: pool_used,
        cap: pool_cap,
    };
    let mut off = 0u64;
    while off < size {
        let va = PHYSMAP_VA_BASE + guest_pa + off;
        let gpa = x86_gpa + off;
        if (va & 0x1F_FFFF) == 0
            && (gpa & 0x1F_FFFF) == 0
            && (size - off) >= (2 << 20)
            && pool.try_map_2m(flat_pml4_pa, va, gpa, writable, false, false)?
        {
            off += 2 << 20;
        } else {
            pool.try_map_4k(flat_pml4_pa, va, gpa, writable, false, false)?;
            off += 4096;
        }
    }
    Ok(pool.used)
}

/// Unmaps `[PHYSMAP_VA_BASE + guest_pa, +size)` from `flat_pml4_pa`.
pub fn unmap_physmap_region(
    ctrl: &mut [u8],
    pool_used: u32,
    pool_cap: u32,
    flat_pml4_pa: u64,
    guest_pa: u64,
    size: u64,
) -> Result<u32, &'static str> {
    if (guest_pa & 0xFFF) != 0 || (size & 0xFFF) != 0 {
        return Err("physmap unmap range must be 4 KiB aligned");
    }
    let end = guest_pa.checked_add(size).ok_or("physmap unmap range overflow")?;
    if end > PHYSMAP_MAX_SIZE {
        return Err("physmap unmap range exceeds 120 GiB window limit");
    }
    let pool_gpa = CTRL_GPA_BASE + CTRL_OFF_PT_POOL as u64;
    let mut pool = Pool {
        ctrl,
        pool_gpa,
        used: pool_used,
        cap: pool_cap,
    };
    let mut off = 0u64;
    while off < size {
        let va = PHYSMAP_VA_BASE + guest_pa + off;
        if (va & 0x1F_FFFF) == 0 && (size - off) >= (2 << 20) && pool.try_unmap_2m(flat_pml4_pa, va) {
            off += 2 << 20;
        } else {
            pool.try_unmap_4k(flat_pml4_pa, va)?;
            off += 4096;
        }
    }
    Ok(pool.used)
}

pub struct InitialTables {
    pub flat_pml4_pa: u64,
    pub window_pdpt_pa: u64,
    pub pt_pool_used: u32,
}

/// First PDPT entry of the 128 GiB window used by the physmap, and exclusive end of the window PDPT.
const PHYSMAP_PDPT_FIRST: usize = 4;
const WINDOW_PDPT_END: usize = 128;

/// Builds the initial page tables inside `ctrl[CTRL_OFF_PT_POOL..]` for one vCPU.
///
/// All ring-3 accessible leaves (`CODE_EL0_VA_BASE`, `VcpuContext`, `El0SpillStack`, `El0Lookup`) get `U=1`;
/// every privileged page (stub, `VcpuPrivState`, stacks, fault table, PT pool, `CODE_EL1`, `CODE_RW`, physmap)
/// stays `U=0`. Private control pages map to vCPU `vcpu`'s control memory, shared ones to vCPU 0's. The 124
/// physmap page directories are allocated in vCPU 0's pool and referenced by every other vCPU's window PDPT.
#[allow(clippy::too_many_arguments)]
pub fn build(
    ctrl: &mut [u8],
    stub_elf: &Elf<'_>,
    ram_base: u64,
    ram_size: u64,
    profile: bool,
    vcpu: usize,
    max_vcpus: usize,
) -> InitialTables {
    let pool_gpa = ctrl_gpa(vcpu) + CTRL_OFF_PT_POOL as u64;
    let cap = (CTRL_PT_POOL_SIZE / 4096) as u32;
    let mut pool = Pool {
        ctrl,
        pool_gpa,
        used: 0,
        cap,
    };

    let flat_pml4_pa = pool.alloc_page();
    let window_pdpt_pa = pool.alloc_page();
    // PML4[256] covers the entire 128 GiB window; leaf pages restrict `U/S` and `NX`.
    pool.write_entry(flat_pml4_pa, 256, window_pdpt_pa | PTE_P | PTE_RW | PTE_US);

    // The physmap's PDPT entries never move. Allocate the PDs once, in vCPU 0's pool, so that map/unmap edits
    // only vCPU 0's tables and every vCPU sees the change after a TLB flush.
    let vcpu0_physmap_pds_base = ctrl_gpa(0) + CTRL_OFF_PT_POOL as u64 + 2 * 4096;
    for k in 0..(WINDOW_PDPT_END - PHYSMAP_PDPT_FIRST) {
        let pd = if vcpu == 0 {
            pool.alloc_page()
        } else {
            vcpu0_physmap_pds_base + (k as u64) * 4096
        };
        pool.write_entry(window_pdpt_pa, PHYSMAP_PDPT_FIRST + k, pd | PTE_P | PTE_RW);
    }

    // Compute per-page flags for the stub ELF so shared boundary pages preserve all required permissions.
    let stub_pages = STUB_SIZE / 4096;
    let mut page_flags = vec![0u32; stub_pages];
    for seg in &stub_elf.segments {
        if seg.memsz == 0 {
            continue;
        }
        let start = (seg.vaddr - STUB_VA_BASE) as usize;
        let end = start + seg.memsz as usize;
        let first = start / 4096;
        let last = end.div_ceil(4096).min(stub_pages);
        for slot in &mut page_flags[first..last] {
            *slot |= seg.flags | 0x8000_0000; // present marker
        }
    }
    for (p, &f) in page_flags.iter().enumerate() {
        let off = (p * 4096) as u64;
        if (f & 0x8000_0000) != 0 {
            let w = (f & PF_W) != 0;
            let x = (f & PF_X) != 0;
            pool.map_4k(
                flat_pml4_pa,
                STUB_VA_BASE + off,
                stub_gpa(vcpu) + off,
                w,
                false,
                x,
                true,
            );
        }
    }

    // Map CTRL_VA_BASE (352 MiB), giving `U=1` only to `VcpuContext`, `El0SpillStack`, and `El0Lookup`.
    let el0_ctx_range = CTRL_OFF_CTX..CTRL_OFF_CTX + CTRL_CTX_SIZE;
    let el0_stk_range = CTRL_OFF_EL0_STACK..CTRL_OFF_EL0_STACK + CTRL_EL0_STACK_SIZE;
    let el0_lkp_range = CTRL_OFF_EL0_LOOKUP..CTRL_OFF_EL0_LOOKUP + CTRL_LOOKUP_SIZE;

    for off in (0..CTRL_SIZE).step_by(4096) {
        let va = CTRL_VA_BASE + off as u64;
        let gpa = if ctrl_page_is_shared(off) {
            ctrl_gpa(0) + off as u64
        } else {
            ctrl_gpa(vcpu) + off as u64
        };
        let (writable, user) = if el0_ctx_range.contains(&off) || el0_stk_range.contains(&off) {
            (true, true)
        } else if el0_lkp_range.contains(&off) {
            (false, true)
        } else {
            (true, false)
        };
        pool.map_4k(flat_pml4_pa, va, gpa, writable, user, false, true);
    }

    // Code cache:
    // - CODE_EL1_VA_BASE: U=0, RO, X (64 MiB)
    // - CODE_EL0_VA_BASE: U=1, RO, X (512 MiB)
    // - CODE_RW_VA_BASE:  U=0, RW, NX (160 MiB alias)
    for off in (0..CODE_EL1_SIZE).step_by(2 << 20) {
        pool.map_2m(
            flat_pml4_pa,
            CODE_EL1_VA_BASE + off as u64,
            CODE_GPA_BASE + off as u64,
            false,
            false,
            true,
            true,
        );
    }
    for off in (0..CODE_EL0_SIZE).step_by(2 << 20) {
        pool.map_2m(
            flat_pml4_pa,
            CODE_EL0_VA_BASE + off as u64,
            CODE_GPA_BASE + CODE_EL1_SIZE as u64 + off as u64,
            false,
            true,
            true,
            true,
        );
    }
    for off in (0..CODE_RW_SIZE).step_by(2 << 20) {
        pool.map_2m(
            flat_pml4_pa,
            CODE_RW_VA_BASE + off as u64,
            CODE_GPA_BASE + off as u64,
            true,
            false,
            false,
            true,
        );
    }

    // Supervisor-only RW alias of EL0_LOOKUP_VA so ring-3 EL0 cannot tamper with lookup entries.
    for off in (0..CTRL_LOOKUP_SIZE).step_by(4096) {
        pool.map_4k(
            flat_pml4_pa,
            EL0_LOOKUP_RW_VA + off as u64,
            ctrl_gpa(vcpu) + (CTRL_OFF_EL0_LOOKUP + off) as u64,
            true,
            false,
            false,
            true,
        );
    }

    // Supervisor-only RW aliases of every vCPU's context page, used to set `pending` through the guest.
    for m in 0..max_vcpus {
        pool.map_4k(
            flat_pml4_pa,
            CTX_ALIAS_VA_BASE + 4096 * m as u64,
            ctrl_gpa(m) + CTRL_OFF_CTX as u64,
            true,
            false,
            false,
            true,
        );
    }

    // Physmap of guest physical RAM: U=0, RW, NX (linearly mapped at PHYSMAP_VA_BASE + arm_pa).
    // Kept non-global (`G=0`) so `unmap_physmap_region` + `sync_window_pdpt` flushes stale entries via
    // `invpcid(type=2)` / CR3 reload without touching CR4.
    let mut off = 0u64;
    while off < ram_size {
        let pa = ram_base + off;
        let gpa = RAM_GPA_BASE + off;
        if (pa & 0x1F_FFFF) == 0 && (gpa & 0x1F_FFFF) == 0 && (ram_size - off) >= (2 << 20) {
            pool.map_2m(flat_pml4_pa, PHYSMAP_VA_BASE + pa, gpa, true, false, false, false);
            off += 2 << 20;
        } else {
            pool.map_4k(flat_pml4_pa, PHYSMAP_VA_BASE + pa, gpa, true, false, false, false);
            off += 4096;
        }
    }

    // Profiling counters: `U=1, R/W=1, NX=1`, so ring-3 EL0 translated code can increment them.
    if profile {
        for off in (0..PROFILE_SIZE).step_by(2 << 20) {
            pool.map_2m(
                flat_pml4_pa,
                PROFILE_VA_BASE + off as u64,
                PROFILE_GPA_BASE + off as u64,
                true,
                true,
                false,
                true,
            );
        }
    }

    InitialTables {
        flat_pml4_pa,
        window_pdpt_pa,
        pt_pool_used: pool.used,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MmapBuf;
    use crate::elf;
    use luigi_mmu::proto::MAX_VCPUS;
    use luigi_mmu::views::{CTRL_OFF_PRIV, CTRL_OFF_SHARED, CTX_ALIAS_VA_BASE, PHYSMAP_VA_BASE, STUB_VA_BASE};

    fn read_table_entry(ctrl0: &[u8], ctrl1: &[u8], table_gpa: u64, idx: usize) -> u64 {
        let base1 = ctrl_gpa(1);
        let (buf, base) = if table_gpa >= base1 && table_gpa < base1 + CTRL_SIZE as u64 {
            (ctrl1, base1)
        } else {
            (ctrl0, ctrl_gpa(0))
        };
        let off = (table_gpa - base) as usize + idx * 8;
        u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
    }

    fn walk_leaf(ctrl0: &[u8], ctrl1: &[u8], pml4: u64, va: u64) -> Option<u64> {
        let e4 = read_table_entry(ctrl0, ctrl1, pml4, ((va >> 39) & 0x1FF) as usize);
        if (e4 & PTE_P) == 0 {
            return None;
        }
        let e3 = read_table_entry(ctrl0, ctrl1, e4 & PTE_ADDR_MASK, ((va >> 30) & 0x1FF) as usize);
        if (e3 & PTE_P) == 0 {
            return None;
        }
        let e2 = read_table_entry(ctrl0, ctrl1, e3 & PTE_ADDR_MASK, ((va >> 21) & 0x1FF) as usize);
        if (e2 & PTE_P) == 0 {
            return None;
        }
        if (e2 & PTE_PS) != 0 {
            return Some(e2);
        }
        let e1 = read_table_entry(ctrl0, ctrl1, e2 & PTE_ADDR_MASK, ((va >> 12) & 0x1FF) as usize);
        if (e1 & PTE_P) == 0 {
            return None;
        }
        Some(e1)
    }

    fn walk_va(ctrl0: &[u8], ctrl1: &[u8], pml4: u64, va: u64) -> u64 {
        let leaf = walk_leaf(ctrl0, ctrl1, pml4, va).expect("mapped");
        if (leaf & PTE_PS) != 0 {
            (leaf & PTE_ADDR_MASK & !0x1F_FFFF) | (va & 0x1F_FFFF)
        } else {
            (leaf & PTE_ADDR_MASK) | (va & 0xFFF)
        }
    }

    #[test]
    fn vcpu1_tables_use_private_shared_alias_and_shared_physmap_pds() {
        let stub_elf = elf::parse(crate::STUB_IMAGE).unwrap();
        let mut ctrl0 = MmapBuf::anon(CTRL_SIZE).unwrap();
        let mut ctrl1 = MmapBuf::anon(CTRL_SIZE).unwrap();
        let init0 = build(ctrl0.as_slice_mut(), &stub_elf, 0, 0, false, 0, MAX_VCPUS);
        let init1 = build(ctrl1.as_slice_mut(), &stub_elf, 0, 0, false, 1, MAX_VCPUS);
        assert!(
            init0.pt_pool_used <= HOST_PT_POOL_PAGES,
            "vCPU 0 initial page tables use {} pages",
            init0.pt_pool_used
        );
        assert!(
            init1.pt_pool_used <= HOST_PT_POOL_PAGES,
            "vCPU 1 initial page tables use {} pages",
            init1.pt_pool_used
        );

        {
            let c0 = ctrl0.as_slice();
            let c1 = ctrl1.as_slice();
            // A private control page maps to vCPU 1's own control memory.
            assert_eq!(
                walk_va(c0, c1, init1.flat_pml4_pa, CTRL_VA_BASE + CTRL_OFF_PRIV as u64),
                ctrl_gpa(1) + CTRL_OFF_PRIV as u64
            );
            // A shared control page maps to vCPU 0's control memory.
            assert_eq!(
                walk_va(c0, c1, init1.flat_pml4_pa, CTRL_VA_BASE + CTRL_OFF_SHARED as u64),
                ctrl_gpa(0) + CTRL_OFF_SHARED as u64
            );
            // The stub maps to vCPU 1's stub memory.
            let stub_va = stub_elf.segments[0].vaddr & !0xFFF;
            assert_eq!(
                walk_va(c0, c1, init1.flat_pml4_pa, stub_va),
                stub_gpa(1) + (stub_va - STUB_VA_BASE)
            );

            // Context aliases are supervisor-only, RW, NX and map every vCPU's context page.
            for m in [0usize, 1, MAX_VCPUS - 1] {
                let va = CTX_ALIAS_VA_BASE + 4096 * m as u64;
                let leaf = walk_leaf(c0, c1, init1.flat_pml4_pa, va).expect("alias mapped");
                assert_eq!(leaf & PTE_US, 0);
                assert_ne!(leaf & PTE_RW, 0);
                assert_ne!(leaf & PTE_NX, 0);
                assert_eq!(
                    walk_va(c0, c1, init1.flat_pml4_pa, va),
                    ctrl_gpa(m) + CTRL_OFF_CTX as u64
                );
            }

            // The physmap entries share vCPU 0's page directories: mapping through vCPU 0 is visible to vCPU 1.
            let guest_pa = 0x4000_0000u64;
            assert!(walk_leaf(c0, c1, init1.flat_pml4_pa, PHYSMAP_VA_BASE + guest_pa).is_none());
        }
        let guest_pa = 0x4000_0000u64;
        let x86_gpa = RAM_GPA_BASE;
        let size = 2 << 20;
        let used = map_physmap_region(
            ctrl0.as_slice_mut(),
            init0.pt_pool_used,
            HOST_PT_POOL_PAGES,
            init0.flat_pml4_pa,
            guest_pa,
            x86_gpa,
            size,
            true,
        )
        .unwrap();
        assert!(used <= HOST_PT_POOL_PAGES);
        assert_eq!(
            walk_va(
                ctrl0.as_slice(),
                ctrl1.as_slice(),
                init1.flat_pml4_pa,
                PHYSMAP_VA_BASE + guest_pa
            ),
            x86_gpa
        );
    }
}
