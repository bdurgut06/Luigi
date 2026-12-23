//! Dynamic guest physical memory map shared by the external VMM's vCPUs.

use luigi_mmu::proto::MAX_RAM_REGIONS;
use luigi_mmu::views::{PHYSMAP_MAX_SIZE, RAM_GPA_BASE};
use luigi_mmu::walk::PhysReader;

use crate::jit_service::PhysMem;

const TWO_MIB: u64 = 2 << 20;
const FIRST_SLOT: u32 = 3;

/// A host-backed guest physical RAM/ROM region mapped into KVM and the window physmap.
#[derive(Clone, Copy, Debug)]
pub struct MappedRegion {
    pub guest_pa: u64,
    pub size: u64,
    pub host_ptr: usize,
    pub x86_gpa: u64,
    pub slot: u32,
    pub readonly: bool,
    /// KVM tracks guest writes to this region (see `ExternalMachine::set_dirty_log`).
    pub dirty_log: bool,
}

/// Tracks up to [`MAX_RAM_REGIONS`] dynamic memory regions registered by an external VMM (e.g. QEMU).
pub struct MemMap {
    regions: Vec<MappedRegion>,
}

impl MemMap {
    pub fn new() -> MemMap {
        MemMap {
            regions: Vec::with_capacity(MAX_RAM_REGIONS),
        }
    }

    pub fn regions(&self) -> &[MappedRegion] {
        &self.regions
    }

    /// Allocates a non-overlapping `(slot, x86_gpa)` for a new region and inserts it.
    pub fn insert(
        &mut self,
        guest_pa: u64,
        host_ptr: usize,
        size: u64,
        readonly: bool,
    ) -> Result<MappedRegion, &'static str> {
        if size == 0 {
            return Err("memory region size must be non-zero");
        }
        if (guest_pa & 0xFFF) != 0 || (size & 0xFFF) != 0 {
            return Err("memory region guest_pa and size must be 4 KiB aligned");
        }
        let end = guest_pa
            .checked_add(size)
            .ok_or("memory region guest_pa + size overflow")?;
        if end > PHYSMAP_MAX_SIZE {
            return Err("memory region exceeds 120 GiB physmap window");
        }
        if self.regions.len() >= MAX_RAM_REGIONS {
            return Err("maximum number of memory regions reached");
        }
        for r in &self.regions {
            let r_end = r.guest_pa + r.size;
            if guest_pa < r_end && end > r.guest_pa {
                return Err("memory region overlaps an existing region");
            }
        }

        let slot = self.alloc_slot();
        let x86_gpa = self.alloc_x86_gpa(size)?;
        let region = MappedRegion {
            guest_pa,
            size,
            host_ptr,
            x86_gpa,
            slot,
            readonly,
            dirty_log: false,
        };
        self.regions.push(region);
        Ok(region)
    }

    /// Finds the region matching `(guest_pa, size)` exactly.
    pub fn find(&self, guest_pa: u64, size: u64) -> Option<&MappedRegion> {
        self.regions.iter().find(|r| r.guest_pa == guest_pa && r.size == size)
    }

    /// Finds the region matching `(guest_pa, size)` exactly.
    pub fn find_mut(&mut self, guest_pa: u64, size: u64) -> Option<&mut MappedRegion> {
        self.regions
            .iter_mut()
            .find(|r| r.guest_pa == guest_pa && r.size == size)
    }

    /// Removes the region matching `(guest_pa, size)` (or matching `guest_pa` if `size == 0`).
    pub fn remove(&mut self, guest_pa: u64, size: u64) -> Option<MappedRegion> {
        let idx = self
            .regions
            .iter()
            .position(|r| r.guest_pa == guest_pa && (size == 0 || r.size == size))?;
        Some(self.regions.swap_remove(idx))
    }

    fn alloc_slot(&self) -> u32 {
        let mut slot = FIRST_SLOT;
        while self.regions.iter().any(|r| r.slot == slot) {
            slot += 1;
        }
        slot
    }

    fn alloc_x86_gpa(&self, size: u64) -> Result<u64, &'static str> {
        let mut spans: Vec<(u64, u64)> = self.regions.iter().map(|r| (r.x86_gpa, r.x86_gpa + r.size)).collect();
        spans.sort_unstable_by_key(|s| s.0);

        let align = if size >= TWO_MIB { TWO_MIB } else { 4096 };
        let mut candidate = RAM_GPA_BASE;
        for (start, end) in spans {
            let aligned = candidate.next_multiple_of(align);
            let cand_end = aligned.checked_add(size).ok_or("x86 GPA space exhausted")?;
            if cand_end <= start {
                return Ok(aligned);
            }
            if end > candidate {
                candidate = end;
            }
        }
        let aligned = candidate.next_multiple_of(align);
        let _ = aligned.checked_add(size).ok_or("x86 GPA space exhausted")?;
        Ok(aligned)
    }

    fn lookup_ptr(&self, pa: u64, len: usize) -> Option<*const u8> {
        let end = pa.checked_add(len as u64)?;
        for r in &self.regions {
            let r_end = r.guest_pa + r.size;
            if pa >= r.guest_pa && end <= r_end {
                let off = (pa - r.guest_pa) as usize;
                // SAFETY: caller guarantees `r.host_ptr` stays valid for `r.size` bytes while mapped.
                return Some(unsafe { (r.host_ptr as *const u8).add(off) });
            }
        }
        None
    }
}

impl Default for MemMap {
    fn default() -> MemMap {
        MemMap::new()
    }
}

impl PhysReader for MemMap {
    fn read_u64(&self, pa: u64) -> Option<u64> {
        let p = self.lookup_ptr(pa, 8)?;
        if (pa & 7) == 0 {
            // SAFETY: aligned and verified inside a mapped host region; volatile so another vCPU's concurrent
            // page-table write is observed as a single load.
            Some(unsafe { p.cast::<u64>().read_volatile() })
        } else {
            // SAFETY: `lookup_ptr` verified `[pa, pa + 8)` lies inside a mapped host region.
            Some(unsafe { p.cast::<u64>().read_unaligned() })
        }
    }
}

impl PhysMem for MemMap {
    fn read_u32(&self, pa: u64) -> Option<u32> {
        let p = self.lookup_ptr(pa, 4)?;
        if (pa & 3) == 0 {
            // SAFETY: aligned and verified inside a mapped host region; volatile for concurrent guest writes.
            Some(unsafe { p.cast::<u32>().read_volatile() })
        } else {
            // SAFETY: `lookup_ptr` verified `[pa, pa + 4)` lies inside a mapped host region.
            Some(unsafe { p.cast::<u32>().read_unaligned() })
        }
    }
}
