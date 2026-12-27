//! Two address-space views and the reserved 128 GiB window (ADR-009, `docs/memory-and-mmu.md §3`).
//!
//! No LA57 is required: both views sit inside a standard 4-level x86-64 address space.

/// Start of the Luigi window (`PML4[256]`, bottom of the upper canonical half).
pub const WINDOW_BASE: u64 = 0xFFFF_8000_0000_0000;
/// Size of the Luigi window (128 GiB = 128 PDPT entries).
pub const WINDOW_SIZE: u64 = 0x0000_0020_0000_0000;
/// Exclusive end of the Luigi window.
pub const WINDOW_END: u64 = WINDOW_BASE + WINDOW_SIZE;

/// `GS.base` in the kernel (EL1, TTBR1) view: `2^47 + WINDOW_SIZE`.
pub const KERNEL_GS_BASE: u64 = (1u64 << 47) + WINDOW_SIZE;
/// `GS.base` in the user (EL0, TTBR0) view: `WINDOW_SIZE`.
pub const USER_GS_BASE: u64 = WINDOW_SIZE;

/// Mask stripping the Top Byte Ignore (TBI) byte (bits 63:56).
pub const USER_TBI_MASK: u64 = 0x00FF_FFFF_FFFF_FFFF;

// ---- Fixed sub-regions inside the 128 GiB window -------------------------------------------------------

/// In-VM stub ELF image (16 MiB).
pub const STUB_VA_BASE: u64 = 0xFFFF_8000_0000_0000;
pub const STUB_SIZE: usize = 16 << 20;

/// Control memory: context block, stacks, lookup tables, priv state, fault table, PT pool, block map (352 MiB).
pub const CTRL_VA_BASE: u64 = 0xFFFF_8000_0100_0000;
pub const CTRL_SIZE: usize = 352 << 20;

const _: () = {
    assert!(CTRL_OFF_SHARED + CTRL_SHARED_SIZE <= CTRL_SIZE);
    assert!(CTRL_OFF_BLOCK_MAP + crate::proto::BLOCK_MAP_SIZE <= CTRL_OFF_SHARED);
    assert!(CTRL_VA_BASE + CTRL_SIZE as u64 <= CODE_EL1_VA_BASE);
    assert!(CODE_EL1_VA_BASE + CODE_EL1_SIZE as u64 <= CODE_EL0_VA_BASE);
    assert!(CODE_EL0_VA_BASE + CODE_EL0_SIZE as u64 <= CODE_RW_VA_BASE);
    assert!(EL0_LOOKUP_RW_VA + CTRL_LOOKUP_SIZE as u64 <= CTX_ALIAS_VA_BASE);
    assert!(PROFILE_VA_BASE + PROFILE_SIZE as u64 <= PHYSMAP_VA_BASE);
    assert!(CTRL_GPA_BASE + CTRL_SIZE as u64 <= CODE_GPA_BASE);
    assert!(CODE_GPA_BASE + CODE_RW_SIZE as u64 <= PROFILE_GPA_BASE);
    assert!(PROFILE_GPA_BASE + PROFILE_SIZE as u64 <= RAM_GPA_BASE);
    assert!((STUB_SIZE + CTRL_SIZE) as u64 <= VCPU_GPA_STRIDE);
};

// Fixed offsets inside `CTRL_VA_BASE`.
/// `VcpuContext` (4 KiB, `U=1, R/W=1, NX=1`).
pub const CTRL_OFF_CTX: usize = 0x0000_0000;
pub const CTRL_CTX_SIZE: usize = 0x1000;
/// EL0 spill stack (4 KiB, `U=1, R/W=1, NX=1`).
pub const CTRL_OFF_EL0_STACK: usize = 0x0000_1000;
pub const CTRL_EL0_STACK_SIZE: usize = 0x1000;
/// Entries (guest PC, host address) of each indirect-branch lookup table; the same as `luigi_x86::abi::LOOKUP_ENTRIES`.
pub const LOOKUP_ENTRIES: usize = 1 << 15;
/// EL0 indirect-branch lookup table (512 KiB, `U=1, R/W=0, NX=1`).
pub const CTRL_OFF_EL0_LOOKUP: usize = 0x0000_2000;
pub const CTRL_LOOKUP_SIZE: usize = LOOKUP_ENTRIES * 16;
/// `VcpuPrivState` (16 KiB, `U=0, R/W=1, NX=1`).
pub const CTRL_OFF_PRIV: usize = CTRL_OFF_EL0_LOOKUP + CTRL_LOOKUP_SIZE;
pub const CTRL_PRIV_SIZE: usize = 0x4000;
/// EL1 indirect-branch lookup table (512 KiB, `U=0, R/W=1, NX=1`).
pub const CTRL_OFF_EL1_LOOKUP: usize = CTRL_OFF_PRIV + CTRL_PRIV_SIZE;
/// Software TLB (16 KiB, `U=0, R/W=1, NX=1`).
pub const CTRL_OFF_SOFT_TLB: usize = CTRL_OFF_EL1_LOOKUP + CTRL_LOOKUP_SIZE;
pub const CTRL_SOFT_TLB_SIZE: usize = crate::proto::SOFT_TLB_ENTRIES * 16;
/// GDT + TSS (4 KiB, `U=0, R/W=1, NX=1`).
pub const CTRL_OFF_GDT: usize = CTRL_OFF_SOFT_TLB + CTRL_SOFT_TLB_SIZE;
/// IDT (4 KiB, `U=0, R/W=1, NX=1`).
pub const CTRL_OFF_IDT: usize = CTRL_OFF_GDT + 0x1000;
/// Ring-0 stub stack (64 KiB, `U=0, R/W=1, NX=1`).
pub const CTRL_OFF_STUB_STACK: usize = CTRL_OFF_IDT + 0x1000;
pub const CTRL_STUB_STACK_SIZE: usize = 0x1_0000;
/// `#PF` IST1 stack (32 KiB, `U=0, R/W=1, NX=1`).
pub const CTRL_OFF_IST1_STACK: usize = CTRL_OFF_STUB_STACK + CTRL_STUB_STACK_SIZE;
pub const CTRL_IST_STACK_SIZE: usize = 0x8000;
/// `#GP`/`#DF` IST2 stack (32 KiB, `U=0, R/W=1, NX=1`).
pub const CTRL_OFF_IST2_STACK: usize = CTRL_OFF_IST1_STACK + CTRL_IST_STACK_SIZE;
/// Fault metadata table (256 MiB, `U=0, R/W=1, NX=1`), split into EL0 and EL1 halves. A full half flushes all
/// translations, so each is sized to fill up no earlier than its code cache (one entry per 140 to 200 bytes of code).
pub const CTRL_OFF_FAULT_TABLE: usize = CTRL_OFF_IST2_STACK + CTRL_IST_STACK_SIZE;
pub const CTRL_FAULT_TABLE_SIZE: usize = 256 << 20;
/// Size of each per-EL half of the fault metadata table.
pub const CTRL_FAULT_HALF_SIZE: usize = CTRL_FAULT_TABLE_SIZE / 2;
/// Page-table pool (28 MiB, `U=0, R/W=1, NX=1`).
pub const CTRL_OFF_PT_POOL: usize = CTRL_OFF_FAULT_TABLE + CTRL_FAULT_TABLE_SIZE;
pub const CTRL_PT_POOL_SIZE: usize = 28 << 20;
/// Direct-mapped shared block map (48 MiB, `U=0, R/W=1, NX=1`), right after the PT pool.
pub const CTRL_OFF_BLOCK_MAP: usize = CTRL_OFF_PT_POOL + CTRL_PT_POOL_SIZE;
/// [`crate::proto::SharedState`] (2 MiB, `U=0, R/W=1, NX=1`), right after the block map.
pub const CTRL_OFF_SHARED: usize = CTRL_OFF_BLOCK_MAP + (48 << 20);
pub const CTRL_SHARED_SIZE: usize = 2 << 20;

/// Whether the control page at `off` is one copy that all vCPUs map (`docs/smp.md`). Every other control page exists
/// once per vCPU, at the same virtual address.
#[inline]
pub const fn ctrl_page_is_shared(off: usize) -> bool {
    (off >= CTRL_OFF_FAULT_TABLE && off < CTRL_OFF_PT_POOL) || off >= CTRL_OFF_BLOCK_MAP
}

/// Convenience virtual addresses for control regions.
pub const CTX_VA: u64 = CTRL_VA_BASE + CTRL_OFF_CTX as u64;
pub const EL0_STACK_VA: u64 = CTRL_VA_BASE + CTRL_OFF_EL0_STACK as u64;
/// Midpoint of the 4 KiB EL0 spill page: 2 KiB below `rsp` for `call` frames, 2 KiB above for 256 spill slots.
pub const EL0_STACK_TOP_VA: u64 = EL0_STACK_VA + (CTRL_EL0_STACK_SIZE as u64 / 2);
pub const EL0_LOOKUP_VA: u64 = CTRL_VA_BASE + CTRL_OFF_EL0_LOOKUP as u64;
pub const PRIV_VA: u64 = CTRL_VA_BASE + CTRL_OFF_PRIV as u64;
pub const EL1_LOOKUP_VA: u64 = CTRL_VA_BASE + CTRL_OFF_EL1_LOOKUP as u64;
pub const SOFT_TLB_VA: u64 = CTRL_VA_BASE + CTRL_OFF_SOFT_TLB as u64;
pub const GDT_VA: u64 = CTRL_VA_BASE + CTRL_OFF_GDT as u64;
pub const IDT_VA: u64 = CTRL_VA_BASE + CTRL_OFF_IDT as u64;
pub const STUB_STACK_TOP_VA: u64 = CTRL_VA_BASE + (CTRL_OFF_STUB_STACK + CTRL_STUB_STACK_SIZE) as u64;
/// `rsp` for starting the stub's `_start`: a function expects `rsp % 16 == 8` at its first instruction, because a `call`
/// has pushed the return address. Translated blocks rely on their frame being 16-byte aligned.
pub const STUB_ENTRY_RSP: u64 = STUB_STACK_TOP_VA - 8;
pub const IST1_STACK_TOP_VA: u64 = CTRL_VA_BASE + (CTRL_OFF_IST1_STACK + CTRL_IST_STACK_SIZE) as u64;
pub const IST2_STACK_TOP_VA: u64 = CTRL_VA_BASE + (CTRL_OFF_IST2_STACK + CTRL_IST_STACK_SIZE) as u64;
pub const FAULT_TABLE_VA: u64 = CTRL_VA_BASE + CTRL_OFF_FAULT_TABLE as u64;
pub const PT_POOL_VA: u64 = CTRL_VA_BASE + CTRL_OFF_PT_POOL as u64;
pub const BLOCK_MAP_VA: u64 = CTRL_VA_BASE + CTRL_OFF_BLOCK_MAP as u64;
pub const SHARED_VA: u64 = CTRL_VA_BASE + CTRL_OFF_SHARED as u64;

/// Translated EL1 code cache (64 MiB, `U=0, R/W=0, NX=0`).
pub const CODE_EL1_VA_BASE: u64 = 0xFFFF_8000_1800_0000;
pub const CODE_EL1_SIZE: usize = 64 << 20;

/// Translated EL0 code cache (512 MiB, `U=1, R/W=0, NX=0`).
pub const CODE_EL0_VA_BASE: u64 = 0xFFFF_8000_2000_0000;
pub const CODE_EL0_SIZE: usize = 512 << 20;

/// Offset in `CODE_EL0_VA_BASE` holding the 4-byte `syscall; ud2` ring-3 epilogue.
pub const EL0_EPILOGUE_OFFSET: u64 = 0;
pub const EL0_EPILOGUE_VA: u64 = CODE_EL0_VA_BASE + EL0_EPILOGUE_OFFSET;
/// Offset in `CODE_EL0_VA_BASE` holding the 5-byte `int 0x81; ret; ud2` ring-3 helper trampoline.
pub const EL0_HELPER_OFFSET: u64 = 16;
pub const EL0_HELPER_VA: u64 = CODE_EL0_VA_BASE + EL0_HELPER_OFFSET;
/// Offset in `CODE_EL0_VA_BASE` where translated EL0 blocks start.
pub const CODE_EL0_ALLOC_START: usize = 32;

/// Supervisor-only writable alias of both code caches (`[0..64M)` = EL1, `[64M..576M)` = EL0).
pub const CODE_RW_VA_BASE: u64 = 0xFFFF_8000_4000_0000;
pub const CODE_RW_SIZE: usize = CODE_EL1_SIZE + CODE_EL0_SIZE;

/// Supervisor-only writable alias of `EL0_LOOKUP_VA` (`U=0, R/W=1, NX=1`) so ring-3 EL0 stays RO.
pub const EL0_LOOKUP_RW_VA: u64 = CODE_RW_VA_BASE + CODE_RW_SIZE as u64;

/// Supervisor-only writable alias of the context page of every vCPU, 4 KiB each, indexed by vCPU number. A vCPU sets
/// `pending` of another one through it.
pub const CTX_ALIAS_VA_BASE: u64 = 0xFFFF_8000_6800_0000;

/// Profiling counter region (16 MiB, `U=1, R/W=1, NX=1`), mapped only when `LUIGI_BLOCK_PROFILE` is set.
///
/// Holds 2 M 8-byte per-block counters. It sits in the free part of the window between the control aliases and the
/// physmap.
pub const PROFILE_VA_BASE: u64 = 0xFFFF_8000_6C00_0000;
pub const PROFILE_SIZE: usize = 16 << 20;

/// x86 GPA of the profiling counter region.
pub const PROFILE_GPA_BASE: u64 = 0x0000_0000_4800_0000;
/// KVM memslot of the profiling counter region, above the slots of the vCPUs' private memory (128 to 255 for 64 vCPUs).
pub const PROFILE_KVM_SLOT: u32 = 300;

/// Linear map of guest physical RAM inside the window (up to 120 GiB, `U=0, R/W=1, NX=1`).
pub const PHYSMAP_VA_BASE: u64 = 0xFFFF_8001_0000_0000;
pub const PHYSMAP_MAX_SIZE: u64 = WINDOW_END - PHYSMAP_VA_BASE;

/// x86 guest physical addresses (GPAs) for the KVM memslots.
pub const STUB_GPA_BASE: u64 = 0x0000_0000_0000_0000;
pub const CTRL_GPA_BASE: u64 = 0x0000_0000_0100_0000;
pub const CODE_GPA_BASE: u64 = 0x0000_0000_2000_0000;
/// `x86_gpa = RAM_GPA_BASE + arm_pa`.
pub const RAM_GPA_BASE: u64 = 0x0000_0001_0000_0000;

/// Private memory of vCPU `n > 0`: `VCPU_GPA_BASE + n * VCPU_GPA_STRIDE`. It is above all guest RAM, whose highest
/// x86 GPA is `RAM_GPA_BASE + PHYSMAP_MAX_SIZE`.
pub const VCPU_GPA_BASE: u64 = 0x0000_0020_0000_0000;
pub const VCPU_GPA_STRIDE: u64 = 512 << 20;

/// x86 GPA of the stub image of a vCPU.
#[inline]
pub const fn stub_gpa(vcpu: usize) -> u64 {
    if vcpu == 0 {
        STUB_GPA_BASE
    } else {
        VCPU_GPA_BASE + vcpu as u64 * VCPU_GPA_STRIDE
    }
}

/// x86 GPA of the control memory of a vCPU. Shared control pages ([`ctrl_page_is_shared`]) are in that of vCPU 0.
#[inline]
pub const fn ctrl_gpa(vcpu: usize) -> u64 {
    if vcpu == 0 {
        CTRL_GPA_BASE
    } else {
        stub_gpa(vcpu) + STUB_SIZE as u64
    }
}

/// Returns true if `addr` is canonical under 4-level x86-64 paging (bits 63:47 all equal).
#[inline]
pub const fn is_canonical(addr: u64) -> bool {
    let top = addr >> 47;
    top == 0 || top == 0x1_FFFF
}

/// Returns true if `addr` lies inside the reserved 128 GiB Luigi window.
#[inline]
pub const fn in_window(addr: u64) -> bool {
    addr >= WINDOW_BASE && addr < WINDOW_END
}

/// Maps an arm64 VA in the kernel (TTBR1) view to its x86 linear address, or `None` if it is non-canonical
/// or would fall inside the reserved window.
#[inline]
pub const fn kernel_va_to_x86(va: u64) -> Option<u64> {
    let x86 = va.wrapping_add(KERNEL_GS_BASE);
    if is_canonical(x86) && !in_window(x86) {
        Some(x86)
    } else {
        None
    }
}

/// Raw x86 linear address computation for the kernel view (`va + KERNEL_GS_BASE`).
#[inline]
pub const fn kernel_va_to_x86_raw(va: u64) -> u64 {
    va.wrapping_add(KERNEL_GS_BASE)
}

/// Inverse of [`kernel_va_to_x86`].
#[inline]
pub const fn kernel_x86_to_va(x86: u64) -> u64 {
    x86.wrapping_sub(KERNEL_GS_BASE)
}

/// `r14` while translated EL0 code runs: `-2^48`, which turns the VAs `[2^47, 2^48)` into canonical `gs:` offsets.
///
/// Blocks for ordinary processes access memory as `gs:[base + r14 + disp]`. That is only safe on a CPU that checks the
/// `gs:` *offset* for being canonical: the VAs whose linear address lies in the window, `[2^47 - WINDOW_SIZE, 2^47)`,
/// have a non-canonical offset. The stub probes for the check before it uses this form.
pub const USER_HIGH_BASE: u64 = 0u64.wrapping_sub(1 << 48);

/// Raw `gs:` offset of the direct form, `va + USER_HIGH_BASE`.
#[inline]
pub const fn user_va_to_direct_offset(va: u64) -> u64 {
    va.wrapping_add(USER_HIGH_BASE)
}

/// Whether the direct form of the user view reaches `va` without a fault. All other valid VAs still work, on the slow path.
#[inline]
pub const fn user_va_is_direct(va: u64) -> bool {
    va >= 1 << 47 && va < 1 << 48
}

/// User-view x86 `gs:` offset for an arm64 VA: `((va & USER_TBI_MASK) ^ 2^47) - 2^47 (mod 2^64)`.
///
/// The `gs:` offset itself must be canonical, not only the final linear address: on Zen 4 a non-canonical
/// offset raises `#GP` even when `offset + USER_GS_BASE` is canonical. Whenever the final linear address is
/// canonical for a VA with bits 55:48 zero, this offset is canonical too.
#[inline]
pub const fn user_va_to_offset(va: u64) -> u64 {
    let t = (va & USER_TBI_MASK) ^ (1u64 << 47);
    t.wrapping_sub(1u64 << 47)
}

/// Maps an arm64 VA in the user (TTBR0) view to its x86 linear address.
///
/// Returns `None` if `tbi` is false and bits 63:48 are non-zero, or if the resulting x86 address is non-canonical
/// (i.e. falls in the user hole `[0x0000_7FE0_0000_0000, 0x0000_8000_0000_0000)` or has bits 55:48 non-zero).
#[inline]
pub const fn user_va_to_x86(va: u64, tbi: bool) -> Option<u64> {
    if !tbi && (va >> 48) != 0 {
        return None;
    }
    let x86 = user_va_to_x86_raw(va);
    if is_canonical(x86) { Some(x86) } else { None }
}

/// Raw hardware sequence emitted for user-view memory accesses:
/// `((va & USER_TBI_MASK) ^ 2^47) - 2^47 + USER_GS_BASE`.
#[inline]
pub const fn user_va_to_x86_raw(va: u64) -> u64 {
    user_va_to_offset(va).wrapping_add(USER_GS_BASE)
}

/// Inverse of [`user_va_to_x86`], used by the `#PF` handler to recover the arm64 TTBR0 VA from `CR2`.
#[inline]
pub const fn user_x86_to_va(x86: u64) -> Option<u64> {
    let offset = x86.wrapping_sub(USER_GS_BASE);
    let t = offset.wrapping_add(1u64 << 47);
    let va = t ^ (1u64 << 47);
    if (va >> 48) == 0 { Some(va) } else { None }
}

/// Converts an executable code-cache VA (`CODE_EL1_VA_BASE` or `CODE_EL0_VA_BASE`) into its supervisor RW alias.
#[inline]
pub const fn code_exec_to_rw(exec_va: u64) -> Option<u64> {
    if exec_va >= CODE_EL1_VA_BASE && exec_va < CODE_EL1_VA_BASE + CODE_EL1_SIZE as u64 {
        Some(CODE_RW_VA_BASE + (exec_va - CODE_EL1_VA_BASE))
    } else if exec_va >= CODE_EL0_VA_BASE && exec_va < CODE_EL0_VA_BASE + CODE_EL0_SIZE as u64 {
        Some(CODE_RW_VA_BASE + CODE_EL1_SIZE as u64 + (exec_va - CODE_EL0_VA_BASE))
    } else {
        None
    }
}

/// Converts a guest physical RAM address into its window physmap VA.
#[inline]
pub const fn pa_to_physmap(pa: u64) -> u64 {
    PHYSMAP_VA_BASE.wrapping_add(pa)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subregions_fit_in_window_and_do_not_overlap() {
        let ranges = [
            (STUB_VA_BASE, STUB_SIZE as u64),
            (CTRL_VA_BASE, CTRL_SIZE as u64),
            (CODE_EL1_VA_BASE, CODE_EL1_SIZE as u64),
            (CODE_EL0_VA_BASE, CODE_EL0_SIZE as u64),
            (CODE_RW_VA_BASE, CODE_RW_SIZE as u64),
            (PHYSMAP_VA_BASE, PHYSMAP_MAX_SIZE),
        ];
        for &(start, size) in &ranges {
            let end = start + size;
            assert!(in_window(start), "{start:#x} outside window");
            assert!(end <= WINDOW_END, "{end:#x} exceeds window end");
        }
        for w in ranges.windows(2) {
            assert!(w[0].0 + w[0].1 <= w[1].0, "overlap: {w:x?}");
        }
        const { assert!(CTRL_OFF_SHARED + CTRL_SHARED_SIZE <= CTRL_SIZE) };
        const { assert!(EL0_LOOKUP_RW_VA + CTRL_LOOKUP_SIZE as u64 <= CTX_ALIAS_VA_BASE) };
        const { assert!(RAM_GPA_BASE + PHYSMAP_MAX_SIZE <= VCPU_GPA_BASE) };
        const { assert!((STUB_SIZE + CTRL_SIZE) as u64 <= VCPU_GPA_STRIDE) };
        assert_eq!(KERNEL_GS_BASE, 0x0000_8020_0000_0000);
        assert_eq!(USER_GS_BASE, 0x0000_0020_0000_0000);
        assert_eq!(WINDOW_BASE >> 39 & 0x1FF, 256);
    }

    #[test]
    fn user_view_never_reaches_window_exhaustive() {
        // Test every combination of top byte (sampled thoroughly), middle byte bits 55:48, bit 47,
        // and every 128 GiB slice across bits 46:37 plus boundary offsets.
        let top_bytes: &[u64] = &[0x00, 0x01, 0x55, 0x7F, 0x80, 0xAA, 0xFE, 0xFF];
        let mid_bytes: &[u64] = &[0x00, 0x01, 0x02, 0x40, 0x7F, 0x80, 0xFE, 0xFF];
        let offsets: &[u64] = &[0, 1, 0xFFF, 0x1_0000, (1 << 37) - 1];

        for &top in top_bytes {
            for &mid in mid_bytes {
                for bit47 in [0u64, 1u64] {
                    for slice in 0..1024u64 {
                        for &off in offsets {
                            let va = (top << 56) | (mid << 48) | (bit47 << 47) | (slice << 37) | off;
                            let x86 = user_va_to_x86_raw(va);
                            // Fundamental ADR-009 safety invariant:
                            // `x86` is either non-canonical OR strictly outside the Luigi window.
                            assert!(
                                !is_canonical(x86) || !in_window(x86),
                                "WINDOW BREACH: va={va:#018x} -> x86={x86:#018x}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn direct_form_never_reaches_the_window_with_a_canonical_offset() {
        // The CPU raises #GP unless both the offset and the linear address are canonical.
        let canonical_everywhere = |va: u64| {
            let offset = user_va_to_direct_offset(va);
            let x86 = offset.wrapping_add(USER_GS_BASE);
            (is_canonical(offset) && is_canonical(x86)).then_some(x86)
        };
        for top in 0..=0xFFFFu64 {
            // Every 128 GiB slice for the interesting tops, the slices around bit 47 for the others.
            let slices: &[u64] = if matches!(top, 0..=2 | 0x7F | 0x80 | 0xFF | 0x100 | 0xFF00 | 0xFFFE | 0xFFFF) {
                &core::array::from_fn::<u64, 2048, _>(|i| i as u64)
            } else {
                &[0, 1, 1022, 1023, 1024, 1025, 2046, 2047]
            };
            for &slice in slices {
                for off in [0, 1, 0xFFF, 0x100_1000, (1 << 37) - 8, (1 << 37) - 1] {
                    let va = (top << 48) | (slice << 37) | off;
                    let reached = canonical_everywhere(va);
                    if let Some(x86) = reached {
                        assert!(!in_window(x86), "WINDOW BREACH: va={va:#018x} -> x86={x86:#018x}");
                    }
                    if user_va_is_direct(va) {
                        // Same mapping as the masked form, so both share one set of page tables.
                        assert_eq!(reached, user_va_to_x86(va, false), "va={va:#018x}");
                    } else if let Some(x86) = reached {
                        // Invalid addresses can only land where the masked form maps VAs below 2^47. The root maps
                        // nothing there while a process uses the direct form.
                        assert_eq!(top, 1, "va={va:#018x}");
                        assert!(
                            user_x86_to_va(x86).is_some_and(|v| !user_va_is_direct(v)),
                            "va={va:#018x}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn user_view_offset_matches_old_linear_address_and_is_canonical() {
        // The final linear address must be identical to the old formula ((va & MASK) ^ 2^47) + (W - 2^47).
        let old_gs_base = WINDOW_SIZE.wrapping_sub(1u64 << 47);
        let top_bytes = [0x00, 0x01, 0x55, 0x7F, 0x80, 0xAA, 0xFE, 0xFF];
        for &top in &top_bytes {
            for &mid in &[0x00, 0x01, 0x40, 0xFF] {
                for bit47 in [0u64, 1u64] {
                    for slice in [0u64, 1, 0x3F, 0x40, 0x3FF] {
                        for &off in &[0u64, 0xFFF, 0x1_2345] {
                            let va = (top << 56) | (mid << 48) | (bit47 << 47) | (slice << 37) | off;
                            let old_x86 = ((va & USER_TBI_MASK) ^ (1u64 << 47)).wrapping_add(old_gs_base);
                            let new_x86 = user_va_to_offset(va).wrapping_add(USER_GS_BASE);
                            assert_eq!(new_x86, old_x86, "linear address changed for va={va:#018x}");
                        }
                    }
                }
            }
        }

        // With bits 55:48 zero, whenever the final linear address is canonical the `gs:` offset is too.
        for &top in &top_bytes {
            for bit47 in [0u64, 1u64] {
                for slice in 0..1024u64 {
                    for &off in &[0u64, 1, 0xFFF, 0x1_0000, (1 << 37) - 1] {
                        let va = (top << 56) | (bit47 << 47) | (slice << 37) | off;
                        let x86 = user_va_to_x86_raw(va);
                        if is_canonical(x86) {
                            assert!(
                                is_canonical(user_va_to_offset(va)),
                                "non-canonical offset for canonical x86: va={va:#018x} x86={x86:#018x}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn user_and_kernel_view_mappings_and_holes() {
        // Kernel TTBR1 linear map.
        let kva = 0xFFFF_0000_4000_1234;
        let kx86 = kernel_va_to_x86(kva).expect("TTBR1 mapped");
        assert!(is_canonical(kx86) && !in_window(kx86));
        assert_eq!(kernel_x86_to_va(kx86), kva);

        // Kernel guard hole (top 128 GiB).
        assert_eq!(kernel_va_to_x86(0xFFFF_FFE0_0000_0000), None);
        assert_eq!(kernel_va_to_x86(0xFFFF_FFFF_FFFF_F000), None);

        // Kernel view rejects TTBR0 user addresses.
        assert_eq!(kernel_va_to_x86(0x0000_0000_4000_0000), None);
        assert_eq!(kernel_va_to_x86(0x0000_AAAA_0000_0000), None);

        // User view maps low TTBR0, high PIE TTBR0, and top-of-TTBR0 stack.
        for uva in [
            0x0000_0000_4000_0000,
            0x0000_0040_0000_0000,
            0x0000_AAAA_0000_1000,
            0x0000_FFFF_FFFF_0000,
            0x0000_FFFF_FFFF_FFF8,
        ] {
            let ux86 = user_va_to_x86(uva, false).expect("TTBR0 mapped");
            assert!(is_canonical(ux86) && !in_window(ux86), "{uva:#x} -> {ux86:#x}");
            assert_eq!(user_x86_to_va(ux86), Some(uva));
        }

        // User hole [0x0000_7FE0_0000_0000, 0x0000_8000_0000_0000) is non-canonical.
        assert_eq!(user_va_to_x86(0x0000_7FE0_0000_0000, false), None);
        assert_eq!(user_va_to_x86(0x0000_7FFF_FFFF_F000, false), None);
        // Right outside the hole: valid!
        assert!(user_va_to_x86(0x0000_7FDF_FFFF_F000, false).is_some());
        assert!(user_va_to_x86(0x0000_8000_0000_0000, false).is_some());

        // TBI handling.
        let tagged = 0xAB00_AAAA_0000_1000;
        assert_eq!(user_va_to_x86(tagged, false), None);
        assert_eq!(
            user_va_to_x86(tagged, true),
            user_va_to_x86(0x0000_AAAA_0000_1000, false)
        );

        // User view rejects TTBR1 addresses even with TBI enabled.
        assert_eq!(user_va_to_x86(0xFFFF_0000_4000_0000, true), None);
        assert_eq!(user_va_to_x86(0x0001_0000_0000_0000, true), None);
    }

    #[test]
    fn code_rw_alias_round_trip() {
        assert_eq!(code_exec_to_rw(CODE_EL1_VA_BASE + 0x123), Some(CODE_RW_VA_BASE + 0x123));
        assert_eq!(
            code_exec_to_rw(CODE_EL0_VA_BASE + 0x456),
            Some(CODE_RW_VA_BASE + CODE_EL1_SIZE as u64 + 0x456)
        );
        assert_eq!(code_exec_to_rw(STUB_VA_BASE), None);
    }
}
