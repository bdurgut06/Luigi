//! arm64 stage-1 translation table walker (4 KiB granule, 48-bit VA, EL1&0 regime).
//!
//! Shared verbatim between `luigi-stub` (data faults, `LDTR`/`STTR`, `AT`, `DC ZVA`) and `luigi-vmm`
//! (execute permission checks in the host JIT per P-1).

use crate::proto::sysreg::VAL_ID_AA64MMFR0;

/// Trait for reading guest physical memory (8-byte table descriptors).
pub trait PhysReader {
    fn read_u64(&self, pa: u64) -> Option<u64>;
}

/// Relevant system-register state for a stage-1 walk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MmuConfig {
    pub sctlr: u64,
    pub tcr: u64,
    pub ttbr0: u64,
    pub ttbr1: u64,
    pub mair: u64,
}

// `SCTLR_EL1` bits.
pub const SCTLR_M: u64 = 1 << 0;
pub const SCTLR_A: u64 = 1 << 1;
pub const SCTLR_C: u64 = 1 << 2;
/// An SP base must be 16-byte aligned at EL1.
pub const SCTLR_SA: u64 = 1 << 3;
/// An SP base must be 16-byte aligned at EL0.
pub const SCTLR_SA0: u64 = 1 << 4;
pub const SCTLR_I: u64 = 1 << 12;
pub const SCTLR_WXN: u64 = 1 << 19;
pub const SCTLR_SPAN: u64 = 1 << 23;

/// The alignment checks that translated code makes. Part of the translation key.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct AlignChecks {
    /// Every load and store: `SCTLR_EL1.A`, or the MMU is off, which makes all data accesses Device accesses.
    pub data: bool,
    /// SP as a base register: `SCTLR_EL1.SA` at EL1, `SA0` at EL0.
    pub sp: bool,
}

impl AlignChecks {
    pub const NONE: AlignChecks = AlignChecks { data: false, sp: false };
    /// With the MMU off and `SA`/`SA0` clear.
    pub const MMU_OFF: AlignChecks = AlignChecks { data: true, sp: false };

    #[inline]
    pub const fn new(sctlr: u64, el: u8) -> AlignChecks {
        AlignChecks {
            data: sctlr & SCTLR_A != 0 || sctlr & SCTLR_M == 0,
            sp: sctlr & if el == 0 { SCTLR_SA0 } else { SCTLR_SA } != 0,
        }
    }
}

// `TCR_EL1` fields.
pub const TCR_EPD0: u64 = 1 << 7;
/// ASID is taken from `TTBR1_EL1` instead of `TTBR0_EL1`.
pub const TCR_A1: u64 = 1 << 22;
pub const TCR_EPD1: u64 = 1 << 23;
pub const TCR_TBI0: u64 = 1 << 37;
pub const TCR_TBI1: u64 = 1 << 38;
/// Unprivileged accesses to the addresses of `TTBR0_EL1` or `TTBR1_EL1` fault without a walk (`FEAT_E0PD`).
pub const TCR_E0PD0: u64 = 1 << 55;
pub const TCR_E0PD1: u64 = 1 << 56;

/// Address bits of a `TCR_EL1.IPS` or `ID_AA64MMFR0_EL1.PARange` value. Larger and reserved values mean 48 here, as
/// there is no `FEAT_LPA`.
const fn pa_size(field: u64) -> u32 {
    match field {
        0 => 32,
        1 => 36,
        2 => 40,
        3 => 42,
        4 => 44,
        _ => 48,
    }
}

/// Physical address bits of the CPU that the guest sees.
const IMPL_PA_BITS: u32 = pa_size(VAL_ID_AA64MMFR0 & 0xF);

impl MmuConfig {
    #[inline]
    pub const fn mmu_enabled(&self) -> bool {
        (self.sctlr & SCTLR_M) != 0
    }

    #[inline]
    pub const fn wxn(&self) -> bool {
        (self.sctlr & SCTLR_WXN) != 0
    }

    #[inline]
    pub const fn tbi0(&self) -> bool {
        (self.tcr & TCR_TBI0) != 0
    }

    #[inline]
    pub const fn tbi1(&self) -> bool {
        (self.tcr & TCR_TBI1) != 0
    }

    #[inline]
    pub const fn t0sz(&self) -> u32 {
        (self.tcr & 0x3F) as u32
    }

    #[inline]
    pub const fn t1sz(&self) -> u32 {
        ((self.tcr >> 16) & 0x3F) as u32
    }

    #[inline]
    pub const fn tg0(&self) -> u32 {
        ((self.tcr >> 14) & 0x3) as u32
    }

    #[inline]
    pub const fn tg1(&self) -> u32 {
        ((self.tcr >> 30) & 0x3) as u32
    }

    #[inline]
    pub const fn asid(&self) -> u8 {
        ((self.ttbr0 >> 48) & 0xFF) as u8
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessKind {
    Read,
    Write,
    Fetch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccessCtx {
    /// Current Exception Level (`0` or `1`).
    pub el: u8,
    /// True for unprivileged access instructions (`LDTR`/`STTR` at EL1, or `AT S1E0*`).
    pub unpriv: bool,
    /// Current `PSTATE.PAN`.
    pub pan: bool,
    pub kind: AccessKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalkFaultKind {
    AddressSize,
    Translation,
    AccessFlag,
    Permission,
    Alignment,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WalkFault {
    pub kind: WalkFaultKind,
    pub level: u8,
}

impl WalkFault {
    /// ARMv8-A DFSC / IFSC encoding for `ESR_EL1.ISS[5:0]` and `PAR_EL1.FST`.
    #[inline]
    pub const fn fsc(self) -> u32 {
        let base = match self.kind {
            WalkFaultKind::AddressSize => 0x00,
            WalkFaultKind::Translation => 0x04,
            WalkFaultKind::AccessFlag => 0x08,
            WalkFaultKind::Permission => 0x0C,
            WalkFaultKind::Alignment => 0x20,
        };
        base | (self.level as u32 & 0x3)
    }
}

/// Effective stage-1 permissions after combining leaf `AP`/`UXN`/`PXN`, table bits, implicit PXN, and `WXN`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Permissions {
    pub el1_r: bool,
    pub el1_w: bool,
    pub el1_x: bool,
    pub el0_r: bool,
    pub el0_w: bool,
    pub el0_x: bool,
    /// True if EL0 can read (or write) the page — used for `PSTATE.PAN` checks and user-view filtering.
    pub el0_accessible: bool,
    pub attr_idx: u8,
    pub mair_attr: u8,
}

impl Permissions {
    /// Device memory, where unaligned accesses fault. Only meaningful with the MMU on.
    pub const fn is_device(&self) -> bool {
        self.mair_attr & 0xF0 == 0
    }

    pub const fn allows(&self, ctx: AccessCtx) -> bool {
        let effective_el = if ctx.unpriv { 0 } else { ctx.el };
        match (effective_el, ctx.kind) {
            (0, AccessKind::Read) => self.el0_r,
            (0, AccessKind::Write) => self.el0_w,
            (0, AccessKind::Fetch) => self.el0_x,
            (_, AccessKind::Read) => self.el1_r,
            (_, AccessKind::Write) => self.el1_w,
            (_, AccessKind::Fetch) => self.el1_x,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WalkResult {
    pub pa: u64,
    /// `4096`, `2 MiB`, or `1 GiB`.
    pub page_size: u64,
    pub perms: Permissions,
    pub level: u8,
    /// `SH[1:0]` of the leaf descriptor.
    pub sh: u8,
    pub is_ttbr1: bool,
    /// The leaf is global (`nG == 0`): it does not belong to an ASID.
    pub global: bool,
}

/// Descriptor output-address mask (48-bit PA, bits 47:12).
const DESC_PA_MASK: u64 = 0x0000_FFFF_FFFF_F000;

/// Performs an arm64 stage-1 page-table walk for `va` under `cfg` and `ctx`.
pub fn walk<R: PhysReader + ?Sized>(
    cfg: &MmuConfig,
    va: u64,
    ctx: AccessCtx,
    reader: &R,
) -> Result<WalkResult, WalkFault> {
    // Bit 55 selects the half of the address space, also for a tagged address.
    let is_ttbr1 = (va >> 55) & 1 != 0;

    if !cfg.mmu_enabled() {
        // The address is the output address, so it must fit the physical address size. A tag is not part of it.
        let tbi = if is_ttbr1 { cfg.tbi1() } else { cfg.tbi0() };
        let addr = if tbi { va & (u64::MAX >> 8) } else { va };
        if addr >> IMPL_PA_BITS != 0 {
            return Err(WalkFault {
                kind: WalkFaultKind::AddressSize,
                level: 0,
            });
        }
        return Ok(WalkResult {
            pa: va & 0x0000_FFFF_FFFF_FFFF,
            page_size: 4096,
            perms: Permissions {
                el1_r: true,
                el1_w: true,
                el1_x: true,
                el0_r: true,
                el0_w: true,
                el0_x: true,
                el0_accessible: true,
                attr_idx: 0,
                mair_attr: 0,
            },
            level: 0,
            sh: 0b10,
            is_ttbr1: false,
            global: true,
        });
    }

    let (txsz, epd, e0pd, tbi, tg_ok, ttbr) = if is_ttbr1 {
        (
            cfg.t1sz(),
            (cfg.tcr & TCR_EPD1) != 0,
            (cfg.tcr & TCR_E0PD1) != 0,
            cfg.tbi1(),
            cfg.tg1() == 0b10,
            cfg.ttbr1,
        )
    } else {
        (
            cfg.t0sz(),
            (cfg.tcr & TCR_EPD0) != 0,
            (cfg.tcr & TCR_E0PD0) != 0,
            cfg.tbi0(),
            cfg.tg0() == 0b00,
            cfg.ttbr0,
        )
    };

    // Valid TxSZ range for 4 KiB granule (ARMv8-A without FEAT_LVA): 16..=39.
    if !(16..=39).contains(&txsz) || !tg_ok {
        return Err(WalkFault {
            kind: WalkFaultKind::Translation,
            level: 0,
        });
    }

    // Validate top bits of the VA against TxSZ and TBI.
    let va_bits = 64 - txsz;
    let top_shift = if tbi { 56 } else { 64 };
    let sign_check_mask = if top_shift == 64 {
        u64::MAX << va_bits
    } else {
        ((1u64 << top_shift) - 1) & (u64::MAX << va_bits)
    };
    let expected = if is_ttbr1 { sign_check_mask } else { 0 };
    if (va & sign_check_mask) != expected {
        return Err(WalkFault {
            kind: WalkFaultKind::Translation,
            level: 0,
        });
    }

    if epd || (e0pd && (ctx.unpriv || ctx.el == 0)) {
        return Err(WalkFault {
            kind: WalkFaultKind::Translation,
            level: 0,
        });
    }

    // Starting lookup level for 4 KiB granule.
    let start_level: u8 = if txsz <= 24 {
        0
    } else if txsz <= 33 {
        1
    } else {
        2
    };

    let start_shift = 12 + 9 * (3 - start_level) as u32;
    let start_idx_bits = (va_bits - start_shift).min(9);
    let root_align = ((1u64 << start_idx_bits) * 8).max(64);
    let mut table_pa = ttbr & 0x0000_FFFF_FFFF_FFFF & !(root_align - 1);
    // Address bits that no table or output address may have set (`TCR_EL1.IPS`).
    let ips = pa_size((cfg.tcr >> 32) & 0x7);
    let oversize = u64::MAX << if ips < IMPL_PA_BITS { ips } else { IMPL_PA_BITS };
    if table_pa & oversize != 0 {
        return Err(WalkFault {
            kind: WalkFaultKind::AddressSize,
            level: 0,
        });
    }
    // Note: top-level index mask shrinks when TxSZ > (64 - (39 + 9*(3-start_level)))?
    // Specifically: index bits are va[(39 - 9*level)..=(47 - 9*level)], masked to VA range.
    let mut ap_table = 0u64;
    let mut pxn_table = false;
    let mut uxn_table = false;

    let mut level = start_level;
    loop {
        let shift = 12 + 9 * (3 - level) as u32;
        let idx_bits = if level == start_level {
            (va_bits - shift).min(9)
        } else {
            9
        };
        let idx = (va >> shift) & ((1u64 << idx_bits) - 1);
        let desc_pa = table_pa + idx * 8;
        let desc = reader.read_u64(desc_pa).ok_or(WalkFault {
            kind: WalkFaultKind::AddressSize,
            level,
        })?;

        // Invalid descriptor (bit 0 == 0).
        if (desc & 1) == 0 {
            return Err(WalkFault {
                kind: WalkFaultKind::Translation,
                level,
            });
        }

        let is_table_bit = (desc & 2) != 0;
        if level < 3 && is_table_bit {
            // Next-level table descriptor. There is no `FEAT_HPDS`, so its permissions always apply.
            ap_table |= (desc >> 61) & 0x3;
            uxn_table |= (desc & (1 << 60)) != 0;
            pxn_table |= (desc & (1 << 59)) != 0;
            table_pa = desc & DESC_PA_MASK;
            if table_pa & oversize != 0 {
                return Err(WalkFault {
                    kind: WalkFaultKind::AddressSize,
                    level,
                });
            }
            level += 1;
            continue;
        }

        // At level 3, bit 1 must be 1 for a valid page descriptor (bit 1 == 0 is reserved/invalid).
        if level == 3 && !is_table_bit {
            return Err(WalkFault {
                kind: WalkFaultKind::Translation,
                level,
            });
        }
        // Level 0 block descriptors are invalid for 4 KiB granule.
        if level == 0 {
            return Err(WalkFault {
                kind: WalkFaultKind::Translation,
                level,
            });
        }

        // Compute output PA and page size.
        let page_size = 1u64 << shift;
        let page_mask = page_size - 1;
        let out_base = desc & DESC_PA_MASK & !page_mask;
        // Takes priority over the Access flag and permission faults.
        if out_base & oversize != 0 {
            return Err(WalkFault {
                kind: WalkFaultKind::AddressSize,
                level,
            });
        }

        // Access Flag (AF, bit 10).
        if (desc & (1 << 10)) == 0 {
            return Err(WalkFault {
                kind: WalkFaultKind::AccessFlag,
                level,
            });
        }

        let pa = out_base | (va & page_mask);

        // Combine leaf AP[2:1] with hierarchical APTable[1:0].
        let mut ap_priv = (desc >> 7) & 1; // AP[2]: 0 = RW, 1 = RO
        let mut ap_user = (desc >> 6) & 1; // AP[1]: 0 = EL1 only, 1 = EL1+EL0
        if (ap_table & 0b01) != 0 {
            // No EL0 access.
            ap_user = 0;
        }
        if (ap_table & 0b10) != 0 {
            // Read-only at all ELs.
            ap_priv = 1;
        }

        let el1_r = true;
        let el1_w = ap_priv == 0;
        let el0_r = ap_user != 0;
        let el0_w = ap_user != 0 && ap_priv == 0;
        let el0_accessible = el0_r || el0_w;

        let leaf_pxn = (desc & (1 << 53)) != 0;
        let leaf_uxn = (desc & (1 << 54)) != 0;
        let wxn = cfg.wxn();

        // Implicit PXN: EL0-writable pages are never executable at EL1.
        let mut el1_x = !leaf_pxn && !pxn_table && !el0_w;
        let mut el0_x = !leaf_uxn && !uxn_table;

        // SCTLR_EL1.WXN: any writable page is execute-never.
        if wxn {
            if el1_w {
                el1_x = false;
            }
            if el0_w {
                el0_x = false;
            }
        }

        let attr_idx = ((desc >> 2) & 0x7) as u8;
        let mair_attr = ((cfg.mair >> (attr_idx as u32 * 8)) & 0xFF) as u8;

        let perms = Permissions {
            el1_r,
            el1_w,
            el1_x,
            el0_r,
            el0_w,
            el0_x,
            el0_accessible,
            attr_idx,
            mair_attr,
        };

        // Check permission for the requested access.
        if !perms.allows(ctx) {
            return Err(WalkFault {
                kind: WalkFaultKind::Permission,
                level,
            });
        }

        // PSTATE.PAN: EL1 plain data access to an EL0-accessible page faults.
        // Instruction fetches and unprivileged (`LDTR`/`STTR`) accesses are exempt.
        if ctx.el == 1 && !ctx.unpriv && ctx.pan && ctx.kind != AccessKind::Fetch && perms.el0_accessible {
            return Err(WalkFault {
                kind: WalkFaultKind::Permission,
                level,
            });
        }

        return Ok(WalkResult {
            pa,
            page_size,
            perms,
            level,
            sh: ((desc >> 8) & 0x3) as u8,
            is_ttbr1,
            global: (desc & (1 << 11)) == 0,
        });
    }
}

/// Formats a stage-1 walk result into `PAR_EL1`.
pub const fn par_el1(res: Result<WalkResult, WalkFault>) -> u64 {
    const RES1: u64 = 1 << 11;
    match res {
        Ok(w) => {
            let attr = w.perms.mair_attr;
            // Device (`0000dd00`) and Normal Non-cacheable memory are Outer Shareable whatever the descriptor says.
            let sh = if attr & 0xF0 == 0 || attr == 0x44 { 0b10 } else { w.sh };
            // F=0, ATTR in bits 63:56, PA[47:12] in bits 47:12, SH in bits 8:7.
            ((attr as u64) << 56) | (w.pa & DESC_PA_MASK) | RES1 | ((sh as u64) << 7)
        }
        Err(f) => {
            // F=1, FST in bits 6:1.
            1 | ((f.fsc() as u64) << 1) | RES1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simple in-memory physical reader backed by a flat byte buffer starting at `base`.
    struct Mem {
        base: u64,
        data: Vec<u8>,
    }

    impl Mem {
        fn new(base: u64, size: usize) -> Mem {
            Mem {
                base,
                data: vec![0; size],
            }
        }

        fn write_u64(&mut self, pa: u64, val: u64) {
            let off = (pa - self.base) as usize;
            self.data[off..off + 8].copy_from_slice(&val.to_le_bytes());
        }
    }

    impl PhysReader for Mem {
        fn read_u64(&self, pa: u64) -> Option<u64> {
            let off = pa.checked_sub(self.base)? as usize;
            let bytes = self.data.get(off..off + 8)?;
            Some(u64::from_le_bytes(bytes.try_into().unwrap()))
        }
    }

    const AF: u64 = 1 << 10;
    const PXN: u64 = 1 << 53;
    const UXN: u64 = 1 << 54;
    const PXN_TBL: u64 = 1 << 59;
    const UXN_TBL: u64 = 1 << 60;
    const AP_TBL_NO_EL0: u64 = 1 << 61;
    const AP_TBL_RO: u64 = 1 << 62;

    fn base_cfg(t0_pa: u64, t1_pa: u64) -> MmuConfig {
        // 48-bit VA: T0SZ=16, T1SZ=16, TG0=0 (4K), TG1=2 (4K).
        MmuConfig {
            sctlr: SCTLR_M,
            tcr: 16 | (16 << 16) | (2 << 30),
            ttbr0: t0_pa,
            ttbr1: t1_pa,
            mair: 0xFF, // attr0 = normal WB
        }
    }

    fn setup_4k_page(mem: &mut Mem, l0_pa: u64, va: u64, out_pa: u64, tbl_flags: u64, leaf_flags: u64) {
        let l1 = l0_pa + 0x1000;
        let l2 = l0_pa + 0x2000;
        let l3 = l0_pa + 0x3000;
        mem.write_u64(l0_pa + ((va >> 39) & 0x1FF) * 8, l1 | 0b11);
        mem.write_u64(l1 + ((va >> 30) & 0x1FF) * 8, l2 | 0b11);
        mem.write_u64(l2 + ((va >> 21) & 0x1FF) * 8, l3 | tbl_flags | 0b11);
        mem.write_u64(l3 + ((va >> 12) & 0x1FF) * 8, out_pa | leaf_flags | 0b11);
    }

    #[test]
    fn exhaustive_permissions_ap_xn_wxn_pan_unpriv() {
        let va = 0x0000_0000_4000_1234;
        let target_pa = 0x0000_0000_5000_0000;

        for ap in 0u64..4 {
            for ap_tbl in 0u64..4 {
                for pxn in [false, true] {
                    for uxn in [false, true] {
                        for pxn_tbl in [false, true] {
                            for uxn_tbl in [false, true] {
                                for wxn in [false, true] {
                                    for hpd in [false, true] {
                                        let mut mem = Mem::new(0x1000_0000, 0x8000);
                                        let tbl_flags = (if ap_tbl & 1 != 0 { AP_TBL_NO_EL0 } else { 0 })
                                            | (if ap_tbl & 2 != 0 { AP_TBL_RO } else { 0 })
                                            | (if pxn_tbl { PXN_TBL } else { 0 })
                                            | (if uxn_tbl { UXN_TBL } else { 0 });
                                        let leaf_flags =
                                            AF | (ap << 6) | (if pxn { PXN } else { 0 }) | (if uxn { UXN } else { 0 });
                                        setup_4k_page(&mut mem, 0x1000_0000, va, target_pa, tbl_flags, leaf_flags);

                                        let mut cfg = base_cfg(0x1000_0000, 0x1000_4000);
                                        if wxn {
                                            cfg.sctlr |= SCTLR_WXN;
                                        }
                                        if hpd {
                                            // TCR_EL1.HPD0: no effect without FEAT_HPDS.
                                            cfg.tcr |= 1 << 41;
                                        }

                                        let eff_no_el0 = ap_tbl & 1 != 0;
                                        let eff_ro = ap_tbl & 2 != 0;
                                        let eff_pxn = pxn || pxn_tbl;
                                        let eff_uxn = uxn || uxn_tbl;

                                        let el0_acc = (ap & 1 != 0) && !eff_no_el0;
                                        let writable = (ap & 2 == 0) && !eff_ro;
                                        let el1_w = writable;
                                        let el0_w = el0_acc && writable;
                                        // Implicit PXN: EL0-writable is never EL1-executable.
                                        let el1_x = !eff_pxn && !el0_w && !(wxn && el1_w);
                                        let el0_x = !eff_uxn && !(wxn && el0_w);

                                        for el in [0u8, 1u8] {
                                            for unpriv in [false, true] {
                                                for pan in [false, true] {
                                                    for kind in [AccessKind::Read, AccessKind::Write, AccessKind::Fetch]
                                                    {
                                                        let ctx = AccessCtx { el, unpriv, pan, kind };
                                                        let res = walk(&cfg, va, ctx, &mem);
                                                        let eff_el = if unpriv { 0 } else { el };
                                                        let mut ok = match (eff_el, kind) {
                                                            (0, AccessKind::Read) => el0_acc,
                                                            (0, AccessKind::Write) => el0_w,
                                                            (0, AccessKind::Fetch) => el0_x,
                                                            (_, AccessKind::Read) => true,
                                                            (_, AccessKind::Write) => el1_w,
                                                            (_, AccessKind::Fetch) => el1_x,
                                                        };
                                                        if el == 1
                                                            && !unpriv
                                                            && pan
                                                            && kind != AccessKind::Fetch
                                                            && el0_acc
                                                        {
                                                            ok = false;
                                                        }
                                                        if ok {
                                                            let w = res.expect("expected walk ok");
                                                            assert_eq!(w.pa, target_pa + (va & 0xFFF));
                                                            assert_eq!(w.page_size, 4096);
                                                        } else {
                                                            let f = res.expect_err("expected perm fault");
                                                            assert_eq!(f.kind, WalkFaultKind::Permission);
                                                            assert_eq!(f.fsc(), 0x0F);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn block_sizes_af_fault_ttbr1_and_par() {
        let mut mem = Mem::new(0x1000_0000, 0x1_0000);
        let l0 = 0x1000_0000;
        let l1 = 0x1000_1000;
        let l2 = 0x1000_2000;
        let l3 = 0x1000_3000;
        let cfg = base_cfg(l0, l0);

        // L1 1 GiB block at 0x4000_0000 -> PA 0x4000_0000.
        mem.write_u64(l0, l1 | 0b11);
        mem.write_u64(l1 + 8, 0x4000_0000 | AF | 0b01);
        let r = walk(
            &cfg,
            0x4012_3456,
            AccessCtx {
                el: 1,
                unpriv: false,
                pan: false,
                kind: AccessKind::Read,
            },
            &mem,
        )
        .unwrap();
        assert_eq!(r.pa, 0x4012_3456);
        assert_eq!(r.page_size, 1 << 30);
        assert_eq!(r.level, 1);
        assert_eq!(par_el1(Ok(r)), (0xFFu64 << 56) | 0x4012_3000 | (1 << 11));

        // L2 2 MiB block at 0x0020_0000 -> PA 0x8020_0000.
        mem.write_u64(l1, l2 | 0b11);
        mem.write_u64(l2 + 8, 0x8020_0000 | AF | 0b01);
        let r2 = walk(
            &cfg,
            0x0020_0040,
            AccessCtx {
                el: 1,
                unpriv: false,
                pan: false,
                kind: AccessKind::Read,
            },
            &mem,
        )
        .unwrap();
        assert_eq!(r2.pa, 0x8020_0040);
        assert_eq!(r2.page_size, 2 << 20);
        assert_eq!(r2.level, 2);

        // AF=0 -> AccessFlag fault at L3 (FSC = 0x0B).
        mem.write_u64(l2 + 16, l3 | 0b11);
        mem.write_u64(l3, 0x9000_0000 | 0b11); // AF missing!
        let f = walk(
            &cfg,
            0x0040_0000,
            AccessCtx {
                el: 1,
                unpriv: false,
                pan: false,
                kind: AccessKind::Read,
            },
            &mem,
        )
        .unwrap_err();
        assert_eq!(f.kind, WalkFaultKind::AccessFlag);
        assert_eq!(f.fsc(), 0x0B);
        assert_eq!(par_el1(Err(f)), 1 | (0x0B << 1) | (1 << 11));

        // Unmapped L2 entry -> Translation fault at L2 (FSC = 0x06).
        let ft = walk(
            &cfg,
            0x0060_0000,
            AccessCtx {
                el: 1,
                unpriv: false,
                pan: false,
                kind: AccessKind::Read,
            },
            &mem,
        )
        .unwrap_err();
        assert_eq!(ft.kind, WalkFaultKind::Translation);
        assert_eq!(ft.fsc(), 0x06);

        // TTBR1 walk with TBI1 enabled.
        let mut cfg_tbi = cfg;
        cfg_tbi.tcr |= TCR_TBI1;
        let va_ttbr1 = 0xFFFF_0000_4000_0008;
        mem.write_u64(l0, l1 | 0b11); // index 0 in TTBR1
        let r3 = walk(
            &cfg_tbi,
            va_ttbr1,
            AccessCtx {
                el: 1,
                unpriv: false,
                pan: false,
                kind: AccessKind::Read,
            },
            &mem,
        )
        .unwrap();
        assert!(r3.is_ttbr1);
        assert_eq!(r3.pa, 0x4000_0008);
    }

    #[test]
    fn t0sz_25_starts_at_level_1() {
        let mut mem = Mem::new(0x2000_0000, 0x4000);
        let l1 = 0x2000_0000;
        let cfg = MmuConfig {
            sctlr: SCTLR_M,
            tcr: 25 | (16 << 16) | (2 << 30), // 39-bit TTBR0 VA
            ttbr0: l1,
            ttbr1: l1,
            mair: 0,
        };
        mem.write_u64(l1 + 8, 0x4000_0000 | AF | 0b01);
        let r = walk(
            &cfg,
            0x4000_0010,
            AccessCtx {
                el: 1,
                unpriv: false,
                pan: false,
                kind: AccessKind::Read,
            },
            &mem,
        )
        .unwrap();
        assert_eq!(r.pa, 0x4000_0010);
        assert_eq!(r.level, 1);

        // Out-of-range VA (>39 bits) fails translation at level 0.
        assert!(
            walk(
                &cfg,
                1u64 << 39,
                AccessCtx {
                    el: 1,
                    unpriv: false,
                    pan: false,
                    kind: AccessKind::Read,
                },
                &mem
            )
            .is_err()
        );
    }

    const READ_EL1: AccessCtx = AccessCtx {
        el: 1,
        unpriv: false,
        pan: false,
        kind: AccessKind::Read,
    };

    fn fault(kind: WalkFaultKind, level: u8) -> Result<u64, WalkFault> {
        Err(WalkFault { kind, level })
    }

    #[test]
    fn address_size_faults() {
        use WalkFaultKind::{AccessFlag, AddressSize, Permission, Translation};
        let mut mem = Mem::new(0x1000_0000, 0x5000);
        let [l0, l1, l2, l3] = [0x1000_0000, 0x1000_1000, 0x1000_2000, 0x1000_3000];
        let cfg = base_cfg(l0, l0); // IPS = 0: 32 bits
        let run = |mem: &Mem, cfg: &MmuConfig, va: u64| walk(cfg, va, READ_EL1, mem).map(|w| w.pa);
        let big = 1u64 << 32;

        // TTBR base: level 0, whatever level the walk starts at. The ASID is not part of the address.
        let mut high = cfg;
        high.ttbr0 = big | l0;
        assert_eq!(run(&mem, &high, 0), fault(AddressSize, 0));
        high.tcr = (high.tcr & !0x3F) | 34;
        assert_eq!(run(&mem, &high, 0), fault(AddressSize, 0));
        high.ttbr0 = (0xFFFF << 48) | l0;
        assert_eq!(run(&mem, &high, 0), fault(Translation, 2));

        // Table addresses at levels 0 to 2.
        mem.write_u64(l0, big | 0b11);
        assert_eq!(run(&mem, &cfg, 0), fault(AddressSize, 0));
        mem.write_u64(l0, l1 | 0b11);
        mem.write_u64(l1, big | 0b11);
        assert_eq!(run(&mem, &cfg, 0), fault(AddressSize, 1));
        mem.write_u64(l1, l2 | 0b11);
        mem.write_u64(l2, big | 0b11);
        assert_eq!(run(&mem, &cfg, 0), fault(AddressSize, 2));
        mem.write_u64(l2, l3 | 0b11);

        // Blocks and pages. The fault comes before the Access flag and permission faults.
        mem.write_u64(l1 + 8, big | 0b01);
        assert_eq!(run(&mem, &cfg, 1 << 30), fault(AddressSize, 1));
        mem.write_u64(l2 + 8, big | 0b01);
        assert_eq!(run(&mem, &cfg, 1 << 21), fault(AddressSize, 2));
        mem.write_u64(l3, big | 0b11);
        assert_eq!(run(&mem, &cfg, 0), fault(AddressSize, 3));
        mem.write_u64(l3, big | AF | (1 << 7) | 0b11);
        let write = AccessCtx {
            kind: AccessKind::Write,
            ..READ_EL1
        };
        assert_eq!(walk(&cfg, 0, write, &mem).map(|w| w.pa), fault(AddressSize, 3));
        // An invalid descriptor comes first.
        mem.write_u64(l3, big | 0b01);
        assert_eq!(run(&mem, &cfg, 0), fault(Translation, 3));

        // IPS = 1 (36 bits) makes the same address fit, so the next check applies.
        let mut ips36 = cfg;
        ips36.tcr |= 1 << 32;
        mem.write_u64(l3, big | 0b11);
        assert_eq!(run(&mem, &ips36, 0), fault(AccessFlag, 3));
        mem.write_u64(l3, big | AF | (1 << 7) | 0b11);
        assert_eq!(run(&mem, &ips36, 0), Ok(big));
        assert_eq!(walk(&ips36, 0, write, &mem).map(|w| w.pa), fault(Permission, 3));

        // Reserved IPS values are limited to the implemented 48 bits, which every descriptor address fits.
        let mut ips7 = cfg;
        ips7.tcr |= 7 << 32;
        mem.write_u64(l3, 0x0000_FFFF_FFFF_F000 | AF | 0b11);
        assert_eq!(run(&mem, &ips7, 0), Ok(0x0000_FFFF_FFFF_F000));
    }

    #[test]
    fn address_size_fault_with_the_mmu_off() {
        let mem = Mem::new(0, 0);
        let mut cfg = MmuConfig::default();
        let run = |cfg: &MmuConfig, va: u64| walk(cfg, va, READ_EL1, &mem).map(|w| w.pa);
        let top = (1u64 << 48) - 1;
        assert_eq!(run(&cfg, top), Ok(top));
        assert_eq!(run(&cfg, 1 << 48), fault(WalkFaultKind::AddressSize, 0));
        assert_eq!(run(&cfg, (0xAB << 56) | 0x1000), fault(WalkFaultKind::AddressSize, 0));
        cfg.tcr = TCR_TBI0;
        assert_eq!(run(&cfg, (0xAB << 56) | 0x1000), Ok(0x1000));
    }

    #[test]
    fn par_el1_shareability() {
        let mut mem = Mem::new(0x1000_0000, 0x4000);
        let mut cfg = base_cfg(0x1000_0000, 0x1000_0000);
        cfg.mair = 0x00_BB_44_04_FF; // attr0 = WB, 1 = Device-nGnRE, 2 = Non-cacheable, 3 = WT
        for (attr_idx, desc_sh, par_sh) in [(0, 0, 0), (0, 3, 3), (1, 3, 2), (2, 0, 2), (3, 3, 3), (4, 3, 2)] {
            let leaf = AF | (desc_sh << 8) | (attr_idx << 2);
            setup_4k_page(&mut mem, 0x1000_0000, 0, 0x5000_0000, 0, leaf);
            let par = par_el1(walk(&cfg, 0, READ_EL1, &mem));
            assert_eq!((par >> 7) & 3, par_sh, "attr {attr_idx}, SH {desc_sh}");
        }
    }

    #[test]
    fn align_checks_follow_sctlr() {
        assert_eq!(AlignChecks::new(0, 0), AlignChecks::MMU_OFF);
        assert_eq!(AlignChecks::new(SCTLR_M, 1), AlignChecks::NONE);
        assert!(AlignChecks::new(SCTLR_M | SCTLR_A, 0).data);
        for (sctlr, el, sp) in [
            (SCTLR_SA, 1, true),
            (SCTLR_SA, 0, false),
            (SCTLR_SA0, 0, true),
            (SCTLR_SA0, 1, false),
        ] {
            assert_eq!(AlignChecks::new(sctlr | SCTLR_M, el), AlignChecks { data: false, sp });
        }
    }
}
