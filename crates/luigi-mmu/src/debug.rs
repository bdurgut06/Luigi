//! arm64 self-hosted debug: breakpoint and watchpoint registers, and what they match.
//!
//! Shared by the stub, which raises the exceptions, and the host, which has to keep [`VcpuPrivState::debug_flags`]
//! right when it writes the registers.
//!
//! [`VcpuPrivState::debug_flags`]: crate::proto::VcpuPrivState::debug_flags

use crate::proto::PSTATE_D;

/// Implemented breakpoints (`ID_AA64DFR0_EL1.BRPs` + 1).
pub const NUM_BREAKPOINTS: usize = 6;
/// Implemented watchpoints (`ID_AA64DFR0_EL1.WRPs` + 1).
pub const NUM_WATCHPOINTS: usize = 4;

pub const MDSCR_SS: u64 = 1 << 0;
pub const MDSCR_KDE: u64 = 1 << 13;
pub const MDSCR_MDE: u64 = 1 << 15;

// Bits of `VcpuPrivState::debug_flags`. The dispatch loop takes its fast path while all of them are 0.
/// The host asks for one guest instruction at a time (GDB single step).
pub const DBG_HOST_STEP: u32 = 1 << 0;
/// `MDSCR_EL1.SS` with the OS lock clear. Whether a step is active also depends on the Exception level.
pub const DBG_GUEST_STEP: u32 = 1 << 1;
const DBG_BP_EL0: u32 = 1 << 2;
const DBG_WP_EL0: u32 = 1 << 4;

/// Set while a breakpoint can match at `el`.
pub const fn dbg_breakpoints(el: u8) -> u32 {
    DBG_BP_EL0 << (el != 0) as u32
}

/// Set while a watchpoint can match accesses of `el`.
pub const fn dbg_watchpoints(el: u8) -> u32 {
    DBG_WP_EL0 << (el != 0) as u32
}

/// `DBGBVR<n>_EL1`, `DBGBCR<n>_EL1`, `DBGWVR<n>_EL1` and `DBGWCR<n>_EL1`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DebugRegs {
    pub bvr: [u64; NUM_BREAKPOINTS],
    pub bcr: [u64; NUM_BREAKPOINTS],
    pub wvr: [u64; NUM_WATCHPOINTS],
    pub wcr: [u64; NUM_WATCHPOINTS],
}

/// True if the system register `reg` is in the space of the breakpoint and watchpoint registers, implemented or not.
pub const fn is_point_register(reg: u16) -> bool {
    // `op0` = 2, `op1` = 0, `CRn` = 0, `op2` = 4..=7; `CRm` is the number.
    reg & 0xFF80 == 0x8000 && reg & 7 >= 4
}

impl DebugRegs {
    /// The register `reg` and its writable bits, or `None` if there is no such breakpoint or watchpoint register.
    pub fn register(&mut self, reg: u16) -> Option<(&mut u64, u64)> {
        if !is_point_register(reg) {
            return None;
        }
        let n = ((reg >> 3) & 0xF) as usize;
        match reg & 7 {
            4 => Some((self.bvr.get_mut(n)?, !3)),
            5 => Some((self.bcr.get_mut(n)?, 0x00FF_E1E7)),
            6 => Some((self.wvr.get_mut(n)?, !3)),
            _ => Some((self.wcr.get_mut(n)?, 0x1F1F_FFFF)),
        }
    }
}

/// An address comparison ignores the tag byte; bit 55 still tells the two halves apart.
const ADDR_MASK: u64 = 0x00FF_FFFF_FFFF_FFFF;

/// A breakpoint that can currently match.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Breakpoint {
    pub addr: u64,
    /// Bit `el` is set if it matches at that Exception level. 0 for a disabled one.
    pub els: u8,
}

/// A watchpoint that can currently match.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Watchpoint {
    pub start: u64,
    pub len: u64,
    /// If not 0, only these bytes of the 8 at `start` are watched.
    pub bas: u8,
    /// Bit 0: loads; bit 1: stores.
    pub lsc: u8,
    /// Bit `el` is set if it matches accesses of that Exception level. 0 for a disabled one.
    pub els: u8,
}

impl Watchpoint {
    /// Whether `[va, va + size)` overlaps the range, ignoring the byte selection.
    fn overlaps(&self, va: u64, size: u64) -> bool {
        (self.start.wrapping_sub(va) & ADDR_MASK) < size || (va.wrapping_sub(self.start) & ADDR_MASK) < self.len
    }

    /// Whether the access of `size` bytes at `va` touches a watched byte.
    fn hits(&self, va: u64, size: u64) -> bool {
        if self.bas == 0 {
            return self.overlaps(va, size);
        }
        (0..8).any(|i| self.bas >> i & 1 != 0 && (self.start.wrapping_add(i).wrapping_sub(va) & ADDR_MASK) < size)
    }
}

/// The enabled breakpoints and watchpoints, as far as `MDSCR_EL1` and the OS lock let them match. `PSTATE.D` is not
/// included, because it changes on every exception.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ActiveDebug {
    pub breakpoints: [Breakpoint; NUM_BREAKPOINTS],
    pub watchpoints: [Watchpoint; NUM_WATCHPOINTS],
}

/// The Exception levels that the control register `cr` of an enabled point selects. EL1 needs `MDSCR_EL1.KDE`.
fn selected_els(cr: u64, mdscr: u64) -> u8 {
    // `SSC` = 0b10 is Secure state only, which does not exist. There is no EL2 or EL3 for `HMC` to add.
    if cr & 1 == 0 || (cr >> 14) & 3 == 2 {
        return 0;
    }
    let pac = (cr >> 1) as u8 & 3;
    let el1 = pac & 1 != 0 && mdscr & MDSCR_KDE != 0;
    (pac >> 1) | (el1 as u8) << 1
}

impl ActiveDebug {
    pub fn new(regs: &DebugRegs, mdscr: u64, oslk: bool) -> ActiveDebug {
        let mut active = ActiveDebug::default();
        if mdscr & MDSCR_MDE == 0 || oslk {
            return active;
        }
        for (i, bp) in active.breakpoints.iter_mut().enumerate() {
            let bcr = regs.bcr[i];
            // Only unlinked address matching (`BT` = 0) is implemented. Linked and context matching never match.
            let els = selected_els(bcr, mdscr);
            if els != 0 && (bcr >> 20) & 0xF == 0 {
                *bp = Breakpoint {
                    addr: regs.bvr[i] & !3,
                    els,
                };
            }
        }
        for (i, wp) in active.watchpoints.iter_mut().enumerate() {
            let (wcr, wvr) = (regs.wcr[i], regs.wvr[i]);
            let els = selected_els(wcr, mdscr);
            let lsc = (wcr >> 3) as u8 & 3;
            // `WT` = 1 (linked) is not implemented.
            if els == 0 || lsc == 0 || wcr & (1 << 20) != 0 {
                continue;
            }
            let mask = (wcr >> 24) & 0x1F;
            let bas = (wcr >> 5) as u8;
            *wp = if mask >= 3 {
                let len = 1 << mask;
                Watchpoint {
                    start: wvr & !(len - 1),
                    len,
                    bas: 0,
                    lsc,
                    els,
                }
            } else {
                // With bit 2 of the address set, `BAS[3:0]` selects bytes of that word.
                let bas = if wvr & 4 != 0 { bas << 4 } else { bas };
                if bas == 0 {
                    continue;
                }
                Watchpoint {
                    start: wvr & !7,
                    len: 8,
                    bas,
                    lsc,
                    els,
                }
            };
        }
        active
    }

    /// The `debug_flags` bits for the breakpoints and watchpoints.
    pub fn flags(&self) -> u32 {
        let mut flags = 0;
        for el in 0..2 {
            if self.breakpoints.iter().any(|b| b.els >> el & 1 != 0) {
                flags |= dbg_breakpoints(el);
            }
            if self.watchpoints.iter().any(|w| w.els >> el & 1 != 0) {
                flags |= dbg_watchpoints(el);
            }
        }
        flags
    }

    /// Whether the page of `pc` holds a breakpoint for `el`.
    pub fn breakpoint_in_page(&self, el: u8, pc: u64) -> bool {
        self.breakpoints
            .iter()
            .any(|b| b.els >> el & 1 != 0 && (b.addr ^ pc) & ADDR_MASK & !0xFFF == 0)
    }

    pub fn breakpoint_at(&self, el: u8, pc: u64) -> bool {
        self.breakpoints
            .iter()
            .any(|b| b.els >> el & 1 != 0 && (b.addr ^ pc) & ADDR_MASK == 0)
    }

    /// Whether the page of `va` holds a watched byte for `el`, so that no access to it may bypass the check.
    pub fn watchpoint_in_page(&self, el: u8, va: u64) -> bool {
        self.watchpoints
            .iter()
            .any(|w| w.els >> el & 1 != 0 && w.overlaps(va & !0xFFF, 4096))
    }

    /// Whether an access of `el` to `[va, va + size)` that loads and/or stores hits a watchpoint.
    pub fn watchpoint_hit(&self, el: u8, va: u64, size: u64, load: bool, store: bool) -> bool {
        let kind = load as u8 | (store as u8) << 1;
        self.watchpoints
            .iter()
            .any(|w| w.els >> el & 1 != 0 && w.lsc & kind != 0 && w.hits(va, size))
    }
}

/// Breakpoints, and watchpoints, that the host's debugger can set on one vCPU.
pub const MAX_HOST_POINTS: usize = 16;

/// The breakpoints and watchpoints of the host's debugger. They match at both Exception levels, whatever the guest's
/// registers say, and stop the vCPU instead of raising an exception.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostDebug {
    breakpoints: [u64; MAX_HOST_POINTS],
    watchpoints: [Watchpoint; MAX_HOST_POINTS],
    num_breakpoints: u32,
    num_watchpoints: u32,
}

/// A range that the host watches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostWatch {
    pub addr: u64,
    pub len: u64,
    pub load: bool,
    pub store: bool,
}

impl HostDebug {
    /// The lists, or `None` if one is too long or a watched range is empty, too long or watches nothing.
    pub fn new(breakpoints: &[u64], watchpoints: &[HostWatch]) -> Option<HostDebug> {
        let mut host = HostDebug::default();
        host.breakpoints
            .get_mut(..breakpoints.len())?
            .copy_from_slice(breakpoints);
        for (slot, w) in host
            .watchpoints
            .get_mut(..watchpoints.len())?
            .iter_mut()
            .zip(watchpoints)
        {
            if w.len == 0 || w.len > 1 << 32 || !(w.load || w.store) {
                return None;
            }
            *slot = Watchpoint {
                start: w.addr,
                len: w.len,
                bas: 0,
                lsc: w.load as u8 | (w.store as u8) << 1,
                els: 3,
            };
        }
        host.num_breakpoints = breakpoints.len() as u32;
        host.num_watchpoints = watchpoints.len() as u32;
        Some(host)
    }

    fn breakpoints(&self) -> &[u64] {
        &self.breakpoints[..(self.num_breakpoints as usize).min(MAX_HOST_POINTS)]
    }

    fn watchpoints(&self) -> &[Watchpoint] {
        &self.watchpoints[..(self.num_watchpoints as usize).min(MAX_HOST_POINTS)]
    }

    /// The `debug_flags` bits: the lists count at both Exception levels.
    pub fn flags(&self) -> u32 {
        let mut flags = 0;
        if !self.breakpoints().is_empty() {
            flags |= dbg_breakpoints(0) | dbg_breakpoints(1);
        }
        if !self.watchpoints().is_empty() {
            flags |= dbg_watchpoints(0) | dbg_watchpoints(1);
        }
        flags
    }

    pub fn breakpoint_in_page(&self, pc: u64) -> bool {
        self.breakpoints().iter().any(|&b| (b ^ pc) & ADDR_MASK & !0xFFF == 0)
    }

    pub fn breakpoint_at(&self, pc: u64) -> bool {
        self.breakpoints().iter().any(|&b| (b ^ pc) & ADDR_MASK == 0)
    }

    pub fn watchpoint_in_page(&self, va: u64) -> bool {
        self.watchpoints().iter().any(|w| w.overlaps(va & !0xFFF, 4096))
    }

    /// The watchpoint that an access of `size` bytes at `va` hits.
    pub fn watchpoint_hit(&self, va: u64, size: u64, load: bool, store: bool) -> Option<&Watchpoint> {
        let kind = load as u8 | (store as u8) << 1;
        self.watchpoints()
            .iter()
            .find(|w| w.lsc & kind != 0 && w.hits(va, size))
    }
}

/// Whether `PSTATE` lets a debug exception that is enabled for `el` be taken. `PSTATE.D` only masks EL1.
pub const fn unmasked(el: u8, pstate: u64) -> bool {
    el == 0 || pstate & PSTATE_D == 0
}

/// Whether software step is active at `el`: then `PSTATE.SS` says whether the next instruction may still run.
pub const fn step_active(el: u8, mdscr: u64, oslk: bool, pstate: u64) -> bool {
    mdscr & MDSCR_SS != 0 && !oslk && (el == 0 || (mdscr & MDSCR_KDE != 0 && unmasked(el, pstate)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proto::sysreg::enc;

    const ON: u64 = MDSCR_MDE;

    fn regs(bcr: u64, wcr: u64, wvr: u64) -> DebugRegs {
        let mut r = DebugRegs::default();
        (r.bvr[1], r.bcr[1], r.wcr[2], r.wvr[2]) = (0x1004, bcr, wcr, wvr);
        r
    }

    #[test]
    fn point_registers() {
        let mut r = DebugRegs::default();
        let (bvr, mask) = r.register(enc(2, 0, 0, 5, 4)).expect("DBGBVR5_EL1");
        *bvr = mask;
        assert_eq!(r.bvr[5], !3);
        assert!(r.register(enc(2, 0, 0, 6, 4)).is_none());
        assert!(r.register(enc(2, 0, 0, 4, 6)).is_none());
        assert!(is_point_register(enc(2, 0, 0, 15, 7)));
        assert!(!is_point_register(enc(2, 0, 0, 2, 2))); // MDSCR_EL1
        assert!(!is_point_register(enc(2, 0, 1, 0, 4))); // OSLAR_EL1
    }

    #[test]
    fn breakpoints_need_mde_the_os_lock_clear_and_kde_at_el1() {
        let r = regs(0xF << 5 | 3 << 1 | 1, 0, 0);
        assert_eq!(ActiveDebug::new(&r, 0, false), ActiveDebug::default());
        assert_eq!(ActiveDebug::new(&r, ON, true), ActiveDebug::default());
        let a = ActiveDebug::new(&r, ON, false);
        assert_eq!(a.flags(), dbg_breakpoints(0));
        assert!(a.breakpoint_at(0, 0x1004) && !a.breakpoint_at(1, 0x1004));
        assert!(a.breakpoint_in_page(0, 0x1FFC) && !a.breakpoint_in_page(0, 0x2000));
        let a = ActiveDebug::new(&r, ON | MDSCR_KDE, false);
        assert_eq!(a.flags(), dbg_breakpoints(0) | dbg_breakpoints(1));
        // A linked or context-matching type never matches.
        let linked = regs(1 << 20 | 3 << 1 | 1, 0, 0);
        assert_eq!(ActiveDebug::new(&linked, ON, false).flags(), 0);
    }

    #[test]
    fn watchpoint_byte_selection_and_masks() {
        // Stores to bytes 2 and 3 of the word at 0x2004, EL0.
        let a = ActiveDebug::new(&regs(0, 0x0C << 5 | 2 << 3 | 2 << 1 | 1, 0x2004), ON, false);
        assert_eq!(a.flags(), dbg_watchpoints(0));
        assert!(a.watchpoint_hit(0, 0x2006, 1, false, true));
        assert!(a.watchpoint_hit(0, 0x2000, 8, false, true));
        assert!(!a.watchpoint_hit(0, 0x2004, 2, false, true));
        assert!(!a.watchpoint_hit(0, 0x2008, 8, false, true));
        assert!(!a.watchpoint_hit(0, 0x2006, 1, true, false), "stores only");
        assert!(!a.watchpoint_hit(1, 0x2006, 1, false, true));
        assert!(a.watchpoint_in_page(0, 0x2FF0) && !a.watchpoint_in_page(0, 0x3000));
        // A tagged address matches too.
        assert!(a.watchpoint_hit(0, 0x5500_0000_0000_2006, 1, false, true));

        // `MASK` = 13: 8 KiB, both kinds.
        let a = ActiveDebug::new(&regs(0, 13 << 24 | 0xFF << 5 | 3 << 3 | 2 << 1 | 1, 0x4000), ON, false);
        assert!(a.watchpoint_hit(0, 0x5FFF, 1, true, false));
        assert!(a.watchpoint_hit(0, 0x3FFF, 2, false, true));
        assert!(!a.watchpoint_hit(0, 0x6000, 8, true, true));
        assert!(a.watchpoint_in_page(0, 0x5000) && !a.watchpoint_in_page(0, 0x6000));
    }

    #[test]
    fn host_points_match_at_both_els() {
        let watch = HostWatch {
            addr: 0x2003,
            len: 2,
            load: true,
            store: false,
        };
        let h = HostDebug::new(&[0x1004], &[watch]).expect("in the limits");
        assert_eq!(
            h.flags(),
            dbg_breakpoints(0) | dbg_breakpoints(1) | dbg_watchpoints(0) | dbg_watchpoints(1)
        );
        assert!(h.breakpoint_at(0x1004) && !h.breakpoint_at(0x1008) && h.breakpoint_in_page(0x1FFC));
        assert!(h.watchpoint_hit(0x2004, 1, true, false).is_some());
        assert!(h.watchpoint_hit(0x2000, 4, true, false).is_some());
        assert!(h.watchpoint_hit(0x2005, 1, true, false).is_none());
        assert!(h.watchpoint_hit(0x2004, 1, false, true).is_none());
        assert_eq!(HostDebug::default().flags(), 0);
        assert!(HostDebug::new(&[0; MAX_HOST_POINTS + 1], &[]).is_none());
        assert!(HostDebug::new(&[], &[HostWatch { len: 0, ..watch }]).is_none());
    }

    #[test]
    fn step_needs_kde_and_an_unmasked_d_at_el1() {
        assert!(step_active(0, MDSCR_SS, false, PSTATE_D));
        assert!(!step_active(0, MDSCR_SS, true, 0));
        assert!(!step_active(1, MDSCR_SS, false, 0));
        assert!(step_active(1, MDSCR_SS | MDSCR_KDE, false, 0));
        assert!(!step_active(1, MDSCR_SS | MDSCR_KDE, false, PSTATE_D));
    }
}
