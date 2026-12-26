//! Which system registers and system instructions EL0 may use, and the syndrome of a trapped access.

use crate::proto::sysreg::{self, enc};

// `SCTLR_EL1` bits that control EL0.
/// EL0 may access `DAIF`.
pub const SCTLR_UMA: u64 = 1 << 9;
/// EL0 may use `DC ZVA`.
pub const SCTLR_DZE: u64 = 1 << 14;
/// EL0 may read `CTR_EL0`.
pub const SCTLR_UCT: u64 = 1 << 15;
/// `WFI` at EL0 is not trapped.
pub const SCTLR_NTWI: u64 = 1 << 16;
/// `WFE` at EL0 is not trapped.
pub const SCTLR_NTWE: u64 = 1 << 18;
/// EL0 may use `DC CVAC`, `DC CVAU`, `DC CIVAC` and `IC IVAU`.
pub const SCTLR_UCI: u64 = 1 << 26;

/// `MDSCR_EL1.TDCC`: the Debug Comms Channel registers are trapped at EL0.
pub const MDSCR_TDCC: u64 = 1 << 12;

// `CNTKCTL_EL1` bits.
pub const CNTKCTL_EL0PCTEN: u64 = 1 << 0;
pub const CNTKCTL_EL0VCTEN: u64 = 1 << 1;
pub const CNTKCTL_EL0VTEN: u64 = 1 << 8;
pub const CNTKCTL_EL0PTEN: u64 = 1 << 9;

const DC_ZVA: u16 = enc(1, 3, 7, 4, 1);
const IC_IVAU: u16 = enc(1, 3, 7, 5, 1);
const DC_CVAC: u16 = enc(1, 3, 7, 10, 1);
const DC_CVAU: u16 = enc(1, 3, 7, 11, 1);
const DC_CIVAC: u16 = enc(1, 3, 7, 14, 1);
/// `MSR DAIFSet, #imm` and `MSR DAIFClr, #imm`; the immediate is in the `CRm` field.
const MSR_DAIFSET: u16 = enc(0, 3, 4, 0, 6);
const MSR_DAIFCLR: u16 = enc(0, 3, 4, 0, 7);
const CRM_MASK: u16 = 0xF << 3;

/// What an EL0 access to a system register or a system instruction does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum El0Access {
    Allowed,
    /// EL1 disabled the access: exception with [`sysreg_trap_esr`].
    Trapped,
    /// The encoding is UNDEFINED at EL0: exception with [`crate::ESR_UNDEF`].
    Undefined,
}

/// Decides about the EL0 access to `reg` (`op0:op1:CRn:CRm:op2`; `op0` is 1 for `SYS` and 0 for `MSR (immediate)`).
pub const fn el0_access(reg: u16, write: bool, sctlr: u64, cntkctl: u64, mdscr: u64) -> El0Access {
    let enabled = match reg {
        sysreg::NZCV | sysreg::FPCR | sysreg::FPSR | sysreg::TPIDR_EL0 => true,
        sysreg::TPIDRRO_EL0 | sysreg::DCZID_EL0 if !write => true,
        sysreg::CTR_EL0 if !write => sctlr & SCTLR_UCT != 0,
        sysreg::DAIF => sctlr & SCTLR_UMA != 0,
        sysreg::CNTFRQ_EL0 if !write => cntkctl & (CNTKCTL_EL0PCTEN | CNTKCTL_EL0VCTEN) != 0,
        sysreg::CNTPCT_EL0 if !write => cntkctl & CNTKCTL_EL0PCTEN != 0,
        sysreg::CNTVCT_EL0 if !write => cntkctl & CNTKCTL_EL0VCTEN != 0,
        sysreg::CNTP_TVAL_EL0 | sysreg::CNTP_CTL_EL0 | sysreg::CNTP_CVAL_EL0 => cntkctl & CNTKCTL_EL0PTEN != 0,
        sysreg::CNTV_TVAL_EL0 | sysreg::CNTV_CTL_EL0 | sysreg::CNTV_CVAL_EL0 => cntkctl & CNTKCTL_EL0VTEN != 0,
        sysreg::MDCCSR_EL0 if !write => mdscr & MDSCR_TDCC == 0,
        sysreg::DBGDTR_EL0 | sysreg::DBGDTRRX_EL0 => mdscr & MDSCR_TDCC == 0,
        DC_ZVA if write => sctlr & SCTLR_DZE != 0,
        IC_IVAU | DC_CVAC | DC_CVAU | DC_CIVAC if write => sctlr & SCTLR_UCI != 0,
        _ if matches!(reg & !CRM_MASK, MSR_DAIFSET | MSR_DAIFCLR) => sctlr & SCTLR_UMA != 0,
        _ => return El0Access::Undefined,
    };
    if enabled {
        El0Access::Allowed
    } else {
        El0Access::Trapped
    }
}

/// `CNTKCTL_EL1.EVNTEN`: the event stream of the virtual counter is enabled.
pub const CNTKCTL_EVNTEN: u64 = 1 << 2;

/// `ESR_EL1` of a trapped `MSR`, `MRS` or `SYS` (EC 0x18) that names `reg` and the transfer register `rt`.
pub const fn sysreg_trap_esr(reg: u16, rt: u8, write: bool) -> u64 {
    let reg = reg as u64;
    let (op0, op1, crn, crm, op2) = (reg >> 14, reg >> 11 & 7, reg >> 7 & 0xF, reg >> 3 & 0xF, reg & 7);
    0x18 << 26
        | 1 << 25
        | op0 << 20
        | op2 << 17
        | op1 << 14
        | crn << 10
        | (rt as u64 & 0x1F) << 5
        | crm << 1
        | !write as u64
}

/// `ESR_EL1` of a trapped `WFI` or `WFE` (EC 0x01, condition `AL`).
pub const fn wfx_trap_esr(wfe: bool) -> u64 {
    0x01 << 26 | 1 << 25 | 1 << 24 | 0xE << 20 | wfe as u64
}

/// The `DC` instructions that translated code may run without asking the stub. Part of the translation key.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DcOps {
    /// `DC ZVA`.
    pub zva: bool,
    /// Cleaning by address (`DC CVAC`, `CVAU`, `CIVAC`).
    pub clean: bool,
}

impl DcOps {
    pub const ALL: DcOps = DcOps { zva: true, clean: true };

    #[inline]
    pub const fn new(sctlr: u64, el: u8) -> DcOps {
        DcOps {
            zva: el != 0 || sctlr & SCTLR_DZE != 0,
            clean: el != 0 || sctlr & SCTLR_UCI != 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::El0Access::*;
    use super::*;

    const ALL: u64 = u64::MAX;

    /// Checks that `bit` alone decides between a trap and an access.
    fn check(reg: u16, write: bool, sctlr: u64, cntkctl: u64) {
        assert_eq!(el0_access(reg, write, sctlr, cntkctl, 0), Allowed, "{reg:#x}");
        assert_eq!(el0_access(reg, write, !sctlr, !cntkctl, 0), Trapped, "{reg:#x}");
    }

    #[test]
    fn daif_needs_uma() {
        for write in [false, true] {
            check(sysreg::DAIF, write, SCTLR_UMA, 0);
        }
        for crm in 0..16 {
            check(enc(0, 3, 4, crm, 6), true, SCTLR_UMA, 0);
            check(enc(0, 3, 4, crm, 7), true, SCTLR_UMA, 0);
        }
    }

    #[test]
    fn timers_need_cntkctl() {
        for write in [false, true] {
            for op2 in 0..3 {
                check(enc(3, 3, 14, 2, op2), write, 0, CNTKCTL_EL0PTEN);
                check(enc(3, 3, 14, 3, op2), write, 0, CNTKCTL_EL0VTEN);
            }
        }
        check(sysreg::CNTPCT_EL0, false, 0, CNTKCTL_EL0PCTEN);
        check(sysreg::CNTVCT_EL0, false, 0, CNTKCTL_EL0VCTEN);
        assert_eq!(el0_access(sysreg::CNTFRQ_EL0, false, 0, CNTKCTL_EL0PCTEN, 0), Allowed);
        assert_eq!(el0_access(sysreg::CNTFRQ_EL0, false, 0, CNTKCTL_EL0VCTEN, 0), Allowed);
        assert_eq!(
            el0_access(
                sysreg::CNTFRQ_EL0,
                false,
                ALL,
                !(CNTKCTL_EL0PCTEN | CNTKCTL_EL0VCTEN),
                0
            ),
            Trapped
        );
    }

    #[test]
    fn cache_operations_need_sctlr() {
        check(sysreg::CTR_EL0, false, SCTLR_UCT, 0);
        check(DC_ZVA, true, SCTLR_DZE, 0);
        for op in [IC_IVAU, DC_CVAC, DC_CVAU, DC_CIVAC] {
            check(op, true, SCTLR_UCI, 0);
        }
    }

    #[test]
    fn debug_comms_channel_obeys_tdcc() {
        for (reg, write) in [
            (sysreg::MDCCSR_EL0, false),
            (sysreg::DBGDTR_EL0, false),
            (sysreg::DBGDTR_EL0, true),
            (sysreg::DBGDTRRX_EL0, false),
            (sysreg::DBGDTRRX_EL0, true),
        ] {
            assert_eq!(el0_access(reg, write, 0, 0, !MDSCR_TDCC), Allowed, "{reg:#x}");
            assert_eq!(el0_access(reg, write, ALL, ALL, MDSCR_TDCC), Trapped, "{reg:#x}");
        }
        assert_eq!(el0_access(sysreg::MDCCSR_EL0, true, 0, 0, 0), Undefined);
    }

    #[test]
    fn no_control_bit_opens_other_registers() {
        for (reg, write) in [
            (sysreg::SCTLR_EL1, false),
            (sysreg::MIDR_EL1, false),
            (sysreg::CNTKCTL_EL1, true),
            (sysreg::TPIDRRO_EL0, true),
            (sysreg::CTR_EL0, true),
            (sysreg::CNTFRQ_EL0, true),
            (sysreg::CNTVCT_EL0, true),
            (enc(3, 3, 9, 13, 0), false), // PMCCNTR_EL0
            (enc(3, 3, 9, 14, 0), true),  // PMUSERENR_EL0
            (enc(0, 0, 4, 1, 5), true),   // MSR SPSel, #1
            (enc(0, 0, 4, 1, 4), true),   // MSR PAN, #1
            (enc(1, 0, 7, 5, 0), true),   // IC IALLU
            (enc(1, 0, 7, 6, 2), true),   // DC ISW
            (enc(1, 3, 7, 12, 1), true),  // DC CVAP, without FEAT_DPB
            (enc(1, 0, 8, 7, 0), true),   // TLBI VMALLE1
        ] {
            assert_eq!(el0_access(reg, write, ALL, ALL, 0), Undefined, "{reg:#x}");
        }
        for reg in [sysreg::NZCV, sysreg::FPCR, sysreg::FPSR, sysreg::TPIDR_EL0] {
            assert_eq!(el0_access(reg, true, 0, 0, 0), Allowed);
        }
        for reg in [sysreg::TPIDRRO_EL0, sysreg::DCZID_EL0] {
            assert_eq!(el0_access(reg, false, 0, 0, 0), Allowed);
        }
    }

    /// Linux compares these values (`ESR_ELx_SYS64_ISS_SYS_*`, `ESR_ELx_WFx_ISS_*`) to emulate trapped accesses.
    #[test]
    fn syndromes() {
        // mrs x5, cntvct_el0
        assert_eq!(sysreg_trap_esr(sysreg::CNTVCT_EL0, 5, false), 0x6234_F8A1);
        // msr daifset, #2
        assert_eq!(sysreg_trap_esr(enc(0, 3, 4, 2, 6), 31, true), 0x620C_D3E4);
        assert_eq!(wfx_trap_esr(false), 0x07E0_0000);
        assert_eq!(wfx_trap_esr(true), 0x07E0_0001);
    }

    #[test]
    fn dc_ops_follow_sctlr_only_at_el0() {
        assert_eq!(DcOps::new(0, 1), DcOps::ALL);
        assert_eq!(
            DcOps::new(0, 0),
            DcOps {
                zva: false,
                clean: false
            }
        );
        assert_eq!(
            DcOps::new(SCTLR_DZE, 0),
            DcOps {
                zva: true,
                clean: false
            }
        );
        assert_eq!(
            DcOps::new(SCTLR_UCI, 0),
            DcOps {
                zva: false,
                clean: true
            }
        );
    }
}
