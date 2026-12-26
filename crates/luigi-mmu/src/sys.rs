//! The `SYS` instructions (`TLBI`, `AT`, `DC`, `IC`) that exist at EL1 and EL0, shared by the lifter and the stub.
//!
//! Every other `op1:CRn:CRm:op2`, and `SYSL`, is UNDEFINED. That includes the forms of features that the ID registers
//! do not advertise: `DC CVAP` (`FEAT_DPB`), `TLBI ...OS` (`FEAT_TLBIOS`) and `TLBI R...` (`FEAT_TLBIRANGE`).

/// What a `TLBI` instruction names.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TlbiScope {
    /// `VMALLE1`.
    All,
    /// `ASIDE1`.
    Asid,
    /// `VAE1`, `VAAE1`, `VALE1`, `VAALE1`.
    Va,
}

/// An allocated `SYS` instruction.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SysOp {
    Tlbi {
        /// The Inner Shareable form.
        broadcast: bool,
        scope: TlbiScope,
    },
    /// `AT S1E1R`, `S1E1W`, `S1E0R`, `S1E0W`.
    At {
        el0: bool,
        write: bool,
    },
    /// `IC IALLU`, `IALLUIS`.
    IcAll,
    IcIvau,
    DcZva,
    /// `DC CVAC`, `CVAU`, `CIVAC`: cleaning by address, which EL0 may be allowed to do.
    DcClean,
    /// `DC IVAC`, `ISW`, `CSW`, `CISW`: EL1 only.
    DcPrivileged,
}

/// Decodes the operands of `SYS #op1, Cn, Cm, #op2`.
pub const fn sys_op(op1: u8, crn: u8, crm: u8, op2: u8) -> Option<SysOp> {
    Some(match (op1, crn, crm, op2) {
        (0, 8, 3 | 7, 0 | 1 | 2 | 3 | 5 | 7) => SysOp::Tlbi {
            broadcast: crm == 3,
            scope: match op2 {
                0 => TlbiScope::All,
                2 => TlbiScope::Asid,
                _ => TlbiScope::Va,
            },
        },
        (0, 7, 8, 0..=3) => SysOp::At {
            el0: op2 & 2 != 0,
            write: op2 & 1 != 0,
        },
        (0, 7, 1 | 5, 0) => SysOp::IcAll,
        (3, 7, 5, 1) => SysOp::IcIvau,
        (3, 7, 4, 1) => SysOp::DcZva,
        (3, 7, 10 | 11 | 14, 1) => SysOp::DcClean,
        (0, 7, 6, 1 | 2) | (0, 7, 10 | 14, 2) => SysOp::DcPrivileged,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every allocated encoding, so that no other one decodes.
    #[test]
    fn allocated_encodings() {
        let mut found = [(0u8, 0u8, 0u8, 0u8); 64];
        let mut len = 0;
        for i in 0..1u16 << 14 {
            let (op1, crn) = ((i >> 11) as u8, (i >> 7 & 0xF) as u8);
            let (crm, op2) = ((i >> 3 & 0xF) as u8, (i & 7) as u8);
            if sys_op(op1, crn, crm, op2).is_some() {
                found[len] = (op1, crn, crm, op2);
                len += 1;
            }
        }
        let expected = [
            (0, 7, 1, 0),
            (0, 7, 5, 0),
            (0, 7, 6, 1),
            (0, 7, 6, 2),
            (0, 7, 8, 0),
            (0, 7, 8, 1),
            (0, 7, 8, 2),
            (0, 7, 8, 3),
            (0, 7, 10, 2),
            (0, 7, 14, 2),
            (0, 8, 3, 0),
            (0, 8, 3, 1),
            (0, 8, 3, 2),
            (0, 8, 3, 3),
            (0, 8, 3, 5),
            (0, 8, 3, 7),
            (0, 8, 7, 0),
            (0, 8, 7, 1),
            (0, 8, 7, 2),
            (0, 8, 7, 3),
            (0, 8, 7, 5),
            (0, 8, 7, 7),
            (3, 7, 4, 1),
            (3, 7, 5, 1),
            (3, 7, 10, 1),
            (3, 7, 11, 1),
            (3, 7, 14, 1),
        ];
        assert_eq!(found[..len], expected);
    }

    #[test]
    fn operands() {
        let tlbi = |broadcast, scope| Some(SysOp::Tlbi { broadcast, scope });
        assert_eq!(sys_op(0, 8, 3, 0), tlbi(true, TlbiScope::All));
        assert_eq!(sys_op(0, 8, 7, 2), tlbi(false, TlbiScope::Asid));
        assert_eq!(sys_op(0, 8, 7, 7), tlbi(false, TlbiScope::Va));
        assert_eq!(
            sys_op(0, 7, 8, 1),
            Some(SysOp::At {
                el0: false,
                write: true
            })
        );
        assert_eq!(
            sys_op(0, 7, 8, 2),
            Some(SysOp::At {
                el0: true,
                write: false
            })
        );
    }
}
