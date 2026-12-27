//! The architecture features that Luigi aims for, and how a guest can tell whether each one is there.
//!
//! The plan (`docs/roadmap.md`) is ARMv8.0-A first, then the performance targets, then ARMv8.2-A. Nothing here says
//! by hand what is implemented: [`Feature::advertised`] reads the ID registers that Luigi shows to guests. So a test
//! for a feature starts to count when the ID register changes, and a feature cannot be advertised without passing.
//!
//! Which version makes a feature mandatory was compared with LLVM's `+v8.1a` and `+v8.2a` for every feature that adds
//! an instruction or a system register LLVM knows. Arm's own feature list was not available as text.

use luigi_mmu::proto::sysreg;

/// An architecture version.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Version {
    V8_0,
    V8_1,
    V8_2,
}

impl Version {
    pub const ALL: [Version; 3] = [Version::V8_0, Version::V8_1, Version::V8_2];

    pub const fn name(self) -> &'static str {
        match self {
            Version::V8_0 => "ARMv8.0-A",
            Version::V8_1 => "ARMv8.1-A",
            Version::V8_2 => "ARMv8.2-A",
        }
    }
}

/// What an implementation of [`Feature::version`] has to do with the feature.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Need {
    Mandatory,
    Optional,
    /// Not planned for Luigi; the text says why. It must not be advertised.
    OutOfScope(&'static str),
}

/// ID registers that identify features.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IdReg {
    Pfr0,
    Pfr1,
    Dfr0,
    Isar0,
    Isar1,
    Mmfr0,
    Mmfr1,
    Mmfr2,
}

impl IdReg {
    /// The value that Luigi shows to guests.
    pub const fn value(self) -> u64 {
        match self {
            IdReg::Pfr0 => sysreg::VAL_ID_AA64PFR0,
            IdReg::Dfr0 => sysreg::VAL_ID_AA64DFR0,
            IdReg::Isar0 => sysreg::VAL_ID_AA64ISAR0,
            IdReg::Isar1 => sysreg::VAL_ID_AA64ISAR1,
            IdReg::Mmfr0 => sysreg::VAL_ID_AA64MMFR0,
            IdReg::Mmfr1 => sysreg::VAL_ID_AA64MMFR1,
            IdReg::Mmfr2 => sysreg::VAL_ID_AA64MMFR2,
            // The stub returns 0 (`handle_mrs`); `arch_kvm` checks that a guest sees the same.
            IdReg::Pfr1 => 0,
        }
    }
}

/// How an ID register field tells that a feature is present.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Id {
    /// Unsigned 4-bit field at `lsb`: present if the value is at least `min`.
    AtLeast { reg: IdReg, lsb: u8, min: u8 },
    /// Signed 4-bit field at `lsb`: present if the value is at least `min` (0xF means "not implemented").
    Signed { reg: IdReg, lsb: u8, min: i8 },
    /// No field. Everything that ARMv8.0-A requires is assumed to be there.
    Baseline,
    /// No field for EL1 software, and not in the baseline: never counted as advertised.
    None,
}

#[derive(Clone, Copy, Debug)]
pub struct Feature {
    pub name: &'static str,
    /// The version whose list the feature belongs to. Many can also be added to the version before it.
    pub version: Version,
    pub need: Need,
    pub id: Id,
    /// `-mattr` names (without `+`) that make LLVM accept the instructions; empty if there are none that test vectors
    /// can cover (system registers and `SYS` instructions belong to the bare-metal tests).
    pub llvm: &'static str,
    /// What it adds.
    pub what: &'static str,
}

impl Feature {
    /// True if the ID registers tell guests that the feature is there.
    pub const fn advertised(&self) -> bool {
        match self.id {
            Id::AtLeast { reg, lsb, min } => ((reg.value() >> lsb) & 0xF) as u8 >= min,
            Id::Signed { reg, lsb, min } => {
                let field = ((reg.value() >> lsb) & 0xF) as i8;
                (if field >= 8 { field - 16 } else { field }) >= min
            }
            Id::Baseline => true,
            Id::None => false,
        }
    }

    /// File stem below `tests/a64/features/`, for features with test vectors.
    pub fn stem(&self) -> String {
        self.name.trim_start_matches("FEAT_").to_ascii_lowercase()
    }
}

const fn at_least(reg: IdReg, lsb: u8, min: u8) -> Id {
    Id::AtLeast { reg, lsb, min }
}

const fn feat(
    name: &'static str,
    version: Version,
    need: Need,
    id: Id,
    llvm: &'static str,
    what: &'static str,
) -> Feature {
    Feature {
        name,
        version,
        need,
        id,
        llvm,
        what,
    }
}

use IdReg::*;
use Need::*;
use Version::*;

const NO_EL2: Need = OutOfScope("EL2 is a non-goal");
const NO_SVE: Need = OutOfScope("SVE is a non-goal for now");

/// All features of ARMv8.0-A to ARMv8.2-A that AArch64 software can see.
pub const FEATURES: &[Feature] = &[
    // ---- ARMv8.0-A ----
    feat(
        "Base A64",
        V8_0,
        Mandatory,
        Id::Baseline,
        "",
        "Integer, branch, load/store, exclusive and system instructions",
    ),
    feat(
        "FEAT_FP",
        V8_0,
        Mandatory,
        Id::Signed {
            reg: Pfr0,
            lsb: 16,
            min: 0,
        },
        "fp-armv8",
        "Scalar floating point",
    ),
    feat(
        "FEAT_AdvSIMD",
        V8_0,
        Mandatory,
        Id::Signed {
            reg: Pfr0,
            lsb: 20,
            min: 0,
        },
        "neon",
        "Advanced SIMD",
    ),
    feat(
        "FEAT_CRC32",
        V8_0,
        Optional,
        at_least(Isar0, 16, 1),
        "crc",
        "CRC32 and CRC32C; mandatory from ARMv8.1",
    ),
    feat(
        "FEAT_AES",
        V8_0,
        Optional,
        at_least(Isar0, 4, 1),
        "aes",
        "AESE, AESD, AESMC, AESIMC",
    ),
    feat(
        "FEAT_PMULL",
        V8_0,
        Optional,
        at_least(Isar0, 4, 2),
        "aes",
        "64-bit PMULL and PMULL2",
    ),
    feat("FEAT_SHA1", V8_0, Optional, at_least(Isar0, 8, 1), "sha2", "SHA-1"),
    feat("FEAT_SHA256", V8_0, Optional, at_least(Isar0, 12, 1), "sha2", "SHA-256"),
    feat(
        "FEAT_PMUv3",
        V8_0,
        Optional,
        at_least(Dfr0, 8, 1),
        "",
        "Performance monitors",
    ),
    feat("FEAT_ASID16", V8_0, Optional, at_least(Mmfr0, 4, 2), "", "16-bit ASIDs"),
    feat(
        "FEAT_TGran4K",
        V8_0,
        Optional,
        Id::Signed {
            reg: Mmfr0,
            lsb: 28,
            min: 0,
        },
        "",
        "4 KiB translation granule",
    ),
    feat(
        "FEAT_TGran16K",
        V8_0,
        Optional,
        at_least(Mmfr0, 20, 1),
        "",
        "16 KiB translation granule",
    ),
    feat(
        "FEAT_TGran64K",
        V8_0,
        Optional,
        Id::Signed {
            reg: Mmfr0,
            lsb: 24,
            min: 0,
        },
        "",
        "64 KiB translation granule",
    ),
    feat(
        "FEAT_CSV2",
        V8_0,
        Optional,
        at_least(Pfr0, 56, 1),
        "",
        "Branch targets of one context do not steer another",
    ),
    feat(
        "FEAT_CSV3",
        V8_0,
        Optional,
        at_least(Pfr0, 60, 1),
        "",
        "Speculative loads after a fault do not leak",
    ),
    feat("FEAT_SSBS", V8_0, Optional, at_least(Pfr1, 4, 1), "", "PSTATE.SSBS"),
    feat(
        "FEAT_SB",
        V8_0,
        Optional,
        at_least(Isar1, 36, 1),
        "sb",
        "Speculation barrier",
    ),
    feat(
        "FEAT_SPECRES",
        V8_0,
        Optional,
        at_least(Isar1, 40, 1),
        "",
        "CFP, DVP and CPP RCTX",
    ),
    // ---- ARMv8.1-A ----
    feat(
        "FEAT_LSE",
        V8_1,
        Mandatory,
        at_least(Isar0, 20, 2),
        "lse",
        "Atomic read-modify-write instructions",
    ),
    feat(
        "FEAT_RDM",
        V8_1,
        Mandatory,
        at_least(Isar0, 28, 1),
        "rdm",
        "SQRDMLAH and SQRDMLSH",
    ),
    feat(
        "FEAT_LOR",
        V8_1,
        Mandatory,
        at_least(Mmfr1, 16, 1),
        "lor",
        "LDLAR, STLLR and the LOR registers",
    ),
    feat("FEAT_PAN", V8_1, Mandatory, at_least(Mmfr1, 20, 1), "", "PSTATE.PAN"),
    feat(
        "FEAT_HPDS",
        V8_1,
        Mandatory,
        at_least(Mmfr1, 12, 1),
        "",
        "TCR_EL1.HPD0 and HPD1",
    ),
    feat(
        "FEAT_Debugv8p1",
        V8_1,
        Mandatory,
        at_least(Dfr0, 0, 7),
        "",
        "Debug architecture of ARMv8.1",
    ),
    feat(
        "FEAT_HAFDBS",
        V8_1,
        Optional,
        at_least(Mmfr1, 0, 1),
        "",
        "Access flag and dirty state set by hardware",
    ),
    feat(
        "FEAT_PMUv3p1",
        V8_1,
        Optional,
        at_least(Dfr0, 8, 4),
        "",
        "PMU of ARMv8.1; needed if there is a PMU",
    ),
    feat(
        "FEAT_VHE",
        V8_1,
        NO_EL2,
        at_least(Mmfr1, 8, 1),
        "",
        "Virtualization host extensions",
    ),
    feat("FEAT_VMID16", V8_1, NO_EL2, at_least(Mmfr1, 4, 2), "", "16-bit VMIDs"),
    // ---- ARMv8.2-A ----
    feat(
        "FEAT_ASMv8p2",
        V8_2,
        Mandatory,
        Id::Baseline,
        "",
        "Only assembler aliases: BFC, REV64",
    ),
    feat("FEAT_DPB", V8_2, Mandatory, at_least(Isar1, 0, 1), "", "DC CVAP"),
    feat(
        "FEAT_PAN2",
        V8_2,
        Mandatory,
        at_least(Mmfr1, 20, 2),
        "",
        "AT S1E1RP and AT S1E1WP",
    ),
    feat("FEAT_UAO", V8_2, Mandatory, at_least(Mmfr2, 4, 1), "", "PSTATE.UAO"),
    feat(
        "FEAT_TTCNP",
        V8_2,
        Mandatory,
        at_least(Mmfr2, 0, 1),
        "",
        "TTBR0_EL1.CnP and TTBR1_EL1.CnP",
    ),
    feat(
        "FEAT_RAS",
        V8_2,
        Mandatory,
        at_least(Pfr0, 28, 1),
        "",
        "ESB, DISR_EL1 and the error record registers",
    ),
    feat(
        "FEAT_Debugv8p2",
        V8_2,
        Mandatory,
        at_least(Dfr0, 0, 8),
        "",
        "Debug architecture of ARMv8.2",
    ),
    feat(
        "FEAT_IESB",
        V8_2,
        Optional,
        at_least(Mmfr2, 12, 1),
        "",
        "SCTLR_EL1.IESB",
    ),
    feat(
        "FEAT_HPDS2",
        V8_2,
        Optional,
        at_least(Mmfr1, 12, 2),
        "",
        "Page-based hardware attributes",
    ),
    feat(
        "FEAT_LSMAOC",
        V8_2,
        Optional,
        at_least(Mmfr2, 8, 1),
        "",
        "SCTLR_EL1.nTLSMD and LSMAOE",
    ),
    feat(
        "FEAT_LVA",
        V8_2,
        Optional,
        at_least(Mmfr2, 16, 1),
        "",
        "52-bit virtual addresses with 64 KiB pages",
    ),
    feat(
        "FEAT_LPA",
        V8_2,
        Optional,
        at_least(Mmfr0, 0, 6),
        "",
        "52-bit physical addresses with 64 KiB pages",
    ),
    feat(
        "FEAT_E0PD",
        V8_2,
        Optional,
        at_least(Mmfr2, 60, 1),
        "",
        "TCR_EL1.E0PD0 and E0PD1; mandatory from ARMv8.5",
    ),
    feat(
        "FEAT_FP16",
        V8_2,
        Optional,
        Id::Signed {
            reg: Pfr0,
            lsb: 16,
            min: 1,
        },
        "fullfp16",
        "Half-precision data processing",
    ),
    feat(
        "FEAT_DotProd",
        V8_2,
        Optional,
        at_least(Isar0, 44, 1),
        "dotprod",
        "SDOT and UDOT",
    ),
    feat(
        "FEAT_FHM",
        V8_2,
        Optional,
        at_least(Isar0, 48, 1),
        "fp16fml",
        "FMLAL and FMLSL, half to single precision",
    ),
    feat("FEAT_SHA512", V8_2, Optional, at_least(Isar0, 12, 2), "sha3", "SHA-512"),
    feat(
        "FEAT_SHA3",
        V8_2,
        Optional,
        at_least(Isar0, 32, 1),
        "sha3",
        "EOR3, RAX1, XAR, BCAX",
    ),
    feat("FEAT_SM3", V8_2, Optional, at_least(Isar0, 36, 1), "sm4", "SM3 hash"),
    feat("FEAT_SM4", V8_2, Optional, at_least(Isar0, 40, 1), "sm4", "SM4 cipher"),
    feat("FEAT_BF16", V8_2, Optional, at_least(Isar1, 44, 1), "bf16", "BFloat16"),
    feat(
        "FEAT_I8MM",
        V8_2,
        Optional,
        at_least(Isar1, 52, 1),
        "i8mm",
        "8-bit integer matrix multiply, USDOT and SUDOT",
    ),
    feat(
        "FEAT_LRCPC",
        V8_2,
        Optional,
        at_least(Isar1, 20, 1),
        "rcpc",
        "LDAPR; mandatory from ARMv8.3",
    ),
    feat(
        "FEAT_LRCPC2",
        V8_2,
        Optional,
        at_least(Isar1, 20, 2),
        "rcpc-immo",
        "LDAPUR and STLUR; mandatory from ARMv8.4",
    ),
    feat(
        "FEAT_FlagM",
        V8_2,
        Optional,
        at_least(Isar0, 52, 1),
        "flagm",
        "CFINV, RMIF, SETF8, SETF16; mandatory from ARMv8.4",
    ),
    feat(
        "FEAT_DPB2",
        V8_2,
        Optional,
        at_least(Isar1, 0, 2),
        "",
        "DC CVADP; mandatory from ARMv8.5",
    ),
    feat(
        "FEAT_SPE",
        V8_2,
        Optional,
        at_least(Dfr0, 32, 1),
        "",
        "Statistical profiling",
    ),
    feat(
        "FEAT_XNX",
        V8_2,
        NO_EL2,
        Id::None,
        "",
        "Stage 2 execute-never by Exception level",
    ),
    feat(
        "FEAT_TTS2UXN",
        V8_2,
        NO_EL2,
        Id::None,
        "",
        "Stage 2 unprivileged execute-never",
    ),
    feat("FEAT_EVT", V8_2, NO_EL2, at_least(Mmfr2, 56, 1), "", "More EL2 traps"),
    feat("FEAT_SVE", V8_2, NO_SVE, at_least(Pfr0, 32, 1), "", "Scalable vectors"),
    feat(
        "FEAT_F32MM",
        V8_2,
        NO_SVE,
        Id::None,
        "",
        "SVE single-precision matrix multiply",
    ),
    feat(
        "FEAT_F64MM",
        V8_2,
        NO_SVE,
        Id::None,
        "",
        "SVE double-precision matrix multiply",
    ),
];

/// The feature called `name`. Panics if there is none, because names are literals in tests.
pub fn feature(name: &str) -> &'static Feature {
    FEATURES
        .iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("unknown feature `{name}`"))
}

/// A Markdown table row per feature of `version`: name, need, state, what it adds.
pub fn table(version: Version) -> String {
    let mut out = String::from("| Feature | Needed | Luigi | Adds |\n|---|---|---|---|\n");
    for f in FEATURES.iter().filter(|f| f.version == version) {
        let need = match f.need {
            Mandatory => "yes",
            Optional => "optional",
            OutOfScope(_) => "out of scope",
        };
        let state = match (f.id, f.advertised()) {
            (Id::Baseline, _) if f.version == V8_0 => "yes",
            (Id::Baseline, _) => "nothing to do",
            (_, true) => "advertised",
            (_, false) => "no",
        };
        out.push_str(&format!("| {} | {need} | {state} | {} |\n", f.name, f.what));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique() {
        for (i, f) in FEATURES.iter().enumerate() {
            assert!(
                FEATURES[..i].iter().all(|g| g.name != f.name),
                "{} is listed twice",
                f.name
            );
        }
    }

    #[test]
    fn out_of_scope_features_are_not_advertised() {
        for f in FEATURES {
            if let OutOfScope(why) = f.need {
                assert!(!f.advertised(), "{} is advertised, but {why}", f.name);
            }
        }
    }

    /// One field that covers two features must not claim the later one without the earlier one.
    #[test]
    fn dependent_features_are_consistent() {
        for (feat, needs) in [
            ("FEAT_PMULL", "FEAT_AES"),
            ("FEAT_SHA256", "FEAT_SHA1"),
            ("FEAT_FP16", "FEAT_FP"),
            ("FEAT_FHM", "FEAT_FP16"),
            ("FEAT_SHA512", "FEAT_SHA256"),
            ("FEAT_SHA3", "FEAT_SHA512"),
            ("FEAT_LRCPC2", "FEAT_LRCPC"),
            ("FEAT_DPB2", "FEAT_DPB"),
            ("FEAT_PAN2", "FEAT_PAN"),
            ("FEAT_HPDS2", "FEAT_HPDS"),
            ("FEAT_IESB", "FEAT_RAS"),
        ] {
            assert!(
                !feature(feat).advertised() || feature(needs).advertised(),
                "{feat} is advertised without {needs}"
            );
        }
        // Half precision covers scalar and vector instructions alike, so both fields must agree.
        let pfr0 = Pfr0.value();
        assert_eq!((pfr0 >> 16) & 0xF, (pfr0 >> 20) & 0xF, "ID_AA64PFR0_EL1.FP and AdvSIMD");
        // SM3 and SM4 come together.
        assert_eq!(feature("FEAT_SM3").advertised(), feature("FEAT_SM4").advertised());
    }

    /// The tables in the documentation are the output of [`table`].
    #[test]
    fn documentation_is_up_to_date() {
        let doc = include_str!("../../../docs/arm-features.md");
        for v in Version::ALL {
            let table = table(v);
            assert!(
                doc.contains(&table),
                "docs/arm-features.md: replace the table of {} with\n{table}",
                v.name()
            );
        }
    }

    #[test]
    fn fields_are_decoded() {
        assert!(feature("FEAT_FP").advertised());
        assert!(feature("FEAT_TGran4K").advertised());
        assert!(!feature("FEAT_TGran64K").advertised(), "0xF means not implemented");
        assert!(!feature("FEAT_TGran16K").advertised(), "0 means not implemented");
        assert!(!feature("FEAT_XNX").advertised());
    }
}
