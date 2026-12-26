//! Test vectors per architecture feature (`tests/a64/features/*.vectors`), and the known gaps in Luigi.
//!
//! `tests/a64/vectors.txt` holds the vectors that were chosen by hand. The files here complete it, so that every
//! instruction form of an in-scope feature has at least one vector (`cargo xtask isa-coverage` checks this).

use std::collections::BTreeSet;
use std::thread;

use crate::arch::{Feature, feature};
use crate::{Vector, parse_vectors};

macro_rules! files {
    ($($name:literal => $stem:literal),* $(,)?) => {
        const FILES: &[(&str, &str, &str)] = &[$((
            $name,
            concat!($stem, ".vectors"),
            include_str!(concat!("../../../tests/a64/features/", $stem, ".vectors")),
        )),*];
    };
}

files! {
    "Base A64" => "base",
    "FEAT_FP" => "fp",
    "FEAT_AdvSIMD" => "advsimd",
    "FEAT_LSE" => "lse",
    "FEAT_RDM" => "rdm",
    "FEAT_LOR" => "lor",
    "FEAT_SB" => "sb",
    "FEAT_FP16" => "fp16",
    "FEAT_FHM" => "fhm",
    "FEAT_SHA512" => "sha512",
    "FEAT_SHA3" => "sha3",
    "FEAT_SM3" => "sm3",
    "FEAT_SM4" => "sm4",
    "FEAT_BF16" => "bf16",
    "FEAT_I8MM" => "i8mm",
    "FEAT_LRCPC2" => "lrcpc2",
    "FEAT_FlagM" => "flagm",
}

/// The vectors of one feature.
pub struct FeatureVectors {
    pub feature: &'static Feature,
    pub file: &'static str,
    pub vectors: Vec<Vector>,
}

pub fn feature_vectors() -> Vec<FeatureVectors> {
    FILES
        .iter()
        .map(|&(name, file, text)| FeatureVectors {
            feature: feature(name),
            file,
            vectors: parse_vectors(text).unwrap_or_else(|e| panic!("tests/a64/features/{file}: {e}")),
        })
        .collect()
}

/// A mistake in Luigi that a vector shows. The tests fail if the vector starts to pass, so that the entry gets removed.
pub struct KnownGap {
    /// The assembly text of the template.
    pub asm: &'static str,
    pub why: &'static str,
}

/// Vectors of advertised features that Luigi gets wrong today.
pub const KNOWN_GAPS: &[KnownGap] = &[];

/// Encodings that are UNDEFINED in every version up to ARMv8.2-A, but that Luigi runs: the opcode bits (31:10, the rest
/// are registers) and the reason. Same rule as [`KNOWN_GAPS`]; `cargo xtask isa-coverage` found them.
pub const RUNS_BUT_UNDEFINED: &[(u32, &str)] = &[
    (0x0e08_0400, "DUP Vd.1D, Vn.D[0]: size D needs Q = 1"),
    (0x0e18_0400, "DUP Vd.1D, Vn.D[1]: size D needs Q = 1"),
    (
        0x5e10_0400,
        "DUP (scalar) with imm5 = 10000, which selects no element size",
    ),
];

/// True if [`RUNS_BUT_UNDEFINED`] lists the encoding of `insn`.
pub fn known_to_run(insn: u32) -> bool {
    RUNS_BUT_UNDEFINED.iter().any(|k| k.0 == insn & !0x3ff)
}

/// Runs `check` on every vector whose feature is advertised, on several threads. `make` creates the state of a thread.
/// Panics if a vector fails that [`KNOWN_GAPS`] does not list, or if all vectors of a listed one pass.
pub fn check_advertised<S>(make: impl Fn() -> S + Sync, check: impl Fn(&mut S, &Vector) -> Result<(), String> + Sync) {
    let files = feature_vectors();
    let jobs: Vec<(&str, &Vector)> = files
        .iter()
        .filter(|f| f.feature.advertised())
        .flat_map(|f| f.vectors.iter().map(|v| (f.file, v)))
        .collect();
    assert!(jobs.len() > 13_000, "only {} vectors", jobs.len());
    let threads = thread::available_parallelism().map_or(1, |n| (n.get() / 2).clamp(1, 8));
    let failures: Vec<(&str, String)> = thread::scope(|s| {
        let handles: Vec<_> = jobs
            .chunks(jobs.len().div_ceil(threads))
            .map(|chunk| {
                s.spawn(|| {
                    let mut state = make();
                    chunk
                        .iter()
                        .filter_map(|(file, v)| {
                            let e = check(&mut state, v).err()?;
                            Some((v.asm.as_str(), format!("{file} {e}")))
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("vector thread panicked"))
            .collect()
    });

    let failing: BTreeSet<&str> = failures.iter().map(|f| f.0).collect();
    let known: BTreeSet<&str> = KNOWN_GAPS.iter().map(|g| g.asm).collect();
    let new: Vec<&str> = failures
        .iter()
        .filter(|f| !known.contains(f.0))
        .map(|f| f.1.as_str())
        .collect();
    let forms = failing.difference(&known).count();
    assert!(
        new.is_empty(),
        "{} of {} vectors failed ({forms} templates):\n{}",
        new.len(),
        jobs.len(),
        new[..new.len().min(40)].join("\n")
    );
    let fixed: Vec<&&str> = known.difference(&failing).collect();
    assert!(
        fixed.is_empty(),
        "these pass now; remove them from KNOWN_GAPS in {}: {fixed:?}",
        file!()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A vector file that `gen-vectors` wrote but that is not listed in `FILES` would never run.
    #[test]
    fn every_file_is_listed() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/a64/features");
        let mut found = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let name = entry.unwrap().file_name().into_string().unwrap();
            if name.ends_with(".vectors") {
                assert!(FILES.iter().any(|f| f.1 == name), "{name} is not in FILES");
                found += 1;
            }
        }
        assert_eq!(found, FILES.len());
    }

    #[test]
    #[should_panic(expected = "1 of ")]
    fn one_wrong_result_is_reported() {
        let bad = parse_vectors(FILES[0].2).unwrap()[5].clone();
        check_advertised(|| (), |(), v| if *v == bad { Err("wrong".into()) } else { Ok(()) });
    }

    /// Every template of a feature file has vectors, so the files were regenerated after the last edit.
    #[test]
    fn vectors_match_the_templates() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/a64/features");
        for f in feature_vectors() {
            let path = format!("{dir}/{}", f.file.replace(".vectors", ".txt"));
            let text = std::fs::read_to_string(&path).unwrap();
            let templates: BTreeSet<&str> = text
                .lines()
                .filter(|l| !l.is_empty() && !l.starts_with('#'))
                .map(|l| l.split(';').next().unwrap().trim())
                .collect();
            let vectors: BTreeSet<&str> = f.vectors.iter().map(|v| v.asm.as_str()).collect();
            assert!(
                templates == vectors,
                "{path} and {} differ: run `cargo xtask gen-vectors`",
                f.file
            );
        }
    }
}
