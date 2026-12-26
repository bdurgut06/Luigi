//! The bare-metal architecture suite (`tests/baremetal/arch`): building the image and reading its results.
//!
//! The image holds many tests and runs one per boot; [`SELECT_PA`] holds its number. `luigi-harness`'s `arch_kvm`
//! runs it on Luigi, and `cargo xtask arch-reference` on the CPU models of QEMU.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::arch::{Feature, feature};

/// Where the image reads the number of the test (32 bits).
pub const SELECT_PA: u64 = 0x4018_0000;
/// The number that prints the list of tests.
pub const LIST_TESTS: u32 = u32::MAX;

/// Compiles the suite into `out_dir` with clang and lld.
pub fn build(root: &Path, out_dir: &Path) -> Result<PathBuf, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let out = out_dir.join("arch-suite.elf");
    let dir = root.join("tests/baremetal/arch");
    let status = Command::new("clang")
        .args([
            "--target=aarch64-none-elf",
            "-march=armv8-a",
            "-mgeneral-regs-only",
            "-mstrict-align",
            "-ffreestanding",
            "-fno-builtin",
            "-nostdlib",
            "-static",
            "-fno-pic",
            "-fno-stack-protector",
            "-O2",
            "-Wall",
            "-Werror",
            "-fuse-ld=lld",
            "-T",
        ])
        .arg(dir.join("link.ld"))
        .args(
            [
                "start.S",
                "suite.c",
                "exceptions.c",
                "sysregs.c",
                "memory.c",
                "timer.c",
                "features.c",
            ]
            .map(|f| dir.join(f)),
        )
        .arg("-o")
        .arg(&out)
        .status()
        .map_err(|e| format!("cannot run clang: {e}"))?;
    if !status.success() {
        return Err("clang failed to build the architecture suite".into());
    }
    Ok(out)
}

/// A test in the image. Its position in the list is its number.
#[derive(Clone, Debug)]
pub struct SuiteTest {
    pub name: String,
    pub feature: &'static Feature,
}

/// Reads the output of [`LIST_TESTS`].
pub fn parse_list(output: &str) -> Vec<SuiteTest> {
    output
        .lines()
        .filter_map(|l| l.trim().strip_prefix("TEST ")?.split_once(' '))
        .map(|(name, feat)| SuiteTest {
            name: name.to_string(),
            feature: feature(feat),
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Outcome {
    Pass,
    /// The CPU does not have the feature, and there is nothing to check without it.
    Skip,
    Fail,
}

/// Reads the output of one test. A run that ends without a result counts as a failure.
pub fn outcome(output: &str) -> Outcome {
    match output.lines().find_map(|l| l.trim().strip_prefix("RESULT ")) {
        Some("pass") => Outcome::Pass,
        Some("skip") => Outcome::Skip,
        _ => Outcome::Fail,
    }
}

/// Compares the outcomes with a list of expected failures (test name, reason). Returns a message about each failure
/// that is not listed and each listed test that passes; `details` is the output of a test.
pub fn compare(results: &[(SuiteTest, Outcome, String)], expected: &[(&str, &str)]) -> Vec<String> {
    let mut messages = Vec::new();
    for (test, outcome, details) in results {
        let known = expected.iter().find(|e| e.0 == test.name);
        match (outcome, known) {
            (Outcome::Fail, None) => messages.push(format!(
                "{} ({}) failed:\n{}",
                test.name,
                test.feature.name,
                details.trim_end()
            )),
            (Outcome::Pass | Outcome::Skip, Some(_)) => messages.push(format!(
                "{} is expected to fail but does not: remove it from the list",
                test.name
            )),
            _ => {}
        }
    }
    for (name, _) in expected {
        if !results.iter().any(|(t, ..)| t.name == *name) {
            messages.push(format!(
                "{name} is in the list of expected failures, but there is no such test"
            ));
        }
    }
    messages
}

#[cfg(test)]
mod tests {
    use super::*;

    fn result(name: &str, outcome: Outcome) -> (SuiteTest, Outcome, String) {
        let feature = feature("Base A64");
        let name = name.to_string();
        (SuiteTest { name, feature }, outcome, "  wrong: x\n".into())
    }

    #[test]
    fn output_is_parsed() {
        let list = parse_list("noise\nTEST exc.svc Base A64\r\nTEST v81.pan FEAT_PAN\n");
        assert_eq!(list.len(), 2);
        assert_eq!((list[0].name.as_str(), list[0].feature.name), ("exc.svc", "Base A64"));
        assert_eq!(list[1].feature.name, "FEAT_PAN");
        assert_eq!(outcome("RESULT pass\r\n"), Outcome::Pass);
        assert_eq!(outcome("  wrong: x\nRESULT fail\n"), Outcome::Fail);
        assert_eq!(outcome("RESULT skip\n"), Outcome::Skip);
        assert_eq!(outcome(""), Outcome::Fail, "a run that hangs or crashes is a failure");
    }

    #[test]
    fn expected_failures_are_exact() {
        let results = [result("a", Outcome::Pass), result("b", Outcome::Fail)];
        assert!(compare(&results, &[("b", "why")]).is_empty());
        assert_eq!(compare(&results, &[]).len(), 1, "new failure");
        assert_eq!(compare(&results, &[("a", "why"), ("b", "why")]).len(), 1, "fixed");
        assert_eq!(
            compare(&results, &[("b", "why"), ("c", "why")]).len(),
            1,
            "no such test"
        );
    }
}
