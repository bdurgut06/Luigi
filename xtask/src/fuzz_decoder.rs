//! `cargo xtask fuzz-decoder [count]`: compares the decoder's allocated/unallocated verdict on random words with
//! LLVM's disassembler (`llvm-mc --disassemble`), restricted to the features Luigi advertises.
//!
//! Only the integer encoding classes are fuzzed (data processing, branches/system, non-SIMD loads and stores);
//! SIMD/FP is not decoded yet. A word counts as valid for Luigi unless it decodes to `Undefined` or `Udf`;
//! words that decode to `Unsupported` (allocated but not implemented) are skipped, and [`llvm_quirk`] lists
//! where LLVM is more permissive than the architecture.

use std::collections::BTreeMap;
use std::io::Write;
use std::process::{Command, Stdio};

use luigi_a64::{Insn, decode};
use luigi_testvec::Rng;

use crate::Result;

/// Features Luigi advertises to guests, in llvm-mc `-mattr` syntax (ARMv8.0-A + LSE + LRCPC + DotProd + FP16 +
/// CRC32 + FP/SIMD + AES/SHA2).
const MATTR: &str = "+v8a,+lse,+crc,+fp-armv8,+neon,+aes,+sha2,+rcpc,+dotprod,+fullfp16";

/// Deterministic sweep over the scalar and vector Advanced SIMD two-register miscellaneous
/// encodings (`01 U 11110 size 10000 opcode 10 Rn Rd` and `0 Q U 01110 size 10000 opcode 10 Rn Rd`).
/// Uniform random words almost never hit these sparse encodings (e.g. scalar `UCVTF` has 21 fixed
/// bits), so the sweep guarantees every U/size/opcode/Q selection is compared with llvm-mc.
fn directed_words() -> Vec<u32> {
    let mut words = Vec::new();
    for u in 0..2u32 {
        for size in 0..4u32 {
            for opcode in 0..32u32 {
                words.push(
                    (0b01 << 30)
                        | (u << 29)
                        | (0b11110 << 24)
                        | (size << 22)
                        | (1 << 21)
                        | (opcode << 12)
                        | (0b10 << 10),
                );
                for q in 0..2u32 {
                    words.push(
                        (q << 30)
                            | (u << 29)
                            | (0b01110 << 24)
                            | (size << 22)
                            | (1 << 21)
                            | (opcode << 12)
                            | (0b10 << 10),
                    );
                }
            }
        }
    }
    words
}

/// Random word across all A64 encoding classes Luigi decodes (integer, branch/system, loads/stores, FP/SIMD/crypto).
fn random_word(rng: &mut Rng) -> u32 {
    loop {
        let w = rng.next_u64() as u32;
        match (w >> 25) & 0xf {
            0b1000 | 0b1001 | 0b1010 | 0b1011 | 0b0101 | 0b1101 => return w,
            0b0100 | 0b0110 | 0b1100 | 0b1110 => return w,
            0b0111 | 0b1111 => return w,
            _ => {}
        }
    }
}

/// Encodings LLVM decodes that are not allocated instructions for Luigi's feature set:
/// - `mrrs`/`msrr`/`sysp` (FEAT_SYSREG128/FEAT_SYSINSTR128): LLVM decodes them whatever `-mattr` says;
/// - `mrs`/`msr` with `op0 = 0` (`S0_…`): outside the system register space (unallocated, or `MSR (immediate)`
///   with a non-zero `Rt`), but LLVM's generic system-register decoder accepts them;
/// - `dcps1`–`dcps3`: UNDEFINED outside Debug state, which Luigi never enters.
fn llvm_quirk(text: &str) -> bool {
    let mnemonic = text.split_whitespace().next().unwrap_or("");
    matches!(mnemonic, "mrrs" | "msrr" | "sysp" | "dcps1" | "dcps2" | "dcps3")
        || (matches!(mnemonic, "mrs" | "msr") && text.contains("S0_"))
}

fn variant(insn: &Insn) -> String {
    match insn {
        Insn::FpSimd { kind, .. } => format!("FpSimd::{kind:?}"),
        _ => {
            let debug = format!("{insn:?}");
            debug.split([' ', '{']).next().unwrap_or("").to_string()
        }
    }
}

pub fn fuzz_decoder(count: usize) -> Result {
    let mut rng = Rng(0x0066_757a_7a64_6563);
    let mut words = directed_words();
    words.extend((0..count).map(|_| random_word(&mut rng)));
    let count = words.len();
    let input: String = words
        .iter()
        .map(|w| {
            let b = w.to_le_bytes();
            format!("{:#04x} {:#04x} {:#04x} {:#04x}\n", b[0], b[1], b[2], b[3])
        })
        .collect();

    let mut child = Command::new("llvm-mc")
        .args(["--disassemble", "--triple=aarch64", &format!("-mattr={MATTR}")])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot run llvm-mc: {e}"))?;
    let mut stdin = child.stdin.take().expect("piped");
    let writer = std::thread::spawn(move || stdin.write_all(input.as_bytes()));
    let output = child.wait_with_output().map_err(|e| e.to_string())?;
    writer.join().expect("writer").map_err(|e| e.to_string())?;

    // stderr: "<stdin>:LINE:COL: warning: invalid instruction encoding"
    //         "<stdin>:LINE:COL: warning: potentially undefined instruction encoding"
    let stderr = String::from_utf8_lossy(&output.stderr);
    let mut invalid = vec![false; words.len()];
    let mut potentially_undefined = vec![false; words.len()];
    for line in stderr.lines() {
        let marks = if line.contains("invalid instruction encoding") {
            &mut invalid
        } else if line.contains("potentially undefined instruction encoding") {
            &mut potentially_undefined
        } else {
            continue;
        };
        let n: usize = line
            .split(':')
            .nth(1)
            .and_then(|n| n.trim().parse().ok())
            .ok_or("cannot parse llvm-mc output")?;
        marks[n - 1] = true;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut texts = stdout
        .lines()
        .filter(|l| l.starts_with('\t') && !l.trim_start().starts_with('.'));

    let mut mismatches: BTreeMap<String, (usize, Vec<String>)> = BTreeMap::new();
    let mut unsupported = 0usize;
    for (i, &w) in words.iter().enumerate() {
        let llvm_text = if invalid[i] {
            None
        } else {
            texts.next().map(|t| t.trim().replace('\t', " "))
        };
        let insn = decode(w);
        if insn == Insn::Unsupported {
            // Unsupported claims nothing either way; it raises UNDEF like Undefined does.
            unsupported += 1;
            continue;
        }
        if llvm_text.as_deref().is_some_and(llvm_quirk) {
            continue;
        }
        if potentially_undefined[i]
            && llvm_text
                .as_deref()
                .is_some_and(|t| t.trim_start().starts_with("ldapr"))
        {
            // `LDAPR` with Rs != 11111 is constrained unpredictable: LLVM decodes it, Luigi treats it as Undefined.
            continue;
        }
        let ours_valid = !matches!(insn, Insn::Undefined | Insn::Udf { .. });
        if ours_valid == llvm_text.is_some() {
            continue;
        }
        let key = match &llvm_text {
            Some(text) => format!(
                "Luigi UNDEFINED, LLVM `{}`",
                text.split_whitespace().next().unwrap_or("")
            ),
            None => format!("Luigi {}, LLVM invalid", variant(&insn)),
        };
        let entry = mismatches.entry(key).or_default();
        entry.0 += 1;
        if entry.1.len() < 3 {
            entry.1.push(format!("{w:08x} {}", llvm_text.unwrap_or_default()));
        }
    }

    if mismatches.is_empty() {
        println!("{count} words: decoder agrees with llvm-mc ({MATTR}); {unsupported} decode to Unsupported");
        return Ok(());
    }
    let total: usize = mismatches.values().map(|m| m.0).sum();
    for (key, (n, examples)) in &mismatches {
        println!("{n:6}  {key}");
        for e in examples {
            println!("          {e}");
        }
    }
    Err(format!("{total} of {count} words disagree with llvm-mc"))
}
