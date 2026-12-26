//! `cargo xtask isa-coverage`: which A64 instruction forms have a test template, and which ones Luigi rejects.
//!
//! A *form* is one LLVM opcode (`llvm-mc --show-inst` prints its name, such as `ADDXrs`). The sweep takes every value
//! of bits 31:10 with a few values of bits 9:0, so it finds every form that `luigi_testvec::arch` has an LLVM feature
//! for, except the system instruction space: that belongs to the bare-metal tests in `tests/baremetal/arch`.
//!
//! The command fails if
//! - a form has no line in `tests/a64/templates.txt` or `tests/a64/features/*.txt`,
//! - Luigi raises UNDEFINED for an instruction of a feature that it advertises, or
//! - Luigi runs an instruction of a feature that it does not advertise, or one that LLVM does not know.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::thread;

use luigi_a64::lift_block;
use luigi_ir::{ExceptionKind, Inst};
use luigi_testvec::SLOT;
use luigi_testvec::arch::{FEATURES, Feature, Need, feature};
use luigi_testvec::features::known_to_run;

use crate::Result;
use crate::vectors::{all_templates, assemble};

/// Bits 9:0 of the swept words: `Rn` = 1 with several `Rd`, because some instructions have opcode bits there.
const LOWS: [u32; 6] = [1 << 5, 1 << 5 | 8, 1 << 5 | 13, 1 << 5 | 16, 1 << 5 | 24, 1 << 5 | 31];
const HIGH_VALUES: u32 = 1 << 22;
const CHUNK: usize = 1 << 19;

/// Sets of LLVM features, from small to large. A word belongs to the first set that accepts it.
fn feature_sets() -> Vec<(&'static str, String)> {
    let mut sets = vec![("Base A64", "-fp-armv8,-neon,+v8a".to_string())];
    let mut seen = BTreeSet::new();
    for f in FEATURES.iter().filter(|f| !f.llvm.is_empty()) {
        if seen.insert(f.llvm) {
            let base = if f.llvm == "fp-armv8" { "-neon," } else { "" };
            sets.push((f.name, format!("{base}+v8a,+{}", f.llvm)));
        }
    }
    sets
}

/// Everything any in-scope feature adds.
fn all_mattr() -> String {
    let names: BTreeSet<&str> = FEATURES.iter().map(|f| f.llvm).filter(|l| !l.is_empty()).collect();
    names.iter().fold("+v8a".to_string(), |s, n| s + ",+" + n)
}

/// LLVM has one switch for some pairs of features; the opcode name tells them apart.
fn refine(set: &'static str, form: &str) -> &'static Feature {
    let name = match set {
        "FEAT_AES" if form.starts_with("PMULL") => "FEAT_PMULL",
        "FEAT_SHA1" if form.starts_with("SHA256") => "FEAT_SHA256",
        "FEAT_SHA512" if !form.starts_with("SHA512") => "FEAT_SHA3",
        "FEAT_SM3" if form.starts_with("SM4") => "FEAT_SM4",
        _ => set,
    };
    feature(name)
}

/// Instructions that a test vector cannot describe, because they raise an exception or need Debug state.
fn needs_exception_level(form: &str) -> bool {
    matches!(form, "SVC" | "HVC" | "SMC" | "BRK" | "HLT" | "ERET" | "DRPS" | "UDF") || form.starts_with("DCPS")
}

/// Runs `llvm-mc --disassemble` and returns the form name and the text of each word, `None` if it is not allocated.
fn disassemble(words: &[u32], mattr: &str) -> Result<Vec<Option<(String, String)>>> {
    if words.is_empty() {
        return Ok(Vec::new());
    }
    let mut input = String::with_capacity(words.len() * 20);
    for w in words {
        let b = w.to_le_bytes();
        let _ = writeln!(input, "{:#04x} {:#04x} {:#04x} {:#04x}", b[0], b[1], b[2], b[3]);
    }
    let mut child = Command::new("llvm-mc")
        .args([
            "--disassemble",
            "--triple=aarch64",
            "--show-inst",
            &format!("-mattr={mattr}"),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot run llvm-mc: {e}"))?;
    let mut stdin = child.stdin.take().expect("piped");
    let writer = thread::spawn(move || stdin.write_all(input.as_bytes()));
    let output = child.wait_with_output().map_err(|e| e.to_string())?;
    writer.join().expect("writer").map_err(|e| e.to_string())?;

    let mut valid = vec![true; words.len()];
    for line in String::from_utf8_lossy(&output.stderr).lines() {
        if line.contains("invalid instruction encoding") {
            let n: usize = line
                .split(':')
                .nth(1)
                .and_then(|n| n.trim().parse().ok())
                .ok_or("cannot parse the messages of llvm-mc")?;
            valid[n - 1] = false;
        }
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut insns = stdout.lines().filter_map(|l| {
        let (text, rest) = l.strip_prefix('\t')?.split_once("// <MCInst #")?;
        let form = rest.split(' ').nth(1)?.trim_end_matches('>');
        Some((form.to_string(), text.trim().replace('\t', " ")))
    });
    let result: Vec<_> = valid.iter().map(|&v| if v { insns.next() } else { None }).collect();
    if insns.next().is_some() || valid.iter().zip(&result).any(|(v, r)| *v != r.is_some()) {
        return Err("the output of llvm-mc does not match its messages".into());
    }
    Ok(result)
}

/// Instructions of later extensions that LLVM decodes whatever `-mattr` says.
fn llvm_ignores_features(form: &str) -> bool {
    matches!(form, "MRRS" | "MSRR") || form.starts_with("SYSP")
}

/// Encodings with a wrong value in a "should be" field: LLVM decodes them, but UNDEFINED is allowed too.
fn constrained_unpredictable(word: u32, form: &str) -> bool {
    let rm = word >> 16 & 31;
    (form.starts_with("FCMP") && form.ends_with("ri") && rm != 0) || (form.starts_with("LDAPR") && rm != 31)
}

/// True if Luigi raises UNDEFINED for the instruction.
fn luigi_undefined(word: u32) -> bool {
    let region = lift_block(SLOT, 1, &mut |pc| (pc == SLOT).then_some(word));
    region.blocks().any(|b| {
        region.block_insts(b).iter().any(|&v| {
            matches!(
                region.data(v).inst,
                Inst::ExitException {
                    kind: ExceptionKind::Undef,
                    ..
                }
            )
        })
    })
}

#[derive(Default)]
struct Form {
    words: usize,
    /// Words that Luigi raises UNDEFINED for, with an example.
    undefined: usize,
    undefined_example: String,
    /// The best word for a template per value of `Rd` used in suggestions: (score, text).
    best: [Option<(u64, String)>; 2],
}

#[derive(Default)]
struct Sweep {
    forms: BTreeMap<(&'static str, String), Form>,
    /// Words that LLVM rejects and Luigi runs.
    unallocated: usize,
    unallocated_examples: Vec<u32>,
}

impl Sweep {
    fn merge(&mut self, other: Sweep) {
        for (key, f) in other.forms {
            let e = self.forms.entry(key).or_default();
            e.words += f.words;
            if e.undefined == 0 {
                e.undefined_example = f.undefined_example;
            }
            e.undefined += f.undefined;
            for (a, b) in e.best.iter_mut().zip(f.best) {
                if b.as_ref().map(|b| b.0) > a.as_ref().map(|a| a.0) {
                    *a = b;
                }
            }
        }
        self.unallocated += other.unallocated;
        self.unallocated_examples.extend(other.unallocated_examples);
        self.unallocated_examples.truncate(20);
    }
}

fn is_system_space(word: u32) -> bool {
    word >> 22 == 0b11_0101_0100
}

fn sweep_chunk(words: &[u32], sets: &[(&'static str, String)], all: &str) -> Result<Sweep> {
    let mut sweep = Sweep::default();
    let decoded = disassemble(words, all)?;
    let mut rest: Vec<(u32, String, String)> = Vec::new();
    for (&w, d) in words.iter().zip(decoded) {
        match d {
            Some((form, _)) if constrained_unpredictable(w, &form) => {}
            Some((form, text)) if !llvm_ignores_features(&form) => rest.push((w, form, text)),
            _ if !luigi_undefined(w) && !known_to_run(w) => {
                sweep.unallocated += 1;
                if sweep.unallocated_examples.len() < 20 {
                    sweep.unallocated_examples.push(w);
                }
            }
            _ => {}
        }
    }
    for (set, mattr) in sets {
        let words: Vec<u32> = rest.iter().map(|r| r.0).collect();
        let accepted = disassemble(&words, mattr)?;
        let mut next = Vec::new();
        for ((w, form, text), a) in rest.into_iter().zip(accepted) {
            if a.is_none() {
                next.push((w, form, text));
                continue;
            }
            if needs_exception_level(&form) {
                continue;
            }
            let f = sweep.forms.entry((refine(set, &form).name, form)).or_default();
            f.words += 1;
            if luigi_undefined(w) {
                if f.undefined == 0 {
                    f.undefined_example = format!("{w:08x} {text}");
                }
                f.undefined += 1;
            }
            let slot = match w & 31 {
                0 => 0,
                24 => 1,
                _ => continue,
            };
            let score = template_score(w, &text);
            if score > f.best[slot].as_ref().map_or(0, |b| b.0) {
                f.best[slot] = Some((score, text));
            }
        }
        rest = next;
    }
    Ok(sweep)
}

/// General registers (`x`/`w`) named in `text`, by number.
fn general_regs(text: &str) -> Vec<u32> {
    text.split(|c: char| !c.is_ascii_alphanumeric())
        .filter_map(|t| t.strip_prefix(['x', 'w'])?.parse().ok())
        .collect()
}

/// How well a word serves as a test template; 0 if it would leave the data buffer or is CONSTRAINED UNPREDICTABLE.
fn template_score(word: u32, text: &str) -> u64 {
    let mnemonic = text.split(' ').next().unwrap_or("");
    let memory = text.contains("[x1") || text.contains("[sp");
    let branch = matches!(mnemonic, "b" | "bl" | "cbz" | "cbnz" | "tbz" | "tbnz") || mnemonic.starts_with("b.");
    let literal = mnemonic.starts_with("ldr") && !memory || mnemonic == "prfm" && !memory;
    let imm = text
        .rsplit_once('#')
        .and_then(|(_, n)| n.trim_end_matches([']', '!']).parse::<i64>().ok());
    if (memory || branch || literal) && imm.is_some_and(|i| i == 0 || i.abs() > 1024) {
        return 0;
    }
    if memory {
        let (data, address) = text.split_at(text.find("[x1").or(text.find("[sp")).expect("memory operand"));
        let data = general_regs(data);
        let index = general_regs(address);
        let distinct: BTreeSet<_> = data.iter().chain(&index).collect();
        if distinct.len() != data.len() + index.len() || address.contains("zr") {
            return 0;
        }
    }
    // Prefer Rm = 2 and Rt2/Ra = 3 with an otherwise arbitrary, but reproducible choice.
    let mix = (word as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40;
    1 + mix + (((word >> 16 & 31) == 2) as u64) * (1 << 25) + (((word >> 10 & 31) == 3) as u64) * (1 << 24)
}

/// `text` as a template line, with the annotations that keep its memory accesses in the data buffer.
fn template_line(text: &str) -> String {
    let mut notes = Vec::new();
    if let Some(at) = text.find("[x1") {
        notes.push("addr=x1".to_string());
        if let Some(index) = general_regs(&text[at..]).get(1) {
            notes.push(format!("small=x{index}"));
        }
    }
    notes.push("n=4".to_string());
    format!("{text} ; {}", notes.join(" "))
}

pub fn isa_coverage(root: &Path, suggest: bool) -> Result {
    let sets = feature_sets();
    let all = all_mattr();

    let templates = all_templates(root)?;
    let words = assemble(&templates)?;
    let covered: BTreeSet<String> = disassemble(&words, &all)?
        .into_iter()
        .flatten()
        .map(|(f, _)| f)
        .collect();

    let words: Vec<u32> = LOWS
        .iter()
        .flat_map(|low| (0..HIGH_VALUES).map(move |hi| hi << 10 | low))
        .filter(|&w| !is_system_space(w))
        .collect();
    let chunks: Vec<&[u32]> = words.chunks(CHUNK).collect();
    let workers = thread::available_parallelism().map_or(4, |n| n.get());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut sweep = Sweep::default();
    let parts: Vec<Result<Sweep>> = thread::scope(|s| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                s.spawn(|| {
                    let mut part = Sweep::default();
                    while let Some(chunk) = chunks.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                        part.merge(sweep_chunk(chunk, &sets, &all)?);
                    }
                    Ok(part)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("sweep thread")).collect()
    });
    for part in parts {
        sweep.merge(part?);
    }

    let mut problems = 0usize;
    let mut report = String::from("feature          forms  tested  rejected by Luigi\n");
    let mut details = String::new();
    for f in FEATURES {
        let forms: Vec<_> = sweep.forms.iter().filter(|((name, _), _)| *name == f.name).collect();
        if forms.is_empty() {
            continue;
        }
        let tested = forms.iter().filter(|((_, form), _)| covered.contains(form)).count();
        let rejected = forms.iter().filter(|(_, d)| d.undefined > 0).count();
        let _ = writeln!(
            report,
            "{:15}  {:5}  {tested:6}  {rejected:8}{}",
            f.name,
            forms.len(),
            if f.advertised() { "" } else { "  (not advertised)" }
        );
        if matches!(f.need, Need::OutOfScope(_)) {
            continue;
        }
        let mut lines = Vec::new();
        for ((_, form), d) in forms {
            if !covered.contains(form) {
                problems += 1;
                if suggest {
                    lines.extend(d.best.iter().flatten().enumerate().map(|(i, (_, text))| {
                        // Default NaN, flush to zero and round towards zero, for every other floating-point line.
                        let fp = i == 1 && (text.starts_with('f') || text.contains("cvtf"));
                        template_line(text) + if fp { " fpcr=03c00000" } else { "" }
                    }));
                    if d.best.iter().all(Option::is_none) {
                        lines.push(format!("# no suggestion for {form}"));
                    }
                } else {
                    lines.push(format!("  no template: {form}"));
                }
            }
            if suggest {
                continue;
            }
            if f.advertised() && d.undefined > 0 {
                problems += 1;
                lines.push(format!(
                    "  UNDEFINED in Luigi: {form}, {} of {} words, such as {}",
                    d.undefined, d.words, d.undefined_example
                ));
            }
            if !f.advertised() && d.undefined < d.words {
                problems += 1;
                lines.push(format!("  runs although {} is not advertised: {form}", f.name));
            }
        }
        if !lines.is_empty() {
            let _ = writeln!(details, "\n# --- {}\n{}", f.name, lines.join("\n"));
        }
    }
    if suggest {
        println!("{details}");
        return Ok(());
    }
    println!("{report}{details}");
    if sweep.unallocated > 0 {
        problems += 1;
        println!("{} words that LLVM rejects run in Luigi, such as:", sweep.unallocated);
        for w in &sweep.unallocated_examples {
            println!("  {w:08x}");
        }
    }
    if problems > 0 {
        return Err(format!("{problems} problems in {} words", words.len()));
    }
    println!(
        "every form has a template, and the decoder agrees with LLVM on {} words",
        words.len()
    );
    Ok(())
}
