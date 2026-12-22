//! `cargo xtask gen-vectors`: regenerates `tests/a64/vectors.txt` from `tests/a64/templates.txt`.
//!
//! Needs `llvm-mc` (to assemble the templates), `clang` + `ld.lld` with the aarch64 target (to build
//! `tests/a64/runner.c`) and `qemu-aarch64` (the reference). Generation is deterministic: the same templates and
//! tools give the same file.

use std::fmt::Write as _;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

use luigi_testvec::{CODE_BASE, CODE_SIZE, DATA_MID, DATA_SIZE, Input, Rng, SLOT, Vector, diff, format_vector};

use crate::{Result, run_tool};

const SIGTRAP: u32 = 5;

struct Template {
    asm: String,
    line: usize,
    count: usize,
    /// (register index, kind)
    constraints: Vec<(usize, String)>,
    /// Optional fixed `FPCR` override.
    fpcr: Option<u32>,
    /// Optional fixed `vN` overrides (`[lo, hi]`).
    v_overrides: Vec<(usize, [u64; 2])>,
}

fn parse_templates(text: &str) -> Result<Vec<Template>> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (asm, notes) = line.split_once(';').unwrap_or((line, ""));
        let mut t = Template {
            asm: asm.trim().to_string(),
            line: i + 1,
            count: 8,
            constraints: Vec::new(),
            fpcr: None,
            v_overrides: Vec::new(),
        };
        for note in notes.split_whitespace() {
            let (k, v) = note
                .split_once('=')
                .ok_or(format!("templates.txt:{}: bad annotation `{note}`", i + 1))?;
            if k == "n" {
                t.count = v
                    .parse()
                    .map_err(|_| format!("templates.txt:{}: bad count `{v}`", i + 1))?;
                continue;
            }
            if k == "fpcr" {
                t.fpcr = Some(
                    u32::from_str_radix(v.trim_start_matches("0x"), 16)
                        .map_err(|_| format!("templates.txt:{}: bad fpcr `{v}`", i + 1))?,
                );
                continue;
            }
            if let Some(vn) = k
                .strip_prefix('v')
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&n| n <= 31)
            {
                let val = if let Some((hi, lo)) = v.split_once(':') {
                    [
                        u64::from_str_radix(lo.trim_start_matches("0x"), 16)
                            .map_err(|_| format!("templates.txt:{}: bad vreg `{v}`", i + 1))?,
                        u64::from_str_radix(hi.trim_start_matches("0x"), 16)
                            .map_err(|_| format!("templates.txt:{}: bad vreg `{v}`", i + 1))?,
                    ]
                } else {
                    [
                        u64::from_str_radix(v.trim_start_matches("0x"), 16)
                            .map_err(|_| format!("templates.txt:{}: bad vreg `{v}`", i + 1))?,
                        0,
                    ]
                };
                t.v_overrides.push((vn, val));
                continue;
            }
            let reg = v
                .strip_prefix('x')
                .and_then(|n| n.parse::<usize>().ok())
                .filter(|&n| n <= 30)
                .ok_or(format!("templates.txt:{}: bad register `{v}`", i + 1))?;
            if !matches!(
                k,
                "addr" | "uaddr" | "small" | "ssmall" | "code" | "fpcr_bits" | "fpsr_bits"
            ) {
                return Err(format!("templates.txt:{}: unknown annotation `{k}`", i + 1));
            }
            t.constraints.push((reg, k.to_string()));
        }
        out.push(t);
    }
    Ok(out)
}

/// Assembles every template with one `llvm-mc` run.
fn assemble(templates: &[Template]) -> Result<Vec<u32>> {
    let source: String = templates.iter().map(|t| format!("{}\n", t.asm)).collect();
    let mut child = Command::new("llvm-mc")
        .args([
            "--triple=aarch64",
            "-mattr=+v8a,+lse,+crc,+fp-armv8,+neon,+aes,+sha2",
            "-show-encoding",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot run llvm-mc: {e}"))?;
    child
        .stdin
        .take()
        .expect("piped")
        .write_all(source.as_bytes())
        .map_err(|e| e.to_string())?;
    let output = child.wait_with_output().map_err(|e| e.to_string())?;
    if !output.status.success() || !output.stderr.is_empty() {
        return Err(format!("llvm-mc failed:\n{}", String::from_utf8_lossy(&output.stderr)));
    }
    let words: Vec<u32> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter_map(|l| {
            l.split_once("encoding: [")
                .map(|(_, rest)| rest.trim_end_matches(']').to_string())
        })
        .map(|bytes| {
            let b: Vec<u8> = bytes
                .split(',')
                .map(|x| u8::from_str_radix(x.trim().trim_start_matches("0x"), 16).unwrap_or(0))
                .collect();
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        })
        .collect();
    if words.len() != templates.len() {
        return Err(format!(
            "llvm-mc gave {} encodings for {} templates",
            words.len(),
            templates.len()
        ));
    }
    Ok(words)
}

fn build_runner(root: &Path, out: &Path) -> Result {
    std::fs::create_dir_all(out.parent().expect("has parent")).map_err(|e| e.to_string())?;
    run_tool(
        Command::new("clang")
            .current_dir(root)
            .args([
                "--target=aarch64-linux-gnu",
                "-O2",
                "-ffreestanding",
                "-fno-builtin",
                "-nostdlib",
                "-static",
                "-fno-pie",
                "-fno-stack-protector",
                "-mgeneral-regs-only",
                "-fuse-ld=lld",
                "-Wall",
                "-Werror",
                "-o",
            ])
            .arg(out)
            .arg("tests/a64/runner.c"),
    )
}

fn constrained_value(kind: &str, rng: &mut Rng) -> u64 {
    match kind {
        "addr" => DATA_MID.wrapping_add(((rng.below(64) as i64 - 32) * 16) as u64),
        "uaddr" => DATA_MID.wrapping_add((rng.below(0x400) as i64 - 0x200) as u64),
        "small" => rng.below(32),
        "ssmall" => (rng.below(64) as i64 - 32) as u64,
        "code" => {
            let k = rng.below(32) as i64 - 16;
            SLOT.wrapping_add((if k == 0 { 1 } else { k } * 4) as u64)
        }
        "fpcr_bits" => rng.next_u64() & 0x07c0_0000,
        "fpsr_bits" => rng.next_u64() & 0x0800_009f,
        _ => unreachable!("checked when parsing"),
    }
}

fn serialize(insn: u32, input: &Input, buf: &mut Vec<u8>) {
    buf.extend_from_slice(&insn.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    for r in &input.regs {
        buf.extend_from_slice(&r.to_le_bytes()); // x0–x30, then sp
    }
    buf.extend_from_slice(&((input.nzcv as u64) << 28).to_le_bytes());
    for v in &input.vregs {
        buf.extend_from_slice(&v[0].to_le_bytes());
        buf.extend_from_slice(&v[1].to_le_bytes());
    }
    buf.extend_from_slice(&input.fpcr.to_le_bytes());
    buf.extend_from_slice(&input.fpsr.to_le_bytes());
    buf.extend_from_slice(&input.mem);
}

const OUTPUT_SIZE: usize = 8 + 31 * 8 + 3 * 8 + 64 * 8 + 8 + DATA_SIZE as usize;

/// One vector to run: template index, seed, register overrides, input.
type Job = (usize, u64, Vec<(usize, u64)>, Input);

pub fn gen_vectors(root: &Path, target: &Path) -> Result {
    let templates_path = root.join("tests/a64/templates.txt");
    let text = std::fs::read_to_string(&templates_path).map_err(|e| format!("{}: {e}", templates_path.display()))?;
    let templates = parse_templates(&text)?;
    let words = assemble(&templates)?;
    let runner = target.join("luigi/vecgen/runner");
    build_runner(root, &runner)?;

    let mut rng = Rng(0x4c75_6967_6956_6563);
    let mut jobs: Vec<Job> = Vec::new();
    let mut stdin = Vec::new();
    for (ti, t) in templates.iter().enumerate() {
        for _ in 0..t.count {
            let seed = rng.next_u64();
            let mut input = Input::from_seed(seed);
            let overrides: Vec<(usize, u64)> = t
                .constraints
                .iter()
                .map(|(r, kind)| (*r, constrained_value(kind, &mut rng)))
                .collect();
            for &(r, v) in &overrides {
                input.regs[r] = v;
            }
            for &(vr, val) in &t.v_overrides {
                input.vregs[vr] = val;
            }
            if let Some(fpcr) = t.fpcr {
                input.fpcr = fpcr;
            }
            serialize(words[ti], &input, &mut stdin);
            jobs.push((ti, seed, overrides, input));
        }
    }

    eprintln!("$ qemu-aarch64 {} ({} vectors)", runner.display(), jobs.len());
    let mut child = Command::new("qemu-aarch64")
        .arg(&runner)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot run qemu-aarch64: {e}"))?;
    let mut child_in = child.stdin.take().expect("piped");
    let writer = std::thread::spawn(move || child_in.write_all(&stdin));
    let mut raw = Vec::new();
    child
        .stdout
        .take()
        .expect("piped")
        .read_to_end(&mut raw)
        .map_err(|e| e.to_string())?;
    let status = child.wait().map_err(|e| e.to_string())?;
    writer
        .join()
        .expect("writer thread")
        .map_err(|e| format!("writing to the runner: {e}"))?;
    if !status.success() {
        return Err(format!("runner failed: {status}"));
    }
    if raw.len() != jobs.len() * OUTPUT_SIZE {
        return Err(format!(
            "runner produced {} bytes, expected {}",
            raw.len(),
            jobs.len() * OUTPUT_SIZE
        ));
    }

    let mut file = String::from(
        "# Generated by `cargo xtask gen-vectors` from tests/a64/templates.txt under qemu-aarch64. Do not edit.\n",
    );
    let mut problems = Vec::new();
    let mut last_template = usize::MAX;
    for (record, (ti, seed, overrides, input)) in raw.chunks(OUTPUT_SIZE).zip(&jobs) {
        let t = &templates[*ti];
        let u64_at = |off: usize| u64::from_le_bytes(record[off..off + 8].try_into().expect("8 bytes"));
        let signal = u32::from_le_bytes(record[0..4].try_into().expect("4 bytes"));
        let mut regs = [0u64; 32];
        for (i, r) in regs.iter_mut().enumerate() {
            *r = u64_at(8 + i * 8);
        }
        let pc = u64_at(8 + 32 * 8);
        let pstate = u64_at(8 + 33 * 8);
        let voff = 8 + 34 * 8;
        let mut vregs = [[0u64; 2]; 32];
        for (i, v) in vregs.iter_mut().enumerate() {
            v[0] = u64_at(voff + i * 16);
            v[1] = u64_at(voff + i * 16 + 8);
        }
        let fp_off = voff + 64 * 8;
        let fpcr = u32::from_le_bytes(record[fp_off..fp_off + 4].try_into().expect("4 bytes"));
        let fpsr = u32::from_le_bytes(record[fp_off + 4..fp_off + 8].try_into().expect("4 bytes"));
        let mem = &record[fp_off + 8..];
        if signal != SIGTRAP || !(CODE_BASE..CODE_BASE + CODE_SIZE).contains(&pc) || pc == SLOT {
            problems.push(format!(
                "templates.txt:{}: `{}`: signal {signal} at pc {pc:#x}",
                t.line, t.asm
            ));
            continue;
        }
        let expect = diff(input, &regs, pc, ((pstate >> 28) & 0xf) as u8, &vregs, fpcr, fpsr, mem);
        let v = Vector {
            asm: t.asm.clone(),
            insn: words[*ti],
            seed: *seed,
            overrides: overrides.clone(),
            v_overrides: t.v_overrides.clone(),
            fpcr_override: t.fpcr,
            expect,
            line: 0,
        };
        if *ti != last_template {
            let _ = writeln!(file, "# {}", t.asm);
            last_template = *ti;
        }
        file.push_str(&format_vector(&v));
        file.push('\n');
    }
    if !problems.is_empty() {
        problems.dedup();
        return Err(format!(
            "some templates do not run cleanly:\n  {}",
            problems.join("\n  ")
        ));
    }
    let out = root.join("tests/a64/vectors.txt");
    std::fs::write(&out, file).map_err(|e| format!("{}: {e}", out.display()))?;
    println!(
        "wrote {} vectors from {} templates to {}",
        jobs.len(),
        templates.len(),
        out.display()
    );
    Ok(())
}
