//! `cargo xtask gen-vectors`: regenerates the vector files below `tests/a64` from the template files.
//!
//! Needs `llvm-mc` (to assemble the templates), `clang` + `ld.lld` with the aarch64 target (to build
//! `tests/a64/runner.c`) and `qemu-aarch64` (the reference). Generation is deterministic: the same templates and
//! tools give the same file.

use std::fmt::Write as _;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use luigi_testvec::{CODE_BASE, CODE_SIZE, DATA_MID, DATA_SIZE, Input, Rng, SLOT, Vector, diff, format_vector};

use crate::{Result, run_tool};

const SIGTRAP: u32 = 5;

pub(crate) struct Template {
    asm: String,
    /// The template file and the line in it, for messages.
    file: String,
    line: usize,
    count: usize,
    /// (register index, kind)
    constraints: Vec<(usize, String)>,
    /// Optional fixed `FPCR` override.
    fpcr: Option<u32>,
    /// Optional fixed `vN` overrides (`[lo, hi]`).
    v_overrides: Vec<(usize, [u64; 2])>,
    /// `vN` registers filled with half-precision edge values per generated seed.
    half_regs: Vec<usize>,
}

fn parse_templates(file: &str, text: &str) -> Result<Vec<Template>> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (asm, notes) = line.split_once(';').unwrap_or((line, ""));
        let mut t = Template {
            asm: asm.trim().to_string(),
            file: file.to_string(),
            line: i + 1,
            count: 8,
            constraints: Vec::new(),
            fpcr: None,
            v_overrides: Vec::new(),
            half_regs: Vec::new(),
        };
        for note in notes.split_whitespace() {
            let (k, v) = note
                .split_once('=')
                .ok_or(format!("{file}:{}: bad annotation `{note}`", i + 1))?;
            if k == "n" {
                t.count = v.parse().map_err(|_| format!("{file}:{}: bad count `{v}`", i + 1))?;
                continue;
            }
            if k == "half" {
                t.half_regs = v
                    .split(',')
                    .map(|r| {
                        r.strip_prefix('v')
                            .unwrap_or(r)
                            .parse::<usize>()
                            .ok()
                            .filter(|&n| n <= 31)
                            .ok_or(format!("{file}:{}: bad vreg `{r}`", i + 1))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                continue;
            }
            if k == "fpcr" {
                t.fpcr = Some(
                    u32::from_str_radix(v.trim_start_matches("0x"), 16)
                        .map_err(|_| format!("{file}:{}: bad fpcr `{v}`", i + 1))?,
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
                            .map_err(|_| format!("{file}:{}: bad vreg `{v}`", i + 1))?,
                        u64::from_str_radix(hi.trim_start_matches("0x"), 16)
                            .map_err(|_| format!("{file}:{}: bad vreg `{v}`", i + 1))?,
                    ]
                } else {
                    [
                        u64::from_str_radix(v.trim_start_matches("0x"), 16)
                            .map_err(|_| format!("{file}:{}: bad vreg `{v}`", i + 1))?,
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
                .ok_or(format!("{file}:{}: bad register `{v}`", i + 1))?;
            if !matches!(
                k,
                "addr" | "uaddr" | "small" | "ssmall" | "code" | "fpcr_bits" | "fpcr16_bits" | "fpsr_bits"
            ) {
                return Err(format!("{file}:{}: unknown annotation `{k}`", i + 1));
            }
            t.constraints.push((reg, k.to_string()));
        }
        out.push(t);
    }
    Ok(out)
}

/// The template files: `tests/a64/templates.txt`, then `tests/a64/features/*.txt`, each with its vector file.
fn template_files(root: &Path) -> Result<Vec<(PathBuf, PathBuf)>> {
    let a64 = root.join("tests/a64");
    let mut files = vec![(a64.join("templates.txt"), a64.join("vectors.txt"))];
    let features = a64.join("features");
    let entries = std::fs::read_dir(&features).map_err(|e| format!("{}: {e}", features.display()))?;
    let mut names: Vec<PathBuf> = entries
        .filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "txt"))
        .collect();
    names.sort();
    files.extend(names.into_iter().map(|p| {
        let vectors = p.with_extension("vectors");
        (p, vectors)
    }));
    Ok(files)
}

fn read_templates(path: &Path) -> Result<Vec<Template>> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    parse_templates(&name, &text)
}

/// The templates of all files.
pub(crate) fn all_templates(root: &Path) -> Result<Vec<Template>> {
    let mut all = Vec::new();
    for (path, _) in template_files(root)? {
        all.extend(read_templates(&path)?);
    }
    Ok(all)
}

/// Assembles every template with one `llvm-mc` run.
pub(crate) fn assemble(templates: &[Template]) -> Result<Vec<u32>> {
    let source: String = templates.iter().map(|t| format!("{}\n", t.asm)).collect();
    let mut child = Command::new("llvm-mc")
        .args([
            "--triple=aarch64",
            "-mattr=+v8a,+lse,+crc,+fp-armv8,+neon,+aes,+sha2,+rcpc,+dotprod,+fullfp16,+rdm,+lor,+fp16fml,+sha3,+sm4,+bf16,\
             +i8mm,+rcpc-immo,+flagm,+sb",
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
        "fpcr16_bits" => rng.next_u64() & 0x07c8_0000,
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

/// One vector to run: template index, seed, register overrides, vector overrides, input.
type Job = (usize, u64, Vec<(usize, u64)>, Vec<(usize, [u64; 2])>, Input);

/// Four half-precision edge/random values packed into a 64-bit vector lane.
fn half_edge_u64(rng: &mut Rng) -> u64 {
    const EDGES: [u16; 20] = [
        0x0000, 0x8000, 0x3c00, 0xbc00, 0x4000, 0x3800, 0x3e00, 0x4100, 0x7c00, 0xfc00, 0x7e00, 0x7e15, 0xff00, 0x7c01,
        0xfc02, 0x0001, 0x03ff, 0x0400, 0x7bff, 0x3c01,
    ];
    let mut out = 0u64;
    for i in 0..4 {
        let v = match rng.below(6) {
            0..=3 => EDGES[rng.below(EDGES.len() as u64) as usize],
            4 => rng.below(0x4000) as u16,
            _ => 0x8000 | rng.below(0x4000) as u16,
        };
        out |= (v as u64) << (i * 16);
    }
    out
}

pub fn gen_vectors(root: &Path, target: &Path) -> Result {
    let runner = target.join("luigi/vecgen/runner");
    build_runner(root, &runner)?;
    for (templates, vectors) in template_files(root)? {
        gen_file(&runner, &templates, &vectors)?;
    }
    Ok(())
}

fn gen_file(runner: &Path, templates_path: &Path, out: &Path) -> Result {
    let templates = read_templates(templates_path)?;
    let words = assemble(&templates)?;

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
            let mut v_overrides = t.v_overrides.clone();
            for &(vr, val) in &t.v_overrides {
                input.vregs[vr] = val;
            }
            for &vr in &t.half_regs {
                let val = [half_edge_u64(&mut rng), half_edge_u64(&mut rng)];
                input.vregs[vr] = val;
                v_overrides.push((vr, val));
            }
            let v_overrides = v_overrides;
            if let Some(fpcr) = t.fpcr {
                input.fpcr = fpcr;
            }
            serialize(words[ti], &input, &mut stdin);
            jobs.push((ti, seed, overrides, v_overrides, input));
        }
    }

    eprintln!("$ qemu-aarch64 {} ({} vectors)", runner.display(), jobs.len());
    let mut child = Command::new("qemu-aarch64")
        .args(["-cpu", "max"])
        .arg(runner)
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

    let name = match templates_path.parent().and_then(Path::file_name) {
        Some(dir) if dir == "features" => format!("features/{}", templates[0].file),
        _ => templates[0].file.clone(),
    };
    let mut file =
        format!("# Generated by `cargo xtask gen-vectors` from tests/a64/{name} under qemu-aarch64. Do not edit.\n");
    let mut problems = Vec::new();
    let mut last_template = usize::MAX;
    for (record, (ti, seed, overrides, v_overrides, input)) in raw.chunks(OUTPUT_SIZE).zip(&jobs) {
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
                "{}:{}: `{}`: signal {signal} at pc {pc:#x}",
                t.file, t.line, t.asm
            ));
            continue;
        }
        let expect = diff(input, &regs, pc, ((pstate >> 28) & 0xf) as u8, &vregs, fpcr, fpsr, mem);
        let v = Vector {
            asm: t.asm.clone(),
            insn: words[*ti],
            seed: *seed,
            overrides: overrides.clone(),
            v_overrides: v_overrides.clone(),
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
    std::fs::write(out, file).map_err(|e| format!("{}: {e}", out.display()))?;
    println!(
        "wrote {} vectors from {} templates to {}",
        jobs.len(),
        templates.len(),
        out.display()
    );
    Ok(())
}
