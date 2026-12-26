//! Per-instruction A64 test vectors (`tests/a64/vectors.txt`).
//!
//! Each vector runs one instruction at [`SLOT`] from a known state and records the state afterwards, as observed
//! under `qemu-aarch64` by `cargo xtask gen-vectors`. The code page around the slot holds `BRK #0` everywhere
//! else, so whichever way the instruction leaves, the next PC is recorded.
//!
//! The initial state is a function of a seed ([`Input::from_seed`]) plus explicit register overrides (address
//! registers, branch targets), so the file stays small: a line is
//!
//! ```text
//! v <insn> seed=<hex> [xN=<hex> | sp=<hex>]* ; pc=<hex> nzcv=<hex> [xN=<hex> | sp=<hex>]* [m<addr>=<bytes>]*
//! ```
//!
//! where the part after `;` lists the PC, the flags, and every register and memory byte that changed.

#![forbid(unsafe_code)]

pub mod arch;
pub mod arch_suite;
pub mod features;
pub mod watchdog;

use std::fmt::Write as _;

use luigi_ir::GuestState;
use luigi_ir::interp::{Fault, Memory};

/// Base of the code page (64 KiB, filled with `BRK #0`).
pub const CODE_BASE: u64 = 0x4000_0000;
pub const CODE_SIZE: u64 = 0x1_0000;
/// Where the instruction under test is placed.
pub const SLOT: u64 = CODE_BASE + 0x8000;
/// Base of the data buffer.
pub const DATA_BASE: u64 = 0x5000_0000;
pub const DATA_SIZE: u64 = 0x2000;
/// Middle of the data buffer: `SP` and address registers point near here.
pub const DATA_MID: u64 = DATA_BASE + DATA_SIZE / 2;
/// `BRK #0`.
pub const BRK: u32 = 0xd420_0000;

/// SplitMix64: small, fast and identical everywhere it is used.
#[derive(Clone, Debug)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `0..n` (n > 0; slightly biased, which does not matter here).
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }

    /// A register value biased towards edge cases.
    pub fn edge_value(&mut self) -> u64 {
        const EDGES: [u64; 16] = [
            0,
            1,
            2,
            u64::MAX,
            u64::MAX - 1,
            0x7fff_ffff_ffff_ffff,
            0x8000_0000_0000_0000,
            0x7fff_ffff,
            0x8000_0000,
            0xffff_ffff,
            0x1_0000_0000,
            0xffff_ffff_8000_0000,
            0xffff_ffff_7fff_ffff,
            0x0000_0000_0000_00ff,
            0x8000,
            0xffff,
        ];
        match self.below(8) {
            0..=2 => EDGES[self.below(EDGES.len() as u64) as usize],
            3 => self.below(64),
            4 => self.next_u64() as u32 as u64,
            5 => self.next_u64() as u32 as i32 as i64 as u64,
            _ => self.next_u64(),
        }
    }
    /// A 64-bit FP/SIMD lane value biased towards IEEE-754 edge cases (f32 and f64).
    pub fn fp_edge_u64(&mut self) -> u64 {
        const F64_EDGES: [u64; 18] = [
            0x0000_0000_0000_0000, // +0.0
            0x8000_0000_0000_0000, // -0.0
            0x3ff0_0000_0000_0000, // +1.0
            0xbff0_0000_0000_0000, // -1.0
            0x4000_0000_0000_0000, // +2.0
            0x3fe0_0000_0000_0000, // +0.5
            0x3ff8_0000_0000_0000, // +1.5
            0x4004_0000_0000_0000, // +2.5
            0x7ff0_0000_0000_0000, // +Inf
            0xfff0_0000_0000_0000, // -Inf
            0x7ff8_0000_0000_0000, // default QNaN
            0x7ff8_1234_5678_9abc, // QNaN with payload
            0x7ff0_0000_0000_0001, // +SNaN
            0xfff4_0000_0000_0002, // -SNaN
            0x0000_0000_0000_0001, // min subnormal
            0x000f_ffff_ffff_ffff, // max subnormal
            0x0010_0000_0000_0000, // min normal
            0x7fef_ffff_ffff_ffff, // max normal
        ];
        const F32_EDGES: [u32; 16] = [
            0x0000_0000, // +0.0
            0x8000_0000, // -0.0
            0x3f80_0000, // +1.0
            0xbf80_0000, // -1.0
            0x4000_0000, // +2.0
            0x3fc0_0000, // +1.5
            0x4020_0000, // +2.5
            0x7f80_0000, // +Inf
            0xff80_0000, // -Inf
            0x7fc0_0000, // QNaN
            0x7f80_0001, // SNaN
            0x0000_0001, // min subnormal
            0x007f_ffff, // max subnormal
            0x0080_0000, // min normal
            0x7f7f_ffff, // max normal
            0x4f00_0000, // 2^31
        ];
        match self.below(8) {
            0..=2 => F64_EDGES[self.below(F64_EDGES.len() as u64) as usize],
            3..=4 => {
                let lo = F32_EDGES[self.below(F32_EDGES.len() as u64) as usize] as u64;
                let hi = F32_EDGES[self.below(F32_EDGES.len() as u64) as usize] as u64;
                lo | (hi << 32)
            }
            5 => self.edge_value(),
            _ => self.next_u64(),
        }
    }
}

/// A vector's initial state.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Input {
    /// `X0`–`X30`, then `SP` at index 31.
    pub regs: [u64; 32],
    /// 4-bit NZCV (N = bit 3).
    pub nzcv: u8,
    /// `V0`–`V31` in little-endian `[lo, hi]` 64-bit halves.
    pub vregs: [[u64; 2]; 32],
    /// `FPCR`.
    pub fpcr: u32,
    /// `FPSR`.
    pub fpsr: u32,
    /// The data buffer, `DATA_SIZE` bytes at [`DATA_BASE`].
    pub mem: Vec<u8>,
}

impl Input {
    /// The deterministic state for `seed`, before overrides.
    pub fn from_seed(seed: u64) -> Input {
        let mut rng = Rng(seed);
        let mut regs = [0u64; 32];
        for r in regs.iter_mut().take(31) {
            *r = rng.edge_value();
        }
        regs[31] = DATA_MID;
        let nzcv = (rng.next_u64() & 0xf) as u8;
        let mut vregs = [[0u64; 2]; 32];
        for v in &mut vregs {
            v[0] = rng.fp_edge_u64();
            v[1] = rng.fp_edge_u64();
        }
        let fpcr = 0u32;
        let fpsr = 0u32;
        let mut mem = vec![0u8; DATA_SIZE as usize];
        for chunk in mem.chunks_mut(8) {
            chunk.copy_from_slice(&rng.next_u64().to_le_bytes()[..chunk.len()]);
        }
        Input {
            regs,
            nzcv,
            vregs,
            fpcr,
            fpsr,
            mem,
        }
    }

    pub fn guest_state(&self) -> GuestState {
        let mut s = GuestState {
            regs: self.regs,
            pc: SLOT,
            nzcv: 0,
            vregs: self.vregs,
            fpcr: self.fpcr,
            fpsr: self.fpsr,
            ..GuestState::default()
        };
        s.set_flags(self.nzcv);
        s
    }
}

/// What a vector expects after the instruction.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Expect {
    pub pc: u64,
    pub nzcv: u8,
    /// Registers that changed (index 31 = `SP`).
    pub regs: Vec<(usize, u64)>,
    /// Vector registers that changed: `(index, [lo, hi])`.
    pub vregs: Vec<(usize, [u64; 2])>,
    /// New `FPCR` if it changed.
    pub fpcr: Option<u32>,
    /// New `FPSR` if it changed.
    pub fpsr: Option<u32>,
    /// Memory that changed: (address, bytes).
    pub mem: Vec<(u64, Vec<u8>)>,
}

/// One test vector.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Vector {
    /// Assembly text, for messages.
    pub asm: String,
    pub insn: u32,
    pub seed: u64,
    pub overrides: Vec<(usize, u64)>,
    pub v_overrides: Vec<(usize, [u64; 2])>,
    pub fpcr_override: Option<u32>,
    pub expect: Expect,
    /// 1-based line in the vector file (0 if not parsed from one).
    pub line: usize,
}

impl Vector {
    /// The initial state: seed plus overrides.
    pub fn input(&self) -> Input {
        let mut input = Input::from_seed(self.seed);
        for &(r, v) in &self.overrides {
            input.regs[r] = v;
        }
        for &(r, v) in &self.v_overrides {
            input.vregs[r] = v;
        }
        if let Some(fpcr) = self.fpcr_override {
            input.fpcr = fpcr;
        }
        input
    }

    /// Fresh memory for running this vector.
    pub fn memory(&self) -> VecMemory {
        VecMemory::new(self.insn, self.input().mem)
    }

    /// Compares a final state and data buffer with the expectation, describing every difference.
    pub fn check(&self, state: &GuestState, data: &[u8]) -> Result<(), String> {
        let input = self.input();
        let mut want_regs = input.regs;
        for &(r, v) in &self.expect.regs {
            want_regs[r] = v;
        }
        let mut want_vregs = input.vregs;
        for &(r, v) in &self.expect.vregs {
            want_vregs[r] = v;
        }
        let want_fpcr = self.expect.fpcr.unwrap_or(input.fpcr);
        let want_fpsr = self.expect.fpsr.unwrap_or(input.fpsr);
        let mut want_mem = input.mem.clone();
        for (addr, bytes) in &self.expect.mem {
            let off = (addr - DATA_BASE) as usize;
            want_mem[off..off + bytes.len()].copy_from_slice(bytes);
        }

        let mut diffs = String::new();
        if state.pc != self.expect.pc {
            let _ = write!(diffs, " pc={:#x} (want {:#x})", state.pc, self.expect.pc);
        }
        if state.flags() != self.expect.nzcv {
            let _ = write!(diffs, " nzcv={:#x} (want {:#x})", state.flags(), self.expect.nzcv);
        }
        if state.fpcr != want_fpcr {
            let _ = write!(diffs, " fpcr={:#x} (want {:#x})", state.fpcr, want_fpcr);
        }
        if state.fpsr != want_fpsr {
            let _ = write!(diffs, " fpsr={:#x} (want {:#x})", state.fpsr, want_fpsr);
        }
        for i in 0..32 {
            if state.regs[i] != want_regs[i] {
                let _ = write!(
                    diffs,
                    " {}={:#x} (want {:#x})",
                    reg_name(i),
                    state.regs[i],
                    want_regs[i]
                );
            }
        }
        for i in 0..32 {
            if state.vregs[i] != want_vregs[i] {
                let _ = write!(
                    diffs,
                    " v{i}={:016x}:{:016x} (want {:016x}:{:016x})",
                    state.vregs[i][1], state.vregs[i][0], want_vregs[i][1], want_vregs[i][0]
                );
            }
        }
        for (i, (&got, &want)) in data.iter().zip(&want_mem).enumerate() {
            if got != want {
                let _ = write!(diffs, " m{:#x}={got:#04x} (want {want:#04x})", DATA_BASE + i as u64);
            }
        }
        if diffs.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "line {}: {} [{:08x} seed={:#x}]:{diffs}",
                self.line, self.asm, self.insn, self.seed
            ))
        }
    }
}

/// `x0`–`x30`, `sp`.
pub fn reg_name(i: usize) -> String {
    if i == 31 { "sp".into() } else { format!("x{i}") }
}

fn parse_reg_name(s: &str) -> Option<usize> {
    if s == "sp" {
        return Some(31);
    }
    let n: usize = s.strip_prefix('x')?.parse().ok()?;
    (n <= 30).then_some(n)
}

fn parse_vreg_name(s: &str) -> Option<usize> {
    let n: usize = s.strip_prefix('v')?.parse().ok()?;
    (n <= 31).then_some(n)
}

fn hex(s: &str) -> Result<u64, String> {
    u64::from_str_radix(s.trim_start_matches("0x"), 16).map_err(|_| format!("bad hex `{s}`"))
}

fn parse_v128(s: &str) -> Result<[u64; 2], String> {
    if let Some((hi, lo)) = s.split_once(':') {
        Ok([hex(lo)?, hex(hi)?])
    } else {
        Ok([hex(s)?, 0])
    }
}

/// Formats a vector as one line (without the `# asm` comment line).
pub fn format_vector(v: &Vector) -> String {
    let mut s = format!("v {:08x} seed={:x}", v.insn, v.seed);
    for &(r, val) in &v.overrides {
        let _ = write!(s, " {}={val:x}", reg_name(r));
    }
    for &(r, val) in &v.v_overrides {
        let _ = write!(s, " v{r}={:x}:{:x}", val[1], val[0]);
    }
    if let Some(fpcr) = v.fpcr_override {
        let _ = write!(s, " fpcr={fpcr:x}");
    }
    let _ = write!(s, " ; pc={:x} nzcv={:x}", v.expect.pc, v.expect.nzcv);
    if let Some(fpcr) = v.expect.fpcr {
        let _ = write!(s, " fpcr={fpcr:x}");
    }
    if let Some(fpsr) = v.expect.fpsr {
        let _ = write!(s, " fpsr={fpsr:x}");
    }
    for &(r, val) in &v.expect.regs {
        let _ = write!(s, " {}={val:x}", reg_name(r));
    }
    for &(r, val) in &v.expect.vregs {
        let _ = write!(s, " v{r}={:x}:{:x}", val[1], val[0]);
    }
    for (addr, bytes) in &v.expect.mem {
        let _ = write!(s, " m{addr:x}=");
        for b in bytes {
            let _ = write!(s, "{b:02x}");
        }
    }
    s
}

/// Parses a vector file. A `# text` line before vectors sets their assembly text.
pub fn parse_vectors(text: &str) -> Result<Vec<Vector>, String> {
    let mut out = Vec::new();
    let mut asm = String::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if let Some(comment) = line.strip_prefix('#') {
            asm = comment.trim().to_string();
            continue;
        }
        if line.is_empty() {
            continue;
        }
        let err = |m: String| format!("line {}: {m}", i + 1);
        let (input, output) = line.split_once(';').ok_or_else(|| err("missing `;`".into()))?;
        let mut words = input.split_whitespace();
        if words.next() != Some("v") {
            return Err(err("expected `v`".into()));
        }
        let insn = words.next().ok_or_else(|| err("missing instruction".into()))?;
        let insn = u32::from_str_radix(insn, 16).map_err(|_| err(format!("bad instruction `{insn}`")))?;
        let mut seed = None;
        let mut overrides = Vec::new();
        let mut v_overrides = Vec::new();
        let mut fpcr_override = None;
        for w in words {
            let (k, val) = w.split_once('=').ok_or_else(|| err(format!("bad field `{w}`")))?;
            if k == "seed" {
                seed = Some(hex(val).map_err(err)?);
            } else if k == "fpcr" {
                fpcr_override = Some(hex(val).map_err(err)? as u32);
            } else if let Some(vr) = parse_vreg_name(k) {
                v_overrides.push((vr, parse_v128(val).map_err(err)?));
            } else {
                overrides.push((
                    parse_reg_name(k).ok_or_else(|| err(format!("bad register `{k}`")))?,
                    hex(val).map_err(err)?,
                ));
            }
        }
        let mut expect = Expect::default();
        for w in output.split_whitespace() {
            let (k, val) = w.split_once('=').ok_or_else(|| err(format!("bad field `{w}`")))?;
            match k {
                "pc" => expect.pc = hex(val).map_err(err)?,
                "nzcv" => expect.nzcv = hex(val).map_err(err)? as u8,
                "fpcr" => expect.fpcr = Some(hex(val).map_err(err)? as u32),
                "fpsr" => expect.fpsr = Some(hex(val).map_err(err)? as u32),
                _ if k.starts_with('m') => {
                    let addr = hex(&k[1..]).map_err(err)?;
                    if val.len() % 2 != 0 {
                        return Err(err(format!("odd byte string `{val}`")));
                    }
                    let bytes = (0..val.len() / 2)
                        .map(|j| u8::from_str_radix(&val[2 * j..2 * j + 2], 16))
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|_| err(format!("bad bytes `{val}`")))?;
                    expect.mem.push((addr, bytes));
                }
                _ if parse_vreg_name(k).is_some() => {
                    let vr = parse_vreg_name(k).unwrap();
                    expect.vregs.push((vr, parse_v128(val).map_err(err)?));
                }
                _ => expect.regs.push((
                    parse_reg_name(k).ok_or_else(|| err(format!("bad register `{k}`")))?,
                    hex(val).map_err(err)?,
                )),
            }
        }
        out.push(Vector {
            asm: asm.clone(),
            insn,
            seed: seed.ok_or_else(|| err("missing seed".into()))?,
            overrides,
            v_overrides,
            fpcr_override,
            expect,
            line: i + 1,
        });
    }
    Ok(out)
}

/// The vectors shipped in `tests/a64/vectors.txt`.
pub fn shipped_vectors() -> Vec<Vector> {
    parse_vectors(include_str!("../../../tests/a64/vectors.txt")).expect("tests/a64/vectors.txt parses")
}

/// Computes the [`Expect`] for a final state, given the input it started from.
#[allow(
    clippy::too_many_arguments,
    reason = "diff needs input, all architectural outputs, and memory snapshot"
)]
pub fn diff(
    input: &Input,
    regs: &[u64; 32],
    pc: u64,
    nzcv: u8,
    vregs: &[[u64; 2]; 32],
    fpcr: u32,
    fpsr: u32,
    mem: &[u8],
) -> Expect {
    let regs_changed = (0..32)
        .filter(|&i| regs[i] != input.regs[i])
        .map(|i| (i, regs[i]))
        .collect();
    let vregs_changed = (0..32)
        .filter(|&i| vregs[i] != input.vregs[i])
        .map(|i| (i, vregs[i]))
        .collect();
    let fpcr_changed = (fpcr != input.fpcr).then_some(fpcr);
    let fpsr_changed = (fpsr != input.fpsr).then_some(fpsr);
    let mut mem_changed: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut i = 0;
    while i < mem.len() {
        if mem[i] == input.mem[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i < mem.len() && mem[i] != input.mem[i] {
            i += 1;
        }
        mem_changed.push((DATA_BASE + start as u64, mem[start..i].to_vec()));
    }
    Expect {
        pc,
        nzcv,
        regs: regs_changed,
        vregs: vregs_changed,
        fpcr: fpcr_changed,
        fpsr: fpsr_changed,
        mem: mem_changed,
    }
}

/// The memory a vector runs against: the code page (all `BRK #0` except the instruction at [`SLOT`]) and the
/// data buffer. Code is read-only.
#[derive(Clone, Debug)]
pub struct VecMemory {
    pub code: Vec<u8>,
    pub data: Vec<u8>,
}

impl VecMemory {
    pub fn new(insn: u32, data: Vec<u8>) -> VecMemory {
        let mut code: Vec<u8> = BRK
            .to_le_bytes()
            .iter()
            .copied()
            .cycle()
            .take(CODE_SIZE as usize)
            .collect();
        let slot = (SLOT - CODE_BASE) as usize;
        code[slot..slot + 4].copy_from_slice(&insn.to_le_bytes());
        VecMemory { code, data }
    }

    /// The instruction word at `pc`, if it is in the code page.
    pub fn fetch(&self, pc: u64) -> Option<u32> {
        let off = pc.checked_sub(CODE_BASE)? as usize;
        let bytes = self.code.get(off..off + 4)?;
        Some(u32::from_le_bytes(bytes.try_into().ok()?))
    }

    fn range(&self, addr: u64, len: usize) -> Option<(bool, usize)> {
        let end = addr.checked_add(len as u64)?;
        if addr >= DATA_BASE && end <= DATA_BASE + DATA_SIZE {
            Some((true, (addr - DATA_BASE) as usize))
        } else if addr >= CODE_BASE && end <= CODE_BASE + CODE_SIZE {
            Some((false, (addr - CODE_BASE) as usize))
        } else {
            None
        }
    }
}

impl Memory for VecMemory {
    fn read(&mut self, addr: u64, buf: &mut [u8]) -> Result<(), Fault> {
        let fault = Fault {
            addr,
            size: buf.len() as u32,
            write: false,
        };
        let (data, off) = self.range(addr, buf.len()).ok_or(fault)?;
        let src = if data { &self.data } else { &self.code };
        buf.copy_from_slice(&src[off..off + buf.len()]);
        Ok(())
    }

    fn write(&mut self, addr: u64, bytes: &[u8]) -> Result<(), Fault> {
        let fault = Fault {
            addr,
            size: bytes.len() as u32,
            write: true,
        };
        match self.range(addr, bytes.len()) {
            Some((true, off)) => {
                self.data[off..off + bytes.len()].copy_from_slice(bytes);
                Ok(())
            }
            _ => Err(fault),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_round_trips() {
        let v = Vector {
            asm: "str x0, [x1]".into(),
            insn: 0xf9000020,
            seed: 0x1234,
            overrides: vec![(1, DATA_MID), (31, DATA_MID + 16)],
            v_overrides: vec![(0, [1, 2])],
            fpcr_override: Some(0x0100_0000),
            expect: Expect {
                pc: SLOT + 4,
                nzcv: 6,
                regs: vec![(0, 7)],
                vregs: vec![(2, [3, 4])],
                fpcr: Some(0x0200_0000),
                fpsr: Some(0x10),
                mem: vec![(DATA_MID, vec![1, 2, 3])],
            },
            line: 0,
        };
        let text = format!("# {}\n{}\n", v.asm, format_vector(&v));
        let parsed = parse_vectors(&text).unwrap();
        assert_eq!(parsed, vec![Vector { line: 2, ..v }]);
    }

    #[test]
    fn seeds_are_deterministic() {
        assert_eq!(Input::from_seed(42), Input::from_seed(42));
        assert_ne!(Input::from_seed(42).regs, Input::from_seed(43).regs);
        assert_eq!(Input::from_seed(1).regs[31], DATA_MID);
    }
}
