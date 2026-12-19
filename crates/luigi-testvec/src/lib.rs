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
}

/// A vector's initial state.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Input {
    /// `X0`–`X30`, then `SP` at index 31.
    pub regs: [u64; 32],
    /// 4-bit NZCV (N = bit 3).
    pub nzcv: u8,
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
        let mut mem = vec![0u8; DATA_SIZE as usize];
        for chunk in mem.chunks_mut(8) {
            chunk.copy_from_slice(&rng.next_u64().to_le_bytes()[..chunk.len()]);
        }
        Input { regs, nzcv, mem }
    }

    pub fn guest_state(&self) -> GuestState {
        let mut s = GuestState {
            regs: self.regs,
            pc: SLOT,
            nzcv: 0,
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

fn hex(s: &str) -> Result<u64, String> {
    u64::from_str_radix(s.trim_start_matches("0x"), 16).map_err(|_| format!("bad hex `{s}`"))
}

/// Formats a vector as one line (without the `# asm` comment line).
pub fn format_vector(v: &Vector) -> String {
    let mut s = format!("v {:08x} seed={:x}", v.insn, v.seed);
    for &(r, val) in &v.overrides {
        let _ = write!(s, " {}={val:x}", reg_name(r));
    }
    let _ = write!(s, " ; pc={:x} nzcv={:x}", v.expect.pc, v.expect.nzcv);
    for &(r, val) in &v.expect.regs {
        let _ = write!(s, " {}={val:x}", reg_name(r));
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
        for w in words {
            let (k, val) = w.split_once('=').ok_or_else(|| err(format!("bad field `{w}`")))?;
            let val = hex(val).map_err(err)?;
            if k == "seed" {
                seed = Some(val);
            } else {
                overrides.push((
                    parse_reg_name(k).ok_or_else(|| err(format!("bad register `{k}`")))?,
                    val,
                ));
            }
        }
        let mut expect = Expect::default();
        for w in output.split_whitespace() {
            let (k, val) = w.split_once('=').ok_or_else(|| err(format!("bad field `{w}`")))?;
            match k {
                "pc" => expect.pc = hex(val).map_err(err)?,
                "nzcv" => expect.nzcv = hex(val).map_err(err)? as u8,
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
pub fn diff(input: &Input, regs: &[u64; 32], pc: u64, nzcv: u8, mem: &[u8]) -> Expect {
    let regs_changed = (0..32)
        .filter(|&i| regs[i] != input.regs[i])
        .map(|i| (i, regs[i]))
        .collect();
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
            expect: Expect {
                pc: SLOT + 4,
                nzcv: 6,
                regs: vec![(0, 7)],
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
