//! Precise exceptions in the middle of a translated block: a randomized differential test.
//!
//! The architecture requires that a Data Abort sees the registers, flags and memory of every instruction before the
//! faulting one, and nothing of the instructions from it on. Random sequences with an access that faults somewhere in
//! them run in two machines inside KVM: the *oracle* translates every instruction as a block of its own without
//! optimization, so its guest state is always written, and the *subject* translates whole regions with every
//! combination of `optimize` and `max_regs`. The exception vector is a `BRK` that stops the machine at once, and the
//! two final states must be equal.
//!
//! Where the architecture leaves state UNKNOWN after a fault (the destinations of a load pair or a 128-bit load that
//! faults part of the way through, and the bytes of a store that crosses into the faulting page), the comparison skips
//! it. A base register with writeback is compared: it must be unchanged.
//!
//! Environment:
//! - `LUIGI_PF_SEQUENCES`: sequences per thread (default [`DEFAULT_SEQUENCES`]).
//! - `LUIGI_PF_SEED`: run only this seed, under every configuration.
//!
//! The generator, encoder and shrinker are tested without KVM by running the sequences in the IR interpreter.

// The encoder takes one argument for each field of an instruction.
#![allow(clippy::too_many_arguments)]

use std::sync::atomic::{AtomicBool, Ordering};

use luigi_ir::{GuestState, PlainSysReg};
use luigi_mmu::proto::{PSTATE_DAIF_MASK, PSTATE_EL1H};
use luigi_testvec::Rng;
use luigi_testvec::watchdog::Watchdog;
use luigi_vmm::{DeviceHandler, Machine, MachineConfig, StopReason};

// ---------------------------------------------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------------------------------------------

const RAM_BASE: u64 = 0x4000_0000;
const RAM_SIZE: usize = 8 << 20;
const PAGE: u64 = 0x1000;

const VECTOR_PA: u64 = RAM_BASE;
const CODE_PA: u64 = RAM_BASE + 0x1_0000;
const TABLES_PA: u64 = RAM_BASE + 0x10_0000;
const DATA_PA: u64 = RAM_BASE + 0x20_0000;
/// Outside RAM.
const MMIO_PA: u64 = 0x0900_0000;

/// Data pages that are backed by RAM: 0–2 are read-write, 3 is unmapped, 4 is read-write, 5 is read-only.
const RAM_PAGES: u64 = 6;
const UNMAPPED_PAGE: u64 = 3;
const RO_PAGE: u64 = 5;
/// Device memory that is not RAM.
const MMIO_PAGE: u64 = 6;

/// Vectors and the trampolines, in the TTBR1 half.
const VECTOR_VA: u64 = 0xFFFF_0000_0000_0000;
/// The trampoline that empties the shadow tables first, and the one that does not.
const TRAMPOLINE_COLD: u64 = 0x800;
const TRAMPOLINE_WARM: u64 = 0x900;
const CODE_VA_EL1: u64 = 0xFFFF_0000_0001_0000;
const CODE_VA_EL0: u64 = 0x30_0000;
/// The three virtual addresses of the data pages.
const DATA_KERNEL: u64 = 0xFFFF_0000_0100_0000;
const DATA_LOW: u64 = 0x40_0000;
const DATA_HIGH: u64 = 0x0000_AAAA_0000_0000;
/// Bit 54 is set: invalid with and without Top Byte Ignore.
const INVALID_VA: u64 = 0x0040_0000_0000_0800;

/// `BRK` immediates.
const BRK_END: u32 = 0;
const BRK_VEC_SP0: u32 = 1;
const BRK_VEC_SPX: u32 = 2;
const BRK_VEC_EL0: u32 = 3;
const BRK_STRAY: u32 = 4;
const BRK_TAIL: u32 = 9;

const fn brk(imm: u32) -> u32 {
    0xD420_0000 | imm << 5
}

const TLBI_VMALLE1: u32 = 0xD508_871F;
const DSB_SY: u32 = 0xD503_3F9F;
const ISB: u32 = 0xD503_3FDF;
const ERET: u32 = 0xD69F_03E0;
const NOP: u32 = 0xD503_201F;

/// Base registers. No generated instruction writes them except as said.
const COMPUTED_A: u32 = 8; // good address, recomputed inside sequences
const COMPUTED_B: u32 = 9; // recomputed, and made a bad address in front of a faulting access
const INDEX: u32 = 10;
const NEG_INDEX: u32 = 11;
const B_GOOD: u32 = 20;
const B_UNMAPPED: u32 = 21;
const B_RO: u32 = 22;
const B_CROSS_UNMAPPED: u32 = 23;
const B_CROSS_RO: u32 = 24;
const B_INVALID: u32 = 25;
const B_MMIO: u32 = 26;
/// Across two mapped pages, and the target of writeback. In loops it is the pointer that runs into the fault.
const B_MOVING: u32 = 27;
const COUNTER: u32 = 28;
const SP: u32 = 31;
const ZR: u32 = 31;

// ---------------------------------------------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------------------------------------------

/// `ADD`/`SUB` (immediate).
fn add_imm(sf: u32, sub: u32, s: u32, shift12: u32, imm12: u32, rn: u32, rd: u32) -> u32 {
    0x1100_0000 | sf << 31 | sub << 30 | s << 29 | shift12 << 22 | (imm12 & 0xFFF) << 10 | rn << 5 | rd
}

/// `ADD`/`SUB` (shifted register).
fn add_reg(sf: u32, sub: u32, s: u32, shift: u32, rm: u32, imm6: u32, rn: u32, rd: u32) -> u32 {
    0x0B00_0000 | sf << 31 | sub << 30 | s << 29 | shift << 22 | rm << 16 | imm6 << 10 | rn << 5 | rd
}

/// `AND`/`ORR`/`EOR`/`ANDS` (shifted register); `not` gives `BIC`/`ORN`/`EON`/`BICS`.
fn logic_reg(sf: u32, opc: u32, shift: u32, not: u32, rm: u32, imm6: u32, rn: u32, rd: u32) -> u32 {
    0x0A00_0000 | sf << 31 | opc << 29 | shift << 22 | not << 21 | rm << 16 | imm6 << 10 | rn << 5 | rd
}

/// `MOVN` (0), `MOVZ` (2), `MOVK` (3).
fn mov_wide(sf: u32, opc: u32, hw: u32, imm16: u32, rd: u32) -> u32 {
    0x1280_0000 | sf << 31 | opc << 29 | hw << 21 | (imm16 & 0xFFFF) << 5 | rd
}

/// `ADC`/`SBC`.
fn adc(sf: u32, sub: u32, s: u32, rm: u32, rn: u32, rd: u32) -> u32 {
    0x1A00_0000 | sf << 31 | sub << 30 | s << 29 | rm << 16 | rn << 5 | rd
}

/// `CCMN` (`sub` 0) and `CCMP`, with a register or a 5-bit immediate.
fn ccmp(sf: u32, sub: u32, imm: u32, rm: u32, cond: u32, rn: u32, nzcv: u32) -> u32 {
    0x3A40_0000 | sf << 31 | sub << 30 | rm << 16 | cond << 12 | imm << 11 | rn << 5 | nzcv
}

/// `CSEL`, `CSINC`, `CSINV`, `CSNEG`.
fn csel(sf: u32, op: u32, o2: u32, rm: u32, cond: u32, rn: u32, rd: u32) -> u32 {
    0x1A80_0000 | sf << 31 | op << 30 | rm << 16 | cond << 12 | o2 << 10 | rn << 5 | rd
}

/// `SBFM` (0), `BFM` (1), `UBFM` (2).
fn bfm(sf: u32, opc: u32, immr: u32, imms: u32, rn: u32, rd: u32) -> u32 {
    0x1300_0000 | sf << 31 | opc << 29 | sf << 22 | immr << 16 | imms << 10 | rn << 5 | rd
}

/// `MADD`/`MSUB`.
fn madd(sf: u32, sub: u32, rm: u32, ra: u32, rn: u32, rd: u32) -> u32 {
    0x1B00_0000 | sf << 31 | rm << 16 | sub << 15 | ra << 10 | rn << 5 | rd
}

/// `RBIT` (opcode 0) and `CLZ` (4).
fn one_source(sf: u32, opcode: u32, rn: u32, rd: u32) -> u32 {
    0x5AC0_0000 | sf << 31 | opcode << 10 | rn << 5 | rd
}

/// Loads and stores with a scaled unsigned offset. `opc`: 0 store, 1 load, 2 signed load to X, 3 signed load to W.
fn ls_scaled(size: u32, v: u32, opc: u32, imm12: u32, rn: u32, rt: u32) -> u32 {
    0x3900_0000 | size << 30 | v << 26 | opc << 22 | imm12 << 10 | rn << 5 | rt
}

/// `mode`: 0 unscaled (`LDUR`), 1 post-index, 3 pre-index.
fn ls_imm9(size: u32, v: u32, opc: u32, imm9: i32, mode: u32, rn: u32, rt: u32) -> u32 {
    0x3800_0000 | size << 30 | v << 26 | opc << 22 | (imm9 as u32 & 0x1FF) << 12 | mode << 10 | rn << 5 | rt
}

/// Register offset. `option`: 3 `LSL`, 6 `SXTW`.
fn ls_reg(size: u32, v: u32, opc: u32, rm: u32, option: u32, s: u32, rn: u32, rt: u32) -> u32 {
    0x3820_0800 | size << 30 | v << 26 | opc << 22 | rm << 16 | option << 13 | s << 12 | rn << 5 | rt
}

/// Load and store pair. `opc`: GPR 0 = W, 1 = `LDPSW`, 2 = X; SIMD 2 = Q. `mode`: 1 post, 2 offset, 3 pre.
fn ls_pair(opc: u32, v: u32, mode: u32, load: u32, imm7: i32, rt2: u32, rn: u32, rt: u32) -> u32 {
    0x2800_0000 | opc << 30 | v << 26 | mode << 23 | load << 22 | (imm7 as u32 & 0x7F) << 15 | rt2 << 10 | rn << 5 | rt
}

fn ldxr(size: u32, rn: u32, rt: u32) -> u32 {
    0x085F_7C00 | size << 30 | rn << 5 | rt
}

fn stxr(size: u32, rs: u32, rn: u32, rt: u32) -> u32 {
    0x0800_7C00 | size << 30 | rs << 16 | rn << 5 | rt
}

/// `LDADD` (`swp` 0) and `SWP`, with acquire and release bits.
fn lse(size: u32, a: u32, r: u32, swp: u32, rs: u32, rn: u32, rt: u32) -> u32 {
    0x3820_0000 | size << 30 | a << 23 | r << 22 | rs << 16 | swp << 15 | rn << 5 | rt
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Br {
    Cond(u32),
    Cbz { nonzero: u32, sf: u32, rt: u32 },
    Tbz { nonzero: u32, bit: u32, rt: u32 },
}

impl Br {
    /// The branch, `offset` instructions forward or backward.
    fn encode(self, offset: i64) -> u32 {
        let imm19 = (offset as u32 & 0x7_FFFF) << 5;
        match self {
            Br::Cond(cond) => 0x5400_0000 | imm19 | cond,
            Br::Cbz { nonzero, sf, rt } => 0x3400_0000 | sf << 31 | nonzero << 24 | imm19 | rt,
            Br::Tbz { nonzero, bit, rt } => {
                0x3600_0000 | (bit >> 5) << 31 | nonzero << 24 | (bit & 31) << 19 | (offset as u32 & 0x3FFF) << 5 | rt
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Programs
// ---------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum Item {
    Op(u32),
    /// An access that the generator expects to fault.
    Bad(u32, Class),
    /// Forward over `skip` items, or to the tail.
    Branch {
        br: Br,
        skip: Option<u32>,
    },
}

/// Why the generator expects an access to fault.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    Unmapped,
    ReadOnly,
    Crossing,
    Invalid,
    /// An atomic on a device, an unaligned access to a device, or an unaligned atomic. The interpreter that checks
    /// the generator cannot see these.
    DeviceOrAlignment,
    /// The pointer of a loop, which faults after some iterations.
    Pointer,
}

#[derive(Clone, Debug)]
struct Program {
    /// The straight part, which ends in `BRK #0`.
    body: Vec<Item>,
    /// Code after that `BRK`, reached by branches, which ends in `BRK #9`.
    tail: Vec<Item>,
    /// `Some(start)`: `SUBS X28, X28, #1; B.NE body[start]` follows the body.
    loop_start: Option<usize>,
}

impl Program {
    /// The words, and the index of the `BRK #0`.
    fn assemble(&self) -> (Vec<u32>, usize) {
        let n = self.body.len();
        let end = n + if self.loop_start.is_some() { 2 } else { 0 };
        let tail = end + 1;
        let mut words = Vec::with_capacity(tail + self.tail.len() + 1);
        for (i, item) in self.body.iter().enumerate() {
            words.push(match *item {
                Item::Op(w) | Item::Bad(w, _) => w,
                Item::Branch { br, skip } => {
                    // The last item of a loop body moves its pointer: branches inside the body do not skip it.
                    let limit = if self.loop_start.is_some() && i + 1 < n {
                        n - 1
                    } else {
                        n
                    };
                    let target = match skip {
                        Some(skip) => (i + 1 + skip as usize).min(limit),
                        None => tail,
                    };
                    br.encode(target as i64 - i as i64)
                }
            });
        }
        if let Some(start) = self.loop_start {
            words.push(add_imm(1, 1, 1, 0, 1, COUNTER, COUNTER));
            words.push(Br::Cond(1).encode(start as i64 - (n + 1) as i64));
        }
        words.push(brk(BRK_END));
        for (i, item) in self.tail.iter().enumerate() {
            words.push(match *item {
                Item::Op(w) | Item::Bad(w, _) => w,
                Item::Branch { br, skip } => {
                    let skip = skip.unwrap_or(1) as usize;
                    br.encode((1 + skip).min(self.tail.len() - i) as i64)
                }
            });
        }
        words.push(brk(BRK_TAIL));
        (words, end)
    }

    fn len(&self) -> usize {
        self.body.len() + self.tail.len()
    }

    /// Without the items `from..from + count`, numbered over the body and then the tail.
    fn without(&self, from: usize, count: usize) -> Program {
        let mut p = self.clone();
        let n = self.body.len();
        for i in (from..(from + count).min(self.len())).rev() {
            if i < n {
                p.body.remove(i);
                if let Some(start) = &mut p.loop_start
                    && i < *start
                {
                    *start -= 1;
                }
            } else {
                p.tail.remove(i - n);
            }
        }
        p
    }
}

/// Drops chunks of items, of decreasing size, while `fails` still holds.
fn shrink(mut program: Program, mut fails: impl FnMut(&Program) -> bool) -> Program {
    let mut chunk = program.len().div_ceil(2).max(1);
    loop {
        let mut i = 0;
        let mut progress = false;
        while i < program.len() {
            let candidate = program.without(i, chunk);
            if fails(&candidate) {
                program = candidate;
                progress = true;
            } else {
                i += chunk;
            }
        }
        if chunk > 1 {
            chunk /= 2;
        } else if !progress {
            return program;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum View {
    El1High,
    El1Low,
    El1Mixed,
    El0High,
    El0Low,
    El0Mixed,
}

impl View {
    fn el0(self) -> bool {
        matches!(self, View::El0High | View::El0Low | View::El0Mixed)
    }

    fn code_va(self) -> u64 {
        if self.el0() { CODE_VA_EL0 } else { CODE_VA_EL1 }
    }

    /// A virtual address of the first data page. Mixed views pick one of two for every base register.
    fn data_va(self, rng: &mut Rng) -> u64 {
        let pick = rng.below(2) == 0;
        match self {
            View::El1High => DATA_KERNEL,
            View::El1Low => DATA_LOW,
            View::El1Mixed if pick => DATA_KERNEL,
            View::El1Mixed => DATA_LOW,
            View::El0High => DATA_HIGH,
            View::El0Low => DATA_LOW,
            View::El0Mixed if pick => DATA_HIGH,
            View::El0Mixed => DATA_LOW,
        }
    }
}

/// The page of a data address, and the offset from the first page.
fn data_offset(va: u64) -> Option<u64> {
    [DATA_KERNEL, DATA_LOW, DATA_HIGH]
        .iter()
        .filter_map(|base| va.checked_sub(*base))
        .find(|off| *off < (MMIO_PAGE + 1) * PAGE)
}

#[derive(Clone, Debug)]
struct Case {
    seed: u64,
    view: View,
    /// Empty the shadow tables first.
    cold: bool,
    regs: [u64; 32],
    nzcv: u64,
    vregs: [[u64; 2]; 32],
    program: Program,
}

// ---------------------------------------------------------------------------------------------------------------
// Generator
// ---------------------------------------------------------------------------------------------------------------

struct Gen {
    rng: Rng,
    looping: bool,
    /// One access size for all exclusives of a sequence, so that `STXR` can succeed.
    excl_size: u32,
}

impl Gen {
    fn below(&mut self, n: u32) -> u32 {
        self.rng.below(n as u64) as u32
    }

    fn chance(&mut self, percent: u32) -> bool {
        self.below(100) < percent
    }

    /// A data register: mostly `X0`–`X7`, rarely others, sometimes `XZR`.
    fn reg(&mut self) -> u32 {
        match self.below(100) {
            0..=85 => self.below(8),
            86..=95 => [12, 13, 14, 15, 16, 17, 18, 19, 29, 30][self.below(10) as usize],
            _ => ZR,
        }
    }

    /// A data register that is not `XZR` (register 31 means `SP` in some forms).
    fn gpr(&mut self) -> u32 {
        loop {
            let r = self.reg();
            if r != ZR {
                return r;
            }
        }
    }

    fn two_regs(&mut self) -> (u32, u32) {
        let a = self.gpr();
        loop {
            let b = self.gpr();
            if a != b {
                return (a, b);
            }
        }
    }

    fn vreg(&mut self) -> u32 {
        self.below(4)
    }

    fn alu(&mut self) -> u32 {
        let sf = self.below(2);
        let width = 32 << sf;
        match self.below(12) {
            0 | 1 => {
                let s = self.below(2);
                let imm = match self.below(3) {
                    0 => 0,
                    1 => self.below(16),
                    _ => self.below(4096),
                };
                let rd = if s == 1 { self.reg() } else { self.gpr() };
                let shift = u32::from(self.chance(10));
                add_imm(sf, self.below(2), s, shift, imm, self.gpr(), rd)
            }
            2 | 3 => {
                let amount = if self.chance(60) { 0 } else { self.below(width) };
                add_reg(
                    sf,
                    self.below(2),
                    self.below(2),
                    self.below(3),
                    self.reg(),
                    amount,
                    self.reg(),
                    self.reg(),
                )
            }
            4 => {
                let amount = if self.chance(60) { 0 } else { self.below(width) };
                let opc = self.below(4);
                logic_reg(
                    sf,
                    opc,
                    self.below(4),
                    self.below(2),
                    self.reg(),
                    amount,
                    self.reg(),
                    self.reg(),
                )
            }
            5 => {
                let opc = [0, 2, 3][self.below(3) as usize];
                let imm = self.rng.edge_value() as u32;
                mov_wide(sf, opc, self.below(width / 16), imm, self.reg())
            }
            6 => adc(sf, self.below(2), self.below(2), self.reg(), self.reg(), self.reg()),
            7 => {
                let imm = self.below(2);
                let rm = if imm == 1 { self.below(32) } else { self.reg() };
                ccmp(sf, self.below(2), imm, rm, self.below(15), self.reg(), self.below(16))
            }
            8 => csel(
                sf,
                self.below(2),
                self.below(2),
                self.reg(),
                self.below(15),
                self.reg(),
                self.reg(),
            ),
            9 => {
                let opc = self.below(3);
                bfm(sf, opc, self.below(width), self.below(width), self.reg(), self.reg())
            }
            10 => madd(sf, self.below(2), self.reg(), self.reg(), self.reg(), self.reg()),
            _ => {
                let opcode = if self.chance(50) { 0 } else { 4 };
                one_source(sf, opcode, self.reg(), self.reg())
            }
        }
    }

    fn fp_simd(&mut self) -> u32 {
        let (a, b, d) = (self.vreg(), self.vreg(), self.vreg());
        let double = self.below(2) << 22;
        match self.below(7) {
            // FCMP / FCMPE, also with zero, which has no second register.
            0 => {
                let zero = self.below(2);
                0x1E20_2000 | double | (b * (1 - zero)) << 16 | a << 5 | self.below(2) << 4 | zero << 3
            }
            // FCSEL
            1 => 0x1E20_0C00 | double | b << 16 | self.below(15) << 12 | a << 5 | d,
            // FADD
            2 => 0x1E20_2800 | double | b << 16 | a << 5 | d,
            // FMOV Dd, Xn
            3 => 0x9E67_0000 | self.reg() << 5 | d,
            // FMOV Xd, Dn
            4 => 0x9E66_0000 | a << 5 | self.reg(),
            // ADD Vd.<T>, Vn.<T>, Vm.<T>
            5 => 0x4E20_8400 | self.below(4) << 22 | b << 16 | a << 5 | d,
            // EOR Vd.16B
            _ => 0x6E20_1C00 | b << 16 | a << 5 | d,
        }
    }

    fn branch(&mut self) -> Item {
        let br = match self.below(3) {
            0 => Br::Cond(self.below(14)),
            1 => Br::Cbz {
                nonzero: self.below(2),
                sf: self.below(2),
                rt: self.reg(),
            },
            _ => Br::Tbz {
                nonzero: self.below(2),
                bit: self.below(64),
                rt: self.reg(),
            },
        };
        let skip = (!self.chance(12)).then(|| 1 + self.below(4));
        Item::Branch { br, skip }
    }

    /// The size and `opc` of a general-purpose load or store.
    fn size_opc(&mut self, load: Option<bool>) -> (u32, u32) {
        let size = self.below(4);
        let load = load.unwrap_or_else(|| self.chance(55));
        let opc = match (load, size) {
            (false, _) => 0,
            (true, 3) => 1,
            (true, 2) => 1 + self.below(2),
            (true, _) => 1 + self.below(3),
        };
        (size, opc)
    }

    /// An `opc` for a pair: GPR W, X or `LDPSW`.
    fn pair_opc(&mut self, load: u32) -> u32 {
        if load == 1 { self.below(3) } else { 2 * self.below(2) }
    }

    /// A load or store (`load` restricts which) without writeback, atomicity or alignment requirements, at an offset
    /// that is a multiple of its size.
    fn plain_access(&mut self, rn: u32, load: Option<bool>) -> u32 {
        match self.below(10) {
            0..=4 => {
                let (size, opc) = self.size_opc(load);
                ls_scaled(size, 0, opc, self.below(16), rn, self.reg())
            }
            5 | 6 => {
                let is_load = u32::from(load.unwrap_or_else(|| self.chance(55)));
                let opc = self.pair_opc(is_load);
                let (rt, rt2) = self.two_regs();
                ls_pair(opc, 0, 2, is_load, self.below(16) as i32 - 8, rt2, rn, rt)
            }
            7 => {
                let is_load = u32::from(load.unwrap_or_else(|| self.chance(55)));
                ls_scaled(0, 1, 2 + is_load, self.below(8), rn, self.vreg())
            }
            _ => {
                let (size, opc) = self.size_opc(load);
                let s = self.below(2);
                let (rm, option) = if self.chance(70) { (INDEX, 3) } else { (NEG_INDEX, 6) };
                ls_reg(size, 0, opc, rm, option, s, rn, self.reg())
            }
        }
    }

    fn unscaled_access(&mut self, rn: u32, load: Option<bool>) -> u32 {
        let (size, opc) = self.size_opc(load);
        ls_imm9(size, 0, opc, self.below(128) as i32 - 64, 0, rn, self.reg())
    }

    fn writeback_access(&mut self, rn: u32, load: Option<bool>) -> u32 {
        // Multiples of 16 keep `SP` aligned.
        let step = 16 * (self.below(7) as i32 - 3);
        let mode = if self.chance(50) { 1 } else { 3 };
        match self.below(4) {
            0 => {
                let is_load = u32::from(load.unwrap_or_else(|| self.chance(55)));
                let opc = self.pair_opc(is_load);
                let (rt, rt2) = self.two_regs();
                let scale = if opc == 2 { 8 } else { 4 };
                ls_pair(opc, 0, mode, is_load, step / scale, rt2, rn, rt)
            }
            _ => {
                let (size, opc) = self.size_opc(load);
                ls_imm9(size, 0, opc, step, mode, rn, self.reg())
            }
        }
    }

    /// `SWP`, `LDADD`, `LDXR` or `STXR`. `store_only` leaves out the exclusives: `STXR` need not access memory.
    fn atomic(&mut self, rn: u32, store_only: bool) -> u32 {
        match self.below(if store_only { 2 } else { 4 }) {
            0 => {
                let size = self.below(4);
                let (a, r) = (self.below(2), self.below(2));
                lse(size, a, r, 1, self.reg(), rn, self.reg())
            }
            1 => {
                let size = self.below(4);
                let (a, r) = (self.below(2), self.below(2));
                lse(size, a, r, 0, self.reg(), rn, self.reg())
            }
            2 => ldxr(self.excl_size, rn, self.reg()),
            _ => {
                let (rs, rt) = self.two_regs();
                stxr(self.excl_size, rs, rn, rt)
            }
        }
    }

    /// An access that succeeds.
    fn good_access(&mut self) -> u32 {
        match self.below(100) {
            0..=34 => {
                let base = [B_GOOD, COMPUTED_A, COMPUTED_B, SP][self.below(4) as usize];
                self.plain_access(base, None)
            }
            35..=44 => {
                let base = [B_GOOD, COMPUTED_A, SP][self.below(3) as usize];
                self.unscaled_access(base, None)
            }
            45..=56 => {
                // Over two mapped pages: the slow path completes it and the block goes on.
                if self.looping {
                    self.plain_access(B_GOOD, None)
                } else {
                    self.unscaled_access(B_MOVING, None)
                }
            }
            57..=68 => {
                if self.looping {
                    self.plain_access(SP, None)
                } else {
                    let base = if self.chance(60) { B_MOVING } else { SP };
                    self.writeback_access(base, None)
                }
            }
            69..=82 => {
                // A device: aligned accesses only.
                match self.below(4) {
                    0 => {
                        let is_load = self.below(2);
                        let opc = self.pair_opc(is_load);
                        let (rt, rt2) = self.two_regs();
                        ls_pair(opc, 0, 2, is_load, self.below(8) as i32, rt2, B_MMIO, rt)
                    }
                    _ => {
                        let (size, opc) = self.size_opc(None);
                        ls_scaled(size, 0, opc, self.below(16), B_MMIO, self.reg())
                    }
                }
            }
            83..=89 => self.plain_access(B_RO, Some(true)),
            _ => {
                let base = if self.chance(70) { B_GOOD } else { COMPUTED_A };
                self.atomic(base, false)
            }
        }
    }

    /// Recomputes one of the computed address registers with a good address.
    fn compute(&mut self) -> u32 {
        let rd = if self.chance(50) { COMPUTED_A } else { COMPUTED_B };
        if self.chance(50) {
            add_imm(1, 0, 0, 0, 8 * self.below(64), B_GOOD, rd)
        } else {
            add_reg(1, 0, 0, 0, INDEX, self.below(2), B_GOOD, rd)
        }
    }

    /// Any access through `rn`, which faults whatever its form is.
    fn any_access(&mut self, rn: u32, writeback: bool) -> u32 {
        match self.below(8) {
            0..=2 => self.plain_access(rn, None),
            3 => self.unscaled_access(rn, None),
            4 | 5 if writeback => self.writeback_access(rn, None),
            _ => self.atomic(rn, true),
        }
    }

    /// An access that faults, possibly after the computation of its address.
    fn bad_access(&mut self) -> Vec<Item> {
        let mut out = Vec::new();
        let kind = self.below(100);
        // The computed address is the base register plus zero.
        let computed = self.chance(30);
        let base = |out: &mut Vec<Item>, rn: u32| {
            if computed {
                out.push(Item::Op(add_imm(1, 0, 0, 0, 0, rn, COMPUTED_B)));
                COMPUTED_B
            } else {
                rn
            }
        };
        let (word, class) = match kind {
            0..=19 => {
                let rn = base(&mut out, B_UNMAPPED);
                (self.any_access(rn, !computed), Class::Unmapped)
            }
            20..=39 => {
                let rn = base(&mut out, B_RO);
                let word = match self.below(8) {
                    0..=2 => self.plain_access(rn, Some(false)),
                    3 => self.unscaled_access(rn, Some(false)),
                    4 | 5 if !computed => self.writeback_access(rn, Some(false)),
                    _ => self.atomic(rn, true),
                };
                (word, Class::ReadOnly)
            }
            40..=59 => (self.crossing_access(), Class::Crossing),
            60..=74 => {
                let rn = base(&mut out, B_INVALID);
                (self.any_access(rn, !computed), Class::Invalid)
            }
            75..=89 => {
                let rn = base(&mut out, B_MMIO);
                let word = if self.chance(60) {
                    self.atomic(rn, true)
                } else {
                    // An unaligned access to Device memory.
                    let (size, opc) = self.size_opc(None);
                    ls_imm9(
                        size.max(1),
                        0,
                        opc.min(1),
                        1 + 2 * self.below(8) as i32,
                        0,
                        rn,
                        self.reg(),
                    )
                };
                (word, Class::DeviceOrAlignment)
            }
            _ => {
                out.push(Item::Op(add_imm(1, 0, 0, 0, 1 + 2 * self.below(4), B_GOOD, COMPUTED_B)));
                let size = 1 + self.below(3);
                let word = if self.chance(50) {
                    lse(size, 0, 0, self.below(2), self.reg(), COMPUTED_B, self.reg())
                } else {
                    ldxr(size, COMPUTED_B, self.reg())
                };
                (word, Class::DeviceOrAlignment)
            }
        };
        out.push(Item::Bad(word, class));
        out
    }

    /// An access that starts in a good page and ends in one that faults. `X23` and `X24` point at the boundaries.
    fn crossing_access(&mut self) -> u32 {
        // A load from read-only memory succeeds, so only stores cross into it.
        let into_ro = self.chance(35);
        let rn = if into_ro { B_CROSS_RO } else { B_CROSS_UNMAPPED };
        let load = if into_ro { Some(false) } else { None };
        match self.below(6) {
            0..=2 => {
                let (size, opc) = self.size_opc(load);
                let size = size.max(1);
                let opc = if size == 3 { opc.min(1) } else { opc.min(2) };
                let back = 1 + self.below((1 << size) - 1) as i32;
                let mode = if self.chance(30) { 3 } else { 0 };
                ls_imm9(size, 0, opc, -back, mode, rn, self.reg())
            }
            3 | 4 => {
                // The second element is the first one past the boundary.
                let is_load = if into_ro { 0 } else { self.below(2) };
                let opc = self.pair_opc(is_load);
                let (rt, rt2) = self.two_regs();
                let mode = if self.chance(30) { 3 } else { 2 };
                ls_pair(opc, 0, mode, is_load, -1, rt2, rn, rt)
            }
            _ => {
                let is_load = if into_ro { 0 } else { self.below(2) };
                ls_imm9(0, 1, 2 + is_load, -8, 0, rn, self.vreg())
            }
        }
    }

    fn any_item(&mut self) -> Item {
        match self.below(100) {
            0..=44 => Item::Op(self.alu()),
            45..=74 => Item::Op(self.good_access()),
            75..=85 => self.branch(),
            86..=90 => Item::Op(self.compute()),
            _ => Item::Op(self.fp_simd()),
        }
    }

    fn straight_program(&mut self) -> Program {
        let len = 6 + self.below(46);
        // Uniform over the sequence, so that every amount of state can be pending at the fault.
        let fault_at = self.chance(85).then(|| self.below(len));
        let mut body = Vec::new();
        for i in 0..len {
            if fault_at == Some(i) {
                body.extend(self.bad_access());
            } else {
                body.push(self.any_item());
            }
        }
        // Code that branches leave to.
        let mut tail: Vec<Item> = (0..2 + self.below(4)).map(|_| Item::Op(self.alu())).collect();
        if self.chance(50) {
            let at = self.below(tail.len() as u32) as usize;
            tail.splice(at..at, self.bad_access());
        }
        Program {
            body,
            tail,
            loop_start: None,
        }
    }

    /// A loop whose pointer runs from a good page into a faulting one. Also returns the start of the pointer and the
    /// loop count.
    fn loop_program(&mut self) -> (Program, u64, u64) {
        self.looping = true;
        let mut body: Vec<Item> = (0..self.below(5)).map(|_| Item::Op(self.alu())).collect();
        let start = body.len();
        for _ in 0..2 + self.below(9) {
            body.push(self.any_item());
        }
        let into_ro = self.chance(30);
        let step = 16 * (1 + self.below(4)) as i32;
        let mode = if self.chance(60) { 1 } else { 3 };
        let load = !into_ro && self.chance(60);
        let pointer = match self.below(4) {
            0 => {
                let (rt, rt2) = self.two_regs();
                ls_pair(2, 0, mode, u32::from(load), step / 8, rt2, B_MOVING, rt)
            }
            1 => ls_imm9(0, 1, 2 + u32::from(load), step, mode, B_MOVING, self.vreg()),
            _ => {
                let (size, opc) = self.size_opc(Some(load));
                ls_imm9(size, 0, opc, step, mode, B_MOVING, self.reg())
            }
        };
        body.push(Item::Bad(pointer, Class::Pointer));
        let tail = (0..2).map(|_| Item::Op(self.alu())).collect();
        let iterations = 3 + self.below(18) as u64;
        let boundary = if into_ro { RO_PAGE } else { UNMAPPED_PAGE } * PAGE;
        let from = boundary - iterations * step as u64 - 4 * self.below(4) as u64;
        let program = Program {
            body,
            tail,
            loop_start: Some(start),
        };
        (program, from, iterations + 8)
    }
}

fn generate(seed: u64) -> Case {
    let mut g = Gen {
        rng: Rng(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 0x6C75_6967_6921),
        looping: false,
        excl_size: 0,
    };
    g.excl_size = g.below(4);
    let view = [
        View::El1High,
        View::El1High,
        View::El1Low,
        View::El1Mixed,
        View::El0High,
        View::El0High,
        View::El0Low,
        View::El0Mixed,
    ][g.below(8) as usize];
    let cold = g.chance(70);
    let mut regs = [0u64; 32];
    for r in &mut regs {
        *r = g.rng.edge_value();
    }
    let looping = seed % 5 == 4;
    let (program, pointer, count) = if looping {
        let (program, from, count) = g.loop_program();
        (program, Some(from), count)
    } else {
        (g.straight_program(), None, 0)
    };
    let mut data = |off: u64| view.data_va(&mut g.rng) + off;
    regs[B_GOOD as usize] = data(PAGE + 0x400);
    regs[B_UNMAPPED as usize] = data(UNMAPPED_PAGE * PAGE + 0x800);
    regs[B_RO as usize] = data(RO_PAGE * PAGE + 0x400);
    regs[B_CROSS_UNMAPPED as usize] = data(UNMAPPED_PAGE * PAGE);
    regs[B_CROSS_RO as usize] = data(RO_PAGE * PAGE);
    regs[B_MMIO as usize] = data(MMIO_PAGE * PAGE + 0x100);
    regs[B_MOVING as usize] = data(pointer.unwrap_or(PAGE));
    regs[SP as usize] = data(PAGE + 0x800);
    regs[B_INVALID as usize] = INVALID_VA;
    regs[COMPUTED_A as usize] = regs[B_GOOD as usize];
    regs[COMPUTED_B as usize] = regs[B_GOOD as usize];
    regs[INDEX as usize] = 8 * g.rng.below(32);
    // `SXTW` must ignore the upper half.
    regs[NEG_INDEX as usize] = 0x1234_5678_FFFF_FFF0;
    if looping {
        regs[COUNTER as usize] = count;
    }
    let mut vregs = [[0u64; 2]; 32];
    for v in &mut vregs {
        *v = [g.rng.fp_edge_u64(), g.rng.fp_edge_u64()];
    }
    let nzcv = g.rng.below(16) << 28;
    Case {
        seed,
        view,
        cold,
        regs,
        nzcv,
        vregs,
        program,
    }
}

fn initial_data() -> Vec<u8> {
    let mut rng = Rng(0xDA7A);
    (0..RAM_PAGES * PAGE / 8)
        .flat_map(|_| rng.edge_value().to_le_bytes())
        .collect()
}

/// What a read of the device gives.
fn mmio_value(pa: u64, size: u8) -> u64 {
    let v = Rng(pa ^ (u64::from(size) << 56)).next_u64();
    if size < 8 { v & ((1 << (8 * size)) - 1) } else { v }
}

// ---------------------------------------------------------------------------------------------------------------
// Machines
// ---------------------------------------------------------------------------------------------------------------

#[derive(Default)]
struct Device {
    /// `(address, size, is_write, value)`.
    log: Vec<(u64, u8, bool, u64)>,
}

impl DeviceHandler for Device {
    fn mmio_read(&mut self, pa: u64, size: u8) -> u64 {
        let value = mmio_value(pa, size);
        self.log.push((pa, size, false, value));
        value
    }

    fn mmio_write(&mut self, pa: u64, size: u8, val: u64) {
        self.log.push((pa, size, true, val));
    }
}

#[derive(Clone, Copy)]
struct Config {
    max_insns: usize,
    optimize: bool,
    max_regs: usize,
}

impl std::fmt::Display for Config {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "max_insns {} optimize {} max_regs {}",
            self.max_insns, self.optimize, self.max_regs
        )
    }
}

/// Descriptor bits of a level 3 page.
fn page_bits(attr: u64, ap: u64, ng: u64, pxn: u64, uxn: u64) -> u64 {
    // AF, Inner Shareable.
    0b11 | attr << 2 | ap << 6 | 0b11 << 8 | 1 << 10 | ng << 11 | pxn << 53 | uxn << 54
}

/// Maps the page at `va` in the tree at `root`, taking new tables from `next`.
fn map(vm: &mut Machine, next: &mut u64, root: u64, va: u64, pa: u64, bits: u64) {
    let mut table = root;
    for level in 0..3 {
        let slot = table + ((va >> (39 - 9 * level)) & 0x1FF) * 8;
        let mut entry = [0u8; 8];
        vm.read_ram(slot, &mut entry);
        let mut entry = u64::from_le_bytes(entry);
        if entry == 0 {
            entry = *next | 0b11;
            *next += PAGE;
            vm.write_ram(slot, &entry.to_le_bytes());
        }
        table = entry & 0x0000_FFFF_FFFF_F000;
    }
    vm.write_ram(table + ((va >> 12) & 0x1FF) * 8, &(pa | bits).to_le_bytes());
}

/// Maps the data pages at `base`: `rw` and `ro` are the `AP` fields of writable and read-only pages.
fn map_data(vm: &mut Machine, next: &mut u64, root: u64, base: u64, rw: u64, ro: u64, ng: u64) {
    for page in 0..RAM_PAGES {
        if page == UNMAPPED_PAGE {
            continue;
        }
        let ap = if page == RO_PAGE { ro } else { rw };
        let bits = page_bits(0, ap, ng, 1, 1);
        map(vm, next, root, base + page * PAGE, DATA_PA + page * PAGE, bits);
    }
    let device = page_bits(1, rw, ng, 1, 1);
    map(vm, next, root, base + MMIO_PAGE * PAGE, MMIO_PA, device);
}

struct Vm {
    machine: Machine,
    config: Config,
    /// `TTBR0_EL1` of EL1, of EL0 with high addresses only, and of EL0 with low ones. The latter two are separate
    /// address spaces, because one that used a low address runs the slower form of the user view from then on.
    roots: [u64; 3],
}

fn vm(config: Config) -> Vm {
    let mut machine = Machine::new(MachineConfig {
        ram_base: RAM_BASE,
        ram_size: RAM_SIZE,
        max_insns: config.max_insns,
        optimize: config.optimize,
        max_regs: config.max_regs,
        trap_brk_to_host: true,
        trap_hvc_to_host: true,
        cpacr_el1: 3 << 20,
        ..MachineConfig::default()
    })
    .expect("failed to create KVM machine");

    let mut vectors = vec![brk(BRK_STRAY); (PAGE / 4) as usize];
    vectors[0] = brk(BRK_VEC_SP0);
    vectors[0x200 / 4] = brk(BRK_VEC_SPX);
    vectors[0x400 / 4] = brk(BRK_VEC_EL0);
    for (at, first) in [(TRAMPOLINE_COLD, TLBI_VMALLE1), (TRAMPOLINE_WARM, NOP)] {
        let at = (at / 4) as usize;
        vectors[at..at + 4].copy_from_slice(&[first, DSB_SY, ISB, ERET]);
    }
    let bytes: Vec<u8> = vectors.iter().flat_map(|w| w.to_le_bytes()).collect();
    machine.write_ram(VECTOR_PA, &bytes);

    // The top level tables: TTBR1, then the three TTBR0s.
    let [ttbr1, el1, high, low] = [0, 1, 2, 3].map(|i| TABLES_PA + i * PAGE);
    let mut next = TABLES_PA + 4 * PAGE;
    let m = &mut machine;
    // AP: 0 = EL1 read-write, 1 = both read-write, 2 = EL1 read-only, 3 = both read-only.
    map(m, &mut next, ttbr1, VECTOR_VA, VECTOR_PA, page_bits(0, 2, 0, 0, 1));
    map(m, &mut next, ttbr1, CODE_VA_EL1, CODE_PA, page_bits(0, 2, 0, 0, 1));
    map_data(m, &mut next, ttbr1, DATA_KERNEL, 0, 2, 0);
    map_data(m, &mut next, el1, DATA_LOW, 0, 2, 1);
    for root in [high, low] {
        map(m, &mut next, root, CODE_VA_EL0, CODE_PA, page_bits(0, 3, 1, 1, 0));
        map_data(m, &mut next, root, DATA_HIGH, 1, 3, 1);
        map_data(m, &mut next, root, DATA_LOW, 1, 3, 1);
    }
    assert!(next <= DATA_PA, "page tables overlap the data");

    let ps = machine.priv_state_mut();
    // Attribute 0: Normal write-back. Attribute 1: Device-nGnRE.
    ps.mair_el1 = 0x04FF;
    ps.ttbr1_el1 = ttbr1;
    ps.vbar_el1 = VECTOR_VA;
    ps.sctlr_el1 |= 1;
    Vm {
        machine,
        config,
        roots: [el1 | 1 << 48, high | 2 << 48, low | 3 << 48],
    }
}

#[derive(Clone, PartialEq, Debug)]
struct Outcome {
    imm: u32,
    stop_pc: u64,
    state: GuestState,
    data: Vec<u8>,
    mmio: Vec<(u64, u8, bool, u64)>,
}

impl Outcome {
    fn sys(&self, reg: PlainSysReg) -> u64 {
        self.state.sys[reg as usize]
    }

    fn faulted(&self) -> bool {
        matches!(self.imm, BRK_VEC_SPX | BRK_VEC_EL0)
    }
}

/// Runs `case` with `program` in place of its own.
fn run(vm: &mut Vm, case: &Case, program: &Program, data: &[u8]) -> Result<Outcome, String> {
    let (words, _) = program.assemble();
    let mut code = vec![brk(BRK_STRAY); (PAGE / 4) as usize];
    code[..words.len()].copy_from_slice(&words);
    let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    vm.machine.write_ram(CODE_PA, &bytes);
    vm.machine.write_ram(DATA_PA, data);
    vm.machine.flush_jit();

    let (root, tbi0) = match case.view {
        View::El1High | View::El1Low | View::El1Mixed => (vm.roots[0], 1),
        View::El0High => (vm.roots[1], 1),
        View::El0Low | View::El0Mixed => (vm.roots[2], 0),
    };
    let ps = vm.machine.priv_state_mut();
    ps.ttbr0_el1 = root;
    // T0SZ = T1SZ = 16, 4 KiB granules, TBI0.
    ps.tcr_el1 = 16 | 16 << 16 | 0b10 << 30 | tbi0 << 37;
    // The last run may have ended at EL0.
    ps.pstate = PSTATE_EL1H | PSTATE_DAIF_MASK;
    ps.active_el = 1;

    let mut start = GuestState {
        regs: case.regs,
        vregs: case.vregs,
        ..GuestState::default()
    };
    let trampoline = if case.cold { TRAMPOLINE_COLD } else { TRAMPOLINE_WARM };
    start.pc = VECTOR_VA + trampoline;
    let mode = if case.view.el0() { 0 } else { PSTATE_EL1H };
    start.sys[PlainSysReg::SpsrEl1 as usize] = mode | PSTATE_DAIF_MASK | case.nzcv;
    start.sys[PlainSysReg::ElrEl1 as usize] = case.view.code_va();
    if case.view.el0() {
        start.sys[PlainSysReg::SpEl0 as usize] = case.regs[SP as usize];
        start.regs[SP as usize] = DATA_KERNEL + PAGE;
    }
    vm.machine.context_mut().load(&start);

    let mut device = Device::default();
    let (imm, stop_pc) = match vm.machine.run(&mut device) {
        Ok(StopReason::Brk { imm, pc }) => (u32::from(imm), pc),
        other => return Err(format!("unexpected exit {other:x?}")),
    };
    let mut state = vm.machine.context().to_state();
    // Not guest state: the stop PC says where the machine is, and these only hold leftovers.
    state.pc = 0;
    state.cas_old_lo = 0;
    state.cas_old_hi = 0;
    if state.excl_addr == u64::MAX {
        state.excl_val_lo = 0;
        state.excl_val_hi = 0;
        state.excl_size = 0;
    }
    let mut after = vec![0; data.len()];
    vm.machine.read_ram(DATA_PA, &mut after);
    Ok(Outcome {
        imm,
        stop_pc,
        state,
        data: after,
        mmio: device.log,
    })
}

/// Checks that the oracle stopped in one of the ways that the setup allows: anything else is a broken test.
fn check_setup(case: &Case, program: &Program, outcome: &Outcome) -> Result<(), String> {
    let (words, end) = program.assemble();
    let code = case.view.code_va();
    let expected_pc = match outcome.imm {
        BRK_END => code + 4 * end as u64,
        BRK_TAIL => code + 4 * (words.len() - 1) as u64,
        BRK_VEC_EL0 if case.view.el0() => VECTOR_VA + 0x400,
        BRK_VEC_SPX if !case.view.el0() => VECTOR_VA + 0x200,
        imm => return Err(format!("setup: stopped at BRK #{imm}, pc {:#x}", outcome.stop_pc)),
    };
    if outcome.stop_pc != expected_pc {
        return Err(format!(
            "setup: BRK #{} at {:#x}, not {expected_pc:#x}",
            outcome.imm, outcome.stop_pc
        ));
    }
    if outcome.faulted() {
        let (esr, elr) = (outcome.sys(PlainSysReg::EsrEl1), outcome.sys(PlainSysReg::ElrEl1));
        let ec = if case.view.el0() { 0x24 } else { 0x25 };
        if esr >> 26 != ec || elr < code || elr >= code + 4 * words.len() as u64 {
            return Err(format!(
                "setup: not a Data Abort of the sequence: esr {esr:#x} elr {elr:#x} far {:#x}",
                outcome.sys(PlainSysReg::FarEl1)
            ));
        }
    }
    Ok(())
}

/// Removes what the architecture leaves UNKNOWN after the abort that `words` took.
fn mask_unknown(words: &[u32], code_va: u64, oracle: &Outcome, outcome: &mut Outcome) {
    if !oracle.faulted() {
        return;
    }
    // Only an access that crosses into the faulting page has done part of its work.
    let far = oracle.sys(PlainSysReg::FarEl1);
    if !far.is_multiple_of(PAGE) {
        return;
    }
    let Some(&w) = words.get(((oracle.sys(PlainSysReg::ElrEl1) - code_va) / 4) as usize) else {
        return;
    };
    let vector = w & 1 << 26 != 0;
    let pair = w & 0x3A00_0000 == 0x2800_0000;
    let load = if pair || vector {
        w & 1 << 22 != 0
    } else {
        w >> 22 & 3 != 0
    };
    if load {
        let (rt, rt2) = ((w & 31) as usize, (w >> 10 & 31) as usize);
        let regs: &[usize] = if pair { &[rt, rt2] } else { &[rt] };
        for &r in regs {
            if vector {
                outcome.state.vregs[r] = [0; 2];
            } else if pair && r != 31 {
                outcome.state.regs[r] = 0;
            }
        }
    } else if let Some(off) = data_offset(far) {
        let end = (off as usize).min(outcome.data.len());
        outcome.data[end.saturating_sub(16)..end].fill(0);
    }
}

fn differences(oracle: &Outcome, subject: &Outcome) -> Vec<String> {
    let mut out = Vec::new();
    let mut diff = |name: String, a: u64, b: u64| {
        if a != b {
            out.push(format!("{name}: oracle {a:#x}, subject {b:#x}"));
        }
    };
    diff("BRK".into(), oracle.imm.into(), subject.imm.into());
    diff("stop pc".into(), oracle.stop_pc, subject.stop_pc);
    let (a, b) = (&oracle.state, &subject.state);
    for i in 0..31 {
        diff(format!("x{i}"), a.regs[i], b.regs[i]);
    }
    diff("sp".into(), a.regs[31], b.regs[31]);
    diff("nzcv".into(), a.nzcv, b.nzcv);
    for &reg in PlainSysReg::ALL {
        diff(reg.name().into(), a.sys[reg as usize], b.sys[reg as usize]);
    }
    for i in 0..32 {
        diff(format!("v{i} low"), a.vregs[i][0], b.vregs[i][0]);
        diff(format!("v{i} high"), a.vregs[i][1], b.vregs[i][1]);
    }
    diff("fpsr".into(), a.fpsr.into(), b.fpsr.into());
    diff("exclusive address".into(), a.excl_addr, b.excl_addr);
    for (i, (x, y)) in oracle.data.iter().zip(&subject.data).enumerate() {
        diff(format!("data byte {i:#x}"), (*x).into(), (*y).into());
    }
    if oracle.mmio != subject.mmio {
        out.push(format!("MMIO: oracle {:x?}, subject {:x?}", oracle.mmio, subject.mmio));
    }
    out.truncate(40);
    if out.is_empty() && oracle != subject {
        out.push(format!("other state: oracle {a:x?}, subject {b:x?}"));
    }
    out
}

/// The differences between the two machines, after what is UNKNOWN is removed.
fn compare(case: &Case, program: &Program, oracle: &Outcome, subject: &Outcome) -> Vec<String> {
    let (words, _) = program.assemble();
    let (mut a, mut b) = (oracle.clone(), subject.clone());
    mask_unknown(&words, case.view.code_va(), oracle, &mut a);
    mask_unknown(&words, case.view.code_va(), oracle, &mut b);
    differences(&a, &b)
}

fn listing(program: &Program) -> String {
    let (words, _) = program.assemble();
    words
        .iter()
        .enumerate()
        .map(|(i, w)| format!("  {:3}: .inst {w:#010x}", i))
        .collect::<Vec<_>>()
        .join("\n")
}

fn describe(case: &Case, program: &Program) -> String {
    let regs: Vec<String> = case
        .regs
        .iter()
        .enumerate()
        .map(|(i, v)| format!("x{i}={v:#x}"))
        .collect();
    format!(
        "seed {} view {:?} cold {} nzcv {:#x} (x31 is SP; code at {:#x}; rerun with LUIGI_PF_SEED={})\n{}\n{}",
        case.seed,
        case.view,
        case.cold,
        case.nzcv >> 28,
        case.view.code_va(),
        case.seed,
        regs.join(" "),
        listing(program)
    )
}

#[derive(Default, Debug)]
struct Stats {
    runs: u64,
    el0_runs: u64,
    aborts: u64,
    el0_aborts: u64,
    translation: u64,
    permission: u64,
    crossing: u64,
    invalid: u64,
    alignment: u64,
    atomic_on_device: u64,
    /// Runs in which a device access was completed, after which the block went on.
    mmio_completed: u64,
    loops: u64,
    loop_aborts: u64,
}

impl Stats {
    fn add(&mut self, case: &Case, outcome: &Outcome) {
        self.runs += 1;
        self.el0_runs += u64::from(case.view.el0());
        self.loops += u64::from(case.program.loop_start.is_some());
        self.mmio_completed += u64::from(!outcome.mmio.is_empty());
        if !outcome.faulted() {
            return;
        }
        self.aborts += 1;
        self.el0_aborts += u64::from(case.view.el0());
        self.loop_aborts += u64::from(case.program.loop_start.is_some());
        let far = outcome.sys(PlainSysReg::FarEl1);
        match outcome.sys(PlainSysReg::EsrEl1) & 0x3F {
            0x21 => self.alignment += 1,
            0x35 => self.atomic_on_device += 1,
            _ if far >> 48 == INVALID_VA >> 48 => self.invalid += 1,
            _ if data_offset(far).is_some() && far.is_multiple_of(PAGE) => self.crossing += 1,
            0x0C..=0x0F => self.permission += 1,
            _ => self.translation += 1,
        }
    }

    fn merge(&mut self, o: &Stats) {
        self.runs += o.runs;
        self.el0_runs += o.el0_runs;
        self.aborts += o.aborts;
        self.el0_aborts += o.el0_aborts;
        self.translation += o.translation;
        self.permission += o.permission;
        self.crossing += o.crossing;
        self.invalid += o.invalid;
        self.alignment += o.alignment;
        self.atomic_on_device += o.atomic_on_device;
        self.mmio_completed += o.mmio_completed;
        self.loops += o.loops;
        self.loop_aborts += o.loop_aborts;
    }

    /// The test is worth nothing if the sequences do not do what they are meant to.
    fn check_coverage(&self) {
        let n = self.runs;
        for (name, got, least) in [
            ("Data Aborts", self.aborts, n / 5),
            ("Data Aborts at EL0", self.el0_aborts, self.el0_runs / 5),
            (
                "Data Aborts at EL1",
                self.aborts - self.el0_aborts,
                (n - self.el0_runs) / 5,
            ),
            ("translation faults", self.translation, n / 50),
            ("permission faults", self.permission, n / 50),
            ("page-crossing faults", self.crossing, n / 50),
            ("invalid addresses", self.invalid, n / 50),
            ("alignment faults", self.alignment, n / 100),
            ("atomics on a device", self.atomic_on_device, n / 100),
            ("completed device accesses", self.mmio_completed, n / 20),
            ("faults in loops", self.loop_aborts, self.loops / 3),
        ] {
            assert!(got >= least.max(1), "too few {name} ({got}, want {least}): {self:?}");
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The test in KVM
// ---------------------------------------------------------------------------------------------------------------

const THREADS: u64 = 4;
const DEFAULT_SEQUENCES: u64 = 1200;

fn env_number(name: &str) -> Option<u64> {
    let value = std::env::var(name).ok()?;
    Some(value.parse().unwrap_or_else(|_| panic!("{name}={value}: not a number")))
}

/// The configurations that thread `t` checks: always the default one, and one register count with and without
/// optimization.
fn subject_configs(t: u64) -> Vec<Config> {
    let full = luigi_x86::ALLOCATABLE.len();
    let few = [1, 2, 3, full][t as usize];
    let config = |optimize, max_regs| Config {
        max_insns: 64,
        optimize,
        max_regs,
    };
    let mut out = vec![config(true, full), config(false, few)];
    if few != full {
        out.push(config(true, few));
    }
    out
}

/// Runs one case, and describes the failure if a subject differs from the oracle.
fn check_case(oracle: &mut Vm, subjects: &mut [Vm], case: &Case, data: &[u8], stats: &mut Stats) -> Result<(), String> {
    let fail = |why: String, program: &Program| format!("{why}\n{}", describe(case, program));
    let want = run(oracle, case, &case.program, data).map_err(|e| fail(format!("oracle: {e}"), &case.program))?;
    check_setup(case, &case.program, &want).map_err(|e| fail(e, &case.program))?;
    stats.add(case, &want);
    for subject in subjects {
        let config = subject.config;
        // A machine that panicked or stopped strangely cannot be reused, so these are not shrunk.
        let got = run(subject, case, &case.program, data)
            .map_err(|e| fail(format!("subject ({config}): {e}"), &case.program))?;
        let diffs = compare(case, &case.program, &want, &got);
        if diffs.is_empty() {
            continue;
        }
        let mut last = diffs.clone();
        let small = shrink(case.program.clone(), |program| {
            let (Ok(a), Ok(b)) = (run(oracle, case, program, data), run(subject, case, program, data)) else {
                return false;
            };
            if check_setup(case, program, &a).is_err() {
                return false;
            }
            let diffs = compare(case, program, &a, &b);
            let differs = !diffs.is_empty();
            if differs {
                last = diffs;
            }
            differs
        });
        return Err(format!(
            "subject ({config}) differs from the oracle\nshrunk:\n{}\n{}\noriginal:\n{}\n{}",
            last.join("\n"),
            describe(case, &small),
            diffs.join("\n"),
            listing(&case.program)
        ));
    }
    Ok(())
}

#[test]
#[ignore = "requires /dev/kvm"]
fn precise_faults_random_sequences_in_kvm() {
    let watchdog = Watchdog::new("precise_faults_random_sequences_in_kvm");
    let replay = env_number("LUIGI_PF_SEED");
    let sequences = env_number("LUIGI_PF_SEQUENCES").unwrap_or(DEFAULT_SEQUENCES);
    let stop = AtomicBool::new(false);
    let data = initial_data();

    let results: Vec<(Stats, Option<String>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..THREADS)
            .map(|t| {
                let (watchdog, stop, data) = (&watchdog, &stop, &data);
                scope.spawn(move || {
                    let mut oracle = vm(Config {
                        max_insns: 1,
                        optimize: false,
                        max_regs: luigi_x86::ALLOCATABLE.len(),
                    });
                    let mut subjects: Vec<Vm> = subject_configs(t).into_iter().map(vm).collect();
                    let mut stats = Stats::default();
                    let seeds: Vec<u64> = match replay {
                        Some(seed) => vec![seed],
                        None => (0..sequences).map(|i| i * THREADS + t).collect(),
                    };
                    for seed in seeds {
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                        watchdog.set_index(seed as usize);
                        let case = generate(seed);
                        if let Err(e) = check_case(&mut oracle, &mut subjects, &case, data, &mut stats) {
                            stop.store(true, Ordering::Relaxed);
                            return (stats, Some(e));
                        }
                    }
                    (stats, None)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("test thread panicked"))
            .collect()
    });

    let mut total = Stats::default();
    let mut failures = Vec::new();
    for (stats, failure) in results {
        total.merge(&stats);
        failures.extend(failure);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
    eprintln!("{total:?}");
    if replay.is_none() {
        total.check_coverage();
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The generator, encoder and shrinker, without KVM
// ---------------------------------------------------------------------------------------------------------------

/// The data pages as the page tables map them, for the IR interpreter.
struct Model {
    data: Vec<u8>,
    device: Device,
}

impl Model {
    fn access(&mut self, addr: u64, len: usize, write: bool) -> Result<Vec<Option<usize>>, luigi_ir::interp::Fault> {
        (0..len as u64)
            .map(|i| {
                let va = addr.wrapping_add(i);
                let fault = luigi_ir::interp::Fault {
                    addr: va,
                    size: len as u32,
                    write,
                };
                let off = data_offset(va).ok_or(fault)?;
                match off / PAGE {
                    UNMAPPED_PAGE => Err(fault),
                    RO_PAGE if write => Err(fault),
                    MMIO_PAGE if !addr.is_multiple_of(len.min(8) as u64) => Err(fault),
                    MMIO_PAGE => Ok(None),
                    _ => Ok(Some(off as usize)),
                }
            })
            .collect()
    }
}

impl luigi_ir::interp::Memory for Model {
    fn read(&mut self, addr: u64, buf: &mut [u8]) -> Result<(), luigi_ir::interp::Fault> {
        let places = self.access(addr, buf.len(), false)?;
        if places[0].is_none() {
            let value = self.device.mmio_read(addr, buf.len() as u8).to_le_bytes();
            for (b, v) in buf.iter_mut().zip(value) {
                *b = v;
            }
            return Ok(());
        }
        for (b, place) in buf.iter_mut().zip(places) {
            *b = place.map_or(0, |p| self.data[p]);
        }
        Ok(())
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), luigi_ir::interp::Fault> {
        let places = self.access(addr, data.len(), true)?;
        for (b, place) in data.iter().zip(places) {
            if let Some(p) = place {
                self.data[p] = *b;
            }
        }
        Ok(())
    }
}

/// The item that a word of [`Program::assemble`] comes from.
fn item_at(program: &Program, index: usize) -> Option<&Item> {
    let (_, end) = program.assemble();
    if index < program.body.len() {
        program.body.get(index)
    } else {
        program.tail.get(index.checked_sub(end + 1)?)
    }
}

/// Runs a case in the interpreter. Returns the index of the faulting instruction, if one faulted.
fn interpret(case: &Case) -> Option<usize> {
    let (words, _) = case.program.assemble();
    let code = case.view.code_va();
    let mut model = Model {
        data: initial_data(),
        device: Device::default(),
    };
    let mut state = GuestState {
        regs: case.regs,
        vregs: case.vregs,
        pc: code,
        nzcv: case.nzcv,
        ..GuestState::default()
    };
    for _ in 0..10_000 {
        let pc = state.pc;
        let index = ((pc - code) / 4) as usize;
        // The class of the access at `pc`, if the generator means it to fault and the interpreter can tell.
        // Not through the computed register: a branch may skip its computation.
        let must_fault = matches!(
            item_at(&case.program, index),
            Some(&Item::Bad(w, Class::Unmapped | Class::ReadOnly | Class::Crossing | Class::Invalid))
                if w >> 5 & 31 != COMPUTED_B
        );
        let region = luigi_a64::lift_block(pc, 1, &mut |pc| {
            words.get((pc.checked_sub(code)? / 4) as usize).copied()
        });
        match luigi_ir::interp::run(&region, &mut state, &mut model) {
            luigi_ir::interp::Exit::Jump { .. } => {
                assert!(
                    !must_fault,
                    "instruction {index} did not fault\n{}",
                    describe(case, &case.program)
                );
            }
            luigi_ir::interp::Exit::Fault(_) => return Some(index),
            luigi_ir::interp::Exit::Exception { kind, .. } => {
                assert_eq!(kind, luigi_ir::ExceptionKind::Brk, "{}", describe(case, &case.program));
                return None;
            }
        }
    }
    panic!("does not end\n{}", describe(case, &case.program));
}

#[test]
fn encoder_matches_the_assembler() {
    // Encodings from `llvm-mc -triple=aarch64 -mattr=+lse -show-encoding`.
    for (word, want) in [
        (add_imm(1, 0, 0, 0, 1, 1, 0), 0x9100_0420),
        (add_imm(0, 1, 1, 0, 5, 2, ZR), 0x7100_145F),
        (add_reg(1, 0, 1, 1, 2, 3, 1, 0), 0xAB42_0C20),
        (logic_reg(1, 3, 0, 0, 2, 0, 1, 0), 0xEA02_0020),
        (mov_wide(1, 3, 1, 0x1234, 3), 0xF2A2_4683),
        (adc(1, 1, 1, 2, 1, 0), 0xFA02_0020),
        (ccmp(1, 1, 0, 2, 1, 1, 3), 0xFA42_1023),
        (csel(1, 0, 0, 2, 0, 1, 0), 0x9A82_0020),
        (bfm(1, 2, 4, 11, 1, 0), 0xD344_2C20),
        (madd(1, 0, 2, ZR, 1, 0), 0x9B02_7C20),
        (one_source(1, 4, 1, 0), 0xDAC0_1020),
        (ls_scaled(3, 0, 1, 0, 1, 0), 0xF940_0020),
        (ls_scaled(0, 1, 3, 0, 1, 0), 0x3DC0_0020),
        (ls_imm9(3, 0, 1, 16, 1, 1, 0), 0xF841_0420),
        (ls_reg(3, 0, 0, 2, 3, 0, 1, 0), 0xF822_6820),
        (ls_pair(2, 0, 2, 1, 0, 1, 2, 0), 0xA940_0440),
        (ldxr(3, 1, 0), 0xC85F_7C20),
        (stxr(3, 2, 1, 0), 0xC802_7C20),
        (lse(3, 0, 0, 1, 0, 2, 1), 0xF820_8041),
        (lse(3, 0, 0, 0, 0, 2, 1), 0xF820_0041),
        (Br::Cond(1).encode(-1), 0x54FF_FFE1),
        (
            Br::Cbz {
                nonzero: 1,
                sf: 1,
                rt: 3,
            }
            .encode(2),
            0xB500_0043,
        ),
        (
            Br::Tbz {
                nonzero: 0,
                bit: 33,
                rt: 4,
            }
            .encode(3),
            0xB608_0064,
        ),
    ] {
        assert_eq!(word, want, "{word:#010x} != {want:#010x}");
    }
}

#[test]
fn generated_words_are_supported() {
    for seed in 0..4000 {
        let case = generate(seed);
        let (words, _) = case.program.assemble();
        assert!(words.len() <= 80, "seed {seed}: {} words", words.len());
        for w in words {
            let insn = luigi_a64::decode(w);
            assert!(
                !matches!(
                    insn,
                    luigi_a64::Insn::Undefined | luigi_a64::Insn::Unsupported | luigi_a64::Insn::Udf { .. }
                ),
                "seed {seed}: {w:#010x} decodes to {insn:?}"
            );
        }
    }
}

/// In the interpreter, only the accesses that are meant to fault do, and they often do.
#[test]
fn generated_sequences_fault_where_intended() {
    const SEEDS: u64 = 4000;
    let (mut faults, mut loop_faults, mut loops) = (0, 0, 0);
    for seed in 0..SEEDS {
        let case = generate(seed);
        let looping = case.program.loop_start.is_some();
        loops += u64::from(looping);
        let Some(at) = interpret(&case) else { continue };
        faults += 1;
        loop_faults += u64::from(looping);
        assert!(
            matches!(item_at(&case.program, at), Some(Item::Bad(..))),
            "instruction {at} faulted\n{}",
            describe(&case, &case.program)
        );
    }
    assert!(faults * 2 >= SEEDS, "{faults} of {SEEDS} sequences fault");
    assert!(loop_faults * 2 >= loops, "{loop_faults} of {loops} loops fault");
}

/// The pointer of a loop reaches the fault only after the block has run a few times.
#[test]
fn loops_iterate_before_they_fault() {
    let (mut loops, mut iterated) = (0, 0);
    for seed in (4..4000).step_by(5) {
        let case = generate(seed);
        let Some(start) = case.program.loop_start else {
            panic!("seed {seed} is not a loop");
        };
        let (words, end) = case.program.assemble();
        assert_eq!(words[end], brk(BRK_END));
        assert_eq!(words[end - 1], Br::Cond(1).encode(start as i64 - (end as i64 - 1)));
        loops += 1;
        let from = data_offset(case.regs[B_MOVING as usize]).expect("the pointer is in the data");
        let target = [UNMAPPED_PAGE * PAGE, RO_PAGE * PAGE]
            .into_iter()
            .find(|b| *b > from)
            .expect("a boundary above the pointer");
        iterated += u64::from(target - from >= 3 * 16);
    }
    assert_eq!(iterated, loops);
}

#[test]
fn shrinker_keeps_what_fails() {
    let case = generate(1);
    let mut program = case.program.clone();
    let marker = mov_wide(1, 2, 0, 0xBEEF, 7);
    program.body.insert(program.body.len() / 2, Item::Op(marker));
    program.tail.push(Item::Op(marker ^ 1));
    let small = shrink(program, |p| {
        let (words, _) = p.assemble();
        words.contains(&marker) && words.contains(&(marker ^ 1))
    });
    assert_eq!(small.body.len(), 1);
    assert_eq!(small.tail.len(), 1);

    // Removing items in front of a loop moves its start along.
    let looping = generate(4).program;
    let start = looping.loop_start.expect("seed 4 is a loop");
    let without = looping.without(0, start);
    assert_eq!(without.loop_start, Some(0));
    assert_eq!(without.body.len(), looping.body.len() - start);
}
