//! A64 decoder: a hand-written decode tree that follows the Arm ARM's "A64 instruction set encoding" tables.
//!
//! Covered: data processing (immediate and register), branches, exception generation, hints, barriers,
//! `MRS`/`MSR` (register form) and the integer loads and stores (single, pair, literal, `LDAR`/`STLR`/`LDAPR`).
//! Allocated encodings outside that set (SIMD/FP, exclusives, LSE atomics, `SYS`, CRC32, …) decode to
//! [`Insn::Unsupported`]. Unallocated encodings, and encodings of features Luigi does not advertise (SVE, SME,
//! MTE, PAuth, …), decode to [`Insn::Undefined`].

use crate::insn::*;

/// Bits `hi..=lo` of `x`.
const fn bits(x: u32, hi: u32, lo: u32) -> u32 {
    (x >> lo) & ((1 << (hi - lo + 1)) - 1)
}

const fn bit(x: u32, n: u32) -> bool {
    (x >> n) & 1 == 1
}

/// Sign-extends the low `width` bits of `x`.
const fn sext(x: u32, width: u32) -> i64 {
    ((x as i64) << (64 - width)) >> (64 - width)
}

const fn reg(x: u32, lo: u32) -> u8 {
    bits(x, lo + 4, lo) as u8
}

/// Decodes one instruction word.
pub fn decode(insn: u32) -> Insn {
    match bits(insn, 28, 25) {
        0b0000 => {
            if bits(insn, 31, 16) == 0 {
                Insn::Udf {
                    imm: bits(insn, 15, 0) as u16,
                }
            } else {
                Insn::Undefined // SME
            }
        }
        0b1000 | 0b1001 => data_processing_imm(insn),
        0b1010 | 0b1011 => branch_exception_system(insn),
        0b0100 | 0b0110 | 0b1100 | 0b1110 => loads_stores(insn),
        0b0101 | 0b1101 => data_processing_reg(insn),
        0b0111 | 0b1111 => data_processing_fp_simd(insn),
        _ => Insn::Undefined, // SVE and reserved
    }
}

fn data_processing_imm(insn: u32) -> Insn {
    let sf = bit(insn, 31);
    let rd = reg(insn, 0);
    let rn = reg(insn, 5);
    match bits(insn, 25, 23) {
        0b000 | 0b001 => {
            let imm = sext(bits(insn, 23, 5) << 2 | bits(insn, 30, 29), 21);
            if sf {
                Insn::Adrp { rd, offset: imm << 12 }
            } else {
                Insn::Adr { rd, offset: imm }
            }
        }
        0b010 => {
            let imm = (bits(insn, 21, 10) as u64) << if bit(insn, 22) { 12 } else { 0 };
            Insn::AddSubImm {
                sf,
                sub: bit(insn, 30),
                set_flags: bit(insn, 29),
                rd,
                rn,
                imm,
            }
        }
        0b011 => Insn::Undefined, // ADDG/SUBG (MTE)
        0b100 => {
            let n = bit(insn, 22);
            if !sf && n {
                return Insn::Undefined;
            }
            let Some(imm) = decode_bit_masks(n, bits(insn, 15, 10), bits(insn, 21, 16), if sf { 64 } else { 32 })
            else {
                return Insn::Undefined;
            };
            let op = match bits(insn, 30, 29) {
                0 => LogicOp::And,
                1 => LogicOp::Orr,
                2 => LogicOp::Eor,
                _ => LogicOp::Ands,
            };
            Insn::LogicalImm { sf, op, rd, rn, imm }
        }
        0b101 => {
            let hw = bits(insn, 22, 21);
            let op = match bits(insn, 30, 29) {
                0 => MoveWideOp::Movn,
                2 => MoveWideOp::Movz,
                3 => MoveWideOp::Movk,
                _ => return Insn::Undefined,
            };
            if !sf && hw >= 2 {
                return Insn::Undefined;
            }
            Insn::MoveWide {
                sf,
                op,
                rd,
                imm16: bits(insn, 20, 5) as u16,
                shift: (hw * 16) as u8,
            }
        }
        0b110 => {
            let op = match bits(insn, 30, 29) {
                0 => BitfieldOp::Sbfm,
                1 => BitfieldOp::Bfm,
                2 => BitfieldOp::Ubfm,
                _ => return Insn::Undefined,
            };
            let (immr, imms) = (bits(insn, 21, 16), bits(insn, 15, 10));
            if bit(insn, 22) != sf || (!sf && (immr >= 32 || imms >= 32)) {
                return Insn::Undefined;
            }
            Insn::Bitfield {
                sf,
                op,
                rd,
                rn,
                immr: immr as u8,
                imms: imms as u8,
            }
        }
        _ => {
            let lsb = bits(insn, 15, 10);
            if bits(insn, 30, 29) != 0 || bit(insn, 21) || bit(insn, 22) != sf || (!sf && lsb >= 32) {
                return Insn::Undefined;
            }
            Insn::Extr {
                sf,
                rd,
                rn,
                rm: reg(insn, 16),
                lsb: lsb as u8,
            }
        }
    }
}

/// Arm ARM `DecodeBitMasks(N, imms, immr, TRUE)`: the logical-immediate value, or `None` if reserved.
pub fn decode_bit_masks(n: bool, imms: u32, immr: u32, datasize: u32) -> Option<u64> {
    let combined = (n as u32) << 6 | (!imms & 0x3f);
    if combined == 0 {
        return None;
    }
    let len = 31 - combined.leading_zeros(); // highest set bit
    if len < 1 {
        return None;
    }
    let esize = 1u32 << len;
    let levels = esize - 1;
    let s = imms & levels;
    let r = immr & levels;
    if s == levels {
        return None; // all-ones element is reserved for immediates
    }
    let welem: u64 = (1u64 << (s + 1)) - 1;
    let emask = if esize == 64 { u64::MAX } else { (1u64 << esize) - 1 };
    let rotated = if r == 0 {
        welem
    } else {
        ((welem >> r) | (welem << (esize - r))) & emask
    };
    let mut value = 0u64;
    let mut i = 0;
    while i < datasize {
        value |= rotated << i;
        i += esize;
    }
    Some(if datasize == 64 { value } else { value & 0xffff_ffff })
}

fn branch_exception_system(insn: u32) -> Insn {
    let op0 = bits(insn, 31, 29);
    match op0 {
        0b000 | 0b100 => {
            let offset = sext(bits(insn, 25, 0), 26) << 2;
            if bit(insn, 31) {
                Insn::Bl { offset }
            } else {
                Insn::B { offset }
            }
        }
        0b001 | 0b101 => {
            let rt = reg(insn, 0);
            if bit(insn, 25) {
                let bit_no = (bits(insn, 31, 31) << 5 | bits(insn, 23, 19)) as u8;
                Insn::TestBranch {
                    nonzero: bit(insn, 24),
                    rt,
                    bit: bit_no,
                    offset: sext(bits(insn, 18, 5), 14) << 2,
                }
            } else {
                Insn::CompareBranch {
                    sf: bit(insn, 31),
                    nonzero: bit(insn, 24),
                    rt,
                    offset: sext(bits(insn, 23, 5), 19) << 2,
                }
            }
        }
        0b010 => {
            // Conditional branch (immediate). o1 = bit 24, o0 = bit 4 (BC.cond, FEAT_HBC: not advertised).
            if bit(insn, 25) || bit(insn, 24) || bit(insn, 4) {
                return Insn::Undefined;
            }
            Insn::BCond {
                cond: bits(insn, 3, 0) as u8,
                offset: sext(bits(insn, 23, 5), 19) << 2,
            }
        }
        0b110 => {
            if bit(insn, 25) {
                branch_register(insn)
            } else if bits(insn, 25, 24) == 0 {
                exception(insn)
            } else {
                system(insn)
            }
        }
        _ => Insn::Undefined,
    }
}

fn exception(insn: u32) -> Insn {
    let imm = bits(insn, 20, 5) as u16;
    let (opc, op2, ll) = (bits(insn, 23, 21), bits(insn, 4, 2), bits(insn, 1, 0));
    if op2 != 0 {
        return Insn::Undefined;
    }
    let op = match (opc, ll) {
        (0b000, 0b01) => ExceptionOp::Svc,
        (0b000, 0b10) => ExceptionOp::Hvc,
        (0b000, 0b11) => ExceptionOp::Smc,
        (0b001, 0b00) => ExceptionOp::Brk,
        (0b010, 0b00) => ExceptionOp::Hlt,
        _ => return Insn::Undefined, // DCPSx (no halting debug), TSTART & co. (TME)
    };
    Insn::Exception { op, imm }
}

fn system(insn: u32) -> Insn {
    // bits 31:22 = 1101010100
    if bits(insn, 24, 22) != 0b100 {
        return Insn::Undefined;
    }
    let l = bit(insn, 21);
    let op0 = bits(insn, 20, 19);
    let op1 = bits(insn, 18, 16);
    let crn = bits(insn, 15, 12);
    let crm = bits(insn, 11, 8);
    let op2 = bits(insn, 7, 5);
    let rt = reg(insn, 0);
    match (l, op0) {
        (false, 0b00) => {
            if op1 == 0b011 && crn == 0b0010 && rt == 31 {
                return Insn::Hint {
                    op: (crm << 3 | op2) as u8,
                };
            }
            if op1 == 0b011 && crn == 0b0011 {
                if rt != 31 {
                    return Insn::Undefined;
                }
                let op = match op2 {
                    0b010 => BarrierOp::Clrex,
                    0b100 => BarrierOp::Dsb,
                    0b101 => BarrierOp::Dmb,
                    0b110 => BarrierOp::Isb,
                    _ => return Insn::Undefined, // SB, DSB nXS, TCOMMIT
                };
                return Insn::Barrier { op, crm: crm as u8 };
            }
            if crn == 0b0100 && rt == 31 {
                return Insn::MsrImm {
                    op1: op1 as u8,
                    crm: crm as u8,
                    op2: op2 as u8,
                };
            }
            if op1 == 0b011 && crn == 0b0001 {
                return Insn::Undefined; // WFET/WFIT (FEAT_WFxT)
            }
            Insn::Undefined
        }
        (true, 0b00) => Insn::Undefined,
        (_, 0b01) => Insn::Sys {
            l,
            op1: op1 as u8,
            crn: crn as u8,
            crm: crm as u8,
            op2: op2 as u8,
            rt,
        },
        (_, _) => {
            // op0:op1:CRn:CRm:op2 is bits 20:5.
            let reg = SysReg(bits(insn, 20, 5) as u16);
            if l {
                Insn::Mrs { rt, reg }
            } else {
                Insn::Msr { reg, rt }
            }
        }
    }
}

fn branch_register(insn: u32) -> Insn {
    let opc = bits(insn, 24, 21);
    let op2 = bits(insn, 20, 16);
    let op3 = bits(insn, 15, 10);
    let op4 = bits(insn, 4, 0);
    let rn = reg(insn, 5);
    if op2 != 0b11111 || op3 != 0 || op4 != 0 {
        return Insn::Undefined; // includes the PAuth forms
    }
    match opc {
        0b0000 => Insn::BranchReg {
            op: BranchRegOp::Br,
            rn,
        },
        0b0001 => Insn::BranchReg {
            op: BranchRegOp::Blr,
            rn,
        },
        0b0010 => Insn::BranchReg {
            op: BranchRegOp::Ret,
            rn,
        },
        0b0100 if rn == 31 => Insn::Eret,
        _ => Insn::Undefined,
    }
}

fn loads_stores(insn: u32) -> Insn {
    let op0 = bits(insn, 31, 28);
    let v = bit(insn, 26);
    match bits(op0, 1, 0) {
        0b00 => {
            if v {
                return decode_simd_load_store_struct(insn);
            }
            if bits(insn, 29, 24) != 0b001000 {
                return Insn::Undefined; // memory tags (MTE) and reserved
            }
            let (o2, l, o1, o0) = (bit(insn, 23), bit(insn, 22), bit(insn, 21), bit(insn, 15));
            let size = bits(insn, 31, 30) as u8;
            match (o2, o1) {
                (false, false) => {
                    // Exclusive single-register (`LDXR*`/`LDAXR*`/`STXR*`/`STLXR*`).
                    if !l && o0 {
                        // STLXR* (o0=1) vs STXR* (o0=0)
                    }
                    Insn::LoadStoreExclusive {
                        size,
                        load: l,
                        acquire: l && o0,
                        release: !l && o0,
                        pair: false,
                        rs: reg(insn, 16),
                        rt: reg(insn, 0),
                        rt2: 31,
                        rn: reg(insn, 5),
                    }
                }
                (false, true) => {
                    if size < 2 {
                        // CASP (pair): `0 sz 001000 0 L 1 Rs o0 11111 Rn Rt` (`Rs`, `Rt` must be even).
                        let rs = reg(insn, 16);
                        let rt = reg(insn, 0);
                        if bits(insn, 14, 10) != 0b11111 || (rs & 1) != 0 || (rt & 1) != 0 {
                            return Insn::Undefined;
                        }
                        Insn::CasPair {
                            sf: size == 1,
                            acquire: l,
                            release: o0,
                            rs,
                            rt,
                            rn: reg(insn, 5),
                        }
                    } else {
                        // Exclusive pair (`LDXP`/`LDAXP`/`STXP`/`STLXP`): size 10 (W) or 11 (X).
                        Insn::LoadStoreExclusive {
                            size,
                            load: l,
                            acquire: l && o0,
                            release: !l && o0,
                            pair: true,
                            rs: reg(insn, 16),
                            rt: reg(insn, 0),
                            rt2: reg(insn, 10),
                            rn: reg(insn, 5),
                        }
                    }
                }
                (true, true) => {
                    // CAS (single): `size 001000 1 L 1 Rs o0 11111 Rn Rt`.
                    if bits(insn, 14, 10) != 0b11111 {
                        return Insn::Undefined;
                    }
                    Insn::Cas {
                        size,
                        acquire: l,
                        release: o0,
                        rs: reg(insn, 16),
                        rt: reg(insn, 0),
                        rn: reg(insn, 5),
                    }
                }
                (true, false) => {
                    if !o0 {
                        return Insn::Undefined; // LDLAR/STLLR (FEAT_LOR)
                    }
                    Insn::LoadStoreOrdered {
                        size,
                        load: l,
                        rt: reg(insn, 0),
                        rn: reg(insn, 5),
                    }
                }
            }
        }
        0b01 => {
            if bit(insn, 24) {
                return Insn::Undefined; // RCpc unscaled (FEAT_LRCPC2), MOPS
            }
            if v {
                let opc = bits(insn, 31, 30);
                if opc == 3 {
                    return Insn::Undefined;
                }
                return Insn::LoadLiteralFp {
                    size: opc as u8,
                    rt: reg(insn, 0),
                    offset: sext(bits(insn, 23, 5), 19) << 2,
                };
            }
            let kind = match bits(insn, 31, 30) {
                0 => LiteralKind::W,
                1 => LiteralKind::X,
                2 => LiteralKind::Sw,
                _ => LiteralKind::Prefetch,
            };
            Insn::LoadLiteral {
                kind,
                rt: reg(insn, 0),
                offset: sext(bits(insn, 23, 5), 19) << 2,
            }
        }
        0b10 => load_store_pair(insn),
        _ => load_store_register(insn),
    }
}

fn load_store_pair(insn: u32) -> Insn {
    let load = bit(insn, 22);
    let mode = match bits(insn, 24, 23) {
        0b00 | 0b10 => PairMode::Offset, // 00 = LDNP/STNP: same semantics, different hint
        0b01 => PairMode::PostIndex,
        _ => PairMode::PreIndex,
    };
    if bit(insn, 26) {
        let opc = bits(insn, 31, 30);
        if opc == 3 {
            return Insn::Undefined;
        }
        let bytes = 4i64 << opc;
        let offset = sext(bits(insn, 21, 15), 7) * bytes;
        return Insn::LoadStorePairFp {
            size: opc as u8,
            load,
            rt: reg(insn, 0),
            rt2: reg(insn, 10),
            rn: reg(insn, 5),
            mode,
            offset,
        };
    }
    let non_temporal = bits(insn, 24, 23) == 0;
    let kind = match bits(insn, 31, 30) {
        0b00 => PairKind::W,
        0b01 if load && !non_temporal => PairKind::Sw,
        0b10 => PairKind::X,
        _ => return Insn::Undefined, // STGP (MTE), LDNP with opc = 01, opc = 11
    };
    let offset = sext(bits(insn, 21, 15), 7) * kind.bytes() as i64;
    Insn::LoadStorePair {
        kind,
        load,
        rt: reg(insn, 0),
        rt2: reg(insn, 10),
        rn: reg(insn, 5),
        mode,
        offset,
    }
}

fn load_store_register(insn: u32) -> Insn {
    if bit(insn, 26) {
        let size_raw = bits(insn, 31, 30);
        let opc = bits(insn, 23, 22);
        let (size, load) = match opc {
            0b00 => (size_raw as u8, false),
            0b01 => (size_raw as u8, true),
            0b10 if size_raw == 0 => (4u8, false), // STR Q
            0b11 if size_raw == 0 => (4u8, true),  // LDR Q
            _ => return Insn::Undefined,
        };
        let rt = reg(insn, 0);
        let rn = reg(insn, 5);
        let addr = if bit(insn, 24) {
            AddrMode::Offset((bits(insn, 21, 10) as i64) << size)
        } else if bit(insn, 21) {
            if bits(insn, 11, 10) != 0b10 {
                return Insn::Undefined;
            }
            let option = bits(insn, 15, 13);
            if option & 0b010 == 0 {
                return Insn::Undefined;
            }
            let shift = if bit(insn, 12) { size } else { 0 };
            AddrMode::Register {
                rm: reg(insn, 16),
                extend: Extend::from_bits(option),
                shift,
            }
        } else {
            let imm9 = sext(bits(insn, 20, 12), 9);
            match bits(insn, 11, 10) {
                0b00 => AddrMode::Offset(imm9),
                0b01 => AddrMode::PostIndex(imm9),
                0b11 => AddrMode::PreIndex(imm9),
                _ => return Insn::Undefined,
            }
        };
        return Insn::LoadStoreFp {
            size,
            load,
            rt,
            rn,
            addr,
        };
    }
    if !bit(insn, 24) && bit(insn, 21) && bits(insn, 11, 10) == 0b00 {
        // ARMv8.1-A LSE atomics and FEAT_LRCPC LDAPR: `size 111 000 A R 1 Rs o3 opc 00 Rn Rt`.
        let size = bits(insn, 31, 30) as u8;
        let acquire = bit(insn, 23);
        let release = bit(insn, 22);
        let o3 = bit(insn, 15);
        let opc = bits(insn, 14, 12);
        let rs = reg(insn, 16);
        // LDAPR is o3=1, opc=100, Rs=11111, A=1, R=0; all other o3=1, opc=100 words are unallocated.
        if o3 && opc == 0b100 && rs == 31 {
            if !acquire || release {
                return Insn::Undefined;
            }
            return Insn::LoadAcquirePc {
                size,
                rt: reg(insn, 0),
                rn: reg(insn, 5),
            };
        }
        let op = match (o3, opc) {
            (false, 0b000) => AtomicMemOp::Add,
            (false, 0b001) => AtomicMemOp::Clr,
            (false, 0b010) => AtomicMemOp::Eor,
            (false, 0b011) => AtomicMemOp::Set,
            (false, 0b100) => AtomicMemOp::Smax,
            (false, 0b101) => AtomicMemOp::Smin,
            (false, 0b110) => AtomicMemOp::Umax,
            (false, 0b111) => AtomicMemOp::Umin,
            (true, 0b000) => AtomicMemOp::Swp,
            _ => return Insn::Undefined,
        };
        return Insn::AtomicMem {
            size,
            op,
            acquire,
            release,
            rs,
            rt: reg(insn, 0),
            rn: reg(insn, 5),
        };
    }
    let size = bits(insn, 31, 30);
    let opc = bits(insn, 23, 22);
    let rt = reg(insn, 0);
    let rn = reg(insn, 5);
    let op = match (opc, size) {
        (0b00, _) => MemOp::Store,
        (0b01, _) => MemOp::Load,
        (0b10, 0b11) => MemOp::Prefetch,
        (0b10, _) => MemOp::LoadSigned64,
        (0b11, 0b00 | 0b01) => MemOp::LoadSigned32,
        _ => return Insn::Undefined,
    };
    let size = size as u8;

    if bit(insn, 24) {
        let offset = (bits(insn, 21, 10) as i64) << size;
        return Insn::LoadStore {
            size,
            op,
            rt,
            rn,
            addr: AddrMode::Offset(offset),
        };
    }
    if bit(insn, 21) {
        return match bits(insn, 11, 10) {
            0b10 => {
                let option = bits(insn, 15, 13);
                if option & 0b010 == 0 {
                    return Insn::Undefined;
                }
                let shift = if bit(insn, 12) { size } else { 0 };
                Insn::LoadStore {
                    size,
                    op,
                    rt,
                    rn,
                    addr: AddrMode::Register {
                        rm: reg(insn, 16),
                        extend: Extend::from_bits(option),
                        shift,
                    },
                }
            }
            _ => Insn::Undefined, // LDRAA/LDRAB (PAuth)
        };
    }
    let imm9 = sext(bits(insn, 20, 12), 9);
    let addr = match bits(insn, 11, 10) {
        0b00 => AddrMode::Offset(imm9),
        0b01 => AddrMode::PostIndex(imm9),
        0b10 => {
            if op == MemOp::Prefetch {
                return Insn::Undefined;
            }
            return Insn::LoadStoreUnpriv {
                size,
                op,
                rt,
                rn,
                offset: imm9,
            };
        }
        _ => AddrMode::PreIndex(imm9),
    };
    if op == MemOp::Prefetch && !matches!(addr, AddrMode::Offset(_)) {
        return Insn::Undefined;
    }
    Insn::LoadStore { size, op, rt, rn, addr }
}

fn data_processing_reg(insn: u32) -> Insn {
    let sf = bit(insn, 31);
    let rd = reg(insn, 0);
    let rn = reg(insn, 5);
    let rm = reg(insn, 16);
    let op2 = bits(insn, 24, 21);
    if !bit(insn, 28) {
        let imm6 = bits(insn, 15, 10);
        if op2 & 0b1000 == 0 {
            if !sf && imm6 >= 32 {
                return Insn::Undefined;
            }
            let op = match bits(insn, 30, 29) {
                0 => LogicOp::And,
                1 => LogicOp::Orr,
                2 => LogicOp::Eor,
                _ => LogicOp::Ands,
            };
            return Insn::LogicalShifted {
                sf,
                op,
                invert: bit(insn, 21),
                rd,
                rn,
                rm,
                shift: Shift::from_bits(bits(insn, 23, 22)),
                amount: imm6 as u8,
            };
        }
        let (sub, set_flags) = (bit(insn, 30), bit(insn, 29));
        if !bit(insn, 21) {
            let shift = bits(insn, 23, 22);
            if shift == 3 || (!sf && imm6 >= 32) {
                return Insn::Undefined;
            }
            return Insn::AddSubShifted {
                sf,
                sub,
                set_flags,
                rd,
                rn,
                rm,
                shift: Shift::from_bits(shift),
                amount: imm6 as u8,
            };
        }
        let amount = bits(insn, 12, 10);
        if bits(insn, 23, 22) != 0 || amount > 4 {
            return Insn::Undefined;
        }
        return Insn::AddSubExtended {
            sf,
            sub,
            set_flags,
            rd,
            rn,
            rm,
            extend: Extend::from_bits(bits(insn, 15, 13)),
            amount: amount as u8,
        };
    }

    let cond = bits(insn, 15, 12) as u8;
    match op2 {
        0b0000 => {
            if bits(insn, 15, 10) != 0 {
                return Insn::Undefined; // RMIF/SETF (FEAT_FlagM)
            }
            Insn::AddSubCarry {
                sf,
                sub: bit(insn, 30),
                set_flags: bit(insn, 29),
                rd,
                rn,
                rm,
            }
        }
        0b0010 => {
            if !bit(insn, 29) || bit(insn, 10) || bit(insn, 4) {
                return Insn::Undefined;
            }
            Insn::CondCompare {
                sf,
                sub: bit(insn, 30),
                rn,
                rm_or_imm: rm,
                imm: bit(insn, 11),
                nzcv: bits(insn, 3, 0) as u8,
                cond,
            }
        }
        0b0100 => {
            if bit(insn, 29) || bit(insn, 11) {
                return Insn::Undefined;
            }
            let op = match (bit(insn, 30), bit(insn, 10)) {
                (false, false) => CondSelectOp::Csel,
                (false, true) => CondSelectOp::Csinc,
                (true, false) => CondSelectOp::Csinv,
                (true, true) => CondSelectOp::Csneg,
            };
            Insn::CondSelect {
                sf,
                op,
                rd,
                rn,
                rm,
                cond,
            }
        }
        0b0110 => {
            if bit(insn, 29) {
                return Insn::Undefined;
            }
            let opcode = bits(insn, 15, 10);
            if bit(insn, 30) {
                if rm != 0 {
                    return Insn::Undefined; // opcode2 != 0: PAuth & co.
                }
                let op = match (opcode, sf) {
                    (0b000000, _) => DataProc1Op::Rbit,
                    (0b000001, _) => DataProc1Op::Rev16,
                    (0b000010, false) => DataProc1Op::Rev,
                    (0b000010, true) => DataProc1Op::Rev32,
                    (0b000011, true) => DataProc1Op::Rev,
                    (0b000100, _) => DataProc1Op::Clz,
                    (0b000101, _) => DataProc1Op::Cls,
                    _ => return Insn::Undefined, // CTZ/CNT/ABS (FEAT_CSSC) and reserved
                };
                return Insn::DataProc1 { sf, op, rd, rn };
            }
            let op = match opcode {
                0b000010 => DataProc2Op::Udiv,
                0b000011 => DataProc2Op::Sdiv,
                0b001000 => DataProc2Op::Lslv,
                0b001001 => DataProc2Op::Lsrv,
                0b001010 => DataProc2Op::Asrv,
                0b001011 => DataProc2Op::Rorv,
                // CRC32B/H/W and CRC32CB/CH/CW are 32-bit only, CRC32X/CX 64-bit only.
                0b010000..=0b010010 | 0b010100..=0b010110 if !sf => {
                    return Insn::Crc32 {
                        size: (opcode & 3) as u8,
                        castagnoli: (opcode & 4) != 0,
                        rd,
                        rn,
                        rm,
                    };
                }
                0b010011 | 0b010111 if sf => {
                    return Insn::Crc32 {
                        size: 3,
                        castagnoli: (opcode & 4) != 0,
                        rd,
                        rn,
                        rm,
                    };
                }
                _ => return Insn::Undefined,
            };
            Insn::DataProc2 { sf, op, rd, rn, rm }
        }
        _ if op2 & 0b1000 != 0 => {
            if bits(insn, 30, 29) != 0 {
                return Insn::Undefined;
            }
            let o0 = bit(insn, 15);
            let ra = reg(insn, 10);
            let op = match (bits(insn, 23, 21), o0) {
                (0b000, false) => DataProc3Op::Madd,
                (0b000, true) => DataProc3Op::Msub,
                (0b001, false) if sf => DataProc3Op::Smaddl,
                (0b001, true) if sf => DataProc3Op::Smsubl,
                (0b010, false) if sf => DataProc3Op::Smulh,
                (0b101, false) if sf => DataProc3Op::Umaddl,
                (0b101, true) if sf => DataProc3Op::Umsubl,
                (0b110, false) if sf => DataProc3Op::Umulh,
                _ => return Insn::Undefined,
            };
            Insn::DataProc3 { sf, op, rd, rn, rm, ra }
        }
        _ => Insn::Undefined,
    }
}

// ---- AdvSIMD structure loads/stores & Data Processing (SIMD and FP) ----

fn decode_simd_load_store_struct(insn: u32) -> Insn {
    if bit(insn, 31) {
        return Insn::Undefined;
    }
    let op_hi = bits(insn, 29, 24);
    if op_hi != 0b001100 && op_hi != 0b001101 {
        return Insn::Undefined;
    }
    let is_single = op_hi == 0b001101;
    let post = bit(insn, 23);
    let l = bit(insn, 22);
    let r = bit(insn, 21);
    let rm = bits(insn, 20, 16);
    if !post && rm != 0 {
        return Insn::Undefined;
    }
    let size = bits(insn, 11, 10);
    let q = bit(insn, 30);
    if !is_single {
        // Multiple structures: `0 Q 001100 post L 0 Rm opcode size Rn Rt`.
        if r {
            return Insn::Undefined;
        }
        let opcode = bits(insn, 15, 12);
        let ok = match opcode {
            0b0000 | 0b0100 | 0b1000 => !(size == 3 && !q),
            0b0010 | 0b0110 | 0b0111 | 0b1010 => true,
            _ => false,
        };
        if !ok {
            return Insn::Undefined;
        }
        return Insn::SimdLoadStoreStruct { word: insn };
    }
    // Single structure (`LD1..4`/`ST1..4` lane) or replicate (`LD1R..4R`): `0 Q 001101 post L R Rm opcode S size Rn Rt`.
    let opcode = bits(insn, 15, 13);
    let s = bit(insn, 12);
    match opcode >> 1 {
        0b00 => {
            // 8-bit lane
        }
        0b01 => {
            // 16-bit lane: size[0] == 0
            if (size & 1) != 0 {
                return Insn::Undefined;
            }
        }
        0b10 => {
            // 32-bit (size=00) or 64-bit (size=01, S=0)
            if (size & 2) != 0 || ((size & 1) != 0 && s) {
                return Insn::Undefined;
            }
        }
        0b11 => {
            // LD1R..4R (load and replicate): L == 1, S == 0.
            if !l || s {
                return Insn::Undefined;
            }
        }
        _ => return Insn::Undefined,
    }
    Insn::SimdLoadStoreStruct { word: insn }
}

fn simd_three_same_exact(u: bool, q: bool, size: u32, opcode: u32) -> bool {
    let bhs = size < 3;
    let bhs_or_qd = bhs || q;
    let hs = size == 1 || size == 2;
    let fp_ok = !((size & 1) == 1 && !q);
    match (u, opcode) {
        (
            false,
            0b00000 | 0b00010 | 0b00100 | 0b01100 | 0b01101 | 0b01110 | 0b01111 | 0b10010 | 0b10011 | 0b10100 | 0b10101,
        ) => bhs,
        (false, 0b00001 | 0b00101 | 0b00110 | 0b00111 | 0b01000..=0b01011 | 0b10000 | 0b10001 | 0b10111) => bhs_or_qd,
        (false, 0b00011) => true, // AND/BIC/ORR/ORN
        (false, 0b10110) => hs,   // SQDMULH
        // FP (U=0): bit 23 (size[1]) = op variant, bit 22 (size[0]) = sz (0=S, 1=D).
        (false, 0b11000) => fp_ok,                    // FMAXNM / FMINNM
        (false, 0b11001) => fp_ok,                    // FADD / FSUB
        (false, 0b11010) => fp_ok,                    // FMLA / FMLS
        (false, 0b11011) => fp_ok && (size & 2) == 0, // FMULX (wait: check below)
        (false, 0b11100) => fp_ok && (size & 2) == 0, // FCMEQ (sz_hi=0 only)
        (false, 0b11101) => false,                    // unallocated (FRECPS/FRSQRTS is 11111, FMAX/FMIN is 11110)
        (false, 0b11110) => fp_ok,                    // FRECPS / FRSQRTS
        (false, 0b11111) => fp_ok,                    // FMAXP / FMINP? check!
        (true, 0b00000 | 0b00010 | 0b00100 | 0b01100 | 0b01101 | 0b01110 | 0b01111 | 0b10010 | 0b10100 | 0b10101) => {
            bhs
        }
        (true, 0b00001 | 0b00101 | 0b00110 | 0b00111 | 0b01000..=0b01011 | 0b10000 | 0b10001) => bhs_or_qd,
        (true, 0b00011) => true,                     // EOR/BSL/BIT/BIF
        (true, 0b10011) => size == 0,                // PMUL
        (true, 0b10110) => hs,                       // SQRDMULH
        (true, 0b11000) => fp_ok,                    // FMAXNMP / FMINNMP
        (true, 0b11001) => false,                    // unallocated (FADDP is 11010 with size[1]=0)
        (true, 0b11010) => fp_ok,                    // FADDP (size[1]=0) / FABD (size[1]=1)
        (true, 0b11011) => fp_ok && (size & 2) == 0, // FMULX
        (true, 0b11100) => fp_ok,                    // FCMGE / FCMGT
        (true, 0b11101) => fp_ok,                    // FACGE / FACGT
        (true, 0b11110) => fp_ok,                    // FMAXP / FMINP
        (true, 0b11111) => fp_ok && (size & 2) == 0, // FDIV
        _ => false,
    }
}

fn simd_three_diff_valid(u: bool, size: u32, opcode: u32) -> bool {
    let bhs = size < 3;
    let hs = size == 1 || size == 2;
    match (u, opcode) {
        (false, 0b0000..=0b0011) => bhs,           // SADDL/SADDW/SSUBL/SSUBW
        (false, 0b0100) => bhs,                    // ADDHN
        (false, 0b0101) => bhs,                    // SABAL
        (false, 0b0110) => bhs,                    // SUBHN
        (false, 0b0111) => bhs,                    // SABDL
        (false, 0b1000) => bhs,                    // SMLAL
        (false, 0b1001) => hs,                     // SQDMLAL
        (false, 0b1010) => bhs,                    // SMLSL
        (false, 0b1011) => hs,                     // SQDMLSL
        (false, 0b1100) => bhs,                    // SMULL
        (false, 0b1101) => hs,                     // SQDMULL
        (false, 0b1110) => size == 0 || size == 3, // PMULL (8-bit or 64-bit)
        (true, 0b0000..=0b0011) => bhs,            // UADDL/UADDW/USUBL/USUBW
        (true, 0b0100) => bhs,                     // RADDHN
        (true, 0b0101) => bhs,                     // UABAL
        (true, 0b0110) => bhs,                     // RSUBHN
        (true, 0b0111) => bhs,                     // UABDL
        (true, 0b1000) => bhs,                     // UMLAL
        (true, 0b1010) => bhs,                     // UMLSL
        (true, 0b1100) => bhs,                     // UMULL
        _ => false,
    }
}

fn simd_two_reg_misc_valid(u: bool, q: bool, size: u32, opcode: u32) -> bool {
    let bhs = size < 3;
    let bhs_or_qd = bhs || q;
    let fp_ok = !((size & 1) == 1 && !q);
    let fp_sized = fp_ok && (size & 2) != 0; // FP form with size[1] == 1
    let fp_small = fp_ok && (size & 2) == 0; // FP form with size[1] == 0
    let fp_or_size2 = fp_small || size == 2; // FCVTAS/FCVTAU or URECPE/URSQRTE
    match (u, opcode) {
        (false, 0b00000) => bhs,         // REV64
        (false, 0b00001) => size == 0,   // REV16
        (false, 0b00010) => bhs,         // SADDLP
        (false, 0b00011) => bhs_or_qd,   // SUQADD
        (false, 0b00100) => size < 3,    // CLS
        (false, 0b00101) => size == 0,   // CNT
        (false, 0b00110) => bhs,         // SADALP
        (false, 0b00111) => bhs_or_qd,   // SQABS
        (false, 0b01000) => bhs_or_qd,   // CMGT #0
        (false, 0b01001) => bhs_or_qd,   // CMEQ #0
        (false, 0b01010) => bhs_or_qd,   // CMLT #0
        (false, 0b01011) => bhs_or_qd,   // ABS
        (false, 0b01100) => fp_sized,    // FCMGT #0 (size[1]=1)
        (false, 0b01101) => fp_sized,    // FCMEQ #0 (size[1]=1)
        (false, 0b01110) => fp_sized,    // FCMLT #0 (size[1]=1)
        (false, 0b01111) => fp_sized,    // FABS (size[1]=1)
        (false, 0b10010) => bhs,         // XTN
        (false, 0b10100) => bhs,         // SQXTN
        (false, 0b10110) => size < 2,    // FCVTN / FCVTN2
        (false, 0b10111) => size < 2,    // FCVTL / FCVTL2
        (false, 0b11000) => fp_ok,       // FRINTN / FRINTP
        (false, 0b11001) => fp_ok,       // FRINTM / FRINTZ
        (false, 0b11010) => fp_ok,       // FCVTNS/FCVTPS
        (false, 0b11011) => fp_ok,       // FCVTMS/FCVTZS
        (false, 0b11100) => fp_or_size2, // FCVTAS (size[1]=0) / URECPE (size[1]=1)
        (false, 0b11101) => fp_ok,       // SCVTF (size[1]=0) / FRECPE (size[1]=1)
        (false, 0b11110) => false,       // unallocated
        (false, 0b11111) => false,       // unallocated
        (true, 0b00000) => size < 2,     // REV32 (B/H only)
        (true, 0b00010) => bhs,          // UADDLP
        (true, 0b00011) => bhs_or_qd,    // USQADD
        (true, 0b00100) => size < 3,     // CLZ
        (true, 0b00101) => size <= 1,    // NOT (size=0) / RBIT (size=1)
        (true, 0b00110) => bhs,          // UADALP
        (true, 0b00111) => bhs_or_qd,    // SQNEG
        (true, 0b01000) => bhs_or_qd,    // CMGE #0
        (true, 0b01001) => bhs_or_qd,    // CMLE #0
        (true, 0b01011) => bhs_or_qd,    // NEG
        (true, 0b01100) => fp_sized,     // FCMGE #0 (size[1]=1)
        (true, 0b01101) => fp_sized,     // FCMLE #0 (size[1]=1)
        (true, 0b01111) => fp_sized,     // FNEG (size[1]=1)
        (true, 0b10010) => bhs,          // SQXTUN
        (true, 0b10011) => bhs,          // SHLL
        (true, 0b10100) => bhs,          // UQXTN
        (true, 0b10110) => size == 1,    // FCVTXN / FCVTXN2
        (true, 0b11000) => fp_small,     // FRINTA
        (true, 0b11001) => fp_ok,        // FRINTX / FRINTI
        (true, 0b11010) => fp_ok,        // FCVTNU / FCVTPU
        (true, 0b11011) => fp_ok,        // FCVTMU / FCVTZU
        (true, 0b11100) => fp_or_size2,  // FCVTAU (size[1]=0) / URSQRTE (size[1]=1)
        (true, 0b11101) => fp_ok,        // UCVTF (size[1]=0) / FRSQRTE (size[1]=1)
        (true, 0b11110) => false,        // unallocated
        (true, 0b11111) => fp_sized,     // FSQRT (size[1]=1)
        _ => false,
    }
}

fn simd_across_lanes_valid(u: bool, q: bool, size: u32, opcode: u32) -> bool {
    match (u, opcode) {
        (false, 0b00011 | 0b11011) => (size < 2) || (size == 2 && q), // SADDLV/ADDV
        (true, 0b00011) => (size < 2) || (size == 2 && q),            // UADDLV
        (_, 0b01010 | 0b11010) => (size < 2) || (size == 2 && q),     // SMAXV/SMINV/UMAXV/UMINV
        (false, 0b01100 | 0b01111) => (size & 1) == 0,                // FP16 FMAXV/FMINV
        (true, 0b01100 | 0b01111) => q && (size & 1) == 0,            // FMAXNMV/FMINNMV/FMAXV/FMINV
        _ => false,
    }
}

fn simd_indexed_valid(u: bool, q: bool, size: u32, opcode: u32, l: bool) -> bool {
    let hs = size == 1 || size == 2;
    let fp_ok = (size == 0) || (size == 2) || (size == 3 && q && !l);
    match (u, opcode) {
        (true, 0b0000 | 0b0100) => hs,              // MLA/MLS
        (false, 0b1000) => hs,                      // MUL
        (false, 0b0010 | 0b0110 | 0b1010) => hs,    // SMLAL/SMLSL/SMULL
        (false, 0b0011 | 0b0111 | 0b1011) => hs,    // SQDMLAL/SQDMLSL/SQDMULL
        (false, 0b1100 | 0b1101) => hs,             // SQDMULH/SQRDMULH
        (false, 0b0001 | 0b0101 | 0b1001) => fp_ok, // FMLA/FMLS/FMUL
        (true, 0b0010 | 0b0110 | 0b1010) => hs,     // UMLAL/UMLSL/UMULL
        (true, 0b1001) => fp_ok,                    // FMULX
        (false | true, 0b1110) => size == 2,        // SDOT/UDOT (by element)
        _ => false,
    }
}

fn simd_shift_imm_valid(u: bool, q: bool, immh: u32, opcode: u32) -> bool {
    if immh == 0 || ((immh & 0b1000) != 0 && !q) {
        return false;
    }
    let narrow_ok = immh < 8;
    match (u, opcode) {
        (false, 0b00000 | 0b00010 | 0b00100 | 0b00110 | 0b01010 | 0b01110) => true, // SSHR..SQSHL
        (false, 0b10000..=0b10011) => narrow_ok,                                    // SHRN/RSHRN/SQSHRN/SQRSHRN
        (false, 0b10100) => narrow_ok,                                              // SSHLL
        (false, 0b11100 | 0b11111) => immh >= 2,                                    // SCVTF / FCVTZS
        (true, 0b00000 | 0b00010 | 0b00100 | 0b00110 | 0b01000 | 0b01010 | 0b01100 | 0b01110) => true, // USHR..UQSHL
        (true, 0b10000..=0b10011) => narrow_ok,                                     // SQSHRUN/SQRSHRUN/UQSHRN/UQRSHRN
        (true, 0b10100) => narrow_ok,                                               // USHLL
        (true, 0b11100 | 0b11111) => immh >= 2,                                     // UCVTF / FCVTZU
        _ => false,
    }
}

fn simd_mod_imm_valid(q: bool, op: bool, cmode: u32) -> bool {
    match (op, cmode) {
        (false, _) => true,
        (true, 0b0000..=0b1011) => true, // MVNI/BIC
        (true, 0b1100 | 0b1101) => true, // MVNI MSL #8/#16
        (true, 0b1110) => true,          // MOVI 64-bit
        (true, 0b1111) => q,             // FMOV 64-bit (Q=1 only)
        _ => false,
    }
}

fn simd_copy_valid(q: bool, op: bool, imm5: u32, imm4: u32) -> bool {
    if (imm5 & 0b01111) == 0 {
        return false;
    }
    if op {
        return q; // INS (element)
    }
    match imm4 {
        // DUP (element) and DUP (general): D requires Q=1
        0b0000 | 0b0001 => (imm5.trailing_zeros() < 3) || q,
        0b0011 => q, // INS (general)
        0b0101 => {
            // SMOV: B/H -> W or X, S -> X only
            let tz = imm5.trailing_zeros();
            tz < 2 || (tz == 2 && q)
        }
        0b0111 => {
            // UMOV: B/H/S -> W (Q=0), D -> X (Q=1)
            let tz = imm5.trailing_zeros();
            (tz < 3 && !q) || (tz == 3 && q)
        }
        _ => false,
    }
}

fn decode_simd_scalar(insn: u32) -> Insn {
    let u = bit(insn, 29);
    let b24 = bit(insn, 24);
    let b23 = bit(insn, 23);
    let b21 = bit(insn, 21);
    let size = bits(insn, 23, 22);
    let op_hi = bits(insn, 31, 30);
    if op_hi != 0b01 {
        return Insn::Undefined;
    }
    if !b24 {
        // Check SHA1/SHA256 first (`01011110 00...`, U == 0, size == 0).
        if !u && size == 0 {
            if !b21 && !bit(insn, 15) && bits(insn, 11, 10) == 0b00 {
                let op = bits(insn, 14, 12);
                return match op {
                    0b000..=0b011 => Insn::FpSimd {
                        kind: FpSimdKind::Sha1,
                        word: insn,
                    },
                    0b100..=0b110 => Insn::FpSimd {
                        kind: FpSimdKind::Sha256,
                        word: insn,
                    },
                    _ => Insn::Undefined,
                };
            }
            if b21 && bits(insn, 20, 17) == 0b0100 && bits(insn, 11, 10) == 0b10 {
                let op = bits(insn, 16, 12);
                return match op {
                    0b00000 | 0b00001 => Insn::FpSimd {
                        kind: FpSimdKind::Sha1,
                        word: insn,
                    },
                    0b00010 => Insn::FpSimd {
                        kind: FpSimdKind::Sha256,
                        word: insn,
                    },
                    _ => Insn::Undefined,
                };
            }
        }
        // Scalar Copy (DUP element): `01 0 11110 000 imm5 00000 1 Rn Rd`.
        if !u && bits(insn, 23, 21) == 0 && bits(insn, 15, 10) == 0b000001 {
            // The lowest set bit of `imm5<3:0>` is the element size.
            if bits(insn, 19, 16) == 0 {
                return Insn::Undefined;
            }
            return Insn::FpSimd {
                kind: FpSimdKind::SimdCopy,
                word: insn,
            };
        }
        // Scalar pairwise: `01 U 11110 size 11000 opcode 10 Rn Rd`.
        if b21 && bits(insn, 20, 17) == 0b1000 && bits(insn, 11, 10) == 0b10 {
            let opc = bits(insn, 16, 12);
            let ok = match (u, opc) {
                (false, 0b11011) => size == 3,                 // ADDP
                (false, 0b01100 | 0b01111) => (size & 1) == 0, // FP16 FMAXNMP/FMAXP
                (false, 0b01101) => size == 0,                 // FP16 FADDP
                (true, 0b01100 | 0b01111) => true,             // FMAXNMP/FMINNMP/FMAXP/FMINP
                (true, 0b01101) => (size & 2) == 0,            // FADDP
                _ => false,
            };
            if ok {
                return Insn::FpSimd {
                    kind: FpSimdKind::SimdScalarPairwise,
                    word: insn,
                };
            }
        }
        // Scalar two-reg misc (FP16): `01 U 11110 x 111100 opcode 10 Rn Rd`.
        if bits(insn, 22, 17) == 0b111100 && bits(insn, 11, 10) == 0b10 {
            let opc = bits(insn, 16, 12);
            let v = b23;
            #[allow(clippy::match_like_matches_macro)]
            let ok = match (u, v, opc) {
                (false, false, 0b11010)
                | (false, true, 0b11010)
                | (false, false, 0b11011)
                | (false, true, 0b11011)
                | (true, false, 0b11010)
                | (true, true, 0b11010)
                | (true, false, 0b11011)
                | (true, true, 0b11011)
                | (false, false, 0b11100)
                | (true, false, 0b11100)
                | (false, false, 0b11101)
                | (true, false, 0b11101)
                | (false, true, 0b11101)
                | (true, true, 0b11101)
                | (false, true, 0b11111)
                | (false, true, 0b01100)
                | (true, true, 0b01100)
                | (false, true, 0b01101)
                | (true, true, 0b01101)
                | (false, true, 0b01110) => true,
                _ => false,
            };
            if ok {
                return Insn::FpSimd {
                    kind: FpSimdKind::SimdScalarTwoRegMisc,
                    word: insn,
                };
            }
            return Insn::Undefined;
        }
        // Scalar two-reg misc: `01 U 11110 size 10000 opcode 10 Rn Rd`.
        if b21 && bits(insn, 20, 17) == 0b0000 && bits(insn, 11, 10) == 0b10 {
            let opc = bits(insn, 16, 12);
            let ok = match (u, opc) {
                (false, 0b00011 | 0b00111 | 0b11010 | 0b11011 | 0b11101) => true,
                (false, 0b01000..=0b01011) => size == 3, // CMGT/CMEQ/CMLT #0, ABS (D)
                (false, 0b01100 | 0b01101 | 0b01110 | 0b11111) => size >= 2, // FCMGT/EQ/LT #0, FRECPX
                (false, 0b10100) => size < 3,            // SQXTN
                (false, 0b11100) => size < 2,            // FCVTAS
                (true, 0b00011 | 0b00111 | 0b11010 | 0b11011 | 0b11101) => true,
                (true, 0b01000 | 0b01001 | 0b01011) => size == 3, // CMGE/CMLE #0, NEG (D)
                (true, 0b01100 | 0b01101) => size >= 2,           // FCMGE/FCMLE #0
                (true, 0b10010 | 0b10100) => size < 3,            // SQXTUN / UQXTN
                (true, 0b10110) => size == 1,                     // FCVTXN (Sd, Dn)
                (true, 0b11100) => size < 2,                      // FCVTAU
                _ => false,
            };
            if !ok {
                return Insn::Undefined;
            }
            return Insn::FpSimd {
                kind: FpSimdKind::SimdScalarTwoRegMisc,
                word: insn,
            };
        }
        // Scalar three-different: `01 U 11110 size 1 Rm opcode 00 Rn Rd` (`SQDMLAL`/`SQDMLSL`/`SQDMULL`).
        if !u && b21 && bits(insn, 11, 10) == 0b00 {
            let opc = bits(insn, 15, 12);
            if matches!(opc, 0b1001 | 0b1011 | 0b1101) && (size == 1 || size == 2) {
                return Insn::FpSimd {
                    kind: FpSimdKind::SimdThreeDiff,
                    word: insn,
                };
            }
            return Insn::Undefined;
        }
        // Scalar three-same (FP16): bit21=0, bit22=1, opcode in bits 13:11.
        if !b21 && bit(insn, 22) && bit(insn, 10) && bits(insn, 15, 14) == 0 {
            let opc = bits(insn, 13, 11);
            let v = b23;
            #[allow(clippy::match_like_matches_macro)]
            let ok = match (u, v, opc) {
                (false, false, 0b011)
                | (false, false, 0b100)
                | (false, false, 0b111)
                | (false, true, 0b111)
                | (true, true, 0b010)
                | (true, false, 0b100)
                | (true, true, 0b100)
                | (true, false, 0b101)
                | (true, true, 0b101) => true,
                _ => false,
            };
            if ok {
                return Insn::FpSimd {
                    kind: FpSimdKind::SimdScalarThreeSame,
                    word: insn,
                };
            }
            return Insn::Undefined;
        }
        // Scalar three-same: `01 U 11110 size 1 Rm opcode 1 Rn Rd`.
        if b21 && bit(insn, 10) {
            let opc = bits(insn, 15, 11);
            let ok = match (u, opc) {
                (false, 0b00001 | 0b00101 | 0b00110 | 0b00111 | 0b01000..=0b01011 | 0b10000 | 0b10001) => {
                    size == 3 || matches!(opc, 0b00001 | 0b00101 | 0b01001 | 0b01011)
                }
                (false, 0b10110) => size == 1 || size == 2,    // SQDMULH
                (false, 0b11011 | 0b11100) => (size & 2) == 0, // FMULX / FCMEQ
                (false, 0b11111) => true,                      // FRECPS / FRSQRTS
                (true, 0b00001 | 0b00101 | 0b01001 | 0b01011) => true,
                (true, 0b00110 | 0b00111 | 0b01000 | 0b01010 | 0b10000 | 0b10001) => size == 3,
                (true, 0b10110) => size == 1 || size == 2, // SQRDMULH
                (true, 0b11010) => (size & 2) != 0,        // FABD (size[1]=1)
                (true, 0b11100 | 0b11101) => true,         // FCMGE/FCMGT/FACGE/FACGT
                _ => false,
            };
            if !ok {
                return Insn::Undefined;
            }
            return Insn::FpSimd {
                kind: FpSimdKind::SimdScalarThreeSame,
                word: insn,
            };
        }
        return Insn::Undefined;
    }

    // b24 == 1:
    // Scalar shift by immediate: `01 U 11111 0 immh immb opcode 1 Rn Rd`.
    if !b23 && bit(insn, 10) && bits(insn, 22, 19) != 0 {
        let immh = bits(insn, 22, 19);
        let opc = bits(insn, 15, 11);
        let ok = match (u, opc) {
            (false, 0b00000 | 0b00010 | 0b00100 | 0b00110 | 0b01010) => immh >= 8,
            (false, 0b01110) => true, // SQSHL (B/H/S/D)
            (false, 0b10010 | 0b10011) => immh < 8,
            (false, 0b11100 | 0b11111) => immh >= 2,
            (true, 0b00000 | 0b00010 | 0b00100 | 0b00110 | 0b01000 | 0b01010) => immh >= 8,
            (true, 0b01100 | 0b01110) => true, // SQSHLU / UQSHL (B/H/S/D)
            (true, 0b10000..=0b10011) => immh < 8,
            (true, 0b11100 | 0b11111) => immh >= 2,
            _ => false,
        };
        if !ok {
            return Insn::Undefined;
        }
        return Insn::FpSimd {
            kind: FpSimdKind::SimdScalarShiftImm,
            word: insn,
        };
    }
    // Scalar x indexed element: `01 U 11111 size L M Rm opcode H 0 Rn Rd`.
    if !bit(insn, 10) {
        let opc = bits(insn, 15, 12);
        let l = bit(insn, 21);
        let hs = size == 1 || size == 2;
        let fp_ok = size == 0 || size == 2 || (size == 3 && !l);
        let ok = match (u, opc) {
            (false, 0b0011 | 0b0111 | 0b1011 | 0b1100 | 0b1101) => hs,
            (false, 0b0001 | 0b0101 | 0b1001) => fp_ok,
            (true, 0b1001) => fp_ok,
            _ => false,
        };
        if !ok {
            return Insn::Undefined;
        }
        return Insn::FpSimd {
            kind: FpSimdKind::SimdScalarIndexed,
            word: insn,
        };
    }
    Insn::Undefined
}

fn data_processing_fp_simd(insn: u32) -> Insn {
    if bits(insn, 27, 25) != 0b111 {
        return Insn::Undefined;
    }

    // ---- Bit 28 == 1: Scalar FP OR AdvSIMD Scalar / Crypto SHA ----
    if bit(insn, 28) {
        if bit(insn, 30) {
            return decode_simd_scalar(insn);
        }
        if bit(insn, 24) {
            // FP data-processing (3 source): `M 0 S 11111 type o1 Rm o0 Ra Rn Rd`.
            if bit(insn, 31) || bit(insn, 29) || bits(insn, 23, 22) == 2 {
                return Insn::Undefined;
            }
            return Insn::FpSimd {
                kind: FpSimdKind::Fp3Src,
                word: insn,
            };
        }
        if bit(insn, 29) {
            return Insn::Undefined;
        }
        let ftype = bits(insn, 23, 22);
        if !bit(insn, 21) {
            // FP <-> fixed-point (`sf 0 0 11110 type 0 rmode opcode scale Rn Rd`).
            if ftype == 2 {
                return Insn::Undefined;
            }
            let rmode = bits(insn, 20, 19);
            let opcode = bits(insn, 18, 16);
            let scale = bits(insn, 15, 10);
            if !bit(insn, 31) && scale < 32 {
                return Insn::Undefined;
            }
            let ok = matches!((rmode, opcode), (0b00, 0b010 | 0b011) | (0b11, 0b000 | 0b001));
            if !ok {
                return Insn::Undefined;
            }
            return Insn::FpSimd {
                kind: FpSimdKind::FpCvtFixed,
                word: insn,
            };
        }
        let b11_10 = bits(insn, 11, 10);
        if b11_10 == 0b01 {
            // FP conditional compare (`FCCMP`/`FCCMPE`: bit 4 is `op`).
            if bit(insn, 31) || ftype == 2 {
                return Insn::Undefined;
            }
            return Insn::FpSimd {
                kind: FpSimdKind::FpCcmp,
                word: insn,
            };
        }
        if b11_10 == 0b10 {
            // FP data-processing (2 source).
            if bit(insn, 31) || ftype == 2 || bits(insn, 15, 12) > 0b1000 {
                return Insn::Undefined;
            }
            return Insn::FpSimd {
                kind: FpSimdKind::Fp2Src,
                word: insn,
            };
        }
        if b11_10 == 0b11 {
            // FP conditional select (`FCSEL`).
            if bit(insn, 31) || ftype == 2 {
                return Insn::Undefined;
            }
            return Insn::FpSimd {
                kind: FpSimdKind::FpCsel,
                word: insn,
            };
        }
        // `b11_10 == 0b00`:
        let b15_10 = bits(insn, 15, 10);
        if b15_10 == 0b000000 {
            // FP <-> integer (`FCVT*`, `SCVTF`, `UCVTF`, `FMOV`).
            let sf = bit(insn, 31);
            let rmode = bits(insn, 20, 19);
            let opcode = bits(insn, 18, 16);
            let ok = match (rmode, opcode) {
                (0b00, 0b000..=0b101) => ftype != 2,
                (0b00, 0b110 | 0b111) => (ftype == 0 && !sf) || (ftype == 1 && sf) || (ftype == 3),
                (0b01, 0b000 | 0b001) | (0b10, 0b000 | 0b001) | (0b11, 0b000 | 0b001) => ftype != 2,
                (0b01, 0b110 | 0b111) => ftype == 2 && sf,
                _ => false,
            };
            if !ok {
                return Insn::Undefined;
            }
            return Insn::FpSimd {
                kind: FpSimdKind::FpCvtInt,
                word: insn,
            };
        }
        if bit(insn, 31) {
            return Insn::Undefined;
        }
        if b15_10 & 0b011111 == 0b010000 {
            // FP data-processing (1 source): `0 0 0 11110 type 1 opcode[5:0] 10000 Rn Rd`.
            let opc = bits(insn, 20, 15);
            if ftype == 2 {
                return Insn::Undefined;
            }
            let ok = match opc {
                0b000000..=0b000011 | 0b001000..=0b001100 | 0b001110 | 0b001111 => ftype != 2,
                0b000100 => ftype != 0,
                0b000101 => ftype != 1,
                0b000111 => ftype != 3,
                _ => false,
            };
            if !ok {
                return Insn::Undefined;
            }
            return Insn::FpSimd {
                kind: FpSimdKind::Fp1Src,
                word: insn,
            };
        }
        if b15_10 == 0b001000 {
            // FP compare (`FCMP`/`FCMPE`).
            if ftype == 2 || bits(insn, 2, 0) != 0 || (bit(insn, 3) && bits(insn, 20, 16) != 0) {
                return Insn::Undefined;
            }
            return Insn::FpSimd {
                kind: FpSimdKind::FpCmp,
                word: insn,
            };
        }
        if (b15_10 & 0b000111) == 0b000100 {
            // FP immediate (`FMOV Sd/Dd, #imm8`): `0 0 0 11110 type 1 imm8 100 00000 Rd`.
            if ftype == 2 || bits(insn, 9, 5) != 0 {
                return Insn::Undefined;
            }
            return Insn::FpSimd {
                kind: FpSimdKind::FpImm,
                word: insn,
            };
        }
        return Insn::Undefined;
    }

    // ---- Bit 28 == 0: Crypto AES (`0x4E28...`) & AdvSIMD Vector ----
    if bit(insn, 31) {
        return Insn::Undefined;
    }
    let q = bit(insn, 30);
    let u = bit(insn, 29);
    let b24 = bit(insn, 24);
    let b23 = bit(insn, 23);
    let b21 = bit(insn, 21);
    let size = bits(insn, 23, 22);

    // AES: `01001110 00101000 001xx 10 Rn Rd`
    if q && !u && !b24 && size == 0 && b21 && bits(insn, 20, 17) == 0b0100 && bits(insn, 11, 10) == 0b10 {
        let op = bits(insn, 16, 12);
        if matches!(op, 0b00100..=0b00111) {
            return Insn::FpSimd {
                kind: FpSimdKind::Aes,
                word: insn,
            };
        }
    }

    // Table lookup (`TBL`/`TBX`): `0 Q 0 01110 000 Rm 0 len op 00 Rn Rd`
    if !u && !b24 && size == 0 && !b21 && !bit(insn, 15) && bits(insn, 11, 10) == 0 {
        return Insn::FpSimd {
            kind: FpSimdKind::SimdTbl,
            word: insn,
        };
    }
    // EXT: `0 Q 1 01110 000 Rm 0 imm4 0 Rn Rd`
    if u && !b24 && bits(insn, 23, 21) == 0 && !bit(insn, 15) && !bit(insn, 10) {
        if !q && bit(insn, 14) {
            return Insn::Undefined;
        }
        return Insn::FpSimd {
            kind: FpSimdKind::SimdExt,
            word: insn,
        };
    }
    // Copy (`DUP`/`INS`/`SMOV`/`UMOV`): `0 Q op 01110 000 imm5 0 imm4 1 Rn Rd`
    if !b24 && bits(insn, 23, 21) == 0 && !bit(insn, 15) && bit(insn, 10) {
        if !simd_copy_valid(q, u, bits(insn, 20, 16), bits(insn, 14, 11)) {
            return Insn::Undefined;
        }
        return Insn::FpSimd {
            kind: FpSimdKind::SimdCopy,
            word: insn,
        };
    }
    // Permute (`UZP1/2`, `TRN1/2`, `ZIP1/2`): `0 Q 0 01110 size 0 Rm 0 opc 10 Rn Rd`
    if !u && !b24 && !b21 && !bit(insn, 15) && bits(insn, 11, 10) == 0b10 {
        let opc = bits(insn, 14, 12);
        if opc == 0 || opc == 4 || opc > 7 || (size == 3 && !q) {
            return Insn::Undefined;
        }
        return Insn::FpSimd {
            kind: FpSimdKind::SimdPermute,
            word: insn,
        };
    }
    // Across lanes: `0 Q U 01110 size 11000 opcode 10 Rn Rd`
    if !b24 && b21 && bits(insn, 20, 17) == 0b1000 && bits(insn, 11, 10) == 0b10 {
        if !simd_across_lanes_valid(u, q, size, bits(insn, 16, 12)) {
            return Insn::Undefined;
        }
        return Insn::FpSimd {
            kind: FpSimdKind::SimdAcrossLanes,
            word: insn,
        };
    }
    // Two-reg misc (FP16): `0 Q U 01110 x 111100 opcode 10 Rn Rd`
    if !b24 && bits(insn, 22, 17) == 0b111100 && bits(insn, 11, 10) == 0b10 {
        let opc = bits(insn, 16, 12);
        let v = b23;
        #[allow(clippy::match_like_matches_macro)]
        let ok = match (u, v, opc) {
            (false, true, 0b01111)
            | (true, true, 0b01111)
            | (false, false, 0b11000)
            | (false, true, 0b11000)
            | (true, false, 0b11000)
            | (false, false, 0b11001)
            | (false, true, 0b11001)
            | (true, false, 0b11001)
            | (true, true, 0b11001)
            | (false, false, 0b11010)
            | (false, true, 0b11010)
            | (true, false, 0b11010)
            | (true, true, 0b11010)
            | (false, false, 0b11011)
            | (false, true, 0b11011)
            | (true, false, 0b11011)
            | (true, true, 0b11011)
            | (false, false, 0b11100)
            | (true, false, 0b11100)
            | (false, false, 0b11101)
            | (true, false, 0b11101)
            | (false, true, 0b11101)
            | (true, true, 0b11101)
            | (true, true, 0b11111)
            | (false, true, 0b01100)
            | (true, true, 0b01100)
            | (false, true, 0b01101)
            | (true, true, 0b01101)
            | (false, true, 0b01110) => true,
            _ => false,
        };
        if ok {
            return Insn::FpSimd {
                kind: FpSimdKind::SimdTwoRegMisc,
                word: insn,
            };
        }
        return Insn::Undefined;
    }
    // Two-reg misc: `0 Q U 01110 size 10000 opcode 10 Rn Rd`
    if !b24 && b21 && bits(insn, 20, 17) == 0b0000 && bits(insn, 11, 10) == 0b10 {
        if !simd_two_reg_misc_valid(u, q, size, bits(insn, 16, 12)) {
            return Insn::Undefined;
        }
        return Insn::FpSimd {
            kind: FpSimdKind::SimdTwoRegMisc,
            word: insn,
        };
    }
    // Three different: `0 Q U 01110 size 1 Rm opcode 00 Rn Rd`
    if !b24 && b21 && bits(insn, 11, 10) == 0b00 {
        if !simd_three_diff_valid(u, size, bits(insn, 15, 12)) {
            return Insn::Undefined;
        }
        return Insn::FpSimd {
            kind: FpSimdKind::SimdThreeDiff,
            word: insn,
        };
    }
    // Dot product (vector): `0 Q U 01110 10 0 Rm 100101 Rn Rd` (`SDOT`/`UDOT`).
    if !b24 && !b21 && size == 2 && bits(insn, 15, 10) == 0b100101 {
        return Insn::FpSimd {
            kind: FpSimdKind::SimdThreeSame,
            word: insn,
        };
    }
    // Three same: `0 Q U 01110 size 1 Rm opcode 1 Rn Rd`
    if !b24 && b21 && bit(insn, 10) {
        if !simd_three_same_exact(u, q, size, bits(insn, 15, 11)) {
            return Insn::Undefined;
        }
        return Insn::FpSimd {
            kind: FpSimdKind::SimdThreeSame,
            word: insn,
        };
    }
    // Advanced SIMD three same (FP16): bit21=0, bit22=1, opcode in bits 13:11, bit23 variant.
    if !b24 && !b21 && bit(insn, 22) && bit(insn, 10) && bits(insn, 15, 14) == 0 {
        let opc = bits(insn, 13, 11);
        let v = b23;
        #[allow(clippy::match_like_matches_macro)]
        let ok = match (u, v, opc) {
            (false, false, 0b000)
            | (false, true, 0b000)
            | (true, false, 0b000)
            | (true, true, 0b000)
            | (false, false, 0b001)
            | (false, true, 0b001)
            | (false, false, 0b010)
            | (false, true, 0b010)
            | (true, false, 0b010)
            | (true, true, 0b010)
            | (false, false, 0b011)
            | (true, false, 0b011)
            | (false, false, 0b100)
            | (true, false, 0b100)
            | (true, true, 0b100)
            | (true, false, 0b101)
            | (true, true, 0b101)
            | (false, false, 0b110)
            | (false, true, 0b110)
            | (true, false, 0b110)
            | (true, true, 0b110)
            | (false, false, 0b111)
            | (false, true, 0b111)
            | (true, false, 0b111) => true,
            _ => false,
        };
        if ok {
            return Insn::FpSimd {
                kind: FpSimdKind::SimdThreeSame,
                word: insn,
            };
        }
        return Insn::Undefined;
    }
    // Modified imm (FP16 FMOV immediate): cmode=1111, bits11:10=11, op=0.
    if b24
        && !b23
        && !b21
        && bits(insn, 11, 10) == 0b11
        && bits(insn, 22, 19) == 0
        && bits(insn, 15, 12) == 0b1111
        && !u
    {
        return Insn::FpSimd {
            kind: FpSimdKind::SimdModImm,
            word: insn,
        };
    }
    // Modified imm: `0 Q op 01111 0000 abc cmode 01 defgh Rd`
    if b24 && !b23 && !b21 && bits(insn, 11, 10) == 0b01 && bits(insn, 22, 19) == 0 {
        if !simd_mod_imm_valid(q, u, bits(insn, 15, 12)) {
            return Insn::Undefined;
        }
        return Insn::FpSimd {
            kind: FpSimdKind::SimdModImm,
            word: insn,
        };
    }
    // Shift by imm: `0 Q U 01111 0 immh immb opcode 1 Rn Rd`
    if b24 && !b23 && bit(insn, 10) && bits(insn, 22, 19) != 0 {
        if !simd_shift_imm_valid(u, q, bits(insn, 22, 19), bits(insn, 15, 11)) {
            return Insn::Undefined;
        }
        return Insn::FpSimd {
            kind: FpSimdKind::SimdShiftImm,
            word: insn,
        };
    }
    // Vector x indexed element: `0 Q U 01111 size L M Rm opcode H 0 Rn Rd`
    if b24 && !bit(insn, 10) {
        if !simd_indexed_valid(u, q, size, bits(insn, 15, 12), bit(insn, 21)) {
            return Insn::Undefined;
        }
        return Insn::FpSimd {
            kind: FpSimdKind::SimdIndexed,
            word: insn,
        };
    }

    Insn::Undefined
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lrcpc_ldapr_decodes_all_sizes() {
        let cases = [
            (0x38bf_c020, 0, 0, 1),  // ldaprb w0, [x1]
            (0x78bf_c020, 1, 0, 1),  // ldaprh w0, [x1]
            (0xb8bf_c020, 2, 0, 1),  // ldapr w0, [x1]
            (0xf8bf_c020, 3, 0, 1),  // ldapr x0, [x1]
            (0xb8bf_c3e0, 2, 0, 31), // ldapr w0, [sp]
            (0xb8bf_c03f, 2, 31, 1), // ldapr wzr, [x1]
        ];
        for (word, size, rt, rn) in cases {
            assert_eq!(decode(word), Insn::LoadAcquirePc { size, rt, rn }, "word {word:#010x}");
        }
    }

    #[test]
    fn lrcpc_rejects_unallocated_and_lrcpc2() {
        // LDAPR requires Rs=11111, A=1, R=0, o3=1, opc=100.
        for word in [
            0xb8a0_c020, // Rs=0
            0xb83f_c020, // A=0
            0xb8ff_c020, // R=1
            0xb8bf_d020, // opc=101
            0x9940_0020, // ldapur w0, [x1] (FEAT_LRCPC2, not advertised)
            0x9900_0020, // stlur w0, [x1] (FEAT_LRCPC2)
        ] {
            assert_eq!(decode(word), Insn::Undefined, "word {word:#010x}");
        }
    }

    fn fp_simd(kind: FpSimdKind, word: u32) -> Insn {
        Insn::FpSimd { kind, word }
    }

    #[test]
    fn decodes_dot_product() {
        for word in [0x0e82_9420, 0x4e82_9420, 0x2e82_9420, 0x6e82_9420] {
            assert_eq!(decode(word), fp_simd(FpSimdKind::SimdThreeSame, word));
        }
        for word in [0x0f82_e020, 0x0fa2_e020, 0x0f82_e820, 0x0fa2_e820, 0x6fa2_e820] {
            assert_eq!(decode(word), fp_simd(FpSimdKind::SimdIndexed, word));
        }
        // The vector form requires .2S/.4S; the indexed form requires 32-bit destination lanes.
        assert_eq!(decode(0x0e42_9420), Insn::Undefined);
        assert_eq!(decode(0x0f42_e020), Insn::Undefined);
    }

    #[test]
    fn simd_copy_element_sizes() {
        for word in [
            0x0e08_0400, // dup v0.1d, v0.d[0]
            0x0e18_0400, // dup v0.1d, v0.d[1]
            0x0e10_0400, // imm5 = 10000: no element size
            0x4e10_0400,
            0x5e10_0400,
            0x5e00_0400,
            0x0e08_0c00, // dup v0.1d, x0
        ] {
            assert_eq!(decode(word), Insn::Undefined, "word {word:#010x}");
        }
        for word in [
            0x4e08_0400, // dup v0.2d, v0.d[0]
            0x4e18_0400, // dup v0.2d, v0.d[1]
            0x0e04_0400, // dup v0.2s, v0.s[0]
            0x0e01_0400, // dup v0.8b, v0.b[0]
            0x5e08_0400, // dup d0, v0.d[0]
            0x5e18_0400, // dup d0, v0.d[1]
            0x5e01_0400, // dup b0, v0.b[0]
            0x4e08_0c00, // dup v0.2d, x0
            0x4e08_3c00, // umov x0, v0.d[0]
            0x4e04_2c00, // smov x0, v0.s[0]
            0x4e08_1c00, // ins v0.d[0], x0
            0x6e08_0400, // ins v0.d[0], v0.d[0]
        ] {
            assert_eq!(decode(word), fp_simd(FpSimdKind::SimdCopy, word), "word {word:#010x}");
        }
    }
}
