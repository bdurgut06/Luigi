//! A64 decoder: a hand-written decode tree that follows the Arm ARM's "A64 instruction set encoding" tables.
//!
//! Covered: data processing (immediate and register), branches, exception generation, hints, barriers,
//! `MRS`/`MSR` (register form) and the integer loads and stores (single, pair, literal, `LDAR`/`STLR`).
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
        0b0111 | 0b1111 => Insn::Unsupported, // SIMD & FP
        _ => Insn::Undefined,                 // SVE and reserved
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
                return Insn::Unsupported; // AdvSIMD structure loads/stores
            }
            if bits(insn, 29, 24) != 0b001000 {
                return Insn::Undefined; // memory tags (MTE) and reserved
            }
            let (o2, l, o1, o0) = (bit(insn, 23), bit(insn, 22), bit(insn, 21), bit(insn, 15));
            match (o2, o1) {
                (false, _) => Insn::Unsupported,   // exclusives
                (true, true) => Insn::Unsupported, // CAS (LSE)
                (true, false) => {
                    if !o0 {
                        return Insn::Undefined; // LDLAR/STLLR (FEAT_LOR)
                    }
                    Insn::LoadStoreOrdered {
                        size: bits(insn, 31, 30) as u8,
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
                return Insn::Unsupported; // FP literal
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
    if bit(insn, 26) {
        return Insn::Unsupported; // FP/SIMD pairs
    }
    let load = bit(insn, 22);
    let mode = match bits(insn, 24, 23) {
        0b00 | 0b10 => PairMode::Offset, // 00 = LDNP/STNP: same semantics, different hint
        0b01 => PairMode::PostIndex,
        _ => PairMode::PreIndex,
    };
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
        return Insn::Unsupported; // FP/SIMD registers
    }
    if !bit(insn, 24) && bit(insn, 21) && bits(insn, 11, 10) == 0b00 {
        return Insn::Unsupported; // LSE atomics (bits 23:22 are the A/R flags here, not opc)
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
                0b010000..=0b010010 | 0b010100..=0b010110 if !sf => return Insn::Unsupported,
                0b010011 | 0b010111 if sf => return Insn::Unsupported,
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
