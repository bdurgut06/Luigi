//! Hand-written x86-64 assembler: the instructions the backend emits, with REX/VEX prefixes, ModRM/SIB, segment
//! and address-size prefixes, and labels. Backward branches use rel8 when it fits; forward branches use rel32.
//!
//! Verified against `iced-x86` by round-trip tests (`tests.rs`).

/// A general-purpose register (0 = `rax` … 15 = `r15`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct Reg(pub u8);

impl Reg {
    pub const RAX: Reg = Reg(0);
    pub const RCX: Reg = Reg(1);
    pub const RDX: Reg = Reg(2);
    pub const RBX: Reg = Reg(3);
    pub const RSP: Reg = Reg(4);
    pub const RBP: Reg = Reg(5);
    pub const RSI: Reg = Reg(6);
    pub const RDI: Reg = Reg(7);
    pub const R8: Reg = Reg(8);
    pub const R9: Reg = Reg(9);
    pub const R10: Reg = Reg(10);
    pub const R11: Reg = Reg(11);
    pub const R12: Reg = Reg(12);
    pub const R13: Reg = Reg(13);
    pub const R14: Reg = Reg(14);
    pub const R15: Reg = Reg(15);

    const fn low(self) -> u8 {
        self.0 & 7
    }

    const fn high(self) -> bool {
        self.0 >= 8
    }
}

/// Operand size.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Size {
    B,
    W,
    D,
    Q,
}

impl Size {
    pub const fn bytes(self) -> u32 {
        match self {
            Size::B => 1,
            Size::W => 2,
            Size::D => 4,
            Size::Q => 8,
        }
    }

    /// The size for an IR integer width (`i1` and `i8` → byte, … `i64` → quad).
    pub const fn from_bits(bits: u32) -> Size {
        match bits {
            0..=8 => Size::B,
            9..=16 => Size::W,
            17..=32 => Size::D,
            _ => Size::Q,
        }
    }
}

/// A memory operand: `[seg: base + index * scale + disp]`, with an optional 32-bit address size (`0x67`), which
/// computes the effective address modulo 2^32.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Mem {
    pub base: Option<Reg>,
    pub index: Option<Reg>,
    /// 1, 2, 4 or 8.
    pub scale: u8,
    pub disp: i32,
    pub gs: bool,
    pub addr32: bool,
}

impl Mem {
    pub const fn base(base: Reg, disp: i32) -> Mem {
        Mem {
            base: Some(base),
            index: None,
            scale: 1,
            disp,
            gs: false,
            addr32: false,
        }
    }

    pub const fn indexed(base: Option<Reg>, index: Reg, scale: u8, disp: i32) -> Mem {
        Mem {
            base,
            index: Some(index),
            scale,
            disp,
            gs: false,
            addr32: false,
        }
    }

    pub const fn with_gs(mut self) -> Mem {
        self.gs = true;
        self
    }

    pub const fn with_addr32(mut self) -> Mem {
        self.addr32 = true;
        self
    }
}

/// x86 condition codes, numbered as in `Jcc`/`SETcc`/`CMOVcc`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Cc {
    O = 0,
    No = 1,
    B = 2,
    Ae = 3,
    E = 4,
    Ne = 5,
    Be = 6,
    A = 7,
    S = 8,
    Ns = 9,
    P = 10,
    Np = 11,
    L = 12,
    Ge = 13,
    Le = 14,
    G = 15,
}

impl Cc {
    const ALL: [Cc; 16] = [
        Cc::O,
        Cc::No,
        Cc::B,
        Cc::Ae,
        Cc::E,
        Cc::Ne,
        Cc::Be,
        Cc::A,
        Cc::S,
        Cc::Ns,
        Cc::P,
        Cc::Np,
        Cc::L,
        Cc::Ge,
        Cc::Le,
        Cc::G,
    ];

    pub const fn invert(self) -> Cc {
        Cc::ALL[(self as usize) ^ 1]
    }
}

/// The eight classic ALU operations (`/digit` of opcodes 0x80/0x81/0x83).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Alu {
    Add = 0,
    Or = 1,
    Adc = 2,
    Sbb = 3,
    And = 4,
    Sub = 5,
    Xor = 6,
    Cmp = 7,
}

/// Shift and rotate group (`/digit` of 0xC1/0xD3).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ShiftOp {
    Rol = 0,
    Ror = 1,
    Shl = 4,
    Shr = 5,
    Sar = 7,
}

/// One-operand group 3 (`/digit` of 0xF7).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Unary {
    Not = 2,
    Neg = 3,
    Mul = 4,
    Imul = 5,
    Div = 6,
    Idiv = 7,
}

/// BMI2 flag-free shifts.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ShiftX {
    Shlx,
    Shrx,
    Sarx,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Label(u32);

/// Register-or-memory operand.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rm {
    Reg(Reg),
    Mem(Mem),
}

impl From<Reg> for Rm {
    fn from(r: Reg) -> Rm {
        Rm::Reg(r)
    }
}

impl From<Mem> for Rm {
    fn from(m: Mem) -> Rm {
        Rm::Mem(m)
    }
}

/// An SSE register (`xmm0`–`xmm15`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Xmm(pub u8);

/// SSE-register-or-memory operand. A 128-bit memory operand must be 16-byte aligned.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum XmmRm {
    Reg(Xmm),
    Mem(Mem),
}

impl From<Xmm> for XmmRm {
    fn from(x: Xmm) -> XmmRm {
        XmmRm::Reg(x)
    }
}

impl From<Mem> for XmmRm {
    fn from(m: Mem) -> XmmRm {
        XmmRm::Mem(m)
    }
}

impl XmmRm {
    /// The same operand for [`Asm::modrm`], which only looks at register numbers.
    const fn rm(self) -> Rm {
        match self {
            XmmRm::Reg(x) => Rm::Reg(Reg(x.0)),
            XmmRm::Mem(m) => Rm::Mem(m),
        }
    }
}

/// Two-operand 128-bit integer instructions `op dst, src` (legacy SSE encoding).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Sse {
    Movdqa,
    /// Copies the low 64 bits and clears the high ones.
    Movq,
    Pxor,
    Por,
    Pand,
    /// `dst = !dst & src`.
    Pandn,
    Paddb,
    Paddw,
    Paddd,
    Paddq,
    Psubb,
    Psubw,
    Psubd,
    Psubq,
    Phaddw,
    Phaddd,
    /// Multiplies the even 32-bit lanes into 64-bit lanes.
    Pmuludq,
    Pmuldq,
    Pmovsxbw,
    Pmovsxwd,
    Pmovsxdq,
    Pmovzxbw,
    Pmovzxwd,
    Pmovzxdq,
    /// Adds unsigned bytes with saturation.
    Paddusb,
    Pcmpeqd,
    Punpcklbw,
    Punpckhbw,
    Punpcklwd,
    Punpckhwd,
    Punpckldq,
    Punpckhdq,
    Punpcklqdq,
    Punpckhqdq,
    Pshufb,
    Aesenc,
    Aesenclast,
    Aesdec,
    Aesdeclast,
    Aesimc,
    /// Uses `xmm0` as an implicit third operand.
    Sha256rnds2,
    Sha256msg1,
    Sha256msg2,
}

impl Sse {
    /// Mandatory prefix and opcode bytes.
    const fn encoding(self) -> (Option<u8>, &'static [u8]) {
        const P66: Option<u8> = Some(0x66);
        match self {
            Sse::Movdqa => (P66, &[0x0F, 0x6F]),
            Sse::Movq => (Some(0xF3), &[0x0F, 0x7E]),
            Sse::Pxor => (P66, &[0x0F, 0xEF]),
            Sse::Por => (P66, &[0x0F, 0xEB]),
            Sse::Pand => (P66, &[0x0F, 0xDB]),
            Sse::Pandn => (P66, &[0x0F, 0xDF]),
            Sse::Paddb => (P66, &[0x0F, 0xFC]),
            Sse::Paddw => (P66, &[0x0F, 0xFD]),
            Sse::Paddd => (P66, &[0x0F, 0xFE]),
            Sse::Paddq => (P66, &[0x0F, 0xD4]),
            Sse::Psubb => (P66, &[0x0F, 0xF8]),
            Sse::Psubw => (P66, &[0x0F, 0xF9]),
            Sse::Psubd => (P66, &[0x0F, 0xFA]),
            Sse::Psubq => (P66, &[0x0F, 0xFB]),
            Sse::Phaddw => (P66, &[0x0F, 0x38, 0x01]),
            Sse::Phaddd => (P66, &[0x0F, 0x38, 0x02]),
            Sse::Pmuludq => (P66, &[0x0F, 0xF4]),
            Sse::Pmuldq => (P66, &[0x0F, 0x38, 0x28]),
            Sse::Pmovsxbw => (P66, &[0x0F, 0x38, 0x20]),
            Sse::Pmovsxwd => (P66, &[0x0F, 0x38, 0x23]),
            Sse::Pmovsxdq => (P66, &[0x0F, 0x38, 0x25]),
            Sse::Pmovzxbw => (P66, &[0x0F, 0x38, 0x30]),
            Sse::Pmovzxwd => (P66, &[0x0F, 0x38, 0x33]),
            Sse::Pmovzxdq => (P66, &[0x0F, 0x38, 0x35]),
            Sse::Paddusb => (P66, &[0x0F, 0xDC]),
            Sse::Pcmpeqd => (P66, &[0x0F, 0x76]),
            Sse::Punpcklbw => (P66, &[0x0F, 0x60]),
            Sse::Punpckhbw => (P66, &[0x0F, 0x68]),
            Sse::Punpcklwd => (P66, &[0x0F, 0x61]),
            Sse::Punpckhwd => (P66, &[0x0F, 0x69]),
            Sse::Punpckldq => (P66, &[0x0F, 0x62]),
            Sse::Punpckhdq => (P66, &[0x0F, 0x6A]),
            Sse::Punpcklqdq => (P66, &[0x0F, 0x6C]),
            Sse::Punpckhqdq => (P66, &[0x0F, 0x6D]),
            Sse::Pshufb => (P66, &[0x0F, 0x38, 0x00]),
            Sse::Aesenc => (P66, &[0x0F, 0x38, 0xDC]),
            Sse::Aesenclast => (P66, &[0x0F, 0x38, 0xDD]),
            Sse::Aesdec => (P66, &[0x0F, 0x38, 0xDE]),
            Sse::Aesdeclast => (P66, &[0x0F, 0x38, 0xDF]),
            Sse::Aesimc => (P66, &[0x0F, 0x38, 0xDB]),
            Sse::Sha256rnds2 => (None, &[0x0F, 0x38, 0xCB]),
            Sse::Sha256msg1 => (None, &[0x0F, 0x38, 0xCC]),
            Sse::Sha256msg2 => (None, &[0x0F, 0x38, 0xCD]),
        }
    }
}

/// `op dst, src, imm8`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SseImm {
    Pshufd,
    /// `dst = (dst:src) >> 8 * imm`.
    Palignr,
    /// Bit 0 of the immediate selects the half of `dst`, bit 4 the half of `src`.
    Pclmulqdq,
    Sha1rnds4,
}

/// Shifts by an immediate: `Ps?ldq` count in bytes, the others in bits per lane.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SseShift {
    Psllw,
    Psrlw,
    Pslld,
    Psrld,
    Psllq,
    Psrlq,
    Pslldq,
    Psrldq,
}

struct Fixup {
    /// Offset of the rel32 field.
    at: usize,
    label: Label,
}

/// Errors from [`Asm::finish`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum AsmError {
    UnboundLabel,
}

/// An x86-64 assembler writing into a byte buffer.
#[derive(Default)]
pub struct Asm {
    code: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<Fixup>,
}

const fn fits_i8(v: i64) -> bool {
    v >= i8::MIN as i64 && v <= i8::MAX as i64
}

impl Asm {
    pub fn new() -> Asm {
        Asm {
            // Enough for most blocks.
            code: Vec::with_capacity(1024),
            labels: Vec::with_capacity(16),
            fixups: Vec::with_capacity(16),
        }
    }

    /// Current offset.
    pub fn pos(&self) -> usize {
        self.code.len()
    }

    pub fn code(&self) -> &[u8] {
        &self.code
    }

    pub fn new_label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() as u32 - 1)
    }

    pub fn bind(&mut self, label: Label) {
        debug_assert!(self.labels[label.0 as usize].is_none(), "label bound twice");
        self.labels[label.0 as usize] = Some(self.code.len());
    }

    /// Binds `label` to an arbitrary offset (for example the `rel32` field inside a jump).
    pub fn bind_at(&mut self, label: Label, pos: usize) {
        debug_assert!(self.labels[label.0 as usize].is_none(), "label bound twice");
        self.labels[label.0 as usize] = Some(pos);
    }

    pub fn label_offset(&self, label: Label) -> Option<usize> {
        self.labels[label.0 as usize]
    }

    /// Resolves forward references and returns the code.
    pub fn finish(mut self) -> Result<Vec<u8>, AsmError> {
        for f in &self.fixups {
            let target = self.labels[f.label.0 as usize].ok_or(AsmError::UnboundLabel)?;
            let rel = target as i64 - (f.at as i64 + 4);
            self.code[f.at..f.at + 4].copy_from_slice(&(rel as i32).to_le_bytes());
        }
        Ok(self.code)
    }

    fn byte(&mut self, b: u8) {
        self.code.push(b);
    }

    fn bytes(&mut self, b: &[u8]) {
        self.code.extend_from_slice(b);
    }

    fn imm(&mut self, size: Size, v: i64) {
        match size {
            Size::B => self.byte(v as u8),
            Size::W => self.bytes(&(v as u16).to_le_bytes()),
            Size::D | Size::Q => self.bytes(&(v as i32).to_le_bytes()),
        }
    }

    /// Emits prefixes, REX, `opcode` and ModRM/SIB/displacement for `reg` (a register number or `/digit`) and
    /// `rm`. `size` drives the operand-size prefix and REX.W; `byte_regs` lists whether the reg and rm fields
    /// name byte registers (so `spl`/`bpl`/`sil`/`dil` get a REX prefix).
    fn modrm(&mut self, size: Size, mandatory: Option<u8>, opcode: &[u8], reg: u8, rm: Rm, byte_regs: (bool, bool)) {
        let mut rex = 0u8;
        if size == Size::Q {
            rex |= 0x48;
        }
        if reg >= 8 {
            rex |= 0x44;
        }
        if byte_regs.0 && (4..8).contains(&reg) {
            rex |= 0x40;
        }
        match rm {
            Rm::Reg(r) => {
                if r.high() {
                    rex |= 0x41;
                }
                if byte_regs.1 && (4..8).contains(&r.0) {
                    rex |= 0x40;
                }
            }
            Rm::Mem(m) => {
                if m.gs {
                    self.byte(0x65);
                }
                if m.addr32 {
                    self.byte(0x67);
                }
                if m.base.is_some_and(Reg::high) {
                    rex |= 0x41;
                }
                if m.index.is_some_and(Reg::high) {
                    rex |= 0x42;
                }
            }
        }
        if size == Size::W {
            self.byte(0x66);
        }
        if let Some(p) = mandatory {
            self.byte(p);
        }
        if rex != 0 {
            self.byte(rex | 0x40);
        }
        self.bytes(opcode);
        self.modrm_tail(reg, rm);
    }

    fn modrm_tail(&mut self, reg: u8, rm: Rm) {
        let reg = (reg & 7) << 3;
        match rm {
            Rm::Reg(r) => self.byte(0xC0 | reg | r.low()),
            Rm::Mem(m) => {
                let disp = m.disp as i64;
                match (m.base, m.index) {
                    (None, None) => {
                        self.byte(reg | 0b100);
                        self.byte(0x25); // SIB: no index, no base → disp32
                        self.bytes(&m.disp.to_le_bytes());
                    }
                    (Some(b), None) if b.low() != 4 => {
                        if disp == 0 && b.low() != 5 {
                            self.byte(reg | b.low());
                        } else if fits_i8(disp) {
                            self.byte(0x40 | reg | b.low());
                            self.byte(disp as u8);
                        } else {
                            self.byte(0x80 | reg | b.low());
                            self.bytes(&m.disp.to_le_bytes());
                        }
                    }
                    (base, index) => {
                        let scale = match m.scale {
                            1 => 0,
                            2 => 1,
                            4 => 2,
                            8 => 3,
                            _ => panic!("bad scale {}", m.scale),
                        };
                        let index_bits = match index {
                            Some(i) => {
                                assert!(i != Reg::RSP, "rsp cannot be an index");
                                i.low()
                            }
                            None => 0b100,
                        };
                        match base {
                            None => {
                                self.byte(reg | 0b100);
                                self.byte(scale << 6 | index_bits << 3 | 0b101);
                                self.bytes(&m.disp.to_le_bytes());
                            }
                            Some(b) => {
                                let sib = scale << 6 | index_bits << 3 | b.low();
                                if disp == 0 && b.low() != 5 {
                                    self.byte(reg | 0b100);
                                    self.byte(sib);
                                } else if fits_i8(disp) {
                                    self.byte(0x40 | reg | 0b100);
                                    self.byte(sib);
                                    self.byte(disp as u8);
                                } else {
                                    self.byte(0x80 | reg | 0b100);
                                    self.byte(sib);
                                    self.bytes(&m.disp.to_le_bytes());
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// VEX-encoded instruction (3-byte form): `map` 1 = 0F, 2 = 0F38, 3 = 0F3A; `pp` 0 = none, 1 = 66, 2 = F3,
    /// 3 = F2; `vvvv` is the extra source register.
    #[allow(clippy::too_many_arguments)]
    fn vex(&mut self, w: bool, map: u8, pp: u8, vvvv: Reg, opcode: u8, reg: Reg, rm: Rm) {
        let (x, b) = match rm {
            Rm::Reg(r) => (false, r.high()),
            Rm::Mem(m) => {
                if m.gs {
                    self.byte(0x65);
                }
                if m.addr32 {
                    self.byte(0x67);
                }
                (m.index.is_some_and(Reg::high), m.base.is_some_and(Reg::high))
            }
        };
        self.byte(0xC4);
        self.byte((!reg.high() as u8) << 7 | (!x as u8) << 6 | (!b as u8) << 5 | map);
        self.byte((w as u8) << 7 | (!vvvv.0 & 0xF) << 3 | pp);
        self.byte(opcode);
        self.modrm_tail(reg.0, rm);
    }

    // ---- Moves ------------------------------------------------------------------------------------------

    /// `mov dst, src` (register to register).
    pub fn mov_rr(&mut self, size: Size, dst: Reg, src: Reg) {
        let op = if size == Size::B { 0x88 } else { 0x89 };
        self.modrm(
            size,
            None,
            &[op],
            src.0,
            Rm::Reg(dst),
            (size == Size::B, size == Size::B),
        );
    }

    /// `mov dst, [mem]`.
    pub fn load(&mut self, size: Size, dst: Reg, src: Mem) {
        let op = if size == Size::B { 0x8A } else { 0x8B };
        self.modrm(size, None, &[op], dst.0, Rm::Mem(src), (size == Size::B, false));
    }

    /// `mov [mem], src`.
    pub fn store(&mut self, size: Size, dst: Mem, src: Reg) {
        let op = if size == Size::B { 0x88 } else { 0x89 };
        self.modrm(size, None, &[op], src.0, Rm::Mem(dst), (size == Size::B, false));
    }

    /// `mov [mem], imm` (sign-extended to 64 bits for `Q`).
    pub fn store_imm(&mut self, size: Size, dst: Mem, imm: i32) {
        let op = if size == Size::B { 0xC6 } else { 0xC7 };
        self.modrm(size, None, &[op], 0, Rm::Mem(dst), (false, false));
        self.imm(size, imm as i64);
    }

    /// Loads a 64-bit constant with the shortest encoding (`xor`, `mov r32`, `mov r64, simm32`, `movabs`).
    /// `xor` changes flags, so `keep_flags` avoids it.
    pub fn mov_imm(&mut self, dst: Reg, imm: u64, keep_flags: bool) {
        if imm == 0 && !keep_flags {
            self.alu_rr(Alu::Xor, Size::D, dst, dst);
        } else if imm <= u32::MAX as u64 {
            if dst.high() {
                self.byte(0x41);
            }
            self.byte(0xB8 + dst.low());
            self.bytes(&(imm as u32).to_le_bytes());
        } else if (imm as i64) >= i32::MIN as i64 && (imm as i64) <= i32::MAX as i64 {
            self.modrm(Size::Q, None, &[0xC7], 0, Rm::Reg(dst), (false, false));
            self.bytes(&(imm as i32).to_le_bytes());
        } else {
            self.byte(0x48 | dst.high() as u8);
            self.byte(0xB8 + dst.low());
            self.bytes(&imm.to_le_bytes());
        }
    }

    /// `movzx dst, src` from a byte or word (`Q` destinations use the 32-bit form, which zero-extends).
    pub fn movzx(&mut self, dst_size: Size, src_size: Size, dst: Reg, src: Rm) {
        let size = if dst_size == Size::Q { Size::D } else { dst_size };
        match src_size {
            Size::B => self.modrm(size, None, &[0x0F, 0xB6], dst.0, src, (false, true)),
            Size::W => self.modrm(size, None, &[0x0F, 0xB7], dst.0, src, (false, false)),
            Size::D => match src {
                Rm::Reg(r) => self.mov_rr(Size::D, dst, r),
                Rm::Mem(m) => self.load(Size::D, dst, m),
            },
            Size::Q => match src {
                Rm::Reg(r) => self.mov_rr(Size::Q, dst, r),
                Rm::Mem(m) => self.load(Size::Q, dst, m),
            },
        }
    }

    /// `movsx`/`movsxd dst, src`.
    pub fn movsx(&mut self, dst_size: Size, src_size: Size, dst: Reg, src: Rm) {
        match src_size {
            Size::B => self.modrm(dst_size, None, &[0x0F, 0xBE], dst.0, src, (false, true)),
            Size::W => self.modrm(dst_size, None, &[0x0F, 0xBF], dst.0, src, (false, false)),
            Size::D => self.modrm(Size::Q, None, &[0x63], dst.0, src, (false, false)),
            Size::Q => panic!("movsx from a quadword"),
        }
    }

    /// `lea dst, [mem]`.
    pub fn lea(&mut self, size: Size, dst: Reg, src: Mem) {
        self.modrm(size, None, &[0x8D], dst.0, Rm::Mem(src), (false, false));
    }

    /// `lea dst, [rip + label]`.
    pub fn lea_label(&mut self, dst: Reg, label: Label) {
        self.byte(0x48 | (dst.high() as u8) << 2);
        self.byte(0x8D);
        self.byte(dst.low() << 3 | 0b101);
        self.rel32_to(label);
    }

    // ---- ALU --------------------------------------------------------------------------------------------

    /// `op dst, src` (register, register).
    pub fn alu_rr(&mut self, op: Alu, size: Size, dst: Reg, src: Reg) {
        let opc = (op as u8) * 8 + if size == Size::B { 0 } else { 1 };
        self.modrm(
            size,
            None,
            &[opc],
            src.0,
            Rm::Reg(dst),
            (size == Size::B, size == Size::B),
        );
    }

    /// `op dst, [mem]`.
    pub fn alu_rm(&mut self, op: Alu, size: Size, dst: Reg, src: Mem) {
        let opc = (op as u8) * 8 + if size == Size::B { 2 } else { 3 };
        self.modrm(size, None, &[opc], dst.0, Rm::Mem(src), (size == Size::B, false));
    }

    /// `op r/m, imm` (sign-extended imm8 when it fits).
    pub fn alu_ri(&mut self, op: Alu, size: Size, dst: impl Into<Rm>, imm: i32) {
        let dst = dst.into();
        if size == Size::B {
            self.modrm(size, None, &[0x80], op as u8, dst, (false, true));
            self.byte(imm as u8);
        } else if fits_i8(imm as i64) {
            self.modrm(size, None, &[0x83], op as u8, dst, (false, false));
            self.byte(imm as u8);
        } else {
            self.modrm(size, None, &[0x81], op as u8, dst, (false, false));
            self.imm(size, imm as i64);
        }
    }

    /// `test a, b`.
    pub fn test_rr(&mut self, size: Size, a: Reg, b: Reg) {
        let op = if size == Size::B { 0x84 } else { 0x85 };
        self.modrm(size, None, &[op], b.0, Rm::Reg(a), (size == Size::B, size == Size::B));
    }

    /// `test r/m, imm`.
    pub fn test_ri(&mut self, size: Size, a: impl Into<Rm>, imm: i32) {
        let op = if size == Size::B { 0xF6 } else { 0xF7 };
        self.modrm(size, None, &[op], 0, a.into(), (false, size == Size::B));
        self.imm(size, imm as i64);
    }

    /// `not`/`neg`/`mul`/`imul`/`div`/`idiv r/m`.
    pub fn unary(&mut self, op: Unary, size: Size, rm: impl Into<Rm>) {
        let opc = if size == Size::B { 0xF6 } else { 0xF7 };
        self.modrm(size, None, &[opc], op as u8, rm.into(), (false, size == Size::B));
    }

    /// `imul dst, src` (two-operand, low half).
    pub fn imul_rr(&mut self, size: Size, dst: Reg, src: impl Into<Rm>) {
        self.modrm(size, None, &[0x0F, 0xAF], dst.0, src.into(), (false, false));
    }

    /// Shift or rotate by an immediate.
    pub fn shift_ri(&mut self, op: ShiftOp, size: Size, dst: Reg, amount: u8) {
        let opc = if size == Size::B { 0xC0 } else { 0xC1 };
        self.modrm(size, None, &[opc], op as u8, Rm::Reg(dst), (false, size == Size::B));
        self.byte(amount);
    }

    /// Shift or rotate by `cl`.
    pub fn shift_cl(&mut self, op: ShiftOp, size: Size, dst: Reg) {
        let opc = if size == Size::B { 0xD2 } else { 0xD3 };
        self.modrm(size, None, &[opc], op as u8, Rm::Reg(dst), (false, size == Size::B));
    }

    /// BMI2 `shlx/shrx/sarx dst, src, count` (`D` or `Q`).
    pub fn shiftx(&mut self, op: ShiftX, size: Size, dst: Reg, src: impl Into<Rm>, count: Reg) {
        let pp = match op {
            ShiftX::Shlx => 1,
            ShiftX::Sarx => 2,
            ShiftX::Shrx => 3,
        };
        self.vex(size == Size::Q, 2, pp, count, 0xF7, dst, src.into());
    }

    /// BMI2 `rorx dst, src, imm`.
    pub fn rorx(&mut self, size: Size, dst: Reg, src: impl Into<Rm>, imm: u8) {
        self.vex(size == Size::Q, 3, 3, Reg(0), 0xF0, dst, src.into());
        self.byte(imm);
    }

    /// BMI1 `andn dst, a, b` = `!a & b`.
    pub fn andn(&mut self, size: Size, dst: Reg, a: Reg, b: impl Into<Rm>) {
        self.vex(size == Size::Q, 2, 0, a, 0xF2, dst, b.into());
    }

    /// `lzcnt`.
    pub fn lzcnt(&mut self, size: Size, dst: Reg, src: impl Into<Rm>) {
        self.modrm(size, Some(0xF3), &[0x0F, 0xBD], dst.0, src.into(), (false, false));
    }

    /// `tzcnt`.
    pub fn tzcnt(&mut self, size: Size, dst: Reg, src: impl Into<Rm>) {
        self.modrm(size, Some(0xF3), &[0x0F, 0xBC], dst.0, src.into(), (false, false));
    }

    /// `popcnt`.
    pub fn popcnt(&mut self, size: Size, dst: Reg, src: impl Into<Rm>) {
        self.modrm(size, Some(0xF3), &[0x0F, 0xB8], dst.0, src.into(), (false, false));
    }

    /// `bswap` (`D` or `Q`).
    pub fn bswap(&mut self, size: Size, r: Reg) {
        let mut rex = if size == Size::Q { 0x48 } else { 0 };
        if r.high() {
            rex |= 0x41;
        }
        if rex != 0 {
            self.byte(rex | 0x40);
        }
        self.bytes(&[0x0F, 0xC8 + r.low()]);
    }

    /// `bt r/m, imm`.
    pub fn bt_ri(&mut self, size: Size, rm: impl Into<Rm>, bit: u8) {
        self.modrm(size, None, &[0x0F, 0xBA], 4, rm.into(), (false, false));
        self.byte(bit);
    }

    /// `btc r/m, imm` (bit test and complement).
    pub fn btc_ri(&mut self, size: Size, rm: impl Into<Rm>, bit: u8) {
        self.modrm(size, None, &[0x0F, 0xBA], 7, rm.into(), (false, false));
        self.byte(bit);
    }

    /// `setcc r8`.
    pub fn setcc(&mut self, cc: Cc, dst: impl Into<Rm>) {
        self.modrm(Size::D, None, &[0x0F, 0x90 + cc as u8], 0, dst.into(), (false, true));
    }

    /// `cmovcc dst, src`.
    pub fn cmov(&mut self, cc: Cc, size: Size, dst: Reg, src: impl Into<Rm>) {
        self.modrm(size, None, &[0x0F, 0x40 + cc as u8], dst.0, src.into(), (false, false));
    }

    /// `cqo` (sign-extend `rax` into `rdx`) or `cdq` for `D`.
    pub fn cqo(&mut self, size: Size) {
        if size == Size::Q {
            self.byte(0x48);
        }
        self.byte(0x99);
    }

    /// `cmc`.
    pub fn cmc(&mut self) {
        self.byte(0xF5);
    }

    // ---- Control flow and misc --------------------------------------------------------------------------

    fn rel32_to(&mut self, label: Label) {
        let at = self.code.len();
        self.bytes(&[0; 4]);
        match self.labels[label.0 as usize] {
            Some(target) => {
                let rel = target as i64 - (at as i64 + 4);
                self.code[at..at + 4].copy_from_slice(&(rel as i32).to_le_bytes());
            }
            None => self.fixups.push(Fixup { at, label }),
        }
    }

    /// `jmp label`.
    pub fn jmp(&mut self, label: Label) {
        if let Some(target) = self.labels[label.0 as usize] {
            let rel = target as i64 - (self.code.len() as i64 + 2);
            if fits_i8(rel) {
                self.bytes(&[0xEB, rel as u8]);
                return;
            }
        }
        self.byte(0xE9);
        self.rel32_to(label);
    }

    /// `jmp rel32` to `label`, always in the 5-byte form. Returns the offset of the rel32 field (for patching).
    pub fn jmp_rel32(&mut self, label: Label) -> usize {
        self.byte(0xE9);
        let at = self.code.len();
        self.rel32_to(label);
        at
    }

    /// `jcc label`.
    pub fn jcc(&mut self, cc: Cc, label: Label) {
        if let Some(target) = self.labels[label.0 as usize] {
            let rel = target as i64 - (self.code.len() as i64 + 2);
            if fits_i8(rel) {
                self.bytes(&[0x70 + cc as u8, rel as u8]);
                return;
            }
        }
        self.bytes(&[0x0F, 0x80 + cc as u8]);
        self.rel32_to(label);
    }

    /// `jmp r/m64`.
    pub fn jmp_indirect(&mut self, target: impl Into<Rm>) {
        self.modrm(Size::D, None, &[0xFF], 4, target.into(), (false, false));
    }

    /// `call r/m64`.
    pub fn call_indirect(&mut self, target: impl Into<Rm>) {
        self.modrm(Size::D, None, &[0xFF], 2, target.into(), (false, false));
    }

    /// `lock cmpxchg [mem], src` (compares `[mem]` against `rax`/`eax`/`ax`/`al`).
    pub fn lock_cmpxchg(&mut self, size: Size, mem: Mem, src: Reg) {
        self.byte(0xF0);
        let opcode = if size == Size::B { 0xB0 } else { 0xB1 };
        self.modrm(
            size,
            None,
            &[0x0F, opcode],
            src.0,
            Rm::Mem(mem),
            (size == Size::B, false),
        );
    }

    /// `lock cmpxchg16b [mem]` (compares against `rdx:rax`, stores `rcx:rbx` on match).
    pub fn lock_cmpxchg16b(&mut self, mem: Mem) {
        self.byte(0xF0);
        self.modrm(Size::Q, None, &[0x0F, 0xC7], 1, Rm::Mem(mem), (false, false));
    }

    /// `lock cmpxchg8b [mem]` (compares against `edx:eax`, stores `ecx:ebx` on match).
    pub fn lock_cmpxchg8b(&mut self, mem: Mem) {
        self.byte(0xF0);
        self.modrm(Size::D, None, &[0x0F, 0xC7], 1, Rm::Mem(mem), (false, false));
    }

    /// `lock xadd [mem], src` (atomically exchanges `[mem]` and `src`, storing their sum into `[mem]`).
    pub fn lock_xadd(&mut self, size: Size, mem: Mem, src: Reg) {
        self.byte(0xF0);
        let opcode = if size == Size::B { 0xC0 } else { 0xC1 };
        self.modrm(
            size,
            None,
            &[0x0F, opcode],
            src.0,
            Rm::Mem(mem),
            (size == Size::B, false),
        );
    }

    /// `xchg [mem], reg` (implicitly locked on x86-64).
    pub fn xchg_mr(&mut self, size: Size, mem: Mem, reg: Reg) {
        let opcode = if size == Size::B { 0x86 } else { 0x87 };
        self.modrm(size, None, &[opcode], reg.0, Rm::Mem(mem), (size == Size::B, false));
    }

    pub fn push(&mut self, r: Reg) {
        if r.high() {
            self.byte(0x41);
        }
        self.byte(0x50 + r.low());
    }

    pub fn pop(&mut self, r: Reg) {
        if r.high() {
            self.byte(0x41);
        }
        self.byte(0x58 + r.low());
    }

    pub fn ret(&mut self) {
        self.byte(0xC3);
    }

    pub fn mfence(&mut self) {
        self.bytes(&[0x0F, 0xAE, 0xF0]);
    }

    pub fn int3(&mut self) {
        self.byte(0xCC);
    }

    /// `int imm8`.
    pub fn int(&mut self, vector: u8) {
        self.bytes(&[0xCD, vector]);
    }

    /// `syscall`.
    pub fn syscall(&mut self) {
        self.bytes(&[0x0F, 0x05]);
    }

    /// `ud2`.
    pub fn ud2(&mut self) {
        self.bytes(&[0x0F, 0x0B]);
    }

    // ---- SSE, AES-NI, PCLMULQDQ, SHA-NI, CRC32 --------------------------------------------------------------

    /// `op dst, src`.
    pub fn sse(&mut self, op: Sse, dst: Xmm, src: impl Into<XmmRm>) {
        let (prefix, opcode) = op.encoding();
        self.modrm(Size::D, prefix, opcode, dst.0, src.into().rm(), (false, false));
    }

    /// `op dst, src, imm`.
    pub fn sse_imm(&mut self, op: SseImm, dst: Xmm, src: impl Into<XmmRm>, imm: u8) {
        let (prefix, opcode): (_, &[u8]) = match op {
            SseImm::Pshufd => (Some(0x66), &[0x0F, 0x70]),
            SseImm::Palignr => (Some(0x66), &[0x0F, 0x3A, 0x0F]),
            SseImm::Pclmulqdq => (Some(0x66), &[0x0F, 0x3A, 0x44]),
            SseImm::Sha1rnds4 => (None, &[0x0F, 0x3A, 0xCC]),
        };
        self.modrm(Size::D, prefix, opcode, dst.0, src.into().rm(), (false, false));
        self.byte(imm);
    }

    /// `op dst, imm`.
    pub fn sse_shift(&mut self, op: SseShift, dst: Xmm, imm: u8) {
        let (opcode, digit) = match op {
            SseShift::Psllw => (0x71, 6),
            SseShift::Psrlw => (0x71, 2),
            SseShift::Pslld => (0x72, 6),
            SseShift::Psrld => (0x72, 2),
            SseShift::Psllq => (0x73, 6),
            SseShift::Psrlq => (0x73, 2),
            SseShift::Pslldq => (0x73, 7),
            SseShift::Psrldq => (0x73, 3),
        };
        let rm = Rm::Reg(Reg(dst.0));
        self.modrm(Size::D, Some(0x66), &[0x0F, opcode], digit, rm, (false, false));
        self.byte(imm);
    }

    /// `movdqa [dst], src`.
    pub fn movdqa_store(&mut self, dst: Mem, src: Xmm) {
        self.modrm(Size::D, Some(0x66), &[0x0F, 0x7F], src.0, Rm::Mem(dst), (false, false));
    }

    /// `movhps dst, [src]`: loads the high 64 bits and keeps the low ones.
    pub fn movhps_load(&mut self, dst: Xmm, src: Mem) {
        self.modrm(Size::D, None, &[0x0F, 0x16], dst.0, Rm::Mem(src), (false, false));
    }

    /// `movd`/`movq dst, src` from a general-purpose register or memory (`D` or `Q`); clears the rest of `dst`.
    pub fn mov_to_xmm(&mut self, size: Size, dst: Xmm, src: impl Into<Rm>) {
        self.modrm(size, Some(0x66), &[0x0F, 0x6E], dst.0, src.into(), (false, false));
    }

    /// `pinsrq dst, src, 1`: replaces the high 64 bits.
    pub fn pinsrq_high(&mut self, dst: Xmm, src: Reg) {
        self.modrm(
            Size::Q,
            Some(0x66),
            &[0x0F, 0x3A, 0x22],
            dst.0,
            Rm::Reg(src),
            (false, false),
        );
        self.byte(1);
    }

    /// `pextrq dst, src, 1`: reads the high 64 bits.
    pub fn pextrq_high(&mut self, dst: Reg, src: Xmm) {
        self.modrm(
            Size::Q,
            Some(0x66),
            &[0x0F, 0x3A, 0x16],
            src.0,
            Rm::Reg(dst),
            (false, false),
        );
        self.byte(1);
    }

    /// `crc32 dst, src` (CRC-32C) over `size` bytes of `src`; clears the high 32 bits of `dst`.
    pub fn crc32c(&mut self, size: Size, dst: Reg, src: Reg) {
        let opcode = if size == Size::B { 0xF0 } else { 0xF1 };
        let byte_regs = (false, size == Size::B);
        self.modrm(size, Some(0xF2), &[0x0F, 0x38, opcode], dst.0, Rm::Reg(src), byte_regs);
    }

    /// Pads with single-byte `nop`s until `(pos + offset) % align == 0`.
    pub fn align(&mut self, align: usize, offset: usize) {
        while !(self.code.len() + offset).is_multiple_of(align) {
            self.byte(0x90);
        }
    }
}
