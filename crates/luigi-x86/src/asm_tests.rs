//! Encoder round trips: every encoding is decoded by iced-x86, must be exactly one instruction, and must
//! disassemble to the expected text.

use iced_x86::{Decoder, DecoderOptions, Formatter, IntelFormatter};

use crate::asm::*;

fn disasm(code: &[u8]) -> Vec<String> {
    let mut decoder = Decoder::with_ip(64, code, 0, DecoderOptions::NONE);
    let mut fmt = IntelFormatter::new();
    fmt.options_mut().set_space_after_operand_separator(true);
    fmt.options_mut().set_hex_prefix("0x");
    fmt.options_mut().set_hex_suffix("");
    fmt.options_mut().set_uppercase_hex(false);
    fmt.options_mut().set_small_hex_numbers_in_decimal(false);
    let mut out = Vec::new();
    while decoder.can_decode() {
        let insn = decoder.decode();
        assert!(!insn.is_invalid(), "invalid encoding {code:02x?}");
        let mut s = String::new();
        fmt.format(&insn, &mut s);
        out.push(s);
    }
    out
}

type Case<'a> = (&'a str, &'a dyn Fn(&mut Asm));

fn check(cases: &[Case]) {
    let mut failures = Vec::new();
    for (want, emit) in cases {
        let mut a = Asm::new();
        emit(&mut a);
        let code = a.finish().unwrap();
        let got = disasm(&code);
        if got.len() != 1 || got[0] != *want {
            failures.push(format!("want `{want}`, got {got:?} from {code:02x?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

const R: [Reg; 16] = [
    Reg::RAX,
    Reg::RCX,
    Reg::RDX,
    Reg::RBX,
    Reg::RSP,
    Reg::RBP,
    Reg::RSI,
    Reg::RDI,
    Reg::R8,
    Reg::R9,
    Reg::R10,
    Reg::R11,
    Reg::R12,
    Reg::R13,
    Reg::R14,
    Reg::R15,
];
const Q: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
];
const D: [&str; 16] = [
    "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d",
    "r15d",
];
const B: [&str; 16] = [
    "al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil", "r8b", "r9b", "r10b", "r11b", "r12b", "r13b", "r14b", "r15b",
];

/// Every register pair through `mov` and `add`, at every size.
#[test]
fn register_pairs() {
    for (i, &a) in R.iter().enumerate() {
        for (j, &b) in R.iter().enumerate() {
            for (size, names) in [(Size::Q, &Q), (Size::D, &D), (Size::B, &B)] {
                let mut asm = Asm::new();
                asm.mov_rr(size, a, b);
                asm.alu_rr(Alu::Add, size, a, b);
                let got = disasm(&asm.finish().unwrap());
                assert_eq!(
                    got,
                    vec![
                        format!("mov {}, {}", names[i], names[j]),
                        format!("add {}, {}", names[i], names[j])
                    ]
                );
            }
        }
    }
}

/// Every base/index register combination in memory operands, with the displacement sizes that matter.
#[test]
fn memory_operands() {
    for (i, &base) in R.iter().enumerate() {
        for disp in [0, 8, -128, 0x1234] {
            let mut asm = Asm::new();
            asm.load(Size::Q, Reg::RAX, Mem::base(base, disp));
            let got = disasm(&asm.finish().unwrap());
            let d = match disp {
                0 => String::new(),
                d if d < 0 => format!("-0x{:x}", -d),
                d => format!("+0x{d:x}"),
            };
            assert_eq!(got, vec![format!("mov rax, [{}{d}]", Q[i])]);
        }
        for (k, &index) in R.iter().enumerate().filter(|(_, r)| **r != Reg::RSP) {
            let mut asm = Asm::new();
            asm.store(Size::D, Mem::indexed(Some(base), index, 4, 0), Reg::R9);
            let got = disasm(&asm.finish().unwrap());
            assert_eq!(got, vec![format!("mov [{}+{}*4], r9d", Q[i], Q[k])]);
        }
    }
}

#[test]
fn instruction_forms() {
    let gs32 = Mem::indexed(Some(Reg::RBX), Reg::R12, 8, -16).with_gs().with_addr32();
    check(&[
        ("mov rax, gs:[ebx+r12d*8-0x10]", &|a| a.load(Size::Q, Reg::RAX, gs32)),
        ("mov gs:[r13], cl", &|a| {
            a.store(Size::B, Mem::base(Reg::R13, 0).with_gs(), Reg::RCX)
        }),
        ("mov [0x1000], eax", &|a| {
            a.store(
                Size::D,
                Mem {
                    base: None,
                    index: None,
                    scale: 1,
                    disp: 0x1000,
                    gs: false,
                    addr32: false,
                },
                Reg::RAX,
            )
        }),
        ("mov [r8*2+0x10], ax", &|a| {
            a.store(Size::W, Mem::indexed(None, Reg::R8, 2, 0x10), Reg::RAX)
        }),
        ("mov qword ptr [r15+0x100], 0xffffffffffffffff", &|a| {
            a.store_imm(Size::Q, Mem::base(Reg::R15, 0x100), -1)
        }),
        ("mov byte ptr [r15+0x108], 0x1", &|a| {
            a.store_imm(Size::B, Mem::base(Reg::R15, 0x108), 1)
        }),
        ("xor r9d, r9d", &|a| a.mov_imm(Reg::R9, 0, false)),
        ("mov r9d, 0x0", &|a| a.mov_imm(Reg::R9, 0, true)),
        ("mov eax, 0xffffffff", &|a| a.mov_imm(Reg::RAX, 0xffff_ffff, false)),
        ("mov r10, 0xfffffffffffffffe", &|a| {
            a.mov_imm(Reg::R10, u64::MAX - 1, false)
        }),
        ("mov r11, 0x123456789", &|a| a.mov_imm(Reg::R11, 0x1_2345_6789, false)),
        ("movzx esi, sil", &|a| {
            a.movzx(Size::D, Size::B, Reg::RSI, Rm::Reg(Reg::RSI))
        }),
        ("movzx eax, word ptr [rdx]", &|a| {
            a.movzx(Size::Q, Size::W, Reg::RAX, Rm::Mem(Mem::base(Reg::RDX, 0)))
        }),
        ("movsx r8, byte ptr [rbp+0x1]", &|a| {
            a.movsx(Size::Q, Size::B, Reg::R8, Rm::Mem(Mem::base(Reg::RBP, 1)))
        }),
        ("movsx edi, bx", &|a| {
            a.movsx(Size::D, Size::W, Reg::RDI, Rm::Reg(Reg::RBX))
        }),
        ("movsxd rax, r14d", &|a| {
            a.movsx(Size::Q, Size::D, Reg::RAX, Rm::Reg(Reg::R14))
        }),
        ("lea rdx, [rsi+rdi*8+0x7f]", &|a| {
            a.lea(Size::Q, Reg::RDX, Mem::indexed(Some(Reg::RSI), Reg::RDI, 8, 0x7f))
        }),
        ("lea r12d, [r13+0x80]", &|a| {
            a.lea(Size::D, Reg::R12, Mem::base(Reg::R13, 0x80))
        }),
        ("add rbx, 0x7f", &|a| a.alu_ri(Alu::Add, Size::Q, Reg::RBX, 0x7f)),
        ("sub esi, 0x80", &|a| a.alu_ri(Alu::Sub, Size::D, Reg::RSI, 0x80)),
        ("cmp r13, 0xffffffff80000000", &|a| {
            a.alu_ri(Alu::Cmp, Size::Q, Reg::R13, i32::MIN)
        }),
        ("and dil, 0xf", &|a| a.alu_ri(Alu::And, Size::B, Reg::RDI, 0xf)),
        ("cmp byte ptr [r15+0x10c], 0x0", &|a| {
            a.alu_ri(Alu::Cmp, Size::B, Mem::base(Reg::R15, 0x10c), 0)
        }),
        ("sbb rax, [rsp+0x8]", &|a| {
            a.alu_rm(Alu::Sbb, Size::Q, Reg::RAX, Mem::base(Reg::RSP, 8))
        }),
        ("test r10d, r11d", &|a| a.test_rr(Size::D, Reg::R10, Reg::R11)),
        ("test rax, 0x4", &|a| a.test_ri(Size::Q, Reg::RAX, 4)),
        ("test sil, 0x2", &|a| a.test_ri(Size::B, Reg::RSI, 2)),
        ("neg r9", &|a| a.unary(Unary::Neg, Size::Q, Reg::R9)),
        ("not ebp", &|a| a.unary(Unary::Not, Size::D, Reg::RBP)),
        ("mul r8", &|a| a.unary(Unary::Mul, Size::Q, Reg::R8)),
        ("imul rcx", &|a| a.unary(Unary::Imul, Size::Q, Reg::RCX)),
        ("div r11d", &|a| a.unary(Unary::Div, Size::D, Reg::R11)),
        ("idiv qword ptr [rsp]", &|a| {
            a.unary(Unary::Idiv, Size::Q, Mem::base(Reg::RSP, 0))
        }),
        ("imul r12, r13", &|a| a.imul_rr(Size::Q, Reg::R12, Reg::R13)),
        ("imul ecx, eax, 0x1021", &|a| {
            a.imul_rri(Size::D, Reg::RCX, Reg::RAX, 0x1021)
        }),
        ("imul r12, r9, 0x1021", &|a| {
            a.imul_rri(Size::Q, Reg::R12, Reg::R9, 0x1021)
        }),
        ("shl rax, 0x3f", &|a| a.shift_ri(ShiftOp::Shl, Size::Q, Reg::RAX, 63)),
        ("sar r10d, 0x1", &|a| a.shift_ri(ShiftOp::Sar, Size::D, Reg::R10, 1)),
        ("ror rbx, cl", &|a| a.shift_cl(ShiftOp::Ror, Size::Q, Reg::RBX)),
        ("shr esi, cl", &|a| a.shift_cl(ShiftOp::Shr, Size::D, Reg::RSI)),
        ("shlx r8, r9, r10", &|a| {
            a.shiftx(ShiftX::Shlx, Size::Q, Reg::R8, Reg::R9, Reg::R10)
        }),
        ("shrx eax, ebx, ecx", &|a| {
            a.shiftx(ShiftX::Shrx, Size::D, Reg::RAX, Reg::RBX, Reg::RCX)
        }),
        ("sarx r15, [rdi], r14", &|a| {
            a.shiftx(ShiftX::Sarx, Size::Q, Reg::R15, Mem::base(Reg::RDI, 0), Reg::R14)
        }),
        ("rorx r11, r12, 0x5", &|a| a.rorx(Size::Q, Reg::R11, Reg::R12, 5)),
        ("rorx eax, edx, 0x1f", &|a| a.rorx(Size::D, Reg::RAX, Reg::RDX, 31)),
        ("andn rax, rbx, r13", &|a| a.andn(Size::Q, Reg::RAX, Reg::RBX, Reg::R13)),
        ("andn r9d, r10d, ecx", &|a| a.andn(Size::D, Reg::R9, Reg::R10, Reg::RCX)),
        ("pext ecx, eax, edx", &|a| a.pext(Size::D, Reg::RCX, Reg::RAX, Reg::RDX)),
        ("pext r9, r10, rcx", &|a| a.pext(Size::Q, Reg::R9, Reg::R10, Reg::RCX)),
        ("pdep eax, r8d, ecx", &|a| a.pdep(Size::D, Reg::RAX, Reg::R8, Reg::RCX)),
        ("lahf", &|a| a.lahf()),
        ("sahf", &|a| a.sahf()),
        ("cmc", &|a| a.cmc()),
        ("lzcnt rax, r9", &|a| a.lzcnt(Size::Q, Reg::RAX, Reg::R9)),
        ("tzcnt r8d, eax", &|a| a.tzcnt(Size::D, Reg::R8, Reg::RAX)),
        ("popcnt rdx, rdx", &|a| a.popcnt(Size::Q, Reg::RDX, Reg::RDX)),
        ("bswap r13", &|a| a.bswap(Size::Q, Reg::R13)),
        ("bswap edi", &|a| a.bswap(Size::D, Reg::RDI)),
        ("bt rax, 0x3f", &|a| a.bt_ri(Size::Q, Reg::RAX, 63)),
        ("btc rcx, 0x2f", &|a| a.btc_ri(Size::Q, Reg::RCX, 47)),
        ("int 0x80", &|a| a.int(0x80)),
        ("syscall", &|a| a.syscall()),
        ("ud2", &|a| a.ud2()),
        ("setae sil", &|a| a.setcc(Cc::Ae, Reg::RSI)),
        ("sete [r15+0x109]", &|a| a.setcc(Cc::E, Mem::base(Reg::R15, 0x109))),
        ("cmovl r10, rbx", &|a| a.cmov(Cc::L, Size::Q, Reg::R10, Reg::RBX)),
        ("cmovne eax, [rsp+0x10]", &|a| {
            a.cmov(Cc::Ne, Size::D, Reg::RAX, Mem::base(Reg::RSP, 0x10))
        }),
        ("cqo", &|a| a.cqo(Size::Q)),
        ("cdq", &|a| a.cqo(Size::D)),
        ("cmc", &|a| a.cmc()),
        ("jmp qword ptr [r15+0x120]", &|a| {
            a.jmp_indirect(Mem::base(Reg::R15, 0x120))
        }),
        ("jmp qword ptr [rcx+0x8]", &|a| a.jmp_indirect(Mem::base(Reg::RCX, 8))),
        ("jmp rax", &|a| a.jmp_indirect(Reg::RAX)),
        ("call qword ptr [r15+0x138]", &|a| {
            a.call_indirect(Mem::base(Reg::R15, 0x138))
        }),
        ("call rax", &|a| a.call_indirect(Reg::RAX)),
        ("lock cmpxchg [rcx], rdx", &|a| {
            a.lock_cmpxchg(Size::Q, Mem::base(Reg::RCX, 0), Reg::RDX)
        }),
        ("lock cmpxchg [rcx], sil", &|a| {
            a.lock_cmpxchg(Size::B, Mem::base(Reg::RCX, 0), Reg::RSI)
        }),
        ("lock cmpxchg16b [rcx]", &|a| a.lock_cmpxchg16b(Mem::base(Reg::RCX, 0))),
        ("lock cmpxchg8b [rcx]", &|a| a.lock_cmpxchg8b(Mem::base(Reg::RCX, 0))),
        ("lock xadd [rcx], rdx", &|a| {
            a.lock_xadd(Size::Q, Mem::base(Reg::RCX, 0), Reg::RDX)
        }),
        ("lock xadd [rcx], edx", &|a| {
            a.lock_xadd(Size::D, Mem::base(Reg::RCX, 0), Reg::RDX)
        }),
        ("xchg [rcx], rdx", &|a| {
            a.xchg_mr(Size::Q, Mem::base(Reg::RCX, 0), Reg::RDX)
        }),
        ("xchg [rcx], dil", &|a| {
            a.xchg_mr(Size::B, Mem::base(Reg::RCX, 0), Reg::RDI)
        }),
        ("push r12", &|a| a.push(Reg::R12)),
        ("pop rbx", &|a| a.pop(Reg::RBX)),
        ("lock or dword ptr [rsp+0x8], 0x0", &|a| {
            a.lock_or_ri(Size::D, Mem::base(Reg::RSP, 8), 0)
        }),
        ("mfence", &|a| a.mfence()),
        ("ret", &|a| a.ret()),
    ]);
}

#[test]
fn sse_encodings() {
    let (x1, x9) = (Xmm(1), Xmm(9));
    let m = Mem::base(Reg::R15, 0x140);
    check(&[
        ("movdqa xmm1, xmm9", &|a| a.sse(Sse::Movdqa, x1, x9)),
        ("movdqa xmm9, [r15+0x140]", &|a| a.sse(Sse::Movdqa, x9, m)),
        ("movdqa [r15+0x140], xmm9", &|a| a.movdqa_store(m, x9)),
        ("movq xmm9, xmm1", &|a| a.sse(Sse::Movq, x9, x1)),
        ("movq xmm1, [r15+0x140]", &|a| a.sse(Sse::Movq, x1, m)),
        ("movhps xmm9, [r15+0x140]", &|a| a.movhps_load(x9, m)),
        ("movq xmm9, rax", &|a| a.mov_to_xmm(Size::Q, x9, Reg::RAX)),
        ("movd xmm1, r9d", &|a| a.mov_to_xmm(Size::D, x1, Reg::R9)),
        ("pinsrq xmm9, rax, 0x1", &|a| a.pinsrq_high(x9, Reg::RAX)),
        ("pextrq rcx, xmm9, 0x1", &|a| a.pextrq_high(Reg::RCX, x9)),
        ("pxor xmm1, xmm9", &|a| a.sse(Sse::Pxor, x1, x9)),
        ("por xmm1, xmm9", &|a| a.sse(Sse::Por, x1, x9)),
        ("pand xmm1, xmm9", &|a| a.sse(Sse::Pand, x1, x9)),
        ("pandn xmm1, xmm9", &|a| a.sse(Sse::Pandn, x1, x9)),
        ("paddb xmm1, xmm9", &|a| a.sse(Sse::Paddb, x1, x9)),
        ("paddw xmm1, xmm9", &|a| a.sse(Sse::Paddw, x1, x9)),
        ("paddd xmm1, xmm9", &|a| a.sse(Sse::Paddd, x1, x9)),
        ("paddq xmm1, xmm9", &|a| a.sse(Sse::Paddq, x1, x9)),
        ("psubb xmm1, xmm9", &|a| a.sse(Sse::Psubb, x1, x9)),
        ("psubw xmm1, xmm9", &|a| a.sse(Sse::Psubw, x1, x9)),
        ("psubd xmm1, xmm9", &|a| a.sse(Sse::Psubd, x1, x9)),
        ("psubq xmm1, xmm9", &|a| a.sse(Sse::Psubq, x1, x9)),
        ("phaddw xmm1, xmm9", &|a| a.sse(Sse::Phaddw, x1, x9)),
        ("phaddd xmm1, xmm9", &|a| a.sse(Sse::Phaddd, x1, x9)),
        ("pmuludq xmm1, xmm9", &|a| a.sse(Sse::Pmuludq, x1, x9)),
        ("pmuldq xmm1, xmm9", &|a| a.sse(Sse::Pmuldq, x1, x9)),
        ("pmovsxbw xmm1, xmm9", &|a| a.sse(Sse::Pmovsxbw, x1, x9)),
        ("pmovsxwd xmm1, xmm9", &|a| a.sse(Sse::Pmovsxwd, x1, x9)),
        ("pmovsxdq xmm1, xmm9", &|a| a.sse(Sse::Pmovsxdq, x1, x9)),
        ("pmovzxbw xmm1, xmm9", &|a| a.sse(Sse::Pmovzxbw, x1, x9)),
        ("pmovzxwd xmm1, xmm9", &|a| a.sse(Sse::Pmovzxwd, x1, x9)),
        ("pmovzxdq xmm1, xmm9", &|a| a.sse(Sse::Pmovzxdq, x1, x9)),
        ("paddusb xmm1, xmm9", &|a| a.sse(Sse::Paddusb, x1, x9)),
        ("pcmpeqd xmm1, xmm9", &|a| a.sse(Sse::Pcmpeqd, x1, x9)),
        ("punpcklbw xmm1, xmm9", &|a| a.sse(Sse::Punpcklbw, x1, x9)),
        ("punpckhbw xmm1, xmm9", &|a| a.sse(Sse::Punpckhbw, x1, x9)),
        ("punpcklwd xmm1, xmm9", &|a| a.sse(Sse::Punpcklwd, x1, x9)),
        ("punpckhwd xmm1, xmm9", &|a| a.sse(Sse::Punpckhwd, x1, x9)),
        ("punpckldq xmm1, xmm9", &|a| a.sse(Sse::Punpckldq, x1, x9)),
        ("punpckhdq xmm1, xmm9", &|a| a.sse(Sse::Punpckhdq, x1, x9)),
        ("punpcklqdq xmm1, xmm9", &|a| a.sse(Sse::Punpcklqdq, x1, x9)),
        ("punpckhqdq xmm1, xmm9", &|a| a.sse(Sse::Punpckhqdq, x1, x9)),
        ("pshufb xmm1, xmm9", &|a| a.sse(Sse::Pshufb, x1, x9)),
        ("aesenc xmm1, xmm9", &|a| a.sse(Sse::Aesenc, x1, x9)),
        ("aesenclast xmm1, xmm9", &|a| a.sse(Sse::Aesenclast, x1, x9)),
        ("aesdec xmm1, xmm9", &|a| a.sse(Sse::Aesdec, x1, x9)),
        ("aesdeclast xmm1, xmm9", &|a| a.sse(Sse::Aesdeclast, x1, x9)),
        ("aesimc xmm1, xmm9", &|a| a.sse(Sse::Aesimc, x1, x9)),
        ("sha256rnds2 xmm1, xmm9", &|a| a.sse(Sse::Sha256rnds2, x1, x9)),
        ("sha256msg1 xmm1, xmm9", &|a| a.sse(Sse::Sha256msg1, x1, x9)),
        ("sha256msg2 xmm1, xmm9", &|a| a.sse(Sse::Sha256msg2, x1, x9)),
        ("pshufd xmm1, xmm9, 0x1b", &|a| a.sse_imm(SseImm::Pshufd, x1, x9, 0x1b)),
        ("gf2p8affineqb xmm1, xmm9, 0x0", &|a| {
            a.sse_imm(SseImm::Gf2p8affineqb, x1, x9, 0)
        }),
        ("palignr xmm1, xmm9, 0x4", &|a| a.sse_imm(SseImm::Palignr, x1, x9, 4)),
        ("pclmulhqhqdq xmm1, xmm9", &|a| {
            a.sse_imm(SseImm::Pclmulqdq, x1, x9, 0x11)
        }),
        ("sha1rnds4 xmm1, xmm9, 0x2", &|a| {
            a.sse_imm(SseImm::Sha1rnds4, x1, x9, 2)
        }),
        ("pslld xmm9, 0x1", &|a| a.sse_shift(SseShift::Pslld, x9, 1)),
        ("psrld xmm9, 0x1f", &|a| a.sse_shift(SseShift::Psrld, x9, 31)),
        ("psllw xmm9, 0xf", &|a| a.sse_shift(SseShift::Psllw, x9, 15)),
        ("psrlw xmm9, 0xf", &|a| a.sse_shift(SseShift::Psrlw, x9, 15)),
        ("psrlq xmm9, 0x3f", &|a| a.sse_shift(SseShift::Psrlq, x9, 63)),
        ("psllq xmm9, 0x20", &|a| a.sse_shift(SseShift::Psllq, x9, 32)),
        ("pslldq xmm9, 0xc", &|a| a.sse_shift(SseShift::Pslldq, x9, 12)),
        ("psrldq xmm9, 0x4", &|a| a.sse_shift(SseShift::Psrldq, x9, 4)),
        ("crc32 eax, dl", &|a| a.crc32c(Size::B, Reg::RAX, Reg::RDX)),
        ("crc32 eax, sil", &|a| a.crc32c(Size::B, Reg::RAX, Reg::RSI)),
        ("crc32 eax, dx", &|a| a.crc32c(Size::W, Reg::RAX, Reg::RDX)),
        ("crc32 eax, r9d", &|a| a.crc32c(Size::D, Reg::RAX, Reg::R9)),
        ("crc32 rax, rdx", &|a| a.crc32c(Size::Q, Reg::RAX, Reg::RDX)),
    ]);
}

#[test]
fn vex_encodings() {
    let (x1, x9) = (Xmm(1), Xmm(9));
    check(&[
        ("vmovdqa xmm1, xmm9", &|a| a.vex_unary(Sse::Movdqa, x1, x9)),
        ("vpand xmm1, xmm2, xmm9", &|a| a.vex_sse(Sse::Pand, x1, Xmm(2), x9)),
        ("vpandn xmm1, xmm2, xmm9", &|a| a.vex_sse(Sse::Pandn, x1, Xmm(2), x9)),
        ("vpaddq xmm1, xmm2, xmm9", &|a| a.vex_sse(Sse::Paddq, x1, Xmm(2), x9)),
        ("vpshufb xmm1, xmm2, xmm9", &|a| a.vex_sse(Sse::Pshufb, x1, Xmm(2), x9)),
        ("vpminsb xmm1, xmm2, xmm9", &|a| a.vex_sse(Sse::Pminsb, x1, Xmm(2), x9)),
        ("vpcmpeqq xmm1, xmm2, xmm9", &|a| {
            a.vex_sse(Sse::Pcmpeqq, x1, Xmm(2), x9)
        }),
        ("vpcmpgtq xmm1, xmm2, xmm9", &|a| {
            a.vex_sse(Sse::Pcmpgtq, x1, Xmm(2), x9)
        }),
        ("vpabsb xmm1, xmm9", &|a| a.vex_unary(Sse::Pabsb, x1, x9)),
        ("vpmovsxbw xmm1, xmm9", &|a| a.vex_unary(Sse::Pmovsxbw, x1, x9)),
        ("vpslld xmm1, xmm2, 0x3", &|a| {
            a.vex_shift_imm(SseShift::Pslld, x1, Xmm(2), 3)
        }),
        ("vpshufd xmm1, xmm9, 0x1b", &|a| a.vex_pshufd(x1, x9, 0x1b)),
        ("vpalignr xmm1, xmm2, xmm9, 0x4", &|a| a.vex_palignr(x1, Xmm(2), x9, 4)),
        ("vpmovzxbw xmm1, xmm9", &|a| a.vex_unary(Sse::Pmovzxbw, x1, x9)),
        ("vpmaddwd xmm1, xmm2, xmm9", &|a| {
            a.vex_sse(Sse::Pmaddwd, x1, Xmm(2), x9)
        }),
        ("vphaddd xmm1, xmm2, xmm9", &|a| a.vex_sse(Sse::Phaddd, x1, Xmm(2), x9)),
        ("vpaddd xmm1, xmm2, xmm9", &|a| a.vex_sse(Sse::Paddd, x1, Xmm(2), x9)),
        ("vpunpcklqdq xmm1, xmm2, xmm9", &|a| {
            a.vex_sse(Sse::Punpcklqdq, x1, Xmm(2), x9)
        }),
        ("vpsrldq xmm1, xmm2, 0x8", &|a| {
            a.vex_shift_imm(SseShift::Psrldq, x1, Xmm(2), 8)
        }),
    ]);
}

#[test]
fn fp_encodings() {
    let (x1, x9) = (Xmm(1), Xmm(9));
    let m = Mem::base(Reg::RSP, 0x10);
    check(&[
        ("addss xmm1, xmm9", &|a| a.sse(Sse::Addss, x1, x9)),
        ("addsd xmm1, [rsp+0x10]", &|a| a.sse(Sse::Addsd, x1, m)),
        ("subss xmm1, xmm9", &|a| a.sse(Sse::Subss, x1, x9)),
        ("subsd xmm1, xmm9", &|a| a.sse(Sse::Subsd, x1, x9)),
        ("mulss xmm1, xmm9", &|a| a.sse(Sse::Mulss, x1, x9)),
        ("mulsd xmm1, xmm9", &|a| a.sse(Sse::Mulsd, x1, x9)),
        ("divss xmm1, xmm9", &|a| a.sse(Sse::Divss, x1, x9)),
        ("divsd xmm1, xmm9", &|a| a.sse(Sse::Divsd, x1, x9)),
        ("sqrtss xmm1, xmm9", &|a| a.sse(Sse::Sqrtss, x1, x9)),
        ("sqrtsd xmm1, xmm9", &|a| a.sse(Sse::Sqrtsd, x1, x9)),
        ("minss xmm1, xmm9", &|a| a.sse(Sse::Minss, x1, x9)),
        ("minsd xmm1, xmm9", &|a| a.sse(Sse::Minsd, x1, x9)),
        ("maxss xmm1, xmm9", &|a| a.sse(Sse::Maxss, x1, x9)),
        ("maxsd xmm1, xmm9", &|a| a.sse(Sse::Maxsd, x1, x9)),
        ("minps xmm1, xmm9", &|a| a.sse(Sse::Minps, x1, x9)),
        ("minpd xmm1, xmm9", &|a| a.sse(Sse::Minpd, x1, x9)),
        ("maxps xmm1, xmm9", &|a| a.sse(Sse::Maxps, x1, x9)),
        ("maxpd xmm1, xmm9", &|a| a.sse(Sse::Maxpd, x1, x9)),
        ("ucomiss xmm1, xmm9", &|a| a.sse(Sse::Ucomiss, x1, x9)),
        ("ucomisd xmm1, xmm9", &|a| a.sse(Sse::Ucomisd, x1, x9)),
        ("cvtss2sd xmm1, xmm9", &|a| a.sse(Sse::Cvtss2sd, x1, x9)),
        ("cvtsd2ss xmm1, xmm9", &|a| a.sse(Sse::Cvtsd2ss, x1, x9)),
        ("addps xmm1, xmm9", &|a| a.sse(Sse::Addps, x1, x9)),
        ("addpd xmm1, xmm9", &|a| a.sse(Sse::Addpd, x1, x9)),
        ("subps xmm1, xmm9", &|a| a.sse(Sse::Subps, x1, x9)),
        ("subpd xmm1, xmm9", &|a| a.sse(Sse::Subpd, x1, x9)),
        ("mulps xmm1, xmm9", &|a| a.sse(Sse::Mulps, x1, x9)),
        ("mulpd xmm1, xmm9", &|a| a.sse(Sse::Mulpd, x1, x9)),
        ("divps xmm1, xmm9", &|a| a.sse(Sse::Divps, x1, x9)),
        ("divpd xmm1, xmm9", &|a| a.sse(Sse::Divpd, x1, x9)),
        ("cvtdq2ps xmm1, xmm9", &|a| a.sse(Sse::Cvtdq2ps, x1, x9)),
        ("cvttps2dq xmm1, xmm9", &|a| a.sse(Sse::Cvttps2dq, x1, x9)),
        ("pcmpeqq xmm1, xmm9", &|a| a.sse(Sse::Pcmpeqq, x1, x9)),
        ("cmpunordss xmm1, xmm9", &|a| a.sse_imm(SseImm::Cmpss, x1, x9, 3)),
        ("cmpeqsd xmm1, xmm9", &|a| a.sse_imm(SseImm::Cmpsd, x1, x9, 0)),
        ("cmpnleps xmm1, xmm9", &|a| a.sse_imm(SseImm::Cmpps, x1, x9, 6)),
        ("cmpnltpd xmm1, xmm9", &|a| a.sse_imm(SseImm::Cmppd, x1, x9, 5)),
        ("roundss xmm1, xmm9, 0x8", &|a| a.sse_imm(SseImm::Roundss, x1, x9, 8)),
        ("roundsd xmm1, xmm9, 0x0", &|a| a.sse_imm(SseImm::Roundsd, x1, x9, 0)),
        ("movq rax, xmm9", &|a| a.xmm_to_gpr(Size::Q, Reg::RAX, x9)),
        ("movd r8d, xmm9", &|a| a.xmm_to_gpr(Size::D, Reg::R8, x9)),
        ("cvtsi2ss xmm1, r9d", &|a| a.cvt_int_to_fp(false, Size::D, x1, Reg::R9)),
        ("cvtsi2sd xmm1, rax", &|a| a.cvt_int_to_fp(true, Size::Q, x1, Reg::RAX)),
        ("cvttss2si r8d, xmm9", &|a| {
            a.cvt_fp_to_int_trunc(false, Size::D, Reg::R8, x9)
        }),
        ("cvttsd2si rax, xmm9", &|a| {
            a.cvt_fp_to_int_trunc(true, Size::Q, Reg::RAX, x9)
        }),
        ("movmskps eax, xmm9", &|a| a.movmsk(false, Reg::RAX, x9)),
        ("movmskpd r9d, xmm9", &|a| a.movmsk(true, Reg::R9, x9)),
        ("stmxcsr [rsp+0x10]", &|a| a.stmxcsr(m)),
        ("ldmxcsr [rsp+0x10]", &|a| a.ldmxcsr(m)),
        ("vfmadd231ss xmm1, xmm9, xmm1", &|a| {
            a.vfmadd231(false, false, x1, x9, x1)
        }),
        ("vfmadd231sd xmm1, xmm9, xmm1", &|a| {
            a.vfmadd231(true, false, x1, x9, x1)
        }),
        ("vfmadd231ps xmm1, xmm9, xmm1", &|a| {
            a.vfmadd231(false, true, x1, x9, x1)
        }),
        ("vfmadd231pd xmm1, xmm9, xmm1", &|a| a.vfmadd231(true, true, x1, x9, x1)),
        ("sqrtps xmm1, xmm9", &|a| a.sse(Sse::Sqrtps, x1, x9)),
        ("cvtps2pd xmm1, xmm9", &|a| a.sse(Sse::Cvtps2pd, x1, x9)),
        ("cvtpd2ps xmm1, xmm9", &|a| a.sse(Sse::Cvtpd2ps, x1, x9)),
        ("packssdw xmm1, xmm9", &|a| a.sse(Sse::Packssdw, x1, x9)),
        ("packusdw xmm1, xmm9", &|a| a.sse(Sse::Packusdw, x1, x9)),
        ("ptest xmm1, xmm9", &|a| a.sse(Sse::Ptest, x1, x9)),
        ("vcvtph2ps xmm1, xmm9", &|a| a.vcvtph2ps(x1, x9)),
        ("vcvtph2ps xmm9, xmm1", &|a| a.vcvtph2ps(x9, x1)),
        ("vcvtps2ph xmm1, xmm9, 0x0", &|a| a.vcvtps2ph(x1, x9)),
        ("vcvtps2ph xmm9, xmm1, 0x0", &|a| a.vcvtps2ph(x9, x1)),
    ]);
}

#[test]
fn evex_encodings() {
    let (x1, x17, x18, x19) = (Xmm(1), Xmm(17), Xmm(18), Xmm(19));
    check(&[
        ("vpopcntb xmm17, xmm18", &|a| {
            a.evex_unary(Evex::Vpopcntb, x17, x18, None, false)
        }),
        ("vpabsq xmm17, xmm18", &|a| {
            a.evex_unary(Evex::Vpabsq, x17, x18, None, false)
        }),
        ("vpternlogq xmm1, xmm2, xmm9, 0xca", &|a| {
            a.vpternlog(true, x1, Xmm(2), Xmm(9), 0xca, None, false)
        }),
        ("vpternlogd xmm1{k2}, xmm2, xmm9, 0xca", &|a| {
            a.vpternlog(false, x1, Xmm(2), Xmm(9), 0xca, Some(Kreg(2)), false)
        }),
        ("vprolq xmm1, xmm2, 0x7", &|a| a.vprol_imm(true, true, x1, Xmm(2), 7)),
        ("vprord xmm1, xmm2, 0x7", &|a| a.vprol_imm(false, false, x1, Xmm(2), 7)),
        ("vpsraq xmm1, xmm2, 0x7", &|a| a.vpsraq_imm(x1, Xmm(2), 7)),
        ("vpcmpltub k1, xmm2, xmm9", &|a| {
            a.vpcmp(Size::B, false, Kreg(1), Xmm(2), Xmm(9), 1)
        }),
        ("vpcmpeqb k1, xmm2, xmm9", &|a| {
            a.vpcmp_eq(Size::B, Kreg(1), Xmm(2), Xmm(9))
        }),
        ("vptestmq k1, xmm2, xmm9", &|a| {
            a.vptestm(Size::Q, Kreg(1), Xmm(2), Xmm(9))
        }),
        ("vpmovm2b xmm17, k3", &|a| a.vpmovm2(Size::B, x17, Kreg(3))),
        ("vpmovm2q xmm17, k3", &|a| a.vpmovm2(Size::Q, x17, Kreg(3))),
        ("vpermi2b xmm17, xmm18, xmm19", &|a| {
            a.evex_op(Evex::Vpermi2b, x17, x18, x19, None, false)
        }),
        ("vpsllvw xmm17, xmm18, xmm19", &|a| {
            a.evex_op(Evex::Vpsllvw, x17, x18, x19, None, false)
        }),
    ]);
}

type ByteCase<'a> = (&'a [u8], &'a dyn Fn(&mut Asm));

/// Exact bytes for encodings checked with `llvm-mc -triple=x86_64 -x86-asm-syntax=intel -show-encoding`.
#[test]
fn known_bytes() {
    let cases: [ByteCase; 9] = [
        (&[0xc4, 0xc2, 0x69, 0x00, 0xc9], &|a| {
            a.vex_sse(Sse::Pshufb, Xmm(1), Xmm(2), Xmm(9))
        }),
        (&[0xc4, 0xc3, 0x69, 0x0f, 0xc9, 0x04], &|a| {
            a.vex_palignr(Xmm(1), Xmm(2), Xmm(9), 4)
        }),
        (&[0x62, 0xd3, 0xed, 0x08, 0x25, 0xc9, 0xca], &|a| {
            a.vpternlog(true, Xmm(1), Xmm(2), Xmm(9), 0xca, None, false)
        }),
        (&[0x62, 0x03, 0x8d, 0x83, 0x25, 0xfd, 0xca], &|a| {
            a.vpternlog(true, Xmm(31), Xmm(30), Xmm(29), 0xca, Some(Kreg(3)), true)
        }),
        (&[0x62, 0xf1, 0xf5, 0x08, 0x72, 0xca, 0x07], &|a| {
            a.vprol_imm(true, true, Xmm(1), Xmm(2), 7)
        }),
        (&[0x62, 0xf2, 0x7d, 0x08, 0x54, 0xca], &|a| {
            a.evex_unary(Evex::Vpopcntb, Xmm(1), Xmm(2), None, false)
        }),
        (&[0x62, 0xa2, 0x7d, 0x08, 0x54, 0xca], &|a| {
            a.evex_unary(Evex::Vpopcntb, Xmm(17), Xmm(18), None, false)
        }),
        (&[0x62, 0xe2, 0x7e, 0x08, 0x28, 0xcb], &|a| {
            a.vpmovm2(Size::B, Xmm(17), Kreg(3))
        }),
        (&[0x62, 0xa2, 0x6d, 0x00, 0x75, 0xcb], &|a| {
            a.evex_op(Evex::Vpermi2b, Xmm(17), Xmm(18), Xmm(19), None, false)
        }),
    ];
    let mut failures = Vec::new();
    for (want, emit) in cases {
        let mut a = Asm::new();
        emit(&mut a);
        let got = a.finish().unwrap();
        if got != want {
            failures.push(format!("want {want:02x?}, got {got:02x?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn labels_and_branches() {
    let mut a = Asm::new();
    let top = a.new_label();
    let bottom = a.new_label();
    a.bind(top);
    a.jcc(Cc::Ne, bottom); // forward: rel32
    a.jmp(top); // backward: rel8
    let site = a.jmp_rel32(bottom);
    a.lea_label(Reg::R9, top);
    a.bind(bottom);
    a.ret();
    let code = a.finish().unwrap();
    let mut decoder = Decoder::with_ip(64, &code, 0, DecoderOptions::NONE);
    let insns: Vec<_> = std::iter::from_fn(|| decoder.can_decode().then(|| decoder.decode())).collect();
    let ret_at = insns.last().unwrap().ip();
    assert_eq!(insns[0].len(), 6);
    assert_eq!(insns[0].near_branch_target(), ret_at);
    assert_eq!(insns[1].len(), 2);
    assert_eq!(insns[1].near_branch_target(), 0);
    assert_eq!(insns[2].len(), 5);
    assert_eq!(site, insns[2].ip() as usize + 1);
    assert_eq!(insns[3].ip_rel_memory_address(), 0);
}
