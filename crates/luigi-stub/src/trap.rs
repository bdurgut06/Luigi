//! Entry/exit trampolines (EL1 ring-0, EL0 ring-3 via `sysretq`/`syscall`) and IDT exception stubs.

use core::arch::global_asm;
use core::mem::offset_of;

use luigi_mmu::proto::VcpuPrivState;
use luigi_mmu::views::PRIV_VA;

/// Saved CPU register frame passed by the IDT assembly stubs to Rust handlers.
#[repr(C)]
pub struct TrapFrame {
    pub r15: u64,
    pub r14: u64,
    pub r13: u64,
    pub r12: u64,
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rdi: u64,
    pub rsi: u64,
    pub rbp: u64,
    pub rbx: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rax: u64,
    pub vector: u64,
    pub error_code: u64,
    pub rip: u64,
    pub cs: u64,
    pub rflags: u64,
    pub rsp: u64,
    pub ss: u64,
}

impl TrapFrame {
    pub fn reg(&self, idx: u8) -> u64 {
        match idx {
            0 => self.rax,
            1 => self.rcx,
            2 => self.rdx,
            3 => self.rbx,
            4 => self.rsp,
            5 => self.rbp,
            6 => self.rsi,
            7 => self.rdi,
            8 => self.r8,
            9 => self.r9,
            10 => self.r10,
            11 => self.r11,
            12 => self.r12,
            13 => self.r13,
            14 => self.r14,
            15 => self.r15,
            _ => 0,
        }
    }

    pub fn set_reg(&mut self, idx: u8, val: u64) {
        match idx {
            0 => self.rax = val,
            1 => self.rcx = val,
            2 => self.rdx = val,
            3 => self.rbx = val,
            4 => self.rsp = val,
            5 => self.rbp = val,
            6 => self.rsi = val,
            7 => self.rdi = val,
            8 => self.r8 = val,
            9 => self.r9 = val,
            10 => self.r10 = val,
            11 => self.r11 = val,
            12 => self.r12 = val,
            13 => self.r13 = val,
            14 => self.r14 = val,
            15 => self.r15 = val,
            _ => {}
        }
    }
}

/// Return value of `enter_el1` / `enter_el0` when an arm64 abort unwound back to the dispatcher.
pub const RUN_ABORTED: u64 = 1;

const PRIV_EL0_SAVED_RSP: u64 = PRIV_VA + offset_of!(VcpuPrivState, el0_saved_rsp) as u64;
const PRIV_CTX_VA: u64 = PRIV_VA + offset_of!(VcpuPrivState, ctx_va) as u64;
const CTX_FPSR: u64 = 836;
const PRIV_ABORT_RSP: u64 = PRIV_VA + offset_of!(VcpuPrivState, abort_rsp) as u64;
const PRIV_ABORT_RIP: u64 = PRIV_VA + offset_of!(VcpuPrivState, abort_rip) as u64;
const EL1_FRAME_BYTES: u64 = (256 * 8 + 8) as u64;

global_asm!(
    // ---- enter_el1(ctx: rdi, code: rsi, r14_val: rdx) -> u64 ----
    ".global luigi_enter_el1",
    "luigi_enter_el1:",
    "push rbx",
    "push rbp",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    // Save unwind target for arm64 aborts raised inside translated code.
    "movabs rax, {abort_rsp}",
    "mov [rax], rsp",
    "movabs rax, {abort_rip}",
    "lea rcx, [rip + luigi_abort_return]",
    "mov [rax], rcx",
    // Allocate spill frame (keeps 16-byte alignment after 6 pushes + return address).
    "sub rsp, {frame}",
    "mov eax, 0x1f80",
    "mov [rsp + 2048], eax",
    "ldmxcsr [rsp + 2048]",
    "mov r15, rdi",
    "mov r14, rdx",
    "jmp rsi",

    // Normal exit from translated EL1 code (`ctx.epilogue`).
    ".global luigi_el1_epilogue",
    "luigi_el1_epilogue:",
    "add rsp, {frame}",
    // Translated code owns MXCSR until it exits: add its sticky exception flags to FPSR.
    "sub rsp, 16",
    "stmxcsr [rsp]",
    "mov eax, [rsp]",
    "add rsp, 16",
    "mov ecx, eax",
    "and ecx, 1",        // IE -> IOC
    "shr eax, 1",
    "and eax, 0x1e",     // ZE, OE, UE, PE -> DZC, OFC, UFC, IXC
    "or eax, ecx",
    "or dword ptr [r15 + {ctx_fpsr}], eax",
    "xor eax, eax", // RUN_EXIT
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbp",
    "pop rbx",
    "ret",

    // ---- enter_el0(ctx: rdi, code: rsi, user_stack: rdx, r14_val: rcx) -> u64 ----
    ".global luigi_enter_el0",
    "luigi_enter_el0:",
    "push rbx",
    "push rbp",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "movabs rax, {saved_rsp}",
    "mov [rax], rsp",
    "movabs rax, {abort_rsp}",
    "mov [rax], rsp",
    "movabs rax, {abort_rip}",
    "lea r8, [rip + luigi_abort_return]",
    "mov [rax], r8",
    "mov r15, rdi",
    "mov r14, rcx",
    "sub rsp, 16",
    "mov eax, 0x1f80",
    "mov [rsp], eax",
    "ldmxcsr [rsp]",
    "add rsp, 16",
    "mov rcx, rsi",    // SYSRETQ loads RIP from RCX
    "mov r11, 0x002",  // SYSRETQ loads RFLAGS from R11 (IF=0)
    "mov rsp, rdx",    // ring-3 spill stack
    "sysretq",

    // Ring-3 SYSCALL entry (`LSTAR`): invoked by `EL0_EPILOGUE_VA`.
    ".global luigi_el0_syscall_entry",
    "luigi_el0_syscall_entry:",
    "movabs rax, {saved_rsp}",
    "mov rsp, [rax]",
    // Translated code owns MXCSR until it exits: add its sticky exception flags to FPSR.
    "sub rsp, 16",
    "stmxcsr [rsp]",
    "mov eax, [rsp]",
    "add rsp, 16",
    "mov ecx, eax",
    "and ecx, 1",        // IE -> IOC
    "shr eax, 1",
    "and eax, 0x1e",     // ZE, OE, UE, PE -> DZC, OFC, UFC, IXC
    "or eax, ecx",
    "or dword ptr [r15 + {ctx_fpsr}], eax",
    "xor eax, eax", // RUN_EXIT
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbp",
    "pop rbx",
    "ret",

    // Abort unwind target (`iretq` lands here with rsp = abort_rsp, cs = 0x08, ss = 0x10).
    ".global luigi_abort_return",
    "luigi_abort_return:",
    "mov eax, 1", // RUN_ABORTED
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbp",
    "pop rbx",
    "ret",

    // Ring-0 helper trampoline (`rax = (id<<32)|imm, rcx = arg0, rdx = arg1 -> rax`).
    // Entering via `call`: rsp % 16 == 8. Push 5 regs (40 bytes) -> rsp % 16 == 0.
    ".global luigi_el1_helper_trampoline",
    "luigi_el1_helper_trampoline:",
    "push rsi",
    "push rdi",
    "push r8",
    "push r9",
    "push r10",
    "sub rsp, 16",
    "stmxcsr [rsp]",
    "mov dword ptr [rsp + 4], 0x1f80",
    "ldmxcsr [rsp + 4]",
    "mov rdi, r15",
    "mov rsi, rax",
    "mov r8, rcx",
    "mov rcx, rdx",
    "mov rdx, r8",
    "call luigi_stub_helper_exec",
    "ldmxcsr [rsp]",
    "add rsp, 16",
    "pop r10",
    "pop r9",
    "pop r8",
    "pop rdi",
    "pop rsi",
    "ret",

    // ---- probe_gs(offset: rdi) -> u64: 1 if reading `gs:[offset]` raises `#GP` (the handler continues at `_fault`) ----
    ".global luigi_probe_gs",
    "luigi_probe_gs:",
    "movzx eax, byte ptr gs:[rdi]",
    "xor eax, eax",
    "ret",
    ".global luigi_probe_gs_fault",
    "luigi_probe_gs_fault:",
    "mov eax, 1",
    "ret",

    // ---- Shared ISR dispatcher ----
    "luigi_isr_common:",
    "push rax",
    "push rcx",
    "push rdx",
    "push rbx",
    "push rbp",
    "push rsi",
    "push rdi",
    "push r8",
    "push r9",
    "push r10",
    "push r11",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "mov rdi, rsp",
    "sub rsp, 16",
    "stmxcsr [rsp]",
    "mov eax, [rsp]",
    "test eax, 0x3d",
    "jz 2f",
    "movabs rdx, {priv_ctx}",
    "mov rdx, [rdx]",
    "mov ecx, eax",
    "and ecx, 1",
    "and eax, 0x3d",
    "shr eax, 1",
    "and eax, 0x1f",
    "or eax, ecx",
    "or dword ptr [rdx + {ctx_fpsr}], eax",
    "2:",
    "mov dword ptr [rsp], 0x1f80",
    "ldmxcsr [rsp]",
    "cld",
    "call luigi_trap_dispatch",
    "mov dword ptr [rsp], 0x1f80",
    "ldmxcsr [rsp]",
    "add rsp, 16",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop r11",
    "pop r10",
    "pop r9",
    "pop r8",
    "pop rdi",
    "pop rsi",
    "pop rbp",
    "pop rbx",
    "pop rdx",
    "pop rcx",
    "pop rax",
    "add rsp, 16", // pop vector + error_code
    "iretq",

    ".global luigi_isr_ud",
    "luigi_isr_ud:",
    "push 0",
    "push 6",
    "jmp luigi_isr_common",

    ".global luigi_isr_df",
    "luigi_isr_df:",
    "push 8",
    "jmp luigi_isr_common",

    ".global luigi_isr_gp",
    "luigi_isr_gp:",
    "push 13",
    "jmp luigi_isr_common",

    ".global luigi_isr_pf",
    "luigi_isr_pf:",
    "push 14",
    "jmp luigi_isr_common",

    ".global luigi_isr_soft_tlb",
    "luigi_isr_soft_tlb:",
    "push 0",
    "push 0x80",
    "jmp luigi_isr_common",

    ".global luigi_isr_helper",
    "luigi_isr_helper:",
    "push 0",
    "push 0x81",
    "jmp luigi_isr_common",

    ".global luigi_isr_generic",
    "luigi_isr_generic:",
    "push 0",
    "push 0xFF",
    "jmp luigi_isr_common",

    saved_rsp = const PRIV_EL0_SAVED_RSP,
    abort_rsp = const PRIV_ABORT_RSP,
    abort_rip = const PRIV_ABORT_RIP,
    priv_ctx = const PRIV_CTX_VA,
    ctx_fpsr = const CTX_FPSR,
    frame = const EL1_FRAME_BYTES,
);

unsafe extern "C" {
    pub fn luigi_enter_el1(ctx: u64, code: u64, r14_val: u64) -> u64;
    pub fn luigi_el1_epilogue();
    pub fn luigi_el1_helper_trampoline();
    pub fn luigi_enter_el0(ctx: u64, code: u64, user_stack: u64, r14_val: u64) -> u64;
    pub fn luigi_probe_gs(offset: u64) -> u64;
    pub fn luigi_probe_gs_fault();
    pub fn luigi_el0_syscall_entry();
    pub fn luigi_isr_ud();
    pub fn luigi_isr_df();
    pub fn luigi_isr_gp();
    pub fn luigi_isr_pf();
    pub fn luigi_isr_soft_tlb();
    pub fn luigi_isr_helper();
    pub fn luigi_isr_generic();
}
