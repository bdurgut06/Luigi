//! Low-level x86-64 architecture helpers for the ring-0 stub (GDT/TSS/IDT, MSRs, CRs, TLB, port exit).

use core::arch::asm;

use luigi_mmu::proto::{ExitCmd, FEAT_INVPCID, FEAT_PCID, LUIGI_EXIT_PORT, VcpuPrivState};
use luigi_mmu::views::{GDT_VA, IDT_VA, IST1_STACK_TOP_VA, IST2_STACK_TOP_VA, STUB_STACK_TOP_VA};

// Segment selectors matching `init_gdt_tss`.
pub const SEL_KERNEL_CS: u16 = 0x08;
pub const SEL_KERNEL_DS: u16 = 0x10;
pub const SEL_TSS: u16 = 0x30;

// MSRs.
const IA32_EFER: u32 = 0xC000_0080;
const IA32_STAR: u32 = 0xC000_0081;
const IA32_LSTAR: u32 = 0xC000_0082;
const IA32_FMASK: u32 = 0xC000_0084;
const EFER_SCE: u64 = 1 << 0;

/// Issues a synchronous hypercall exit to the host VMM via `out dx, al`.
///
/// The host reads and writes `priv_state` during the exit. Its address is passed to the `asm!` block so the compiler
/// knows: without that, it may assume that nothing else touches the exclusively borrowed struct, and reuse values from
/// before the exit (such as a stale `exit_res`) in optimized builds.
#[inline]
pub fn host_exit(priv_state: &mut VcpuPrivState, cmd: ExitCmd) {
    crate::shootdown::leave_guest(priv_state);
    // SAFETY: `LUIGI_EXIT_PORT` is handled exclusively by the host VMM as our hypercall channel.
    unsafe {
        asm!(
            "out dx, al",
            in("dx") LUIGI_EXIT_PORT,
            in("al") cmd as u8,
            in("rsi") core::ptr::from_mut(priv_state),
            options(nostack, preserves_flags),
        );
    }
    crate::shootdown::enter_guest(priv_state);
}

#[inline]
pub fn pause() {
    // SAFETY: `pause` is a spin-wait hint with no side effects.
    unsafe { asm!("pause", options(nomem, nostack, preserves_flags)) };
}

#[inline]
pub fn rdtsc() -> u64 {
    let lo: u32;
    let hi: u32;
    // SAFETY: `rdtsc` reads the timestamp counter with no side effects.
    unsafe {
        asm!(
            "rdtsc",
            out("eax") lo,
            out("edx") hi,
            options(nomem, nostack, preserves_flags),
        );
    }
    ((hi as u64) << 32) | lo as u64
}

#[inline]
pub fn read_cr2() -> u64 {
    let val: u64;
    // SAFETY: reading CR2 in ring 0 is side-effect-free.
    unsafe {
        asm!("mov {}, cr2", out(reg) val, options(nomem, nostack, preserves_flags));
    }
    val
}

#[inline]
pub fn read_cr3() -> u64 {
    let val: u64;
    // SAFETY: reading CR3 in ring 0 is side-effect-free.
    unsafe {
        asm!("mov {}, cr3", out(reg) val, options(nomem, nostack, preserves_flags));
    }
    val
}

#[inline]
pub fn write_cr3(val: u64) {
    // SAFETY: callers pass a valid 4-level page-table root containing the shared window.
    unsafe {
        asm!("mov cr3, {}", in(reg) val, options(nostack, preserves_flags));
    }
}

#[inline]
pub fn wrgsbase(val: u64) {
    // SAFETY: `CR4.FSGSBASE` is enabled by `luigi-vmm` before entering the stub.
    unsafe {
        asm!("wrgsbase {}", in(reg) val, options(nomem, nostack, preserves_flags));
    }
}

#[inline]
pub fn invlpg(va: u64) {
    // SAFETY: invalidating a TLB entry for `va` is always safe in ring 0.
    unsafe {
        asm!("invlpg [{}]", in(reg) va, options(nostack, preserves_flags));
    }
}

/// Invalidates TLB entries for `pcid` (or all if `kind == 2`).
pub fn invpcid(features: u64, kind: u64, pcid: u16, addr: u64) {
    if (features & FEAT_INVPCID) != 0 && (features & FEAT_PCID) != 0 {
        let desc: [u64; 2] = [pcid as u64, addr];
        // SAFETY: host CPUID confirmed both PCID and INVPCID are supported.
        unsafe {
            asm!(
                "invpcid {}, [{}]",
                in(reg) kind,
                in(reg) desc.as_ptr(),
                options(readonly, nostack, preserves_flags),
            );
        }
    } else if kind == 0 {
        invlpg(addr);
    } else {
        let cr3 = read_cr3();
        write_cr3(cr3);
    }
}

#[inline]
pub fn rdmsr(msr: u32) -> u64 {
    let lo: u32;
    let hi: u32;
    // SAFETY: callers only access valid architectural MSRs in ring 0.
    unsafe {
        asm!("rdmsr", in("ecx") msr, out("eax") lo, out("edx") hi, options(nomem, nostack, preserves_flags));
    }
    ((hi as u64) << 32) | lo as u64
}

#[inline]
pub fn wrmsr(msr: u32, val: u64) {
    let lo = val as u32;
    let hi = (val >> 32) as u32;
    // SAFETY: callers only write valid architectural MSRs in ring 0.
    unsafe {
        asm!("wrmsr", in("ecx") msr, in("eax") lo, in("edx") hi, options(nostack, preserves_flags));
    }
}

#[repr(C, packed)]
struct DescPtr {
    limit: u16,
    base: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct IdtEntry {
    offset_lo: u16,
    selector: u16,
    ist: u8,
    type_attr: u8,
    offset_mid: u16,
    offset_hi: u32,
    zero: u32,
}

impl IdtEntry {
    const fn empty() -> IdtEntry {
        IdtEntry {
            offset_lo: 0,
            selector: 0,
            ist: 0,
            type_attr: 0,
            offset_mid: 0,
            offset_hi: 0,
            zero: 0,
        }
    }

    const fn interrupt_gate(handler: u64, ist: u8, dpl: u8) -> IdtEntry {
        IdtEntry {
            offset_lo: handler as u16,
            selector: SEL_KERNEL_CS,
            ist: ist & 0x7,
            type_attr: 0x8E | ((dpl & 3) << 5),
            offset_mid: (handler >> 16) as u16,
            offset_hi: (handler >> 32) as u32,
            zero: 0,
        }
    }
}

/// Initializes the GDT, 64-bit TSS (with IST1/IST2 stacks), and `SYSCALL`/`SYSRETQ` MSRs.
pub fn init_gdt_tss_syscall(syscall_entry: u64) {
    let gdt_base = GDT_VA as *mut u64;
    let tss_base = GDT_VA + 0x100;
    let tss_ptr = tss_base as *mut u8;

    // Zero TSS (104 bytes) and populate rsp0, ist1, ist2, iomap_base.
    // SAFETY: `GDT_VA` is a dedicated writable 4 KiB page mapped in `CTRL_OFF_GDT`.
    unsafe {
        core::ptr::write_bytes(tss_ptr, 0, 104);
        core::ptr::write_unaligned(tss_ptr.add(4).cast::<u64>(), STUB_STACK_TOP_VA);
        core::ptr::write_unaligned(tss_ptr.add(36).cast::<u64>(), IST1_STACK_TOP_VA);
        core::ptr::write_unaligned(tss_ptr.add(44).cast::<u64>(), IST2_STACK_TOP_VA);
        core::ptr::write_unaligned(tss_ptr.add(102).cast::<u16>(), 104);

        // 0x00: null
        gdt_base.add(0).write(0);
        // 0x08: ring-0 CS (64-bit code, L=1, P=1, DPL=0, S=1, Type=0xA)
        gdt_base.add(1).write(0x00AF_9A00_0000_FFFF);
        // 0x10: ring-0 DS (data, P=1, DPL=0, S=1, Type=0x2)
        gdt_base.add(2).write(0x00CF_9200_0000_FFFF);
        // 0x18: unused (base for SYSRET: SS = 0x23, CS = 0x2B)
        gdt_base.add(3).write(0);
        // 0x20: ring-3 DS (selector 0x23)
        gdt_base.add(4).write(0x00CF_F200_0000_FFFF);
        // 0x28: ring-3 CS (selector 0x2B)
        gdt_base.add(5).write(0x00AF_FA00_0000_FFFF);
        // 0x30: 16-byte 64-bit available TSS descriptor (limit = 103)
        let limit: u64 = 103;
        let lo =
            (limit & 0xFFFF) | ((tss_base & 0x00FF_FFFF) << 16) | (0x89u64 << 40) | (((tss_base >> 24) & 0xFF) << 56);
        let hi = tss_base >> 32;
        gdt_base.add(6).write(lo);
        gdt_base.add(7).write(hi);

        let gdtr = DescPtr {
            limit: (8 * 8 - 1) as u16,
            base: GDT_VA,
        };
        asm!(
            "lgdt [{}]",
            "push {cs}",
            "lea rax, [rip + 2f]",
            "push rax",
            "retfq",
            "2:",
            "mov ax, {ds}",
            "mov ds, ax",
            "mov es, ax",
            "mov ss, ax",
            "mov ax, {tss}",
            "ltr ax",
            in(reg) &gdtr,
            cs = const SEL_KERNEL_CS as u64,
            ds = const SEL_KERNEL_DS,
            tss = const SEL_TSS,
            out("rax") _,
        );
    }

    // Enable SYSCALL/SYSRETQ (EFER.SCE).
    let efer = rdmsr(IA32_EFER);
    wrmsr(IA32_EFER, efer | EFER_SCE);
    // STAR: SYSRET base = 0x1B (RPL=3 for AMD64: SS=0x23, CS=0x2B), SYSCALL CS=0x08 (SS=0x10).
    wrmsr(IA32_STAR, (0x001Bu64 << 48) | (0x0008u64 << 32));
    wrmsr(IA32_LSTAR, syscall_entry);
    // Clear TF, IF, DF, IOPL, NT, RF, AC on SYSCALL entry.
    wrmsr(IA32_FMASK, 0x47700);
}

/// Initializes the 256-entry IDT at `IDT_VA`.
pub fn init_idt(
    pf_handler: u64,
    gp_handler: u64,
    ud_handler: u64,
    df_handler: u64,
    soft_tlb_handler: u64,
    helper_handler: u64,
    generic_handler: u64,
) {
    let idt = IDT_VA as *mut IdtEntry;
    // SAFETY: `IDT_VA` is a dedicated writable 4 KiB page (256 * 16 = 4096 bytes).
    unsafe {
        for i in 0..256usize {
            idt.add(i).write(IdtEntry::interrupt_gate(generic_handler, 2, 0));
        }
        idt.add(6).write(IdtEntry::interrupt_gate(ud_handler, 2, 0));
        idt.add(8).write(IdtEntry::interrupt_gate(df_handler, 2, 0));
        // A non-canonical address raises `#SS` instead of `#GP` if its base register is `rbp`. Both push an error code.
        idt.add(12).write(IdtEntry::interrupt_gate(gp_handler, 2, 0));
        idt.add(13).write(IdtEntry::interrupt_gate(gp_handler, 2, 0));
        idt.add(14).write(IdtEntry::interrupt_gate(pf_handler, 1, 0));
        // Ring-0 only (`DPL = 0`) gate for `LDTR`/`STTR` inline soft-TLB misses.
        idt.add(0x80).write(IdtEntry::interrupt_gate(soft_tlb_handler, 2, 0));
        // Ring-3 callable (`DPL = 3`) gate for EL0 FP/SIMD/crypto helper calls.
        idt.add(0x81).write(IdtEntry::interrupt_gate(helper_handler, 2, 3));

        // Leave unused vectors with empty? No, generic_handler gives clean panic diagnostics.
        let _ = IdtEntry::empty();

        let idtr = DescPtr {
            limit: (256 * core::mem::size_of::<IdtEntry>() - 1) as u16,
            base: IDT_VA,
        };
        asm!("lidt [{}]", in(reg) &idtr, options(readonly, nostack, preserves_flags));
    }
}
