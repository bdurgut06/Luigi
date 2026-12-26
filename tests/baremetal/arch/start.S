// Entry point, exception vectors and the way to EL0 and back for the architecture suite.
// SPDX-License-Identifier: GPL-2.0-only

    .section .text.boot, "ax"
    .global _start
_start:
    // The ARMv8.0 RES1 bits of SCTLR_EL1, everything else off. Reset values differ between implementations.
    ldr     x0, =0x30d00800
    msr     sctlr_el1, x0
    mov     x0, #(3 << 20)          // CPACR_EL1.FPEN: no FP traps
    msr     cpacr_el1, x0
    msr     cntkctl_el1, xzr
    msr     mdscr_el1, xzr
    msr     spsel, #1
    ldr     x0, =vector_table
    msr     vbar_el1, x0
    isb
    ldr     x0, =__stack_top
    mov     sp, x0
    ldr     x0, =__bss_start
    ldr     x1, =__bss_end
1:  cmp     x0, x1
    b.hs    2f
    str     xzr, [x0], #8
    b       1b
2:  bl      suite_main
3:  b       3b

.macro VEC_ENTRY offset
    .balign 0x80
    sub     sp, sp, #256
    stp     x0, x1, [sp]
    mov     x0, #\offset
    b       trap_common
.endm

    .text
    .balign 2048
    .global vector_table
vector_table:
    .irp offset, 0x000, 0x080, 0x100, 0x180, 0x200, 0x280, 0x300, 0x380
    VEC_ENTRY \offset
    .endr
    .irp offset, 0x400, 0x480, 0x500, 0x580, 0x600, 0x680, 0x700, 0x780
    VEC_ENTRY \offset
    .endr

trap_common:
    stp     x2, x3, [sp, #16]
    stp     x4, x5, [sp, #32]
    stp     x6, x7, [sp, #48]
    stp     x8, x9, [sp, #64]
    stp     x10, x11, [sp, #80]
    stp     x12, x13, [sp, #96]
    stp     x14, x15, [sp, #112]
    stp     x16, x17, [sp, #128]
    stp     x18, x19, [sp, #144]
    stp     x20, x21, [sp, #160]
    stp     x22, x23, [sp, #176]
    stp     x24, x25, [sp, #192]
    stp     x26, x27, [sp, #208]
    stp     x28, x29, [sp, #224]
    str     x30, [sp, #240]
    mov     x1, sp
    bl      trap_handler
    ldr     x30, [sp, #240]
    ldp     x28, x29, [sp, #224]
    ldp     x26, x27, [sp, #208]
    ldp     x24, x25, [sp, #192]
    ldp     x22, x23, [sp, #176]
    ldp     x20, x21, [sp, #160]
    ldp     x18, x19, [sp, #144]
    ldp     x16, x17, [sp, #128]
    ldp     x14, x15, [sp, #112]
    ldp     x12, x13, [sp, #96]
    ldp     x10, x11, [sp, #80]
    ldp     x8, x9, [sp, #64]
    ldp     x6, x7, [sp, #48]
    ldp     x4, x5, [sp, #32]
    ldp     x2, x3, [sp, #16]
    ldp     x0, x1, [sp]
    add     sp, sp, #256
    eret

// void eret_to(uint64_t pc, uint64_t spsr, uint64_t sp_el0, uint64_t x0)
// Returns to `pc` with `spsr`. The next synchronous exception comes back to the caller of this function.
    .global eret_to
eret_to:
    stp     x29, x30, [sp, #-96]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    adr     x5, 1f
    ldr     x6, =trap_resume
    str     x5, [x6]
    msr     sp_el0, x2
    msr     spsr_el1, x1
    msr     elr_el1, x0
    mov     x0, x3
    isb
    eret
1:  ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    ret
