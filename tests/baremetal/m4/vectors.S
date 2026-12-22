// Shared exception vector table for M4 bare-metal AArch64 tests.
// Each slot is strictly <= 16 bytes (well inside the 0x80-byte architectural stride).
// SPDX-License-Identifier: GPL-2.0-only

.macro VEC_ENTRY offset
    .balign 0x80
    sub sp, sp, #256
    stp x0, x1, [sp, #0]
    mov x0, #\offset
    b trap_common
.endm

    .section .text
    .balign 2048
    .global vector_table
vector_table:
    VEC_ENTRY 0x000
    VEC_ENTRY 0x080
    VEC_ENTRY 0x100
    VEC_ENTRY 0x180
    VEC_ENTRY 0x200
    VEC_ENTRY 0x280
    VEC_ENTRY 0x300
    VEC_ENTRY 0x380
    VEC_ENTRY 0x400
    VEC_ENTRY 0x480
    VEC_ENTRY 0x500
    VEC_ENTRY 0x580
    VEC_ENTRY 0x600
    VEC_ENTRY 0x680
    VEC_ENTRY 0x700
    VEC_ENTRY 0x780

trap_common:
    stp x2, x3, [sp, #16]
    stp x4, x5, [sp, #32]
    stp x6, x7, [sp, #48]
    stp x8, x9, [sp, #64]
    stp x10, x11, [sp, #80]
    stp x12, x13, [sp, #96]
    stp x14, x15, [sp, #112]
    stp x16, x17, [sp, #128]
    stp x18, x19, [sp, #144]
    stp x20, x21, [sp, #160]
    stp x22, x23, [sp, #176]
    stp x24, x25, [sp, #192]
    stp x26, x27, [sp, #208]
    stp x28, x29, [sp, #224]
    str x30, [sp, #240]
    mov x1, sp
    bl trap_handler
    ldr x30, [sp, #240]
    ldp x28, x29, [sp, #224]
    ldp x26, x27, [sp, #208]
    ldp x24, x25, [sp, #192]
    ldp x22, x23, [sp, #176]
    ldp x20, x21, [sp, #160]
    ldp x18, x19, [sp, #144]
    ldp x16, x17, [sp, #128]
    ldp x14, x15, [sp, #112]
    ldp x12, x13, [sp, #96]
    ldp x10, x11, [sp, #80]
    ldp x8, x9, [sp, #64]
    ldp x6, x7, [sp, #48]
    ldp x4, x5, [sp, #32]
    ldp x2, x3, [sp, #16]
    ldp x0, x1, [sp, #0]
    add sp, sp, #256
    eret

// Calls into EL0 at (entry = x0, sp0 = x1), storing the EL1 return PC into *ret_slot (x2).
// Preserves all callee-saved registers across the EL0 -> trap_handler -> EL1 transition.
    .global drop_to_el0
drop_to_el0:
    stp x29, x30, [sp, #-16]!
    adr x3, 1f
    str x3, [x2]
    msr sp_el0, x1
    msr spsr_el1, xzr
    msr elr_el1, x0
    isb
    eret
1:
    ldp x29, x30, [sp], #16
    ret
