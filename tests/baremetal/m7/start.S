// Common entry and exception vectors for the M7 SMP kernels.
// CPU 0 enters at _start; secondary CPUs enter at m7_secondary_entry through PSCI CPU_ON.
// SPDX-License-Identifier: GPL-2.0-only

    .section .text.boot, "ax"
    .global _start
_start:
    mrs     x0, mpidr_el1
    and     x1, x0, #7
    ubfx    x2, x0, #8, #8
    orr     x1, x1, x2, lsl #3
    // CPU 0 clears .bss before any stack is used.
    ldr     x2, =__bss_start
    ldr     x3, =__bss_end
1:  cmp     x2, x3
    b.hs    2f
    str     xzr, [x2], #8
    b       1b
2:  ldr     x2, =m7_stacks_top
    lsl     x3, x1, #16
    sub     sp, x2, x3
    ldr     x2, =m7_vector_table
    msr     vbar_el1, x2
    isb
    bl      m7_primary_boot
3:  b       3b

    .global m7_secondary_entry
m7_secondary_entry:
    mov     x19, x0
    mrs     x0, mpidr_el1
    and     x1, x0, #7
    ubfx    x2, x0, #8, #8
    orr     x1, x1, x2, lsl #3
    ldr     x2, =m7_stacks_top
    lsl     x3, x1, #16
    sub     sp, x2, x3
    ldr     x2, =m7_vector_table
    msr     vbar_el1, x2
    isb
    mov     x0, x19
    bl      m7_secondary_boot
4:  b       4b

    .section .bss
    .balign 16
    .global m7_stacks
m7_stacks:
    .space  8 * 65536
    .global m7_stacks_top
m7_stacks_top:

    .section .text
    .balign 2048
    .global m7_vector_table
m7_vector_table:
    .macro VEC_ENTRY offset
    .balign 0x80
    sub     sp, sp, #256
    stp     x0, x1, [sp, #0]
    mov     x0, #\offset
    b       m7_trap_common
    .endm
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

m7_trap_common:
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
    bl      m7_trap_handler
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
    ldp     x0, x1, [sp, #0]
    add     sp, sp, #256
    eret
