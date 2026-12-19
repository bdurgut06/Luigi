// Entry point for bare-metal test images run by luigi-harness.
// SPDX-License-Identifier: GPL-2.0-only

    .section .text.boot, "ax"
    .global _start
_start:
    ldr     x0, =__stack_top
    mov     sp, x0
    // Zero .bss.
    ldr     x0, =__bss_start
    ldr     x1, =__bss_end
1:  cmp     x0, x1
    b.hs    2f
    str     xzr, [x0], #8
    b       1b
2:  bl      main
    // exit(main())
    mov     x1, x0
    mov     x0, #0
    hvc     #0
3:  b       3b
