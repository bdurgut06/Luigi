/* The architecture suite. It starts above the 1 MiB where QEMU puts its device tree. SPDX-License-Identifier: GPL-2.0-only */
ENTRY(_start)
SECTIONS
{
    . = 0x40200000;
    .text : { *(.text.boot) *(.text .text.*) }
    .el0text : ALIGN(4096) { __el0text = .; *(.el0text) . = ALIGN(4096); __el0text_end = .; }
    .rodata : { *(.rodata .rodata.*) }
    .tests : ALIGN(8) { __tests_start = .; KEEP(*(.tests)) __tests_end = .; }
    /* A new 2 MiB block: `mmu_on` maps the one before it read-only. */
    . = ALIGN(0x200000);
    .data : { *(.data .data.*) }
    .bss (NOLOAD) : ALIGN(4096) {
        __bss_start = .;
        *(.bss .bss.*) *(COMMON)
        . = ALIGN(16);
        __bss_end = .;
    }
    . = ALIGN(16);
    . += 0x10000;
    __stack_top = .;
    /DISCARD/ : { *(.comment) *(.note*) *(.eh_frame*) }
}
