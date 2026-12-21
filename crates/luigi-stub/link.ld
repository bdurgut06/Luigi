/* Linker script for luigi-stub, loaded at STUB_VA_BASE (0xFFFF_8000_0000_0000).
 * SPDX-License-Identifier: GPL-2.0-only */
ENTRY(_start)

SECTIONS
{
    . = 0xFFFF800000000000;

    .text ALIGN(4096) : {
        *(.text.boot)
        *(.text .text.*)
        *(.ltext .ltext.*)
    }

    .rodata ALIGN(4096) : {
        *(.rodata .rodata.*)
        *(.lrodata .lrodata.*)
    }

    .data ALIGN(4096) : {
        *(.data .data.*)
        *(.ldata .ldata.*)
        *(.got .got.*)
    }

    .bss ALIGN(4096) : {
        __bss_start = .;
        *(.bss .bss.*)
        *(.lbss .lbss.*)
        *(COMMON)
        . = ALIGN(4096);
        __bss_end = .;
    }

    /DISCARD/ : {
        *(.eh_frame*)
        *(.note*)
        *(.comment)
    }
}
