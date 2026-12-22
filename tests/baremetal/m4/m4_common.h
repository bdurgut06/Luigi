/* Shared helpers for M4 bare-metal AArch64 system tests.
 * SPDX-License-Identifier: GPL-2.0-only */
#ifndef LUIGI_M4_COMMON_H
#define LUIGI_M4_COMMON_H

#include <stdint.h>

#define PL011_PA    0x09000000UL
#define GICD_PA     0x08000000UL
#define GICC_PA     0x08010000UL
#define TTBR1_BASE  0xFFFF000000000000UL

static volatile uint64_t g_uart_base = PL011_PA;

#define read_sysreg(reg) ({ \
    uint64_t _v; \
    __asm__ volatile("mrs %0, " reg : "=r"(_v)); \
    _v; \
})

#define write_sysreg(reg, val) do { \
    uint64_t _v = (uint64_t)(val); \
    __asm__ volatile("msr " reg ", %0" :: "r"(_v) : "memory"); \
} while (0)

#define isb() __asm__ volatile("isb" ::: "memory")
#define dsb() __asm__ volatile("dsb sy" ::: "memory")

static inline void uart_putc(char c)
{
    volatile uint32_t *dr = (volatile uint32_t *)g_uart_base;
    *dr = (uint32_t)(uint8_t)c;
}

static inline void uart_puts(const char *s)
{
    while (*s) {
        uart_putc(*s++);
    }
}

static inline void uart_puthex(uint64_t v)
{
    static const char hex[] = "0123456789abcdef";
    uart_puts("0x");
    for (int i = 60; i >= 0; i -= 4) {
        uart_putc(hex[(v >> i) & 0xF]);
    }
}

static inline void hvc_exit(uint64_t code)
{
    register uint64_t x0 __asm__("x0") = 0;
    register uint64_t x1 __asm__("x1") = code;
    __asm__ volatile("hvc #0" : "+r"(x0) : "r"(x1) : "memory");
    for (;;) {}
}

static inline void psci_system_off(void)
{
    register uint64_t x0 __asm__("x0") = 0x84000008UL;
    __asm__ volatile("hvc #0" : "+r"(x0) :: "memory");
    for (;;) {}
}

static inline void fail_at(const char *msg, uint64_t got, uint64_t want, uint64_t code)
{
    uart_puts("FAIL: ");
    uart_puts(msg);
    uart_puts(" got=");
    uart_puthex(got);
    uart_puts(" want=");
    uart_puthex(want);
    uart_puts("\n");
    hvc_exit(code);
}

#define CHECK_EQ(msg, got, want, code) do { \
    uint64_t _g = (uint64_t)(got); \
    uint64_t _w = (uint64_t)(want); \
    if (_g != _w) fail_at((msg), _g, _w, (code)); \
} while (0)

#define CHECK_TRUE(msg, cond, code) do { \
    if (!(cond)) fail_at((msg), 0, 1, (code)); \
} while (0)

/* ARMv8-A 4 KiB granule descriptor flags. */
#define PT_VALID         (1UL << 0)
#define PT_TABLE         (1UL << 1)
#define PT_PAGE          (3UL << 0)
#define PT_BLOCK         (1UL << 0)
#define PT_AF            (1UL << 10)
#define PT_SH_INNER      (3UL << 8)
#define PT_ATTR(idx)     (((uint64_t)(idx)) << 2)

#define PT_AP_EL1_RW     (0UL << 6)
#define PT_AP_ALL_RW     (1UL << 6)
#define PT_AP_EL1_RO     (2UL << 6)
#define PT_AP_ALL_RO     (3UL << 6)

#define PT_PXN           (1UL << 53)
#define PT_UXN           (1UL << 54)
#define PT_PXN_TBL       (1UL << 59)
#define PT_UXN_TBL       (1UL << 60)
#define PT_AP_TBL_NO_EL0 (1UL << 61)
#define PT_AP_TBL_RO     (1UL << 62)

#define DESC_PA_MASK     0x0000FFFFFFFFF000UL

static inline void map_4k_flags(
    uint64_t *l0,
    uint64_t va,
    uint64_t pa,
    uint64_t leaf_flags,
    uint64_t tbl_flags,
    uint64_t *(*alloc_page)(void))
{
    uint64_t i0 = (va >> 39) & 0x1FF;
    uint64_t i1 = (va >> 30) & 0x1FF;
    uint64_t i2 = (va >> 21) & 0x1FF;
    uint64_t i3 = (va >> 12) & 0x1FF;

    if (!(l0[i0] & PT_VALID)) {
        uint64_t *p = alloc_page();
        l0[i0] = (uint64_t)p | PT_TABLE | PT_VALID;
    }
    uint64_t *l1 = (uint64_t *)(l0[i0] & DESC_PA_MASK);

    if (!(l1[i1] & PT_VALID)) {
        uint64_t *p = alloc_page();
        l1[i1] = (uint64_t)p | PT_TABLE | PT_VALID;
    }
    uint64_t *l2 = (uint64_t *)(l1[i1] & DESC_PA_MASK);

    if (!(l2[i2] & PT_VALID)) {
        uint64_t *p = alloc_page();
        l2[i2] = (uint64_t)p | tbl_flags | PT_TABLE | PT_VALID;
    }
    uint64_t *l3 = (uint64_t *)(l2[i2] & DESC_PA_MASK);
    l3[i3] = (pa & DESC_PA_MASK) | leaf_flags | PT_PAGE;
}

extern char vector_table[];
extern void drop_to_el0(uint64_t entry, uint64_t sp0, uint64_t *ret_slot);

#endif
