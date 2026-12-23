/* EL0 low-VA shadow access and TBI0=0 tagged-address abort test.
 * SPDX-License-Identifier: GPL-2.0-only */
#include "m4_common.h"

#define LOW_DATA_VA   0x0000004000200000UL
#define PIE_DATA_VA   0x0000AAAA00200000UL
#define EL0_CODE_LOW_VA  0x0000004000100000UL
#define EL0_CODE_PIE_VA  0x0000004000101000UL
#define EL0_CODE_TAG_LOW_VA 0x0000004000102000UL
#define EL0_CODE_TAG_PIE_VA 0x0000004000103000UL
#define EL0_SP_VA     0x0000FFFFFFFF1000UL

#define TAG_LOW_ADDR  0xAB00004000200000UL
#define TAG_PIE_ADDR  0xAB00AAAA00200000UL
#define TAG_SENTINEL  0xDEADCAFEDEADBABEUL

static uint8_t pt_pool[128 * 4096] __attribute__((aligned(4096)));
static uint64_t pt_idx;

static uint64_t *alloc_page(void)
{
    uint64_t *p = (uint64_t *)&pt_pool[pt_idx * 4096];
    pt_idx++;
    for (int i = 0; i < 512; i++) p[i] = 0;
    return p;
}

static uint64_t data_a[512] __attribute__((aligned(4096)));
static uint64_t data_b[512] __attribute__((aligned(4096)));
static uint64_t el0_code_pages[4][512] __attribute__((aligned(4096)));
static uint8_t el0_stack[0x2000] __attribute__((aligned(16)));

static uint64_t *t0_asid1;
static uint64_t *t1_l0;

static volatile uint64_t g_return_pc;
static volatile uint64_t g_el0_val;
static volatile uint64_t g_done;
static volatile uint64_t g_allow_da;
static volatile uint64_t g_da_count;
static volatile uint64_t g_fault_ec;
static volatile uint64_t g_fault_far;

void trap_handler(uint64_t vec_off, uint64_t *regs)
{
    (void)vec_off;
    uint64_t esr = read_sysreg("esr_el1");
    uint64_t ec = (esr >> 26) & 0x3F;
    uint64_t elr = read_sysreg("elr_el1");
    uint64_t far = read_sysreg("far_el1");

    if (ec == 0x24) {
        if (!g_allow_da) fail_at("unexpected data abort", ec, 0x15, 90);
        g_da_count++;
        g_fault_ec = ec;
        g_fault_far = far;
        write_sysreg("elr_el1", elr + 4);
        return;
    }
    if (ec == 0x15) {
        g_el0_val = regs[0];
        g_done++;
        write_sysreg("spsr_el1", 0x3C5);
        write_sysreg("elr_el1", g_return_pc);
        return;
    }
    fail_at("unexpected trap", ec, 0x15, 99);
}

/* Position-independent EL0 snippets copied into their code pages. */
__attribute__((noinline))
static void el0_read_low(void)
{
    volatile uint64_t *p = (volatile uint64_t *)LOW_DATA_VA;
    uint64_t v = *p;
    register uint64_t x0 __asm__("x0") = v;
    __asm__ volatile("svc #0" : "+r"(x0) :: "memory");
    for (;;) {}
}

__attribute__((noinline))
static void el0_read_pie(void)
{
    volatile uint64_t *p = (volatile uint64_t *)PIE_DATA_VA;
    uint64_t v = *p;
    register uint64_t x0 __asm__("x0") = v;
    __asm__ volatile("svc #0" : "+r"(x0) :: "memory");
    for (;;) {}
}

__attribute__((noinline))
static void el0_tagged_low(void)
{
    __asm__ volatile(
        "movz x0, #0xBABE\n"
        "movk x0, #0xDEAD, lsl #16\n"
        "movk x0, #0xCAFE, lsl #32\n"
        "movk x0, #0xDEAD, lsl #48\n"
        "ldr x0, [%0]\n"
        "svc #0\n"
        :
        : "r"(TAG_LOW_ADDR)
        : "x0", "memory");
    for (;;) {}
}

__attribute__((noinline))
static void el0_tagged_pie(void)
{
    __asm__ volatile(
        "movz x0, #0xBABE\n"
        "movk x0, #0xDEAD, lsl #16\n"
        "movk x0, #0xCAFE, lsl #32\n"
        "movk x0, #0xDEAD, lsl #48\n"
        "ldr x0, [%0]\n"
        "svc #0\n"
        :
        : "r"(TAG_PIE_ADDR)
        : "x0", "memory");
    for (;;) {}
}

static uint64_t el0_read(uint64_t code_va)
{
    g_done = 0;
    g_el0_val = 0;
    drop_to_el0(code_va, EL0_SP_VA, (uint64_t *)&g_return_pc);
    CHECK_EQ("EL0 did not return", g_done, 1, 80);
    return g_el0_val;
}

/* Rewrites a leaf PTE through the TTBR1 alias, followed by DSB+ISB. */
static void remap_leaf(uint64_t *l0, uint64_t va, uint64_t pa, uint64_t leaf_flags)
{
    uint64_t i0 = (va >> 39) & 0x1FF;
    uint64_t i1 = (va >> 30) & 0x1FF;
    uint64_t i2 = (va >> 21) & 0x1FF;
    uint64_t i3 = (va >> 12) & 0x1FF;

    uint64_t *p0 = (uint64_t *)(TTBR1_BASE | (uint64_t)l0);
    uint64_t e0 = p0[i0];
    uint64_t *p1 = (uint64_t *)(TTBR1_BASE | (e0 & DESC_PA_MASK));
    uint64_t e1 = p1[i1];
    uint64_t *p2 = (uint64_t *)(TTBR1_BASE | (e1 & DESC_PA_MASK));
    uint64_t e2 = p2[i2];
    uint64_t *p3 = (uint64_t *)(TTBR1_BASE | (e2 & DESC_PA_MASK));
    p3[i3] = (pa & DESC_PA_MASK) | leaf_flags | PT_PAGE;
}

static void tlbi_vmalle1(void)
{
    __asm__ volatile("tlbi vmalle1" ::: "memory");
    dsb();
    isb();
}

__attribute__((noinline))
static void run_high_kernel(void)
{
    g_uart_base = TTBR1_BASE | PL011_PA;
    uart_puts("EL0_LOW_SHADOW_START\n");

    const uint64_t val_a = 0xA0A0A0A0A0A0A0A0UL;
    const uint64_t val_b = 0xB0B0B0B0B0B0B0B0UL;
    const uint64_t rw_user = PT_AF | PT_SH_INNER | PT_AP_ALL_RW | PT_ATTR(0) | PT_PXN;
    data_a[0] = val_a;
    data_b[0] = val_b;

    g_allow_da = 0;
    g_da_count = 0;

    /* Low VA: initial A. */
    CHECK_EQ("low initial", el0_read(EL0_CODE_LOW_VA), val_a, 1);
    /* The first low access of a process may be emulated; the second one uses the shadow mapping. */
    CHECK_EQ("low again", el0_read(EL0_CODE_LOW_VA), val_a, 17);

    /* Rewrite the leaf PTE to B without a TLBI. The stale A read checks Luigi's shadow implementation:
     * the architecture only permits stale translations, it does not require them. A slow path walking the
     * guest tables on every access would see B immediately, so A proves the shadow mapping is used. */
    remap_leaf(t0_asid1, LOW_DATA_VA, (uint64_t)&data_b[0], rw_user);
    dsb();
    isb();
    CHECK_EQ("low stale without TLBI", el0_read(EL0_CODE_LOW_VA), val_a, 2);

    tlbi_vmalle1();
    CHECK_EQ("low after TLBI", el0_read(EL0_CODE_LOW_VA), val_b, 3);

    /* PIE control VA. */
    CHECK_EQ("pie initial", el0_read(EL0_CODE_PIE_VA), val_a, 4);
    remap_leaf(t0_asid1, PIE_DATA_VA, (uint64_t)&data_b[0], rw_user);
    dsb();
    isb();
    CHECK_EQ("pie stale without TLBI", el0_read(EL0_CODE_PIE_VA), val_a, 5);
    tlbi_vmalle1();
    CHECK_EQ("pie after TLBI", el0_read(EL0_CODE_PIE_VA), val_b, 6);

    /* TBI0 = 0 (clear TCR_EL1 bit 37): tagged low and PIE VAs must raise Data Abort from EL0. */
    write_sysreg("tcr_el1", 16UL | (16UL << 16) | (2UL << 30));
    dsb();
    isb();

    /* Refill the shadow after the TCR write: a tagged access that wrongly aliased the untagged VA would now hit
     * a live mapping and return data instead of faulting. */
    CHECK_EQ("low refill", el0_read(EL0_CODE_LOW_VA), val_b, 15);
    CHECK_EQ("pie refill", el0_read(EL0_CODE_PIE_VA), val_b, 16);

    g_allow_da = 1;
    g_da_count = 0;
    g_fault_ec = 0;
    g_fault_far = 0;
    g_el0_val = 0;
    drop_to_el0(EL0_CODE_TAG_LOW_VA, EL0_SP_VA, (uint64_t *)&g_return_pc);
    CHECK_EQ("tagged low DA count", g_da_count, 1, 7);
    CHECK_EQ("tagged low EC", g_fault_ec, 0x24, 8);
    CHECK_EQ("tagged low FAR", g_fault_far, TAG_LOW_ADDR, 9);
    CHECK_EQ("tagged low returned data", g_el0_val, TAG_SENTINEL, 10);

    g_da_count = 0;
    g_fault_ec = 0;
    g_fault_far = 0;
    g_el0_val = 0;
    drop_to_el0(EL0_CODE_TAG_PIE_VA, EL0_SP_VA, (uint64_t *)&g_return_pc);
    CHECK_EQ("tagged pie DA count", g_da_count, 1, 11);
    CHECK_EQ("tagged pie EC", g_fault_ec, 0x24, 12);
    CHECK_EQ("tagged pie FAR", g_fault_far, TAG_PIE_ADDR, 13);
    CHECK_EQ("tagged pie returned data", g_el0_val, TAG_SENTINEL, 14);

    uart_puts("EL0_LOW_SHADOW_PASS\n");
    psci_system_off();
}

int main(void)
{
    const uint8_t *sources[4] = {
        (const uint8_t *)el0_read_low,
        (const uint8_t *)el0_read_pie,
        (const uint8_t *)el0_tagged_low,
        (const uint8_t *)el0_tagged_pie,
    };
    for (int f = 0; f < 4; f++) {
        const uint8_t *src = sources[f];
        uint8_t *dst = (uint8_t *)el0_code_pages[f];
        for (int i = 0; i < 4096; i++) dst[i] = src[i];
    }

    data_a[0] = 0;
    data_b[0] = 0;

    t0_asid1 = alloc_page();
    t1_l0 = alloc_page();

    uint64_t rw_kern = PT_AF | PT_SH_INNER | PT_AP_EL1_RW | PT_ATTR(0);
    uint64_t rw_user = PT_AF | PT_SH_INNER | PT_AP_ALL_RW | PT_ATTR(0) | PT_PXN;
    uint64_t rx_user = PT_AF | PT_SH_INNER | PT_AP_ALL_RO | PT_ATTR(0) | PT_PXN;

    /* Identity map 0x4000_0000..0x4020_0000 in TTBR0 + TTBR1 linear map. */
    for (uint64_t off = 0; off < 0x200000; off += 4096) {
        uint64_t pa = 0x40000000UL + off;
        map_4k_flags(t0_asid1, pa, pa, rw_kern, 0, alloc_page);
        map_4k_flags(t1_l0, TTBR1_BASE | pa, pa, rw_kern, 0, alloc_page);
    }
    map_4k_flags(t1_l0, TTBR1_BASE | PL011_PA, PL011_PA, rw_kern | PT_PXN | PT_UXN, 0, alloc_page);

    /* EL0 code pages (low VAs). */
    map_4k_flags(t0_asid1, EL0_CODE_LOW_VA, (uint64_t)&el0_code_pages[0][0], rx_user, 0, alloc_page);
    map_4k_flags(t0_asid1, EL0_CODE_PIE_VA, (uint64_t)&el0_code_pages[1][0], rx_user, 0, alloc_page);
    map_4k_flags(t0_asid1, EL0_CODE_TAG_LOW_VA, (uint64_t)&el0_code_pages[2][0], rx_user, 0, alloc_page);
    map_4k_flags(t0_asid1, EL0_CODE_TAG_PIE_VA, (uint64_t)&el0_code_pages[3][0], rx_user, 0, alloc_page);

    /* EL0 stack. */
    map_4k_flags(t0_asid1, 0x0000FFFFFFFF0000UL, (uint64_t)&el0_stack[0], rw_user, 0, alloc_page);
    map_4k_flags(t0_asid1, 0x0000FFFFFFFF1000UL, (uint64_t)&el0_stack[0x1000], rw_user, 0, alloc_page);

    /* Low and PIE data VAs initially map the page holding A. */
    map_4k_flags(t0_asid1, LOW_DATA_VA, (uint64_t)&data_a[0], rw_user, 0, alloc_page);
    map_4k_flags(t0_asid1, PIE_DATA_VA, (uint64_t)&data_a[0], rw_user, 0, alloc_page);

    write_sysreg("mair_el1", 0xFFUL);
    write_sysreg("tcr_el1", 16UL | (16UL << 16) | (2UL << 30) | (1UL << 37));
    write_sysreg("ttbr0_el1", (1UL << 48) | (uint64_t)t0_asid1);
    write_sysreg("ttbr1_el1", (uint64_t)t1_l0);
    write_sysreg("vbar_el1", TTBR1_BASE | (uint64_t)vector_table);
    dsb();
    isb();

    uint64_t sctlr = read_sysreg("sctlr_el1");
    sctlr |= (1UL << 0) | (1UL << 23); /* M=1, SPAN=1 */
    write_sysreg("sctlr_el1", sctlr);
    isb();

    void (*high_fn)(void) = (void (*)(void))(TTBR1_BASE | (uint64_t)run_high_kernel);
    high_fn();
    return 1;
}
