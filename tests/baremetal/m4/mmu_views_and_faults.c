/* M4 test 2: TTBR0/TTBR1 views, shadow fill-on-fault, #GP holes, TBI0, AF/Translation/Permission faults,
 * AT/PAR_EL1, DC ZVA, ASID switching, and TLBI.
 * SPDX-License-Identifier: GPL-2.0-only */
#include "m4_common.h"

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
static uint64_t pie_page[512] __attribute__((aligned(4096)));
static uint64_t hole_page[512] __attribute__((aligned(4096)));
static uint64_t ro_page[512] __attribute__((aligned(4096)));
static uint64_t af0_page[512] __attribute__((aligned(4096)));
static uint64_t zva_buf[512] __attribute__((aligned(4096)));
static uint64_t el0_code_page[512] __attribute__((aligned(4096)));
static uint8_t el0_stack[0x4000] __attribute__((aligned(16)));

static uint64_t *t0_asid1;
static uint64_t *t0_asid2;
static uint64_t *t1_l0;

static volatile uint64_t g_fault_seen;
static volatile uint64_t g_fault_esr;
static volatile uint64_t g_fault_far;
static volatile uint64_t g_el0_done;
static volatile uint64_t g_el0_val;
static uint64_t g_return_pc;

void trap_handler(uint64_t vec_off, uint64_t *regs)
{
    (void)vec_off;
    uint64_t esr = read_sysreg("esr_el1");
    uint64_t far = read_sysreg("far_el1");
    uint64_t elr = read_sysreg("elr_el1");
    uint64_t ec = (esr >> 26) & 0x3F;

    if (ec == 0x25 || ec == 0x24) {
        g_fault_seen = 1;
        g_fault_esr = esr;
        g_fault_far = far;
        write_sysreg("elr_el1", elr + 4);
        return;
    }
    if (ec == 0x15) {
        g_el0_done = 1;
        g_el0_val = regs[0];
        write_sysreg("spsr_el1", 0x3C5);
        write_sysreg("elr_el1", g_return_pc);
        return;
    }
    fail_at("unexpected trap", ec, 0x25, 99);
}

/* Position-independent EL0 test snippet copied into el0_code_page. */
__attribute__((noinline))
static void el0_user_test(void)
{
    /* Low TTBR0 VA (0x0000_0040_0000_0000) + High PIE VA (0x0000_AAAA_0000_0000)
     * + Tagged TBI0 VA (0xAB00_AAAA_0000_0000) + User Hole VA (0x0000_7FE0_0000_0000). */
    volatile uint64_t *low = (volatile uint64_t *)0x0000004000000000UL;
    volatile uint64_t *pie = (volatile uint64_t *)0x0000AAAA00000000UL;
    volatile uint64_t *tbi = (volatile uint64_t *)0xAB00AAAA00000000UL;
    volatile uint64_t *hole = (volatile uint64_t *)0x00007FE000000000UL;

    uint64_t v = *low + *pie + *tbi + *hole;
    *pie = v;
    register uint64_t x0 __asm__("x0") = v;
    __asm__ volatile("svc #0x1" : "+r"(x0) :: "memory");
    for (;;) {}
}

__attribute__((noinline))
static void run_high_kernel(void)
{
    /* Switch UART to TTBR1 mapping. */
    g_uart_base = TTBR1_BASE | PL011_PA;
    uart_puts("MMU_ON\n");

    /* Verify kernel-view shadow fill-on-fault via TTBR1 alias. */
    volatile uint64_t *ka = (volatile uint64_t *)(TTBR1_BASE | (uint64_t)&data_a[0]);
    CHECK_EQ("TTBR1 read", *ka, 0x1111222233334444UL, 1);
    *ka = 0xDEADBEEFCAFEBABEUL;
    CHECK_EQ("TTBR1 write", *ka, 0xDEADBEEFCAFEBABEUL, 2);

    /* Verify TTBR1 guard hole via #GP slow path. */
    volatile uint64_t *guard = (volatile uint64_t *)0xFFFFFFE000000000UL;
    *guard = 0x4242424242424242UL;
    CHECK_EQ("guard hole", *guard, 0x4242424242424242UL, 3);

    /* Verify EL1 accessing TTBR0 user page via #GP slow path. */
    data_a[0] = 0xAAAA1111AAAA1111UL;
    volatile uint64_t *user_low = (volatile uint64_t *)0x0000004000000000UL;
    CHECK_EQ("EL1->TTBR0 read", *user_low, 0xAAAA1111AAAA1111UL, 4);

    /* Verify unmapped Translation Fault (DFSC = 0x04..0x07). */
    g_fault_seen = 0;
    volatile uint64_t *unmapped = (volatile uint64_t *)0xFFFF000088880000UL;
    uint64_t tmp = 0;
    __asm__ volatile("ldr %0, [%1]" : "=r"(tmp) : "r"(unmapped) : "memory");
    CHECK_EQ("unmapped fault", g_fault_seen, 1, 5);
    CHECK_EQ("unmapped FSC kind", g_fault_esr & 0x3C, 0x04, 6);
    CHECK_EQ("unmapped FAR", g_fault_far, (uint64_t)unmapped, 7);

    /* Verify RO write Permission Fault (DFSC = 0x0F, WnR = 1). */
    volatile uint64_t *ro_va = (volatile uint64_t *)(TTBR1_BASE | (uint64_t)&ro_page[0]);
    CHECK_EQ("RO read ok", *ro_va, 0x5555666677778888UL, 8);
    g_fault_seen = 0;
    __asm__ volatile("str %0, [%1]" :: "r"(123UL), "r"(ro_va) : "memory");
    CHECK_EQ("RO write fault", g_fault_seen, 1, 9);
    CHECK_EQ("RO write WnR", (g_fault_esr >> 6) & 1, 1, 10);
    CHECK_EQ("RO write DFSC", g_fault_esr & 0x3F, 0x0F, 11);
    CHECK_EQ("RO write FAR", g_fault_far, (uint64_t)ro_va, 12);

    /* Verify AF=0 Access Flag fault (DFSC = 0x0B). */
    volatile uint64_t *af0_va = (volatile uint64_t *)(TTBR1_BASE | (uint64_t)&af0_page[0]);
    g_fault_seen = 0;
    __asm__ volatile("ldr %0, [%1]" : "=r"(tmp) : "r"(af0_va) : "memory");
    CHECK_EQ("AF0 fault", g_fault_seen, 1, 13);
    CHECK_EQ("AF0 DFSC", g_fault_esr & 0x3F, 0x0B, 14);

    /* Verify AT S1E1R / S1E1W / S1E0R / S1E0W -> PAR_EL1. */
    uint64_t par;
    __asm__ volatile("at s1e1r, %0" :: "r"((uint64_t)ro_va));
    par = read_sysreg("par_el1");
    CHECK_EQ("AT S1E1R ok", par & 1, 0, 15);
    CHECK_EQ("AT S1E1R PA", par & DESC_PA_MASK, (uint64_t)&ro_page[0] & DESC_PA_MASK, 16);

    __asm__ volatile("at s1e1w, %0" :: "r"((uint64_t)ro_va));
    par = read_sysreg("par_el1");
    CHECK_EQ("AT S1E1W fault", par & 1, 1, 17);

    __asm__ volatile("at s1e0r, %0" :: "r"(0x0000004000000000UL));
    par = read_sysreg("par_el1");
    CHECK_EQ("AT S1E0R ok", par & 1, 0, 18);
    CHECK_EQ("AT S1E0R PA", par & DESC_PA_MASK, (uint64_t)&data_a[0] & DESC_PA_MASK, 19);

    __asm__ volatile("at s1e0r, %0" :: "r"((uint64_t)ro_va));
    par = read_sysreg("par_el1");
    CHECK_EQ("AT S1E0R denies EL1-only", par & 1, 1, 20);

    /* Verify DC ZVA zeroes 64 bytes. */
    uint64_t *zva = (uint64_t *)(TTBR1_BASE | (uint64_t)&zva_buf[0]);
    for (int i = 0; i < 16; i++) zva[i] = 0xFFFFFFFFFFFFFFFFUL;
    __asm__ volatile("dc zva, %0" :: "r"((uint64_t)zva) : "memory");
    for (int i = 0; i < 8; i++) CHECK_EQ("DC ZVA zero", zva[i], 0, 21);
    CHECK_EQ("DC ZVA untouched", zva[8], 0xFFFFFFFFFFFFFFFFUL, 22);

    /* Verify ASID switching: same VA 0x0000_0040_0000_0000 maps to data_a (ASID 1) vs data_b (ASID 2). */
    data_a[0] = 0xAAAA1111AAAA1111UL;
    data_b[0] = 0xBBBB2222BBBB2222UL;
    write_sysreg("ttbr0_el1", (1UL << 48) | (uint64_t)t0_asid1);
    isb();
    CHECK_EQ("ASID 1 val", *user_low, 0xAAAA1111AAAA1111UL, 23);

    write_sysreg("ttbr0_el1", (2UL << 48) | (uint64_t)t0_asid2);
    isb();
    CHECK_EQ("ASID 2 val", *user_low, 0xBBBB2222BBBB2222UL, 24);

    /* Switch back to ASID 1 and test TLBI ASIDE1 / VAE1 / VMALLE1. */
    write_sysreg("ttbr0_el1", (1UL << 48) | (uint64_t)t0_asid1);
    isb();
    CHECK_EQ("ASID 1 restored", *user_low, 0xAAAA1111AAAA1111UL, 25);
    __asm__ volatile("tlbi aside1, %0" :: "r"(1UL << 48) : "memory");
    __asm__ volatile("tlbi vmalle1" ::: "memory");
    dsb();
    isb();

    /* Run EL0 user view test with low, PIE, TBI0-tagged, and user-hole addresses! */
    hole_page[0] = 0x2222UL;
    g_el0_done = 0;
    uint64_t el0_code_va = 0x0000004000100000UL;
    uint64_t el0_sp_va = 0x0000FFFFFFFF1000UL;
    drop_to_el0(el0_code_va, el0_sp_va, &g_return_pc);

    CHECK_EQ("EL0 done", g_el0_done, 1, 26);
    CHECK_EQ("EL0 sum", g_el0_val, 0xAAAA1111AAAA1111UL + 0x1111UL + 0x1111UL + 0x2222UL, 27);
    CHECK_EQ("EL0 PIE write", pie_page[0], g_el0_val, 28);

    uart_puts("MMU_VIEWS_PASS\n");
    psci_system_off();
}

int main(void)
{
    uart_puts("MMU_START\n");
    data_a[0] = 0x1111222233334444UL;
    data_b[0] = 0xBBBB2222BBBB2222UL;
    pie_page[0] = 0x1111UL;
    hole_page[0] = 0x2222UL;
    ro_page[0] = 0x5555666677778888UL;
    af0_page[0] = 0x9999UL;

    /* Copy EL0 function into its dedicated page (PIC, fits in 4 KiB). */
    const uint8_t *src = (const uint8_t *)el0_user_test;
    uint8_t *dst = (uint8_t *)el0_code_page;
    for (int i = 0; i < 4096; i++) dst[i] = src[i];

    t0_asid1 = alloc_page();
    t0_asid2 = alloc_page();
    t1_l0 = alloc_page();

    uint64_t rw_kern = PT_AF | PT_SH_INNER | PT_AP_EL1_RW | PT_ATTR(0);
    uint64_t ro_kern = PT_AF | PT_SH_INNER | PT_AP_EL1_RO | PT_ATTR(0);
    uint64_t rw_user = PT_AF | PT_SH_INNER | PT_AP_ALL_RW | PT_ATTR(0) | PT_PXN;
    uint64_t rx_user = PT_AF | PT_SH_INNER | PT_AP_ALL_RO | PT_ATTR(0) | PT_PXN;

    /* Identity map 0x4000_0000..0x4020_0000 in both TTBR0 tables + TTBR1 kernel linear map. */
    for (uint64_t off = 0; off < 0x200000; off += 4096) {
        uint64_t pa = 0x40000000UL + off;
        map_4k_flags(t0_asid1, pa, pa, rw_kern, 0, alloc_page);
        map_4k_flags(t0_asid2, pa, pa, rw_kern, 0, alloc_page);
        map_4k_flags(t1_l0, TTBR1_BASE | pa, pa, rw_kern, 0, alloc_page);
    }
    /* Map PL011 UART in TTBR1. */
    map_4k_flags(t1_l0, TTBR1_BASE | PL011_PA, PL011_PA, rw_kern | PT_PXN | PT_UXN, 0, alloc_page);
    /* Map TTBR1 guard hole page (exercises #GP slow path!). */
    map_4k_flags(t1_l0, 0xFFFFFFE000000000UL, (uint64_t)&hole_page[0], rw_kern, 0, alloc_page);
    /* Map RO page and AF=0 page in TTBR1. */
    map_4k_flags(t1_l0, TTBR1_BASE | (uint64_t)&ro_page[0], (uint64_t)&ro_page[0], ro_kern, 0, alloc_page);
    map_4k_flags(t1_l0, TTBR1_BASE | (uint64_t)&af0_page[0], (uint64_t)&af0_page[0], PT_SH_INNER | PT_AP_EL1_RW, 0, alloc_page);

    /* User mappings in ASID 1. */
    map_4k_flags(t0_asid1, 0x0000004000000000UL, (uint64_t)&data_a[0], rw_user, 0, alloc_page);
    map_4k_flags(t0_asid1, 0x0000004000100000UL, (uint64_t)&el0_code_page[0], rx_user, 0, alloc_page);
    map_4k_flags(t0_asid1, 0x0000AAAA00000000UL, (uint64_t)&pie_page[0], rw_user, 0, alloc_page);
    map_4k_flags(t0_asid1, 0x00007FE000000000UL, (uint64_t)&hole_page[0], rw_user, 0, alloc_page);
    map_4k_flags(t0_asid1, 0x0000FFFFFFFF0000UL, (uint64_t)&el0_stack[0], rw_user, 0, alloc_page);
    map_4k_flags(t0_asid1, 0x0000FFFFFFFF1000UL, (uint64_t)&el0_stack[0x1000], rw_user, 0, alloc_page);

    /* User mapping in ASID 2: SAME VA 0x0000_0040_0000_0000 -> data_b! */
    map_4k_flags(t0_asid2, 0x0000004000000000UL, (uint64_t)&data_b[0], rw_user, 0, alloc_page);

    /* Program MAIR, TCR (T0SZ=16, T1SZ=16, TG0=4K, TG1=4K, TBI0=1), TTBR0/1, VBAR (TTBR1 VA). */
    write_sysreg("mair_el1", 0xFFUL);
    write_sysreg("tcr_el1", 16UL | (16UL << 16) | (2UL << 30) | (1UL << 37));
    write_sysreg("ttbr0_el1", (1UL << 48) | (uint64_t)t0_asid1);
    write_sysreg("ttbr1_el1", (uint64_t)t1_l0);
    write_sysreg("vbar_el1", TTBR1_BASE | (uint64_t)vector_table);
    dsb();
    isb();

    /* Enable MMU! */
    uint64_t sctlr = read_sysreg("sctlr_el1");
    sctlr |= (1UL << 0) | (1UL << 23); /* M=1, SPAN=1 (don't auto-set PAN on trap) */
    write_sysreg("sctlr_el1", sctlr);
    isb();

    /* Jump to TTBR1 high kernel address! */
    void (*high_fn)(void) = (void (*)(void))(TTBR1_BASE | (uint64_t)run_high_kernel);
    high_fn();
    return 1;
}
