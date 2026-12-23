/* M4 test: the LDTR/STTR software TLB at user addresses above 4 GiB, where Linux processes live. Cached
 * translations must not survive a TLBI, a TTBR0 change, or an ASID change made together with a new TTBR1 base.
 * SPDX-License-Identifier: GPL-2.0-only */
#include "m4_common.h"

#define USER_VA  0x0000C00000000000UL
#define PT_NG    (1UL << 11)

static uint8_t pt_pool[64 * 4096] __attribute__((aligned(4096)));
static uint64_t pt_idx;

static uint64_t *alloc_page(void)
{
    uint64_t *p = (uint64_t *)&pt_pool[pt_idx * 4096];
    pt_idx++;
    for (int i = 0; i < 512; i++) p[i] = 0;
    return p;
}

static uint64_t page_a[512] __attribute__((aligned(4096)));
static uint64_t page_b[512] __attribute__((aligned(4096)));
static volatile uint64_t g_fault_seen;
static volatile uint64_t g_fault_esr;

void trap_handler(uint64_t vec_off, uint64_t *regs)
{
    (void)vec_off;
    (void)regs;
    uint64_t esr = read_sysreg("esr_el1");
    if (((esr >> 26) & 0x3F) != 0x25) {
        fail_at("unexpected trap", esr, 0, 99);
    }
    g_fault_seen = 1;
    g_fault_esr = esr;
    write_sysreg("elr_el1", read_sysreg("elr_el1") + 4);
}

static uint64_t ldtr(uint64_t va)
{
    uint64_t v = 0;
    __asm__ volatile("ldtr %0, [%1]" : "+r"(v) : "r"(va) : "memory");
    return v;
}

static void sttr(uint64_t va, uint64_t v)
{
    __asm__ volatile("sttr %0, [%1]" :: "r"(v), "r"(va) : "memory");
}

static uint64_t *pte_for(uint64_t *l0, uint64_t va)
{
    uint64_t *l1 = (uint64_t *)(l0[(va >> 39) & 0x1FF] & DESC_PA_MASK);
    uint64_t *l2 = (uint64_t *)(l1[(va >> 30) & 0x1FF] & DESC_PA_MASK);
    uint64_t *l3 = (uint64_t *)(l2[(va >> 21) & 0x1FF] & DESC_PA_MASK);
    return &l3[(va >> 12) & 0x1FF];
}

static void tlbi_vae1(uint64_t va)
{
    dsb();
    __asm__ volatile("tlbi vae1, %0" :: "r"((1UL << 48) | (va >> 12)) : "memory");
    dsb();
    isb();
}

/* Identity-maps the kernel image. */
static uint64_t *new_ttbr0(uint64_t user_pa, uint64_t user_flags)
{
    uint64_t *l0 = alloc_page();
    uint64_t kern = PT_AF | PT_SH_INNER | PT_AP_EL1_RW | PT_ATTR(0);
    for (uint64_t pa = 0x40000000UL; pa < 0x40200000UL; pa += 4096) {
        map_4k_flags(l0, pa, pa, kern, 0, alloc_page);
    }
    map_4k_flags(l0, PL011_PA, PL011_PA, kern | PT_PXN | PT_UXN, 0, alloc_page);
    map_4k_flags(l0, USER_VA, user_pa, user_flags, 0, alloc_page);
    return l0;
}

int main(void)
{
    uint64_t rw = PT_AF | PT_SH_INNER | PT_AP_ALL_RW | PT_ATTR(0) | PT_PXN | PT_NG;
    uint64_t ro = PT_AF | PT_SH_INNER | PT_AP_ALL_RO | PT_ATTR(0) | PT_PXN | PT_NG;
    uint64_t a = (uint64_t)&page_a[0], b = (uint64_t)&page_b[0];

    uint64_t *t0_a = new_ttbr0(a, rw);
    uint64_t *t0_b = new_ttbr0(b, rw);
    uint64_t *t1_first = alloc_page();
    uint64_t *t1_second = alloc_page();
    uint64_t *pte = pte_for(t0_a, USER_VA);

    /* A1 = 1: the ASID is in TTBR1_EL1. */
    write_sysreg("mair_el1", 0xFFUL);
    write_sysreg("tcr_el1", 16UL | (16UL << 16) | (1UL << 22) | (2UL << 30));
    write_sysreg("ttbr0_el1", (uint64_t)t0_a);
    write_sysreg("ttbr1_el1", (1UL << 48) | (uint64_t)t1_first);
    write_sysreg("vbar_el1", (uint64_t)vector_table);
    dsb();
    isb();
    write_sysreg("sctlr_el1", read_sysreg("sctlr_el1") | 1UL | (1UL << 23));
    isb();

    /* 1. Round trips at every offset of the page, so most accesses hit the software TLB. */
    for (uint64_t i = 0; i < 512; i++) {
        sttr(USER_VA + 8 * i, 0xA0000 + i);
    }
    for (uint64_t i = 0; i < 512; i++) {
        CHECK_EQ("LDTR value", ldtr(USER_VA + 8 * i), 0xA0000 + i, 1);
        CHECK_EQ("STTR reached the page", page_a[i], 0xA0000 + i, 2);
        page_b[i] = 0xB0000 + i;
    }

    /* 2. Remap to another page, then TLBI. */
    *pte = b | rw | PT_PAGE;
    tlbi_vae1(USER_VA);
    CHECK_EQ("LDTR after remap", ldtr(USER_VA), 0xB0000, 3);
    sttr(USER_VA, 0xB1111);
    CHECK_EQ("STTR after remap", page_b[0], 0xB1111, 4);
    CHECK_EQ("old page untouched", page_a[0], 0xA0000, 5);

    /* 3. Write-protect, then TLBI: reads work, writes fault. */
    *pte = b | ro | PT_PAGE;
    tlbi_vae1(USER_VA);
    g_fault_seen = 0;
    CHECK_EQ("LDTR read-only", ldtr(USER_VA), 0xB1111, 6);
    CHECK_EQ("LDTR read-only fault", g_fault_seen, 0, 7);
    sttr(USER_VA, 0xDEAD);
    CHECK_EQ("STTR read-only fault", g_fault_seen, 1, 8);
    CHECK_EQ("STTR read-only DFSC", g_fault_esr & 0x3F, 0x0F, 9);
    CHECK_EQ("STTR read-only value", page_b[0], 0xB1111, 10);

    /* 4. Unmap, then TLBI. */
    *pte = 0;
    tlbi_vae1(USER_VA);
    g_fault_seen = 0;
    ldtr(USER_VA);
    CHECK_EQ("LDTR unmapped fault", g_fault_seen, 1, 11);
    CHECK_EQ("LDTR unmapped DFSC", g_fault_esr & 0x3F, 0x07, 12);

    /* 5. Another TTBR0 table. */
    *pte = a | rw | PT_PAGE;
    tlbi_vae1(USER_VA);
    CHECK_EQ("LDTR first table", ldtr(USER_VA), 0xA0000, 13);
    write_sysreg("ttbr0_el1", (uint64_t)t0_b);
    isb();
    CHECK_EQ("LDTR second table", ldtr(USER_VA), 0xB1111, 14);
    write_sysreg("ttbr0_el1", (uint64_t)t0_a);
    isb();
    CHECK_EQ("LDTR first table again", ldtr(USER_VA), 0xA0000, 15);

    /* 6. A new ASID and a new TTBR1 base in one write. The page is not global, so the new ASID has no cached
     * translation of it, and needs no TLBI to see the new PTE. */
    *pte = b | rw | PT_PAGE;
    dsb();
    write_sysreg("ttbr1_el1", (2UL << 48) | (uint64_t)t1_second);
    isb();
    CHECK_EQ("LDTR after ASID and TTBR1 base change", ldtr(USER_VA), 0xB1111, 16);

    uart_puts("SOFT_TLB_PASS\n");
    psci_system_off();
    return 1;
}
