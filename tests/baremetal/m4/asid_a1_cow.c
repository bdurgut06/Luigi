/* M4 test: with TCR_EL1.A1 = 1 the ASID lives in TTBR1_EL1. A `TLBI ASIDE1IS` for it must
 * invalidate the EL0 shadow mapping after EL1 write-protects the PTE (copy-on-write retry).
 * SPDX-License-Identifier: GPL-2.0-only */
#include "m4_common.h"

/* At or above 2^47, so that EL0 stores use a shadow mapping. On some hosts lower addresses always take the #GP slow
 * path, which walks the page tables on each access and would hide a stale mapping. */
#define USER_DATA_VA   0x0000C00000000000UL
#define USER_CODE_VA   0x0000004000100000UL
#define USER_STACK_VA  0x0000FFFFFFFF0000UL
#define USER_STACK_SP  0x0000FFFFFFFF1000UL
#define KERNEL_ASID    1UL

static uint8_t pt_pool[128 * 4096] __attribute__((aligned(4096)));
static uint64_t pt_idx;

static uint64_t *alloc_page(void)
{
    uint64_t *p = (uint64_t *)&pt_pool[pt_idx * 4096];
    pt_idx++;
    for (int i = 0; i < 512; i++) p[i] = 0;
    return p;
}

static uint64_t orig_page[512] __attribute__((aligned(4096)));
static uint64_t copy_page[512] __attribute__((aligned(4096)));
static uint64_t el0_code_page[512] __attribute__((aligned(4096)));
static uint8_t el0_stack[0x4000] __attribute__((aligned(16)));

static uint64_t *t0_l0;
static uint64_t *t1_l0;
static uint64_t *g_pte;
static uint64_t g_rw_flags;
static uint64_t g_ro_flags;
static uint64_t g_copy_pa;
static volatile uint64_t g_stage;
static volatile uint64_t g_fault_ec;
static volatile uint64_t g_fault_fsc;
static volatile uint64_t g_fault_esr;
static volatile uint64_t g_fault_far;
static volatile uint64_t g_done;
static uint64_t g_return_pc;

static uint64_t *pte_for(uint64_t *l0, uint64_t va)
{
    uint64_t *l1 = (uint64_t *)(l0[(va >> 39) & 0x1FF] & DESC_PA_MASK);
    uint64_t *l2 = (uint64_t *)(l1[(va >> 30) & 0x1FF] & DESC_PA_MASK);
    uint64_t *l3 = (uint64_t *)(l2[(va >> 21) & 0x1FF] & DESC_PA_MASK);
    return &l3[(va >> 12) & 0x1FF];
}

static void tlbi_aside1is(void)
{
    uint64_t arg = KERNEL_ASID << 48;
    dsb();
    __asm__ volatile("tlbi aside1is, %0" :: "r"(arg) : "memory");
    dsb();
    isb();
}

/* Position-independent EL0 snippet copied into el0_code_page. */
__attribute__((noinline))
static void el0_cow_test(void)
{
    volatile uint64_t *p = (volatile uint64_t *)USER_DATA_VA;
    *p = 0x1111UL;
    __asm__ volatile("svc #0x1" ::: "memory");
    *p = 0x2222UL;
    __asm__ volatile("svc #0x2" ::: "memory");
    for (;;) {}
}

void trap_handler(uint64_t vec_off, uint64_t *regs)
{
    (void)vec_off;
    (void)regs;
    uint64_t esr = read_sysreg("esr_el1");
    uint64_t ec = (esr >> 26) & 0x3F;

    if (ec == 0x15) {
        uint64_t imm = esr & 0xFFFF;
        if (imm == 1 && g_stage == 0) {
            /* Write-protect the user PTE and invalidate only this ASID. */
            *g_pte = (g_pte[0] & DESC_PA_MASK) | g_ro_flags | PT_PAGE;
            tlbi_aside1is();
            g_stage = 1;
            return;
        }
        if (imm == 2) {
            if (g_stage != 2) {
                fail_at("retried write did not fault", g_stage, 2, 91);
            }
            g_done = 1;
            g_stage = 3;
            write_sysreg("spsr_el1", 0x3C5);
            write_sysreg("elr_el1", g_return_pc);
            return;
        }
        fail_at("unexpected svc", imm, 2, 92);
    }
    if (ec == 0x24) {
        if (g_stage != 1) {
            fail_at("unexpected write fault stage", g_stage, 1, 93);
        }
        g_fault_ec = ec;
        g_fault_esr = esr;
        g_fault_fsc = esr & 0x3F;
        g_fault_far = read_sysreg("far_el1");
        /* Copy-on-write: point the PTE at a new writable copy and retry the same store. */
        *g_pte = (g_copy_pa & DESC_PA_MASK) | g_rw_flags | PT_PAGE;
        tlbi_aside1is();
        g_stage = 2;
        return;
    }
    fail_at("unexpected trap", ec, 0x24, 99);
}

__attribute__((noinline))
static void run_high_kernel(void)
{
    g_uart_base = TTBR1_BASE | PL011_PA;
    uart_puts("ASID_A1_COW_START\n");

    g_stage = 0;
    g_done = 0;
    g_fault_ec = 0;
    g_fault_fsc = 0;
    g_fault_esr = 0;
    g_fault_far = 0;
    orig_page[0] = 0;
    copy_page[0] = 0;

    drop_to_el0(USER_CODE_VA, USER_STACK_SP, &g_return_pc);
    CHECK_EQ("EL1 returned", g_done, 1, 1);
    CHECK_EQ("fault EC", g_fault_ec, 0x24, 2);
    CHECK_EQ("fault DFSC", g_fault_fsc, 0x0F, 3);
    CHECK_EQ("fault WnR", (g_fault_esr >> 6) & 1, 1, 4);
    CHECK_EQ("fault FAR", g_fault_far, USER_DATA_VA, 5);
    CHECK_EQ("original page unchanged", orig_page[0], 0x1111UL, 6);
    CHECK_EQ("write landed in copy", copy_page[0], 0x2222UL, 7);
    CHECK_EQ("done", g_done, 1, 8);

    uart_puts("ASID_A1_COW_PASS\n");
    psci_system_off();
}

int main(void)
{
    uart_puts("ASID_A1_COW_BOOT\n");
    const uint8_t *src = (const uint8_t *)el0_cow_test;
    uint8_t *dst = (uint8_t *)el0_code_page;
    for (int i = 0; i < 4096; i++) dst[i] = src[i];

    t0_l0 = alloc_page();
    t1_l0 = alloc_page();

    uint64_t rw_kern = PT_AF | PT_SH_INNER | PT_AP_EL1_RW | PT_ATTR(0);
    uint64_t rw_user = PT_AF | PT_SH_INNER | PT_AP_ALL_RW | PT_ATTR(0) | PT_PXN;
    uint64_t ro_user = PT_AF | PT_SH_INNER | PT_AP_ALL_RO | PT_ATTR(0) | PT_PXN;

    /* Identity map the kernel image in TTBR0 (for low globals/stack) and TTBR1 (high code). */
    for (uint64_t off = 0; off < 0x200000; off += 4096) {
        uint64_t pa = 0x40000000UL + off;
        map_4k_flags(t0_l0, pa, pa, rw_kern, 0, alloc_page);
        map_4k_flags(t1_l0, TTBR1_BASE | pa, pa, rw_kern, 0, alloc_page);
    }
    map_4k_flags(t1_l0, TTBR1_BASE | PL011_PA, PL011_PA, rw_kern | PT_PXN | PT_UXN, 0, alloc_page);

    map_4k_flags(t0_l0, USER_CODE_VA, (uint64_t)&el0_code_page[0], ro_user, 0, alloc_page);
    map_4k_flags(t0_l0, USER_STACK_VA, (uint64_t)&el0_stack[0], rw_user, 0, alloc_page);
    map_4k_flags(t0_l0, USER_STACK_VA + 0x1000, (uint64_t)&el0_stack[0x1000], rw_user, 0, alloc_page);
    map_4k_flags(t0_l0, USER_DATA_VA, (uint64_t)&orig_page[0], rw_user, 0, alloc_page);

    g_pte = pte_for(t0_l0, USER_DATA_VA);
    g_rw_flags = rw_user;
    g_ro_flags = ro_user;
    g_copy_pa = (uint64_t)&copy_page[0];

    /* A1 = 1: the ASID is in TTBR1_EL1, while TTBR0_EL1's ASID field is 0. */
    write_sysreg("mair_el1", 0xFFUL);
    write_sysreg("tcr_el1", 16UL | (16UL << 16) | (1UL << 22) | (2UL << 30));
    write_sysreg("ttbr0_el1", (uint64_t)t0_l0);
    write_sysreg("ttbr1_el1", (KERNEL_ASID << 48) | (uint64_t)t1_l0);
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
