/* M4 test 3: P-1 privilege & permission prototype — PXN, UXN, implicit PXN, WXN, PAN,
 * LDTR/STTR inline software TLB, and ring-3 EL0 isolation.
 * SPDX-License-Identifier: GPL-2.0-only */
#include "m4_common.h"

static uint8_t pt_pool[64 * 4096] __attribute__((aligned(4096)));
static uint64_t pt_idx;

static uint64_t *alloc_page(void)
{
    uint64_t *p = (uint64_t *)&pt_pool[pt_idx * 4096];
    pt_idx++;
    for (int i = 0; i < 512; i++) p[i] = 0;
    return p;
}

static uint64_t user_rw_page[512] __attribute__((aligned(4096)));
static uint64_t user_ro_page[512] __attribute__((aligned(4096)));
static uint64_t kern_only_page[512] __attribute__((aligned(4096)));
static uint64_t pxn_code_page[512] __attribute__((aligned(4096)));
static uint64_t uxn_code_page[512] __attribute__((aligned(4096)));
static uint64_t impl_pxn_page[512] __attribute__((aligned(4096)));
static uint64_t wxn_code_page[512] __attribute__((aligned(4096)));
static uint64_t el0_code_page[512] __attribute__((aligned(4096)));
static uint8_t el0_stack[0x2000] __attribute__((aligned(16)));

static volatile uint64_t g_fault_seen;
static volatile uint64_t g_fault_esr;
static volatile uint64_t g_fault_far;
static uint64_t g_return_pc;
static volatile uint64_t g_el0_fault_ec;

void trap_handler(uint64_t vec_off, uint64_t *regs)
{
    (void)vec_off;
    uint64_t esr = read_sysreg("esr_el1");
    uint64_t far = read_sysreg("far_el1");
    uint64_t elr = read_sysreg("elr_el1");
    uint64_t ec = (esr >> 26) & 0x3F;

    g_fault_seen = 1;
    g_fault_esr = esr;
    g_fault_far = far;

    if (ec == 0x21 || ec == 0x20) {
        /* Instruction Abort: redirect ELR back to caller's return address (regs[30]). */
        if (ec == 0x20) {
            g_el0_fault_ec = ec;
            write_sysreg("spsr_el1", 0x3C5);
            write_sysreg("elr_el1", g_return_pc);
        } else {
            write_sysreg("elr_el1", regs[30]);
        }
        return;
    }
    if (ec == 0x25) {
        /* EL1 Data Abort: skip faulting load/store. */
        write_sysreg("elr_el1", elr + 4);
        return;
    }
    if (ec == 0x24) {
        /* EL0 Data Abort: return to EL1 test harness. */
        g_el0_fault_ec = ec;
        write_sysreg("spsr_el1", 0x3C5);
        write_sysreg("elr_el1", g_return_pc);
        return;
    }
    if (ec == 0x15) {
        write_sysreg("spsr_el1", 0x3C5);
        write_sysreg("elr_el1", g_return_pc);
        return;
    }
    fail_at("unexpected trap EC", ec, 0x21, 99);
}

static void write_ret_insn(uint64_t *page)
{
    uint32_t *insns = (uint32_t *)page;
    insns[0] = 0xD65F03C0U; /* ret */
}

__attribute__((noinline))
static void el0_try_read_kern(void)
{
    volatile uint64_t *k = (volatile uint64_t *)0x0000004000300000UL;
    (void)*k;
    register uint64_t x0 __asm__("x0") = 0;
    __asm__ volatile("svc #0" : "+r"(x0) :: "memory");
    for (;;) {}
}

int main(void)
{
    uart_puts("PERM_P1_START\n");
    write_ret_insn(pxn_code_page);
    write_ret_insn(uxn_code_page);
    write_ret_insn(impl_pxn_page);
    write_ret_insn(wxn_code_page);
    user_rw_page[0] = 0x123456789ABCDEF0UL;
    user_ro_page[0] = 0xCAFEBABE00112233UL;
    kern_only_page[0] = 0x5EC4E75EC4E75EC4UL;

    const uint8_t *src = (const uint8_t *)el0_try_read_kern;
    uint8_t *dst = (uint8_t *)el0_code_page;
    for (int i = 0; i < 4096; i++) dst[i] = src[i];

    uint64_t *t0 = alloc_page();
    uint64_t *t1 = alloc_page();

    uint64_t base_rw_el1 = PT_AF | PT_SH_INNER | PT_AP_EL1_RW | PT_ATTR(0);
    uint64_t base_ro_el1 = PT_AF | PT_SH_INNER | PT_AP_EL1_RO | PT_ATTR(0);
    uint64_t base_rw_all = PT_AF | PT_SH_INNER | PT_AP_ALL_RW | PT_ATTR(0);
    uint64_t base_ro_all = PT_AF | PT_SH_INNER | PT_AP_ALL_RO | PT_ATTR(0);

    for (uint64_t off = 0; off < 0x200000; off += 4096) {
        uint64_t pa = 0x40000000UL + off;
        /* Map .text / vector_table (first 12 KiB) read-only so WXN=1 leaves the kernel & vectors executable. */
        uint64_t fl = (off < 0x3000) ? base_ro_el1 : base_rw_el1;
        map_4k_flags(t0, pa, pa, fl, 0, alloc_page);
        map_4k_flags(t1, TTBR1_BASE | pa, pa, fl, 0, alloc_page);
    }

    /* Map PL011 UART so PERM_P1_PASS prints after MMU is enabled. */
    map_4k_flags(t0, PL011_PA, PL011_PA, base_rw_el1 | PT_PXN | PT_UXN, 0, alloc_page);

    /* Special execute-permission pages. */
    uint64_t va_pxn = 0x0000004000010000UL;
    uint64_t va_impl_pxn = 0x0000004000020000UL;
    uint64_t va_uxn = 0x0000004000030000UL;
    uint64_t va_wxn = 0x0000004000040000UL;
    uint64_t va_user_rw = 0x0000004000100000UL;
    uint64_t va_user_ro = 0x0000004000110000UL;
    uint64_t va_kern_only = 0x0000004000300000UL;
    uint64_t va_el0_code = 0x0000004000400000UL;
    uint64_t va_el0_sp = 0x0000004000501000UL;
    uint64_t va_t1_user_rw = TTBR1_BASE | 0x40500000UL;

    map_4k_flags(t0, va_pxn, (uint64_t)pxn_code_page, base_rw_el1 | PT_PXN, 0, alloc_page);
    map_4k_flags(t0, va_impl_pxn, (uint64_t)impl_pxn_page, base_rw_all, 0, alloc_page); /* NO PXN bit, but AP=01! */
    map_4k_flags(t0, va_uxn, (uint64_t)uxn_code_page, base_ro_all | PT_UXN, 0, alloc_page);
    map_4k_flags(t0, va_wxn, (uint64_t)wxn_code_page, base_rw_el1, 0, alloc_page);
    map_4k_flags(t0, va_user_rw, (uint64_t)user_rw_page, base_rw_all | PT_PXN, 0, alloc_page);
    map_4k_flags(t0, va_user_ro, (uint64_t)user_ro_page, base_ro_all | PT_PXN, 0, alloc_page);
    map_4k_flags(t0, va_kern_only, (uint64_t)kern_only_page, base_rw_el1 | PT_PXN, 0, alloc_page);
    map_4k_flags(t0, va_el0_code, (uint64_t)el0_code_page, base_ro_all | PT_PXN, 0, alloc_page);
    map_4k_flags(t0, 0x0000004000500000UL, (uint64_t)&el0_stack[0], base_rw_all | PT_PXN, 0, alloc_page);
    map_4k_flags(t0, va_el0_sp, (uint64_t)&el0_stack[0x1000], base_rw_all | PT_PXN, 0, alloc_page);
    map_4k_flags(t1, va_t1_user_rw, (uint64_t)user_rw_page, base_rw_all | PT_PXN, 0, alloc_page);

    write_sysreg("mair_el1", 0xFFUL);
    write_sysreg("tcr_el1", 16UL | (16UL << 16) | (2UL << 30));
    write_sysreg("ttbr0_el1", (uint64_t)t0);
    write_sysreg("ttbr1_el1", (uint64_t)t1);
    write_sysreg("vbar_el1", (uint64_t)vector_table);
    dsb();
    isb();
    write_sysreg("sctlr_el1", read_sysreg("sctlr_el1") | 1UL | (1UL << 23));
    isb();

    /* 1. Explicit PXN at EL1 -> Instruction Abort (EC=0x21, IFSC=0x0F). */
    g_fault_seen = 0;
    ((void (*)(void))va_pxn)();
    CHECK_EQ("PXN fault", g_fault_seen, 1, 1);
    CHECK_EQ("PXN EC", (g_fault_esr >> 26) & 0x3F, 0x21, 2);
    CHECK_EQ("PXN IFSC", g_fault_esr & 0x3F, 0x0F, 3);

    /* 2. Implicit PXN (EL0-writable AP=01 page executed from EL1) -> EC=0x21! */
    g_fault_seen = 0;
    ((void (*)(void))va_impl_pxn)();
    CHECK_EQ("implicit PXN fault", g_fault_seen, 1, 4);
    CHECK_EQ("implicit PXN EC", (g_fault_esr >> 26) & 0x3F, 0x21, 5);

    /* 3. WXN=1: writable EL1 page becomes execute-never! */
    uint64_t old_sctlr = read_sysreg("sctlr_el1");
    write_sysreg("sctlr_el1", old_sctlr | (1UL << 19));
    isb();
    g_fault_seen = 0;
    ((void (*)(void))va_wxn)();
    CHECK_EQ("WXN fault", g_fault_seen, 1, 6);
    CHECK_EQ("WXN EC", (g_fault_esr >> 26) & 0x3F, 0x21, 7);
    write_sysreg("sctlr_el1", old_sctlr);
    isb();

    /* 4. PSTATE.PAN=1: EL1 plain access to EL0-accessible TTBR0 AND TTBR1 pages faults! */
    __asm__ volatile("msr pan, #1");
    g_fault_seen = 0;
    uint64_t tmp = 0;
    __asm__ volatile("ldr %0, [%1]" : "=r"(tmp) : "r"(va_user_rw) : "memory");
    CHECK_EQ("PAN TTBR0 fault", g_fault_seen, 1, 8);
    CHECK_EQ("PAN TTBR0 DFSC", g_fault_esr & 0x3F, 0x0F, 9);

    g_fault_seen = 0;
    __asm__ volatile("ldr %0, [%1]" : "=r"(tmp) : "r"(va_t1_user_rw) : "memory");
    CHECK_EQ("PAN TTBR1 fault", g_fault_seen, 1, 10);
    CHECK_EQ("PAN TTBR1 DFSC", g_fault_esr & 0x3F, 0x0F, 11);

    /* 5. LDTR/STTR inline software TLB: SUCCEEDS even with PAN=1 (loop exercises miss + fast-path hits!). */
    for (uint64_t i = 0; i < 16; i++) {
        uint64_t expected = 0x1000UL + i;
        uint64_t got = 0;
        __asm__ volatile("sttr %0, [%1]" :: "r"(expected), "r"(va_user_rw) : "memory");
        __asm__ volatile("ldtr %0, [%1]" : "=r"(got) : "r"(va_user_rw) : "memory");
        CHECK_EQ("LDTR/STTR roundtrip", got, expected, 12);
    }

    /* LDTR to EL1-only page (AP=00) must fault! */
    g_fault_seen = 0;
    __asm__ volatile("ldtr %0, [%1]" : "=r"(tmp) : "r"(va_kern_only) : "memory");
    CHECK_EQ("LDTR EL1-only fault", g_fault_seen, 1, 13);
    CHECK_EQ("LDTR EL1-only DFSC", g_fault_esr & 0x3F, 0x0F, 14);

    /* STTR to EL0-RO page (AP=11) must fault! */
    g_fault_seen = 0;
    __asm__ volatile("sttr %0, [%1]" :: "r"(42UL), "r"(va_user_ro) : "memory");
    CHECK_EQ("STTR RO fault", g_fault_seen, 1, 15);
    CHECK_EQ("STTR RO DFSC", g_fault_esr & 0x3F, 0x0F, 16);

    /* Clear PAN -> plain EL1 access to EL0-accessible TTBR1 page succeeds. */
    __asm__ volatile("msr pan, #0");
    CHECK_EQ("PAN=0 TTBR1 ok", *(volatile uint64_t *)va_t1_user_rw, 0x100FUL, 17);

    /* 6. Ring-3 EL0 executing UXN page -> Instruction Abort (EC=0x20). */
    g_el0_fault_ec = 0;
    drop_to_el0(va_uxn, va_el0_sp, &g_return_pc);
    CHECK_EQ("UXN EC", g_el0_fault_ec, 0x20, 18);

    /* 7. Ring-3 EL0 reading EL1-only page -> Data Abort (EC=0x24). */
    g_el0_fault_ec = 0;
    drop_to_el0(va_el0_code, va_el0_sp, &g_return_pc);
    CHECK_EQ("EL0 isolate EC", g_el0_fault_ec, 0x24, 19);

    uart_puts("PERM_P1_PASS\n");
    psci_system_off();
    return 1;
}
