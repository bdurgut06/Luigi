/* Micro-benchmark measuring TLB and context-switch cost with and without PCID.
 * SPDX-License-Identifier: GPL-2.0-only */
#include "m4_common.h"

#define BENCH_PAGES  64UL
#define BENCH_ITERS  2000UL
#define EL0_CODE_VA  0x0000004000100000UL
#define USER_DATA_VA 0x0000004000200000UL
#define EL0_SP_VA    0x0000FFFFFFFF1000UL

static uint8_t pt_pool[128 * 4096] __attribute__((aligned(4096)));
static uint64_t pt_idx;

static uint64_t *alloc_page(void)
{
    uint64_t *p = (uint64_t *)&pt_pool[pt_idx * 4096];
    pt_idx++;
    for (int i = 0; i < 512; i++) p[i] = 0;
    return p;
}

static uint64_t kern_pages[BENCH_PAGES][512] __attribute__((aligned(4096)));
static uint64_t asid1_pages[BENCH_PAGES][512] __attribute__((aligned(4096)));
static uint64_t asid2_pages[BENCH_PAGES][512] __attribute__((aligned(4096)));
static uint64_t el0_code_page[512] __attribute__((aligned(4096)));
static uint8_t el0_stack[0x4000] __attribute__((aligned(16)));

static uint64_t *t0_asid1;
static uint64_t *t0_asid2;
static uint64_t *t1_l0;

static volatile uint64_t g_remaining;
static volatile uint64_t g_switch_asid;
static volatile uint64_t g_cur_asid;
static volatile uint64_t g_el0_val;
static volatile uint64_t g_kern_acc;
static uint64_t g_return_pc;

static void uart_putdec(uint64_t v)
{
    char buf[24];
    int i = 0;
    if (v == 0) {
        uart_putc('0');
        return;
    }
    while (v > 0) {
        buf[i++] = (char)('0' + (v % 10));
        v /= 10;
    }
    while (i > 0) {
        uart_putc(buf[--i]);
    }
}

static uint64_t touch_kern_pages(void)
{
    uint64_t sum = 0;
    uint64_t base = TTBR1_BASE | (uint64_t)&kern_pages[0][0];
    for (uint64_t p = 0; p < BENCH_PAGES; p++) {
        volatile uint64_t *slot = (volatile uint64_t *)(base + (p << 12));
        sum += *slot;
    }
    return sum;
}

void trap_handler(uint64_t vec_off, uint64_t *regs)
{
    (void)vec_off;
    uint64_t esr = read_sysreg("esr_el1");
    uint64_t ec = (esr >> 26) & 0x3F;
    if (ec != 0x15) {
        fail_at("unexpected trap", ec, 0x15, 99);
    }

    g_el0_val = regs[0];
    g_kern_acc += touch_kern_pages();

    if (g_switch_asid) {
        if (g_cur_asid == 1) {
            g_cur_asid = 2;
            write_sysreg("ttbr0_el1", (2UL << 48) | (uint64_t)t0_asid2);
        } else {
            g_cur_asid = 1;
            write_sysreg("ttbr0_el1", (1UL << 48) | (uint64_t)t0_asid1);
        }
        isb();
    }

    uint64_t rem = g_remaining;
    if (rem > 0) {
        rem--;
        g_remaining = rem;
    }
    if (rem == 0) {
        write_sysreg("spsr_el1", 0x3C5);
        write_sysreg("elr_el1", g_return_pc);
    }
}

/* Strictly position-independent EL0 worker copied into el0_code_page. */
__attribute__((noinline))
static void el0_bench_worker(void)
{
    uint64_t acc = 0;
    for (;;) {
        for (uint64_t p = 0; p < BENCH_PAGES; p++) {
            volatile uint64_t *slot = (volatile uint64_t *)(USER_DATA_VA + (p << 12));
            acc += *slot;
        }
        register uint64_t x0 __asm__("x0") = acc;
        __asm__ volatile("svc #0" : "+r"(x0) :: "memory");
        acc = x0;
    }
}

static void print_bench(const char *name, uint64_t ticks)
{
    uart_puts("bench ");
    uart_puts(name);
    uart_puts(" ticks=");
    uart_putdec(ticks);
    uart_puts("\n");
}

__attribute__((noinline))
static void run_high_kernel(void)
{
    g_uart_base = TTBR1_BASE | PL011_PA;

    const uint64_t kern_sum = BENCH_PAGES * 0x1000UL + (BENCH_PAGES * (BENCH_PAGES - 1UL)) / 2UL;

    /* Warm up both ASIDs, kernel pages, and translated blocks so shadow #PF fills are excluded. */
    g_cur_asid = 1;
    g_switch_asid = 1;
    g_kern_acc = 0;
    g_el0_val = 0;
    g_remaining = 4;
    write_sysreg("ttbr0_el1", (1UL << 48) | (uint64_t)t0_asid1);
    isb();
    drop_to_el0(EL0_CODE_VA, EL0_SP_VA, &g_return_pc);

    uint64_t freq = read_sysreg("cntfrq_el0");
    uart_puts("cntfrq=");
    uart_putdec(freq);
    uart_puts("\n");

    /* Workload 1: EL0 <-> EL1 round-trips touching 64 user + 64 kernel pages (no TTBR0 switch). */
    g_cur_asid = 1;
    g_switch_asid = 0;
    g_kern_acc = 0;
    g_el0_val = 0;
    g_remaining = BENCH_ITERS;
    write_sysreg("ttbr0_el1", (1UL << 48) | (uint64_t)t0_asid1);
    isb();
    uint64_t t0 = read_sysreg("cntpct_el0");
    drop_to_el0(EL0_CODE_VA, EL0_SP_VA, &g_return_pc);
    uint64_t t1 = read_sysreg("cntpct_el0");
    CHECK_EQ("el0_el1_tlb user sum", g_el0_val, BENCH_ITERS * BENCH_PAGES, 1);
    CHECK_EQ("el0_el1_tlb kern sum", g_kern_acc, BENCH_ITERS * kern_sum, 2);
    print_bench("el0_el1_tlb", t1 - t0);

    /* Workload 2: EL0 <-> EL1 round-trips alternating ASID 1 <-> ASID 2 on every trap. */
    g_cur_asid = 1;
    g_switch_asid = 1;
    g_kern_acc = 0;
    g_el0_val = 0;
    g_remaining = BENCH_ITERS;
    write_sysreg("ttbr0_el1", (1UL << 48) | (uint64_t)t0_asid1);
    isb();
    t0 = read_sysreg("cntpct_el0");
    drop_to_el0(EL0_CODE_VA, EL0_SP_VA, &g_return_pc);
    t1 = read_sysreg("cntpct_el0");
    CHECK_EQ("asid_switch_tlb user sum", g_el0_val, (BENCH_ITERS / 2UL) * (BENCH_PAGES * 3UL), 3);
    CHECK_EQ("asid_switch_tlb kern sum", g_kern_acc, BENCH_ITERS * kern_sum, 4);
    print_bench("asid_switch_tlb", t1 - t0);

    /* Workload 3: same-EL EL1 dispatch touching 64 kernel pages + trapped sysreg read. */
    write_sysreg("tpidr_el1", 0x12345678UL);
    uint64_t same_acc = 0;
    uint64_t tag_acc = 0;
    t0 = read_sysreg("cntpct_el0");
    for (uint64_t i = 0; i < BENCH_ITERS; i++) {
        same_acc += touch_kern_pages();
        tag_acc += read_sysreg("tpidr_el1");
    }
    t1 = read_sysreg("cntpct_el0");
    CHECK_EQ("same_el_dispatch kern sum", same_acc, BENCH_ITERS * kern_sum, 5);
    CHECK_EQ("same_el_dispatch tag sum", tag_acc, BENCH_ITERS * 0x12345678UL, 6);
    print_bench("same_el_dispatch", t1 - t0);

    uart_puts("PCID_BENCH_PASS\n");
    psci_system_off();
}

int main(void)
{
    for (uint64_t p = 0; p < BENCH_PAGES; p++) {
        kern_pages[p][0] = 0x1000UL + p;
        asid1_pages[p][0] = 1UL;
        asid2_pages[p][0] = 2UL;
    }

    const uint8_t *src = (const uint8_t *)el0_bench_worker;
    uint8_t *dst = (uint8_t *)el0_code_page;
    for (int i = 0; i < 4096; i++) dst[i] = src[i];

    t0_asid1 = alloc_page();
    t0_asid2 = alloc_page();
    t1_l0 = alloc_page();

    uint64_t rw_kern = PT_AF | PT_SH_INNER | PT_AP_EL1_RW | PT_ATTR(0);
    uint64_t rw_user = PT_AF | PT_SH_INNER | PT_AP_ALL_RW | PT_ATTR(0) | PT_PXN;
    uint64_t rx_user = PT_AF | PT_SH_INNER | PT_AP_ALL_RO | PT_ATTR(0) | PT_PXN;

    /* Identity map + TTBR1 linear map 0x4000_0000..0x4040_0000 (4 MiB). */
    for (uint64_t off = 0; off < 0x400000; off += 4096) {
        uint64_t pa = 0x40000000UL + off;
        map_4k_flags(t0_asid1, pa, pa, rw_kern, 0, alloc_page);
        map_4k_flags(t0_asid2, pa, pa, rw_kern, 0, alloc_page);
        map_4k_flags(t1_l0, TTBR1_BASE | pa, pa, rw_kern, 0, alloc_page);
    }

    /* Map PL011 UART in TTBR1. */
    map_4k_flags(t1_l0, TTBR1_BASE | PL011_PA, PL011_PA, rw_kern | PT_PXN | PT_UXN, 0, alloc_page);

    /* Map shared EL0 code + stack and distinct 64-page data sets in both ASIDs. */
    map_4k_flags(t0_asid1, EL0_CODE_VA, (uint64_t)&el0_code_page[0], rx_user, 0, alloc_page);
    map_4k_flags(t0_asid2, EL0_CODE_VA, (uint64_t)&el0_code_page[0], rx_user, 0, alloc_page);
    map_4k_flags(t0_asid1, 0x0000FFFFFFFF0000UL, (uint64_t)&el0_stack[0], rw_user, 0, alloc_page);
    map_4k_flags(t0_asid1, 0x0000FFFFFFFF1000UL, (uint64_t)&el0_stack[0x1000], rw_user, 0, alloc_page);
    map_4k_flags(t0_asid2, 0x0000FFFFFFFF0000UL, (uint64_t)&el0_stack[0], rw_user, 0, alloc_page);
    map_4k_flags(t0_asid2, 0x0000FFFFFFFF1000UL, (uint64_t)&el0_stack[0x1000], rw_user, 0, alloc_page);

    for (uint64_t p = 0; p < BENCH_PAGES; p++) {
        uint64_t va = USER_DATA_VA + (p << 12);
        map_4k_flags(t0_asid1, va, (uint64_t)&asid1_pages[p][0], rw_user, 0, alloc_page);
        map_4k_flags(t0_asid2, va, (uint64_t)&asid2_pages[p][0], rw_user, 0, alloc_page);
    }

    write_sysreg("mair_el1", 0xFFUL);
    write_sysreg("tcr_el1", 16UL | (16UL << 16) | (2UL << 30));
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
