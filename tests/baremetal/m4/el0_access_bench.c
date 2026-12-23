/* EL0 low-VA vs PIE-VA data access micro-benchmark (many loads/stores per SVC).
 * SPDX-License-Identifier: GPL-2.0-only */
#include "m4_common.h"

#define ACCESS_PAGES  4
#define ACCESS_ROUNDS 1000000UL
#define ACCESS_WARMUP 8UL

#define EL0_CODE_VA  0x0000004000100000UL
#define EL0_SP_VA    0x0000FFFFFFFF1000UL
#define EL0_LOW_VA   0x0000004000200000UL
#define EL0_PIE_VA   0x0000AAAA00200000UL

static uint8_t pt_pool[128 * 4096] __attribute__((aligned(4096)));
static uint64_t pt_idx;

static uint64_t *alloc_page(void)
{
    uint64_t *p = (uint64_t *)&pt_pool[pt_idx * 4096];
    pt_idx++;
    for (int i = 0; i < 512; i++) p[i] = 0;
    return p;
}

static uint64_t low_buf[ACCESS_PAGES][512] __attribute__((aligned(4096)));
static uint64_t pie_buf[ACCESS_PAGES][512] __attribute__((aligned(4096)));
static uint64_t el0_code_page[512] __attribute__((aligned(4096)));
static uint8_t el0_stack[0x2000] __attribute__((aligned(16)));

static uint64_t *t0_asid1;
static uint64_t *t1_l0;

static volatile uint64_t g_return_pc;
static volatile uint64_t g_el0_sum;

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
    while (i > 0) uart_putc(buf[--i]);
}

void trap_handler(uint64_t vec_off, uint64_t *regs)
{
    (void)vec_off;
    uint64_t esr = read_sysreg("esr_el1");
    uint64_t ec = (esr >> 26) & 0x3F;
    if (ec != 0x15) fail_at("unexpected trap", ec, 0x15, 99);

    g_el0_sum = regs[0];
    write_sysreg("spsr_el1", 0x3C5);
    write_sysreg("elr_el1", g_return_pc);
}

/* Position-independent EL0 worker copied into el0_code_page. Takes the buffer base in x19 and the round
 * count in x20, both passed in registers so the same code serves low and PIE mappings. */
__attribute__((noinline))
static void el0_access_worker(void)
{
    uint64_t base, rounds;
    __asm__ volatile("mov %0, x19\n\tmov %1, x20" : "=r"(base), "=r"(rounds));

    uint64_t sum = 0;
    for (uint64_t r = 0; r < rounds; r++) {
        for (uint64_t p = 0; p < ACCESS_PAGES; p++) {
            volatile uint64_t *slot = (volatile uint64_t *)(base + (p << 12));
            uint64_t v = *slot;
            *slot = v + 1;
            sum += v + 1;
        }
    }
    register uint64_t x0 __asm__("x0") = sum;
    __asm__ volatile("svc #0" : "+r"(x0) :: "memory");
    for (;;) {}
}

static void el0_run_worker(uint64_t base, uint64_t rounds)
{
    register uint64_t x19 __asm__("x19") = base;
    register uint64_t x20 __asm__("x20") = rounds;
    __asm__ volatile("" : "+r"(x19), "+r"(x20));
    drop_to_el0(EL0_CODE_VA, EL0_SP_VA, (uint64_t *)&g_return_pc);
    __asm__ volatile("" : "+r"(x19), "+r"(x20));
}

static uint64_t expected_sum(uint64_t rounds)
{
    return (uint64_t)ACCESS_PAGES * rounds * (rounds + (uint64_t)ACCESS_PAGES) / 2;
}

static void init_buffers(void)
{
    for (uint64_t p = 0; p < ACCESS_PAGES; p++) {
        low_buf[p][0] = p;
        pie_buf[p][0] = p;
    }
}

static void print_bench(const char *name, uint64_t ticks, uint64_t accesses)
{
    uart_puts("bench ");
    uart_puts(name);
    uart_puts(" ticks=");
    uart_putdec(ticks);
    uart_puts(" accesses=");
    uart_putdec(accesses);
    uart_puts("\n");
}

__attribute__((noinline))
static void run_high_kernel(void)
{
    g_uart_base = TTBR1_BASE | PL011_PA;

    uint64_t freq = read_sysreg("cntfrq_el0");
    uart_puts("cntfrq=");
    uart_putdec(freq);
    uart_puts("\n");

    init_buffers();
    /* Warm up translations and shadow mappings for both workloads. */
    el0_run_worker(EL0_LOW_VA, ACCESS_WARMUP);
    el0_run_worker(EL0_PIE_VA, ACCESS_WARMUP);
    init_buffers();

    const uint64_t expected = expected_sum(ACCESS_ROUNDS);
    const uint64_t accesses = (uint64_t)ACCESS_PAGES * ACCESS_ROUNDS * 2UL;

    uint64_t t0 = read_sysreg("cntpct_el0");
    el0_run_worker(EL0_LOW_VA, ACCESS_ROUNDS);
    uint64_t t1 = read_sysreg("cntpct_el0");
    CHECK_EQ("el0_low sum", g_el0_sum, expected, 1);
    for (uint64_t p = 0; p < ACCESS_PAGES; p++) {
        CHECK_EQ("el0_low final", low_buf[p][0], ACCESS_ROUNDS + p, 2 + p);
    }
    print_bench("el0_low", t1 - t0, accesses);

    t0 = read_sysreg("cntpct_el0");
    el0_run_worker(EL0_PIE_VA, ACCESS_ROUNDS);
    t1 = read_sysreg("cntpct_el0");
    CHECK_EQ("el0_pie sum", g_el0_sum, expected, 10);
    for (uint64_t p = 0; p < ACCESS_PAGES; p++) {
        CHECK_EQ("el0_pie final", pie_buf[p][0], ACCESS_ROUNDS + p, 11 + p);
    }
    print_bench("el0_pie", t1 - t0, accesses);

    uart_puts("EL0_ACCESS_BENCH_PASS\n");
    psci_system_off();
}

int main(void)
{
    const uint8_t *src = (const uint8_t *)el0_access_worker;
    uint8_t *dst = (uint8_t *)el0_code_page;
    for (int i = 0; i < 4096; i++) dst[i] = src[i];

    t0_asid1 = alloc_page();
    t1_l0 = alloc_page();

    uint64_t rw_kern = PT_AF | PT_SH_INNER | PT_AP_EL1_RW | PT_ATTR(0);
    uint64_t rw_user = PT_AF | PT_SH_INNER | PT_AP_ALL_RW | PT_ATTR(0) | PT_PXN;
    uint64_t rx_user = PT_AF | PT_SH_INNER | PT_AP_ALL_RO | PT_ATTR(0) | PT_PXN;

    for (uint64_t off = 0; off < 0x200000; off += 4096) {
        uint64_t pa = 0x40000000UL + off;
        map_4k_flags(t0_asid1, pa, pa, rw_kern, 0, alloc_page);
        map_4k_flags(t1_l0, TTBR1_BASE | pa, pa, rw_kern, 0, alloc_page);
    }
    map_4k_flags(t1_l0, TTBR1_BASE | PL011_PA, PL011_PA, rw_kern | PT_PXN | PT_UXN, 0, alloc_page);

    map_4k_flags(t0_asid1, EL0_CODE_VA, (uint64_t)&el0_code_page[0], rx_user, 0, alloc_page);
    map_4k_flags(t0_asid1, 0x0000FFFFFFFF0000UL, (uint64_t)&el0_stack[0], rw_user, 0, alloc_page);
    map_4k_flags(t0_asid1, 0x0000FFFFFFFF1000UL, (uint64_t)&el0_stack[0x1000], rw_user, 0, alloc_page);

    for (uint64_t p = 0; p < ACCESS_PAGES; p++) {
        map_4k_flags(t0_asid1, EL0_LOW_VA + (p << 12), (uint64_t)&low_buf[p][0], rw_user, 0, alloc_page);
        map_4k_flags(t0_asid1, EL0_PIE_VA + (p << 12), (uint64_t)&pie_buf[p][0], rw_user, 0, alloc_page);
    }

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
