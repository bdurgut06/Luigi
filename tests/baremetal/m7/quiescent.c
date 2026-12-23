/* M7 TLB shootdown while CPUs are asleep in WFI, woken by an IPI.
 * SPDX-License-Identifier: GPL-2.0-only */
#include "m7_common.h"

#define HIGH    M7_HIGH_BASE
#define TEST_VA (HIGH + 0x00100000UL)
#ifdef M7_REDUCED
#define Q_ROUNDS 8
#else
#define Q_ROUNDS 100
#endif

#define MARK_A  0xA0A0A0A0A0A0A0A0UL
#define MARK_B  0xB0B0B0B0B0B0B0B0UL

#define RW_FLAGS (M7_KERNEL_RW | M7_PT_PAGE)
#define RO_FLAGS (M7_KERNEL_RO | M7_PT_PAGE)

static uint64_t page_a[512] __attribute__((aligned(4096)));
static uint64_t page_b[512] __attribute__((aligned(4096)));
static volatile uint64_t g_round __attribute__((aligned(64)));
static volatile uint64_t g_ready[8] __attribute__((aligned(64)));

static inline void pte_set(uint64_t va, uint64_t value)
{
    *(volatile uint64_t *)m7_pte_high(va) = value;
}

static void remap_va(uint64_t va, uint64_t newval)
{
    pte_set(va, 0);
    m7_dsb_ish();
    m7_tlbi_vaae1is(va);
    m7_dsb_ish();
    if (newval != 0) {
        pte_set(va, newval);
        m7_dsb_ish();
    }
}

static inline uint64_t read_va(uint64_t va)
{
    return m7_ldr((volatile uint64_t *)va);
}

static inline void publish(uint64_t round)
{
    m7_stlr(&g_round, round);
}

static inline void wait_round(uint64_t round)
{
    while (m7_ldar(&g_round) < round) {
    }
    m7_isb();
}

static void delay_us(uint32_t us)
{
    uint64_t freq = read_sysreg("cntfrq_el0");
    uint64_t end = read_sysreg("cntvct_el0") + freq * (uint64_t)us / 1000000UL;
    while (read_sysreg("cntvct_el0") < end) {
    }
}

static void wake_cycle(uint32_t cpu, uint32_t ncpus, uint64_t round,
                       uint64_t newval, uint64_t next_mark, void (*check)(uint32_t cpu, uint64_t next))
{
    if (cpu == 0) {
        for (uint32_t c = 1; c < ncpus; c++) {
            while (m7_ldar(&g_ready[c]) < round) {
            }
        }
        delay_us(200);
        remap_va(TEST_VA, newval);
        publish(round);
        for (uint32_t c = 1; c < ncpus; c++) {
            m7_irq_send(c);
        }
    } else {
        uint32_t target = *(volatile uint32_t *)&m7_ipi_count[cpu] + 1;
        m7_stlr(&g_ready[cpu], round);
        m7_irq_enable();
        while (*(volatile uint32_t *)&m7_ipi_count[cpu] < target) {
            __asm__ volatile("wfi" ::: "memory");
        }
        m7_irq_disable();
        wait_round(round);
        check(cpu, next_mark);
    }
    m7_barrier(ncpus);
}

static void check_ab(uint32_t cpu, uint64_t next)
{
    (void)cpu;
    uint64_t got = read_va(TEST_VA);
    if (got != next) {
        m7_fail_at("quiescent ab stale", got, next, 80);
    }
}

static void check_ro(uint32_t cpu, uint64_t next)
{
    (void)next;
    uint64_t before = m7_abort_count[cpu];
    m7_abort_mode[cpu] = 1;
    m7_dsb_ish();
    *(volatile uint64_t *)TEST_VA = 0xDEADBEEFUL;
    m7_dsb_ish();
    m7_abort_mode[cpu] = 0;
    if (m7_abort_count[cpu] != before + 1 || m7_abort_far[cpu] != TEST_VA) {
        m7_fail_at("quiescent ro write did not abort", m7_abort_count[cpu] - before, m7_abort_far[cpu], 81);
    }
    if (page_a[0] != MARK_A) {
        m7_fail_at("quiescent ro page changed", page_a[0], MARK_A, 82);
    }
}

static void check_invalid(uint32_t cpu, uint64_t next)
{
    (void)next;
    uint64_t before = m7_abort_count[cpu];
    m7_abort_mode[cpu] = 1;
    m7_dsb_ish();
    volatile uint64_t v = 0;
    v = read_va(TEST_VA);
    (void)v;
    m7_dsb_ish();
    m7_abort_mode[cpu] = 0;
    if (m7_abort_count[cpu] != before + 1 || m7_abort_far[cpu] != TEST_VA) {
        m7_fail_at("quiescent invalid read did not abort", m7_abort_count[cpu] - before, m7_abort_far[cpu], 83);
    }
}

static void run_tests(uint32_t cpu, uint32_t ncpus)
{
    uint64_t base = m7_ldar(&g_round);
    if (cpu == 0) {
        remap_va(TEST_VA, (uint64_t)page_a | RW_FLAGS);
    }
    m7_barrier(ncpus);

    /* A -> B: readers sleep in WFI while CPU 0 changes the translation. */
    for (uint64_t r = 0; r < Q_ROUNDS; r++) {
        uint64_t cur = (r & 1) ? MARK_B : MARK_A;
        uint64_t pa = (r & 1) ? (uint64_t)page_a : (uint64_t)page_b;
        if (read_va(TEST_VA) != cur) {
            m7_fail_at("qab prime", read_va(TEST_VA), cur, 84);
        }
        m7_barrier(ncpus);
        uint64_t next = (r & 1) ? MARK_A : MARK_B;
        wake_cycle(cpu, ncpus, base + r + 1, pa | RW_FLAGS, next, check_ab);
    }
    base = m7_ldar(&g_round);

    /* RW -> RO. */
    for (uint64_t r = 0; r < (Q_ROUNDS * 4) / 5; r++) {
        if (cpu == 0) {
            remap_va(TEST_VA, (uint64_t)page_a | RW_FLAGS);
        }
        m7_barrier(ncpus);
        if (read_va(TEST_VA) != MARK_A) {
            m7_fail_at("qro prime", read_va(TEST_VA), MARK_A, 85);
        }
        m7_barrier(ncpus);
        wake_cycle(cpu, ncpus, base + r + 1, (uint64_t)page_a | RO_FLAGS, MARK_A, check_ro);
    }
    base = m7_ldar(&g_round);

    /* valid -> invalid. */
    for (uint64_t r = 0; r < (Q_ROUNDS * 4) / 5; r++) {
        if (cpu == 0) {
            remap_va(TEST_VA, (uint64_t)page_a | RW_FLAGS);
        }
        m7_barrier(ncpus);
        if (read_va(TEST_VA) != MARK_A) {
            m7_fail_at("qinv prime", read_va(TEST_VA), MARK_A, 86);
        }
        m7_barrier(ncpus);
        wake_cycle(cpu, ncpus, base + r + 1, 0, MARK_A, check_invalid);
    }
    if (cpu == 0) {
        remap_va(TEST_VA, (uint64_t)page_a | RW_FLAGS);
    }
    m7_barrier(ncpus);
}

void smp_secondary(uint32_t cpu, uint64_t context)
{
    (void)context;
    run_tests(cpu, m7_cpu_count());
}

int main(void)
{
    uint32_t ncpus = m7_cpu_count();
    M7_CHECK_TRUE("cpu count", ncpus >= 2 && ncpus <= 8, 1);
    page_a[0] = MARK_A;
    page_b[0] = MARK_B;
    m7_map_high_4k(TEST_VA, (uint64_t)page_a, RW_FLAGS);
    m7_dsb_ish();
    m7_tlbi_vmalle1is();
    m7_dsb_ish();
    m7_isb();
    g_round = 0;
    for (uint32_t i = 1; i < ncpus; i++) {
        int64_t r = m7_psci_cpu_on(m7_mpidr_aff(i), (uint64_t)m7_secondary_entry, 0);
        M7_CHECK_EQ("cpu_on", (uint64_t)r, 0, 10 + i);
    }
    run_tests(0, ncpus);
    m7_puts("QUIESCENT_PASS\n");
    m7_hvc_result(0, 0, 0);
}
