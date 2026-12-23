/* M7 code cache flush: every CPU executes tens of thousands of distinct generated blocks while doing MMIO. */
/* SPDX-License-Identifier: GPL-2.0-only */
#include "m7_common.h"

#ifdef M7_REDUCED
#define FLUSH_PAGES 4
#else
#define FLUSH_PAGES 80
#endif
#define BLOCKS_PER_PAGE 512
#define TOTAL_BLOCKS ((uint64_t)FLUSH_PAGES * BLOCKS_PER_PAGE)

static uint32_t flush_code[8][FLUSH_PAGES * 1024] __attribute__((aligned(4096)));
static volatile uint64_t g_sum[8] __attribute__((aligned(64)));

static uint64_t run_block(uint64_t addr, uint64_t x0)
{
    register uint64_t r0 __asm__("x0") = x0;
    __asm__ volatile("blr %1" : "+r"(r0) : "r"(addr) : "x30", "memory");
    return r0;
}

static uint64_t expected_sum(void)
{
    uint64_t total = 0;
    for (uint64_t i = 0; i < TOTAL_BLOCKS; i++) {
        total += (i % 2048UL) + 1UL;
    }
    return total;
}

static void run_flush(uint32_t cpu, uint32_t ncpus)
{
    uint64_t base = (uint64_t)&flush_code[cpu][0];
    for (uint64_t i = 0; i < TOTAL_BLOCKS; i++) {
        uint32_t imm = (uint32_t)((i % 2048UL) + 1UL);
        uint32_t insn = 0x91000000U | (imm << 10);
        *(volatile uint64_t *)(base + i * 8UL) = (uint64_t)insn | (0xD65F03C0ULL << 32);
    }
    uint64_t end = base + TOTAL_BLOCKS * 8UL;
    for (uint64_t a = base & ~63UL; a < end; a += 64) {
        __asm__ volatile("dc cvau, %0" :: "r"(a) : "memory");
    }
    m7_dsb_ish();
    __asm__ volatile("ic iallu" ::: "memory");
    m7_dsb_ish();
    m7_isb();
    m7_barrier(ncpus);

    uint64_t acc = 0;
    for (uint64_t i = 0; i < TOTAL_BLOCKS; i++) {
        acc = run_block(base + i * 8UL, acc);
        if ((i & 255UL) == 0) {
            m7_putc('.');
        }
    }
    g_sum[cpu] = acc;
    m7_barrier(ncpus);
    if (cpu == 0) {
        uint64_t want = expected_sum();
        for (uint32_t c = 0; c < ncpus; c++) {
            M7_CHECK_EQ("code flush sum", g_sum[c], want, 50 + c);
        }
        m7_puts("\nCODE_FLUSH_PASS\n");
        m7_hvc_result(0, 0, 0);
    }
}

void smp_secondary(uint32_t cpu, uint64_t context)
{
    (void)context;
    run_flush(cpu, m7_cpu_count());
}

int main(void)
{
    uint32_t ncpus = m7_cpu_count();
    M7_CHECK_TRUE("cpu count", ncpus >= 2 && ncpus <= 8, 1);
    for (uint32_t i = 1; i < ncpus; i++) {
        int64_t r = m7_psci_cpu_on(m7_mpidr_aff(i), (uint64_t)m7_secondary_entry, 0);
        M7_CHECK_EQ("cpu_on", (uint64_t)r, 0, 10 + i);
    }
    run_flush(0, ncpus);
    return 0;
}
