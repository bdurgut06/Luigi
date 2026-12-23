/* M7 IPI ping-pong: pairs of CPUs exchange IPIs through the fake GIC and IRQ handler.
 * SPDX-License-Identifier: GPL-2.0-only */
#include "m7_common.h"

#ifdef M7_REDUCED
#define IPI_ROUNDS 100UL
#else
#define IPI_ROUNDS 5000UL
#endif

static inline uint32_t ipi_count(uint32_t cpu)
{
    uint32_t v;
    __asm__ volatile("ldar %w0, [%1]" : "=r"(v) : "r"(&m7_ipi_count[cpu]) : "memory");
    return v;
}

static void run_ipi(uint32_t cpu, uint32_t ncpus)
{
    M7_CHECK_TRUE("even cpu count", (ncpus & 1U) == 0, 2);
    m7_irq_enable();
    if ((cpu & 1U) == 0) {
        uint32_t partner = cpu + 1U;
        for (uint64_t i = 1; i <= IPI_ROUNDS; i++) {
            m7_irq_send(partner);
            while (ipi_count(partner) < i) {
            }
            while (ipi_count(cpu) < i) {
            }
        }
    } else {
        uint32_t partner = cpu - 1U;
        for (uint64_t i = 1; i <= IPI_ROUNDS; i++) {
            while (ipi_count(cpu) < i) {
            }
            m7_irq_send(partner);
        }
    }
    m7_irq_disable();
    m7_barrier(ncpus);
    if (cpu == 0) {
        for (uint32_t c = 0; c < ncpus; c++) {
            M7_CHECK_EQ("ipi count", ipi_count(c), IPI_ROUNDS, 20 + c);
        }
        m7_puts("IPI_PASS\n");
        m7_hvc_result(0, 0, 0);
    }
}

void smp_secondary(uint32_t cpu, uint64_t context)
{
    (void)context;
    run_ipi(cpu, m7_cpu_count());
}

int main(void)
{
    uint32_t ncpus = m7_cpu_count();
    M7_CHECK_TRUE("cpu count", ncpus >= 2 && ncpus <= 8, 1);
    for (uint32_t i = 1; i < ncpus; i++) {
        int64_t r = m7_psci_cpu_on(m7_mpidr_aff(i), (uint64_t)m7_secondary_entry, 0);
        M7_CHECK_EQ("cpu_on", (uint64_t)r, 0, 10 + i);
    }
    run_ipi(0, ncpus);
    return 0;
}
