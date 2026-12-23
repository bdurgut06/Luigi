/* M7 SMP boot: every CPU checks MPIDR and counts with LDXR/STXR and LDADD, then CPU_OFF and CPU_ON again.
 * SPDX-License-Identifier: GPL-2.0-only */
#include "m7_common.h"

#ifndef ITERS
#define ITERS 100000UL
#endif
#define REBOOT_CTX 0x1234UL

static volatile uint64_t g_seen[8] __attribute__((aligned(64)));
static volatile uint64_t g_llsc __attribute__((aligned(64)));
static volatile uint64_t g_ldadd __attribute__((aligned(64)));
static volatile uint64_t g_off_flag;
static volatile uint64_t g_off_ack;
static volatile uint64_t g_reboot;
static volatile uint64_t g_reboot_checked;

static inline void inc_llsc(volatile uint64_t *p)
{
    uint64_t old, newv;
    uint32_t st;
    do {
        __asm__ volatile("ldxr %0, [%1]" : "=&r"(old) : "r"(p) : "memory");
        newv = old + 1;
        __asm__ volatile("stxr %w0, %1, [%2]" : "=&r"(st) : "r"(newv), "r"(p) : "memory");
    } while (st != 0);
}

static inline void inc_ldadd(volatile uint64_t *p)
{
    uint64_t old;
    __asm__ volatile("ldadd %1, %0, [%2]" : "=&r"(old) : "r"(1UL), "r"(p) : "memory");
}

static void check_self(uint32_t cpu)
{
    uint64_t mpidr = read_sysreg("mpidr_el1");
    M7_CHECK_EQ("mpidr", mpidr, m7_mpidr_expected(cpu), 20 + cpu);
}

static void work(uint32_t cpu)
{
    check_self(cpu);
    m7_stlr(&g_seen[cpu], 1);
    for (uint64_t i = 0; i < ITERS; i++) {
        inc_llsc(&g_llsc);
    }
    for (uint64_t i = 0; i < ITERS; i++) {
        inc_ldadd(&g_ldadd);
    }
}

void smp_secondary(uint32_t cpu, uint64_t context)
{
    if (context == REBOOT_CTX) {
        m7_stlr(&g_reboot, cpu + 1);
        /* Returning powers this CPU off, so wait until CPU 0 has seen it on. */
        while (!m7_ldar(&g_reboot_checked)) {
        }
        return;
    }
    M7_CHECK_TRUE("cpu index", cpu > 0 && cpu < m7_cpu_count(), 5);
    work(cpu);
    m7_barrier(m7_cpu_count());
    while (!m7_ldar(&g_off_flag)) {
        m7_wfe();
    }
    inc_ldadd(&g_off_ack);
    m7_dsb_sy();
    m7_psci_cpu_off();
}

int main(void)
{
    uint32_t ncpus = m7_cpu_count();
    M7_CHECK_TRUE("cpu count", ncpus >= 2 && ncpus <= 8, 1);
    check_self(0);

    for (uint32_t i = 1; i < ncpus; i++) {
        int64_t r;
        if (i & 1U) {
            r = m7_psci_cpu_on32(m7_mpidr_aff(i), (uint64_t)m7_secondary_entry, 0);
        } else {
            r = m7_psci_cpu_on(m7_mpidr_aff(i), (uint64_t)m7_secondary_entry, 0);
        }
        M7_CHECK_EQ("cpu_on", (uint64_t)r, 0, 10 + i);
    }

    work(0);
    m7_barrier(ncpus);

    for (uint32_t i = 0; i < ncpus; i++) {
        M7_CHECK_EQ("seen", g_seen[i], 1, 40 + i);
    }
    for (uint32_t i = 1; i < ncpus; i++) {
        int64_t ai = m7_psci_affinity_info(m7_mpidr_aff(i), 0);
        M7_CHECK_EQ("affinity on", (uint64_t)ai, 0, 15 + i);
    }
    M7_CHECK_EQ("llsc total", m7_ldar(&g_llsc), (uint64_t)ncpus * ITERS, 50);
    M7_CHECK_EQ("ldadd total", m7_ldar(&g_ldadd), (uint64_t)ncpus * ITERS, 51);

    /* Wake the secondary CPUs so that they power themselves off. */
    m7_stlr(&g_off_flag, 1);
    m7_sev();
    while (m7_ldar(&g_off_ack) != ncpus - 1) {
    }
    m7_dsb_sy();

    /* Bring CPU 1 back up with the other CPU_ON function ID. */
    int64_t r = -4;
    for (uint64_t tries = 0; tries < 100000000UL; tries++) {
        r = m7_psci_cpu_on(m7_mpidr_aff(1), (uint64_t)m7_secondary_entry, REBOOT_CTX);
        if (r == 0) {
            break;
        }
        if (r != -4) {
            M7_CHECK_EQ("reboot cpu_on", (uint64_t)r, 0, 60);
        }
    }
    M7_CHECK_EQ("reboot cpu_on", (uint64_t)r, 0, 60);
    int64_t rai = m7_psci_affinity_info(m7_mpidr_aff(1), 0);
    M7_CHECK_EQ("affinity reboot", (uint64_t)rai, 0, 62);
    m7_stlr(&g_reboot_checked, 1);
    while (m7_ldar(&g_reboot) == 0) {
    }
    M7_CHECK_EQ("reboot cpu", m7_ldar(&g_reboot), 2, 61);

    m7_puts("SMP_BOOT_PASS\n");
    m7_hvc_result(0, 0, 0);
}
