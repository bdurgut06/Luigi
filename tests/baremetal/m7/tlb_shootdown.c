/* M7 TLB shootdown: remapping, permissions, invalid entries, concurrent shootdowns, queue overflow,
 * ASID-wide and vmalle1is.
 * SPDX-License-Identifier: GPL-2.0-only */
#include "m7_common.h"

#define HIGH       M7_HIGH_BASE
#define TEST_VA    (HIGH + 0x00100000UL)
#define ASID_VA    (HIGH + 0x00101000UL)
#define VMALL_VA   (HIGH + 0x00200000UL)
#define CPU_VA_BASE (HIGH + 0x00400000UL)
#define CPU_VA_STRIDE 0x00200000UL
#define OVERFLOW_PAGES 24

#ifdef M7_REDUCED
#define TLBI_R_AB 20
#define TLBI_R_RO 10
#define TLBI_R_INV 10
#define TLBI_R_ALL 20
#define TLBI_R_OVF 1
#define TLBI_R_ASID 10
#define TLBI_R_VMALL 10
#else
#define TLBI_R_AB 300
#define TLBI_R_RO 200
#define TLBI_R_INV 200
#define TLBI_R_ALL 400
#define TLBI_R_OVF 3
#define TLBI_R_ASID 200
#define TLBI_R_VMALL 200
#endif

#define MARK_A 0xA0A0A0A0A0A0A0A0UL
#define MARK_B 0xB0B0B0B0B0B0B0B0UL
#define MARK_OLD(c, p) (0x100000000UL + (uint64_t)(c) * 0x1000UL + (uint64_t)(p))
#define MARK_NEW(c, p) (0x200000000UL + (uint64_t)(c) * 0x1000UL + (uint64_t)(p))

#define RW_FLAGS (M7_KERNEL_RW | M7_PT_PAGE)
#define RO_FLAGS (M7_KERNEL_RO | M7_PT_PAGE)
#define NG_RW_FLAGS (M7_KERNEL_RW | M7_PT_PAGE | M7_PT_NG)
#define NG_RO_FLAGS (M7_KERNEL_RO | M7_PT_PAGE | M7_PT_NG)

static uint64_t page_a[512] __attribute__((aligned(4096)));
static uint64_t page_b[512] __attribute__((aligned(4096)));
static uint64_t ov_old[8][OVERFLOW_PAGES][512] __attribute__((aligned(4096)));
static uint64_t ov_new[8][OVERFLOW_PAGES][512] __attribute__((aligned(4096)));

static volatile uint64_t g_round __attribute__((aligned(64)));

static uint64_t cpu_va(uint32_t cpu, unsigned page)
{
    return CPU_VA_BASE + (uint64_t)cpu * CPU_VA_STRIDE + (uint64_t)page * 0x1000UL;
}

static uint64_t vmall_va(unsigned i)
{
    return VMALL_VA + (uint64_t)i * 0x1000UL;
}

static inline void pte_set(uint64_t va, uint64_t value)
{
    *(volatile uint64_t *)m7_pte_high(va) = value;
}

static inline uint64_t pte_get(uint64_t va)
{
    return *(volatile uint64_t *)m7_pte_high(va);
}

/* break-before-make: clear, flush the old translation, install the new one. */
static void remap_va(uint32_t cpu, uint64_t va, uint64_t newval)
{
    pte_set(va, 0);
    m7_dsb_ish();
    m7_tlbi_vaae1is(va);
    m7_dsb_ish();
    if (newval != 0) {
        pte_set(va, newval);
        m7_dsb_ish();
    }
    (void)cpu;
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

static inline void abort_arm(uint32_t cpu)
{
    m7_abort_mode[cpu] = 1;
    m7_dsb_ish();
}

static inline void abort_disarm(uint32_t cpu)
{
    m7_dsb_ish();
    m7_abort_mode[cpu] = 0;
}

static void reset_all_tlb(uint32_t cpu, uint32_t ncpus)
{
    if (cpu == 0) {
        m7_dsb_ish();
        m7_tlbi_vmalle1is();
        m7_dsb_ish();
    }
    m7_barrier(ncpus);
}

static void test_ab(uint32_t cpu, uint32_t ncpus, uint64_t base)
{
    if (cpu == 0) {
        pte_set(TEST_VA, (uint64_t)page_a | RW_FLAGS);
        m7_dsb_ish();
        m7_tlbi_vaae1is(TEST_VA);
        m7_dsb_ish();
    }
    m7_barrier(ncpus);
    for (uint64_t r = 0; r < TLBI_R_AB; r++) {
        uint64_t cur = (r & 1) ? MARK_B : MARK_A;
        uint64_t next = (r & 1) ? MARK_A : MARK_B;
        uint64_t nxt_pa = (r & 1) ? (uint64_t)page_a : (uint64_t)page_b;
        if (read_va(TEST_VA) != cur) {
            m7_fail_at("ab prime", read_va(TEST_VA), cur, 61);
        }
        m7_barrier(ncpus);
        if (cpu == 0) {
            remap_va(cpu, TEST_VA, nxt_pa | RW_FLAGS);
            publish(base + r + 1);
        } else {
            wait_round(base + r + 1);
            uint64_t got = read_va(TEST_VA);
            if (got != next) {
                m7_fail_at("ab stale translation", got, next, 62);
            }
        }
        m7_barrier(ncpus);
    }
}

static void test_ro(uint32_t cpu, uint32_t ncpus, uint64_t base)
{
    for (uint64_t r = 0; r < TLBI_R_RO; r++) {
        if (cpu == 0) {
            remap_va(cpu, TEST_VA, (uint64_t)page_a | RW_FLAGS);
        }
        m7_barrier(ncpus);
        if (read_va(TEST_VA) != MARK_A) {
            m7_fail_at("ro prime", read_va(TEST_VA), MARK_A, 63);
        }
        m7_barrier(ncpus);
        if (cpu == 0) {
            remap_va(cpu, TEST_VA, (uint64_t)page_a | RO_FLAGS);
            publish(base + r + 1);
        } else {
            wait_round(base + r + 1);
            uint64_t before = m7_abort_count[cpu];
            abort_arm(cpu);
            *(volatile uint64_t *)TEST_VA = 0xDEADBEEFUL;
            abort_disarm(cpu);
            if (m7_abort_count[cpu] != before + 1 || m7_abort_far[cpu] != TEST_VA) {
                m7_fail_at("ro write did not abort", m7_abort_count[cpu] - before, m7_abort_far[cpu], 64);
            }
            if (page_a[0] != MARK_A) {
                m7_fail_at("ro page changed", page_a[0], MARK_A, 65);
            }
        }
        m7_barrier(ncpus);
    }
}

static void test_invalid(uint32_t cpu, uint32_t ncpus, uint64_t base)
{
    for (uint64_t r = 0; r < TLBI_R_INV; r++) {
        if (cpu == 0) {
            remap_va(cpu, TEST_VA, (uint64_t)page_a | RW_FLAGS);
        }
        m7_barrier(ncpus);
        if (read_va(TEST_VA) != MARK_A) {
            m7_fail_at("invalid prime", read_va(TEST_VA), MARK_A, 66);
        }
        m7_barrier(ncpus);
        if (cpu == 0) {
            remap_va(cpu, TEST_VA, 0);
            publish(base + r + 1);
        } else {
            wait_round(base + r + 1);
            uint64_t before = m7_abort_count[cpu];
            abort_arm(cpu);
            volatile uint64_t v = 0;
            v = read_va(TEST_VA);
            (void)v;
            abort_disarm(cpu);
            if (m7_abort_count[cpu] != before + 1 || m7_abort_far[cpu] != TEST_VA) {
                m7_fail_at("invalid read did not abort", m7_abort_count[cpu] - before, m7_abort_far[cpu], 67);
            }
        }
        m7_barrier(ncpus);
    }
}

static void test_shoot_all(uint32_t cpu, uint32_t ncpus)
{
    uint64_t va = cpu_va(cpu, 0);
    if (cpu == 0) {
        for (uint32_t c = 0; c < ncpus; c++) {
            pte_set(cpu_va(c, 0), (uint64_t)ov_old[c][0] | RW_FLAGS);
        }
        m7_dsb_ish();
        m7_tlbi_vmalle1is();
        m7_dsb_ish();
    }
    m7_barrier(ncpus);
    for (uint64_t r = 0; r < TLBI_R_ALL; r++) {
        uint64_t cur = (r & 1) ? MARK_NEW(cpu, 0) : MARK_OLD(cpu, 0);
        uint64_t next = (r & 1) ? MARK_OLD(cpu, 0) : MARK_NEW(cpu, 0);
        uint64_t next_pa = (r & 1) ? (uint64_t)ov_old[cpu][0] : (uint64_t)ov_new[cpu][0];
        if (read_va(va) != cur) {
            m7_fail_at("shoot_all prime", read_va(va), cur, 68);
        }
        m7_barrier(ncpus);
        remap_va(cpu, va, next_pa | RW_FLAGS);
        uint64_t got = read_va(va);
        if (got != next) {
            m7_fail_at("shoot_all stale", got, next, 69);
        }
        m7_barrier(ncpus);
    }
}

static void test_overflow(uint32_t cpu, uint32_t ncpus, uint64_t base)
{
    /* Start with every CPU's 24 pages mapped to the old frames. */
    if (cpu == 0) {
        for (uint32_t c = 0; c < ncpus; c++) {
            for (unsigned p = 0; p < OVERFLOW_PAGES; p++) {
                pte_set(cpu_va(c, p), (uint64_t)ov_old[c][p] | RW_FLAGS);
            }
        }
        m7_dsb_ish();
        m7_tlbi_vmalle1is();
        m7_dsb_ish();
    }
    m7_barrier(ncpus);

    for (uint64_t r = 0; r < TLBI_R_OVF; r++) {
        int to_new = (r & 1) == 0;
        /* Prime every CPU's TLB with all 24 pages of every CPU. */
        for (uint32_t c = 0; c < ncpus; c++) {
            for (unsigned p = 0; p < OVERFLOW_PAGES; p++) {
                uint64_t want = to_new ? MARK_OLD(c, p) : MARK_NEW(c, p);
                uint64_t got = read_va(cpu_va(c, p));
                if (got != want) {
                    m7_fail_at("overflow prime", got, want, 70);
                }
            }
        }
        m7_barrier(ncpus);

        /* Clear the PTEs, issue 24 TLBIs before a single DSB, then install the new ones. */
        for (unsigned p = 0; p < OVERFLOW_PAGES; p++) {
            pte_set(cpu_va(cpu, p), 0);
        }
        m7_dsb_ish();
        for (unsigned p = 0; p < OVERFLOW_PAGES; p++) {
            m7_tlbi_vaae1is(cpu_va(cpu, p));
        }
        m7_dsb_ish();
        for (unsigned p = 0; p < OVERFLOW_PAGES; p++) {
            uint64_t pa = to_new ? (uint64_t)ov_new[cpu][p] : (uint64_t)ov_old[cpu][p];
            pte_set(cpu_va(cpu, p), pa | RW_FLAGS);
        }
        m7_dsb_ish();
        m7_barrier(ncpus);
        if (cpu == 0) {
            publish(base + r + 1);
        } else {
            wait_round(base + r + 1);
        }
        /* CPU 0 publishes after the barrier; make everyone wait for the round too. */
        if (cpu == 0) {
            wait_round(base + r + 1);
        }
        for (uint32_t c = 0; c < ncpus; c++) {
            for (unsigned p = 0; p < OVERFLOW_PAGES; p++) {
                uint64_t want = to_new ? MARK_NEW(c, p) : MARK_OLD(c, p);
                uint64_t got = read_va(cpu_va(c, p));
                if (got != want) {
                    m7_fail_at("overflow stale", got, want, 71);
                }
            }
        }
        m7_barrier(ncpus);
    }
}

static void test_asid(uint32_t cpu, uint32_t ncpus, uint64_t base)
{
    if (cpu == 0) {
        pte_set(ASID_VA, (uint64_t)page_a | NG_RW_FLAGS);
        m7_dsb_ish();
        m7_tlbi_vmalle1is();
        m7_dsb_ish();
    }
    m7_barrier(ncpus);
    for (uint64_t r = 0; r < TLBI_R_ASID; r++) {
        uint64_t cur = (r & 1) ? MARK_B : MARK_A;
        uint64_t next = (r & 1) ? MARK_A : MARK_B;
        if (read_va(ASID_VA) != cur) {
            m7_fail_at("asid prime", read_va(ASID_VA), cur, 72);
        }
        m7_barrier(ncpus);
        if (cpu == 0) {
            pte_set(ASID_VA, 0);
            m7_dsb_ish();
            m7_tlbi_aside1is(1);
            m7_dsb_ish();
            uint64_t pa = (r & 1) ? (uint64_t)page_a : (uint64_t)page_b;
            pte_set(ASID_VA, pa | NG_RW_FLAGS);
            m7_dsb_ish();
            publish(base + r + 1);
        } else {
            wait_round(base + r + 1);
            uint64_t got = read_va(ASID_VA);
            if (got != next) {
                m7_fail_at("asid stale", got, next, 73);
            }
        }
        m7_barrier(ncpus);
    }
}

static void test_vmall(uint32_t cpu, uint32_t ncpus, uint64_t base)
{
    if (cpu == 0) {
        for (unsigned i = 0; i < 8; i++) {
            pte_set(vmall_va(i), (uint64_t)page_a | RW_FLAGS);
        }
        m7_dsb_ish();
        m7_tlbi_vmalle1is();
        m7_dsb_ish();
    }
    m7_barrier(ncpus);
    for (uint64_t r = 0; r < TLBI_R_VMALL; r++) {
        uint64_t cur = (r & 1) ? MARK_B : MARK_A;
        uint64_t next = (r & 1) ? MARK_A : MARK_B;
        for (unsigned i = 0; i < 8; i++) {
            if (read_va(vmall_va(i)) != cur) {
                m7_fail_at("vmall prime", read_va(vmall_va(i)), cur, 74);
            }
        }
        m7_barrier(ncpus);
        if (cpu == 0) {
            uint64_t pa = (r & 1) ? (uint64_t)page_a : (uint64_t)page_b;
            for (unsigned i = 0; i < 8; i++) {
                pte_set(vmall_va(i), 0);
            }
            m7_dsb_ish();
            m7_tlbi_vmalle1is();
            m7_dsb_ish();
            for (unsigned i = 0; i < 8; i++) {
                pte_set(vmall_va(i), pa | RW_FLAGS);
            }
            m7_dsb_ish();
            publish(base + r + 1);
        } else {
            wait_round(base + r + 1);
            for (unsigned i = 0; i < 8; i++) {
                uint64_t got = read_va(vmall_va(i));
                if (got != next) {
                    m7_fail_at("vmall stale", got, next, 75);
                }
            }
        }
        m7_barrier(ncpus);
    }
}

static void run_tests(uint32_t cpu, uint32_t ncpus)
{
    uint64_t base = m7_ldar(&g_round);
    /* Use a monotonic round number across the whole test. */
    test_ab(cpu, ncpus, base);
    base += TLBI_R_AB;
    test_ro(cpu, ncpus, base);
    base += TLBI_R_RO;
    test_invalid(cpu, ncpus, base);
    base += TLBI_R_INV;
    base = m7_ldar(&g_round);
    test_shoot_all(cpu, ncpus);
    m7_barrier(ncpus);
    base = m7_ldar(&g_round) + 1;
    test_overflow(cpu, ncpus, base);
    base = m7_ldar(&g_round) + 1;
    test_asid(cpu, ncpus, base);
    base = m7_ldar(&g_round) + 1;
    test_vmall(cpu, ncpus, base);
    reset_all_tlb(cpu, ncpus);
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
    for (uint32_t c = 0; c < ncpus; c++) {
        for (unsigned p = 0; p < OVERFLOW_PAGES; p++) {
            ov_old[c][p][0] = MARK_OLD(c, p);
            ov_new[c][p][0] = MARK_NEW(c, p);
        }
    }
    m7_map_high_4k(TEST_VA, (uint64_t)page_a, RW_FLAGS);
    m7_map_high_4k(ASID_VA, (uint64_t)page_a, NG_RW_FLAGS);
    for (unsigned i = 0; i < 8; i++) {
        m7_map_high_4k(vmall_va(i), (uint64_t)page_a, RW_FLAGS);
    }
    for (uint32_t c = 0; c < ncpus; c++) {
        for (unsigned p = 0; p < OVERFLOW_PAGES; p++) {
            m7_map_high_4k(cpu_va(c, p), (uint64_t)ov_old[c][p], RW_FLAGS);
        }
    }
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
    m7_puts("TLB_SHOOTDOWN_PASS\n");
    m7_hvc_result(0, 0, 0);
}
