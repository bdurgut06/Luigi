/* M7 litmus tests for MP, SB, LB, IRIW, 2+2W and CoRR with and without barriers.
 * SPDX-License-Identifier: GPL-2.0-only */
#include "m7_common.h"

#ifdef M7_REDUCED
#define ROUNDS2 60UL
#define ROUNDS4 30UL
#else
#define ROUNDS2 4000UL
#define ROUNDS4 2000UL
#endif

static volatile uint64_t lit_x __attribute__((aligned(64)));
static volatile uint64_t lit_y __attribute__((aligned(64)));
static volatile uint64_t lit_out[8][4] __attribute__((aligned(64)));

static void reset_vars(void)
{
    m7_str(&lit_x, 0);
    m7_str(&lit_y, 0);
}

static void finish_case(const char *name, const char *tag, uint64_t allowed, uint64_t forbidden,
                        uint64_t other, int fail_forbidden)
{
    m7_puts(name);
    m7_puts(" ");
    m7_puts(tag);
    m7_puts(": allowed=");
    m7_putu(allowed);
    m7_puts(" forbidden=");
    m7_putu(forbidden);
    m7_puts(" other=");
    m7_putu(other);
    m7_puts("\n");
    if (fail_forbidden && forbidden != 0) {
        m7_fail_at("litmus forbidden outcome", forbidden, 0, 100);
    }
}

/* mode 0 = no barrier, mode 1 = DMB ISH, mode 2 = LDAR/STLR. */
static void litmus_mp(uint32_t my, uint32_t ncpus, int mode, const char *tag, int fail)
{
    uint64_t allowed = 0, forbidden = 0, other = 0;
    for (uint64_t r = 0; r < ROUNDS2; r++) {
        if (my == 0) {
            reset_vars();
        }
        m7_barrier(ncpus);
        if (my == 0) {
            if (mode == 2) {
                m7_stlr(&lit_x, 1);
                m7_stlr(&lit_y, 1);
            } else {
                m7_str(&lit_x, 1);
                if (mode == 1) {
                    m7_dmb_ish();
                }
                m7_str(&lit_y, 1);
            }
        } else if (my == 1) {
            uint64_t r1, r2;
            if (mode == 2) {
                r1 = m7_ldar(&lit_y);
                r2 = m7_ldar(&lit_x);
            } else {
                r1 = m7_ldr(&lit_y);
                if (mode == 1) {
                    m7_dmb_ish();
                }
                r2 = m7_ldr(&lit_x);
            }
            lit_out[1][0] = r1;
            lit_out[1][1] = r2;
        }
        m7_barrier(ncpus);
        if (my == 0) {
            uint64_t r1 = lit_out[1][0], r2 = lit_out[1][1];
            if (r1 == 1 && r2 == 0) {
                if (mode == 0) allowed++; else forbidden++;
            } else {
                other++;
            }
        }
    }
    if (my == 0) finish_case("MP", tag, allowed, forbidden, other, fail);
}

static void litmus_sb(uint32_t my, uint32_t ncpus, int mode, const char *tag, int fail)
{
    uint64_t allowed = 0, forbidden = 0, other = 0;
    for (uint64_t r = 0; r < ROUNDS2; r++) {
        if (my == 0) {
            reset_vars();
        }
        m7_barrier(ncpus);
        if (my == 0) {
            m7_str(&lit_x, 1);
            if (mode == 1) m7_dmb_ish();
            lit_out[0][0] = (mode == 2) ? 0 : m7_ldr(&lit_y);
            if (mode == 2) lit_out[0][0] = 0;
        } else if (my == 1) {
            m7_str(&lit_y, 1);
            if (mode == 1) m7_dmb_ish();
            lit_out[1][0] = m7_ldr(&lit_x);
        }
        m7_barrier(ncpus);
        if (my == 0) {
            uint64_t r1 = lit_out[0][0], r2 = lit_out[1][0];
            if (r1 == 0 && r2 == 0) {
                if (mode == 0) allowed++; else forbidden++;
            } else {
                other++;
            }
        }
    }
    if (my == 0) finish_case("SB", tag, allowed, forbidden, other, fail);
}

static void litmus_lb(uint32_t my, uint32_t ncpus, int mode, const char *tag, int fail)
{
    uint64_t allowed = 0, forbidden = 0, other = 0;
    for (uint64_t r = 0; r < ROUNDS2; r++) {
        if (my == 0) {
            reset_vars();
        }
        m7_barrier(ncpus);
        if (my == 0) {
            uint64_t r1;
            if (mode == 2) {
                r1 = m7_ldar(&lit_y);
                m7_stlr(&lit_x, 1);
            } else {
                r1 = m7_ldr(&lit_y);
                if (mode == 1) m7_dmb_ish();
                m7_str(&lit_x, 1);
            }
            lit_out[0][0] = r1;
        } else if (my == 1) {
            uint64_t r2;
            if (mode == 2) {
                r2 = m7_ldar(&lit_x);
                m7_stlr(&lit_y, 1);
            } else {
                r2 = m7_ldr(&lit_x);
                if (mode == 1) m7_dmb_ish();
                m7_str(&lit_y, 1);
            }
            lit_out[1][0] = r2;
        }
        m7_barrier(ncpus);
        if (my == 0) {
            uint64_t r1 = lit_out[0][0], r2 = lit_out[1][0];
            if (r1 == 1 && r2 == 1) {
                if (mode == 0) allowed++; else forbidden++;
            } else {
                other++;
            }
        }
    }
    if (my == 0) finish_case("LB", tag, allowed, forbidden, other, fail);
}

static void litmus_iriw(uint32_t my, uint32_t ncpus, int mode, const char *tag)
{
    uint64_t observed = 0, other = 0;
    for (uint64_t r = 0; r < ROUNDS4; r++) {
        if (my == 0) {
            reset_vars();
        }
        m7_barrier(ncpus);
        if (my == 0) {
            m7_str(&lit_x, 1);
        } else if (my == 1) {
            m7_str(&lit_y, 1);
        } else if (my == 2) {
            uint64_t a = m7_ldr(&lit_x);
            if (mode == 1) m7_dmb_ish();
            uint64_t b = m7_ldr(&lit_y);
            lit_out[2][0] = a;
            lit_out[2][1] = b;
        } else if (my == 3) {
            uint64_t a = m7_ldr(&lit_y);
            if (mode == 1) m7_dmb_ish();
            uint64_t b = m7_ldr(&lit_x);
            lit_out[3][0] = a;
            lit_out[3][1] = b;
        }
        m7_barrier(ncpus);
        if (my == 0) {
            uint64_t a = lit_out[2][0], b = lit_out[2][1];
            uint64_t c = lit_out[3][0], d = lit_out[3][1];
            if ((a == 1 && b == 0 && c == 1 && d == 0) || (a == 0 && b == 1 && c == 0 && d == 1)) {
                observed++;
            } else {
                other++;
            }
        }
    }
    if (my == 0) finish_case("IRIW", tag, observed, 0, other, 0);
}

static void litmus_22w(uint32_t my, uint32_t ncpus, int mode, const char *tag, int fail)
{
    uint64_t forbidden = 0, other = 0;
    for (uint64_t r = 0; r < ROUNDS4; r++) {
        if (my == 0) {
            reset_vars();
        }
        m7_barrier(ncpus);
        if (my == 0) {
            if (mode == 1) {
                m7_stlr(&lit_x, 1);
                m7_stlr(&lit_y, 2);
            } else {
                m7_str(&lit_x, 1);
                m7_str(&lit_y, 2);
            }
        } else if (my == 1) {
            if (mode == 1) {
                m7_stlr(&lit_y, 1);
                m7_stlr(&lit_x, 2);
            } else {
                m7_str(&lit_y, 1);
                m7_str(&lit_x, 2);
            }
        }
        m7_barrier(ncpus);
        if (my == 0) {
            uint64_t x = m7_ldr(&lit_x), y = m7_ldr(&lit_y);
            if (x == 1 && y == 1) {
                forbidden++;
            } else {
                other++;
            }
        }
    }
    if (my == 0) finish_case("2+2W", tag, 0, forbidden, other, fail);
}

static void litmus_corr(uint32_t my, uint32_t ncpus, int mode, const char *tag, int fail)
{
    uint64_t forbidden = 0, other = 0;
    for (uint64_t r = 0; r < ROUNDS2; r++) {
        if (my == 0) {
            reset_vars();
        }
        m7_barrier(ncpus);
        if (my == 0) {
            m7_str(&lit_x, 1);
        } else if (my == 1) {
            uint64_t r1, r2;
            if (mode == 1) {
                r1 = m7_ldar(&lit_x);
                m7_dmb_ish();
                r2 = m7_ldar(&lit_x);
            } else {
                r1 = m7_ldr(&lit_x);
                r2 = m7_ldr(&lit_x);
            }
            lit_out[1][0] = r1;
            lit_out[1][1] = r2;
        }
        m7_barrier(ncpus);
        if (my == 0) {
            uint64_t r1 = lit_out[1][0], r2 = lit_out[1][1];
            if (r1 == 1 && r2 == 0) {
                forbidden++;
            } else {
                other++;
            }
        }
    }
    if (my == 0) finish_case("CoRR", tag, 0, forbidden, other, fail);
}

void smp_secondary(uint32_t cpu, uint64_t context)
{
    (void)context;
    uint32_t ncpus = m7_cpu_count();
    litmus_mp(cpu, ncpus, 0, "nobar", 0);
    litmus_mp(cpu, ncpus, 1, "dmb", 1);
    litmus_mp(cpu, ncpus, 2, "ldar/stlr", 1);
    litmus_sb(cpu, ncpus, 0, "nobar", 0);
    litmus_sb(cpu, ncpus, 1, "dmb", 1);
    litmus_lb(cpu, ncpus, 0, "nobar", 0);
    litmus_lb(cpu, ncpus, 1, "dmb", 1);
    litmus_lb(cpu, ncpus, 2, "ldar/stlr", 1);
    if (ncpus >= 4) {
        litmus_iriw(cpu, ncpus, 0, "nobar");
        litmus_iriw(cpu, ncpus, 1, "dmb");
        litmus_22w(cpu, ncpus, 0, "nobar", 0);
        litmus_22w(cpu, ncpus, 1, "stlr", 1);
        litmus_corr(cpu, ncpus, 0, "nobar", 1);
        litmus_corr(cpu, ncpus, 1, "dmb", 1);
    } else if (cpu == 0) {
        m7_puts("litmus 4-cpu cases skipped at cpu count ");
        m7_putu(ncpus);
        m7_puts("\n");
    }
}

int main(void)
{
    uint32_t ncpus = m7_cpu_count();
    M7_CHECK_TRUE("cpu count", ncpus >= 2 && ncpus <= 8, 1);
    for (uint32_t i = 1; i < ncpus; i++) {
        int64_t r = m7_psci_cpu_on(m7_mpidr_aff(i), (uint64_t)m7_secondary_entry, 0);
        M7_CHECK_EQ("cpu_on", (uint64_t)r, 0, 10 + i);
    }
    /* CPU 0 runs the same sequence via a local role on the CPU id. */
    uint32_t cpu = m7_cpu_id();
    litmus_mp(cpu, ncpus, 0, "nobar", 0);
    litmus_mp(cpu, ncpus, 1, "dmb", 1);
    litmus_mp(cpu, ncpus, 2, "ldar/stlr", 1);
    litmus_sb(cpu, ncpus, 0, "nobar", 0);
    litmus_sb(cpu, ncpus, 1, "dmb", 1);
    litmus_lb(cpu, ncpus, 0, "nobar", 0);
    litmus_lb(cpu, ncpus, 1, "dmb", 1);
    litmus_lb(cpu, ncpus, 2, "ldar/stlr", 1);
    if (ncpus >= 4) {
        litmus_iriw(cpu, ncpus, 0, "nobar");
        litmus_iriw(cpu, ncpus, 1, "dmb");
        litmus_22w(cpu, ncpus, 0, "nobar", 0);
        litmus_22w(cpu, ncpus, 1, "stlr", 1);
        litmus_corr(cpu, ncpus, 0, "nobar", 1);
        litmus_corr(cpu, ncpus, 1, "dmb", 1);
    } else {
        m7_puts("litmus 4-cpu cases skipped at cpu count ");
        m7_putu(ncpus);
        m7_puts("\n");
    }
    m7_puts("LITMUS_PASS\n");
    m7_hvc_result(0, 0, 0);
}
