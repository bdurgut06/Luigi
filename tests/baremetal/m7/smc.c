/* M7 self-modifying code: one CPU rewrites a function with DC CVAU / IC IVAU, others call it after an ISB.
 * The caller and the function are in the same page and in different pages.
 * SPDX-License-Identifier: GPL-2.0-only */
#include "m7_common.h"

#define MOV_X0(n) (0xD2800000U | (((uint32_t)(n)) << 5))
#define RET 0xD65F03C0U
#define STP_X29_X30_M16 0xA9BF7BFDU
#define LDP_X29_X30_P16 0xA8C17BFDU
#define BL_TO_SAME 0x9400003FU      /* from offset 4 to offset 0x100 */
#define BL_TO_OTHER 0x9400043FU     /* from page 1 + 4 to page 2 + 0x100 */

#ifdef M7_REDUCED
#define SMC_ROUNDS 20UL
#else
#define SMC_ROUNDS 500UL
#endif

#define CALLEE_OFF 0x40

static uint32_t code_pages[3][1024] __attribute__((aligned(4096)));
static volatile uint64_t g_round __attribute__((aligned(64)));

static inline void put32(uint32_t *p, uint32_t v)
{
    *(volatile uint32_t *)p = v;
}

static uint64_t call_fn(uint64_t addr)
{
    register uint64_t x0 __asm__("x0") = 0;
    __asm__ volatile("blr %1" : "+r"(x0) : "r"(addr) : "x30", "memory");
    return x0;
}

static void init_code(uint32_t version)
{
    code_pages[0][0] = STP_X29_X30_M16;
    code_pages[0][1] = BL_TO_SAME;
    code_pages[0][2] = LDP_X29_X30_P16;
    code_pages[0][3] = RET;
    code_pages[0][CALLEE_OFF] = MOV_X0(version);
    code_pages[0][CALLEE_OFF + 1] = RET;

    code_pages[1][0] = STP_X29_X30_M16;
    code_pages[1][1] = BL_TO_OTHER;
    code_pages[1][2] = LDP_X29_X30_P16;
    code_pages[1][3] = RET;
    code_pages[2][CALLEE_OFF] = MOV_X0(version);
    code_pages[2][CALLEE_OFF + 1] = RET;
    m7_sync_icache((uint64_t)&code_pages[0][0], 16);
    m7_sync_icache((uint64_t)&code_pages[0][CALLEE_OFF], 8);
    m7_sync_icache((uint64_t)&code_pages[1][0], 16);
    m7_sync_icache((uint64_t)&code_pages[2][CALLEE_OFF], 8);
}

static void run_rounds(uint32_t cpu, uint32_t ncpus)
{
    uint64_t base = m7_ldar(&g_round);
    m7_barrier(ncpus);
    for (uint64_t r = 0; r < SMC_ROUNDS; r++) {
        uint32_t version = (r & 1) ? 1 : 2;
        if (cpu == 0) {
            put32(&code_pages[0][CALLEE_OFF], MOV_X0(version));
            put32(&code_pages[2][CALLEE_OFF], MOV_X0(version));
            m7_sync_icache((uint64_t)&code_pages[0][CALLEE_OFF], 8);
            m7_sync_icache((uint64_t)&code_pages[2][CALLEE_OFF], 8);
            m7_stlr(&g_round, base + r + 1);
        } else {
            while (m7_ldar(&g_round) < base + r + 1) {
            }
            m7_isb();
            uint64_t a = call_fn((uint64_t)&code_pages[0][0]);
            uint64_t b = call_fn((uint64_t)&code_pages[1][0]);
            if (a != version || b != version) {
                m7_puts("smc round=");
                m7_putu(r);
                m7_puts(" same=");
                m7_putu(a);
                m7_puts(" other=");
                m7_putu(b);
                m7_puts(" want=");
                m7_putu(version);
                m7_puts("\n");
                m7_fail_at("smc stale code", a, version, 90);
            }
        }
        m7_barrier(ncpus);
    }
}

void smp_secondary(uint32_t cpu, uint64_t context)
{
    (void)context;
    run_rounds(cpu, m7_cpu_count());
}

int main(void)
{
    uint32_t ncpus = m7_cpu_count();
    M7_CHECK_TRUE("cpu count", ncpus >= 2 && ncpus <= 8, 1);
    init_code(1);
    m7_dsb_sy();
    g_round = 0;
    for (uint32_t i = 1; i < ncpus; i++) {
        int64_t r = m7_psci_cpu_on(m7_mpidr_aff(i), (uint64_t)m7_secondary_entry, 0);
        M7_CHECK_EQ("cpu_on", (uint64_t)r, 0, 10 + i);
    }
    run_rounds(0, ncpus);
    m7_puts("SMC_PASS\n");
    m7_hvc_result(0, 0, 0);
}
