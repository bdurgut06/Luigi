/* M7 SMP atomics, LSE operations on all sizes and neighbouring bytes, and spinlocks.
 * SPDX-License-Identifier: GPL-2.0-only */
#include "m7_common.h"

#ifdef M7_REDUCED
#define ITERS_LL 100UL
#define ITERS_PAIR 50UL
#define ITERS_CAS 50UL
#define ITERS_LOCK 50UL
#else
#define ITERS_LL 20000UL
#define ITERS_PAIR 10000UL
#define ITERS_CAS 10000UL
#define ITERS_LOCK 10000UL
#endif

static inline uint64_t fetch_add64(volatile uint64_t *p)
{
    uint64_t old;
    __asm__ volatile("ldaddal %1, %0, [%2]" : "=&r"(old) : "r"(1UL), "r"(p) : "memory");
    return old;
}

static inline void inc_llsc(volatile uint64_t *p, int acquire)
{
    uint64_t old, newv;
    uint32_t st;
    do {
        if (acquire) {
            __asm__ volatile("ldaxr %0, [%1]" : "=&r"(old) : "r"(p) : "memory");
        } else {
            __asm__ volatile("ldxr %0, [%1]" : "=&r"(old) : "r"(p) : "memory");
        }
        newv = old + 1;
        if (acquire) {
            __asm__ volatile("stlxr %w0, %1, [%2]" : "=&r"(st) : "r"(newv), "r"(p) : "memory");
        } else {
            __asm__ volatile("stxr %w0, %1, [%2]" : "=&r"(st) : "r"(newv), "r"(p) : "memory");
        }
    } while (st != 0);
}

static inline void inc_ldxp_pair(volatile uint64_t *p)
{
    register uint64_t r0 __asm__("x0");
    register uint64_t r1 __asm__("x1");
    register uint32_t st __asm__("w2");
    do {
        __asm__ volatile(
            "ldaxp %0, %1, [%3]\n"
            "add %0, %0, #1\n"
            "add %1, %1, #1\n"
            "stlxp %w2, %0, %1, [%3]\n"
            : "=&r"(r0), "=&r"(r1), "=&r"(st)
            : "r"(p)
            : "memory");
    } while (st != 0);
}

#define DEF_LSE_32(name, op) \
static inline uint8_t name##_b(volatile void *p, uint8_t v) { \
    uint32_t o; \
    __asm__ volatile(op "b %w1, %w0, [%2]" : "=&r"(o) : "r"((uint32_t)v), "r"(p) : "memory"); \
    return (uint8_t)o; \
} \
static inline uint16_t name##_h(volatile void *p, uint16_t v) { \
    uint32_t o; \
    __asm__ volatile(op "h %w1, %w0, [%2]" : "=&r"(o) : "r"((uint32_t)v), "r"(p) : "memory"); \
    return (uint16_t)o; \
} \
static inline uint32_t name##_w(volatile void *p, uint32_t v) { \
    uint32_t o; \
    __asm__ volatile(op " %w1, %w0, [%2]" : "=&r"(o) : "r"(v), "r"(p) : "memory"); \
    return o; \
}

#define DEF_LSE_64(name, op) \
static inline uint64_t name##_x(volatile void *p, uint64_t v) { \
    uint64_t o; \
    __asm__ volatile(op " %1, %0, [%2]" : "=&r"(o) : "r"(v), "r"(p) : "memory"); \
    return o; \
}

#define DEF_LSE(name, op) DEF_LSE_32(name, op) DEF_LSE_64(name, op)

DEF_LSE(a_ldadd, "ldadd")
DEF_LSE(a_ldset, "ldset")
DEF_LSE(a_ldclr, "ldclr")
DEF_LSE(a_ldeor, "ldeor")
DEF_LSE(a_ldumax, "ldumax")
DEF_LSE(a_swp, "swp")

static inline uint32_t cas_b(volatile void *p, uint32_t exp, uint32_t val)
{
    __asm__ volatile("casb %w0, %w1, [%2]" : "+r"(exp) : "r"(val), "r"(p) : "memory");
    return exp;
}

static inline uint32_t cas_h(volatile void *p, uint32_t exp, uint32_t val)
{
    __asm__ volatile("cash %w0, %w1, [%2]" : "+r"(exp) : "r"(val), "r"(p) : "memory");
    return exp;
}

static inline uint32_t cas_w(volatile void *p, uint32_t exp, uint32_t val)
{
    __asm__ volatile("cas %w0, %w1, [%2]" : "+r"(exp) : "r"(val), "r"(p) : "memory");
    return exp;
}

static inline uint64_t cas_x(volatile void *p, uint64_t exp, uint64_t val)
{
    __asm__ volatile("cas %0, %1, [%2]" : "+r"(exp) : "r"(val), "r"(p) : "memory");
    return exp;
}

static inline void casp_pair(volatile uint64_t *p, uint64_t *e0, uint64_t *e1, uint64_t n0, uint64_t n1)
{
    register uint64_t c0 __asm__("x0") = *e0;
    register uint64_t c1 __asm__("x1") = *e1;
    register uint64_t d0 __asm__("x2") = n0;
    register uint64_t d1 __asm__("x3") = n1;
    __asm__ volatile("casp %0, %1, %2, %3, [%4]"
        : "+r"(c0), "+r"(c1)
        : "r"(d0), "r"(d1), "r"(p)
        : "memory");
    *e0 = c0;
    *e1 = c1;
}

static uint64_t width_mask(int width)
{
    return width == 8 ? ~0UL : ((1UL << (width * 8)) - 1UL);
}

enum { OP_LDADD = 0, OP_LDSET, OP_LDCLR, OP_LDEOR, OP_LDUMAX, OP_SWP, OP_COUNT };

static uint64_t lse_call(int width, int op, volatile void *p, uint64_t v)
{
    switch (width) {
    case 1:
        switch (op) {
        case OP_LDADD: return a_ldadd_b(p, (uint8_t)v);
        case OP_LDSET: return a_ldset_b(p, (uint8_t)v);
        case OP_LDCLR: return a_ldclr_b(p, (uint8_t)v);
        case OP_LDEOR: return a_ldeor_b(p, (uint8_t)v);
        case OP_LDUMAX: return a_ldumax_b(p, (uint8_t)v);
        default: return a_swp_b(p, (uint8_t)v);
        }
    case 2:
        switch (op) {
        case OP_LDADD: return a_ldadd_h(p, (uint16_t)v);
        case OP_LDSET: return a_ldset_h(p, (uint16_t)v);
        case OP_LDCLR: return a_ldclr_h(p, (uint16_t)v);
        case OP_LDEOR: return a_ldeor_h(p, (uint16_t)v);
        case OP_LDUMAX: return a_ldumax_h(p, (uint16_t)v);
        default: return a_swp_h(p, (uint16_t)v);
        }
    case 4:
        switch (op) {
        case OP_LDADD: return a_ldadd_w(p, (uint32_t)v);
        case OP_LDSET: return a_ldset_w(p, (uint32_t)v);
        case OP_LDCLR: return a_ldclr_w(p, (uint32_t)v);
        case OP_LDEOR: return a_ldeor_w(p, (uint32_t)v);
        case OP_LDUMAX: return a_ldumax_w(p, (uint32_t)v);
        default: return a_swp_w(p, (uint32_t)v);
        }
    default:
        switch (op) {
        case OP_LDADD: return a_ldadd_x(p, v);
        case OP_LDSET: return a_ldset_x(p, v);
        case OP_LDCLR: return a_ldclr_x(p, v);
        case OP_LDEOR: return a_ldeor_x(p, v);
        case OP_LDUMAX: return a_ldumax_x(p, v);
        default: return a_swp_x(p, v);
        }
    }
}

static uint64_t lse_expected(int width, int op, uint64_t old, uint64_t v)
{
    uint64_t m = width_mask(width);
    old &= m;
    v &= m;
    switch (op) {
    case OP_LDADD: return (old + v) & m;
    case OP_LDSET: return old | v;
    case OP_LDCLR: return old & ~v & m;
    case OP_LDEOR: return old ^ v;
    case OP_LDUMAX: return old > v ? old : v;
    default: return v;
    }
}

/* Runs on CPU 0 before the other CPUs start. */
static void semantics_checks(void)
{
    volatile uint64_t slots[4] __attribute__((aligned(64)));
    for (int width = 1; width <= 8; width *= 2) {
        uint64_t m = width_mask(width);
        for (int op = 0; op < OP_COUNT; op++) {
            int max_off = 8 - width;
            int step = width;
            for (int off = 0; off <= max_off; off += step) {
                uint64_t initial = 0x1122334455667788UL;
                uint64_t v = (0x0F0F0F0F0F0F0F0FUL & m) | 1UL;
                uint64_t old = (initial >> (off * 8)) & m;
                uint64_t expect_val = lse_expected(width, op, old, v);
                uint64_t expected_word = initial;
                expected_word &= ~(m << (off * 8));
                expected_word |= (expect_val & m) << (off * 8);
                slots[0] = initial;
                volatile void *p = (volatile void *)((volatile uint8_t *)&slots[0] + off);
                uint64_t got_old = lse_call(width, op, p, v);
                uint64_t got_new = slots[0];
                if (got_old != old || got_new != expected_word) {
                    m7_puts("lse semantics width=");
                    m7_putu((uint64_t)width);
                    m7_puts(" op=");
                    m7_putu((uint64_t)op);
                    m7_puts(" off=");
                    m7_putu((uint64_t)off);
                    m7_puts(" got_old=");
                    m7_puthex(got_old);
                    m7_puts(" want_old=");
                    m7_puthex(old);
                    m7_puts(" got_new=");
                    m7_puthex(got_new);
                    m7_puts(" want_new=");
                    m7_puthex(expected_word);
                    m7_puts("\n");
                    m7_fail_at("lse semantics", got_new, expected_word, 5);
                }
            }
        }
    }
    /* CAS/CASP success and failure semantics. */
    volatile uint64_t word = 5;
    M7_CHECK_EQ("cas success old", cas_x(&word, 5, 7), 5, 6);
    M7_CHECK_EQ("cas success new", word, 7, 7);
    M7_CHECK_EQ("cas fail old", cas_x(&word, 5, 9), 7, 8);
    M7_CHECK_EQ("cas fail new", word, 7, 9);
    volatile uint32_t w32 = 0x11223344U;
    M7_CHECK_EQ("cas_w success old", cas_w(&w32, 0x11223344U, 0xAABBCCDD), 0x11223344U, 10);
    M7_CHECK_EQ("cas_w success new", w32, 0xAABBCCDD, 11);
    volatile uint64_t pair[2] __attribute__((aligned(16))) = { 10, 20 };
    uint64_t e0 = 10, e1 = 20;
    casp_pair(pair, &e0, &e1, 30, 40);
    M7_CHECK_EQ("casp success e0", e0, 10, 12);
    M7_CHECK_EQ("casp success e1", e1, 20, 13);
    M7_CHECK_EQ("casp new0", pair[0], 30, 14);
    M7_CHECK_EQ("casp new1", pair[1], 40, 15);
    e0 = 1;
    e1 = 40;
    casp_pair(pair, &e0, &e1, 50, 60);
    M7_CHECK_EQ("casp fail e0", e0, 30, 16);
    M7_CHECK_EQ("casp fail e1", e1, 40, 17);
    M7_CHECK_EQ("casp fail new0", pair[0], 30, 18);
    M7_CHECK_EQ("casp fail new1", pair[1], 40, 19);
}

static volatile uint64_t g_llsc __attribute__((aligned(64)));
static volatile uint64_t g_llxa __attribute__((aligned(64)));
static volatile uint64_t g_pair[2] __attribute__((aligned(64)));
static volatile uint64_t g_cas __attribute__((aligned(64)));
static volatile uint64_t g_casp[2] __attribute__((aligned(64)));
static volatile uint64_t g_swp_lock __attribute__((aligned(64)));
static volatile uint64_t g_swp_counter __attribute__((aligned(64)));
static volatile uint64_t g_lse_word __attribute__((aligned(64)));
static volatile uint64_t g_ticket_next __attribute__((aligned(64)));
static volatile uint64_t g_ticket_serving __attribute__((aligned(64)));
static volatile uint64_t g_ticket_count __attribute__((aligned(64)));
static volatile uint64_t g_qtail __attribute__((aligned(64)));
static volatile uint64_t g_queue_count __attribute__((aligned(64)));

struct qnode {
    volatile uint64_t locked;
    volatile uint64_t next;
} __attribute__((aligned(64)));

static struct qnode g_qnodes[8] __attribute__((aligned(64)));

static inline void inc_cas(volatile uint64_t *p)
{
    uint64_t old = m7_ldr(p);
    for (;;) {
        uint64_t got = cas_x(p, old, old + 1);
        if (got == old) {
            return;
        }
        old = got;
    }
}

static inline void inc_casp(volatile uint64_t *pair)
{
    volatile uint64_t *pp = pair;
    uint64_t e0 = m7_ldr(&pp[0]);
    uint64_t e1 = m7_ldr(&pp[1]);
    for (;;) {
        uint64_t c0 = e0, c1 = e1;
        casp_pair(pp, &c0, &c1, e0 + 1, e1 + 1);
        if (c0 == e0 && c1 == e1) {
            return;
        }
        e0 = c0;
        e1 = c1;
    }
}

static void swp_lock(volatile uint64_t *lock)
{
    while (a_swp_x(lock, 1) != 0) {
        m7_wfe();
    }
}

static void swp_unlock(volatile uint64_t *lock)
{
    m7_stlr(lock, 0);
    m7_sev();
}

static void ticket_lock(void)
{
    uint64_t t = fetch_add64(&g_ticket_next);
    while (m7_ldar(&g_ticket_serving) != t) {
        m7_wfe();
    }
}

static void ticket_unlock(void)
{
    uint64_t next = m7_ldar(&g_ticket_serving) + 1;
    m7_stlr(&g_ticket_serving, next);
    m7_sev();
}

static void queue_lock(uint32_t cpu)
{
    struct qnode *n = &g_qnodes[cpu];
    m7_stlr(&n->next, 0);
    m7_stlr(&n->locked, 1);
    struct qnode *prev = (struct qnode *)a_swp_x(&g_qtail, (uint64_t)n);
    if (prev == 0) {
        return;
    }
    m7_stlr(&prev->next, (uint64_t)n);
    while (m7_ldar(&n->locked) != 0) {
        m7_wfe();
    }
}

static void queue_unlock(uint32_t cpu)
{
    struct qnode *n = &g_qnodes[cpu];
    uint64_t nextp = m7_ldar(&n->next);
    if (nextp == 0) {
        uint64_t old = cas_x(&g_qtail, (uint64_t)n, 0);
        if (old == (uint64_t)n) {
            return;
        }
        while ((nextp = m7_ldar(&n->next)) == 0) {
        }
    }
    struct qnode *next = (struct qnode *)nextp;
    m7_stlr(&next->locked, 0);
    m7_sev();
}

/* Width/offset cases for contended LSE operations. */
struct lse_case {
    int width;
    int offset;
};

static const struct lse_case g_lse_cases[] = {
    {1, 0}, {1, 1}, {2, 0}, {2, 2}, {4, 0}, {4, 4}, {8, 0},
};

static void contended_lse(uint32_t cpu, uint32_t ncpus)
{
    for (unsigned c = 0; c < sizeof(g_lse_cases) / sizeof(g_lse_cases[0]); c++) {
        int width = g_lse_cases[c].width;
        int offset = g_lse_cases[c].offset;
        uint64_t m = width_mask(width);
        for (int op = 0; op < OP_COUNT; op++) {
            uint64_t field = m << (offset * 8);
            uint64_t sentinel = 0xAAAAAAAAAAAAAAAAUL;
            uint64_t reset = (op == OP_LDCLR) ? ((sentinel & ~field) | field) : (sentinel & ~field);
            uint64_t v = 1;
            uint64_t iters = 100;
            if (op == OP_LDADD) {
                iters = (width == 1) ? 4 : (width == 2 ? 500 : 2000);
                v = 1;
            } else if (op == OP_LDSET) {
                v = (1UL << (cpu & 7U)) & m;
            } else if (op == OP_LDCLR) {
                v = (1UL << (cpu & 7U)) & m;
            } else if (op == OP_LDEOR) {
                v = (1UL << (cpu & 7U)) & m;
                iters = 101;
            } else if (op == OP_LDUMAX) {
                v = ((uint64_t)(cpu + 1) * 17UL) & m;
            } else {
                v = 0x55UL ^ (cpu & 7U);
            }
            if (cpu == 0) {
                g_lse_word = reset;
            }
            m7_barrier(ncpus);
            volatile void *p = (volatile void *)((volatile uint8_t *)&g_lse_word + offset);
            if (op == OP_SWP) {
                /* SWP cannot accumulate; just exercise it concurrently on the same word. */
                for (uint64_t i = 0; i < iters; i++) {
                    lse_call(width, op, p, v);
                }
            } else {
                for (uint64_t i = 0; i < iters; i++) {
                    lse_call(width, op, p, v);
                }
            }
            m7_barrier(ncpus);
            if (cpu == 0) {
                uint64_t expected;
                if (op == OP_SWP) {
                    expected = 0; /* not checked; any of the written values is fine */
                } else {
                    uint64_t w = 0xAAAAAAAAAAAAAAAAUL;
                    uint64_t base = w & ~(m << (offset * 8));
                    uint64_t target;
                    if (op == OP_LDADD) {
                        target = (((uint64_t)ncpus * iters) & m);
                    } else if (op == OP_LDSET) {
                        target = 0;
                        for (uint32_t i = 0; i < ncpus; i++) target |= (1UL << (i & 7U)) & m;
                    } else if (op == OP_LDCLR) {
                        target = m;
                        for (uint32_t i = 0; i < ncpus; i++) target &= ~((1UL << (i & 7U)) & m);
                        target &= m;
                    } else if (op == OP_LDEOR) {
                        target = 0;
                        for (uint32_t i = 0; i < ncpus; i++) target |= (1UL << (i & 7U)) & m;
                    } else {
                        target = 0;
                        for (uint32_t i = 0; i < ncpus; i++) {
                            uint64_t vv = ((uint64_t)(i + 1) * 17UL) & m;
                            if (vv > target) target = vv;
                        }
                    }
                    expected = base | (target << (offset * 8));
                    if (g_lse_word != expected) {
                        m7_puts("lse contended width=");
                        m7_putu((uint64_t)width);
                        m7_puts(" op=");
                        m7_putu((uint64_t)op);
                        m7_puts(" off=");
                        m7_putu((uint64_t)offset);
                        m7_puts(" got=");
                        m7_puthex(g_lse_word);
                        m7_puts(" want=");
                        m7_puthex(expected);
                        m7_puts("\n");
                        m7_fail_at("lse contended", g_lse_word, expected, 30);
                    }
                }
            }
        }
    }
}

static void contended_suite(uint32_t cpu, uint32_t ncpus)
{
    if (cpu == 0) {
        g_llsc = 0;
        g_llxa = 0;
        g_pair[0] = 0;
        g_pair[1] = 0;
        g_cas = 0;
        g_casp[0] = 0;
        g_casp[1] = 0;
        g_swp_lock = 0;
        g_swp_counter = 0;
        g_ticket_next = 0;
        g_ticket_serving = 0;
        g_ticket_count = 0;
        g_qtail = 0;
        g_queue_count = 0;
    }
    m7_barrier(ncpus);

    for (uint64_t i = 0; i < ITERS_LL; i++) inc_llsc(&g_llsc, 0);
    for (uint64_t i = 0; i < ITERS_LL; i++) inc_llsc(&g_llxa, 1);
    for (uint64_t i = 0; i < ITERS_PAIR; i++) inc_ldxp_pair(&g_pair[0]);
    for (uint64_t i = 0; i < ITERS_CAS; i++) inc_cas(&g_cas);
    for (uint64_t i = 0; i < ITERS_CAS; i++) inc_casp(&g_casp[0]);
    for (uint64_t i = 0; i < ITERS_LOCK; i++) {
        swp_lock(&g_swp_lock);
        g_swp_counter++;
        swp_unlock(&g_swp_lock);
    }
    for (uint64_t i = 0; i < ITERS_LOCK; i++) {
        ticket_lock();
        g_ticket_count++;
        ticket_unlock();
    }
    for (uint64_t i = 0; i < ITERS_LOCK; i++) {
        queue_lock(cpu);
        g_queue_count++;
        queue_unlock(cpu);
    }
    m7_barrier(ncpus);
    if (cpu == 0) {
        M7_CHECK_EQ("ldxr/stxr total", g_llsc, (uint64_t)ncpus * ITERS_LL, 40);
        M7_CHECK_EQ("ldaxr/stlxr total", g_llxa, (uint64_t)ncpus * ITERS_LL, 41);
        M7_CHECK_EQ("ldxp/stxp total0", g_pair[0], (uint64_t)ncpus * ITERS_PAIR, 42);
        M7_CHECK_EQ("ldxp/stxp total1", g_pair[1], (uint64_t)ncpus * ITERS_PAIR, 43);
        M7_CHECK_EQ("cas total", g_cas, (uint64_t)ncpus * ITERS_CAS, 44);
        M7_CHECK_EQ("casp total0", g_casp[0], (uint64_t)ncpus * ITERS_CAS, 45);
        M7_CHECK_EQ("casp total1", g_casp[1], (uint64_t)ncpus * ITERS_CAS, 46);
        M7_CHECK_EQ("swp lock total", g_swp_counter, (uint64_t)ncpus * ITERS_LOCK, 47);
        M7_CHECK_EQ("ticket lock total", g_ticket_count, (uint64_t)ncpus * ITERS_LOCK, 48);
        M7_CHECK_EQ("queue lock total", g_queue_count, (uint64_t)ncpus * ITERS_LOCK, 49);
        M7_CHECK_EQ("swp lock free", g_swp_lock, 0, 50);
        M7_CHECK_EQ("queue tail free", g_qtail, 0, 51);
    }
    contended_lse(cpu, ncpus);
}

void smp_secondary(uint32_t cpu, uint64_t context)
{
    (void)context;
    contended_suite(cpu, m7_cpu_count());
}

int main(void)
{
    uint32_t ncpus = m7_cpu_count();
    M7_CHECK_TRUE("cpu count", ncpus >= 2 && ncpus <= 8, 1);
    semantics_checks();
    for (uint32_t i = 1; i < ncpus; i++) {
        int64_t r = m7_psci_cpu_on(m7_mpidr_aff(i), (uint64_t)m7_secondary_entry, 0);
        M7_CHECK_EQ("cpu_on", (uint64_t)r, 0, 10 + i);
    }
    contended_suite(0, ncpus);
    m7_puts("ATOMICS_PASS\n");
    m7_hvc_result(0, 0, 0);
}
