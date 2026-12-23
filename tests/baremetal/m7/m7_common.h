/* Shared helpers for the M7 SMP bare-metal kernels.
 * SPDX-License-Identifier: GPL-2.0-only */
#ifndef LUIGI_M7_COMMON_H
#define LUIGI_M7_COMMON_H

#include <stdint.h>

#define M7_PL011_PA      0x09000000UL
#define M7_GIC_RAISE_PA  0x08000000UL
#define M7_GIC_LOWER_PA  0x08001000UL
#define M7_HIGH_BASE     0xFFFF000000000000UL
#define M7_CFG_PA        0x4FF00000UL

#define read_sysreg(reg) ({ \
    uint64_t _v; \
    __asm__ volatile("mrs %0, " reg : "=r"(_v)); \
    _v; \
})

#define write_sysreg(reg, val) do { \
    uint64_t _v = (uint64_t)(val); \
    __asm__ volatile("msr " reg ", %0" :: "r"(_v) : "memory"); \
} while (0)

#define M7_PT_VALID      (1UL << 0)
#define M7_PT_TABLE      (1UL << 1)
#define M7_PT_PAGE       (3UL << 0)
#define M7_PT_BLOCK      (1UL << 0)
#define M7_PT_AF         (1UL << 10)
#define M7_PT_SH_INNER   (3UL << 8)
#define M7_PT_NG         (1UL << 11)
#define M7_PT_ATTR(idx)  (((uint64_t)(idx)) << 2)
#define M7_PT_AP_EL1_RW  (0UL << 6)
#define M7_PT_AP_EL1_RO  (2UL << 6)
#define M7_PT_AP_ALL_RW  (1UL << 6)
#define M7_PT_AP_ALL_RO  (3UL << 6)
#define M7_PT_PXN        (1UL << 53)
#define M7_PT_UXN        (1UL << 54)
#define M7_DESC_PA_MASK  0x0000FFFFFFFFF000UL

#define M7_NORMAL        (M7_PT_AF | M7_PT_SH_INNER | M7_PT_ATTR(0))
#define M7_KERNEL_RW     (M7_NORMAL | M7_PT_AP_EL1_RW)
#define M7_KERNEL_RO     (M7_NORMAL | M7_PT_AP_EL1_RO)
#define M7_DEVICE        (M7_PT_AF | M7_PT_ATTR(1) | M7_PT_AP_EL1_RW)

static inline void m7_dsb_ish(void) { __asm__ volatile("dsb ish" ::: "memory"); }
static inline void m7_dsb_sy(void) { __asm__ volatile("dsb sy" ::: "memory"); }
static inline void m7_isb(void) { __asm__ volatile("isb" ::: "memory"); }
static inline void m7_dmb_ish(void) { __asm__ volatile("dmb ish" ::: "memory"); }
static inline void m7_wfe(void) { __asm__ volatile("wfe" ::: "memory"); }
static inline void m7_sev(void) { __asm__ volatile("sev" ::: "memory"); }

static inline uint64_t m7_ldar(volatile uint64_t *p)
{
    uint64_t v;
    __asm__ volatile("ldar %0, [%1]" : "=r"(v) : "r"(p) : "memory");
    return v;
}

static inline void m7_stlr(volatile uint64_t *p, uint64_t v)
{
    __asm__ volatile("stlr %0, [%1]" :: "r"(v), "r"(p) : "memory");
}

static inline uint64_t m7_ldr(volatile uint64_t *p)
{
    uint64_t v;
    __asm__ volatile("ldr %0, [%1]" : "=r"(v) : "r"(p) : "memory");
    return v;
}

static inline void m7_str(volatile uint64_t *p, uint64_t v)
{
    __asm__ volatile("str %0, [%1]" :: "r"(v), "r"(p) : "memory");
}

static inline uint64_t m7_mpidr_aff(uint32_t cpu)
{
    return (uint64_t)(cpu & 7U) | (((uint64_t)cpu >> 3) << 8);
}

static inline uint64_t m7_mpidr_expected(uint32_t cpu)
{
    return 0x80000000UL | m7_mpidr_aff(cpu);
}

static inline uint32_t m7_cpu_id(void)
{
    uint64_t m = read_sysreg("mpidr_el1");
    return (uint32_t)((m & 7U) | (((m >> 8) & 0xFFU) << 3));
}

static inline uint32_t m7_cpu_count(void)
{
#ifdef M7_QEMU
#ifdef M7_QEMU_CPUS
    return M7_QEMU_CPUS;
#else
    return 8;
#endif
#else
    return (uint32_t)*(volatile uint64_t *)M7_CFG_PA;
#endif
}

static inline void m7_putc(char c)
{
    *(volatile uint32_t *)M7_PL011_PA = (uint32_t)(uint8_t)c;
}

static inline void m7_puts(const char *s)
{
    while (*s) {
        m7_putc(*s++);
    }
}

static inline void m7_puthex(uint64_t v)
{
    static const char hex[] = "0123456789abcdef";
    m7_puts("0x");
    for (int i = 60; i >= 0; i -= 4) {
        m7_putc(hex[(v >> i) & 0xF]);
    }
}

static inline void m7_putu(uint64_t v)
{
    char buf[24];
    int n = 0;
    if (v == 0) {
        m7_putc('0');
        return;
    }
    while (v > 0 && n < (int)sizeof(buf)) {
        buf[n++] = (char)('0' + v % 10);
        v /= 10;
    }
    while (n > 0) {
        m7_putc(buf[--n]);
    }
}

__attribute__((noreturn)) static inline void m7_hvc_result(uint64_t code, uint64_t a, uint64_t b)
{
    register uint64_t x0 __asm__("x0") = code;
    register uint64_t x1 __asm__("x1") = a;
    register uint64_t x2 __asm__("x2") = b;
    __asm__ volatile("hvc #1" :: "r"(x0), "r"(x1), "r"(x2) : "memory");
#ifdef M7_QEMU
    register uint64_t s0 __asm__("x0") = 0x84000008UL;
    __asm__ volatile("hvc #0" :: "r"(s0) : "memory");
#endif
    for (;;) {}
}

__attribute__((noreturn)) static inline void m7_fail_at(const char *msg, uint64_t got, uint64_t want,
                                                       uint64_t code)
{
    m7_puts("FAIL: ");
    m7_puts(msg);
    m7_puts(" got=");
    m7_puthex(got);
    m7_puts(" want=");
    m7_puthex(want);
    m7_puts("\n");
    m7_hvc_result(code, got, want);
}

#define M7_CHECK_EQ(msg, got, want, code) do { \
    uint64_t _g = (uint64_t)(got); \
    uint64_t _w = (uint64_t)(want); \
    if (_g != _w) m7_fail_at((msg), _g, _w, (code)); \
} while (0)

#define M7_CHECK_TRUE(msg, cond, code) do { \
    if (!(cond)) m7_fail_at((msg), 0, 1, (code)); \
} while (0)

static inline int64_t m7_psci_cpu_on_id(uint64_t fid, uint64_t mpidr, uint64_t entry, uint64_t ctx)
{
    register uint64_t x0 __asm__("x0") = fid;
    register uint64_t x1 __asm__("x1") = mpidr;
    register uint64_t x2 __asm__("x2") = entry;
    register uint64_t x3 __asm__("x3") = ctx;
    __asm__ volatile("hvc #0" : "+r"(x0) : "r"(x1), "r"(x2), "r"(x3) : "memory");
    return (int64_t)x0;
}

static inline int64_t m7_psci_cpu_on(uint64_t mpidr, uint64_t entry, uint64_t ctx)
{
    return m7_psci_cpu_on_id(0xC4000003UL, mpidr, entry, ctx);
}

static inline int64_t m7_psci_cpu_on32(uint64_t mpidr, uint64_t entry, uint64_t ctx)
{
    return m7_psci_cpu_on_id(0x84000003UL, mpidr, entry, ctx);
}

static inline int64_t m7_psci_affinity_info_id(uint64_t fid, uint64_t mpidr, uint64_t level)
{
    register uint64_t x0 __asm__("x0") = fid;
    register uint64_t x1 __asm__("x1") = mpidr;
    register uint64_t x2 __asm__("x2") = level;
    __asm__ volatile("hvc #0" : "+r"(x0) : "r"(x1), "r"(x2) : "memory");
    return (int64_t)x0;
}

static inline int64_t m7_psci_affinity_info(uint64_t mpidr, uint64_t level)
{
    return m7_psci_affinity_info_id(0xC4000004UL, mpidr, level);
}

static inline int64_t m7_psci_affinity_info32(uint64_t mpidr, uint64_t level)
{
    return m7_psci_affinity_info_id(0x84000004UL, mpidr, level);
}

__attribute__((noreturn)) static inline void m7_psci_cpu_off(void)
{
    register uint64_t x0 __asm__("x0") = 0x84000002UL;
    __asm__ volatile("hvc #0" : "+r"(x0) :: "memory");
    for (;;) {}
}

__attribute__((noreturn)) static inline void m7_psci_system_off(void)
{
    register uint64_t x0 __asm__("x0") = 0x84000008UL;
    __asm__ volatile("hvc #0" : "+r"(x0) :: "memory");
    for (;;) {}
}

static inline void m7_irq_enable(void) { __asm__ volatile("msr daifclr, #2" ::: "memory"); }
static inline void m7_irq_disable(void) { __asm__ volatile("msr daifset, #2" ::: "memory"); }

extern volatile uint32_t m7_ipi_count[8];
extern volatile uint32_t m7_abort_mode[8];
extern volatile uint64_t m7_abort_count[8];
extern volatile uint64_t m7_abort_far[8];
extern volatile uint64_t m7_abort_esr[8];

extern void m7_secondary_entry(void);
extern void m7_primary_boot(void);
extern void m7_secondary_boot(uint64_t context);
extern void m7_barrier(uint32_t ncpus);
extern void m7_irq_init(void);
extern void m7_irq_send(uint32_t cpu);
extern void m7_sync_icache(uint64_t va, uint64_t bytes);
extern void m7_tlbi_vaae1is(uint64_t va);
extern void m7_tlbi_vae1is(uint64_t va, uint64_t asid);
extern void m7_tlbi_aside1is(uint64_t asid);
extern void m7_tlbi_vmalle1is(void);

extern uint64_t *m7_alloc_pt_page(void);
extern uint64_t *m7_map_high_4k(uint64_t va, uint64_t pa, uint64_t flags);
extern uint64_t *m7_pte_high(uint64_t va);

/* Each kernel implements this for secondary CPUs (and main() for CPU 0). */
extern void smp_secondary(uint32_t cpu, uint64_t context);

#endif
