/* Common MMU, IPI, barrier and exception code for the M7 SMP kernels.
 * SPDX-License-Identifier: GPL-2.0-only */
#include "m7_common.h"

volatile uint32_t m7_ipi_count[8];
volatile uint32_t m7_abort_mode[8];
volatile uint64_t m7_abort_count[8];
volatile uint64_t m7_abort_far[8];
volatile uint64_t m7_abort_esr[8];

static uint64_t m7_l0[512] __attribute__((aligned(4096)));
static uint64_t m7_l1[512] __attribute__((aligned(4096)));
static uint64_t m7_high_l0[512] __attribute__((aligned(4096)));
static uint64_t m7_pt_pool[64][512] __attribute__((aligned(4096)));
static uint64_t m7_pt_used;

static volatile uint32_t m7_bar_count;
static volatile uint32_t m7_bar_gen;

uint64_t *m7_alloc_pt_page(void)
{
    uint64_t *p = m7_pt_pool[m7_pt_used % 64];
    m7_pt_used++;
    for (int i = 0; i < 512; i++) {
        p[i] = 0;
    }
    return p;
}

static uint64_t *l0_for(uint64_t va)
{
    return (va >> 63) ? m7_high_l0 : m7_l0;
}

uint64_t *m7_map_high_4k(uint64_t va, uint64_t pa, uint64_t flags)
{
    uint64_t *l0 = l0_for(va);
    uint64_t i0 = (va >> 39) & 0x1FF;
    uint64_t i1 = (va >> 30) & 0x1FF;
    uint64_t i2 = (va >> 21) & 0x1FF;
    uint64_t i3 = (va >> 12) & 0x1FF;
    if (!(l0[i0] & M7_PT_VALID)) {
        l0[i0] = (uint64_t)m7_alloc_pt_page() | M7_PT_TABLE | M7_PT_VALID;
    }
    uint64_t *l1 = (uint64_t *)(l0[i0] & M7_DESC_PA_MASK);
    if (!(l1[i1] & M7_PT_VALID)) {
        l1[i1] = (uint64_t)m7_alloc_pt_page() | M7_PT_TABLE | M7_PT_VALID;
    }
    uint64_t *l2 = (uint64_t *)(l1[i1] & M7_DESC_PA_MASK);
    if (!(l2[i2] & M7_PT_VALID)) {
        l2[i2] = (uint64_t)m7_alloc_pt_page() | M7_PT_TABLE | M7_PT_VALID;
    }
    uint64_t *l3 = (uint64_t *)(l2[i2] & M7_DESC_PA_MASK);
    l3[i3] = (pa & M7_DESC_PA_MASK) | flags;
    return &l3[i3];
}

uint64_t *m7_pte_high(uint64_t va)
{
    uint64_t *l0 = l0_for(va);
    uint64_t i0 = (va >> 39) & 0x1FF;
    uint64_t i1 = (va >> 30) & 0x1FF;
    uint64_t i2 = (va >> 21) & 0x1FF;
    uint64_t i3 = (va >> 12) & 0x1FF;
    uint64_t *l1 = (uint64_t *)(l0[i0] & M7_DESC_PA_MASK);
    uint64_t *l2 = (uint64_t *)(l1[i1] & M7_DESC_PA_MASK);
    uint64_t *l3 = (uint64_t *)(l2[i2] & M7_DESC_PA_MASK);
    return &l3[i3];
}

static void m7_mmu_setup_tables(void)
{
    for (int i = 0; i < 512; i++) {
        m7_l0[i] = 0;
        m7_l1[i] = 0;
        m7_high_l0[i] = 0;
    }
    m7_l0[0] = (uint64_t)m7_l1 | M7_PT_TABLE | M7_PT_VALID;
    m7_l1[0] = 0UL | M7_PT_BLOCK | M7_DEVICE;
    m7_l1[1] = 0x40000000UL | M7_PT_BLOCK | M7_KERNEL_RW;
    m7_dsb_ish();
}

static void m7_mmu_enable_common(void)
{
    write_sysreg("mair_el1", 0xFFUL);
    write_sysreg("tcr_el1", 16UL | (16UL << 16) | (2UL << 30));
    write_sysreg("ttbr0_el1", (uint64_t)m7_l0);
    write_sysreg("ttbr1_el1", (1UL << 48) | (uint64_t)m7_high_l0);
    m7_dsb_ish();
    m7_isb();
    __asm__ volatile("tlbi vmalle1" ::: "memory");
    m7_dsb_ish();
    m7_isb();
    uint64_t sctlr = read_sysreg("sctlr_el1");
    sctlr |= 1UL | (1UL << 2) | (1UL << 12) | (1UL << 23);
    write_sysreg("sctlr_el1", sctlr);
    m7_isb();
}

void m7_primary_boot(void)
{
    m7_mmu_setup_tables();
    m7_mmu_enable_common();
    m7_irq_init();
    extern int main(void);
    int r = main();
    m7_fail_at("main returned", (uint64_t)r, 0, 0x7e);
}

void m7_secondary_boot(uint64_t context)
{
    m7_mmu_enable_common();
    m7_irq_init();
    uint32_t cpu = m7_cpu_id();
    smp_secondary(cpu, context);
    m7_psci_cpu_off();
}

void m7_barrier(uint32_t ncpus)
{
    m7_dsb_ish();
    uint32_t gen;
    __asm__ volatile("ldar %w0, [%1]" : "=r"(gen) : "r"(&m7_bar_gen) : "memory");
    uint32_t old;
    __asm__ volatile("ldaddal %w1, %w0, [%2]" : "=&r"(old) : "r"(1U), "r"(&m7_bar_count) : "memory");
    if (old + 1 == ncpus) {
        m7_bar_count = 0;
        __asm__ volatile("stlr %w0, [%1]" :: "r"(gen + 1), "r"(&m7_bar_gen) : "memory");
        m7_sev();
    } else {
        for (;;) {
            uint32_t g;
            __asm__ volatile("ldar %w0, [%1]" : "=r"(g) : "r"(&m7_bar_gen) : "memory");
            if (g != gen) {
                break;
            }
            m7_wfe();
        }
    }
    m7_dsb_ish();
}

void m7_irq_init(void)
{
#ifdef M7_QEMU
    /* GICv2 on QEMU virt: enable SGIs 0..15 on every CPU interface. */
    *(volatile uint32_t *)(0x08000000UL + 0x100) = 0xFFFFU; /* GICD_ISENABLER0 */
    *(volatile uint32_t *)(0x08000000UL + 0x000) = 1U;      /* GICD_CTLR */
    *(volatile uint32_t *)(0x08010000UL + 0x004) = 0xFFU;   /* GICC_PMR */
    *(volatile uint32_t *)(0x08010000UL + 0x000) = 1U;      /* GICC_CTLR */
    m7_dsb_sy();
    m7_isb();
#endif
}

void m7_irq_send(uint32_t cpu)
{
#ifdef M7_QEMU
    *(volatile uint32_t *)(0x08000000UL + 0xF00) = (1U << (16 + cpu)) | 1U; /* GICD_SGIR, SGI 1 */
#else
    *(volatile uint32_t *)(M7_GIC_RAISE_PA + 4UL * cpu) = 1U;
#endif
}

static void m7_ack_irq(void)
{
    uint32_t cpu = m7_cpu_id();
#ifdef M7_QEMU
    uint32_t iar = *(volatile uint32_t *)(0x08010000UL + 0x00C);
    *(volatile uint32_t *)(0x08010000UL + 0x010) = iar;
#else
    *(volatile uint32_t *)(M7_GIC_LOWER_PA + 4UL * cpu) = 1U;
#endif
}

void m7_sync_icache(uint64_t va, uint64_t bytes)
{
    uint64_t start = va & ~63UL;
    uint64_t end = (va + bytes + 63UL) & ~63UL;
    for (uint64_t a = start; a < end; a += 64) {
        __asm__ volatile("dc cvau, %0" :: "r"(a) : "memory");
    }
    m7_dsb_ish();
    for (uint64_t a = start; a < end; a += 64) {
        __asm__ volatile("ic ivau, %0" :: "r"(a) : "memory");
    }
    m7_dsb_ish();
    m7_isb();
}

void m7_tlbi_vaae1is(uint64_t va)
{
    uint64_t arg = (va >> 12) & 0xFFFFFFFFFFFUL;
    __asm__ volatile("tlbi vaae1is, %0" :: "r"(arg) : "memory");
}

void m7_tlbi_vae1is(uint64_t va, uint64_t asid)
{
    uint64_t arg = ((asid & 0xFFFFUL) << 48) | ((va >> 12) & 0xFFFFFFFFFFFUL);
    __asm__ volatile("tlbi vae1is, %0" :: "r"(arg) : "memory");
}

void m7_tlbi_aside1is(uint64_t asid)
{
    uint64_t arg = (asid & 0xFFFFUL) << 48;
    __asm__ volatile("tlbi aside1is, %0" :: "r"(arg) : "memory");
}

void m7_tlbi_vmalle1is(void)
{
    __asm__ volatile("tlbi vmalle1is" ::: "memory");
}

void m7_trap_handler(uint64_t vec_off, uint64_t *regs)
{
    (void)regs;
    uint64_t esr = read_sysreg("esr_el1");
    uint64_t far = read_sysreg("far_el1");
    uint64_t elr = read_sysreg("elr_el1");
    uint32_t cpu = m7_cpu_id();

    if (vec_off == 0x280 || vec_off == 0x480) {
        m7_ipi_count[cpu]++;
        m7_ack_irq();
        return;
    }
    uint64_t ec = esr >> 26;
    if ((vec_off == 0x200 || vec_off == 0x000) && (ec == 0x24 || ec == 0x25) && m7_abort_mode[cpu]) {
        m7_abort_count[cpu]++;
        m7_abort_far[cpu] = far;
        m7_abort_esr[cpu] = esr;
        write_sysreg("elr_el1", elr + 4);
        return;
    }
    m7_puts("TRAP cpu=");
    m7_putu(cpu);
    m7_puts(" vec=");
    m7_puthex(vec_off);
    m7_puts(" esr=");
    m7_puthex(esr);
    m7_puts(" far=");
    m7_puthex(far);
    m7_puts(" elr=");
    m7_puthex(elr);
    m7_puts("\n");
    m7_hvc_result(0x40, esr, far);
}
