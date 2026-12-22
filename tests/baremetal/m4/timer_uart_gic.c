/* M4 test 4: PL011 UART, generic timer (CNTVCT/CNTFRQ), WFI wakeup, GICv2 timer PPI 27 & SGI 3, PSCI off.
 * SPDX-License-Identifier: GPL-2.0-only */
#include "m4_common.h"

static volatile uint32_t g_timer_irqs;
static volatile uint32_t g_sgi_irqs;

static inline uint32_t mmio_r32(uint64_t addr)
{
    return *(volatile uint32_t *)addr;
}

static inline void mmio_w32(uint64_t addr, uint32_t val)
{
    *(volatile uint32_t *)addr = val;
}

void trap_handler(uint64_t vec_off, uint64_t *regs)
{
    (void)regs;
    if (vec_off == 0x280) {
        uint32_t irq = mmio_r32(GICC_PA + 0x00C); /* GICC_IAR */
        if (irq == 27) {
            write_sysreg("cntv_ctl_el0", 0); /* disarm virtual timer */
            g_timer_irqs++;
        } else if (irq == 3) {
            g_sgi_irqs++;
        }
        mmio_w32(GICC_PA + 0x010, irq); /* GICC_EOIR */
        return;
    }
    fail_at("unexpected trap vec", vec_off, 0x280, 99);
}

int main(void)
{
    uart_puts("TIMER_UART_GIC_START\n");
    write_sysreg("vbar_el1", (uint64_t)vector_table);
    isb();

    /* Check PL011 PrimeCell IDs. */
    CHECK_EQ("PL011 PeriphID0", mmio_r32(PL011_PA + 0xFE0), 0x11, 1);
    CHECK_EQ("PL011 PCellID0", mmio_r32(PL011_PA + 0xFF0), 0x0D, 2);

    /* Verify CNTFRQ_EL0 and monotonic CNTVCT_EL0. */
    uint64_t freq = read_sysreg("cntfrq_el0");
    CHECK_TRUE("CNTFRQ nonzero", freq > 0, 3);
    uint64_t t0 = read_sysreg("cntvct_el0");
    for (volatile int i = 0; i < 1000; i++) {}
    uint64_t t1 = read_sysreg("cntvct_el0");
    CHECK_TRUE("CNTVCT monotonic", t1 >= t0, 4);

    /* Initialize GICv2: enable distributor, CPU interface, PPI 27 (vtimer), SGI 3. */
    mmio_w32(GICD_PA + 0x000, 1); /* GICD_CTLR */
    mmio_w32(GICD_PA + 0x100, (1U << 3) | (1U << 27)); /* GICD_ISENABLER0 */
    mmio_w32(GICC_PA + 0x004, 0xFF); /* GICC_PMR */
    mmio_w32(GICC_PA + 0x000, 1); /* GICC_CTLR */

    /* Arm virtual timer for ~5 ms and wait in WFI. */
    g_timer_irqs = 0;
    write_sysreg("cntv_tval_el0", freq / 200);
    write_sysreg("cntv_ctl_el0", 1); /* ENABLE=1, IMASK=0 */
    __asm__ volatile("msr daifclr, #0x2"); /* unmask IRQ */
    __asm__ volatile("wfi");
    CHECK_EQ("vtimer IRQ received", g_timer_irqs, 1, 5);

    /* Trigger SGI 3 via GICD_SGIR. */
    g_sgi_irqs = 0;
    mmio_w32(GICD_PA + 0xF00, (1U << 16) | 3U);
    dsb();
    isb();
    for (volatile int i = 0; i < 50 && g_sgi_irqs == 0; i++) {}
    CHECK_EQ("SGI 3 received", g_sgi_irqs, 1, 6);

    uart_puts("TIMER_UART_GIC_PASS\n");
    psci_system_off();
    return 1;
}
