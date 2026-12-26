/* M4 test 1: EL0/EL1 transitions, exception entry/return, VBAR/ESR/FAR/SPSR/ELR, ID regs, SPSel, DAIF.
 * SPDX-License-Identifier: GPL-2.0-only */
#include "m4_common.h"

static uint8_t el0_stack[0x4000] __attribute__((aligned(16)));

static volatile uint64_t last_vec;
static volatile uint64_t last_esr;
static volatile uint64_t last_elr;
static volatile uint64_t last_spsr;
static volatile uint64_t trap_count;
static volatile uint64_t el0_result;
static uint64_t g_return_pc;
static volatile uint64_t g_mrs_undefined;

void trap_handler(uint64_t vec_off, uint64_t *regs)
{
    uint64_t esr = read_sysreg("esr_el1");
    uint64_t elr = read_sysreg("elr_el1");
    uint64_t spsr = read_sysreg("spsr_el1");
    uint64_t ec = (esr >> 26) & 0x3F;
    last_vec = vec_off;
    last_esr = esr;
    last_elr = elr;
    last_spsr = spsr;
    trap_count++;

    if (ec == 0x3C || ec == 0x00) {
        /* Skip BRK / UNDEFINED instruction. */
        if (vec_off == 0x400 && esr == 1UL << 25)
            g_mrs_undefined = 1;
        write_sysreg("elr_el1", elr + 4);
        return;
    }
    if (ec == 0x15) {
        /* SVC from EL0: capture user result and return to EL1 continuation. */
        el0_result = regs[0];
        write_sysreg("spsr_el1", 0x3C5); /* EL1h, DAIF masked */
        write_sysreg("elr_el1", g_return_pc);
        return;
    }
    fail_at("unexpected trap EC", ec, 0x15, 99);
}

static void el0_entry(void)
{
    uint64_t a = 19, b = 23;
    uint64_t sum = a + b;
    /* EL0 sysreg read allowed by SCTLR_EL1.UCT. */
    uint64_t ctr = read_sysreg("ctr_el0");
    /* EL1-only sysreg read is UNDEFINED -> EC = 0 at vec 0x400. */
    uint64_t forbidden = 0;
    __asm__ volatile("mrs %0, sctlr_el1" : "=r"(forbidden));
    /* Write user TLS register. */
    write_sysreg("tpidr_el0", sum + ((ctr >> 29) & 1));
    uint64_t tls = read_sysreg("tpidr_el0");
    /* Call EL1 via SVC #0x42 with x0 = tls. */
    register uint64_t x0 __asm__("x0") = tls;
    __asm__ volatile("svc #0x42" : "+r"(x0) :: "memory");
    for (;;) {}
}

int main(void)
{
    uart_puts("EL_EXC_START\n");
    write_sysreg("vbar_el1", (uint64_t)vector_table);
    isb();

    /* Verify ID registers. */
    CHECK_EQ("CurrentEL", read_sysreg("CurrentEL"), 1UL << 2, 1);
    uint64_t pfr0 = read_sysreg("id_aa64pfr0_el1");
    CHECK_EQ("CSV3", (pfr0 >> 60) & 0xF, 1, 2);
    uint64_t mmfr0 = read_sysreg("id_aa64mmfr0_el1");
    CHECK_EQ("ASIDBits", (mmfr0 >> 4) & 0xF, 0, 3);
    CHECK_EQ("TGran4", (mmfr0 >> 28) & 0xF, 0, 4);
    uint64_t mmfr1 = read_sysreg("id_aa64mmfr1_el1");
    CHECK_EQ("PAN support", (mmfr1 >> 20) & 0xF, 1, 5);
    uint64_t ctr = read_sysreg("ctr_el0");
    CHECK_EQ("CTR.DIC", (ctr >> 29) & 1, 0, 6);
    CHECK_TRUE("MIDR nonzero", read_sysreg("midr_el1") != 0, 7);

    /* Test DAIFSet / DAIFClr. */
    __asm__ volatile("msr daifset, #0xf");
    CHECK_EQ("DAIF set", read_sysreg("daif"), 0x3C0, 8);
    __asm__ volatile("msr daifclr, #0x2");
    CHECK_EQ("DAIF irq cleared", read_sysreg("daif"), 0x340, 9);
    __asm__ volatile("msr daifset, #0x2");

    /* Test SP_EL0 banking via SPSel. */
    uint64_t sp0_val = (uint64_t)(el0_stack + sizeof(el0_stack) - 16);
    write_sysreg("sp_el0", sp0_val);
    CHECK_EQ("SP_EL0", read_sysreg("sp_el0"), sp0_val, 10);

    /* Test BRK #0x12 at EL1h (+0x200). */
    trap_count = 0;
    __asm__ volatile("brk #0x12");
    CHECK_EQ("BRK vec", last_vec, 0x200, 11);
    CHECK_EQ("BRK EC", (last_esr >> 26) & 0x3F, 0x3C, 12);
    CHECK_EQ("BRK ISS", last_esr & 0xFFFF, 0x12, 13);

    /* Test UDF #0 at EL1h (+0x200). */
    __asm__ volatile(".inst 0x00000000");
    CHECK_EQ("UDF vec", last_vec, 0x200, 14);
    CHECK_EQ("UDF EC", (last_esr >> 26) & 0x3F, 0x00, 15);

    /* Test SPSEL=0 (EL1t) synchronous exception routes to +0x000! */
    __asm__ volatile("msr spsel, #0\n\tbrk #0x7\n\tmsr spsel, #1" ::: "memory");
    CHECK_EQ("EL1t BRK vec", last_vec, 0x000, 16);
    CHECK_EQ("EL1t BRK ISS", last_esr & 0xFFFF, 0x7, 17);

    /* Drop to EL0 (ring 3) via ERET, execute EL0 code with an UNDEFINED MRS SCTLR_EL1, then SVC #0x42. */
    trap_count = 0;
    g_mrs_undefined = 0;
    el0_result = 0;
    write_sysreg("sctlr_el1", read_sysreg("sctlr_el1") | 1UL << 15); /* UCT */
    drop_to_el0((uint64_t)el0_entry, sp0_val, &g_return_pc);

    CHECK_EQ("EL0 MRS undefined", g_mrs_undefined, 1, 18);
    CHECK_EQ("EL0 SVC vec", last_vec, 0x400, 19);
    CHECK_EQ("EL0 SVC EC", (last_esr >> 26) & 0x3F, 0x15, 20);
    CHECK_EQ("EL0 SVC ISS", last_esr & 0xFFFF, 0x42, 21);
    CHECK_EQ("EL0 result", el0_result, 42, 22);
    CHECK_EQ("EL0 trap count", trap_count, 2, 23);

    uart_puts("EL_EXC_PASS\n");
    psci_system_off();
    return 1;
}
