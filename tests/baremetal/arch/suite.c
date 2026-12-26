/* The architecture suite: selection, reporting, exception handling and page tables.
 * SPDX-License-Identifier: GPL-2.0-only */
#include "suite.h"

extern const struct test __tests_start[], __tests_end[];
extern char __el0text[], __el0text_end[];

volatile struct trap trap;
volatile struct irq irq;
volatile u64 trap_resume;
struct tables tt __attribute__((aligned(4096)));
uint8_t page_a[4096] __attribute__((aligned(4096)));
uint8_t page_b[4096] __attribute__((aligned(4096)));

static uint8_t el0_stack[4096] __attribute__((aligned(16)));
static int failures;
static const char *skipped;
static u64 el0_offset;

static void put(const char *s)
{
    while (*s) *(volatile u32 *)UART_PA = (uint8_t)*s++;
}

static void put_hex(u64 v)
{
    char b[19] = "0x0000000000000000";
    for (int i = 0; i < 16; i++) b[17 - i] = "0123456789abcdef"[(v >> (4 * i)) & 15];
    b[18] = 0;
    put(b);
}

__attribute__((noreturn)) static void power_off(void)
{
    register u64 x0 __asm__("x0") = 0x84000008; /* PSCI SYSTEM_OFF */
    __asm__ volatile("hvc #0" : "+r"(x0)::"memory");
    for (;;) {}
}

void expect_eq(const char *what, u64 got, u64 want)
{
    if (got == want) return;
    if (failures++ < 12) {
        put("  wrong: ");
        put(what);
        put(": got ");
        put_hex(got);
        put(", want ");
        put_hex(want);
        put("\n");
    }
}

void skip(const char *why) { skipped = why; }

static void finish(void)
{
    put(failures ? "RESULT fail\n" : skipped ? "RESULT skip\n" : "RESULT pass\n");
    power_off();
}

void fatal(const char *what)
{
    failures++;
    put("  fatal: ");
    put(what);
    put("\n");
    finish();
}

void trap_handler(u64 vec, u64 *regs)
{
    u64 spsr = read_sysreg("spsr_el1");
    if ((vec & 0x180) == 0x080) {
        irq.vec = vec;
        irq.spsr = spsr;
        irq.id = *(volatile u32 *)(GICC_PA + 0x0C) & 0x3FF;
        irq.count++;
        /* Mask both timers, or the interrupt comes again at once. */
        write_sysreg("cntv_ctl_el0", 2);
        write_sysreg("cntp_ctl_el0", 2);
        *(volatile u32 *)(GICC_PA + 0x10) = (u32)irq.id;
        return;
    }
    u64 esr = read_sysreg("esr_el1"), elr = read_sysreg("elr_el1"), far = read_sysreg("far_el1");
    if (!trap_resume) {
        put("  vector "), put_hex(vec), put(" esr "), put_hex(esr), put(" elr "), put_hex(elr);
        put(" far "), put_hex(far), put("\n");
        fatal("unexpected exception");
    }
    trap.count++;
    trap.vec = vec;
    trap.esr = esr;
    trap.elr = elr;
    trap.far = far;
    trap.spsr = spsr;
    trap.daif = read_sysreg("daif");
    trap.spsel = read_sysreg("spsel");
    for (int i = 0; i < 31; i++) trap.regs[i] = regs[i];
    /* Go on at the recovery address: at EL1, with the stack pointer of the interrupted EL1 code. */
    u64 mode = vec == 0 ? PSTATE_EL1T : PSTATE_EL1H;
    if (vec < 0x400) mode |= spsr & 0xF0000000;
    write_sysreg("spsr_el1", mode);
    write_sysreg("elr_el1", trap_resume);
    trap_resume = 0;
}

u64 el0_address(const char *code) { return (u64)code + el0_offset; }

void run_el0(const char *code, u64 x0)
{
    trap.count = 0;
    eret_to(el0_address(code), PSTATE_EL0, (u64)el0_stack + sizeof el0_stack, x0);
}

void tlbi_all(void) { __asm__ volatile("dsb sy\n tlbi vmalle1\n dsb sy\n isb" ::: "memory"); }

void mmu_on(void)
{
    /* RAM, the GIC and the UART in 2 MiB blocks. The block with the code is read-only, so WXN does not affect it. */
    tt.l0[0] = (u64)tt.low | D_TABLE;
    tt.low[0] = (u64)tt.dev | D_TABLE;
    tt.low[1] = (u64)tt.ram | D_TABLE;
    for (u64 i = 0; i < 512; i++) tt.ram[i] = (0x40000000UL + (i << 21)) | NORMAL | D_UXN | D_BLOCK;
    tt.ram[((u64)mmu_on >> 21) & 511] |= D_RO;
    tt.dev[GICD_PA >> 21] = GICD_PA | DEVICE | D_BLOCK;
    tt.dev[UART_PA >> 21] = UART_PA | DEVICE | D_BLOCK;
    tt.l0[1] = (u64)tt.l1 | D_TABLE;
    tt.l1[0] = (u64)tt.l2 | D_TABLE;
    tt.l2[0] = (u64)tt.l3 | D_TABLE;
    write_sysreg("mair_el1", 0x04FF); /* 0: Normal write-back, 1: Device-nGnRE */
    write_sysreg("tcr_el1", TCR_BASE);
    write_sysreg("ttbr0_el1", tt.l0);
    write_sysreg("ttbr1_el1", tt.l0);
    tlbi_all();
    sctlr_set(SCTLR_M | 1UL << 2 | 1UL << 12);
}

u64 map(u32 index, const void *pa, u64 flags)
{
    tt.l3[index] = (u64)pa | flags | D_PAGE;
    tlbi_all();
    return TVA + index * 4096UL;
}

void map_el0_code(void)
{
    u32 n = 256;
    for (char *p = __el0text; p < __el0text_end; p += 4096) map(n++, p, NORMAL | D_USER | D_RO | D_PXN);
    el0_offset = TVA + (256UL << 12) - (u64)__el0text;
}

u64 user_page(void)
{
    mmu_on();
    map_el0_code();
    return map(0, page_a, NORMAL | D_USER | D_PXN | D_UXN);
}

void gic_on(void)
{
    *(volatile u32 *)(GICD_PA + 0x100) = 1U << 27 | 1U << 30; /* virtual and physical timer */
    *(volatile u32 *)(GICC_PA + 0x04) = 0xFF;
    *(volatile u32 *)(GICC_PA + 0x00) = 1;
    *(volatile u32 *)(GICD_PA + 0x00) = 1;
}

u64 ms(u64 n) { return read_sysreg("cntfrq_el0") * n / 1000; }

void suite_main(void)
{
    u32 n = (u32)(__tests_end - __tests_start), select = *(volatile u32 *)SELECT_PA;
    if (select == LIST_TESTS) {
        for (u32 i = 0; i < n; i++) {
            put("TEST ");
            put(__tests_start[i].name);
            put(" ");
            put(__tests_start[i].feature);
            put("\n");
        }
        power_off();
    }
    if (select >= n) fatal("no such test");
    __tests_start[select].run();
    finish();
}
