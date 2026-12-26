/* Generic timer, interrupts, WFI and WFE. SPDX-License-Identifier: GPL-2.0-only */
#include "suite.h"

#define CTL_ENABLE  1UL
#define CTL_IMASK   2UL
#define CTL_ISTATUS 4UL

#define CHECK_TIMER(t, count) do { \
    write_sysreg(t "_ctl_el0", CTL_IMASK); \
    write_sysreg(t "_tval_el0", 0x7FFFFFFF); \
    u64 _cval = read_sysreg(t "_cval_el0"); \
    isb(); \
    EXPECT(t ": TVAL sets CVAL", _cval - read_sysreg(count) <= 0x7FFFFFFF); \
    write_sysreg(t "_ctl_el0", CTL_ENABLE | CTL_IMASK); \
    EXPECT_EQ(t ": not due", read_sysreg(t "_ctl_el0"), CTL_ENABLE | CTL_IMASK); \
    write_sysreg(t "_tval_el0", -1000L); \
    EXPECT_EQ(t ": due", read_sysreg(t "_ctl_el0"), CTL_ENABLE | CTL_IMASK | CTL_ISTATUS); \
    long _tval = (int)read_sysreg(t "_tval_el0"); \
    EXPECT(t ": TVAL goes on below 0", _tval <= -1000); \
    write_sysreg(t "_ctl_el0", 0); \
} while (0)

TEST(timer, registers, "Base A64")
{
    CHECK_TIMER("cntv", "cntvct_el0");
    CHECK_TIMER("cntp", "cntpct_el0");
}

TEST(timer, counter, "Base A64")
{
    u64 last = count_now(), start = last;
    while (last - start < ms(2)) {
        u64 now = count_now();
        if (now < last) {
            EXPECT_EQ("the counter goes back", now, last);
            return;
        }
        last = now;
    }
    isb();
    u64 p = read_sysreg("cntpct_el0");
    EXPECT("CNTPCT_EL0 counts", p != 0);
}

static void wait_irq(void)
{
    u64 start = count_now();
    while (!irq.count && count_now() - start < ms(500)) {}
}

TEST(irq, virtual_timer, "Base A64")
{
    gic_on();
    write_sysreg("cntv_tval_el0", ms(1));
    write_sysreg("cntv_ctl_el0", CTL_ENABLE);
    u64 start = count_now();
    while (count_now() - start < ms(3)) {}
    EXPECT_EQ("masked by PSTATE.I", irq.count, 0);
    __asm__ volatile("msr daifclr, #2");
    wait_irq();
    __asm__ volatile("msr daifset, #2");
    EXPECT_EQ("interrupts", irq.count, 1);
    EXPECT_EQ("INTID", irq.id, 27);
    EXPECT_EQ("vector", irq.vec, 0x280);
    EXPECT_EQ("SPSR.I", irq.spsr >> 7 & 1, 0);
}

TEST(irq, physical_timer, "Base A64")
{
    gic_on();
    write_sysreg("cntp_tval_el0", ms(1));
    write_sysreg("cntp_ctl_el0", CTL_ENABLE);
    __asm__ volatile("msr daifclr, #2");
    wait_irq();
    __asm__ volatile("msr daifset, #2");
    EXPECT_EQ("interrupts", irq.count, 1);
    EXPECT_EQ("INTID", irq.id, 30);
}

/* EL0 loops until the interrupt has happened; the counter makes it end in any case. */
EL0_CODE(el0_wait, "mrs x2, cntvct_el0\n add x2, x2, x1\n1: ldr x3, [x0]\n cbnz x3, 2f\n mrs x4, cntvct_el0\n"
                   " cmp x4, x2\n b.lo 1b\n2:");
EL0_CODE(el0_wait_entry, "mrs x1, cntfrq_el0\n b el0_wait");
TEST(irq, from_el0, "Base A64")
{
    user_page();
    u64 flag = (u64)&irq.count;
    flag = map(1, (void *)(flag & ~4095UL), NORMAL | D_USER | D_RO | D_PXN | D_UXN) + (flag & 4095);
    gic_on();
    write_sysreg("cntkctl_el1", 2); /* EL0 may read the virtual counter */
    write_sysreg("cntv_tval_el0", ms(1));
    write_sysreg("cntv_ctl_el0", CTL_ENABLE);
    trap.count = 0;
    /* PSTATE.I = 1 at EL1 does not matter: the return to EL0 clears it. */
    eret_to(el0_address(el0_wait_entry), PSTATE_EL0 & ~0x80UL, 0, flag);
    EXPECT_EL0_DONE("EL0 code");
    EXPECT_EQ("interrupts", irq.count, 1);
    EXPECT_EQ("vector", irq.vec, 0x480);
    EXPECT_EQ("SPSR.M", irq.spsr & 0xF, 0);
}

/* A pending interrupt ends WFI even if PSTATE.I masks it. */
TEST(irq, wfi_with_masked_interrupt, "Base A64")
{
    gic_on();
    u64 start = count_now();
    write_sysreg("cntv_tval_el0", ms(5));
    write_sysreg("cntv_ctl_el0", CTL_ENABLE);
    /* WFI may also end early, so repeat it. */
    while (!(read_sysreg("cntv_ctl_el0") & CTL_ISTATUS) && count_now() - start < ms(2000)) __asm__ volatile("wfi");
    u64 took = count_now() - start;
    EXPECT("not before the timer", took >= ms(5));
    EXPECT("soon after the timer", took < ms(1000));
    EXPECT_EQ("no interrupt is taken", irq.count, 0);
}

/* WFE returns at once if the event register is set. The timer ends the wait if an implementation sleeps anyway. */
static void check_wfe(const char *what, int local)
{
    gic_on();
    write_sysreg("cntv_tval_el0", ms(300));
    write_sysreg("cntv_ctl_el0", CTL_ENABLE);
    __asm__ volatile("sevl\n wfe" ::: "memory"); /* now the event register is clear */
    u64 start = count_now();
    if (local) __asm__ volatile("sevl\n wfe" ::: "memory");
    else __asm__ volatile("sev\n wfe" ::: "memory");
    u64 took = count_now() - start;
    /* Several times, because one wait can be shorter than a time slice. */
    for (int i = 0; i < 20; i++) {
        if (local) __asm__ volatile("sevl\n wfe" ::: "memory");
        else __asm__ volatile("sev\n wfe" ::: "memory");
    }
    took = count_now() - start;
    expect_eq(what, took < ms(50), 1);
}
TEST(event, sevl_wfe, "Base A64") { check_wfe("21 times SEVL and WFE take less than 50 ms", 1); }
TEST(event, sev_wfe, "Base A64") { check_wfe("21 times SEV and WFE take less than 50 ms", 0); }

/* The event stream of the virtual counter ends WFE. */
TEST(event, event_stream, "Base A64")
{
    gic_on();
    write_sysreg("cntv_tval_el0", ms(1000));
    write_sysreg("cntv_ctl_el0", CTL_ENABLE);
    write_sysreg("cntkctl_el1", 8UL << 4 | 1UL << 2); /* an event every 512 ticks */
    u64 start = count_now();
    for (int i = 0; i < 20; i++) __asm__ volatile("wfe" ::: "memory");
    EXPECT("20 times WFE take less than 100 ms", count_now() - start < ms(100));
}
