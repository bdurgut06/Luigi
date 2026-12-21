/* M6 test: reproduce Linux arch_timer_set_next_event_virt CNTV_CVAL_EL0 write
 * and narrow down which instruction in the sequence corrupts the value.
 * SPDX-License-Identifier: GPL-2.0-only */
#include "m4_common.h"

extern int set_next_event(unsigned long evt);
extern int timer_seq_a(unsigned long evt);
extern int timer_seq_b(unsigned long evt);
extern int timer_seq_c(unsigned long evt);

__asm__(
    ".text\n"
    ".global set_next_event\n"
    ".type set_next_event, %function\n"
    "set_next_event:\n"
    "  .inst 0xd503233f\n"                 /* paciasp */
    "  stp x29, x30, [sp, #-32]!\n"
    "  mov x29, sp\n"
    "  str x19, [sp, #16]\n"
    "  mov x19, x0\n"
    "  mrs x1, cntv_ctl_el0\n"
    "  orr w1, w1, #0x1\n"
    "  and x1, x1, #0xfffffffffffffffd\n"
    "  isb\n"
    "  mrs x0, cntvct_el0\n"
    "  eor x2, x0, x0\n"
    "  .inst 0x8b2263e2\n"                 /* add x2, sp, x2 */
    "  ldr xzr, [x2]\n"
    "  add x19, x19, x0\n"
    "  msr cntv_cval_el0, x19\n"
    "  msr cntv_ctl_el0, x1\n"
    "  isb\n"
    "  ldr x19, [sp, #16]\n"
    "  mov w0, #0\n"
    "  ldp x29, x30, [sp], #32\n"
    "  .inst 0xd50323bf\n"                 /* autiasp */
    "  ret\n"
    ".size set_next_event, .-set_next_event\n"
);

/* (a) minimal: preset x19, mrs cntvct, add, msr cval. */
__asm__(
    ".text\n"
    ".global timer_seq_a\n"
    ".type timer_seq_a, %function\n"
    "timer_seq_a:\n"
    "  str x19, [sp, #-16]!\n"
    "  mov x19, x0\n"
    "  mrs x0, cntvct_el0\n"
    "  add x19, x19, x0\n"
    "  msr cntv_cval_el0, x19\n"
    "  ldr x19, [sp], #16\n"
    "  ret\n"
    ".size timer_seq_a, .-timer_seq_a\n"
);

/* (b) same with the eor/add x2,sp,x2/ldr xzr,[x2] ordering trick. */
__asm__(
    ".text\n"
    ".global timer_seq_b\n"
    ".type timer_seq_b, %function\n"
    "timer_seq_b:\n"
    "  str x19, [sp, #-16]!\n"
    "  mov x19, x0\n"
    "  mrs x0, cntvct_el0\n"
    "  eor x2, x0, x0\n"
    "  .inst 0x8b2263e2\n"                 /* add x2, sp, x2 */
    "  ldr xzr, [x2]\n"
    "  add x19, x19, x0\n"
    "  msr cntv_cval_el0, x19\n"
    "  ldr x19, [sp], #16\n"
    "  ret\n"
    ".size timer_seq_b, .-timer_seq_b\n"
);

/* (c) b plus the paciasp/stp/mov x19,x0 prologue and epilogue. */
__asm__(
    ".text\n"
    ".global timer_seq_c\n"
    ".type timer_seq_c, %function\n"
    "timer_seq_c:\n"
    "  .inst 0xd503233f\n"                 /* paciasp */
    "  stp x29, x30, [sp, #-32]!\n"
    "  mov x29, sp\n"
    "  str x19, [sp, #16]\n"
    "  mov x19, x0\n"
    "  mrs x0, cntvct_el0\n"
    "  eor x2, x0, x0\n"
    "  .inst 0x8b2263e2\n"                 /* add x2, sp, x2 */
    "  ldr xzr, [x2]\n"
    "  add x19, x19, x0\n"
    "  msr cntv_cval_el0, x19\n"
    "  ldr x19, [sp, #16]\n"
    "  mov w0, #0\n"
    "  ldp x29, x30, [sp], #32\n"
    "  .inst 0xd50323bf\n"                 /* autiasp */
    "  ret\n"
    ".size timer_seq_c, .-timer_seq_c\n"
);

void trap_handler(uint64_t vec_off, uint64_t *regs)
{
    (void)regs;
    fail_at("unexpected trap vec", vec_off, 0, 99);
}

static void check_variant(const char *name, int (*fn)(unsigned long),
                          uint64_t evt, uint64_t code)
{
    uint64_t before = read_sysreg("cntvct_el0");
    fn((unsigned long)evt);
    uint64_t after = read_sysreg("cntvct_el0");
    uint64_t cval = read_sysreg("cntv_cval_el0");
    uint64_t lo = before + evt;
    uint64_t hi = after + evt;

    uart_puts("M6 "); uart_puts(name); uart_puts("\n");
    uart_puts("  cnt_before="); uart_puthex(before); uart_puts("\n");
    uart_puts("  cnt_after=");  uart_puthex(after);  uart_puts("\n");
    uart_puts("  range_lo=");   uart_puthex(lo);     uart_puts("\n");
    uart_puts("  range_hi=");   uart_puthex(hi);     uart_puts("\n");
    uart_puts("  cval=");       uart_puthex(cval);   uart_puts("\n");

    if (cval < lo || cval > hi) {
        uart_puts("  result=FAIL\n");
        fail_at(name, cval, lo, code);
    }
    uart_puts("  result=PASS\n");
}

int main(void)
{
    const uint64_t evt = 625000;

    uart_puts("M6_TIMER_SEQ_START\n");
    write_sysreg("cntv_ctl_el0", 0); /* disarm virtual timer */
    isb();

    check_variant("set_next_event", set_next_event, evt, 1);
    check_variant("variant_a", timer_seq_a, evt, 2);
    check_variant("variant_b", timer_seq_b, evt, 3);
    check_variant("variant_c", timer_seq_c, evt, 4);

    write_sysreg("cntv_ctl_el0", 0); /* leave timer disabled */
    isb();

    uart_puts("M6_TIMER_SEQ_PASS\n");
    psci_system_off();
    return 1;
}
