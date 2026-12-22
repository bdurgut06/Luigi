/* M5 bare-metal KVM test: CPACR_EL1.FPEN trap (EC=0x07), LDXR/STXR + LDXP/STXP + CLREX,
 * LSE atomics (CAS/CASP/LDADD/SWP), CRC32, and EL0 FP/SIMD/Crypto via `int 0x81`.
 * SPDX-License-Identifier: GPL-2.0-only */
#include "m4_common.h"

static uint8_t el0_stack[0x4000] __attribute__((aligned(16)));
static volatile uint64_t g_fp_trapped;
static volatile uint64_t g_el0_res;
static volatile uint64_t g_el0_crc;
static uint64_t g_ret_pc;

static uint64_t excl_slot __attribute__((aligned(16)));
static uint64_t pair_slot[2] __attribute__((aligned(16)));

void trap_handler(uint64_t vec_off, uint64_t *regs)
{
    (void)vec_off;
    uint64_t esr = read_sysreg("esr_el1");
    uint64_t elr = read_sysreg("elr_el1");
    uint64_t ec = (esr >> 26) & 0x3F;
    if (ec == 0x07) {
        /* CPACR_EL1.FPEN trap: enable FPEN=3 and retry instruction. */
        g_fp_trapped++;
        write_sysreg("cpacr_el1", 3UL << 20);
        isb();
        return;
    }
    if (ec == 0x15) {
        g_el0_res = regs[0];
        g_el0_crc = regs[1];
        write_sysreg("spsr_el1", 0x3C5);
        write_sysreg("elr_el1", g_ret_pc);
        return;
    }
    fail_at("unexpected trap EC", ec, 0x07, 99);
}

static void el0_fp_entry(void)
{
    uint64_t res = 0;
    uint64_t crc = 0;
    __asm__ volatile(
        ".arch_extension fp\n"
        ".arch_extension crc\n"
        "fmov d0, #1.5\n"
        "fmov d1, #2.5\n"
        "fadd d2, d0, d1\n"       /* 4.0 = 0x4010_0000_0000_0000 */
        "fmov %0, d2\n"
        "mov w3, #0x1234\n"
        "crc32w %w1, wzr, w3\n"
        : "=r"(res), "=r"(crc)
        :: "d0", "d1", "d2", "x3"
    );
    register uint64_t x0 __asm__("x0") = res;
    register uint64_t x1 __asm__("x1") = crc;
    __asm__ volatile("svc #0x1" : "+r"(x0), "+r"(x1) :: "memory");
    for (;;) {}
}

int main(void)
{
    uart_puts("M5_START\n");
    write_sysreg("vbar_el1", (uint64_t)vector_table);
    isb();

    /* 1. Disable FP/SIMD (FPEN=0), verify FP instruction traps with EC=0x07, then succeeds on retry. */
    write_sysreg("cpacr_el1", 0);
    isb();
    uint64_t fp_bits = 0;
    __asm__ volatile(
        ".arch_extension fp\n"
        "fmov d0, #1.0\n"
        "fmov d1, #2.0\n"
        "fadd d2, d0, d1\n"
        "fmov %0, d2\n"
        : "=r"(fp_bits) :: "d0", "d1", "d2"
    );
    CHECK_EQ("FP trap count", g_fp_trapped, 1, 1);
    CHECK_EQ("1.0 + 2.0", fp_bits, 0x4008000000000000UL, 2);

    /* 2. LDXR/STXR success, CLREX failure, LDXP/STXP success. */
    excl_slot = 0x1111;
    uint64_t old = 0, st = 99;
    __asm__ volatile(
        "ldxr %0, [%2]\n"
        "stxr %w1, %3, [%2]\n"
        : "=&r"(old), "=&r"(st)
        : "r"(&excl_slot), "r"(0x2222UL)
        : "memory"
    );
    CHECK_EQ("ldxr old", old, 0x1111, 3);
    CHECK_EQ("stxr ok", st, 0, 4);
    CHECK_EQ("excl new", excl_slot, 0x2222, 5);

    __asm__ volatile(
        "ldxr %0, [%2]\n"
        "clrex\n"
        "stxr %w1, %3, [%2]\n"
        : "=&r"(old), "=&r"(st)
        : "r"(&excl_slot), "r"(0x3333UL)
        : "memory"
    );
    CHECK_EQ("stxr after clrex fails", st, 1, 6);
    CHECK_EQ("excl unchanged", excl_slot, 0x2222, 7);

    pair_slot[0] = 10;
    pair_slot[1] = 20;
    uint64_t p0 = 0, p1 = 0;
    __asm__ volatile(
        "ldxp %0, %1, [%3]\n"
        "stxp %w2, %4, %5, [%3]\n"
        : "=&r"(p0), "=&r"(p1), "=&r"(st)
        : "r"(pair_slot), "r"(30UL), "r"(40UL)
        : "memory"
    );
    CHECK_EQ("stxp ok", st, 0, 8);
    CHECK_EQ("pair[0]", pair_slot[0], 30, 9);
    CHECK_EQ("pair[1]", pair_slot[1], 40, 10);

    /* 3. LSE atomics: LDADD, SWP, CAS, CASP. */
    uint64_t add_old = 0, swp_old = 0;
    __asm__ volatile("ldadd %2, %0, [%1]" : "=r"(add_old) : "r"(&excl_slot), "r"(0x111UL) : "memory");
    CHECK_EQ("ldadd old", add_old, 0x2222, 11);
    CHECK_EQ("ldadd new", excl_slot, 0x2333, 12);

    __asm__ volatile("swp %2, %0, [%1]" : "=r"(swp_old) : "r"(&excl_slot), "r"(0x4444UL) : "memory");
    CHECK_EQ("swp old", swp_old, 0x2333, 13);
    CHECK_EQ("swp new", excl_slot, 0x4444, 14);

    uint64_t cas_v = 0x4444;
    __asm__ volatile("cas %0, %2, [%1]" : "+r"(cas_v) : "r"(&excl_slot), "r"(0x5555UL) : "memory");
    CHECK_EQ("cas old", cas_v, 0x4444, 15);
    CHECK_EQ("cas new", excl_slot, 0x5555, 16);

    register uint64_t c0 __asm__("x0") = 30;
    register uint64_t c1 __asm__("x1") = 40;
    register uint64_t d0 __asm__("x2") = 50;
    register uint64_t d1 __asm__("x3") = 60;
    __asm__ volatile("casp %0, %1, %2, %3, [%4]"
        : "+r"(c0), "+r"(c1)
        : "r"(d0), "r"(d1), "r"(pair_slot)
        : "memory");
    CHECK_EQ("casp old0", c0, 30, 17);
    CHECK_EQ("casp old1", c1, 40, 18);
    CHECK_EQ("casp new0", pair_slot[0], 50, 19);
    CHECK_EQ("casp new1", pair_slot[1], 60, 20);

    /* 4. Drop to EL0, run FP + CRC32 via int 0x81, return via SVC. */
    uint64_t cont = 0;
    __asm__ volatile("adr %0, 1f\n" : "=r"(cont));
    g_ret_pc = cont;
    write_sysreg("sp_el0", (uint64_t)&el0_stack[sizeof(el0_stack)]);
    write_sysreg("spsr_el1", 0x0); /* EL0t */
    write_sysreg("elr_el1", (uint64_t)el0_fp_entry);
    __asm__ volatile("eret\n 1:\n" ::: "memory");

    CHECK_EQ("EL0 1.5+2.5", g_el0_res, 0x4010000000000000UL, 21);
    uint64_t el1_crc = 0;
    __asm__ volatile(".arch_extension crc\n mov w3, #0x1234\n crc32w %w0, wzr, w3\n" : "=r"(el1_crc) :: "x3");
    CHECK_EQ("EL0 crc == EL1 crc", g_el0_crc, el1_crc, 22);

    uart_puts("M5_FP_ATOMICS_PASS\n");
    psci_system_off();
    return 0;
}
