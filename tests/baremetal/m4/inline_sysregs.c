/* M4 test: instructions that translated code handles without leaving it: MRS/MSR of plain system registers, DC ZVA and
 * data cache maintenance. EL0 must still trap on the registers it may not access.
 * SPDX-License-Identifier: GPL-2.0-only */
#include "m4_common.h"

#define USER_CODE  0x0000005500000000UL
#define RO_VA      0x0000005600000000UL
#define BAD_VA     0x0000006600000000UL
#define NORMAL     (PT_AF | PT_SH_INNER | PT_ATTR(0))
#define KERNEL_RW  (NORMAL | PT_AP_EL1_RW)

static uint8_t pt_pool[64 * 4096] __attribute__((aligned(4096)));
static uint64_t pt_idx;
static uint8_t buf[4096] __attribute__((aligned(4096)));

static uint64_t *alloc_page(void)
{
    uint64_t *p = (uint64_t *)&pt_pool[pt_idx * 4096];
    pt_idx++;
    for (int i = 0; i < 512; i++) p[i] = 0;
    return p;
}

extern uint32_t user_page[], user_bad_mrs[], user_bad_msr[];
__asm__(
    ".pushsection .data\n"
    ".balign 4096\n"
    "user_page:\n"
    "    mrs x0, tpidr_el0\n"
    "    mrs x1, tpidrro_el0\n"
    "    add x2, x0, #1\n"
    "    msr tpidr_el0, x2\n"
    "    mrs x3, tpidr_el0\n"
    "user_bad_mrs:\n"
    "    mrs x4, tpidr_el1\n"
    "user_bad_msr:\n"
    "    msr tpidrro_el0, x0\n"
    "    svc #0\n"
    "    .balign 4096\n"
    ".popsection\n");

static volatile uint64_t g_return_pc;
static uint64_t g_regs[31];
static volatile uint64_t g_traps[4], g_trap_count;
static volatile uint64_t g_abort_far, g_abort_esr, g_aborts;

void trap_handler(uint64_t vec_off, uint64_t *regs)
{
    uint64_t esr = read_sysreg("esr_el1");
    uint64_t elr = read_sysreg("elr_el1");
    uint64_t ec = esr >> 26;
    if (ec == 0x25) {
        g_aborts++;
        g_abort_far = read_sysreg("far_el1");
        g_abort_esr = esr;
        write_sysreg("elr_el1", elr + 4);
        return;
    }
    if (vec_off != 0x400) fail_at("unexpected trap", esr, elr, 99);
    if (ec == 0x15) {
        for (int i = 0; i < 31; i++) g_regs[i] = regs[i];
        write_sysreg("spsr_el1", 0x3C5);
        write_sysreg("elr_el1", g_return_pc);
        return;
    }
    if (g_trap_count < 4) g_traps[g_trap_count] = elr;
    g_trap_count++;
    write_sysreg("elr_el1", elr + 4);
}

/* Writes a value and reads it back in the same block and in the next one. */
#define CHECK_REG(name, code) do { \
    uint64_t _in = 0x1234567800000000UL + (code), _same, _next; \
    __asm__ volatile("msr " name ", %2\n mrs %0, " name "\n isb\n mrs %1, " name \
                     : "=&r"(_same), "=&r"(_next) : "r"(_in)); \
    CHECK_EQ(name " in the same block", _same, _in, code); \
    CHECK_EQ(name " in the next block", _next, _in, code); \
} while (0)

static void dc_zva(uint64_t va)
{
    __asm__ volatile("dc zva, %0" :: "r"(va) : "memory");
}

static void check_zva(uint64_t offset, uint64_t code)
{
    for (int i = 0; i < 4096; i++) buf[i] = 0xEE;
    dc_zva((uint64_t)buf + offset);
    uint64_t line = offset & ~63UL;
    for (uint64_t i = 0; i < 4096; i++) {
        CHECK_EQ("DC ZVA", buf[i], i >= line && i < line + 64 ? 0 : 0xEE, code);
    }
}

int main(void)
{
    /* With the MMU off. (DC ZVA would fault: all memory is Device memory then.) */
    CHECK_REG("sp_el0", 2);

    uint64_t *l0 = alloc_page();
    for (uint64_t pa = 0x40000000UL; pa < 0x40200000UL; pa += 4096) {
        map_4k_flags(l0, pa, pa, KERNEL_RW, 0, alloc_page);
    }
    map_4k_flags(l0, PL011_PA, PL011_PA, KERNEL_RW | PT_PXN | PT_UXN, 0, alloc_page);
    map_4k_flags(l0, USER_CODE, (uint64_t)user_page, NORMAL | PT_AP_ALL_RO | PT_PXN, 0, alloc_page);
    map_4k_flags(l0, RO_VA, (uint64_t)buf, NORMAL | PT_AP_EL1_RO, 0, alloc_page);
    write_sysreg("mair_el1", 0xFFUL);
    write_sysreg("tcr_el1", 16UL | (16UL << 16) | (2UL << 30));
    write_sysreg("ttbr0_el1", (uint64_t)l0);
    write_sysreg("ttbr1_el1", (uint64_t)alloc_page());
    write_sysreg("vbar_el1", (uint64_t)vector_table);
    dsb();
    isb();
    write_sysreg("sctlr_el1", read_sysreg("sctlr_el1") | 1UL | (1UL << 23));
    isb();

    CHECK_REG("sp_el0", 10);
    CHECK_REG("tpidr_el0", 11);
    CHECK_REG("tpidrro_el0", 12);
    CHECK_REG("tpidr_el1", 13);
    CHECK_REG("elr_el1", 14);
    CHECK_REG("spsr_el1", 15);
    CHECK_REG("esr_el1", 16);
    CHECK_REG("far_el1", 17);
    CHECK_EQ("registers are separate", read_sysreg("sp_el0"), 0x123456780000000AUL, 18);

    check_zva(0x80, 19);
    check_zva(0, 20);
    check_zva(0x7F, 21);
    check_zva(4095, 22);
    dc_zva(BAD_VA + 0x47);
    CHECK_EQ("DC ZVA fault count", g_aborts, 1, 23);
    CHECK_EQ("DC ZVA fault address", g_abort_far & ~63UL, BAD_VA + 0x40, 24);
    CHECK_EQ("DC ZVA fault is a write", (g_abort_esr >> 6) & 1, 1, 25);
    buf[0] = 0x5A;
    dc_zva(RO_VA);
    CHECK_EQ("DC ZVA to a read-only page", g_aborts, 2, 26);
    CHECK_EQ("permission fault", g_abort_esr & 0x3F, 0x0F, 27);
    CHECK_EQ("read-only page unchanged", buf[0], 0x5A, 28);
    __asm__ volatile("dc cvau, %0\n dc cvac, %0\n dc civac, %0\n dc ivac, %0" :: "r"(buf) : "memory");
    CHECK_EQ("cache maintenance keeps data", buf[0], 0x5A, 29);

    write_sysreg("tpidr_el0", 100);
    write_sysreg("tpidrro_el0", 200);
    write_sysreg("tpidr_el1", 300);
    drop_to_el0(USER_CODE, 0, (uint64_t *)&g_return_pc);
    CHECK_EQ("EL0 TPIDR_EL0", g_regs[0], 100, 40);
    CHECK_EQ("EL0 TPIDRRO_EL0", g_regs[1], 200, 41);
    CHECK_EQ("EL0 TPIDR_EL0 after a write", g_regs[3], 101, 42);
    CHECK_EQ("EL1 sees the write", read_sysreg("tpidr_el0"), 101, 43);
    CHECK_EQ("EL0 traps", g_trap_count, 2, 44);
    uint64_t base = USER_CODE - (uint64_t)user_page;
    CHECK_EQ("EL0 cannot read TPIDR_EL1", g_traps[0], base + (uint64_t)user_bad_mrs, 45);
    CHECK_EQ("EL0 cannot write TPIDRRO_EL0", g_traps[1], base + (uint64_t)user_bad_msr, 46);
    CHECK_EQ("TPIDRRO_EL0 unchanged", read_sysreg("tpidrro_el0"), 200, 47);

    uart_puts("INLINE_SYSREGS_PASS\n");
    psci_system_off();
    return 1;
}
