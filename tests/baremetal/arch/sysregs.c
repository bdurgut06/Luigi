/* System registers and system instructions. SPDX-License-Identifier: GPL-2.0-only */
#include "suite.h"

TEST(sys, identification, "Base A64")
{
    EXPECT_EQ("CurrentEL", read_sysreg("currentel"), 1 << 2);
    EXPECT("MIDR_EL1 is not 0", read_sysreg("midr_el1") != 0);
    EXPECT_EQ("MPIDR_EL1 bit 31 is RES1", read_sysreg("mpidr_el1") >> 31 & 1, 1);
    EXPECT_EQ("CTR_EL0 bit 31 is RES1", read_sysreg("ctr_el0") >> 31 & 1, 1);
    EXPECT("CNTFRQ_EL0 is not 0", read_sysreg("cntfrq_el0") != 0);
    u64 pfr0 = read_sysreg("id_aa64pfr0_el1");
    EXPECT("EL0 has AArch64", (pfr0 & 0xF) >= 1);
    EXPECT("EL1 has AArch64", (pfr0 >> 4 & 0xF) >= 1);
    EXPECT_EQ("FP and AdvSIMD fields agree", pfr0 >> 16 & 0xF, pfr0 >> 20 & 0xF);
    EXPECT("PARange is a known value", ID_FIELD("id_aa64mmfr0_el1", 0) <= 6);
    EXPECT("DebugVer is at least ARMv8.0", ID_FIELD("id_aa64dfr0_el1", 0) >= 6);
}

/* The whole ID space reads without a trap, reserved registers as 0. */
#define ID1(crm, op2) TRY0("mrs x16, s3_0_c0_c" #crm "_" #op2); EXPECT_NO_TRAP("S3_0_C0_C" #crm "_" #op2)
#define ID8(crm) ID1(crm, 0); ID1(crm, 1); ID1(crm, 2); ID1(crm, 3); ID1(crm, 4); ID1(crm, 5); ID1(crm, 6); ID1(crm, 7)
TEST(sys, id_space_reads, "Base A64")
{
    ID8(1); ID8(2); ID8(3); ID8(4); ID8(5); ID8(6); ID8(7);
}
TEST(sys, id_space_is_read_only, "Base A64")
{
    UNDEF("MSR MIDR_EL1", "msr s3_0_c0_c0_0, xzr");
    UNDEF("MSR ID_AA64PFR0_EL1", "msr s3_0_c0_c4_0, xzr");
    UNDEF("MSR CTR_EL0", "msr s3_3_c0_c0_1, xzr");
    UNDEF("MSR CurrentEL", "msr s3_0_c4_c2_2, xzr");
}

/* What is written can be read, in the bits that ARMv8.0 defines. */
#define KEEPS(reg, mask) do { \
    for (int _i = 0; _i < 2; _i++) { \
        u64 _in = (_i ? 0x5A5A5A5AA5A5A5A5UL : 0xA5A5A5A55A5A5A5AUL) & (mask), _out = 0; \
        TRY("msr " reg ", %1\n isb\n mrs %0, " reg, A("+r"(_out)), A("r"(_in))); \
        EXPECT_NO_TRAP(reg); \
        EXPECT_EQ(reg, _out & (mask), _in); \
    } \
} while (0)
TEST(sys, registers_keep_values, "Base A64")
{
    KEEPS("sp_el0", ~0UL);
    KEEPS("tpidr_el0", ~0UL);
    KEEPS("tpidrro_el0", ~0UL);
    KEEPS("tpidr_el1", ~0UL);
    KEEPS("elr_el1", ~0UL);
    KEEPS("far_el1", ~0UL);
    KEEPS("esr_el1", 0xFFFFFFFFUL);
    KEEPS("spsr_el1", 0xF00003CFUL);
    KEEPS("mair_el1", ~0UL);
    KEEPS("contextidr_el1", 0xFFFFFFFFUL);
    KEEPS("ttbr0_el1", 0x00FF0000FFFFF000UL);
    KEEPS("ttbr1_el1", 0x00FF0000FFFFF000UL);
    KEEPS("par_el1", 0xFF00FFFFFFFFF001UL);
    KEEPS("csselr_el1", 0xEUL);
    KEEPS("cntkctl_el1", 0x3FFUL);
    KEEPS("cntv_cval_el0", ~0UL);
    KEEPS("cntp_cval_el0", ~0UL);
}

TEST(sys, vbar_alignment, "Base A64")
{
    u64 old = read_sysreg("vbar_el1"), v;
    /* No exception may happen while VBAR_EL1 is wrong. */
    __asm__ volatile("msr vbar_el1, %1\n isb\n mrs %0, vbar_el1\n msr vbar_el1, %2\n isb"
                     : "=&r"(v) : "r"(0x123456789FFFUL), "r"(old));
    EXPECT_EQ("bits 63:11", v & ~0x7FFUL, 0x123456789800UL);
}

TEST(sys, tcr_and_cpacr_keep_values, "Base A64")
{
    write_sysreg("tcr_el1", TCR_BASE | TCR_TBI0 | TCR_EPD0);
    EXPECT_EQ("TCR_EL1", read_sysreg("tcr_el1"), TCR_BASE | TCR_TBI0 | TCR_EPD0);
    write_sysreg("cpacr_el1", 1UL << 20);
    EXPECT_EQ("CPACR_EL1.FPEN", read_sysreg("cpacr_el1") >> 20 & 3, 1);
}

TEST(sys, pstate_fields, "Base A64")
{
    write_sysreg("daif", 0xFFFFFFFFFFFFFFFFUL);
    EXPECT_EQ("DAIF, other bits are RES0", read_sysreg("daif"), 0x3C0);
    write_sysreg("daif", 0x280);
    EXPECT_EQ("MSR DAIF", read_sysreg("daif"), 0x280);
    __asm__ volatile("msr daifset, #1");
    EXPECT_EQ("DAIFSet F", read_sysreg("daif"), 0x2C0);
    __asm__ volatile("msr daifclr, #8");
    EXPECT_EQ("DAIFClr D", read_sysreg("daif"), 0x0C0);
    __asm__ volatile("msr daifset, #0xf");
    u64 v;
    __asm__ volatile("msr nzcv, %1\n mrs %0, nzcv" : "=r"(v) : "r"(~0UL) : "cc");
    EXPECT_EQ("NZCV, other bits are RES0", v, 0xF0000000);
}

/* The stack pointer in use is not accessible as a system register. */
TEST(sys, sp_el0_undefined_when_in_use, "Base A64")
{
    TRY0("msr spsel, #0\n mrs x16, sp_el0");
    __asm__ volatile("msr spsel, #1");
    EXPECT_UNDEF("MRS SP_EL0 with SPSel = 0");
    TRY0("mov x16, sp\n msr spsel, #0\n msr sp_el0, x16");
    __asm__ volatile("msr spsel, #1");
    EXPECT_UNDEF("MSR SP_EL0 with SPSel = 0");
}

TEST(sys, higher_el_registers_are_undefined, "Base A64")
{
    UNDEF("SP_EL1", "mrs x16, sp_el1");
    UNDEF("HCR_EL2", "mrs x16, hcr_el2");
    UNDEF("SCTLR_EL2", "msr sctlr_el2, xzr");
    UNDEF("VBAR_EL2", "mrs x16, vbar_el2");
    UNDEF("CNTVOFF_EL2", "mrs x16, cntvoff_el2");
    UNDEF("SCR_EL3", "mrs x16, scr_el3");
    UNDEF("SCTLR_EL12", "mrs x16, s3_5_c1_c0_0");
}

TEST(sys, unallocated_registers_are_undefined, "Base A64")
{
    UNDEF("S3_0_C2_C0_7", "mrs x16, s3_0_c2_c0_7");
    UNDEF("S3_0_C5_C2_7", "mrs x16, s3_0_c5_c2_7");
    UNDEF("S3_3_C4_C4_7", "mrs x16, s3_3_c4_c4_7");
    UNDEF("S3_7_C4_C2_7", "mrs x16, s3_7_c4_c2_7");
    UNDEF("write to CNTVCT_EL0", "msr s3_3_c14_c0_2, xzr");
}

TEST(sys, unallocated_instructions_are_undefined, "Base A64")
{
    UNDEF("SYS #0, C7, C5, #7", "sys #0, c7, c5, #7");
    UNDEF("SYS #0, C7, C10, #7", "sys #0, c7, c10, #7");
    UNDEF("SYS #5, C7, C14, #2", "sys #5, c7, c14, #2");
    UNDEF("SYS #0, C8, C7, #4", "sys #0, c8, c7, #4");
    UNDEF("SYSL", "sysl x16, #0, c7, c5, #0");
}

/* These belong to EL2, which does not exist here. */
TEST(sys, el2_tlbi_is_undefined, "Base A64")
{
    UNDEF("TLBI ALLE2", "tlbi alle2");
    UNDEF("TLBI VAE2", "tlbi vae2, xzr");
    UNDEF("TLBI VMALLS12E1", "tlbi vmalls12e1");
    UNDEF("TLBI IPAS2E1", "tlbi ipas2e1, xzr");
    UNDEF("AT S1E2R", "at s1e2r, xzr");
    UNDEF("AT S12E1R", "at s12e1r, xzr");
}

/* Pending interrupts, whether masked or not. */
TEST(sys, isr_el1, "Base A64")
{
    u64 v = ~0UL;
    TRY("mrs %0, isr_el1", A("+r"(v)), );
    EXPECT_NO_TRAP("MRS ISR_EL1");
    EXPECT_EQ("nothing is pending", v, 0);
    gic_on();
    write_sysreg("cntv_cval_el0", 0);
    write_sysreg("cntv_ctl_el0", 1);
    u64 start = count_now();
    do {
        TRY("mrs %0, isr_el1", A("+r"(v)), );
    } while (!trap.count && !(v & 0x80) && count_now() - start < ms(200));
    EXPECT_EQ("the timer interrupt is pending", v, 0x80);
}

/* RVBAR_EL1 exists if EL1 is the highest Exception level. */
TEST(sys, rvbar_el1, "Base A64")
{
    u64 pfr0 = read_sysreg("id_aa64pfr0_el1");
    if (pfr0 >> 8 & 0xFF) UNDEF("MRS RVBAR_EL1 below EL2 or EL3", "mrs x16, rvbar_el1");
    else RUNS("MRS RVBAR_EL1", "mrs x16, rvbar_el1");
}

TEST(sys, cache_registers, "Base A64")
{
    u64 clidr = read_sysreg("clidr_el1");
    for (u64 level = 0; level < 7; level++) {
        u64 type = clidr >> (3 * level) & 7;
        EXPECT("Ctype is a known value", type <= 4);
        if (!type) break;
        write_sysreg("csselr_el1", level << 1);
        RUNS("MRS CCSIDR_EL1", "mrs x16, ccsidr_el1");
    }
    RUNS("MRS AIDR_EL1", "mrs x16, aidr_el1");
    RUNS("MRS REVIDR_EL1", "mrs x16, revidr_el1");
    RUNS("ACTLR_EL1", "mrs x16, actlr_el1\n msr actlr_el1, x16");
    RUNS("AMAIR_EL1", "mrs x16, amair_el1\n msr amair_el1, x16");
    RUNS("AFSR0_EL1", "mrs x16, afsr0_el1\n msr afsr0_el1, x16");
    RUNS("AFSR1_EL1", "mrs x16, afsr1_el1\n msr afsr1_el1, x16");
}

TEST(sys, maintenance_instructions, "Base A64")
{
    RUNS("IC", "ic iallu\n ic ialluis\n adr x16, 98b\n ic ivau, x16");
    TRY("dc cvac, %0\n dc cvau, %0\n dc civac, %0\n dc ivac, %0", , A("r"(page_a)));
    EXPECT_NO_TRAP("DC by address");
    RUNS("DC by set and way", "mov x16, #0\n dc isw, x16\n dc csw, x16\n dc cisw, x16");
    RUNS("TLBI", "tlbi vmalle1\n tlbi vmalle1is\n tlbi vae1, xzr\n tlbi vae1is, xzr\n tlbi aside1, xzr\n"
                 "tlbi aside1is, xzr\n tlbi vaae1, xzr\n tlbi vaae1is, xzr\n tlbi vale1, xzr\n tlbi vale1is, xzr\n"
                 "tlbi vaale1, xzr\n tlbi vaale1is, xzr");
    RUNS("barriers", "dsb sy\n dsb ish\n dsb nshst\n dmb osh\n dmb ld\n isb\n clrex");
    RUNS("hints", "nop\n yield\n sev\n sevl\n hint #6\n hint #7\n hint #127");
}

TEST(sys, fpcr_fpsr, "FEAT_FP")
{
    u64 v;
    __asm__ volatile("msr s3_3_c4_c4_0, %1\n mrs %0, s3_3_c4_c4_0\n msr s3_3_c4_c4_0, xzr" : "=r"(v) : "r"(~0UL));
    EXPECT_EQ("FPCR.AHP, DN, FZ and RMode", v >> 22 & 0x1F, 0x1F);
    EXPECT_EQ("FPCR.FZ16 only with FEAT_FP16", v >> 19 & 1, ID_FIELD("id_aa64pfr0_el1", 16) == 1);
    EXPECT_EQ("FPCR bits 63:32", v >> 32, 0);
    __asm__ volatile("msr s3_3_c4_c4_1, %1\n mrs %0, s3_3_c4_c4_1\n msr s3_3_c4_c4_1, xzr" : "=r"(v) : "r"(~0UL));
    EXPECT_EQ("FPSR.QC", v >> 27 & 1, 1);
    EXPECT_EQ("FPSR exception flags", v & 0x9F, 0x9F);
}

/* ---- Debug registers ---- */

TEST(dbg, os_lock, "Base A64")
{
    write_sysreg("oslar_el1", 1);
    EXPECT_EQ("OSLSR_EL1.OSLK after locking", read_sysreg("oslsr_el1") >> 1 & 1, 1);
    write_sysreg("oslar_el1", 0);
    EXPECT_EQ("OSLSR_EL1.OSLK after unlocking", read_sysreg("oslsr_el1") >> 1 & 1, 0);
    EXPECT_EQ("OSLSR_EL1.OSLM", read_sysreg("oslsr_el1") & 9, 8);
}

TEST(dbg, registers_exist, "Base A64")
{
    RUNS("MDRAR_EL1", "mrs x16, mdrar_el1");
    RUNS("DBGCLAIMSET_EL1", "mrs x16, dbgclaimset_el1");
    RUNS("MDCCINT_EL1", "mrs x16, mdccint_el1");
    RUNS("OSDLR_EL1", "mrs x16, osdlr_el1");
    RUNS("MDCCSR_EL0", "mrs x16, mdccsr_el0");
}

TEST(dbg, authentication_status, "Base A64") { RUNS("DBGAUTHSTATUS_EL1", "mrs x16, dbgauthstatus_el1"); }

/* The architecture requires at least two breakpoints and two watchpoints. */
TEST(dbg, breakpoint_registers, "Base A64")
{
    EXPECT("at least 2 breakpoints", ID_FIELD("id_aa64dfr0_el1", 12) >= 1);
    EXPECT("at least 2 watchpoints", ID_FIELD("id_aa64dfr0_el1", 20) >= 1);
    write_sysreg("oslar_el1", 0);
    KEEPS("dbgbvr0_el1", 0x0000FFFFFFFFFFFCUL);
    KEEPS("dbgwvr0_el1", 0x0000FFFFFFFFFFFCUL);
    KEEPS("dbgbvr1_el1", 0x0000FFFFFFFFFFFCUL);
    KEEPS("dbgwvr1_el1", 0x0000FFFFFFFFFFFCUL);
}

EL0_CODE(el0_three, "add x1, x0, #1\n add x1, x1, #1\n str x1, [x0]");
TEST(dbg, software_step, "Base A64")
{
    u64 page = user_page(), code = el0_address(el0_three);
    write_sysreg("oslar_el1", 0);
    write_sysreg("mdscr_el1", 1); /* SS */
    for (u64 i = 0; i < 2; i++) {
        trap.count = 0;
        eret_to(code + 4 * i, (PSTATE_EL0 & ~0x200UL) | PSTATE_SS, 0, page);
        EXPECT_EQ("EC", ESR_EC(trap.esr), EC_STEP_EL0);
        EXPECT_EQ("IFSC", ESR_FSC(trap.esr), 0x22);
        EXPECT_EQ("one instruction ran", trap.elr, code + 4 * i + 4);
        EXPECT_EQ("SPSR.SS", trap.spsr >> 21 & 1, 0);
    }
}

TEST(dbg, hardware_breakpoint, "Base A64")
{
    u64 page = user_page(), code = el0_address(el0_three);
    write_sysreg("oslar_el1", 0);
    write_sysreg("dbgbvr0_el1", code + 4);
    write_sysreg("dbgbcr0_el1", 0xFUL << 5 | 2UL << 1 | 1); /* EL0, all bytes, enabled */
    write_sysreg("mdscr_el1", 1UL << 15);                   /* MDE */
    trap.count = 0;
    eret_to(code, PSTATE_EL0 & ~0x200UL, 0, page);
    EXPECT_EQ("EC", ESR_EC(trap.esr), EC_BREAKPOINT_EL0);
    EXPECT_EQ("ELR", trap.elr, code + 4);
    write_sysreg("dbgbcr0_el1", 0);
}

TEST(dbg, hardware_watchpoint, "Base A64")
{
    u64 page = user_page(), code = el0_address(el0_three);
    write_sysreg("oslar_el1", 0);
    write_sysreg("dbgwvr0_el1", page);
    write_sysreg("dbgwcr0_el1", 0xFFUL << 5 | 2UL << 3 | 2UL << 1 | 1); /* EL0, stores, 8 bytes, enabled */
    write_sysreg("mdscr_el1", 1UL << 15);
    trap.count = 0;
    eret_to(code, PSTATE_EL0 & ~0x200UL, 0, page);
    EXPECT_EQ("EC", ESR_EC(trap.esr), EC_WATCHPOINT_EL0);
    EXPECT_EQ("FAR", trap.far, page);
    EXPECT_EQ("WnR", ESR_WNR(trap.esr), 1);
    EXPECT_EQ("the store did not happen", *(volatile u64 *)page_a, 0);
    write_sysreg("dbgwcr0_el1", 0);
}
