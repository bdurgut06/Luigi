/* Exception entry and return, syndromes, and what EL0 may do. SPDX-License-Identifier: GPL-2.0-only */
#include "suite.h"

#define ADDR(label) ({ u64 _a; __asm__ volatile("adr %0, " label : "=r"(_a)); _a; })

TEST(exc, svc, "Base A64")
{
    u64 at;
    TRY("adr %0, 1f\n1: svc #0x1234", A("=&r"(at)), );
    EXPECT_EQ("ESR", trap.esr, (u64)EC_SVC << 26 | 1UL << 25 | 0x1234);
    EXPECT_EQ("ELR is the next instruction", trap.elr, at + 4);
    EXPECT_EQ("vector", trap.vec, 0x200);
}

TEST(exc, brk, "Base A64")
{
    u64 at;
    TRY("adr %0, 1f\n1: brk #0xbeef", A("=&r"(at)), );
    EXPECT_EQ("ESR", trap.esr, (u64)EC_BRK << 26 | 1UL << 25 | 0xBEEF);
    EXPECT_EQ("ELR is the instruction", trap.elr, at);
}

TEST(exc, udf, "Base A64")
{
    u64 at;
    TRY("adr %0, 1f\n1: .inst 0x0000cafe", A("=&r"(at)), );
    EXPECT_UNDEF("UDF");
    EXPECT_EQ("ELR is the instruction", trap.elr, at);
}

/* Without halting debug, HLT is UNDEFINED. */
TEST(exc, hlt_undefined, "Base A64") { UNDEF("HLT", "hlt #0"); }

/* DCPSx and DRPS only exist in Debug state. */
TEST(exc, debug_state_only, "Base A64")
{
    UNDEF("DCPS1", "dcps1");
    UNDEF("DCPS2", "dcps2");
    UNDEF("DCPS3", "dcps3");
    UNDEF("DRPS", "drps");
}

TEST(exc, vector_per_stack_pointer, "Base A64")
{
    TRY0("svc #1");
    EXPECT_EQ("EL1h", trap.vec, 0x200);
    TRY0("msr spsel, #0\n svc #2");
    __asm__ volatile("msr spsel, #1");
    EXPECT_EQ("EL1t", trap.vec, 0x000);
}

/* PSTATE goes to SPSR_EL1, and the handler starts with everything masked on SP_EL1. */
TEST(exc, pstate_on_entry, "Base A64")
{
    TRY("msr daifclr, #0xa\n mov x16, #0xa0000000\n msr nzcv, x16\n svc #0", , );
    __asm__ volatile("msr daifset, #0xf");
    EXPECT_EQ("SPSR.NZCV", trap.spsr >> 28 & 0xF, 0xA);
    EXPECT_EQ("SPSR.DAIF", trap.spsr >> 6 & 0xF, 0x5);
    EXPECT_EQ("SPSR.M", trap.spsr & 0x1F, 5);
    EXPECT_EQ("DAIF in the handler", trap.daif, 0x3C0);
    EXPECT_EQ("SPSel in the handler", trap.spsel, 1);
}

/* ERET restores flags, masks and the stack pointer selection. */
TEST(exc, eret_restores_pstate, "Base A64")
{
    u64 nzcv, daif, spsel;
    __asm__ volatile("adr x9, 1f\n msr elr_el1, x9\n msr spsr_el1, %3\n eret\n"
                     "1: mrs %0, nzcv\n mrs %1, daif\n mrs %2, spsel\n msr spsel, #1\n msr daifset, #0xf"
                     : "=&r"(nzcv), "=&r"(daif), "=&r"(spsel)
                     : "r"(0x60000000UL | 0x140 | 4) : "x9", "cc", "memory");
    EXPECT_EQ("NZCV", nzcv, 0x60000000);
    EXPECT_EQ("DAIF", daif, 0x140);
    EXPECT_EQ("SPSel", spsel, 0);
}

EL0_CODE(el0_nop, "nop");
static void check_illegal_return(u64 mode)
{
    /* If the return works by mistake, this code ends the test with an SVC. */
    u64 target = (u64)el0_nop;
    trap.count = 0;
    eret_to(target, 0x3C0 | mode, 0, 0);
    EXPECT_EQ("one exception", trap.count, 1);
    EXPECT_EQ("EC is Illegal Execution state", ESR_EC(trap.esr), EC_ILLEGAL);
    EXPECT_EQ("ISS", ESR_ISS(trap.esr), 0);
    EXPECT_EQ("ELR is the return address", trap.elr, target);
    EXPECT_EQ("SPSR.IL", trap.spsr >> 20 & 1, 1);
    EXPECT_EQ("the Exception level stays", trap.vec, 0x200);
}

/* A return to a mode that does not exist sets PSTATE.IL and stays at EL1; the next instruction then faults. */
TEST(exc, illegal_return_reserved_mode, "Base A64") { check_illegal_return(1); }

TEST(exc, illegal_return_to_higher_el, "Base A64")
{
    SKIP_UNLESS(ID_FIELD("id_aa64pfr0_el1", 8) == 0, "EL2 is implemented");
    check_illegal_return(9);
}

/* SPSR_EL1.IL = 1 makes the first instruction after ERET fault. */
TEST(exc, illegal_state_from_spsr, "Base A64")
{
    trap.count = 0;
    eret_to(ADDR("1f"), PSTATE_EL1H | PSTATE_IL, 0, 0);
    __asm__ volatile("b 2f\n1: svc #0\n2:");
    EXPECT_EQ("EC", ESR_EC(trap.esr), EC_ILLEGAL);
}

TEST(exc, pc_alignment, "Base A64")
{
    u64 target = (u64)page_a + 2;
    TRY("br %0", , A("r"(target)));
    EXPECT_EQ("BR: EC", ESR_EC(trap.esr), EC_PC_ALIGN);
    EXPECT_EQ("BR: ISS", ESR_ISS(trap.esr), 0);
    EXPECT_EQ("BR: ELR", trap.elr, target);
    EXPECT_EQ("BR: FAR", trap.far, target);
    trap.count = 0;
    eret_to(target + 1, PSTATE_EL1H, 0, 0);
    EXPECT_EQ("ERET: EC", ESR_EC(trap.esr), EC_PC_ALIGN);
    EXPECT_EQ("ERET: ELR", trap.elr, target + 1);
}

/* With SPSel = 0 the handler still has an aligned stack. */
#define SP0_LOAD "msr spsel, #0\n mov sp, %0\n ldr x16, [sp]"
TEST(exc, sp_alignment_el1, "Base A64")
{
    u64 sp = (u64)page_a + 8;
    sctlr_set(SCTLR_SA);
    TRY(SP0_LOAD, , A("r"(sp)));
    __asm__ volatile("msr spsel, #1");
    EXPECT_EQ("EC", ESR_EC(trap.esr), EC_SP_ALIGN);
    EXPECT_EQ("ISS", ESR_ISS(trap.esr), 0);
    sctlr_clear(SCTLR_SA);
    TRY(SP0_LOAD, , A("r"(sp)));
    __asm__ volatile("msr spsel, #1");
    EXPECT_NO_TRAP("SA = 0");
}

EL0_CODE(el0_misaligned_sp, "add x1, x0, #24\n mov sp, x1\n str x0, [sp]\n ldr x2, [sp]");
TEST(exc, sp_alignment_el0, "Base A64")
{
    u64 page = user_page();
    sctlr_set(SCTLR_SA0);
    run_el0(el0_misaligned_sp, page);
    EXPECT_EQ("EC", ESR_EC(trap.esr), EC_SP_ALIGN);
    EXPECT_EQ("vector", trap.vec, 0x400);
    sctlr_clear(SCTLR_SA0);
    run_el0(el0_misaligned_sp, page);
    EXPECT_EL0_DONE("SA0 = 0");
    EXPECT_EQ("the load works", trap.regs[2], page);
}

/* ---- EL0 ---- */

EL0_CODE(el0_svc, "add x0, x0, #1\n svc #0x55");
EL0_CODE(el0_brk, "brk #7");
TEST(exc, from_el0, "Base A64")
{
    run_el0(el0_svc, 41);
    EXPECT_EQ("SVC: ESR", trap.esr, (u64)EC_SVC << 26 | 1UL << 25 | 0x55);
    EXPECT_EQ("SVC: vector", trap.vec, 0x400);
    EXPECT_EQ("SVC: SPSR", trap.spsr & 0x3FF, PSTATE_EL0);
    EXPECT_EQ("SVC: x0", trap.regs[0], 42);
    run_el0(el0_brk, 0);
    EXPECT_EQ("BRK: ESR", trap.esr, (u64)EC_BRK << 26 | 1UL << 25 | 7);
}

#define EL0_UNDEF(name, code) \
    EL0_CODE(el0_##name, code); \
    static void check_##name(void) { run_el0(el0_##name, 0); EXPECT_UNDEF(code " at EL0"); }
EL0_UNDEF(eret, "eret")
EL0_UNDEF(hvc, "hvc #0")
EL0_UNDEF(smc, "smc #0")
EL0_UNDEF(hlt, "hlt #0")
EL0_UNDEF(spsel_imm, "msr spsel, #0")
EL0_UNDEF(spsel, "mrs x0, spsel")
EL0_UNDEF(currentel, "mrs x0, currentel")
EL0_UNDEF(sctlr_read, "mrs x0, sctlr_el1")
EL0_UNDEF(sctlr_write, "msr sctlr_el1, x0")
EL0_UNDEF(vbar, "msr vbar_el1, x0")
EL0_UNDEF(tpidrro, "msr tpidrro_el0, x0")
EL0_UNDEF(cntfrq, "msr cntfrq_el0, x0")
EL0_UNDEF(tlbi, "tlbi vmalle1")
EL0_UNDEF(at, "at s1e1r, x0")
EL0_UNDEF(ic_iallu, "ic iallu")
EL0_UNDEF(dc_ivac, "dc ivac, x0")
EL0_UNDEF(dc_isw, "dc isw, x0")
TEST(exc, el0_undefined, "Base A64")
{
    /* No control bit may open these. */
    sctlr_set(SCTLR_UMA | SCTLR_DZE | SCTLR_UCT | SCTLR_NTWI | SCTLR_NTWE | SCTLR_UCI);
    write_sysreg("cntkctl_el1", 0x303);
    check_eret(), check_hvc(), check_smc(), check_spsel_imm(), check_spsel(), check_currentel();
    check_sctlr_read(), check_sctlr_write(), check_vbar(), check_tpidrro(), check_cntfrq();
    check_tlbi(), check_at(), check_ic_iallu(), check_dc_ivac(), check_dc_isw();
}

TEST(exc, hlt_undefined_el0, "Base A64") { check_hlt(); }

/* ESR of a trapped MRS (`read` = 1), MSR or SYS that names x5. */
static u64 sysreg_esr(u64 op0, u64 op1, u64 crn, u64 crm, u64 op2, u64 rt, u64 read)
{
    return (u64)EC_SYSREG << 26 | 1UL << 25 | op0 << 20 | op2 << 17 | op1 << 14 | crn << 10 | rt << 5 | crm << 1 | read;
}

/* Each control bit of SCTLR_EL1 and CNTKCTL_EL1 decides between a trap and an access. */
#define EL0_CONTROL(name, code) EL0_CODE(el0c_##name, "adrp x5, __el0text\n add x5, x5, :lo12:__el0text\n" code)
EL0_CONTROL(daif_read, "mrs x5, daif");
EL0_CONTROL(daifset, "msr daifset, #2");
EL0_CONTROL(ctr, "mrs x5, ctr_el0");
EL0_CONTROL(zva, "mov x5, x0\n dc zva, x5");
EL0_CONTROL(cvau, "dc cvau, x5");
EL0_CONTROL(cvac, "dc cvac, x5");
EL0_CONTROL(civac, "dc civac, x5");
EL0_CONTROL(ivau, "ic ivau, x5");
EL0_CONTROL(cntvct, "mrs x5, cntvct_el0");
EL0_CONTROL(cntpct, "mrs x5, cntpct_el0");
EL0_CONTROL(cntfrq, "mrs x5, cntfrq_el0");
EL0_CONTROL(cntv_ctl, "mrs x5, cntv_ctl_el0");
EL0_CONTROL(cntp_cval, "mrs x5, cntp_cval_el0");

static u64 control_page;
static void check_sctlr_control(const char *code, u64 bit, u64 esr)
{
    sctlr_clear(bit);
    run_el0(code, control_page);
    EXPECT_EQ("SCTLR_EL1 bit clear: ESR", trap.esr, esr);
    sctlr_set(bit);
    run_el0(code, control_page);
    EXPECT_EL0_DONE("SCTLR_EL1 bit set");
}

TEST(exc, el0_sctlr_controls, "Base A64")
{
    control_page = user_page();
    check_sctlr_control(el0c_daif_read, SCTLR_UMA, sysreg_esr(3, 3, 4, 2, 1, 5, 1));
    check_sctlr_control(el0c_ctr, SCTLR_UCT, sysreg_esr(3, 3, 0, 0, 1, 5, 1));
    check_sctlr_control(el0c_zva, SCTLR_DZE, sysreg_esr(1, 3, 7, 4, 1, 5, 0));
    check_sctlr_control(el0c_cvau, SCTLR_UCI, sysreg_esr(1, 3, 7, 11, 1, 5, 0));
    check_sctlr_control(el0c_cvac, SCTLR_UCI, sysreg_esr(1, 3, 7, 10, 1, 5, 0));
    check_sctlr_control(el0c_civac, SCTLR_UCI, sysreg_esr(1, 3, 7, 14, 1, 5, 0));
    check_sctlr_control(el0c_ivau, SCTLR_UCI, sysreg_esr(1, 3, 7, 5, 1, 5, 0));
}

TEST(exc, el0_daifset_control, "Base A64")
{
    check_sctlr_control(el0c_daifset, SCTLR_UMA, sysreg_esr(0, 3, 4, 2, 6, 31, 0));
}

static void check_timer_control(const char *code, u64 bit, u64 esr)
{
    write_sysreg("cntkctl_el1", 0x303 & ~bit);
    run_el0(code, 0);
    EXPECT_EQ("CNTKCTL_EL1 bit clear: ESR", trap.esr, esr);
    write_sysreg("cntkctl_el1", bit);
    run_el0(code, 0);
    EXPECT_EL0_DONE("CNTKCTL_EL1 bit set");
}

TEST(exc, el0_timer_controls, "Base A64")
{
    check_timer_control(el0c_cntvct, 1 << 1, sysreg_esr(3, 3, 14, 0, 2, 5, 1));
    check_timer_control(el0c_cntpct, 1 << 0, sysreg_esr(3, 3, 14, 0, 1, 5, 1));
    check_timer_control(el0c_cntfrq, 3 << 0, sysreg_esr(3, 3, 14, 0, 0, 5, 1));
    check_timer_control(el0c_cntv_ctl, 1 << 8, sysreg_esr(3, 3, 14, 3, 1, 5, 1));
    check_timer_control(el0c_cntp_cval, 1 << 9, sysreg_esr(3, 3, 14, 2, 2, 5, 1));
}

EL0_CODE(el0_wfi, "wfi");
TEST(exc, el0_wfi_trap, "Base A64")
{
    sctlr_clear(SCTLR_NTWI);
    run_el0(el0_wfi, 0);
    EXPECT_EQ("ESR", trap.esr, 0x01UL << 26 | 1UL << 25 | 1UL << 24 | 0xEUL << 20);
}

/* ---- FP and AdvSIMD traps ---- */

EL0_CODE(el0_fmov, ".arch_extension fp\n fmov d0, xzr");
EL0_CODE(el0_ldrq, ".arch_extension fp\n mov x1, sp\n ldr q0, [x1, #-16]");
#define ESR_FP (0x07UL << 26 | 1UL << 25 | 1UL << 24 | 0xEUL << 20)
#define EL1_FMOV ".arch_extension fp\n fmov d0, xzr"
TEST(exc, fp_trap, "FEAT_FP")
{
    for (u64 fpen = 0; fpen < 4; fpen++) {
        write_sysreg("cpacr_el1", fpen << 20);
        TRY0(EL1_FMOV);
        EXPECT_EQ("EL1: ESR", trap.count ? trap.esr : 0, fpen & 1 ? 0 : ESR_FP);
        run_el0(el0_fmov, 0);
        if (fpen == 3) EXPECT_EL0_DONE("EL0");
        else EXPECT_EQ("EL0: ESR", trap.esr, ESR_FP);
    }
    write_sysreg("cpacr_el1", 0);
    run_el0(el0_ldrq, 0);
    EXPECT_EQ("LDR Q: ESR", trap.esr, ESR_FP);
    TRY0("mrs x16, s3_3_c4_c4_0");
    EXPECT_EQ("MRS FPCR: ESR", trap.esr, ESR_FP);
}

/* An UNDEFINED encoding in the FP space is UNDEFINED even if FP is off. */
TEST(exc, fp_trap_after_undefined, "FEAT_FP")
{
    write_sysreg("cpacr_el1", 0);
    UNDEF("FMOV with ftype = 10", ".inst 0x1ea04020");
}
