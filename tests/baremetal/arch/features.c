/* Features of ARMv8.1-A and ARMv8.2-A, and the optional ones of ARMv8.0-A, that EL1 can see and that are not plain
 * data processing (test vectors cover those). Each test looks at the ID register first. If the feature is there, it
 * has to work. If not, its registers and instructions have to be UNDEFINED and its control bits have no effect.
 * SPDX-License-Identifier: GPL-2.0-only */
#include "suite.h"

#define KERNEL_RW (NORMAL | D_PXN | D_UXN)
#define USER_RW   (NORMAL | D_USER | D_PXN | D_UXN)
#define LOAD(va)  TRY("ldr x16, [%0]", , A("r"(va)))
#define STORE(va) TRY("str xzr, [%0]", , A("r"(va)))
#define PSTATE_PAN "s3_0_c4_c2_3"
#define PSTATE_UAO "s3_0_c4_c2_4"
#define SET_PAN    ".inst 0xd500419f"
#define CLEAR_PAN  ".inst 0xd500409f"
#define SET_UAO    ".inst 0xd500417f"

TEST(v80, crc32, "FEAT_CRC32")
{
    if (ID_FIELD("id_aa64isar0_el1", 16)) {
        u64 v;
        __asm__ volatile(".arch_extension crc\n crc32x %w0, wzr, %1" : "=r"(v) : "r"(0x8000000000000000UL));
        EXPECT_EQ("CRC32X", v, 0xEDB88320);
    } else {
        UNDEF("CRC32X", ".inst 0x9ac24c20");
    }
}

TEST(v80, crypto, "FEAT_AES")
{
    u64 isar0 = read_sysreg("id_aa64isar0_el1");
#define ONE(what, field, min, insn) \
    if ((isar0 >> (field) & 0xF) >= (min)) RUNS(what, ".inst " insn); else UNDEF(what, ".inst " insn)
    ONE("AESE", 4, 1, "0x4e284820");
    ONE("PMULL 1Q", 4, 2, "0x0ee2e020");
    ONE("SHA1C", 8, 1, "0x5e020020");
    ONE("SHA256H", 12, 1, "0x5e024020");
}

TEST(v80, pmu, "FEAT_PMUv3")
{
    u64 v = ID_FIELD("id_aa64dfr0_el1", 8);
    if (v == 0 || v == 0xF) {
        UNDEF("PMCR_EL0", "mrs x16, pmcr_el0");
        UNDEF("PMCCNTR_EL0", "mrs x16, pmccntr_el0");
        UNDEF("PMINTENSET_EL1", "mrs x16, pmintenset_el1");
        return;
    }
    write_sysreg("pmcr_el0", 1UL << 6 | 4 | 1); /* 64-bit cycle counter, reset it, enable */
    write_sysreg("pmccfiltr_el0", 0);
    write_sysreg("pmcntenset_el0", 1UL << 31);
    u64 a = read_sysreg("pmccntr_el0");
    for (int i = 0; i < 10000; i++) __asm__ volatile("nop");
    isb();
    EXPECT("the cycle counter counts", read_sysreg("pmccntr_el0") > a);
}

TEST(v80, asid16, "FEAT_ASID16")
{
    mmu_on();
    /* With 8-bit ASIDs, bits 15:8 have to be ignored by lookups, which software cannot see; with 16 bits they count. */
    SKIP_UNLESS(ID_FIELD("id_aa64mmfr0_el1", 4) == 2, "8-bit ASIDs");
    write_sysreg("tcr_el1", TCR_BASE | 1UL << 36);
    *(volatile u64 *)page_a = 1, *(volatile u64 *)page_b = 2;
    u64 va = map(0, page_a, KERNEL_RW | D_NG);
    write_sysreg("ttbr0_el1", (u64)tt.l0 | 0x0101UL << 48);
    EXPECT_EQ("ASID 0x101", *(volatile u64 *)va, 1);
    tt.l3[0] = (u64)page_b | KERNEL_RW | D_NG | D_PAGE;
    dsb();
    write_sysreg("ttbr0_el1", (u64)tt.l0 | 0x0201UL << 48);
    EXPECT_EQ("ASID 0x201", *(volatile u64 *)va, 2);
}

TEST(v80, ssbs, "FEAT_SSBS")
{
    if (ID_FIELD("id_aa64pfr1_el1", 4) >= 2) RUNS("PSTATE.SSBS", "mrs x16, s3_3_c4_c2_6\n msr s3_3_c4_c2_6, x16");
    else if (ID_FIELD("id_aa64pfr1_el1", 4) == 0) UNDEF("PSTATE.SSBS", "mrs x16, s3_3_c4_c2_6");
}

TEST(v80, sb, "FEAT_SB")
{
    if (ID_FIELD("id_aa64isar1_el1", 36)) RUNS("SB", ".inst 0xd50330ff");
    else UNDEF("SB", ".inst 0xd50330ff");
}

TEST(v80, specres, "FEAT_SPECRES")
{
    if (ID_FIELD("id_aa64isar1_el1", 40)) RUNS("CFP RCTX", "sys #3, c7, c3, #4, xzr");
    else UNDEF("CFP RCTX", "sys #3, c7, c3, #4, xzr");
}

/* ---- ARMv8.1-A ---- */

TEST(v81, lse_atomics, "FEAT_LSE")
{
    if (ID_FIELD("id_aa64isar0_el1", 20) < 2) {
        UNDEF("LDADD", ".inst 0xf8210002");
        UNDEF("CAS", ".inst 0xc8a17c02");
        return;
    }
    mmu_on();
    u64 va = map(0, page_a, KERNEL_RW), old;
    *(volatile u64 *)va = 40;
    __asm__ volatile(".arch_extension lse\n ldaddal %2, %0, [%1]" : "=r"(old) : "r"(va), "r"(2UL) : "memory");
    EXPECT_EQ("LDADDAL: old value", old, 40);
    EXPECT_EQ("LDADDAL: new value", *(volatile u64 *)va, 42);
    TRY(".arch_extension lse\n ldadd xzr, x16, [%0]", , A("r"(TVA + 4096)));
    EXPECT_EQ("fault: EC", ESR_EC(trap.esr), EC_DABT_EL1);
    EXPECT_EQ("fault: DFSC", ESR_FSC(trap.esr), 7);
    map(0, page_a, KERNEL_RW | D_RO);
    TRY(".arch_extension lse\n ldadd xzr, x16, [%0]", , A("r"(va)));
    EXPECT_EQ("read-only page: DFSC", ESR_FSC(trap.esr), 0x0F);
    EXPECT_EQ("read-only page: WnR", ESR_WNR(trap.esr), 1);
}

TEST(v81, lse_alignment, "FEAT_LSE")
{
    SKIP_UNLESS(ID_FIELD("id_aa64isar0_el1", 20) >= 2, "no FEAT_LSE");
    mmu_on();
    /* Across 16 bytes, which FEAT_LSE2 does not allow either. */
    u64 va = map(0, page_a, KERNEL_RW) + 13;
    TRY(".arch_extension lse\n ldadd xzr, x16, [%0]", , A("r"(va)));
    EXPECT_EQ("LDADD: DFSC", trap.count ? ESR_FSC(trap.esr) : 0, FSC_ALIGNMENT);
    EXPECT_EQ("LDADD: FAR", trap.far, va);
    TRY(".arch_extension lse\n mov x16, #0\n cas x16, xzr, [%0]", , A("r"(va)));
    EXPECT_EQ("CAS: DFSC", trap.count ? ESR_FSC(trap.esr) : 0, FSC_ALIGNMENT);
}

TEST(v81, pan, "FEAT_PAN")
{
    if (!ID_FIELD("id_aa64mmfr1_el1", 20)) {
        UNDEF("MRS PAN", "mrs x16, " PSTATE_PAN);
        UNDEF("MSR PAN, #1", SET_PAN);
        return;
    }
    mmu_on();
    u64 va = map(0, page_a, USER_RW);
    LOAD(va);
    EXPECT_NO_TRAP("PAN = 0");
    TRY0(SET_PAN);
    EXPECT_NO_TRAP("MSR PAN, #1");
    EXPECT_EQ("MRS PAN", read_sysreg(PSTATE_PAN), 1UL << 22);
    LOAD(va);
    EXPECT_EQ("PAN = 1: DFSC", trap.count ? ESR_FSC(trap.esr) : 0, 0x0F);
    /* The exception saved PAN, and the handler returned with it clear. Set it again for LDTR. */
    EXPECT_EQ("SPSR.PAN", trap.spsr >> 22 & 1, 1);
    TRY(SET_PAN "\n ldtr x16, [%0]\n" CLEAR_PAN, , A("r"(va)));
    EXPECT_NO_TRAP("LDTR with PAN = 1");
    /* SCTLR_EL1.SPAN = 0 sets PAN on exceptions to EL1; SPAN = 1 keeps it. */
    sctlr_clear(1UL << 23);
    u64 in_handler;
    __asm__ volatile(CLEAR_PAN "\n adr x16, 1f\n msr vbar_el1, x16\n isb\n svc #0\n b 2f\n"
                     ".balign 2048\n1: .skip 0x200\n mrs %0, " PSTATE_PAN "\n eret\n .balign 128\n2:\n"
                     "adrp x16, vector_table\n add x16, x16, :lo12:vector_table\n msr vbar_el1, x16\n isb"
                     : "=&r"(in_handler) :: "x16", "memory", "cc");
    EXPECT_EQ("PAN in the handler with SPAN = 0", in_handler, 1UL << 22);
}

TEST(v81, lor_registers, "FEAT_LOR")
{
    if (ID_FIELD("id_aa64mmfr1_el1", 16)) {
        RUNS("LORID_EL1", "mrs x16, s3_0_c10_c4_7");
        RUNS("LORC_EL1", "msr s3_0_c10_c4_3, xzr\n mrs x16, s3_0_c10_c4_3");
        RUNS("LORSA_EL1", "msr s3_0_c10_c4_0, xzr\n msr s3_0_c10_c4_1, xzr\n msr s3_0_c10_c4_2, xzr");
    } else {
        UNDEF("LORID_EL1", "mrs x16, s3_0_c10_c4_7");
        UNDEF("LORC_EL1", "msr s3_0_c10_c4_3, xzr");
    }
}

/* TCR_EL1.HPD0 turns the permissions in table descriptors off. Without FEAT_HPDS the bit is RES0. */
TEST(v81, hierarchical_permission_disable, "FEAT_HPDS")
{
    mmu_on();
    u64 va = map(0, page_a, KERNEL_RW);
    tt.l2[0] |= D_APT_RO;
    write_sysreg("tcr_el1", TCR_BASE | TCR_HPD0);
    tlbi_all();
    STORE(va);
    EXPECT_EQ("faults", trap.count, ID_FIELD("id_aa64mmfr1_el1", 12) ? 0 : 1);
}

TEST(v81, hardware_access_flag, "FEAT_HAFDBS")
{
    mmu_on();
    write_sysreg("tcr_el1", TCR_BASE | TCR_HA);
    u64 va = map(0, page_a, KERNEL_RW & ~D_AF);
    LOAD(va);
    if (ID_FIELD("id_aa64mmfr1_el1", 0)) {
        EXPECT_NO_TRAP("TCR_EL1.HA = 1");
        EXPECT_EQ("AF is set in memory", tt.l3[0] >> 10 & 1, 1);
    } else {
        EXPECT_EQ("DFSC", ESR_FSC(trap.esr), 0x0B);
        EXPECT_EQ("AF is not set in memory", tt.l3[0] >> 10 & 1, 0);
    }
}

/* ---- ARMv8.2-A ---- */

TEST(v82, dc_cvap, "FEAT_DPB")
{
    if (ID_FIELD("id_aa64isar1_el1", 0) >= 1) TRY("sys #3, c7, c12, #1, %0", , A("r"(page_a)));
    else { UNDEF("DC CVAP", "sys #3, c7, c12, #1, xzr"); return; }
    EXPECT_NO_TRAP("DC CVAP");
}

TEST(v82, dc_cvadp, "FEAT_DPB2")
{
    if (ID_FIELD("id_aa64isar1_el1", 0) >= 2) TRY("sys #3, c7, c13, #1, %0", , A("r"(page_a)));
    else { UNDEF("DC CVADP", "sys #3, c7, c13, #1, xzr"); return; }
    EXPECT_NO_TRAP("DC CVADP");
}

TEST(v82, at_with_pan, "FEAT_PAN2")
{
    if (ID_FIELD("id_aa64mmfr1_el1", 20) < 2) {
        UNDEF("AT S1E1RP", "sys #0, c7, c9, #0, xzr");
        UNDEF("AT S1E1WP", "sys #0, c7, c9, #1, xzr");
        return;
    }
    mmu_on();
    u64 va = map(0, page_a, USER_RW), par;
    __asm__ volatile(SET_PAN "\n sys #0, c7, c9, #0, %1\n isb\n mrs %0, par_el1\n" CLEAR_PAN : "=r"(par) : "r"(va));
    EXPECT_EQ("AT S1E1RP with PAN = 1", par & 0x7F, 0x0F << 1 | 1);
    __asm__ volatile("sys #0, c7, c9, #0, %1\n isb\n mrs %0, par_el1" : "=r"(par) : "r"(va));
    EXPECT_EQ("AT S1E1RP with PAN = 0", par & 1, 0);
    __asm__ volatile(SET_PAN "\n at s1e1r, %1\n isb\n mrs %0, par_el1\n" CLEAR_PAN : "=r"(par) : "r"(va));
    EXPECT_EQ("AT S1E1R ignores PAN", par & 1, 0);
}

TEST(v82, uao, "FEAT_UAO")
{
    if (!ID_FIELD("id_aa64mmfr2_el1", 4)) {
        UNDEF("MRS UAO", "mrs x16, " PSTATE_UAO);
        UNDEF("MSR UAO, #1", SET_UAO);
        return;
    }
    mmu_on();
    u64 va = map(0, page_a, KERNEL_RW);
    TRY("ldtr x16, [%0]", , A("r"(va)));
    EXPECT_EQ("UAO = 0: DFSC", trap.count ? ESR_FSC(trap.esr) : 0, 0x0F);
    TRY(SET_UAO "\n ldtr x16, [%0]\n mrs x16, " PSTATE_UAO, , A("r"(va)));
    EXPECT_NO_TRAP("LDTR with UAO = 1 is an EL1 access");
}

/* TTBR0_EL1.CnP must not change the table address. */
TEST(v82, common_not_private, "FEAT_TTCNP")
{
    SKIP_UNLESS(ID_FIELD("id_aa64mmfr2_el1", 0), "no FEAT_TTCNP");
    mmu_on();
    *(volatile u64 *)page_a = 8;
    u64 va = map(0, page_a, KERNEL_RW);
    write_sysreg("ttbr0_el1", (u64)tt.l0 | 1);
    tlbi_all();
    EXPECT_EQ("load", *(volatile u64 *)va, 8);
}

/* Unprivileged accesses to one half of the address space fault at level 0, whatever the tables say. */
EL0_CODE(el0_e0pd_load, "ldr x1, [x0]");
EL0_CODE(el0_e0pd_jump, "br x0");
TEST(v82, unprivileged_walks_disabled, "FEAT_E0PD")
{
    SKIP_UNLESS(ID_FIELD("id_aa64mmfr2_el1", 60), "no FEAT_E0PD");
    mmu_on();
    map_el0_code();
    *(volatile u64 *)page_a = 5;
    u64 low = map(0, page_a, NORMAL | D_USER | D_PXN), high = low | 0xFFFF000000000000UL, par, v = 0;
    const u64 dabt = (u64)EC_DABT_EL0 << 26 | 1UL << 25 | 4, iabt = (u64)EC_IABT_EL0 << 26 | 1UL << 25 | 4;

    /* Everything is allowed first, so that cached translations exist. */
    run_el0(el0_e0pd_load, high);
    EXPECT_EL0_DONE("E0PD1 = 0: load");
    EXPECT_EQ("E0PD1 = 0: loaded", trap.regs[1], 5);
    TRY("ldtr %0, [%1]", A("=&r"(v)), A("r"(high)));
    EXPECT_NO_TRAP("E0PD1 = 0: LDTR");
    EXPECT_EQ("E0PD1 = 0: LDTR result", v, 5);

    write_sysreg("tcr_el1", TCR_BASE | TCR_E0PD1);
    tlbi_all();
    run_el0(el0_e0pd_load, high);
    EXPECT_EQ("E0PD1 = 1: load: ESR", trap.esr, dabt);
    EXPECT_EQ("E0PD1 = 1: load: FAR", trap.far, high);
    run_el0(el0_e0pd_load, high + 4096);
    EXPECT_EQ("E0PD1 = 1: a page that is not mapped looks the same", trap.esr, dabt);
    run_el0(el0_e0pd_jump, high);
    EXPECT_EQ("E0PD1 = 1: fetch: ESR", trap.esr, iabt);
    TRY("ldtr x16, [%0]", , A("r"(high)));
    EXPECT_EQ("E0PD1 = 1: LDTR: DFSC", trap.count ? ESR_FSC(trap.esr) : 0, 4);
    TRY("sttr xzr, [%0]", , A("r"(high)));
    EXPECT_EQ("E0PD1 = 1: STTR: DFSC", trap.count ? ESR_FSC(trap.esr) : 0, 4);
    __asm__ volatile("at s1e0r, %1\n isb\n mrs %0, par_el1" : "=r"(par) : "r"(high));
    EXPECT_EQ("E0PD1 = 1: AT S1E0R", par & 0x7F, 4 << 1 | 1);
    TRY("ldr %0, [%1]", A("=&r"(v)), A("r"(high)));
    EXPECT_NO_TRAP("E0PD1 = 1: EL1 load");
    run_el0(el0_e0pd_load, low);
    EXPECT_EL0_DONE("E0PD1 = 1: load from the low half");

    write_sysreg("tcr_el1", TCR_BASE | TCR_E0PD0);
    tlbi_all();
    TRY("ldtr x16, [%0]", , A("r"(low)));
    EXPECT_EQ("E0PD0 = 1: LDTR: DFSC", trap.count ? ESR_FSC(trap.esr) : 0, 4);
    TRY("ldtr %0, [%1]", A("=&r"(v)), A("r"(high)));
    EXPECT_NO_TRAP("E0PD0 = 1: LDTR from the high half");
    TRY("ldr %0, [%1]", A("=&r"(v)), A("r"(low)));
    EXPECT_NO_TRAP("E0PD0 = 1: EL1 load");
}

TEST(v82, ras, "FEAT_RAS")
{
    RUNS("ESB is a hint without FEAT_RAS", "hint #16");
    if (ID_FIELD("id_aa64pfr0_el1", 28)) {
        RUNS("DISR_EL1", "msr s3_0_c12_c1_1, xzr\n mrs x16, s3_0_c12_c1_1");
        RUNS("ERRIDR_EL1", "mrs x16, s3_0_c5_c3_0");
    } else {
        UNDEF("DISR_EL1", "mrs x16, s3_0_c12_c1_1");
        UNDEF("ERRIDR_EL1", "mrs x16, s3_0_c5_c3_0");
    }
}

TEST(v82, statistical_profiling, "FEAT_SPE")
{
    if (!ID_FIELD("id_aa64dfr0_el1", 32)) UNDEF("PMSCR_EL1", "mrs x16, s3_0_c9_c9_0");
    else RUNS("PMSCR_EL1", "mrs x16, s3_0_c9_c9_0");
}

TEST(v82, cfinv, "FEAT_FlagM")
{
    if (ID_FIELD("id_aa64isar0_el1", 52)) {
        u64 v;
        __asm__ volatile("msr nzcv, xzr\n .inst 0xd500401f\n mrs %0, nzcv" : "=r"(v)::"cc");
        EXPECT_EQ("CFINV", v, 1UL << 29);
    } else {
        UNDEF("CFINV", ".inst 0xd500401f");
    }
}

TEST(v82, sve, "FEAT_SVE")
{
    SKIP_UNLESS(!ID_FIELD("id_aa64pfr0_el1", 32), "SVE is implemented; Luigi does not aim for it");
    UNDEF("ADD Z0.S", ".inst 0x04a20020");
    UNDEF("ZCR_EL1", "mrs x16, s3_0_c1_c2_0");
}

/* 52-bit addresses need 64 KiB pages in ARMv8.2, so without FEAT_LVA a T1SZ below 16 must not widen the range. */
TEST(v82, large_addresses, "FEAT_LVA")
{
    SKIP_UNLESS(!ID_FIELD("id_aa64mmfr2_el1", 16), "FEAT_LVA is implemented");
    mmu_on();
    LOAD(0xFFF7000000000000UL);
    EXPECT_EQ("DFSC", ESR_FSC(trap.esr), 4);
}

/* ---- Later versions: must not be there by accident ---- */

TEST(later, tlbi_outer_shareable_and_range, "Base A64")
{
    u64 v = ID_FIELD("id_aa64isar0_el1", 56);
    if (v >= 1) RUNS("TLBI VMALLE1OS", "sys #0, c8, c1, #0"); else UNDEF("TLBI VMALLE1OS", "sys #0, c8, c1, #0");
    if (v >= 2) RUNS("TLBI RVAE1", "sys #0, c8, c6, #1, xzr"); else UNDEF("TLBI RVAE1", "sys #0, c8, c6, #1, xzr");
}

TEST(later, registers_of_other_features, "Base A64")
{
    if (!ID_FIELD("id_aa64pfr0_el1", 48)) UNDEF("DIT", "mrs x16, s3_3_c4_c2_5");
    if (!ID_FIELD("id_aa64isar0_el1", 60)) UNDEF("RNDR", "mrs x16, s3_3_c2_c4_0");
    if (!ID_FIELD("id_aa64pfr1_el1", 8)) UNDEF("GCR_EL1", "mrs x16, s3_0_c1_c0_6");
    if (!(read_sysreg("id_aa64isar1_el1") & 0xFF000FF0UL) && !ID_FIELD("id_aa64isar2_el1", 8) &&
        !ID_FIELD("id_aa64isar2_el1", 12))
        UNDEF("APIAKEYLO_EL1", "mrs x16, s3_0_c2_c1_0");
}
