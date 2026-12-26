/* Address translation, faults, alignment and exclusives. SPDX-License-Identifier: GPL-2.0-only */
#include "suite.h"

#define USER_RW (NORMAL | D_USER | D_PXN | D_UXN)
#define KERNEL_RW (NORMAL | D_PXN | D_UXN)
#define LOAD(va)  TRY("ldr x16, [%0]", , A("r"(va)))
#define STORE(va) TRY("str xzr, [%0]", , A("r"(va)))
#define EXPECT_ABORT(what, va, fsc, write) do { \
    EXPECT_EQ(what ": exceptions", trap.count, 1); \
    EXPECT_EQ(what ": ESR", trap.esr, (u64)EC_DABT_EL1 << 26 | 1UL << 25 | (u64)(write) << 6 | (fsc)); \
    EXPECT_EQ(what ": FAR", trap.far, va); \
} while (0)

TEST(mmu, translation_fault_levels, "Base A64")
{
    mmu_on();
    LOAD(TVA * 2);
    EXPECT_ABORT("level 0", TVA * 2, 4, 0);
    LOAD(TVA + (1UL << 30));
    EXPECT_ABORT("level 1", TVA + (1UL << 30), 5, 0);
    LOAD(TVA + (1UL << 21) + 8);
    EXPECT_ABORT("level 2", TVA + (1UL << 21) + 8, 6, 0);
    STORE(TVA + 0x1238);
    EXPECT_ABORT("level 3", TVA + 0x1238, 7, 1);
    /* Bits 1:0 = 01 are reserved at level 3. */
    tt.l3[1] = (u64)page_a | KERNEL_RW | 1;
    tlbi_all();
    LOAD(TVA + 0x1238);
    EXPECT_ABORT("reserved level 3 descriptor", TVA + 0x1238, 7, 0);
}

TEST(mmu, access_flag_faults, "Base A64")
{
    mmu_on();
    u64 va = map(0, page_a, KERNEL_RW & ~D_AF);
    LOAD(va);
    EXPECT_ABORT("level 3", va, 0x0B, 0);
    tt.l2[1] = 0x40000000UL | (KERNEL_RW & ~D_AF) | D_BLOCK;
    tt.l1[1] = 0x40000000UL | (KERNEL_RW & ~D_AF) | D_BLOCK;
    tlbi_all();
    STORE(TVA + (1UL << 21));
    EXPECT_ABORT("level 2", TVA + (1UL << 21), 0x0A, 1);
    LOAD(TVA + (1UL << 30));
    EXPECT_ABORT("level 1", TVA + (1UL << 30), 0x09, 0);
    map(0, page_a, KERNEL_RW);
    LOAD(va);
    EXPECT_NO_TRAP("with AF set");
}

TEST(mmu, permission_faults, "Base A64")
{
    mmu_on();
    u64 va = map(0, page_a, KERNEL_RW | D_RO);
    LOAD(va);
    EXPECT_NO_TRAP("load from a read-only page");
    STORE(va + 16);
    EXPECT_ABORT("level 3", va + 16, 0x0F, 1);
    tt.l2[1] = 0x40000000UL | KERNEL_RW | D_RO | D_BLOCK;
    tt.l1[1] = 0x40000000UL | KERNEL_RW | D_RO | D_BLOCK;
    tlbi_all();
    STORE(TVA + (1UL << 21));
    EXPECT_ABORT("level 2", TVA + (1UL << 21), 0x0E, 1);
    STORE(TVA + (1UL << 30));
    EXPECT_ABORT("level 1", TVA + (1UL << 30), 0x0D, 1);
}

EL0_CODE(el0_load, "ldr x1, [x0]");
EL0_CODE(el0_store, "mov x1, #99\n str x1, [x0]");
TEST(mmu, el0_permissions, "Base A64")
{
    mmu_on();
    map_el0_code();
    static const struct { u64 flags; int read, write; } cases[] = {
        {0, 0, 0}, {D_USER, 1, 1}, {D_RO, 0, 0}, {D_USER | D_RO, 1, 0},
    };
    for (int i = 0; i < 4; i++) {
        *(volatile u64 *)page_a = 7;
        u64 va = map(0, page_a, NORMAL | D_PXN | D_UXN | cases[i].flags);
        run_el0(el0_load, va);
        if (cases[i].read) EXPECT_EQ("loaded", trap.regs[1], 7);
        else EXPECT_EQ("load: ESR", trap.esr, (u64)EC_DABT_EL0 << 26 | 1UL << 25 | 0x0F);
        run_el0(el0_store, va);
        if (cases[i].write) EXPECT_EQ("stored", *(volatile u64 *)page_a, 99);
        else {
            EXPECT_EQ("store: ESR", trap.esr, (u64)EC_DABT_EL0 << 26 | 1UL << 25 | 1UL << 6 | 0x0F);
            EXPECT_EQ("store: FAR", trap.far, va);
            EXPECT_EQ("unchanged", *(volatile u64 *)page_a, 7);
        }
    }
}

/* page_a := `ret`, callable from EL1. */
static void write_ret(void)
{
    *(volatile u32 *)page_a = 0xD65F03C0;
    __asm__ volatile("dc cvau, %0\n dsb ish\n ic ivau, %0\n dsb ish\n isb" ::"r"(page_a) : "memory");
}
/* BLR changes x30 even if the target then aborts. */
#define CALL(va) do { \
    u64 _lr; \
    TRY("mov %0, x30\n blr %1", A("=&r"(_lr)), A("r"((u64)(va)))); \
    __asm__ volatile("mov x30, %0" ::"r"(_lr) : "x30"); \
} while (0)
#define EXPECT_IABT(what, va, fsc) do { \
    EXPECT_EQ(what ": exceptions", trap.count, 1); \
    EXPECT_EQ(what ": ESR", trap.esr, (u64)EC_IABT_EL1 << 26 | 1UL << 25 | (fsc)); \
    EXPECT_EQ(what ": ELR", trap.elr, va); \
    EXPECT_EQ(what ": FAR", trap.far, va); \
} while (0)

TEST(mmu, execute_never_el1, "Base A64")
{
    write_ret();
    mmu_on();
    u64 va = map(0, page_a, NORMAL | D_UXN);
    CALL(va);
    EXPECT_NO_TRAP("executable page");
    map(0, page_a, NORMAL | D_PXN);
    CALL(va);
    EXPECT_IABT("PXN", va, 0x0F);
    map(0, page_a, NORMAL | D_USER);
    CALL(va);
    EXPECT_IABT("writable at EL0", va, 0x0F);
    CALL(va + 4096);
    EXPECT_IABT("not mapped", va + 4096, 0x07);
    map(0, page_a, NORMAL);
    sctlr_set(SCTLR_WXN);
    tlbi_all();
    CALL(va);
    EXPECT_IABT("WXN and writable", va, 0x0F);
}

EL0_CODE(el0_jump, "br x0");
TEST(mmu, execute_never_el0, "Base A64")
{
    mmu_on();
    map_el0_code();
    *(volatile u32 *)page_a = 0xD4000001 | 9 << 5; /* svc #9 */
    __asm__ volatile("dc cvau, %0\n dsb ish\n ic ivau, %0\n dsb ish\n isb" ::"r"(page_a) : "memory");
    u64 va = map(0, page_a, NORMAL | D_USER | D_RO | D_PXN);
    run_el0(el0_jump, va);
    EXPECT_EQ("executable page", trap.esr, (u64)EC_SVC << 26 | 1UL << 25 | 9);
    map(0, page_a, NORMAL | D_USER | D_RO | D_UXN);
    run_el0(el0_jump, va);
    EXPECT_EQ("UXN: ESR", trap.esr, (u64)EC_IABT_EL0 << 26 | 1UL << 25 | 0x0F);
    EXPECT_EQ("UXN: FAR", trap.far, va);
    run_el0(el0_jump, va + 4096);
    EXPECT_EQ("not mapped: ESR", trap.esr, (u64)EC_IABT_EL0 << 26 | 1UL << 25 | 0x07);
}

TEST(mmu, block_mappings, "Base A64")
{
    mmu_on();
    *(volatile u64 *)page_a = 0x1111;
    u64 pa = (u64)page_a;
    tt.l1[1] = 0x40000000UL | KERNEL_RW | D_BLOCK;
    tt.l2[1] = (pa & ~0x1FFFFFUL) | KERNEL_RW | D_BLOCK;
    tlbi_all();
    EXPECT_EQ("1 GiB", *(volatile u64 *)(TVA + (1UL << 30) + (pa - 0x40000000UL)), 0x1111);
    EXPECT_EQ("2 MiB", *(volatile u64 *)(TVA + (1UL << 21) + (pa & 0x1FFFFF)), 0x1111);
}

/* The Contiguous bit is a hint. */
TEST(mmu, contiguous_pages, "Base A64")
{
    mmu_on();
    for (u32 i = 0; i < 16; i++) tt.l3[i] = (0x43000000UL + i * 4096) | KERNEL_RW | D_CONT | D_PAGE;
    tlbi_all();
    for (u32 i = 0; i < 16; i++) *(volatile u64 *)(TVA + i * 4096UL) = i + 1;
    for (u32 i = 0; i < 16; i++) EXPECT_EQ("page", *(volatile u64 *)(0x43000000UL + i * 4096), i + 1);
}

TEST(mmu, hierarchical_permissions, "Base A64")
{
    write_ret();
    mmu_on();
    map_el0_code();
    u64 va = map(0, page_a, NORMAL | D_UXN);
    tt.l2[0] |= D_APT_RO;
    tlbi_all();
    STORE(va);
    EXPECT_ABORT("APTable: read-only", va, 0x0F, 1);
    tt.l2[0] = (u64)tt.l3 | D_TABLE | D_PXNT;
    tlbi_all();
    CALL(va);
    EXPECT_IABT("PXNTable", va, 0x0F);
    /* This covers the EL0 code as well, so EL0 cannot fetch its first instruction. */
    tt.l2[0] = (u64)tt.l3 | D_TABLE | D_UXNT;
    tlbi_all();
    run_el0(el0_load, va);
    EXPECT_EQ("UXNTable: EC", ESR_EC(trap.esr), EC_IABT_EL0);
}

/* The two halves of the address space, their sizes, and the hole between them. */
TEST(mmu, address_ranges, "Base A64")
{
    mmu_on();
    *(volatile u64 *)page_a = 0x77;
    u64 va = map(0, page_a, KERNEL_RW);
    EXPECT_EQ("TTBR1", *(volatile u64 *)(0xFFFF000000000000UL | va), 0x77);
    LOAD(0x0001000000000000UL);
    EXPECT_ABORT("above the TTBR0 range", 0x0001000000000000UL, 4, 0);
    LOAD(0xFFFE000000000000UL);
    EXPECT_ABORT("below the TTBR1 range", 0xFFFE000000000000UL, 4, 0);
    LOAD(va | 0x5AUL << 56);
    EXPECT_ABORT("tag without TBI", va | 0x5AUL << 56, 4, 0);
    write_sysreg("tcr_el1", TCR_BASE | TCR_TBI0);
    tlbi_all();
    EXPECT_EQ("tag with TBI0", *(volatile u64 *)(va | 0x5AUL << 56), 0x77);
}

/* TTBR1_EL1 with fewer address bits starts the walk at level 1 or 2. */
TEST(mmu, smaller_address_space, "Base A64")
{
    mmu_on();
    *(volatile u64 *)page_a = 0x42;
    map(3, page_a, KERNEL_RW);
    u64 tcr = TCR_BASE & ~(0x3FUL << 16);
    write_sysreg("ttbr1_el1", tt.l1);
    write_sysreg("tcr_el1", tcr | 25UL << 16); /* 39 bits: level 1 */
    tlbi_all();
    EXPECT_EQ("39 bits", *(volatile u64 *)(0xFFFFFF8000003000UL), 0x42);
    LOAD(0xFFFFFF7FFFFFF000UL);
    EXPECT_ABORT("outside of 39 bits", 0xFFFFFF7FFFFFF000UL, 4, 0);
    write_sysreg("ttbr1_el1", tt.l2);
    write_sysreg("tcr_el1", tcr | 34UL << 16); /* 30 bits: level 2 */
    tlbi_all();
    EXPECT_EQ("30 bits", *(volatile u64 *)(0xFFFFFFFFC0003000UL), 0x42);
}

TEST(mmu, walks_disabled, "Base A64")
{
    mmu_on();
    u64 va = map(0, page_a, KERNEL_RW) | 0xFFFF000000000000UL;
    LOAD(va);
    EXPECT_NO_TRAP("EPD1 = 0");
    write_sysreg("tcr_el1", TCR_BASE | TCR_EPD1);
    tlbi_all();
    LOAD(va);
    EXPECT_ABORT("EPD1 = 1", va, 4, 0);
}

/* An output address beyond TCR_EL1.IPS. */
TEST(mmu, address_size_fault, "Base A64")
{
    mmu_on();
    write_sysreg("tcr_el1", TCR_BASE & ~(7UL << 32)); /* 32 bits */
    u64 va = map(0, (void *)0x100000000UL, KERNEL_RW);
    LOAD(va);
    EXPECT_ABORT("page", va, 3, 0);
    tt.l2[1] = 0x200000000UL | D_TABLE;
    tlbi_all();
    LOAD(TVA + (1UL << 21));
    EXPECT_ABORT("table", TVA + (1UL << 21), 2, 0);
}

#define ASID(n) ((u64)(n) << 48)
TEST(mmu, asid, "Base A64")
{
    mmu_on();
    map_el0_code();
    *(volatile u64 *)page_a = 1, *(volatile u64 *)page_b = 2;
    u64 va = map(0, page_a, USER_RW | D_NG);
    write_sysreg("ttbr0_el1", (u64)tt.l0 | ASID(1));
    run_el0(el0_load, va);
    EXPECT_EQ("ASID 1", trap.regs[1], 1);
    /* Another ASID must not see the entry of the first one, without any TLBI. */
    tt.l3[0] = (u64)page_b | USER_RW | D_NG | D_PAGE;
    dsb();
    write_sysreg("ttbr0_el1", (u64)tt.l0 | ASID(2));
    run_el0(el0_load, va);
    EXPECT_EQ("ASID 2", trap.regs[1], 2);
    __asm__ volatile("dsb ish\n tlbi aside1, %0\n dsb ish\n isb" ::"r"(ASID(1)) : "memory");
    write_sysreg("ttbr0_el1", (u64)tt.l0 | ASID(1));
    run_el0(el0_load, va);
    EXPECT_EQ("ASID 1 after TLBI ASIDE1", trap.regs[1], 2);
}

/* Every TLBI that covers the address makes a changed descriptor visible. */
#define CHECK_TLBI(op, arg) do { \
    tt.l3[5] = (u64)page_a | KERNEL_RW | D_PAGE; \
    tlbi_all(); \
    EXPECT_EQ("before TLBI " op, *(volatile u64 *)va, 1); \
    tt.l3[5] = 0; \
    __asm__ volatile("dsb ish\n tlbi " op arg "\n dsb ish\n isb" ::"r"(va >> 12) : "memory"); \
    LOAD(va); \
    EXPECT_EQ("fault after TLBI " op, trap.count ? ESR_FSC(trap.esr) : 0, 7); \
    tt.l3[5] = (u64)page_b | KERNEL_RW | D_PAGE; \
    dsb(); isb(); \
    EXPECT_EQ("no TLBI needed after a fault", *(volatile u64 *)va, 2); \
} while (0)
TEST(mmu, tlbi, "Base A64")
{
    mmu_on();
    *(volatile u64 *)page_a = 1, *(volatile u64 *)page_b = 2;
    u64 va = TVA + 5 * 4096;
    CHECK_TLBI("vmalle1", "");
    CHECK_TLBI("vmalle1is", "");
    CHECK_TLBI("vae1", ", %0");
    CHECK_TLBI("vae1is", ", %0");
    CHECK_TLBI("vaae1", ", %0");
    CHECK_TLBI("vaae1is", ", %0");
    CHECK_TLBI("vale1", ", %0");
    CHECK_TLBI("vale1is", ", %0");
    CHECK_TLBI("vaale1", ", %0");
    CHECK_TLBI("vaale1is", ", %0");
}

#define AT(op, va) ({ __asm__ volatile("at " op ", %0\n isb" ::"r"(va) : "memory"); read_sysreg("par_el1"); })
TEST(mmu, address_translation_instructions, "Base A64")
{
    mmu_on();
    u64 va = map(0, page_a, NORMAL | D_RO | D_PXN | D_UXN);
    u64 par = AT("s1e1r", va + 0x123);
    EXPECT_EQ("PAR_EL1.F", par & 1, 0);
    EXPECT_EQ("PAR_EL1.PA", par & PA_MASK, page_a);
    EXPECT_EQ("PAR_EL1.ATTR", par >> 56, 0xFF);
    EXPECT_EQ("PAR_EL1.SH", par >> 7 & 3, 3);
    EXPECT_EQ("S1E1W to a read-only page", AT("s1e1w", va) & 0x7F, 0x0F << 1 | 1);
    EXPECT_EQ("S1E0R without EL0 access", AT("s1e0r", va) & 0x7F, 0x0F << 1 | 1);
    EXPECT_EQ("S1E1R, not mapped", AT("s1e1r", va + 4096) & 0x7F, 7 << 1 | 1);
    map(0, page_a, USER_RW);
    EXPECT_EQ("S1E0W", AT("s1e0w", va) & 1, 0);
}

TEST(mmu, par_el1_res1_and_device, "Base A64")
{
    mmu_on();
    u64 va = map(0, page_a, KERNEL_RW);
    EXPECT_EQ("bit 11 is RES1 after success", AT("s1e1r", va) >> 11 & 1, 1);
    EXPECT_EQ("bit 11 is RES1 after a fault", AT("s1e1r", va + 4096) >> 11 & 1, 1);
    map(0, page_a, DEVICE);
    u64 par = AT("s1e1r", va);
    EXPECT_EQ("ATTR of Device memory", par >> 56, 0x04);
    EXPECT_EQ("SH of Device memory is Outer Shareable", par >> 7 & 3, 2);
}

/* A new instruction runs after cache maintenance, also through another mapping. */
TEST(mmu, modified_code, "Base A64")
{
    mmu_on();
    u64 va = map(0, page_a, NORMAL | D_UXN), rw = map(1, page_a, KERNEL_RW), got;
    for (u32 i = 0; i < 8; i++) {
        ((volatile u32 *)rw)[0] = 0x52800000 | i << 5; /* mov w0, #i */
        ((volatile u32 *)rw)[1] = 0xD65F03C0;
        __asm__ volatile("dc cvau, %0\n dsb ish\n ic ivau, %1\n dsb ish\n isb" ::"r"(rw), "r"(va) : "memory");
        got = ((u64(*)(void))va)();
        EXPECT_EQ("return value", (u32)got, i);
    }
}

/* ---- Granules ---- */

TEST(mmu, granule_64k, "FEAT_TGran64K")
{
    SKIP_UNLESS(ID_FIELD("id_aa64mmfr0_el1", 24) == 0, "no 64 KiB granule");
    mmu_on();
    /* TTBR1, 30 bits: a level 2 table with two 512 MiB blocks. */
    write_sysreg("ttbr1_el1", tt.l2);
    write_sysreg("tcr_el1", (TCR_BASE & ~(0x3FUL << 16 | 3UL << 30)) | 34UL << 16 | 3UL << 30);
    tt.l2[1] = 0x40000000UL | KERNEL_RW | D_BLOCK;
    tlbi_all();
    *(volatile u64 *)page_a = 0x64;
    EXPECT_EQ("512 MiB block", *(volatile u64 *)(0xFFFFFFFFE0000000UL + ((u64)page_a - 0x40000000UL)), 0x64);
}

TEST(mmu, granule_16k, "FEAT_TGran16K")
{
    SKIP_UNLESS(ID_FIELD("id_aa64mmfr0_el1", 20) != 0, "no 16 KiB granule");
    mmu_on();
    /* TTBR1, 36 bits: a level 2 table with 32 MiB blocks. */
    static u64 l2[2048] __attribute__((aligned(16384)));
    write_sysreg("ttbr1_el1", l2);
    write_sysreg("tcr_el1", (TCR_BASE & ~(0x3FUL << 16 | 3UL << 30)) | 28UL << 16 | 1UL << 30);
    l2[1] = 0x40000000UL | KERNEL_RW | D_BLOCK;
    tlbi_all();
    *(volatile u64 *)page_a = 0x16;
    EXPECT_EQ("32 MiB block", *(volatile u64 *)(0xFFFFFFF002000000UL + ((u64)page_a - 0x40000000UL)), 0x16);
}

/* ---- Alignment ---- */

TEST(align, normal_memory, "Base A64")
{
    mmu_on();
    u64 va = map(0, page_a, KERNEL_RW);
    map(1, page_b, KERNEL_RW);
    u64 v;
    TRY("str %1, [%2]\n ldr %0, [%2]", A("=&r"(v)), A("r"(0x1122334455667788UL), "r"(va + 4093)));
    EXPECT_NO_TRAP("access across a page boundary");
    EXPECT_EQ("value", v, 0x1122334455667788UL);
    EXPECT_EQ("first page", page_a[4095], 0x66);
    EXPECT_EQ("second page", page_b[0], 0x55);
}

#define ALIGN_FAULT(what, code, va, write) do { \
    TRY(code, , A("r"((u64)(va)))); \
    EXPECT_ABORT(what, va, FSC_ALIGNMENT, write); \
} while (0)

/* Exclusives and ordered accesses must be aligned whatever SCTLR_EL1.A says. FEAT_LSE2 allows unaligned ones inside
 * 16 bytes, so these cross such a boundary. */
TEST(align, exclusive, "Base A64")
{
    mmu_on();
    u64 va = map(0, page_a, KERNEL_RW) + 1;
    ALIGN_FAULT("LDXR", "ldxr x16, [%0]", va + 12, 0);
    ALIGN_FAULT("LDXRH", "ldxrh w16, [%0]", va + 14, 0);
    ALIGN_FAULT("LDAXP", "ldaxp x15, x16, [%0]", va + 7, 0);
    TRY("ldxrb w16, [%0]", , A("r"(va)));
    EXPECT_NO_TRAP("LDXRB");
}

TEST(align, ordered, "Base A64")
{
    mmu_on();
    u64 va = map(0, page_a, KERNEL_RW) + 1;
    TRY("ldarb w16, [%0]\n stlrb w16, [%0]", , A("r"(va)));
    EXPECT_NO_TRAP("LDARB and STLRB");
    ALIGN_FAULT("LDAR", "ldar x16, [%0]", va + 12, 0);
    ALIGN_FAULT("STLR", "stlr xzr, [%0]", va + 12, 1);
}

TEST(align, sctlr_a, "Base A64")
{
    mmu_on();
    u64 va = map(0, page_a, KERNEL_RW) + 1;
    LOAD(va);
    EXPECT_NO_TRAP("A = 0");
    sctlr_set(SCTLR_A);
    ALIGN_FAULT("LDR", "ldr x16, [%0]", va, 0);
    ALIGN_FAULT("STRH", "strh wzr, [%0]", va, 1);
    ALIGN_FAULT("LDP", "ldp x15, x16, [%0]", va + 3, 0);
    TRY("ldrb w16, [%0]\n ldr x16, [%0, #7]", , A("r"(va)));
    EXPECT_NO_TRAP("aligned accesses");
}

TEST(align, device_memory, "Base A64")
{
    mmu_on();
    u64 va = map(0, page_a, DEVICE);
    LOAD(va);
    EXPECT_NO_TRAP("aligned load");
    ALIGN_FAULT("LDR from Device memory", "ldr x16, [%0]", va + 1, 0);
}

/* With the MMU off, all data accesses are to Device-nGnRnE memory. */
TEST(align, mmu_off, "Base A64") { ALIGN_FAULT("LDR", "ldr x16, [%0]", (u64)page_a + 2, 0); }

/* Without translation, EL0 can use every address too. */
EL0_CODE(el0_memory, "str x0, [x0]\n ldr x1, [x0]");
TEST(mem, el0_with_mmu_off, "Base A64")
{
    run_el0(el0_memory, (u64)page_a);
    EXPECT_EL0_DONE("load and store");
    EXPECT_EQ("value", trap.regs[1], page_a);
}

/* ---- Precise faults ---- */

TEST(mem, fault_leaves_registers, "Base A64")
{
    mmu_on();
    u64 va = TVA, base = va, v = 0x1234;
    TRY("ldr %0, [%1], #8", A("+r"(v), "+r"(base)), );
    EXPECT_EQ("LDR: base", base, va);
    EXPECT_EQ("LDR: target", v, 0x1234);
    TRY("str %0, [%1, #-16]!", A("+r"(v), "+r"(base)), );
    EXPECT_EQ("STR: base", base, va);
    EXPECT_EQ("STR: FAR", trap.far, va - 16);
    TRY("ldp x15, x16, [%0], #16", A("+r"(base)), );
    EXPECT_EQ("LDP: base", base, va);
}

TEST(mem, fault_on_second_page, "Base A64")
{
    mmu_on();
    u64 va = map(0, page_a, KERNEL_RW);
    LOAD(va + 4092);
    EXPECT_EQ("ESR", trap.esr, (u64)EC_DABT_EL1 << 26 | 1UL << 25 | 7);
    EXPECT_EQ("FAR is in the page that faults", trap.far & ~4095UL, va + 4096);
}

TEST(mem, exclusive_monitor, "Base A64")
{
    mmu_on();
    volatile u64 *p = (volatile u64 *)map(0, page_a, KERNEL_RW);
    u32 fail;
    *p = 1;
    __asm__ volatile("ldxr x16, [%1]\n stxr %w0, %2, [%1]" : "=&r"(fail) : "r"(p), "r"(5UL) : "x16", "memory");
    EXPECT_EQ("LDXR, STXR: status", fail, 0);
    EXPECT_EQ("LDXR, STXR: value", *p, 5);
    __asm__ volatile("stxr %w0, %2, [%1]" : "=&r"(fail) : "r"(p), "r"(6UL) : "memory");
    EXPECT_EQ("a second STXR: status", fail, 1);
    __asm__ volatile("ldxr x16, [%1]\n clrex\n stxr %w0, %2, [%1]" : "=&r"(fail) : "r"(p), "r"(6UL) : "x16", "memory");
    EXPECT_EQ("CLREX: status", fail, 1);
    /* Exception return clears the local monitor. */
    TRY("ldxr x16, [%1]\n adr x16, 1f\n msr elr_el1, x16\n mov x16, #0x3c5\n msr spsr_el1, x16\n eret\n"
        "1: stxr %w0, %2, [%1]", A("=&r"(fail)), A("r"(p), "r"(6UL)));
    EXPECT_EQ("ERET: status", fail, 1);
    EXPECT_EQ("the value is unchanged", *p, 5);
}

TEST(mem, dc_zva, "Base A64")
{
    mmu_on();
    volatile uint8_t *p = (volatile uint8_t *)map(0, page_a, KERNEL_RW);
    u64 size = 4UL << (read_sysreg("dczid_el0") & 0xF);
    EXPECT_EQ("DCZID_EL0.DZP", read_sysreg("dczid_el0") >> 4 & 1, 0);
    for (u32 i = 0; i < 4096; i++) p[i] = 0xEE;
    __asm__ volatile("dc zva, %0" ::"r"(p + 2048 + size - 1) : "memory");
    u64 wrong = 0;
    for (u32 i = 0; i < 4096; i++) wrong += p[i] != (i >= 2048 && i < 2048 + size ? 0 : 0xEE);
    EXPECT_EQ("wrong bytes", wrong, 0);
    TRY("dc zva, %0", , A("r"(TVA + 4096)));
    EXPECT_EQ("fault: EC", ESR_EC(trap.esr), EC_DABT_EL1);
    EXPECT_EQ("fault: a write", ESR_WNR(trap.esr), 1);
}

/* LDTR and STTR at EL1 use the permissions of EL0. */
TEST(mem, unprivileged_access, "Base A64")
{
    mmu_on();
    *(volatile u64 *)page_a = 3;
    u64 va = map(0, page_a, USER_RW), v = 0;
    TRY("ldtr %0, [%1]\n sttr xzr, [%1, #8]", A("=&r"(v)), A("r"(va)));
    EXPECT_NO_TRAP("EL0 page");
    EXPECT_EQ("LDTR", v, 3);
    map(0, page_a, KERNEL_RW);
    TRY("ldtr x16, [%0]", , A("r"(va)));
    EXPECT_ABORT("LDTR from an EL1 page", va, 0x0F, 0);
    map(0, page_a, USER_RW | D_RO);
    TRY("sttr xzr, [%0]", , A("r"(va)));
    EXPECT_ABORT("STTR to a read-only page", va, 0x0F, 1);
}
