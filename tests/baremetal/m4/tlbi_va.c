/* M4 test: `TLBI VA*` drops what Luigi derived from one translation, and nothing less. That includes shadow pages and
 * translated code that belong to other addresses of the same guest block.
 * SPDX-License-Identifier: GPL-2.0-only */
#include "m4_common.h"

#define HIGH       0xFFFF000000000000UL
#define DATA_VA    (HIGH + 0x10000000UL)
#define BLOCK_VA   (HIGH + 0x20000000UL)
#define CALLER_VA  (HIGH + 0x30000000UL)
#define CALLEE_VA  (HIGH + 0x30001000UL)
#define CODE_BLOCK_VA (HIGH + 0x40000000UL)
#define NG_DATA_VA (HIGH + 0x50000000UL)
#define NG_CODE_VA (HIGH + 0x50001000UL)
#define USER_CODE  0x0000005500000000UL
#define USER_DATA  0x0000005500001000UL

#define BLOCK_SIZE 0x200000UL
/* Free RAM behind the test image. */
#define BLOCK_PA_1 0x40400000UL
#define BLOCK_PA_2 0x40600000UL

#define PT_NG      (1UL << 11)
#define NORMAL     (PT_AF | PT_SH_INNER | PT_ATTR(0))
#define KERNEL_RW  (NORMAL | PT_AP_EL1_RW)

static uint8_t pt_pool[64 * 4096] __attribute__((aligned(4096)));
static uint64_t pt_idx;
static uint64_t *t0, *t1;

static uint64_t *alloc_page(void)
{
    uint64_t *p = (uint64_t *)&pt_pool[pt_idx * 4096];
    pt_idx++;
    for (int i = 0; i < 512; i++) p[i] = 0;
    return p;
}

static uint64_t page_a[512] __attribute__((aligned(4096)));
static uint64_t page_b[512] __attribute__((aligned(4096)));
static uint32_t code_1[1024] __attribute__((aligned(4096)));
static uint32_t code_2[1024] __attribute__((aligned(4096)));
static uint32_t caller[1024] __attribute__((aligned(4096)));
static uint32_t user_code[1024] __attribute__((aligned(4096)));

static uint64_t *l2_entry(uint64_t *l0, uint64_t va)
{
    uint64_t *l1 = (uint64_t *)(l0[(va >> 39) & 0x1FF] & DESC_PA_MASK);
    uint64_t *l2 = (uint64_t *)(l1[(va >> 30) & 0x1FF] & DESC_PA_MASK);
    return &l2[(va >> 21) & 0x1FF];
}

static uint64_t *l3_entry(uint64_t *l0, uint64_t va)
{
    uint64_t *l3 = (uint64_t *)(*l2_entry(l0, va) & DESC_PA_MASK);
    return &l3[(va >> 12) & 0x1FF];
}

#define tlbi_va(op, asid, va) do { \
    uint64_t _arg = ((uint64_t)(asid) << 48) | (((va) >> 12) & 0xFFFFFFFFFFFUL); \
    __asm__ volatile("dsb ish\n tlbi " op ", %0\n dsb ish\n isb" :: "r"(_arg) : "memory"); \
} while (0)

/* Changes a valid entry the way the architecture requires (break before make), with one TLBI for `va`. */
#define remap(entry, value, op, va) do { \
    *(volatile uint64_t *)(entry) = 0; \
    tlbi_va(op, 0, va); \
    *(volatile uint64_t *)(entry) = (value); \
    dsb(); \
    isb(); \
} while (0)

static uint64_t load(uint64_t va)
{
    return *(volatile uint64_t *)va;
}

static uint64_t call(uint64_t va)
{
    register uint64_t x0 __asm__("x0") = 0;
    __asm__ volatile("blr %1" : "+r"(x0) : "r"(va) : "x30", "x1", "memory");
    return x0;
}

#define MOV_X0(n) (0xD2800000u | ((uint32_t)(n) << 5))
#define RET       0xD65F03C0u
#define SVC0      0xD4000001u

static void sync_code(void)
{
    __asm__ volatile("dsb ish\n ic iallu\n dsb ish\n isb" ::: "memory");
}

static volatile uint64_t g_return_pc;
static volatile uint64_t g_user_x0;

void trap_handler(uint64_t vec_off, uint64_t *regs)
{
    (void)vec_off;
    uint64_t esr = read_sysreg("esr_el1");
    if ((esr >> 26) != 0x15) fail_at("unexpected trap", esr, read_sysreg("far_el1"), 99);
    g_user_x0 = regs[0];
    write_sysreg("spsr_el1", 0x3C5);
    write_sysreg("elr_el1", g_return_pc);
}

static uint64_t run_user(void)
{
    drop_to_el0(USER_CODE, 0, (uint64_t *)&g_return_pc);
    return g_user_x0;
}

static void test_data_page(void)
{
    page_a[0] = 0xA0;
    page_b[0] = 0xB0;
    page_a[8] = 0xA8;
    map_4k_flags(t1, DATA_VA, (uint64_t)page_a, KERNEL_RW, 0, alloc_page);
    map_4k_flags(t1, DATA_VA + 0x1000, (uint64_t)page_a, KERNEL_RW, 0, alloc_page);
    dsb();
    CHECK_EQ("data page", load(DATA_VA), 0xA0, 1);
    CHECK_EQ("its neighbour", load(DATA_VA + 0x1040), 0xA8, 2);
    remap(l3_entry(t1, DATA_VA), (uint64_t)page_b | KERNEL_RW | PT_PAGE, "vaae1is", DATA_VA);
    CHECK_EQ("remapped data page", load(DATA_VA), 0xB0, 3);
    CHECK_EQ("its unchanged neighbour", load(DATA_VA + 0x1040), 0xA8, 4);
}

static void test_data_block(void)
{
    *(volatile uint64_t *)(BLOCK_PA_1 + 0x5000) = 0x15;
    *(volatile uint64_t *)(BLOCK_PA_1 + 0x9000) = 0x19;
    *(volatile uint64_t *)(BLOCK_PA_2 + 0x5000) = 0x25;
    *(volatile uint64_t *)(BLOCK_PA_2 + 0x9000) = 0x29;
    /* A 4 KiB mapping first, so that the shadow of the block that replaces it consists of 4 KiB pages. */
    map_4k_flags(t1, BLOCK_VA, (uint64_t)page_a, KERNEL_RW, 0, alloc_page);
    dsb();
    CHECK_EQ("page before the block", load(BLOCK_VA), 0xA0, 10);
    uint64_t *l2 = l2_entry(t1, BLOCK_VA);
    remap(l2, BLOCK_PA_1 | KERNEL_RW | PT_BLOCK, "vaae1is", BLOCK_VA);
    CHECK_EQ("block 1, first", load(BLOCK_VA + 0x5000), 0x15, 11);
    CHECK_EQ("block 1, second", load(BLOCK_VA + 0x9000), 0x19, 12);
    /* One TLBI for any address in the block covers all of it. */
    remap(l2, BLOCK_PA_2 | KERNEL_RW | PT_BLOCK, "vaae1is", BLOCK_VA + 0x5000);
    CHECK_EQ("block 2, first", load(BLOCK_VA + 0x5000), 0x25, 13);
    CHECK_EQ("block 2, second", load(BLOCK_VA + 0x9000), 0x29, 14);
    remap(l2, BLOCK_PA_1 | KERNEL_RW | PT_BLOCK, "vaae1is", BLOCK_VA + 0x100000);
    CHECK_EQ("block 1 again, second", load(BLOCK_VA + 0x9000), 0x19, 15);
}

static void test_code_page(void)
{
    code_1[0] = MOV_X0(1);
    code_1[1] = RET;
    code_2[0] = MOV_X0(2);
    code_2[1] = RET;
    caller[0] = 0x14000400u; /* b . + 0x1000: a chain to another page */
    sync_code();
    map_4k_flags(t1, CALLER_VA, (uint64_t)caller, KERNEL_RW, 0, alloc_page);
    map_4k_flags(t1, CALLEE_VA, (uint64_t)code_1, KERNEL_RW, 0, alloc_page);
    dsb();
    uint64_t *pte = l3_entry(t1, CALLEE_VA);
    for (uint64_t round = 0; round < 6; round++) {
        uint64_t want = 1 + (round & 1);
        for (int i = 0; i < 3; i++) {
            CHECK_EQ("direct branch", call(CALLER_VA), want, 20);
            CHECK_EQ("indirect branch", call(CALLEE_VA), want, 21);
        }
        uint64_t *next = want == 1 ? (uint64_t *)code_2 : (uint64_t *)code_1;
        remap(pte, (uint64_t)next | KERNEL_RW | PT_PAGE, "vale1is", CALLEE_VA);
    }
}

static void test_code_block(void)
{
    volatile uint32_t *one = (volatile uint32_t *)(BLOCK_PA_1 + 0x20000);
    volatile uint32_t *two = (volatile uint32_t *)(BLOCK_PA_2 + 0x20000);
    one[0] = MOV_X0(11);
    one[1] = RET;
    two[0] = MOV_X0(12);
    two[1] = RET;
    sync_code();
    map_4k_flags(t1, CODE_BLOCK_VA, (uint64_t)page_a, KERNEL_RW, 0, alloc_page);
    uint64_t *l2 = l2_entry(t1, CODE_BLOCK_VA);
    *l2 = BLOCK_PA_1 | KERNEL_RW | PT_BLOCK;
    dsb();
    CHECK_EQ("code in block 1", call(CODE_BLOCK_VA + 0x20000), 11, 30);
    CHECK_EQ("code in block 1 again", call(CODE_BLOCK_VA + 0x20000), 11, 31);
    remap(l2, BLOCK_PA_2 | KERNEL_RW | PT_BLOCK, "vaae1is", CODE_BLOCK_VA);
    CHECK_EQ("code in block 2", call(CODE_BLOCK_VA + 0x20000), 12, 32);
}

static void test_user_page(void)
{
    uint64_t ro = NORMAL | PT_AP_ALL_RO | PT_PXN;
    user_code[0] = 0xD2C00AA1u; /* mov x1, #0x5500000000 */
    user_code[1] = 0xF2820001u; /* movk x1, #0x1000 */
    user_code[2] = 0xF9400020u; /* ldr x0, [x1] */
    user_code[3] = SVC0;
    sync_code();
    map_4k_flags(t0, USER_CODE, (uint64_t)user_code, ro, 0, alloc_page);
    map_4k_flags(t0, USER_DATA, (uint64_t)page_a, ro | PT_UXN, 0, alloc_page);
    dsb();
    uint64_t *pte = l3_entry(t0, USER_DATA);
    CHECK_EQ("user page", run_user(), 0xA0, 40);
    remap(pte, (uint64_t)page_b | ro | PT_UXN | PT_PAGE, "vale1is", USER_DATA);
    CHECK_EQ("remapped user page", run_user(), 0xB0, 41);
    /* The page is global, so a TLBI with another ASID reaches it too. */
    *(volatile uint64_t *)pte = 0;
    tlbi_va("vae1is", 7, USER_DATA);
    *(volatile uint64_t *)pte = (uint64_t)page_a | ro | PT_UXN | PT_PAGE;
    dsb();
    CHECK_EQ("global user page", run_user(), 0xA0, 42);
}

/* Non-global kernel pages belong to an ASID: after switching to another one, their old translations must not match. */
static void test_non_global(void)
{
    uint64_t ng = KERNEL_RW | PT_NG;
    map_4k_flags(t1, NG_DATA_VA, (uint64_t)page_a, ng, 0, alloc_page);
    map_4k_flags(t1, NG_CODE_VA, (uint64_t)code_1, ng, 0, alloc_page);
    write_sysreg("ttbr0_el1", (uint64_t)t0 | (1UL << 48));
    isb();
    CHECK_EQ("non-global data", load(NG_DATA_VA), 0xA0, 50);
    CHECK_EQ("non-global code", call(NG_CODE_VA), 1, 51);
    *l3_entry(t1, NG_DATA_VA) = (uint64_t)page_b | ng | PT_PAGE;
    *l3_entry(t1, NG_CODE_VA) = (uint64_t)code_2 | ng | PT_PAGE;
    dsb();
    write_sysreg("ttbr0_el1", (uint64_t)t0 | (2UL << 48));
    isb();
    CHECK_EQ("non-global data, new ASID", load(NG_DATA_VA), 0xB0, 52);
    CHECK_EQ("non-global code, new ASID", call(NG_CODE_VA), 2, 53);
}

int main(void)
{
    t0 = alloc_page();
    t1 = alloc_page();
    for (uint64_t pa = 0x40000000UL; pa < 0x40200000UL; pa += 4096) {
        map_4k_flags(t0, pa, pa, KERNEL_RW, 0, alloc_page);
    }
    *l2_entry(t0, BLOCK_PA_1) = BLOCK_PA_1 | KERNEL_RW | PT_BLOCK;
    *l2_entry(t0, BLOCK_PA_2) = BLOCK_PA_2 | KERNEL_RW | PT_BLOCK;
    map_4k_flags(t0, PL011_PA, PL011_PA, KERNEL_RW | PT_PXN | PT_UXN, 0, alloc_page);

    write_sysreg("mair_el1", 0xFFUL);
    write_sysreg("tcr_el1", 16UL | (16UL << 16) | (2UL << 30));
    write_sysreg("ttbr0_el1", (uint64_t)t0);
    write_sysreg("ttbr1_el1", (uint64_t)t1);
    write_sysreg("vbar_el1", (uint64_t)vector_table);
    dsb();
    isb();
    write_sysreg("sctlr_el1", read_sysreg("sctlr_el1") | 1UL | (1UL << 23));
    isb();

    test_data_page();
    test_data_block();
    test_code_page();
    test_code_block();
    test_user_page();
    test_non_global();

    uart_puts("TLBI_VA_PASS\n");
    psci_system_off();
    return 1;
}
