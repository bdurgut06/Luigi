/* Wild EL0 pointers must raise a Data Abort, whatever the emulator keeps in its own address space, and must not disturb
 * anything. Runs once in a process that only used high addresses and again after it used a low one, because Luigi
 * translates memory accesses differently in the two cases.
 * SPDX-License-Identifier: GPL-2.0-only */
#include "m4_common.h"

#define BOX_VA      0x0000AAAA00200000UL
#define LOW_VA      0x0000000000401000UL
#define TOP_VA      0x0000FFFFFFFFF000UL /* last page of the TTBR0 range */
#define MID_VA      0x0000800000000000UL /* first page with bit 47 set */
#define CODE_VA     0x0000AAAA00100000UL
#define EL0_SP_VA   0x0000FFFFFFFE1000UL

static uint8_t pt_pool[128 * 4096] __attribute__((aligned(4096)));
static uint64_t pt_idx;

static uint64_t *alloc_page(void)
{
    uint64_t *p = (uint64_t *)&pt_pool[pt_idx * 4096];
    pt_idx++;
    for (int i = 0; i < 512; i++) p[i] = 0;
    return p;
}

static uint64_t box[512] __attribute__((aligned(4096)));
static uint64_t data[512] __attribute__((aligned(4096)));
static uint8_t el0_stack[0x1000] __attribute__((aligned(4096)));

static volatile uint64_t g_return_pc, g_done, g_faults, g_esr, g_far;

extern const uint8_t el0_code[], el0_code_end[];
extern const uint8_t el0_ldr[], el0_str[], el0_ldrb[], el0_ldp[], el0_ldr_off[], el0_ldr_idx[], el0_ldadd[], el0_loop[], el0_ldrsh[];

/* x9 = mailbox: [0] = address, [1] = result. Each snippet faults or falls through to `svc`. */
__asm__(
    ".pushsection .text\n.balign 4096\n.globl el0_code\nel0_code:\n"
    ".macro snippet name, insn:vararg\n.globl \\name\n\\name:\n"
    "  movz x9, #0xAAAA, lsl #32\n  movk x9, #0x0020, lsl #16\n  ldr x1, [x9]\n  movz x0, #0x5A5A\n"
    "  \\insn\n  str x0, [x9, #8]\n  svc #0\n  b .\n.endm\n"
    "snippet el0_ldr, ldr x0, [x1]\n"
    "snippet el0_str, str x0, [x1]\n"
    "snippet el0_ldrb, ldrb w0, [x1]\n"
    "snippet el0_ldrsh, ldrsh w0, [x1]\n"
    "snippet el0_ldp, ldp x0, x2, [x1]\n"
    ".globl el0_ldr_off\nel0_ldr_off:\n"
    "  movz x9, #0xAAAA, lsl #32\n  movk x9, #0x0020, lsl #16\n  ldr x1, [x9]\n  sub x1, x1, #0x800\n"
    "  movz x0, #0x5A5A\n  ldr x0, [x1, #0x800]\n  str x0, [x9, #8]\n  svc #0\n  b .\n"
    ".globl el0_ldr_idx\nel0_ldr_idx:\n"
    "  movz x9, #0xAAAA, lsl #32\n  movk x9, #0x0020, lsl #16\n  ldr x1, [x9]\n  mov x3, #0x1000\n"
    "  sub x1, x1, x3, lsl #3\n  movz x0, #0x5A5A\n  ldr x0, [x1, x3, lsl #3]\n  str x0, [x9, #8]\n  svc #0\n  b .\n"
    ".globl el0_ldadd\nel0_ldadd:\n"
    "  movz x9, #0xAAAA, lsl #32\n  movk x9, #0x0020, lsl #16\n  ldr x1, [x9]\n  mov x4, #1\n  movz x0, #0x5A5A\n"
    "1: ldxr x0, [x1]\n  add x3, x0, x4\n  stxr w5, x3, [x1]\n  cbnz w5, 1b\n"
    "  str x0, [x9, #8]\n  svc #0\n  b .\n"
    /* Sums 4096 loads through one pointer: a loop that must not stay on a slow path. */
    ".globl el0_loop\nel0_loop:\n"
    "  movz x9, #0xAAAA, lsl #32\n  movk x9, #0x0020, lsl #16\n  ldr x1, [x9]\n  mov x0, #0\n  mov x3, #4096\n"
    "1: ldr x2, [x1]\n  add x0, x0, x2\n  subs x3, x3, #1\n  b.ne 1b\n"
    "  str x0, [x9, #8]\n  svc #0\n  b .\n"
    ".globl el0_code_end\nel0_code_end:\n.popsection\n");

void trap_handler(uint64_t vec_off, uint64_t *regs)
{
    (void)vec_off; (void)regs;
    uint64_t esr = read_sysreg("esr_el1");
    uint64_t ec = (esr >> 26) & 0x3F;
    if (ec == 0x24) {
        g_faults++;
        g_esr = esr;
        g_far = read_sysreg("far_el1");
        write_sysreg("elr_el1", read_sysreg("elr_el1") + 4);
        if (g_faults > 4) fail_at("fault loop", g_far, 0, 98);
        return;
    }
    if (ec == 0x15) {
        g_done++;
        write_sysreg("spsr_el1", 0x3C5);
        write_sysreg("elr_el1", g_return_pc);
        return;
    }
    fail_at("unexpected trap", esr, read_sysreg("far_el1"), 99);
}

static uint64_t run(const uint8_t *snippet, uint64_t addr)
{
    volatile uint64_t *b = (volatile uint64_t *)(TTBR1_BASE | (uint64_t)box);
    b[0] = addr;
    b[1] = 0x1111;
    g_done = 0;
    g_faults = 0;
    dsb();
    uint64_t off = ((uint64_t)snippet & 0xFFFFFFFFFFFFUL) - ((uint64_t)el0_code & 0xFFFFFFFFFFFFUL);
    drop_to_el0(CODE_VA + off, EL0_SP_VA, (uint64_t *)&g_return_pc);
    CHECK_EQ("EL0 did not return", g_done, 1, 80);
    return b[1];
}

static void expect_abort(const uint8_t *snippet, uint64_t addr, uint64_t unchanged, uint64_t code)
{
    uint64_t r = run(snippet, addr);
    if (g_faults == 0) fail_at("wild access succeeded at", addr, r, code);
    CHECK_EQ("FAR", g_far, addr, code + 1);
    if (unchanged) CHECK_EQ("wild load changed its register", r, 0x5A5A, code + 2);
}

static void wild_pointers(uint64_t code)
{
    /* Where a linear shift of the user range by a constant puts the emulator's window, the window's own addresses, an
     * address one bit away from valid ones, and garbage. */
    static const uint64_t bases[] = {
        0x00007FE000000000UL, 0xFFFF800000000000UL, 0x0000800000000000UL + (1UL << 48), 0x0001000000000000UL,
        0x0001AAAA00000000UL, 0xFFFE7FE000000000UL, 0xFFFE800000000000UL, 0x8000000000000000UL, 0x0000802000000000UL,
        0xFFFEFFE000000000UL, 0xFFFF7FE000000000UL,
    };
    /* Stub, control pages (context, stacks, tables), the code areas and the physmap. */
    static const uint64_t offsets[] = {
        0, 0x1000, 0x1000000, 0x1000010, 0x1001000, 0x1001800, 0x1002000, 0x1003000, 0x1020000, 0x1100000, 0x2000000,
        0x4000000, 0x10000000, 0x20000000, 0x40000000, 0x80000000, 0x100000000UL, 0x140000000UL, 0x1FFFFFFFF8UL, 0x401000,
        0x200000,
    };
    for (unsigned i = 0; i < sizeof(bases) / sizeof(bases[0]); i++) {
        for (unsigned j = 0; j < sizeof(offsets) / sizeof(offsets[0]); j++) {
            uint64_t a = bases[i] + offsets[j];
            /* TBI: the top byte is ignored, so some of these are valid. */
            uint64_t page = a & 0x00FFFFFFFFFFF000UL;
            if (page == BOX_VA || page == LOW_VA || page == TOP_VA || page == MID_VA || page == CODE_VA) continue;
            expect_abort(el0_ldr, a, 1, code);
            expect_abort(el0_str, a, 0, code + 3);
            expect_abort(el0_ldrb, a, 0, code + 6);
            expect_abort(el0_ldp, a, 1, code + 9);
            expect_abort(el0_ldr_off, a, 1, code + 12);
            expect_abort(el0_ldr_idx, a, 1, code + 15);
        }
    }
}

static void valid_pointers(int low, uint64_t code)
{
    volatile uint64_t *d = (volatile uint64_t *)(TTBR1_BASE | (uint64_t)data);
    const uint64_t want = 0x1234567890ABCDEFUL;
    const uint64_t vas[] = { TOP_VA, MID_VA, 0x5A00000000000000UL | TOP_VA, LOW_VA, 0xFF00000000000000UL | LOW_VA };
    for (int i = 0; i < (low ? 5 : 2); i++) {
        for (int k = 0; k < 2; k++) {
            uint64_t a = vas[i] + (k ? 0xFF8 : 0);
            d[0] = d[511] = want;
            CHECK_EQ("ldr", run(el0_ldr, a), want, code);
            CHECK_EQ("ldrb", run(el0_ldrb, a), 0xEF, code);
            CHECK_EQ("ldr offset", run(el0_ldr_off, a), want, code + 1);
            CHECK_EQ("ldr index", run(el0_ldr_idx, a), want, code + 2);
            CHECK_EQ("ldxr/stxr", run(el0_ldadd, a), want, code + 3);
            CHECK_EQ("ldxr/stxr stored", d[k ? 511 : 0], want + 1, code + 4);
            run(el0_str, a);
            CHECK_EQ("str", d[k ? 511 : 0], 0x5A5A, code + 5);
            CHECK_EQ("loop", run(el0_loop, a), 0x5A5AUL * 4096, code + 6);
            CHECK_EQ("no faults", g_faults, 0, code + 7);
        }
    }
}

__attribute__((noinline))
static void run_high_kernel(void)
{
    g_uart_base = TTBR1_BASE | PL011_PA;
    valid_pointers(0, 100);
    wild_pointers(110);
    /* The first low access of the process is completed by the fault handler, the second one by the load itself. */
    ((volatile uint64_t *)(TTBR1_BASE | (uint64_t)data))[0] = 0x12348001;
    CHECK_EQ("ldrsh, emulated", run(el0_ldrsh, LOW_VA), 0xFFFF8001, 128);
    CHECK_EQ("ldrsh", run(el0_ldrsh, LOW_VA), 0xFFFF8001, 129);
    valid_pointers(1, 130);
    wild_pointers(140);
    valid_pointers(1, 160);
    uart_puts("WILD_POINTERS_PASS\n");
    psci_system_off();
}

int main(void)
{
    uint64_t *t0 = alloc_page();
    uint64_t *t1 = alloc_page();
    uint64_t rw_kern = PT_AF | PT_SH_INNER | PT_AP_EL1_RW | PT_ATTR(0);
    uint64_t rw_user = PT_AF | PT_SH_INNER | PT_AP_ALL_RW | PT_ATTR(0) | PT_PXN;
    uint64_t rx_user = PT_AF | PT_SH_INNER | PT_AP_ALL_RO | PT_ATTR(0) | PT_PXN;

    for (uint64_t off = 0; off < 0x200000; off += 4096) {
        uint64_t pa = 0x40000000UL + off;
        map_4k_flags(t0, pa, pa, rw_kern, 0, alloc_page);
        map_4k_flags(t1, TTBR1_BASE | pa, pa, rw_kern, 0, alloc_page);
    }
    map_4k_flags(t1, TTBR1_BASE | PL011_PA, PL011_PA, rw_kern | PT_PXN | PT_UXN, 0, alloc_page);
    map_4k_flags(t0, CODE_VA, (uint64_t)el0_code, rx_user, 0, alloc_page);
    map_4k_flags(t0, BOX_VA, (uint64_t)box, rw_user, 0, alloc_page);
    map_4k_flags(t0, LOW_VA, (uint64_t)data, rw_user, 0, alloc_page);
    map_4k_flags(t0, TOP_VA, (uint64_t)data, rw_user, 0, alloc_page);
    map_4k_flags(t0, MID_VA, (uint64_t)data, rw_user, 0, alloc_page);
    map_4k_flags(t0, EL0_SP_VA - 0x1000, (uint64_t)el0_stack, rw_user, 0, alloc_page);

    write_sysreg("mair_el1", 0xFFUL);
    write_sysreg("tcr_el1", 16UL | (16UL << 16) | (2UL << 30) | (1UL << 37));
    write_sysreg("ttbr0_el1", (1UL << 48) | (uint64_t)t0);
    write_sysreg("ttbr1_el1", (uint64_t)t1);
    write_sysreg("vbar_el1", TTBR1_BASE | (uint64_t)vector_table);
    dsb();
    isb();
    write_sysreg("sctlr_el1", read_sysreg("sctlr_el1") | (1UL << 0) | (1UL << 23)); /* M=1, SPAN=1 */
    isb();

    void (*high_fn)(void) = (void (*)(void))(TTBR1_BASE | (uint64_t)run_high_kernel);
    high_fn();
    return 1;
}
