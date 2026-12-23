/* M4 test: one physical code page mapped at two EL0 addresses. Luigi shares its translations between them, so
 * everything that depends on the PC must follow the address the code runs at.
 * SPDX-License-Identifier: GPL-2.0-only */
#include "m4_common.h"

#define VA_1    0x0000005500010000UL
#define VA_2    0x0000FFFF87654000UL
#define VA_BAD  0x0000006600000000UL

static uint8_t pt_pool[64 * 4096] __attribute__((aligned(4096)));
static uint64_t pt_idx;

static uint64_t *alloc_page(void)
{
    uint64_t *p = (uint64_t *)&pt_pool[pt_idx * 4096];
    pt_idx++;
    for (int i = 0; i < 512; i++) p[i] = 0;
    return p;
}

/* `code_page` is followed by `next_1` in one mapping and by `next_2` in the other, and preceded by `prev_page`. */
extern uint32_t prev_page[], code_page[], next_1[], next_2[], patch_insn[], load_insn[], svc_insn[], ret_addr[];
__asm__(
    ".pushsection .data\n"
    ".balign 4096\n"
    "prev_page:\n"
    "    .fill 1023, 4, 0xd503201f\n"
    "    add x5, x5, #1\n"            /* falls through into code_page + 0 */
    "code_page:\n"
    "    cbnz x5, 1f\n"                /* reached from prev_page */
    "    b code_page - 4\n"             /* backwards out of the page */
    "1:  adr x9, code_page\n"
    "    adrp x10, code_page + 0x3000\n"
    "    ldr x11, 5f\n"
    "    bl 2f\n"
    "ret_addr:\n"
    "    b 3f\n"
    "2:  mov x12, x30\n"
    "    ret\n"
    "3:  mov x13, #0\n"
    "    mov x14, #300\n"
    "4:  add x13, x13, x14\n"           /* a loop inside the page */
    "    subs x14, x14, #1\n"
    "    b.ne 4b\n"
    "patch_insn:\n"
    "    mov x15, #1\n"
    "load_insn:\n"
    "    ldr x16, [x6]\n"              /* faults: x6 is VA_BAD */
    "    b code_page + 0x1000\n"        /* forwards out of the page */
    "    .balign 8\n"
    "5:  .quad 0x1122334455667788\n"
    "    .balign 4096\n"
    "next_1:\n"
    "    mov x0, #1\n"
    "    b 6f\n"
    "    .balign 256\n"
    "6:  svc #0\n"
    "    .balign 4096\n"
    "next_2:\n"
    "    mov x0, #2\n"
    "    b 7f\n"
    "    .balign 256\n"
    "svc_insn:\n"
    "7:  svc #0\n"
    "    .balign 4096\n"
    ".popsection\n");

/* EL0 starts here with x5 = 0 and x6 = VA_BAD, whatever the kernel left in them. */
extern uint32_t start_page[];
__asm__(
    ".pushsection .data\n"
    ".balign 4096\n"
    "start_page:\n"
    "    ldp x7, x6, [sp]\n"
    "    mov x5, #0\n"
    "    br x7\n"
    "    .balign 4096\n"
    ".popsection\n");

#define START_VA  0x0000005600000000UL
#define ARGS_VA   0x0000005600001000UL
static uint64_t args_page[512] __attribute__((aligned(4096)));

static volatile uint64_t g_return_pc;
static uint64_t g_regs[31];
static volatile uint64_t g_svc_elr;
static volatile uint64_t g_fault_elr;
static volatile uint64_t g_fault_far;
static volatile uint64_t g_faults;

void trap_handler(uint64_t vec_off, uint64_t *regs)
{
    (void)vec_off;
    uint64_t esr = read_sysreg("esr_el1");
    uint64_t elr = read_sysreg("elr_el1");
    uint64_t ec = (esr >> 26) & 0x3F;
    if (ec == 0x24) {
        g_faults++;
        g_fault_elr = elr;
        g_fault_far = read_sysreg("far_el1");
        write_sysreg("elr_el1", elr + 4);
        return;
    }
    if (ec != 0x15) fail_at("unexpected trap", esr, elr, 99);
    for (int i = 0; i < 31; i++) g_regs[i] = regs[i];
    g_svc_elr = elr;
    write_sysreg("spsr_el1", 0x3C5);
    write_sysreg("elr_el1", g_return_pc);
}

#define OFF(sym) ((uint64_t)(sym) - (uint64_t)code_page)

static void run_at(uint64_t va, uint64_t next, uint64_t patched, uint64_t code)
{
    args_page[0] = va;
    args_page[1] = VA_BAD;
    g_faults = 0;
    drop_to_el0(START_VA, ARGS_VA, (uint64_t *)&g_return_pc);
    CHECK_EQ("page after the shared one", g_regs[0], next, code);
    CHECK_EQ("page before the shared one", g_regs[5], 1, code + 1);
    CHECK_EQ("ADR", g_regs[9], va, code + 2);
    CHECK_EQ("ADRP", g_regs[10], va + 0x3000, code + 3);
    CHECK_EQ("LDR literal", g_regs[11], 0x1122334455667788UL, code + 4);
    CHECK_EQ("BL return address", g_regs[12], va + OFF(ret_addr), code + 5);
    CHECK_EQ("loop", g_regs[13], 300 * 301 / 2, code + 6);
    CHECK_EQ("patched instruction", g_regs[15], patched, code + 7);
    CHECK_EQ("fault count", g_faults, 1, code + 8);
    CHECK_EQ("fault ELR", g_fault_elr, va + OFF(load_insn), code + 9);
    CHECK_EQ("fault FAR", g_fault_far, VA_BAD, code + 10);
    CHECK_EQ("SVC ELR", g_svc_elr, va + 0x1000 + ((uint64_t)svc_insn - (uint64_t)next_2) + 4, code + 11);
}

int main(void)
{
    uint64_t *l0 = alloc_page();
    uint64_t kern = PT_AF | PT_SH_INNER | PT_AP_EL1_RW | PT_ATTR(0);
    uint64_t rx = PT_AF | PT_SH_INNER | PT_AP_ALL_RO | PT_ATTR(0) | PT_PXN;
    for (uint64_t pa = 0x40000000UL; pa < 0x40200000UL; pa += 4096) {
        map_4k_flags(l0, pa, pa, kern, 0, alloc_page);
    }
    map_4k_flags(l0, PL011_PA, PL011_PA, kern | PT_PXN | PT_UXN, 0, alloc_page);
    map_4k_flags(l0, START_VA, (uint64_t)start_page, rx, 0, alloc_page);
    map_4k_flags(l0, ARGS_VA, (uint64_t)args_page, rx | PT_UXN, 0, alloc_page);
    uint64_t vas[2] = { VA_1, VA_2 };
    for (int i = 0; i < 2; i++) {
        map_4k_flags(l0, vas[i] - 0x1000, (uint64_t)prev_page, rx, 0, alloc_page);
        map_4k_flags(l0, vas[i], (uint64_t)code_page, rx, 0, alloc_page);
        map_4k_flags(l0, vas[i] + 0x1000, (uint64_t)(i ? next_2 : next_1), rx, 0, alloc_page);
    }

    write_sysreg("mair_el1", 0xFFUL);
    write_sysreg("tcr_el1", 16UL | (16UL << 16) | (2UL << 30));
    write_sysreg("ttbr0_el1", (uint64_t)l0);
    write_sysreg("ttbr1_el1", (uint64_t)alloc_page());
    write_sysreg("vbar_el1", (uint64_t)vector_table);
    dsb();
    isb();
    write_sysreg("sctlr_el1", read_sysreg("sctlr_el1") | 1UL | (1UL << 23));
    isb();

    /* Alternate, so each address runs code that the other one translated and chained. */
    for (int round = 0; round < 3; round++) {
        run_at(VA_1, 1, 1, 1);
        run_at(VA_2, 2, 1, 21);
    }

    /* Changing the code through a third address must reach both. */
    patch_insn[0] = 0xD2800000u | (7u << 5) | 15u; /* mov x15, #7 */
    __asm__ volatile("dc cvau, %0\n dsb ish\n ic ivau, %0\n dsb ish\n isb" :: "r"(patch_insn) : "memory");
    run_at(VA_2, 2, 7, 41);
    run_at(VA_1, 1, 7, 61);

    uart_puts("SHARED_CODE_PASS\n");
    psci_system_off();
    return 1;
}
