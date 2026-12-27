/* The architecture suite: many small tests in one image, of which one runs per boot.
 *
 * The number of the test is the 32-bit word at SELECT_PA; LIST_TESTS prints all names instead. `arch_kvm` runs the
 * suite on Luigi, and `cargo xtask arch-reference` runs it on QEMU's CPU models, which checks the tests themselves.
 *
 * A test reports every wrong value it finds and goes on. Features that an ID register announces are tested if they
 * are there; if they are not, their instructions and registers have to be UNDEFINED.
 * SPDX-License-Identifier: GPL-2.0-only */
#ifndef LUIGI_ARCH_SUITE_H
#define LUIGI_ARCH_SUITE_H

#include <stdint.h>

#define SELECT_PA  0x40180000UL
#define LIST_TESTS 0xFFFFFFFFU
#define UART_PA    0x09000000UL
#define GICD_PA    0x08000000UL
#define GICC_PA    0x08010000UL

typedef uint64_t u64;
typedef uint32_t u32;

struct test {
    const char *name;
    /* The feature in `luigi_testvec::arch` that the test belongs to. */
    const char *feature;
    void (*run)(void);
};

/* Test `group.name`, for the feature `feat`. */
#define TEST(group, name, feat) \
    static void test_##group##_##name(void); \
    static const struct test entry_##group##_##name __attribute__((section(".tests"), used, aligned(8))) = { \
        #group "." #name, feat, test_##group##_##name}; \
    static void test_##group##_##name(void)

void expect_eq(const char *what, u64 got, u64 want);
void skip(const char *why);
void fatal(const char *what);

#define STR2(x) #x
#define STR(x)  STR2(x)
#define EXPECT_EQ(what, got, want) expect_eq(what " (" __FILE_NAME__ ":" STR(__LINE__) ")", (u64)(got), (u64)(want))
#define EXPECT(what, cond)         EXPECT_EQ(what, !!(cond), 1)
#define SKIP_UNLESS(cond, why) do { if (!(cond)) { skip(why); return; } } while (0)

#define read_sysreg(reg) ({ u64 _v; __asm__ volatile("mrs %0, " reg : "=r"(_v)::"memory"); _v; })
#define write_sysreg(reg, val) do { \
    u64 _v = (u64)(val); \
    __asm__ volatile("msr " reg ", %0\n isb" ::"r"(_v) : "memory"); \
} while (0)
#define isb() __asm__ volatile("isb" ::: "memory")
#define dsb() __asm__ volatile("dsb sy" ::: "memory")

/* An unsigned 4-bit field of an ID register. */
#define ID_FIELD(reg, lsb) ((read_sysreg(reg) >> (lsb)) & 0xF)

/* ---- Exceptions ---- */

/* The last synchronous exception. */
struct trap {
    u64 count, vec, esr, elr, far, spsr, daif, spsel;
    u64 regs[31];
};
/* The last interrupt. */
struct irq {
    u64 count, vec, id, spsr;
};
extern volatile struct trap trap;
extern volatile struct irq irq;
extern volatile u64 trap_resume;
void eret_to(u64 pc, u64 spsr, u64 sp_el0, u64 x0);

#define A(...) __VA_ARGS__
/* Runs `code`. If it raises an exception, `trap` describes it and execution goes on after `code`. `code` may use
 * x15-x17. Label 98 is before the code. */
#define TRY(code, outs, ins) do { \
    trap.count = 0; \
    __asm__ volatile("adr x17, 99f\n adrp x16, trap_resume\n str x17, [x16, :lo12:trap_resume]\n98:\n" code "\n99:\n" \
                     : outs : ins : "x15", "x16", "x17", "cc", "memory"); \
    trap_resume = 0; \
} while (0)
#define TRY0(code) TRY(code, , )

#define ESR_EC(esr)   (((esr) >> 26) & 0x3F)
#define ESR_UNDEF     (1UL << 25)
#define ESR_ISS(esr)  ((esr) & 0x1FFFFFF)
#define ESR_FSC(esr)  ((esr) & 0x3F)
#define ESR_WNR(esr)  (((esr) >> 6) & 1)
#define EC_ILLEGAL    0x0E
#define EC_SVC        0x15
#define EC_SYSREG     0x18
#define EC_IABT_EL0   0x20
#define EC_IABT_EL1   0x21
#define EC_PC_ALIGN   0x22
#define EC_DABT_EL0   0x24
#define EC_DABT_EL1   0x25
#define EC_SP_ALIGN   0x26
#define EC_BREAKPOINT_EL0 0x30
#define EC_STEP_EL0   0x32
#define EC_WATCHPOINT_EL0 0x34
#define EC_BRK        0x3C
#define FSC_ALIGNMENT 0x21

#define EXPECT_NO_TRAP(what) EXPECT_EQ(what ": exceptions", trap.count, 0)
#define EXPECT_UNDEF(what) do { \
    EXPECT_EQ(what " is UNDEFINED", trap.count, 1); \
    if (trap.count) EXPECT_EQ(what ": ESR", trap.esr, ESR_UNDEF); \
} while (0)
/* Expects that `code` is UNDEFINED at EL1. */
#define UNDEF(what, code) do { TRY(code, , ); EXPECT_UNDEF(what); } while (0)
/* Expects that `code` runs at EL1. */
#define RUNS(what, code) do { TRY(code, , ); EXPECT_NO_TRAP(what); } while (0)

#define PSTATE_EL0  0x3C0UL /* EL0t, DAIF masked */
#define PSTATE_EL1H 0x3C5UL
#define PSTATE_EL1T 0x3C4UL
#define PSTATE_SS   (1UL << 21)
#define PSTATE_IL   (1UL << 20)

/* Code for EL0. It sits in pages of its own, so that it can be mapped for EL0. The code can use every register; x0
 * holds an argument. It ends with `svc #0`, and any exception ends it. */
#define EL0_CODE(name, code) \
    extern char name[]; \
    __asm__(".pushsection .el0text,\"ax\"\n.balign 16\n" #name ":\n" code "\n svc #0\n.popsection\n")
/* Runs EL0_CODE and describes the exception that ended it in `trap`. */
void run_el0(const char *code, u64 x0);
/* The address of EL0_CODE for EL0: another one after `map_el0_code`. */
u64 el0_address(const char *code);
#define EXPECT_EL0_DONE(what) EXPECT_EQ(what ": ended by SVC", trap.esr, (u64)EC_SVC << 26 | 1UL << 25)

/* ---- MMU ---- */

/* Descriptor bits. */
#define D_VALID   1UL
#define D_TABLE   3UL
#define D_PAGE    3UL
#define D_BLOCK   1UL
#define D_ATTR(i) ((u64)(i) << 2)
#define D_USER    (1UL << 6)
#define D_RO      (1UL << 7)
#define D_SH      (3UL << 8)
#define D_AF      (1UL << 10)
#define D_NG      (1UL << 11)
#define D_DBM     (1UL << 51)
#define D_CONT    (1UL << 52)
#define D_PXN     (1UL << 53)
#define D_UXN     (1UL << 54)
#define D_PXNT    (1UL << 59)
#define D_UXNT    (1UL << 60)
#define D_APT_NOEL0 (1UL << 61)
#define D_APT_RO  (1UL << 62)
/* Normal write-back memory for EL1, or for both. */
#define NORMAL    (D_AF | D_SH | D_ATTR(0))
#define DEVICE    (D_AF | D_ATTR(1) | D_PXN | D_UXN)

#define SCTLR_M   (1UL << 0)
#define SCTLR_A   (1UL << 1)
#define SCTLR_SA  (1UL << 3)
#define SCTLR_SA0 (1UL << 4)
#define SCTLR_UMA (1UL << 9)
#define SCTLR_DZE (1UL << 14)
#define SCTLR_UCT (1UL << 15)
#define SCTLR_NTWI (1UL << 16)
#define SCTLR_NTWE (1UL << 18)
#define SCTLR_WXN (1UL << 19)
#define SCTLR_UCI (1UL << 26)
#define TCR_EPD0  (1UL << 7)
#define TCR_EPD1  (1UL << 23)
#define TCR_TBI0  (1UL << 37)
#define TCR_HA    (1UL << 39)
#define TCR_HPD0  (1UL << 41)
#define TCR_E0PD0 (1UL << 55)
#define TCR_E0PD1 (1UL << 56)
/* 48-bit addresses, 4 KiB pages, 40-bit output addresses, inner shareable write-back walks. */
#define TCR_BASE  (16UL | 16UL << 16 | 1UL << 8 | 1UL << 10 | 3UL << 12 | 1UL << 24 | 1UL << 26 | 3UL << 28 | 2UL << 30 | 2UL << 32)

/* The area for the tests: nothing is mapped here at first. `tt.l1[0]` points to `tt.l2`, whose entry 0 points to
 * `tt.l3`, so the first 2 MiB are pages. */
#define TVA 0x8000000000UL
struct tables {
    u64 l0[512], l1[512], l2[512], l3[512], dev[512], low[512], ram[512];
};
extern struct tables tt;
/* Pages to map. */
extern uint8_t page_a[4096], page_b[4096];
/* Turns the MMU on: RAM and the devices are mapped 1:1 for EL1, code read-only. TVA is as above. */
void mmu_on(void);
void tlbi_all(void);
/* Maps the page `index` of TVA and drops all TLB entries. */
u64 map(u32 index, const void *pa, u64 flags);
/* Maps the EL0 code at TVA + 1 MiB; `run_el0` then uses that address. */
void map_el0_code(void);
/* Turns the MMU on, maps the EL0 code, and maps `page_a` for EL0, writable. Returns the address of that page. */
u64 user_page(void);
#define PA_MASK 0x0000FFFFFFFFF000UL

static inline void sctlr_set(u64 bits) { write_sysreg("sctlr_el1", read_sysreg("sctlr_el1") | bits); }
static inline void sctlr_clear(u64 bits) { write_sysreg("sctlr_el1", read_sysreg("sctlr_el1") & ~bits); }

/* ---- Interrupts and time ---- */
void gic_on(void);
/* Milliseconds in counter ticks. */
u64 ms(u64 n);
#define count_now() ({ isb(); read_sysreg("cntvct_el0"); })

#endif
