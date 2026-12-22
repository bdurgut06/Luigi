// SPDX-License-Identifier: GPL-2.0-only
//
// Test-vector runner for `cargo xtask gen-vectors`. Freestanding aarch64 Linux program, run under qemu-aarch64
// (or on arm64 hardware).
//
// It reads input records from stdin. For each one it places the instruction at SLOT in a code page that is
// otherwise full of `BRK #0`, loads the data buffer, and returns from a signal handler into the instruction with
// the record's registers and flags. Whatever the instruction does, the next instruction to run is a BRK (or the
// instruction faults), which raises a signal; the handler writes the resulting state to stdout and starts the
// next record. Signals run on an alternate stack, so the guest SP can point into the data buffer.
//
// Layouts must match xtask/src/vectors.rs.

typedef unsigned long u64;
typedef unsigned int u32;
typedef unsigned char u8;

#define CODE_BASE 0x40000000UL
#define CODE_SIZE 0x10000UL
#define TRAMPOLINE (CODE_BASE + 0x100UL)
#define SLOT (CODE_BASE + 0x8000UL)
#define DATA_BASE 0x50000000UL
#define DATA_SIZE 0x2000UL
#define BRK0 0xd4200000U

struct input {
    u32 insn;
    u32 pad;
    u64 regs[31];
    u64 sp;
    u64 nzcv; // NZCV register layout (bits 31:28)
    u64 vregs[64];
    u32 fpcr;
    u32 fpsr;
    u8 mem[DATA_SIZE];
};

struct output {
    u32 signal;
    u32 pad;
    u64 regs[31];
    u64 sp;
    u64 pc;
    u64 pstate;
    u64 vregs[64];
    u32 fpcr;
    u32 fpsr;
    u8 mem[DATA_SIZE];
};

// AArch64 sigcontext reserved record headers (uapi/asm/sigcontext.h).
struct aarch64_ctx {
    u32 magic;
    u32 size;
};

struct fpsimd_context {
    struct aarch64_ctx head;
    u32 fpsr;
    u32 fpcr;
    u64 vregs[64];
};

#define FPSIMD_MAGIC 0x46508001U

// Kernel layouts (arch/arm64/include/uapi/asm/{sigcontext,ucontext}.h).
struct sigcontext {
    u64 fault_address;
    u64 regs[31];
    u64 sp;
    u64 pc;
    u64 pstate;
    u8 reserved[4096] __attribute__((aligned(16)));
};

static struct fpsimd_context *find_fpsimd(struct sigcontext *mc) {
    u8 *p = mc->reserved;
    u8 *end = mc->reserved + sizeof(mc->reserved);
    while (p + sizeof(struct aarch64_ctx) <= end) {
        struct aarch64_ctx *h = (struct aarch64_ctx *)p;
        if (h->magic == 0 && h->size == 0) break;
        if (h->magic == FPSIMD_MAGIC && h->size >= sizeof(struct fpsimd_context))
            return (struct fpsimd_context *)p;
        if (h->size < sizeof(struct aarch64_ctx) || p + h->size > end) break;
        p += h->size;
    }
    return 0;
}

struct stack {
    void *sp;
    int flags;
    u64 size;
};

struct ucontext {
    u64 flags;
    struct ucontext *link;
    struct stack stack;
    u64 sigmask;
    u8 unused[1024 / 8 - 8];
    struct sigcontext mcontext;
};

struct kernel_sigaction {
    void *handler;
    u64 flags;
    void *restorer;
    u64 mask;
};

#define SA_SIGINFO 0x4UL
#define SA_ONSTACK 0x08000000UL
#define SA_RESTORER 0x04000000UL

static long syscall6(long n, long a, long b, long c, long d, long e, long f) {
    register long x8 __asm__("x8") = n;
    register long x0 __asm__("x0") = a;
    register long x1 __asm__("x1") = b;
    register long x2 __asm__("x2") = c;
    register long x3 __asm__("x3") = d;
    register long x4 __asm__("x4") = e;
    register long x5 __asm__("x5") = f;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2), "r"(x3), "r"(x4), "r"(x5) : "memory");
    return x0;
}

#define SYS_read 63
#define SYS_write 64
#define SYS_exit_group 94
#define SYS_sigaltstack 132
#define SYS_rt_sigaction 134
#define SYS_mmap 222

__attribute__((noreturn)) static void die(int code) {
    syscall6(SYS_exit_group, code, 0, 0, 0, 0, 0);
    __builtin_unreachable();
}

void *memcpy(void *dst, const void *src, u64 n) {
    u8 *d = dst;
    const u8 *s = src;
    while (n--) *d++ = *s++;
    return dst;
}

void *memset(void *dst, int c, u64 n) {
    u8 *d = dst;
    while (n--) *d++ = (u8)c;
    return dst;
}

static int read_all(void *buf, u64 len) {
    u8 *p = buf;
    while (len) {
        long r = syscall6(SYS_read, 0, (long)p, (long)len, 0, 0, 0);
        if (r == 0 && p == buf) return 0; // clean EOF
        if (r <= 0) die(3);
        p += r;
        len -= (u64)r;
    }
    return 1;
}

static void write_all(const void *buf, u64 len) {
    const u8 *p = buf;
    while (len) {
        long r = syscall6(SYS_write, 1, (long)p, (long)len, 0, 0, 0);
        if (r <= 0) die(4);
        p += r;
        len -= (u64)r;
    }
}

static struct input in;
static struct output out;
static int started;
static u8 altstack[65536] __attribute__((aligned(16)));

static void handler(int sig, void *info, void *ctx) {
    (void)info;
    struct sigcontext *mc = &((struct ucontext *)ctx)->mcontext;
    volatile u32 *slot = (volatile u32 *)SLOT;
    u8 *data = (u8 *)DATA_BASE;

    if (started) {
        out.signal = (u32)sig;
        for (int i = 0; i < 31; i++) out.regs[i] = mc->regs[i];
        out.sp = mc->sp;
        out.pc = mc->pc;
        out.pstate = mc->pstate;
        struct fpsimd_context *fp = find_fpsimd(mc);
        if (fp) {
            for (int i = 0; i < 64; i++) out.vregs[i] = fp->vregs[i];
            out.fpcr = fp->fpcr;
            out.fpsr = fp->fpsr;
        } else {
            memset(out.vregs, 0, sizeof out.vregs);
            out.fpcr = 0;
            out.fpsr = 0;
        }
        memcpy(out.mem, data, DATA_SIZE);
        write_all(&out, sizeof out);
    }
    started = 1;

    if (!read_all(&in, sizeof in)) die(0);
    *slot = in.insn;
    __asm__ volatile("dc cvau, %0\n dsb ish\n ic ivau, %0\n dsb ish\n isb" ::"r"(SLOT) : "memory");
    memcpy(data, in.mem, DATA_SIZE);
    for (int i = 0; i < 31; i++) mc->regs[i] = in.regs[i];
    mc->sp = in.sp;
    mc->pstate = (mc->pstate & ~0xf0000000UL) | (in.nzcv & 0xf0000000UL);
    struct fpsimd_context *fp = find_fpsimd(mc);
    if (fp) {
        fp->fpcr = in.fpcr;
        fp->fpsr = in.fpsr;
    }
    // Work around qemu-aarch64 rt_sigreturn not restoring vregs from fpsimd_context:
    // load v0..v31 directly in TRAMPOLINE using x0, restore x0 from tpidr_el0, and branch to SLOT.
    __asm__ volatile("msr tpidr_el0, %0" ::"r"(in.regs[0]));
    mc->regs[0] = (u64)in.vregs;
    mc->pc = TRAMPOLINE;
}

static void emit_trampoline(void) {
    u32 *p = (u32 *)TRAMPOLINE;
    // ldp q(2i), q(2i+1), [x0, #(i*32)]  -> encoding: 0xAD400000 | (imm7 << 15) | ((2i+1) << 10) | (0 << 5) | (2i)
    for (u32 i = 0; i < 16; i++) {
        u32 rt = i * 2;
        u32 rt2 = rt + 1;
        u32 imm7 = (i * 32) / 16;
        *p++ = 0xAD400000U | (imm7 << 15) | (rt2 << 10) | rt;
    }
    // mrs x0, tpidr_el0  (0xD53BD040)
    *p++ = 0xD53BD040U;
    // b SLOT
    long off = ((long)SLOT - (long)p) >> 2;
    *p++ = 0x14000000U | ((u32)off & 0x03FFFFFFU);
    for (u64 a = TRAMPOLINE; a < (u64)p; a += 4)
        __asm__ volatile("dc cvau, %0\n dsb ish\n ic ivau, %0\n dsb ish\n isb" ::"r"(a) : "memory");
}

__attribute__((naked)) static void restorer(void) {
    __asm__ volatile("mov x8, #139\n svc #0"); // rt_sigreturn
}

void _start(void) {
    // PROT_READ|WRITE|EXEC = 7, MAP_PRIVATE|MAP_ANONYMOUS|MAP_FIXED = 0x32
    if (syscall6(SYS_mmap, CODE_BASE, CODE_SIZE, 7, 0x32, -1, 0) != (long)CODE_BASE) die(1);
    if (syscall6(SYS_mmap, DATA_BASE, DATA_SIZE, 3, 0x32, -1, 0) != (long)DATA_BASE) die(1);
    u32 *code = (u32 *)CODE_BASE;
    for (u64 i = 0; i < CODE_SIZE / 4; i++) code[i] = BRK0;
    emit_trampoline();

    struct stack ss = {altstack, 0, sizeof altstack};
    if (syscall6(SYS_sigaltstack, (long)&ss, 0, 0, 0, 0, 0) != 0) die(2);
    struct kernel_sigaction sa = {(void *)handler, SA_SIGINFO | SA_ONSTACK | SA_RESTORER, (void *)restorer, 0};
    static const int signals[] = {4 /* SIGILL */, 5 /* SIGTRAP */, 7 /* SIGBUS */, 11 /* SIGSEGV */};
    for (u64 i = 0; i < sizeof signals / sizeof signals[0]; i++)
        if (syscall6(SYS_rt_sigaction, signals[i], (long)&sa, 0, 8, 0, 0) != 0) die(2);

    __asm__ volatile("brk #0"); // enters the handler, which never returns here
    die(5);
}
