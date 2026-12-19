/* CoreMark port for luigi-harness hosted mode: timing and output through HVC calls.
 * SPDX-License-Identifier: GPL-2.0-only */
#include <stdarg.h>

#include "coremark.h"
#include "core_portme.h"
#include "luigi_hosted.h"

#if VALIDATION_RUN
volatile ee_s32 seed1_volatile = 0x3415;
volatile ee_s32 seed2_volatile = 0x3415;
volatile ee_s32 seed3_volatile = 0x66;
#endif
#if PERFORMANCE_RUN
volatile ee_s32 seed1_volatile = 0x0;
volatile ee_s32 seed2_volatile = 0x0;
volatile ee_s32 seed3_volatile = 0x66;
#endif
#if PROFILE_RUN
volatile ee_s32 seed1_volatile = 0x8;
volatile ee_s32 seed2_volatile = 0x8;
volatile ee_s32 seed3_volatile = 0x8;
#endif
volatile ee_s32 seed4_volatile = ITERATIONS;
volatile ee_s32 seed5_volatile = 0;

/* Ticks are milliseconds. */
#define EE_TICKS_PER_SEC 1000

static CORETIMETYPE start_time_val, stop_time_val;

static CORETIMETYPE now_ms(void)
{
    return (CORETIMETYPE)(luigi_hvc(LUIGI_HVC_TIME_NS, 0) / 1000000);
}

void start_time(void) { start_time_val = now_ms(); }
void stop_time(void) { stop_time_val = now_ms(); }
CORE_TICKS get_time(void) { return (CORE_TICKS)(stop_time_val - start_time_val); }
secs_ret time_in_secs(CORE_TICKS ticks) { return (secs_ret)ticks / EE_TICKS_PER_SEC; }

ee_u32 default_num_contexts = 1;

void portable_init(core_portable *p, int *argc, char *argv[])
{
    (void)argc;
    (void)argv;
    if (sizeof(ee_ptr_int) < sizeof(ee_u8 *))
        ee_printf("ERROR! Please define ee_ptr_int to a type that holds a pointer!\n");
    if (sizeof(ee_u32) != 4)
        ee_printf("ERROR! Please define ee_u32 to a 32b unsigned type!\n");
    p->portable_id = 1;
}

void portable_fini(core_portable *p) { p->portable_id = 0; }

/* The compiler may call these even in freestanding code. */
void *memset(void *s, int c, size_t n)
{
    unsigned char *p = s;
    while (n--)
        *p++ = (unsigned char)c;
    return s;
}

void *memcpy(void *d, const void *s, size_t n)
{
    unsigned char *dp = d;
    const unsigned char *sp = s;
    while (n--)
        *dp++ = *sp++;
    return d;
}

/* A small printf: %[-0][width][l|ll|z]{d,i,u,x,X,c,s,%}. */
static void out(char c) { luigi_hvc(LUIGI_HVC_PUTCHAR, (unsigned char)c); }

static int out_num(unsigned long long v, int base, int upper, int neg, int width, int zero, int left)
{
    char buf[24];
    int n = 0, len, i;
    const char *digits = upper ? "0123456789ABCDEF" : "0123456789abcdef";
    do {
        buf[n++] = digits[v % base];
        v /= base;
    } while (v);
    len = n + neg;
    if (neg && zero)
        out('-');
    for (i = len; !left && i < width; i++)
        out(zero ? '0' : ' ');
    if (neg && !zero)
        out('-');
    while (n)
        out(buf[--n]);
    for (i = len; left && i < width; i++)
        out(' ');
    return len > width ? len : width;
}

int ee_printf(const char *fmt, ...)
{
    va_list ap;
    int count = 0;
    va_start(ap, fmt);
    for (; *fmt; fmt++) {
        int width = 0, zero = 0, left = 0, lng = 0;
        if (*fmt != '%') {
            out(*fmt);
            count++;
            continue;
        }
        fmt++;
        for (;; fmt++) {
            if (*fmt == '0')
                zero = 1;
            else if (*fmt == '-')
                left = 1;
            else
                break;
        }
        while (*fmt >= '0' && *fmt <= '9')
            width = width * 10 + (*fmt++ - '0');
        while (*fmt == 'l' || *fmt == 'z') {
            lng++;
            fmt++;
        }
        switch (*fmt) {
        case 'd':
        case 'i': {
            long long v = lng ? va_arg(ap, long) : va_arg(ap, int);
            count += out_num(v < 0 ? -(unsigned long long)v : (unsigned long long)v, 10, 0, v < 0, width, zero, left);
            break;
        }
        case 'u':
        case 'x':
        case 'X': {
            unsigned long long v = lng ? va_arg(ap, unsigned long) : va_arg(ap, unsigned int);
            count += out_num(v, *fmt == 'u' ? 10 : 16, *fmt == 'X', 0, width, zero, left);
            break;
        }
        case 'c':
            out((char)va_arg(ap, int));
            count++;
            break;
        case 's': {
            const char *s = va_arg(ap, const char *);
            int len = 0, i;
            while (s[len])
                len++;
            for (i = len; !left && i < width; i++)
                out(' ');
            for (i = 0; i < len; i++)
                out(s[i]);
            for (i = len; left && i < width; i++)
                out(' ');
            count += len > width ? len : width;
            break;
        }
        case '%':
            out('%');
            count++;
            break;
        default:
            out('%');
            count++;
            if (!*fmt) {
                fmt--; /* a lone '%' at the end */
                break;
            }
            out(*fmt);
            count++;
            break;
        }
    }
    va_end(ap);
    return count;
}
