/* Hosted-mode services of luigi-harness, reached with `HVC #0` (x0 = call, x1 = argument, result in x0).
 * SPDX-License-Identifier: GPL-2.0-only */
#ifndef LUIGI_HOSTED_H
#define LUIGI_HOSTED_H

#define LUIGI_HVC_EXIT 0        /* x1 = exit status; does not return */
#define LUIGI_HVC_PUTCHAR 1     /* x1 = byte to write to stdout */
#define LUIGI_HVC_TIME_NS 2     /* returns monotonic nanoseconds */

static inline unsigned long luigi_hvc(unsigned long call, unsigned long arg)
{
    register unsigned long x0 __asm__("x0") = call;
    register unsigned long x1 __asm__("x1") = arg;
    __asm__ volatile("hvc #0" : "+r"(x0) : "r"(x1) : "memory");
    return x0;
}

#endif
