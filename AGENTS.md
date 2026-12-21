# Agent notes

## Dev host CPU: PCID is supported

The dev host (AMD Ryzen 7 8845HS, Zen 4, HP laptop) **has PCID**. Every Zen 4 CPU has it, and the host kernel uses it.
The HP firmware misreports it: CPUID.1:ECX bit 17 (PCID) reads 0, while INVPCID reads 1. This is a firmware quirk on
this machine, not a missing CPU feature.

Do not conclude from CPUID, `/proc/cpuinfo` or `KVM_GET_SUPPORTED_CPUID` that this host lacks PCID, and do not
redesign ADR-009 or `docs/host-cpu.md` around a "no PCID" host.
