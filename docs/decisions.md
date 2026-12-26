# Decisions & open questions

Lightweight architecture decision records (ADRs). New decisions are appended, and a decision that is replaced is
marked *Superseded by ADR-xxx*.

---

### ADR-001: Rust as the implementation language
**Status:** Accepted
**Why:** memory safety for a large, complex codebase; good FFI to C for QEMU; strong testing and fuzzing tools.
**Consequence:** the QEMU-side shim is C. `unsafe` is confined to the backend's code emission, the stub, the VMM
and the FFI crates. Since ADR-007, only `luigi-stub`, `luigi-mmu` and `luigi-helpers` must be `no_std`.

### ADR-002: Run translated code inside a KVM VM (Captive-style)
**Status:** Accepted
**Alternatives:** host threads + software MMU/TLB (QEMU TCG style).
**Why:** hardware page tables remove the software TLB lookup from guest memory accesses, page faults are handled
without host exits, and generated code never runs in the host process.
**Consequence:** a custom ring-0 stub, a hypercall exit protocol, and harder debugging. Requires `/dev/kvm`.

### ADR-003: CPU and memory only; QEMU provides the machine and devices
**Status:** Accepted
**Why:** reusing QEMU gives virtio, firmware, migration, the monitor and libvirt/virt-manager compatibility.
**Consequence:** an out-of-tree QEMU accelerator patch against a pinned QEMU version. Device accesses cost a VM
exit plus a QEMU dispatch.

### ADR-004: Hand-written IR and backend (no Cranelift/LLVM)
**Status:** Accepted
**Why:** full control over IR design (flags as values, arm64-specific ops), compile latency and x86 output quality
(EFLAGS fusion, BMI2, AVX-512 tiers).
**Consequence:** more code to write and test. Mitigated by the IR interpreter oracle and differential testing.

### ADR-005: x86-64-v3 minimum, v4 optimization tier
**Status:** Accepted
**Why:** v3 gives FMA, BMI2, AVX2, LZCNT. v4 adds 32 vector registers (one per arm64 V register), `vpternlog`,
`vrange` and masking.
**Consequence:** no pre-2013 CPUs. Two lowering tiers must give bit-identical results.

### ADR-006: Linux-only host
**Status:** Accepted
**Why:** KVM is Linux-specific.

### ADR-007: The JIT runs on the host, not inside the VM
**Status:** Accepted (resolves former Q3)
**Decision:** decoding, IR, optimization and code generation run in the QEMU process (host userspace), on the
requesting vCPU's host thread, with an optional background worker pool for re-optimization. The VM contains only
translated code and a small stub: exception entry, EL transitions, shadow page-table fill, slow-path accesses,
lookup and chain patching.
**Why:** ordinary `std` Rust and host tooling for the most complex component; easier debugging and profiling; the
VM-resident code stays small and auditable.
**Consequence:** every lookup miss costs a VM exit (a few µs, small next to compile time and amortized by
translating successors in the same request). The code cache is a shared memslot: RW on the host, RX in the VM.
**Note:** the arm64 **page-table walker** (`luigi-mmu`) runs both in the stub (data faults, very frequent) and on
the host (instruction-fetch checks in the JIT). It is not part of the translator. Moving data-fault handling to
the host would mean one VM exit per first touch of every page.

### ADR-008: License GPL-2.0
**Status:** Accepted (resolves former Q1)
**Decision:** Luigi is licensed **GPL-2.0-only** (`SPDX-License-Identifier: GPL-2.0-only`, full text in
`LICENSE`). The QEMU accelerator shim is **GPL-2.0-or-later**, because QEMU accepts new files only under that
license. Linking both into QEMU is fine, since the combined QEMU binary is GPLv2.
**Note:** if Luigi's Rust code itself were ever proposed for inclusion in the QEMU tree (see Q7), it would have to
be relicensed GPL-2.0-or-later. That is easy while there is a single author.

### ADR-009: No LA57; two address-space views + reserved window
**Status:** Accepted (resolves former Q2)
**Decision:** 4-level x86 paging only. Kernel view: TTBR1 shifted by a GS base (zero-cost accesses). User view:
TTBR0 in a direct form (`r14 = -2^48`, no extra instructions, for `[2^47, 2^48)`) and a masked form (mask + bit-47
swap + `- 2^47` and `GS.base = W`, five extra instructions per access, for processes that need it). The `gs:` offset
itself must be canonical on Zen 4. A 128 GiB window, unreachable from user-view guest accesses, holds the stub, code
cache, tables and physmap. Details:
[memory §2–3](memory-and-mmu.md#2-the-address-space-problem-no-la57).
**Why:** LA57 is not available on typical home desktops. 48-bit arm64 address space (2^49) does not fit in
4-level x86 (2^48) unchanged.
**Consequences:** EL0 memory accesses in the masked form cost five extra instructions; guest RAM is limited to
~120 GiB; EL1↔EL0 cross-half accesses use a software TLB or the slow path; fast operation is tuned for Linux ≥ 5.11
layouts (address-space profiles).

### ADR-010: ABA-tolerant exclusive monitor
**Status:** Accepted for now (resolves former Q8)
**Decision:** `LDXR`/`STXR` use a value-based monitor (`lock cmpxchg` / `cmpxchg16b` against the value seen by
`LDXR`), the same trade-off as QEMU TCG. Details: [translator §7.1](translator.md#71-exclusive-monitor-aba-tolerant).
**Revisit if:** real guest software is found that depends on strict LL/SC semantics.

### ADR-011: Broadcast TLBI by checkpoint polling, completed at DSB
**Status:** Accepted
**Decision:** `TLBI … IS` (and other cross-vCPU invalidations) is handled lazily. The issuing vCPU flushes
locally, posts the request to every other vCPU and sets their pending-work flag, and **does not wait**. Each
target sees the flag at its next checkpoint, which is the **same flag test as the interrupt check** at block
entry. It flushes its own per-vCPU state and acks. The issuer **waits only at the next `DSB`**, and only if
acks are still outstanding. Details: [memory §6.1](memory-and-mmu.md#61-broadcast-tlbi-is-shootdown).
**Alternatives:** synchronous IPI on every TLBI (kick and wait for each target, as a host does); stop-the-world
for every vCPU.
**Why:**
- **Nearly free.** The checkpoint test already exists for interrupts, and translated code pays nothing extra.
- **Batches naturally.** Linux issues many TLBIs followed by one `DSB ISH` (range flushes, `flush_tlb_mm`). With
  this scheme they cost one wait instead of one round trip per TLBI.
- **Matches the architecture.** On arm64, a broadcast TLBI is only guaranteed to be complete on other PEs once
  the issuer's following `DSB` completes. Luigi waits at exactly that point and nowhere else.
**Consequences:** `DSB` gains a cheap check of the vCPU's outstanding-ack count. A vCPU spinning at a `DSB` must
keep servicing requests posted to it, otherwise two vCPUs flushing at the same time deadlock. vCPUs that are not
running guest code (WFI, exits to the host) count as acked and flush before they re-enter the guest. The stress
tests for this land in M7.

### ADR-012: Hand-written A64 decode tree
**Status:** Accepted (M1)
**Decision:** `luigi-a64` decodes with hand-written `match` trees that follow the Arm ARM's encoding-index
hierarchy (op0 → class → group), not with a decoder generated from an `encodings.toml` table.
**Alternatives:** the table-driven generator originally planned in [translator §1](translator.md#1-decoder-luigi-a64).
**Why:** the operand extraction (bit masks, shifted immediates, unallocated combinations) is most of the work and
does not fit a mask/value table well, so a table would still need hand-written field code per class. The tree is
plain Rust, has no build step, and the `llvm-mc` fuzzer (`cargo xtask fuzz-decoder`) checks it against an
independent decoder.
**Revisit if:** FP/AdvSIMD (M5) makes the tree unwieldy; a generator could then cover just those classes.

### ADR-013: Single-result IR with acyclic regions
**Status:** Accepted (M1)
**Decision:** every IR instruction has at most one result. Flag computations are separate instructions next to
the arithmetic (`v = add a, b` and `f = add_flags a, b`), so dead flags disappear through DCE and the backend can
emit one x86 instruction for both. Regions have no phis and no back edges: guest loops close through block
chaining.
**Alternatives:** multi-result ops (`add_flags → (result, nzcv)`), phis and loops inside regions.
**Why:** single results keep the builder, verifier, interpreter, text format and passes simple, and acyclic
regions make liveness a single linear pass and let the register allocator give each value one location for its
whole life. Superblocks (M8) stay acyclic; loops inside a region would need phis, and are revisited with them.

---

### ADR-014: Privilege and permission mapping (P-1)
**Status:** Accepted (M4; resolves former Q4, was proposal P-1)
**Decision:** in short (full description:
[memory §4](memory-and-mmu.md#4-privilege--permission-mapping-detail-for-adr-014)):
- Guest pages are only *data* to x86, so all guest mappings are NX and **execute permissions (PXN/UXN, implicit
  PXN, WXN, table XN bits) are checked by the host JIT** when it creates lookup entries. Lookup entries are
  dropped by TLBI.
- **Data permissions are enforced by view contents**: the user view holds only EL0-accessible TTBR0 pages and the
  kernel view only TTBR1 pages, with `R/W` from `AP[2]` and `CR0.WP = 1`.
- **PAN** is free in the normal case (no EL0-accessible pages in TTBR1). EL1 plain accesses to user memory take
  the in-VM slow path, which applies PAN, and `LDTR`/`STTR` use an inline software TLB with EL0 permission checks.
- EL0 runs at **ring 3** and EL1 at ring 0, with SMEP, for defense in depth.

**Why:** x86 has a single NX bit and no "access as user" instruction; checking at translation time and choosing
view contents needs neither.
**Consequences:** older kernels' uaccess patterns take the slow path. The cost of those `#GP`s and of ring 3 against
an EL0-at-ring-0 option (Q9) has not been compared.

---

## Proposed (needs a prototype before acceptance)

### P-2: libvirt/virt-manager integration (former Q5)
Research and plan: [QEMU integration §6](qemu-integration.md#6-libvirt-and-virt-manager-research-for-q5).
- Passing `-accel luigi` through libvirt **does not work** (libvirt always emits its own `-accel tcg` first, and
  QEMU uses the first accelerator that initializes).
- **Phase 1:** the Luigi-patched QEMU honours `LUIGI_REPLACE_TCG=1`, set per domain with libvirt's `<qemu:env>`.
  It works with stock libvirt and virt-manager (the domain is marked tainted).
- **Phase 2:** a `luigi` domain type in libvirt plus small virt-manager changes. This realistically requires
  `accel/luigi` in upstream QEMU first (→ Q7).

---

## Open questions

| # | Question | Notes |
|---|---|---|
| Q6 | GIC CPU interface: how much of `ICC_*` to move into the stub? | **Decided: nothing.** In an 8-vCPU kernel build `ICC_*` accesses cause about 500 exits per second and vCPU, and in a boot about 9,000 in total. At a few µs each that is well under 1 % of the time. Look again if a guest with much more interrupt traffic matters. |
| Q7 | Upstream `accel/luigi` into QEMU, or stay out of tree? | **Linked to P-2:** libvirt/virt-manager support depends on it. Existing accelerators all wrap a platform hypervisor API, while Luigi would bring a large external Rust library, so expect maintainer questions about where that code lives (separate library vs. QEMU's Rust tree, see the ADR-008 note). M6 is done and Linux boots, so this can be decided. Open. |
| Q9 | EL0 at ring 3 (current) or ring 0? | Ring 3 gives defense in depth, and ring 0 saves the `syscall`/`sysret` transitions. M4 is implemented, but this was not measured. Open. |
| Q10 | Address-space profiles for non-Linux / older-Linux guests | Which guests matter (FreeBSD? Linux 5.4–5.10)? Their layouts decide hole and window placement. |

## Assumptions made while writing these docs

- Guest boots at EL1; EL2/EL3, AArch32 and big-endian are out of scope.
- The advertised CPU feature set is ARMv8.0-A + LSE + crypto + CRC32 + PAN + FP16 + DotProd + LRCPC
  ([Arm features](arm-features.md)). No SVE, MTE, FEAT_LVA or HAFDBS.
- Primary guest OS is Linux ≥ 5.11.
- Performance targets are relative to QEMU TCG on the same host.
