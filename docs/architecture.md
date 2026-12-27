# Architecture

## 1. Overview

Luigi has three layers:

1. **QEMU (unchanged, plus a small accelerator shim):** owns the machine (`-M virt`), devices, the GICv3
   distributor/redistributors, firmware loading, the monitor, migration and the libvirt interface.
2. **Luigi host side (Rust, runs in the QEMU process):**
   - `luigi-vmm` creates an x86-64 KVM VM, registers guest RAM, runs one KVM vCPU per arm64 vCPU and services exits.
   - **The JIT runs here, on the host** (`luigi-jit`: decode → IR → optimize → x86-64). It writes translations into
     a code-cache memory region shared with the VM.
3. **Luigi stub (`luigi-stub`, small `no_std` Rust, runs inside the KVM VM at x86 ring 0):** *no translator.* It
   handles exception and interrupt entry, arm64 EL transitions, shadow page-table filling, slow-path memory
   accesses and the code-cache lookup. On a lookup miss it exits to the host to request a translation.

Translated guest code runs inside the VM at native speed. The JIT and all generated-code management stay on the
host (ADR-007).

```
┌──────────────────────────── host: qemu-system-aarch64 process ────────────────────────────┐
│  QEMU core: machine "virt", GICv3, virtio, PL011, PCIe, fw_cfg, monitor, migration        │
│        ▲ MMIO / sysreg callbacks          │ IRQ lines, reset, state sync                  │
│  accel/luigi (C shim) ──── C ABI (libluigi, cbindgen header) ────┐                        │
│                                                                  ▼                        │
│  luigi-vmm: KVM VM fd · memslots · vCPU threads · exit loop                               │
│  luigi-jit: decoder → IR → passes → x86-64 backend ──writes──► code cache (shared memslot) │
│        │ KVM_RUN ▲ exits: TRANSLATE · MMIO · SYSREG · WFI · PSCI · INVALIDATE             │
└────────┼─────────┼─────────────────────────────────────────────────────────────────────────┘
         ▼         │
┌──────────────────────────── x86-64 KVM guest (one per arm64 VM) ───────────────────────────┐
│  luigi-stub (ring 0): IDT · EL switch trampolines · #PF shadow fill · #GP slow path        │
│                       lookup table (PC → translation) · soft-TLB fill · TLBI handling       │
│  code cache (read-only + executable to the VM):                                            │
│     translated arm64 EL1 code (ring 0, kernel view)   translated EL0 code (ring 3, user view)│
└────────────────────────────────────────────────────────────────────────────────────────────┘
```

## 2. Why KVM-hosted?

Following published work on hardware-accelerated DBT (for example the *Captive* system), running translated code
inside a VM gives Luigi:

- **Hardware address translation:** arm64 virtual addresses are mapped with real x86 page tables inside the VM.
  Kernel-mode guest loads become one x86 `mov`, and so do most user-mode loads. A process that uses low or tagged
  addresses gets the masked form, which adds five instructions (see
  [memory](memory-and-mmu.md#3-solution-two-address-space-views--a-reserved-window)). A software TLB lookup is
  where software emulators such as TCG lose most of their time.
- **Cheap fault handling:** a first touch of a page raises an x86 `#PF` inside the VM and is handled by the stub
  without leaving the VM.
- **Hardware isolation:** generated code never executes in the host process. It runs only inside the KVM
  sandbox, and the host keeps the only writable mapping of the code cache.

The costs are complexity (two execution environments, a custom ring-0 stub) and exit latency for translations and
device accesses. See [decisions](decisions.md) (ADR-002, ADR-007).

## 3. Components (Rust workspace)

| Crate | Environment | Responsibility |
|---|---|---|
| `luigi-a64` | host | A64 instruction decoder and lifter (arm64 → Luigi IR) |
| `luigi-ir` | host | Hand-written IR: types, builder, verifier, printer, reference interpreter |
| `luigi-opt` | host | IR optimization passes |
| `luigi-x86` | host | x86-64 backend: instruction selection, register allocation, hand-written encoder, v3/v4 tiers |
| `luigi-jit` | host | Translation pipeline, code-cache allocation, lookup tables, chaining, invalidation, fault metadata |
| `luigi-mmu` | `no_std`, host + stub | arm64 stage-1 page-table walker and permission computation (shared, so host and stub agree exactly) |
| `luigi-helpers` | `no_std`, host + stub | Pure helper routines called from translated code (rare FP/crypto ops, etc.) |
| `luigi-stub` | `x86_64-unknown-none` | In-VM stub: exceptions, EL transitions, shadow fill, slow-path accesses, lookup, exits |
| `luigi-vmm` | host (Linux) | KVM setup, memslots, vCPU threads, exit handling, stub loading |
| `luigi-ffi` | host | Stable C ABI used by QEMU (`libluigi.so` / `.a`) and the generated header |
| `luigi-harness` | host | Standalone runner for bare-metal arm64 test images without QEMU (minimal UART/timer) |
| `xtask` | host | Build orchestration (stub image, header generation, test suites) |

## 4. Execution model

### 4.1 vCPU lifecycle

1. QEMU creates an arm64 vCPU, and the shim calls `luigi_vcpu_create()`.
2. `luigi-vmm` creates a KVM vCPU and sets its x86 state directly (long mode, CR3, GDT/IDT, `CR4.FSGSBASE`,
   `PCIDE`, `SMEP`, `OSXSAVE` + XCR0 for AVX/AVX-512, CPUID passthrough of host features). It enters the stub
   with a per-vCPU context block.
3. The QEMU vCPU thread loops on `luigi_vcpu_run()` → `KVM_RUN`. One host thread drives one guest vCPU (true
   parallelism, like QEMU MTTCG).

### 4.2 Translation on demand

```
 guest PC ─► stub lookup (PC, view, ASID, EL) ──hit──► translated block ──chain──► next block
                     │ miss                                    │ indirect branch: inline lookup
                     ▼                                         ▼
     VMCALL TRANSLATE ─► KVM exit ─► host JIT (on this vCPU's host thread)
                                    ├─ walk guest page tables (luigi-mmu), check execute permission
                                    ├─ reuse translation of same (PC, PA), or decode → IR → opt → x86-64
                                    └─ publish into code cache + lookup table ─► KVM_RUN resumes
```

- The **first translation** of a block happens on the requesting vCPU's host thread, which has the lowest
  latency. The vCPU copies the block's 4 KiB guest page under the memory map's read lock, then lifts, optimizes and
  compiles outside the JIT lock, so several vCPUs can translate in parallel. Publication takes the JIT lock, checks
  that the service generation did not change while the page was copied (otherwise the request retries), and writes
  the code cache, block map and that vCPU's lookup table.
- A **background translation worker** (two threads if more than twice as many host CPUs as vCPUs are
  available, else one; `LUIGI_JIT_THREADS` selects 0..4, 0 disables it)
  follows a requested block up to 16 blocks ahead through a bounded queue of 64 jobs: its direct exits,
  the instruction behind a system instruction or `SVC` that ends it, and in EL1 those behind its calls. Each job
  carries the physical address, translation mode and request generation. The worker copies the page under the
  memory map's read lock, lifts, optimizes and compiles without the JIT lock, then takes the lock only to publish
  into the block map, not into any lookup table. It never flushes: if the page was invalidated (`drop_page`,
  `drop_all` and `flush_all` bump the generation), or the code cache or fault table has no room, it drops the job.
  With the worker off the requesting thread translates up to four blocks ahead synchronously in the same page.
- **Capacity:** the EL0 code cache is 512 MiB, the EL1 one 64 MiB, the fault table 256 MiB and the block map 48 MiB. A
  full code cache or fault table drops **all** translations, so they are sized for a parallel kernel build. The host
  provides the memory only when it is first used.
- **Persistent cache storage** (`luigi-vmm::pcache`): compiled entries (key, words read, x86 code, fault sites,
  direct exits, instruction count) are stored in `<dir>/<build_id>.ltc` (directory created 0700, file 0600, opened
  with `O_NOFOLLOW` and only if owned by the effective uid and not group/world-writable). Open maps the file, checks
  the header and the index without reading any record, and decodes/checksums entries lazily; flush, under a lock in
  the directory, writes a merged file to a same-directory temp file and atomically renames it
  ([translator §9.1](translator.md#91-persistent-translation-cache)). The checksum catches accidental damage, not
  tampering; JIT wiring is separate.
- A **background recompiler** (idea, not planned yet) retranslates hot blocks into optimized superblocks and publishes them
  atomically. vCPUs keep running the old version meanwhile.
- **Blocks** end at branches, exception-generating instructions, system register writes that change translation
  state, and guest page boundaries.
- **Lookup:** on a miss in the per-EL lookup table, the stub walks the guest page tables and probes the shared
  block map (`BlockMapEntry` in `luigi-mmu`, a hash table with two slots per block) before taking a `TRANSLATE` exit.
- **Chaining:** direct branches to translated blocks are patched to jump directly. The stub patches chain slots
  through a supervisor-only RW alias, so no exit is needed; same-page chains are never unlinked, while cross-page
  chains are recorded and unlinked when a `TLBI` covers the page they lead to or the translation state changes
  ([memory §6](memory-and-mmu.md#6-tlb-maintenance--asids)). EL0 code chains only
  inside a page, because its translations are shared between virtual addresses
  ([memory §4.5](memory-and-mmu.md)). Indirect branches (`BR`,
  `RET`) and EL0 jumps to other pages use an inline hash lookup in a private 32 K-entry table per EL. The stub
  remembers which entries it filled, so emptying the table at a process switch costs no more than filling it did.
- **Interrupt checks:** a single flag test at block entry. QEMU (via the host) sets the flag in the shared
  context block. A pending IRQ makes the stub perform arm64 exception entry to `VBAR_EL1`. The same flag also
  signals other pending work, such as TLB shootdown requests from other vCPUs, so they add no cost to the test.

### 4.3 Guest CPU state

The arm64 architectural state (X0–X30, SP_EL0/SP_EL1, PC, NZCV, V0–V31, FPCR/FPSR, PSTATE, system registers) lives
in a per-vCPU **context block** in the window, which both the stub and the host can access. Translated code keeps
hot guest registers in x86 registers within a block and writes them back at exits.

### 4.4 Exits to the host

| Exit | Handled by |
|---|---|
| `TRANSLATE` (lookup miss) | Host JIT |
| `INVALIDATE` (`IC IVAU`/`IC IALLU`) | Host JIT invalidates translations by PA |
| MMIO access to a non-RAM physical address | QEMU memory dispatch (`address_space_rw`) |
| GIC CPU interface sysregs (`ICC_*`) | QEMU GICv3 CPU interface (no fast paths, see Q6) |
| `WFI` / `WFE` | Host thread sleeps until an interrupt; `WFE` may just continue ([smp §5](smp.md#5-wfe)) |
| `HVC`/`SMC` PSCI calls | Luigi PSCI → QEMU (CPU on/off, reset, poweroff) |
| Unimplemented sysreg/instruction | Logged; UNDEF injected (abort in debug builds) |
| Trace-buffer flush, stub panic | Host logger |

Everything else stays inside the VM: page faults and shadow fills, slow-path accesses, TLB maintenance, exceptions
and `SVC`/`ERET`, timer reads (`CNTVCT` from the TSC), and chain patching.

## 5. Threading & concurrency

- One host thread per guest vCPU, driven by QEMU's vCPU thread. The JIT runs on these threads, plus optional
  background workers.
- **The code cache is per VM and shared** by all vCPUs. The host allocates and writes code; publication is an
  atomic pointer store into lookup tables. Code is not freed block by block: a capacity flush stops all vCPUs
  and drops every translation ([smp §2.2](smp.md#22-dropping-translations)). Patching live code (chain slots) uses
  aligned atomic writes, following the x86 cross-modifying-code rules.
- **Cross-vCPU events** (IPIs, TLB shootdown for `TLBI … IS`, code invalidation) set a flag in the target context
  block. If the target is running guest code it sees the flag at its next block entry. If it is blocked in the
  host (WFI), its thread is woken.
- **TLB shootdown does not stall the issuer.** Targets flush at their next checkpoint and ack. The issuer waits
  for the acks only at its next `DSB`, which is where arm64 requires a broadcast TLBI to be complete, so a burst of
  TLBIs costs one wait (ADR-011, [memory §6.1](memory-and-mmu.md#61-broadcast-tlbi-is-shootdown)).
- The arm64 memory model is *weaker* than x86 TSO, so most guest ordering is preserved for free (see
  [translator §7](translator.md#7-memory-ordering-and-atomics)).

## 6. Supported guest architecture (target)

- **ISA:** ARMv8.0-A A64 + LSE atomics (v8.1), CRC32, AES/SHA1/SHA2/PMULL, FP16 and DotProd (v8.2), LRCPC (`LDAPR`,
  v8.3). Later: other v8.x features that distributions detect at runtime.
- **Exception levels:** EL0 and EL1. The guest boots at EL1 (`-M virt,virtualization=off,secure=off`).
- **EL0 access to system registers:** `SCTLR_EL1` (`UMA`, `UCT`, `UCI`, `DZE`, `nTWI`, `nTWE`) and `CNTKCTL_EL1` (`EL0PCTEN`,
  `EL0VCTEN`, `EL0PTEN`, `EL0VTEN`) are enforced with the architectural syndromes (`luigi_mmu::el0`). Everything else
  that EL0 may not use is UNDEFINED. There is no PMU: its registers are UNDEFINED at EL0 and EL1.
- **MMU:** 48-bit VA (no FEAT_LVA), 4 KiB granule first, then 16/64 KiB; 8-bit ASIDs; `CSV3 = 1`, `E0PD = 1`.
- **Guest RAM:** up to ~120 GiB (window physmap limit; see [memory §3.1](memory-and-mmu.md#31-the-window-identical-in-both-views)).
- **Generic timer:** virtual and physical, `CNTVCT_EL0` derived from the host TSC.
- **GIC:** GICv3 (provided by QEMU).
- **vCPUs:** initial target 8, design limit 64.
- **Fast guest profile:** Linux ≥ 5.11. Other guests are correct but may hit slow paths.
