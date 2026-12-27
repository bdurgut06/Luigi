# Memory & MMU

This document covers guest physical memory, how arm64 virtual memory is mapped onto x86 page tables inside the KVM
VM **without 5-level paging (LA57)**, and how arm64 privilege and permission rules map onto x86 hardware.

## 1. Guest physical memory

- **QEMU owns guest RAM.** It allocates it (memory backends, hugepages, file-backed, …) and defines the physical
  memory map of the `virt` machine (RAM starts at PA `0x4000_0000`).
- The accelerator shim forwards QEMU memory-listener events (`region_add`/`region_del`) to `luigi_mem_map()` /
  `luigi_mem_unmap()`. `luigi-vmm` registers RAM regions as **KVM memslots** of the x86 VM, so RAM is shared
  zero-copy between QEMU devices (virtio DMA), the host JIT (which reads guest code), and translated code.
- arm64 PA → x86 guest-physical address (GPA) is a fixed linear map: `x86_gpa = LUIGI_GPA_BASE + arm_pa`.
  Luigi's own memory (stub, code cache, page tables, context blocks) lives in separate memslots.
- Dirty logging for migration uses KVM's dirty log on the RAM memslots and is reported back to QEMU.

## 2. The address-space problem (no LA57)

Luigi targets home desktops, so it uses **4-level x86 paging only** (ADR-009). That creates a size mismatch:

| | Lower half | Upper half | Total |
|---|---|---|---|
| arm64, 48-bit VA (`T0SZ = T1SZ = 16`) | TTBR0: `0x0000_0000_0000_0000 – 0x0000_FFFF_FFFF_FFFF` (256 TiB) | TTBR1: `0xFFFF_0000_0000_0000 – 0xFFFF_FFFF_FFFF_FFFF` (256 TiB) | **2^49** |
| x86-64, 4-level | `0x0000_0000_0000_0000 – 0x0000_7FFF_FFFF_FFFF` (128 TiB) | `0xFFFF_8000_0000_0000 – 0xFFFF_FFFF_FFFF_FFFF` (128 TiB) | **2^48** |

The arm64 address space is **twice as large** as an x86 4-level address space, and Luigi also needs room for its
own stub, code cache and tables. Real guests use both "too high" parts. Linux arm64 user space puts PIE binaries
around `0x0000_AAAA_xxxx_xxxx` and its stack and mmap area just below `0x0001_0000_0000_0000`. The kernel's linear
map starts at `0xFFFF_0000_0000_0000`. None of these addresses is canonical on x86, so arm64 addresses **cannot**
be used unchanged.

Useful facts about Linux arm64 (48-bit VA, 4 KiB pages):

- **TTBR1 top:** since 5.11 the topmost region is an unused **guard region**: 128 GiB at
  `0xFFFF_FFE0_0000_0000` (5.11–5.19), and 2 TiB at `0xFFFF_FE00_0000_0000` (6.x) [kernel `arm64/memory.rst`].
- **TTBR0 near 128 TiB** (`0x0000_8000_0000_0000`): this sits below the PIE base (~170 TiB) and far above
  low-address binaries, and is normally unused.

## 3. Solution: two address-space views + a reserved window

Luigi builds **two kinds of x86 address spaces** (separate CR3 roots, PCID-tagged) and uses the **GS segment base**
to relocate guest addresses. In 64-bit mode, `gs:[ea]` accesses linear address `GS.base + ea (mod 2^64)`. The
canonical check applies to the offset `ea` as well as to the final address: Zen 4 raises `#GP` for a non-canonical
offset even when the sum is canonical (Intel and other AMD CPUs are untested). So a GS base can shift a guest
range into or out of the canonical area only while the offset itself stays canonical.

```
x86 linear address space (both views)
0xFFFF_FFFF_FFFF_FFFF ┐
                      │  guest-mapped area (kernel view: TTBR1, user view: TTBR0)
0xFFFF_8020_0000_0000 ┤
                      │  ◄── Luigi window W (128 GiB): stub, code cache, physmap, tables
0xFFFF_8000_0000_0000 ┘
   … non-canonical hole …
0x0000_7FFF_FFFF_FFFF ┐
                      │  guest-mapped area
0x0000_0000_0000_0000 ┘
```

### 3.1 The window (identical in both views)

`W = 128 GiB` at the bottom of the x86 upper half, `[0xFFFF_8000_0000_0000, 0xFFFF_8020_0000_0000)`. It holds:

- stub code, IDT/GDT/TSS, per-vCPU stacks and **context blocks**
- the **code cache** (EL1 part supervisor-only, EL0 part user-executable), plus a supervisor-only RW alias the stub
  uses to patch chain slots
- lookup tables (guest PC → translation), fault metadata, the LDTR/STTR software TLB
- **physmap**: a linear map of all guest RAM, used by slow paths. This limits guest RAM to roughly **120 GiB**,
  which is plenty for a home desktop.

The window's page-directory entries are shared by every root, so the window is mapped once.

### 3.2 Kernel view (EL1, TTBR1)

```
x86 = va + Bk      Bk = 2^47 + W = 0x0000_8020_0000_0000   (in r14, GS.base = 0)
```

> **Note:** On 4-level x86-64, `0x0000_8020_0000_0000` is non-canonical (bits 63:47 differ), so `WRGSBASE` and
> `WRMSR(IA32_GS_BASE)` reject it with `#GP(0)`. The kernel view therefore keeps `GS.base = 0`, reserves `r14`
> for `Bk`, and adds it inside the memory operand: `[base + r14 + disp]`. Only an address that also has an index register
> needs a separate `lea` (which does not modify `EFLAGS`).

| arm64 VA | x86 result |
|---|---|
| TTBR1 `[0xFFFF_0000_0000_0000, 0xFFFF_FFE0_0000_0000)` | canonical, above the window: mapped 1:1 with `[base + r14 + disp]` |
| TTBR1 top 128 GiB `[0xFFFF_FFE0_0000_0000, 2^64)` (Linux guard region) | non-canonical → `#GP` → slow path |
| TTBR0 (user addresses) | non-canonical → `#GP` → slow path |

### 3.3 User view (EL0, TTBR0)

The user view has two code forms that reach the same x86 addresses. Every block is compiled for one of them, and
chains only connect blocks of the same form.

#### Direct form (default)

```
x86 = gs:[base + r14 + disp]      r14 = -2^48, GS.base = USER_GS_BASE
```

The whole guest address calculation fits into one x86 memory operand, so an access costs no extra instruction. It
is exact for untagged addresses in `[2^47, 2^48)`, which is where Linux puts PIE binaries, heap, `mmap` and stack.
Every other address gives a non-canonical `gs:` offset. The form is therefore only correct on a CPU that raises a
fault for such an offset even when the sum with `GS.base` is canonical. The stub tests this at boot
(`luigi_probe_gs`) and uses only the masked form if the CPU does not fault.

A process that uses low or tagged addresses would fault on each of those accesses. After the slow path completes
such an access, it marks the process (its ASID and TTBR0) as `masked`, and the process continues in the masked
form. The mark survives TLB flushes.

A non-canonical address with `rbp` as its base raises `#SS` instead of `#GP`, so vector 12 uses the `#GP` handler.

#### Masked form

```
offset = ((va AND 0x00FF_FFFF_FFFF_FFFF) XOR 2^47) - 2^47   ; strip TBI tag, swap the two TTBR0 halves
x86    = offset + Bu        Bu = W = 0x0000_0020_0000_0000   (GS.base)
```

The `- 2^47` keeps the `gs:` offset itself canonical for every mapped VA. Folding it into `Bu` would give the same
linear address, but VAs below 2^47 would then have a non-canonical offset and take the `#GP` slow path on Zen 4.

| arm64 VA | x86 result |
|---|---|
| TTBR0 `[2^47, 2^48)` (PIE binaries, heap, mmap, stack) | canonical: upper half above the window, wrapping into the first 128 GiB of the lower half |
| TTBR0 `[0, 2^47 − W)` (low binaries, Go, …) | canonical lower half |
| TTBR0 `[0x0000_7FE0_0000_0000, 0x0000_8000_0000_0000)` (128 GiB just below 128 TiB) | non-canonical → slow path (the **user hole**) |
| Any address with bits 55:48 ≠ 0 (TTBR1 addresses, garbage) | non-canonical → slow path |

**Cost: five extra instructions** (loading the mask as an immediate, `and`, `btc 47`, loading `2^47` into `rax`, and
`sub`) plus a `lea` when the address has an offset. The mask takes no reserved register. This is still well below a
software-TLB lookup (TCG: ~8–10 instructions including a compare and branch).

The `and` doubles as **Top Byte Ignore** handling: Linux always enables TBI0 for user space, so tagged pointers
work at full speed. For a regime with `TBI0 = 0` the lifter instead emits an explicit "bits 63:48 must be zero"
check; its bit-50 poison is applied before the subtract, so an invalid tagged address cannot alias a valid one.
Without TBI the mask would turn invalid tagged addresses into valid ones.

Because the user transform is not linear across `2^47`, the JIT computes it on the **final effective address**.
Folding immediates after the transform is only allowed for base registers proven to be in range (a later
optimization: one range check per block, then `gs:[t_base + imm]` for every access using that base).

### 3.4 Guarantees

- **The window is unreachable from user-view guest accesses.** Every possible value of `offset + Bu` is either
  outside the window or non-canonical. This is verified by exhaustive property tests over the bit patterns that
  matter.
- **Kernel-view alias:** addresses `[0xFFFE_FFE0_0000_0000, 0xFFFF_0000_0000_0000)` are architecturally invalid in
  a 48-bit TTBR1 regime (bits 63:48 ≠ all-ones), but `va + Bk` maps them into the window. A buggy or malicious
  **guest kernel** dereferencing such a wild pointer would hit Luigi's in-VM state instead of faulting. Mitigations:
  the code cache is read-only to the VM (`CR0.WP = 1`) and the host treats every VM exit as untrusted input. An
  optional **strict mode**, with a one-µop check on EL1 accesses, is planned and not implemented. Impact is limited to
  the guest itself, because the KVM boundary is unaffected.

### 3.5 Address-space profiles

The holes are placed for **Linux ≥ 5.11**, the layout of every current distro. Other guests are still correct,
because hole accesses take the slow path, but they may be slower. Window size, Bk/Bu and the transform form a
**profile**, selected per VM (default `linux`). Linux 5.4–5.10 and other OSes need their layouts checked before a
profile is declared fast.

## 4. Privilege & permission mapping (detail for ADR-014)

### 4.1 What arm64 requires (EL1&0 regime, stage 1)

| Rule | Meaning |
|---|---|
| `AP[2:1] = 00` | EL1 RW, EL0 no access |
| `AP[2:1] = 01` | EL1 RW, EL0 RW |
| `AP[2:1] = 10` | EL1 RO, EL0 no access |
| `AP[2:1] = 11` | EL1 RO, EL0 RO |
| `UXN` / `PXN` | Execute-never for EL0 / EL1, **independently** |
| Implicit PXN | A page **writable at EL0** (`AP = 01`) is never executable at EL1 |
| `SCTLR_EL1.WXN` | Writable implies execute-never |
| Hierarchical | `APTable`, `UXNTable`, `PXNTable` in table descriptors restrict everything below (`TCR.HPDx` has no effect without FEAT_HPDS) |
| `PSTATE.PAN` | When set, **EL1 data accesses** to EL0-accessible pages fault (instruction fetch and LDTR/STTR are exempt) |
| `LDTR`/`STTR` & friends | EL1 instructions that access memory **with EL0 permissions** (Linux uses them for `copy_{to,from}_user`) |
| Access flag | `AF = 0` → Access Flag fault (software-managed AF; Luigi does not advertise FEAT_HAFDBS) |
| `AT S1E0R/W`, `S1E1R/W` | Address-translation instructions that report results in `PAR_EL1` |

### 4.2 What x86 offers

Per-PTE `P`, `R/W`, `U/S`, `NX`, with the most restrictive value applied across levels. Ring 3 can only touch `U`
pages. Ring 0 can touch everything, `CR0.WP` makes RO apply to ring 0, `SMEP` stops ring 0 executing `U` pages,
and `SMAP` stops ring-0 data access to `U` pages. x86 has **one** NX bit (no separate user/supervisor execute)
and no "access as user" instruction.

### 4.3 Key insight: guest pages are only ever *data* to x86

Luigi never executes guest code pages directly. It executes translations from the code cache. So:

- **All guest mappings are NX** on the x86 side, and execute permissions are checked by the **host JIT at
  translation/lookup time** instead (§4.5). This removes the PXN/UXN-vs-single-NX mismatch entirely.
- Data permissions are enforced by **which view a page appears in** plus `R/W`. No x86 privilege trick is needed.

### 4.4 Data permissions

| Case | Mechanism | Cost |
|---|---|---|
| EL0 access | User view contains **only EL0-accessible TTBR0 pages** (`AP = 01/11`) with `U = 1`, `R/W = !AP[2]`. Anything else is absent → `#PF` → walker → Permission/Translation fault | Native |
| EL1 access to TTBR1 | Kernel view contains TTBR1 pages, `U = 0`, `R/W = !AP[2]`, `CR0.WP = 1` | Native |
| PAN on EL1 → TTBR1 EL0-accessible page | Such pages (Linux has none) are installed only while `PAN = 0`. The stub counts them, so PAN toggles are free when the count is zero, which is the normal case | Free normally |
| EL1 plain access to TTBR0 (PAN-off paths: futex, older kernels' uaccess) | Non-canonical in kernel view → `#GP` → slow path: walk TTBR0, apply PAN, access through physmap (atomics with `lock`-prefixed ops on the physmap address) | Hundreds of cycles, no host exit |
| `LDTR`/`STTR` (modern Linux uaccess) | Lowered to an inline **software TLB** (per vCPU, in the window): hit → physmap access in ~6–8 instructions. Miss → stub walks TTBR0 **with EL0 permissions** and fills | Near native for copies |
| EL1 code that itself runs from the low half (Linux's identity map in early boot) | All its plain loads and stores use the software TLB, with entries of their own for privileged accesses. Pages that EL0 can access are not cached, because PAN decides about them | As above |
| EL0 access to TTBR1 / tagged-invalid / user hole | Non-canonical in user view → `#GP` → slow path (usually raises a Data Abort, as hardware would) | Rare |
| Access flag | `AF = 0` pages are never installed, so the first access faults → Access Flag fault injected | Native afterwards |
| Hierarchical permissions | Folded into the effective leaf permissions during the walk; x86 table entries above the leaf are permissive | — |
| Dirty state | FEAT_HAFDBS/DBM not advertised. Linux then tracks dirtiness with RO PTEs + permission faults, which works automatically | — |
| `AT` instructions | Stub walker, result written to `PAR_EL1`; no shadow change | Slow path |

**Adaptive lowering (planned, not implemented):** the stub would count slow-path hits per access site. A hot site (for
example a futex loop or an older kernel's uaccess) would be reported to the host, which would retranslate the block
with the software-TLB form for that access.

### 4.5 Execute permissions: checked by the host JIT

When the vCPU needs a translation for `(view, ASID, EL, PC)`, the host:

1. Walks the guest page tables for `PC` with the shared `luigi-mmu` walker (the host has guest RAM mapped).
2. Checks executability for the current EL: `UXN` (EL0) or `PXN` (EL1), plus `UXNTable`/`PXNTable`, implicit PXN
   for EL0-writable pages, and `WXN`.
3. On failure, it installs a lookup entry that raises an **Instruction Abort** (with the right fault status) at
   that PC instead of running code.
4. On success, it reuses an existing translation for that PC and **physical** address if one exists, and otherwise
   translates.

Translations are keyed by `(guest PC, guest PA, EL, MMU enabled, TBI0, FPEN)` and by the alignment checks that
`SCTLR_EL1` asks for (§9), and at EL0 also by `SCTLR_EL1.DZE` and `UCI`, because translated code runs `DC`
instructions itself. For EL0 the key holds only the PC's
page offset: user code is **relocatable**, so all virtual addresses that map a physical page share its translations.
Without this, address randomization makes every new process translate the same libraries again. Relocatable code
reads its page's address from `ctx.pc_page`, fault entries hold page offsets, and a direct branch to another page
probes the lookup table instead of being chained, since the next page can differ between mappings. EL1 code keeps
absolute addresses. **Lookup entries** (VA →
translation) are per `(view, ASID, EL)` and are dropped by `TLBI`, so the next execution re-walks and re-checks
permissions. Blocks never cross a guest page, so one check covers a block. Same-page direct chains are never
unlinked; cross-page chains are recorded with the page they lead to. A `TLBI` by address unlinks only the chains into
that page, and only if code ran from it; changes of the translation state unlink all of them (§6). On a
lookup miss the stub walks the guest page tables and probes the shared block map (`BlockMapEntry` in
`crates/luigi-mmu/src/proto.rs`) before taking a `TRANSLATE` exit.

### 4.6 Rings and hardware protection

| Code | x86 ring | Notes |
|---|---|---|
| Translated EL1 code | ring 0, kernel-view CR3 | `SMEP` on: cannot execute EL0 code-cache pages |
| Translated EL0 code | **ring 3**, user-view CR3 | Can execute only `U` code-cache pages. Stub, tables and physmap are `U = 0`, so even a JIT bug in EL0 code cannot touch them |
| Stub | ring 0 | Runs on IST stacks for `#PF`/`#GP` |

EL0 does not *need* ring 3 for arm64 semantics, because view contents already enforce them. Ring 3 is defense in
depth. If ring transitions show up in profiles, an EL0-at-ring-0 mode is a measured option (see decisions).

EL changes:
- **SVC / exceptions from EL0:** translated `SVC` → x86 `syscall` → stub: switch CR3 (PCID, no flush) and
  `GS.base` (`wrgsbase`), write `ELR/SPSR/ESR`, jump to the translated vector block.
- **ERET to EL0:** reverse, via `sysretq`.
- **Exceptions at EL1:** stay in ring 0. Only `GS.base` changes when the view changes.

## 5. Fault handling paths (all inside the VM, no host exit)

Fault metadata is appended per EL (each EL half is sorted by host RIP, and the stub binary-searches it).

| x86 fault | Meaning | Handling |
|---|---|---|
| `#PF`, not present, guest area | Shadow entry missing | Walk the arm64 tables of the view's regime → install the x86 PTE (4 KiB, or 2 MiB/1 GiB when an arm64 block maps contiguous RAM) and retry, or inject a Data Abort |
| `#PF`, write to RO | Guest write to RO page | Permission fault |
| `#GP` in translated code | Non-canonical: cross-half, user hole, guard hole, tagged | Decode via **fault metadata** (host RIP → access descriptor written by the JIT), compute the real VA, walk the correct regime with the correct EL permissions, access via physmap, write back the register, resume |
| `#PF` in the window from guest code | Should be impossible | Luigi bug: dump state, stop the VM |

`FAR_EL1` and `ESR_EL1` are filled in from fault metadata, never from x86 `CR2` alone, because the reported
address must be the arm64 VA.

## 6. TLB maintenance & ASIDs

- Luigi advertises **8-bit ASIDs** (`ID_AA64MMFR0_EL1.ASIDBits = 0`). Each active ASID gets a user-view root with
  its own **PCID**, so `TTBR0` writes are a no-flush CR3 switch. Roots are recycled LRU. The ASID comes from the TTBR
  selected by `TCR_EL1.A1`: the top byte of `TTBR1_EL1` when `A1 = 1` (as Linux uses), otherwise of `TTBR0_EL1`.
- One kernel-view root per distinct `TTBR1` value (Linux uses one).
- `ID_AA64PFR0_EL1.CSV3 = 1` and `ID_AA64MMFR2_EL1.E0PD = 1` are advertised, so the guest kernel does not enable KPTI.
  KPTI replaces `TTBR1_EL1` twice per system call and interrupt, and each time the kernel view and its lookup table
  start empty. `CSV3` alone is not enough: Linux with KASLR (every UEFI boot of a distribution) also wants E0PD.
- `TLBI VAE1/VALE1/ASIDE1/VMALLE1` remove shadow PTEs (+ `invlpg`/`invpcid`), soft-TLB entries and lookup
  entries. The `…IS` variants are also broadcast to the other vCPUs (§6.1).
- **A `TLBI` by address removes only what belongs to that address**, because Linux issues tens of thousands of them
  while booting. Two cases need more than one shadow page:
  - A guest block mapping can be shadowed by many 4 KiB pages, and one `TLBI` for any address in it must drop them all.
    Shadow page tables that hold such fragments carry a software bit (`PTE_SPLIT`), and the `TLBI` clears the whole
    table.
  - Lookup entries and chains only exist for pages that code ran from. The stub keeps a bitmap of those pages, so a
    `TLBI` for a data page does not touch them.
- Switching `TTBR0` or the ASID drops the EL0 state, but keeps EL1 lookup entries and chains, unless the kernel mapped
  non-global pages or ran code from the low half.
- Writes to arm64 page tables are not tracked, because arm64 requires a TLBI after changing a valid entry, as on
  real hardware. Invalid → valid changes need no TLBI, and they are found by fill-on-fault anyway.

### 6.1 Broadcast TLBI (`…IS`): shootdown

Decision: [ADR-011](decisions.md#adr-011-broadcast-tlbi-by-checkpoint-polling-completed-at-dsb). The scheme
relies on the arm64 rule that a `TLBI … IS` only has to be complete on other PEs once the issuer's next `DSB`
completes. Until then, other PEs may still use the old translation.

**Issuer** (vCPU executing `TLBI … IS`):
1. Does the local invalidation as for the non-IS form: removes shadow PTEs, `invlpg`/`invpcid`, soft-TLB and
   lookup entries.
2. Appends the request (`VA`/`ASID`/all, with range) to each other running vCPU's shootdown queue in its context
   block, raises the target's pending-work flag and increments its own **outstanding-ack** count. If a queue
   overflows, the request becomes "flush everything for this view". Over-invalidating is always correct.
3. Goes on executing. Further TLBIs before the `DSB` just add requests, so a burst is batched.

**Target** (every other vCPU):
- The pending-work flag is the **same word as the interrupt flag** ([architecture §4.2](architecture.md)).
  Translated code tests it once at block entry, so a shootdown adds no instructions to the fast path.
- On the slow path, the stub drains the queue. It invalidates its **per-vCPU** state (hardware TLB via
  `invlpg`/`invpcid` for the affected PCIDs, software-TLB and per-vCPU lookup entries) and acks by publishing the
  sequence number it has reached. If the target is in its own `DSB` wait, it services the queue while spinning.
- A vCPU that is **not running guest code** (WFI, an exit to the host, being descheduled between blocks) is
  *quiescent*. It cannot use a stale translation, so the issuer counts it as acked, and the vCPU drains its queue
  before re-entering the guest. The running/quiescent transition and the flag read use a full fence on entry, so
  a request cannot be missed.

**`DSB`** (`ISH`, `SY`, …): besides the fence, translated code tests the vCPU's outstanding-ack count. Zero is the
common case and falls through. Otherwise the stub spins until every target has acked (and keeps servicing its own
queue, see above), then continues. A long wait (a target vCPU thread descheduled by the host) falls back to
yielding. `DMB` does not wait, because the architecture does not require it to.

## 7. MMIO

- Guest physical ranges that are not RAM memslots are never installed. The walker sees a non-RAM PA, and the
  stub decodes the access from fault metadata and **exits to the host** with an MMIO request.
- `luigi-vmm` forwards it to QEMU (`address_space_rw`). QEMU device models (virtio, PCIe, PL011, GICv3
  distributor/redistributors, fw_cfg) respond, and the stub writes the result back and continues.
- Virtio doorbells: the QEMU shim matches writes against its ioeventfd table and only signals the notifier.
- Later: coalesced MMIO.

## 8. Self-modifying code and DMA

- Guest code changes are invalidated only through `IC IVAU`/`IC IALLU`, which the stub sends to the host as an
  `INVALIDATE` exit. Code pages are not write-protected yet; write protection, a reverse PA → shadow map and a
  content-hash path for frequently rewritten code are planned.
- **DMA by QEMU devices** writes guest RAM from the host and is invisible to the VM's page tables. Luigi
  advertises `CTR_EL0` with `DIC = 0`, `IminLine = 10` (4 KiB) and PIPT (`L1Ip = 3`), so guests must issue
  `IC IVAU`/`IC IALLU`, which Luigi uses to invalidate. QEMU's DMA write notifications for code pages are not
  handled yet.

## 9. Unaligned and special accesses

- x86 tolerates unaligned plain accesses, which matches arm64 Normal memory with `SCTLR_EL1.A = 0` (the Linux
  default). Those accesses have no check. Everything else is checked, and a failed check raises a Data Abort with an
  alignment fault (`DFSC 0x21`):
  - Exclusives, `LDAR`, `STLR`, `LDAPR` and LSE atomics must always be aligned to the access size (a pair: both
    registers). There is no FEAT_LSE2.
  - With `SCTLR_EL1.A = 1`, or with the MMU off (all data accesses are then Device accesses), every load and store is
    checked against its element size: one register of a pair, 16 bytes for a `Q` register, the element of
    `LD1`–`LD4`. `DC ZVA` with the MMU off always faults.
  - With the MMU on, RAM that `MAIR_EL1` maps as Device memory gets no shadow PTE and no software-TLB entry, so every
    access takes the slow path, and the stub checks it there. This is slow, but such mappings of RAM are rare. Not
    covered: `LD1`/`ST1` of several registers are copied 8 bytes at a time, so to Device memory they need 8-byte
    alignment; a `Q` load or store needs only 8 bytes instead of 16; and `DC ZVA` to Device memory does not fault.
- With `SCTLR_EL1.SA` (EL1) or `SA0` (EL0), a load or store with SP as its base register, but SP not 16-byte aligned,
  raises an SP alignment fault (`EC 0x26`), which has priority over the faults of the address. A block checks SP once,
  and again only after SP may have changed by something else than a multiple of 16.
- The checks are part of the translation: a `test` and a branch in front of the access, to a cold stub with a fault
  entry. Whether a block has them is part of its translation key, and a change of `A`, `SA` or `SA0` drops the lookup
  tables. Real device memory is MMIO and always traps.
- `DC ZVA` → eight 8-byte stores in the translated code. Other data cache maintenance is a no-op. At EL0 both trap if
  `SCTLR_EL1.DZE` or `UCI` is clear.
- `CTR_EL0.IDC = 1`: the guest need not clean the data cache for instruction fetches. `DIC` stays 0, so it still issues
  the `IC` operations that Luigi needs to find changed code.
