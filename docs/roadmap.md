# Roadmap

Personal project: milestones are ordered and have no dates. Each milestone has an **exit criterion** that must
pass before moving on.

**Direction (2026-12-26):** first a complete ARMv8.0-A CPU (M10), then the performance targets (M11), then ARMv8.2-A (M12).
[Arm features](arm-features.md) lists what each version needs and what is missing.

## M0: Foundation
- Cargo workspace, crate skeletons, CI (fmt, clippy, tests), `xtask`
- Documentation (this set)
- **Exit:** `cargo xtask build` and `cargo test` pass on an empty workspace in CI.

## M1: Decoder, IR and interpreter
- A64 decoder for base integer, branch, load/store instructions
- Luigi IR: types, builder, verifier, text format, reference interpreter
- Lifter for the integer subset
- **Exit:** per-instruction vectors for the integer subset pass in the IR interpreter.
- **Status: done.** 3,104 vectors from 314 templates (`tests/a64/`), generated with `qemu-aarch64`, pass in the
  interpreter; the decoder agrees with `llvm-mc` on 10⁶ random integer-class words.

## M2: x86-64 backend (hosted mode)
- Hand-written encoder, instruction selection (v3), linear-scan register allocation
- Code cache, block chaining, indirect branch lookup
- Hosted mode: run JIT code in-process with flat memory
- Core passes: register forwarding, dead flags, const fold, DCE, address modes
- **Exit:** CoreMark (bare-metal build) runs correctly in hosted mode, and JIT output equals interpreter output on all
  vectors.
- **Status: done.** `cargo xtask coremark` reports "Correct operation validated" (about 14,300 iterations/s on
  the Ryzen 7 8845HS dev host, clang 23 `-O2`, hosted mode, against roughly 50 for the IR interpreter). All vectors
  pass through the JIT with and without optimization and with 1–3 registers, and random multi-instruction
  sequences match the interpreter.

## M3: KVM execution environment
- `luigi-vmm` creates an x86 VM, loads `luigi-stub`, sets up long mode, GS/PCID/SMEP, XCR0
- Shared code-cache memslot (host RW, VM RX), `TRANSLATE` exit protocol, trace ring buffer, panic reporting
- Host JIT serving translation requests from the VM
- **Exit:** M2 tests pass when executed inside KVM.
- **Status: done.** All 6,636 vectors pass inside KVM, optimized, unoptimized and with one register
  (`cargo xtask test --kvm`).

## M4: arm64 system architecture
- EL0/EL1, exception entry/return, `VBAR`, `ESR`/`FAR`, `SPSR`/`ELR`
- System registers, ID registers, `SCTLR`/`TCR`/`MAIR`/`TTBRx`
- Kernel/user address views and window (ADR-009), shadow fill-on-fault, `#GP` slow path, TLBI, ASID/PCID
- Permission mapping ([ADR-014](decisions.md#adr-014-privilege-and-permission-mapping-p-1), P-1): JIT-time execute
  checks, PAN, `LDTR`/`STTR` software TLB, ring-3 EL0
- Generic timer, `WFI`
- `luigi-harness` with minimal PL011 UART + timer + GIC stub
- **Exit:** `kvm-unit-tests` (arm) core tests pass; a bare-metal kernel with MMU enabled runs.
- **Status: done.** The 13 bare-metal programs that `crates/luigi-harness/tests/m4_system.rs` runs from
  `tests/baremetal/m4/` pass, and so does `cargo xtask kvm-unit-tests` on QEMU with `-accel luigi`.

## M5: FP and AdvSIMD
- Scalar FP, AdvSIMD integer and FP, FPCR/FPSR semantics, NaN fixups
- Crypto and CRC32 instructions
- **Exit:** FP/SIMD test vectors pass bit-exactly against hardware/QEMU reference.
- **Status: done for the vector set.** The FP/AdvSIMD/crypto vectors, generated with `qemu-aarch64`, pass
  bit-exactly in the interpreter, the hosted JIT and KVM.

## M6: QEMU integration and Linux boot
- `accel/luigi` patch series, C ABI, memory listener, MMIO exits
- GICv3 via QEMU (CPU interface exits), PSCI, reset, state sync
- **Exit:** unmodified arm64 Linux boots to a shell on `-M virt -accel luigi` with virtio-blk/net, single vCPU.
- **Status: done.** `cargo xtask linux-boot` boots Alpine's unmodified 6.12 kernel with virtio-blk and virtio-net,
  single vCPU, once with `rdinit=/bin/sh` and once through Alpine's own `/init`; it checks every step's exit status,
  a disk write/readback, fork/exec stress and poweroff. Network traffic is not tested, only that `eth0` appears.

## M7: SMP
- Multiple vCPUs, shared code cache with safe invalidation, IPIs, TLB shootdown (ADR-011: checkpoint polling,
  wait at `DSB`; stress tests for concurrent shootdowns and for quiescent vCPUs)
- Exclusives and LSE atomics under contention, memory ordering stress tests
- **Exit:** `-smp 8` Linux boot; parallel kernel build in guest completes; litmus tests pass.
- **Status: done.** `cargo xtask linux-boot --smp 8` passes. `cargo xtask guest-build --smp 8` builds an arm64
  `tinyconfig` kernel with `make -j8` and leaves no warnings in `dmesg`. The eight kernels of `smp_kvm` (litmus, atomics,
  shootdowns, quiescent vCPUs, self-modifying code, code-cache flushes, IPIs, boot; with 2, 4 and 8 vCPUs each) pass. See [SMP](smp.md).

## M8: Performance
- v4 tier (AVX-512), superblocks/traces, return-address prediction, flag fusion everywhere
- GIC CPU interface fast paths (if Q6 decides so), ioeventfd, background JIT workers
- Profiling tools (per-block counters, `perf` JIT map export)
- **Exit:** [performance targets](#performance-targets) met.
- **Status:** implemented, **exit criterion not met**: see the [measurements](#performance-targets). Left out on purpose: the
  return-address stack ([translator §6](translator.md#6-x86-64-backend-luigi-x86)) and GIC fast paths (Q6).

## M9: Ecosystem
- libvirt / virt-manager workflow documented and tested
- UEFI boot (EDK2), common distro installers (Debian, Fedora, Alpine)
- `savevm`/`loadvm`, migration, gdbstub
- **Exit:** install and run a distro end-to-end from virt-manager.
- **Status:** implemented, **exit criterion not yet met**: no distro has been installed through libvirt or virt-manager.
  - `cargo xtask install <alpine|debian|fedora>` installs unattended through UEFI, boots the installed disk and logs in.
    Alpine 3.21, Debian 13 and Fedora 45 pass. Fedora is slow: 40 minutes to install and 4 minutes for the first boot.
  - `cargo xtask libvirt test` boots the Alpine ISO through libvirt and checks that it runs on Luigi.
  - `savevm`/`loadvm`, live migration on one host, and gdb breakpoints and single step work with a Linux guest.

## M10: Complete ARMv8.0-A
- Fix the known gaps of the architecture suite
- Debug for software inside the guest: software step, breakpoints, watchpoints
- Event register for `WFE` with one vCPU ([smp §5](smp.md#5-wfe)); the event stream is only approximated
- `kvm-unit-tests`, which also completes M4
- **Exit:** no ARMv8.0-A entry is left in the lists of [known gaps](arm-features.md#3-known-gaps); `cargo xtask isa-coverage`
  and `cargo xtask arch-reference` pass; the `kvm-unit-tests` that apply pass.
- **Status: done.** The lists are empty, and the decoder agrees with LLVM on 25 million words. All 17 configurations of
  `kvm-unit-tests` that apply pass, with a GICv3 and up to 8 vCPUs. [Known gaps](arm-features.md#3-known-gaps) names
  the small differences that no test covers.

## M11: Performance targets
- The open part of M8, on a CPU that is complete: checks added in M10 (alignment, `PSTATE.IL`) must not cost speed where Linux
  does not use them
- **Exit:** all [performance targets](#performance-targets) met, or revised with a measured reason.

## M12: ARMv8.2-A
- The mandatory features of ARMv8.1-A and ARMv8.2-A that are missing: RDM, LOR, HPDS, DPB, PAN2, UAO, TTCNP, RAS and the
  debug architecture versions
- Then the optional ones, by use: SHA512, SHA3, FHM, BF16, I8MM, FlagM, LRCPC2, SM3, SM4, PMUv3, 16-bit ASIDs, HAFDBS
- **Exit:** every feature marked "yes" for ARMv8.1-A and ARMv8.2-A is advertised and passes its tests.
- **Status:** later. The vectors and tests for these features exist and start to count when the ID registers advertise them.
  LSE, PAN, FP16, DotProd and LRCPC are done.

## Later / ideas
- User-mode front end (run arm64 Linux binaries directly)
- SVE/SVE2 on AVX-512
- 16K/64K granules, 52-bit addressing, features after ARMv8.2-A

## Performance targets

These are aspirational and will be revised after M2/M3 measurements.

| Metric | Target |
|---|---|
| CoreMark (Linux guest) vs QEMU TCG | **≥ 3×** faster |
| Memory-heavy workloads (sqlite, compression) vs TCG | ≥ 4× (hardware MMU advantage) |
| Linux boot to shell vs TCG | ≥ 2× faster |
| Steady-state integer code vs native x86 equivalent | within 2–3× |
| Translation speed | < 20 µs per average block |

**Measured (2026-12-24, Ryzen 7 8845HS, 1 vCPU, `cargo xtask guest-bench` in Alpine; mean of two Luigi runs, one TCG
run; issue #19):**

| Workload | Luigi | TCG | Luigi is | Target |
|---|---|---|---|---|
| CoreMark (iterations/s) | 20,790 | 7,949 | 2.6× faster | 3×, **missed** |
| `sqlite3` | 1.11 s | 4.25 s | 3.8× faster | 4×, **missed** |
| `gzip -6` | 1.77 s | 3.71 s | 2.1× faster | 4×, **missed** |
| `gunzip` | 0.37 s | 1.10 s | 3.0× faster | 4×, **missed** |
| `xz -1` | 2.82 s | 7.52 s | 2.7× faster | 4×, **missed** |
| `zstd -3` | 0.40 s | 0.68 s | 1.7× faster | 4×, **missed** |
| Boot to the initramfs shell (`linux-boot`) | 1.14 s | 1.10 s | about as fast | 2×, **missed** |

Measured on 2026-12-23 (QEMU 10.2.0, mean of two alternating runs) and not repeated since:

| Workload | Luigi | TCG | Luigi is | Target |
|---|---|---|---|---|
| Full boot to login | 5.7 s | 13.8 s | 2.4× faster | 2×, met |
| `sha256sum` | 0.20 s | 0.42 s | 2.1× faster | |
| `awk`, floating point | 0.40 s | 2.70 s | 6.8× faster | |
| 1000 × fork + exec | 0.94 s | 3.63 s | 3.8× faster | |
| Shell loop | 0.33 s | 1.70 s | 5.1× faster | |

- **Against native:** CoreMark built for x86-64 reaches 44,400 iterations/s on the same machine, so Luigi was 2.15×
  slower (2026-12-23, at 20,650 iterations/s). The "within 2–3×" target is met.
- **Translation:** 11.8 to 13.7 µs per block; the "< 20 µs" target is met.
- **SMP:** `make -j8` of a `tinyconfig` kernel on 8 vCPUs takes 257 s. It took 564 s before the code cache, fault table, block
  map and lookup tables were enlarged.

**What limits the missed targets**

- `gzip` spends 58 % of its instructions in one match loop. Few branches are mispredicted there and the loop runs at under
  three instructions per cycle, because each round waits for a load from a 64 KiB table. Native code waits for it too, so 4×
  over TCG may be out of reach for it.
- CoreMark is limited by the number of x86 instructions.
- The initramfs boot runs most code only once or twice, so translation dominates it. The persistent translation cache
  (`LUIGI_CACHE_DIR`, off by default) removes most of that on the second and later boots: the kernel reaches `/init` after
  0.74 s instead of 1.14 s (means of three runs, 2026-12-24).

**Tried for CoreMark and removed (2026-12-24).** Both ideas once listed here were built, tested and measured:

- *Not saving flags that the exit's target overwrites:* no measurable gain. Moving a flag save into the one exit that needs
  it made CoreMark run 9.6 % **more** instructions, because that exit is then no longer a single jump and repeats the compare.
- *Keeping guest registers in host registers across a one-block loop:* 2 to 4 % slower.

Compared with the commit before this work, measured on the same day with two runs each, CoreMark is 1 % and `sqlite3` 7 %
faster; `gzip -6` is 6 % and fork + exec 5 % slower.
