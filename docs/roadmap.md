# Roadmap

Personal project: milestones are ordered and have no dates. Each milestone has an **exit criterion** that must
pass before moving on.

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
- Permission mapping prototype (P-1): JIT-time execute checks, PAN, `LDTR`/`STTR` software TLB, ring-3 EL0
- Generic timer, `WFI`
- `luigi-harness` with minimal PL011 UART + timer + GIC stub
- **Exit:** `kvm-unit-tests` (arm) core tests pass; a bare-metal kernel with MMU enabled runs.
- **Status:** implemented; exit criterion partly open. The seven bare-metal programs that
  `crates/luigi-harness/tests/m4_system.rs` runs from `tests/baremetal/m4/` pass, four of them with the MMU on.
  `kvm-unit-tests` has never been run: there is no xtask or test for it, so that half of the criterion is not checked.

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

## M8: Performance
- v4 tier (AVX-512), superblocks/traces, return-address prediction, flag fusion everywhere
- GIC CPU interface fast paths (if Q6 decides so), ioeventfd, background JIT workers
- Profiling tools (per-block counters, `perf` JIT map export)
- **Exit:** [performance targets](#performance-targets) met.

## M9: Ecosystem
- libvirt / virt-manager workflow documented and tested
- UEFI boot (EDK2), common distro installers (Debian, Fedora, Alpine)
- `savevm`/`loadvm`, migration, gdbstub
- **Exit:** install and run a distro end-to-end from virt-manager.

## Later / ideas
- User-mode front end (run arm64 Linux binaries directly)
- SVE/SVE2 on AVX-512
- Persistent translation cache across runs
- 16K/64K granules, 52-bit addressing, more v8.x/v9 features

## Performance targets

These are aspirational and will be revised after M2/M3 measurements.

| Metric | Target |
|---|---|
| CoreMark (Linux guest) vs QEMU TCG | **≥ 3×** faster |
| Memory-heavy workloads (sqlite, compression) vs TCG | ≥ 4× (hardware MMU advantage) |
| Linux boot to shell vs TCG | ≥ 2× faster |
| Steady-state integer code vs native x86 equivalent | within 2–3× |
| Translation speed | < 20 µs per average block |

**Measured (2026-12-22, Ryzen 7 8845HS, QEMU 10.2.0, 1 vCPU, 512 MiB, same machine config):** Alpine boot to
shell takes 2.7 s with Luigi against 1.3 s with TCG, so the "≥ 2× faster" boot target is **not met**; before the
fixes for issue #8 it took 39.6 s. Profiling ruled out the FP/SIMD/crypto helpers: the time went to re-sorting the
fault table on every translation, chaining that stopped after 2048 links, JIT flushes caused by a VIPT `CTR_EL0`,
and exits for already translated blocks. What remains (profiled build, approximate): 1.15 s translating about
73,000 blocks (16 µs each), 0.9 s guest code, 0.2 s MMIO exits. 50 fork+exec: Luigi 1.0 s, TCG 0.2 s.
