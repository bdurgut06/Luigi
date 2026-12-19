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

## M4: arm64 system architecture
- EL0/EL1, exception entry/return, `VBAR`, `ESR`/`FAR`, `SPSR`/`ELR`
- System registers, ID registers, `SCTLR`/`TCR`/`MAIR`/`TTBRx`
- Kernel/user address views and window (ADR-009), shadow fill-on-fault, `#GP` slow path, TLBI, ASID/PCID
- Permission mapping prototype (P-1): JIT-time execute checks, PAN, `LDTR`/`STTR` software TLB, ring-3 EL0
- Generic timer, `WFI`
- `luigi-harness` with minimal PL011 UART + timer + GIC stub
- **Exit:** `kvm-unit-tests` (arm) core tests pass; a bare-metal kernel with MMU enabled runs.

## M5: FP and AdvSIMD
- Scalar FP, AdvSIMD integer and FP, FPCR/FPSR semantics, NaN fixups
- Crypto and CRC32 instructions
- **Exit:** FP/SIMD test vectors pass bit-exactly against hardware/QEMU reference.

## M6: QEMU integration and Linux boot
- `accel/luigi` patch series, C ABI, memory listener, MMIO exits
- GICv3 via QEMU (CPU interface exits), PSCI, reset, state sync
- **Exit:** unmodified arm64 Linux boots to a shell on `-M virt -accel luigi` with virtio-blk/net, single vCPU.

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
