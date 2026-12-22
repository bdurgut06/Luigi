# Development

## 1. Repository layout

```
Luigi/
├── Cargo.toml              # workspace
├── rust-toolchain.toml     # pinned stable toolchain (+ x86_64-unknown-none target)
├── crates/
│   ├── luigi-a64/          # decoder + lifter            (host, #![forbid(unsafe_code)])
│   ├── luigi-ir/           # IR, builder, verifier, interpreter (host, forbid unsafe)
│   ├── luigi-opt/          # optimization passes          (host, forbid unsafe)
│   ├── luigi-x86/          # backend + encoder            (host)
│   ├── luigi-jit/          # pipeline, code cache, lookup, chaining (host)
│   ├── luigi-mmu/          # arm64 page walker            (no_std, shared host + stub)
│   ├── luigi-helpers/      # helpers called by translated code (no_std, shared)
│   ├── luigi-stub/         # in-VM stub, no JIT           (x86_64-unknown-none)
│   ├── luigi-vmm/          # host KVM side                (std, Linux only)
│   ├── luigi-ffi/          # C ABI for QEMU               (std)
│   ├── luigi-harness/      # standalone test runner       (std)
│   └── luigi-testvec/      # test-vector format and shared test fixtures (host, tests only)
├── qemu/                   # (planned) accel/luigi patch series + pinned QEMU version file
├── tests/
│   ├── a64/                # per-instruction test vectors: templates, generated vectors, qemu-aarch64 runner
│   ├── baremetal/          # small arm64 test programs (asm/C): CoreMark port, crt0, linker script
│   └── linux/              # (planned) boot test configs (buildroot)
├── docs/
└── xtask/                  # cargo xtask build/test/bench orchestration
```

## 2. Building

```sh
rustup toolchain install          # installs the toolchain from rust-toolchain.toml
cargo xtask build [--release]     # builds host crates, stub image and luigi.h
cargo test                        # unit tests (host only, no KVM needed)
cargo xtask ci                    # everything CI runs: fmt, clippy, tests, build
cargo xtask gen-vectors           # regenerate tests/a64/vectors.txt (llvm-mc, clang, qemu-aarch64)
cargo xtask fuzz-decoder [N]      # compare the decoder with llvm-mc on N random words
cargo xtask coremark [--iterations N] [-- HARNESS-OPTIONS]
                                  # fetch pinned CoreMark into target/, build it with clang, run it hosted
```

`luigi-harness run [--interp] [--no-opt] [--no-chain] [--max-insns N] [--regs N] [--stats] IMAGE.elf` runs a
bare-metal arm64 ELF in hosted mode. Images talk to it with `HVC #0` (`tests/baremetal/common/luigi_hosted.h`:
exit, putchar, monotonic time).

Test vectors: each line of `tests/a64/templates.txt` is an instruction plus operand constraints. `gen-vectors`
assembles them, runs each instruction with seeded random inputs under `qemu-aarch64` (a freestanding runner that
executes one instruction between `BRK` traps and reports registers, flags and memory), and writes the results to
`tests/a64/vectors.txt`, which is checked in. Vectors are regenerated only when templates change.

Planned, not implemented yet:

```sh
cargo xtask qemu                  # fetches pinned QEMU, applies patches, builds qemu-system-aarch64
cargo xtask test --kvm            # tests that need /dev/kvm
```

`cargo xtask build` writes the stub image to `target/luigi/<profile>/luigi-stub.elf` and the C header to
`target/luigi/include/luigi.h`; `libluigi.so` / `libluigi.a` are in Cargo's usual `target/<profile>/`.

`luigi-stub` is built for `x86_64-unknown-none` and is left out of the workspace's default members, so plain
`cargo build` / `cargo test` never build it for the host. `luigi-vmm`'s build script builds it for its own target
(a nested `cargo build` with a separate target directory, since stable Cargo has no artifact dependencies) and
embeds it with `include_bytes!` as `luigi_vmm::STUB_IMAGE`, so there is a single artifact to ship. The ELF copy in
`target/luigi/` is for debugging the stub; `xtask ci` lints the stub for its own target.

Key dependencies (kept minimal):

- `kvm-ioctls`, `kvm-bindings` (rust-vmm) for the KVM API
- `cbindgen` (build) for the C header
- `iced-x86` (dev only) as the disassembly oracle for encoder tests
- No code generation libraries: the IR, passes, register allocator and encoder are hand-written.

## 3. Testing strategy

Correctness is the hardest part of an emulator, so testing is layered:

| Layer | Method | Oracle |
|---|---|---|
| Decoder | Exhaustive / fuzzed 32-bit encodings | LLVM `llvm-mc --disassemble` |
| Lifter | Per-instruction vectors run through the **IR interpreter** | Reference results generated with `qemu-aarch64` (user mode) or real arm64 hardware |
| Backend | Same vectors through the JIT in **hosted mode** (test-only: no KVM, flat memory, in-process; production code never runs generated code on the host) | IR interpreter: results must match exactly |
| Address views | Exhaustive/property tests of the kernel- and user-view transforms (window unreachable, holes non-canonical) | Reference model in Rust |
| Permissions | Generated page tables × every AP/XN/PAN/EL combination through `luigi-mmu` | Arm ARM pseudocode model |
| Encoder | Round-trip encode → disassemble | `iced-x86` |
| Differential | Random instruction streams, compare full register state after each block | QEMU TCG (`qemu-aarch64`), arm64 hardware runners in CI |
| System | `kvm-unit-tests` (arm), custom bare-metal tests via `luigi-harness` | Expected output |
| Integration | Boot Linux (buildroot, Debian, Alpine) on `-M virt`, run LTP subsets | Boot to shell, test pass rates |
| Tiers | Whole suite with `LUIGI_HOST_TIER=v3` and `v4` | Bit-identical results |
| Fuzzing | `cargo fuzz` on decoder, IR verifier, optimization passes (optimized ≡ unoptimized) | Interpreter equivalence |

## 4. Debugging aids

- Available now: `LUIGI_DUMP=region.ir [LUIGI_REGS=n] cargo test -p luigi-x86 --test dump -- --nocapture` prints
  the x86 code generated for an IR text file. The JIT differential test shrinks a failing instruction sequence
  and prints its IR. `luigi-harness --interp/--no-opt/--no-chain/--regs` isolate a stage.
  Under QEMU, use `-accel luigi,max-insns=1,opt=off,max-regs=N`.
- `LUIGI_LOG=trace` with per-subsystem filters (`jit`, `mmu`, `exit`, `exc`).
- `LUIGI_DUMP=ir,opt,asm`: dump guest code, IR before and after passes, and generated x86 for each block.
- In-VM **trace ring buffer** flushed to the host on exit or crash (the stub has no direct I/O).
- `LUIGI_NO_CHAIN=1`, `LUIGI_OPT=0`, `LUIGI_SINGLE_STEP=1` to isolate bugs.
- Lockstep mode: run Luigi and QEMU TCG side by side and stop at the first state divergence.
- Debugging the stub: KVM guest debug (`KVM_SET_GUEST_DEBUG`) and a gdb stub for the x86 view.

## 5. Coding rules

- `#![forbid(unsafe_code)]` in `luigi-a64`, `luigi-ir`, `luigi-opt`, `luigi-x86`. `unsafe` blocks elsewhere carry a
  `// SAFETY:` comment, and new `unsafe` needs review.
- No panics across FFI. Fallible APIs return `Result`, and guest-triggerable conditions never panic the host. A bad
  guest gets an arm64 exception, never a host crash.
- Every instruction lowering has a test vector. Every new IR op has interpreter semantics before backend support.
- `cargo fmt` and `cargo clippy -- -D warnings` are clean in CI.
- Performance-sensitive changes include benchmark numbers in the commit message.

## 6. Benchmarks

| Benchmark | Measures |
|---|---|
| CoreMark, Dhrystone (bare-metal and Linux) | Integer JIT quality |
| `sqlite3` speedtest, `zstd`/`xz` compress | Mixed real-world workloads |
| Linux kernel boot to shell, time to `systemd` target | Translation latency, MMU, exits |
| `make -j` of a small project inside the guest | Whole-system throughput, SMP |
| `fio` on virtio-blk, `iperf3` on virtio-net | Exit and MMIO path overhead |
| Micro-benchmarks: indirect branches, atomics, TLB-heavy | Specific subsystems |

All benchmarks compare against **QEMU TCG on the same host and machine configuration**.
