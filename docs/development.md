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
├── qemu/                   # accel/luigi patch series + pinned QEMU version file
├── tests/
│   ├── a64/                # per-instruction test vectors: templates, generated vectors, qemu-aarch64 runner
│   │   └── features/       # the same for every other instruction form, one file per architecture feature
│   ├── baremetal/          # small arm64 test programs (asm/C): CoreMark port, crt0, linker script
│   │   └── arch/           # the architecture suite: exceptions, system registers, MMU, debug, timers, features
│   └── linux/              # (planned) boot test configs (buildroot)
├── docs/
└── xtask/                  # cargo xtask build/test/bench orchestration
```

## 2. Building

```sh
rustup toolchain install          # installs the toolchain from rust-toolchain.toml
cargo xtask build [--release]     # builds host crates, stub image and luigi.h
cargo xtask qemu [--release]      # builds qemu-system-aarch64 from target/qemu-src with accel/luigi
cargo test                        # unit tests (host only, no KVM needed)
cargo xtask test --kvm            # host tests + KVM integration suites (needs /dev/kvm, clang, lld)
cargo xtask ci                    # fmt, clippy, tests, build; run before every push
cargo xtask linux-boot [--accel <luigi|tcg>]
                                  # boots Alpine arm64 Linux on -accel luigi (default) or TCG; checks M6 steps
cargo xtask alpine [--accel <luigi|tcg>] [-c COMMAND]...
                                  # boots the full Alpine arm64 system and times commands in it
cargo xtask uefi-boot [--accel <luigi|tcg>] [--smp N] [--memory MIB]
                                  # boots the Alpine ISO through EDK2 UEFI pflash; checks /sys/firmware/efi and dmesg
cargo xtask snapshot-test [--accel <luigi|tcg>] [--only <snapshot|migration|gdb>]
                                  # savevm/loadvm, live migration between two QEMUs and the gdbstub
cargo xtask install <alpine|debian|fedora> [--accel <luigi|tcg>] [--smp N] [--memory MIB] [--disk-gb N] [--keep]
                                  # unattended UEFI install onto a fresh qcow2 disk, then boots the installed disk
cargo xtask race [--smp N] [--memory MIB] [--runs N] [--only NAME,...|boot] [-c COMMAND]... [--warm-cache] [--start]
                                  # Luigi and TCG side by side in a terminal UI: boot, workloads, results
cargo xtask gen-vectors           # regenerate the vector files in tests/a64 (llvm-mc, clang, qemu-aarch64)
cargo xtask isa-coverage [--suggest]
                                  # every instruction form has a vector, and the decoder agrees with LLVM (llvm-mc)
cargo xtask arch-reference        # run the architecture suite on QEMU's CPU models, to check the tests (qemu-system-aarch64)
cargo xtask fuzz-decoder [N]      # compare the decoder with llvm-mc on N random words
cargo run --release -p luigi-jit --example translate_bench -- IMAGE [BLOCKS]
                                  # time the translator alone on a raw arm64 image; its output hash shows whether a
                                  # speedup changed the generated code
cargo xtask coremark [--iterations N] [-- HARNESS-OPTIONS]
                                  # fetch pinned CoreMark into target/, build it with clang, run it hosted
cargo xtask kvm-unit-tests [--accel <luigi|tcg>] [NAME...]
                                  # build pinned kvm-unit-tests and run the arm64 tests that apply on -accel luigi
cargo xtask acs [--accel <luigi|tcg>]
                                  # run Arm's compliance suite for virtual machines (VBSA ACS) through UEFI
```

`luigi-harness run [--interp] [--no-opt] [--no-chain] [--max-insns N] [--regs N] [--stats] IMAGE.elf` runs a
bare-metal arm64 ELF in hosted mode. Images talk to it with `HVC #0` (`tests/baremetal/common/luigi_hosted.h`:
exit, putchar, monotonic time).

Test vectors: each line of `tests/a64/templates.txt` and `tests/a64/features/*.txt` is an instruction plus operand constraints. `gen-vectors`
assembles them, runs each instruction with seeded random inputs under `qemu-aarch64` (a freestanding runner that
executes one instruction between `BRK` traps and reports registers, flags and memory), and writes the results to
`tests/a64/vectors.txt` and `tests/a64/features/*.vectors`, which are checked in. Vectors are regenerated only when
templates change. After adding instructions, run `cargo xtask isa-coverage`. After changing `tests/baremetal/arch`, run
`cargo xtask arch-reference`. [Arm features](arm-features.md) explains how these tests and the ID registers fit together.

`cargo xtask qemu` builds `qemu-system-aarch64` with `accel/luigi` into `target/qemu-build`; it needs QEMU
10.2.0 extracted into `target/qemu-src` with `qemu/patches/*.patch` applied by hand (see `qemu/VERSION`).
`cargo xtask test --kvm` runs the host tests plus the ignored KVM suites (`m3_kvm`, `precise_faults_kvm`, `m4_system`, `arch_kvm` and the
`luigi-ffi` tests); it needs `/dev/kvm` and clang/lld. `cargo xtask linux-boot [--accel <luigi|tcg>]` boots
unmodified Alpine arm64 Linux on `-accel luigi` by default or TCG and checks the M6 steps; it needs
`target/qemu-build/qemu-system-aarch64` and Alpine's `vmlinuz-virt` and `initramfs-virt` in `target/linux` (not
downloaded automatically).

`cargo xtask alpine` boots the complete Alpine live system (OpenRC, login, network, `apk`) from a pinned ISO that it
downloads into `target/alpine`. Without `-c` it opens a root shell and prints the wall-clock time of each command
after it; `poweroff` ends the session. With `-c COMMAND` (repeatable) it runs each command in its own subshell,
prints a table of times and exits. Times are measured on the host. The root filesystem is in RAM, so changes are
lost at poweroff.

`cargo xtask uefi-boot [--accel <luigi|tcg>] [--smp N] [--memory MIB]` boots the Alpine ISO through EDK2 UEFI
pflash firmware, unpacking `edk2-aarch64-code.fd` and `edk2-arm-vars.fd` from `target/qemu-src/pc-bios` into
`target/firmware` and copying a fresh variable store on first use. It waits for `login:`, logs in as root, verifies
`/sys/firmware/efi` exists and `dmesg` has no `BUG:`/`Oops`/`panic`, powers off and prints PASS with the elapsed time.

`cargo xtask snapshot-test` boots the same kernel and initramfs as `linux-boot` and prints one PASS line per check:
`snapshot` (2 vCPUs, `savevm` to a qcow2 disk and three `loadvm`, checking files, uptime and console), `migration` (2
vCPUs, `migrate` between two QEMU processes over a unix socket) and `gdb` (1 vCPU started with `-S`: single steps,
software and hardware breakpoints, a watchpoint and detach, spoken to the gdbstub by a small built-in client, so no gdb
is needed). Disks and sockets are in `target/snapshot-test/<pid>`, which is kept when a check fails. It needs `qemu-img`
from `target/qemu-build` or `PATH`.

`cargo xtask install <alpine|debian|fedora>` performs an unattended arm64 install onto a fresh qcow2 disk under
`target/install/<distro>/` through UEFI firmware, with a virtio-blk disk, virtio-net user networking, virtio-rng and
the serial console. Alpine uses `setup-alpine` and `setup-disk`; Debian boots the netinst kernel/initrd with an extra
cpio preseed appended; Fedora uses a kickstart on an `OEMDRV` disk image. After the installer reboots, the disk is
booted again without the ISO, the serial console logs in as root (`luigi`) and runs `uname -m`, `/etc/os-release` and
`systemctl is-system-running || rc-status`, then the command prints PASS with install and boot times. Each boot
writes `target/install/<distro>/{install,boot}.log`; failures print the last 40 serial lines and the log path.
`--keep` leaves the installed qcow2 disk and EFI variable store in place. Downloads (Debian SHA256SUMS, Fedora
release/CHECKSUM, Alpine's pinned ISO) are always verified with SHA-256. Creating the Fedora kickstart image needs
one of mtools (`mformat`/`mcopy`), `xorriso`, `genisoimage` or `bsdtar`; Debian and Alpine extraction need `bsdtar`.

`cargo xtask kvm-unit-tests` fetches [kvm-unit-tests](https://gitlab.com/kvm-unit-tests/kvm-unit-tests) at a pinned
commit into `target/kvm-unit-tests`, builds it for arm64 with clang, ld.lld and the LLVM binutils, and runs the tests
of `arm/unittests.cfg` that apply to the machine (no EL2, PMU, MTE, migration or GICv2) on
`target/qemu-build/qemu-system-aarch64`, several at a time with at most 8 vCPUs. Names from `unittests.cfg` select
tests. It prints a table of results and times, keeps the logs in `target/kvm-unit-tests-logs/` and shows the end of
each failing one. `EXPECTED_FAILURES` in `xtask/src/kvm_unit_tests.rs` lists what fails on Luigi today; a listed test
that passes is an error too. `--accel tcg` runs the same tests on TCG and ignores the list, to tell a bug in Luigi from
a wrong expectation.

`cargo xtask acs` downloads the prebuilt VBSA suite from Arm's
[sysarch-acs](https://github.com/ARM-software/sysarch-acs) (pinned by commit and SHA-256) into `target/acs`, boots it
through UEFI on QEMU with 4 vCPUs and reads the results from the console; the log is `target/acs/<accel>.log`. It takes
about 17 s. Any rule that fails is an error, and the rules in `MUST_PASS` in `xtask/src/acs.rs` must pass. Rules that
need a PMU are left out ([Arm features §4](arm-features.md#4-tests)).

**There is no hosted CI.** The GitHub Actions workflow was removed on 2026-12-24 to save credits, so nothing checks a push
or a pull request. Run these on a machine with `/dev/kvm` before you push or merge:

```sh
cargo xtask ci
cargo xtask test --kvm
cargo xtask qemu --release && cargo xtask linux-boot --smp 4   # after changes to the VMM, stub, JIT or QEMU patch
cargo xtask acs                                                # the same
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
| Precise faults | Random code with faulting and MMIO accesses in KVM (`precise_faults_kvm`): full state at every fault | IR interpreter |
| Encoder | Round-trip encode → disassemble | `iced-x86` |
| Differential | Random instruction streams, compare full register state after each block | QEMU TCG (`qemu-aarch64`), arm64 hardware |
| Architecture | `tests/baremetal/arch` in KVM (`arch_kvm`), one VM per test, with exact lists of known gaps | The same image on QEMU's `cortex-a57`, `cortex-a76` and `max` |
| System | Custom bare-metal tests via `luigi-harness`; `cargo xtask kvm-unit-tests` | Expected output; the same tests on TCG |
| SMP | `cargo xtask linux-boot --smp N` CPU online/`/proc/interrupts` checks; `cargo xtask guest-build --smp N --jobs J` parallel kernel build in the guest | Expected CPUs online, `arch/arm64/boot/Image` built, guest `dmesg` clean |
| Integration | Boot and install Linux (Alpine, Debian, Fedora) on `-M virt`; LTP subsets (planned) | Boot to shell, test pass rates |
| Tiers | The hosted vector and differential tests run v3 and, if the host has it, v4; `LUIGI_HOST_TIER=v3` forces v3 elsewhere, including the KVM suites | Bit-identical results |
| Fuzzing | `cargo fuzz` targets for decoder, IR verifier and optimization passes (planned; today `cargo xtask fuzz-decoder` and the differential tests) | `llvm-mc`, interpreter equivalence |

`cargo xtask test --kvm` builds every workspace test binary once (`cargo test --no-run --message-format=json`)
and runs the binaries in parallel, so the slow KVM suites do not wait for one another. Only artifacts with
`profile.test=true` are test binaries; a bin's plain executable (built for integration tests) has
`target.test=true` but must not run. KVM targets are run with
`--ignored`: `luigi-vmm`'s `m3_kvm` and `precise_faults_kvm`, `luigi-harness`'s `m4_system` and `arch_kvm`, and every test binary of `luigi-ffi` (which
includes `smp_kvm`). The output of each failed binary is printed in full. `linux-boot` accepts `--smp N` (1–64) and
`--memory MIB`; with `--smp N` it checks `/sys/devices/system/cpu/online` and `/proc/interrupts` during the first
boot. The M7 parallel kernel build is a separate, long-running command (`cargo xtask guest-build`) because it needs
network access in the guest to install the build packages and a downloaded kernel tarball in `target/kernel/`.

## 4. Debugging aids

- Available now: `LUIGI_DUMP=region.ir [LUIGI_REGS=n] cargo test -p luigi-x86 --test dump -- --nocapture` prints
  the x86 code generated for an IR text file. The JIT differential test shrinks a failing instruction sequence
  and prints its IR. `luigi-harness run --interp/--no-opt/--no-chain/--regs` isolate a stage. Under QEMU, use
  `-accel luigi,max-insns=1,opt=off,max-regs=N`.
- `LUIGI_DUMP_A64="8b2140e4 2a0103ee" [LUIGI_EL=0|1] cargo test -p luigi-jit --test dump -- --nocapture` prints the IR
  and the x86 code for arm64 instruction words, for example those of a hot block from a block profile.
- `cargo run --release -p luigi-jit --example profile_code -- PROFILE...` translates the blocks of a
  `LUIGI_BLOCK_PROFILE` report again, without a VM, and counts x86 instructions per arm64 instruction by kind, weighted
  by how often each block ran. The number does not depend on the load of the machine, so it shows at once what a change
  does to real code. `--dump N` prints the N heaviest blocks; `--time` measures the translator.
- In-VM **trace ring buffer** in `VcpuPrivState`, drained by the host (`luigi-harness run --kvm --trace`); the
  stub has no direct I/O. Automatic flush on exit or crash is planned.
- **Profiling maps**: `LUIGI_PERF_MAP=1` writes `/tmp/perf-<pid>.map` (hosted mode, e.g. `luigi-harness`:
  `perf report` attributes samples in translated blocks) and a guest kallsyms file
  `/tmp/luigi-guest-<pid>.kallsyms` (`LUIGI_PERF_GUEST=path` selects another path, `0` disables it). The
  kallsyms file contains the stub ELF's function symbols plus one `el0_<guest pc>` / `el1_<guest pc>` symbol per
  translated block at its code-cache VA. In a KVM guest the translated code runs at guest VAs, not host
  addresses, so use `perf kvm --guest --guestkallsyms=<file> report` (and `--guestmodules` if a stub module is
  split out); the host perf map is not used there. Both files are buffered and flushed every 2048 lines and at
  VM shutdown. A code-cache reset truncates and rewrites the file for the new generation, because the old host
  addresses are reused; samples from before a reset are no longer symbolized.
- **Block profile**: `LUIGI_BLOCK_PROFILE=/tmp/blocks.txt` adds a plain `inc qword [counter]` at the entry of
  every translated block (`Config::counter`) and writes a report at VM shutdown: totals (executed blocks,
  executed guest instructions, average block length, shares of the top 10/100/1000) and the top 200 blocks by
  execution count times guest instructions, with PC, EL, count, guest instruction count, host bytes and A64
  words. Counters live in a 16 MiB region at `views::PROFILE_VA_BASE` (`U=1, RW, NX`, KVM GPA
  `views::PROFILE_GPA_BASE`, slot 300) mapped only when profiling is on; ring-3 EL0 code can write it only
  through the generated increment. Increments are non-atomic, so counts can be slightly low with several vCPUs.
  There are 2 M counter slots (one per translation since VM start; after a code-cache reset new blocks get new
  slots, and translations beyond 2 M are uncounted).
- **Exit statistics**: `LUIGI_STATS=1` prints at VM shutdown to stderr: exits by `ExitCmd` (per vCPU), SysReg
  exits per system-register encoding (GIC `ICC_*` marked), MMIO exits per 4 KiB page, blocks translated, host
  time in translation, average translation time per block, guest instructions per block, host bytes per guest
  instruction, capacity flushes, invalidations, and stub block-map hits/misses. Counting is skipped entirely
  when off.
- Planned: `LUIGI_LOG=trace` with per-subsystem filters (`jit`, `mmu`, `exit`, `exc`); `LUIGI_DUMP=ir,opt,asm`
  to dump guest code, IR before and after passes, and generated x86 for each block; `LUIGI_NO_CHAIN=1`,
  `LUIGI_OPT=0`, `LUIGI_SINGLE_STEP=1` (use `--no-chain`/`--no-opt` or QEMU `opt=off` today); lockstep mode
  against QEMU TCG; and stub debugging via KVM guest debug (`KVM_SET_GUEST_DEBUG`) and a gdb stub for the x86
  view.

## 5. Coding rules

- `#![forbid(unsafe_code)]` in `luigi-a64`, `luigi-ir`, `luigi-opt`, `luigi-x86`. `unsafe` blocks elsewhere carry a
  `// SAFETY:` comment, and new `unsafe` needs review.
- No panics across FFI. Fallible APIs return `Result`, and guest-triggerable conditions never panic the host. A bad
  guest gets an arm64 exception, never a host crash.
- Every instruction lowering has a test vector. Every new IR op has interpreter semantics before backend support.
- `cargo fmt` and `cargo clippy -- -D warnings` are clean (`cargo xtask ci`).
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

`cargo xtask guest-bench [--accel <luigi|tcg|both>] [--smp N] [--only NAME,...]` automates that comparison. It boots
the Alpine guest once per accelerator, sequentially, installs the guest tools with `apk add`, and runs each
workload three times, reporting the median in a Markdown table with the Luigi/TCG ratio. Workloads are CoreMark
(compiled with `gcc -O2` in the guest from the source on the second read-only disk, reporting iterations per
second), sqlite3 (300k rows in one transaction, index and aggregates, in memory), `gzip -6`, `gunzip`, `xz -1`,
`zstd -3` of a 32 MiB tar of `/usr`, `sha256sum`, `awk` floating point, 1000 fork+exec of `/bin/true`, and a shell
loop. A failed workload appears as `failed: ...` in its row and the remaining workloads still run.

`cargo xtask race` runs the same boot and the same workloads in a terminal UI, with both VMs **at the same time**. A menu
selects the workloads, vCPUs, memory, runs and the translation cache; options preset it and `--start` skips it. `-c COMMAND`
adds a shell command of your own, and `--only boot` races only the boot. Both sides start every run together, and each VM is
pinned with `taskset` to its own half of the physical cores. A bar shows elapsed time, never estimated progress. The results
are medians in seconds on the host clock (CoreMark too: 10,000 iterations); after quitting they are printed as a Markdown
table, which `--output FILE` also writes. QEMU's messages are in `target/race/{luigi,tcg}.log`. It needs a terminal of at least
80×24. A single run can be far off, so publish numbers only from three or more runs on an idle machine.

`cargo xtask guest-build [--accel <luigi|tcg>] [--smp N] [--jobs J]` boots the same guest with 6 GiB and runs the
M7 parallel arm64 kernel build (`linux-6.12.123`, pinned by `KERNEL_SHA256` in `xtask/src/guest.rs`), checking the
resulting `Image` and that `dmesg` has no `BUG`/`Oops`/RCU stall/soft lockup/`WARNING` lines. The first run
downloads the kernel tarball into `target/kernel/`; if the pinned hash is empty the command prints the actual hash
and refuses to continue.
