# Agent notes

Luigi is an arm64 CPU emulator: a JIT on the host whose code runs inside a KVM VM, used as a QEMU accelerator.
This file holds the rules and traps that are easy to miss. The docs have the rest:

- [Development](docs/development.md): layout, every `xtask` command, testing, debugging aids, coding rules
- [Architecture](docs/architecture.md), then the document of the part you change
- [Roadmap](docs/roadmap.md): order of work (ARMv8.0-A, performance, ARMv8.2-A) and measurements
- [Decisions](docs/decisions.md): read before changing a design

## Checks

There is no hosted CI. Run these before a push or merge, and do not add workflows unless asked:

```sh
cargo xtask ci                   # no KVM needed
cargo xtask test --kvm           # needs /dev/kvm, clang and lld
# After changes to the VMM, stub, JIT or QEMU patch:
cargo xtask qemu --release && cargo xtask linux-boot --smp 4 && cargo xtask acs
```

- **Say what you did not run.** `cargo test` skips the `#[ignore]` KVM tests. Without `/dev/kvm`, report them as not run.
  A new KVM test counts only after it has run.
- **New instructions:** add templates, run `cargo xtask gen-vectors` and `cargo xtask isa-coverage`, and run the vectors
  through the JIT (`cargo test -p luigi-jit --test vectors`), not only the interpreter.
- **A test of `tests/baremetal/arch` looks wrong:** run `cargo xtask arch-reference` before you blame Luigi.

## Build traps

- QEMU links `libluigi.a` statically. After a Rust change, run `cargo xtask qemu --release`, or QEMU runs the old code.
- `cargo xtask qemu` never applies `qemu/patches/`. If the patch changed, update `target/qemu-src` by hand.
- Give each git worktree its own `CARGO_TARGET_DIR`. Sharing the main `target` mixes up stale crates.
- `cargo test -p xtask` does not rebuild the `xtask` binary; use `cargo build -p xtask`.

## Host CPU

- Use PCID only if CPUID reports it. The Zen 4 development host has none, so that code has never run in the VM (#30).
- On Zen 4, `gs:[offset]` faults if the offset alone is not canonical. See
  [memory §3.3](docs/memory-and-mmu.md#33-user-view-el0-ttbr0).

## Performance work

- Compare both builds side by side, in several rounds, on pinned CPUs. Single runs vary by 3 to 4 %.
- Also run `cargo xtask guest-build --smp 8` on an idle machine. A change once improved every benchmark with one vCPU and
  made this one 11 % slower.
- `linux-boot` boots twice, so with a translation cache the second boot is warm. `LUIGI_CACHE_DIR=off` disables the cache.
- Measured and rejected, besides the ideas in the roadmap: store-to-load forwarding, GIC fast paths (Q6), global kernel
  pages without PCID, and translating ahead behind calls at EL0.
