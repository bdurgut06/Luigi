# Luigi

*Luigi's Unified Instruction Generator & Interpreter*

**Luigi is a high-performance arm64 (AArch64) CPU and memory emulator for x86-64 Linux hosts.**
It translates arm64 guest code to native x86-64 code with a hand-written IR-based JIT **on the host**, and runs
that code inside a hardware-accelerated **KVM** virtual machine. There, the host CPU's virtualization (EPT, page
tables, privilege rings) does work that other emulators do in software.

Luigi is **not** a full-system emulator. It emulates the **CPU and memory** only. Machine models, interrupt
controllers and devices (virtio, UART, PCI, …) come from **QEMU**, with Luigi plugged in as a QEMU *accelerator*,
the same way KVM, HVF or TCG are. Because of this, existing tooling such as `qemu-system-aarch64`, **libvirt** and
**virt-manager** keeps working.

```
virt-manager ──► libvirt ──► qemu-system-aarch64 -M virt -accel luigi
                                   │            │
                         devices, GIC, virtio   CPU + memory
                           (QEMU, unchanged)    (Luigi: arm64 → x86-64 JIT inside KVM)
```

## Status

Luigi has a complete ARMv8.0-A CPU for EL0 and EL1, plus some later features ([list](docs/arm-features.md)).

**Works**
- Unmodified arm64 Linux boots, with up to 64 vCPUs (tested with 8, including a parallel kernel build).
- Alpine 3.21, Debian 13 and Fedora 45 install unattended through UEFI and boot from the installed disk.
- Snapshots, live migration on one host, and debugging the guest through QEMU's gdbstub.
- The Alpine ISO boots through libvirt.

**Still open**
- Some speed targets are missed ([measurements](docs/roadmap.md#performance-targets)).
- No distro has been installed through libvirt or virt-manager yet
  ([#14](https://github.com/bdurgut06/Luigi/issues/14)).
- Luigi has only run on one machine, with an AMD Zen 4 CPU. Intel is untested
  ([#30](https://github.com/bdurgut06/Luigi/issues/30)).

## Performance

Compared with QEMU's own emulator (TCG) on the same machine: Ryzen 7 8845HS, 1 vCPU, Alpine guest, 2026-12-27.

| Workload | Luigi | TCG | Luigi is |
|---|---|---|---|
| `sqlite3` | 1.01 s | 4.20 s | 4.2× faster |
| CoreMark | 0.468 s | 1.250 s | 2.7× faster |
| `gzip -6` | 1.60 s | 3.78 s | 2.4× faster |
| `zstd -3` | 0.37 s | 0.69 s | 1.9× faster |
| Full boot to login | 6.0 s | 14.7 s | 2.4× faster |

In the same runs, `sqlite3`, `gzip` and `zstd` were 1.5 to 3.7 times slower than the same programs built for x86-64. The
[roadmap](docs/roadmap.md#performance-targets) has all results.

To see this on your own machine, run `cargo xtask race`: Luigi and TCG boot and run the workloads side by side in the
terminal.

## Requirements

- Linux x86-64 host with KVM (`/dev/kvm`, Intel VT-x or AMD-V)
- CPU with x86-64-v3 (AVX2, BMI2, FMA): Intel Haswell, AMD Zen 1 or newer. AVX-512 (x86-64-v4) is used if present.
- Rust stable (pinned in `rust-toolchain.toml`)
- QEMU 10.2.0, built with Luigi's patch

[Development](docs/development.md#2-building) explains how to build Luigi and QEMU. Some steps are still manual
([#58](https://github.com/bdurgut06/Luigi/issues/58)). For virtual machines managed by libvirt, see
[libvirt and virt-manager](docs/virt-manager.md).

## Limits

- QEMU's `virt` machine with `-cpu max` and a GICv3; other CPU models and GICv2 are rejected
- Guests with 4 KiB pages; kernels built for 16 KiB or 64 KiB pages do not work
- About 120 GiB of guest RAM

## Not planned for now

- Device or machine emulation (that is QEMU's job)
- Hosts other than Linux or x86-64
- AArch32 (32-bit ARM), big-endian guests, EL2 (nested virtualization) and EL3/TrustZone
- SVE/SME (possible later extensions)
- User-mode emulation, i.e. running arm64 Linux binaries directly (possible later front end)

## Documentation

| Document | Contents |
|---|---|
| [Architecture](docs/architecture.md) | Components, execution model, threading and the big picture |
| [Translator](docs/translator.md) | arm64 decoder, the Luigi IR, optimization passes, x86-64 backend |
| [Memory & MMU](docs/memory-and-mmu.md) | Guest memory, address-space views without LA57, permission mapping, MMIO, self-modifying code |
| [QEMU integration](docs/qemu-integration.md) | The `luigi` accelerator, C ABI, interrupts, timers, libvirt/virt-manager |
| [Arm features](docs/arm-features.md) | Which architecture features Luigi has and aims for, known gaps, how they are tested |
| [Host CPU support](docs/host-cpu.md) | x86-64-v3 baseline, v4 tier, instruction mapping strategies |
| [libvirt and virt-manager](docs/virt-manager.md) | Defining and running virtual machines, translation cache, troubleshooting |
| [SMP](docs/smp.md) | How several vCPUs share one VM: shootdowns, invalidation, `WFE` |
| [Development](docs/development.md) | Repository layout, building, testing, coding rules |
| [Roadmap](docs/roadmap.md) | Milestones and performance targets |
| [Decisions & open questions](docs/decisions.md) | Design decisions with their reasons, and what is still undecided |

## Safety

Luigi is written in Rust. `unsafe` is confined to four crates (`luigi-ffi`, `luigi-jit`, `luigi-stub`, `luigi-vmm`) and
one place in the build tool; Clippy requires a `// SAFETY:` comment on every block. Translated code runs only inside the
KVM virtual machine, except in a test mode.

## License

Luigi is licensed under the **GNU General Public License v2.0 only** (`GPL-2.0-only`); see [LICENSE](LICENSE).
The QEMU accelerator patch is GPL-2.0-or-later, as QEMU requires. See [ADR-008](docs/decisions.md#adr-008-license-gpl-20).
