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

> **Status:** M1–M10 are implemented: Luigi has a complete ARMv8.0-A CPU for EL0 and EL1. Unmodified arm64 Linux boots
> under `-accel luigi` with up to 64 vCPUs (tested with 8, including a parallel kernel build). Still open: not all
> performance targets are met (M8, M11), and no distro has been installed through libvirt or virt-manager (M9, issue
> #14). See the [roadmap](docs/roadmap.md).

## Goals

- **A complete CPU:** all of ARMv8.0-A for EL0 and EL1 first, and ARMv8.2-A after the performance targets are met (see
  [Arm features](docs/arm-features.md)).
- **Fast:** much faster than QEMU TCG for arm64-on-x86-64 (see [performance targets](docs/roadmap.md#performance-targets)).
- **Compatible:** boots unmodified arm64 Linux on QEMU's `virt` machine with virtio devices, and can be managed through libvirt/virt-manager.
- **Modern hosts:** requires x86-64-v3 (AVX2, BMI2, FMA) and has an extra code generation tier for x86-64-v4 (AVX-512).
- **Safe where possible:** written in Rust, with `unsafe` limited to a few audited crates.

## Non-goals (for now)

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
| [Development](docs/development.md) | Repository layout, building, testing, coding rules |
| [Roadmap](docs/roadmap.md) | Milestones and performance targets |
| [Decisions & open questions](docs/decisions.md) | Design decisions with their reasons, and what is still undecided |

## Requirements

- Linux x86-64 host with KVM (`/dev/kvm`, Intel VT-x or AMD-V)
- CPU at x86-64-v3 or higher (Intel Haswell / AMD Zen 1 or newer); 4-level paging is enough (no LA57 needed)
- Rust stable (pinned in `rust-toolchain.toml`)
- QEMU built with the Luigi accelerator patch set

## License

Luigi is licensed under the **GNU General Public License v2.0 only** (`GPL-2.0-only`); see [LICENSE](LICENSE).
The QEMU accelerator patch is GPL-2.0-or-later, as QEMU requires. See [ADR-008](docs/decisions.md#adr-008-license-gpl-20).
