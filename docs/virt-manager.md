# libvirt and virt-manager

Luigi runs as QEMU's accelerator behind libvirt's stock **`qemu` (TCG) domain type** (phase 1). The
Luigi-patched `qemu-system-aarch64` replaces a requested `tcg` accelerator with `luigi` when
`LUIGI_REPLACE_TCG=1` is set; libvirt passes that variable through `<qemu:env>`. libvirt still
believes the domain is TCG and marks it tainted, which is expected.

Use **`qemu:///session`**. It runs QEMU as you, so it needs neither root nor cgroup device ACLs,
AppArmor/SELinux confinement, or access to files as the `libvirt-qemu` user.

## Build

```sh
cargo xtask build          # builds libluigi.a and the stub
cargo xtask qemu           # builds target/qemu-build/qemu-system-aarch64 (needs target/qemu-src)
```

`target/qemu-build/qemu-system-aarch64` links `libluigi.a` statically. Cargo also builds `libluigi.so`, which QEMU
does not use.
It must be built with `CONFIG_LUIGI` (from `qemu/patches/0001-accel-luigi.patch`). The build has VNC but
not SPICE, so a domain needs `<graphics type='vnc'>`.

The user running `virsh`/`virt-manager` needs read/write access to `/dev/kvm`
(usually membership in the `kvm` group). Check with `test -r /dev/kvm -a -w /dev/kvm`.

## One-command define

```sh
cargo xtask libvirt xml --name alpine --iso /path/to/alpine-virt-3.21.10-aarch64.iso \
    --disk ~/VMs/alpine.qcow2 --memory 2048 --smp 2
cargo xtask libvirt define --name alpine --iso /path/to/alpine-virt-3.21.10-aarch64.iso \
    --disk ~/VMs/alpine.qcow2 --memory 2048 --smp 2
```

`define` refuses to overwrite an existing domain name, writes
`target/libvirt/<name>.xml`, and defines it on `qemu:///session`. If `--disk` is omitted it uses
`target/libvirt/<name>.qcow2` and creates a 20 GiB sparse qcow2 with `qemu-img` if missing.
The XML uses the absolute path of the built QEMU, EDK2 via
`<loader readonly='yes' type='pflash' format='raw'>` and
`<nvram template='...' format='raw'>`, `<features><acpi/><gic version='3'/></features>`,
`<cpu mode='maximum'/>` (the only model Luigi accepts is QEMU's `max`), virtio disk, user-mode
virtio net, virtio-rng, virtio-gpu, a pl011 serial console, the QEMU guest-agent channel, and:

```xml
<qemu:commandline>
  <qemu:env name='LUIGI_REPLACE_TCG' value='1'/>
</qemu:commandline>
```

(along with `xmlns:qemu='http://libvirt.org/schemas/domain/qemu/1.0'` on `<domain>`, and
`LUIGI_CACHE_DIR`, [below](#translation-cache)).

Firmware comes from `target/firmware/` (`edk2-aarch64-code.fd` and the `edk2-arm-vars.fd` template,
unpacked from `target/qemu-src/pc-bios`).

Then open it in virt-manager:

```sh
virt-manager --connect qemu:///session
```

Start the domain. The window shows the VNC display; **View → Text Consoles** has the serial console.

## Translation cache

Luigi keeps translations across runs ([translator §9.1](translator.md#91-persistent-translation-cache)), which shortens
later boots. libvirt gives each domain its own `XDG_CACHE_HOME` and deletes it when the domain stops, so Luigi uses no
default cache there: name a directory in the domain XML.

```xml
<qemu:commandline>
  <qemu:env name='LUIGI_REPLACE_TCG' value='1'/>
  <qemu:env name='LUIGI_CACHE_DIR' value='/home/you/.cache/luigi'/>
</qemu:commandline>
```

`cargo xtask libvirt xml` and `define` write your cache directory there (or the value of `LUIGI_CACHE_DIR`; `off`
disables it); `libvirt test` writes `off`. The cache is saved when QEMU exits, including `virsh shutdown` and
`virsh destroy` (which sends `SIGTERM` first), not when it is killed with `SIGKILL`.

With **`qemu:///system`** there is no cache unless you set one up, and `xtask` does not. The directory must belong to
the QEMU user (`libvirt-qemu` or `qemu`) with mode `0700`, and AppArmor or SELinux must let QEMU write to it; neither
is tested. Do **not** share one directory between system domains that must be isolated from each other: its content is
executed inside the VMs, so a compromised QEMU could write code that another VM runs. SELinux's per-domain categories
(sVirt) also keep one domain from reading files that another wrote. Use one directory per domain.

## virt-manager wizard + XML editing

Enable **Preferences → General → Enable XML editing**. Create an aarch64 VM with the wizard:

- Connection: `QEMU/KVM user session` (`qemu:///session`)
- Architecture: `aarch64`, machine `virt`
- Firmware: UEFI (`edk2-aarch64`), or edit `<os>` as below
- Virtualization type: `QEMU TCG` (not KVM)

Before first start, edit the domain XML:

1. Set `<emulator>` to the absolute path of
   `target/qemu-build/qemu-system-aarch64`.
2. Ensure `<features>` contains `<acpi/>` and `<gic version='3'/>` (not `2` or `host`).
3. Use `<cpu mode='maximum'/>` or `<cpu mode='custom'><model>max</model></cpu>`.
4. Add `xmlns:qemu='http://libvirt.org/schemas/domain/qemu/1.0'` to `<domain>` and the
   `<qemu:commandline>`/`<qemu:env>` block shown above.
5. The build has no SPICE: change `<graphics type='spice'>` to `<graphics type='vnc'/>` and remove `<channel type='spicevmc'>`,
   `<redirdev>` and `<audio type='spice'>`. Keep the serial and console devices.

`cargo xtask libvirt xml --name myvm --disk ...` prints a complete starting XML to compare with.

## Installing guests

Attach an ISO with `--iso` (or virt-manager's CD-ROM device); the generated XML boots CD-ROM first.
- **Alpine**: the virt ISO boots to `login:` on the serial console (`root`, no password); run
  `setup-alpine` to install to `/dev/vda`, or run `cargo xtask libvirt test --iso PATH`.
- **Debian**: arm64 netinst ISO boots through EDK2; use the VNC display or the serial console.
- **Fedora**: aarch64 install ISO via EDK2; the graphical installer runs on the VNC display.

## Test domain

`cargo xtask libvirt test [--name BASE] [--iso PATH] [--disk PATH] [--memory MIB] [--smp N]`
generates a unique name (`BASE-test-<pid>-<millis>`), refuses if that name exists, defines and
starts it with the Alpine ISO (default `target/alpine/alpine-virt-3.21.10-aarch64.iso`), waits for
`login:` on the serial file `target/libvirt/test-<name>.serial.log`, checks
`virsh qemu-monitor-command --domain NAME --hmp "info accelerators"` contains `[luigi]`, then
destroys and `undefine --nvram`s **only** that generated name. It never touches other domains.

## Troubleshooting

- **Guest runs on TCG (slow)**: check `virsh dumpxml --inactive NAME | grep LUIGI_REPLACE_TCG`
  and `virsh qemu-monitor-command --domain NAME --hmp "info accelerators"` (must show `[luigi]`,
  not `[tcg]`). The QEMU log is `~/.cache/libvirt/qemu/log/NAME.log`; it should contain
  `LUIGI_REPLACE_TCG=1: replacing accelerator 'tcg' with 'luigi'`. `virsh domxml-to-native`
  always shows `-accel tcg`, because QEMU does the replacement. Also confirm that `<emulator>` is the patched binary.
- **KVM I/O error / Permission denied**: `/dev/kvm` must be read-write for the QEMU user. For
  session domains that is your user (`kvm` group). For system domains the `libvirt-qemu` user needs
  it and `/dev/kvm` must be in `/etc/libvirt/qemu.conf` `cgroup_device_acl`; AppArmor (`virt-aa-helper`
  template) and SELinux must allow the custom QEMU binary, firmware paths and `/dev/kvm`.
- **`does not support GICv2 emulation` / boot hangs with no console**: Luigi needs GICv3. Set
  `<features><gic version='3'/></features>`; QEMU rejects `gic-version=2` for Luigi.
- **system vs session**: with `qemu:///system`, QEMU runs as `libvirt-qemu`, subject to cgroup device
  ACLs, AppArmor/SELinux, and path permissions. `qemu:///session` avoids all of these for a
  single-user workstation.
- **File permission errors with system libvirt**: the `libvirt-qemu` user cannot traverse a `0700`
  home directory or read images/firmware under it. Use `qemu:///session`, or put disks/firmware in
  a world-traversable directory such as `/var/lib/libvirt/images`.
- **No graphical window**: the build has no SPICE; use `<graphics type='vnc'/>`.
