//! EL0 low-VA vs PIE-VA data access micro-benchmark inside KVM.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use luigi_harness::devices::HarnessDevices;
use luigi_harness::elf;
use luigi_vmm::{Machine, MachineConfig, StopReason};

const RAM_BASE: u64 = 0x4000_0000;
const RAM_SIZE: usize = 64 << 20;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn build_bench_kernel() -> PathBuf {
    let root = workspace_root();
    let out_dir = root.join("target/luigi/m4-tests");
    std::fs::create_dir_all(&out_dir).expect("cannot create m4 test dir");
    let out_elf = out_dir.join("el0_access_bench.elf");

    let status = Command::new("clang")
        .args([
            "--target=aarch64-none-elf",
            "-march=armv8.1-a",
            "-mgeneral-regs-only",
            "-ffreestanding",
            "-fno-builtin",
            "-nostdlib",
            "-static",
            "-fno-pic",
            "-fno-stack-protector",
            "-O2",
            "-fuse-ld=lld",
            "-I",
        ])
        .arg(root.join("tests/baremetal/m4"))
        .arg("-T")
        .arg(root.join("tests/baremetal/common/link.ld"))
        .arg(root.join("tests/baremetal/common/crt0.S"))
        .arg(root.join("tests/baremetal/m4/vectors.S"))
        .arg(root.join("tests/baremetal/m4/el0_access_bench.c"))
        .arg("-o")
        .arg(&out_elf)
        .status()
        .expect("failed to invoke clang");
    assert!(status.success(), "clang failed building el0_access_bench.elf");
    out_elf
}

struct Workload {
    name: String,
    ticks: u64,
    accesses: u64,
}

fn parse_uart(uart: &str) -> (u64, Vec<Workload>) {
    let mut cntfrq = 0u64;
    let mut workloads = Vec::new();
    for line in uart.lines() {
        if let Some(rest) = line.strip_prefix("cntfrq=") {
            cntfrq = rest.trim().parse().unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("bench ")
            && let Some((name, rest)) = rest.split_once(" ticks=")
            && let Some((ticks_s, accesses_s)) = rest.split_once(" accesses=")
            && let Ok(ticks) = ticks_s.trim().parse::<u64>()
            && let Ok(accesses) = accesses_s.trim().parse::<u64>()
        {
            workloads.push(Workload {
                name: name.to_string(),
                ticks,
                accesses,
            });
        }
    }
    (cntfrq, workloads)
}

#[test]
#[ignore = "requires /dev/kvm and clang+lld"]
fn el0_low_vs_pie_access_bench() {
    let elf_path = build_bench_kernel();
    let bytes = std::fs::read(&elf_path).expect("cannot read el0_access_bench.elf");
    let image = elf::parse(&bytes).expect("invalid ELF");

    let mut vm = Machine::new(MachineConfig {
        ram_base: RAM_BASE,
        ram_size: RAM_SIZE,
        max_insns: 64,
        optimize: true,
        max_regs: luigi_x86::ALLOCATABLE.len(),
        trap_brk_to_host: false,
        trap_hvc_to_host: true,
        ..MachineConfig::default()
    })
    .expect("cannot create KVM machine");

    for seg in &image.segments {
        vm.write_ram(seg.vaddr, &seg.data);
    }
    vm.context_mut().pc = image.entry;

    let mut devices = HarnessDevices::new(false);
    let start = Instant::now();
    let stop = vm.run(&mut devices).expect("VM execution failed");
    let wall = start.elapsed();

    let uart = String::from_utf8_lossy(devices.uart.output()).into_owned();
    assert_eq!(stop, StopReason::Stop, "unexpected stop {stop:?}; UART:\n{uart}");
    assert_eq!(
        devices.exit_code,
        Some(0),
        "el0_access_bench exited with {:?}; UART:\n{uart}",
        devices.exit_code
    );
    assert!(
        uart.contains("EL0_ACCESS_BENCH_PASS"),
        "el0_access_bench missing `EL0_ACCESS_BENCH_PASS`; UART:\n{uart}"
    );

    let (cntfrq, workloads) = parse_uart(&uart);
    assert!(cntfrq > 0, "missing cntfrq; UART:\n{uart}");
    assert_eq!(workloads.len(), 2, "expected 2 workloads; UART:\n{uart}");
    assert!(
        workloads.iter().any(|w| w.name == "el0_low") && workloads.iter().any(|w| w.name == "el0_pie"),
        "missing workload names; UART:\n{uart}"
    );

    println!(
        "EL0 access benchmark (cntfrq={cntfrq} Hz, wall={:.3} ms):",
        wall.as_secs_f64() * 1000.0
    );
    println!(
        "{:<10} {:>14} {:>10} {:>12} {:>12}",
        "workload", "ticks", "ms", "accesses", "ns/access"
    );
    for w in &workloads {
        assert!(w.accesses > 0, "zero accesses for {}", w.name);
        let ms = w.ticks as f64 * 1000.0 / cntfrq as f64;
        let ns_per_access = w.ticks as f64 * 1e9 / (cntfrq as f64 * w.accesses as f64);
        println!(
            "{:<10} {:>14} {:>10.3} {:>12} {:>12.3}",
            w.name, w.ticks, ms, w.accesses, ns_per_access
        );
    }
}
