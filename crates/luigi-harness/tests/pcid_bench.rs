//! TLB and context-switch micro-benchmark comparing PCID-on vs PCID-off execution inside KVM.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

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
    let out_elf = out_dir.join("pcid_bench.elf");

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
        .arg(root.join("tests/baremetal/m4/pcid_bench.c"))
        .arg("-o")
        .arg(&out_elf)
        .status()
        .expect("failed to invoke clang");
    assert!(status.success(), "clang failed building pcid_bench.elf");
    out_elf
}

struct BenchResult {
    has_pcid: bool,
    wall: Duration,
    cntfrq: u64,
    workloads: Vec<(String, u64)>,
}

fn parse_uart(uart: &str) -> (u64, Vec<(String, u64)>) {
    let mut cntfrq = 0u64;
    let mut workloads = Vec::new();
    for line in uart.lines() {
        if let Some(rest) = line.strip_prefix("cntfrq=") {
            cntfrq = rest.trim().parse().unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("bench ")
            && let Some((name, ticks_s)) = rest.split_once(" ticks=")
            && let Ok(ticks) = ticks_s.trim().parse::<u64>()
        {
            workloads.push((name.to_string(), ticks));
        }
    }
    (cntfrq, workloads)
}

fn run_pass(bytes: &[u8], disable_pcid: bool) -> BenchResult {
    let image = elf::parse(bytes).expect("invalid ELF");
    let mut vm = Machine::new(MachineConfig {
        ram_base: RAM_BASE,
        ram_size: RAM_SIZE,
        max_insns: 64,
        optimize: true,
        max_regs: luigi_x86::ALLOCATABLE.len(),
        trap_brk_to_host: false,
        trap_hvc_to_host: true,
        disable_pcid,
        ..MachineConfig::default()
    })
    .expect("cannot create KVM machine");

    for seg in &image.segments {
        vm.write_ram(seg.vaddr, &seg.data);
    }
    vm.context_mut().pc = image.entry;

    let has_pcid = vm.has_pcid();
    let mut devices = HarnessDevices::new(false);
    let start = Instant::now();
    let stop = vm.run(&mut devices).expect("VM execution failed");
    let wall = start.elapsed();

    let uart = String::from_utf8_lossy(devices.uart.output()).into_owned();
    assert_eq!(stop, StopReason::Stop, "unexpected stop {stop:?}; UART:\n{uart}");
    assert_eq!(
        devices.exit_code,
        Some(0),
        "pcid_bench exited with {:?}; UART:\n{uart}",
        devices.exit_code
    );
    assert!(
        uart.contains("PCID_BENCH_PASS"),
        "pcid_bench missing `PCID_BENCH_PASS`; UART:\n{uart}"
    );

    let (cntfrq, workloads) = parse_uart(&uart);
    assert_eq!(workloads.len(), 3, "expected 3 workloads; UART:\n{uart}");
    assert!(cntfrq > 0, "missing cntfrq; UART:\n{uart}");

    BenchResult {
        has_pcid,
        wall,
        cntfrq,
        workloads,
    }
}

fn ticks_to_ms(ticks: u64, freq: u64) -> f64 {
    (ticks as f64) * 1000.0 / (freq as f64)
}

#[test]
#[ignore = "requires /dev/kvm and clang+lld"]
fn pcid_tlb_and_context_switch_bench() {
    let elf_path = build_bench_kernel();
    let bytes = std::fs::read(&elf_path).expect("cannot read pcid_bench.elf");

    let first = run_pass(&bytes, false);
    if first.has_pcid {
        let off = run_pass(&bytes, true);
        assert!(!off.has_pcid, "disable_pcid=true still reported has_pcid=true");

        println!("PCID benchmark comparison (host KVM accepted CR4.PCIDE):");
        println!(
            "{:<20} {:>12} {:>10} {:>12} {:>10} {:>10}",
            "workload", "on (ticks)", "on (ms)", "off (ticks)", "off (ms)", "overhead"
        );
        for ((name, on_ticks), (off_name, off_ticks)) in first.workloads.iter().zip(off.workloads.iter()) {
            assert_eq!(name, off_name);
            let on_ms = ticks_to_ms(*on_ticks, first.cntfrq);
            let off_ms = ticks_to_ms(*off_ticks, off.cntfrq);
            let overhead = ((*off_ticks as f64) / (*on_ticks as f64) - 1.0) * 100.0;
            println!(
                "{:<20} {:>12} {:>10.3} {:>12} {:>10.3} {:>+9.1}%",
                name, on_ticks, on_ms, off_ticks, off_ms, overhead
            );
        }
        println!(
            "wall time: on={:.3} ms, off={:.3} ms",
            first.wall.as_secs_f64() * 1000.0,
            off.wall.as_secs_f64() * 1000.0
        );
    } else {
        println!(
            "PCID benchmark (no-PCID only; this host does not support PCID — run on a \
             host with PCID to capture the PCID-on baseline):"
        );
        println!("{:<20} {:>12} {:>10}", "workload", "off (ticks)", "off (ms)");
        for (name, ticks) in &first.workloads {
            println!("{:<20} {:>12} {:>10.3}", name, ticks, ticks_to_ms(*ticks, first.cntfrq));
        }
        println!("wall time: off={:.3} ms", first.wall.as_secs_f64() * 1000.0);
    }
}
