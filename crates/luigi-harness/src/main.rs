//! Standalone runner for bare-metal arm64 test images without QEMU.
//!
//! Supports both hosted mode (M2, in-process flat memory) and KVM mode (M3/M4, full EL0/EL1 + MMU +
//! PL011 UART + GIC stub + PSCI + optional FDT for raw `.flat` images such as `kvm-unit-tests`).

use std::io::Write;
use std::process::ExitCode;
use std::time::Instant;

use luigi_harness::devices::{HVC_EXIT, HVC_PUTCHAR, HVC_TIME_NS, HarnessDevices};
use luigi_harness::{elf, fdt};
use luigi_ir::interp::{self, Exit as IExit};
use luigi_ir::{ExceptionKind, GuestState};
use luigi_jit::{Context, Exit, FlatMemory, GUEST_SPACE, Jit, Options};
use luigi_vmm::{Machine, MachineConfig, StopReason};

const USAGE: &str = "\
usage: luigi-harness run [options] IMAGE

options:
  --kvm            run inside KVM using luigi-vmm + PL011/GIC/PSCI devices
  --raw            load IMAGE as a raw binary instead of ELF (places a minimal FDT in x0)
  --load-addr HEX  load address for --raw (default 0x40000000)
  --ram-mb N       guest RAM size in MiB for --kvm (default 256)
  --trace          dump stub trace events to stderr on exit (--kvm)
  --interp         run on the IR interpreter instead of the JIT (hosted)
  --no-opt         do not optimize the IR
  --no-chain       do not chain blocks or fill the lookup table (hosted)
  --max-insns N    guest instructions per region (default 64)
  --regs N         allocatable host registers (1-10, default 10)
  --stats          print JIT statistics to stderr at exit";

struct Args {
    image: String,
    kvm: bool,
    raw: bool,
    load_addr: u64,
    ram_mb: usize,
    trace: bool,
    interp: bool,
    stats: bool,
    options: Options,
}

fn parse_u64_hex(s: &str) -> Result<u64, String> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|_| format!("bad hex address `{s}`"))
    } else {
        s.parse::<u64>().map_err(|_| format!("bad address `{s}`"))
    }
}

fn parse_args() -> Result<Args, String> {
    let mut args = std::env::args().skip(1);
    if args.next().as_deref() != Some("run") {
        return Err(USAGE.into());
    }
    let mut out = Args {
        image: String::new(),
        kvm: false,
        raw: false,
        load_addr: 0x4000_0000,
        ram_mb: 256,
        trace: false,
        interp: false,
        stats: false,
        options: Options::default(),
    };
    while let Some(a) = args.next() {
        let mut number = |name: &str| -> Result<usize, String> {
            args.next()
                .and_then(|v| v.parse().ok())
                .ok_or(format!("{name} needs a number"))
        };
        match a.as_str() {
            "--kvm" => out.kvm = true,
            "--raw" => out.raw = true,
            "--load-addr" => {
                let s = args.next().ok_or("--load-addr needs an address")?;
                out.load_addr = parse_u64_hex(&s)?;
            }
            "--ram-mb" => out.ram_mb = number("--ram-mb")?.max(16),
            "--trace" => out.trace = true,
            "--interp" => out.interp = true,
            "--no-opt" => out.options.optimize = false,
            "--no-chain" => {
                out.options.chain = false;
                out.options.lookup = false;
            }
            "--max-insns" => out.options.max_insns = number("--max-insns")?.max(1),
            "--regs" => out.options.codegen.max_regs = number("--regs")?.clamp(1, luigi_x86::ALLOCATABLE.len()),
            "--stats" => out.stats = true,
            "-h" | "--help" => return Err(USAGE.into()),
            _ if a.starts_with('-') => return Err(format!("unknown option {a}\n{USAGE}")),
            _ if out.image.is_empty() => out.image = a,
            _ => return Err(USAGE.into()),
        }
    }
    if out.image.is_empty() {
        return Err(USAGE.into());
    }
    Ok(out)
}

/// What the guest asked for with `HVC #0` (hosted mode).
enum Call {
    Continue,
    Exit(u64),
}

struct Host {
    start: Instant,
    stdout: std::io::StdoutLock<'static>,
}

impl Host {
    fn hvc(&mut self, regs: &mut [u64; 32]) -> Call {
        match regs[0] {
            HVC_EXIT => return Call::Exit(regs[1]),
            HVC_PUTCHAR => {
                let _ = self.stdout.write_all(&[regs[1] as u8]);
                if regs[1] == u64::from(b'\n') {
                    let _ = self.stdout.flush();
                }
            }
            HVC_TIME_NS => regs[0] = self.start.elapsed().as_nanos() as u64,
            other => eprintln!("luigi-harness: unknown HVC call {other}"),
        }
        Call::Continue
    }
}

fn describe(kind: ExceptionKind, pc: u64, imm: u32, mem: &FlatMemory) -> String {
    let word = mem.fetch(pc).map_or("????????".to_string(), |w| format!("{w:08x}"));
    format!(
        "{kind} (imm {imm:#x}) at pc {pc:#x}, instruction {word}: {:?}",
        mem.fetch(pc).map(luigi_a64::decode)
    )
}

fn run_kvm(args: Args, bytes: &[u8]) -> Result<u64, String> {
    let ram_base = 0x4000_0000u64;
    let ram_size = args.ram_mb << 20;
    let mut vm = Machine::new(MachineConfig {
        ram_base,
        ram_size,
        max_insns: args.options.max_insns,
        optimize: args.options.optimize,
        max_regs: args.options.codegen.max_regs,
        trap_brk_to_host: false,
        trap_hvc_to_host: true,
        ..MachineConfig::default()
    })
    .map_err(|e| format!("KVM init failed: {e}"))?;

    let entry = if args.raw {
        let end = args
            .load_addr
            .checked_add(bytes.len() as u64)
            .ok_or("raw image overflow")?;
        if args.load_addr < ram_base || end > ram_base + ram_size as u64 {
            return Err("raw image outside guest RAM".into());
        }
        vm.write_ram(args.load_addr, bytes);
        // Place minimal FDT at the top 1 MiB of guest RAM and pass its PA in x0.
        let dtb = fdt::build_minimal_fdt(ram_base, ram_size as u64);
        let dtb_pa = (ram_base + ram_size as u64 - (1 << 20)).min(ram_base + ram_size as u64 - dtb.len() as u64);
        vm.write_ram(dtb_pa, &dtb);
        vm.context_mut().regs[0] = dtb_pa;
        args.load_addr
    } else {
        let image = elf::parse(bytes).map_err(|e| format!("{}: {e}", args.image))?;
        for seg in &image.segments {
            let end = seg.vaddr.checked_add(seg.memsz).ok_or("segment overflow")?;
            if seg.vaddr < ram_base || end > ram_base + ram_size as u64 {
                return Err(format!("segment at {:#x} outside guest RAM", seg.vaddr));
            }
            vm.write_ram(seg.vaddr, &seg.data);
        }
        image.entry
    };
    vm.context_mut().pc = entry;

    let mut devices = HarnessDevices::new(true);
    let stop = vm.run(&mut devices).map_err(|e| e.to_string())?;
    if args.trace {
        for ev in vm.drain_trace() {
            eprintln!(
                "trace tsc={} kind={} extra={:#x} a={:#x} b={:#x}",
                ev.tsc, ev.kind, ev.extra, ev.a, ev.b
            );
        }
    }
    if args.stats {
        let s = vm.jit_stats();
        eprintln!(
            "luigi-harness (kvm): translations={} host_bytes={} invalidations={} stop={stop:?}",
            s.translations, s.host_bytes, s.invalidations
        );
    }
    Ok(devices.exit_code.unwrap_or(match stop {
        StopReason::Stop => 0,
        _ => 1,
    }))
}

fn run() -> Result<u64, String> {
    let args = parse_args()?;
    let bytes = std::fs::read(&args.image).map_err(|e| format!("{}: {e}", args.image))?;
    if args.kvm {
        return run_kvm(args, &bytes);
    }

    let image = elf::parse(&bytes).map_err(|e| format!("{}: {e}", args.image))?;
    let mem = FlatMemory::new().map_err(|e| format!("cannot reserve guest memory: {e}"))?;
    for seg in &image.segments {
        if seg.vaddr.checked_add(seg.memsz).is_none_or(|end| end > GUEST_SPACE) {
            return Err(format!(
                "segment at {:#x} is outside the 4 GiB hosted address space",
                seg.vaddr
            ));
        }
        mem.write_bytes(seg.vaddr, &seg.data);
    }
    let mut host = Host {
        start: Instant::now(),
        stdout: std::io::stdout().lock(),
    };

    if args.interp {
        let mut state = GuestState {
            pc: image.entry,
            ..GuestState::default()
        };
        loop {
            let region = luigi_a64::lift_block(state.pc, args.options.max_insns, &mut |pc| mem.fetch(pc));
            match interp::run(&region, &mut state, &mut &mem) {
                IExit::Jump { .. } => {}
                IExit::Exception {
                    kind: ExceptionKind::Hvc,
                    imm: 0,
                } => {
                    if let Call::Exit(status) = host.hvc(&mut state.regs) {
                        return Ok(status);
                    }
                    state.pc += 4;
                }
                IExit::Exception { kind, imm } => return Err(describe(kind, state.pc, imm, &mem)),
                IExit::Fault(f) => return Err(format!("fault {f:?} near pc {:#x}", state.pc)),
            }
        }
    }

    let mut jit = Jit::new(args.options).map_err(|e| e.to_string())?;
    let mut ctx = Context::new();
    ctx.pc = image.entry;
    let status = loop {
        match jit.run(&mut ctx, &mem).map_err(|e| e.to_string())? {
            Exit::Exception {
                kind: ExceptionKind::Hvc,
                imm: 0,
            } => {
                if let Call::Exit(status) = host.hvc(&mut ctx.regs) {
                    break status;
                }
                ctx.pc += 4;
            }
            Exit::Exception { kind, imm } => return Err(describe(kind, ctx.pc, imm, &mem)),
            Exit::Pending => ctx.clear_stop(),
            Exit::Direct | Exit::Indirect => unreachable!("only from run_once"),
        }
    };
    if args.stats {
        eprintln!("luigi-harness: {:?}, code cache {} bytes", jit.stats, jit.cache_used());
    }
    Ok(status)
}

fn main() -> ExitCode {
    match run() {
        Ok(status) => {
            let _ = std::io::stdout().flush();
            ExitCode::from(status.min(255) as u8)
        }
        Err(e) => {
            let _ = std::io::stdout().flush();
            eprintln!("luigi-harness: {e}");
            ExitCode::from(125)
        }
    }
}
