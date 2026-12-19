//! Standalone runner for bare-metal arm64 test images without QEMU.
//!
//! In M2 it runs images **hosted**: translated code executes in this process on flat memory, and the image talks
//! to the harness through `HVC #0` (see `tests/baremetal/common/luigi_hosted.h`). The minimal UART, timer and GIC
//! models for running inside the VM come with M4.

mod elf;

use std::io::Write;
use std::process::ExitCode;
use std::time::Instant;

use luigi_ir::interp::{self, Exit as IExit};
use luigi_ir::{ExceptionKind, GuestState};
use luigi_jit::{Context, Exit, FlatMemory, GUEST_SPACE, Jit, Options};

const USAGE: &str = "\
usage: luigi-harness run [options] IMAGE.elf

options:
  --interp         run on the IR interpreter instead of the JIT
  --no-opt         do not optimize the IR
  --no-chain       do not chain blocks or fill the lookup table
  --max-insns N    guest instructions per region (default 64)
  --regs N         allocatable host registers (1-10, default 10)
  --stats          print JIT statistics to stderr at exit";

const HVC_EXIT: u64 = 0;
const HVC_PUTCHAR: u64 = 1;
const HVC_TIME_NS: u64 = 2;

struct Args {
    image: String,
    interp: bool,
    stats: bool,
    options: Options,
}

fn parse_args() -> Result<Args, String> {
    let mut args = std::env::args().skip(1);
    if args.next().as_deref() != Some("run") {
        return Err(USAGE.into());
    }
    let mut out = Args {
        image: String::new(),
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

/// What the guest asked for with `HVC #0`.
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

fn run() -> Result<u64, String> {
    let args = parse_args()?;
    let bytes = std::fs::read(&args.image).map_err(|e| format!("{}: {e}", args.image))?;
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
