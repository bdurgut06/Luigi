//! Translation pipeline, code cache, lookup tables, chaining, invalidation and fault metadata.
//!
//! In M2 this runs **hosted**: translated code executes in this process, on a flat 4 GiB guest memory
//! ([`FlatMemory`]) reached through `GS`. Later milestones run the same code inside the VM.

mod cache;
mod context;
mod memory;
mod perf;

use std::collections::HashMap;
use std::fmt;
use std::io;

use luigi_ir::ExceptionKind;
use luigi_x86::abi::{self, EMPTY_PC, LOOKUP_ENTRIES, LookupEntry, exit};
use luigi_x86::asm::{Alu, Asm, Mem, Reg, ShiftOp, Size};
use luigi_x86::{CodegenError, Config};

pub use cache::CodeCache;
pub use context::Context;
pub use memory::{FlatMemory, GUEST_SPACE};

#[derive(Clone, Debug)]
pub struct Options {
    pub codegen: Config,
    /// Most guest instructions per translated region.
    pub max_insns: usize,
    pub optimize: bool,
    /// Patch direct exits to jump straight to their target once it is translated.
    pub chain: bool,
    /// Fill the indirect-branch lookup table.
    pub lookup: bool,
    pub cache_size: usize,
    /// Translate code so that it can run at any page-aligned displacement, as `luigi-vmm` does for EL0.
    pub relocatable: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            relocatable: false,
            codegen: Config::default(),
            max_insns: 64,
            optimize: true,
            chain: true,
            lookup: true,
            cache_size: 64 << 20,
        }
    }
}

#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    Codegen {
        pc: u64,
        error: CodegenError,
    },
    /// One region does not fit in an empty code cache.
    CacheTooSmall,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "{e}"),
            Error::Codegen { pc, error } => write!(f, "translating {pc:#x}: {error}"),
            Error::CacheTooSmall => f.write_str("a region does not fit in the code cache"),
        }
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Error {
        Error::Io(e)
    }
}

/// Why translated code returned to the dispatcher.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Exit {
    /// An exception-generating instruction (or an undefined one) at `ctx.pc`.
    Exception { kind: ExceptionKind, imm: u32 },
    /// `ctx.pending` was set; `ctx.pc` is the next block to run.
    Pending,
    /// Only from [`Jit::run_once`]: the region ended with a direct branch to `ctx.pc`.
    Direct,
    /// Only from [`Jit::run_once`]: the region ended with an indirect branch to `ctx.pc`.
    Indirect,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Stats {
    pub translations: u64,
    pub host_bytes: u64,
    pub chained: u64,
    pub lookup_fills: u64,
    pub dispatches: u64,
    pub flushes: u64,
}

pub struct Jit {
    options: Options,
    cache: CodeCache,
    /// Size of the trampoline at the start of the cache; `flush` keeps it.
    fixed: usize,
    entry: u64,
    epilogue: u64,
    helper_trampoline: u64,
    blocks: HashMap<u64, u64>,
    lookup: Box<[LookupEntry]>,
    /// Bumped by every flush, so a chain site taken before one is not patched after it.
    generation: u64,
    perf: perf::PerfMap,
    pub stats: Stats,
}

/// Size of the entry trampoline's frame: the spill slots plus padding that keeps `rsp` 16-byte aligned after the
/// six pushes and the return address.
const FRAME: i32 = (abi::FRAME_SLOTS * 8 + 24) as i32;
const SAVED: [Reg; 6] = [Reg::RBX, Reg::RBP, Reg::R12, Reg::R13, Reg::R14, Reg::R15];

/// Rust helper dispatcher called by hosted translated code through `helper_trampoline`.
extern "sysv64" fn hosted_helper_rust(ctx: *mut Context, packed: u64, arg0: u64, arg1: u64) -> u64 {
    // SAFETY: `ctx` is the valid live `&mut Context` passed into `Jit::enter`.
    let ctx = unsafe { &mut *ctx };
    let mut flags = ctx.nzcv();
    let mut fp = luigi_helpers::FpState {
        vregs: &mut ctx.vregs,
        flags: &mut flags,
        fpcr: &mut ctx.fpcr,
        fpsr: &mut ctx.fpsr,
    };
    let id = (packed >> 32) as u16;
    let imm = packed as u32;
    let ret = luigi_helpers::exec_helper_raw(&mut fp, id, imm, arg0, arg1);
    ctx.set_nzcv(flags);
    ret
}

/// `entry(ctx: *mut Context, code: u64)`: saves callee-saved registers, sets up the frame and `r15`, and jumps
/// to `code`. Translated code returns by jumping to the epilogue, which returns from `entry`.
///
/// Also emits `helper_trampoline`, which saves caller-saved allocatable registers (`rsi, rdi, r8, r9, r10`),
/// forwards `(r15, rax, rcx, rdx)` to [`hosted_helper_rust`], restores them, and returns.
fn trampoline() -> (Vec<u8>, usize, usize) {
    let mut a = Asm::new();
    for r in SAVED {
        a.push(r);
    }
    a.alu_ri(Alu::Sub, Size::Q, Reg::RSP, FRAME);
    let saved_mxcsr = (abi::FRAME_SLOTS * 8) as i32;
    let fresh_mxcsr = saved_mxcsr + 4;
    a.stmxcsr(Mem::base(Reg::RSP, saved_mxcsr));
    a.store_imm(Size::D, Mem::base(Reg::RSP, fresh_mxcsr), 0x1F80);
    a.ldmxcsr(Mem::base(Reg::RSP, fresh_mxcsr));
    a.mov_rr(Size::Q, Reg::R15, Reg::RDI);
    a.jmp_indirect(Reg::RSI);
    a.align(16, 0);
    let epilogue = a.pos();
    // Translated code owns MXCSR until it exits: add its sticky exception flags to FPSR (IE -> IOC; ZE, OE, UE, PE ->
    // DZC, OFC, UFC, IXC).
    a.stmxcsr(Mem::base(Reg::RSP, fresh_mxcsr));
    a.load(Size::D, Reg::RAX, Mem::base(Reg::RSP, fresh_mxcsr));
    a.mov_rr(Size::D, Reg::RCX, Reg::RAX);
    a.alu_ri(Alu::And, Size::D, Reg::RCX, 1);
    a.shift_ri(ShiftOp::Shr, Size::D, Reg::RAX, 1);
    a.alu_ri(Alu::And, Size::D, Reg::RAX, 0x1E);
    a.alu_rr(Alu::Or, Size::D, Reg::RAX, Reg::RCX);
    let fpsr = Mem::base(Reg::R15, abi::ctx::FPSR);
    a.alu_rm(Alu::Or, Size::D, Reg::RAX, fpsr);
    a.store(Size::D, fpsr, Reg::RAX);
    a.ldmxcsr(Mem::base(Reg::RSP, saved_mxcsr));
    a.alu_ri(Alu::Add, Size::Q, Reg::RSP, FRAME);
    for r in SAVED.iter().rev() {
        a.pop(*r);
    }
    a.ret();
    a.align(16, 0);
    let helper = a.pos();
    // Entering via `call`: rsp % 16 == 8. Push 5 regs (40 bytes) -> rsp % 16 == 0 (aligned for SysV call).
    const HELPER_SAVED: [Reg; 5] = [Reg::RSI, Reg::RDI, Reg::R8, Reg::R9, Reg::R10];
    for r in HELPER_SAVED {
        a.push(r);
    }
    a.alu_ri(Alu::Sub, Size::Q, Reg::RSP, 16);
    a.stmxcsr(Mem::base(Reg::RSP, 0));
    a.store_imm(Size::D, Mem::base(Reg::RSP, 4), 0x1F80);
    a.ldmxcsr(Mem::base(Reg::RSP, 4));
    a.mov_rr(Size::Q, Reg::RDI, Reg::R15);
    a.mov_rr(Size::Q, Reg::RSI, Reg::RAX);
    a.mov_rr(Size::Q, Reg::R8, Reg::RCX);
    a.mov_rr(Size::Q, Reg::RCX, Reg::RDX);
    a.mov_rr(Size::Q, Reg::RDX, Reg::R8);
    a.mov_imm(Reg::R11, hosted_helper_rust as *const () as usize as u64, false);
    a.call_indirect(Reg::R11);
    a.ldmxcsr(Mem::base(Reg::RSP, 0));
    a.alu_ri(Alu::Add, Size::Q, Reg::RSP, 16);
    for r in HELPER_SAVED.iter().rev() {
        a.pop(*r);
    }
    a.ret();
    (a.finish().expect("no labels"), epilogue, helper)
}

impl Jit {
    pub fn new(options: Options) -> Result<Jit, Error> {
        let mut cache = CodeCache::new(options.cache_size)?;
        let (code, epilogue_off, helper_off) = trampoline();
        let entry = cache.alloc(&code).ok_or(Error::CacheTooSmall)?;
        Ok(Jit {
            options,
            fixed: cache.used(),
            cache,
            entry,
            epilogue: entry + epilogue_off as u64,
            helper_trampoline: entry + helper_off as u64,
            blocks: HashMap::new(),
            lookup: vec![LookupEntry { pc: EMPTY_PC, host: 0 }; LOOKUP_ENTRIES].into_boxed_slice(),
            generation: 0,
            perf: perf::PerfMap::from_env(),
            stats: Stats::default(),
        })
    }

    /// Bytes of the code cache in use.
    pub fn cache_used(&self) -> usize {
        self.cache.used()
    }

    pub fn options(&self) -> &Options {
        &self.options
    }

    /// Throws away every translation (for example after guest code changed).
    pub fn flush(&mut self) {
        self.cache.truncate(self.fixed);
        self.blocks.clear();
        self.lookup.fill(LookupEntry { pc: EMPTY_PC, host: 0 });
        self.perf.reset();
        self.generation += 1;
        self.stats.flushes += 1;
    }

    /// The host address of the translation of `pc`, translating it first if needed.
    pub fn translate(&mut self, pc: u64, mem: &FlatMemory) -> Result<u64, Error> {
        if let Some(&host) = self.blocks.get(&pc) {
            return Ok(host);
        }
        let fetch = &mut |a| mem.fetch(a);
        let mut region = if self.options.relocatable {
            luigi_a64::lift_block_relocatable(pc, self.options.max_insns, Default::default(), fetch)
        } else {
            luigi_a64::lift_block(pc, self.options.max_insns, fetch)
        };
        if self.options.optimize {
            luigi_opt::optimize(&mut region);
        }
        let compiled =
            luigi_x86::compile(&region, &self.options.codegen).map_err(|error| Error::Codegen { pc, error })?;
        let host = match self.cache.alloc(&compiled.code) {
            Some(h) => h,
            None => {
                self.flush();
                self.cache.alloc(&compiled.code).ok_or(Error::CacheTooSmall)?
            }
        };
        self.blocks.insert(pc, host);
        self.perf.record(host, compiled.code.len() as u64, pc);
        self.stats.translations += 1;
        self.stats.host_bytes += compiled.code.len() as u64;
        Ok(host)
    }

    /// Runs the code at `host` until it exits, and decodes the exit.
    fn enter(&mut self, ctx: &mut Context, host: u64, mem: &FlatMemory) -> Result<RawExit, Error> {
        mem.install_gs()?;
        ctx.lookup = self.lookup.as_ptr() as u64;
        ctx.epilogue = self.epilogue;
        ctx.helper_fn = self.helper_trampoline;
        ctx.exit_reason = 0;
        ctx.pc_page = ctx.pc & !0xFFF;
        self.stats.dispatches += 1;
        // SAFETY: `entry` is the trampoline built in `new`, with the C calling convention of
        // `extern "sysv64" fn(*mut Context, u64)`. `host` is a translation in the cache (or the trampoline's
        // own epilogue), generated against the context layout that `Context` mirrors, with GS pointing at
        // `mem`. Translated code only touches the context, its own stack frame and guest memory, and returns
        // through the epilogue with every callee-saved register restored.
        unsafe {
            let entry: extern "sysv64" fn(*mut Context, u64) = std::mem::transmute(self.entry as usize);
            entry(ctx, host);
        }
        let reason = ctx.exit_reason;
        Ok(match reason & 0xff {
            exit::CHAIN => RawExit::Chain { site: ctx.chain_site },
            exit::INDIRECT => RawExit::Indirect,
            exit::EXCEPTION => {
                let kind = ExceptionKind::ALL[(reason >> 8 & 0xff) as usize];
                RawExit::Exception(kind, ctx.exit_imm)
            }
            exit::PENDING => RawExit::Pending,
            _ => panic!("translated code exited with reason {reason:#x} at pc {:#x}", ctx.pc),
        })
    }

    /// Translates and runs one region at `ctx.pc`, without chaining or lookup.
    pub fn run_once(&mut self, ctx: &mut Context, mem: &FlatMemory) -> Result<Exit, Error> {
        let host = self.translate(ctx.pc, mem)?;
        Ok(match self.enter(ctx, host, mem)? {
            RawExit::Chain { .. } => Exit::Direct,
            RawExit::Indirect => Exit::Indirect,
            RawExit::Exception(kind, imm) => Exit::Exception { kind, imm },
            RawExit::Pending => Exit::Pending,
        })
    }

    /// Runs from `ctx.pc` until an exception or a stop request. Direct exits are chained and indirect targets
    /// are entered into the lookup table as they are met, so after warm-up the dispatcher is rarely visited.
    pub fn run(&mut self, ctx: &mut Context, mem: &FlatMemory) -> Result<Exit, Error> {
        let mut host = self.translate(ctx.pc, mem)?;
        loop {
            let generation = self.generation;
            match self.enter(ctx, host, mem)? {
                RawExit::Chain { site } => {
                    host = self.translate(ctx.pc, mem)?;
                    if self.options.chain && self.generation == generation && self.cache.contains(site) {
                        self.cache.patch_rel32(site, host);
                        self.stats.chained += 1;
                    }
                }
                RawExit::Indirect => {
                    host = self.translate(ctx.pc, mem)?;
                    if self.options.lookup {
                        self.lookup[(ctx.pc >> 2) as usize & (LOOKUP_ENTRIES - 1)] = LookupEntry { pc: ctx.pc, host };
                        self.stats.lookup_fills += 1;
                    }
                }
                RawExit::Exception(kind, imm) => return Ok(Exit::Exception { kind, imm }),
                RawExit::Pending => return Ok(Exit::Pending),
            }
        }
    }
}

enum RawExit {
    Chain { site: u64 },
    Indirect,
    Exception(ExceptionKind, u32),
    Pending,
}
