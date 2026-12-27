//! Code generation: Luigi IR region → x86-64 machine code (tier v3: BMI1/BMI2/LZCNT).
//!
//! Three steps:
//!
//! 1. **Selection** ([`Selection`]) decides how each value is produced: as an immediate, folded into its single
//!    user (address arithmetic → `[base + index*scale + disp]`; a condition → `jcc`/`cmovcc` at its branch or
//!    select), as x86 EFLAGS only (a flags producer whose consumers are all `set_flags`/`cond` right behind it),
//!    or in a register.
//! 2. **Register allocation**: linear scan over the region in reverse postorder. Regions are acyclic and values
//!    dominate their uses, so one location per value for its whole interval is enough. When registers run out,
//!    the interval that ends last goes to a spill slot.
//! 3. **Emission**, one instruction at a time, with the scratch registers from [`crate::abi`].
//!
//! Registers holding a value narrower than 64 bits keep it zero-extended.

use luigi_ir::{
    AlignCheck, AtomicOp, BinaryOp, Block, Cond, ExceptionKind, ExtOp, FenceKind, GuestReg, Inst, IntCC, Ordering,
    Region, Type, UnaryOp, Value, mask,
};

use luigi_helpers::recovery::{self, FlagsOp, Source};

use crate::abi::{self, PACKED_FLAGS, PACKED_N, PACKED_NOT_C, PACKED_Z, ctx, exit, pack_nzcv};
use crate::asm::{Alu, Asm, Cc, Label, Mem, Reg, Rm, ShiftOp, ShiftX, Size, SseImm, Unary, Xmm};

mod deferred;
mod fp;
mod simd;

use deferred::{Deferred, SideExit, What};

/// Software interrupt vector emitted by `LDTR`/`STTR` inline soft-TLB misses (ring-0 only, `DPL=0`).
pub const SOFT_TLB_INT: u8 = 0x80;
/// Software interrupt vector emitted by the EL0 helper trampoline (ring-3 callable, `DPL=3`).
pub const HELPER_INT: u8 = 0x81;
/// Reserved spill slots used as internal codegen scratch for atomics (never allocated to SSA values).
const SCRATCH_SLOT_FENCE: u32 = (abi::FRAME_SLOTS - 4) as u32;
const SCRATCH_SLOT_RBX: u32 = (abi::FRAME_SLOTS - 3) as u32;
pub const SCRATCH_SLOT_VA: u32 = (abi::FRAME_SLOTS - 2) as u32;
const SCRATCH_SLOT_VAL: u32 = (abi::FRAME_SLOTS - 1) as u32;

/// Guest memory addressing mode.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MemMode {
    /// Hosted mode (M2): guest addresses truncated to 32 bits inside a 4 GiB reservation.
    Hosted32,
    /// KVM with MMU disabled: 64-bit `gs:[ea]` with fault recovery metadata.
    Flat64,
    /// KVM EL1 with MMU enabled (TTBR1 view): reserves `r14` for `KERNEL_GS_BASE`, emits `[base + r14 + disp]`,
    /// inline soft-TLB for `LDTR`/`STTR`.
    KernelView,
    /// KVM EL0 with MMU enabled (TTBR0 view), any address: emits mask + `btc 47` + `- 2^47`, with
    /// `GS.base = WINDOW_SIZE`. Reserves `r14` like [`MemMode::UserDirect`], because blocks of both kinds can be linked.
    UserView { tbi: bool },
    /// The same view for processes that only use untagged addresses with bit 47 set, which is what Linux gives to
    /// position-independent programs: `gs:[base + r14 + disp]` with `r14 = USER_HIGH_BASE`. Everything else takes the
    /// `#GP` slow path.
    UserDirect,
}

/// Host CPU features that change the generated code. The rest of x86-64-v3 is used without asking, so
/// [`HostFeatures::detect_checked`] refuses a host that lacks any of it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HostFeatures {
    pub avx2: bool,
    /// `pext` and `pdep` take a few cycles. Zen 1 and Zen 2 have them too, but in slow microcode.
    pub fast_pext: bool,
    /// The x86-64-v4 tier is selected and the host supports AVX-512 F/BW/DQ/VL/CD with its XCR0 state.
    pub avx512: bool,
    pub gfni: bool,
    pub vaes: bool,
    pub vpclmulqdq: bool,
    pub avx512_vbmi: bool,
    pub avx512_bitalg: bool,
    pub aes: bool,
    pub pclmulqdq: bool,
    pub sha: bool,
}

/// The tier forced by `LUIGI_HOST_TIER`, read once for the process: `Some(true)` is v4, `Some(false)` is v3.
fn forced_v4() -> Result<Option<bool>, String> {
    static TIER: std::sync::OnceLock<Result<Option<bool>, String>> = std::sync::OnceLock::new();
    TIER.get_or_init(|| match std::env::var("LUIGI_HOST_TIER") {
        Ok(v) if v.eq_ignore_ascii_case("v4") => Ok(Some(true)),
        Ok(v) if v.eq_ignore_ascii_case("v3") => Ok(Some(false)),
        Ok(v) if v.is_empty() => Ok(None),
        Ok(v) => Err(format!("unknown LUIGI_HOST_TIER={v:?}: expected v3 or v4")),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(e) => Err(format!("LUIGI_HOST_TIER is not valid Unicode: {e}")),
    })
    .clone()
}

/// The family in `eax` of CPUID leaf 1.
fn cpu_family(leaf1_eax: u32) -> u32 {
    let base = (leaf1_eax >> 8) & 0xF;
    if base == 0xF {
        base + ((leaf1_eax >> 20) & 0xFF)
    } else {
        base
    }
}

/// AMD before Zen 3 (family 19h), and Hygon, whose cores derive from Zen 1.
fn slow_pext(vendor: &[u8; 12], family: u32) -> bool {
    match vendor {
        b"AuthenticAMD" => family < 0x19,
        b"HygonGenuine" => true,
        _ => false,
    }
}

fn has_slow_pext() -> bool {
    static SLOW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SLOW.get_or_init(cpuid_slow_pext)
}

fn cpuid_slow_pext() -> bool {
    use std::arch::x86_64::__cpuid;
    let id = __cpuid(0);
    let mut vendor = [0; 12];
    for (bytes, reg) in vendor.as_chunks_mut::<4>().0.iter_mut().zip([id.ebx, id.edx, id.ecx]) {
        *bytes = reg.to_le_bytes();
    }
    slow_pext(&vendor, cpu_family(__cpuid(1).eax))
}

fn require(features: &[(&str, bool)]) -> Result<(), String> {
    let missing: Vec<&str> = features.iter().filter(|f| !f.1).map(|f| f.0).collect();
    if missing.is_empty() {
        return Ok(());
    }
    Err(format!(
        "this CPU is not supported: Luigi needs x86-64-v3 (Intel Haswell, AMD Zen 1 or newer), but {} missing",
        match missing.as_slice() {
            [one] => format!("{one} is"),
            [init @ .., last] => format!("{} and {last} are", init.join(", ")),
            [] => unreachable!(),
        }
    ))
}

/// Fails, naming what is missing, if the host is below x86-64-v3 or lacks FSGSBASE, which is not part of v3 but which
/// the stub cannot do without.
fn require_baseline() -> Result<(), String> {
    // `cpuid` is slow, and traps in a virtual machine.
    static BASELINE: std::sync::OnceLock<Result<(), String>> = std::sync::OnceLock::new();
    BASELINE.get_or_init(check_baseline).clone()
}

fn check_baseline() -> Result<(), String> {
    use std::arch::is_x86_feature_detected as has;
    use std::arch::x86_64::{__cpuid, __cpuid_count};
    let fsgsbase = __cpuid(0).eax >= 7 && __cpuid_count(7, 0).ebx & 1 != 0;
    require(&[
        ("CMPXCHG16B", has!("cmpxchg16b")),
        ("POPCNT", has!("popcnt")),
        ("SSE4.2", has!("sse4.2")),
        ("AVX", has!("avx")),
        ("AVX2", has!("avx2")),
        ("BMI1", has!("bmi1")),
        ("BMI2", has!("bmi2")),
        ("F16C", has!("f16c")),
        ("FMA", has!("fma")),
        ("LZCNT", has!("lzcnt")),
        ("MOVBE", has!("movbe")),
        ("FSGSBASE", fsgsbase),
    ])
}

fn probe(avx512: bool) -> HostFeatures {
    use std::arch::is_x86_feature_detected as has;
    HostFeatures {
        avx2: has!("avx2"),
        fast_pext: has!("bmi2") && !has_slow_pext(),
        avx512,
        gfni: has!("gfni"),
        vaes: has!("vaes"),
        vpclmulqdq: has!("vpclmulqdq"),
        avx512_vbmi: avx512 && has!("avx512vbmi"),
        avx512_bitalg: avx512 && has!("avx512bitalg"),
        aes: has!("aes"),
        pclmulqdq: has!("pclmulqdq"),
        sha: has!("sha"),
    }
}

impl HostFeatures {
    /// Nothing optional, not even AVX2: for tests of the fallbacks. Crypto instructions go through the
    /// `luigi-helpers` routines.
    pub const NONE: HostFeatures = HostFeatures {
        avx2: false,
        fast_pext: false,
        avx512: false,
        gfni: false,
        vaes: false,
        vpclmulqdq: false,
        avx512_vbmi: false,
        avx512_bitalg: false,
        aes: false,
        pclmulqdq: false,
        sha: false,
    };

    /// The baseline v3 feature set, for tests that need to force the v3 path without reading the host.
    pub const V3: HostFeatures = HostFeatures {
        avx2: true,
        fast_pext: true,
        ..HostFeatures::NONE
    };

    fn host_v4_supported() -> bool {
        use std::arch::is_x86_feature_detected as has;
        has!("avx512f") && has!("avx512bw") && has!("avx512dq") && has!("avx512vl") && has!("avx512cd")
    }

    /// The host's features with the v4 tier disabled, independent of `LUIGI_HOST_TIER`.
    pub fn v3_host() -> HostFeatures {
        probe(false)
    }

    /// The host's features with the v4 tier enabled. Fails if the host lacks the required AVX-512 features.
    pub fn v4_host() -> Result<HostFeatures, String> {
        if HostFeatures::host_v4_supported() {
            Ok(probe(true))
        } else {
            Err("this host lacks AVX-512 F, BW, DQ, VL or CD".to_string())
        }
    }

    /// Detects the host features and applies `LUIGI_HOST_TIER`. A host below x86-64-v3, and a v4 request on a host
    /// without the required AVX-512 features (including their XCR0 state), are errors, so the VMM can refuse to create
    /// the VM.
    pub fn detect_checked() -> Result<HostFeatures, String> {
        require_baseline()?;
        let host_v4 = HostFeatures::host_v4_supported();
        let avx512 = match forced_v4()? {
            Some(true) if !host_v4 => {
                return Err(
                    "LUIGI_HOST_TIER=v4 requested, but this host lacks AVX-512 F, BW, DQ, VL or CD".to_string(),
                );
            }
            Some(v) => v,
            None => host_v4,
        };
        Ok(probe(avx512))
    }

    /// The features of the CPU this process runs on, which also runs the generated code.
    ///
    /// Callers that create a VM should use [`HostFeatures::detect_checked`] so a rejected tier is a startup error.
    ///
    /// # Panics
    /// If the host is below x86-64-v3: generated code cannot run there.
    pub fn detect() -> HostFeatures {
        if let Err(e) = require_baseline() {
            panic!("{e}");
        }
        match HostFeatures::detect_checked() {
            Ok(f) => f,
            Err(e) => {
                eprintln!("luigi: {e}; using x86-64-v3");
                probe(false)
            }
        }
    }
}

/// Backend options.
#[derive(Clone, Debug)]
pub struct Config {
    pub mem_mode: MemMode,
    /// Number of allocatable registers to use (at most 10; at most 9 in [`MemMode::UserView`]).
    pub max_regs: usize,
    pub host: HostFeatures,
    /// Emit patchable jumps for direct branches that leave the guest page. Without it they go through the lookup
    /// table. Chains across pages must be unlinked when translations change, which only works with a single vCPU.
    pub chain_cross_page: bool,
    /// Guest address of a per-block execution counter incremented at region entry, or `None` to emit no counter.
    pub counter: Option<u64>,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            mem_mode: MemMode::Hosted32,
            max_regs: ALLOCATABLE.len(),
            host: HostFeatures::detect(),
            chain_cross_page: true,
            counter: None,
        }
    }
}

// `FaultSite::atomic_op` of the trapping instructions of failed checks (`luigi_mmu::proto::FAULT_*_CHECK`).
const FAULT_ALIGN_CHECK: u8 = 8;
const FAULT_SP_CHECK: u8 = 9;
const FAULT_ZVA_CHECK: u8 = 10;

/// Recovery metadata for one guest memory access instruction in [`Compiled::code`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FaultSite {
    /// Offset of the faulting instruction (or the pushed RIP right after `int 0x80` for soft-TLB misses).
    pub rip_offset: usize,
    /// Offset of the next instruction to resume at after slow-path / MMIO completion.
    pub next_rip_offset: usize,
    /// Guest arm64 PC of the load/store instruction.
    pub guest_pc: u64,
    pub disp: i32,
    pub imm_val: i32,
    /// x86 register index `0..15`, or `0xFF` for none.
    pub base_reg: u8,
    /// x86 register index `0..15`, or `0xFF` for none.
    pub index_reg: u8,
    pub scale: u8,
    /// x86 register index `0..15` (load dest or store src), or `0xFF` for immediate store.
    pub val_reg: u8,
    /// Access width in bytes: `1`, `2`, `4`, or `8`; `16` only for the atomic pair operation `CMPXCHG16B`.
    pub size: u8,
    pub is_write: bool,
    pub sign_extend: bool,
    /// With `sign_extend`: the upper half of the register is cleared.
    pub sign_extend_to_32: bool,
    pub va_in_rdx: bool,
    pub pair_va_in_slot: bool,
    pub unpriv: bool,
    pub is_imm: bool,
    pub atomic_op: u8,
    pub aux_reg: u8,
    /// Offset in [`Compiled::code`] of the [`luigi_helpers::recovery`] record to apply before looking at the guest state,
    /// or 0 if the context block is up to date.
    pub recovery: u32,
}

/// Generated code for one region.
#[derive(Clone, Debug)]
pub struct Compiled {
    /// Position-independent machine code; the region's entry is offset 0. Recovery records follow the last instruction.
    pub code: Vec<u8>,
    /// Size of the instructions at the start of [`Compiled::code`].
    pub text_size: usize,
    /// Direct exits: offset of each patchable `rel32` and the guest PC it leads to.
    pub chain_sites: Vec<(usize, u64)>,
    /// Fault recovery sites for guest memory accesses (empty in [`MemMode::Hosted32`]).
    pub fault_sites: Vec<FaultSite>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum CodegenError {
    /// The region uses an instruction or type the backend does not handle yet.
    Unsupported(String),
    /// More values had to be spilled than the frame holds; translate a smaller region.
    TooManySpills,
}

impl std::fmt::Display for CodegenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CodegenError::Unsupported(what) => write!(f, "unsupported: {what}"),
            CodegenError::TooManySpills => f.write_str("too many spills"),
        }
    }
}

impl std::error::Error for CodegenError {}

/// Allocatable registers, in allocation order. `r15` (context), `rsp` (frame) and the scratch registers `rax`,
/// `rcx`, `rdx`, `r11` are never allocated.
pub const ALLOCATABLE: [Reg; 10] = [
    Reg::RBX,
    Reg::RSI,
    Reg::RDI,
    Reg::R8,
    Reg::R9,
    Reg::R10,
    Reg::R12,
    Reg::R13,
    Reg::R14,
    Reg::RBP,
];

/// `GF2P8AFFINEQB` matrix that reverses the bits of each byte.
const BIT_REVERSE: u64 = 0x8040_2010_0804_0201;

/// Destination scratch for spilled results.
const DST: Reg = Reg::R11;
const CTX: Reg = Reg::R15;

/// Compiles `region`, which must pass [`luigi_ir::verify`].
pub fn compile(region: &Region, cfg: &Config) -> Result<Compiled, CodegenError> {
    compile_owned(region.clone(), cfg)
}

/// Like [`compile`], for a caller that does not need the region afterwards.
pub fn compile_owned(mut region: Region, cfg: &Config) -> Result<Compiled, CodegenError> {
    schedule_flags(&mut region);
    let sel = Selection::new(&region, cfg)?;
    let mut deferred = Deferred::find(&region, &sel, cfg);
    let alloc = allocate(&region, &sel, &mut deferred, cfg)?;
    Emitter::new(&region, &sel, &alloc, &deferred, cfg).emit()
}

// ---- Flags scheduling ----------------------------------------------------------------------------------

const fn is_flags_producer(inst: &Inst) -> bool {
    matches!(
        inst,
        Inst::AddFlags { .. }
            | Inst::SubFlags { .. }
            | Inst::AdcFlags { .. }
            | Inst::SbcFlags { .. }
            | Inst::LogicFlags { .. }
    )
}

/// Moves each `set_flags P` and `cond P` up to just behind its producer `P` (same block), so they can read the
/// x86 flags `P` leaves behind. `set_flags` does not move across `get_flags`, `set_flags`, a possible fault or
/// the terminator.
fn schedule_flags(region: &mut Region) {
    // `(i, is not set_flags, j)`: instruction `j` of the block moves to just behind `i`, and set_flags go first.
    let mut moves: Vec<(usize, bool, usize)> = Vec::new();
    let mut order = Vec::new();
    for b in region.blocks() {
        moves.clear();
        let insts = region.block_insts(b);
        for (j, &v) in insts.iter().enumerate() {
            let (producer, is_set) = match region.inst(v) {
                Inst::SetFlags { flags } => (*flags, true),
                Inst::Cond { flags, .. } => (*flags, false),
                _ => continue,
            };
            if !is_flags_producer(region.inst(producer)) {
                continue;
            }
            let Some(i) = insts[..j].iter().rposition(|&x| x == producer) else {
                continue;
            };
            let blocked = is_set
                && insts[i + 1..j].iter().any(|&x| {
                    let inst = region.inst(x);
                    matches!(inst, Inst::GetFlags | Inst::SetFlags { .. } | Inst::CallHelper { .. }) || inst.may_fault()
                });
            if !blocked {
                moves.push((i, !is_set, j));
            }
        }
        if moves.is_empty() {
            continue;
        }
        moves.sort_unstable();
        order.clear();
        order.reserve(insts.len());
        let mut next = moves.iter().peekable();
        for (i, &v) in insts.iter().enumerate() {
            if moves.iter().any(|&(_, _, j)| j == i) {
                continue;
            }
            order.push(v);
            while let Some(&(_, _, j)) = next.next_if(|m| m.0 == i) {
                order.push(insts[j]);
            }
        }
        // The old list becomes the buffer for the next block.
        std::mem::swap(region.block_insts_mut(b), &mut order);
    }
}

// ---- Selection ---------------------------------------------------------------------------------------------

/// How the C flag relates to x86 CF after a flags producer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Polarity {
    /// C = CF (addition).
    Add,
    /// C = !CF (subtraction: arm64 C means "no borrow").
    Sub,
    /// C = V = 0 (logical results).
    Logic,
}

fn polarity(inst: &Inst) -> Polarity {
    match inst {
        Inst::AddFlags { .. } | Inst::AdcFlags { .. } => Polarity::Add,
        Inst::SubFlags { .. } | Inst::SbcFlags { .. } => Polarity::Sub,
        _ => Polarity::Logic,
    }
}

/// The x86 condition for arm64 condition `cc` after a producer of the given polarity, if there is one.
fn eflags_cc(p: Polarity, cc: Cond) -> Option<Cc> {
    Some(match (cc, p) {
        (Cond::Eq, _) => Cc::E,
        (Cond::Ne, _) => Cc::Ne,
        (Cond::Mi, _) => Cc::S,
        (Cond::Pl, _) => Cc::Ns,
        (Cond::Cs, Polarity::Sub) => Cc::Ae,
        (Cond::Cc, Polarity::Sub) => Cc::B,
        (Cond::Cs, Polarity::Add) => Cc::B,
        (Cond::Cc, Polarity::Add) => Cc::Ae,
        (Cond::Vs, Polarity::Add | Polarity::Sub) => Cc::O,
        (Cond::Vc, Polarity::Add | Polarity::Sub) => Cc::No,
        (Cond::Hi, Polarity::Sub) => Cc::A,
        (Cond::Ls, Polarity::Sub) => Cc::Be,
        (Cond::Ge, Polarity::Add | Polarity::Sub) => Cc::Ge,
        (Cond::Lt, Polarity::Add | Polarity::Sub) => Cc::L,
        (Cond::Ge, Polarity::Logic) => Cc::Ns,
        (Cond::Lt, Polarity::Logic) => Cc::S,
        (Cond::Gt, _) => Cc::G,
        (Cond::Le, _) => Cc::Le,
        _ => return None,
    })
}

fn icmp_cc(cc: IntCC) -> Cc {
    match cc {
        IntCC::Eq => Cc::E,
        IntCC::Ne => Cc::Ne,
        IntCC::Ult => Cc::B,
        IntCC::Ule => Cc::Be,
        IntCC::Ugt => Cc::A,
        IntCC::Uge => Cc::Ae,
        IntCC::Slt => Cc::L,
        IntCC::Sle => Cc::Le,
        IntCC::Sgt => Cc::G,
        IntCC::Sge => Cc::Ge,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// Not placed in a reachable block, or has no result.
    None,
    /// An immediate.
    Const(u64),
    /// Emitted as part of its only user.
    Folded,
    /// A flags producer that only leaves its result in EFLAGS.
    Eflags,
    /// Lives in a register or spill slot.
    Reg,
    /// Uses the location of its operand, which holds this value too ([`Selection::find_aliases`]).
    Alias(Value),
}

/// A folded address: `base + index * scale + disp`.
#[derive(Clone, Copy, Debug)]
struct Addr {
    base: Option<Value>,
    index: Option<(Value, u8)>,
    disp: i64,
}

/// The instructions that use each value, in order and once per operand.
struct Users {
    list: Vec<Value>,
    /// The users of value `v` are `list[start[v]..start[v + 1]]`.
    start: Vec<u32>,
}

impl Users {
    /// `start` holds the number of uses of each value by the instructions of `linear`, and one more element, 0.
    fn new(r: &Region, linear: &[Value], mut start: Vec<u32>) -> Users {
        // Turn the counts into the end of each range; filling the ranges from the back makes them the starts.
        let mut total = 0;
        for s in &mut start {
            total += *s;
            *s = total;
        }
        let mut list = vec![Value(0); total as usize];
        for &v in linear.iter().rev() {
            r.inst(v).for_each_arg(|a| {
                start[a.index()] -= 1;
                list[start[a.index()] as usize] = v;
            });
        }
        Users { list, start }
    }

    fn of(&self, v: Value) -> &[Value] {
        &self.list[self.start[v.index()] as usize..self.start[v.index() + 1] as usize]
    }
}

/// True if an EL1 load or store goes through the software TLB: `LDTR`/`STTR`, which need EL0 permissions, and every
/// access of code that runs from the low half. The kernel view cannot map low addresses, so each access to one takes a
/// `#GP`, and code in the identity map (as Linux uses early on) mostly accesses its own surroundings.
fn uses_soft_tlb(r: &Region, cfg: &Config, unpriv: bool) -> bool {
    cfg.mem_mode == MemMode::KernelView && (unpriv || r.entry_pc >> 55 & 1 == 0)
}

struct Selection {
    order: Vec<Block>,
    /// The linear position at which each block of `order` starts, and the end of the last one.
    block_starts: Vec<usize>,
    /// Linear position of each placed instruction (`usize::MAX` if unreachable).
    pos: Vec<usize>,
    kind: Vec<Kind>,
    /// Where each instruction's code is emitted: its own position, or its user's for folded values.
    emit_pos: Vec<usize>,
    users: Users,
    /// Folded addresses of loads and stores, by memory instruction.
    addrs: Vec<Option<Addr>>,
    /// For a flags producer: a preceding arithmetic instruction whose EFLAGS it reuses.
    flags_from: Vec<Option<Value>>,
    /// For an `icmp eq/ne x, 0`: the preceding result whose ZF it reuses.
    zero_from: Vec<Option<Value>>,
    /// For an `icmp eq/ne (x & bit), 0`: the operand and bit to test with `bt`.
    bit_test: Vec<Option<(Value, u8)>>,
    /// Guest register reads of which only the low 32 bits are used.
    narrow: Vec<bool>,
    /// For a guest load whose only user sign-extends it: that user's type. The load does the extension.
    load_sext: Vec<Option<Type>>,
    /// Flags values held as the packed word of [`ctx::FLAGS`] instead of the NZCV nibble: the select of a
    /// `CCMP` and the producer it selects, when only `set_flags` reads the select.
    packed: Vec<bool>,
    /// Arithmetic whose EFLAGS are read later, so it cannot become an `lea`.
    needs_flags: Vec<bool>,
}

fn unsupported(what: impl Into<String>) -> CodegenError {
    CodegenError::Unsupported(what.into())
}

impl Selection {
    fn new(r: &Region, cfg: &Config) -> Result<Selection, CodegenError> {
        let n = r.num_insts();
        let order = r.reverse_postorder();
        let mut pos = vec![usize::MAX; n];
        let mut linear = Vec::with_capacity(n);
        let mut block_starts = Vec::with_capacity(order.len() + 1);
        let mut kind = vec![Kind::None; n];
        let mut use_counts = vec![0u32; n + 1];
        // The instructions that the patterns below start from, and whether the others occur at all.
        let mut producers = Vec::with_capacity(16);
        let mut compares = Vec::with_capacity(16);
        let mut accesses = Vec::with_capacity(16);
        let (mut get_flags, mut logic) = (false, false);
        for &b in &order {
            block_starts.push(linear.len());
            for &v in r.block_insts(b) {
                pos[v.index()] = linear.len();
                linear.push(v);
                let inst = r.inst(v);
                inst.for_each_arg(|a| use_counts[a.index()] += 1);
                match inst {
                    Inst::Icmp { .. } | Inst::Cond { .. } => compares.push(v),
                    Inst::Load { .. } | Inst::Store { .. } => accesses.push(v),
                    Inst::GetFlags => get_flags = true,
                    Inst::Binary {
                        op: BinaryOp::And | BinaryOp::Or,
                        ..
                    } => logic = true,
                    _ if is_flags_producer(inst) => producers.push(v),
                    _ => {}
                }
                let Some(ty) = r.data(v).ty else { continue };
                if ty.bits() > 64 || !(ty.is_int() || ty == Type::Flags) {
                    return Err(unsupported(format!("values of type {ty}")));
                }
                kind[v.index()] = match inst {
                    Inst::Const { value } => Kind::Const(value.get() as u64),
                    _ => Kind::Reg,
                };
            }
        }
        block_starts.push(linear.len());
        let users = Users::new(r, &linear, use_counts);
        let mut sel = Selection {
            order,
            block_starts,
            pos,
            kind,
            emit_pos: vec![usize::MAX; n],
            users,
            addrs: vec![None; n],
            flags_from: vec![None; n],
            zero_from: vec![None; n],
            bit_test: vec![None; n],
            narrow: vec![false; n],
            load_sext: vec![None; n],
            packed: vec![false; n],
            needs_flags: vec![false; n],
        };

        // Flags producers whose consumers all sit right behind them and can read EFLAGS.
        for &v in &producers {
            let k = sel.pos[v.index()];
            let inst = r.inst(v);
            let p = polarity(inst);
            let users = sel.users.of(v);
            let group_end = linear[k + 1..]
                .iter()
                .position(|&x| match r.inst(x) {
                    Inst::SetFlags { flags } | Inst::Cond { flags, .. } => *flags != v,
                    _ => true,
                })
                .map_or(linear.len(), |e| k + 1 + e);
            let ok = users.iter().all(|&u| {
                let in_group = (k + 1..group_end).contains(&sel.pos[u.index()]);
                in_group
                    && match r.inst(u) {
                        Inst::SetFlags { .. } => true,
                        Inst::Cond { cc, .. } => eflags_cc(p, *cc).is_some(),
                        _ => false,
                    }
            });
            if ok && !users.is_empty() {
                sel.kind[v.index()] = Kind::Eflags;
            }
        }

        sel.find_packed_flags(r, &linear);

        // Conditions folded into their branch or select.
        for &v in &compares {
            let inst = r.inst(v);
            let [u] = *sel.users.of(v) else { continue };
            let fusable_user = match r.inst(u) {
                Inst::CondBr { .. } => true,
                Inst::Select { cond, then, els } => *cond == v && *then != v && *els != v,
                _ => false,
            };
            if !fusable_user || sel.block_of(u) != sel.block_of(v) {
                continue;
            }
            // Such a condition reads the EFLAGS of its producer, so it stays behind it.
            if matches!(inst, Inst::Cond { flags, .. } if sel.packed[flags.index()]) {
                continue;
            }
            let ok = match inst {
                Inst::Cond { flags, .. } if sel.kind[flags.index()] == Kind::Eflags => {
                    // EFLAGS must survive from the producer to the user.
                    let from = sel.pos[flags.index()];
                    linear[from + 1..sel.pos[u.index()]]
                        .iter()
                        .all(|&x| sel.flag_neutral(r, x, *flags, v, cfg))
                }
                _ => true,
            };
            if ok {
                sel.kind[v.index()] = Kind::Folded;
            }
        }

        if logic {
            sel.fold_boolean_logic(r, &linear);
        }

        // get_flags read directly from the context by its conds, if no set_flags intervenes.
        for &v in linear.iter().filter(|_| get_flags) {
            if !matches!(r.inst(v), Inst::GetFlags) {
                continue;
            }
            let users = sel.users.of(v);
            let ok = !users.is_empty()
                && users.iter().all(|&u| {
                    if !matches!(r.inst(u), Inst::Cond { .. }) || sel.block_of(u) != sel.block_of(v) {
                        return false;
                    }
                    let at = if sel.kind[u.index()] == Kind::Folded {
                        sel.pos[sel.users.of(u)[0].index()]
                    } else {
                        sel.pos[u.index()]
                    };
                    linear[sel.pos[v.index()] + 1..at]
                        .iter()
                        .all(|&x| !matches!(r.inst(x), Inst::SetFlags { .. } | Inst::CallHelper { .. }))
                });
            if ok {
                sel.kind[v.index()] = Kind::Folded;
            }
        }

        // Address folding.
        for &v in &accesses {
            let addr = match r.inst(v) {
                Inst::Load { addr, .. } | Inst::Store { addr, .. } => *addr,
                _ => continue,
            };
            let a = sel.fold_addr(r, v, addr, cfg);
            sel.addrs[v.index()] = Some(a);
        }

        // Bit tests: `(x & bit) == 0` becomes `bt x, bit` when the masked value has no other user.
        for &v in &compares {
            let Inst::Icmp {
                cc: cc @ (IntCC::Eq | IntCC::Ne),
                lhs,
                rhs,
            } = *r.inst(v)
            else {
                continue;
            };
            let _ = cc;
            let val = if r.as_const(rhs) == Some(0) && r.as_const(lhs).is_none() {
                lhs
            } else if r.as_const(lhs) == Some(0) && r.as_const(rhs).is_none() {
                rhs
            } else {
                continue;
            };
            if sel.kind[val.index()] != Kind::Reg || sel.users.of(val) != [v] {
                continue;
            }
            let Inst::Binary {
                op: BinaryOp::And,
                lhs: a,
                rhs: b,
            } = *r.inst(val)
            else {
                continue;
            };
            let (arg, mask) = match (sel.kind[a.index()], sel.kind[b.index()]) {
                (_, Kind::Const(m)) => (a, m),
                (Kind::Const(m), _) => (b, m),
                _ => continue,
            };
            if mask == 0 || !mask.is_power_of_two() {
                continue;
            }
            let bit = mask.trailing_zeros();
            if bit >= r.ty(arg).bits() || sel.kind[arg.index()] == Kind::Folded {
                continue;
            }
            sel.bit_test[v.index()] = Some((arg, bit as u8));
            sel.kind[val.index()] = Kind::Folded;
        }

        sel.fold_scaled_adds(r, &linear);
        sel.find_aliases(r, cfg, &linear);

        // Emission positions: folded values are emitted where their user is.
        for &v in linear.iter().rev() {
            sel.emit_pos[v.index()] = if sel.kind[v.index()] == Kind::Folded {
                sel.emit_pos[sel.users.of(v)[0].index()]
            } else {
                sel.pos[v.index()]
            };
        }

        // Flags producers reuse the EFLAGS of the arithmetic instruction right before them.
        for &v in &producers {
            // Aliases emit nothing.
            let Some(&prev) = linear[..sel.pos[v.index()]]
                .iter()
                .rev()
                .find(|x| !matches!(sel.kind[x.index()], Kind::Alias(_)))
            else {
                continue;
            };
            if sel.kind[prev.index()] != Kind::Reg || sel.block_of(prev) != sel.block_of(v) {
                continue;
            }
            let cur = r.inst(v);
            let previous = r.inst(prev);
            let from = match (cur, previous) {
                (
                    &Inst::AddFlags { lhs, rhs },
                    &Inst::Binary {
                        op: BinaryOp::Add,
                        lhs: a,
                        rhs: b,
                    },
                ) if (lhs == a && rhs == b) || (lhs == b && rhs == a) => true,
                (
                    &Inst::SubFlags { lhs, rhs },
                    &Inst::Binary {
                        op: BinaryOp::Sub,
                        lhs: a,
                        rhs: b,
                    },
                ) if lhs == a && rhs == b => true,
                (
                    &Inst::AdcFlags { lhs, rhs, carry },
                    &Inst::Adc {
                        lhs: a,
                        rhs: b,
                        carry: c,
                    },
                ) if lhs == a && rhs == b && carry == c => true,
                (
                    &Inst::SbcFlags { lhs, rhs, carry },
                    &Inst::Sbc {
                        lhs: a,
                        rhs: b,
                        carry: c,
                    },
                ) if lhs == a && rhs == b && carry == c => true,
                (&Inst::LogicFlags { arg }, &Inst::Binary { op, .. })
                    if arg == prev && matches!(op, BinaryOp::And | BinaryOp::Or | BinaryOp::Xor) =>
                {
                    true
                }
                _ => false,
            };
            if from && matches!(sel.kind[v.index()], Kind::Eflags | Kind::Reg) {
                sel.flags_from[v.index()] = Some(prev);
                sel.needs_flags[prev.index()] = true;
            }
        }

        // A zero comparison of a value just computed reads the ZF that the arithmetic left behind.
        for &v in &compares {
            let Inst::Icmp { cc, lhs, rhs } = *r.inst(v) else {
                continue;
            };
            if !matches!(cc, IntCC::Eq | IntCC::Ne) {
                continue;
            }
            let arg = if r.as_const(rhs) == Some(0) && r.as_const(lhs).is_none() {
                lhs
            } else if r.as_const(lhs) == Some(0) && r.as_const(rhs).is_none() {
                rhs
            } else {
                continue;
            };
            if sel.kind[arg.index()] != Kind::Reg {
                continue;
            }
            let is_alu = match r.inst(arg) {
                Inst::Binary { op, .. } => matches!(
                    op,
                    BinaryOp::Add | BinaryOp::Sub | BinaryOp::And | BinaryOp::Or | BinaryOp::Xor
                ),
                Inst::Unary { op, .. } => *op == UnaryOp::Neg,
                _ => false,
            };
            if !is_alu {
                continue;
            }
            let from = sel.pos[arg.index()];
            let to = if sel.kind[v.index()] == Kind::Folded {
                let [user] = *sel.users.of(v) else {
                    continue;
                };
                sel.pos[user.index()]
            } else {
                sel.pos[v.index()]
            };
            if from < to
                && linear[from + 1..to]
                    .iter()
                    .all(|&x| sel.keeps_alu_flags(r, x, to, v, cfg))
            {
                sel.zero_from[v.index()] = Some(arg);
                sel.needs_flags[arg.index()] = true;
            }
        }

        Ok(sel)
    }

    /// Finds the selects of `CCMP`s that only `set_flags` reads, and their producers. Building the packed word
    /// directly avoids converting the producer's EFLAGS to a nibble and the selected nibble back.
    fn find_packed_flags(&mut self, r: &Region, linear: &[Value]) {
        for &v in linear {
            let Inst::Select { then, els, .. } = *r.inst(v) else {
                continue;
            };
            if r.ty(v) != Type::Flags
                || !matches!(self.kind[els.index()], Kind::Const(_))
                || !is_flags_producer(r.inst(then))
                || self.kind[then.index()] != Kind::Reg
            {
                continue;
            }
            let stored = self.users.of(v);
            if stored.is_empty() || !stored.iter().all(|&u| matches!(r.inst(u), Inst::SetFlags { .. })) {
                continue;
            }
            // The other users of the producer must be conditions right behind it that EFLAGS can answer.
            let p = polarity(r.inst(then));
            let at = self.pos[then.index()];
            let behind = linear[at + 1..]
                .iter()
                .take_while(
                    |&&x| matches!(*r.inst(x), Inst::Cond { flags, cc } if flags == then && eflags_cc(p, cc).is_some()),
                )
                .count();
            if self
                .users
                .of(then)
                .iter()
                .all(|&u| u == v || (at + 1..=at + behind).contains(&self.pos[u.index()]))
            {
                self.packed[v.index()] = true;
                self.packed[then.index()] = true;
            }
        }
    }

    /// Folds `and`/`or` of booleans, and the `not` under an `or`, into the branch or select they decide.
    fn fold_boolean_logic(&mut self, r: &Region, linear: &[Value]) {
        for &v in linear {
            let Inst::Binary {
                op: BinaryOp::And | BinaryOp::Or,
                lhs,
                ..
            } = *r.inst(v)
            else {
                continue;
            };
            if r.ty(v) != Type::I1 {
                continue;
            }
            let [u] = *self.users.of(v) else { continue };
            let decides = match *r.inst(u) {
                Inst::CondBr { .. } => true,
                Inst::Select { cond, then, els } => cond == v && then != v && els != v,
                _ => false,
            };
            if !decides || self.block_of(u) != self.block_of(v) {
                continue;
            }
            self.kind[v.index()] = Kind::Folded;
            if matches!(r.inst(v), Inst::Binary { op: BinaryOp::Or, .. })
                && matches!(r.inst(lhs), Inst::Unary { op: UnaryOp::Not, .. })
                && self.single_user_is(lhs, v)
            {
                self.kind[lhs.index()] = Kind::Folded;
            }
        }
    }

    /// Folds `x << 1..3` into the `add` that uses it, which becomes one `lea`.
    fn fold_scaled_adds(&mut self, r: &Region, linear: &[Value]) {
        for &v in linear {
            let Inst::Binary {
                op: BinaryOp::Add,
                lhs,
                rhs,
            } = *r.inst(v)
            else {
                continue;
            };
            if self.kind[v.index()] != Kind::Reg
                || !matches!(r.ty(v), Type::I32 | Type::I64)
                // A later zero test would read the flags that `lea` does not set.
                || self.users.of(v).iter().any(|&u| matches!(r.inst(u), Inst::Icmp { .. }))
            {
                continue;
            }
            for (shifted, other) in [(rhs, lhs), (lhs, rhs)] {
                if self.single_user_is(shifted, v)
                    && self.block_of(shifted) == self.block_of(v)
                    && !matches!(self.kind[other.index()], Kind::Const(_) | Kind::Folded)
                    && self
                        .scaled(r, shifted)
                        .is_some_and(|(i, _)| matches!(self.kind[i.index()], Kind::Reg))
                {
                    self.kind[shifted.index()] = Kind::Folded;
                    break;
                }
            }
        }
    }

    /// `x` and `1 << k` if `v` is `x << k` with `k` from 1 to 3.
    fn scaled(&self, r: &Region, v: Value) -> Option<(Value, u8)> {
        let Inst::Binary {
            op: BinaryOp::Shl,
            lhs,
            rhs,
        } = *r.inst(v)
        else {
            return None;
        };
        match self.kind[rhs.index()] {
            Kind::Const(k @ 1..=3) => Some((lhs, 1 << k)),
            _ => None,
        }
    }

    /// True if emitting `x` leaves the EFLAGS of an earlier arithmetic instruction intact until `to`, whose
    /// folded condition is `cond`.
    fn keeps_alu_flags(&self, r: &Region, x: Value, to: usize, cond: Value, cfg: &Config) -> bool {
        match self.kind[x.index()] {
            Kind::Const(_) => return true,
            Kind::Folded => return x == cond || self.emit_pos[x.index()] > to,
            _ => {}
        }
        match r.inst(x) {
            Inst::GetReg { .. }
            | Inst::SetReg { .. }
            | Inst::GetVregHalf { .. }
            | Inst::SetVregHalf { .. }
            | Inst::GetPcPage
            | Inst::GetFpcr
            | Inst::SetFpcr { .. }
            | Inst::GetCasOld { .. }
            | Inst::SetExcl { .. }
            | Inst::Clrex
            | Inst::Sev => true,
            Inst::Load { unpriv, .. } => {
                !uses_soft_tlb(r, cfg, *unpriv) && !matches!(cfg.mem_mode, MemMode::UserView { .. })
            }
            // Full fences are a locked `or`, and folding MXCSR into FPSR uses the ALU too.
            Inst::Store { ord, unpriv, .. } => {
                *ord == Ordering::Plain
                    && !uses_soft_tlb(r, cfg, *unpriv)
                    && !matches!(cfg.mem_mode, MemMode::UserView { .. })
            }
            Inst::Fence { kind } => matches!(kind, FenceKind::Load | FenceKind::Store | FenceKind::Isb),
            Inst::Ext { op: ExtOp::Zext, .. } => true,
            Inst::Ext { op: ExtOp::Trunc, .. } => r.ty(x) != Type::I1,
            Inst::Ext { op: ExtOp::Sext, arg } => r.ty(*arg) != Type::I1,
            Inst::SetFlags { flags } => matches!(self.kind[flags.index()], Kind::Eflags | Kind::Const(_)),
            Inst::AddFlags { .. }
            | Inst::SubFlags { .. }
            | Inst::AdcFlags { .. }
            | Inst::SbcFlags { .. }
            | Inst::LogicFlags { .. } => self.flags_from[x.index()].is_some() && self.kind[x.index()] == Kind::Eflags,
            _ => false,
        }
    }

    /// Finds conversions that need no instruction, because the location of the operand already holds their result.
    /// Values never change, so two of them can share a location for as long as either is used.
    fn find_aliases(&mut self, r: &Region, cfg: &Config, linear: &[Value]) {
        let low_half = |v: Value| match *r.inst(v) {
            Inst::Ext { op: ExtOp::Trunc, arg } => r.ty(v) == Type::I32 && r.ty(arg) == Type::I64,
            Inst::Extract {
                arg,
                lsb: 0,
                width: 32,
                signed: false,
            } => r.ty(v) == Type::I64 && r.ty(arg) == Type::I64,
            _ => false,
        };
        for &v in linear {
            if self.kind[v.index()] != Kind::Reg {
                continue;
            }
            let users = self.users.of(v);
            match *r.inst(v) {
                Inst::GetReg { .. } => {
                    self.narrow[v.index()] = !users.is_empty() && users.iter().all(|&u| low_half(u));
                }
                Inst::Load { unpriv, .. } if r.ty(v).bits() <= 32 && !uses_soft_tlb(r, cfg, unpriv) => {
                    if let [u] = *users
                        && matches!(r.inst(u), Inst::Ext { op: ExtOp::Sext, .. })
                        && matches!(r.ty(u), Type::I32 | Type::I64)
                        && r.ty(u) != r.ty(v)
                    {
                        self.load_sext[v.index()] = Some(r.ty(u));
                    }
                }
                Inst::Ext { arg, .. } | Inst::Extract { arg, .. }
                    if matches!(self.kind[arg.index()], Kind::Reg | Kind::Alias(_)) =>
                {
                    let same = match *r.inst(v) {
                        // Registers keep narrow values zero-extended.
                        Inst::Ext { op: ExtOp::Zext, .. } => true,
                        Inst::Ext { op: ExtOp::Sext, .. } => self.load_sext[arg.index()].is_some(),
                        _ if low_half(v) && self.narrow[arg.index()] => true,
                        Inst::Ext { op: ExtOp::Trunc, .. } => {
                            r.ty(v) != Type::I1
                                && (self.fits(r, arg, r.ty(v).bits()) || users.iter().all(|&u| reads_low_bits(r, u, v)))
                        }
                        _ => false,
                    };
                    if same {
                        self.kind[v.index()] = Kind::Alias(self.root(arg));
                    }
                }
                _ => {}
            }
        }
    }

    /// True if the register holding `v` is known to be zero above bit `bits`.
    fn fits(&self, r: &Region, v: Value, bits: u32) -> bool {
        match *r.inst(v) {
            Inst::Load { .. } => r.ty(v).bits() <= bits && self.load_sext[v.index()].is_none(),
            Inst::Ext { op: ExtOp::Zext, arg } => r.ty(arg).bits() <= bits,
            Inst::Unary {
                op: UnaryOp::Clz | UnaryOp::Ctz | UnaryOp::Popcnt,
                ..
            } => bits >= 8,
            _ => false,
        }
    }

    /// The value whose location holds `v`.
    fn root(&self, v: Value) -> Value {
        match self.kind[v.index()] {
            Kind::Alias(root) => root,
            _ => v,
        }
    }

    /// The block that holds `v`, or `None` if it is unreachable.
    fn block_of(&self, v: Value) -> Option<Block> {
        let p = self.pos[v.index()];
        let after = self.block_starts.partition_point(|&start| start <= p);
        self.order.get(after - 1).copied()
    }

    /// True if emitting `x` leaves EFLAGS from `producer` intact (`cond` is the fused condition being checked).
    fn flag_neutral(&self, r: &Region, x: Value, producer: Value, cond: Value, cfg: &Config) -> bool {
        if x == cond || self.kind[x.index()] == Kind::Folded {
            return true;
        }
        match r.inst(x) {
            Inst::Const { .. } | Inst::GetReg { .. } | Inst::SetReg { .. } => true,
            Inst::Load { unpriv, .. } => {
                !uses_soft_tlb(r, cfg, *unpriv) && !matches!(cfg.mem_mode, MemMode::UserView { .. })
            }
            Inst::Store { ord, unpriv, .. } => {
                *ord == Ordering::Plain
                    && !uses_soft_tlb(r, cfg, *unpriv)
                    && !matches!(cfg.mem_mode, MemMode::UserView { .. })
            }
            Inst::Fence { kind } => matches!(kind, FenceKind::Load | FenceKind::Store | FenceKind::Isb),
            Inst::SetFlags { flags } | Inst::Cond { flags, .. } => *flags == producer,
            Inst::Ext { op: ExtOp::Zext, .. } => true,
            Inst::Ext { op: ExtOp::Trunc, .. } => r.ty(x) != Type::I1,
            Inst::Ext { op: ExtOp::Sext, arg } => r.ty(*arg) != Type::I1,
            _ => false,
        }
    }

    fn single_user_is(&self, v: Value, user: Value) -> bool {
        *self.users.of(v) == [user] && self.kind[v.index()] == Kind::Reg
    }

    fn fold_addr(&mut self, r: &Region, mem: Value, addr: Value, cfg: &Config) -> Addr {
        let mem32 = cfg.mem_mode == MemMode::Hosted32;
        let fits = |c: u64| mem32 || (c as i64) == (c as i32 as i64);
        if let Kind::Const(c) = self.kind[addr.index()]
            && fits(c)
        {
            return Addr {
                base: None,
                index: None,
                disp: c as i64,
            };
        }
        let plain = Addr {
            base: Some(addr),
            index: None,
            disp: 0,
        };
        if !self.single_user_is(addr, mem) {
            return plain;
        }
        let Inst::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
        } = *r.inst(addr)
        else {
            return plain;
        };
        let konst = |s: &Selection, v: Value| match s.kind[v.index()] {
            Kind::Const(c) if fits(c) => Some(c),
            _ => None,
        };
        let folded = if let Some(c) = konst(self, rhs) {
            Addr {
                base: Some(lhs),
                index: None,
                disp: c as i64,
            }
        } else if let Some(c) = konst(self, lhs) {
            Addr {
                base: Some(rhs),
                index: None,
                disp: c as i64,
            }
        } else {
            let mut index = (rhs, 1u8);
            if self.single_user_is(rhs, addr)
                && let Inst::Binary {
                    op: BinaryOp::Shl,
                    lhs: i,
                    rhs: k,
                } = *r.inst(rhs)
                && let Kind::Const(k) = self.kind[k.index()]
                && (1..=3).contains(&k)
                && self.kind[i.index()] != Kind::None
            {
                self.kind[rhs.index()] = Kind::Folded;
                index = (i, 1 << k);
            }
            Addr {
                base: Some(lhs),
                index: Some(index),
                disp: 0,
            }
        };
        self.kind[addr.index()] = Kind::Folded;
        folded
    }
}

// ---- Register allocation -----------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Loc {
    None,
    Reg(Reg),
    /// A slot of the frame, or from [`CTX_SLOTS`] on, of the guest register whose unchanged value this is.
    Spill(u32),
}

/// `Loc::Spill(CTX_SLOTS + n)` is guest register `n` (`SP` is 31) in the context block.
const CTX_SLOTS: u32 = abi::FRAME_SLOTS as u32;

struct Alloc {
    loc: Vec<Loc>,
}

/// Operands of `v` whose register can also take its result, because the code for `v` reads them no later than it writes
/// the result, or because it starts by moving that operand there.
fn reusable_operands(r: &Region, v: Value) -> [Option<Value>; 2] {
    match *r.inst(v) {
        Inst::Binary { op, lhs, rhs } => match op {
            op if is_commutative(op) => [Some(lhs), Some(rhs)],
            BinaryOp::Sub => [(lhs != rhs).then_some(lhs), None],
            BinaryOp::Shl | BinaryOp::Lshr | BinaryOp::Ashr | BinaryOp::Ror if r.as_const(rhs).is_some() => {
                [Some(lhs), None]
            }
            _ => [None, None],
        },
        Inst::Unary { arg, .. } | Inst::Ext { arg, .. } | Inst::Extract { arg, .. } => [Some(arg), None],
        Inst::FlagsPack { flags } => [Some(flags), None],
        Inst::FlagsUnpack { arg } => [Some(arg), None],
        _ => [None, None],
    }
}

/// True if the code for `user` gives the right result, zero-extended as usual, when the register of its operand `v` has
/// garbage above the bits of `v`'s type.
fn reads_low_bits(r: &Region, user: Value, v: Value) -> bool {
    let word = r.ty(v) == Type::I32;
    match *r.inst(user) {
        Inst::Binary { op, rhs, .. } => {
            word && match op {
                BinaryOp::Add
                | BinaryOp::Sub
                | BinaryOp::And
                | BinaryOp::Or
                | BinaryOp::Xor
                | BinaryOp::Andn
                | BinaryOp::Mul => true,
                // A shift by a multiple of 32 only copies the register.
                BinaryOp::Shl | BinaryOp::Lshr | BinaryOp::Ashr => r.as_const(rhs).is_none_or(|c| c % 32 != 0),
                _ => false,
            }
        }
        Inst::Icmp { .. }
        | Inst::AddFlags { .. }
        | Inst::SubFlags { .. }
        | Inst::AdcFlags { .. }
        | Inst::SbcFlags { .. }
        | Inst::LogicFlags { .. } => word,
        Inst::Select { cond, .. } => word && cond != v,
        Inst::Ext { op: ExtOp::Sext, .. } => r.ty(user).bits() >= 32,
        Inst::Store { addr, .. } => addr != v,
        _ => false,
    }
}

/// Operations that `binary` emits as `op d, src` and that give the same result with swapped operands.
fn is_commutative(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Add | BinaryOp::And | BinaryOp::Or | BinaryOp::Xor | BinaryOp::Mul
    )
}

/// For each guest register read, the [`Loc::Spill`] slot of that register and the position at which it is next written.
fn context_slots(r: &Region, sel: &Selection) -> Vec<Option<(u32, usize)>> {
    let mut slots = vec![None; r.num_insts()];
    let mut written = [usize::MAX; 32];
    let index = |reg| match reg {
        GuestReg::X(n) => Some(n as usize),
        GuestReg::Sp => Some(31),
        GuestReg::Sys(_) => None,
    };
    for &b in sel.order.iter().rev() {
        for &v in r.block_insts(b).iter().rev() {
            match *r.inst(v) {
                Inst::SetReg { reg, .. } => {
                    if let Some(n) = index(reg) {
                        written[n] = sel.pos[v.index()];
                    }
                }
                // Of a narrow read, users expect the upper half to be clear.
                Inst::GetReg { reg } if !sel.narrow[v.index()] => {
                    slots[v.index()] = index(reg).map(|n| (CTX_SLOTS + n as u32, written[n]));
                }
                _ => {}
            }
        }
    }
    slots
}

fn allocate(r: &Region, sel: &Selection, deferred: &mut Deferred, cfg: &Config) -> Result<Alloc, CodegenError> {
    let n = r.num_insts();
    // The last use of each value, or of any alias of it.
    let mut ends = vec![0usize; n];
    for v in (0..n as u32).map(Value) {
        if matches!(sel.kind[v.index()], Kind::Reg | Kind::Alias(_)) {
            let end = &mut ends[sel.root(v).index()];
            for u in sel.users.of(v) {
                // A flags producer that reuses the preceding arithmetic's EFLAGS does not read its operands.
                if sel.flags_from[u.index()].is_some() && is_flags_producer(r.inst(*u)) {
                    continue;
                }
                *end = (*end).max(sel.emit_pos[u.index()]);
            }
        }
    }
    // Intervals [start, end] for register values, in start order.
    let mut intervals: Vec<(usize, usize, Value)> = Vec::with_capacity(n);
    for &b in &sel.order {
        for &v in r.block_insts(b) {
            if sel.kind[v.index()] == Kind::Reg {
                let start = sel.pos[v.index()];
                intervals.push((start, ends[v.index()].max(start), v));
            }
        }
    }

    let r14_free = matches!(cfg.mem_mode, MemMode::Hosted32 | MemMode::Flat64);
    let avail = ALLOCATABLE.iter().copied().filter(|&r| r != Reg::R14 || r14_free);
    let mut free: Vec<Reg> = Vec::with_capacity(ALLOCATABLE.len());
    free.extend(avail.take(cfg.max_regs.max(1)));
    free.reverse();
    let num_regs = free.len();
    let mut loc = vec![Loc::None; n];
    // Latest end of any interval placed in each spill slot. A spilled interval lives in its slot from its start,
    // which for a victim lies in the past, so a slot is only reused once everything in it ended before then.
    let mut slot_end: Vec<usize> = Vec::new();
    let mut take_slot = |start: usize, end: usize| -> Result<Loc, CodegenError> {
        let slot = match slot_end.iter().position(|&e| e < start) {
            Some(s) => s,
            None if slot_end.len() < abi::FRAME_SLOTS - 4 => {
                slot_end.push(0);
                slot_end.len() - 1
            }
            None => return Err(CodegenError::TooManySpills),
        };
        slot_end[slot] = end;
        Ok(Loc::Spill(slot as u32))
    };
    // Active register intervals: (start, end, value).
    let mut active: Vec<(usize, usize, Value)> = Vec::with_capacity(num_regs);
    // Deferred writes want some values to stay in their registers for longer, if nothing else needs those.
    let needs = deferred.needs(sel, n);
    // Only needed once the registers run out.
    let in_context = std::cell::OnceCell::new();

    for &(start, end, v) in &intervals {
        // Expire intervals that ended before this one starts.
        active.retain(|&(_, e, a)| {
            if e.max(needs[a.index()]) < start {
                if let Loc::Reg(r) = loc[a.index()] {
                    free.push(r);
                }
                false
            } else {
                true
            }
        });
        // Take over the register of an operand that this instruction uses last, which saves a move.
        let reused = reusable_operands(r, v).into_iter().flatten().find_map(|a| {
            let a = sel.root(a);
            let i = active.iter().position(|&(_, e, x)| x == a && e == start)?;
            // The move costs as much as one deferred write saves.
            if needs[a.index()] > start && deferred.worth(sel, a, start) > 1 {
                return None;
            }
            match loc[a.index()] {
                Loc::Reg(reg) => Some((i, reg)),
                _ => None,
            }
        });
        if let Some((i, reg)) = reused {
            deferred.give_up(sel, active[i].2, start);
            loc[v.index()] = Loc::Reg(reg);
            active[i] = (start, end, v);
            continue;
        }
        if let Some(reg) = free.pop() {
            loc[v.index()] = Loc::Reg(reg);
            active.push((start, end, v));
            continue;
        }
        // Take the register of a value that only deferred writes still want.
        let idle = active
            .iter()
            .enumerate()
            .filter(|(_, (_, e, _))| *e < start)
            .min_by_key(|(_, (_, _, a))| (deferred.worth(sel, *a, start), std::cmp::Reverse(needs[a.index()])))
            .map(|(i, _)| i);
        if let Some(i) = idle {
            let victim = active[i].2;
            deferred.give_up(sel, victim, start);
            loc[v.index()] = loc[victim.index()];
            active[i] = (start, end, v);
            continue;
        }
        // The slot in the context block that holds `v` for as long as it is needed.
        let context_slot = |v: Value, end: usize| {
            let (slot, until) = in_context.get_or_init(|| context_slots(r, sel))[v.index()]?;
            (end.max(needs[v.index()]) < until).then_some(Loc::Spill(slot))
        };
        // A value that the context block still has needs no spill code. Otherwise spill whichever of the active
        // intervals and this one ends last.
        if let Some(slot) = context_slot(v, end) {
            loc[v.index()] = slot;
            continue;
        }
        let unchanged = active
            .iter()
            .enumerate()
            .filter_map(|(i, &(_, e, a))| Some((i, e, context_slot(a, e)?)))
            .max_by_key(|&(_, e, _)| e);
        if let Some((i, _, slot)) = unchanged {
            let a = active[i].2;
            loc[v.index()] = loc[a.index()];
            loc[a.index()] = slot;
            active[i] = (start, end, v);
            continue;
        }
        let victim = active
            .iter()
            .enumerate()
            .max_by_key(|(_, (_, e, _))| *e)
            .map(|(i, &x)| (i, x));
        match victim {
            Some((i, (vstart, e, a))) if e > end => {
                loc[v.index()] = loc[a.index()];
                loc[a.index()] = take_slot(vstart, e.max(needs[a.index()]))?;
                active[i] = (start, end, v);
            }
            _ => loc[v.index()] = take_slot(start, end.max(needs[v.index()]))?,
        }
    }
    for v in 0..n {
        if let Kind::Alias(root) = sel.kind[v] {
            loc[v] = loc[root.index()];
        }
    }
    Ok(Alloc { loc })
}

// ---- Emission ----------------------------------------------------------------------------------------------

/// An operand for instructions that take a register, memory or immediate.
#[derive(Clone, Copy, Debug)]
enum Opnd {
    Reg(Reg),
    Mem(Mem),
    Imm(i32),
}

struct Emitter<'a> {
    r: &'a Region,
    sel: &'a Selection,
    loc: &'a [Loc],
    cfg: &'a Config,
    a: Asm,
    labels: Vec<Label>,
    /// Cold code emitted after the main body: (label, [`Emitter::at`], what to emit).
    stubs: Vec<(Label, usize, Stub)>,
    chain_sites: Vec<(usize, u64)>,
    fault_sites: Vec<FaultSite>,
    /// Guest vector registers held in host SSE registers.
    xmm: simd::XmmCache,
    /// The instructions behind the current one in its block.
    rest: &'a [Value],
    /// A following instruction whose effect has already been emitted.
    fused: Option<Value>,
    /// A full barrier has been emitted since the last guest memory access in this block.
    fence_active: bool,
    /// Emit FP helper calls instead of inline code (slow block copy, or a block that writes FPCR).
    fp_slow: bool,
    deferred: &'a Deferred,
    /// Instructions that need no code ([`Deferred::elided`]).
    elided: Vec<bool>,
    /// Position of the instruction being emitted, or of the one that a cold stub belongs to.
    at: usize,
    /// For each of `fault_sites`, the position of its instruction.
    fault_positions: Vec<usize>,
}

/// The recovery records of a region, and for each fault site the offset of its own.
struct Records {
    bytes: Vec<u8>,
    offsets: Vec<Option<usize>>,
}

enum Stub {
    Chain {
        pc: u64,
        site: Label,
    },
    Indirect,
    Pending,
    AlignFault {
        guest_pc: u64,
        size: u8,
        is_write: bool,
        /// `FAULT_*_CHECK`.
        kind: u8,
    },
    SoftTlbMiss {
        guest_pc: u64,
        done: Label,
        val_reg: u8,
        imm_val: i32,
        size: u8,
        is_write: bool,
        unpriv: bool,
        is_imm: bool,
    },
    FpCold {
        id: u16,
        imm: u32,
        arg0: Value,
        arg1: Value,
        vreg: Option<(u8, crate::asm::Xmm)>,
        gpr: Option<Value>,
        clear_only: bool,
        done: Label,
    },
}

const fn size_of_bits(bits: u32) -> Size {
    Size::from_bits(bits)
}

fn spill_mem(slot: u32) -> Mem {
    if slot >= CTX_SLOTS {
        return ctx_mem(ctx::REGS + 8 * (slot - CTX_SLOTS) as i32);
    }
    Mem::base(Reg::RSP, 8 * slot as i32)
}

fn ctx_mem(off: i32) -> Mem {
    Mem::base(CTX, off)
}

const fn fits_i32(v: u64) -> bool {
    (v as i64) == (v as i32 as i64)
}

impl<'a> Emitter<'a> {
    fn new(
        r: &'a Region,
        sel: &'a Selection,
        alloc: &'a Alloc,
        deferred: &'a Deferred,
        cfg: &'a Config,
    ) -> Emitter<'a> {
        let mut a = Asm::new();
        let labels = (0..r.num_blocks()).map(|_| a.new_label()).collect();
        Emitter {
            r,
            sel,
            loc: &alloc.loc,
            cfg,
            a,
            labels,
            stubs: Vec::new(),
            chain_sites: Vec::new(),
            fault_sites: Vec::new(),
            xmm: simd::XmmCache::new(),
            rest: &[],
            fused: None,
            fence_active: false,
            fp_slow: false,
            deferred,
            elided: deferred.elided(sel, r.num_insts()),
            at: 0,
            fault_positions: Vec::new(),
        }
    }

    fn ty(&self, v: Value) -> Type {
        self.r.ty(v)
    }

    /// Records fault recovery metadata for one guest memory instruction.
    fn push_fault_site(&mut self, site: FaultSite) {
        debug_assert!(
            site.atomic_op != 0 || site.size <= 8,
            "non-atomic fault site with size {}",
            site.size
        );
        self.fault_sites.push(site);
        self.fault_positions.push(self.at);
    }

    fn size(&self, v: Value) -> Size {
        size_of_bits(self.ty(v).bits())
    }

    /// Size for an ALU operation on `v`'s type: 32-bit for anything up to 32 bits.
    fn op_size(&self, v: Value) -> Size {
        if self.ty(v).bits() > 32 { Size::Q } else { Size::D }
    }

    fn konst(&self, v: Value) -> Option<u64> {
        match self.sel.kind[v.index()] {
            Kind::Const(c) => Some(c),
            _ => None,
        }
    }

    /// `v` in a register: its own, or loaded into `scratch`. Never changes flags.
    fn reg(&mut self, v: Value, scratch: Reg) -> Reg {
        if let Some(c) = self.konst(v) {
            self.a.mov_imm(scratch, c, true);
            return scratch;
        }
        match self.loc[v.index()] {
            Loc::Reg(r) => r,
            Loc::Spill(s) => {
                self.a.load(Size::Q, scratch, spill_mem(s));
                scratch
            }
            Loc::None => panic!("{v:?} has no location (kind {:?})", self.sel.kind[v.index()]),
        }
    }

    /// `v` as a register, memory or (if it fits) immediate operand.
    fn opnd(&mut self, v: Value, scratch: Reg) -> Opnd {
        if let Some(c) = self.konst(v) {
            let c = c & mask(self.ty(v).bits()) as u64;
            // Operations up to 32 bits take any 32-bit immediate; 64-bit ones sign-extend it.
            if self.ty(v).bits() <= 32 {
                return Opnd::Imm(c as u32 as i32);
            }
            if fits_i32(c) {
                return Opnd::Imm(c as i32);
            }
            self.a.mov_imm(scratch, c, true);
            return Opnd::Reg(scratch);
        }
        match self.loc[v.index()] {
            Loc::Reg(r) => Opnd::Reg(r),
            Loc::Spill(s) => Opnd::Mem(spill_mem(s)),
            Loc::None => panic!("{v:?} has no location"),
        }
    }

    /// `v` as register or memory (immediates are loaded into `scratch`).
    fn rm(&mut self, v: Value, scratch: Reg) -> Rm {
        match self.opnd(v, scratch) {
            Opnd::Reg(r) => Rm::Reg(r),
            Opnd::Mem(m) => Rm::Mem(m),
            Opnd::Imm(_) => Rm::Reg(self.reg(v, scratch)),
        }
    }

    /// Register to compute `v` into.
    fn dst(&self, v: Value) -> Reg {
        match self.loc[v.index()] {
            Loc::Reg(r) => r,
            _ => DST,
        }
    }

    /// Stores the result if `v` is spilled.
    fn finish(&mut self, v: Value, d: Reg) {
        if let Loc::Spill(s) = self.loc[v.index()] {
            self.a.store(Size::Q, spill_mem(s), d);
        }
    }

    /// `mov d, v` at `size` (zero-extending). Never changes flags.
    fn move_into(&mut self, d: Reg, v: Value) {
        if let Some(c) = self.konst(v) {
            self.a.mov_imm(d, c, true);
            return;
        }
        match self.loc[v.index()] {
            Loc::Reg(r) if r == d => {}
            Loc::Reg(r) => self.a.mov_rr(Size::Q, d, r),
            Loc::Spill(s) => self.a.load(Size::Q, d, spill_mem(s)),
            Loc::None => panic!("{v:?} has no location"),
        }
    }

    fn alu(&mut self, op: Alu, size: Size, d: Reg, src: Opnd) {
        match src {
            Opnd::Reg(r) => self.a.alu_rr(op, size, d, r),
            Opnd::Mem(m) => self.a.alu_rm(op, size, d, m),
            Opnd::Imm(i) => self.a.alu_ri(op, size, d, i),
        }
    }

    fn guest_mem(&mut self, addr: Addr) -> Mem {
        let mem32 = self.cfg.mem_mode == MemMode::Hosted32;
        let base = addr.base.map(|b| self.reg(b, Reg::RCX));
        let index = addr.index.map(|(i, s)| (self.reg(i, Reg::RDX), s));
        let mut m = Mem {
            base,
            index: index.map(|(r, _)| r),
            scale: index.map_or(1, |(_, s)| s),
            disp: addr.disp as i32,
            gs: true,
            addr32: mem32,
        };
        if m.base.is_none() && m.index.is_none() && !mem32 && !fits_i32(addr.disp as u64) {
            self.a.mov_imm(Reg::RCX, addr.disp as u64, true);
            m.base = Some(Reg::RCX);
            m.disp = 0;
        }
        m
    }

    /// The memory operand of an access in a view that is a constant (`r14`) away from the guest's addresses. The guest
    /// address is `base + disp`. Overwrites `rdx`, and `rax` and `rcx` for an indexed address; keeps `r11` and EFLAGS.
    fn direct_mem(&mut self, addr: Addr) -> Mem {
        let (base, disp) = match addr {
            Addr {
                base: Some(b),
                index: None,
                disp,
            } if fits_i32(disp as u64) => (self.reg(b, Reg::RDX), disp as i32),
            _ => {
                self.compute_ea_rdx(addr);
                (Reg::RDX, 0)
            }
        };
        let m = Mem::indexed(Some(base), Reg::R14, 1, disp);
        if self.cfg.mem_mode == MemMode::UserDirect {
            m.with_gs()
        } else {
            m
        }
    }

    /// Computes the full 64-bit arm64 effective address of `addr` into `RDX` without modifying `R11` or flags.
    fn compute_ea_rdx(&mut self, addr: Addr) {
        if addr.base.is_none() && addr.index.is_none() {
            self.a.mov_imm(Reg::RDX, addr.disp as u64, true);
            return;
        }
        if addr.index.is_none() && addr.disp == 0 {
            let base = addr.base.unwrap();
            self.move_into(Reg::RDX, base);
            return;
        }
        let base = addr.base.map(|b| self.reg(b, Reg::RCX));
        let index = addr.index.map(|(i, s)| (self.reg(i, Reg::RAX), s));
        let m = Mem {
            base,
            index: index.map(|(r, _)| r),
            scale: index.map_or(1, |(_, s)| s),
            disp: addr.disp as i32,
            gs: false,
            addr32: false,
        };
        self.a.lea(Size::Q, Reg::RDX, m);
    }

    /// Transforms raw arm64 VA in `RDX` into user-view x86 offset in `RCX` (ADR-009).
    ///
    /// Computes `offset = ((va & USER_TBI_MASK) ^ 2^47) - 2^47`; `GS.base` is `WINDOW_SIZE`. Zen 4
    /// raises `#GP` when the `gs:` offset itself is non-canonical, even if `offset + GS.base` is canonical. Without
    /// the subtraction every VA below 2^47 would take the slow path.
    ///
    /// Uses `rax` as scratch. When `!tbi`, non-zero bits 63:48 force bit 50 high
    /// (poison) so the access is guaranteed non-canonical (`#GP`). The poison must be applied *before* the
    /// subtraction: after it a poisoned VA >= 2^47 is negative (bit 50 already set), so the `or` would be a
    /// no-op and an invalid tagged address would alias a valid one. The subtraction runs on both paths.
    fn user_view_addr(&mut self, tbi: bool) {
        self.a.mov_imm(Reg::RCX, 0x00FF_FFFF_FFFF_FFFF, false);
        self.a.alu_rr(Alu::And, Size::Q, Reg::RCX, Reg::RDX);
        self.a.btc_ri(Size::Q, Reg::RCX, 47);
        if !tbi {
            let ok = self.a.new_label();
            self.a.mov_rr(Size::Q, Reg::RAX, Reg::RDX);
            self.a.shift_ri(ShiftOp::Shr, Size::Q, Reg::RAX, 48);
            self.a.test_rr(Size::Q, Reg::RAX, Reg::RAX);
            self.a.jcc(Cc::E, ok);
            self.a.mov_imm(Reg::RAX, 1u64 << 50, false);
            self.a.alu_rr(Alu::Or, Size::Q, Reg::RCX, Reg::RAX);
            self.a.bind(ok);
        }
        self.a.mov_imm(Reg::RAX, 1u64 << 47, false);
        self.a.alu_rr(Alu::Sub, Size::Q, Reg::RCX, Reg::RAX);
    }

    fn emit_load_at(&mut self, size: Size, sext: Option<Type>, d: Reg, m: Mem) {
        if let Some(ty) = sext {
            self.a.movsx(size_of_bits(ty.bits()), size, d, Rm::Mem(m));
            return;
        }
        match size {
            Size::B => self.a.movzx(Size::D, Size::B, d, Rm::Mem(m)),
            Size::W => self.a.movzx(Size::D, Size::W, d, Rm::Mem(m)),
            Size::D => self.a.load(Size::D, d, m),
            Size::Q => self.a.load(Size::Q, d, m),
        }
    }

    fn emit_store_at(&mut self, size: Size, m: Mem, val: Opnd) {
        match val {
            Opnd::Imm(i) => self.a.store_imm(size, m, i),
            Opnd::Reg(r) => self.a.store(size, m, r),
            Opnd::Mem(_) => unreachable!(),
        }
    }

    fn emit_guest_load(&mut self, v: Value, unpriv: bool) {
        self.fence_active = false;
        let addr = self.sel.addrs[v.index()].expect("selected");
        let size = self.size(v);
        let d = self.dst(v);
        let sext = self.sel.load_sext[v.index()];
        let guest_pc = self.r.inst_pc(v);

        if uses_soft_tlb(self.r, self.cfg, unpriv) {
            self.emit_soft_tlb(addr, size, false, unpriv, d.0, 0, false, guest_pc);
            self.finish(v, d);
            return;
        }

        match self.cfg.mem_mode {
            MemMode::Hosted32 => {
                let m = self.guest_mem(addr);
                self.emit_load_at(size, sext, d, m);
            }
            MemMode::Flat64 => {
                let m = self.guest_mem(addr);
                let rip_offset = self.a.pos();
                self.emit_load_at(size, sext, d, m);
                let next_rip_offset = self.a.pos();
                self.push_fault_site(FaultSite {
                    rip_offset,
                    next_rip_offset,
                    guest_pc,
                    disp: m.disp,
                    imm_val: 0,
                    base_reg: m.base.map_or(0xFF, |r| r.0),
                    index_reg: m.index.map_or(0xFF, |r| r.0),
                    scale: m.scale,
                    val_reg: d.0,
                    size: size.bytes() as u8,
                    is_write: false,
                    sign_extend: sext.is_some(),
                    sign_extend_to_32: sext == Some(Type::I32),
                    va_in_rdx: false,
                    pair_va_in_slot: false,
                    unpriv,
                    is_imm: false,
                    atomic_op: 0,
                    aux_reg: 0xFF,
                    recovery: 0,
                });
            }
            MemMode::KernelView | MemMode::UserDirect => {
                let m = self.direct_mem(addr);
                let rip_offset = self.a.pos();
                self.emit_load_at(size, sext, d, m);
                let next_rip_offset = self.a.pos();
                self.push_fault_site(FaultSite {
                    rip_offset,
                    next_rip_offset,
                    guest_pc,
                    disp: m.disp,
                    imm_val: 0,
                    base_reg: m.base.map_or(0xFF, |r| r.0),
                    index_reg: 0xFF,
                    scale: 1,
                    val_reg: d.0,
                    size: size.bytes() as u8,
                    is_write: false,
                    sign_extend: sext.is_some(),
                    sign_extend_to_32: sext == Some(Type::I32),
                    va_in_rdx: false,
                    pair_va_in_slot: false,
                    unpriv,
                    is_imm: false,
                    atomic_op: 0,
                    aux_reg: 0xFF,
                    recovery: 0,
                });
            }
            MemMode::UserView { tbi } => {
                self.compute_ea_rdx(addr);
                self.user_view_addr(tbi);
                let m = Mem::base(Reg::RCX, 0).with_gs();
                let rip_offset = self.a.pos();
                self.emit_load_at(size, sext, d, m);
                let next_rip_offset = self.a.pos();
                self.push_fault_site(FaultSite {
                    rip_offset,
                    next_rip_offset,
                    guest_pc,
                    disp: 0,
                    imm_val: 0,
                    base_reg: 0xFF,
                    index_reg: 0xFF,
                    scale: 1,
                    val_reg: d.0,
                    size: size.bytes() as u8,
                    is_write: false,
                    sign_extend: sext.is_some(),
                    sign_extend_to_32: sext == Some(Type::I32),
                    va_in_rdx: true,
                    pair_va_in_slot: false,
                    unpriv: false,
                    is_imm: false,
                    atomic_op: 0,
                    aux_reg: 0xFF,
                    recovery: 0,
                });
            }
        }
        self.finish(v, d);
    }

    fn emit_guest_store(&mut self, v: Value, value: Value, ord: Ordering, unpriv: bool) {
        self.fence_active = false;
        let addr = self.sel.addrs[v.index()].expect("selected");
        let size = self.size(value);
        let guest_pc = self.r.inst_pc(v);

        if uses_soft_tlb(self.r, self.cfg, unpriv) {
            let val = match self.opnd(value, Reg::R11) {
                Opnd::Mem(_) => Opnd::Reg(self.reg(value, Reg::R11)),
                o => o,
            };
            let (val_reg, imm_val, is_imm) = match val {
                Opnd::Reg(r) => (r.0, 0, false),
                Opnd::Imm(i) => (0xFF, i, true),
                Opnd::Mem(_) => unreachable!(),
            };
            self.emit_soft_tlb(addr, size, true, unpriv, val_reg, imm_val, is_imm, guest_pc);
            if ord == Ordering::Release {
                self.full_fence();
            }
            return;
        }

        match self.cfg.mem_mode {
            MemMode::Hosted32 => {
                let val = match self.opnd(value, Reg::RAX) {
                    Opnd::Mem(_) => Opnd::Reg(self.reg(value, Reg::RAX)),
                    o => o,
                };
                let m = self.guest_mem(addr);
                self.emit_store_at(size, m, val);
            }
            MemMode::Flat64 => {
                let val = match self.opnd(value, Reg::RAX) {
                    Opnd::Mem(_) => Opnd::Reg(self.reg(value, Reg::RAX)),
                    o => o,
                };
                let (val_reg, imm_val, is_imm) = match val {
                    Opnd::Reg(r) => (r.0, 0, false),
                    Opnd::Imm(i) => (0xFF, i, true),
                    Opnd::Mem(_) => unreachable!(),
                };
                let m = self.guest_mem(addr);
                let rip_offset = self.a.pos();
                self.emit_store_at(size, m, val);
                let next_rip_offset = self.a.pos();
                self.push_fault_site(FaultSite {
                    rip_offset,
                    next_rip_offset,
                    guest_pc,
                    disp: m.disp,
                    imm_val,
                    base_reg: m.base.map_or(0xFF, |r| r.0),
                    index_reg: m.index.map_or(0xFF, |r| r.0),
                    scale: m.scale,
                    val_reg,
                    size: size.bytes() as u8,
                    is_write: true,
                    sign_extend: false,
                    sign_extend_to_32: false,
                    va_in_rdx: false,
                    pair_va_in_slot: false,
                    unpriv,
                    is_imm,
                    atomic_op: 0,
                    aux_reg: 0xFF,
                    recovery: 0,
                });
            }
            MemMode::KernelView | MemMode::UserDirect => {
                let val = match self.opnd(value, Reg::R11) {
                    Opnd::Mem(_) => Opnd::Reg(self.reg(value, Reg::R11)),
                    o => o,
                };
                let (val_reg, imm_val, is_imm) = match val {
                    Opnd::Reg(r) => (r.0, 0, false),
                    Opnd::Imm(i) => (0xFF, i, true),
                    Opnd::Mem(_) => unreachable!(),
                };
                let m = self.direct_mem(addr);
                let rip_offset = self.a.pos();
                self.emit_store_at(size, m, val);
                let next_rip_offset = self.a.pos();
                self.push_fault_site(FaultSite {
                    rip_offset,
                    next_rip_offset,
                    guest_pc,
                    disp: m.disp,
                    imm_val,
                    base_reg: m.base.map_or(0xFF, |r| r.0),
                    index_reg: 0xFF,
                    scale: 1,
                    val_reg,
                    size: size.bytes() as u8,
                    is_write: true,
                    sign_extend: false,
                    sign_extend_to_32: false,
                    va_in_rdx: false,
                    pair_va_in_slot: false,
                    unpriv,
                    is_imm,
                    atomic_op: 0,
                    aux_reg: 0xFF,
                    recovery: 0,
                });
            }
            MemMode::UserView { tbi } => {
                let val = match self.opnd(value, Reg::R11) {
                    Opnd::Mem(_) => Opnd::Reg(self.reg(value, Reg::R11)),
                    o => o,
                };
                let (val_reg, imm_val, is_imm) = match val {
                    Opnd::Reg(r) => (r.0, 0, false),
                    Opnd::Imm(i) => (0xFF, i, true),
                    Opnd::Mem(_) => unreachable!(),
                };
                self.compute_ea_rdx(addr);
                self.user_view_addr(tbi);
                let m = Mem::base(Reg::RCX, 0).with_gs();
                let rip_offset = self.a.pos();
                self.emit_store_at(size, m, val);
                let next_rip_offset = self.a.pos();
                self.push_fault_site(FaultSite {
                    rip_offset,
                    next_rip_offset,
                    guest_pc,
                    disp: 0,
                    imm_val,
                    base_reg: 0xFF,
                    index_reg: 0xFF,
                    scale: 1,
                    val_reg,
                    size: size.bytes() as u8,
                    is_write: true,
                    sign_extend: false,
                    sign_extend_to_32: false,
                    va_in_rdx: true,
                    pair_va_in_slot: false,
                    unpriv: false,
                    is_imm,
                    atomic_op: 0,
                    aux_reg: 0xFF,
                    recovery: 0,
                });
            }
        }
        // Stores are already release stores on x86, but a later acquire load could pass this one:
        // arm64 release/acquire pairs are sequentially consistent.
        if ord == Ordering::Release {
            self.full_fence();
        }
    }

    /// A full barrier: a locked read-modify-write of a private stack slot. This orders write-back memory like
    /// `mfence` and is much cheaper on AMD and Intel.
    fn full_fence(&mut self) {
        self.a.lock_or_ri(Size::D, spill_mem(SCRATCH_SLOT_FENCE), 0);
        self.fence_active = true;
    }

    /// Branches to a cold stub that faults if the raw guest VA in RDX is not aligned for a `size`-byte atomic.
    /// Unaligned atomics must fault on arm64 before `lock` can touch a cache line.
    fn alignment_check(&mut self, size: u8, guest_pc: u64, is_write: bool) {
        if size < 2 || self.cfg.mem_mode == MemMode::Hosted32 {
            return;
        }
        let fault = self.a.new_label();
        self.a.test_ri(Size::Q, Reg::RDX, (size - 1) as i32);
        self.a.jcc(Cc::Ne, fault);
        let at = self.at;
        self.stubs.push((
            fault,
            at,
            Stub::AlignFault {
                guest_pc,
                size,
                is_write,
                kind: FAULT_ALIGN_CHECK,
            },
        ));
    }

    /// The checks that the lifter puts in front of an access ([`Inst::CheckAlign`]).
    fn emit_check_align(&mut self, v: Value, addr: Value, check: AlignCheck) {
        if self.cfg.mem_mode == MemMode::Hosted32 {
            return;
        }
        let guest_pc = self.r.inst_pc(v);
        match check {
            AlignCheck::Data { size, write } => {
                self.move_into(Reg::RDX, addr);
                self.alignment_check(size, guest_pc, write);
            }
            AlignCheck::Sp => {
                let sp = self.reg(addr, Reg::RAX);
                let fault = self.a.new_label();
                self.a.test_ri(Size::D, sp, 15);
                self.a.jcc(Cc::Ne, fault);
                let at = self.at;
                self.stubs.push((
                    fault,
                    at,
                    Stub::AlignFault {
                        guest_pc,
                        size: 16,
                        is_write: false,
                        kind: FAULT_SP_CHECK,
                    },
                ));
            }
            AlignCheck::Zva => {
                self.move_into(Reg::RDX, addr);
                let fault = self.a.new_label();
                self.a.jmp(fault);
                let at = self.at;
                self.stubs.push((
                    fault,
                    at,
                    Stub::AlignFault {
                        guest_pc,
                        size: 1,
                        is_write: true,
                        kind: FAULT_ZVA_CHECK,
                    },
                ));
            }
        }
    }

    /// Computes guest memory pointer into `RCX` (preserving raw VA in `RDX`) and returns `Mem`.
    fn prepare_atomic_mem(&mut self, addr: Value) -> (Mem, bool) {
        self.move_into(Reg::RDX, addr);
        match self.cfg.mem_mode {
            MemMode::Hosted32 => {
                self.a.mov_rr(Size::D, Reg::RCX, Reg::RDX);
                (Mem::base(Reg::RCX, 0).with_gs().with_addr32(), false)
            }
            MemMode::Flat64 => {
                self.a.mov_rr(Size::Q, Reg::RCX, Reg::RDX);
                (Mem::base(Reg::RCX, 0).with_gs(), true)
            }
            MemMode::KernelView => {
                self.a
                    .lea(Size::Q, Reg::RCX, Mem::indexed(Some(Reg::RDX), Reg::R14, 1, 0));
                (Mem::base(Reg::RCX, 0), true)
            }
            MemMode::UserView { tbi } => {
                self.user_view_addr(tbi);
                (Mem::base(Reg::RCX, 0).with_gs(), true)
            }
            MemMode::UserDirect => {
                self.a
                    .lea(Size::Q, Reg::RCX, Mem::indexed(Some(Reg::RDX), Reg::R14, 1, 0));
                (Mem::base(Reg::RCX, 0).with_gs(), true)
            }
        }
    }

    /// Computes guest memory pointer into a caller-chosen register (`R11` for pair atomics) and saves raw VA
    /// in `SCRATCH_SLOT_VA`. Returns `(Mem, has_fault_site)`.
    fn prepare_pair_atomic_mem(&mut self, addr: Value) -> (Mem, bool) {
        self.move_into(Reg::RDX, addr);
        self.a.store(Size::Q, spill_mem(SCRATCH_SLOT_VA), Reg::RDX);
        match self.cfg.mem_mode {
            MemMode::Hosted32 => {
                self.a.mov_rr(Size::D, Reg::R11, Reg::RDX);
                (Mem::base(Reg::R11, 0).with_gs().with_addr32(), false)
            }
            MemMode::Flat64 => {
                self.a.mov_rr(Size::Q, Reg::R11, Reg::RDX);
                (Mem::base(Reg::R11, 0).with_gs(), true)
            }
            MemMode::KernelView => {
                self.a
                    .lea(Size::Q, Reg::R11, Mem::indexed(Some(Reg::RDX), Reg::R14, 1, 0));
                (Mem::base(Reg::R11, 0), true)
            }
            MemMode::UserView { tbi } => {
                self.user_view_addr(tbi);
                self.a.mov_rr(Size::Q, Reg::R11, Reg::RCX);
                (Mem::base(Reg::R11, 0).with_gs(), true)
            }
            MemMode::UserDirect => {
                self.a
                    .lea(Size::Q, Reg::R11, Mem::indexed(Some(Reg::RDX), Reg::R14, 1, 0));
                (Mem::base(Reg::R11, 0).with_gs(), true)
            }
        }
    }

    fn emit_store_excl(&mut self, v: Value, addr: Value, val_lo: Value, val_hi: Value, size: u8, _ord: Ordering) {
        let guest_pc = self.r.inst_pc(v);
        let d = self.dst(v);
        let fail = self.a.new_label();
        let done = self.a.new_label();
        self.fence_active = false;
        self.move_into(Reg::RDX, addr);
        self.alignment_check(size, guest_pc, true);

        // Check exclusive monitor (addr and size match), then clear monitor regardless of outcome.
        self.move_into(Reg::RAX, addr);
        self.a.alu_rm(Alu::Cmp, Size::Q, Reg::RAX, ctx_mem(ctx::EXCL_ADDR));
        self.a.jcc(Cc::Ne, fail);
        self.a.alu_ri(Alu::Cmp, Size::B, ctx_mem(ctx::EXCL_SIZE), size as i32);
        self.a.jcc(Cc::Ne, fail);
        self.a.store_imm(Size::Q, ctx_mem(ctx::EXCL_ADDR), -1);

        if size == 16 {
            let (m, has_fault) = self.prepare_pair_atomic_mem(addr);
            // Save RBX (may hold a live SSA value).
            self.a.store(Size::Q, spill_mem(SCRATCH_SLOT_RBX), Reg::RBX);
            // Desired pair -> rcx:rbx (save val_hi in rcx first, then val_lo in rbx).
            self.move_into(Reg::RCX, val_hi);
            self.move_into(Reg::RBX, val_lo);
            // Expected pair -> rdx:rax from exclusive monitor.
            self.a.load(Size::Q, Reg::RAX, ctx_mem(ctx::EXCL_VAL_LO));
            self.a.load(Size::Q, Reg::RDX, ctx_mem(ctx::EXCL_VAL_HI));
            let rip_offset = self.a.pos();
            self.a.lock_cmpxchg16b(m);
            let next_rip_offset = self.a.pos();
            if has_fault {
                self.push_fault_site(FaultSite {
                    rip_offset,
                    next_rip_offset,
                    guest_pc,
                    disp: 0,
                    imm_val: 0,
                    base_reg: 0xFF,
                    index_reg: 0xFF,
                    scale: 1,
                    val_reg: 0xFF,
                    size: 16,
                    is_write: true,
                    sign_extend: false,
                    sign_extend_to_32: false,
                    va_in_rdx: false,
                    pair_va_in_slot: true,
                    unpriv: false,
                    is_imm: false,
                    atomic_op: 6, // FAULT_ATOMIC_CMPXCHG16B
                    aux_reg: 0xFF,
                    recovery: 0,
                });
            }
            self.a.setcc(Cc::Ne, Reg::RAX);
            self.a.movzx(Size::D, Size::B, Reg::RAX, Rm::Reg(Reg::RAX));
            self.a.load(Size::Q, Reg::RBX, spill_mem(SCRATCH_SLOT_RBX));
            self.a.mov_rr(Size::D, d, Reg::RAX);
            self.a.jmp(done);
        } else {
            let sz = Size::from_bits(size as u32 * 8);
            self.move_into(Reg::R11, val_lo);
            let (m, has_fault) = self.prepare_atomic_mem(addr);
            self.a.load(sz, Reg::RAX, ctx_mem(ctx::EXCL_VAL_LO));
            let rip_offset = self.a.pos();
            self.a.lock_cmpxchg(sz, m, Reg::R11);
            let next_rip_offset = self.a.pos();
            if has_fault {
                self.push_fault_site(FaultSite {
                    rip_offset,
                    next_rip_offset,
                    guest_pc,
                    disp: 0,
                    imm_val: 0,
                    base_reg: 0xFF,
                    index_reg: 0xFF,
                    scale: 1,
                    val_reg: Reg::R11.0,
                    size,
                    is_write: true,
                    sign_extend: false,
                    sign_extend_to_32: false,
                    va_in_rdx: true,
                    pair_va_in_slot: false,
                    unpriv: false,
                    is_imm: false,
                    atomic_op: 4, // FAULT_ATOMIC_CMPXCHG_SET_ZF
                    aux_reg: Reg::RAX.0,
                    recovery: 0,
                });
            }
            self.a.setcc(Cc::Ne, d);
            self.a.movzx(Size::D, Size::B, d, Rm::Reg(d));
            self.a.jmp(done);
        }

        self.a.bind(fail);
        self.a.store_imm(Size::Q, ctx_mem(ctx::EXCL_ADDR), -1);
        self.a.mov_imm(d, 1, false);
        self.a.bind(done);
        self.finish(v, d);
    }

    fn emit_atomic_rmw(&mut self, v: Value, op: AtomicOp, addr: Value, value: Value, _ord: Ordering) {
        let guest_pc = self.r.inst_pc(v);
        self.fence_active = false;
        let sz = self.size(v);
        let op_sz = if sz == Size::Q { Size::Q } else { Size::D };
        let d = self.dst(v);

        match op {
            AtomicOp::Add | AtomicOp::Swp => {
                self.move_into(Reg::R11, value);
                let (m, has_fault) = self.prepare_atomic_mem(addr);
                self.alignment_check(sz.bytes() as u8, guest_pc, true);
                let rip_offset = self.a.pos();
                if op == AtomicOp::Add {
                    self.a.lock_xadd(sz, m, Reg::R11);
                } else {
                    self.a.xchg_mr(sz, m, Reg::R11);
                }
                let next_rip_offset = self.a.pos();
                if has_fault {
                    self.push_fault_site(FaultSite {
                        rip_offset,
                        next_rip_offset,
                        guest_pc,
                        disp: 0,
                        imm_val: 0,
                        base_reg: 0xFF,
                        index_reg: 0xFF,
                        scale: 1,
                        val_reg: Reg::R11.0,
                        size: sz.bytes() as u8,
                        is_write: true,
                        sign_extend: false,
                        sign_extend_to_32: false,
                        va_in_rdx: true,
                        pair_va_in_slot: false,
                        unpriv: false,
                        is_imm: false,
                        atomic_op: if op == AtomicOp::Add { 1 } else { 2 }, // XADD / XCHG
                        aux_reg: 0xFF,
                        recovery: 0,
                    });
                }
                self.a.mov_rr(op_sz, d, Reg::R11);
                self.mask_to(d, self.ty(v));
            }
            _ => {
                // General cmpxchg retry loop using SCRATCH_SLOT_VAL for operand, RAX for old, R11 for new.
                self.move_into(Reg::R11, value);
                self.a.store(Size::Q, spill_mem(SCRATCH_SLOT_VAL), Reg::R11);
                let (m, has_fault) = self.prepare_atomic_mem(addr);
                self.alignment_check(sz.bytes() as u8, guest_pc, true);
                let load_rip = self.a.pos();
                self.emit_load_at(sz, None, Reg::RAX, m);
                let load_next = self.a.pos();
                if has_fault {
                    // Initial load sets write=true so `#PF` verifies write permission upfront.
                    self.push_fault_site(FaultSite {
                        rip_offset: load_rip,
                        next_rip_offset: load_next,
                        guest_pc,
                        disp: 0,
                        imm_val: 0,
                        base_reg: 0xFF,
                        index_reg: 0xFF,
                        scale: 1,
                        val_reg: Reg::RAX.0,
                        size: sz.bytes() as u8,
                        is_write: true,
                        sign_extend: false,
                        sign_extend_to_32: false,
                        va_in_rdx: true,
                        pair_va_in_slot: false,
                        unpriv: false,
                        is_imm: false,
                        atomic_op: 7, // FAULT_ATOMIC_LOAD
                        aux_reg: 0xFF,
                        recovery: 0,
                    });
                }
                let retry = self.a.new_label();
                self.a.bind(retry);
                match op {
                    AtomicOp::Clr => {
                        self.a.load(op_sz, Reg::R11, spill_mem(SCRATCH_SLOT_VAL));
                        self.a.unary(Unary::Not, op_sz, Reg::R11);
                        self.a.alu_rr(Alu::And, op_sz, Reg::R11, Reg::RAX);
                    }
                    AtomicOp::Eor => {
                        self.a.load(op_sz, Reg::R11, spill_mem(SCRATCH_SLOT_VAL));
                        self.a.alu_rr(Alu::Xor, op_sz, Reg::R11, Reg::RAX);
                    }
                    AtomicOp::Set => {
                        self.a.load(op_sz, Reg::R11, spill_mem(SCRATCH_SLOT_VAL));
                        self.a.alu_rr(Alu::Or, op_sz, Reg::R11, Reg::RAX);
                    }
                    AtomicOp::Smax | AtomicOp::Smin | AtomicOp::Umax | AtomicOp::Umin => {
                        let bits = self.ty(v).bits();
                        let signed = matches!(op, AtomicOp::Smax | AtomicOp::Smin);
                        self.a.load(op_sz, Reg::R11, spill_mem(SCRATCH_SLOT_VAL));
                        if bits < 32 {
                            if signed {
                                self.a.movsx(Size::D, sz, Reg::R11, Rm::Reg(Reg::R11));
                                self.a.movsx(Size::D, sz, Reg::RAX, Rm::Reg(Reg::RAX));
                            } else {
                                self.a.movzx(Size::D, sz, Reg::R11, Rm::Reg(Reg::R11));
                                self.a.movzx(Size::D, sz, Reg::RAX, Rm::Reg(Reg::RAX));
                            }
                        }
                        self.a.alu_rr(Alu::Cmp, op_sz, Reg::RAX, Reg::R11);
                        let cc = match op {
                            AtomicOp::Smax => Cc::G,
                            AtomicOp::Smin => Cc::L,
                            AtomicOp::Umax => Cc::A,
                            AtomicOp::Umin => Cc::B,
                            _ => unreachable!(),
                        };
                        self.a.cmov(cc, op_sz, Reg::R11, Rm::Reg(Reg::RAX));
                        if bits < 32 {
                            self.mask_to(Reg::RAX, self.ty(v));
                            self.mask_to(Reg::R11, self.ty(v));
                        }
                    }
                    _ => unreachable!(),
                }
                let rip_offset = self.a.pos();
                self.a.lock_cmpxchg(sz, m, Reg::R11);
                let next_rip_offset = self.a.pos();
                if has_fault {
                    self.push_fault_site(FaultSite {
                        rip_offset,
                        next_rip_offset,
                        guest_pc,
                        disp: 0,
                        imm_val: 0,
                        base_reg: 0xFF,
                        index_reg: 0xFF,
                        scale: 1,
                        val_reg: Reg::R11.0,
                        size: sz.bytes() as u8,
                        is_write: true,
                        sign_extend: false,
                        sign_extend_to_32: false,
                        va_in_rdx: true,
                        pair_va_in_slot: false,
                        unpriv: false,
                        is_imm: false,
                        atomic_op: 3, // FAULT_ATOMIC_CMPXCHG
                        aux_reg: Reg::RAX.0,
                        recovery: 0,
                    });
                }
                self.a.jcc(Cc::Ne, retry);
                self.a.mov_rr(op_sz, d, Reg::RAX);
                self.mask_to(d, self.ty(v));
            }
        }
        self.fence_active = true;
        self.finish(v, d);
    }

    fn emit_cmpxchg(&mut self, v: Value, addr: Value, expected: Value, desired: Value, _ord: Ordering) {
        let guest_pc = self.r.inst_pc(v);
        self.fence_active = false;
        let sz = self.size(v);
        let op_sz = if sz == Size::Q { Size::Q } else { Size::D };
        let d = self.dst(v);

        self.move_into(Reg::R11, desired);
        let (m, has_fault) = self.prepare_atomic_mem(addr);
        self.alignment_check(sz.bytes() as u8, guest_pc, true);
        // `user_view_addr` clobbers RAX, so expected is loaded after it.
        self.move_into(Reg::RAX, expected);
        let rip_offset = self.a.pos();
        self.a.lock_cmpxchg(sz, m, Reg::R11);
        let next_rip_offset = self.a.pos();
        if has_fault {
            self.push_fault_site(FaultSite {
                rip_offset,
                next_rip_offset,
                guest_pc,
                disp: 0,
                imm_val: 0,
                base_reg: 0xFF,
                index_reg: 0xFF,
                scale: 1,
                val_reg: Reg::R11.0,
                size: sz.bytes() as u8,
                is_write: true,
                sign_extend: false,
                sign_extend_to_32: false,
                va_in_rdx: true,
                pair_va_in_slot: false,
                unpriv: false,
                is_imm: false,
                atomic_op: 3, // FAULT_ATOMIC_CMPXCHG
                aux_reg: Reg::RAX.0,
                recovery: 0,
            });
        }
        self.a.mov_rr(op_sz, d, Reg::RAX);
        self.mask_to(d, self.ty(v));
        self.fence_active = true;
        self.finish(v, d);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_cas_pair(
        &mut self,
        v: Value,
        addr: Value,
        exp_lo: Value,
        exp_hi: Value,
        des_lo: Value,
        des_hi: Value,
        size: u8,
        _ord: Ordering,
    ) {
        let guest_pc = self.r.inst_pc(v);
        let d = self.dst(v);
        self.fence_active = false;
        let (m, has_fault) = self.prepare_pair_atomic_mem(addr);
        self.alignment_check(size, guest_pc, true);
        self.a.store(Size::Q, spill_mem(SCRATCH_SLOT_RBX), Reg::RBX);

        self.move_into(Reg::RAX, exp_lo);
        self.move_into(Reg::RDX, exp_hi);
        self.move_into(Reg::RCX, des_hi);
        self.move_into(Reg::RBX, des_lo);

        let rip_offset = self.a.pos();
        if size == 16 {
            self.a.lock_cmpxchg16b(m);
        } else {
            self.a.lock_cmpxchg8b(m);
        }
        let next_rip_offset = self.a.pos();
        if has_fault {
            self.push_fault_site(FaultSite {
                rip_offset,
                next_rip_offset,
                guest_pc,
                disp: 0,
                imm_val: 0,
                base_reg: 0xFF,
                index_reg: 0xFF,
                scale: 1,
                val_reg: 0xFF,
                size,
                is_write: true,
                sign_extend: false,
                sign_extend_to_32: false,
                va_in_rdx: false,
                pair_va_in_slot: true,
                unpriv: false,
                is_imm: false,
                atomic_op: if size == 16 { 6 } else { 5 }, // CMPXCHG16B / CMPXCHG8B
                aux_reg: 0xFF,
                recovery: 0,
            });
        }
        self.a.setcc(Cc::E, Reg::R11);
        self.a.movzx(Size::D, Size::B, Reg::R11, Rm::Reg(Reg::R11));
        if size == 8 {
            self.a.mov_rr(Size::D, Reg::RAX, Reg::RAX);
            self.a.mov_rr(Size::D, Reg::RDX, Reg::RDX);
        }
        self.a.store(Size::Q, ctx_mem(ctx::CAS_OLD_LO), Reg::RAX);
        self.a.store(Size::Q, ctx_mem(ctx::CAS_OLD_HI), Reg::RDX);
        self.a.load(Size::Q, Reg::RBX, spill_mem(SCRATCH_SLOT_RBX));
        self.a.mov_rr(Size::D, d, Reg::R11);
        self.fence_active = true;
        self.finish(v, d);
    }

    /// Inline software-TLB fast path for accesses that [`uses_soft_tlb`] selects.
    ///
    /// On miss (or page crossing), jumps to a cold `int 0x80; ud2` stub that enters the ring-0 handler
    /// with the exact `FaultSite` metadata and returns straight to `done`.
    #[allow(clippy::too_many_arguments)]
    fn emit_soft_tlb(
        &mut self,
        addr: Addr,
        size: Size,
        is_write: bool,
        unpriv: bool,
        val_reg: u8,
        imm_val: i32,
        is_imm: bool,
        guest_pc: u64,
    ) {
        let miss = self.a.new_label();
        let done = self.a.new_label();
        let bytes = size.bytes();

        self.compute_ea_rdx(addr);

        // Page-crossing accesses always take the slow path.
        self.a.mov_rr(Size::D, Reg::RAX, Reg::RDX);
        self.a.alu_ri(Alu::And, Size::D, Reg::RAX, 0xFFF);
        self.a.alu_ri(Alu::Cmp, Size::D, Reg::RAX, (4096 - bytes) as i32);
        self.a.jcc(Cc::A, miss);

        // Compute soft-TLB entry pointer in RCX.
        self.a.mov_rr(Size::Q, Reg::RCX, Reg::RDX);
        self.a.shift_ri(ShiftOp::Shr, Size::Q, Reg::RCX, 12);
        self.a
            .alu_ri(Alu::And, Size::D, Reg::RCX, abi::SOFT_TLB_ENTRIES as i32 - 1);
        if is_write {
            // The two entries of a page must not evict each other (`luigi_mmu::proto::SOFT_TLB_WRITE`).
            self.a
                .alu_ri(Alu::Xor, Size::D, Reg::RCX, abi::SOFT_TLB_ENTRIES as i32 / 2);
        }
        self.a.shift_ri(ShiftOp::Shl, Size::D, Reg::RCX, 4);
        self.a.alu_rm(Alu::Add, Size::Q, Reg::RCX, ctx_mem(ctx::SOFT_TLB));

        // Compare with the tag, `luigi_mmu::proto::soft_tlb_tag(va, is_write, unpriv)`.
        self.a.mov_rr(Size::Q, Reg::RAX, Reg::RDX);
        self.a.alu_ri(Alu::And, Size::Q, Reg::RAX, -4096);
        let tag_flags = (!unpriv as i32) << 2 | (is_write as i32) << 1 | 1;
        self.a.alu_ri(Alu::Or, Size::Q, Reg::RAX, tag_flags);
        self.a.alu_rm(Alu::Cmp, Size::Q, Reg::RAX, Mem::base(Reg::RCX, 0));
        self.a.jcc(Cc::Ne, miss);

        // Hit: RAX = host_page + (va & 0xFFF).
        self.a.mov_rr(Size::D, Reg::RAX, Reg::RDX);
        self.a.alu_ri(Alu::And, Size::D, Reg::RAX, 0xFFF);
        self.a.alu_rm(Alu::Add, Size::Q, Reg::RAX, Mem::base(Reg::RCX, 8));
        let m = Mem::base(Reg::RAX, 0);
        if is_write {
            let opnd = if is_imm {
                Opnd::Imm(imm_val)
            } else {
                Opnd::Reg(Reg(val_reg))
            };
            self.emit_store_at(size, m, opnd);
        } else {
            self.emit_load_at(size, None, Reg(val_reg), m);
        }
        self.a.bind(done);

        let at = self.at;
        self.stubs.push((
            miss,
            at,
            Stub::SoftTlbMiss {
                guest_pc,
                done,
                val_reg,
                imm_val,
                size: bytes as u8,
                is_write,
                unpriv,
                is_imm,
            },
        ));
    }

    fn emit(mut self) -> Result<Compiled, CodegenError> {
        // Block entry check.
        let pending = self.a.new_label();
        self.a.alu_ri(Alu::Cmp, Size::B, ctx_mem(ctx::PENDING), 0);
        self.a.jcc(Cc::Ne, pending);
        let at = self.at;
        self.stubs.push((pending, at, Stub::Pending));

        if let Some(counter) = self.cfg.counter {
            // A plain non-atomic increment; counts can be slightly low with several vCPUs. `rax` is a scratch
            // register and the flags are dead at region entry.
            self.a.mov_imm(Reg::RAX, counter, true);
            self.a.alu_ri(Alu::Add, Size::Q, Mem::base(Reg::RAX, 0), 1);
        }

        // Blocks that only leave the region are part of the branches to them, unless a plain `br` leads there.
        let mut needed = vec![false; self.r.num_blocks()];
        needed[self.sel.order[0].index()] = true;
        for &b in &self.sel.order {
            if let Some(&last) = self.r.block_insts(b).last()
                && let Inst::Br { target } = *self.r.inst(last)
            {
                needed[target.index()] = true;
            }
        }
        let mut order = self.sel.order.clone();
        order.retain(|&b| needed[b.index()] || self.only_exits(b).is_none());
        let mut slow_labels: Vec<Option<Label>> = vec![None; self.r.num_blocks()];
        for (k, &b) in order.iter().enumerate() {
            let exit = self.deferred.exits.iter().find(|e| e.block == b);
            let insts = self.r.block_insts(b);
            let has_fp = insts
                .iter()
                .any(|&v| matches!(self.r.inst(v), Inst::CallHelper { id, imm, .. } if fp::can_inline(*id, *imm)));
            let writes_fpcr = insts.iter().any(|&v| matches!(self.r.inst(v), Inst::SetFpcr { .. }));
            self.a.bind(self.labels[b.index()]);
            if let Some(exit) = exit {
                self.store_pending(exit);
            }
            if has_fp && !writes_fpcr {
                let slow = self.a.new_label();
                slow_labels[b.index()] = Some(slow);
                self.a.alu_ri(Alu::Cmp, Size::D, ctx_mem(ctx::FPCR), 0);
                self.a.jcc(Cc::Ne, slow);
            }
            self.fp_slow = writes_fpcr;
            let next = order.get(k + 1).copied();
            self.xmm = simd::XmmCache::new();
            self.fence_active = false;
            for (i, &v) in insts.iter().enumerate() {
                self.rest = &insts[i + 1..];
                self.inst(v, next)?;
            }
        }
        // Slow copies of blocks that use inline FP, reached when FPCR is not zero.
        for &b in &order {
            let Some(slow) = slow_labels[b.index()] else { continue };
            self.a.bind(slow);
            self.xmm = simd::XmmCache::new();
            self.fence_active = false;
            self.fp_slow = true;
            let r = self.r;
            let insts = r.block_insts(b);
            for (i, &v) in insts.iter().enumerate() {
                self.rest = &insts[i + 1..];
                self.inst(v, None)?;
            }
        }
        self.fp_slow = false;
        let stubs = std::mem::take(&mut self.stubs);
        for (label, at, stub) in stubs {
            self.a.bind(label);
            self.at = at;
            match stub {
                Stub::Chain { pc, site } => {
                    self.load_pc(pc);
                    self.a.store(Size::Q, ctx_mem(ctx::PC), Reg::RAX);
                    self.a.store_imm(Size::D, ctx_mem(ctx::EXIT_REASON), exit::CHAIN as i32);
                    let cross_page = (pc & !0xFFF) != (self.r.entry_pc & !0xFFF);
                    let direct = self.cfg.mem_mode == MemMode::UserDirect;
                    let imm = (cross_page as i32 * exit::CHAIN_CROSS_PAGE) | (direct as i32 * exit::CHAIN_USER_DIRECT);
                    self.a.store_imm(Size::D, ctx_mem(ctx::EXIT_IMM), imm);
                    self.a.lea_label(Reg::RAX, site);
                    self.a.store(Size::Q, ctx_mem(ctx::CHAIN_SITE), Reg::RAX);
                }
                Stub::Indirect => {
                    self.a.store(Size::Q, ctx_mem(ctx::PC), Reg::RAX);
                    self.a
                        .store_imm(Size::D, ctx_mem(ctx::EXIT_REASON), exit::INDIRECT as i32);
                }
                Stub::Pending => {
                    self.load_pc(self.r.entry_pc);
                    self.a.store(Size::Q, ctx_mem(ctx::PC), Reg::RAX);
                    self.a
                        .store_imm(Size::D, ctx_mem(ctx::EXIT_REASON), exit::PENDING as i32);
                }
                Stub::FpCold {
                    id,
                    imm,
                    arg0,
                    arg1,
                    vreg,
                    gpr,
                    clear_only,
                    done,
                } => {
                    self.emit_fp_cold(id, imm, arg0, arg1, vreg, gpr, clear_only, done);
                }
                Stub::AlignFault {
                    guest_pc,
                    size,
                    is_write,
                    kind,
                } => {
                    // A non-canonical load raises #GP. The handler decodes this entry, takes the VA from RDX
                    // (which still holds the original guest address), and raises the exception of `kind`.
                    self.a.mov_imm(Reg::RCX, 0x0000_8000_0000_0000, false);
                    let rip_offset = self.a.pos();
                    self.a.load(Size::Q, Reg::RAX, Mem::base(Reg::RCX, 0));
                    let next_rip_offset = self.a.pos();
                    self.a.ud2();
                    self.push_fault_site(FaultSite {
                        rip_offset,
                        next_rip_offset,
                        guest_pc,
                        disp: 0,
                        imm_val: 0,
                        base_reg: 0xFF,
                        index_reg: 0xFF,
                        scale: 1,
                        val_reg: 0xFF,
                        size,
                        is_write,
                        sign_extend: false,
                        sign_extend_to_32: false,
                        va_in_rdx: true,
                        pair_va_in_slot: false,
                        unpriv: false,
                        is_imm: false,
                        atomic_op: kind,
                        aux_reg: 0xFF,
                        recovery: 0,
                    });
                }
                Stub::SoftTlbMiss {
                    guest_pc,
                    done,
                    val_reg,
                    imm_val,
                    size,
                    is_write,
                    unpriv,
                    is_imm,
                } => {
                    self.a.int(SOFT_TLB_INT);
                    let rip_offset = self.a.pos();
                    self.a.ud2();
                    let next_rip_offset = self.a.label_offset(done).expect("done label bound");
                    self.push_fault_site(FaultSite {
                        rip_offset,
                        next_rip_offset,
                        guest_pc,
                        disp: 0,
                        imm_val,
                        base_reg: 0xFF,
                        index_reg: 0xFF,
                        scale: 1,
                        val_reg,
                        size,
                        is_write,
                        sign_extend: false,
                        sign_extend_to_32: false,
                        va_in_rdx: true,
                        pair_va_in_slot: false,
                        unpriv,
                        is_imm,
                        atomic_op: 0,
                        aux_reg: 0xFF,
                        recovery: 0,
                    });
                }
            }
            if !matches!(
                stub,
                Stub::SoftTlbMiss { .. } | Stub::AlignFault { .. } | Stub::FpCold { .. }
            ) {
                self.a.jmp_indirect(ctx_mem(ctx::EPILOGUE));
            }
        }
        let records = self.recovery_records();
        let chain_sites = self.chain_sites;
        let mut fault_sites = self.fault_sites;
        let mut code = self.a.finish().map_err(|e| unsupported(format!("assembler: {e:?}")))?;
        let text_size = code.len();
        for (site, at) in fault_sites.iter_mut().zip(records.offsets) {
            site.recovery = at.map_or(0, |at| (text_size + at) as u32);
        }
        code.extend(records.bytes);
        Ok(Compiled {
            code,
            text_size,
            chain_sites,
            fault_sites,
        })
    }

    fn inst(&mut self, v: Value, next: Option<Block>) -> Result<(), CodegenError> {
        let kind = self.sel.kind[v.index()];
        if matches!(kind, Kind::Folded | Kind::Const(_)) {
            return Ok(());
        }
        if self.fused == Some(v) {
            self.fused = None;
            return Ok(());
        }
        if matches!(self.sel.kind[v.index()], Kind::Alias(_)) || self.elided[v.index()] {
            return Ok(());
        }
        self.at = self.sel.pos[v.index()];
        let inst = self.r.inst(v).clone();
        match inst {
            Inst::Const { .. } => {}
            // The context block is its location.
            Inst::GetReg { .. } if matches!(self.loc[v.index()], Loc::Spill(CTX_SLOTS..)) => {}
            Inst::GetReg { reg } => {
                let d = self.dst(v);
                let size = if self.sel.narrow[v.index()] { Size::D } else { Size::Q };
                self.a.load(size, d, ctx_mem(ctx::reg(reg)));
                self.finish(v, d);
            }
            Inst::SetReg { reg, value } => {
                self.store_reg(ctx::reg(reg), value);
            }
            Inst::GetFlags => {
                // Not folded: build the nibble N<<3 | Z<<2 | C<<1 | V.
                let d = self.dst(v);
                self.a.movzx(Size::D, Size::W, Reg::RAX, Rm::Mem(ctx_mem(ctx::FLAGS)));
                self.packed_to_nibble(d);
                self.finish(v, d);
            }
            Inst::SetFlags { flags } => self.set_flags(flags),
            Inst::GetVregHalf { reg, hi } => {
                let d = self.dst(v);
                self.a.load(Size::Q, d, ctx_mem(ctx::vreg_half(reg, hi)));
                self.finish(v, d);
            }
            Inst::SetVregHalf { reg, hi, value } => {
                self.xmm.half_written(reg);
                let m = ctx_mem(ctx::vreg_half(reg, hi));
                match self.opnd(value, Reg::RAX) {
                    Opnd::Imm(i) => self.a.store_imm(Size::Q, m, i),
                    Opnd::Reg(r) => self.a.store(Size::Q, m, r),
                    Opnd::Mem(_) => {
                        let r = self.reg(value, Reg::RAX);
                        self.a.store(Size::Q, m, r);
                    }
                }
            }
            Inst::GetPcPage => {
                let d = self.dst(v);
                self.a.load(Size::Q, d, ctx_mem(ctx::PC_PAGE));
                self.finish(v, d);
            }
            Inst::GetFpcr => {
                let d = self.dst(v);
                self.a.load(Size::D, d, ctx_mem(ctx::FPCR));
                self.finish(v, d);
            }
            Inst::SetFpcr { value } => {
                let r = self.reg(value, Reg::RAX);
                self.a.store(Size::D, ctx_mem(ctx::FPCR), r);
            }
            Inst::GetFpsr => {
                self.emit_fold_mxcsr();
                let d = self.dst(v);
                self.a.load(Size::D, d, ctx_mem(ctx::FPSR));
                self.finish(v, d);
            }
            Inst::SetFpsr { value } => {
                let r = self.reg(value, Reg::RAX);
                self.a.store(Size::D, ctx_mem(ctx::FPSR), r);
                self.emit_clear_mxcsr();
            }
            Inst::GetCasOld { hi } => {
                let d = self.dst(v);
                self.a
                    .load(Size::Q, d, ctx_mem(if hi { ctx::CAS_OLD_HI } else { ctx::CAS_OLD_LO }));
                self.finish(v, d);
            }
            Inst::CallHelper { id, imm, arg0, arg1 } => {
                if self.inline_fp_helper(v, id, imm, arg0, arg1) {
                    return Ok(());
                }
                if self.inline_helper(v, id, imm, arg0, arg1) {
                    return Ok(());
                }
                self.xmm = simd::XmmCache::new();
                self.emit_fold_mxcsr();
                self.move_into(Reg::RCX, arg0);
                self.move_into(Reg::RDX, arg1);
                let packed = ((id as u64) << 32) | (imm as u64);
                self.a.mov_imm(Reg::RAX, packed, false);
                self.a.call_indirect(ctx_mem(ctx::HELPER_FN));
                let d = self.dst(v);
                if d != Reg::RAX {
                    self.a.mov_rr(Size::Q, d, Reg::RAX);
                }
                self.finish(v, d);
            }
            Inst::SetExcl {
                addr,
                val_lo,
                val_hi,
                size,
            } => {
                let r = self.reg(addr, Reg::RAX);
                self.a.store(Size::Q, ctx_mem(ctx::EXCL_ADDR), r);
                let lo = self.reg(val_lo, Reg::RCX);
                self.a.store(Size::Q, ctx_mem(ctx::EXCL_VAL_LO), lo);
                let hi = self.reg(val_hi, Reg::RDX);
                self.a.store(Size::Q, ctx_mem(ctx::EXCL_VAL_HI), hi);
                self.a.store_imm(Size::B, ctx_mem(ctx::EXCL_SIZE), size as i32);
            }
            Inst::Sev => {
                self.a.store_imm(Size::B, ctx_mem(ctx::EVENT), 1);
            }
            Inst::CheckAlign { addr, check } => self.emit_check_align(v, addr, check),
            Inst::Clrex => {
                self.a.store_imm(Size::Q, ctx_mem(ctx::EXCL_ADDR), -1);
            }
            Inst::StoreExcl {
                addr,
                val_lo,
                val_hi,
                size,
                ord,
            } => self.emit_store_excl(v, addr, val_lo, val_hi, size, ord),
            Inst::AtomicRmw { op, addr, value, ord } => self.emit_atomic_rmw(v, op, addr, value, ord),
            Inst::CmpXchg {
                addr,
                expected,
                desired,
                ord,
            } => self.emit_cmpxchg(v, addr, expected, desired, ord),
            Inst::CasPair {
                addr,
                exp_lo,
                exp_hi,
                des_lo,
                des_hi,
                size,
                ord,
            } => self.emit_cas_pair(v, addr, exp_lo, exp_hi, des_lo, des_hi, size, ord),
            Inst::Unary { op, arg } => self.unary(v, op, arg)?,
            Inst::Binary { op, lhs, rhs } => self.binary(v, op, lhs, rhs)?,
            Inst::Icmp { .. } | Inst::Cond { .. } => {
                // A condition in a register: set flags, then setcc.
                let cc = self.condition(v);
                let d = self.dst(v);
                self.a.setcc(cc, d);
                self.a.movzx(Size::D, Size::B, d, Rm::Reg(d));
                self.finish(v, d);
            }
            Inst::Ext { op, arg } => self.ext(v, op, arg),
            Inst::Extract {
                arg,
                lsb,
                width,
                signed,
            } => {
                let bits = self.ty(arg).bits().max(32);
                let size = if bits == 64 { Size::Q } else { Size::D };
                let d = self.dst(v);
                if lsb == 0 && matches!(width, 8 | 16 | 32) && (width as u32) < bits && self.ty(v).bits() >= 32 {
                    let src = self.rm(arg, Reg::RCX);
                    let field = size_of_bits(width as u32);
                    if signed && self.ty(v).bits() > width as u32 {
                        self.a.movsx(size_of_bits(self.ty(v).bits()), field, d, src);
                    } else {
                        self.a.movzx(Size::D, field, d, src);
                    }
                    self.finish(v, d);
                    return Ok(());
                }
                let top = lsb as u32 + width as u32 == bits;
                if self.ty(v).bits() == bits && !top {
                    // A field below the top: rotate it down and drop the rest.
                    let low_moves = !signed && lsb == 0 && width <= 31;
                    let narrow = lsb > 0 && matches!(width, 8 | 16 | 32) && (width as u32) < bits;
                    if narrow {
                        let src = self.rm(arg, Reg::RCX);
                        self.a.rorx(size, d, src, lsb);
                        let field = size_of_bits(width as u32);
                        if signed {
                            self.a.movsx(size, field, d, Rm::Reg(d));
                        } else if width == 32 {
                            self.a.mov_rr(Size::D, d, d);
                        } else {
                            self.a.movzx(Size::D, field, d, Rm::Reg(d));
                        }
                        self.finish(v, d);
                        return Ok(());
                    }
                    if low_moves || (!signed && lsb > 0 && width <= 31) {
                        if lsb > 0 {
                            let src = self.rm(arg, Reg::RCX);
                            self.a.rorx(size, d, src, lsb);
                        } else {
                            match self.rm(arg, Reg::RCX) {
                                Rm::Reg(r) if r == d => {}
                                Rm::Reg(r) => self.a.mov_rr(Size::D, d, r),
                                Rm::Mem(m) => self.a.load(Size::D, d, m),
                            }
                        }
                        self.a.alu_ri(Alu::And, Size::D, d, ((1u32 << width) - 1) as i32);
                        self.finish(v, d);
                        return Ok(());
                    }
                }
                self.move_into(d, arg);
                let up = bits - lsb as u32 - width as u32;
                if up > 0 {
                    self.a.shift_ri(ShiftOp::Shl, size, d, up as u8);
                }
                let down = bits - width as u32;
                if down > 0 {
                    self.a
                        .shift_ri(if signed { ShiftOp::Sar } else { ShiftOp::Shr }, size, d, down as u8);
                }
                if signed && self.ty(v).bits() < bits {
                    self.mask_to(d, self.ty(v));
                }
                self.finish(v, d);
            }
            Inst::Deposit { dst, src, lsb, width } => {
                let bits = self.ty(dst).bits().max(32);
                let size = if bits == 64 { Size::Q } else { Size::D };
                let d = self.dst(v);
                if self.konst(dst) == Some(0) {
                    // `ubfiz`: two shifts put the field in place and clear everything else.
                    let up = bits - width as u32;
                    if matches!(width, 8 | 16 | 32) && up > lsb as u32 {
                        let field = self.rm(src, Reg::RCX);
                        match (width, field) {
                            (32, Rm::Reg(r)) => self.a.mov_rr(Size::D, d, r),
                            (32, Rm::Mem(m)) => self.a.load(Size::D, d, m),
                            _ => self.a.movzx(Size::D, size_of_bits(width as u32), d, field),
                        }
                        if lsb > 0 {
                            self.a.shift_ri(ShiftOp::Shl, size, d, lsb);
                        }
                        self.finish(v, d);
                        return Ok(());
                    }
                    self.move_into(d, src);
                    if up > 0 {
                        self.a.shift_ri(ShiftOp::Shl, size, d, up as u8);
                    }
                    let down = up - lsb as u32;
                    if down > 0 {
                        self.a.shift_ri(ShiftOp::Shr, size, d, down as u8);
                    }
                    self.finish(v, d);
                    return Ok(());
                }
                // rax = field in place.
                self.move_into(Reg::RAX, src);
                let up = bits - width as u32;
                if up > 0 {
                    self.a.shift_ri(ShiftOp::Shl, size, Reg::RAX, up as u8);
                }
                let down = bits - width as u32 - lsb as u32;
                if down > 0 {
                    self.a.shift_ri(ShiftOp::Shr, size, Reg::RAX, down as u8);
                }
                self.move_into(d, dst);
                let keep = (!(mask(width as u32) << lsb) & mask(self.ty(dst).bits())) as u64;
                if size == Size::D {
                    self.a.alu_ri(Alu::And, size, d, keep as u32 as i32);
                } else if fits_i32(keep) {
                    self.a.alu_ri(Alu::And, size, d, keep as i32);
                } else {
                    self.a.mov_imm(Reg::RCX, keep, true);
                    self.a.alu_rr(Alu::And, size, d, Reg::RCX);
                }
                self.a.alu_rr(Alu::Or, size, d, Reg::RAX);
                self.finish(v, d);
            }
            Inst::Select { cond, then, els } => {
                let size = self.op_size(v);
                let d = self.dst(v);
                let (then_c, els_c) = (self.konst(then), self.konst(els));
                if self.ty(v) != Type::Flags
                    && self.sel.kind[cond.index()] == Kind::Folded
                    && matches!((then_c, els_c), (Some(0), Some(1)) | (Some(1), Some(0)))
                {
                    let mut cc = self.condition(cond);
                    if then_c == Some(0) {
                        cc = cc.invert();
                    }
                    self.a.setcc(cc, d);
                    self.a.movzx(Size::D, Size::B, d, Rm::Reg(d));
                    self.finish(v, d);
                    return Ok(());
                }
                match els_c {
                    Some(k) if self.sel.packed[v.index()] => {
                        self.a.mov_imm(d, u64::from(pack_nzcv(k as u8)), true);
                    }
                    _ => self.move_into(d, els),
                }
                let cc = if self.sel.kind[cond.index()] == Kind::Folded {
                    self.condition(cond)
                } else {
                    let c = self.reg(cond, Reg::RCX);
                    self.a.test_rr(Size::D, c, c);
                    Cc::Ne
                };
                let t = self.rm(then, Reg::RDX);
                self.a.cmov(cc, if size == Size::Q { Size::Q } else { Size::D }, d, t);
                self.finish(v, d);
            }
            Inst::Adc { lhs, rhs, carry } | Inst::Sbc { lhs, rhs, carry } => {
                let sub = matches!(inst, Inst::Sbc { .. });
                let size = self.op_size(v);
                let d = self.dst(v);
                self.move_into(d, lhs);
                let c = self.reg(carry, Reg::RCX);
                let b = self.opnd(rhs, Reg::RDX);
                self.a.bt_ri(Size::D, c, 0);
                if sub {
                    self.a.cmc();
                }
                self.alu(if sub { Alu::Sbb } else { Alu::Adc }, size, d, b);
                self.finish(v, d);
            }
            Inst::AddFlags { lhs, rhs }
            | Inst::SubFlags { lhs, rhs }
            | Inst::AdcFlags { lhs, rhs, .. }
            | Inst::SbcFlags { lhs, rhs, .. } => {
                if self.sel.flags_from[v.index()].is_none() {
                    let size = self.op_size(lhs);
                    match inst {
                        Inst::SubFlags { .. } => {
                            let a = self.reg(lhs, Reg::RAX);
                            let b = self.opnd(rhs, Reg::RDX);
                            self.alu(Alu::Cmp, size, a, b);
                        }
                        Inst::AddFlags { .. } => {
                            self.move_into(Reg::RAX, lhs);
                            let b = self.opnd(rhs, Reg::RDX);
                            self.alu(Alu::Add, size, Reg::RAX, b);
                        }
                        Inst::AdcFlags { carry, .. } | Inst::SbcFlags { carry, .. } => {
                            let sub = matches!(inst, Inst::SbcFlags { .. });
                            self.move_into(Reg::RAX, lhs);
                            let c = self.reg(carry, Reg::RCX);
                            let b = self.opnd(rhs, Reg::RDX);
                            self.a.bt_ri(Size::D, c, 0);
                            if sub {
                                self.a.cmc();
                            }
                            self.alu(if sub { Alu::Sbb } else { Alu::Adc }, size, Reg::RAX, b);
                        }
                        _ => unreachable!(),
                    }
                }
                if self.sel.packed[v.index()] {
                    self.packed_flags(v, polarity(&inst));
                } else if self.sel.kind[v.index()] == Kind::Reg {
                    self.materialize_flags(v, polarity(&inst));
                }
            }
            Inst::LogicFlags { arg } => {
                if self.sel.flags_from[v.index()].is_none() {
                    let size = self.op_size(arg);
                    let a = self.reg(arg, Reg::RAX);
                    self.a.test_rr(size, a, a);
                }
                if self.sel.packed[v.index()] {
                    self.packed_flags(v, Polarity::Logic);
                } else if self.sel.kind[v.index()] == Kind::Reg {
                    self.materialize_flags(v, Polarity::Logic);
                }
            }
            Inst::FlagsPack { flags } => {
                let d = self.dst(v);
                self.move_into(d, flags);
                self.a.shift_ri(ShiftOp::Shl, Size::Q, d, 28);
                self.finish(v, d);
            }
            Inst::FlagsUnpack { arg } => {
                let d = self.dst(v);
                self.move_into(d, arg);
                self.a.shift_ri(ShiftOp::Shr, Size::Q, d, 28);
                self.a.alu_ri(Alu::And, Size::D, d, 0xF);
                self.finish(v, d);
            }
            Inst::Load { unpriv, .. } => self.emit_guest_load(v, unpriv),
            Inst::Store { value, ord, unpriv, .. } => self.emit_guest_store(v, value, ord, unpriv),
            Inst::Fence { kind } => {
                if matches!(kind, FenceKind::Full | FenceKind::Dsb) && !self.fence_active {
                    self.full_fence();
                }
                if kind == FenceKind::Dsb {
                    self.fence_active = true;
                    // `pending` is only ever stored to, never read-modify-written: other vCPUs store to it too.
                    let done = self.a.new_label();
                    self.a.alu_ri(Alu::Cmp, Size::B, ctx_mem(ctx::DSB_WAIT), 0);
                    self.a.jcc(Cc::E, done);
                    self.a.store_imm(Size::B, ctx_mem(ctx::DSB_WAIT), 2);
                    self.a.store_imm(Size::B, ctx_mem(ctx::PENDING), 1);
                    self.a.bind(done);
                }
            }
            Inst::Br { target } => {
                if Some(target) != next {
                    self.a.jmp(self.labels[target.index()]);
                }
            }
            Inst::CondBr { cond, then, els } => {
                let cc = if self.sel.kind[cond.index()] == Kind::Folded {
                    self.condition(cond)
                } else {
                    let c = self.reg(cond, Reg::RCX);
                    self.a.test_rr(Size::D, c, c);
                    Cc::Ne
                };
                let invert = Some(then) == next
                    || (Some(els) != next && self.only_exits(then).is_none() && self.only_exits(els).is_some());
                let (cc, away, near) = if invert {
                    (cc.invert(), els, then)
                } else {
                    (cc, then, els)
                };
                match self.only_exits(away) {
                    Some(pc) => self.chained_exit(Some(cc), pc),
                    None => self.a.jcc(cc, self.labels[away.index()]),
                }
                if Some(near) != next {
                    match self.only_exits(near) {
                        Some(pc) => self.chained_exit(None, pc),
                        None => self.a.jmp(self.labels[near.index()]),
                    }
                }
            }
            // The same code may run at several addresses, and what is mapped at an offset outside this page differs
            // between them, so such an exit cannot be chained.
            Inst::ExitDirect { pc } if !self.can_chain(pc) => {
                self.load_pc(pc);
                self.exit_to_rax();
            }
            Inst::ExitDirect { pc } => self.chained_exit(None, pc),
            Inst::ExitIndirect { target } => {
                self.move_into(Reg::RAX, target);
                self.exit_to_rax();
            }
            Inst::ExitException { kind, pc, imm } => {
                let index = ExceptionKind::ALL.iter().position(|&k| k == kind).expect("listed") as u32;
                self.load_pc(pc);
                self.a.store(Size::Q, ctx_mem(ctx::PC), Reg::RAX);
                self.a.store_imm(
                    Size::D,
                    ctx_mem(ctx::EXIT_REASON),
                    (exit::EXCEPTION | index << 8) as i32,
                );
                self.a.store_imm(Size::D, ctx_mem(ctx::EXIT_IMM), imm as i32);
                self.a.jmp_indirect(ctx_mem(ctx::EPILOGUE));
            }
        }
        Ok(())
    }

    /// The same code may run at several addresses, and what is mapped at an offset outside this page differs between
    /// them, so such an exit cannot be chained.
    fn can_chain(&self, pc: u64) -> bool {
        !(self.r.relocatable && pc >= 0x1000 || !self.cfg.chain_cross_page && (pc ^ self.r.entry_pc) & !0xFFF != 0)
    }

    /// The target of a block that does nothing but leave the region through a chained jump. A conditional branch to
    /// such a block becomes that jump.
    fn only_exits(&self, b: Block) -> Option<u64> {
        if self
            .deferred
            .exits
            .iter()
            .any(|e| e.block == b && self.deferred.pending(e.at).next().is_some())
        {
            return None;
        }
        match *self.r.block_insts(b) {
            [v] => match *self.r.inst(v) {
                Inst::ExitDirect { pc } if self.can_chain(pc) => Some(pc),
                _ => None,
            },
            _ => None,
        }
    }

    /// Stores the deferred writes that a side exit needs, at the start of its cold block.
    fn store_pending(&mut self, exit: &SideExit) {
        // Flags first: they may still be in EFLAGS, which the stores do not change.
        let deferred = self.deferred;
        let is_reg = |what: &What| matches!(what, What::Reg { .. });
        let flags = deferred.pending(exit.at).filter(|item| !is_reg(&item.what));
        let regs = deferred.pending(exit.at).filter(|item| is_reg(&item.what));
        for what in flags.chain(regs).map(|item| item.what) {
            match what {
                What::Reg { reg, value } => self.store_reg(abi::ctx::REGS + 8 * i32::from(reg), value),
                What::ConstFlags(nzcv) => {
                    self.a
                        .store_imm(Size::W, ctx_mem(ctx::FLAGS), i32::from(pack_nzcv(nzcv) as i16));
                }
                What::Flags { producer, op, a, b } => {
                    if exit.eflags != Some(producer) {
                        self.flags_again(op, a, b);
                    }
                    self.pack_eflags(polarity(self.r.inst(producer)));
                    self.a.store(Size::W, ctx_mem(ctx::FLAGS), Reg::RAX);
                }
            }
        }
    }

    /// Computes the flags of an earlier instruction again. Overwrites `rax` and `rdx`.
    fn flags_again(&mut self, op: FlagsOp, a: Value, b: Option<Value>) {
        let size = self.op_size(a);
        self.move_into(Reg::RAX, a);
        let Some(b) = b else {
            self.a.test_rr(size, Reg::RAX, Reg::RAX);
            return;
        };
        let b = self.opnd(b, Reg::RDX);
        match op {
            FlagsOp::Add => self.alu(Alu::Add, size, Reg::RAX, b),
            FlagsOp::AddResult => {
                self.alu(Alu::Sub, size, Reg::RAX, b);
                self.alu(Alu::Add, size, Reg::RAX, b);
            }
            FlagsOp::Sub => self.alu(Alu::Cmp, size, Reg::RAX, b),
            FlagsOp::SubResult => {
                self.alu(Alu::Add, size, Reg::RAX, b);
                self.alu(Alu::Cmp, size, Reg::RAX, b);
            }
            FlagsOp::Logic => self.a.test_rr(size, Reg::RAX, Reg::RAX),
        }
    }

    fn store_reg(&mut self, offset: i32, value: Value) {
        let m = ctx_mem(offset);
        match self.opnd(value, Reg::RAX) {
            Opnd::Imm(i) => self.a.store_imm(Size::Q, m, i),
            Opnd::Reg(r) => self.a.store(Size::Q, m, r),
            Opnd::Mem(_) => {
                let r = self.reg(value, Reg::RAX);
                self.a.store(Size::Q, m, r);
            }
        }
    }

    /// Builds the recovery records of all fault sites.
    fn recovery_records(&self) -> Records {
        let mut records = Records {
            bytes: Vec::with_capacity(8 * self.fault_sites.len()),
            offsets: Vec::with_capacity(self.fault_sites.len()),
        };
        // Accesses next to each other often have the same record. For each distinct one: its items, as a range of
        // `items`, and its offset.
        let mut recent: Vec<(std::ops::Range<usize>, usize)> = Vec::new();
        let mut items: Vec<recovery::Item> = Vec::new();
        for (site, &at) in self.fault_sites.iter().zip(&self.fault_positions) {
            let source = |v: Value| match (self.konst(v), self.loc[v.index()]) {
                (Some(c), _) => Source::Imm(c),
                // `cmpxchg8b` and `cmpxchg16b` use `rbx`, whose value is saved.
                (_, Loc::Reg(Reg::RBX)) if site.pair_va_in_slot => Source::Slot(SCRATCH_SLOT_RBX as u8),
                (_, Loc::Reg(r)) => Source::Reg(r.0),
                (_, Loc::Spill(s @ CTX_SLOTS..)) => Source::Guest((s - CTX_SLOTS) as u8),
                (_, Loc::Spill(s)) => Source::Slot(s as u8),
                (_, Loc::None) => panic!("{v:?} has no location"),
            };
            let start = items.len();
            items.extend(self.deferred.pending(at).map(|item| match item.what {
                What::Reg { reg, value } => recovery::Item::Reg {
                    reg,
                    value: source(value),
                },
                What::ConstFlags(nzcv) => recovery::Item::ConstFlags(nzcv),
                What::Flags { op, a, b, .. } => recovery::Item::Flags {
                    op,
                    wide: self.ty(a).bits() > 32,
                    a: source(a),
                    b: b.map_or(Source::Imm(0), source),
                },
            }));
            let new = &items[start..];
            if new.is_empty() {
                records.offsets.push(None);
            } else if let Some((_, offset)) = recent.iter().rev().take(4).find(|(r, _)| items[r.clone()] == *new) {
                records.offsets.push(Some(*offset));
                items.truncate(start);
            } else {
                let offset = records.bytes.len();
                recovery::encode(new, &mut records.bytes);
                records.offsets.push(Some(offset));
                recent.push((start..items.len(), offset));
            }
        }
        records
    }

    /// Leaves the region to the guest address `pc` (if `cc` holds) with a jump that the runtime can aim at the target's
    /// code. It patches the `rel32` field with one atomic store of the aligned 8 bytes around it, so the field does
    /// not cross an 8-byte boundary.
    fn chained_exit(&mut self, cc: Option<Cc>, pc: u64) {
        let stub = self.a.new_label();
        let at = match cc {
            None => {
                self.a.keep_in_qword(1);
                self.a.jmp_rel32(stub)
            }
            Some(cc) => {
                self.a.keep_in_qword(2);
                self.a.jcc_rel32(cc, stub)
            }
        };
        let site = self.a.new_label();
        self.a.bind_at(site, at);
        let at = self.at;
        self.stubs.push((stub, at, Stub::Chain { pc, site }));
        self.chain_sites.push((at, pc));
    }

    /// Loads the guest address that `pc` (an address stored in the region) stands for into `rax`.
    fn load_pc(&mut self, pc: u64) {
        if !self.r.relocatable {
            self.a.mov_imm(Reg::RAX, pc, false);
            return;
        }
        // Offsets come from direct branches, which reach at most 128 MiB.
        let offset = i32::try_from(pc as i64).expect("branch offset fits in 32 bits");
        self.a.load(Size::Q, Reg::RAX, ctx_mem(ctx::PC_PAGE));
        if offset != 0 {
            self.a.alu_ri(Alu::Add, Size::Q, Reg::RAX, offset);
        }
    }

    /// Leaves the region to the guest address in `rax`, through the lookup table.
    fn exit_to_rax(&mut self) {
        // Entry `(pc >> 2) % LOOKUP_ENTRIES` of 16 bytes: the masked PC is already a quarter of its offset.
        self.a.mov_rr(Size::D, Reg::RCX, Reg::RAX);
        self.a
            .alu_ri(Alu::And, Size::D, Reg::RCX, ((abi::LOOKUP_ENTRIES - 1) << 2) as i32);
        self.a.load(Size::Q, Reg::RDX, ctx_mem(ctx::LOOKUP));
        let entry = Mem::indexed(Some(Reg::RDX), Reg::RCX, 4, 0);
        self.a.alu_rm(Alu::Cmp, Size::Q, Reg::RAX, entry);
        let miss = self.a.new_label();
        self.a.jcc(Cc::Ne, miss);
        if self.r.relocatable {
            self.a.alu_ri(Alu::And, Size::Q, Reg::RAX, -0x1000);
            self.a.store(Size::Q, ctx_mem(ctx::PC_PAGE), Reg::RAX);
        }
        self.a.jmp_indirect(Mem { disp: 8, ..entry });
        let at = self.at;
        self.stubs.push((miss, at, Stub::Indirect));
    }

    /// Zero-extends the low `ty.bits()` bits of `d` in place (for `i1`/`i8`/`i16` results of wider operations).
    fn mask_to(&mut self, d: Reg, ty: Type) {
        match ty.bits() {
            1 => self.a.alu_ri(Alu::And, Size::D, d, 1),
            8 => self.a.movzx(Size::D, Size::B, d, Rm::Reg(d)),
            16 => self.a.movzx(Size::D, Size::W, d, Rm::Reg(d)),
            32 => self.a.mov_rr(Size::D, d, d),
            _ => {}
        }
    }

    fn unary(&mut self, v: Value, op: UnaryOp, arg: Value) -> Result<(), CodegenError> {
        let ty = self.ty(v);
        if ty == Type::I1 && op == UnaryOp::Not {
            let d = self.dst(v);
            self.move_into(d, arg);
            self.a.alu_ri(Alu::Xor, Size::D, d, 1);
            self.finish(v, d);
            return Ok(());
        }
        if !matches!(ty, Type::I32 | Type::I64) {
            return Err(unsupported(format!("{op} on {ty}")));
        }
        let size = self.op_size(v);
        let d = self.dst(v);
        match op {
            UnaryOp::Not | UnaryOp::Neg => {
                self.move_into(d, arg);
                self.a
                    .unary(if op == UnaryOp::Not { Unary::Not } else { Unary::Neg }, size, d);
            }
            UnaryOp::Clz | UnaryOp::Ctz | UnaryOp::Popcnt => {
                let src = self.rm(arg, Reg::RCX);
                match op {
                    UnaryOp::Clz => self.a.lzcnt(size, d, src),
                    UnaryOp::Ctz => self.a.tzcnt(size, d, src),
                    _ => self.a.popcnt(size, d, src),
                }
            }
            UnaryOp::Bswap => {
                self.move_into(d, arg);
                self.a.bswap(size, d);
            }
            UnaryOp::Rbit if self.cfg.host.gfni => {
                // Reverse the bits within each byte, then the bytes. The matrix may overwrite `rax`.
                self.xmm.tick();
                let matrix = self.vconst(u128::from(BIT_REVERSE) << 64 | u128::from(BIT_REVERSE));
                let src = self.rm(arg, Reg::RCX);
                let x = Xmm(0);
                self.a.mov_to_xmm(size, x, src);
                self.a.sse_imm(SseImm::Gf2p8affineqb, x, matrix, 0);
                self.a.xmm_to_gpr(size, d, x);
                self.a.bswap(size, d);
            }
            UnaryOp::Rbit => {
                self.move_into(d, arg);
                self.a.bswap(size, d);
                for (m, s) in [
                    (0x0F0F_0F0F_0F0F_0F0Fu64, 4u8),
                    (0x3333_3333_3333_3333, 2),
                    (0x5555_5555_5555_5555, 1),
                ] {
                    let m = if size == Size::D { m & 0xffff_ffff } else { m };
                    self.a.mov_imm(Reg::RAX, m, false);
                    self.a.mov_rr(size, Reg::RCX, d);
                    self.a.shift_ri(ShiftOp::Shr, size, Reg::RCX, s);
                    self.a.alu_rr(Alu::And, size, Reg::RCX, Reg::RAX);
                    self.a.alu_rr(Alu::And, size, d, Reg::RAX);
                    self.a.shift_ri(ShiftOp::Shl, size, d, s);
                    self.a.alu_rr(Alu::Or, size, d, Reg::RCX);
                }
            }
        }
        self.finish(v, d);
        Ok(())
    }

    fn binary(&mut self, v: Value, op: BinaryOp, lhs: Value, rhs: Value) -> Result<(), CodegenError> {
        let ty = self.ty(v);
        let boolean = ty == Type::I1 && matches!(op, BinaryOp::And | BinaryOp::Or | BinaryOp::Xor);
        if !matches!(ty, Type::I32 | Type::I64) && !boolean {
            return Err(unsupported(format!("{op} on {ty}")));
        }
        let size = self.op_size(v);
        let bits = ty.bits();
        let d = self.dst(v);
        // `d` may be the register of `rhs`, which moving `lhs` there would overwrite.
        let (lhs, rhs) = if is_commutative(op) && self.loc[rhs.index()] == Loc::Reg(d) {
            (rhs, lhs)
        } else {
            (lhs, rhs)
        };
        if !boolean && self.lea(v, op, lhs, rhs) {
            self.finish(v, d);
            return Ok(());
        }
        match op {
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::And | BinaryOp::Or | BinaryOp::Xor => {
                let alu = match op {
                    BinaryOp::Add => Alu::Add,
                    BinaryOp::Sub => Alu::Sub,
                    BinaryOp::And => Alu::And,
                    BinaryOp::Or => Alu::Or,
                    _ => Alu::Xor,
                };
                self.move_into(d, lhs);
                let b = self.opnd(rhs, Reg::RCX);
                self.alu(alu, size, d, b);
            }
            BinaryOp::Andn => {
                // lhs & !rhs = andn(rhs, lhs)
                let b = self.reg(rhs, Reg::RCX);
                let a = self.rm(lhs, Reg::RDX);
                self.a.andn(size, d, b, a);
            }
            BinaryOp::Mul => {
                self.move_into(d, lhs);
                let b = self.rm(rhs, Reg::RCX);
                self.a.imul_rr(size, d, b);
            }
            BinaryOp::Umulh | BinaryOp::Smulh => {
                self.move_into(Reg::RAX, lhs);
                let b = self.rm(rhs, Reg::RCX);
                self.a
                    .unary(if op == BinaryOp::Umulh { Unary::Mul } else { Unary::Imul }, size, b);
                self.a.mov_rr(size, d, Reg::RDX);
            }
            BinaryOp::Udiv | BinaryOp::Sdiv => {
                let b = self.reg(rhs, Reg::RCX);
                self.move_into(Reg::RAX, lhs);
                let (zero, neg, done) = (self.a.new_label(), self.a.new_label(), self.a.new_label());
                self.a.test_rr(size, b, b);
                self.a.jcc(Cc::E, zero);
                if op == BinaryOp::Sdiv {
                    self.a.alu_ri(Alu::Cmp, size, b, -1);
                    self.a.jcc(Cc::E, neg);
                    self.a.cqo(size);
                    self.a.unary(Unary::Idiv, size, b);
                } else {
                    self.a.alu_rr(Alu::Xor, Size::D, Reg::RDX, Reg::RDX);
                    self.a.unary(Unary::Div, size, b);
                }
                self.a.mov_rr(size, d, Reg::RAX);
                self.a.jmp(done);
                self.a.bind(zero);
                self.a.alu_rr(Alu::Xor, Size::D, d, d);
                if op == BinaryOp::Sdiv {
                    self.a.jmp(done);
                    self.a.bind(neg);
                    self.a.mov_rr(size, d, Reg::RAX);
                    self.a.unary(Unary::Neg, size, d);
                } else {
                    self.a.bind(neg);
                }
                self.a.bind(done);
            }
            BinaryOp::Shl | BinaryOp::Lshr | BinaryOp::Ashr | BinaryOp::Ror => {
                if let Some(c) = self.konst(rhs) {
                    let amt = (c % bits as u64) as u8;
                    if op == BinaryOp::Ror {
                        let src = self.rm(lhs, Reg::RCX);
                        self.a.rorx(size, d, src, amt);
                    } else {
                        self.move_into(d, lhs);
                        if amt != 0 {
                            let sop = match op {
                                BinaryOp::Shl => ShiftOp::Shl,
                                BinaryOp::Lshr => ShiftOp::Shr,
                                _ => ShiftOp::Sar,
                            };
                            self.a.shift_ri(sop, size, d, amt);
                        }
                    }
                } else if op == BinaryOp::Ror {
                    self.move_into(Reg::RCX, rhs);
                    self.move_into(d, lhs);
                    self.a.shift_cl(ShiftOp::Ror, size, d);
                } else {
                    let count = self.reg(rhs, Reg::RCX);
                    let src = self.rm(lhs, Reg::RDX);
                    let x = match op {
                        BinaryOp::Shl => ShiftX::Shlx,
                        BinaryOp::Lshr => ShiftX::Shrx,
                        _ => ShiftX::Sarx,
                    };
                    self.a.shiftx(x, size, d, src, count);
                }
            }
        }
        self.finish(v, d);
        Ok(())
    }

    /// Computes `v` with one `lea`, where that saves an instruction and nothing reads the flags of `v`.
    fn lea(&mut self, v: Value, op: BinaryOp, lhs: Value, rhs: Value) -> bool {
        let size = self.op_size(v);
        let d = self.dst(v);
        // An `add` with a shift folded into it has to be an `lea`.
        for (shifted, other) in [(rhs, lhs), (lhs, rhs)] {
            if op == BinaryOp::Add
                && self.sel.kind[shifted.index()] == Kind::Folded
                && let Some((index, scale)) = self.sel.scaled(self.r, shifted)
            {
                let base = self.reg(other, Reg::RCX);
                let index = self.reg(index, Reg::RDX);
                self.a.lea(size, d, Mem::indexed(Some(base), index, scale, 0));
                return true;
            }
        }
        // With `lhs` in `d` already, the two-operand form is one instruction too.
        if self.sel.needs_flags[v.index()] || self.konst(lhs).is_some() || self.loc[lhs.index()] == Loc::Reg(d) {
            return false;
        }
        let m = match (op, self.konst(rhs)) {
            (BinaryOp::Shl, Some(k @ 1..=3)) => {
                let x = self.reg(lhs, Reg::RCX);
                if k == 1 {
                    Mem::indexed(Some(x), x, 1, 0)
                } else {
                    Mem::indexed(None, x, 1 << k, 0)
                }
            }
            (BinaryOp::Add | BinaryOp::Sub, Some(c)) => {
                // The low 32 bits of the constant are all that a 32-bit operation sees.
                let c = if size == Size::D {
                    c as u32 as i32 as i64
                } else {
                    c as i64
                };
                let c = if op == BinaryOp::Sub { c.wrapping_neg() } else { c };
                let Ok(disp) = i32::try_from(c) else {
                    return false;
                };
                Mem::base(self.reg(lhs, Reg::RCX), disp)
            }
            (BinaryOp::Add, None) if self.loc[rhs.index()] != Loc::Reg(d) => {
                let a = self.reg(lhs, Reg::RCX);
                let b = self.reg(rhs, Reg::RDX);
                Mem::indexed(Some(a), b, 1, 0)
            }
            _ => return false,
        };
        self.a.lea(size, d, m);
        true
    }

    fn ext(&mut self, v: Value, op: ExtOp, arg: Value) {
        let (from, to) = (self.ty(arg), self.ty(v));
        let d = self.dst(v);
        match op {
            ExtOp::Zext => self.move_into(d, arg),
            ExtOp::Trunc => {
                let src = self.rm(arg, Reg::RCX);
                match (to.bits(), src) {
                    (32, Rm::Reg(r)) => self.a.mov_rr(Size::D, d, r),
                    (32, Rm::Mem(m)) => self.a.load(Size::D, d, m),
                    (8 | 16, _) => self.a.movzx(Size::D, size_of_bits(to.bits()), d, src),
                    _ => {
                        self.move_into(d, arg);
                        self.mask_to(d, to);
                    }
                }
            }
            ExtOp::Sext => {
                let dsize = if to.bits() > 32 { Size::Q } else { Size::D };
                match from.bits() {
                    1 => {
                        self.move_into(d, arg);
                        self.a.unary(Unary::Neg, dsize, d);
                    }
                    8 | 16 | 32 => {
                        let src = self.rm(arg, Reg::RCX);
                        let ssize = size_of_bits(from.bits());
                        if ssize == Size::D && dsize == Size::D {
                            self.move_into(d, arg);
                        } else {
                            self.a.movsx(dsize, ssize, d, src);
                        }
                    }
                    _ => self.move_into(d, arg),
                }
                if to.bits() < 32 {
                    self.mask_to(d, to);
                }
            }
        }
        self.finish(v, d);
    }

    /// Sets EFLAGS for condition `c` (an `icmp` or `cond`) and returns the x86 condition that holds when it is
    /// true. Uses `rax`, `rcx`, `rdx` as scratch.
    fn condition(&mut self, c: Value) -> Cc {
        match *self.r.inst(c) {
            Inst::Icmp { cc, lhs, rhs } => {
                if let Some(&(arg, bit)) = self.sel.bit_test[c.index()].as_ref() {
                    let size = size_of_bits(self.ty(arg).bits());
                    let a = self.reg(arg, Reg::RCX);
                    self.a.bt_ri(size, a, bit);
                    return if cc == IntCC::Eq { Cc::Ae } else { Cc::B };
                }
                if self.sel.zero_from[c.index()].is_some() {
                    return if cc == IntCC::Eq { Cc::E } else { Cc::Ne };
                }
                let size = size_of_bits(self.ty(lhs).bits());
                let (lhs, rhs, cc) = if self.konst(lhs).is_some() && self.konst(rhs).is_none() {
                    (rhs, lhs, cc.swap())
                } else {
                    (lhs, rhs, cc)
                };
                let a = self.reg(lhs, Reg::RCX);
                let b = self.opnd(rhs, Reg::RDX);
                match (b, size) {
                    // The same flags, one byte shorter.
                    (Opnd::Imm(0), _) => self.a.test_rr(size, a, a),
                    (Opnd::Imm(i), _) => self.a.alu_ri(Alu::Cmp, size, a, i),
                    (Opnd::Reg(r), _) => self.a.alu_rr(Alu::Cmp, size, a, r),
                    (Opnd::Mem(m), _) => self.a.alu_rm(Alu::Cmp, size, a, m),
                }
                icmp_cc(cc)
            }
            Inst::Cond { flags, cc } => match self.sel.kind[flags.index()] {
                Kind::Eflags => eflags_cc(polarity(self.r.inst(flags)), cc).expect("checked in selection"),
                Kind::Folded => self.cond_from_context(cc),
                _ if self.sel.packed[flags.index()] => {
                    eflags_cc(polarity(self.r.inst(flags)), cc).expect("checked in selection")
                }
                _ => {
                    let f = self.reg(flags, Reg::RDX);
                    self.cond_from_nibble(f, cc)
                }
            },
            Inst::Binary { op, lhs, rhs } => {
                if op == BinaryOp::And {
                    let a = self.reg(lhs, Reg::RCX);
                    let b = self.reg(rhs, Reg::RDX);
                    self.a.test_rr(Size::D, a, b);
                    return Cc::Ne;
                }
                match *self.r.inst(lhs) {
                    // `!x | y` over booleans is `y >= x`.
                    Inst::Unary { op: UnaryOp::Not, arg } if self.sel.kind[lhs.index()] == Kind::Folded => {
                        let x = self.reg(arg, Reg::RCX);
                        let y = self.reg(rhs, Reg::RDX);
                        self.a.alu_rr(Alu::Cmp, Size::D, y, x);
                        Cc::Ae
                    }
                    _ => {
                        self.move_into(Reg::RAX, lhs);
                        let y = self.reg(rhs, Reg::RDX);
                        self.a.alu_rr(Alu::Or, Size::D, Reg::RAX, y);
                        Cc::Ne
                    }
                }
            }
            _ => unreachable!("not a condition"),
        }
    }

    fn cond_from_context(&mut self, cc: Cond) -> Cc {
        let mem = ctx_mem(ctx::FLAGS);
        let high = ctx_mem(ctx::FLAGS + 1);
        let mut test = |bits: u16, zero, nonzero, cond| {
            self.a.test_ri(Size::B, high, i32::from((bits >> 8) as i8));
            if cc == cond { zero } else { nonzero }
        };
        match cc {
            Cond::Eq | Cond::Ne => test(PACKED_Z, Cc::E, Cc::Ne, Cond::Ne),
            Cond::Cs | Cond::Cc => test(PACKED_NOT_C, Cc::E, Cc::Ne, Cond::Cs),
            Cond::Mi | Cond::Pl => test(PACKED_N, Cc::E, Cc::Ne, Cond::Pl),
            Cond::Hi | Cond::Ls => test(PACKED_Z | PACKED_NOT_C, Cc::E, Cc::Ne, Cond::Hi),
            Cond::Vs | Cond::Vc => {
                self.a.alu_ri(Alu::Cmp, Size::B, mem, 0);
                if cc == Cond::Vs { Cc::Ne } else { Cc::E }
            }
            Cond::Ge | Cond::Lt | Cond::Gt | Cond::Le => {
                // Back into EFLAGS: `1 + 127` overflows, `0 + 127` does not, and `sahf` keeps OF.
                self.a.movzx(Size::D, Size::W, Reg::RAX, Rm::Mem(mem));
                self.a.alu_ri(Alu::Add, Size::B, Reg::RAX, 127);
                self.a.sahf();
                match cc {
                    Cond::Ge => Cc::Ge,
                    Cond::Lt => Cc::L,
                    Cond::Gt => Cc::G,
                    _ => Cc::Le,
                }
            }
            Cond::Al | Cond::Nv => {
                self.a.alu_rr(Alu::Xor, Size::D, Reg::RAX, Reg::RAX);
                Cc::E
            }
        }
    }

    fn cond_from_nibble(&mut self, f: Reg, cc: Cond) -> Cc {
        let bit = |cc| match cc {
            Cond::Eq | Cond::Ne => 4,
            Cond::Cs | Cond::Cc => 2,
            Cond::Mi | Cond::Pl => 8,
            _ => 1,
        };
        match cc {
            Cond::Eq | Cond::Ne | Cond::Cs | Cond::Cc | Cond::Mi | Cond::Pl | Cond::Vs | Cond::Vc => {
                self.a.test_ri(Size::D, f, bit(cc));
                if matches!(cc, Cond::Eq | Cond::Cs | Cond::Mi | Cond::Vs) {
                    Cc::Ne
                } else {
                    Cc::E
                }
            }
            Cond::Hi | Cond::Ls => {
                self.a.mov_rr(Size::D, Reg::RAX, f);
                self.a.alu_ri(Alu::And, Size::D, Reg::RAX, 6);
                self.a.alu_ri(Alu::Cmp, Size::D, Reg::RAX, 2);
                if cc == Cond::Hi { Cc::E } else { Cc::Ne }
            }
            Cond::Ge | Cond::Lt => {
                self.a.mov_rr(Size::D, Reg::RAX, f);
                self.a.shift_ri(ShiftOp::Shr, Size::D, Reg::RAX, 3);
                self.a.alu_rr(Alu::Xor, Size::D, Reg::RAX, f);
                self.a.test_ri(Size::D, Reg::RAX, 1);
                if cc == Cond::Ge { Cc::E } else { Cc::Ne }
            }
            Cond::Gt | Cond::Le => {
                self.a.mov_rr(Size::D, Reg::RAX, f);
                self.a.shift_ri(ShiftOp::Shr, Size::D, Reg::RAX, 3);
                self.a.alu_rr(Alu::Xor, Size::D, Reg::RAX, f);
                self.a.mov_rr(Size::D, Reg::RCX, f);
                self.a.shift_ri(ShiftOp::Shr, Size::D, Reg::RCX, 2);
                self.a.alu_rr(Alu::Or, Size::D, Reg::RAX, Reg::RCX);
                self.a.test_ri(Size::D, Reg::RAX, 1);
                if cc == Cond::Gt { Cc::E } else { Cc::Ne }
            }
            Cond::Al | Cond::Nv => {
                self.a.alu_rr(Alu::Xor, Size::D, Reg::RAX, Reg::RAX);
                Cc::E
            }
        }
    }

    /// Packs EFLAGS from a producer of the given polarity into `ax`, in the format of [`ctx::FLAGS`]. Keeps EFLAGS.
    fn pack_eflags(&mut self, p: Polarity) {
        match p {
            Polarity::Sub => self.a.lahf(),
            Polarity::Add => {
                self.a.cmc();
                self.a.lahf();
                self.a.cmc();
            }
            Polarity::Logic => self.a.lahf(),
        }
        self.a.setcc(Cc::O, Reg::RAX);
        if p == Polarity::Logic {
            // CF and OF are clear, and so are arm64 C and V.
            self.a
                .lea(Size::D, Reg::RAX, Mem::base(Reg::RAX, i32::from(PACKED_NOT_C)));
        }
    }

    /// Converts the packed flags in `ax` to an NZCV nibble in `d`. Overwrites `rcx`.
    fn packed_to_nibble(&mut self, d: Reg) {
        if self.cfg.host.fast_pext {
            self.a.mov_imm(Reg::RCX, u64::from(PACKED_FLAGS), false);
            self.a.pext(Size::D, d, Reg::RAX, Reg::RCX);
        } else {
            // The product has bits 0, 8, 14 and 15 side by side at bit 12, and no carry reaches them.
            self.a.mov_rr(Size::D, Reg::RCX, Reg::RAX);
            self.a.alu_ri(Alu::And, Size::D, Reg::RCX, i32::from(PACKED_FLAGS));
            self.a
                .imul_rri(Size::D, Reg::RCX, Reg::RCX, 1 << 12 | 1 << (12 + 1 - 8) | 1);
            self.a.shift_ri(ShiftOp::Shr, Size::D, Reg::RCX, 12);
            self.a.alu_ri(Alu::And, Size::D, Reg::RCX, 0xF);
            self.a.mov_rr(Size::D, d, Reg::RCX);
        }
        self.a.alu_ri(Alu::Xor, Size::D, d, 2);
    }

    /// Builds the NZCV nibble of flags producer `v` from EFLAGS.
    fn materialize_flags(&mut self, v: Value, p: Polarity) {
        let d = self.dst(v);
        self.pack_eflags(p);
        self.packed_to_nibble(d);
        self.finish(v, d);
    }

    /// Like [`Self::materialize_flags`], but leaves the packed word in the value. Keeps EFLAGS.
    fn packed_flags(&mut self, v: Value, p: Polarity) {
        let d = self.dst(v);
        self.pack_eflags(p);
        self.a.mov_rr(Size::D, d, Reg::RAX);
        self.finish(v, d);
    }

    fn set_flags(&mut self, flags: Value) {
        let mem = ctx_mem(ctx::FLAGS);
        match self.sel.kind[flags.index()] {
            Kind::Eflags => {
                self.pack_eflags(polarity(self.r.inst(flags)));
                self.a.store(Size::W, mem, Reg::RAX);
            }
            Kind::Const(c) => self.a.store_imm(Size::W, mem, i32::from(pack_nzcv(c as u8) as i16)),
            _ if self.sel.packed[flags.index()] => {
                let f = self.reg(flags, Reg::RAX);
                self.a.store(Size::W, mem, f);
            }
            _ => {
                let f = self.reg(flags, Reg::RAX);
                self.a.mov_rr(Size::D, Reg::RAX, f);
                self.a.alu_ri(Alu::Xor, Size::D, Reg::RAX, 2);
                if self.cfg.host.fast_pext {
                    self.a.mov_imm(Reg::RCX, u64::from(PACKED_FLAGS), false);
                    self.a.pdep(Size::D, Reg::RAX, Reg::RAX, Reg::RCX);
                } else {
                    // Copies of the nibble at bits 0, 7 and 12 do not overlap, so the mask picks each flag from one.
                    self.a.imul_rri(Size::D, Reg::RAX, Reg::RAX, 1 | 1 << 7 | 1 << 12);
                    self.a.alu_ri(Alu::And, Size::D, Reg::RAX, i32::from(PACKED_FLAGS));
                }
                self.a.store(Size::W, mem, Reg::RAX);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_hosts_are_told_what_is_missing() {
        assert_eq!(require(&[("AVX2", true), ("BMI2", true)]), Ok(()));
        let one = require(&[("AVX2", true), ("BMI2", false)]).unwrap_err();
        assert!(
            one.contains("x86-64-v3") && one.ends_with("but BMI2 is missing"),
            "{one}"
        );
        let three = require(&[("AVX2", false), ("BMI2", false), ("FMA", false)]).unwrap_err();
        assert!(three.ends_with("but AVX2, BMI2 and FMA are missing"), "{three}");
    }

    #[test]
    fn pext_is_avoided_before_zen_3() {
        const AMD: &[u8; 12] = b"AuthenticAMD";
        for (leaf1_eax, slow) in [
            (0x0080_0F11, true),  // Zen 1
            (0x0087_0F10, true),  // Zen 2
            (0x00A2_0F10, false), // Zen 3
            (0x00A7_0F52, false), // Zen 4
        ] {
            assert_eq!(slow_pext(AMD, cpu_family(leaf1_eax)), slow, "{leaf1_eax:#x}");
        }
        assert!(slow_pext(b"HygonGenuine", 0x18));
        assert_eq!(cpu_family(0x0003_06C3), 6); // Haswell
        assert!(!slow_pext(b"GenuineIntel", 6));
    }
}
