//! Shared VM↔host exit protocol, context layout, fault metadata, trace ring, and system register IDs.

use crate::debug::{ActiveDebug, DBG_GUEST_STEP, DBG_HOST_STEP, DebugRegs, HostDebug, MDSCR_SS};
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::el0::DcOps;
use crate::walk::AlignChecks;

/// I/O port used by `luigi-stub` for synchronous hypercalls (`out dx, al`).
///
/// Works identically on Intel VT-x and AMD SVM without kernel interception or extra `KVM_GET_REGS` ioctls.
pub const LUIGI_EXIT_PORT: u16 = 0x4C55;

/// Hypercall command byte written to [`LUIGI_EXIT_PORT`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExitCmd {
    /// Request translation of `exit_arg[0]` (guest PC), `exit_arg[1]` (`el`).
    Translate = 1,
    /// MMIO access: `arg[0]` = pa, `arg[1]` = size, `arg[2]` = is_write, `arg[3]` = value;
    /// response `res[0]` = read value, `res[1] != 0` = raise a synchronous external abort instead.
    Mmio = 2,
    /// `HVC #imm`: `arg[0]` = imm, `arg[1]` = pc. Host may modify `VcpuContext` regs.
    /// `res[0]` = [`CALL_RESUME`], [`CALL_STOP`] or [`CALL_UNDEF`].
    Hvc = 3,
    /// `SMC #imm`: same convention as `Hvc`.
    Smc = 4,
    /// `BRK #imm` (when `trap_brk_to_host != 0`).
    Brk = 5,
    /// `WFI` / `WFE`: `arg[0]` = deadline in ns (`u64::MAX` if no timer armed).
    Wfi = 7,
    /// Forwarded system register access (e.g., GIC `ICC_*`):
    /// `arg[0]` = sysreg encoding, `arg[1]` = is_write, `arg[2]` = value, `arg[3]` = `Rt`; `res[0]` = read value,
    /// `res[1] != 0` = refuse the access and take a synchronous exception with `ESR_EL1 = res[1]`.
    SysReg = 8,
    /// Code invalidation (`IC IVAU` / `IC IALLU`): `arg[0]` = all (1) or single PA (0), `arg[1]` = PA.
    Invalidate = 9,
    /// Flush trace ring buffer to the host logger.
    TraceFlush = 10,
    /// Stub panic: `panic_buf[..panic_len]` contains the UTF-8 message.
    Panic = 11,
    /// The host answered an `HVC` or `SMC` with [`CALL_STOP`].
    Stop = 12,
    /// Timer register write: `arg[0]` = earliest wait in ns (`u64::MAX` if disarmed), `arg[2]` = timer PPI mask.
    TimerSync = 13,
    /// Undeliverable exception: an instruction abort on an exception vector whose target is itself.
    /// `arg[0]` = original pc, `arg[1]` = original `ESR_EL1`, `arg[2]` = original `ELR_EL1`.
    Undeliverable = 14,
    /// The stub took `host_stop`. The host may have raised it more often than it was asked to, so it decides whether
    /// this answers a kick.
    Kick = 15,
    /// GDB single-step completed one guest instruction: `arg[0]` = new guest PC. The host stops the vCPU with
    /// `EXCP_DEBUG`.
    Debug = 16,
}

impl ExitCmd {
    pub const fn from_u8(v: u8) -> Option<ExitCmd> {
        match v {
            1 => Some(ExitCmd::Translate),
            2 => Some(ExitCmd::Mmio),
            3 => Some(ExitCmd::Hvc),
            4 => Some(ExitCmd::Smc),
            5 => Some(ExitCmd::Brk),
            7 => Some(ExitCmd::Wfi),
            8 => Some(ExitCmd::SysReg),
            9 => Some(ExitCmd::Invalidate),
            10 => Some(ExitCmd::TraceFlush),
            11 => Some(ExitCmd::Panic),
            12 => Some(ExitCmd::Stop),
            13 => Some(ExitCmd::TimerSync),
            14 => Some(ExitCmd::Undeliverable),
            15 => Some(ExitCmd::Kick),
            16 => Some(ExitCmd::Debug),
            _ => None,
        }
    }
}

/// Host CPU feature flags passed to the stub in `VcpuPrivState::features`.
pub const FEAT_PCID: u64 = 1 << 0;
pub const FEAT_INVPCID: u64 = 1 << 1;
pub const FEAT_FSGSBASE: u64 = 1 << 2;
pub const FEAT_SMEP: u64 = 1 << 3;

/// `PSTATE` bit definitions (ARMv8-A SPSR_EL1 layout).
pub const PSTATE_M_MASK: u64 = 0xF;
pub const PSTATE_M_AARCH32: u64 = 1 << 4;
pub const PSTATE_EL0T: u64 = 0b0000;
pub const PSTATE_EL1T: u64 = 0b0100;
pub const PSTATE_EL1H: u64 = 0b0101;
pub const PSTATE_F: u64 = 1 << 6;
pub const PSTATE_I: u64 = 1 << 7;
pub const PSTATE_A: u64 = 1 << 8;
pub const PSTATE_D: u64 = 1 << 9;
pub const PSTATE_IL: u64 = 1 << 20;
/// Software step: the next instruction may run before the step exception is taken.
pub const PSTATE_SS: u64 = 1 << 21;
pub const PSTATE_DAIF_MASK: u64 = PSTATE_D | PSTATE_A | PSTATE_I | PSTATE_F;
pub const PSTATE_PAN: u64 = 1 << 22;
pub const PSTATE_V: u64 = 1 << 28;
pub const PSTATE_C: u64 = 1 << 29;
pub const PSTATE_Z: u64 = 1 << 30;
pub const PSTATE_N: u64 = 1 << 31;
pub const PSTATE_NZCV_MASK: u64 = 0xF000_0000;

/// Result codes written by the host into `exit_res[0]` for `ExitCmd::Translate`.
pub const TRANSLATE_OK: u64 = 0;
pub const TRANSLATE_INSN_ABORT: u64 = 1;
pub const TRANSLATE_ERROR: u64 = 2;
/// The host did not translate because a kick or another vCPU's request must be handled first. The stub goes back to
/// its dispatch loop and asks again.
pub const TRANSLATE_RETRY: u64 = 3;

/// `exit_res[0]` values for `ExitCmd::Hvc` / `ExitCmd::Smc`: resume after the instruction, stop the VM cleanly, or
/// take an Undefined Instruction exception on it.
pub const CALL_RESUME: u64 = 0;
pub const CALL_STOP: u64 = 1;
pub const CALL_UNDEF: u64 = 2;

/// `VcpuPrivState::physmap_dirty` bits: re-copy the shared window entries, and drop every guest shadow mapping
/// (needed after an unmap, because shadow leaves may still point at the removed region).
pub const PHYSMAP_SYNC: u32 = 1 << 0;
pub const PHYSMAP_FLUSH: u32 = 1 << 1;
/// Another `physmap_dirty` bit: forget where all code is (lookup tables, chains), and ask the block map or host again.
pub const CODE_FLUSH: u32 = 1 << 2;

/// Largest supported number of vCPUs.
pub const MAX_VCPUS: usize = 64;

/// Operations in a [`ShootdownRing`].
pub const SHOOTDOWN_OPS: usize = 16;

/// [`ShootdownOp::kind`]: drop everything derived from the translation of VA `arg`.
pub const SHOOTDOWN_VA: u64 = 1;
/// [`ShootdownOp::kind`]: drop everything derived from translations with ASID `arg`.
pub const SHOOTDOWN_ASID: u64 = 2;
/// [`ShootdownOp::kind`]: drop everything derived from any translation.
pub const SHOOTDOWN_ALL: u64 = 3;
/// [`ShootdownOp::kind`]: the host dropped translated code; forget where all code is.
pub const SHOOTDOWN_CODE: u64 = 4;

/// An invalidation that one vCPU asks another one for.
#[repr(C)]
#[derive(Debug, Default)]
pub struct ShootdownOp {
    pub kind: AtomicU64,
    pub arg: AtomicU64,
}

/// Invalidations from one vCPU (the only one that writes `posted`, `overflow = 1` and `ops`) for another one (the only
/// one that writes `done` and `overflow = 0`). See `docs/smp.md`.
#[repr(C, align(64))]
#[derive(Debug)]
pub struct ShootdownRing {
    /// Number of operations posted so far. Operation `n` is `ops[n % SHOOTDOWN_OPS]`.
    pub posted: AtomicU64,
    /// Some posted operation did not fit into `ops`: drop everything instead.
    pub overflow: AtomicU32,
    _pad0: [u8; 52],
    /// Number of operations that the target has completed.
    pub done: AtomicU64,
    _pad1: [u8; 56],
    pub ops: [ShootdownOp; SHOOTDOWN_OPS],
}

impl Default for ShootdownRing {
    fn default() -> Self {
        ShootdownRing {
            posted: AtomicU64::new(0),
            overflow: AtomicU32::new(0),
            _pad0: [0; 52],
            done: AtomicU64::new(0),
            _pad1: [0; 56],
            ops: core::array::from_fn(|_| ShootdownOp::default()),
        }
    }
}

/// What other vCPUs need to know about one.
#[repr(C, align(64))]
#[derive(Debug)]
pub struct VcpuShared {
    /// 1 while the vCPU runs in the VM, 0 while it is in the host. A vCPU in the host holds no translation that it will
    /// use before it has handled its shootdowns, so nobody waits for it.
    pub in_guest: AtomicU32,
    _pad0: [u8; 4],
    /// Bit `n` is set after vCPU `n` posted to this vCPU's rings.
    pub sources: AtomicU64,
    _pad1: [u8; 48],
}

/// State shared by all vCPUs, at [`crate::views::SHARED_VA`].
#[repr(C)]
#[derive(Debug)]
pub struct SharedState {
    /// Sorted entry count per EL half of the fault table, indexed by EL (0 = EL0, 1 = EL1).
    pub fault_count: [AtomicU32; 2],
    /// Bumped by the host whenever the memory of the code cache is reused, so that nobody patches old code.
    pub jit_epoch: AtomicU32,
    /// How many vCPUs the VM may have. With 1, nothing is broadcast.
    pub nr_vcpus: AtomicU32,
    /// Bumped by the host, under the JIT's lock, whenever it drops translations. It tells an `IC` that found nothing to
    /// drop whether another vCPU got there first.
    pub code_drops: AtomicU64,
    pub vcpus: [VcpuShared; MAX_VCPUS],
    /// `rings[target][source]`.
    pub rings: [[ShootdownRing; MAX_VCPUS]; MAX_VCPUS],
}

/// `ESR_EL1` for an Undefined Instruction exception: EC = 0x00 (Unknown reason), IL = 1.
pub const ESR_UNDEF: u64 = 1 << 25;

/// Software TLB entry for EL1 accesses that the kernel view cannot serve.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SoftTlbEntry {
    /// See [`soft_tlb_tag`]. Zero means invalid.
    pub tag: u64,
    /// `PHYSMAP_VA_BASE + (pa & !0xFFF)`.
    pub host_page: u64,
}

/// The same as `luigi_x86::abi::SOFT_TLB_ENTRIES`. UEFI firmware runs in the low half, so all its accesses use the table,
/// and it follows lists through many pages: with 256 entries it spent a third of its time on misses.
pub const SOFT_TLB_ENTRIES: usize = 1024;

/// The tag of an entry for the page of `va`. `unpriv` accesses (`LDTR`/`STTR`) have the permissions of EL0, so they do
/// not share entries with others. Translated code computes the same value inline.
pub const fn soft_tlb_tag(va: u64, is_write: bool, unpriv: bool) -> u64 {
    (va & !0xFFF) | (!unpriv as u64) << 2 | (is_write as u64) << 1 | 1
}

/// The index of the entry for the page of `va`. A page that is read and written in turns, such as a stack, needs both of
/// its entries at once, so they are in different places. Translated code computes the same value inline.
pub const fn soft_tlb_index(va: u64, is_write: bool) -> usize {
    ((va >> 12) as usize & (SOFT_TLB_ENTRIES - 1)) ^ if is_write { SOFT_TLB_WRITE } else { 0 }
}

/// What [`soft_tlb_index`] flips for a write.
pub const SOFT_TLB_WRITE: usize = SOFT_TLB_ENTRIES / 2;

/// Fault recovery metadata record emitted by the host JIT for every guest memory instruction.
///
/// The table at `FAULT_TABLE_VA` is split into EL0 and EL1 halves. Each half is appended in increasing
/// `host_rip` order (code is bump-allocated per EL until a flush) and binary-searched for O(log n) lookup in
/// `#PF`/`#GP`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FaultEntry {
    pub host_rip: u64,
    /// Where to go on once the access is done, relative to `host_rip`.
    pub next: i32,
    /// Offset from `host_rip` to the `luigi_helpers::recovery` record that completes the guest state, or 0.
    pub recovery: u32,
    /// Guest address of the instruction; for EL0, its offset from the page the code runs from (`ctx.pc_page`).
    pub guest_pc: u64,
    pub disp: i32,
    pub imm_val: i32,
    /// x86 register index `0..15`, or `NO_REG` (`0xFF`).
    pub base_reg: u8,
    /// x86 register index `0..15`, or `NO_REG` (`0xFF`).
    pub index_reg: u8,
    /// `1`, `2`, `4`, or `8`.
    pub scale: u8,
    /// Destination register (load) or source register (store), or `NO_REG` if immediate store.
    pub val_reg: u8,
    /// Access width in bytes: `1`, `2`, `4`, or `8`; `16` only for the atomic pair operation `CMPXCHG16B`.
    pub size: u8,
    pub flags: u8,
    /// `FAULT_ATOMIC_*` or `FAULT_*_CHECK` kind (`0` = plain load/store).
    pub atomic_op: u8,
    /// Auxiliary register (e.g. `expected` register for `FAULT_ATOMIC_CMPXCHG`).
    pub aux_reg: u8,
}

impl FaultEntry {
    pub const fn next_rip(&self) -> u64 {
        self.host_rip.wrapping_add_signed(self.next as i64)
    }
}

pub const FAULT_NO_REG: u8 = 0xFF;
pub const FAULT_WRITE: u8 = 1 << 0;
pub const FAULT_SEXT: u8 = 1 << 1;
pub const FAULT_VA_IN_RDX: u8 = 1 << 2;
pub const FAULT_UNPRIV: u8 = 1 << 3;
pub const FAULT_IMM: u8 = 1 << 4;
pub const FAULT_PAIR_VA_IN_SLOT: u8 = 1 << 5;
/// With [`FAULT_SEXT`]: sign-extend to 32 bits only and clear the upper half.
pub const FAULT_SEXT32: u8 = 1 << 6;

pub const FAULT_ATOMIC_NONE: u8 = 0;
pub const FAULT_ATOMIC_XADD: u8 = 1;
pub const FAULT_ATOMIC_XCHG: u8 = 2;
pub const FAULT_ATOMIC_CMPXCHG: u8 = 3;
pub const FAULT_ATOMIC_CMPXCHG_SET_ZF: u8 = 4;
pub const FAULT_ATOMIC_CMPXCHG8B: u8 = 5;
pub const FAULT_ATOMIC_CMPXCHG16B: u8 = 6;
/// The load that starts a `cmpxchg` loop. It needs write permission, like the whole operation, but only reads.
pub const FAULT_ATOMIC_LOAD: u8 = 7;
// Entries of the trapping instruction behind a failed check. It accesses no guest memory.
/// The address in `RDX` is not `size`-byte aligned.
pub const FAULT_ALIGN_CHECK: u8 = 8;
/// SP is not 16-byte aligned.
pub const FAULT_SP_CHECK: u8 = 9;
/// `DC ZVA` to Device memory, with the address in `RDX`.
pub const FAULT_ZVA_CHECK: u8 = 10;

pub const MAX_FAULT_ENTRIES: usize = crate::views::CTRL_FAULT_HALF_SIZE / core::mem::size_of::<FaultEntry>();

/// Entry of the shared block map, a hash table with two possible slots per block: a guest block's PC, packed view/PA key, and tagged host address.
#[repr(C)]
#[derive(Debug, Default)]
pub struct BlockMapEntry {
    pub pc: AtomicU64,
    pub pa_key: AtomicU64,
    /// Tagged host entry address (`pack_block_host`); `0` means empty.
    pub host: AtomicU64,
}

pub const BLOCK_MAP_ENTRIES: usize = 1 << 21;
pub const BLOCK_MAP_SIZE: usize = BLOCK_MAP_ENTRIES * core::mem::size_of::<BlockMapEntry>();

/// Non-zero tag for a block map entry, a hash of the block's `(pc, pa_key)`.
#[inline]
const fn block_host_tag(pc: u64, pa_key: u64) -> u32 {
    let h = (pc ^ pa_key.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let tag = (h >> 32) as u32;
    if tag == 0 { 1 } else { tag }
}

/// Packs the host entry address with a tag of `(pc, pa_key)`.
///
/// The code cache lies within 4 GiB from [`crate::views::CODE_EL1_VA_BASE`], so the low 32 bits hold the offset and
/// the high 32 bits the tag. The result is never `0`, which marks an empty entry.
#[inline]
pub fn pack_block_host(host_va: u64, pc: u64, pa_key: u64) -> u64 {
    let offset = host_va.wrapping_sub(crate::views::CODE_EL1_VA_BASE) as u32;
    ((block_host_tag(pc, pa_key) as u64) << 32) | offset as u64
}

/// Recovers the host entry address from a block map `host` word, or `None` if it is empty or its tag does not match
/// `(pc, pa_key)`.
#[inline]
pub fn unpack_block_host(word: u64, pc: u64, pa_key: u64) -> Option<u64> {
    if word == 0 || (word >> 32) as u32 != block_host_tag(pc, pa_key) {
        return None;
    }
    Some(crate::views::CODE_EL1_VA_BASE + (word & 0xFFFF_FFFF))
}

/// Packs the full guest physical address (`pa < 2^48`) with the translation view fields in the free high bits.
#[inline]
#[allow(clippy::too_many_arguments, reason = "one argument for each field of the key")]
pub const fn block_pa_key(
    pa: u64,
    el: u8,
    mmu_on: bool,
    tbi: bool,
    fp_en: bool,
    direct: bool,
    dc: DcOps,
    align: AlignChecks,
) -> u64 {
    (pa & 0x0000_FFFF_FFFF_FFFF)
        | ((el as u64) << 48)
        | ((mmu_on as u64) << 56)
        | ((tbi as u64) << 57)
        | ((fp_en as u64) << 58)
        | ((direct as u64) << 59)
        | ((dc.zva as u64) << 60)
        | ((dc.clean as u64) << 61)
        | ((align.data as u64) << 62)
        | ((align.sp as u64) << 63)
}

/// Added to the [`block_pa_key`] of an EL1 block translated for `PSTATE.SP = 0`, where `SP_EL0` is the stack pointer
/// in use and so is not accessible as a system register.
pub const BLOCK_KEY_SP_EL0: u64 = 1 << 49;

/// Added to the [`block_pa_key`] of a block for a vCPU with breakpoints at its Exception level. These blocks are never
/// chained, so that execution cannot run into a page with a breakpoint.
pub const BLOCK_KEY_DEBUG: u64 = 1 << 50;

/// The PC that identifies a translation next to its [`block_pa_key`]. EL0 translations are relocatable: every
/// virtual address that maps the same physical page shares them, so only the offset in the page counts.
#[inline]
pub const fn block_key_pc(pc: u64, el: u8) -> u64 {
    if el == 0 { pc & 0xFFF } else { pc }
}

/// First slot of a block: cheap multiplicative hash of `pc >> 2` mixed with `pa_key`. The block may also be in the
/// neighbouring slot, `block_map_index(..) ^ 1`.
#[inline]
pub const fn block_map_index(pc: u64, pa_key: u64) -> usize {
    let h = ((pc >> 2) ^ pa_key).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> (64 - BLOCK_MAP_ENTRIES.trailing_zeros())) as usize
}

/// Whether FP/SIMD is enabled at `el` by `CPACR_EL1.FPEN` (`0b11` for EL0; `0b01`/`0b11` for EL1).
#[inline]
pub const fn fp_enabled(cpacr_el1: u64, el: u8) -> bool {
    let fpen = (cpacr_el1 >> 20) & 3;
    if el == 0 { fpen == 3 } else { fpen == 1 || fpen == 3 }
}

/// Trace event kinds recorded in [`TraceRing`].
pub const TRACE_TRANSLATE: u32 = 1;
pub const TRACE_EXCEPTION: u32 = 2;
pub const TRACE_MMU_FAULT: u32 = 3;
pub const TRACE_TLBI: u32 = 4;
pub const TRACE_SYSREG: u32 = 5;
pub const TRACE_EL_SWITCH: u32 = 6;
pub const TRACE_IRQ: u32 = 7;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct TraceEvent {
    pub tsc: u64,
    pub kind: u32,
    pub extra: u32,
    pub a: u64,
    pub b: u64,
}

pub const TRACE_RING_CAP: usize = 256;

#[repr(C)]
#[derive(Debug)]
pub struct TraceRing {
    pub head: u32,
    pub tail: u32,
    pub dropped: u32,
    pub _pad: u32,
    pub events: [TraceEvent; TRACE_RING_CAP],
}

impl TraceRing {
    #[inline]
    pub fn push(&mut self, event: TraceEvent) {
        let next = (self.head as usize + 1) % TRACE_RING_CAP;
        if next == self.tail as usize {
            self.dropped = self.dropped.wrapping_add(1);
            return;
        }
        self.events[self.head as usize] = event;
        self.head = next as u32;
    }

    pub fn pop(&mut self) -> Option<TraceEvent> {
        if self.tail == self.head {
            return None;
        }
        let ev = self.events[self.tail as usize];
        self.tail = ((self.tail as usize + 1) % TRACE_RING_CAP) as u32;
        Some(ev)
    }
}

/// Guest physical RAM/ROM region registered by the host VMM.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RamRegion {
    pub guest_pa: u64,
    pub size: u64,
    pub x86_gpa: u64,
    pub flags: u32,
    pub _pad: u32,
}

pub const RAM_FLAG_READONLY: u32 = 1 << 0;
pub const MAX_RAM_REGIONS: usize = 32;
pub const PANIC_BUF_SIZE: usize = 2048;

/// System registers that translated code reads and writes itself. They are in the context block at
/// [`CTX_OFF_SYS`], not in [`VcpuPrivState`], because EL0 code must reach `TPIDR_EL0`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlainSysRegs {
    pub sp_el0: u64,
    pub tpidr_el0: u64,
    pub tpidrro_el0: u64,
    pub tpidr_el1: u64,
    pub elr_el1: u64,
    pub spsr_el1: u64,
    pub esr_el1: u64,
    pub far_el1: u64,
    /// The `DAIF` bits of [`VcpuPrivState::pstate`] while translated code runs.
    pub daif: u64,
    /// The `DAIF` bits that translated code must not clear itself, because the dispatcher has to act on it.
    pub waiting: u64,
}

/// Offset of [`PlainSysRegs`] in the context block.
pub const CTX_OFF_SYS: usize = 896;

/// A stop for the host's debugger. All 0 for a single step.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DebugStop {
    /// `DEBUG_STOP_*`.
    pub kind: u32,
    /// Watchpoint: bit 0, it watches loads; bit 1, stores.
    pub lsc: u8,
    /// Watchpoint: the access that hit it was a store.
    pub is_store: u8,
    pub _pad: [u8; 2],
    /// Watchpoint: an address that the access and the watched range share.
    pub addr: u64,
    /// Watchpoint: where the watched range starts.
    pub watch_start: u64,
}

pub const DEBUG_STOP_STEP: u32 = 0;
pub const DEBUG_STOP_BREAKPOINT: u32 = 1;
pub const DEBUG_STOP_WATCHPOINT: u32 = 2;

/// Supervisor-only (`U=0`) per-vCPU private state living at [`crate::views::PRIV_VA`].
///
/// Ring-3 EL0 translated code cannot read or write this struct.
#[repr(C)]
pub struct VcpuPrivState {
    // ---- Boot / VMM configuration ----
    pub ctx_va: u64,
    pub el0_stack_top: u64,
    pub el0_epilogue_va: u64,
    pub el1_lookup_va: u64,
    pub el0_lookup_va: u64,
    pub soft_tlb_va: u64,
    pub fault_table_va: u64,
    /// This vCPU's number, below [`SharedState::nr_vcpus`].
    pub vcpu_index: u32,
    pub num_ram_regions: u32,
    pub pt_pool_va: u64,
    pub pt_pool_pa: u64,
    pub pt_pool_pages: u32,
    pub pt_pool_used: u32,
    pub flat_pml4_pa: u64,
    pub window_pdpt_pa: u64,
    pub features: u64,
    pub tsc_freq_hz: u64,
    pub tsc_boot: u64,
    pub ram_regions: [RamRegion; MAX_RAM_REGIONS],
    /// Non-zero to forward `BRK` to the host (used by M3 vector tests).
    pub trap_brk_to_host: u8,
    /// Non-zero to forward `HVC` to the host (always 1 in harness / PSCI).
    pub trap_hvc_to_host: u8,
    /// `PHYSMAP_*` bits set when the host mapped or unmapped RAM regions.
    pub physmap_dirty: AtomicU32,
    /// `OSLAR_EL1.OSLK` latch bit.
    pub oslk: u32,
    /// The instruction that software step ran last was a load-exclusive (`ESR_EL1.EX` of the step exception).
    pub stepped_load_excl: u8,
    pub _cfg_pad: [u8; 5],

    // ---- Saved ring-0 RSP while running ring-3 EL0 code ----
    pub el0_saved_rsp: u64,
    /// Saved ring-0 unwind state for arm64 abort / fault exit from translated code.
    pub abort_rsp: u64,
    pub abort_rip: u64,
    pub active_el: u8,
    pub active_mmu: u8,
    pub _act_pad: [u8; 6],

    // ---- Interrupt lines (set by host, read by stub) ----
    /// Bit 0 = IRQ, bit 1 = FIQ, bit 2 = SError.
    pub irq_pending: AtomicU32,
    /// Set by host to break out of WFI or interrupt guest execution.
    pub host_stop: AtomicU32,
    /// `debug::DBG_*` bits: what of debugging is on. The host sets `DBG_HOST_STEP`, and
    /// [`VcpuPrivState::update_debug_flags`] derives the others from the registers.
    pub debug_flags: AtomicU32,
    /// Non-zero while software breakpoints are installed: forward `BRK` to the host, which decides whether it is a
    /// debugger breakpoint or a guest exception.
    pub debug_brk: AtomicU32,

    // ---- Architectural arm64 system registers (see also `PlainSysRegs`) ----
    pub pstate: u64,
    pub sp_el1: u64,
    pub vbar_el1: u64,
    pub sctlr_el1: u64,
    pub tcr_el1: u64,
    pub ttbr0_el1: u64,
    pub ttbr1_el1: u64,
    pub mair_el1: u64,
    pub cpacr_el1: u64,
    pub contextidr_el1: u64,
    pub par_el1: u64,
    pub mpidr_el1: u64,
    pub midr_el1: u64,
    pub afsr0_el1: u64,
    pub afsr1_el1: u64,
    pub amair_el1: u64,
    pub csselr_el1: u64,
    pub mdscr_el1: u64,
    pub debug_regs: DebugRegs,
    pub host_debug: HostDebug,
    /// Why the next `ExitCmd::Debug` stops.
    pub debug_stop: DebugStop,
    pub cntfrq_el0: u64,
    pub cntkctl_el1: u64,
    pub cntvoff_el2: u64,
    pub cntv_ctl_el0: u64,
    pub cntv_cval_el0: u64,
    pub cntp_ctl_el0: u64,
    pub cntp_cval_el0: u64,

    // ---- Hypercall mailbox ----
    pub exit_arg: [u64; 8],
    pub exit_res: [u64; 8],

    // ---- Trace & panic buffers ----
    pub trace: TraceRing,
    pub panic_len: u32,
    pub _panic_pad: u32,
    pub panic_buf: [u8; PANIC_BUF_SIZE],

    /// Block map hits and misses counted by the stub for `LUIGI_STATS` (not maintained when it is off).
    pub block_map_hits: u64,
    pub block_map_misses: u64,
    /// Non-zero while `LUIGI_STATS` is enabled.
    pub stats_enabled: u8,
    /// Non-zero if this CPU raises `#GP` for a non-canonical `gs:` offset (probed by the stub).
    pub gs_offset_checked: u8,
    /// Non-zero if EL0 code of the current address space uses the direct form of the user view
    /// ([`crate::views::USER_HIGH_BASE`]).
    pub user_direct: u8,
    pub _stats_pad: [u8; 5],
}

const _: () = {
    assert!(core::mem::size_of::<VcpuPrivState>() <= crate::views::CTRL_PRIV_SIZE);
    assert!(core::mem::size_of::<FaultEntry>() == 40);
    assert!(core::mem::size_of::<SoftTlbEntry>() == 16);
    assert!(core::mem::size_of::<BlockMapEntry>() == 24);
    assert!(crate::views::CTRL_OFF_BLOCK_MAP.is_multiple_of(4096));
    assert!(crate::views::CTRL_OFF_BLOCK_MAP + BLOCK_MAP_SIZE <= crate::views::CTRL_OFF_SHARED);
    assert!(core::mem::size_of::<SharedState>() <= crate::views::CTRL_SHARED_SIZE);
    assert!(core::mem::size_of::<ShootdownRing>() == 384);
    assert!(core::mem::size_of::<VcpuShared>() == 64);
};

impl VcpuPrivState {
    /// The breakpoints and watchpoints that can currently match.
    pub fn active_debug(&self) -> ActiveDebug {
        ActiveDebug::new(&self.debug_regs, self.mdscr_el1, self.oslk != 0)
    }

    /// Recomputes `debug_flags` after `MDSCR_EL1`, the OS lock or a breakpoint or watchpoint register changed.
    pub fn update_debug_flags(&self) {
        let mut flags = self.debug_flags.load(Ordering::Relaxed) & DBG_HOST_STEP;
        flags |= self.active_debug().flags() | self.host_debug.flags();
        if self.mdscr_el1 & MDSCR_SS != 0 && self.oslk == 0 {
            flags |= DBG_GUEST_STEP;
        }
        self.debug_flags.store(flags, Ordering::Release);
    }

    /// Returns true if `[pa, pa + size)` lies completely inside a registered guest RAM region.
    #[inline]
    pub fn is_ram(&self, pa: u64, size: u64) -> bool {
        let Some(end) = pa.checked_add(size) else {
            return false;
        };
        let n = (self.num_ram_regions as usize).min(MAX_RAM_REGIONS);
        for r in &self.ram_regions[..n] {
            if let Some(rend) = r.guest_pa.checked_add(r.size)
                && pa >= r.guest_pa
                && end <= rend
            {
                return true;
            }
        }
        false
    }

    /// Returns true if `[pa, pa + size)` lies completely inside a writable guest RAM region.
    #[inline]
    pub fn is_ram_writable(&self, pa: u64, size: u64) -> bool {
        let Some(end) = pa.checked_add(size) else {
            return false;
        };
        let n = (self.num_ram_regions as usize).min(MAX_RAM_REGIONS);
        for r in &self.ram_regions[..n] {
            if (r.flags & RAM_FLAG_READONLY) != 0 {
                continue;
            }
            if let Some(rend) = r.guest_pa.checked_add(r.size)
                && pa >= r.guest_pa
                && end <= rend
            {
                return true;
            }
        }
        false
    }

    /// Returns the x86 GPA for a guest physical RAM address if it is inside a registered RAM region.
    #[inline]
    pub fn ram_gpa(&self, pa: u64) -> Option<u64> {
        let n = (self.num_ram_regions as usize).min(MAX_RAM_REGIONS);
        for r in &self.ram_regions[..n] {
            if pa >= r.guest_pa && pa < r.guest_pa.saturating_add(r.size) {
                return Some(r.x86_gpa + (pa - r.guest_pa));
            }
        }
        None
    }

    /// Returns whether `pa` falls inside a read-only RAM/ROM region.
    #[inline]
    pub fn is_ram_readonly(&self, pa: u64) -> bool {
        let n = (self.num_ram_regions as usize).min(MAX_RAM_REGIONS);
        for r in &self.ram_regions[..n] {
            if pa >= r.guest_pa && pa < r.guest_pa.saturating_add(r.size) {
                return (r.flags & RAM_FLAG_READONLY) != 0;
            }
        }
        false
    }
}

/// System register encodings (`op0:op1:CRn:CRm:op2`, 16 bits, matching `luigi_a64::SysReg`).
pub mod sysreg {
    pub const fn enc(op0: u16, op1: u16, crn: u16, crm: u16, op2: u16) -> u16 {
        op0 << 14 | op1 << 11 | crn << 7 | crm << 3 | op2
    }

    // ID & cache/feature registers (RO).
    pub const MIDR_EL1: u16 = enc(3, 0, 0, 0, 0);
    pub const MPIDR_EL1: u16 = enc(3, 0, 0, 0, 5);
    pub const REVIDR_EL1: u16 = enc(3, 0, 0, 0, 6);
    pub const ID_AA64PFR0_EL1: u16 = enc(3, 0, 0, 4, 0);
    pub const ID_AA64PFR1_EL1: u16 = enc(3, 0, 0, 4, 1);
    pub const ID_AA64DFR0_EL1: u16 = enc(3, 0, 0, 5, 0);
    pub const ID_AA64DFR1_EL1: u16 = enc(3, 0, 0, 5, 1);
    pub const ID_AA64ISAR0_EL1: u16 = enc(3, 0, 0, 6, 0);
    pub const ID_AA64ISAR1_EL1: u16 = enc(3, 0, 0, 6, 1);
    pub const ID_AA64MMFR0_EL1: u16 = enc(3, 0, 0, 7, 0);
    pub const ID_AA64MMFR1_EL1: u16 = enc(3, 0, 0, 7, 1);
    pub const ID_AA64MMFR2_EL1: u16 = enc(3, 0, 0, 7, 2);
    pub const MVFR0_EL1: u16 = enc(3, 0, 0, 3, 0);
    pub const MVFR1_EL1: u16 = enc(3, 0, 0, 3, 1);
    pub const MVFR2_EL1: u16 = enc(3, 0, 0, 3, 2);
    pub const CTR_EL0: u16 = enc(3, 3, 0, 0, 1);
    pub const DCZID_EL0: u16 = enc(3, 3, 0, 0, 7);
    pub const CLIDR_EL1: u16 = enc(3, 1, 0, 0, 1);
    pub const CCSIDR_EL1: u16 = enc(3, 1, 0, 0, 0);
    pub const AIDR_EL1: u16 = enc(3, 1, 0, 0, 7);
    pub const CSSELR_EL1: u16 = enc(3, 2, 0, 0, 0);

    // Core control & MMU registers.
    pub const SCTLR_EL1: u16 = enc(3, 0, 1, 0, 0);
    pub const ACTLR_EL1: u16 = enc(3, 0, 1, 0, 1);
    pub const CPACR_EL1: u16 = enc(3, 0, 1, 0, 2);
    pub const TTBR0_EL1: u16 = enc(3, 0, 2, 0, 0);
    pub const TTBR1_EL1: u16 = enc(3, 0, 2, 0, 1);
    pub const TCR_EL1: u16 = enc(3, 0, 2, 0, 2);
    pub const MAIR_EL1: u16 = enc(3, 0, 10, 2, 0);
    pub const AMAIR_EL1: u16 = enc(3, 0, 10, 3, 0);
    pub const AFSR0_EL1: u16 = enc(3, 0, 5, 1, 0);
    pub const AFSR1_EL1: u16 = enc(3, 0, 5, 1, 1);
    pub const ESR_EL1: u16 = enc(3, 0, 5, 2, 0);
    pub const FAR_EL1: u16 = enc(3, 0, 6, 0, 0);
    pub const PAR_EL1: u16 = enc(3, 0, 7, 4, 0);
    pub const VBAR_EL1: u16 = enc(3, 0, 12, 0, 0);
    pub const RVBAR_EL1: u16 = enc(3, 0, 12, 0, 1);
    pub const ISR_EL1: u16 = enc(3, 0, 12, 1, 0);
    pub const CONTEXTIDR_EL1: u16 = enc(3, 0, 13, 0, 1);
    pub const TPIDR_EL0: u16 = enc(3, 3, 13, 0, 2);
    pub const TPIDRRO_EL0: u16 = enc(3, 3, 13, 0, 3);
    pub const TPIDR_EL1: u16 = enc(3, 0, 13, 0, 4);

    // PSTATE / exception registers.
    pub const SP_EL0: u16 = enc(3, 0, 4, 1, 0);
    pub const SPSEL: u16 = enc(3, 0, 4, 2, 0);
    pub const CURRENT_EL: u16 = enc(3, 0, 4, 2, 2);
    pub const PAN: u16 = enc(3, 0, 4, 2, 3);
    pub const SPSR_EL1: u16 = enc(3, 0, 4, 0, 0);
    pub const ELR_EL1: u16 = enc(3, 0, 4, 0, 1);
    pub const NZCV: u16 = enc(3, 3, 4, 2, 0);
    pub const DAIF: u16 = enc(3, 3, 4, 2, 1);

    // Generic Timer registers.
    pub const CNTFRQ_EL0: u16 = enc(3, 3, 14, 0, 0);
    pub const CNTPCT_EL0: u16 = enc(3, 3, 14, 0, 1);
    pub const CNTVCT_EL0: u16 = enc(3, 3, 14, 0, 2);
    pub const CNTKCTL_EL1: u16 = enc(3, 0, 14, 1, 0);
    pub const CNTP_TVAL_EL0: u16 = enc(3, 3, 14, 2, 0);
    pub const CNTP_CTL_EL0: u16 = enc(3, 3, 14, 2, 1);
    pub const CNTP_CVAL_EL0: u16 = enc(3, 3, 14, 2, 2);
    pub const CNTV_TVAL_EL0: u16 = enc(3, 3, 14, 3, 0);
    pub const CNTV_CTL_EL0: u16 = enc(3, 3, 14, 3, 1);
    pub const CNTV_CVAL_EL0: u16 = enc(3, 3, 14, 3, 2);

    // Debug registers. Those of breakpoints and watchpoints are in `crate::debug`; the rest not listed here read 0 and
    // ignore writes.
    pub const MDCCSR_EL0: u16 = enc(2, 3, 0, 1, 0);
    pub const DBGDTR_EL0: u16 = enc(2, 3, 0, 4, 0);
    /// `DBGDTRRX_EL0` when read, `DBGDTRTX_EL0` when written.
    pub const DBGDTRRX_EL0: u16 = enc(2, 3, 0, 5, 0);
    pub const MDSCR_EL1: u16 = enc(2, 0, 0, 2, 2);
    pub const OSLAR_EL1: u16 = enc(2, 0, 1, 0, 4);
    pub const OSLSR_EL1: u16 = enc(2, 0, 1, 1, 4);
    pub const OSDLR_EL1: u16 = enc(2, 0, 1, 3, 4);

    pub const FPCR: u16 = enc(3, 3, 4, 4, 0);
    pub const FPSR: u16 = enc(3, 3, 4, 4, 1);

    // GICv3 CPU interface (`ICC_*`): forwarded to host.
    pub const fn is_icc(reg: u16) -> bool {
        let op0 = (reg >> 14) & 3;
        let op1 = (reg >> 11) & 7;
        let crn = (reg >> 7) & 0xF;
        let crm = (reg >> 3) & 0xF;
        // ICC_PMR_EL1 is (3, 0, 4, 6, 0).
        (op0 == 3 && op1 == 0 && crn == 4 && crm == 6)
            || (op0 == 3 && (op1 == 0 || op1 == 1) && crn == 12 && (crm == 8 || crm == 9 || crm == 11 || crm == 12))
    }

    /// `ID_AA64PFR0_EL1`: EL0 and EL1 AArch64 only (1), FP and AdvSIMD with FP16 (1), GIC=1 (bits 27:24),
    /// CSV3=1 (bits 63:60).
    pub const VAL_ID_AA64PFR0: u64 = 0x0000_0000_0111_0011 | (1u64 << 60);
    /// `ID_AA64ISAR0_EL1`: AES=2 (AES+PMULL), SHA1=1, SHA2=1, CRC32=1, Atomic=2 (LSE), DP=1 (DotProd).
    pub const VAL_ID_AA64ISAR0: u64 = 0x0000_1000_0021_1120;
    /// `ID_AA64ISAR1_EL1`: LRCPC=1 (bits 23:20; FEAT_LRCPC `LDAPR`).
    pub const VAL_ID_AA64ISAR1: u64 = 1u64 << 20;
    /// `ID_AA64DFR0_EL1`: DebugVer=6 (ARMv8.0 debug), PMUVer=0 (none), BRPs=5 (6 breakpoints), WRPs=3 (4
    /// watchpoints), CTX_CMPs=0 (one context-aware breakpoint, the minimum).
    pub const VAL_ID_AA64DFR0: u64 = 0x0000_0000_0030_5006;
    /// `ID_AA64MMFR0_EL1`: PARange=48bit(5), ASIDBits=8bit(0), TGran64=0xF, TGran16=0x0, TGran4=0 (supported).
    pub const VAL_ID_AA64MMFR0: u64 = 0x0000_0000_0F00_0005;
    /// `ID_AA64MMFR1_EL1`: PAN=1 (bits 23:20 = 1), HAFDBS=0.
    pub const VAL_ID_AA64MMFR1: u64 = 1u64 << 20;
    /// `ID_AA64MMFR2_EL1`: E0PD=1 (bits 63:60). Linux with KASLR then leaves its page table isolation (KPTI) off, which
    /// would replace `TTBR1_EL1` twice per system call and interrupt.
    pub const VAL_ID_AA64MMFR2: u64 = 1u64 << 60;
    /// `MVFR0/1/2_EL1` standard ARMv8-A FP/SIMD identification values.
    pub const VAL_MVFR0: u64 = 0x1011_0222;
    pub const VAL_MVFR1: u64 = 0x1211_1111;
    pub const VAL_MVFR2: u64 = 0x0000_0043;
    /// `CTR_EL0`: IminLine=10 (4 KiB pages, since `IC IVAU` invalidates a whole page), L1Ip=3 (PIPT; the JIT
    /// cache is keyed by physical address), DminLine=4 (64B), DIC=0,
    /// IDC=1 (instruction fetches see all data writes, so guests need not clean the data cache first).
    pub const VAL_CTR_EL0: u64 = 0x0000_0000_9444_C00A;
    /// `DCZID_EL0`: BS=4 (64B), DZP=0 (DC ZVA enabled).
    pub const VAL_DCZID_EL0: u64 = 4;
    /// `MIDR_EL1`: ARM Cortex-A53 style dummy implementer/part.
    pub const VAL_MIDR_EL1: u64 = 0x410F_D034;
}
