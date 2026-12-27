//! Host-side JIT translation service feeding the shared code-cache memslot (host RW, VM RX).

use std::collections::{HashMap, VecDeque};
use std::ffi::OsStr;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};

use luigi_mmu::debug::dbg_breakpoints;
use luigi_mmu::el0::DcOps;
use luigi_mmu::proto::{
    BLOCK_KEY_DEBUG, BLOCK_KEY_SP_EL0, BLOCK_MAP_ENTRIES, BlockMapEntry, FAULT_IMM, FAULT_PAIR_VA_IN_SLOT, FAULT_SEXT,
    FAULT_SEXT32, FAULT_UNPRIV, FAULT_VA_IN_RDX, FAULT_WRITE, FaultEntry, MAX_FAULT_ENTRIES, SharedState,
    VcpuPrivState, block_key_pc, block_map_index, block_pa_key, fp_enabled, pack_block_host,
};
use luigi_mmu::views::{
    CODE_EL0_ALLOC_START, CODE_EL0_SIZE, CODE_EL0_VA_BASE, CODE_EL1_SIZE, CODE_EL1_VA_BASE, CTRL_FAULT_HALF_SIZE,
    CTRL_OFF_BLOCK_MAP, CTRL_OFF_EL0_LOOKUP, CTRL_OFF_EL1_LOOKUP, CTRL_OFF_FAULT_TABLE, CTRL_OFF_SHARED,
    LOOKUP_ENTRIES,
};
use luigi_mmu::walk::{AccessCtx, AccessKind, AlignChecks, MmuConfig, PhysReader, walk};
use luigi_x86::{Config, HostFeatures, MemMode};

use crate::pcache::{Entry, Store, StoreStats};

const BUILD_ID: [u8; 32] = parse_build_id(env!("LUIGI_BUILD_ID"));

const fn hex_nibble(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        b'A'..=b'F' => b - b'A' + 10,
        _ => panic!("LUIGI_BUILD_ID has a non-hex digit"),
    }
}

const fn parse_build_id(hex: &str) -> [u8; 32] {
    let bytes = hex.as_bytes();
    assert!(bytes.len() == 64, "LUIGI_BUILD_ID must be 64 hex digits");
    let mut out = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        out[i] = (hex_nibble(bytes[i * 2]) << 4) | hex_nibble(bytes[i * 2 + 1]);
        i += 1;
    }
    out
}

/// 256-bit FNV-1a digest: four lanes with distinct seeds, matching the build-id digest.
fn fnv256(data: &[u8]) -> [u8; 32] {
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    const SEEDS: [u64; 4] = [
        0xcbf2_9ce4_8422_2325,
        0x8422_2325_cbf2_9ce4,
        0x9e37_79b9_7f4a_7c15,
        0xd6e8_feb8_6659_fd93,
    ];
    let mut out = [0u8; 32];
    for (i, &seed) in SEEDS.iter().enumerate() {
        let mut h = seed;
        for &b in data {
            h ^= u64::from(b);
            h = h.wrapping_mul(PRIME);
        }
        out[i * 8..i * 8 + 8].copy_from_slice(&h.to_le_bytes());
    }
    out
}

/// The key of a block in the persistent cache. It includes the first instructions of the block: for EL0 only the page
/// offset of `pc` counts, so without them a large cache would have hundreds of candidates for each lookup.
fn cache_key(mode: BlockMode, pc: u64, page: &GuestPage, cfg: &CompileConfig, host: &HostFeatures) -> [u8; 32] {
    let mut data = Vec::with_capacity(160);
    data.extend_from_slice(&BUILD_ID);
    data.push(mode.el);
    data.push(mode.mmu_on as u8);
    data.push(mode.tbi as u8);
    data.push(mode.fp_en as u8);
    data.push(mode.direct as u8);
    data.push(mode.dc.zva as u8);
    data.push(mode.dc.clean as u8);
    data.push(mode.sp_el0 as u8);
    data.push(mode.align.data as u8);
    data.push(mode.align.sp as u8);
    let pc_key = if mode.el == 0 { pc & 0xFFF } else { pc };
    data.extend_from_slice(&pc_key.to_le_bytes());
    for i in 0..4 {
        // A word behind the page or outside RAM is not there; 0 is an instruction no useful block contains.
        let word = page.word((pc & 0xFFF) as usize + 4 * i).unwrap_or(0);
        data.extend_from_slice(&word.to_le_bytes());
    }
    data.extend_from_slice(&(cfg.max_insns as u64).to_le_bytes());
    data.push(cfg.optimize as u8);
    data.extend_from_slice(&(cfg.max_regs as u64).to_le_bytes());
    data.push(cfg.smp as u8);
    data.push((!cfg.smp) as u8); // chain_cross_page
    for f in [
        host.avx2,
        host.fast_pext,
        host.avx512,
        host.gfni,
        host.vaes,
        host.vpclmulqdq,
        host.avx512_vbmi,
        host.avx512_bitalg,
        host.aes,
        host.pclmulqdq,
        host.sha,
    ] {
        data.push(f as u8);
    }
    fnv256(&data)
}

/// Where the persistent cache goes.
#[derive(Debug, PartialEq, Eq)]
enum CacheLocation {
    Off,
    /// `LUIGI_CACHE_DIR`: a failure to use it is reported.
    Explicit(PathBuf),
    /// The per-user directory: a failure to use it is silent.
    Default(PathBuf),
}

/// `explicit` is `LUIGI_CACHE_DIR` (empty or `off` turns the cache off). Without it there is a cache only if the
/// embedder asked for the default one (`default_on`, as QEMU does), in `$XDG_CACHE_HOME/luigi`, else
/// `$HOME/.cache/luigi`. Relative paths in the two XDG variables are ignored, as the XDG specification says.
fn cache_location(
    explicit: Option<&OsStr>,
    default_on: bool,
    xdg_cache_home: Option<&OsStr>,
    home: Option<&OsStr>,
) -> CacheLocation {
    if let Some(dir) = explicit {
        return if dir.is_empty() || dir == "off" {
            CacheLocation::Off
        } else {
            CacheLocation::Explicit(dir.into())
        };
    }
    if !default_on {
        return CacheLocation::Off;
    }
    let absolute = |v: Option<&OsStr>| v.map(Path::new).filter(|p| p.is_absolute()).map(Path::to_path_buf);
    let base = match absolute(xdg_cache_home) {
        Some(dir) if is_libvirt_domain_cache(&dir) => return CacheLocation::Off,
        Some(dir) => dir,
        None => match absolute(home) {
            Some(home) => home.join(".cache"),
            None => return CacheLocation::Off,
        },
    };
    CacheLocation::Default(base.join("luigi"))
}

/// libvirt points `XDG_CACHE_HOME` into the directory of the running domain (`.../libvirt/qemu/.../domain-N-name/`),
/// which it deletes when the domain stops: a cache there would be written and never read.
fn is_libvirt_domain_cache(xdg_cache_home: &Path) -> bool {
    xdg_cache_home.components().any(|c| c.as_os_str() == "libvirt")
        && xdg_cache_home
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|name| name.as_encoded_bytes().starts_with(b"domain-"))
}

/// Whether the deepest existing part of `dir` is ours. Without this, `sudo` with the user's `HOME` would leave a
/// directory owned by root in it, which the user's own runs would then refuse.
fn under_own_directory(dir: &Path) -> bool {
    // SAFETY: geteuid has no preconditions and only returns the caller's effective uid.
    let euid = unsafe { libc::geteuid() };
    dir.ancestors()
        .find_map(|p| std::fs::metadata(p).ok())
        .is_some_and(|meta| meta.uid() == euid)
}

fn open_cache(location: CacheLocation, max_bytes: u64) -> Option<Arc<Store>> {
    let (dir, explicit) = match location {
        CacheLocation::Off => return None,
        CacheLocation::Explicit(dir) => (dir, true),
        CacheLocation::Default(dir) if under_own_directory(&dir) => (dir, false),
        CacheLocation::Default(_) => return None,
    };
    match Store::open(&dir, BUILD_ID, max_bytes) {
        Ok(store) => Some(Arc::new(store)),
        Err(e) => {
            if explicit {
                eprintln!("luigi: persistent cache disabled: {e}");
            }
            None
        }
    }
}

fn open_cache_from_env(default_on: bool) -> Option<Arc<Store>> {
    let var = std::env::var_os;
    let location = cache_location(
        var("LUIGI_CACHE_DIR").as_deref(),
        default_on,
        var("XDG_CACHE_HOME").as_deref(),
        var("HOME").as_deref(),
    );
    let max_mb = std::env::var("LUIGI_CACHE_MAX_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(256);
    open_cache(location, max_mb.saturating_mul(1024 * 1024))
}

/// Translation cache key: the guest code and the CPU state that its translation depends on.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct CacheKey {
    pc: u64,
    pa: u64,
    el: u8,
    mmu_on: bool,
    tbi: bool,
    fp_en: bool,
    /// EL0: the direct form of the user view.
    direct: bool,
    /// EL0: the `DC` instructions that `SCTLR_EL1` allows.
    dc: DcOps,
    /// EL1: `PSTATE.SP` is 0 ([`BLOCK_KEY_SP_EL0`]).
    sp_el0: bool,
    /// The vCPU has breakpoints at this EL, so the block is never chained ([`BLOCK_KEY_DEBUG`]).
    debug: bool,
    /// The alignment checks that `SCTLR_EL1` asks for.
    align: AlignChecks,
}

impl CacheKey {
    /// The key of this block in the block map.
    fn pa_key(&self) -> u64 {
        let key = block_pa_key(
            self.pa,
            self.el,
            self.mmu_on,
            self.tbi,
            self.fp_en,
            self.direct,
            self.dc,
            self.align,
        );
        let sp = if self.sp_el0 { BLOCK_KEY_SP_EL0 } else { 0 };
        let debug = if self.debug { BLOCK_KEY_DEBUG } else { 0 };
        key | sp | debug
    }
}

#[derive(Clone, Copy, Debug)]
struct CachedBlock {
    entry_va: u64,
}

/// Raw view of the memory shared between the host and all vCPUs: the control memory of vCPU 0 and the code cache.
///
/// vCPUs read this memory while the host writes it, so it is never exposed as a slice. The host writes bytes and
/// publishes them with the atomics in [`SharedState`] and the block map.
#[derive(Clone, Copy)]
pub struct SharedMem {
    ctrl: *mut u8,
    code: *mut u8,
}

// SAFETY: the pointers refer to the VM's shared memory, which lives as long as the VM and is accessed with atomics or
// append-only byte copies.
unsafe impl Send for SharedMem {}
// SAFETY: same as `Send`; `&SharedMem` only gives shared access to the memory.
unsafe impl Sync for SharedMem {}

impl SharedMem {
    /// # Safety
    /// `ctrl` must point to the control memory of vCPU 0 and `code` to the code cache, both valid and writable for
    /// the lifetime of the initialised VM.
    pub unsafe fn new(ctrl: *mut u8, code: *mut u8) -> SharedMem {
        SharedMem { ctrl, code }
    }

    /// The [`SharedState`] in the control memory of vCPU 0.
    pub fn state(&self) -> &SharedState {
        let ptr = self.ctrl.wrapping_add(CTRL_OFF_SHARED).cast::<SharedState>();
        assert!(ptr.is_aligned());
        // SAFETY: `CTRL_OFF_SHARED` is inside the control memory and aligned, and every field is atomic.
        unsafe { &*ptr }
    }

    fn write_code(&self, rw_start: usize, code: &[u8]) {
        // SAFETY: `rw_start..rw_start + code.len()` was allocated inside the code cache. The bytes are published by
        // the Release stores of the fault count and the block map entry that follow.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), self.code.add(rw_start), code.len()) };
    }

    fn insert_fault_entries(&self, el: u8, entry_va: u64, sites: &[luigi_x86::FaultSite]) {
        if sites.is_empty() {
            return;
        }
        let mut entries: Vec<FaultEntry> = sites.iter().map(|s| convert_fault_site(entry_va, s)).collect();
        entries.sort_unstable_by_key(|e| e.host_rip);
        // Half 0 = EL0 at offset 0, half 1 = EL1 at offset `CTRL_FAULT_HALF_SIZE`.
        let half = usize::from(el != 0);
        let start = self.state().fault_count[half].load(Ordering::Relaxed) as usize;
        let end = start + entries.len();
        assert!(end <= MAX_FAULT_ENTRIES, "fault table half overflow");
        let entry_size = std::mem::size_of::<FaultEntry>();
        let dst_off = CTRL_OFF_FAULT_TABLE + half * CTRL_FAULT_HALF_SIZE + start * entry_size;
        let byte_len = entries.len() * entry_size;
        // SAFETY: `dst_off..dst_off + byte_len` lies in the EL half of the shared fault table, which vCPUs read only
        // after the Release store to `fault_count` below.
        unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr().cast::<u8>(), self.ctrl.add(dst_off), byte_len) };
        self.state().fault_count[half].store(end as u32, Ordering::Release);
    }

    fn block_map_ptr(&self, idx: usize) -> *mut BlockMapEntry {
        debug_assert!(idx < BLOCK_MAP_ENTRIES);
        let off = CTRL_OFF_BLOCK_MAP + idx * std::mem::size_of::<BlockMapEntry>();
        self.ctrl.wrapping_add(off).cast::<BlockMapEntry>()
    }

    fn write_block_map_entry(&self, pc: u64, pa_key: u64, host_va: u64) {
        // Prefer the slot that already holds the block, then a free one, then replace the entry in the first one.
        let first = block_map_index(pc, pa_key);
        let state = |idx: usize| {
            // SAFETY: the pointer is a valid aligned entry in the shared block map.
            let entry = unsafe { &*self.block_map_ptr(idx) };
            let same = entry.pc.load(Ordering::Acquire) == pc && entry.pa_key.load(Ordering::Acquire) == pa_key;
            (entry.host.load(Ordering::Acquire) == 0, same)
        };
        let ((free, same), (free2, same2)) = (state(first), state(first ^ 1));
        let idx = if !same && (same2 || (!free && free2)) {
            first ^ 1
        } else {
            first
        };
        let entry = self.block_map_ptr(idx);
        let word = pack_block_host(host_va, pc, pa_key);
        // SAFETY: `entry` is a valid aligned `BlockMapEntry` in the shared block map. Per docs/smp.md 2.1, clear
        // `host`, publish `pc` and `pa_key`, then publish the new tagged host word, all with Release.
        unsafe {
            let entry = &*entry;
            entry.host.store(0, Ordering::Release);
            entry.pc.store(pc, Ordering::Release);
            entry.pa_key.store(pa_key, Ordering::Release);
            entry.host.store(word, Ordering::Release);
        }
    }

    fn clear_block_map_entry(&self, idx: usize) {
        let entry = self.block_map_ptr(idx);
        // SAFETY: `entry` is a valid aligned entry in the shared block map; clearing starts with `host`.
        unsafe {
            let entry = &*entry;
            entry.host.store(0, Ordering::Release);
            entry.pc.store(0, Ordering::Release);
            entry.pa_key.store(0, Ordering::Release);
        }
    }

    fn clear_block_map_key(&self, pc: u64, pa_key: u64) {
        let first = block_map_index(pc, pa_key);
        for idx in [first, first ^ 1] {
            let entry = self.block_map_ptr(idx);
            // SAFETY: `entry` is a valid aligned entry in the shared block map; only the host writes it, under the mutex.
            let matches = unsafe {
                let entry = &*entry;
                entry.pc.load(Ordering::Acquire) == pc && entry.pa_key.load(Ordering::Acquire) == pa_key
            };
            if matches {
                self.clear_block_map_entry(idx);
            }
        }
    }

    fn clear_block_map(&self) {
        for idx in 0..BLOCK_MAP_ENTRIES {
            self.clear_block_map_entry(idx);
        }
    }

    #[cfg(test)]
    fn read_block_map_word(&self, idx: usize) -> (u64, u64, u64) {
        let entry = self.block_map_ptr(idx);
        // SAFETY: `entry` is a valid aligned entry in the shared block map.
        unsafe {
            let entry = &*entry;
            (
                entry.pc.load(Ordering::Acquire),
                entry.pa_key.load(Ordering::Acquire),
                entry.host.load(Ordering::Acquire),
            )
        }
    }
}

/// The control memory of the vCPU that asked for a translation.
///
/// Only its two lookup tables are written, and only while that vCPU is in an exit.
#[derive(Clone, Copy)]
pub struct PrivateCtrl(*mut u8);

impl PrivateCtrl {
    /// # Safety
    /// `ctrl` must point to the private control memory of the vCPU whose lookup tables this handle writes, and
    /// writes happen only while that vCPU is in an exit.
    pub unsafe fn new(ctrl: *mut u8) -> PrivateCtrl {
        PrivateCtrl(ctrl)
    }

    pub(crate) fn write_lookup_entry(self, el: u8, pc: u64, entry_va: u64) {
        let table_off = if el == 0 {
            CTRL_OFF_EL0_LOOKUP
        } else {
            CTRL_OFF_EL1_LOOKUP
        };
        let idx = (pc >> 2) as usize & (LOOKUP_ENTRIES - 1);
        let base = table_off + idx * 16;
        // SAFETY: `base..base + 16` lies inside one of this vCPU's lookup tables, which are 4096 16-byte entries.
        unsafe {
            let dst = self.0.add(base);
            std::ptr::write_unaligned(dst.cast::<u64>(), pc.to_le());
            std::ptr::write_unaligned(dst.add(8).cast::<u64>(), entry_va.to_le());
        }
    }
}

/// Clears both lookup tables of a vCPU's private control memory.
pub fn clear_lookups(ctrl: PrivateCtrl) {
    const { assert!(LOOKUP_ENTRIES == luigi_x86::abi::LOOKUP_ENTRIES) };
    const { assert!(luigi_mmu::proto::SOFT_TLB_ENTRIES == luigi_x86::abi::SOFT_TLB_ENTRIES) };
    for table_off in [CTRL_OFF_EL1_LOOKUP, CTRL_OFF_EL0_LOOKUP] {
        for i in 0..LOOKUP_ENTRIES {
            let base = table_off + i * 16;
            // SAFETY: the entries lie inside this vCPU's lookup tables and are written only while it is in an exit.
            unsafe {
                let dst = ctrl.0.add(base);
                std::ptr::write_unaligned(dst.cast::<u64>(), u64::MAX);
                std::ptr::write_unaligned(dst.add(8).cast::<u64>(), 0);
            }
        }
    }
}

/// The MMU state that a translation depends on.
#[derive(Clone, Copy)]
pub struct TransRegs {
    pub sctlr: u64,
    pub tcr: u64,
    pub ttbr0: u64,
    pub ttbr1: u64,
    pub mair: u64,
    pub cpacr: u64,
    pub user_direct: bool,
    /// `PSTATE.SP` is 0. Only matters at EL1.
    pub sp_el0: bool,
    /// [`VcpuPrivState::debug_flags`].
    pub debug_flags: u32,
}

impl TransRegs {
    pub fn from_priv(ps: &VcpuPrivState) -> TransRegs {
        TransRegs {
            sctlr: ps.sctlr_el1,
            tcr: ps.tcr_el1,
            ttbr0: ps.ttbr0_el1,
            ttbr1: ps.ttbr1_el1,
            mair: ps.mair_el1,
            cpacr: ps.cpacr_el1,
            user_direct: ps.user_direct != 0,
            sp_el0: ps.pstate & 1 == 0,
            debug_flags: ps.debug_flags.load(Ordering::Relaxed),
        }
    }
}

/// Result of [`JitService::translate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Translated {
    /// Executable entry address in the code cache.
    Ok(u64),
    /// Instruction abort with the ARMv8 IFSC fault status code.
    InsnAbort(u64),
    /// The backend cannot compile the block.
    Error,
    /// The code cache or the fault table has no room; the caller must flush and retry.
    Full,
}

/// Trait for reading guest physical memory during page-table walks and instruction fetches.
pub trait PhysMem: PhysReader {
    fn read_u32(&self, pa: u64) -> Option<u32>;

    /// Copies the 4 KiB page at `page_pa` so that the block can be lifted without holding a guest-memory lock.
    fn read_page(&self, page_pa: u64) -> GuestPage {
        let mut page = GuestPage::new();
        for i in 0..1024usize {
            if let Some(w) = self.read_u32(page_pa.wrapping_add((i as u64) * 4)) {
                page.set_word(i, w);
            }
        }
        page
    }
}

/// Guest memory as seen by the background translation workers.
pub trait GuestMemory: Send + Sync {
    fn read_page(&self, page_pa: u64) -> GuestPage;
}

/// A copy of one 4 KiB guest page. The bitmap records which words were readable when the page was copied.
#[derive(Clone)]
pub struct GuestPage {
    data: [u8; 4096],
    present: [u64; 16],
}

impl GuestPage {
    pub(crate) fn new() -> GuestPage {
        GuestPage {
            data: [0; 4096],
            present: [0; 16],
        }
    }

    /// Copies a page that is mapped as a whole.
    ///
    /// # Safety
    /// `src` must be readable for 4096 bytes and 8-byte aligned. The guest may write to it at the same time.
    pub(crate) unsafe fn copy_from(src: *const u8) -> GuestPage {
        let mut page = GuestPage {
            data: [0; 4096],
            present: [u64::MAX; 16],
        };
        for (i, d) in page.data.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            // SAFETY: in bounds and aligned by the caller. Volatile, because the guest may change the page meanwhile;
            // each instruction is still read in one piece.
            let two = unsafe { src.cast::<u64>().add(i).read_volatile() };
            *d = two.to_le_bytes();
        }
        page
    }

    pub(crate) fn set_word(&mut self, index: usize, word: u32) {
        debug_assert!(index < 1024);
        self.data[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
        self.present[index / 64] |= 1u64 << (index % 64);
    }

    fn word(&self, byte_off: usize) -> Option<u32> {
        if byte_off & 3 != 0 || byte_off >= 4096 {
            return None;
        }
        let i = byte_off / 4;
        if (self.present[i / 64] >> (i % 64)) & 1 == 0 {
            return None;
        }
        Some(u32::from_le_bytes(
            self.data[byte_off..byte_off + 4].try_into().unwrap(),
        ))
    }

    pub(crate) fn word_present(&self, byte_off: usize) -> bool {
        self.word(byte_off).is_some()
    }
}

impl Default for GuestPage {
    fn default() -> GuestPage {
        GuestPage::new()
    }
}

pub struct SlicePhysMem<'a> {
    pub ram: &'a [u8],
    pub ram_base: u64,
}

impl PhysReader for SlicePhysMem<'_> {
    fn read_u64(&self, pa: u64) -> Option<u64> {
        let off = pa.checked_sub(self.ram_base)? as usize;
        let slice = self.ram.get(off..off + 8)?;
        Some(u64::from_le_bytes(slice.try_into().unwrap()))
    }
}

impl PhysMem for SlicePhysMem<'_> {
    fn read_u32(&self, pa: u64) -> Option<u32> {
        let off = pa.checked_sub(self.ram_base)? as usize;
        let slice = self.ram.get(off..off + 4)?;
        Some(u32::from_le_bytes(slice.try_into().unwrap()))
    }

    fn read_page(&self, page_pa: u64) -> GuestPage {
        let mut page = GuestPage::new();
        for i in 0..1024usize {
            if let Some(w) = self.read_u32(page_pa.wrapping_add((i as u64) * 4)) {
                page.set_word(i, w);
            }
        }
        page
    }
}

/// How many blocks [`JitService::translate`] may translate beyond the requested one when no worker runs.
pub(crate) const LOOKAHEAD: usize = 4;

/// True for a call: control will likely come back behind it, through an indirect branch.
fn is_call(word: u32) -> bool {
    word & 0xFC00_0000 == 0x9400_0000 || word & 0xFFFF_FC1F == 0xD63F_0000
}

/// True for system instructions and `SVC`. If one ends a block, the stub executes it and continues behind it.
fn is_system(word: u32) -> bool {
    word & 0xFFC0_0000 == 0xD500_0000 || word & 0xFFE0_001F == 0xD400_0001
}

/// How many blocks ahead the background worker follows direct exits.
const WORKER_DEPTH: u32 = 16;

/// Maximum number of queued background translation jobs. New targets beyond it are dropped.
const WORKER_QUEUE_SIZE: usize = 64;

const WORKER_THREADS_MAX: usize = 4;

/// Number of background translation threads selected by `LUIGI_JIT_THREADS` (0 disables the worker, at most 4). The
/// default is 2 if this process may use more than twice as many CPUs as the VM has, else 1: then a second one would
/// share a core with a vCPU.
pub(crate) fn worker_threads_from_env(vcpus: usize) -> usize {
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    let default = || if cpus > 2 * vcpus { 2 } else { 1 };
    match std::env::var("LUIGI_JIT_THREADS") {
        Ok(v) => v
            .trim()
            .parse::<usize>()
            .map(|n| n.min(WORKER_THREADS_MAX))
            .unwrap_or_else(|_| default()),
        Err(_) => default(),
    }
}

#[derive(Clone)]
struct CompileConfig {
    max_insns: usize,
    optimize: bool,
    max_regs: usize,
    smp: bool,
    stats_on: bool,
    next_slot: Arc<AtomicUsize>,
    cache: Option<Arc<Store>>,
}

/// The CPU state that a translation depends on.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BlockMode {
    el: u8,
    mmu_on: bool,
    tbi: bool,
    fp_en: bool,
    /// EL0: the direct form of the user view.
    direct: bool,
    /// EL0: the `DC` instructions that `SCTLR_EL1` allows.
    dc: DcOps,
    /// EL1: `PSTATE.SP` is 0.
    sp_el0: bool,
    /// The vCPU has breakpoints at this EL.
    debug: bool,
    /// The alignment checks that `SCTLR_EL1` asks for.
    align: AlignChecks,
}

impl BlockMode {
    /// The keys of the block at `pc` in the code cache and in the block map.
    fn keys(self, pc: u64, pa: u64) -> (CacheKey, u64) {
        let BlockMode {
            el,
            mmu_on,
            tbi,
            fp_en,
            direct,
            dc,
            sp_el0,
            debug,
            align,
        } = self;
        let key = CacheKey {
            pc: block_key_pc(pc, el),
            pa,
            el,
            mmu_on,
            tbi,
            fp_en,
            direct,
            dc,
            sp_el0,
            debug,
            align,
        };
        (key, key.pa_key())
    }
}

/// Everything needed to translate a block without the vCPU that asked for it.
#[derive(Clone, Copy, Debug)]
struct TransJob {
    pc: u64,
    pa: u64,
    mode: BlockMode,
    generation: u64,
    depth: u32,
}

struct QueueState {
    jobs: VecDeque<TransJob>,
    active: usize,
    stop: bool,
}

struct JobQueue {
    state: Mutex<QueueState>,
    cv: Condvar,
    capacity: usize,
}

impl JobQueue {
    fn new(capacity: usize) -> JobQueue {
        JobQueue {
            state: Mutex::new(QueueState {
                jobs: VecDeque::new(),
                active: 0,
                stop: false,
            }),
            cv: Condvar::new(),
            capacity,
        }
    }

    fn push(&self, job: TransJob) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.stop || state.jobs.len() >= self.capacity {
            return false;
        }
        state.jobs.push_back(job);
        self.cv.notify_one();
        true
    }

    fn pop(&self) -> Option<TransJob> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if state.stop {
                return None;
            }
            if let Some(job) = state.jobs.pop_front() {
                state.active += 1;
                return Some(job);
            }
            state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn done(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.active = state.active.saturating_sub(1);
        self.cv.notify_all();
    }

    fn stop(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.stop = true;
        self.cv.notify_all();
    }

    #[cfg(test)]
    fn wait_idle(&self, timeout: std::time::Duration) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if state.jobs.is_empty() && state.active == 0 {
                return true;
            }
            let now = std::time::Instant::now();
            if now >= deadline {
                return false;
            }
            let (next, _) = self
                .cv
                .wait_timeout(state, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            state = next;
        }
    }
}

/// Owns the background translation threads. Dropping it stops and joins them.
pub(crate) struct WorkerPool {
    queue: Arc<JobQueue>,
    jit: Weak<Mutex<JitService>>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl WorkerPool {
    pub(crate) fn spawn(
        jit: &Arc<Mutex<JitService>>,
        mem: Arc<dyn GuestMemory>,
        smem: SharedMem,
        workers: usize,
    ) -> WorkerPool {
        let workers = workers.clamp(1, WORKER_THREADS_MAX);
        let queue = Arc::new(JobQueue::new(WORKER_QUEUE_SIZE));
        let cfg = {
            let mut guard = jit.lock().unwrap_or_else(|e| e.into_inner());
            guard.queue = Some(Arc::clone(&queue));
            guard.worker_depth = WORKER_DEPTH;
            guard.compile_cfg.clone()
        };
        let weak = Arc::downgrade(jit);
        let mut threads = Vec::with_capacity(workers);
        for i in 0..workers {
            let queue = Arc::clone(&queue);
            let weak = weak.clone();
            let mem = Arc::clone(&mem);
            let cfg = cfg.clone();
            let handle = std::thread::Builder::new()
                .name(format!("luigi-jit-{i}"))
                .spawn(move || worker_loop(queue, weak, mem, smem, cfg))
                .expect("spawn JIT worker thread");
            threads.push(handle);
        }
        WorkerPool {
            queue,
            jit: weak,
            threads,
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.queue.stop();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
        if let Some(jit) = self.jit.upgrade() {
            let mut guard = jit.lock().unwrap_or_else(|e| e.into_inner());
            if guard.queue.as_ref().is_some_and(|q| Arc::ptr_eq(q, &self.queue)) {
                guard.queue = None;
            }
        }
    }
}

fn worker_loop(
    queue: Arc<JobQueue>,
    jit: Weak<Mutex<JitService>>,
    mem: Arc<dyn GuestMemory>,
    smem: SharedMem,
    cfg: CompileConfig,
) {
    while let Some(job) = queue.pop() {
        let page = mem.read_page(job.pa & !0xFFF);
        let target_off = (job.pa & 0xFFF) as usize;
        if page.word_present(target_off)
            && let Ok(compiled) = compile_page(&cfg, job.pc, job.pa, job.mode, &page)
        {
            let Some(service) = jit.upgrade() else {
                queue.done();
                return;
            };
            {
                let mut guard = service.lock().unwrap_or_else(|e| e.into_inner());
                guard.publish_worker(job, compiled, smem);
            }
        }
        queue.done();
    }
}

pub struct JitService {
    compile_cfg: CompileConfig,
    el1_used: usize,
    el0_used: usize,
    cache: HashMap<CacheKey, CachedBlock>,
    /// Reverse index from a guest page to the cache keys of blocks in it, for cheap page invalidation.
    page_index: HashMap<u64, Vec<CacheKey>>,
    pub translations: u64,
    pub host_bytes: u64,
    pub invalidations: u64,
    pub(crate) translation_ns: u64,
    pub(crate) guest_insns: u64,
    pub(crate) capacity_flushes: u64,
    stats_on: bool,
    /// How many blocks to translate beyond a requested one when the worker is off.
    lookahead: usize,
    /// Bumped by every invalidation so translations that raced one are discarded.
    generation: u64,
    /// Bounded queue of lookahead targets when a background worker is running.
    queue: Option<Arc<JobQueue>>,
    worker_depth: u32,
}

/// Result of [`JitService::prepare`].
pub(crate) enum PreparedResult {
    /// The translation is already resolved (cache hit or fault) and needs no compile step.
    Ready(Translated),
    /// The block must be compiled outside the service lock.
    Pending(Box<Prepared>),
}

/// A block whose guest page has been copied and which can be lifted and compiled without the service lock.
pub(crate) struct Prepared {
    pc: u64,
    pa: u64,
    mode: BlockMode,
    generation: u64,
    page: GuestPage,
    cfg: CompileConfig,
}

impl Prepared {
    pub(crate) fn pa(&self) -> u64 {
        self.pa
    }

    pub(crate) fn mode(&self) -> BlockMode {
        self.mode
    }

    pub(crate) fn word_present(&self, byte_off: usize) -> bool {
        self.page.word_present(byte_off)
    }

    /// Lifts, optimizes and compiles the copied page. Does not touch the service or guest memory.
    pub(crate) fn compile(&self) -> Result<CompiledBlock, Translated> {
        compile_page(&self.cfg, self.pc, self.pa, self.mode, &self.page)
    }
}

/// Machine code for one block, produced outside the service lock and published later.
pub(crate) struct CompiledBlock {
    key: CacheKey,
    pa_key: u64,
    pc: u64,
    el: u8,
    pa_page: u64,
    code: Vec<u8>,
    fault_sites: Vec<luigi_x86::FaultSite>,
    exits: Vec<u64>,
    guest_insns: u32,
    words: Vec<u32>,
    slot: usize,
    elapsed_ns: u64,
}

/// Result of [`JitService::publish_request`].
pub(crate) enum PublishOutcome {
    Done(Translated, Vec<u64>),
    Retry,
}

enum BlockError {
    /// The code cache or the fault table is full.
    Full,
}

impl JitService {
    /// The persistent cache is used only if `LUIGI_CACHE_DIR` names a directory.
    pub fn new(max_insns: usize, optimize: bool, max_regs: usize, smp: bool) -> JitService {
        Self::with_cache(max_insns, optimize, max_regs, smp, open_cache_from_env(false))
    }

    /// Like [`JitService::new`], with `default_cache` also using the per-user cache directory if `LUIGI_CACHE_DIR`
    /// is unset.
    pub(crate) fn with_default_cache(
        max_insns: usize,
        optimize: bool,
        max_regs: usize,
        smp: bool,
        default_cache: bool,
    ) -> JitService {
        let cache = open_cache_from_env(default_cache);
        Self::with_cache(max_insns, optimize, max_regs, smp, cache)
    }

    fn with_cache(
        max_insns: usize,
        optimize: bool,
        max_regs: usize,
        smp: bool,
        cache: Option<Arc<Store>>,
    ) -> JitService {
        let stats_on = crate::profile::stats_enabled();
        JitService {
            compile_cfg: CompileConfig {
                max_insns: max_insns.max(1),
                optimize,
                max_regs,
                smp,
                stats_on,
                next_slot: Arc::new(AtomicUsize::new(0)),
                cache,
            },
            el1_used: 0,
            el0_used: CODE_EL0_ALLOC_START,
            cache: HashMap::new(),
            page_index: HashMap::new(),
            translations: 0,
            host_bytes: 0,
            invalidations: 0,
            translation_ns: 0,
            guest_insns: 0,
            capacity_flushes: 0,
            stats_on,
            lookahead: LOOKAHEAD,
            generation: 0,
            queue: None,
            worker_depth: WORKER_DEPTH,
        }
    }

    /// Flushes the persistent translation cache at VM shutdown.
    pub(crate) fn flush_cache(&self) {
        if let Some(store) = &self.compile_cfg.cache
            && let Err(e) = store.flush()
        {
            eprintln!("luigi: cannot flush persistent cache: {e}");
        }
    }

    /// Counters of the persistent translation cache, if it is enabled.
    pub(crate) fn cache_stats(&self) -> Option<StoreStats> {
        self.compile_cfg.cache.as_ref().map(|store| store.stats())
    }

    /// Capacity flush: resets the code-cache allocators and fault counts, clears the block map and bumps the JIT
    /// epoch. The caller must clear the lookup tables with [`clear_lookups`], and no vCPU may be in a translated
    /// block because the memory is reused.
    pub fn flush_all(&mut self, smem: SharedMem) {
        self.generation = self.generation.wrapping_add(1);
        smem.state().jit_epoch.fetch_add(1, Ordering::AcqRel);
        self.el1_used = 0;
        self.el0_used = CODE_EL0_ALLOC_START;
        self.forget_blocks(smem);
        smem.state().fault_count[0].store(0, Ordering::Release);
        smem.state().fault_count[1].store(0, Ordering::Release);
        crate::profile::reset_translations();
        if self.stats_on {
            self.capacity_flushes += 1;
        }
    }

    /// Empties the cache index and the block map. Every entry of the block map belongs to a cached block, so with few
    /// blocks only their entries are cleared instead of the whole map.
    fn forget_blocks(&mut self, smem: SharedMem) {
        if self.cache.len() < BLOCK_MAP_ENTRIES / 16 {
            for key in self.cache.keys() {
                let pa_key = key.pa_key();
                smem.clear_block_map_key(key.pc, pa_key);
            }
        } else {
            smem.clear_block_map();
        }
        self.cache.clear();
        self.page_index.clear();
    }

    /// Forgets all cached translations and clears the block map, leaving code memory, fault entries and the JIT
    /// epoch alone. The caller clears the lookup tables with [`clear_lookups`].
    pub fn drop_all(&mut self, smem: SharedMem) {
        self.generation = self.generation.wrapping_add(1);
        self.invalidations += 1;
        self.forget_blocks(smem);
        smem.state().code_drops.fetch_add(1, Ordering::AcqRel);
    }

    /// Drops the blocks of the guest page containing `pa` without touching lookup tables. Returns whether there were
    /// any.
    pub fn drop_page(&mut self, pa: u64, smem: SharedMem) -> bool {
        // A translation must see the guest bytes as they are when it is published: bumping the generation makes a
        // worker or vCPU that copied the old page discard its result.
        self.generation = self.generation.wrapping_add(1);
        self.invalidations += 1;
        let target_page = pa & !0xFFF;
        let Some(keys) = self.page_index.remove(&target_page) else {
            return false;
        };
        let mut removed = false;
        for key in keys {
            if self.cache.remove(&key).is_some() {
                let pa_key = key.pa_key();
                smem.clear_block_map_key(key.pc, pa_key);
                removed = true;
            }
        }
        if removed {
            smem.state().code_drops.fetch_add(1, Ordering::AcqRel);
        }
        removed
    }

    /// Walks the guest page tables and prepares the translation of `(pc, el)`. Called with the service lock held;
    /// a cache hit writes the block map and returns [`PreparedResult::Ready`], a miss copies the guest page so that
    /// compilation can happen outside the lock.
    pub(crate) fn prepare(
        &mut self,
        pc: u64,
        el: u8,
        regs: &TransRegs,
        smem: SharedMem,
        mem: &dyn PhysMem,
    ) -> PreparedResult {
        if !pc.is_multiple_of(4) {
            return PreparedResult::Ready(Translated::InsnAbort(0x21)); // Alignment fault
        }
        let cfg = MmuConfig {
            sctlr: regs.sctlr,
            tcr: regs.tcr,
            ttbr0: regs.ttbr0,
            ttbr1: regs.ttbr1,
            mair: regs.mair,
        };
        let mmu_on = cfg.mmu_enabled();
        let tbi = cfg.tbi0();
        let fp_en = fp_enabled(regs.cpacr, el);
        let dc = DcOps::new(regs.sctlr, el);
        let align = AlignChecks::new(regs.sctlr, el);

        // Walk guest page tables and check execute permissions (P-1).
        let pa = if mmu_on {
            let ctx = AccessCtx {
                el,
                unpriv: false,
                pan: false,
                kind: AccessKind::Fetch,
            };
            match walk(&cfg, pc, ctx, mem) {
                Ok(w) => w.pa,
                Err(fault) => return PreparedResult::Ready(Translated::InsnAbort(fault.fsc() as u64)),
            }
        } else {
            pc & 0x0000_FFFF_FFFF_FFFF
        };
        let direct = el == 0 && mmu_on && regs.user_direct;
        let mode = BlockMode {
            el,
            mmu_on,
            tbi,
            fp_en,
            direct,
            dc,
            sp_el0: el != 0 && regs.sp_el0,
            debug: regs.debug_flags & dbg_breakpoints(el) != 0,
            align,
        };
        self.prepare_resolved(pc, pa, mode, smem, mem)
    }

    /// Like [`Self::prepare`], for a target whose physical address and translation mode are already known (a
    /// lookahead target inside the same guest page).
    pub(crate) fn prepare_known(
        &mut self,
        pc: u64,
        pa: u64,
        mode: BlockMode,
        smem: SharedMem,
        mem: &dyn PhysMem,
    ) -> PreparedResult {
        self.prepare_resolved(pc, pa, mode, smem, mem)
    }

    fn prepare_resolved(
        &mut self,
        pc: u64,
        pa: u64,
        mode: BlockMode,
        smem: SharedMem,
        mem: &dyn PhysMem,
    ) -> PreparedResult {
        let (key, pa_key) = mode.keys(pc, pa);
        if let Some(hit) = self.cache.get(&key) {
            smem.write_block_map_entry(key.pc, pa_key, hit.entry_va);
            return PreparedResult::Ready(Translated::Ok(hit.entry_va));
        }
        let generation = self.generation;
        let page = mem.read_page(pa & !0xFFF);
        PreparedResult::Pending(Box::new(Prepared {
            pc,
            pa,
            mode,
            generation,
            page,
            cfg: self.compile_cfg.clone(),
        }))
    }

    /// Publishes a compiled block requested by a vCPU. Retries if the generation changed while compiling.
    pub(crate) fn publish_request(
        &mut self,
        prep: Prepared,
        compiled: CompiledBlock,
        smem: SharedMem,
    ) -> PublishOutcome {
        if prep.generation != self.generation {
            return PublishOutcome::Retry;
        }
        if let Some(hit) = self.cache.get(&compiled.key) {
            smem.write_block_map_entry(compiled.key.pc, compiled.pa_key, hit.entry_va);
            return PublishOutcome::Done(Translated::Ok(hit.entry_va), Vec::new());
        }
        match self.insert_compiled(&compiled, smem) {
            Ok((entry_va, exits)) => {
                let returned = if self.queue.is_some() {
                    self.enqueue_exits(&exits, prep.pc, prep.pa, prep.mode, prep.generation, self.worker_depth);
                    Vec::new()
                } else {
                    exits
                };
                PublishOutcome::Done(Translated::Ok(entry_va), returned)
            }
            Err(BlockError::Full) => PublishOutcome::Done(Translated::Full, Vec::new()),
        }
    }

    /// Publishes a block compiled by a background worker, or drops it if it is stale, duplicate or does not fit.
    fn publish_worker(&mut self, job: TransJob, compiled: CompiledBlock, smem: SharedMem) {
        if job.generation != self.generation {
            return;
        }
        if self.cache.contains_key(&compiled.key) {
            return;
        }
        if let Ok((_entry_va, exits)) = self.insert_compiled(&compiled, smem)
            && job.depth > 1
        {
            self.enqueue_exits(&exits, job.pc, job.pa, job.mode, job.generation, job.depth - 1);
        }
    }

    fn enqueue_exits(&mut self, exits: &[u64], pc: u64, pa: u64, mode: BlockMode, generation: u64, depth: u32) {
        if depth == 0 {
            return;
        }
        let Some(queue) = self.queue.as_ref() else {
            return;
        };
        for &target in exits {
            if (target ^ pc) & !0xFFF != 0 || !target.is_multiple_of(4) {
                continue;
            }
            let target_pa = (pa & !0xFFF) | (target & 0xFFF);
            let (key, _) = mode.keys(target, target_pa);
            if self.cache.contains_key(&key) {
                continue;
            }
            let job = TransJob {
                pc: target,
                pa: target_pa,
                mode,
                generation,
                depth,
            };
            if !queue.push(job) {
                break;
            }
        }
    }

    fn insert_compiled(&mut self, compiled: &CompiledBlock, smem: SharedMem) -> Result<(u64, Vec<u64>), BlockError> {
        // Check the fault table before allocating, so that a failure changes nothing.
        let half = usize::from(compiled.el != 0);
        let used = smem.state().fault_count[half].load(Ordering::Relaxed) as usize;
        if used + compiled.fault_sites.len() > MAX_FAULT_ENTRIES {
            return Err(BlockError::Full);
        }
        let (entry_va, rw_start) = self.alloc_code(compiled.el, &compiled.code).ok_or(BlockError::Full)?;

        smem.write_code(rw_start, &compiled.code);
        smem.insert_fault_entries(compiled.el, entry_va, &compiled.fault_sites);

        let block = CachedBlock { entry_va };
        self.page_index.entry(compiled.pa_page).or_default().push(compiled.key);
        self.cache.insert(compiled.key, block);
        smem.write_block_map_entry(compiled.key.pc, compiled.pa_key, entry_va);
        crate::profile::record_translation(
            compiled.el,
            compiled.pc,
            entry_va,
            compiled.code.len() as u64,
            compiled.guest_insns,
            &compiled.words,
            compiled.slot,
        );
        self.translations += 1;
        self.host_bytes += compiled.code.len() as u64;
        if self.stats_on {
            self.translation_ns += compiled.elapsed_ns;
            self.guest_insns += compiled.guest_insns as u64;
        }
        Ok((entry_va, compiled.exits.clone()))
    }

    /// Translates the block at `(pc, el)` for the requesting vCPU. Never flushes; returns [`Translated::Full`] if
    /// the code cache or the fault table has no room, in which case nothing changed.
    ///
    /// On [`Translated::Ok`], the value is the executable VM VA in `CODE_EL1_VA_BASE` or `CODE_EL0_VA_BASE`.
    /// On [`Translated::InsnAbort`], the value is the ARMv8 IFSC fault status code.
    pub fn translate(
        &mut self,
        pc: u64,
        el: u8,
        regs: &TransRegs,
        smem: SharedMem,
        priv_ctrl: PrivateCtrl,
        mem: &dyn PhysMem,
    ) -> Translated {
        loop {
            let prep = match self.prepare(pc, el, regs, smem, mem) {
                PreparedResult::Ready(t) => {
                    if let Translated::Ok(entry_va) = t {
                        priv_ctrl.write_lookup_entry(el, pc, entry_va);
                    }
                    return t;
                }
                PreparedResult::Pending(prep) => prep,
            };
            let (pa, mode) = (prep.pa(), prep.mode());
            let compiled = match prep.compile() {
                Ok(compiled) => compiled,
                Err(t) => return t,
            };
            match self.publish_request(*prep, compiled, smem) {
                PublishOutcome::Retry => continue,
                PublishOutcome::Done(t, exits) => {
                    if let Translated::Ok(entry_va) = t {
                        priv_ctrl.write_lookup_entry(el, pc, entry_va);
                        if !exits.is_empty() {
                            self.lookahead_sync(pc, pa, mode, exits, smem, mem);
                        }
                    }
                    return t;
                }
            }
        }
    }

    /// Translates exactly one guest instruction into a fresh code block without caching it or touching the block
    /// map. GDB single stepping uses this so that a breakpoint or memory change is observed on the next step.
    pub fn translate_one(
        &mut self,
        pc: u64,
        el: u8,
        regs: &TransRegs,
        smem: SharedMem,
        mem: &dyn PhysMem,
    ) -> Translated {
        if !pc.is_multiple_of(4) {
            return Translated::InsnAbort(0x21);
        }
        let cfg = MmuConfig {
            sctlr: regs.sctlr,
            tcr: regs.tcr,
            ttbr0: regs.ttbr0,
            ttbr1: regs.ttbr1,
            mair: regs.mair,
        };
        let mmu_on = cfg.mmu_enabled();
        let tbi = cfg.tbi0();
        let fp_en = fp_enabled(regs.cpacr, el);
        let dc = DcOps::new(regs.sctlr, el);
        let align = AlignChecks::new(regs.sctlr, el);
        let pa = if mmu_on {
            let ctx = AccessCtx {
                el,
                unpriv: false,
                pan: false,
                kind: AccessKind::Fetch,
            };
            match walk(&cfg, pc, ctx, mem) {
                Ok(w) => w.pa,
                Err(fault) => return Translated::InsnAbort(fault.fsc() as u64),
            }
        } else {
            pc & 0x0000_FFFF_FFFF_FFFF
        };
        let direct = el == 0 && mmu_on && regs.user_direct;
        let mode = BlockMode {
            el,
            mmu_on,
            tbi,
            fp_en,
            direct,
            dc,
            sp_el0: el != 0 && regs.sp_el0,
            debug: regs.debug_flags & dbg_breakpoints(el) != 0,
            align,
        };
        let page = mem.read_page(pa & !0xFFF);
        let mut cfg = self.compile_cfg.clone();
        cfg.max_insns = 1;
        cfg.cache = None;
        let compiled = match compile_page(&cfg, pc, pa, mode, &page) {
            Ok(compiled) => compiled,
            Err(t) => return t,
        };
        let half = usize::from(el != 0);
        let used = smem.state().fault_count[half].load(Ordering::Relaxed) as usize;
        if used + compiled.fault_sites.len() > MAX_FAULT_ENTRIES {
            return Translated::Full;
        }
        let Some((entry_va, rw_start)) = self.alloc_code(compiled.el, &compiled.code) else {
            return Translated::Full;
        };
        smem.write_code(rw_start, &compiled.code);
        smem.insert_fault_entries(compiled.el, entry_va, &compiled.fault_sites);
        self.translations += 1;
        self.host_bytes += compiled.code.len() as u64;
        if self.stats_on {
            self.translation_ns += compiled.elapsed_ns;
            self.guest_insns += compiled.guest_insns as u64;
        }
        Translated::Ok(entry_va)
    }

    /// Synchronous lookahead used when no background worker runs.
    fn lookahead_sync(
        &mut self,
        pc: u64,
        pa: u64,
        mode: BlockMode,
        initial: Vec<u64>,
        smem: SharedMem,
        mem: &dyn PhysMem,
    ) {
        let mut ahead = initial;
        let mut next = 0usize;
        let mut budget = self.lookahead;
        while budget > 0 && next < ahead.len() {
            let target = ahead[next];
            next += 1;
            if (target ^ pc) & !0xFFF != 0 || !target.is_multiple_of(4) {
                continue;
            }
            let target_pa = (pa & !0xFFF) | (target & 0xFFF);
            let (key, _) = mode.keys(target, target_pa);
            if mem.read_u32(target_pa).is_none() || self.cache.contains_key(&key) {
                continue;
            }
            budget -= 1;
            let prep = match self.prepare_known(target, target_pa, mode, smem, mem) {
                PreparedResult::Ready(_) => continue,
                PreparedResult::Pending(prep) => prep,
            };
            let compiled = match prep.compile() {
                Ok(compiled) => compiled,
                Err(_) => break,
            };
            match self.publish_request(*prep, compiled, smem) {
                PublishOutcome::Retry => continue,
                PublishOutcome::Done(Translated::Ok(_), exits) => ahead.extend(exits),
                PublishOutcome::Done(_, _) => break,
            }
        }
    }

    fn alloc_code(&mut self, el: u8, code: &[u8]) -> Option<(u64, usize)> {
        if el == 0 {
            let start = self.el0_used.next_multiple_of(16);
            let end = start.checked_add(code.len())?;
            if end > CODE_EL0_SIZE {
                return None;
            }
            self.el0_used = end;
            Some((CODE_EL0_VA_BASE + start as u64, CODE_EL1_SIZE + start))
        } else {
            let start = self.el1_used.next_multiple_of(16);
            let end = start.checked_add(code.len())?;
            if end > CODE_EL1_SIZE {
                return None;
            }
            self.el1_used = end;
            Some((CODE_EL1_VA_BASE + start as u64, start))
        }
    }
}

/// Lifts, optimizes and compiles a block from a previously copied guest page.
fn compile_page(
    cfg: &CompileConfig,
    pc: u64,
    pa: u64,
    mode: BlockMode,
    page: &GuestPage,
) -> Result<CompiledBlock, Translated> {
    let BlockMode {
        el,
        mmu_on,
        tbi,
        fp_en,
        direct,
        dc,
        sp_el0,
        align,
        ..
    } = mode;
    let (key, pa_key) = mode.keys(pc, pa);
    let stats_t0 = cfg.stats_on.then(std::time::Instant::now);
    let collect_words = crate::profile::block_profile_enabled();
    let host = HostFeatures::detect();
    // The block counter/profile embeds a per-run counter address, so such code is never cached.
    let cache_key = if collect_words {
        None
    } else {
        cfg.cache.as_ref().map(|_| cache_key(mode, pc, page, cfg, &host))
    };
    let relocatable = el == 0;
    let page_base_pc = pc & !0xFFF;
    let relocate_exits = |raw: &[u64]| -> Vec<u64> {
        raw.iter()
            .map(|&target| {
                if relocatable {
                    page_base_pc.wrapping_add(target)
                } else {
                    target
                }
            })
            .collect()
    };
    if let (Some(store), Some(cache_key)) = (&cfg.cache, &cache_key)
        && let Some(entry) = store.lookup(cache_key, |recorded| {
            recorded
                .iter()
                .all(|&(off, word)| page.word(off as usize) == Some(word))
        })
    {
        return Ok(CompiledBlock {
            key,
            pa_key,
            pc,
            el,
            pa_page: pa & !0xFFF,
            code: entry.code,
            fault_sites: entry.fault_sites,
            exits: relocate_exits(&entry.exits),
            guest_insns: entry.guest_insns,
            words: entry.words.iter().map(|&(_, w)| w).collect(),
            slot: 0,
            elapsed_ns: stats_t0.map(|t| t.elapsed().as_nanos() as u64).unwrap_or(0),
        });
    }

    let slot = cfg.next_slot.fetch_add(1, Ordering::Relaxed);
    let counter = crate::profile::counter_slot(slot);
    let mut guest_insns: u32 = 0;
    let mut words: Vec<u32> = Vec::new();
    let mut recorded: Vec<(u16, u32)> = Vec::new();
    let mut saw_absent = false;
    // Offsets in the page at which the guest will likely go on, besides the targets of direct exits.
    let mut resume: Vec<u64> = Vec::new();
    let mut last = (0, 0);

    let page_off = (pa & 0xFFF) as usize;
    let max_on_page = ((4096 - page_off) / 4).max(1);
    let max_insns = cfg.max_insns.min(max_on_page).max(1);
    let fetch = &mut |virt_pc: u64| -> Option<u32> {
        // Superblocks may branch backwards within the page, so any instruction of the page can be fetched.
        if (virt_pc & !0xFFF) != page_base_pc {
            return None;
        }
        let off = (virt_pc & 0xFFF) as usize;
        let Some(word) = page.word(off) else {
            if cache_key.is_some() {
                saw_absent = true;
            }
            return None;
        };
        guest_insns += 1;
        // Only for the kernel. In EL0 it does not pay: a parallel build in the guest became 6 % slower, as the additional
        // blocks spread out the code that runs.
        if el != 0 && is_call(word) {
            resume.push(off as u64 + 4);
        }
        last = (off as u64, word);
        if cache_key.is_some() {
            recorded.push((off as u16, word));
        }
        if collect_words {
            words.push(word);
        }
        Some(word)
    };

    // User code is mapped at a different address in every process (ASLR), so its translations are relocatable
    // and shared. The kernel stays where it is, and keeps absolute addresses and chaining across pages.
    let config = luigi_a64::LiftConfig {
        fp_enabled: fp_en,
        el: Some(el),
        sp_el0_in_use: sp_el0,
        smp: cfg.smp,
        dc_zva: dc.zva,
        dc_clean: dc.clean,
        check_align: align.data,
        check_sp: align.sp,
        zva_faults: !mmu_on,
    };
    let mut region = if relocatable {
        luigi_a64::lift_block_relocatable(pc, max_insns, config, fetch)
    } else {
        luigi_a64::lift_block_with(pc, max_insns, config, fetch)
    };
    if cfg.optimize {
        luigi_opt::optimize(&mut region);
    }

    let mem_mode = if !mmu_on {
        MemMode::Flat64
    } else if direct {
        MemMode::UserDirect
    } else if el == 0 {
        MemMode::UserView { tbi }
    } else {
        MemMode::KernelView
    };

    let compiled = luigi_x86::compile_owned(
        region,
        &Config {
            mem_mode,
            max_regs: cfg.max_regs,
            host,
            chain_cross_page: !cfg.smp,
            counter,
        },
    )
    .map_err(|_| Translated::Error)?;

    if is_system(last.1) {
        resume.push(last.0 + 4);
    }
    let base = if relocatable { 0 } else { page_base_pc };
    let raw_exits: Vec<u64> = (compiled.chain_sites.iter().map(|&(_, target)| target))
        .chain(
            resume
                .iter()
                .filter(|&&offset| offset < 0x1000)
                .map(|offset| base + offset),
        )
        .collect();
    if let (Some(store), Some(key)) = (&cfg.cache, &cache_key)
        && !saw_absent
    {
        recorded.sort_unstable_by_key(|&(off, _)| off);
        recorded.dedup();
        store.insert(Entry {
            key: *key,
            words: recorded,
            code: compiled.code.clone(),
            fault_sites: compiled.fault_sites.clone(),
            exits: raw_exits.clone(),
            guest_insns,
        });
    }
    let exits = relocate_exits(&raw_exits);
    let elapsed_ns = stats_t0.map(|t| t.elapsed().as_nanos() as u64).unwrap_or(0);
    Ok(CompiledBlock {
        key,
        pa_key,
        pc,
        el,
        pa_page: pa & !0xFFF,
        code: compiled.code,
        fault_sites: compiled.fault_sites,
        exits,
        guest_insns,
        words,
        slot,
        elapsed_ns,
    })
}

fn convert_fault_site(entry_va: u64, s: &luigi_x86::FaultSite) -> FaultEntry {
    let mut flags = 0u8;
    if s.is_write {
        flags |= FAULT_WRITE;
    }
    if s.sign_extend {
        flags |= FAULT_SEXT;
    }
    if s.sign_extend_to_32 {
        flags |= FAULT_SEXT32;
    }
    if s.va_in_rdx {
        flags |= FAULT_VA_IN_RDX;
    }
    if s.unpriv {
        flags |= FAULT_UNPRIV;
    }
    if s.is_imm {
        flags |= FAULT_IMM;
    }
    if s.pair_va_in_slot {
        flags |= FAULT_PAIR_VA_IN_SLOT;
    }
    FaultEntry {
        host_rip: entry_va + s.rip_offset as u64,
        next: (s.next_rip_offset as i64 - s.rip_offset as i64) as i32,
        recovery: s.recovery.saturating_sub(s.rip_offset as u32),
        guest_pc: s.guest_pc,
        disp: s.disp,
        imm_val: s.imm_val,
        base_reg: s.base_reg,
        index_reg: s.index_reg,
        scale: s.scale,
        val_reg: s.val_reg,
        size: s.size,
        flags,
        atomic_op: s.atomic_op,
        aux_reg: s.aux_reg,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::sync::{Arc, Barrier, mpsc};
    use std::thread;
    use std::time::{Duration, Instant};

    use luigi_mmu::proto::unpack_block_host;
    use luigi_mmu::views::{CTRL_FAULT_HALF_SIZE, CTRL_OFF_EL1_LOOKUP, CTRL_OFF_FAULT_TABLE, CTRL_SIZE};
    use luigi_x86::FaultSite;

    fn el1_priv() -> Box<VcpuPrivState> {
        // SAFETY: `VcpuPrivState` is a plain `#[repr(C)]` data block; all-zero is valid for its fields and atomics.
        let mut ps: Box<VcpuPrivState> = Box::new(unsafe { std::mem::zeroed() });
        ps.pstate = luigi_mmu::proto::PSTATE_EL1H;
        ps
    }

    fn test_mem() -> (SharedMem, PrivateCtrl) {
        // Leaked: `SharedState` needs more alignment than a `Vec<u8>` has, and untouched pages cost nothing.
        let ctrl = Box::leak(Box::new(crate::MmapBuf::anon(CTRL_SIZE).unwrap()));
        let code = Box::leak(Box::new(crate::MmapBuf::anon(luigi_mmu::views::CODE_RW_SIZE).unwrap()));
        // SAFETY: both mappings are leaked and live for the rest of the test process.
        let smem = unsafe { SharedMem::new(ctrl.as_ptr(), code.as_ptr()) };
        // SAFETY: the test is single-threaded apart from the block map test, which never touches lookup tables.
        let pctrl = unsafe { PrivateCtrl::new(ctrl.as_ptr()) };
        (smem, pctrl)
    }

    fn word_at(base: *mut u8, off: usize) -> u64 {
        // SAFETY: callers pass an aligned offset inside a leaked mapped buffer.
        unsafe { std::ptr::read_unaligned(base.add(off).cast::<u64>()) }
    }

    fn byte_at(base: *mut u8, off: usize) -> u8 {
        // SAFETY: callers pass an offset inside a leaked mapped buffer.
        unsafe { base.add(off).read() }
    }

    fn host_rip_at(smem: SharedMem, off: usize) -> u64 {
        word_at(smem.ctrl, off)
    }

    fn block_map_lookup(smem: SharedMem, pc: u64, pa_key: u64) -> Option<u64> {
        let first = block_map_index(pc, pa_key);
        [first, first ^ 1].into_iter().find_map(|idx| {
            let (entry_pc, entry_pa_key, word) = smem.read_block_map_word(idx);
            if entry_pc == pc && entry_pa_key == pa_key {
                unpack_block_host(word, entry_pc, entry_pa_key)
            } else {
                None
            }
        })
    }

    fn store_block_words(smem: SharedMem, idx: usize, pc: u64, pa_key: u64, host: u64) {
        let entry = smem.block_map_ptr(idx);
        // SAFETY: `idx` is inside the shared block map.
        unsafe {
            let entry = &*entry;
            entry.host.store(0, Ordering::Release);
            entry.pc.store(pc, Ordering::Release);
            entry.pa_key.store(pa_key, Ordering::Release);
            entry.host.store(host, Ordering::Release);
        }
    }

    fn colliding_keys() -> ((u64, u64), (u64, u64)) {
        let key_a = 0x1234_0000u64;
        let key_b = 0x5678_0000u64;
        let pc_a = 0u64;
        let idx_a = block_map_index(pc_a, key_a);
        let mut pc_b = 4u64;
        loop {
            if block_map_index(pc_b, key_b) == idx_a {
                return ((pc_a, key_a), (pc_b, key_b));
            }
            pc_b += 4;
        }
    }

    fn fault_site(rip_offset: usize, guest_pc: u64) -> FaultSite {
        FaultSite {
            rip_offset,
            next_rip_offset: rip_offset + 4,
            guest_pc,
            disp: 0,
            imm_val: 0,
            base_reg: 0,
            index_reg: 0xFF,
            scale: 1,
            val_reg: 0,
            size: 4,
            is_write: false,
            sign_extend: false,
            sign_extend_to_32: false,
            va_in_rdx: false,
            pair_va_in_slot: false,
            unpriv: false,
            is_imm: false,
            atomic_op: 0,
            aux_reg: 0xFF,
            recovery: 0,
        }
    }

    #[test]
    fn fault_table_appends_sorted_per_el() {
        let (smem, _) = test_mem();
        let size = std::mem::size_of::<FaultEntry>();

        smem.insert_fault_entries(1, 0x1000, &[fault_site(0x20, 0x100), fault_site(0x10, 0x104)]);
        smem.insert_fault_entries(1, 0x2000, &[fault_site(0x08, 0x108)]);
        smem.insert_fault_entries(0, 0x1000, &[fault_site(0x04, 0x200)]);

        assert_eq!(smem.state().fault_count[1].load(Ordering::Acquire), 3);
        assert_eq!(smem.state().fault_count[0].load(Ordering::Acquire), 1);
        let el1_base = CTRL_OFF_FAULT_TABLE + CTRL_FAULT_HALF_SIZE;
        let got: Vec<u64> = (0..3).map(|i| host_rip_at(smem, el1_base + i * size)).collect();
        assert_eq!(got, vec![0x1010, 0x1020, 0x2008]);
        assert_eq!(host_rip_at(smem, CTRL_OFF_FAULT_TABLE), 0x1004);
    }

    #[test]
    fn translate_flushes_when_fault_half_full() {
        let mut ps = el1_priv();
        ps.sctlr_el1 = 0; // MMU off
        let regs = TransRegs::from_priv(&ps);
        let (smem, pctrl) = test_mem();
        let code = 0x39400020u32.to_le_bytes(); // ldrb w0, [x1]
        let mem = SlicePhysMem {
            ram: &code,
            ram_base: 0,
        };
        let mut jit = JitService::new(1, false, luigi_x86::ALLOCATABLE.len(), false);
        smem.state().fault_count[1].store(MAX_FAULT_ENTRIES as u32, Ordering::Release);
        smem.state().fault_count[0].store(7, Ordering::Release);

        assert_eq!(jit.translate(0, 1, &regs, smem, pctrl, &mem), Translated::Full);
        assert!(jit.cache.is_empty(), "a full translation changes nothing");
        assert_eq!(smem.state().fault_count[0].load(Ordering::Acquire), 7);
        assert_eq!(smem.state().jit_epoch.load(Ordering::Acquire), 0);

        // The single-vCPU caller flushes and retries.
        jit.flush_all(smem);
        clear_lookups(pctrl);
        let Translated::Ok(entry_va) = jit.translate(0, 1, &regs, smem, pctrl, &mem) else {
            panic!("translation failed after capacity flush");
        };
        assert_eq!(
            smem.state().jit_epoch.load(Ordering::Acquire),
            1,
            "capacity flush bumps epoch"
        );
        assert_eq!(smem.state().fault_count[0].load(Ordering::Acquire), 0);
        let count = smem.state().fault_count[1].load(Ordering::Acquire) as usize;
        assert!(count > 0 && count < MAX_FAULT_ENTRIES, "count={count}");
        assert!(entry_va >= CODE_EL1_VA_BASE);
        let el1_base = CTRL_OFF_FAULT_TABLE + CTRL_FAULT_HALF_SIZE;
        assert!(host_rip_at(smem, el1_base) >= entry_va);
        assert_eq!(jit.cache.len(), 1);
        assert_eq!(jit.page_index.get(&0).map(Vec::len), Some(1));
    }

    /// `ldrb w0, [x1]` in every word. With the MMU off, wider loads would get a second fault entry, for their alignment
    /// check.
    fn loads(ram_size: usize) -> Vec<u8> {
        let mut ram = vec![0u8; ram_size];
        ram.as_chunks_mut::<4>().0.fill(0x39400020u32.to_le_bytes());
        ram
    }

    #[test]
    fn blocks_that_follow_are_translated_ahead_within_the_page() {
        let mut ps = el1_priv();
        ps.sctlr_el1 = 0; // MMU off
        let regs = TransRegs::from_priv(&ps);
        let (smem, pctrl) = test_mem();
        let ram = loads(0x2000);
        let mem = SlicePhysMem { ram: &ram, ram_base: 0 };
        let mut jit = JitService::new(1, false, luigi_x86::ALLOCATABLE.len(), false);

        assert!(matches!(
            jit.translate(0, 1, &regs, smem, pctrl, &mem),
            Translated::Ok(_)
        ));
        assert_eq!(jit.translations, 1 + LOOKAHEAD as u64);
        let map_entry = |pc: u64| {
            let pa_key = block_pa_key(pc, 1, false, false, false, false, DcOps::ALL, AlignChecks::MMU_OFF);
            let (entry_pc, entry_pa_key, word) = smem.read_block_map_word(block_map_index(pc, pa_key));
            assert_eq!((entry_pc, entry_pa_key), (pc, pa_key));
            unpack_block_host(word, entry_pc, entry_pa_key)
        };
        for i in 0..=LOOKAHEAD as u64 {
            assert_ne!(map_entry(i * 4), None, "block {i} can be found without an exit");
        }
        let Translated::Ok(second) = jit.translate(4, 1, &regs, smem, pctrl, &mem) else {
            panic!("second block failed");
        };
        assert_eq!(Some(second), map_entry(4));
        assert_eq!(
            jit.translations,
            1 + LOOKAHEAD as u64,
            "the second block is a cache hit"
        );

        // The last block of a page leads to the next page, whose mapping nobody has checked.
        let before = jit.translations;
        assert!(matches!(
            jit.translate(0xFFC, 1, &regs, smem, pctrl, &mem),
            Translated::Ok(_)
        ));
        assert_eq!(jit.translations, before + 1);

        jit.drop_page(0, smem);
        assert!(
            jit.cache.is_empty(),
            "blocks translated ahead are invalidated with their page"
        );
    }

    #[test]
    fn translating_ahead_never_flushes() {
        let mut ps = el1_priv();
        ps.sctlr_el1 = 0;
        let regs = TransRegs::from_priv(&ps);
        let (smem, pctrl) = test_mem();
        let ram = loads(0x1000);
        let mem = SlicePhysMem { ram: &ram, ram_base: 0 };
        let mut jit = JitService::new(1, false, luigi_x86::ALLOCATABLE.len(), false);
        // Room for the fault entry of the requested block only.
        smem.state().fault_count[1].store(MAX_FAULT_ENTRIES as u32 - 1, Ordering::Release);
        let Translated::Ok(entry_va) = jit.translate(0, 1, &regs, smem, pctrl, &mem) else {
            panic!("requested block failed");
        };
        assert_eq!(
            smem.state().jit_epoch.load(Ordering::Acquire),
            0,
            "a flush would drop the requested block"
        );
        assert_eq!(jit.cache.len(), 1);
        assert_eq!(jit.cache.values().next().map(|b| b.entry_va), Some(entry_va));
    }

    #[test]
    fn invalidate_page_uses_index_and_clears_lookup_on_removal() {
        let mut jit = JitService::new(64, false, 10, false);
        let (smem, pctrl) = test_mem();
        let key = |pc, pa| CacheKey {
            pc,
            pa,
            el: 1,
            mmu_on: false,
            tbi: false,
            fp_en: false,
            direct: false,
            dc: DcOps::ALL,
            sp_el0: false,
            debug: false,
            align: AlignChecks::MMU_OFF,
        };
        let page_a = 0x1000u64;
        let page_b = 0x2000u64;
        let k1 = key(0x10, page_a + 0x10);
        let k2 = key(0x20, page_a + 0x20);
        let k3 = key(0x30, page_b + 0x30);
        let host_of = |k: &CacheKey| CODE_EL1_VA_BASE + 0x8000 + k.pc;
        for k in [k1, k2, k3] {
            let pa_page = k.pa & !0xFFF;
            let pa_key = block_pa_key(k.pa, k.el, k.mmu_on, k.tbi, k.fp_en, k.direct, k.dc, k.align);
            smem.write_block_map_entry(k.pc, pa_key, host_of(&k));
            jit.page_index.entry(pa_page).or_default().push(k);
            jit.cache.insert(k, CachedBlock { entry_va: host_of(&k) });
        }
        let key_of = |k: &CacheKey| block_pa_key(k.pa, k.el, k.mmu_on, k.tbi, k.fp_en, k.direct, k.dc, k.align);
        let idx1 = block_map_index(k1.pc, key_of(&k1));
        let idx2 = block_map_index(k2.pc, key_of(&k2));
        let idx3 = block_map_index(k3.pc, key_of(&k3));
        assert!(
            idx1 != idx2 && idx1 != idx3 && idx2 != idx3,
            "hash collision in test setup"
        );

        assert!(!jit.drop_page(0x3000, smem));
        assert_eq!(jit.cache.len(), 3);
        assert_eq!(word_at(pctrl.0, CTRL_OFF_EL1_LOOKUP), 0);
        assert_eq!(block_map_lookup(smem, k1.pc, key_of(&k1)), Some(host_of(&k1)));

        assert!(jit.drop_page(page_a + 0x123, smem));
        assert!(!jit.cache.contains_key(&k1));
        assert!(!jit.cache.contains_key(&k2));
        assert!(jit.cache.contains_key(&k3));
        assert!(!jit.page_index.contains_key(&page_a));
        // `drop_page` leaves the lookup tables alone; the caller clears them.
        assert_eq!(word_at(pctrl.0, CTRL_OFF_EL1_LOOKUP), 0);
        clear_lookups(pctrl);
        assert_eq!(word_at(pctrl.0, CTRL_OFF_EL1_LOOKUP), u64::MAX);
        assert_eq!(word_at(pctrl.0, CTRL_OFF_EL1_LOOKUP + 8), 0);
        assert_eq!(block_map_lookup(smem, k1.pc, key_of(&k1)), None);
        assert_eq!(block_map_lookup(smem, k2.pc, key_of(&k2)), None);
        let (e3_pc, e3_key, e3_host) = smem.read_block_map_word(idx3);
        assert_eq!(e3_pc, k3.pc);
        assert_eq!(e3_key, key_of(&k3));
        assert_eq!(unpack_block_host(e3_host, e3_pc, e3_key), Some(host_of(&k3)));

        jit.flush_all(smem);
        assert!(jit.cache.is_empty());
        assert!(jit.page_index.is_empty());
        assert_eq!(block_map_lookup(smem, k3.pc, key_of(&k3)), None);
    }

    #[test]
    fn user_translations_are_shared_between_virtual_addresses() {
        const CODE: usize = 0x5000;
        let mut ram = vec![0u8; 0x6000];
        let mut put = |at: usize, v: u64| ram[at..at + 8].copy_from_slice(&v.to_le_bytes());
        // One table per level, and the code page mapped read-only at 0x7000 and at 0x9000.
        put(0x1000, 0x2003);
        put(0x2000, 0x3003);
        put(0x3000, 0x4003);
        let page = CODE as u64 | 1 << 10 | 3 << 8 | 3 << 6 | 3;
        put(0x4000 + 7 * 8, page);
        put(0x4000 + 9 * 8, page);
        put(CODE + 0x10, 0xd65f_03c0_1000_0000); // adr x0, . ; ret
        let mem = SlicePhysMem { ram: &ram, ram_base: 0 };
        let mut ps = el1_priv();
        ps.sctlr_el1 = 1;
        ps.tcr_el1 = 16 | 16 << 16 | 2 << 30;
        ps.ttbr0_el1 = 0x1000;
        let regs = TransRegs::from_priv(&ps);
        let (smem, pctrl) = test_mem();
        let mut jit = JitService::new(64, true, luigi_x86::ALLOCATABLE.len(), false);

        let first = jit.translate(0x7010, 0, &regs, smem, pctrl, &mem);
        let second = jit.translate(0x9010, 0, &regs, smem, pctrl, &mem);
        assert!(matches!(first, Translated::Ok(_)));
        assert_eq!(first, second);
        assert_eq!(jit.translations, 1);
        // The kernel keeps one translation per address.
        assert!(matches!(
            jit.translate(0x7010, 1, &regs, smem, pctrl, &mem),
            Translated::Ok(_)
        ));
        assert!(matches!(
            jit.translate(0x9010, 1, &regs, smem, pctrl, &mem),
            Translated::Ok(_)
        ));
        assert_eq!(jit.translations, 3);

        assert!(jit.drop_page(CODE as u64, smem));
        assert!(jit.cache.is_empty());
    }

    #[test]
    fn block_pa_key_distinguishes_fields() {
        let base_pa = 0x0000_1234_5678_9ABC;
        let mut seen = std::collections::HashSet::new();
        for el in [0u8, 1, 0x5A, 0xFF] {
            for mmu_on in [false, true] {
                for tbi in [false, true] {
                    for fp_en in [false, true] {
                        for direct in [false, true] {
                            for (zva, clean) in [(false, false), (false, true), (true, false), (true, true)] {
                                for (data, sp) in [(false, false), (false, true), (true, false), (true, true)] {
                                    for pa in [base_pa, base_pa | (1 << 47)] {
                                        let dc = DcOps { zva, clean };
                                        let align = AlignChecks { data, sp };
                                        let key = block_pa_key(pa, el, mmu_on, tbi, fp_en, direct, dc, align);
                                        assert_eq!(key & 0x0000_FFFF_FFFF_FFFF, pa & 0x0000_FFFF_FFFF_FFFF);
                                        assert!(seen.insert(key), "duplicate packed key {key:#x}");
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn superblock_can_branch_backwards_and_stays_in_the_page() {
        let mut ps = el1_priv();
        ps.sctlr_el1 = 0; // MMU off
        let regs = TransRegs::from_priv(&ps);
        let (smem, pctrl) = test_mem();
        let mut ram = vec![0u8; 0x2000];
        let mut put = |at: usize, w: u32| ram[at..at + 4].copy_from_slice(&w.to_le_bytes());
        put(0x1000, 0x3940_0020); // ldrb w0, [x1]
        put(0x1004, 0xd65f_03c0); // ret
        put(0x1008, 0x17ff_fffe); // b 0x1000
        let mem = SlicePhysMem { ram: &ram, ram_base: 0 };
        let mut jit = JitService::new(8, false, luigi_x86::ALLOCATABLE.len(), false);
        let status = jit.translate(0x1008, 1, &regs, smem, pctrl, &mem);
        assert!(matches!(status, Translated::Ok(_)));
        let mode = BlockMode {
            el: 1,
            mmu_on: false,
            tbi: false,
            fp_en: false,
            direct: false,
            dc: DcOps::ALL,
            sp_el0: false,
            debug: false,
            align: AlignChecks::MMU_OFF,
        };
        assert!(jit.cache.contains_key(&mode.keys(0x1008, 0x1008).0));
        // Lifting continued at 0x1000 below the entry PC and emitted the load's fault entry.
        assert_eq!(smem.state().fault_count[1].load(Ordering::Acquire), 1);
    }

    #[test]
    fn lookahead_translates_a_backward_side_exit_target() {
        let mut ps = el1_priv();
        ps.sctlr_el1 = 0; // MMU off
        let regs = TransRegs::from_priv(&ps);
        let (smem, pctrl) = test_mem();
        let mut ram = vec![0u8; 0x2000];
        let mut put = |at: usize, w: u32| ram[at..at + 4].copy_from_slice(&w.to_le_bytes());
        put(0x1000, 0x3940_0020); // ldrb w0, [x1]
        put(0x1008, 0xeb02_003f); // cmp x1, x2
        let imm19 = (-3i32 as u32) & 0x7ffff;
        put(0x100c, 0x5400_0000 | imm19 << 5); // b.eq 0x1000
        put(0x1010, 0xd65f_03c0); // ret
        let mem = SlicePhysMem { ram: &ram, ram_base: 0 };
        let mut jit = JitService::new(8, false, luigi_x86::ALLOCATABLE.len(), false);
        let status = jit.translate(0x1008, 1, &regs, smem, pctrl, &mem);
        assert!(matches!(status, Translated::Ok(_)));
        let mode = BlockMode {
            el: 1,
            mmu_on: false,
            tbi: false,
            fp_en: false,
            direct: false,
            dc: DcOps::ALL,
            sp_el0: false,
            debug: false,
            align: AlignChecks::MMU_OFF,
        };
        assert!(
            jit.cache.contains_key(&mode.keys(0x1000, 0x1000).0),
            "the backward side-exit target was translated ahead"
        );
    }

    #[test]
    fn fetch_stops_at_the_page_boundary() {
        let mut ps = el1_priv();
        ps.sctlr_el1 = 0;
        let regs = TransRegs::from_priv(&ps);
        let (smem, pctrl) = test_mem();
        let mut ram = vec![0u8; 0x2000];
        for w in ram.as_chunks_mut::<4>().0.iter_mut() {
            *w = 0x3940_0020u32.to_le_bytes(); // ldrb w0, [x1]
        }
        let mut jit = JitService::new(8, false, luigi_x86::ALLOCATABLE.len(), false);
        // b +8 from the last instruction of the page targets the next page and must not be lifted.
        let mut ram2 = ram.clone();
        ram2[0xffc..0x1000].copy_from_slice(&0x1400_0002u32.to_le_bytes());
        let mem2 = SlicePhysMem {
            ram: &ram2,
            ram_base: 0,
        };
        let status = jit.translate(0xffc, 1, &regs, smem, pctrl, &mem2);
        assert!(matches!(status, Translated::Ok(_)));
        let mode = BlockMode {
            el: 1,
            mmu_on: false,
            tbi: false,
            fp_en: false,
            direct: false,
            dc: DcOps::ALL,
            sp_el0: false,
            debug: false,
            align: AlignChecks::MMU_OFF,
        };
        assert!(jit.cache.contains_key(&mode.keys(0xffc, 0xffc).0));
        assert!(
            !jit.cache.contains_key(&mode.keys(0x1004, 0x1004).0),
            "the next page was lifted as part of this region"
        );
    }

    #[test]
    fn translate_fills_block_map_and_resets_clear_it() {
        let mut ps = el1_priv();
        ps.sctlr_el1 = 0;
        let regs = TransRegs::from_priv(&ps);
        let (smem, pctrl) = test_mem();
        let code = 0x39400020u32.to_le_bytes(); // ldrb w0, [x1]
        let mem = SlicePhysMem {
            ram: &code,
            ram_base: 0,
        };
        let mut jit = JitService::new(1, false, luigi_x86::ALLOCATABLE.len(), false);
        let pa_key = block_pa_key(0, 1, false, false, false, false, DcOps::ALL, AlignChecks::MMU_OFF);
        let idx = block_map_index(0, pa_key);

        let Translated::Ok(entry_va) = jit.translate(0, 1, &regs, smem, pctrl, &mem) else {
            panic!("translation failed");
        };
        let (entry_pc, entry_pa_key, entry_host) = smem.read_block_map_word(idx);
        assert_eq!(entry_pc, 0);
        assert_eq!(entry_pa_key, pa_key);
        assert_eq!(unpack_block_host(entry_host, entry_pc, entry_pa_key), Some(entry_va));
        let lookup_off = CTRL_OFF_EL1_LOOKUP;
        assert_eq!(word_at(pctrl.0, lookup_off), 0);
        assert_eq!(word_at(pctrl.0, lookup_off + 8), entry_va);

        // A cache hit rewrites the map entry too.
        smem.clear_block_map();
        let Translated::Ok(hit_va) = jit.translate(0, 1, &regs, smem, pctrl, &mem) else {
            panic!("cache hit failed");
        };
        assert_eq!(hit_va, entry_va);
        assert_eq!(
            unpack_block_host(smem.read_block_map_word(idx).2, 0, pa_key),
            Some(entry_va)
        );

        jit.drop_all(smem);
        assert_eq!(block_map_lookup(smem, 0, pa_key), None);
        clear_lookups(pctrl);
        assert_eq!(word_at(pctrl.0, lookup_off), u64::MAX);
        assert_eq!(word_at(pctrl.0, lookup_off + 8), 0);

        let Translated::Ok(again_va) = jit.translate(0, 1, &regs, smem, pctrl, &mem) else {
            panic!("translation after drop_all failed");
        };
        assert_eq!(block_map_lookup(smem, 0, pa_key), Some(again_va));
        jit.flush_all(smem);
        assert_eq!(block_map_lookup(smem, 0, pa_key), None);
    }

    #[test]
    fn torn_block_map_entry_is_a_miss() {
        let (smem, _) = test_mem();
        let ((pc_a, key_a), (pc_b, key_b)) = colliding_keys();
        let host_a = CODE_EL1_VA_BASE + 0x1000;
        let host_b = CODE_EL1_VA_BASE + 0x2000;
        let word_a = pack_block_host(host_a, pc_a, key_a);
        let word_b = pack_block_host(host_b, pc_b, key_b);
        assert_ne!(word_a >> 32, word_b >> 32, "tag collision in test setup");
        let idx = block_map_index(pc_a, key_a);
        assert_eq!(idx, block_map_index(pc_b, key_b));

        // Whole entries are found.
        smem.write_block_map_entry(pc_a, key_a, host_a);
        assert_eq!(block_map_lookup(smem, pc_a, key_a), Some(host_a));
        smem.write_block_map_entry(pc_b, key_b, host_b);
        assert_eq!(block_map_lookup(smem, pc_b, key_b), Some(host_b));
        assert_eq!(block_map_lookup(smem, pc_a, key_a), Some(host_a), "both slots are used");
        smem.clear_block_map_key(pc_b, key_b);
        assert_eq!(block_map_lookup(smem, pc_b, key_b), None);
        assert_eq!(block_map_lookup(smem, pc_a, key_a), Some(host_a));

        // Words mixed from the two entries: either the key or the tag does not match.
        for (pc, key, host_word) in [
            (pc_a, key_a, word_b),
            (pc_b, key_b, word_a),
            (pc_b, key_a, word_b),
            (pc_a, key_b, word_a),
        ] {
            store_block_words(smem, idx, pc, key, host_word);
            assert_eq!(
                block_map_lookup(smem, pc_a, key_a),
                None,
                "torn mix {pc:#x}/{key:#x}/{host_word:#x}"
            );
            assert_eq!(
                block_map_lookup(smem, pc_b, key_b),
                None,
                "torn mix {pc:#x}/{key:#x}/{host_word:#x}"
            );
        }
    }

    #[test]
    fn concurrent_block_map_readers_never_see_a_wrong_host() {
        let (smem, _) = test_mem();
        let ((pc_a, key_a), (pc_b, key_b)) = colliding_keys();
        let host_a = CODE_EL1_VA_BASE + 0x1000;
        let host_b = CODE_EL1_VA_BASE + 0x2000;
        assert_ne!(
            pack_block_host(host_a, pc_a, key_a) >> 32,
            pack_block_host(host_b, pc_b, key_b) >> 32,
            "tag collision in test setup"
        );
        let idx = block_map_index(pc_a, key_a);
        assert_eq!(idx, block_map_index(pc_b, key_b));

        // With the second slot taken by another block, the two blocks keep replacing each other in the first one.
        store_block_words(smem, idx ^ 1, 0xFFF0, 0xFFFF_0000, 1);

        let done = Arc::new(AtomicBool::new(false));
        let start = Arc::new(Barrier::new(2));
        let writer_done = Arc::clone(&done);
        let writer_start = Arc::clone(&start);
        let writer = std::thread::spawn(move || {
            writer_start.wait();
            for i in 0..200_000u32 {
                if i % 2 == 0 {
                    smem.write_block_map_entry(pc_a, key_a, host_a);
                } else {
                    smem.write_block_map_entry(pc_b, key_b, host_b);
                }
            }
            writer_done.store(true, Ordering::Release);
        });

        start.wait();
        let mut reads = 0u64;
        loop {
            let (entry_pc, entry_pa_key, word) = smem.read_block_map_word(idx);
            if entry_pc == pc_a
                && entry_pa_key == key_a
                && let Some(host) = unpack_block_host(word, entry_pc, entry_pa_key)
            {
                assert_eq!(host, host_a);
            }
            if entry_pc == pc_b
                && entry_pa_key == key_b
                && let Some(host) = unpack_block_host(word, entry_pc, entry_pa_key)
            {
                assert_eq!(host, host_b);
            }
            reads += 1;
            if done.load(Ordering::Acquire) {
                break;
            }
        }
        writer.join().unwrap();
        assert!(reads > 0, "reader did not run");
    }

    #[test]
    fn drop_all_keeps_code_and_fault_entries() {
        let mut ps = el1_priv();
        ps.sctlr_el1 = 0;
        let regs = TransRegs::from_priv(&ps);
        let (smem, pctrl) = test_mem();
        let code = 0x39400020u32.to_le_bytes(); // ldrb w0, [x1]
        let mem = SlicePhysMem {
            ram: &code,
            ram_base: 0,
        };
        let mut jit = JitService::new(1, false, luigi_x86::ALLOCATABLE.len(), false);
        let Translated::Ok(entry_va) = jit.translate(0, 1, &regs, smem, pctrl, &mem) else {
            panic!("translation failed");
        };
        let pa_key = block_pa_key(0, 1, false, false, false, false, DcOps::ALL, AlignChecks::MMU_OFF);
        let el1_fault = CTRL_OFF_FAULT_TABLE + CTRL_FAULT_HALF_SIZE;
        let fault_count = smem.state().fault_count[1].load(Ordering::Acquire);
        let epoch = smem.state().jit_epoch.load(Ordering::Acquire);
        let rip = host_rip_at(smem, el1_fault);
        let code_off = (entry_va - CODE_EL1_VA_BASE) as usize;
        let code_before: Vec<u8> = (0..16).map(|i| byte_at(smem.code, code_off + i)).collect();

        jit.drop_all(smem);
        assert!(jit.cache.is_empty());
        assert!(jit.page_index.is_empty());
        assert_eq!(block_map_lookup(smem, 0, pa_key), None);
        assert_eq!(smem.state().jit_epoch.load(Ordering::Acquire), epoch);
        assert_eq!(smem.state().fault_count[1].load(Ordering::Acquire), fault_count);
        assert_eq!(host_rip_at(smem, el1_fault), rip);
        let code_after: Vec<u8> = (0..16).map(|i| byte_at(smem.code, code_off + i)).collect();
        assert_eq!(code_after, code_before);

        // A new translation appends; it must not overwrite the old code or fault entries.
        let Translated::Ok(second_va) = jit.translate(0, 1, &regs, smem, pctrl, &mem) else {
            panic!("second translation failed");
        };
        assert_ne!(second_va, entry_va);
        assert_eq!(smem.state().fault_count[1].load(Ordering::Acquire), fault_count + 1);
        assert_eq!(host_rip_at(smem, el1_fault), rip);
        let code_after_second: Vec<u8> = (0..16).map(|i| byte_at(smem.code, code_off + i)).collect();
        assert_eq!(code_after_second, code_before);
        assert_eq!(smem.state().jit_epoch.load(Ordering::Acquire), epoch);
    }

    #[test]
    fn translate_full_changes_nothing() {
        let mut ps = el1_priv();
        ps.sctlr_el1 = 0;
        let regs = TransRegs::from_priv(&ps);
        let (smem, pctrl) = test_mem();
        let code = 0x39400020u32.to_le_bytes(); // ldrb w0, [x1]
        let mem = SlicePhysMem {
            ram: &code,
            ram_base: 0,
        };
        let mut jit = JitService::new(1, false, luigi_x86::ALLOCATABLE.len(), false);
        let pa_key = block_pa_key(0, 1, false, false, false, false, DcOps::ALL, AlignChecks::MMU_OFF);
        let el1_fault = CTRL_OFF_FAULT_TABLE + CTRL_FAULT_HALF_SIZE;
        let code_before: Vec<u8> = (0..64).map(|i| byte_at(smem.code, i)).collect();

        // Fault table full.
        smem.state().fault_count[1].store(MAX_FAULT_ENTRIES as u32, Ordering::Release);
        let fault_word = host_rip_at(smem, el1_fault);
        assert_eq!(jit.translate(0, 1, &regs, smem, pctrl, &mem), Translated::Full);
        assert_eq!(
            smem.state().fault_count[1].load(Ordering::Acquire),
            MAX_FAULT_ENTRIES as u32
        );
        assert_eq!(host_rip_at(smem, el1_fault), fault_word);
        assert_eq!(smem.state().jit_epoch.load(Ordering::Acquire), 0);
        assert_eq!(jit.translations, 0);
        assert_eq!(jit.host_bytes, 0);
        assert!(jit.cache.is_empty());
        assert!(jit.page_index.is_empty());
        assert_eq!(jit.el1_used, 0);
        assert_eq!(jit.el0_used, CODE_EL0_ALLOC_START);
        assert_eq!(block_map_lookup(smem, 0, pa_key), None);
        assert_eq!(word_at(pctrl.0, CTRL_OFF_EL1_LOOKUP), 0);
        let code_after: Vec<u8> = (0..64).map(|i| byte_at(smem.code, i)).collect();
        assert_eq!(code_after, code_before);

        // Code cache full.
        smem.state().fault_count[1].store(0, Ordering::Release);
        jit.el1_used = CODE_EL1_SIZE;
        assert_eq!(jit.translate(0, 1, &regs, smem, pctrl, &mem), Translated::Full);
        assert_eq!(smem.state().fault_count[1].load(Ordering::Acquire), 0);
        assert_eq!(jit.el1_used, CODE_EL1_SIZE);
        assert_eq!(smem.state().jit_epoch.load(Ordering::Acquire), 0);
        assert_eq!(jit.translations, 0);
        assert_eq!(jit.host_bytes, 0);
        assert!(jit.cache.is_empty());
        assert!(jit.page_index.is_empty());
        assert_eq!(block_map_lookup(smem, 0, pa_key), None);
        assert_eq!(word_at(pctrl.0, CTRL_OFF_EL1_LOOKUP), 0);
        let code_after_cache_full: Vec<u8> = (0..64).map(|i| byte_at(smem.code, i)).collect();
        assert_eq!(code_after_cache_full, code_before);
    }
    struct TestMemory {
        page: Mutex<Vec<u8>>,
    }

    impl TestMemory {
        fn new(ram: &[u8]) -> Arc<TestMemory> {
            let mut page = vec![0u8; 4096];
            let n = ram.len().min(4096);
            page[..n].copy_from_slice(&ram[..n]);
            Arc::new(TestMemory { page: Mutex::new(page) })
        }

        fn replace_page(&self, bytes: &[u8]) {
            let mut page = self.page.lock().unwrap_or_else(|e| e.into_inner());
            page.fill(0);
            let n = bytes.len().min(4096);
            page[..n].copy_from_slice(&bytes[..n]);
        }
    }

    impl PhysReader for TestMemory {
        fn read_u64(&self, pa: u64) -> Option<u64> {
            let page = self.page.lock().unwrap_or_else(|e| e.into_inner());
            let off = pa as usize;
            let slice = page.get(off..off.checked_add(8)?)?;
            Some(u64::from_le_bytes(slice.try_into().unwrap()))
        }
    }

    impl PhysMem for TestMemory {
        fn read_u32(&self, pa: u64) -> Option<u32> {
            let page = self.page.lock().unwrap_or_else(|e| e.into_inner());
            let off = pa as usize;
            let slice = page.get(off..off.checked_add(4)?)?;
            Some(u32::from_le_bytes(slice.try_into().unwrap()))
        }

        fn read_page(&self, page_pa: u64) -> GuestPage {
            let mut out = GuestPage::new();
            if page_pa != 0 {
                return out;
            }
            let page = self.page.lock().unwrap_or_else(|e| e.into_inner());
            for i in 0..1024usize {
                let off = i * 4;
                let word = u32::from_le_bytes(page[off..off + 4].try_into().unwrap());
                out.set_word(i, word);
            }
            out
        }
    }

    impl GuestMemory for TestMemory {
        fn read_page(&self, page_pa: u64) -> GuestPage {
            <TestMemory as PhysMem>::read_page(self, page_pa)
        }
    }

    struct GatedMemory {
        inner: Arc<TestMemory>,
        entered: Mutex<Option<mpsc::Sender<()>>>,
        release: Mutex<Option<mpsc::Receiver<()>>>,
    }

    impl GuestMemory for GatedMemory {
        fn read_page(&self, page_pa: u64) -> GuestPage {
            if let Some(tx) = self.entered.lock().unwrap_or_else(|e| e.into_inner()).take() {
                let _ = tx.send(());
            }
            if let Some(rx) = self.release.lock().unwrap_or_else(|e| e.into_inner()).take() {
                let _ = rx.recv();
            }
            <TestMemory as PhysMem>::read_page(&self.inner, page_pa)
        }
    }

    fn page_from_bytes(bytes: &[u8]) -> GuestPage {
        let mut page = GuestPage::new();
        for i in 0..1024usize {
            let off = i * 4;
            let word = if off + 4 <= bytes.len() {
                u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
            } else {
                0
            };
            page.set_word(i, word);
        }
        page
    }

    #[test]
    fn worker_publishes_lookahead_into_block_map_only() {
        let ram = loads(0x1000);
        let mut ps = el1_priv();
        ps.sctlr_el1 = 0;
        let regs = TransRegs::from_priv(&ps);
        let (smem, pctrl) = test_mem();
        let mem = SlicePhysMem { ram: &ram, ram_base: 0 };
        let fake = TestMemory::new(&ram);
        let jit = Arc::new(Mutex::new(JitService::new(
            1,
            false,
            luigi_x86::ALLOCATABLE.len(),
            false,
        )));
        let mem_dyn: Arc<dyn GuestMemory> = fake;
        let pool = WorkerPool::spawn(&jit, mem_dyn, smem, 1);

        let first = {
            let mut guard = jit.lock().unwrap_or_else(|e| e.into_inner());
            guard.translate(0, 1, &regs, smem, pctrl, &mem)
        };
        let Translated::Ok(first_va) = first else {
            panic!("requested block failed: {first:?}");
        };
        assert!(
            pool.queue.wait_idle(Duration::from_secs(5)),
            "worker did not drain its queue"
        );

        let guard = jit.lock().unwrap_or_else(|e| e.into_inner());
        let expected = 1 + WORKER_DEPTH as u64;
        assert_eq!(guard.translations, expected);
        assert_eq!(guard.cache.len(), expected as usize);
        for i in 0..=WORKER_DEPTH as u64 {
            let pc = i * 4;
            let pa_key = block_pa_key(pc, 1, false, false, false, false, DcOps::ALL, AlignChecks::MMU_OFF);
            assert_ne!(block_map_lookup(smem, pc, pa_key), None, "block {pc:#x} is mapped");
        }
        let beyond = (WORKER_DEPTH as u64 + 1) * 4;
        let beyond_key = block_pa_key(beyond, 1, false, false, false, false, DcOps::ALL, AlignChecks::MMU_OFF);
        assert_eq!(block_map_lookup(smem, beyond, beyond_key), None);
        assert_eq!(
            block_map_lookup(
                smem,
                0,
                block_pa_key(0, 1, false, false, false, false, DcOps::ALL, AlignChecks::MMU_OFF)
            ),
            Some(first_va)
        );
        // The worker publishes only into the block map; the lookup entry for pc=4 stays untouched.
        assert_eq!(word_at(pctrl.0, CTRL_OFF_EL1_LOOKUP + 16), 0);
        drop(guard);
        drop(pool);
    }

    #[test]
    fn worker_discards_block_after_drop_page_between_fetch_and_publish() {
        let ram = loads(0x1000);
        let mut ps = el1_priv();
        ps.sctlr_el1 = 0;
        let regs = TransRegs::from_priv(&ps);
        let (smem, pctrl) = test_mem();
        let mem = SlicePhysMem { ram: &ram, ram_base: 0 };
        let inner = TestMemory::new(&ram);
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let gated: Arc<dyn GuestMemory> = Arc::new(GatedMemory {
            inner,
            entered: Mutex::new(Some(entered_tx)),
            release: Mutex::new(Some(release_rx)),
        });
        let jit = Arc::new(Mutex::new(JitService::new(
            1,
            false,
            luigi_x86::ALLOCATABLE.len(),
            false,
        )));
        let pool = WorkerPool::spawn(&jit, gated, smem, 1);

        let first = {
            let mut guard = jit.lock().unwrap_or_else(|e| e.into_inner());
            guard.translate(0, 1, &regs, smem, pctrl, &mem)
        };
        assert!(matches!(first, Translated::Ok(_)), "{first:?}");
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("worker did not fetch the lookahead page");

        // The worker has copied the page and waits before publishing.
        let removed = {
            let mut guard = jit.lock().unwrap_or_else(|e| e.into_inner());
            let removed = guard.drop_page(0, smem);
            assert!(guard.cache.is_empty(), "drop_page removes the requested block");
            removed
        };
        assert!(removed);
        release_tx.send(()).expect("release worker");
        assert!(pool.queue.wait_idle(Duration::from_secs(5)), "worker did not finish");

        let guard = jit.lock().unwrap_or_else(|e| e.into_inner());
        assert!(guard.cache.is_empty(), "stale lookahead block was published");
        assert_eq!(guard.translations, 1, "only the requested block was published");
        let key4 = block_pa_key(4, 1, false, false, false, false, DcOps::ALL, AlignChecks::MMU_OFF);
        assert_eq!(block_map_lookup(smem, 4, key4), None);
        drop(guard);
        drop(pool);
    }

    #[test]
    fn worker_depth_follows_a_synthetic_call_graph() {
        // Every block is a direct jump to the next one, so the graph is a 1024-block chain in one page.
        let ram = bonds_chain(0x1000);
        let mut ps = el1_priv();
        ps.sctlr_el1 = 0;
        let regs = TransRegs::from_priv(&ps);
        let (smem, pctrl) = test_mem();
        let mem = SlicePhysMem { ram: &ram, ram_base: 0 };
        let fake = TestMemory::new(&ram);
        let jit = Arc::new(Mutex::new(JitService::new(
            1,
            false,
            luigi_x86::ALLOCATABLE.len(),
            false,
        )));
        let mem_dyn: Arc<dyn GuestMemory> = fake;
        let pool = WorkerPool::spawn(&jit, mem_dyn, smem, 1);
        let first = {
            let mut guard = jit.lock().unwrap_or_else(|e| e.into_inner());
            guard.translate(0, 1, &regs, smem, pctrl, &mem)
        };
        assert!(matches!(first, Translated::Ok(_)), "{first:?}");
        assert!(pool.queue.wait_idle(Duration::from_secs(5)));
        let guard = jit.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(guard.translations, 1 + WORKER_DEPTH as u64);
        let last = WORKER_DEPTH as u64 * 4;
        let pa_key = block_pa_key(last, 1, false, false, false, false, DcOps::ALL, AlignChecks::MMU_OFF);
        assert_ne!(block_map_lookup(smem, last, pa_key), None);
        let past = (WORKER_DEPTH as u64 + 1) * 4;
        let past_key = block_pa_key(past, 1, false, false, false, false, DcOps::ALL, AlignChecks::MMU_OFF);
        assert_eq!(block_map_lookup(smem, past, past_key), None);
        assert_eq!(guard.cache.len(), 1 + WORKER_DEPTH as usize);
        assert!(
            guard.cache.len() > 1 + LOOKAHEAD,
            "worker depth must beat synchronous lookahead"
        );
        drop(guard);
        drop(pool);
    }

    fn bonds_chain(ram_size: usize) -> Vec<u8> {
        let mut ram = vec![0u8; ram_size];
        // `b +4` with max_insns=1 ends the block with a direct exit to the next instruction.
        ram.as_chunks_mut::<4>().0.fill(0x1400_0001u32.to_le_bytes());
        ram
    }

    #[test]
    fn worker_queue_is_bounded() {
        let queue = JobQueue::new(WORKER_QUEUE_SIZE);
        let job = TransJob {
            pc: 0,
            pa: 0,
            mode: BlockMode {
                el: 1,
                mmu_on: false,
                tbi: false,
                fp_en: false,
                direct: false,
                dc: DcOps::ALL,
                sp_el0: false,
                debug: false,
                align: AlignChecks::MMU_OFF,
            },
            generation: 0,
            depth: WORKER_DEPTH,
        };
        for _ in 0..WORKER_QUEUE_SIZE {
            assert!(queue.push(job));
        }
        assert!(!queue.push(job), "queue accepted more than its capacity");
        queue.stop();
    }

    #[test]
    fn worker_stops_and_joins_on_drop() {
        let (smem, _pctrl) = test_mem();
        let fake = TestMemory::new(&loads(0x1000));
        let jit = Arc::new(Mutex::new(JitService::new(
            8,
            false,
            luigi_x86::ALLOCATABLE.len(),
            false,
        )));
        let mem_dyn: Arc<dyn GuestMemory> = fake;
        let pool = WorkerPool::spawn(&jit, mem_dyn, smem, 1);
        let jit2 = Arc::clone(&jit);
        let (tx, rx) = mpsc::channel();
        let dropper = thread::spawn(move || {
            drop(pool);
            drop(jit2);
            let _ = tx.send(());
        });
        rx.recv_timeout(Duration::from_secs(5))
            .expect("worker pool drop deadlocked");
        dropper.join().unwrap();
        drop(jit);
    }

    #[test]
    fn stress_concurrent_translation_and_invalidation() {
        fn version_page(v: u64) -> Vec<u8> {
            let imm = (v & 0x7FFF) as u32 | 1;
            let movz_x0 = 0xD280_0000u32 | (imm << 5);
            // cbz x0, +0xFC from pc=4 targets 0x100; fallthrough at 8 is `ret`.
            let cbz = 0xB400_0000u32 | (0x3F << 5);
            let ret = 0xD65F_03C0u32;
            let movz_x1 = 0xD280_0000u32 | (imm << 5) | 1;
            let mut bytes = vec![0u8; 4096];
            let mut put = |at: usize, w: u32| bytes[at..at + 4].copy_from_slice(&w.to_le_bytes());
            put(0, movz_x0);
            put(4, cbz);
            put(8, ret);
            put(0x100, movz_x1);
            put(0x104, ret);
            bytes
        }
        fn expected_cfg() -> CompileConfig {
            CompileConfig {
                max_insns: 8,
                optimize: false,
                max_regs: luigi_x86::ALLOCATABLE.len(),
                smp: false,
                stats_on: false,
                next_slot: Arc::new(AtomicUsize::new(0)),
                cache: None,
            }
        }

        let mut ps = el1_priv();
        ps.sctlr_el1 = 0;
        let regs = TransRegs::from_priv(&ps);
        let (smem, _pctrl) = test_mem();
        let page = TestMemory::new(&version_page(1));
        let jit = Arc::new(Mutex::new(JitService::new(
            8,
            false,
            luigi_x86::ALLOCATABLE.len(),
            false,
        )));
        let mem_dyn: Arc<dyn GuestMemory> = Arc::clone(&page) as Arc<dyn GuestMemory>;
        let pool = WorkerPool::spawn(&jit, mem_dyn, smem, 2);
        let mode = BlockMode {
            el: 1,
            mmu_on: false,
            tbi: false,
            fp_en: false,
            direct: false,
            dc: DcOps::ALL,
            sp_el0: false,
            debug: false,
            align: AlignChecks::MMU_OFF,
        };
        let done = Arc::new(AtomicBool::new(false));

        let mut requesters = Vec::new();
        for id in 0..3u64 {
            let jit = Arc::clone(&jit);
            let page = Arc::clone(&page);
            let done = Arc::clone(&done);
            requesters.push(thread::spawn(move || {
                let pc = if id % 2 == 0 { 0u64 } else { 0x100u64 };
                let mut attempts = 0u64;
                while !done.load(Ordering::Relaxed) {
                    let prep = {
                        let mut guard = jit.lock().unwrap_or_else(|e| e.into_inner());
                        let mem: &dyn PhysMem = &*page;
                        match guard.prepare(pc, 1, &regs, smem, mem) {
                            PreparedResult::Ready(Translated::Ok(_)) => continue,
                            PreparedResult::Ready(t) => panic!("prepare failed: {t:?}"),
                            PreparedResult::Pending(prep) => prep,
                        }
                    };
                    let compiled = match prep.compile() {
                        Ok(compiled) => compiled,
                        Err(t) => panic!("compile failed: {t:?}"),
                    };
                    let mut guard = jit.lock().unwrap_or_else(|e| e.into_inner());
                    match guard.publish_request(*prep, compiled, smem) {
                        PublishOutcome::Retry => {}
                        PublishOutcome::Done(t, _) => {
                            assert!(matches!(t, Translated::Ok(_)), "publish failed: {t:?}");
                            attempts += 1;
                        }
                    }
                }
                attempts
            }));
        }

        let deadline = Instant::now() + Duration::from_secs(1);
        let mut version = 1u64;
        while Instant::now() < deadline {
            version += 1;
            let bytes = version_page(version);
            page.replace_page(&bytes);
            let copied = page_from_bytes(&bytes);
            let ea = compile_page(&expected_cfg(), 0, 0, mode, &copied).expect("compile block A");
            let eb = compile_page(&expected_cfg(), 0x100, 0x100, mode, &copied).expect("compile block B");
            {
                let mut guard = jit.lock().unwrap_or_else(|e| e.into_inner());
                guard.drop_page(0, smem);
            }
            // Every block still present after drop_page returned must have been compiled from the current bytes.
            let guard = jit.lock().unwrap_or_else(|e| e.into_inner());
            for &(pc, expected) in &[(0u64, ea.code.as_slice()), (0x100u64, eb.code.as_slice())] {
                let key = mode.keys(pc, pc).0;
                if let Some(block) = guard.cache.get(&key) {
                    let off = (block.entry_va - CODE_EL1_VA_BASE) as usize;
                    let actual: Vec<u8> = (0..expected.len()).map(|i| byte_at(smem.code, off + i)).collect();
                    assert_eq!(
                        actual, expected,
                        "stale code in cache for pc={pc:#x}, version={version}"
                    );
                }
                let pa_key = block_pa_key(pc, 1, false, false, false, false, DcOps::ALL, AlignChecks::MMU_OFF);
                if let Some(host_va) = block_map_lookup(smem, pc, pa_key) {
                    let off = (host_va - CODE_EL1_VA_BASE) as usize;
                    let actual: Vec<u8> = (0..expected.len()).map(|i| byte_at(smem.code, off + i)).collect();
                    assert_eq!(
                        actual, expected,
                        "stale code in block map for pc={pc:#x}, version={version}"
                    );
                }
            }
            drop(guard);
            thread::sleep(Duration::from_micros(100));
        }
        done.store(true, Ordering::Relaxed);
        for t in requesters {
            t.join().expect("requester panicked");
        }
        drop(pool);
        let guard = jit.lock().unwrap_or_else(|e| e.into_inner());
        assert!(
            guard.translations > 0,
            "no blocks were translated during the stress test"
        );
        drop(guard);
    }

    fn test_store() -> Arc<Store> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "luigi-pcache-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Arc::new(Store::open(&dir, BUILD_ID, 64 << 20).unwrap())
    }

    fn cache_cfg(cache: Arc<Store>, max_insns: usize) -> CompileConfig {
        CompileConfig {
            max_insns,
            optimize: true,
            max_regs: luigi_x86::ALLOCATABLE.len(),
            smp: false,
            stats_on: false,
            next_slot: Arc::new(AtomicUsize::new(0)),
            cache: Some(cache),
        }
    }

    #[test]
    fn the_default_cache_directory_is_used_only_on_request() {
        let os = |s: &'static str| Some(OsStr::new(s));
        let location = |explicit, on, xdg, home| cache_location(explicit, on, xdg, home);
        let default = |dir: &str| CacheLocation::Default(dir.into());
        // Not asked for: unit tests, the KVM suites and the harness write nothing.
        assert_eq!(location(None, false, os("/x"), os("/h")), CacheLocation::Off);
        assert_eq!(location(None, true, os("/x"), os("/h")), default("/x/luigi"));
        assert_eq!(location(None, true, None, os("/h")), default("/h/.cache/luigi"));
        assert_eq!(location(None, true, os(""), os("/h")), default("/h/.cache/luigi"));
        assert_eq!(location(None, true, os("rel"), os("/h")), default("/h/.cache/luigi"));
        assert_eq!(location(None, true, None, None), CacheLocation::Off);
        assert_eq!(location(None, true, None, os("rel")), CacheLocation::Off);
        // The variable wins, with or without the request.
        for on in [false, true] {
            assert_eq!(location(os(""), on, os("/x"), os("/h")), CacheLocation::Off);
            assert_eq!(location(os("off"), on, os("/x"), os("/h")), CacheLocation::Off);
            assert_eq!(
                location(os("/d"), on, os("/x"), os("/h")),
                CacheLocation::Explicit("/d".into())
            );
        }
    }

    #[test]
    fn no_default_cache_in_a_libvirt_domain_directory() {
        for dir in [
            "/home/u/.config/libvirt/qemu/lib/domain-1-alpine/.cache",
            "/var/lib/libvirt/qemu/domain-12-alpine/.cache",
        ] {
            let got = cache_location(None, true, Some(OsStr::new(dir)), Some(OsStr::new("/home/u")));
            assert_eq!(got, CacheLocation::Off, "{dir}");
        }
        assert!(!is_libvirt_domain_cache(Path::new("/home/u/domain-1/.cache")));
        assert!(!is_libvirt_domain_cache(Path::new("/home/u/libvirt/.cache")));
    }

    #[test]
    fn a_default_directory_that_cannot_be_ours_is_not_created() {
        // SAFETY: geteuid has no preconditions.
        if unsafe { libc::geteuid() } == 0 {
            return;
        }
        // The deepest existing part of the path is `/`, which belongs to root.
        assert!(!under_own_directory(Path::new("/nonexistent/.cache/luigi")));
        let dir = std::env::temp_dir().join(format!("luigi-default-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let store = open_cache(CacheLocation::Default(dir.join("cache/luigi")), 1 << 20);
        assert!(store.is_some());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn persistent_cache_gives_identical_code_fault_table_and_exits_across_services() {
        let store = test_store();
        let mut ram = vec![0u8; 4096];
        ram[0..4].copy_from_slice(&0x39400020u32.to_le_bytes()); // ldrb w0, [x1]
        let mut ps = el1_priv();
        ps.sctlr_el1 = 0; // MMU off
        let regs = TransRegs::from_priv(&ps);
        let mem = SlicePhysMem { ram: &ram, ram_base: 0 };
        let (smem1, _) = test_mem();
        let (smem2, _) = test_mem();
        let mut jit1 = JitService::with_cache(1, false, luigi_x86::ALLOCATABLE.len(), false, Some(Arc::clone(&store)));
        let mut jit2 = JitService::with_cache(1, false, luigi_x86::ALLOCATABLE.len(), false, Some(Arc::clone(&store)));
        let compile_one = |jit: &mut JitService, smem| match jit.prepare(0, 1, &regs, smem, &mem) {
            PreparedResult::Pending(prep) => prep.compile().unwrap(),
            PreparedResult::Ready(_) => panic!("fresh service cached the block in memory"),
        };
        let first = compile_one(&mut jit1, smem1);
        store.flush().unwrap();
        let second = compile_one(&mut jit2, smem2);

        assert!(!first.fault_sites.is_empty());
        assert!(!first.exits.is_empty());
        assert_eq!(first.code, second.code);
        assert_eq!(first.fault_sites, second.fault_sites);
        assert_eq!(first.exits, second.exits);
        assert_eq!(first.guest_insns, second.guest_insns);
        let stats = store.stats();
        assert_eq!(stats.inserted, 1);
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.hits, 1);
    }

    #[test]
    fn persistent_cache_misses_on_changed_guest_word() {
        let store = test_store();
        let cfg = cache_cfg(Arc::clone(&store), 8);
        let mode = BlockMode {
            el: 1,
            mmu_on: false,
            tbi: false,
            fp_en: true,
            direct: false,
            dc: DcOps::ALL,
            sp_el0: false,
            debug: false,
            align: AlignChecks::MMU_OFF,
        };
        let mut ram1 = vec![0u8; 4096];
        ram1[0..4].copy_from_slice(&0x39400020u32.to_le_bytes()); // ldrb w0, [x1]
        let mut ram2 = ram1.clone();
        ram2[0..4].copy_from_slice(&0x39400040u32.to_le_bytes()); // ldrb w0, [x2]
        let page1 = page_from_bytes(&ram1);
        let page2 = page_from_bytes(&ram2);

        let first = compile_page(&cfg, 0, 0, mode, &page1).unwrap();
        let stats = store.stats();
        assert_eq!((stats.misses, stats.hits, stats.inserted), (1, 0, 1));
        let changed = compile_page(&cfg, 0, 0, mode, &page2).unwrap();
        assert_ne!(first.code, changed.code);
        let stats = store.stats();
        assert_eq!((stats.misses, stats.hits, stats.inserted), (2, 0, 2));
        let again = compile_page(&cfg, 0, 0, mode, &page2).unwrap();
        assert_eq!(changed.code, again.code);
        assert_eq!(changed.fault_sites, again.fault_sites);
        assert_eq!(changed.exits, again.exits);
        let stats = store.stats();
        assert_eq!((stats.misses, stats.hits, stats.inserted), (2, 1, 2));
    }

    #[test]
    fn persistent_cache_hits_el0_at_another_virtual_page() {
        let store = test_store();
        let cfg = cache_cfg(Arc::clone(&store), 1);
        let mode = BlockMode {
            el: 0,
            mmu_on: true,
            tbi: false,
            fp_en: true,
            direct: false,
            dc: DcOps::ALL,
            sp_el0: false,
            debug: false,
            align: AlignChecks::MMU_OFF,
        };
        let mut ram = vec![0u8; 4096];
        ram[0x10..0x14].copy_from_slice(&0x1400_0002u32.to_le_bytes()); // b +8
        let page = page_from_bytes(&ram);
        let first = compile_page(&cfg, 0x1000_0010, 0x2000_0010, mode, &page).unwrap();
        let second = compile_page(&cfg, 0x3000_0010, 0x4000_0010, mode, &page).unwrap();
        let stats = store.stats();
        assert_eq!((stats.misses, stats.hits, stats.inserted), (1, 1, 1));
        assert_eq!(first.code, second.code);
        assert_eq!(first.fault_sites, second.fault_sites);
        assert_eq!(
            first.exits.first().map(|&t| t & !0xFFF),
            Some(0x1000_0000),
            "the first translation exits inside its own page"
        );
        assert_eq!(
            second.exits.first().map(|&t| t & !0xFFF),
            Some(0x3000_0000),
            "the cached translation is relocated to the hitting page"
        );
    }

    #[test]
    fn persistent_cache_misses_el1_at_another_pc() {
        let store = test_store();
        let cfg = cache_cfg(Arc::clone(&store), 1);
        let mode = BlockMode {
            el: 1,
            mmu_on: false,
            tbi: false,
            fp_en: true,
            direct: false,
            dc: DcOps::ALL,
            sp_el0: false,
            debug: false,
            align: AlignChecks::MMU_OFF,
        };
        let mut ram = vec![0u8; 4096];
        ram[0..4].copy_from_slice(&0xd65f03c0u32.to_le_bytes()); // ret
        let page = page_from_bytes(&ram);
        compile_page(&cfg, 0x4000_0000, 0x5000_0000, mode, &page).unwrap();
        compile_page(&cfg, 0x4000_1000, 0x5000_1000, mode, &page).unwrap();
        let stats = store.stats();
        assert_eq!((stats.misses, stats.hits, stats.inserted), (2, 0, 2));
    }

    #[test]
    fn persistent_cache_misses_on_different_mode_bits() {
        let store = test_store();
        let cfg = cache_cfg(Arc::clone(&store), 8);
        let mut ram = vec![0u8; 4096];
        ram[0..4].copy_from_slice(&0xd65f03c0u32.to_le_bytes()); // ret
        let page = page_from_bytes(&ram);
        let base = BlockMode {
            el: 0,
            mmu_on: true,
            tbi: false,
            fp_en: true,
            direct: false,
            dc: DcOps::ALL,
            sp_el0: false,
            debug: false,
            align: AlignChecks::MMU_OFF,
        };
        let variants = [
            base,
            BlockMode { tbi: true, ..base },
            BlockMode { fp_en: false, ..base },
            BlockMode { direct: true, ..base },
            BlockMode {
                dc: DcOps {
                    zva: false,
                    ..DcOps::ALL
                },
                ..base
            },
            BlockMode {
                dc: DcOps {
                    clean: false,
                    ..DcOps::ALL
                },
                ..base
            },
            BlockMode { mmu_on: false, ..base },
            BlockMode {
                debug: false,
                align: AlignChecks::NONE,
                ..base
            },
            BlockMode {
                debug: false,
                align: AlignChecks { data: true, sp: true },
                ..base
            },
        ];
        for (i, mode) in variants.iter().enumerate() {
            compile_page(&cfg, 0x1000, 0x2000, *mode, &page).unwrap();
            let stats = store.stats();
            assert_eq!(stats.hits, 0, "variant {i} hit");
            assert_eq!(stats.misses, i as u64 + 1);
            assert_eq!(stats.inserted, i as u64 + 1);
        }
        compile_page(&cfg, 0x1000, 0x2000, base, &page).unwrap();
        assert_eq!(store.stats().hits, 1);
    }

    #[test]
    fn persistent_cache_does_not_store_entries_with_absent_words() {
        let store = test_store();
        let cfg = cache_cfg(Arc::clone(&store), 8);
        let mode = BlockMode {
            el: 1,
            mmu_on: false,
            tbi: false,
            fp_en: true,
            direct: false,
            dc: DcOps::ALL,
            sp_el0: false,
            debug: false,
            align: AlignChecks::MMU_OFF,
        };
        let mut page = GuestPage::new();
        page.set_word(0, 0x39400020); // ldrb w0, [x1]; the next fetch finds no word
        compile_page(&cfg, 0, 0, mode, &page).unwrap();
        let stats = store.stats();
        assert_eq!((stats.misses, stats.hits, stats.inserted), (1, 0, 0));
        compile_page(&cfg, 0, 0, mode, &page).unwrap();
        let stats = store.stats();
        assert_eq!((stats.misses, stats.hits, stats.inserted), (2, 0, 0));
    }
}
