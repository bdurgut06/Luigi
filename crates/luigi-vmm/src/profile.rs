//! Profiling aids: perf maps and guest kallsyms, per-block execution counters, and exit statistics.
//!
//! Everything here is enabled by environment variables and has no effect when they are unset:
//! - `LUIGI_PERF_MAP=1` writes `/tmp/perf-<pid>.map` (hosted mode) and, in the VM, a kallsyms file for
//!   `perf kvm --guest --guestkallsyms`.
//! - `LUIGI_PERF_GUEST=path` selects the guest kallsyms path (bare `1` uses `/tmp/luigi-guest-<pid>.kallsyms`).
//! - `LUIGI_BLOCK_PROFILE=path` writes per-block execution counts at VM shutdown.
//! - `LUIGI_STATS=1` prints exit and translation counts to stderr at VM shutdown.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use luigi_mmu::proto::ExitCmd;
use luigi_mmu::views::{PROFILE_GPA_BASE, PROFILE_KVM_SLOT, PROFILE_SIZE, PROFILE_VA_BASE};

use crate::jit_service::JitService;
use crate::kvm::KvmUserspaceMemoryRegion;
use crate::{MmapBuf, STUB_IMAGE};

/// Number of 8-byte counters in the profiling region.
const MAX_COUNTERS: usize = PROFILE_SIZE / 8;

fn env_flag(name: &str) -> bool {
    matches!(std::env::var(name).as_deref(), Ok("1") | Ok("true"))
}

struct ProfileEnv {
    perf_map: bool,
    guest_path: Option<PathBuf>,
    block_profile_path: Option<PathBuf>,
    stats: bool,
}

static ENV: OnceLock<ProfileEnv> = OnceLock::new();

fn env() -> &'static ProfileEnv {
    ENV.get_or_init(|| {
        let perf_map = env_flag("LUIGI_PERF_MAP");
        let pid = std::process::id();
        let guest_path = match std::env::var("LUIGI_PERF_GUEST") {
            Ok(v) if v == "0" => None,
            Ok(v) if v.is_empty() || v == "1" => Some(PathBuf::from(format!("/tmp/luigi-guest-{pid}.kallsyms"))),
            Ok(v) => Some(PathBuf::from(v)),
            Err(_) if perf_map => Some(PathBuf::from(format!("/tmp/luigi-guest-{pid}.kallsyms"))),
            Err(_) => None,
        };
        let block_profile_path = std::env::var("LUIGI_BLOCK_PROFILE")
            .ok()
            .filter(|v| !v.is_empty() && v != "0")
            .map(PathBuf::from);
        ProfileEnv {
            perf_map,
            guest_path,
            block_profile_path,
            stats: env_flag("LUIGI_STATS"),
        }
    })
}

pub fn stats_enabled() -> bool {
    env().stats
}

pub fn block_profile_enabled() -> bool {
    env().block_profile_path.is_some()
}

/// Whether a persistent cache directory was requested, so the exit hook must flush it.
pub fn persistent_cache_requested() -> bool {
    std::env::var_os("LUIGI_CACHE_DIR").is_some_and(|dir| !dir.is_empty())
}

// ---- Map files -----------------------------------------------------------------------------------------

/// One entry of a perf map: `start size name`, all numbers in hexadecimal without `0x`.
pub fn perf_line(start: u64, size: u64, name: &str) -> String {
    format!("{start:x} {size:x} {name}\n")
}

/// One entry of a guest kallsyms file: `address t name`.
pub fn kallsyms_line(addr: u64, name: &str) -> String {
    format!("{addr:016x} t {name}\n")
}

struct TextMap {
    writer: BufWriter<File>,
    prefix: Vec<String>,
    lines_since_flush: u32,
}

impl TextMap {
    fn open(path: &PathBuf, prefix: Vec<String>) -> std::io::Result<TextMap> {
        let file = OpenOptions::new().create(true).write(true).truncate(true).open(path)?;
        let mut map = TextMap {
            writer: BufWriter::new(file),
            prefix,
            lines_since_flush: 0,
        };
        for line in &map.prefix {
            map.writer.write_all(line.as_bytes())?;
        }
        map.flush()?;
        Ok(map)
    }

    fn write_line(&mut self, line: &str) -> std::io::Result<()> {
        self.writer.write_all(line.as_bytes())?;
        self.lines_since_flush += 1;
        if self.lines_since_flush >= 2048 {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.writer.flush()?;
        self.lines_since_flush = 0;
        Ok(())
    }

    /// Starts a new generation: addresses from the old code cache can be reused, so old entries are dropped.
    fn reset(&mut self) -> std::io::Result<()> {
        self.writer.flush()?;
        let file = self.writer.get_mut();
        file.set_len(0)?;
        file.seek(SeekFrom::Start(0))?;
        for line in &self.prefix {
            self.writer.write_all(line.as_bytes())?;
        }
        self.lines_since_flush = 0;
        Ok(())
    }
}

struct Maps {
    perf: Option<TextMap>,
    guest: Option<TextMap>,
}

static MAPS: OnceLock<Mutex<Maps>> = OnceLock::new();

fn maps() -> &'static Mutex<Maps> {
    MAPS.get_or_init(|| {
        let env = env();
        let perf = env
            .perf_map
            .then(|| PathBuf::from(format!("/tmp/perf-{}.map", std::process::id())))
            .and_then(|path| TextMap::open(&path, Vec::new()).ok());
        let guest = env.guest_path.as_ref().and_then(|path| {
            let mut prefix = stub_symbol_lines();
            // The stub entry is useful even if the symbol table is missing.
            if !prefix.iter().any(|l| l.ends_with(" _start\n")) {
                prefix.push(kallsyms_line(stub_entry_hint(), "_start"));
            }
            TextMap::open(path, prefix).ok()
        });
        Mutex::new(Maps { perf, guest })
    })
}

/// Returns the stub entry point from its ELF header, or 0.
fn stub_entry_hint() -> u64 {
    let bytes = STUB_IMAGE;
    if bytes.len() < 32 {
        return 0;
    }
    u64::from_le_bytes(bytes[24..32].try_into().unwrap())
}

/// Reads the `.symtab` of the embedded stub image and formats its function symbols as kallsyms lines.
fn stub_symbol_lines() -> Vec<String> {
    parse_elf_functions(STUB_IMAGE)
        .into_iter()
        .map(|(addr, name)| kallsyms_line(addr, &name))
        .collect()
}

fn parse_elf_functions(bytes: &[u8]) -> Vec<(u64, String)> {
    let mut out = Vec::new();
    if bytes.len() < 64 || &bytes[..4] != b"\x7fELF" || bytes[4] != 2 || bytes[5] != 1 {
        return out;
    }
    let read_u16 = |off: usize| -> Option<u16> {
        bytes
            .get(off..off + 2)
            .map(|b| u16::from_le_bytes(b.try_into().unwrap()))
    };
    let read_u32 = |off: usize| -> Option<u32> {
        bytes
            .get(off..off + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
    };
    let read_u64 = |off: usize| -> Option<u64> {
        bytes
            .get(off..off + 8)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
    };
    let Some(shoff) = read_u64(40) else {
        return out;
    };
    let Some(shentsize) = read_u16(58) else {
        return out;
    };
    let Some(shnum) = read_u16(60) else {
        return out;
    };
    for i in 0..shnum as usize {
        let off = shoff as usize + i * shentsize as usize;
        let Some(sh_type) = read_u32(off + 4) else {
            break;
        };
        if sh_type != 2 {
            continue; // SHT_SYMTAB
        }
        let Some(sym_off) = read_u64(off + 24) else {
            break;
        };
        let Some(sym_size) = read_u64(off + 32) else {
            break;
        };
        let Some(link) = read_u32(off + 40) else {
            break;
        };
        let Some(ent) = read_u64(off + 56) else {
            break;
        };
        if ent < 24 {
            continue;
        }
        let Some(str_sh_off) = read_u64(shoff as usize + link as usize * shentsize as usize + 24) else {
            break;
        };
        let str_off = str_sh_off as usize;
        let count = (sym_size / ent) as usize;
        for s in 0..count {
            let e = sym_off as usize + s * ent as usize;
            let Some(name_off) = read_u32(e) else {
                break;
            };
            let Some(info) = bytes.get(e + 4).copied() else {
                break;
            };
            let Some(value) = read_u64(e + 8) else {
                break;
            };
            let Some(shndx) = read_u16(e + 6) else {
                break;
            };
            if value == 0 || shndx == 0 || info & 0xF != 2 {
                continue; // STT_FUNC
            }
            let start = str_off + name_off as usize;
            let end = bytes[start..]
                .iter()
                .position(|&b| b == 0)
                .map_or(bytes.len(), |n| start + n);
            let name = String::from_utf8_lossy(&bytes[start..end]).into_owned();
            if !name.is_empty() {
                out.push((value, name));
            }
        }
        break;
    }
    out.sort_by_key(|(addr, _)| *addr);
    out.dedup_by(|a, b| a.0 == b.0);
    out
}

/// Records one translated block in the map files and in the block profile metadata.
#[allow(clippy::too_many_arguments)]
pub fn record_translation(
    el: u8,
    pc: u64,
    entry_va: u64,
    host_bytes: u64,
    guest_insns: u32,
    words: &[u32],
    slot: usize,
) {
    let env = env();
    if env.perf_map || env.guest_path.is_some() {
        let name = format!("el{el}_{pc:016x}");
        let mut guard = maps().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(perf) = guard.perf.as_mut() {
            let _ = perf.write_line(&perf_line(entry_va, host_bytes, &name));
        }
        if let Some(guest) = guard.guest.as_mut() {
            let _ = guest.write_line(&kallsyms_line(entry_va, &name));
        }
    }
    if env.block_profile_path.is_some() {
        commit_block(
            slot,
            BlockInfo {
                pc,
                el,
                guest_insns,
                host_bytes,
                words: words.to_vec(),
            },
        );
    }
}

/// Forgets the map entries of the old code-cache generation: addresses are reused after a reset.
pub fn reset_translations() {
    let env = env();
    if !env.perf_map && env.guest_path.is_none() {
        return;
    }
    let mut guard = maps().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(perf) = guard.perf.as_mut() {
        let _ = perf.reset();
    }
    if let Some(guest) = guard.guest.as_mut() {
        let _ = guest.reset();
    }
}

// ---- Per-block execution counters ----------------------------------------------------------------------

/// Metadata of one translated block, indexed by its counter slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockInfo {
    pub pc: u64,
    pub el: u8,
    pub guest_insns: u32,
    pub host_bytes: u64,
    pub words: Vec<u32>,
}

struct BlockProfile {
    /// Leaked and page-aligned, because it is also a KVM memslot.
    counters: &'static [AtomicU64],
    slots: Mutex<Vec<Option<BlockInfo>>>,
}

static BLOCK_PROFILE: OnceLock<BlockProfile> = OnceLock::new();

fn block_profile() -> &'static BlockProfile {
    BLOCK_PROFILE.get_or_init(|| {
        // QEMU exits without destroying its VM, so also write the report when the process ends.
        // SAFETY: the hook only reads process-wide state that is never freed.
        unsafe { libc::atexit(write_block_profile_at_exit) };
        let buf = Box::leak(Box::new(
            MmapBuf::anon(PROFILE_SIZE).expect("mmap of the block counters"),
        ));
        BlockProfile {
            // SAFETY: the mapping is leaked, zeroed, page-aligned and holds `MAX_COUNTERS` 8-byte counters.
            counters: unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<AtomicU64>(), MAX_COUNTERS) },
            slots: Mutex::new(Vec::new()),
        }
    })
}

/// Returns the guest address of the counter for slot `slot`, if block profiling is on and the slot fits.
pub fn counter_slot(slot: usize) -> Option<u64> {
    if !block_profile_enabled() || slot >= MAX_COUNTERS {
        return None;
    }
    let _ = block_profile();
    Some(PROFILE_VA_BASE + (slot as u64) * 8)
}

fn commit_block(slot: usize, info: BlockInfo) {
    if slot >= MAX_COUNTERS {
        return;
    }
    let bp = block_profile();
    let mut slots = bp.slots.lock().unwrap_or_else(|e| e.into_inner());
    if slots.len() <= slot {
        slots.resize(slot + 1, None);
    }
    slots[slot] = Some(info);
}

/// The KVM memslot of the profiling region, if block profiling is on.
pub fn kvm_region() -> Option<KvmUserspaceMemoryRegion> {
    if !block_profile_enabled() {
        return None;
    }
    let bp = block_profile();
    Some(KvmUserspaceMemoryRegion {
        slot: PROFILE_KVM_SLOT,
        flags: 0,
        guest_phys_addr: PROFILE_GPA_BASE,
        memory_size: PROFILE_SIZE as u64,
        userspace_addr: bp.counters.as_ptr() as usize as u64,
    })
}

extern "C" fn write_block_profile_at_exit() {
    write_block_profile();
}

fn write_block_profile() {
    let Some(path) = env().block_profile_path.as_ref() else {
        return;
    };
    let bp = block_profile();
    let slots = bp.slots.lock().unwrap_or_else(|e| e.into_inner());
    let blocks: Vec<(BlockInfo, u64)> = slots
        .iter()
        .enumerate()
        .filter_map(|(i, info)| {
            info.as_ref().map(|info| {
                let count = bp.counters[i].load(Ordering::Relaxed);
                (info.clone(), count)
            })
        })
        .collect();
    drop(slots);
    let report = format_block_report(&blocks);
    if let Err(e) = std::fs::write(path, report) {
        eprintln!("luigi: cannot write block profile {}: {e}", path.display());
    }
}

/// Formats the block profile report: totals first, then the top 200 blocks by weighted instruction count.
pub fn format_block_report(blocks: &[(BlockInfo, u64)]) -> String {
    let mut executed: Vec<(BlockInfo, u64, u128)> = blocks
        .iter()
        .filter(|(_, count)| *count > 0)
        .map(|(info, count)| {
            let weight = *count as u128 * info.guest_insns as u128;
            (info.clone(), *count, weight)
        })
        .collect();
    executed.sort_by(|a, b| {
        b.2.cmp(&a.2)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.0.pc.cmp(&b.0.pc))
            .then_with(|| a.0.el.cmp(&b.0.el))
    });

    let blocks_translated = blocks.len();
    let executed_blocks = executed.len();
    let executions: u128 = executed.iter().map(|(_, c, _)| *c as u128).sum();
    let total_insns: u128 = executed.iter().map(|(_, _, w)| *w).sum();
    let avg_len = if executions == 0 {
        0.0
    } else {
        total_insns as f64 / executions as f64
    };
    let share = |n: usize| -> f64 {
        if total_insns == 0 {
            return 0.0;
        }
        let sum: u128 = executed.iter().take(n).map(|(_, _, w)| *w).sum();
        100.0 * sum as f64 / total_insns as f64
    };

    let mut out = String::new();
    let _ = writeln!(out, "blocks translated: {blocks_translated}");
    let _ = writeln!(out, "executed blocks: {executed_blocks}");
    let _ = writeln!(out, "block executions: {executions}");
    let _ = writeln!(out, "executed guest instructions: {total_insns}");
    let _ = writeln!(out, "average block length: {avg_len:.2} guest instructions");
    let _ = writeln!(out, "top 10 share: {:.2}%", share(10));
    let _ = writeln!(out, "top 100 share: {:.2}%", share(100));
    let _ = writeln!(out, "top 1000 share: {:.2}%", share(1000));
    let _ = writeln!(out, "top 200 blocks (weight = count * guest instructions):");
    let _ = writeln!(
        out,
        "{:>16} {:>2} {:>12} {:>6} {:>8} {:>14}  words",
        "pc", "el", "count", "insns", "bytes", "weight"
    );
    for (info, count, weight) in executed.iter().take(200) {
        let words: String = info
            .words
            .iter()
            .map(|w| format!("{w:08x}"))
            .collect::<Vec<_>>()
            .join(" ");
        let _ = writeln!(
            out,
            "{:016x} el{} {count:>12} {:>6} {:>8} {weight:>14}  {}",
            info.pc, info.el, info.guest_insns, info.host_bytes, words
        );
    }
    out
}

// ---- Exit statistics -----------------------------------------------------------------------------------

/// Translation totals printed together with the exit statistics.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct JitSummary {
    pub blocks_translated: u64,
    pub host_bytes: u64,
    pub guest_insns: u64,
    pub translation_ns: u64,
    pub capacity_flushes: u64,
    pub invalidations: u64,
    pub block_map_hits: u64,
    pub block_map_misses: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub cache_loaded: u64,
}

static JIT_SUMMARY: OnceLock<Mutex<Option<JitSummary>>> = OnceLock::new();

/// Per-vCPU exit statistics. `record` is a no-op unless `LUIGI_STATS=1`.
pub struct ExitStats {
    enabled: bool,
    counts: [AtomicU64; 17],
    sysregs: Mutex<HashMap<u16, u64>>,
    mmio_pages: Mutex<HashMap<u64, u64>>,
}

impl Default for ExitStats {
    fn default() -> Self {
        Self::new()
    }
}

impl ExitStats {
    pub fn new() -> ExitStats {
        ExitStats {
            enabled: stats_enabled(),
            counts: std::array::from_fn(|_| AtomicU64::new(0)),
            sysregs: Mutex::new(HashMap::new()),
            mmio_pages: Mutex::new(HashMap::new()),
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Counts one exit; `arg0` is `exit_arg[0]` (the sysreg encoding or MMIO physical address for those exits).
    pub fn record(&self, cmd: ExitCmd, arg0: u64) {
        if !self.enabled {
            return;
        }
        self.counts[cmd as usize].fetch_add(1, Ordering::Relaxed);
        match cmd {
            ExitCmd::SysReg => {
                let mut map = self.sysregs.lock().unwrap_or_else(|e| e.into_inner());
                *map.entry(arg0 as u16).or_insert(0) += 1;
            }
            ExitCmd::Mmio => {
                let mut map = self.mmio_pages.lock().unwrap_or_else(|e| e.into_inner());
                *map.entry(arg0 & !0xFFF).or_insert(0) += 1;
            }
            _ => {}
        }
    }

    /// Prints the exit breakdown and the translation summary to stderr.
    pub fn report(&self) {
        if !self.enabled {
            return;
        }
        let summary = JIT_SUMMARY
            .get_or_init(|| Mutex::new(None))
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        eprint!("{}", self.format_report(summary.as_ref()));
    }

    pub fn format_report(&self, summary: Option<&JitSummary>) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "luigi stats:");
        let _ = write!(out, "  exits:");
        for cmd in ALL_EXIT_CMDS {
            let n = self.counts[cmd as usize].load(Ordering::Relaxed);
            let _ = write!(out, " {}={n}", exit_cmd_name(cmd));
        }
        let _ = writeln!(out);

        let mut sysregs: Vec<(u16, u64)> = self
            .sysregs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|(&r, &n)| (r, n))
            .collect();
        sysregs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let _ = writeln!(out, "  sysreg exits by register:");
        for (reg, n) in sysregs {
            let tag = if luigi_mmu::proto::sysreg::is_icc(reg) {
                " (ICC)"
            } else {
                ""
            };
            let _ = writeln!(out, "    0x{reg:04x}{tag}: {n}");
        }

        let mut mmio: Vec<(u64, u64)> = self
            .mmio_pages
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|(&p, &n)| (p, n))
            .collect();
        mmio.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let _ = writeln!(out, "  mmio exits by 4 KiB page:");
        for (page, n) in mmio {
            let _ = writeln!(out, "    0x{page:x}: {n}");
        }

        let Some(s) = summary else {
            return out;
        };
        let blocks = s.blocks_translated;
        let avg_ns = if blocks == 0 {
            0.0
        } else {
            s.translation_ns as f64 / blocks as f64
        };
        let insns_per_block = if blocks == 0 {
            0.0
        } else {
            s.guest_insns as f64 / blocks as f64
        };
        let bytes_per_insn = if s.guest_insns == 0 {
            0.0
        } else {
            s.host_bytes as f64 / s.guest_insns as f64
        };
        let lookups = s.block_map_hits + s.block_map_misses;
        let hit_rate = if lookups == 0 {
            0.0
        } else {
            100.0 * s.block_map_hits as f64 / lookups as f64
        };
        let _ = writeln!(out, "  translation:");
        let _ = writeln!(out, "    blocks translated: {blocks}");
        let _ = writeln!(
            out,
            "    host time in translation: {:.3} ms",
            s.translation_ns as f64 / 1_000_000.0
        );
        let _ = writeln!(out, "    average translation time per block: {avg_ns:.1} ns");
        let _ = writeln!(out, "    guest instructions per block: {insns_per_block:.2}");
        let _ = writeln!(out, "    host bytes per guest instruction: {bytes_per_insn:.2}");
        let _ = writeln!(out, "    capacity flushes: {}", s.capacity_flushes);
        let _ = writeln!(out, "    invalidations: {}", s.invalidations);
        let _ = writeln!(
            out,
            "    block map hits: {}, misses: {}, hit rate: {hit_rate:.2}%",
            s.block_map_hits, s.block_map_misses
        );
        let _ = writeln!(out, "    persistent cache hits: {}", s.cache_hits);
        let _ = writeln!(out, "    persistent cache misses: {}", s.cache_misses);
        let _ = writeln!(out, "    persistent cache loaded: {}", s.cache_loaded);
        out
    }
}

const ALL_EXIT_CMDS: [ExitCmd; 16] = [
    ExitCmd::Translate,
    ExitCmd::Mmio,
    ExitCmd::Hvc,
    ExitCmd::Smc,
    ExitCmd::Brk,
    ExitCmd::Hlt,
    ExitCmd::Wfi,
    ExitCmd::SysReg,
    ExitCmd::Invalidate,
    ExitCmd::TraceFlush,
    ExitCmd::Panic,
    ExitCmd::Stop,
    ExitCmd::TimerSync,
    ExitCmd::Undeliverable,
    ExitCmd::Kick,
    ExitCmd::Debug,
];

fn exit_cmd_name(cmd: ExitCmd) -> &'static str {
    match cmd {
        ExitCmd::Translate => "Translate",
        ExitCmd::Mmio => "Mmio",
        ExitCmd::Hvc => "Hvc",
        ExitCmd::Smc => "Smc",
        ExitCmd::Brk => "Brk",
        ExitCmd::Hlt => "Hlt",
        ExitCmd::Wfi => "Wfi",
        ExitCmd::SysReg => "SysReg",
        ExitCmd::Invalidate => "Invalidate",
        ExitCmd::TraceFlush => "TraceFlush",
        ExitCmd::Panic => "Panic",
        ExitCmd::Stop => "Stop",
        ExitCmd::TimerSync => "TimerSync",
        ExitCmd::Undeliverable => "Undeliverable",
        ExitCmd::Kick => "Kick",
        ExitCmd::Debug => "Debug",
    }
}

/// Called once when a VM is dropped, or when the process exits before that: writes the block profile, prints stats, and
/// flushes map files. `block_map` holds the block map hits and misses of all vCPUs.
pub fn finish_vm(jit: &JitService, stats: &ExitStats, block_map: (u64, u64)) {
    let env = env();
    jit.flush_cache();
    if env.stats {
        let cache = jit.cache_stats().unwrap_or_default();
        let summary = JitSummary {
            blocks_translated: jit.translations,
            host_bytes: jit.host_bytes,
            guest_insns: jit.guest_insns,
            translation_ns: jit.translation_ns,
            capacity_flushes: jit.capacity_flushes,
            invalidations: jit.invalidations,
            block_map_hits: block_map.0,
            block_map_misses: block_map.1,
            cache_hits: cache.hits,
            cache_misses: cache.misses,
            cache_loaded: cache.loaded,
        };
        *JIT_SUMMARY
            .get_or_init(|| Mutex::new(None))
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(summary);
        stats.report();
    }
    if env.block_profile_path.is_some() {
        write_block_profile();
    }
    if env.perf_map || env.guest_path.is_some() {
        let mut guard = maps().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(perf) = guard.perf.as_mut() {
            let _ = perf.flush();
        }
        if let Some(guest) = guard.guest.as_mut() {
            let _ = guest.flush();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(pc: u64, el: u8, insns: u32, bytes: u64) -> BlockInfo {
        BlockInfo {
            pc,
            el,
            guest_insns: insns,
            host_bytes: bytes,
            words: vec![0x1100_0000, 0xd65f_03c0],
        }
    }

    #[test]
    fn perf_map_line_is_hex_without_prefix() {
        let line = perf_line(0xffff_8000_1000_0010, 0x1a4, "el1_0000000040000000");
        assert_eq!(line, "ffff800010000010 1a4 el1_0000000040000000\n");
        assert!(!line.contains("0x"));
    }

    #[test]
    fn kallsyms_line_format() {
        assert_eq!(
            kallsyms_line(0xffff_8000_2000_0020, "el0_0000000012345678"),
            "ffff800020000020 t el0_0000000012345678\n"
        );
    }

    #[test]
    fn text_map_buffers_flushes_and_resets() {
        let path = std::env::temp_dir().join(format!("luigi-map-test-{}.map", std::process::id()));
        let mut map = TextMap::open(&path, vec!["header\n".to_string()]).unwrap();
        map.write_line(&perf_line(0x1000, 0x20, "a")).unwrap();
        map.write_line(&perf_line(0x1004, 0x30, "b")).unwrap();
        map.reset().unwrap();
        map.write_line(&perf_line(0x2000, 0x40, "c")).unwrap();
        map.flush().unwrap();
        let got = std::fs::read_to_string(&path).unwrap();
        assert_eq!(got, "header\n2000 40 c\n");
        drop(map);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn block_report_sorts_and_totals() {
        let blocks = vec![
            (info(0x1000, 1, 4, 64), 100),
            (info(0x2000, 0, 10, 128), 5),
            (info(0x3000, 1, 2, 32), 0),
        ];
        let report = format_block_report(&blocks);
        assert!(report.contains("blocks translated: 3"));
        assert!(report.contains("executed blocks: 2"));
        assert!(report.contains("block executions: 105"));
        assert!(report.contains("executed guest instructions: 450"));
        // Both executed blocks are in the top 10.
        assert!(report.contains("top 10 share: 100.00%"));
        let first = report.find("0000000000001000").unwrap();
        let second = report.find("0000000000002000").unwrap();
        assert!(first < second, "higher weight first:\n{report}");
        assert!(!report.contains("0000000000003000"), "unexecuted block not listed");
        assert!(report.contains("11000000 d65f03c0"));
    }

    #[test]
    fn block_report_limits_to_top_200() {
        let blocks: Vec<(BlockInfo, u64)> = (0..205).map(|i| (info(0x1000 + i * 4, 1, 1, 16), i + 1)).collect();
        let report = format_block_report(&blocks);
        let listed = report.lines().filter(|l| l.contains(" el1 ")).count();
        assert_eq!(listed, 200);
    }

    #[test]
    fn exit_stats_report_breaks_down_sysreg_and_mmio() {
        let stats = ExitStats {
            enabled: true,
            counts: std::array::from_fn(|_| AtomicU64::new(0)),
            sysregs: Mutex::new(HashMap::new()),
            mmio_pages: Mutex::new(HashMap::new()),
        };
        stats.record(ExitCmd::SysReg, 0x30c8_u64);
        stats.record(ExitCmd::SysReg, 0x30c8);
        stats.record(ExitCmd::SysReg, 0x3010);
        stats.record(ExitCmd::Mmio, 0x0800_0010);
        stats.record(ExitCmd::Mmio, 0x0800_0ff0);
        stats.record(ExitCmd::Mmio, 0x0900_0000);
        let summary = JitSummary {
            blocks_translated: 4,
            host_bytes: 400,
            guest_insns: 20,
            translation_ns: 8_000_000,
            capacity_flushes: 1,
            invalidations: 2,
            block_map_hits: 3,
            block_map_misses: 1,
            cache_hits: 5,
            cache_misses: 2,
            cache_loaded: 7,
        };
        let report = stats.format_report(Some(&summary));
        assert!(report.contains("SysReg=3"));
        assert!(report.contains("Mmio=3"));
        assert!(report.contains("0x30c8"));
        assert!(report.contains("0x30c8: 2"));
        assert!(report.contains("0x8000000: 2"));
        assert!(report.contains("persistent cache hits: 5"));
        assert!(report.contains("persistent cache misses: 2"));
        assert!(report.contains("persistent cache loaded: 7"));
        assert!(report.contains("blocks translated: 4"));
        assert!(report.contains("average translation time per block: 2000000.0 ns"));
        assert!(report.contains("capacity flushes: 1"));
        assert!(report.contains("block map hits: 3, misses: 1, hit rate: 75.00%"));
    }

    #[test]
    fn embedded_stub_symbols_parse_if_present() {
        // The stub is built with a symbol table, so `_start` should appear; do not fail if stripped.
        let symbols = parse_elf_functions(STUB_IMAGE);
        if !symbols.is_empty() {
            assert!(
                symbols.iter().any(|(_, name)| name == "_start"),
                "no _start in {symbols:?}"
            );
        }
    }
}
