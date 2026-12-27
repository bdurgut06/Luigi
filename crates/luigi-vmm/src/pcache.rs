//! Persistent translation cache storage (format, integrity and merging; no JIT wiring here).
//!
//! The file holds x86 code that later runs inside the VM, so it is treated as untrusted input: the directory is
//! private, the file is opened with `O_NOFOLLOW`, must be owned by our effective uid and not group/world-writable,
//! and every length is bounds-checked before it is used. The per-entry checksum detects accidental damage only,
//! not tampering by someone who can write our files.
//!
//! File layout (little-endian): a 64-byte header, one *credit* byte per record, the index (48 bytes per record,
//! sorted by key), then the records. Opening reads the header, the credits and the index and no record. Records are
//! stored in eviction order: the ones at the end go first when the file is full.
//!
//! Writers serialize on an advisory lock in the directory and replace the file with `rename`, so a reader sees either
//! the old or the new file, and a writer killed half way leaves only a temporary file that the next writer removes.
//! Nothing is synced: after a power loss a damaged file fails its checksums and costs only the cache. The credit
//! bytes are the one part that is updated in place; they are hints, so no checksum covers them.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, FileExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime};

const MAGIC: [u8; 8] = *b"LUIGILTC";
const VERSION: u32 = 2;
const HEADER_SIZE: usize = 64;
const INDEX_SIZE: usize = 48;
/// What a record costs besides its own bytes: its index slot and its credit byte.
const SLOT_SIZE: u64 = INDEX_SIZE as u64 + 1;
const RECORD_HEADER: usize = 52;
const CHECKSUM_SIZE: usize = 8;
const RECORD_MIN: usize = RECORD_HEADER + CHECKSUM_SIZE;
const WORDS_ENTRY_SIZE: usize = 6;
const FAULT_SIZE: usize = 44;
const EXIT_SIZE: usize = 8;
const CHECKSUM_SEED: u64 = 0xcbf2_9ce4_8422_2325;
const CHECKSUM_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Credit of a record that was hit in the run that last wrote it. A record that was never hit has 0. Each rewrite
/// that has to evict takes one from the records that were not hit, so entries of a guest that is no longer booted
/// give way after a while.
const MAX_CREDIT: u8 = 3;
/// A rewrite is skipped while the new entries are smaller than this fraction of the file: they are cheap to
/// translate again, and the whole file is not.
const REWRITE_FRACTION: u64 = 256;
/// How long a flush waits for another writer before it gives up, so a stuck process cannot stall a shutdown.
const LOCK_TIMEOUT: Duration = Duration::from_secs(2);
/// Files of other builds that were not opened for this long are removed.
const STALE_AFTER: Duration = Duration::from_secs(30 * 24 * 60 * 60);
const LOCK_NAME: &str = "lock";
const TEMP_PREFIX: &str = ".ltc-";
const TEMP_SUFFIX: &str = ".tmp";

/// One compiled translation stored in the persistent cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    pub key: [u8; 32],
    /// `(byte offset in the 4 KiB guest page, instruction word)` for every word the translation read.
    pub words: Vec<(u16, u32)>,
    pub code: Vec<u8>,
    pub fault_sites: Vec<luigi_x86::FaultSite>,
    pub exits: Vec<u64>,
    pub guest_insns: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StoreStats {
    pub loaded: u64,
    pub hits: u64,
    pub misses: u64,
    pub inserted: u64,
    pub bytes: u64,
}

#[derive(Clone, Copy)]
struct IndexEntry {
    off: usize,
    len: usize,
}

/// Read-only mapping of a cache file snapshot. A file is never changed after its `rename`, except for its credit
/// bytes, which are therefore never borrowed from the mapping.
struct Mapping {
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: the mapping is immutable after creation, so moving the handle does not alias mutable data.
unsafe impl Send for Mapping {}
// SAFETY: shared access only produces shared slices of immutable bytes.
unsafe impl Sync for Mapping {}

impl Mapping {
    fn empty() -> Mapping {
        Mapping {
            ptr: NonNull::dangling(),
            len: 0,
        }
    }

    fn mmap(file: &File, len: usize) -> io::Result<Mapping> {
        if len == 0 {
            return Ok(Mapping::empty());
        }
        // SAFETY: `file` is open read-only and has at least `len` bytes; this creates a fresh private RO mapping.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let Some(ptr) = NonNull::new(p.cast::<u8>()) else {
            // SAFETY: `p` is a valid mapping of `len` bytes returned by mmap.
            unsafe { libc::munmap(p, len) };
            return Err(io::Error::other("mmap returned null"));
        };
        Ok(Mapping { ptr, len })
    }

    fn range(&self, off: usize, len: usize) -> Option<&[u8]> {
        if off.checked_add(len)? > self.len {
            return None;
        }
        if len == 0 {
            return Some(&[]);
        }
        // SAFETY: `off + len <= self.len`, checked above, so the slice lies inside the live read-only mapping. The
        // callers never ask for the credit bytes, the only ones that another process may change.
        Some(unsafe { std::slice::from_raw_parts(self.ptr.as_ptr().add(off), len) })
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        if self.len != 0 {
            // SAFETY: the mapping was created with this pointer and length and is not referenced afterward.
            unsafe { libc::munmap(self.ptr.as_ptr().cast(), self.len) };
        }
    }
}

struct LoadedFile {
    map: Mapping,
    count: usize,
    /// Where the index starts in the file; it is `count * INDEX_SIZE` bytes long.
    index_off: usize,
    /// Copied from the file when it was loaded.
    credits: Vec<u8>,
    /// The sum of all records and their slots.
    bytes: u64,
}

impl LoadedFile {
    fn empty() -> LoadedFile {
        LoadedFile {
            map: Mapping::empty(),
            count: 0,
            index_off: 0,
            credits: Vec::new(),
            bytes: 0,
        }
    }

    fn slot(&self, i: usize) -> Option<&[u8]> {
        if i >= self.count {
            return None;
        }
        self.map.range(self.index_off + i * INDEX_SIZE, INDEX_SIZE)
    }

    fn entry(&self, i: usize) -> Option<IndexEntry> {
        let slot = self.slot(i)?;
        Some(IndexEntry {
            off: usize::try_from(u64_at(slot, 32)?).ok()?,
            len: usize::try_from(u32_at(slot, 40)?).ok()?,
        })
    }

    fn record(&self, i: usize) -> Option<&[u8]> {
        let idx = self.entry(i)?;
        self.map.range(idx.off, idx.len)
    }

    /// The positions of `key` in the index.
    fn candidates<'a>(&'a self, key: &'a [u8; 32]) -> impl Iterator<Item = usize> + 'a {
        let (mut low, mut high) = (0, self.count);
        while low < high {
            let mid = low + (high - low) / 2;
            if self.slot(mid).is_some_and(|slot| slot.get(0..32) < Some(&key[..])) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        (low..self.count).take_while(move |&i| self.slot(i).is_some_and(|slot| slot.get(0..32) == Some(&key[..])))
    }

    fn find(&self, key: &[u8; 32], mut matches: impl FnMut(&[(u16, u32)]) -> bool) -> Option<(usize, Entry)> {
        for i in self.candidates(key) {
            let Some(record) = self.record(i) else {
                continue;
            };
            let Some(entry) = decode_entry_matching(record, &mut matches) else {
                continue;
            };
            // The record's checksum is valid, but it must also agree with the index.
            if entry.key == *key {
                return Some((i, entry));
            }
        }
        None
    }
}

/// The encoded words of a record, without checking the record.
fn record_words(record: &[u8]) -> Option<&[u8]> {
    let n = usize::try_from(u32_at(record, 32)?).ok()?;
    record.get(RECORD_HEADER..RECORD_HEADER.checked_add(n.checked_mul(WORDS_ENTRY_SIZE)?)?)
}

#[derive(Default)]
struct MemState {
    entries: Vec<Arc<Entry>>,
    by_key: HashMap<[u8; 32], Vec<usize>>,
    inserted_bytes: u64,
}

/// What earlier flushes of this store already wrote.
#[derive(Default)]
struct Flushed {
    /// How many of `MemState::entries`.
    entries: usize,
    hits: u64,
}

/// Shared persistent translation cache. Lookups take a short lock only for the in-memory entries;
/// entries loaded from disk are decoded lock-free from an immutable mapping.
pub(crate) struct Store {
    dir: PathBuf,
    path: PathBuf,
    build_id: [u8; 32],
    max_bytes: u64,
    loaded: u64,
    file: LoadedFile,
    /// Which records of `file` were hit.
    hit: Vec<AtomicBool>,
    mem: Mutex<MemState>,
    flushed: Mutex<Flushed>,
    hits: AtomicU64,
    misses: AtomicU64,
    inserted: AtomicU64,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn checksum(data: &[u8]) -> u64 {
    let mut h = CHECKSUM_SEED;
    let (chunks, rest) = data.as_chunks::<8>();
    for chunk in chunks {
        h = (h ^ u64::from_le_bytes(*chunk)).wrapping_mul(CHECKSUM_PRIME);
    }
    for &b in rest {
        h ^= u64::from(b);
        h = h.wrapping_mul(CHECKSUM_PRIME);
    }
    h
}

fn hex(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in bytes {
        s.push(char::from(HEX[usize::from(b >> 4)]));
        s.push(char::from(HEX[usize::from(b & 0x0f)]));
    }
    s
}

fn make_header(entry_count: u32, build_id: &[u8; 32], index_sum: u64) -> [u8; HEADER_SIZE] {
    let mut h = [0u8; HEADER_SIZE];
    h[0..8].copy_from_slice(&MAGIC);
    h[8..12].copy_from_slice(&VERSION.to_le_bytes());
    h[12..16].copy_from_slice(&entry_count.to_le_bytes());
    h[16..48].copy_from_slice(build_id);
    h[48..56].copy_from_slice(&index_sum.to_le_bytes());
    let sum = checksum(&h[..56]);
    h[56..64].copy_from_slice(&sum.to_le_bytes());
    h
}

fn ensure_dir(dir: &Path) -> bool {
    let existed = fs::symlink_metadata(dir).is_ok();
    if !existed {
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true);
        builder.mode(0o700);
        if builder.create(dir).is_err() {
            return false;
        }
        // The umask cannot widen this, but can narrow it on unusual hosts; set the exact mode.
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    }
    check_dir(dir) && writable(dir)
}

/// Whether files can be created in `dir`: false on a read-only file system, for example.
fn writable(dir: &Path) -> bool {
    let Ok(path) = std::ffi::CString::new(dir.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: `path` is a NUL-terminated string that lives across the call.
    let result = unsafe { libc::faccessat(libc::AT_FDCWD, path.as_ptr(), libc::W_OK | libc::X_OK, libc::AT_EACCESS) };
    result == 0
}

fn check_dir(dir: &Path) -> bool {
    let Ok(meta) = fs::symlink_metadata(dir) else {
        return false;
    };
    if !meta.is_dir() {
        return false;
    }
    // SAFETY: geteuid has no preconditions and only returns the caller's effective uid.
    let euid = unsafe { libc::geteuid() };
    meta.uid() == euid && (meta.mode() & 0o022) == 0
}

fn open_secure(path: &Path) -> io::Result<(File, u64)> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "cache path is not a regular file",
        ));
    }
    // SAFETY: geteuid has no preconditions and only returns the caller's effective uid.
    let euid = unsafe { libc::geteuid() };
    if meta.uid() != euid || (meta.mode() & 0o022) != 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "cache file is not owned by us or is group/world-writable",
        ));
    }
    Ok((file, meta.len()))
}

fn u32_at(data: &[u8], pos: usize) -> Option<u32> {
    let end = pos.checked_add(4)?;
    let bytes: [u8; 4] = data.get(pos..end)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

fn u64_at(data: &[u8], pos: usize) -> Option<u64> {
    let end = pos.checked_add(8)?;
    let bytes: [u8; 8] = data.get(pos..end)?.try_into().ok()?;
    Some(u64::from_le_bytes(bytes))
}

/// Checks the header and the index of `map`. No record is read.
fn parse_index(map: Mapping, file: &File, build_id: &[u8; 32], max_bytes: u64) -> Option<LoadedFile> {
    let header = map.range(0, HEADER_SIZE)?;
    if header.get(0..8)? != &MAGIC[..] || u32_at(header, 8)? != VERSION {
        return None;
    }
    if checksum(header.get(0..56)?) != u64_at(header, 56)? || header.get(16..48)? != &build_id[..] {
        return None;
    }
    let count = usize::try_from(u32_at(header, 12)?).ok()?;
    if count > (map.len - HEADER_SIZE) / (RECORD_MIN + SLOT_SIZE as usize) {
        return None;
    }
    let index_off = HEADER_SIZE + count;
    let records_off = index_off + count * INDEX_SIZE;
    let index = map.range(index_off, count * INDEX_SIZE)?;
    if checksum(index) != u64_at(header, 48)? {
        return None;
    }
    let mut total = 0u64;
    let mut previous: &[u8] = &[];
    for slot in index.as_chunks::<INDEX_SIZE>().0 {
        let key = slot.get(0..32)?;
        let off = usize::try_from(u64_at(slot, 32)?).ok()?;
        let len = usize::try_from(u32_at(slot, 40)?).ok()?;
        if key < previous || off < records_off || len < RECORD_MIN || off.checked_add(len)? > map.len {
            return None;
        }
        previous = key;
        total = total.checked_add(len as u64)?;
    }
    // Also catches a truncated file.
    if total != (map.len - records_off) as u64 {
        return None;
    }
    let bytes = total.checked_add(count as u64 * SLOT_SIZE)?;
    if bytes > max_bytes {
        return None;
    }
    let mut credits = vec![0u8; count];
    file.read_exact_at(&mut credits, HEADER_SIZE as u64).ok()?;
    Some(LoadedFile {
        map,
        count,
        index_off,
        credits,
        bytes,
    })
}

fn load_file(path: &Path, build_id: &[u8; 32], max_bytes: u64) -> Option<(LoadedFile, File)> {
    let (file, len) = open_secure(path).ok()?;
    let limit = (HEADER_SIZE as u64).checked_add(max_bytes)?;
    if len > limit {
        return None;
    }
    let len = usize::try_from(len).ok()?;
    if len < HEADER_SIZE {
        return None;
    }
    let map = Mapping::mmap(&file, len).ok()?;
    let loaded = parse_index(map, &file, build_id, max_bytes)?;
    Some((loaded, file))
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let bytes = self.data.get(self.pos..end)?;
        self.pos = end;
        Some(bytes)
    }

    fn u16(&mut self) -> Option<u16> {
        let b: [u8; 2] = self.take(2)?.try_into().ok()?;
        Some(u16::from_le_bytes(b))
    }

    fn u32(&mut self) -> Option<u32> {
        let b: [u8; 4] = self.take(4)?.try_into().ok()?;
        Some(u32::from_le_bytes(b))
    }

    fn u64(&mut self) -> Option<u64> {
        let b: [u8; 8] = self.take(8)?.try_into().ok()?;
        Some(u64::from_le_bytes(b))
    }

    fn i32(&mut self) -> Option<i32> {
        let b: [u8; 4] = self.take(4)?.try_into().ok()?;
        Some(i32::from_le_bytes(b))
    }
}

fn encode_fault_site(site: &luigi_x86::FaultSite, out: &mut Vec<u8>) -> Option<()> {
    // Exhaustive destructuring: adding a field to `FaultSite` fails to compile here (and in decode below).
    let luigi_x86::FaultSite {
        rip_offset,
        next_rip_offset,
        guest_pc,
        disp,
        imm_val,
        base_reg,
        index_reg,
        scale,
        val_reg,
        size,
        is_write,
        sign_extend,
        sign_extend_to_32,
        va_in_rdx,
        pair_va_in_slot,
        unpriv,
        is_imm,
        atomic_op,
        aux_reg,
        recovery,
    } = *site;
    out.extend_from_slice(&u64::try_from(rip_offset).ok()?.to_le_bytes());
    out.extend_from_slice(&u64::try_from(next_rip_offset).ok()?.to_le_bytes());
    out.extend_from_slice(&guest_pc.to_le_bytes());
    out.extend_from_slice(&disp.to_le_bytes());
    out.extend_from_slice(&imm_val.to_le_bytes());
    let flags = u8::from(is_write)
        | (u8::from(sign_extend) << 1)
        | (u8::from(sign_extend_to_32) << 2)
        | (u8::from(va_in_rdx) << 3)
        | (u8::from(pair_va_in_slot) << 4)
        | (u8::from(unpriv) << 5)
        | (u8::from(is_imm) << 6);
    out.extend_from_slice(&[base_reg, index_reg, scale, val_reg, size, atomic_op, aux_reg, flags]);
    out.extend_from_slice(&recovery.to_le_bytes());
    Some(())
}

fn decode_fault_site(r: &mut Reader<'_>) -> Option<luigi_x86::FaultSite> {
    let rip_offset = usize::try_from(r.u64()?).ok()?;
    let next_rip_offset = usize::try_from(r.u64()?).ok()?;
    let guest_pc = r.u64()?;
    let disp = r.i32()?;
    let imm_val = r.i32()?;
    let f = r.take(8)?;
    let flags = f[7];
    let recovery = r.u32()?;
    Some(luigi_x86::FaultSite {
        rip_offset,
        next_rip_offset,
        guest_pc,
        disp,
        imm_val,
        base_reg: f[0],
        index_reg: f[1],
        scale: f[2],
        val_reg: f[3],
        size: f[4],
        is_write: flags & 1 != 0,
        sign_extend: flags & 2 != 0,
        sign_extend_to_32: flags & 4 != 0,
        va_in_rdx: flags & 8 != 0,
        pair_va_in_slot: flags & 16 != 0,
        unpriv: flags & 32 != 0,
        is_imm: flags & 64 != 0,
        atomic_op: f[5],
        aux_reg: f[6],
        recovery,
    })
}

fn record_size(entry: &Entry) -> Option<u64> {
    let words = u64::try_from(entry.words.len()).ok()?;
    let code = u64::try_from(entry.code.len()).ok()?;
    let faults = u64::try_from(entry.fault_sites.len()).ok()?;
    let exits = u64::try_from(entry.exits.len()).ok()?;
    u32::try_from(entry.words.len()).ok()?;
    u32::try_from(entry.code.len()).ok()?;
    u32::try_from(entry.fault_sites.len()).ok()?;
    u32::try_from(entry.exits.len()).ok()?;
    let payload = words
        .checked_mul(WORDS_ENTRY_SIZE as u64)?
        .checked_add(code)?
        .checked_add(faults.checked_mul(FAULT_SIZE as u64)?)?
        .checked_add(exits.checked_mul(EXIT_SIZE as u64)?)?;
    payload
        .checked_add(RECORD_HEADER as u64)?
        .checked_add(CHECKSUM_SIZE as u64)
}

fn serialize_entry(entry: &Entry) -> Option<Vec<u8>> {
    let total = usize::try_from(record_size(entry)?).ok()?;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&entry.key);
    out.extend_from_slice(&u32::try_from(entry.words.len()).ok()?.to_le_bytes());
    out.extend_from_slice(&u32::try_from(entry.code.len()).ok()?.to_le_bytes());
    out.extend_from_slice(&u32::try_from(entry.fault_sites.len()).ok()?.to_le_bytes());
    out.extend_from_slice(&u32::try_from(entry.exits.len()).ok()?.to_le_bytes());
    out.extend_from_slice(&entry.guest_insns.to_le_bytes());
    for &(off, word) in &entry.words {
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(&word.to_le_bytes());
    }
    out.extend_from_slice(&entry.code);
    for site in &entry.fault_sites {
        encode_fault_site(site, &mut out)?;
    }
    for &exit in &entry.exits {
        out.extend_from_slice(&exit.to_le_bytes());
    }
    debug_assert_eq!(out.len() + CHECKSUM_SIZE, total);
    let sum = checksum(&out);
    out.extend_from_slice(&sum.to_le_bytes());
    Some(out)
}

fn decode_entry(record: &[u8]) -> Option<Entry> {
    decode_entry_matching(record, |_| true)
}

fn decode_entry_matching(record: &[u8], mut accept: impl FnMut(&[(u16, u32)]) -> bool) -> Option<Entry> {
    if record.len() < RECORD_MIN {
        return None;
    }
    let body_end = record.len() - CHECKSUM_SIZE;
    let stored = u64_at(record, body_end)?;
    if checksum(record.get(..body_end)?) != stored {
        return None;
    }
    let mut r = Reader { data: record, pos: 0 };
    let key: [u8; 32] = r.take(32)?.try_into().ok()?;
    let words_n = usize::try_from(r.u32()?).ok()?;
    let code_n = usize::try_from(r.u32()?).ok()?;
    let faults_n = usize::try_from(r.u32()?).ok()?;
    let exits_n = usize::try_from(r.u32()?).ok()?;
    let guest_insns = r.u32()?;
    let expected = (words_n as u64)
        .checked_mul(WORDS_ENTRY_SIZE as u64)?
        .checked_add(code_n as u64)?
        .checked_add((faults_n as u64).checked_mul(FAULT_SIZE as u64)?)?
        .checked_add((exits_n as u64).checked_mul(EXIT_SIZE as u64)?)?
        .checked_add(RECORD_HEADER as u64)?;
    if expected != body_end as u64 {
        return None;
    }
    let mut words = Vec::with_capacity(words_n);
    for _ in 0..words_n {
        let off = r.u16()?;
        let word = r.u32()?;
        words.push((off, word));
    }
    if !accept(&words) {
        return None;
    }
    let code = r.take(code_n)?.to_vec();
    let mut fault_sites = Vec::with_capacity(faults_n);
    for _ in 0..faults_n {
        fault_sites.push(decode_fault_site(&mut r)?);
    }
    let mut exits = Vec::with_capacity(exits_n);
    for _ in 0..exits_n {
        exits.push(r.u64()?);
    }
    if r.pos != body_end {
        return None;
    }
    Some(Entry {
        key,
        words,
        code,
        fault_sites,
        exits,
        guest_insns,
    })
}

fn create_temp(dir: &Path) -> io::Result<(PathBuf, File)> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    for _ in 0..128 {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!("{TEMP_PREFIX}{}-{n}{TEMP_SUFFIX}", std::process::id()));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(&path)
        {
            Ok(file) => {
                if let Err(e) = file.set_permissions(fs::Permissions::from_mode(0o600)) {
                    let _ = fs::remove_file(&path);
                    return Err(e);
                }
                return Ok((path, file));
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "could not create cache temp file",
    ))
}

/// Takes the writer lock of `dir`. The lock is released when the returned file is closed.
fn lock_dir(dir: &Path) -> io::Result<File> {
    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(dir.join(LOCK_NAME))?;
    let start = Instant::now();
    loop {
        // SAFETY: `file` is an open descriptor; `flock` has no memory effects.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
            return Ok(file);
        }
        let error = io::Error::last_os_error();
        if !matches!(error.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted)
            || start.elapsed() >= LOCK_TIMEOUT
        {
            return Err(error);
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Removes the temporary files of writers that were killed. The caller holds the writer lock, so none is in use.
fn remove_temps(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if entry
            .file_name()
            .to_str()
            .is_some_and(|n| n.starts_with(TEMP_PREFIX) && n.ends_with(TEMP_SUFFIX))
        {
            let _ = fs::remove_file(entry.path());
        }
    }
}

fn is_store_name(name: &str) -> bool {
    name.strip_suffix(".ltc")
        .is_some_and(|id| id.len() == 64 && id.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// Every build of the translator has its own file. Keeps the most recently opened files of other builds as long as
/// they fit in `room` bytes, and removes the rest.
fn remove_other_builds(dir: &Path, own: &Path, mut room: u64) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut others: Vec<(SystemTime, u64, PathBuf)> = entries
        .flatten()
        .filter(|e| e.file_name().to_str().is_some_and(is_store_name))
        .filter_map(|e| {
            let meta = fs::symlink_metadata(e.path()).ok()?;
            meta.is_file().then_some(())?;
            Some((meta.modified().ok()?, meta.len(), e.path()))
        })
        .filter(|(_, _, path)| path != own)
        .collect();
    others.sort_by_key(|o| std::cmp::Reverse(o.0));
    for (used, len, path) in others {
        if len <= room && used.elapsed().map_or(true, |age| age < STALE_AFTER) {
            room -= len;
        } else {
            let _ = fs::remove_file(path);
        }
    }
}

/// A record on its way into a new file.
struct Pending<'a> {
    record: &'a [u8],
    credit: u8,
}

/// Merges `fresh` into `base` and returns the records to keep, in eviction order: those hit in this run, those hit in
/// an earlier one, the new ones, then those never hit.
fn merge<'a>(
    base: &'a LoadedFile,
    hit: &[bool],
    fresh: &'a [(Vec<u8>, Arc<Entry>)],
    max_bytes: u64,
) -> Vec<Pending<'a>> {
    let mut dropped = vec![false; base.count];
    let mut added = Vec::with_capacity(fresh.len());
    for (record, entry) in fresh {
        let mut present = false;
        for i in base.candidates(&entry.key) {
            let Some(old) = base.record(i) else {
                continue;
            };
            if record_words(old) != record_words(record) {
                continue;
            }
            // A damaged record gives way to the new translation of the same code.
            if decode_entry(old).is_some() {
                present = true;
            } else if let Some(d) = dropped.get_mut(i) {
                *d = true;
            }
        }
        if !present {
            added.push(record.as_slice());
        }
    }

    let mut order: Vec<(usize, usize)> = (0..base.count)
        .filter(|&i| !dropped.get(i).copied().unwrap_or(false))
        .filter_map(|i| Some((base.entry(i)?.off, i)))
        .collect();
    order.sort_unstable();
    let cost = |record: &[u8]| record.len() as u64 + SLOT_SIZE;
    let total: u64 = order
        .iter()
        .filter_map(|&(_, i)| base.record(i))
        .chain(added.iter().copied())
        .map(cost)
        .sum();
    let evicting = total > max_bytes;

    let (mut now, mut before, mut never) = (Vec::new(), Vec::new(), Vec::new());
    for (_, i) in order {
        let Some(record) = base.record(i) else {
            continue;
        };
        if hit.get(i).copied().unwrap_or(false) {
            now.push(Pending {
                record,
                credit: MAX_CREDIT,
            });
            continue;
        }
        let mut credit = base.credits.get(i).copied().unwrap_or(0).min(MAX_CREDIT);
        if evicting {
            credit = credit.saturating_sub(1);
        }
        let list = if credit > 0 { &mut before } else { &mut never };
        list.push(Pending { record, credit });
    }
    // Stable: equal credits keep their order.
    before.sort_by_key(|p| std::cmp::Reverse(p.credit));

    let mut used = 0u64;
    now.into_iter()
        .chain(before)
        .chain(added.into_iter().map(|record| Pending { record, credit: 0 }))
        .chain(never)
        .filter(|p| {
            let fits = used + cost(p.record) <= max_bytes;
            if fits {
                used += cost(p.record);
            }
            fits
        })
        .collect()
}

fn write_file(file: File, build_id: &[u8; 32], records: &[Pending<'_>]) -> io::Result<u64> {
    let count = u32::try_from(records.len()).map_err(io::Error::other)?;
    let records_off = HEADER_SIZE + records.len() * SLOT_SIZE as usize;
    let mut off = records_off as u64;
    let mut slots = Vec::with_capacity(records.len());
    for (i, p) in records.iter().enumerate() {
        let mut slot = [0u8; INDEX_SIZE];
        let len = u32::try_from(p.record.len()).map_err(io::Error::other)?;
        slot[0..32].copy_from_slice(p.record.get(0..32).ok_or_else(|| io::Error::other("short record"))?);
        slot[32..40].copy_from_slice(&off.to_le_bytes());
        slot[40..44].copy_from_slice(&len.to_le_bytes());
        off += u64::from(len);
        slots.push((slot, i));
    }
    slots.sort_unstable_by(|a, b| a.0[..32].cmp(&b.0[..32]).then(a.1.cmp(&b.1)));
    let mut index = Vec::with_capacity(records.len() * INDEX_SIZE);
    let mut credits = Vec::with_capacity(records.len());
    for (slot, i) in &slots {
        index.extend_from_slice(slot);
        credits.push(records.get(*i).map_or(0, |p| p.credit));
    }

    let mut out = BufWriter::with_capacity(1 << 20, file);
    out.write_all(&make_header(count, build_id, checksum(&index)))?;
    out.write_all(&credits)?;
    out.write_all(&index)?;
    for p in records {
        out.write_all(p.record)?;
    }
    out.flush()?;
    Ok(off)
}

impl Store {
    /// Opens `<dir>/<build_id in hex>.ltc`, creating `dir` if needed. A missing or damaged file gives an empty store;
    /// an error means that the directory is not private or not writable, and the VM runs without the cache.
    pub(crate) fn open(dir: &Path, build_id: [u8; 32], max_bytes: u64) -> io::Result<Store> {
        if !ensure_dir(dir) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "the cache directory cannot be created, is not ours, is writable by others, or is read-only",
            ));
        }
        let path = dir.join(format!("{}.ltc", hex(&build_id)));
        let file = match load_file(&path, &build_id, max_bytes) {
            Some((loaded, file)) => {
                // Marks the file as in use, for `remove_other_builds`.
                let _ = file.set_modified(SystemTime::now());
                loaded
            }
            None => LoadedFile::empty(),
        };
        Ok(Store {
            dir: dir.to_path_buf(),
            path,
            build_id,
            max_bytes,
            loaded: file.count as u64,
            hit: std::iter::repeat_with(AtomicBool::default).take(file.count).collect(),
            file,
            mem: Mutex::new(MemState::default()),
            flushed: Mutex::new(Flushed::default()),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            inserted: AtomicU64::new(0),
        })
    }

    /// Candidates for `key`: the same key can hold several entries that differ in `words`.
    pub(crate) fn lookup(&self, key: &[u8; 32], mut matches: impl FnMut(&[(u16, u32)]) -> bool) -> Option<Entry> {
        if let Some((i, entry)) = self.file.find(key, &mut matches) {
            if let Some(hit) = self.hit.get(i) {
                hit.store(true, Ordering::Relaxed);
            }
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Some(entry);
        }
        let candidates: Vec<Arc<Entry>> = {
            let st = lock(&self.mem);
            match st.by_key.get(key) {
                Some(list) => list.iter().filter_map(|&i| st.entries.get(i).cloned()).collect(),
                None => Vec::new(),
            }
        };
        for entry in candidates {
            if matches(&entry.words) {
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Some((*entry).clone());
            }
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Buffers an entry in memory; ignores duplicates and anything over `max_bytes`. A full file does not stop new
    /// entries: `flush` decides what is evicted.
    pub(crate) fn insert(&self, entry: Entry) {
        let Some(size) = record_size(&entry).and_then(|size| size.checked_add(SLOT_SIZE)) else {
            return;
        };
        if self
            .file
            .find(&entry.key, |words| words == entry.words.as_slice())
            .is_some()
        {
            return;
        }
        let arc = Arc::new(entry);
        let mut st = lock(&self.mem);
        if let Some(list) = st.by_key.get(&arc.key)
            && list
                .iter()
                .any(|&i| st.entries.get(i).is_some_and(|e| e.words == arc.words))
        {
            return;
        }
        let Some(new_inserted) = st.inserted_bytes.checked_add(size) else {
            return;
        };
        if new_inserted > self.max_bytes {
            return;
        }
        let idx = st.entries.len();
        st.entries.push(Arc::clone(&arc));
        st.by_key.entry(arc.key).or_default().push(idx);
        st.inserted_bytes = new_inserted;
        drop(st);
        self.inserted.fetch_add(1, Ordering::Relaxed);
    }

    /// Saves what this run learned, at VM shutdown: merges the new entries into the file as it is now. When they are
    /// few, only the credits of the hit records are updated and the entries stay buffered for a later flush; at process
    /// exit they are dropped.
    pub(crate) fn flush(&self) -> io::Result<()> {
        let mut flushed = lock(&self.flushed);
        let (entries, total) = {
            let st = lock(&self.mem);
            (
                st.entries.get(flushed.entries..).unwrap_or(&[]).to_vec(),
                st.entries.len(),
            )
        };
        let hits = self.hits.load(Ordering::Relaxed);
        if entries.is_empty() && hits == flushed.hits {
            return Ok(());
        }
        if !check_dir(&self.dir) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "cache directory is not private",
            ));
        }
        let _writer = lock_dir(&self.dir)?;
        let current = load_file(&self.path, &self.build_id, self.max_bytes);
        // Without a readable file, what we loaded at open is the best base.
        let base = current.as_ref().map_or(&self.file, |(loaded, _)| loaded);
        let hit = self.hits_in(base);
        let new_bytes: u64 = entries
            .iter()
            .filter_map(|e| record_size(e))
            .map(|size| size + SLOT_SIZE)
            .sum();
        let few = new_bytes.saturating_mul(REWRITE_FRACTION) < base.bytes;
        if entries.is_empty() || (current.is_some() && few) {
            if current.is_some() {
                self.update_credits(base, &hit)?;
                flushed.hits = hits;
            }
            return Ok(());
        }
        remove_temps(&self.dir);
        let fresh: Vec<(Vec<u8>, Arc<Entry>)> = entries
            .into_iter()
            .filter_map(|e| Some((serialize_entry(&e)?, e)))
            .collect();
        let records = merge(base, &hit, &fresh, self.max_bytes);
        let (tmp_path, file) = create_temp(&self.dir)?;
        match write_file(file, &self.build_id, &records).and_then(|len| {
            fs::rename(&tmp_path, &self.path)?;
            Ok(len)
        }) {
            Ok(len) => {
                flushed.entries = total;
                flushed.hits = hits;
                remove_other_builds(&self.dir, &self.path, self.max_bytes.saturating_sub(len));
                Ok(())
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp_path);
                Err(e)
            }
        }
    }

    /// Which records of `base` are records that this run hit in the file it opened.
    fn hits_in(&self, base: &LoadedFile) -> Vec<bool> {
        let mut out = vec![false; base.count];
        for (i, hit) in self.hit.iter().enumerate() {
            if !hit.load(Ordering::Relaxed) {
                continue;
            }
            let Some(record) = self.file.record(i) else {
                continue;
            };
            let Some(key) = record.first_chunk::<32>() else {
                continue;
            };
            // The same length and checksum: the same record.
            for j in base.candidates(key) {
                if base
                    .record(j)
                    .is_some_and(|r| r.len() == record.len() && r.last_chunk::<8>() == record.last_chunk::<8>())
                    && let Some(slot) = out.get_mut(j)
                {
                    *slot = true;
                }
            }
        }
        out
    }

    /// Writes the credits of the hit records into the current file. The caller holds the writer lock, so the file at
    /// `path` is still the one that `base` was loaded from.
    fn update_credits(&self, base: &LoadedFile, hit: &[bool]) -> io::Result<()> {
        let credits: Vec<u8> = base
            .credits
            .iter()
            .zip(hit)
            .map(|(&credit, &hit)| if hit { MAX_CREDIT } else { credit })
            .collect();
        if credits == base.credits {
            return Ok(());
        }
        let file = OpenOptions::new()
            .write(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(&self.path)?;
        file.write_all_at(&credits, HEADER_SIZE as u64)
    }

    pub(crate) fn stats(&self) -> StoreStats {
        let inserted_bytes = lock(&self.mem).inserted_bytes;
        StoreStats {
            loaded: self.loaded,
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            inserted: self.inserted.load(Ordering::Relaxed),
            bytes: self.file.bytes.saturating_add(inserted_bytes),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("luigi-pcache-{}-{tag}-{n}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create test root");
            TempDir { path }
        }

        fn cache_dir(&self) -> PathBuf {
            self.path.join("cache")
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn build_id(seed: u8) -> [u8; 32] {
        let mut id = [seed; 32];
        id[0] = seed.wrapping_mul(17);
        id[31] = seed ^ 0xa5;
        id
    }

    fn sample_key(seed: u32) -> [u8; 32] {
        let mut key = [0u8; 32];
        key[0..4].copy_from_slice(&seed.to_le_bytes());
        key[4] = 0x5a;
        key[31] = (seed >> 8) as u8;
        key
    }

    fn sample_fault(seed: u32) -> luigi_x86::FaultSite {
        let s = seed as u8;
        let sizes = [1u8, 2, 4, 8, 16];
        luigi_x86::FaultSite {
            rip_offset: 0x10 + seed as usize,
            next_rip_offset: 0x20 + seed as usize,
            guest_pc: 0xffff_0000_0000_0000 + u64::from(seed),
            disp: (seed as i32).wrapping_mul(7).wrapping_neg().wrapping_add(13),
            imm_val: (seed as i32).wrapping_mul(3).wrapping_sub(5),
            base_reg: s % 16,
            index_reg: if seed.is_multiple_of(2) { 0xff } else { s % 16 },
            scale: 1 + (s % 8),
            val_reg: s.wrapping_add(3) % 16,
            size: sizes[seed as usize % sizes.len()],
            is_write: seed.is_multiple_of(2),
            sign_extend: seed.is_multiple_of(3),
            sign_extend_to_32: seed % 5 == 1,
            va_in_rdx: seed.is_multiple_of(7),
            pair_va_in_slot: seed.is_multiple_of(11),
            unpriv: seed % 2 == 1,
            is_imm: seed.is_multiple_of(13),
            atomic_op: s % 6,
            aux_reg: 0xee,
            recovery: seed.wrapping_mul(0x0101_0101),
        }
    }

    fn sample_entry(seed: u32) -> Entry {
        let code: Vec<u8> = (0..(24 + (seed as usize % 17)))
            .map(|i| ((i as u32 + seed) & 0xff) as u8)
            .collect();
        Entry {
            key: sample_key(seed),
            words: vec![
                (0, 0xd503_201f ^ seed),
                (4, 0xaa00_03e0u32.wrapping_add(seed)),
                (0x3fc, 0xf940_0000),
            ],
            code,
            fault_sites: vec![sample_fault(seed)],
            exits: vec![0x4000_0000 + u64::from(seed), 0xffff_0000_0000_0000],
            guest_insns: 3 + seed,
        }
    }

    fn cache_path(dir: &Path, id: &[u8; 32]) -> PathBuf {
        dir.join(format!("{}.ltc", hex(id)))
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn store_is_send_sync_and_fault_site_round_trips() {
        assert_send_sync::<Store>();
        // This test uses every field so a new `FaultSite` field also shows up in the round trip.
        for seed in 0..20u32 {
            let site = sample_fault(seed);
            let mut out = Vec::new();
            encode_fault_site(&site, &mut out).expect("encode");
            assert_eq!(out.len(), FAULT_SIZE);
            let mut r = Reader { data: &out, pos: 0 };
            let got = decode_fault_site(&mut r).expect("decode");
            assert_eq!(got, site);
            assert_eq!(r.pos, FAULT_SIZE);
        }
    }

    #[test]
    fn round_trip_and_permissions() {
        let td = TempDir::new("roundtrip");
        let dir = td.cache_dir();
        let bid = build_id(7);
        let store = Store::open(&dir, bid, 1 << 20).expect("open");
        assert_eq!(fs::metadata(&dir).unwrap().mode() & 0o777, 0o700, "cache dir mode");

        let e1 = sample_entry(1);
        let e2 = Entry {
            words: vec![(0, 0xdead_beef), (8, 0x1234_5678)],
            ..e1.clone()
        };
        let e3 = sample_entry(2);
        store.insert(e1.clone());
        store.insert(e2.clone());
        store.insert(e3.clone());
        store.insert(e1.clone()); // duplicate
        let st = store.stats();
        assert_eq!(st.inserted, 3);
        assert_eq!(st.loaded, 0);
        assert_eq!(st.bytes, cost(&e1) + cost(&e2) + cost(&e3));
        assert_eq!(store.lookup(&e1.key, |w| w == e1.words.as_slice()), Some(e1.clone()));
        assert_eq!(store.lookup(&e1.key, |w| w == e2.words.as_slice()), Some(e2.clone()));
        assert_eq!(store.lookup(&e3.key, |w| w == e3.words.as_slice()), Some(e3.clone()));
        assert!(store.lookup(&e1.key, |w| w == [(0u16, 0u32)].as_slice()).is_none());
        assert_eq!(store.stats().hits, 3);
        assert_eq!(store.stats().misses, 1);

        store.flush().expect("flush");
        let path = cache_path(&dir, &bid);
        assert_eq!(fs::metadata(&path).unwrap().mode() & 0o777, 0o600, "cache file mode");
        let file_bytes = fs::metadata(&path).unwrap().len();
        assert_eq!(
            file_bytes,
            HEADER_SIZE as u64 + store.stats().bytes,
            "only requested entries are on disk"
        );
        drop(store);

        let reopened = Store::open(&dir, bid, 1 << 20).expect("reopen");
        assert_eq!(reopened.stats().loaded, 3);
        assert_eq!(reopened.lookup(&e1.key, |w| w == e1.words.as_slice()), Some(e1.clone()));
        assert_eq!(reopened.lookup(&e1.key, |w| w == e2.words.as_slice()), Some(e2));
        assert_eq!(reopened.lookup(&e3.key, |w| w == e3.words.as_slice()), Some(e3));
        assert_eq!(reopened.stats().bytes, store_bytes(&path));
    }

    fn cost(e: &Entry) -> u64 {
        record_size(e).unwrap() + SLOT_SIZE
    }

    fn load(path: &Path) -> LoadedFile {
        let data = fs::read(path).unwrap();
        load_file(path, &data[16..48].try_into().unwrap(), 1 << 40)
            .expect("valid index")
            .0
    }

    fn store_bytes(path: &Path) -> u64 {
        load(path).bytes
    }

    #[test]
    fn truncated_file_at_every_length() {
        let td = TempDir::new("truncate");
        let dir = td.cache_dir();
        let bid = build_id(3);
        let e1 = sample_entry(10);
        let e2 = sample_entry(11);
        let store = Store::open(&dir, bid, 1 << 20).unwrap();
        store.insert(e1.clone());
        store.insert(e2.clone());
        store.flush().unwrap();
        drop(store);
        let path = cache_path(&dir, &bid);
        let bytes = fs::read(&path).unwrap();
        assert!(bytes.len() > HEADER_SIZE);

        for len in 0..bytes.len() {
            fs::write(&path, &bytes[..len]).unwrap();
            let store = Store::open(&dir, bid, 1 << 20).expect("open truncated");
            assert_eq!(store.stats().loaded, 0, "loaded at len {len}");
            assert!(store.lookup(&e1.key, |w| w == e1.words.as_slice()).is_none());
            assert!(store.lookup(&e2.key, |w| w == e2.words.as_slice()).is_none());
        }
        fs::write(&path, &bytes).unwrap();
        let store = Store::open(&dir, bid, 1 << 20).unwrap();
        assert_eq!(store.stats().loaded, 2);
    }

    #[test]
    fn bit_flips_never_panic_or_return_a_wrong_entry() {
        let td = TempDir::new("bitflips");
        let dir = td.cache_dir();
        let bid = build_id(4);
        let mut e = sample_entry(20);
        e.code = vec![0x90; 8];
        e.fault_sites.clear();
        e.exits = vec![0x4000_1000];
        let store = Store::open(&dir, bid, 1 << 20).unwrap();
        store.insert(e.clone());
        store.flush().unwrap();
        drop(store);
        let path = cache_path(&dir, &bid);
        let bytes = fs::read(&path).unwrap();

        let mut flipped = bytes.clone();
        for pos in 0..bytes.len() {
            for bit in 0..8 {
                flipped.copy_from_slice(&bytes);
                flipped[pos] ^= 1 << bit;
                fs::write(&path, &flipped).unwrap();
                let store = Store::open(&dir, bid, 1 << 20).unwrap();
                if let Some(got) = store.lookup(&e.key, |w| w == e.words.as_slice()) {
                    assert_eq!(got, e, "flip at byte {pos} bit {bit} returned wrong entry");
                }
            }
        }

        // Multi-bit flips too, with a deterministic generator.
        let mut state = 0x1234_5678_9abc_def0u64;
        for _ in 0..300 {
            flipped.copy_from_slice(&bytes);
            for _ in 0..(1 + (state as usize % 3)) {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let pos = (state as usize) % flipped.len();
                flipped[pos] ^= 1 << ((state >> 32) & 7);
            }
            fs::write(&path, &flipped).unwrap();
            let store = Store::open(&dir, bid, 1 << 20).unwrap();
            if let Some(got) = store.lookup(&e.key, |w| w == e.words.as_slice()) {
                assert_eq!(got, e);
            }
        }
    }

    #[test]
    fn random_garbage_is_an_empty_store() {
        let td = TempDir::new("garbage");
        let dir = td.cache_dir();
        let bid = build_id(44);
        fs::create_dir_all(&dir).unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
        let path = cache_path(&dir, &bid);
        let mut state = 0xfeed_face_cafe_beefu64;
        for len in [0usize, 1, 7, 63, 64, 65, 100, 1000] {
            let mut data = Vec::with_capacity(len);
            for _ in 0..len {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                data.push((state >> 33) as u8);
            }
            fs::write(&path, &data).unwrap();
            let store = Store::open(&dir, bid, 1 << 20).unwrap();
            assert_eq!(store.stats().loaded, 0);
            let _ = store.lookup(&sample_key(0), |_| true);
        }
    }

    #[test]
    fn wrong_build_id_is_rejected() {
        let td = TempDir::new("buildid");
        let dir = td.cache_dir();
        let bid1 = build_id(5);
        let bid2 = build_id(6);
        let e = sample_entry(30);
        let store = Store::open(&dir, bid1, 1 << 20).unwrap();
        store.insert(e.clone());
        store.flush().unwrap();
        drop(store);

        let other = Store::open(&dir, bid2, 1 << 20).unwrap();
        assert_eq!(other.stats().loaded, 0);
        assert!(other.lookup(&e.key, |w| w == e.words.as_slice()).is_none());
        drop(other);

        // A valid file copied under the wrong name has the wrong header build id.
        let src = cache_path(&dir, &bid1);
        let dst = cache_path(&dir, &bid2);
        fs::copy(&src, &dst).unwrap();
        fs::set_permissions(&dst, fs::Permissions::from_mode(0o600)).unwrap();
        let mismatched = Store::open(&dir, bid2, 1 << 20).unwrap();
        assert_eq!(mismatched.stats().loaded, 0);
        assert!(mismatched.lookup(&e.key, |w| w == e.words.as_slice()).is_none());
    }

    #[test]
    fn wrong_permissions_are_rejected() {
        let td = TempDir::new("perms");
        let dir = td.cache_dir();
        let bid = build_id(8);
        let e = sample_entry(40);
        let store = Store::open(&dir, bid, 1 << 20).unwrap();
        store.insert(e.clone());
        store.flush().unwrap();
        drop(store);
        let path = cache_path(&dir, &bid);

        for mode in [0o660, 0o602, 0o622] {
            fs::set_permissions(&path, fs::Permissions::from_mode(mode)).unwrap();
            let rejected = Store::open(&dir, bid, 1 << 20).unwrap();
            assert_eq!(rejected.stats().loaded, 0, "mode {mode:o}");
            assert!(rejected.lookup(&e.key, |w| w == e.words.as_slice()).is_none());
        }
        // Read-only group/other bits do not allow writes and are accepted.
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        let accepted = Store::open(&dir, bid, 1 << 20).unwrap();
        assert_eq!(accepted.stats().loaded, 1);
        assert_eq!(accepted.lookup(&e.key, |w| w == e.words.as_slice()), Some(e));
    }

    #[test]
    fn symlink_is_not_followed() {
        use std::os::unix::fs::symlink;
        let td = TempDir::new("symlink");
        let dir = td.cache_dir();
        let bid = build_id(9);
        let e = sample_entry(50);
        let store = Store::open(&dir, bid, 1 << 20).unwrap();
        store.insert(e.clone());
        store.flush().unwrap();
        drop(store);

        let path = cache_path(&dir, &bid);
        let target = td.path.join("real.ltc");
        fs::copy(&path, &target).unwrap();
        fs::remove_file(&path).unwrap();
        symlink(&target, &path).unwrap();
        let target_bytes = fs::read(&target).unwrap();
        assert!(fs::symlink_metadata(&path).unwrap().file_type().is_symlink());

        let rejected = Store::open(&dir, bid, 1 << 20).unwrap();
        assert_eq!(rejected.stats().loaded, 0);
        assert!(rejected.lookup(&e.key, |w| w == e.words.as_slice()).is_none());
        drop(rejected);
        assert_eq!(fs::read(&target).unwrap(), target_bytes);
    }

    #[test]
    fn max_bytes_limits_load_and_insert() {
        let td = TempDir::new("maxbytes");
        let dir = td.cache_dir();
        let bid = build_id(10);
        let e1 = sample_entry(60);
        let e2 = sample_entry(61);
        let size1 = cost(&e1);

        let tiny = Store::open(&dir, bid, 1).unwrap();
        tiny.insert(e1.clone());
        assert_eq!(tiny.stats().inserted, 0);
        assert_eq!(tiny.stats().bytes, 0);
        assert!(tiny.lookup(&e1.key, |w| w == e1.words.as_slice()).is_none());
        drop(tiny);

        let store = Store::open(&dir, bid, size1).unwrap();
        store.insert(e1.clone());
        store.insert(e1.clone());
        store.insert(e2.clone());
        let st = store.stats();
        assert_eq!(st.inserted, 1);
        assert_eq!(st.bytes, size1);
        assert!(store.lookup(&e2.key, |w| w == e2.words.as_slice()).is_none());
        store.flush().unwrap();
        drop(store);

        let reopened = Store::open(&dir, bid, size1).unwrap();
        assert_eq!(reopened.stats().loaded, 1);
        assert_eq!(reopened.lookup(&e1.key, |w| w == e1.words.as_slice()), Some(e1));
        drop(reopened);

        let too_small = Store::open(&dir, bid, size1 - 1).unwrap();
        assert_eq!(too_small.stats().loaded, 0);
    }

    #[test]
    fn flush_skips_write_when_nothing_was_added() {
        let td = TempDir::new("skipwrite");
        let dir = td.cache_dir();
        let bid = build_id(11);
        let store = Store::open(&dir, bid, 1 << 20).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        // No inserts since open: flush must not touch the directory.
        store.flush().expect("flush should skip");
        assert!(!dir.exists());

        store.insert(sample_entry(70));
        assert!(store.flush().is_err(), "writing without a directory must fail");
    }

    #[test]
    fn concurrent_use_from_four_threads() {
        let td = TempDir::new("concurrent");
        let dir = td.cache_dir();
        let bid = build_id(12);
        let store = Arc::new(Store::open(&dir, bid, 64 << 20).unwrap());
        let mut handles = Vec::new();
        for t in 0..4u32 {
            let store = Arc::clone(&store);
            handles.push(std::thread::spawn(move || {
                for i in 0..50u32 {
                    let e = sample_entry(1000 + t * 100 + i);
                    store.insert(e.clone());
                    assert_eq!(store.lookup(&e.key, |w| w == e.words.as_slice()), Some(e));
                    let _ = store.stats();
                    if i % 10 == 9 {
                        store.flush().expect("concurrent flush");
                    }
                }
                store.insert(sample_entry(2000 + t));
            }));
        }
        for h in handles {
            h.join().expect("worker thread");
        }
        store.flush().expect("final flush");
        let st = store.stats();
        assert_eq!(st.inserted, 4 * 51);
        assert_eq!(st.loaded, 0);
        drop(store);

        let reopened = Store::open(&dir, bid, 64 << 20).unwrap();
        assert_eq!(reopened.stats().loaded, 4 * 51);
        for t in 0..4u32 {
            for i in 0..50u32 {
                let e = sample_entry(1000 + t * 100 + i);
                assert_eq!(reopened.lookup(&e.key, |w| w == e.words.as_slice()), Some(e));
            }
            let e = sample_entry(2000 + t);
            assert_eq!(reopened.lookup(&e.key, |w| w == e.words.as_slice()), Some(e));
        }
    }

    #[test]
    fn two_stores_merge_entries_written_since_open() {
        let td = TempDir::new("merge");
        let dir = td.cache_dir();
        let bid = build_id(13);
        let a = Store::open(&dir, bid, 1 << 20).unwrap();
        let b = Store::open(&dir, bid, 1 << 20).unwrap();
        let ea = sample_entry(300);
        let eb = sample_entry(301);
        a.insert(ea.clone());
        a.flush().unwrap();
        // `b` still has its open-time snapshot; it flushes after `a` wrote.
        assert!(b.lookup(&ea.key, |w| w == ea.words.as_slice()).is_none());
        b.insert(eb.clone());
        b.flush().unwrap();

        let c = Store::open(&dir, bid, 1 << 20).unwrap();
        assert_eq!(c.stats().loaded, 2);
        assert_eq!(c.lookup(&ea.key, |w| w == ea.words.as_slice()), Some(ea.clone()));
        assert_eq!(c.lookup(&eb.key, |w| w == eb.words.as_slice()), Some(eb.clone()));

        // Two stores independently inserting the same entry must merge without duplicating it.
        let d = Store::open(&dir, bid, 1 << 20).unwrap();
        let f = Store::open(&dir, bid, 1 << 20).unwrap();
        let ec = sample_entry(302);
        d.insert(ea.clone());
        d.flush().unwrap();
        f.insert(ea.clone());
        f.insert(ec.clone());
        f.flush().unwrap();
        let g = Store::open(&dir, bid, 1 << 20).unwrap();
        assert_eq!(g.stats().loaded, 3);
        assert_eq!(g.lookup(&ec.key, |w| w == ec.words.as_slice()), Some(ec));
    }

    #[test]
    #[ignore = "benchmark: 80,000 entries / ~40 MB"]
    fn bench_open_80k_entries() {
        const N: u32 = 80_000;
        let td = TempDir::new("bench80k");
        let dir = td.cache_dir();
        let bid = build_id(42);
        let store = Store::open(&dir, bid, 64 << 20).unwrap();
        for seed in 0..N {
            let mut e = sample_entry(seed);
            e.code = vec![(seed & 0xff) as u8; 448];
            store.insert(e);
        }
        assert_eq!(store.stats().inserted, u64::from(N));
        let t = Instant::now();
        store.flush().expect("flush");
        let flush_time = t.elapsed();
        let file_bytes = store.stats().bytes;
        drop(store);

        let t = Instant::now();
        let reopened = Store::open(&dir, bid, 64 << 20).unwrap();
        let open_time = t.elapsed();
        assert_eq!(reopened.stats().loaded, u64::from(N));

        let probes = 10_000u32;
        let mut matched = 0usize;
        let t = Instant::now();
        for i in 0..probes {
            let seed = i.wrapping_mul(7919) % N;
            let e = sample_entry(seed);
            if let Some(got) = reopened.lookup(&e.key, |w| w == e.words.as_slice()) {
                matched += usize::from(got.code.len() == 448);
            }
        }
        let lookup_time = t.elapsed();
        let per_lookup = lookup_time / probes;
        println!(
            "80k entries, {file_bytes} bytes: flush {flush_time:?}, open {open_time:?}, \
             {probes} lookups {lookup_time:?} ({per_lookup:?}/lookup), matched {matched}"
        );
    }

    fn open_with(dir: &Path, seeds: &[u32], max: u64) -> Store {
        let store = Store::open(dir, build_id(20), max).unwrap();
        for &seed in seeds {
            store.insert(sized_entry(seed));
        }
        store
    }

    /// Entries of one size, so that a byte limit is a number of entries.
    fn sized_entry(seed: u32) -> Entry {
        Entry {
            code: (0..256u32).map(|i| (i ^ seed) as u8).collect(),
            ..sample_entry(seed)
        }
    }

    fn get(store: &Store, seed: u32) -> bool {
        let want = sized_entry(seed);
        match store.lookup(&want.key, |w| w == want.words.as_slice()) {
            Some(got) => {
                assert_eq!(got, want, "entry {seed} is damaged");
                true
            }
            None => false,
        }
    }

    fn present(dir: &Path, max: u64, seeds: std::ops::Range<u32>) -> Vec<u32> {
        let store = open_with(dir, &[], max);
        seeds.filter(|&seed| get(&store, seed)).collect()
    }

    #[test]
    fn entries_never_hit_are_evicted_first() {
        let td = TempDir::new("evict");
        let dir = td.cache_dir();
        let max = 6 * cost(&sized_entry(0));
        open_with(&dir, &[0, 1, 2, 3, 4, 5], max).flush().unwrap();
        let store = open_with(&dir, &[], max);
        assert!(get(&store, 1) && get(&store, 4));
        store.flush().unwrap();
        // Runs like a KASLR kernel: every one brings entries that nobody will ask for again.
        for run in 1..3 {
            let base = 100 * run;
            open_with(&dir, &[base, base + 1, base + 2, base + 3], max)
                .flush()
                .unwrap();
            let kept = present(&dir, max, 0..6);
            assert_eq!(kept, [1, 4], "run {run}");
            assert_eq!(
                present(&dir, max, base..base + 4).len(),
                4,
                "the newest entries stay, run {run}"
            );
        }
    }

    #[test]
    fn hit_entries_age_out_under_pressure_only() {
        let td = TempDir::new("age");
        let dir = td.cache_dir();
        let max = 2 * cost(&sized_entry(0));
        open_with(&dir, &[0, 1], max).flush().unwrap();
        let store = open_with(&dir, &[], max);
        assert!(get(&store, 0) && get(&store, 1));
        store.flush().unwrap();
        assert_eq!(load(&cache_path(&dir, &build_id(20))).credits, [MAX_CREDIT; 2]);
        // Nothing hits them again and every run needs room: they give way after `MAX_CREDIT` rewrites.
        for run in 1..=u32::from(MAX_CREDIT) {
            open_with(&dir, &[100 + run, 200 + run], max).flush().unwrap();
            let kept = present(&dir, max, 0..2).len();
            assert_eq!(kept, if run < u32::from(MAX_CREDIT) { 2 } else { 0 }, "run {run}");
        }
    }

    #[test]
    fn a_few_new_entries_do_not_rewrite_the_file() {
        let td = TempDir::new("few");
        let dir = td.cache_dir();
        let max = 1 << 24;
        let seeds: Vec<u32> = (0..600).collect();
        open_with(&dir, &seeds, max).flush().unwrap();
        let path = cache_path(&dir, &build_id(20));
        let inode = fs::metadata(&path).unwrap().ino();

        let store = open_with(&dir, &[1000], max);
        assert!(get(&store, 7));
        store.flush().unwrap();
        assert_eq!(fs::metadata(&path).unwrap().ino(), inode, "rewritten");
        // The hit is remembered all the same.
        assert_eq!(load(&path).credits.iter().filter(|&&c| c == MAX_CREDIT).count(), 1);
        assert_eq!(present(&dir, max, 0..1001).len(), 600);

        // The entry left out stays buffered and goes in once there is enough to write.
        for seed in 1001..1010 {
            store.insert(sized_entry(seed));
        }
        store.flush().unwrap();
        assert_ne!(fs::metadata(&path).unwrap().ino(), inode);
        assert_eq!(present(&dir, max, 0..1100).len(), 610);
    }

    #[test]
    fn a_damaged_record_is_replaced() {
        let td = TempDir::new("damaged");
        let dir = td.cache_dir();
        open_with(&dir, &[1, 2], 1 << 20).flush().unwrap();
        let path = cache_path(&dir, &build_id(20));
        let mut data = fs::read(&path).unwrap();
        *data.last_mut().unwrap() ^= 1;
        fs::write(&path, &data).unwrap();
        assert_eq!(present(&dir, 1 << 20, 1..3).len(), 1);
        // The next run translates the lost one again.
        open_with(&dir, &[1, 2], 1 << 20).flush().unwrap();
        assert_eq!(present(&dir, 1 << 20, 1..3), [1, 2]);
        assert_eq!(load(&path).count, 2);
    }

    #[test]
    fn leftovers_of_killed_writers_and_old_builds_are_removed() {
        let td = TempDir::new("leftovers");
        let dir = td.cache_dir();
        let max = 1 << 20;
        let other = |seed: u8, age: u64| {
            let path = cache_path(&dir, &build_id(seed));
            let store = Store::open(&dir, build_id(seed), max).unwrap();
            store.insert(sized_entry(u32::from(seed)));
            store.flush().unwrap();
            let file = File::open(&path).unwrap();
            file.set_modified(SystemTime::now() - Duration::from_secs(age)).unwrap();
            path
        };
        let stale = other(30, STALE_AFTER.as_secs() + 60);
        let recent = other(31, 60);
        let older = other(32, 120);
        let temp = dir.join(format!("{TEMP_PREFIX}1-0{TEMP_SUFFIX}"));
        fs::write(&temp, b"half a file").unwrap();
        let unrelated = dir.join("notes.txt");
        fs::write(&unrelated, b"keep").unwrap();

        // Room for this build's file and for one of the others.
        let room = fs::metadata(&recent).unwrap().len();
        let limit = room + 2 * cost(&sized_entry(1));
        open_with(&dir, &[1], limit).flush().unwrap();
        assert!(!temp.exists() && !stale.exists() && !older.exists());
        assert!(recent.exists() && unrelated.exists());
    }

    #[test]
    fn a_held_lock_delays_a_flush_only_for_a_while() {
        let td = TempDir::new("locked");
        let dir = td.cache_dir();
        let store = open_with(&dir, &[1], 1 << 20);
        let held = lock_dir(&dir).unwrap();
        let start = Instant::now();
        assert_eq!(store.flush().unwrap_err().kind(), io::ErrorKind::WouldBlock);
        assert!(start.elapsed() >= LOCK_TIMEOUT && start.elapsed() < LOCK_TIMEOUT * 3);
        drop(held);
        store.flush().unwrap();
        assert_eq!(present(&dir, 1 << 20, 1..2), [1]);
    }

    #[test]
    fn a_read_only_or_shared_directory_is_refused() {
        let td = TempDir::new("readonly");
        let dir = td.cache_dir();
        open_with(&dir, &[1], 1 << 20).flush().unwrap();
        // SAFETY: geteuid has no preconditions.
        let root = unsafe { libc::geteuid() } == 0;
        for mode in [0o500, 0o770, 0o707] {
            if root && mode == 0o500 {
                continue;
            }
            fs::set_permissions(&dir, fs::Permissions::from_mode(mode)).unwrap();
            assert!(Store::open(&dir, build_id(20), 1 << 20).is_err(), "mode {mode:o}");
        }
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
    }

    const STRESS_ENV: &str = "LUIGI_PCACHE_STRESS";

    /// Opens, looks up, inserts and flushes the shared directory over and over. Every hit must be intact and the file
    /// valid and within the limit at every moment.
    fn stress(dir: &Path, worker: u32, rounds: u32, max: u64) {
        let path = cache_path(dir, &build_id(20));
        for round in 0..rounds {
            let store = Store::open(dir, build_id(20), max).unwrap();
            for seed in (round % 7..400).step_by(7) {
                get(&store, seed);
            }
            for i in 0..4 {
                store.insert(sized_entry(worker * 100 + (round * 4 + i) % 100));
            }
            store.flush().unwrap();
            if let Ok(meta) = fs::metadata(&path) {
                assert!(meta.len() <= HEADER_SIZE as u64 + max, "{} bytes", meta.len());
                assert!(load_file(&path, &build_id(20), max).is_some(), "invalid file");
            }
        }
    }

    /// The body of the processes that the stress tests start; does nothing in a normal test run.
    #[test]
    fn stress_child() {
        let Ok(spec) = std::env::var(STRESS_ENV) else {
            return;
        };
        let mut parts = spec.split('|');
        let dir = PathBuf::from(parts.next().unwrap());
        let mut number = || parts.next().unwrap().parse::<u64>().unwrap();
        let (worker, rounds, max) = (number() as u32, number() as u32, number());
        stress(&dir, worker, rounds, max);
    }

    fn spawn_stress(dir: &Path, worker: u32, rounds: u32, max: u64) -> std::process::Child {
        std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "pcache::tests::stress_child", "--test-threads=1"])
            .env(STRESS_ENV, format!("{}|{worker}|{rounds}|{max}", dir.display()))
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap()
    }

    fn run_stress(dir: &Path, rounds: u32, max: u64) {
        let mut children: Vec<_> = (0..4).map(|w| spawn_stress(dir, w, rounds, max)).collect();
        std::thread::scope(|scope| {
            for w in 4..8 {
                scope.spawn(move || stress(dir, w, rounds, max));
            }
        });
        for child in &mut children {
            assert!(child.wait().unwrap().success(), "a stress process failed");
        }
    }

    #[test]
    fn threads_and_processes_lose_no_update() {
        let td = TempDir::new("stress-all");
        let dir = td.cache_dir();
        // No eviction: whatever any writer inserted must be there at the end.
        run_stress(&dir, 25, 1 << 24);
        let store = open_with(&dir, &[], 1 << 24);
        for worker in 0..8 {
            for i in 0..100 {
                assert!(get(&store, worker * 100 + i), "lost entry {i} of worker {worker}");
            }
        }
        assert_eq!(store.stats().loaded, 800);
    }

    #[test]
    fn threads_and_processes_stay_within_the_limit() {
        let td = TempDir::new("stress-evict");
        let dir = td.cache_dir();
        let max = 120 * cost(&sized_entry(0));
        run_stress(&dir, 25, max);
        let path = cache_path(&dir, &build_id(20));
        assert!(fs::metadata(&path).unwrap().len() <= HEADER_SIZE as u64 + max);
        let loaded = load(&path);
        assert_eq!(loaded.count, 120);
        for i in 0..loaded.count {
            assert!(decode_entry(loaded.record(i).unwrap()).is_some(), "record {i}");
        }
    }

    #[test]
    fn a_killed_writer_leaves_a_valid_cache() {
        let td = TempDir::new("stress-kill");
        let dir = td.cache_dir();
        let max = 1 << 24;
        // Large enough that a flush takes a while.
        open_with(&dir, &(10_000..14_000).collect::<Vec<_>>(), max)
            .flush()
            .unwrap();
        for i in 0..20u64 {
            let mut child = spawn_stress(&dir, i as u32 % 8, 100_000, max);
            std::thread::sleep(Duration::from_millis(20 + i * 7 % 50));
            child.kill().unwrap();
            child.wait().unwrap();
            let loaded = load(&cache_path(&dir, &build_id(20)));
            assert!(loaded.count >= 4000);
            for r in 0..loaded.count {
                assert!(decode_entry(loaded.record(r).unwrap()).is_some(), "record {r}");
            }
        }
        // Enough new entries to rewrite the file, which also removes what the killed processes left.
        open_with(&dir, &(20_000..20_100).collect::<Vec<_>>(), max)
            .flush()
            .unwrap();
        let temps = fs::read_dir(&dir)
            .unwrap()
            .filter(|e| {
                e.as_ref()
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with(TEMP_PREFIX)
            })
            .count();
        assert_eq!(temps, 0);
        assert_eq!(present(&dir, max, 10_000..14_000).len(), 4000);
    }

    /// Open and flush cost on a synthetic 256 MiB store:
    /// `cargo test --release -p luigi-vmm bench_open_and_flush -- --ignored --nocapture`.
    /// `LUIGI_BENCH_DIR` picks the file system (default: the temp directory).
    #[test]
    #[ignore = "benchmark: writes about 256 MiB"]
    fn bench_open_and_flush() {
        fn entry(seed: u32) -> Entry {
            Entry {
                key: {
                    let mut k = [0u8; 32];
                    k[..8].copy_from_slice(&u64::from(seed).wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes());
                    k[8..12].copy_from_slice(&seed.to_le_bytes());
                    k
                },
                words: (0..60).map(|i| (i * 4, seed.wrapping_add(u32::from(i)))).collect(),
                code: (0..1024u32).map(|i| (i ^ seed) as u8).collect(),
                fault_sites: (0..8).map(|i| sample_fault(seed + i)).collect(),
                exits: vec![u64::from(seed), 0x1000],
                guest_insns: 60,
            }
        }
        fn drop_page_cache(path: &Path) {
            let f = File::open(path).unwrap();
            f.sync_all().unwrap();
            // SAFETY: advice on an open descriptor has no memory effects.
            unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        }
        let root = std::env::var_os("LUIGI_BENCH_DIR").map_or_else(std::env::temp_dir, PathBuf::from);
        let dir = root.join(format!("luigi-pcache-bench-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bid = build_id(99);
        let max = 256u64 << 20;
        let path = cache_path(&dir, &bid);
        // Fill to about 95 % of the limit.
        let n = u32::try_from(max * 95 / 100 / (cost(&entry(0)))).unwrap();
        let store = Store::open(&dir, bid, max).unwrap();
        for i in 0..n {
            store.insert(entry(i));
        }
        let t = Instant::now();
        store.flush().unwrap();
        println!(
            "{n} entries, {} MiB; first flush {:?}",
            fs::metadata(&path).unwrap().len() >> 20,
            t.elapsed()
        );
        drop(store);

        drop_page_cache(&path);
        let t = Instant::now();
        let store = Store::open(&dir, bid, max).unwrap();
        println!("open, cold page cache: {:?}", t.elapsed());
        assert_eq!(store.stats().loaded, u64::from(n));
        drop(store);
        let t = Instant::now();
        let store = Store::open(&dir, bid, max).unwrap();
        println!("open, warm page cache: {:?}", t.elapsed());
        for i in 0..n / 10 {
            let e = entry(i);
            assert!(store.lookup(&e.key, |w| w == e.words.as_slice()).is_some());
        }
        let t = Instant::now();
        store.flush().unwrap();
        println!("flush, 10 % hit, nothing new: {:?}", t.elapsed());
        for i in 0..10 {
            store.insert(entry(n + i));
        }
        let t = Instant::now();
        store.flush().unwrap();
        println!("flush, 10 new entries: {:?}", t.elapsed());
        drop(store);
        let store = Store::open(&dir, bid, max).unwrap();
        for i in 0..n / 10 {
            let e = entry(i);
            store.lookup(&e.key, |w| w == e.words.as_slice());
        }
        for i in 0..n / 20 {
            store.insert(entry(2 * n + i));
        }
        let t = Instant::now();
        store.flush().unwrap();
        println!("flush, 5 % new entries: {:?}", t.elapsed());
        drop(store);
        fs::remove_dir_all(&dir).unwrap();
    }
}
