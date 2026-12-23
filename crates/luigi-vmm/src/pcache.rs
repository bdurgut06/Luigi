//! Persistent translation cache storage (format, integrity and merging; no JIT wiring here).
//!
//! The file holds x86 code that later runs inside the VM, so it is treated as untrusted input: the directory is
//! private, the file is opened with `O_NOFOLLOW`, must be owned by our effective uid and not group/world-writable,
//! and every length is bounds-checked before it is used. The per-entry checksum detects accidental damage only,
//! not tampering by someone who can write our files.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

const MAGIC: [u8; 8] = *b"LUIGILTC";
const VERSION: u32 = 1;
const HEADER_SIZE: usize = 56;
const RECORD_HEADER: usize = 52;
const CHECKSUM_SIZE: usize = 8;
const RECORD_MIN: usize = RECORD_HEADER + CHECKSUM_SIZE;
const WORDS_ENTRY_SIZE: usize = 6;
const FAULT_SIZE: usize = 40;
const EXIT_SIZE: usize = 8;
const CHECKSUM_SEED: u64 = 0xcbf2_9ce4_8422_2325;
const CHECKSUM_PRIME: u64 = 0x0000_0100_0000_01b3;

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
    key: [u8; 32],
    off: usize,
    len: usize,
}

/// Read-only mapping of a cache file snapshot. The VM never modifies it after `open`.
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

    fn bytes(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `self.ptr` is a valid read-only mapping of `self.len` bytes while `self` is alive.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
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
    index: Vec<IndexEntry>,
    bytes: u64,
}

impl LoadedFile {
    fn empty() -> LoadedFile {
        LoadedFile {
            map: Mapping::empty(),
            index: Vec::new(),
            bytes: 0,
        }
    }

    fn record(&self, idx: &IndexEntry) -> Option<&[u8]> {
        let end = idx.off.checked_add(idx.len)?;
        self.map.bytes().get(idx.off..end)
    }

    fn decode_index(&self, idx: &IndexEntry) -> Option<Entry> {
        let entry = decode_entry(self.record(idx)?)?;
        // The index key was copied at open; a record whose checksum is valid must still agree with it.
        if entry.key != idx.key {
            return None;
        }
        Some(entry)
    }

    fn find(&self, key: &[u8; 32], mut matches: impl FnMut(&[(u16, u32)]) -> bool) -> Option<Entry> {
        let start = self.index.partition_point(|e| e.key < *key);
        for idx in self.index.get(start..)? {
            if idx.key != *key {
                break;
            }
            let Some(record) = self.record(idx) else {
                continue;
            };
            let Some(entry) = decode_entry_matching(record, &mut matches) else {
                continue;
            };
            if entry.key == *key {
                return Some(entry);
            }
        }
        None
    }
}

#[derive(Default)]
struct MemState {
    entries: Vec<Arc<Entry>>,
    by_key: HashMap<[u8; 32], Vec<usize>>,
    inserted_bytes: u64,
    version: u64,
}

type Seen = HashMap<[u8; 32], Vec<Vec<(u16, u32)>>>;

/// Shared persistent translation cache. Lookups take a short lock only for the in-memory entries;
/// entries loaded from disk are decoded lock-free from an immutable mapping.
pub(crate) struct Store {
    dir: PathBuf,
    path: PathBuf,
    build_id: [u8; 32],
    max_bytes: u64,
    loaded: u64,
    file: LoadedFile,
    mem: Mutex<MemState>,
    flush_lock: Mutex<()>,
    flushed_version: AtomicU64,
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

fn make_header(entry_count: u32, build_id: &[u8; 32]) -> [u8; HEADER_SIZE] {
    let mut h = [0u8; HEADER_SIZE];
    h[0..8].copy_from_slice(&MAGIC);
    h[8..12].copy_from_slice(&VERSION.to_le_bytes());
    h[12..16].copy_from_slice(&entry_count.to_le_bytes());
    h[16..48].copy_from_slice(build_id);
    let sum = checksum(&h[..48]);
    h[48..56].copy_from_slice(&sum.to_le_bytes());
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
    check_dir(dir)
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

fn create_if_missing(path: &Path, build_id: &[u8; 32]) {
    let Ok(mut file) = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
    else {
        return;
    };
    let _ = file.set_permissions(fs::Permissions::from_mode(0o600));
    let _ = file.write_all(&make_header(0, build_id));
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

fn parse_index(data: &[u8], build_id: &[u8; 32], max_bytes: u64) -> Option<(Vec<IndexEntry>, u64)> {
    if data.len() < HEADER_SIZE || data.get(0..8)? != &MAGIC[..] {
        return None;
    }
    if u32_at(data, 8)? != VERSION {
        return None;
    }
    if checksum(data.get(0..48)?) != u64_at(data, 48)? {
        return None;
    }
    if data.get(16..48)? != &build_id[..] {
        return None;
    }
    let count = u32_at(data, 12)? as usize;
    let max_count = (data.len() - HEADER_SIZE) / RECORD_MIN;
    if count > max_count {
        return None;
    }
    let mut index = Vec::with_capacity(count);
    let mut off = HEADER_SIZE;
    let mut total = 0u64;
    for _ in 0..count {
        let hdr = data.get(off..off.checked_add(RECORD_HEADER)?)?;
        let key: [u8; 32] = hdr.get(0..32)?.try_into().ok()?;
        let words_n = u32_at(hdr, 32)? as u64;
        let code_n = u64::from(u32_at(hdr, 36)?);
        let faults_n = u32_at(hdr, 40)? as u64;
        let exits_n = u64::from(u32_at(hdr, 44)?);
        let payload = words_n
            .checked_mul(WORDS_ENTRY_SIZE as u64)?
            .checked_add(code_n)?
            .checked_add(faults_n.checked_mul(FAULT_SIZE as u64)?)?
            .checked_add(exits_n.checked_mul(EXIT_SIZE as u64)?)?;
        let rec_len = payload.checked_add(RECORD_MIN as u64)?;
        let rec_len = usize::try_from(rec_len).ok()?;
        let end = off.checked_add(rec_len)?;
        if end > data.len() {
            return None;
        }
        total = total.checked_add(rec_len as u64)?;
        if total > max_bytes {
            return None;
        }
        index.push(IndexEntry { key, off, len: rec_len });
        off = end;
    }
    if off != data.len() {
        return None;
    }
    index.sort_unstable_by(|a, b| a.key.cmp(&b.key).then(a.off.cmp(&b.off)));
    Some((index, total))
}

fn load_file(path: &Path, build_id: &[u8; 32], max_bytes: u64) -> Option<LoadedFile> {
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
    let (index, bytes) = parse_index(map.bytes(), build_id, max_bytes)?;
    Some(LoadedFile { map, index, bytes })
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
        let path = dir.join(format!(".ltc-{}-{}.tmp", std::process::id(), n));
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

fn push_entry(
    out: &mut BufWriter<File>,
    seen: &mut Seen,
    count: &mut u32,
    bytes: &mut u64,
    max_bytes: u64,
    entry: &Entry,
) -> io::Result<()> {
    let lists = seen.entry(entry.key).or_default();
    if lists.iter().any(|words| words.as_slice() == entry.words.as_slice()) {
        return Ok(());
    }
    let Some(size) = record_size(entry) else {
        return Ok(());
    };
    let Some(new_bytes) = bytes.checked_add(size) else {
        return Ok(());
    };
    if new_bytes > max_bytes || *count == u32::MAX {
        return Ok(());
    }
    let Some(serialized) = serialize_entry(entry) else {
        return Ok(());
    };
    out.write_all(&serialized)?;
    *bytes = new_bytes;
    *count += 1;
    lists.push(entry.words.clone());
    Ok(())
}

fn write_file(mut file: File, store: &Store, snapshot: &[Arc<Entry>], current: Option<&LoadedFile>) -> io::Result<()> {
    file.write_all(&make_header(0, &store.build_id))?;
    let mut out = BufWriter::new(file);
    let mut seen = Seen::new();
    let mut count = 0u32;
    let mut bytes = 0u64;
    // Our own entries first so an already-accepted insert is never dropped by the budget; then whatever
    // another process wrote to the file since this store opened it.
    for idx in &store.file.index {
        if let Some(entry) = store.file.decode_index(idx) {
            push_entry(&mut out, &mut seen, &mut count, &mut bytes, store.max_bytes, &entry)?;
        }
    }
    for entry in snapshot {
        push_entry(&mut out, &mut seen, &mut count, &mut bytes, store.max_bytes, entry)?;
    }
    if let Some(current) = current {
        for idx in &current.index {
            if let Some(entry) = current.decode_index(idx) {
                push_entry(&mut out, &mut seen, &mut count, &mut bytes, store.max_bytes, &entry)?;
            }
        }
    }
    out.flush()?;
    let mut file = out.into_inner().map_err(|e| e.into_error())?;
    file.seek(SeekFrom::Start(0))?;
    file.write_all(&make_header(count, &store.build_id))?;
    file.flush()?;
    Ok(())
}

impl Store {
    /// Opens or creates `<dir>/<build_id in hex>.ltc`. A damaged file gives an empty store; an
    /// error means that the directory is not private, and the VM runs without the cache.
    pub(crate) fn open(dir: &Path, build_id: [u8; 32], max_bytes: u64) -> io::Result<Store> {
        if !ensure_dir(dir) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "the cache directory cannot be created, is not ours, or is writable by others",
            ));
        }
        let path = dir.join(format!("{}.ltc", hex(&build_id)));
        let file = load_file(&path, &build_id, max_bytes).unwrap_or_else(|| {
            create_if_missing(&path, &build_id);
            LoadedFile::empty()
        });
        let loaded = file.index.len() as u64;
        Ok(Store {
            dir: dir.to_path_buf(),
            path,
            build_id,
            max_bytes,
            loaded,
            file,
            mem: Mutex::new(MemState::default()),
            flush_lock: Mutex::new(()),
            flushed_version: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            inserted: AtomicU64::new(0),
        })
    }

    /// Candidates for `key`: the same key can hold several entries that differ in `words`.
    pub(crate) fn lookup(&self, key: &[u8; 32], mut matches: impl FnMut(&[(u16, u32)]) -> bool) -> Option<Entry> {
        if let Some(entry) = self.file.find(key, &mut matches) {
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

    /// Buffers an entry in memory; ignores duplicates and anything over `max_bytes`.
    pub(crate) fn insert(&self, entry: Entry) {
        let Some(size) = record_size(&entry) else {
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
        let Some(used) = self.file.bytes.checked_add(new_inserted) else {
            return;
        };
        if used > self.max_bytes {
            return;
        }
        let idx = st.entries.len();
        st.entries.push(Arc::clone(&arc));
        st.by_key.entry(arc.key).or_default().push(idx);
        st.inserted_bytes = new_inserted;
        st.version = st.version.wrapping_add(1);
        drop(st);
        self.inserted.fetch_add(1, Ordering::Relaxed);
    }

    /// Writes a merged cache file at VM shutdown. Skips the write if nothing was inserted since the last flush.
    pub(crate) fn flush(&self) -> io::Result<()> {
        let _flush = lock(&self.flush_lock);
        let (snapshot, version) = {
            let st = lock(&self.mem);
            (st.entries.clone(), st.version)
        };
        if version == self.flushed_version.load(Ordering::Acquire) {
            return Ok(());
        }
        if !check_dir(&self.dir) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "cache directory is not private",
            ));
        }
        let current = load_file(&self.path, &self.build_id, self.max_bytes);
        let (tmp_path, file) = create_temp(&self.dir)?;
        match write_file(file, self, &snapshot, current.as_ref()) {
            Ok(()) => {
                if let Err(e) = fs::rename(&tmp_path, &self.path) {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(e);
                }
                self.flushed_version.store(version, Ordering::Release);
                Ok(())
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp_path);
                Err(e)
            }
        }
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
        assert_eq!(
            st.bytes,
            record_size(&e1).unwrap() + record_size(&e2).unwrap() + record_size(&e3).unwrap()
        );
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

    fn store_bytes(path: &Path) -> u64 {
        let data = fs::read(path).unwrap();
        let (_, bytes) = parse_index(&data, &data[16..48].try_into().unwrap(), u64::MAX).expect("valid index");
        bytes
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
        for len in [0usize, 1, 7, 55, 56, 57, 100, 1000] {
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
        let size1 = record_size(&e1).unwrap();

        let tiny = Store::open(&dir, bid, 1).unwrap();
        tiny.insert(e1.clone());
        assert_eq!(tiny.stats().inserted, 0);
        assert_eq!(tiny.stats().bytes, 0);
        assert!(tiny.lookup(&e1.key, |w| w == e1.words.as_slice()).is_none());
        drop(tiny);
        fs::remove_file(cache_path(&dir, &bid)).unwrap();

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
        let path = cache_path(&dir, &bid);
        let before = fs::read(&path).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        // No inserts since open: flush must not touch the directory.
        store.flush().expect("flush should skip");
        assert_eq!(before, make_header(0, &bid));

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
}
