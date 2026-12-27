//! The code cache: one `memfd` mapped twice, writable at one address and executable at another, so no page is
//! ever both writable and executable.

use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};

/// `MFD_EXEC` (Linux 6.3+): ask for an executable memfd even where `vm.memfd_noexec` would refuse one.
const MFD_EXEC: libc::c_uint = 0x10;

pub struct CodeCache {
    rw: NonNull<u8>,
    rx: NonNull<u8>,
    size: usize,
    used: usize,
}

// SAFETY: the cache owns both mappings exclusively; nothing else refers to them through `CodeCache`.
unsafe impl Send for CodeCache {}

fn map(fd: &OwnedFd, size: usize, prot: libc::c_int) -> io::Result<NonNull<u8>> {
    // SAFETY: a fresh shared mapping of a file we own; no existing memory is affected.
    let p = unsafe { libc::mmap(std::ptr::null_mut(), size, prot, libc::MAP_SHARED, fd.as_raw_fd(), 0) };
    if p == libc::MAP_FAILED {
        return Err(io::Error::last_os_error());
    }
    Ok(NonNull::new(p.cast()).expect("mmap does not return null on success"))
}

impl CodeCache {
    pub fn new(size: usize) -> io::Result<CodeCache> {
        let name = c"luigi-code";
        // SAFETY: `name` is a valid C string; the flags are plain values.
        let mut fd = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC | MFD_EXEC) };
        if fd < 0 && io::Error::last_os_error().raw_os_error() == Some(libc::EINVAL) {
            // SAFETY: as above, on kernels without MFD_EXEC.
            fd = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC) };
        }
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `fd` is a freshly created descriptor that nothing else owns.
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        // SAFETY: plain syscall on our descriptor.
        if unsafe { libc::ftruncate(fd.as_raw_fd(), size as libc::off_t) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let rw = map(&fd, size, libc::PROT_READ | libc::PROT_WRITE)?;
        let rx = match map(&fd, size, libc::PROT_READ | libc::PROT_EXEC) {
            Ok(rx) => rx,
            Err(e) => {
                // SAFETY: unmapping the mapping created above, which nothing refers to yet.
                unsafe { libc::munmap(rw.as_ptr().cast(), size) };
                return Err(e);
            }
        };
        Ok(CodeCache { rw, rx, size, used: 0 })
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn used(&self) -> usize {
        self.used
    }

    /// Copies `code` in at a 16-byte boundary and returns its executable address.
    pub fn alloc(&mut self, code: &[u8]) -> Option<u64> {
        let start = self.used.next_multiple_of(16);
        let end = start.checked_add(code.len())?;
        if end > self.size {
            return None;
        }
        // SAFETY: `start..end` is inside the writable mapping and not executing yet: it lies past every
        // address handed out so far.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), self.rw.as_ptr().add(start), code.len()) };
        self.used = end;
        Some(self.rx.as_ptr() as u64 + start as u64)
    }

    /// Forgets everything allocated past `used` (which must be an earlier value of [`CodeCache::used`]).
    pub fn truncate(&mut self, used: usize) {
        assert!(used <= self.used);
        self.used = used;
    }

    /// True if `addr` is an executable address inside the allocated part of the cache.
    pub fn contains(&self, addr: u64) -> bool {
        let base = self.rx.as_ptr() as u64;
        addr >= base && addr < base + self.used as u64
    }

    /// Points the `rel32` of a `jmp` at `site` (an executable address, not crossing an 8-byte boundary) to
    /// `target`.
    pub fn patch_rel32(&mut self, site: u64, target: u64) {
        assert!(
            self.contains(site) && self.contains(site + 3) && site % 8 <= 4,
            "bad chain site {site:#x}"
        );
        let rel = i32::try_from(target as i64 - (site as i64 + 4)).expect("cache is smaller than 2 GiB");
        let off = (site - self.rx.as_ptr() as u64) as usize;
        let shift = 8 * (off % 8);
        // SAFETY: the aligned 8 bytes around the field are inside the writable mapping: the field is (checked
        // above), and the mapping is page-sized. Other threads may execute this jump, so they are written with one
        // atomic store; only the field changes, and nothing else writes this word while its code is linked.
        let word = unsafe { AtomicU64::from_ptr(self.rw.as_ptr().add(off & !7).cast()) };
        let mask = u64::from(u32::MAX) << shift;
        let new = (word.load(Ordering::Relaxed) & !mask) | u64::from(rel as u32) << shift;
        word.store(new, Ordering::Release);
    }
}

impl Drop for CodeCache {
    fn drop(&mut self) {
        // SAFETY: both mappings were created in `new` with this size and are no longer used.
        unsafe {
            libc::munmap(self.rw.as_ptr().cast(), self.size);
            libc::munmap(self.rx.as_ptr().cast(), self.size);
        }
    }
}
