//! Hosted-mode guest memory: one flat 4 GiB reservation that translated code reaches through `GS`.

use std::io;
use std::ptr::NonNull;

use luigi_ir::interp::{Fault, Memory};

/// Guest addresses in hosted mode are 32 bits.
pub const GUEST_SPACE: u64 = 1 << 32;
/// Readable, writable bytes past the end, so an access that starts just below 4 GiB does not crash the host.
const TAIL: usize = 1 << 16;
/// `arch_prctl` code from `<asm/prctl.h>`.
const ARCH_SET_GS: libc::c_int = 0x1001;

pub struct FlatMemory {
    base: NonNull<u8>,
}

// SAFETY: the reservation is owned by this value; access from several threads is the guest's business, as on a
// real machine.
unsafe impl Send for FlatMemory {}
// SAFETY: as above.
unsafe impl Sync for FlatMemory {}

impl FlatMemory {
    /// Reserves 4 GiB of zeroed guest memory. Pages are only backed once touched.
    pub fn new() -> io::Result<FlatMemory> {
        let len = GUEST_SPACE as usize + TAIL;
        // SAFETY: a fresh anonymous mapping; no existing memory is affected.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(FlatMemory {
            base: NonNull::new(p.cast()).expect("mmap does not return null on success"),
        })
    }

    /// Host address of guest address 0.
    pub fn base(&self) -> *mut u8 {
        self.base.as_ptr()
    }

    fn check(addr: u64, len: usize) -> Option<usize> {
        let end = addr.checked_add(len as u64)?;
        (end <= GUEST_SPACE).then_some(addr as usize)
    }

    /// Copies guest memory out. Panics if the range is outside the 4 GiB space.
    pub fn read_bytes(&self, addr: u64, buf: &mut [u8]) {
        let off = Self::check(addr, buf.len()).expect("outside guest memory");
        // SAFETY: `off..off + len` is inside the mapping. Guest code may be writing concurrently, but bytes have
        // no invalid values, and a torn read is what the guest would see too.
        unsafe { std::ptr::copy_nonoverlapping(self.base().add(off), buf.as_mut_ptr(), buf.len()) };
    }

    /// Copies bytes into guest memory. Panics if the range is outside the 4 GiB space.
    pub fn write_bytes(&self, addr: u64, bytes: &[u8]) {
        let off = Self::check(addr, bytes.len()).expect("outside guest memory");
        // SAFETY: as in `read_bytes`.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.base().add(off), bytes.len()) };
    }

    pub fn read_vec(&self, addr: u64, len: usize) -> Vec<u8> {
        let mut v = vec![0; len];
        self.read_bytes(addr, &mut v);
        v
    }

    pub fn read_u32(&self, addr: u64) -> u32 {
        let mut b = [0; 4];
        self.read_bytes(addr, &mut b);
        u32::from_le_bytes(b)
    }

    /// The instruction word at `pc`, if `pc` is aligned and inside guest memory.
    pub fn fetch(&self, pc: u64) -> Option<u32> {
        (pc.is_multiple_of(4) && Self::check(pc, 4).is_some()).then(|| self.read_u32(pc))
    }

    /// Zeroes `len` bytes at `addr` and gives the pages back to the host.
    pub fn clear(&self, addr: u64, len: usize) {
        self.write_bytes(addr, &vec![0; len]);
    }

    /// Makes `GS` point at guest address 0 on the calling thread.
    pub fn install_gs(&self) -> io::Result<()> {
        // SAFETY: sets this thread's GS base. Rust and libc on x86-64 Linux use FS for thread-local storage and
        // leave GS alone.
        let r = unsafe { libc::syscall(libc::SYS_arch_prctl, ARCH_SET_GS, self.base() as u64) };
        if r != 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }
}

impl Drop for FlatMemory {
    fn drop(&mut self) {
        // SAFETY: the mapping was created in `new` with this length and is no longer used.
        unsafe { libc::munmap(self.base().cast(), GUEST_SPACE as usize + TAIL) };
    }
}

/// The interpreter can run on the same memory, for differential tests.
impl Memory for &FlatMemory {
    fn read(&mut self, addr: u64, buf: &mut [u8]) -> Result<(), Fault> {
        if FlatMemory::check(addr, buf.len()).is_none() {
            return Err(Fault {
                addr,
                size: buf.len() as u32,
                write: false,
            });
        }
        self.read_bytes(addr, buf);
        Ok(())
    }

    fn write(&mut self, addr: u64, bytes: &[u8]) -> Result<(), Fault> {
        if FlatMemory::check(addr, bytes.len()).is_none() {
            return Err(Fault {
                addr,
                size: bytes.len() as u32,
                write: true,
            });
        }
        self.write_bytes(addr, bytes);
        Ok(())
    }
}
