//! Minimal, audited Linux x86-64 `/dev/kvm` ioctl wrapper (zero external KVM crate dependency).

use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::ptr::NonNull;

// ioctl request numbers verified against `/usr/include/linux/kvm.h` and `/usr/include/asm/kvm.h`.
const KVM_GET_API_VERSION: libc::c_ulong = 0xAE00;
const KVM_CREATE_VM: libc::c_ulong = 0xAE01;
const KVM_GET_VCPU_MMAP_SIZE: libc::c_ulong = 0xAE04;
const KVM_GET_SUPPORTED_CPUID: libc::c_ulong = 0xC008_AE05;
const KVM_CREATE_VCPU: libc::c_ulong = 0xAE41;
const KVM_SET_USER_MEMORY_REGION: libc::c_ulong = 0x4020_AE46;
const KVM_GET_DIRTY_LOG: libc::c_ulong = 0x4010_AE42;
const KVM_RUN: libc::c_ulong = 0xAE80;
const KVM_SET_REGS: libc::c_ulong = 0x4090_AE82;
const KVM_GET_SREGS: libc::c_ulong = 0x8138_AE83;
const KVM_SET_SREGS: libc::c_ulong = 0x4138_AE84;
const KVM_SET_CPUID2: libc::c_ulong = 0x4008_AE90;
const KVM_SET_XCRS: libc::c_ulong = 0x4188_AEA7;
const KVM_GET_TSC_KHZ: libc::c_ulong = 0xAEA3;
const KVM_SET_MSRS: libc::c_ulong = 0x4008_AE89;
const KVM_SET_DEVICE_ATTR: libc::c_ulong = 0x4018_AEE1;

const KVM_VCPU_TSC_CTRL: u32 = 0;
const KVM_VCPU_TSC_OFFSET: u64 = 0;

pub const KVM_API_VERSION: i32 = 12;

pub const KVM_MEM_LOG_DIRTY_PAGES: u32 = 1 << 0;
pub const KVM_MEM_READONLY: u32 = 1 << 1;

pub const KVM_EXIT_IO: u32 = 2;
pub const KVM_EXIT_HLT: u32 = 5;
pub const KVM_EXIT_SHUTDOWN: u32 = 8;
pub const KVM_EXIT_FAIL_ENTRY: u32 = 9;
pub const KVM_EXIT_INTR: u32 = 10;
pub const KVM_EXIT_INTERNAL_ERROR: u32 = 17;

pub const KVM_EXIT_IO_OUT: u8 = 1;

#[repr(C)]
struct KvmDirtyLog {
    slot: u32,
    padding: u32,
    dirty_bitmap: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KvmUserspaceMemoryRegion {
    pub slot: u32,
    pub flags: u32,
    pub guest_phys_addr: u64,
    pub memory_size: u64,
    pub userspace_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KvmRegs {
    pub rax: u64,
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub rsp: u64,
    pub rbp: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub rip: u64,
    pub rflags: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KvmSegment {
    pub base: u64,
    pub limit: u32,
    pub selector: u16,
    pub type_: u8,
    pub present: u8,
    pub dpl: u8,
    pub db: u8,
    pub s: u8,
    pub l: u8,
    pub g: u8,
    pub avl: u8,
    pub unusable: u8,
    pub padding: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KvmDtable {
    pub base: u64,
    pub limit: u16,
    pub padding: [u16; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KvmSregs {
    pub cs: KvmSegment,
    pub ds: KvmSegment,
    pub es: KvmSegment,
    pub fs: KvmSegment,
    pub gs: KvmSegment,
    pub ss: KvmSegment,
    pub tr: KvmSegment,
    pub ldt: KvmSegment,
    pub gdt: KvmDtable,
    pub idt: KvmDtable,
    pub cr0: u64,
    pub cr2: u64,
    pub cr3: u64,
    pub cr4: u64,
    pub cr8: u64,
    pub efer: u64,
    pub apic_base: u64,
    pub interrupt_bitmap: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KvmCpuidEntry2 {
    pub function: u32,
    pub index: u32,
    pub flags: u32,
    pub eax: u32,
    pub ebx: u32,
    pub ecx: u32,
    pub edx: u32,
    pub padding: [u32; 3],
}

pub const MAX_CPUID_ENTRIES: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KvmCpuid2 {
    pub nent: u32,
    pub padding: u32,
    pub entries: [KvmCpuidEntry2; MAX_CPUID_ENTRIES],
}

impl Default for KvmCpuid2 {
    fn default() -> Self {
        Self {
            nent: MAX_CPUID_ENTRIES as u32,
            padding: 0,
            entries: [KvmCpuidEntry2::default(); MAX_CPUID_ENTRIES],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KvmXcr {
    pub xcr: u32,
    pub reserved: u32,
    pub value: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KvmXcrs {
    pub nr_xcrs: u32,
    pub flags: u32,
    pub xcrs: [KvmXcr; 16],
    pub padding: [u64; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KvmDeviceAttr {
    pub flags: u32,
    pub group: u32,
    pub attr: u64,
    pub addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KvmMsrEntry {
    pub index: u32,
    pub reserved: u32,
    pub data: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct KvmMsrs {
    nmsrs: u32,
    pad: u32,
    entries: [KvmMsrEntry; 1],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KvmRunIo {
    pub direction: u8,
    pub size: u8,
    pub port: u16,
    pub count: u32,
    pub data_offset: u64,
}

const _: () = {
    assert!(std::mem::size_of::<KvmUserspaceMemoryRegion>() == 32);
    assert!(std::mem::size_of::<KvmRegs>() == 144);
    assert!(std::mem::size_of::<KvmSegment>() == 24);
    assert!(std::mem::size_of::<KvmDtable>() == 16);
    assert!(std::mem::size_of::<KvmSregs>() == 312);
    assert!(std::mem::size_of::<KvmCpuidEntry2>() == 40);
    assert!(std::mem::size_of::<KvmXcrs>() == 392);
    assert!(std::mem::size_of::<KvmDeviceAttr>() == 24);
    assert!(std::mem::size_of::<KvmMsrEntry>() == 16);
};

#[derive(Debug)]
pub enum KvmExit {
    IoOut { port: u16, data: u8 },
    IoOther { port: u16, direction: u8, size: u8 },
    Hlt,
    Shutdown,
    Intr,
    FailEntry { reason: u64 },
    InternalError { suberror: u32 },
    Other(u32),
}

pub struct Kvm {
    file: File,
}

impl Kvm {
    pub fn open() -> io::Result<Kvm> {
        let file = OpenOptions::new().read(true).write(true).open("/dev/kvm")?;
        // SAFETY: `KVM_GET_API_VERSION` takes no pointer argument.
        let ver = unsafe { libc::ioctl(file.as_raw_fd(), KVM_GET_API_VERSION, 0) };
        if ver < 0 {
            return Err(io::Error::last_os_error());
        }
        if ver != KVM_API_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("unsupported KVM API version {ver} (expected {KVM_API_VERSION})"),
            ));
        }
        Ok(Kvm { file })
    }

    pub fn get_supported_cpuid(&self) -> io::Result<KvmCpuid2> {
        let mut cpuid = KvmCpuid2::default();
        // SAFETY: `cpuid` is initialized with `nent = MAX_CPUID_ENTRIES` and owned exclusively.
        let r = unsafe { libc::ioctl(self.file.as_raw_fd(), KVM_GET_SUPPORTED_CPUID, &mut cpuid) };
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(cpuid)
    }

    pub fn get_vcpu_mmap_size(&self) -> io::Result<usize> {
        // SAFETY: `KVM_GET_VCPU_MMAP_SIZE` takes no pointer argument.
        let sz = unsafe { libc::ioctl(self.file.as_raw_fd(), KVM_GET_VCPU_MMAP_SIZE, 0) };
        if sz < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(sz as usize)
    }

    pub fn create_vm(&self) -> io::Result<Vm> {
        // SAFETY: `KVM_CREATE_VM` with machine type 0 creates a standard x86 VM.
        let fd = unsafe { libc::ioctl(self.file.as_raw_fd(), KVM_CREATE_VM, 0) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `fd` is a freshly returned descriptor owned exclusively by `Vm`.
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        let mmap_size = self.get_vcpu_mmap_size()?;
        Ok(Vm { fd, mmap_size })
    }
}

pub struct Vm {
    fd: OwnedFd,
    mmap_size: usize,
}

impl Vm {
    /// Registers a host memory region as a KVM memslot.
    ///
    /// # Safety
    /// `userspace_addr` must remain valid and mapped for `memory_size` bytes until the slot is replaced or the
    /// `Vm` is dropped.
    pub unsafe fn set_user_memory_region(&self, region: &KvmUserspaceMemoryRegion) -> io::Result<()> {
        // SAFETY: caller guarantees the backing memory outlives the VM slot.
        let r = unsafe { libc::ioctl(self.fd.as_raw_fd(), KVM_SET_USER_MEMORY_REGION, region) };
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// Fetches and clears the dirty bitmap of `slot`, which holds `pages` 4 KiB pages.
    pub fn get_dirty_log(&self, slot: u32, pages: u64, bitmap: &mut [u64]) -> io::Result<()> {
        if (bitmap.len() as u64) < pages.div_ceil(64) {
            return Err(io::Error::from_raw_os_error(libc::EINVAL));
        }
        let log = KvmDirtyLog {
            slot,
            padding: 0,
            dirty_bitmap: bitmap.as_mut_ptr() as u64,
        };
        // SAFETY: `bitmap` is writable and holds one bit for every page of the slot (checked above).
        let r = unsafe { libc::ioctl(self.fd.as_raw_fd(), KVM_GET_DIRTY_LOG, &log) };
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    pub fn create_vcpu(&self, id: u32) -> io::Result<Vcpu> {
        // SAFETY: `KVM_CREATE_VCPU` takes the vCPU index directly.
        let fd = unsafe { libc::ioctl(self.fd.as_raw_fd(), KVM_CREATE_VCPU, id as libc::c_ulong) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `fd` is a freshly created vCPU fd owned exclusively by `Vcpu`.
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        // SAFETY: maps the kernel `kvm_run` shared page for this vCPU.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                self.mmap_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Vcpu {
            fd,
            run: NonNull::new(p.cast()).expect("mmap does not return null"),
            mmap_size: self.mmap_size,
        })
    }
}

pub struct Vcpu {
    fd: OwnedFd,
    run: NonNull<u8>,
    mmap_size: usize,
}

// SAFETY: a `Vcpu` owns its fd and `kvm_run` mapping exclusively.
unsafe impl Send for Vcpu {}

impl Vcpu {
    pub fn set_cpuid2(&self, cpuid: &KvmCpuid2) -> io::Result<()> {
        // SAFETY: `cpuid` is a valid initialized `KvmCpuid2` struct.
        let r = unsafe { libc::ioctl(self.fd.as_raw_fd(), KVM_SET_CPUID2, cpuid) };
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    pub fn set_xcrs(&self, xcrs: &KvmXcrs) -> io::Result<()> {
        // SAFETY: `xcrs` is a valid initialized `KvmXcrs` struct.
        let r = unsafe { libc::ioctl(self.fd.as_raw_fd(), KVM_SET_XCRS, xcrs) };
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    pub fn get_tsc_khz(&self) -> io::Result<u64> {
        // SAFETY: `KVM_GET_TSC_KHZ` takes no pointer argument.
        let khz = unsafe { libc::ioctl(self.fd.as_raw_fd(), KVM_GET_TSC_KHZ, 0) };
        if khz < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(khz as u64)
    }

    /// Sets the vCPU TSC offset control to 0 via `KVM_SET_DEVICE_ATTR`.
    pub fn set_tsc_offset_zero(&self) -> io::Result<()> {
        let offset: u64 = 0;
        let attr = KvmDeviceAttr {
            flags: 0,
            group: KVM_VCPU_TSC_CTRL,
            attr: KVM_VCPU_TSC_OFFSET,
            addr: &offset as *const u64 as u64,
        };
        // SAFETY: `attr.addr` points to a live `u64` for the duration of the ioctl.
        let r = unsafe { libc::ioctl(self.fd.as_raw_fd(), KVM_SET_DEVICE_ATTR, &attr) };
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// Writes a single MSR via `KVM_SET_MSRS`.
    pub fn set_msr(&self, index: u32, data: u64) -> io::Result<()> {
        let msrs = KvmMsrs {
            nmsrs: 1,
            pad: 0,
            entries: [KvmMsrEntry {
                index,
                reserved: 0,
                data,
            }],
        };
        // SAFETY: `msrs` has `nmsrs = 1` and a valid writable entry for the ioctl.
        let r = unsafe { libc::ioctl(self.fd.as_raw_fd(), KVM_SET_MSRS, &msrs) };
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        if r != 1 {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("KVM_SET_MSRS set {r} of 1 MSRs"),
            ));
        }
        Ok(())
    }

    pub fn get_sregs(&self) -> io::Result<KvmSregs> {
        let mut sregs = KvmSregs::default();
        // SAFETY: `sregs` is valid writable storage for `KVM_GET_SREGS`.
        let r = unsafe { libc::ioctl(self.fd.as_raw_fd(), KVM_GET_SREGS, &mut sregs) };
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(sregs)
    }

    pub fn set_sregs(&self, sregs: &KvmSregs) -> io::Result<()> {
        // SAFETY: `sregs` is valid initialized storage for `KVM_SET_SREGS`.
        let r = unsafe { libc::ioctl(self.fd.as_raw_fd(), KVM_SET_SREGS, sregs) };
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    pub fn set_regs(&self, regs: &KvmRegs) -> io::Result<()> {
        // SAFETY: `regs` is valid initialized storage for `KVM_SET_REGS`.
        let r = unsafe { libc::ioctl(self.fd.as_raw_fd(), KVM_SET_REGS, regs) };
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    pub fn run(&self) -> io::Result<KvmExit> {
        // SAFETY: `KVM_RUN` executes the vCPU until a VM exit, updating `self.run`.
        let r = unsafe { libc::ioctl(self.fd.as_raw_fd(), KVM_RUN, 0) };
        if r < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                return Ok(KvmExit::Intr);
            }
            return Err(err);
        }
        let base = self.run.as_ptr();
        // SAFETY: `kvm_run` offsets `exit_reason` (8) and union `io` (32) are ABI-guaranteed.
        let exit_reason = unsafe { base.add(8).cast::<u32>().read() };
        Ok(match exit_reason {
            KVM_EXIT_IO => {
                // SAFETY: `exit_reason == KVM_EXIT_IO` guarantees `run.io` is active.
                let io = unsafe { base.add(32).cast::<KvmRunIo>().read() };
                if io.direction == KVM_EXIT_IO_OUT && io.size == 1 && io.count >= 1 {
                    // SAFETY: kernel sets `data_offset` within `mmap_size`.
                    let data = unsafe { base.add(io.data_offset as usize).read() };
                    KvmExit::IoOut { port: io.port, data }
                } else {
                    KvmExit::IoOther {
                        port: io.port,
                        direction: io.direction,
                        size: io.size,
                    }
                }
            }
            KVM_EXIT_HLT => KvmExit::Hlt,
            KVM_EXIT_SHUTDOWN => KvmExit::Shutdown,
            KVM_EXIT_INTR => KvmExit::Intr,
            KVM_EXIT_FAIL_ENTRY => {
                // SAFETY: `exit_reason == KVM_EXIT_FAIL_ENTRY` guarantees `hardware_entry_failure_reason` at offset 32.
                let reason = unsafe { base.add(32).cast::<u64>().read() };
                KvmExit::FailEntry { reason }
            }
            KVM_EXIT_INTERNAL_ERROR => {
                // SAFETY: `exit_reason == KVM_EXIT_INTERNAL_ERROR` guarantees `suberror` at offset 32.
                let suberror = unsafe { base.add(32).cast::<u32>().read() };
                KvmExit::InternalError { suberror }
            }
            other => KvmExit::Other(other),
        })
    }
}

impl Drop for Vcpu {
    fn drop(&mut self) {
        // SAFETY: unmaps the `kvm_run` page created in `Vm::create_vcpu`.
        unsafe { libc::munmap(self.run.as_ptr().cast(), self.mmap_size) };
    }
}
