//! In-VM stub: runs at x86 ring 0 inside the KVM VM and handles exceptions, EL transitions, shadow page-table fill,
//! slow-path accesses, block lookup and exits to the host. It contains no translator.
//!
//! Built for `x86_64-unknown-none` by `cargo xtask build`.

#![no_std]
#![no_main]

// Linked now so that CI proves the shared crates stay `no_std`.
use luigi_helpers as _;
use luigi_mmu as _;

use core::panic::PanicInfo;

/// Entry point. `luigi-vmm` will jump here in long mode (roadmap M3).
#[unsafe(no_mangle)]
pub extern "C" fn _start() -> ! {
    halt()
}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    halt()
}

fn halt() -> ! {
    loop {
        // SAFETY: `hlt` only stops the vCPU until the next interrupt; it touches no memory or registers.
        unsafe { core::arch::asm!("hlt", options(nomem, nostack, preserves_flags)) };
    }
}
