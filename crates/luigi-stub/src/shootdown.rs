//! Cross-vCPU invalidation rings (`docs/smp.md` §3).

use core::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use luigi_mmu::proto::{MAX_VCPUS, SHOOTDOWN_ASID, SHOOTDOWN_CODE, SHOOTDOWN_VA, VcpuPrivState};
use luigi_mmu::views::CTX_ALIAS_VA_BASE;

use crate::arch;
use crate::shadow;
use crate::{CTX_DSB_WAIT, CTX_PENDING, shared};

/// `posted` values of every ring that `wait` must see completed. Private to this vCPU's stub copy.
static mut WAIT_POSTED: [u64; MAX_VCPUS * MAX_VCPUS] = [0; MAX_VCPUS * MAX_VCPUS];

/// `SharedState::code_drops` when this vCPU last asked. Private to this vCPU's stub copy.
static SEEN_CODE_DROPS: AtomicU64 = AtomicU64::new(0);

/// Whether the host dropped translations since the last call, for any vCPU.
pub fn code_dropped() -> bool {
    let drops = shared().code_drops.load(Ordering::Acquire);
    SEEN_CODE_DROPS.swap(drops, Ordering::Relaxed) != drops
}

fn set_in_guest(ps: &VcpuPrivState, value: u32) {
    let shared = shared();
    if shared.nr_vcpus.load(Ordering::Acquire) <= 1 {
        return;
    }
    let idx = ps.vcpu_index as usize;
    if idx < MAX_VCPUS {
        shared.vcpus[idx].in_guest.store(value, Ordering::SeqCst);
    }
}

/// Marks this vCPU as running in the VM. Other vCPUs set its `pending` flag when they post to it.
pub(crate) fn enter_guest(ps: &VcpuPrivState) {
    set_in_guest(ps, 1);
}

/// Marks this vCPU as being in the host. Other vCPUs count it as acked while it is here.
pub(crate) fn leave_guest(ps: &VcpuPrivState) {
    set_in_guest(ps, 0);
}

/// Sets `ctx::DSB_WAIT = 1`, so that the next `DSB` runs the dispatcher and waits.
pub(crate) fn require_dsb_wait(ps: &VcpuPrivState) {
    let addr = ps.ctx_va + CTX_DSB_WAIT;
    // SAFETY: `ctx_va` points to the mapped `VcpuContext`, and byte 269 is `ctx::DSB_WAIT`.
    unsafe { AtomicU8::from_ptr(addr as *mut u8).store(1, Ordering::Release) };
}

/// Posts an invalidation to every other vCPU.
pub fn post(ps: &VcpuPrivState, kind: u64, arg: u64) {
    let shared = shared();
    let nr = (shared.nr_vcpus.load(Ordering::Acquire) as usize).min(MAX_VCPUS);
    if nr <= 1 {
        return;
    }
    let src = ps.vcpu_index as usize;
    if src >= MAX_VCPUS {
        return;
    }
    for target in 0..nr {
        if target == src {
            continue;
        }
        let vcpu = &shared.vcpus[target];
        shared.rings[target][src].push(kind, arg);
        vcpu.sources.fetch_or(1u64 << src, Ordering::SeqCst);
        if vcpu.in_guest.load(Ordering::SeqCst) != 0 {
            let addr = CTX_ALIAS_VA_BASE + 4096 * target as u64 + CTX_PENDING;
            // SAFETY: the alias maps the target's context page in this vCPU's page tables.
            unsafe { AtomicU8::from_ptr(addr as *mut u8).store(1, Ordering::SeqCst) };
        }
    }
    require_dsb_wait(ps);
}

fn apply(ps: &mut VcpuPrivState, kind: u64, arg: u64) {
    // SAFETY: the shadow state is private to this vCPU and the stub runs with interrupts disabled (`IF = 0`).
    let shadow = unsafe { shadow::get() };
    match kind {
        SHOOTDOWN_VA => shadow.flush_va(ps, arg),
        SHOOTDOWN_ASID => {
            shadow.leave_user_space(ps);
            shadow.flush_asid(arg as u8);
        }
        SHOOTDOWN_CODE => shadow.flush_code(),
        _ => shadow.flush_everything(ps),
    }
}

/// Drains the rings of this vCPU. Returns true if it processed anything, so callers drop cached host addresses.
pub fn service(ps: &mut VcpuPrivState) -> bool {
    let shared = shared();
    let nr = (shared.nr_vcpus.load(Ordering::Acquire) as usize).min(MAX_VCPUS);
    if nr <= 1 {
        return false;
    }
    let target = ps.vcpu_index as usize;
    if target >= MAX_VCPUS {
        return false;
    }
    let mut bits = shared.vcpus[target].sources.swap(0, Ordering::SeqCst);
    if bits == 0 {
        return false;
    }
    let mut did = false;
    while bits != 0 {
        let src = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        if src >= nr {
            continue;
        }
        let ring = &shared.rings[target][src];
        let flush = ring.take(&mut |kind, arg| apply(ps, kind, arg));
        if flush {
            // SAFETY: the shadow state is private to this vCPU and the stub runs with interrupts disabled (`IF = 0`).
            unsafe { shadow::get() }.flush_everything(ps);
        }
        did = true;
    }
    did
}

/// Waits until every other vCPU has handled the invalidation rings as they were when the `DSB` started, while
/// servicing this vCPU's own rings so that two waiting vCPUs cannot deadlock. Returns true if it serviced anything.
pub fn wait(ps: &mut VcpuPrivState) -> bool {
    let shared = shared();
    let nr = (shared.nr_vcpus.load(Ordering::Acquire) as usize).min(MAX_VCPUS);
    if nr <= 1 {
        return false;
    }
    let me = ps.vcpu_index as usize;
    // SAFETY: the snapshot belongs to this vCPU's private stub image and is only used here with interrupts off.
    let snapshot = unsafe { &mut *core::ptr::addr_of_mut!(WAIT_POSTED) };
    for target in 0..nr {
        for source in 0..nr {
            snapshot[target * MAX_VCPUS + source] = shared.rings[target][source].posted.load(Ordering::Acquire);
        }
    }
    let mut did = false;
    loop {
        if service(ps) {
            did = true;
        }
        let mut acked = true;
        for target in 0..nr {
            if target == me {
                continue;
            }
            if shared.vcpus[target].in_guest.load(Ordering::SeqCst) == 0 {
                continue;
            }
            for source in 0..nr {
                let need = snapshot[target * MAX_VCPUS + source];
                if shared.rings[target][source].done.load(Ordering::Acquire) < need {
                    acked = false;
                    break;
                }
            }
            if !acked {
                break;
            }
        }
        if acked {
            return did;
        }
        arch::pause();
    }
}
