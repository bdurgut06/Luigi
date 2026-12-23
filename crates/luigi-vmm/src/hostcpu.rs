//! Host CPU feature policy that needs more than reading one CPUID bit.

use std::io;

use luigi_mmu::proto::FEAT_PCID;
use luigi_x86::HostFeatures;

use crate::kvm::{KvmSregs, Vcpu};

/// XCR0 bits for the AVX-512 state: opmask, ZMM_Hi256 and Hi16_ZMM.
const XCR0_AVX512: u64 = (1 << 5) | (1 << 6) | (1 << 7);

/// The XCR0 value for the guest: x87/SSE/AVX as the host supports them, plus the AVX-512 state components when
/// the v4 tier is selected. Without those bits any EVEX instruction faults inside the VM.
pub fn xcr0_value(mask: u64, features: &HostFeatures) -> u64 {
    let base = mask & 0x7;
    if features.avx512 && base == 0x7 {
        base | (mask & XCR0_AVX512)
    } else {
        base
    }
}

/// Returns `true` when `LUIGI_NO_PCID` is set to a non-empty value other than `"0"`.
pub fn pcid_disabled_by_env() -> bool {
    match std::env::var_os("LUIGI_NO_PCID") {
        Some(v) => !v.is_empty() && v != "0",
        None => false,
    }
}

fn pcid_supported_inner(cpuid_pcid_bit: bool, disabled: bool) -> bool {
    cpuid_pcid_bit && !disabled
}

/// Decides whether the VM gets PCID: the CPUID bit must be set and `LUIGI_NO_PCID` must not disable it.
///
/// PCID is not implied by the x86-64 level: some x86-64-v3 and x86-64-v4 processors lack it.
pub fn pcid_supported(cpuid_pcid_bit: bool) -> bool {
    pcid_supported_inner(cpuid_pcid_bit, pcid_disabled_by_env())
}

/// CR4.PCIDE.
const CR4_PCIDE: u64 = 1 << 17;

/// Loads the initial special registers. If KVM rejects `CR4.PCIDE`, retries without PCID and clears `FEAT_PCID` in
/// `features` so the stub takes its no-PCID path.
pub fn set_initial_sregs(vcpu: &Vcpu, sregs: &mut KvmSregs, features: &mut u64) -> io::Result<()> {
    match vcpu.set_sregs(sregs) {
        Err(e) if e.raw_os_error() == Some(libc::EINVAL) && (sregs.cr4 & CR4_PCIDE) != 0 => {
            eprintln!("luigi: KVM rejected CR4.PCIDE; running VM without PCID");
            sregs.cr4 &= !CR4_PCIDE;
            *features &= !FEAT_PCID;
            vcpu.set_sregs(sregs)
        }
        r => r,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcid_supported_matrix() {
        assert!(!pcid_supported_inner(false, false));
        assert!(pcid_supported_inner(true, false));
        assert!(!pcid_supported_inner(false, true));
        assert!(!pcid_supported_inner(true, true));
    }

    #[test]
    fn xcr0_enables_avx512_only_for_v4() {
        let full = 0x7 | XCR0_AVX512;
        let v3 = HostFeatures::V3;
        assert_eq!(xcr0_value(full, &v3), 0x7);
        let v4 = HostFeatures { avx512: true, ..v3 };
        assert_eq!(xcr0_value(full, &v4), full);
        // The host CPUID must advertise the state components; missing bits stay clear.
        assert_eq!(xcr0_value(0x7 | (1 << 5), &v4), 0x7 | (1 << 5));
        // Without AVX (SSE only) we never enable the upper state.
        assert_eq!(xcr0_value(0x7, &v4), 0x7);
    }
}
