//! Host CPU feature policy that needs more than reading one CPUID bit.

use std::io;

use luigi_mmu::proto::FEAT_PCID;

use crate::kvm::{KvmCpuid2, KvmSregs, Vcpu};

/// CPUID.1:ECX bit for PCID.
const CPUID1_ECX_PCID: u32 = 1 << 17;

/// True if the host CPU is x86-64-v4: AVX-512 F, BW, CD, DQ and VL on top of the x86-64-v3 set.
pub fn host_is_x86_64_v4() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("lzcnt")
        && std::arch::is_x86_feature_detected!("movbe")
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512cd")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("avx512vl")
}

/// Decides whether the VM gets PCID.
///
/// Every x86-64-v4 CPU has PCID, but some firmware hides the CPUID bit (for example HP firmware on Zen 4 reports
/// PCID = 0 with INVPCID = 1), so on a v4 host PCID is assumed. On a v3-only host the bit is trusted, because some v3
/// processors really lack PCID.
pub fn pcid_supported(cpuid_pcid_bit: bool) -> bool {
    cpuid_pcid_bit || host_is_x86_64_v4()
}

/// Sets CPUID.1:ECX.PCID in the CPUID table given to the vCPU, so KVM accepts CR4.PCIDE.
pub fn advertise_pcid(cpuid: &mut KvmCpuid2) {
    for entry in &mut cpuid.entries[..cpuid.nent as usize] {
        if entry.function == 1 && entry.index == 0 {
            entry.ecx |= CPUID1_ECX_PCID;
        }
    }
}

/// CR4.PCIDE.
const CR4_PCIDE: u64 = 1 << 17;

/// Loads the initial special registers. If KVM rejects CR4.PCIDE (it derives the allowed CR4 bits from the PCID bit
/// the host kernel saw, which firmware can hide even on an x86-64-v4 CPU), retries without PCID and clears
/// `FEAT_PCID` in `features` so the stub takes its no-PCID path.
pub fn set_initial_sregs(vcpu: &Vcpu, sregs: &mut KvmSregs, features: &mut u64) -> io::Result<()> {
    match vcpu.set_sregs(sregs) {
        Err(e) if e.raw_os_error() == Some(libc::EINVAL) && (sregs.cr4 & CR4_PCIDE) != 0 => {
            eprintln!(
                "luigi: KVM rejected CR4.PCIDE although PCID was assumed (x86-64-v4 host); the host kernel does not \
                 see PCID in CPUID, so running without PCID"
            );
            sregs.cr4 &= !CR4_PCIDE;
            *features &= !FEAT_PCID;
            vcpu.set_sregs(sregs)
        }
        r => r,
    }
}
