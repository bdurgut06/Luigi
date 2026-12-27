# Host CPU support

## 1. Baseline: x86-64-v3 (required)

Luigi refuses to create a VM on hosts below **x86-64-v3** (Intel Haswell / AMD Zen 1 and newer) and reports which
features are missing (`HostFeatures::detect_checked` in `luigi-x86`). Translated code uses the features below without
asking again.

| Feature | Used for |
|---|---|
| AVX2 | 128/256-bit AdvSIMD lowering with VEX 3-operand forms |
| FMA3 | `FMADD`, `FMSUB`, `FMLA`, … map 1:1 (fused, bit-exact rounding) |
| BMI1 (`andn`, `tzcnt`) | `BIC`, counting trailing zeros |
| BMI2 (`shlx/shrx/sarx/rorx`, `pext/pdep`) | Flag-free shifts (keeps fused EFLAGS alive); converting saved flags to and from NZCV |
| LZCNT | `CLZ` (1 instruction) |
| MOVBE, F16C | Required as part of v3, but not used yet |
| POPCNT | `CNT` scalar paths |
| CMPXCHG16B | `LDXP/STXP`, `CASP` |
| FSGSBASE (not part of v3, but also required) | `wrgsbase` for the per-view address relocation on EL switches |
| PCID, INVPCID (optional, see below) | No-flush CR3 switches per arm64 ASID and per view |
| SMEP (used if present) | EL0 code-cache pages can never execute in ring 0 |

**5-level paging (LA57) is deliberately not used** (ADR-009). Luigi works with 4-level paging on every supported
host. See [memory §2–3](memory-and-mmu.md#2-the-address-space-problem-no-la57).

Plus the **virtualization** requirement: VT-x with EPT or AMD-V with NPT, and `/dev/kvm` access.

PCID is optional (`luigi-vmm/src/hostcpu.rs`): Luigi uses it only when CPUID reports it, because some v3 and v4
processors lack it. Without PCID, Luigi keeps its static window entries in the TLB with global pages (`CR4.PGE`) and
skips redundant `CR3` reloads. Set `LUIGI_NO_PCID=1` to force the no-PCID path for A/B benchmarking.

`PEXT` and `PDEP` are slow microcode on AMD before Zen 3, and on Hygon. There (CPU vendor and family,
`HostFeatures::fast_pext`) the backend uses a multiplication and a mask instead. This was tested for correct results,
but its speed was never measured on such a CPU.

## 2. Optimization tier: x86-64-v4 (AVX-512)

Selected automatically when the host supports AVX-512 F/BW/CD/DQ/VL with its XCR0 state. The v4 tier adds
EVEX.128 encodings only for operations that have no VEX.128 form. Vector registers stay at 16 on every tier
(`xmm0`–`xmm15`; `xmm0` is scratch and the implicit `sha256rnds2` operand, the cache holds guest V registers in
`xmm1`–`xmm15`), so FP cold stubs keep saving 16 registers.

| EVEX-only lowering (v4) | How |
|---|---|
| Bit-select patterns (`BSL`, `BIT`, `BIF`, `BIC`, `ORN`) | one `vpternlogq` (or legacy/VEX sequence on v3) |
| Integer compares into masks | `vpcmp`/`vptestm` + `vpmovm2*` (VEX compares on v3) |
| `ABS` on 64-bit lanes | `vpabsq` (VEX sign-mask sequence on v3) |
| 64-bit arithmetic shift and 64-bit `SSHL`/`USHL` | `vpsraq`, `vpsllvq`/`vpsrlvq`/`vpsravq` (AVX2 sequence or helper on v3) |
| Byte/word variable shifts | `vpsllvw`/`vpsrlvw`/`vpsravw` with `vpcmp` counts |
| SHA-1 lane rotate | `vprold` |
| Two-register `TBL`/`TBX` (AVX-512 VBMI) | `vpermi2b` with a valid-index mask |
| `CNT` (AVX-512 BITALG) | `vpopcntb` (nibble `pshufb` lookup otherwise) |

Every other inline vector operation uses VEX.128 three-operand encodings when AVX2 is present (both v3 and v4),
and legacy SSE encodings when it is not. AVX-512 use inside the VM needs the stub to enable XCR0 bits 5–7
(opmask, ZMM_Hi256, Hi16_ZMM) and the VM's CPUID to pass the host features through; `luigi-vmm` sets both up.
Without those XCR0 bits any EVEX instruction faults inside the VM.

## 3. Optional extensions (detected individually)

| Extension | Used for |
|---|---|
| AES-NI, PCLMULQDQ | `AESE/AESD/AESMC/AESIMC` (with key-order adaptation, legacy SSE), `PMULL/PMULL2` (legacy `pclmulqdq`), `CRC32` |
| SHA-NI | `SHA1*`, `SHA256*` (not part of any x86-64 level) |
| AVX-512 VBMI | Two-register `TBL`/`TBX` via `vpermi2b` on v4 |
| AVX-512 BITALG | `CNT` via `vpopcntb` on v4 |
| VAES, VPCLMULQDQ, GFNI | Detected in `HostFeatures`; no inline lowering uses them yet |
| AVX-512 FP16 | Not used (half-precision still goes through helpers) |

## 4. Tier selection

```
startup:
  cpuid/xgetbv → HostFeatures { avx2, fast_pext, avx512, gfni, vaes, vpclmulqdq, avx512_vbmi, avx512_bitalg, aes, pclmulqdq, sha }
  if level < V3 → error
  backend uses one tier for the VM's lifetime
```

- All translated code in a VM uses one tier (no mixing). This simplifies the code cache and register conventions.
- `LUIGI_HOST_TIER` is read once: `v3` forces the baseline on v4 hosts, `v4` requires AVX-512 F/BW/DQ/VL/CD; a v4
  request on a host without them is reported as a VM-creation error. Unset selects the best the host supports.
- Tests run v3 and, when the host supports it, v4 in the same test process by passing the tier explicitly.
- Every v4/extension lowering must have a v3 equivalent tested for **bit-identical** results.
