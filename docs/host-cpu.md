# Host CPU support

## 1. Baseline: x86-64-v3 (required)

Luigi refuses to start on hosts below **x86-64-v3** (Intel Haswell / AMD Zen 1 and newer) and reports which
feature is missing.

| Feature | Used for |
|---|---|
| AVX2 | 128/256-bit AdvSIMD lowering with VEX 3-operand forms |
| FMA3 | `FMADD`, `FMSUB`, `FMLA`, … map 1:1 (fused, bit-exact rounding) |
| BMI1 (`andn`, `bextr`, `blsr`, `tzcnt`) | `BIC`, `UBFX`, `CTZ`-like sequences |
| BMI2 (`shlx/shrx/sarx/rorx`, `bzhi`) | Flag-free shifts (keeps fused EFLAGS alive), TBI masking, `UBFX` |
| LZCNT | `CLZ` (1 instruction) |
| MOVBE | Byte-reversing loads and stores (`REV` + `LDR`) |
| F16C | Half-precision conversions (`FCVT` h↔s) |
| POPCNT | `CNT` scalar paths |
| CMPXCHG16B | `LDXP/STXP`, `CASP` |
| FSGSBASE (not formally in v3, present on every v3 CPU) | `wrgsbase` for the per-view address relocation on EL switches |
| PCID, INVPCID (optional, see below) | No-flush CR3 switches per arm64 ASID and per view |
| SMEP | EL0 code-cache pages can never execute in ring 0 |

**5-level paging (LA57) is deliberately not used** (ADR-009). Luigi works with 4-level paging on every supported
host. See [memory §2–3](memory-and-mmu.md#2-the-address-space-problem-no-la57).

Plus the **virtualization** requirement: VT-x with EPT or AMD-V with NPT, and `/dev/kvm` access.

PCID is optional (`luigi-vmm/src/hostcpu.rs`): Luigi uses it only when CPUID reports it, because some v3 and v4
processors lack it. Without PCID, Luigi keeps its static window entries in the TLB with global pages (`CR4.PGE`) and
skips redundant `CR3` reloads. Set `LUIGI_NO_PCID=1` to force the no-PCID path for A/B benchmarking.

Note: `PDEP`/`PEXT` are avoided on AMD Zen 1/2 (microcoded, slow). The backend checks the CPU vendor and family.

## 2. Optimization tier: x86-64-v4 (AVX-512)

Selected automatically when the host supports AVX-512 F/BW/CD/DQ/VL and AVX-512 is not penalized (no heavy
frequency drop; Zen 4+, Ice Lake+, Sapphire Rapids).

| Gain | How |
|---|---|
| **All 32 arm64 V registers in host registers** | `xmm0–xmm31` (EVEX) let the allocator pin V0–V31, removing spills in SIMD-heavy loops |
| Bit-select ops (`BSL`, `BIT`, `BIF`, `EOR3`, `BCAX`) | One `vpternlogq` each |
| IEEE `FMIN`/`FMAX`/`FMINNM`/`FMAXNM` | `vrangeps/pd` instead of compare+blend fixups |
| NaN / special-value fixups | `vfixupimm`, `vfpclass` |
| Lane predication & narrowing (`XTN`, `SQXTN`, `UQXTN`) | Masked ops, `vpmov[s,us]*` saturating narrows |
| Opmask registers `k0–k7` | Compare results without consuming vector registers |
| Wider unrolled helpers | 512-bit `memcpy`/`DC ZVA`/checksum helpers |

AVX-512 use inside the VM needs the stub to enable the matching XCR0 state (opmask, ZMM) and the VM's CPUID to
pass the host features through. `luigi-vmm` sets both up.

## 3. Optional extensions (detected individually)

| Extension | Used for |
|---|---|
| AES-NI, PCLMULQDQ | `AESE/AESD/AESMC/AESIMC` (with key-order adaptation), `PMULL/PMULL2`, `CRC32` |
| VAES, VPCLMULQDQ | Wider crypto helpers on v4 |
| SHA-NI | `SHA1*`, `SHA256*` (not part of any x86-64 level) |
| GFNI | `RBIT` (bit reversal per byte via `gf2p8affineqb`) and some AdvSIMD bit ops |
| AVX-512 VBMI / VBMI2 | `TBL`/`TBX` via `vpermb`/`vpermt2b`, compress/expand |
| AVX-512 FP16 | Native half-precision arithmetic (FEAT_FP16) |

## 4. Tier selection

```
startup:
  cpuid → HostFeatures { level: V3 | V4, ext: bitflags }
  if level < V3 → error
  backend = IselRules::for(level, ext)    // immutable for the VM's lifetime
```

- All translated code in a VM uses one tier (no mixing). This simplifies the code cache and register conventions.
- Override for testing: `LUIGI_HOST_TIER=v3` forces the baseline on v4 hosts. CI runs the full test suite on both
  tiers (v4 tier also under Intel SDE if no AVX-512 hardware is available).
- Every v4/extension lowering must have a v3 equivalent tested for **bit-identical** results.
