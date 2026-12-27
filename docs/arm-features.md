# Arm architecture features

What Luigi aims for, what it has, and how the tests tell. The order of the work is in the [roadmap](roadmap.md):
**complete ARMv8.0-A first, then the performance targets, then ARMv8.2-A.**

## 1. Rules

- **ARMv8.0-A is complete** when the lists of [known gaps](#3-known-gaps) have no entry for an ARMv8.0-A test.
- **ARMv8.2-A** means every feature marked "yes" in the tables for ARMv8.1-A and ARMv8.2-A. The optional ones follow, one
  at a time. EL2, AArch32 and SVE stay out of scope.
- **The ID registers decide.** A feature that is advertised must pass all its tests. One that is not advertised must be
  UNDEFINED, because software may try an instruction instead of reading the ID register.

`crates/luigi-testvec/src/arch.rs` holds this list as code. It reads the values of the ID registers that guests see. To add
a feature, implement it and change its ID register field; its tests count from then on.

## 2. Features

"Advertised" means that the ID registers tell guests about it. "Optional" is optional for that version; some of these
become mandatory later. The tables are generated, and a unit test compares them with the code.

### ARMv8.0-A

| Feature | Needed | Luigi | Adds |
|---|---|---|---|
| Base A64 | yes | yes | Integer, branch, load/store, exclusive and system instructions |
| FEAT_FP | yes | advertised | Scalar floating point |
| FEAT_AdvSIMD | yes | advertised | Advanced SIMD |
| FEAT_CRC32 | optional | advertised | CRC32 and CRC32C; mandatory from ARMv8.1 |
| FEAT_AES | optional | advertised | AESE, AESD, AESMC, AESIMC |
| FEAT_PMULL | optional | advertised | 64-bit PMULL and PMULL2 |
| FEAT_SHA1 | optional | advertised | SHA-1 |
| FEAT_SHA256 | optional | advertised | SHA-256 |
| FEAT_PMUv3 | optional | no | Performance monitors |
| FEAT_ASID16 | optional | no | 16-bit ASIDs |
| FEAT_TGran4K | optional | advertised | 4 KiB translation granule |
| FEAT_TGran16K | optional | no | 16 KiB translation granule |
| FEAT_TGran64K | optional | no | 64 KiB translation granule |
| FEAT_CSV2 | optional | no | Branch targets of one context do not steer another |
| FEAT_CSV3 | optional | advertised | Speculative loads after a fault do not leak |
| FEAT_SSBS | optional | no | PSTATE.SSBS |
| FEAT_SB | optional | no | Speculation barrier |
| FEAT_SPECRES | optional | no | CFP, DVP and CPP RCTX |

### ARMv8.1-A

| Feature | Needed | Luigi | Adds |
|---|---|---|---|
| FEAT_LSE | yes | advertised | Atomic read-modify-write instructions |
| FEAT_RDM | yes | no | SQRDMLAH and SQRDMLSH |
| FEAT_LOR | yes | no | LDLAR, STLLR and the LOR registers |
| FEAT_PAN | yes | advertised | PSTATE.PAN |
| FEAT_HPDS | yes | no | TCR_EL1.HPD0 and HPD1 |
| FEAT_Debugv8p1 | yes | no | Debug architecture of ARMv8.1 |
| FEAT_HAFDBS | optional | no | Access flag and dirty state set by hardware |
| FEAT_PMUv3p1 | optional | no | PMU of ARMv8.1; needed if there is a PMU |
| FEAT_VHE | out of scope | no | Virtualization host extensions |
| FEAT_VMID16 | out of scope | no | 16-bit VMIDs |

### ARMv8.2-A

| Feature | Needed | Luigi | Adds |
|---|---|---|---|
| FEAT_ASMv8p2 | yes | nothing to do | Only assembler aliases: BFC, REV64 |
| FEAT_DPB | yes | no | DC CVAP |
| FEAT_PAN2 | yes | no | AT S1E1RP and AT S1E1WP |
| FEAT_UAO | yes | no | PSTATE.UAO |
| FEAT_TTCNP | yes | no | TTBR0_EL1.CnP and TTBR1_EL1.CnP |
| FEAT_RAS | yes | no | ESB, DISR_EL1 and the error record registers |
| FEAT_Debugv8p2 | yes | no | Debug architecture of ARMv8.2 |
| FEAT_IESB | optional | no | SCTLR_EL1.IESB |
| FEAT_HPDS2 | optional | no | Page-based hardware attributes |
| FEAT_LSMAOC | optional | no | SCTLR_EL1.nTLSMD and LSMAOE |
| FEAT_LVA | optional | no | 52-bit virtual addresses with 64 KiB pages |
| FEAT_LPA | optional | no | 52-bit physical addresses with 64 KiB pages |
| FEAT_E0PD | optional | advertised | TCR_EL1.E0PD0 and E0PD1; mandatory from ARMv8.5 |
| FEAT_FP16 | optional | advertised | Half-precision data processing |
| FEAT_DotProd | optional | advertised | SDOT and UDOT |
| FEAT_FHM | optional | no | FMLAL and FMLSL, half to single precision |
| FEAT_SHA512 | optional | no | SHA-512 |
| FEAT_SHA3 | optional | no | EOR3, RAX1, XAR, BCAX |
| FEAT_SM3 | optional | no | SM3 hash |
| FEAT_SM4 | optional | no | SM4 cipher |
| FEAT_BF16 | optional | no | BFloat16 |
| FEAT_I8MM | optional | no | 8-bit integer matrix multiply, USDOT and SUDOT |
| FEAT_LRCPC | optional | advertised | LDAPR; mandatory from ARMv8.3 |
| FEAT_LRCPC2 | optional | no | LDAPUR and STLUR; mandatory from ARMv8.4 |
| FEAT_FlagM | optional | no | CFINV, RMIF, SETF8, SETF16; mandatory from ARMv8.4 |
| FEAT_DPB2 | optional | no | DC CVADP; mandatory from ARMv8.5 |
| FEAT_SPE | optional | no | Statistical profiling |
| FEAT_XNX | out of scope | no | Stage 2 execute-never by Exception level |
| FEAT_TTS2UXN | out of scope | no | Stage 2 unprivileged execute-never |
| FEAT_EVT | out of scope | no | More EL2 traps |
| FEAT_SVE | out of scope | no | Scalable vectors |
| FEAT_F32MM | out of scope | no | SVE single-precision matrix multiply |
| FEAT_F64MM | out of scope | no | SVE double-precision matrix multiply |

Which features a version requires was checked against LLVM's `+v8.1a` and `+v8.2a`, for those that add an instruction or a
system register. Arm's own list could not be read automatically, so compare the others with the Arm ARM before relying on
them.

## 3. Known gaps

The tests keep exact lists of what is wrong today. A test fails if something else breaks, and also if a listed entry
starts to work, so an entry disappears together with the bug.

| List | Contents |
|---|---|
| `KNOWN_GAPS` in `crates/luigi-harness/tests/arch_kvm.rs` | Tests of the architecture suite that fail |
| `KNOWN_GAPS` in `crates/luigi-testvec/src/features.rs` | Instructions with wrong results; empty |
| `RUNS_BUT_UNDEFINED` in the same file | Encodings that Luigi runs but must not; empty |

All three are empty. The tests of the architecture suite for features that the ID registers do not advertise yet
(ARMv8.1-A and ARMv8.2-A) are skipped, and start to count when they are.

Differences that no test covers:

- RAM mapped as Device memory: some accesses need less alignment than they should
  ([Memory and MMU](memory-and-mmu.md) §9).
- With `PSTATE.IL` set and an unmapped PC, Luigi reports the illegal state, not the Instruction Abort.
- `RVBAR_EL1` reads as 0.

## 4. Tests

| Part | Tests | Checked against |
|---|---|---|
| Data processing, loads and stores | `tests/a64/templates.txt` (chosen by hand) and `tests/a64/features/*.txt` (every other instruction form), run in the interpreter, the hosted JIT and KVM | `qemu-aarch64` |
| Allocated or UNDEFINED | `cargo xtask isa-coverage`: all values of bits 31:10, outside the system instruction space | LLVM |
| System architecture | `tests/baremetal/arch`: one image with many small tests, run by `arch_kvm` | `cargo xtask arch-reference` runs it on QEMU's `cortex-a57`, `cortex-a76` and `max` |
| Virtual machine | `cargo xtask acs`: Arm's VBSA compliance suite, which looks at the CPU, GIC, timers, wakeup and PCIe of a VM on QEMU | Arm's own checks |

`cargo xtask isa-coverage` also fails if an instruction form has no template, so new features cannot be added without
vectors; `--suggest` prints templates for them.

**Arm's compliance suites.** Arm publishes suites for whole systems. We know of no public one for the instruction set and the
exception model of a CPU, so passing the tests above is not a certification. Of the public ones, VBSA (Virtual Base System
Architecture) is made for virtual machines. None of its rules that run on Luigi fails: 25 pass, and the others are
skipped or not implemented in the suite, as on TCG. Luigi still does **not comply with VBSA level 1**: rule `V_L1PE_02` asks for a PMU,
which ARMv8.0-A leaves optional and Luigi does not have. The suite cannot run its PMU rules without one, so
`cargo xtask acs` leaves them out.

The architecture suite does not cover:

- what one vCPU cannot see (`smp_kvm` tests memory ordering and TLB shootdowns);
- FIQ, SError and external aborts;
- every FP instruction in every rounding mode;
- faults of cache maintenance by address: QEMU does not raise them, so there was nothing to check a test against.
