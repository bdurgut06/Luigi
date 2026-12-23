# Translator (arm64 → x86-64)

The translator is an **IR-based JIT with a hand-written IR**. It uses no Cranelift, LLVM, dynasm or other code
generation library, so Luigi controls the IR shape, compile speed and output quality end to end.

**The translator runs on the host** (in the QEMU process, ordinary `std` Rust), never inside the KVM VM (ADR-007).
The VM's stub requests translations through a `TRANSLATE` exit, and the host writes the result into the shared
code cache (see [architecture §4.2](architecture.md#42-translation-on-demand)).

```
A64 bytes ─► decoder ─► lifter ─► Luigi IR ─► optimization passes ─► instruction selection
                                                                        ─► register allocation
                                                                        ─► x86-64 encoder ─► code cache
```

Pipeline budget: translating a typical block should take **under 20 µs**, because compile latency hurts boot time
as much as code quality does.

## 1. Decoder (`luigi-a64`)

- Hand-written decode tree following the Arm ARM encoding index (ADR-012). Output is a compact `Insn` enum with
  decoded operands.
- Covers A64 base, FP/AdvSIMD, LSE, crypto, and system instructions (`MRS`/`MSR`, `SYS`, barriers, `HINT`).
  **Status (M1):** the base integer, branch, load/store and system-hint classes. Allocated encodings that are not
  supported yet decode to `Insn::Unsupported`, and the lifter turns them into an UNDEF exit.
- Unallocated encodings decode to `Insn::Undefined` → UNDEF exception.
- Verified by fuzzing against `llvm-mc --disassemble` (`cargo xtask fuzz-decoder`).

## 2. The Luigi IR (`luigi-ir`)

### 2.1 Shape

- **SSA form**, one IR *region* per translation unit (a basic block at first, later a superblock/trace).
- A region is a list of **basic blocks** with explicit terminators. Internal control flow (from `CSEL`-like
  expansions or helper fast and slow paths) is allowed, but it is **acyclic** and there are no phis: guest loops
  close through block chaining (ADR-013). The region has one entry and one or more **exits**.
- Every instruction has **at most one result**; the instruction's index is its value (`v12`).
- Values are typed: `i1, i8, i16, i32, i64, i128, f32, f64, v128`, and `flags` (a 4-bit NZCV) (plus `v256`/`v512`
  only in backend-lowered form).
- The IR knows **nothing about x86**. It describes arm64 semantics in a target-neutral way, but its operation set is
  chosen so that common arm64 idioms lower to good x86 code.

### 2.2 Operations (excerpt)

| Category | Ops |
|---|---|
| Guest state | `get_reg r`, `set_reg r, v`, `get_vreg`, `set_vreg`, `get_flags`, `set_flags f`, `get_sysreg`, `set_sysreg` |
| Integer | `add, sub, mul, umulh, smulh, udiv, sdiv, and, or, xor, andn, not, shl, lshr, ashr, ror, clz, ctz, popcnt, bswap, rbit` |
| Bitfield | `extract v, lsb, width, signed`, `deposit dst, src, lsb, width`, `zext`, `sext`, `trunc` |
| Flags | `add_flags a, b`, `sub_flags a, b`, `adc_flags a, b, c`, `sbc_flags a, b, c`, `logic_flags v` → `flags`; `adc`/`sbc a, b, c`; `cond f, cc` → `i1`; `flags_pack`/`flags_unpack` (for `MRS`/`MSR NZCV`) |
| Select | `select c, a, b` |
| Memory | `load.{size}.{ord} addr`, `store.{size}.{ord} addr, v`, `load_excl`, `store_excl`, `atomic_rmw op`, `cmpxchg`, `fence kind` |
| FP / SIMD | `fadd, fsub, fmul, fdiv, fma, fsqrt, fmin, fmax, fcvt, fcmp`, lane-wise `vadd.N, vmul.N, vshuf, vtbl, vext …` |
| Calls | `call_helper id, args…` (pure routines in `luigi-helpers`, linked into the in-VM stub) |
| Control | `br bb`, `cond_br c, bb1, bb2`, `exit_direct pc`, `exit_indirect v`, `exit_exception kind, syndrome`, `exit_sysreg` |

Memory ops carry **access size, alignment expectation, ordering** (`plain`, `acquire`, `acquire_pc`, `release`)
and an **EL hint**, so the backend can pick the right instruction and fault-recovery metadata.

### 2.3 Flags as values

NZCV is **not** a register in the IR. Flag-producing ops return an explicit `flags` value, separate from the
arithmetic result (`v = sub a, b` plus `f = sub_flags a, b`), and consumers (`cond`, `set_flags`) take it as an
operand. Benefits:

- Dead flag computations disappear through ordinary DCE (most arm64 `ADDS`/`SUBS`/`CMP` results are consumed once,
  immediately).
- The backend can **fuse** a producer and its single consumer into x86 `cmp/test + jcc/cmovcc/setcc`, reusing
  EFLAGS directly.
- Flags are only materialized into the context block at region exits, and only when they are live out.

Mapping note: arm64 `C` after subtraction means *no borrow*, which is the inverse of x86 `CF`. The backend tracks
carry polarity on fused flags and inverts condition codes as needed, so no extra instructions are emitted.

**Status (M2):** the backend moves each `set_flags f` and `cond f` directly behind the producer of `f` (unless a
`get_flags`, another `set_flags` or a possibly faulting access is in the way). A producer whose consumers all sit
there leaves its result only in EFLAGS: `set_flags` becomes four `setcc` stores, and a `cond` used by a branch or
`select` becomes the `jcc`/`cmovcc` itself. The context block stores NZCV as four bytes (`n, z, c, v`), so
reading one flag is a byte compare. Conditions with no single x86 equivalent after an addition (`HI`/`LS`) fall
back to building the nibble.

### 2.4 Tooling

- **Textual format** with parser and printer (round-trip tested). This is how tests and bug reports carry IR.
- **Verifier** (SSA dominance, types, terminators) runs after every pass in debug builds.
- **Reference interpreter** executes IR directly. It is the oracle for testing lifter correctness separately from
  the backend.

## 3. Lifter

- One function per instruction class turns `Insn` into IR using `IrBuilder`.
- Complex or rare instructions (for example `FRECPE`, `SHA512H`, cache maintenance, some sysregs) lower to
  `call_helper`. Each helper is a plain Rust function, easy to test against architecture pseudocode.
- PC-relative values (`ADR`, `ADRP`, literal loads) are folded to constants at lift time.
- System registers without side effects (`SP_EL0`, `TPIDR_EL0`, `TPIDRRO_EL0`, `TPIDR_EL1`, `ELR_EL1`, `SPSR_EL1`,
  `ESR_EL1`, `FAR_EL1`) are fields of the context block, and `MRS`/`MSR` of them become `get_reg`/`set_reg`. Linux
  reads `SP_EL0` to find the current task, so leaving translated code for each read dominated the boot time. The lifter
  is told the exception level and does this only where the access is allowed; every other access goes to the stub.

## 4. Optimization passes (`luigi-opt`)

Ordered roughly by expected payoff:

1. **Guest register forwarding:** `get_reg` after `set_reg` uses the SSA value, and only the last `set_reg` per
   register survives to the exit.
2. **Dead flag elimination** (falls out of DCE with flags-as-values).
3. **Constant folding & propagation**, including flags of constant operations.
4. **Address-mode folding:** `add(base, shl(idx, k))` + offset → x86 `[base + idx*2^k + disp]`. Done during
   instruction selection in `luigi-x86`, since only the backend knows what an x86 operand can hold.
5. **Dead code elimination.**
6. **Peephole simplification:** canonicalize `sub x, 0`, `and x, -1`, `extract`/`deposit` chains, `select` of
   constants → `setcc`/`sbb` patterns.
7. **Superblock passes (later):** cross-block forwarding along hot traces, and loop-invariant guest register
   caching.

Passes must be **linear or near-linear** in region size. Superlinear passes need an explicit size cap.

**Status (M2):** passes 1, 2, 3 (with identity simplifications such as `x - x`, `trunc(zext x)` and constant
`cond_br`) and 5 run in `luigi_opt::optimize`; 4 is in the backend. Forwarding keeps every `set_reg` that comes
before a possibly faulting access, so guest state stays precise at faults. Pass 3 also shares repeated `trunc` and
`extract` operations within a block, because the lifter truncates at every 32-bit use of a register.

## 5. Register allocation

- arm64 has 31 GPRs + SP, but x86-64 has 16 GPRs, so guest registers cannot be pinned 1:1.
- **Fixed reservations:** `r15` holds the vCPU context pointer. In EL0 code, `r14` holds the user-view address mask
  `0x00FF_FFFF_FFFF_FFFF`, and EL1 code can allocate it normally. `rsp` stays the stub's stack and is never a
  guest register. Guest-to-x86 address relocation lives in `GS.base`, so it costs no register.
- **Linear-scan allocator** over the SSA region in reverse postorder. Regions are acyclic, so each value's
  interval runs from its definition to its last use, and it keeps one location (register or spill slot) for that
  whole interval. When registers run out, the interval that ends last is spilled. A result takes over the register of
  an operand that ends at the same instruction where the x86 form allows it, which saves the move that two-operand
  instructions otherwise need. Guest registers are loaded from
  the context block on first use and written back at exits only if modified (the forwarding pass).
- **Status (M2):** allocatable registers are `rbx, rsi, rdi, r8, r9, r10, r12, r13, r14, rbp`; `rax, rcx, rdx,
  r11` are scratch for instruction sequences (division, shifts by `cl`, spilled operands), `r15` is the context
  pointer and `rsp` points at a frame of 256 spill slots. The test suites also run with 1–3 registers to exercise
  spilling. The `r14` user-mask reservation arrives with EL0 support (M4).
- Vector registers: on v3 hosts 16 `ymm`/`xmm` registers are allocatable. On **v4 hosts all 32 arm64 `V`
  registers fit in `xmm0–xmm31`**, so the allocator can pin hot V registers across chained blocks.
- BMI2 (`shlx/shrx/sarx/rorx`, `andn`) gives flag-free, 3-operand forms that reduce copies and avoid clobbering
  fused EFLAGS.

## 6. x86-64 backend (`luigi-x86`)

- **Hand-written encoder:** a small, fully tested x86-64 assembler (REX/VEX/EVEX prefixes, ModRM/SIB, rel8/rel32
  branch relaxation). It is verified against a disassembler (`iced-x86`, dev-dependency only) by encoding
  round-trip tests.
- **Instruction selection:** a tree-pattern matcher over IR with per-tier rules (`v3`, `v4`, plus optional extension
  features). The tier is chosen once at startup from CPUID. See [host CPU](host-cpu.md).
- **Code cache:** a memfd-backed memslot. The host maps it **RW and non-executable**, and the VM maps it
  **read-only + executable**, so W^X holds and generated code never runs in the host process. Blocks carry exit
  stubs that the stub can patch for chaining through a supervisor-only RW alias.
- **Status (M2, hosted mode):** for tests and `luigi-harness`, `luigi-jit` maps the same kind of memfd twice in
  its own process (RW alias + RX view) and runs translations there on a flat 4 GiB guest memory reached through
  `GS` with 32-bit addressing. A direct exit is a `jmp rel32` with a 4-byte-aligned `rel32`, first aimed at a stub
  that reports the chain site, then patched with one atomic store. An indirect exit probes a 4096-entry
  `{guest pc, host address}` table inline before returning to the dispatcher. Each region starts with a one-byte
  pending-work check. The ABI between generated code and the runtime is in `luigi_x86::abi`.
- **Guest memory accesses are lowered per view** (see [memory §3](memory-and-mmu.md#3-solution-two-address-space-views--a-reserved-window)):

  | Context | Lowering |
  |---|---|
  | EL1 (kernel view) | `mov reg, gs:[base + index*scale + disp]`: no extra instructions |
  | EL0 (user view) | `lea t, [ea]` · `and t, r_mask56` · `btc t, 47` · `mov reg, gs:[t]` |
  | `LDTR`/`STTR` at EL1 | Inline software-TLB lookup → physmap access; miss → stub call |
  | Strict mode (optional) | EL1 accesses also check bits 63:48 |

- **Fault metadata:** for every guest memory access the JIT records (host RIP → guest PC, access size,
  signedness, address registers, destination, ordering) in a table shared with the stub; the table is append-only
  per EL, sorted by host RIP. A `#PF`/`#GP` inside translated code can then be completed by the slow path or
  turned into a precise arm64 Data Abort.

## 7. Memory ordering and atomics

arm64 is weakly ordered and x86 is TSO (stronger), so most of the mapping is cheap:

| arm64 | x86-64 lowering |
|---|---|
| Plain `LDR`/`STR` | `mov` (TSO already gives more ordering than needed) |
| `LDAR`, `LDAPR` (acquire) | `mov` (x86 loads have acquire semantics) |
| `STLR` (release) | `mov`, plus ordering against a later `LDAR` (arm64 RCsc): `xchg` or `mov; mfence` when an `LDAR` may follow |
| `DMB ISHLD`, `DMB ISHST` | nothing (compiler barrier only) |
| `DMB ISH` / `DSB` (full) | `mfence`, elided when no store→load reordering is possible in the region |
| `DSB` (additionally) | Test of the outstanding TLB-shootdown ack count; nonzero → stub waits for acks ([memory §6.1](memory-and-mmu.md#61-broadcast-tlbi-is-shootdown)) |
| LSE `LDADD`, `SWP`, `CAS`, `LDCLR`, … | `lock xadd`, `xchg`, `lock cmpxchg`; `lock cmpxchg` loop for ops without x86 equivalents |
| `LDXR`/`STXR` exclusive pairs | Value-based monitor, **ABA-tolerant** (ADR-010, see below) |

Split-lock note: misaligned atomics that cross a cache line are slow or trap (`#AC`) on modern x86. They are rare
in correct arm64 code (arm64 requires alignment for exclusives) and go to a helper.

### 7.1 Exclusive monitor (ABA-tolerant)

- `LDXR{B,H,,}` loads the value and records `(address, size, value)` in the vCPU context block.
- `STXR` succeeds only if the address and size match the record **and** `lock cmpxchg [addr], expected=recorded
  value, new` succeeds. The status register gets 0 on success and 1 on failure, and the record is cleared either way.
- `LDXP`/`STXP` (128-bit) use `lock cmpxchg16b` the same way. `LDAXR`/`STLXR` add the acquire/release rules from
  the table above.
- `CLREX`, exception entry and `ERET` clear the record.
- **Accepted limitation:** if another vCPU changes the value and changes it back between `LDXR` and `STXR` (ABA),
  the `STXR` still succeeds, unlike real hardware. QEMU TCG accepts the same trade-off, and real-world software
  (lock-free algorithms written for arm64 LL/SC) is not known to depend on it. The benefits are no global locks, no
  page protection tricks, and LL/SC loops that cannot livelock.

## 8. Floating point and SIMD

- arm64 FP maps onto SSE/AVX scalar and vector ops. `FPCR` rounding mode and FZ map to `MXCSR`, and Luigi switches
  `MXCSR` lazily when `FPCR` changes.
- **NaN semantics differ** (x86 returns the first operand's NaN or a "QNaN indefinite", while arm64 has
  default-NaN/propagation rules). Fast path: native op, then a cheap `vcmpunord` check that branches to a rare
  fixup path. `FPCR.DN=1` (Linux user space default for some workloads) makes the fixup simpler.
- `FMIN`/`FMAX`/`FMINNM`/`FMAXNM` are not IEEE-equivalent to `minps`/`maxps`. v3 uses a blend fixup sequence, and
  v4 uses `vrangeps/pd` (AVX-512DQ).
- `FMADD` & co map directly to FMA3 (part of v3).
- AdvSIMD 128-bit ops map to `xmm` with VEX encoding. Lane shuffles (`TBL`, `ZIP`, `UZP`, `EXT`, `TRN`) map to
  `vpshufb`/`vpermt2*` patterns, with `vpermb`/`vpermt2b` when AVX-512 VBMI is present.
- Floating-point exceptions are accumulated into `FPSR` lazily (read `MXCSR` sticky bits when `FPSR` is read).

**Implemented so far:** most FP and AdvSIMD instructions call a `luigi-helpers` routine, which at EL0 costs a
software interrupt each. `luigi-x86/src/codegen/simd.rs` emits inline SSE code instead for the instructions crypto
loops are made of: AES, SHA-1, SHA-256, 64-bit `PMULL`, CRC32, and the bitwise, `ADD`/`SUB`, shift-by-immediate,
`REV`, `EXT`, `ZIP`, one-register `TBL`, `ADDP`, `XTN`, `SHRN`, `SSHLL`/`USHLL` and 32×32→64-bit multiply
instructions. Within a block it keeps V registers in `xmm1`–`xmm15`, written
through to the context block, so faults and exits always find the current values there. An `AESE`+`AESMC` or
`AESD`+`AESIMC` pair becomes one host instruction.

## 9. Code invalidation (self-modifying code)

- Guest code changes are invalidated through `IC IVAU` / `IC IALLU` (the stub sends an `INVALIDATE` exit), and
  Luigi advertises `CTR_EL0.DIC = 0` so guests issue them. Code pages are not write-protected yet; write
  protection, guest-JIT content hashes and DMA handling in [memory §8](memory-and-mmu.md#8-self-modifying-code-and-dma)
  are planned.
- **Translations** are keyed by **(guest PC, guest physical address, EL, MMU enabled, TBI0, FPEN)**, so they can
  be shared across processes that map the same code at the same address. **Lookup entries** map
  `(view, ASID, EL, guest VA)` to a translation and are dropped by `TLBI` (execute permissions are re-checked on
  the next miss, see [memory §4.5](memory-and-mmu.md#45-execute-permissions-checked-by-the-host-jit)).
