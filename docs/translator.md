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

- **SSA form**, one IR *region* per translation unit: a superblock within one guest page.
- A region is a list of **basic blocks** with explicit terminators. The lifted main path falls through in a chain of
  blocks; the taken path of a conditional branch becomes a side-exit block (`exit_direct`). Internal control flow
  (from `CSEL`-like expansions or helper fast and slow paths) is allowed, but it is **acyclic** and there are no
  phis: guest loops close through block chaining (ADR-013). The region has one entry and one or more **exits**.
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

**Status (M2/M8):** the backend moves each `set_flags f` and `cond f` directly behind the producer of `f` (unless a
`get_flags`, another `set_flags`, a `call_helper` or a possibly faulting access is in the way). A producer whose
consumers all sit there leaves its result only in EFLAGS: `set_flags` becomes `lahf; seto al; mov [flags], ax`, and a `cond`
used by a branch or `select` becomes the `jcc`/`cmovcc` itself. A flags producer reuses the EFLAGS of an identical
arithmetic instruction right before it (`ADDS`/`SUBS`/`ANDS` with their result), a zero comparison reuses ZF from a
value just computed (`CBZ` after `SUBS`), `(x & bit) == 0` becomes `bt`, and `select c, 0, 1` (`CSET`) becomes
`setcc` + `movzx`. Flags are never reused across an instruction that clobbers EFLAGS (another ALU op, an `adc`/`sbc`
carry setup, a helper call, a DSB fence or a cold stub); spilled operands only use `mov`. The context block stores
NZCV as the 16-bit word that `lahf; seto al` produces after a subtraction (N = bit 15, Z = bit 14, *inverted* C =
bit 8, V = bit 0; `luigi_helpers::flags`). An addition adds `cmc` on both sides. Reading one flag, or `HI`/`LS`, is a
`test` of one byte; `GE`/`LT`/`GT`/`LE` put the word back into EFLAGS with `add al, 127; sahf`. Conditions with no single x86 equivalent
after an addition (`HI`/`LS`) fall back to building the nibble. `set_flags`/`set_reg` writes overwritten before use
in a block are dropped unless a possible fault separates them; writes needed at a side exit stay.

For a `CCMP`/`CCMN`, the optimizer turns the conditions on its flags into boolean logic (pass 6), which the
backend branches on with `test`, `cmp` or `or`; the flags themselves are selected as packed words, so `set_flags`
stores them without converting them to a nibble and back.

### 2.4 Tooling

- **Textual format** with parser and printer (round-trip tested). This is how tests and bug reports carry IR.
- **Verifier** (SSA dominance, types, terminators) runs after every pass in debug builds.
- **Reference interpreter** executes IR directly. It is the oracle for testing lifter correctness separately from
  the backend.

## 3. Lifter

- One function per instruction class turns `Insn` into IR using `IrBuilder`.
- A translation unit is a **superblock** inside one guest 4 KiB page. An unconditional `B` (and `BL`, which writes
  `X30`; `RET` stays an indirect exit) continues lifting at its target when the target is in the page and not yet in
  the region. A conditional branch (`B.cond`, `CBZ`/`CBNZ`, `TBZ`/`TBNZ`) continues along the fall-through path; the
  taken path becomes a side exit block with `exit_direct`, even when it skips forward inside the straight-line path.
  The region stops at an indirect branch, exception-generating instruction, `ISB`, page boundary, `max_insns` lifted
  instructions (for the whole region) or `MAX_SIDE_EXITS` (12) side exits. Every guest instruction is lifted at most
  once. A backward branch to code already in the region goes through a chain exit, never an internal edge, so the
  region stays acyclic; `pending` is checked only at region entry and a guest loop revisits it on every iteration
  through chaining. The only other internal branches are the side exits and the acyclic expansions above.
- Guest state at every side exit is exact: in the IR, writes come before the branch, and the taken block only ends with
  `exit_direct`. A load/store that may fault has its own guest PC, and the state of all preceding guest register and
  flag writes can be restored there. The backend may delay the stores themselves (§5.1). The host fetch closure never
  returns a word outside the region's page.
- Complex or rare instructions (for example `FRECPE`, `SHA512H`, cache maintenance, some sysregs) lower to
  `call_helper`. Each helper is a plain Rust function, easy to test against architecture pseudocode.
- PC-relative values (`ADR`, `ADRP`, literal loads) are folded to constants at lift time.
- System registers without side effects (`SP_EL0`, `TPIDR_EL0`, `TPIDRRO_EL0`, `TPIDR_EL1`, `ELR_EL1`, `SPSR_EL1`,
  `ESR_EL1`, `FAR_EL1`) are fields of the context block, and `MRS`/`MSR` of them become `get_reg`/`set_reg`. Linux
  reads `SP_EL0` to find the current task, so leaving translated code for each read dominated the boot time. The lifter
  is told the exception level and does this only where the access is allowed; every other access goes to the stub.
- **`DAIF`** at EL1 works the same way (`MRS`/`MSR DAIF`, `MSR DAIFSet`/`DAIFClr`), because Linux masks interrupts around
  nearly everything: a boot of Alpine had 3.7 million such exits. The dispatcher copies `PSTATE.DAIF` to the context
  block when it enters translated code, and back after it. Clearing a mask must deliver what it held back, so the
  block also has a *waiting* word: the `DAIF` bits for which an interrupt line is up (or, for `D`, any debug feature is
  on). An unmask of one of those takes the exception exit as before, and the stub delivers. A line that goes up while
  translated code runs sets `pending`, so the next block entry reaches the dispatcher, which updates the word.
- `MRS DCZID_EL0` is a constant for the block. Every `memset` in Linux reads it.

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
   constants → `setcc`/`sbb` patterns, `clz(rbit x)` → `ctz x`, and `cond(select(c, f, K), cc)` with constant flags
   `K` (a conditional compare) → `!c | cond(f, cc)` if `K` satisfies `cc`, else `c & cond(f, cc)`.
7. **Superblock passes (later):** cross-block forwarding along hot traces, and loop-invariant guest register
   caching.

Passes must be **linear or near-linear** in region size. Superlinear passes need an explicit size cap.

**Status (M2):** passes 1, 2, 3 (with identity simplifications such as `x - x`, `trunc(zext x)` and constant
`cond_br`), the two rewrites named under 6 and 5 run in `luigi_opt::optimize`; 4 is in the backend. Forwarding keeps
every `set_reg` that comes before a possibly faulting access, so guest state stays precise at faults; the backend then
decides where to store it (§5.1). Pass 3 also shares repeated `trunc` and `extract` operations within a block, because
the lifter truncates at every 32-bit use of a register.

## 5. Register allocation

- arm64 has 31 GPRs + SP, but x86-64 has 16 GPRs, so guest registers cannot be pinned 1:1.
- **Fixed reservations:** `r15` holds the vCPU context pointer. In the VM with the MMU on, `r14` holds the address
  offset of the view (`Bk` at EL1, `-2^48` at EL0,
  [memory §3](memory-and-mmu.md#3-solution-two-address-space-views--a-reserved-window)) and is never allocated, also in
  the masked EL0 form, because blocks of both EL0 forms can be linked. Hosted mode and MMU-off code allocate it
  normally. `rsp` stays the stub's stack and is never a guest register.
- **Linear-scan allocator** over the SSA region in reverse postorder. Regions are acyclic with a linear main path
  and side-exit blocks; every use is dominated by its definition, so each value's interval runs from its definition
  to its last use (conservatively through any side-exit blocks emitted in between) and it keeps one location
  (register or spill slot) for that whole interval. When registers run out, the interval that ends last is spilled.
  A result takes over the register of an operand that ends at the same instruction where the x86 form allows it,
  which saves the move that two-operand instructions otherwise need. Guest registers are loaded from the context
  block on first use and written back at exits and side exits only if modified (the forwarding pass). Spill moves
  are plain `mov`/loads, so they never disturb fused EFLAGS.
- **Status (M2):** allocatable registers are `rbx, rsi, rdi, r8, r9, r10, r12, r13, r14, rbp`; `rax, rcx, rdx,
  r11` are scratch for instruction sequences (division, shifts by `cl`, spilled operands), `r15` is the context
  pointer and `rsp` points at a frame of 256 spill slots. With the MMU on, `r14` drops out of the list. The test suites
  also run with 1–3 registers to exercise spilling.
- Vector registers: 16 `xmm` registers on every tier; the cache holds guest V registers in `xmm1`–`xmm15` and
  `xmm0` is scratch and the implicit `sha256rnds2` operand. VEX.128 is used when AVX2 is present; EVEX.128 only
  where no VEX form exists.
- BMI2 (`shlx/shrx/sarx/rorx`, `andn`) gives flag-free, 3-operand forms that reduce copies and avoid clobbering
  fused EFLAGS.

### 5.1 Deferred guest-state writes

A `set_reg` or `set_flags` that a later one on the straight path overwrites matters only in between: to side exits, and
to accesses that may fault. The backend (`codegen/deferred.rs`) emits no store for such a write.

- **Side exits** store the pending values in their cold block before they leave.
- **Faults.** The fault table entry of an access names a *recovery record* (`luigi_helpers::recovery`): a few bytes
  behind the block's code that say, for each pending write, which register, spill slot, guest register or constant holds
  the value. Pending flags are described by the operation and its operands. The stub applies the record in
  `take_fault_entry`, before anything looks at guest state, so exceptions, MMIO exits and debug stops see exact state.
  Records are position-independent and are saved in the persistent cache with the code.
- **Registers.** A deferred value has to stay in its register until the last place that needs it. The allocator grants
  that only while registers are free; otherwise the write stays where it was. Deferring never causes a spill.
- Writes that a *backward* side exit needs are not deferred: that exit is probably a loop, taken more often than not.

Related: a value read from a guest register that is not written again while the value is used is not spilled to the
frame; the context block already holds it.

`crates/luigi-vmm/tests/precise_faults_kvm.rs` compares the state at faults and MMIO accesses with the interpreter's.

## 6. x86-64 backend (`luigi-x86`)

- **Hand-written encoder:** a small, fully tested x86-64 assembler (REX/VEX/EVEX prefixes, ModRM/SIB, rel8/rel32
  branch relaxation). It is verified against a disassembler (`iced-x86`, dev-dependency only) by encoding
  round-trip tests.
- **Instruction selection:** a tree-pattern matcher over IR with per-tier rules (`v3`, `v4`, plus optional extension
  features). The tier is chosen once at startup from CPUID. See [host CPU](host-cpu.md). `lea` computes sums with
  another destination and `add` with a shifted register, `rorx` + `and` extracts bit fields, and `RBIT` uses
  `gf2p8affineqb` when the host has GFNI.
- **Code cache:** a memslot backed by huge pages of anonymous memory. With 4 KiB pages in the host, nested paging
  splits the VM's 2 MiB mappings again, and a kernel build in the guest had 100 times as many instruction TLB misses.
  The host maps it **RW and non-executable**, and the VM maps it **read-only + executable**, so W^X holds and
  generated code never runs in the host process. Blocks carry exit stubs that the stub can patch for chaining through
  a supervisor-only RW alias.
- **Status (M2/M8, hosted mode):** for tests and `luigi-harness`, `luigi-jit` maps a memfd twice
  in its own process (RW alias + RX view) and runs translations there on a flat 4 GiB guest memory reached through
  `GS` with 32-bit addressing. Blocks are laid out in reverse postorder: the main superblock path first, side exits
  after it. A direct exit is a `jmp rel32` whose `rel32` does not cross an 8-byte boundary, first aimed at a stub
  that reports the chain site, then patched with one atomic store of the aligned 8 bytes around it. An indirect exit probes a 4096-entry `{guest pc, host address}`
  table inline before returning to the dispatcher. Each region starts with a one-byte pending-work check. The ABI
  between generated code and the runtime is in `luigi_x86::abi`. Flag fusion pairs are listed in [§2.3](#23-flags-as-values)
  and covered by `crates/luigi-x86/tests/flag_fusion.rs`.
- **Return-address prediction:** a return stack appended to the context block (`BL`/`BLR` push, `RET` pops and
  compares the guest address before jumping to a cached host address, falling back to the lookup table) was
  considered for M8 and **left out**. The inline lookup probe is already six instructions and the hosted
  call-heavy loop keeps returning through it, so the win was not clear, and stale host addresses would have to be
  cleared by the stub on invalidation, address-space switches and `PC_PAGE` changes. The fixed layout stays at 976
  bytes, ending at `SYS`; revisit with in-VM measurements.
- **Guest memory accesses are lowered per view** (see [memory §3](memory-and-mmu.md#3-solution-two-address-space-views--a-reserved-window)):

  | Context | Lowering |
  |---|---|
  | EL1 (kernel view) | `mov reg, [base + r14 + disp]`: no extra instructions; an address with an index needs one `lea` |
  | EL0 (direct form) | `mov reg, gs:[base + r14 + disp]`: the same, if the CPU faults on non-canonical `gs:` offsets |
  | EL0 (masked form) | `lea rdx, [ea]` · `mov rcx, mask56` · `and rcx, rdx` · `btc rcx, 47` · `mov rax, 2^47` · `sub rcx, rax` · `mov reg, gs:[rcx]` |
  | `LDTR`/`STTR` at EL1 | Inline software-TLB lookup → physmap access; miss → stub call |
  | Strict mode (planned) | EL1 accesses would also check bits 63:48 |

- **Conditional exits:** when a conditional branch only leaves the region, the branch itself is the chain site: a
  `jcc rel32` that the stub patches, instead of a `jcc` around a `jmp`. A block with no other content than its exit
  takes no space of its own.
- **Shared locations:** a zero extension, or a truncation whose users ignore the upper bits, uses the register of its
  operand. A sign extension of a loaded value is part of the load.
- **Fault metadata:** for every guest memory access the JIT records (host RIP → guest PC, access size,
  signedness, address registers, destination, ordering) in a table shared with the stub; the table is append-only
  per EL, sorted by host RIP. A `#PF`/`#GP` inside translated code can then be completed by the slow path or
  turned into a precise arm64 Data Abort.

## 7. Memory ordering and atomics

arm64 is weakly ordered and x86 is TSO (stronger), so most of the mapping is cheap:

| arm64 | x86-64 lowering |
|---|---|
| Plain `LDR`/`STR` | `mov` (TSO already gives more ordering than needed) |
| `LDAR` (acquire) | `mov` (x86 loads have acquire semantics) |
| `LDAPR` (RCpc acquire) | `mov`, no fence: an x86 TSO load is already stronger than RCpc. The release fence is emitted after `STLR`, not before the acquire, so an `STLR`; `LDAR`/`LDAPR` sequence keeps that fence. `LDAPR` neither adds nor removes it (RCpc allows `STLR`; `LDAPR` to different addresses to reorder; keeping them ordered is conservative and correct) |
| `STLR` (release) | `mov`, then a full fence: arm64 release/acquire pairs are sequentially consistent |
| `DMB ISHLD`, `DMB ISHST` | nothing (x86 TSO already orders loads with loads and stores with stores) |
| `DMB ISH` / `DSB` (full) | a locked `or dword [rsp + fence_slot], 0` on a reserved stack slot, elided directly after another full barrier with no guest memory access in between |
| `DSB` (additionally) | tests `ctx.dsb_wait`; if nonzero, sets it to 2 and sets `ctx.pending`, and the lifter ends the region so the dispatcher waits for shootdown acks ([smp §3](smp.md#3-shootdowns), [memory §6.1](memory-and-mmu.md#61-broadcast-tlbi-is-shootdown)) |
| LSE `LDADD`, `SWP`, `CAS`, `CASP`, `LDCLR`, … | `lock xadd`, `xchg`, `lock cmpxchg`, `lock cmpxchg8b/16b`, or a `lock cmpxchg` loop for ops without x86 equivalents |
| `LDXR`/`STXR` exclusive pairs | Value-based monitor, **ABA-tolerant** (ADR-010, see below) |

A full barrier is a locked read-modify-write of a private stack slot rather than `mfence`; all guest memory is
write-back, so it orders the same way and is much cheaper on AMD and Intel. A lock prefix clobbers EFLAGS, so flag
fusion does not move a condition across a full fence or a release store. LSE atomics with acquire/release/AL need no
extra fence: the locked instruction is already a full barrier, including `xchg` for `SWP`. An `STXR` that fails on
a changed value has already executed `lock cmpxchg`; one that fails on an address or size mismatch writes nothing, so
neither needs a barrier. Exception entry and `ERET` clear the exclusive monitor in the stub.

No `luigi-opt` pass touches memory: guest-state forwarding propagates only registers and flags, constant folding
only evaluates pure integer operations, and loads, stores, fences and atomics carry side effects so DCE keeps them.
A store is never forwarded to a load, repeated loads are never merged, and no memory operation moves across an
acquire, a release, a fence or an atomic.

Alignment: locked instructions are emitted only after an inline alignment test of the raw guest VA (of 2 bytes and
up). On a misaligned value it branches to a cold stub that executes a non-canonical load; the resulting `#GP` finds
the stub's fault entry, the handler reads the original VA from `RDX` and raises the arm64 alignment fault before any
memory or locked instruction runs. The lifter's `check_align` puts the same kind of check in front of exclusive
and ordered accesses, and in front of every access where `SCTLR_EL1` asks for it
([memory §9](memory-and-mmu.md#9-unaligned-and-special-accesses)). Hosted mode omits the checks because it has no
fault handler. `DC ZVA` lowers to
eight plain 8-byte zero stores; `LDP`/`STP` and 16-byte SIMD loads/stores are sequences of plain accesses. Armv8.4
FEAT_LS64 single-copy atomicity is not needed (and not advertised).

### 7.1 Exclusive monitor (ABA-tolerant)

- `LDXR{B,H,,}` loads the value and records `(address, size, value)` in the vCPU context block.
- `STXR` succeeds only if the address and size match the record **and** `lock cmpxchg [addr], expected=recorded
  value, new` succeeds. The status register gets 0 on success and 1 on failure, and the record is cleared either way.
- `LDXP`/`STXP` (128-bit) load the two 8-byte halves and store them with `lock cmpxchg16b` (pair of `W` registers:
  `lock cmpxchg`). `STXP` compares both recorded halves, so a successful pair swap is single-copy atomic relative to
  other exclusive pairs and `CASP`; `CASP` uses the same `cmpxchg16b`/`cmpxchg8b` path. `LDAXR`/`STLXR` add the
  acquire/release rules above; the release side needs no extra fence because the store path is locked.
- `CLREX`, exception entry and `ERET` clear the record.
- **Accepted limitation:** if another vCPU changes the value and changes it back between `LDXR` and `STXR` (ABA),
  the `STXR` still succeeds, unlike real hardware. QEMU TCG accepts the same trade-off, and real-world software
  (lock-free algorithms written for arm64 LL/SC) is not known to depend on it. The benefits are no global locks, no
  page protection tricks, and LL/SC loops that cannot livelock.

## 8. Floating point and SIMD

- arm64 FP maps onto SSE/AVX scalar and vector ops. The common user state `FPCR == 0` (RN, no FZ, no DN, no AHP)
  is checked once at the entry of a block that has inline FP code. If it is nonzero the block branches to a helper-only
  copy; blocks that write `FPCR` are helper-only. `FPCR` rounding mode, DN and FZ are therefore handled by
  `luigi-helpers`, never approximated inline.
- **NaN semantics differ** (x86 returns the first operand's NaN or a "QNaN indefinite", while arm64 has
  default-NaN/propagation rules). Inline fast code computes with SSE and branches to a cold stub on a NaN result (or
  NaN operand for min/max/compare); the stub calls the helper for the exact payload, default NaN and flags.
  The x86 underflow boundary (tininess after rounding vs before rounding) and `FCVT` overflow also go to the cold
  stub. Cold stubs save/restore `xmm0`–`xmm15`, call the helper, reload the destination V register and jump back.
- `FMIN`/`FMAX`/`FMINNM`/`FMAXNM` are not IEEE-equivalent to `minps`/`maxps`: non-NaN inputs use `max`/`min` plus
  a comparison-mask blend for signed zeros (and the scalar forms check NaN inputs first).
- `FMADD` & co map directly to FMA3 (part of v3). AdvSIMD 128-bit ops use `xmm`. Lane shuffles (`TBL`, `ZIP`,
  `UZP`, `EXT`, `TRN`) map to `vpshufb` patterns; two-register `TBL`/`TBX` uses `vpermi2b` when AVX-512 VBMI is
  present (v4).
- **MXCSR ownership:** translated code owns `MXCSR` while it runs, with control `0x1F80` (RN, all masked, FZ/DAZ
  off) and the x86 sticky exception bits as the pending accumulator. Bit mapping into `FPSR`: IE→IOC, ZE→DZC,
  OE→OFC, UE→UFC, PE→IXC; DE is ignored because the helpers only raise IDC when `FPCR.FZ` is set, which never takes
  the inline path. Pending MXCSR flags are folded into `ctx.FPSR` and cleared (a) when `FPSR` is read, (b) before
  every helper call (cold stubs fold; `FCVTZS/FCVTZU` flush before the speculative x86 conversion and discard its
  flags on the cold path), (c) in the epilogue, which every region exit goes through, and (d) at entry to the stub exception/`int` ISR, which folds
  pending flags via `ctx_va` before running stub Rust with `0x1F80` and returns with `0x1F80`. Thus faults,
  interrupts, pending exits and host exits keep exact `FPSR`. Writing `FPSR` clears pending MXCSR flags.
  - In hosted mode the entry trampoline saves the host `MXCSR`, loads `0x1F80`, and the epilogue restores the host
    value; the helper trampoline saves/restores `MXCSR` around Rust helpers.
  - In the VM stub, `luigi_enter_el1`/`luigi_enter_el0` load `0x1F80`; the EL1 helper trampoline and ISR common
    path run with `0x1F80`, and the ISR (also on the way to the abort unwind used after injected data aborts) and
    both epilogues fold pending guest flags into `ctx.FPSR` first.

**Implemented so far:** inline scalar FMOV/FABS/FNEG (from the lifter), FADD/FSUB/FMUL/FDIV/FNMUL, FSQRT,
FRINTN/P/M/Z/X/I, FMAX/FMIN/FMAXNM/FMINNM, FCMP/FCMPE (including zero), FCSEL, FCVT single↔double, SCVTF/UCVTF
from 32/64-bit integers, FCVTZS/FCVTZU, and FMADD/FMSUB/FNMADD/FNMSUB; vector FADD/FSUB/FMUL/FDIV/FMLA/FMLS,
FABS/FNEG, FMAX/FMIN/FMAXNM/FMINNM, FCMEQ/FCMGE/FCMGT/FACGE/FACGT, SCVTF/UCVTF and
FCVTZS/FCVTZU in the 4S/2S/2D forms. In these forms the compares with zero, FSQRT, FCVTL/FCVTN and the by-element
instructions still call helpers.

**FP16** (`codegen/fp/half.rs`) widens with F16C `vcvtph2ps`, operates in single or double, and narrows with
`vcvtps2ph`, under the same `FPCR == 0` rule, so FZ16 and AHP are always clear inline:

- Inline: scalar H FADD/FSUB/FMUL/FDIV/FNMUL, FSQRT, FMAX/FMIN/FMAXNM/FMINNM, FCMP/FCMPE, FCVT to and from S and
  D, SCVTF/UCVTF and FCVTZS/FCVTZU with integer registers, and FMADD/FMSUB/FNMADD/FNMSUB (scalar H FABS/FNEG come
  from the lifter); vector 4H/8H FADD/FSUB/FMUL/FDIV, FSQRT, FABS/FNEG, FMAX/FMIN/FMAXNM/FMINNM, FCMEQ/FCMGE/FCMGT/
  FACGE/FACGT and the compares with zero, SCVTF/UCVTF, FCVTZS/FCVTZU, FMLA/FMLS, by-element FMLA/FMLS/FMUL, and
  FCVTL(2)/FCVTN(2) between 4H and 4S.
- Single precision is enough for `+ - * / sqrt`: it has at least 2 × 11 + 2 bits, so rounding twice gives the
  correctly rounded half result. Fused multiply-add is computed in double and rounded to odd at single precision
  before narrowing; D→H conversion rounds to odd the same way.
- NaNs, results with the magnitude of the smallest normal (x86 detects tininess after rounding, arm64 before it)
  and out-of-range float-to-integer conversions go to the cold stub. The MXCSR flags of the whole sequence are
  otherwise the arm64 flags, so unused lanes are zeroed before converting.
- Only 128-bit registers are used, because the VM stub does not preserve `ymm` upper halves.

The other FP16 instructions call `luigi-helpers`: rounding (FRINT*), conversions to integer in other rounding modes,
fixed-point conversions, FCCMP, FABD, FMULX, reciprocal and square-root estimates and steps, FRECPX, pairwise and
across-lanes forms, and the scalar AdvSIMD H forms. In all of them FZ16 input flushing does not set IDC, and `FCVT`
between formats ignores FZ16.

`luigi-helpers` stays the reference; `FRINTA`, reciprocal estimates, partial fixed-point conversions and the
remaining AdvSIMD forms still call the helper.
`luigi-x86/src/codegen/simd.rs` also emits inline code for crypto/AdvSIMD integer instructions: AES, SHA-1,
SHA-256, 64-bit `PMULL`, CRC32, bitwise (`AND`/`ORR`/`EOR`, `BIC`/`ORN`, `BSL`/`BIT`/`BIF`; `vpternlogq` on v4),
`ADD`/`SUB`/`ADDP`, integer compares (`CMEQ`/`CMTST`/`CMGT`/`CMHI`/`CMGE`/`CMHS`), `MUL`/`MLA`/`MLS` for
8/16/32-bit lanes, shifts (`SHL`/`USHR`/`SSHR`/`SLI`/`SRI`/`SSRA`/`USRA`, `SHRN`, `SSHLL`/`USHLL`, variable
`SSHL`/`USHL` on v4), `REV`, `EXT`, `ZIP`/`UZP`/`TRN`, one- and two-register `TBL`/`TBX`, `XTN`, across-lanes
`SMAXV`/`UMAXV`/`SMINV`/`UMINV`/`ADDV`/`UADDLV`, two-register misc `CNT`/`ABS`/`NEG`/`SADDLP`/`UADDLP`/`SADALP`/
`UADALP`/`SHLL`, 32×32→64-bit multiply, and `SDOT`/`UDOT` vector and by-element (widening bytes with
`vpmovsx`/`vpmovzx` to words, `vpmaddwd`, and `vphaddd`; `vpmaddubsw` is avoided because it saturates). V registers stay in `xmm1`–`xmm15` on every tier, written through to
the context block, so faults and exits always find the current values there; `xmm0` is scratch. AVX2 hosts use
VEX.128 three-operand encodings for all of these; EVEX.128 is used only where no VEX form exists (`vpternlogq`,
`vpcmp`/`vptestm` + `vpmovm2*`, `vpabsq`, `vpsraq`, byte/word/64-bit variable shifts, `vprold`, `vpermi2b`,
`vpopcntb`). `SQXTN`/`UQXTN`/`SQXTUN` stay helpers because they update `FPSR.QC`; saturating variable shifts,
64-bit-lane `MUL`/`MLA`/`MLS` and `.2D` min/max (which A64 does not define) and any unlisted AdvSIMD form also
call the helper. An `AESE`+`AESMC` or `AESD`+`AESIMC` pair becomes one host instruction.

## 9. Code invalidation (self-modifying code)

- Guest code changes are invalidated through `IC IVAU` / `IC IALLU` (the stub sends an `INVALIDATE` exit), and
  Luigi advertises `CTR_EL0.DIC = 0` so guests issue them. Code pages are not write-protected yet; write
  protection, guest-JIT content hashes and DMA handling in [memory §8](memory-and-mmu.md#8-self-modifying-code-and-dma)
  are planned.
- **Translations** are keyed by **(guest PC, guest physical address, EL, MMU enabled, TBI0, FPEN)**, so they can
  be shared across processes that map the same code at the same address. **Lookup entries** map
  `(view, ASID, EL, guest VA)` to a translation and are dropped by `TLBI` (execute permissions are re-checked on
  the next miss, see [memory §4.5](memory-and-mmu.md#45-execute-permissions-checked-by-the-host-jit)).

### 9.1 Persistent translation cache

Translations are kept across runs. Under QEMU the cache is **on by default**, in `$XDG_CACHE_HOME/luigi`, else
`$HOME/.cache/luigi` (a relative `XDG_CACHE_HOME` is ignored).

- `LUIGI_CACHE_DIR=<dir>` puts it elsewhere; `LUIGI_CACHE_DIR=` (empty) or `off` turns it off.
- `LUIGI_CACHE_MAX_MB` (default 256) limits the files in the directory.
- The directory holds x86 code that runs inside the VM: it must be ours, not writable by group or others, and
  writable for us, and it is created with mode `0700`. A default directory that fails this is ignored silently; an
  explicit one prints one warning. The VM runs without the cache either way.
- The default needs `LuigiVmConfig::default_cache`, which QEMU sets. `luigi-harness`, the tests and the `cargo xtask`
  commands (which set `LUIGI_CACHE_DIR=off` unless it is set, except `libvirt`) do not write into the user's home.
- Under libvirt, set the directory in the domain XML ([virt-manager](virt-manager.md#translation-cache)).

At VM shutdown the cache is flushed along with the `LUIGI_STATS` report, which also prints hit/miss/loaded counters.
A killed QEMU (`SIGKILL`) saves nothing.

**Sharing and eviction.** Any number of VMs may use one directory. A flush takes an advisory lock, merges its new
entries into the file as it is now and replaces the file with `rename`; it waits at most 2 s for the lock. When the
new entries are less than 1/256 of the file, it is not rewritten. A full file evicts, in this order: entries never
hit (oldest first), the new ones, then entries hit in earlier runs; entries hit in this run stay. A hit gives an entry
three *credits*, and each rewrite that evicts takes one from the entries not hit, so those of an abandoned guest give
way. So translations that can never hit again (below) do not push out useful ones. Each build of the translator has its
own file; files of other builds are removed when they do not fit in the limit or were not opened for 30 days.

On a 2026 laptop (btrfs) with 139,000 entries of about 1.8 KB (243 MiB): opening takes 3–15 ms (only the index is
read), a flush with nothing or little new 4–5 ms, and a rewrite 0.25–0.35 s.

Entries are keyed by EL, MMU/TBI/FPEN/direct mode, PC (page offset only for relocatable EL0 code, full PC for EL1), the four
instruction words from the PC on (they keep the number of candidates for one EL0 page offset small),
the compile configuration (max instructions, optimization, max registers, SMP, cross-page chaining) and the host CPU
feature flags, in a store partition identified by a build id hashed from the translator crate sources at build time.
A hit also requires every guest word read by the lifter (including PC-relative literals and any peeks through the
fetch closure) to match the current page; entries whose lifting saw an absent word are not stored. Caching is skipped
while the block counter or block profile is enabled, because that code embeds a per-run counter address.

- **KASLR limit:** EL0 translations are relocatable, so the same user code hits at any virtual page. EL1 translations
  keep the full guest PC in the key and embed kernel addresses, so a kernel booted at a different KASLR base misses
  every entry, and the entries it adds are never hit (they are the first evicted). Boot with `nokaslr` (or a fixed
  seed) to reuse kernel translations across runs.
