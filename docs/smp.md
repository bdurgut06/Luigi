# SMP

How several vCPUs share one VM. [ADR-011](decisions.md) explains why shootdowns work this way.

## 1. Memory

Every vCPU has its own x86 page tables. They map a **private copy** of most of the window at the **same virtual
addresses**, so the stub and translated code are written as if there were only one vCPU, and `SHADOW` and the other
statics of the stub are per vCPU.

| Private (one copy per vCPU) | Shared (one copy, in the memory of vCPU 0) |
|---|---|
| Stub image with `.data`/`.bss` | Code cache (`CODE_*`) |
| Context, stacks, `VcpuPrivState`, GDT, IDT | Fault table |
| EL0/EL1 lookup tables, soft TLB | Block map |
| Shadow page-table pool | `SharedState` |
| | Page directories of the physmap |

- `views::ctrl_page_is_shared` decides which control pages are shared. `views::stub_gpa(n)` and `views::ctrl_gpa(n)` are
  the x86 GPAs of the private memory of vCPU `n`. For vCPU 0 they are the addresses used before SMP. KVM slots of vCPU
  `n > 0` are `128 + 2n` (stub) and `129 + 2n` (control memory).
- The 124 page directories under the physmap part of the window are allocated when the VM is created. The PDPT entries
  that point to them never change, so all vCPUs see a memory-map change as soon as the host edits the directories, and
  only need to flush their TLBs.
- `CTX_ALIAS_VA_BASE + 4096 * n` maps the context page of vCPU `n` for all others, to set its `pending` flag.
- All vCPUs share one TSC offset and `tsc_boot`, so their counters agree.

## 2. Host side

`VmShared` (behind an `Arc`, all methods take `&self`) owns KVM's VM, the shared memory, `Arc<RwLock<MemMap>>` and
`Arc<Mutex<JitService>>`. Each `Vcpu` belongs to one host thread and owns its private memory. The lock order is
`physmap_edit -> gate -> jit -> memmap`; a vCPU never waits for the gate while holding `jit`.

### 2.1 Publishing translations

The host writes to shared memory while vCPUs read it, so the order matters:

1. The code bytes and fault entries first, then `fault_count` with `Release`. Both are append-only until a capacity flush.
2. A block map entry has a `host` word that holds the host address **and a tag** of `(pc, pa_key)`. The writer stores
   `host = 0`, then `pc` and `pa_key`, then the new `host`, all as atomics (`Release`). A reader takes an entry only if
   `pc`, `pa_key` and the tag all match, so a torn mix of two entries is a miss.
3. The lookup table of a vCPU is private. The host writes it only while that vCPU is in an exit. Background
   translation jobs publish only into the block map, never into lookup tables.

### 2.2 Dropping translations

- **`drop_all`** (`IC IALLU`, memory unmapped): forget the cache index and clear the block map. The code itself stays, so
  vCPUs that are in it are safe. Everybody then gets `CODE_FLUSH` or `SHOOTDOWN_CODE`.
- **Capacity flush** (code cache or fault table full): the memory is reused, so no other vCPU may be inside a translated
  block. This needs the world to stop.
- **Generation check:** `drop_page`, `drop_all` and `flush_all` bump a generation counter under the JIT lock. A vCPU or
  background worker snapshots it before copying the guest page; if it changed by publication time, the result is
  discarded (a waiting vCPU retries). Guest pages are always copied under the memory map's read lock, so an unmap can
  proceed while a translation is being lifted and compiled outside the lock.

### 2.3 Stopping the world

Each vCPU has a host-side state: `Outside` (in the host), `Outside, mid-block` (in an MMIO exit, whose block continues
afterwards), or `Running`. A vCPU sets `Running` and then checks the stop flag before it enters the VM (both `SeqCst`), and the
stopper sets the stop flag and then reads the states, so one of them always sees the other.

- To stop the world: set the stop flag, set `host_stop` and `pending` of every running vCPU and signal its thread, and wait
  until all are outside. A vCPU that finds the stop flag before entry waits, unless it is mid-block and the stopper
  needs block boundaries. Then it may run to its next boundary.
- A **capacity flush** needs every other vCPU at a block boundary. A **memory-map change** also accepts vCPUs that are
  mid-block, because an MMIO exit applies `physmap_dirty` before the block continues.
- A memory-map change may hold the VMM's lock (QEMU's BQL) while it waits, and a mid-block vCPU may need that lock to get
  to its boundary. So a waiting capacity flush **gives way**: it returns `TRANSLATE_RETRY` if a memory-map change is
  requested or if its own vCPU is kicked, and the stub asks again later.
- `ExitCmd::Kick` that answers only a stop request is not reported to the VMM.

### 2.4 Background translation

A requested block is compiled outside the JIT lock, so vCPUs translate in parallel. Its direct exits are also put in
a bounded queue (16 blocks ahead at most, 64 queued jobs) for the background worker threads. Workers lift, optimize and
compile from the copied page without the JIT lock, then take the lock to publish only into the block map. They never
flush: when a page was invalidated, the block is already cached, or the code cache or fault table has no room, the job
is dropped. `LUIGI_JIT_THREADS` selects 0..4 workers (default 2 if more than twice as many host CPUs as vCPUs are available, else 1); with 0 the requesting thread translates up to four
blocks ahead synchronously. `VmShared::drop` stops and joins the workers before the shared memory or memory map goes
away, and `VmShared::report` uses `try_lock` so it still works at process exit while a worker sleeps.

## 3. Shootdowns

`SharedState::rings[target][source]` is a single-producer single-consumer queue, so nothing here takes a lock.

**Post** (source, in the handler of `TLBI …IS`/`…OS`, `IC IVAU`, `IC IALLUIS`), for every other vCPU:

1. If `posted - done < SHOOTDOWN_OPS`, write `ops[posted % SHOOTDOWN_OPS]`, else set `overflow = 1`.
2. `posted += 1` (`Release`), then set the source's bit in `target.sources` (`SeqCst` read-modify-write).
3. If `target.in_guest` (`SeqCst`), set `pending` in the target's context through the alias.

Then set `dsb_wait = 1` in the source's own context.

An `IC` posts if it dropped code **or if `SharedState::code_drops` moved since its last `IC`**. Otherwise two vCPUs that
invalidate the same page could race: the second one finds nothing to drop, and its `DSB` could end before the first one
has posted.

**Service** (target, at every pass of the dispatch loop after it cleared `pending`, after every host exit, and while it
waits itself): `swap(0)` `sources`. For each bit read `posted` (`Acquire`), `swap(0)` `overflow`, flush everything if
it was set or if more than `SHOOTDOWN_OPS` operations are open, else apply them. Then store `done = posted` (`Release`). A
host address that was looked up before the service must be looked up again.

**Wait** (source): `DSB` (`FenceKind::Dsb`) turns `dsb_wait` from 1 into 2 and sets `pending`, and the lifter ends the
region there, so the dispatcher runs before the next guest instruction. If it finds 2, it waits until, for each other
vCPU, `in_guest == 0` or every ring of that vCPU has `done >= posted`, where `posted` is read once at the start. It covers all
sources, not only itself. While it
waits it services its own rings, or two waiting vCPUs would deadlock.

**In the host**: `host_exit` stores `in_guest = 0` before the exit and `in_guest = 1` (`SeqCst`) after it, and then services the
rings before it uses any cached translation. `posted` before `in_guest` on one side and `in_guest` before `sources` on the
other make sure that either the source waits or the target sees the request.

## 4. Chains

Jumps between blocks of the same page are patched as before: all vCPUs would write the same value, and both ends are
dropped together. Jumps to other pages are only patched with a single vCPU (`luigi_x86::Config::chain_cross_page`). With
several, they go through the lookup table, which is private and can be cleared without touching shared code.

## 5. WFE

With several vCPUs Luigi does not model events, so `WFE` is a `PAUSE` and continues. Treating it as `WFI` would make
spinlocks sleep until the next interrupt.

With a single vCPU there is an event register, one byte of the context block. `SEV` and `SEVL` set it with an inline
store, and so does exception return. It starts set after a reset or a restore of the state, because a spurious wakeup is
allowed and a missed event is not. `WFE` consumes a set register and continues (without the `SCTLR_EL1.nTWE` trap at
EL0). With the register clear, `WFE` is a `PAUSE` if the event stream is enabled (`CNTKCTL_EL1.EVNTEN`); otherwise it
waits like `WFI`.
