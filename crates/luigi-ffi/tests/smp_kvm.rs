//! Multi-vCPU KVM tests through the `luigi-ffi` C ABI using bare-metal M7 kernels.

use std::ffi::CStr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use luigi::*;
use luigi_mmu::proto::{PSTATE_DAIF_MASK, PSTATE_EL1H};

const RAM_BASE: u64 = 0x4000_0000;
const RAM_SIZE: usize = 256 << 20;
const CFG_PA: u64 = 0x4FF0_0000;
const PL011_PA: u64 = 0x0900_0000;
const GIC_RAISE_PA: u64 = 0x0800_0000;
const GIC_LOWER_PA: u64 = 0x0800_1000;
const WATCHDOG: Duration = Duration::from_secs(180);
static TEST_LOCK: Mutex<()> = Mutex::new(());

/// Raw pointer carried across host threads; the VM and vCPUs outlive every host thread (joined before destroy).
struct Raw<T>(*mut T);

// SAFETY: `luigi_vcpu_*` handles are explicitly documented as usable from any thread, and `luigi_vm_destroy` /
// `luigi_vcpu_destroy` run only after every thread has been joined.
unsafe impl<T> Send for Raw<T> {}
// SAFETY: same as the `Send` impl.
unsafe impl<T> Sync for Raw<T> {}

struct StartArgs {
    entry: u64,
    context: u64,
}

struct CtlState {
    power: bool,
    idle: bool,
    start: Option<StartArgs>,
    irq: bool,
    stop: bool,
}

struct VcpuCtl {
    index: u32,
    vcpu: Raw<LuigiVcpu>,
    state: Mutex<CtlState>,
    cv: Condvar,
    last_pc: AtomicU64,
}

#[derive(Clone, Debug)]
enum Outcome {
    Pass { cpu: u32 },
    Fail { cpu: u32, code: u64, a: u64, b: u64 },
    Error(String),
    Timeout,
}

impl Outcome {
    fn describe(&self) -> String {
        match self {
            Outcome::Pass { cpu } => format!("pass on vCPU {cpu}"),
            Outcome::Fail { cpu, code, a, b } => {
                format!("fail on vCPU {cpu}: code={code:#x} a={a:#x} b={b:#x}")
            }
            Outcome::Error(e) => format!("error: {e}"),
            Outcome::Timeout => "watchdog timeout".into(),
        }
    }
}

struct Shared {
    vcpus: Vec<Arc<VcpuCtl>>,
    log: Mutex<Vec<u8>>,
    outcome: Mutex<Option<Outcome>>,
    outcome_cv: Condvar,
    stop: AtomicBool,
}

struct SmpVm {
    vm: Raw<LuigiVm>,
    ram: Box<[u8]>,
    entry: u64,
    shared: Arc<Shared>,
    threads: Option<Vec<JoinHandle<()>>>,
}

struct Image {
    entry: u64,
    segments: Vec<(u64, Vec<u8>)>,
}

fn elf_u16(b: &[u8], off: usize) -> Result<u16, String> {
    b.get(off..off + 2)
        .map(|s| u16::from_le_bytes(s.try_into().unwrap()))
        .ok_or_else(|| "truncated ELF".into())
}

fn elf_u32(b: &[u8], off: usize) -> Result<u32, String> {
    b.get(off..off + 4)
        .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
        .ok_or_else(|| "truncated ELF".into())
}

fn elf_u64(b: &[u8], off: usize) -> Result<u64, String> {
    b.get(off..off + 8)
        .map(|s| u64::from_le_bytes(s.try_into().unwrap()))
        .ok_or_else(|| "truncated ELF".into())
}

fn parse_elf(b: &[u8]) -> Result<Image, String> {
    if b.get(..4) != Some(b"\x7fELF") {
        return Err("not an ELF file".into());
    }
    if b[4] != 2 || b[5] != 1 {
        return Err("not a little-endian ELF64 file".into());
    }
    if elf_u16(b, 18)? != 183 {
        return Err("not an AArch64 executable".into());
    }
    let entry = elf_u64(b, 24)?;
    let phoff = elf_u64(b, 32)? as usize;
    let phentsize = elf_u16(b, 54)? as usize;
    let phnum = elf_u16(b, 56)? as usize;
    let mut segments = Vec::new();
    for i in 0..phnum {
        let ph = phoff + i * phentsize;
        if elf_u32(b, ph)? != 1 {
            continue;
        }
        let offset = elf_u64(b, ph + 8)? as usize;
        let vaddr = elf_u64(b, ph + 16)?;
        let filesz = elf_u64(b, ph + 32)? as usize;
        let data = b
            .get(offset..offset + filesz)
            .ok_or("segment outside the file")?
            .to_vec();
        segments.push((vaddr, data));
    }
    Ok(Image { entry, segments })
}

fn last_err() -> String {
    // SAFETY: `luigi_last_error` returns a valid thread-local NUL-terminated string.
    unsafe { CStr::from_ptr(luigi_last_error()) }
        .to_string_lossy()
        .into_owned()
}

fn expect_ok(r: i32, what: &str) -> Result<(), String> {
    if r == 0 {
        Ok(())
    } else {
        Err(format!("{what}: {}", last_err()))
    }
}

fn decode_cpu(mpidr: u64, ncpus: u32) -> Option<u32> {
    let aff = mpidr & 0x00ff_ffff;
    if (aff >> 16) != 0 {
        return None;
    }
    let index = (aff & 15) | (((aff >> 8) & 0xff) << 4);
    if index < u64::from(ncpus) {
        Some(index as u32)
    } else {
        None
    }
}

fn post_start(ctl: &Arc<VcpuCtl>, entry: u64, context: u64) -> u64 {
    let mut g = ctl.state.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if g.power || g.start.is_some() {
            return (-4i64) as u64; // ALREADY_ON
        }
        if g.stop {
            return (-1i64) as u64;
        }
        if g.idle {
            g.start = Some(StartArgs { entry, context });
            g.power = true;
            ctl.cv.notify_all();
            return 0;
        }
        g = ctl.cv.wait(g).unwrap_or_else(|e| e.into_inner());
    }
}

fn stop_all(shared: &Shared) {
    shared.stop.store(true, Ordering::Release);
    for ctl in &shared.vcpus {
        let kick = {
            let mut g = ctl.state.lock().unwrap_or_else(|e| e.into_inner());
            g.stop = true;
            ctl.cv.notify_all();
            g.power
        };
        if kick {
            // SAFETY: valid handle; `luigi_vcpu_kick` is safe from any thread.
            unsafe { luigi_vcpu_kick(ctl.vcpu.0) };
        }
    }
}

fn report_outcome(shared: &Shared, outcome: Outcome) {
    {
        let mut g = shared.outcome.lock().unwrap_or_else(|e| e.into_inner());
        if g.is_none() {
            *g = Some(outcome);
        }
    }
    shared.outcome_cv.notify_all();
    stop_all(shared);
}

fn raise_irq(shared: &Shared, n: usize) {
    let Some(ctl) = shared.vcpus.get(n) else {
        return;
    };
    {
        let mut g = ctl.state.lock().unwrap_or_else(|e| e.into_inner());
        g.irq = true;
        // SAFETY: valid handle, safe from any thread.
        unsafe { luigi_vcpu_set_irq(ctl.vcpu.0, true, false) };
        ctl.cv.notify_all();
    }
    // SAFETY: valid handle, safe from any thread.
    unsafe { luigi_vcpu_kick(ctl.vcpu.0) };
}

fn lower_irq(shared: &Shared, n: usize) {
    let Some(ctl) = shared.vcpus.get(n) else {
        return;
    };
    let mut g = ctl.state.lock().unwrap_or_else(|e| e.into_inner());
    g.irq = false;
    // SAFETY: valid handle, safe from any thread.
    unsafe { luigi_vcpu_set_irq(ctl.vcpu.0, false, false) };
    ctl.cv.notify_all();
}

fn handle_mmio(shared: &Shared, exit: &LuigiExit) -> u64 {
    if exit.is_write == 0 {
        return 0;
    }
    let pa = exit.addr_or_reg;
    if (PL011_PA..PL011_PA + 0x1000).contains(&pa) {
        shared
            .log
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((exit.value & 0xff) as u8);
    } else if (GIC_RAISE_PA..GIC_RAISE_PA + 4 * 64).contains(&pa) && (pa - GIC_RAISE_PA).is_multiple_of(4) {
        raise_irq(shared, ((pa - GIC_RAISE_PA) / 4) as usize);
    } else if (GIC_LOWER_PA..GIC_LOWER_PA + 4 * 64).contains(&pa) && (pa - GIC_LOWER_PA).is_multiple_of(4) {
        lower_irq(shared, ((pa - GIC_LOWER_PA) / 4) as usize);
    }
    0
}

fn wait_wfi(shared: &Shared, ctl: &VcpuCtl, wait_ns: u64) {
    let mut g = ctl.state.lock().unwrap_or_else(|e| e.into_inner());
    let deadline = if wait_ns == u64::MAX {
        None
    } else {
        Some(Instant::now() + Duration::from_nanos(wait_ns.min(60_000_000_000)))
    };
    loop {
        if g.stop || g.irq || shared.stop.load(Ordering::Acquire) {
            return;
        }
        match deadline {
            None => {
                g = ctl.cv.wait(g).unwrap_or_else(|e| e.into_inner());
            }
            Some(d) => {
                let now = Instant::now();
                if now >= d {
                    return;
                }
                let (ng, res) = ctl.cv.wait_timeout(g, d - now).unwrap_or_else(|e| e.into_inner());
                g = ng;
                if res.timed_out() {
                    return;
                }
            }
        }
    }
}

enum PsciAction {
    Continue,
    Off,
    Outcome(Outcome),
}

fn handle_psci(shared: &Arc<Shared>, ctl: &Arc<VcpuCtl>, vcpu: *mut LuigiVcpu, exit: &LuigiExit) -> PsciAction {
    if exit.addr_or_reg == 1 {
        // `hvc #1`: x0 = result, x1/x2 = details.
        let mut st = LuigiVcpuState::default();
        // SAFETY: valid handle and writable state pointer.
        if let Err(e) = expect_ok(unsafe { luigi_vcpu_get_state(vcpu, &mut st) }, "get_state") {
            return PsciAction::Outcome(Outcome::Error(e));
        }
        let code = st.x[0];
        let a = st.x[1];
        let b = st.x[2];
        // SAFETY: valid handle; clear the pending PSCI exit.
        let _ = unsafe { luigi_vcpu_complete_exit(vcpu, 1) };
        let outcome = if code == 0 {
            Outcome::Pass { cpu: ctl.index }
        } else {
            Outcome::Fail {
                cpu: ctl.index,
                code,
                a,
                b,
            }
        };
        return PsciAction::Outcome(outcome);
    }
    if exit.addr_or_reg != 0 {
        return PsciAction::Outcome(Outcome::Error(format!(
            "vCPU {}: unexpected HVC immediate {}",
            ctl.index, exit.addr_or_reg
        )));
    }
    let mut st = LuigiVcpuState::default();
    // SAFETY: valid handle and writable state pointer.
    if let Err(e) = expect_ok(unsafe { luigi_vcpu_get_state(vcpu, &mut st) }, "get_state") {
        return PsciAction::Outcome(Outcome::Error(e));
    }
    let fid = st.x[0];
    let set_reply = |state: &mut LuigiVcpuState, value: u64| -> Result<(), String> {
        state.x[0] = value;
        // SAFETY: valid handle and state pointer; out registers are up to date at a PSCI exit.
        expect_ok(unsafe { luigi_vcpu_set_state(vcpu, state) }, "set_state")?;
        // SAFETY: valid handle; resume after the HVC.
        expect_ok(unsafe { luigi_vcpu_complete_exit(vcpu, 0) }, "complete_exit")
    };
    match fid {
        0xC400_0003 | 0x8400_0003 => {
            let target = decode_cpu(st.x[1], shared.vcpus.len() as u32);
            let ret = match target {
                None => (-2i64) as u64,
                Some(t) => post_start(&shared.vcpus[t as usize], st.x[2], st.x[3]),
            };
            if let Err(e) = set_reply(&mut st, ret) {
                return PsciAction::Outcome(Outcome::Error(e));
            }
            PsciAction::Continue
        }
        0x8400_0002 => {
            {
                let mut g = ctl.state.lock().unwrap_or_else(|e| e.into_inner());
                g.power = false;
            }
            // Clear the pending PSCI exit; CPU_OFF never returns.
            // SAFETY: valid handle.
            let _ = unsafe { luigi_vcpu_complete_exit(vcpu, 1) };
            PsciAction::Off
        }
        0xC400_0004 | 0x8400_0004 => {
            let level = st.x[2];
            let ret: i64 = match decode_cpu(st.x[1], shared.vcpus.len() as u32) {
                None => -2,
                Some(_) if level > 1 => -2,
                Some(t) => {
                    let on = shared.vcpus[t as usize]
                        .state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .power;
                    if on { 0 } else { 1 }
                }
            };
            if let Err(e) = set_reply(&mut st, ret as u64) {
                return PsciAction::Outcome(Outcome::Error(e));
            }
            PsciAction::Continue
        }
        0x8400_0000 => {
            if let Err(e) = set_reply(&mut st, 0x0002_0000) {
                return PsciAction::Outcome(Outcome::Error(e));
            }
            PsciAction::Continue
        }
        0x8400_0008 => {
            // SAFETY: valid handle.
            let _ = unsafe { luigi_vcpu_complete_exit(vcpu, 1) };
            PsciAction::Outcome(Outcome::Error(format!(
                "vCPU {}: SYSTEM_OFF without an hvc #1 test result",
                ctl.index
            )))
        }
        0x8400_0009 => {
            // SAFETY: valid handle.
            let _ = unsafe { luigi_vcpu_complete_exit(vcpu, 1) };
            PsciAction::Outcome(Outcome::Error(format!("vCPU {}: SYSTEM_RESET", ctl.index)))
        }
        _ => {
            if let Err(e) = set_reply(&mut st, (-1i64) as u64) {
                return PsciAction::Outcome(Outcome::Error(e));
            }
            PsciAction::Continue
        }
    }
}

fn run_vcpu(shared: Arc<Shared>, ctl: Arc<VcpuCtl>, args: StartArgs) -> Option<Outcome> {
    let vcpu = ctl.vcpu.0;
    // SAFETY: valid vCPU handle, and no thread is running this vCPU yet.
    if let Err(e) = expect_ok(unsafe { luigi_vcpu_reset(vcpu) }, "vcpu_reset") {
        return Some(Outcome::Error(e));
    }
    let mut x = [0u64; 31];
    x[0] = args.context;
    let st = LuigiVcpuState {
        x,
        pc: args.entry,
        pstate: PSTATE_EL1H | PSTATE_DAIF_MASK,
        ..Default::default()
    };
    // SAFETY: valid handle and state pointer; vCPU is not running.
    if let Err(e) = expect_ok(unsafe { luigi_vcpu_set_state(vcpu, &st) }, "set_state") {
        return Some(Outcome::Error(e));
    }
    {
        // The reset cleared the interrupt line, but another vCPU may already have raised it. Like a real interrupt
        // controller (and QEMU, which sets the line before every run), assert it again.
        let g = ctl.state.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: valid handle, safe from any thread.
        unsafe { luigi_vcpu_set_irq(vcpu, g.irq, false) };
    }
    ctl.last_pc.store(args.entry, Ordering::Relaxed);
    let mut exit = LuigiExit::default();
    loop {
        {
            let g = ctl.state.lock().unwrap_or_else(|e| e.into_inner());
            if g.stop || shared.stop.load(Ordering::Acquire) {
                return None;
            }
        }
        // SAFETY: valid handle and exit pointer.
        let r = unsafe { luigi_vcpu_run(vcpu, &mut exit) };
        if let Err(e) = expect_ok(r, "luigi_vcpu_run") {
            return Some(Outcome::Error(format!("vCPU {}: {}", ctl.index, e)));
        }
        let pc = exit.pc;
        if pc != 0 {
            ctl.last_pc.store(pc, Ordering::Relaxed);
        }
        match exit.kind {
            LuigiExitKind::Mmio => {
                let value = handle_mmio(&shared, &exit);
                // SAFETY: valid handle; completes the pending MMIO exit.
                if let Err(e) = expect_ok(unsafe { luigi_vcpu_complete_exit(vcpu, value) }, "complete_exit") {
                    return Some(Outcome::Error(format!("vCPU {}: {}", ctl.index, e)));
                }
            }
            LuigiExitKind::Wfi => wait_wfi(&shared, &ctl, exit.value),
            LuigiExitKind::Psci => match handle_psci(&shared, &ctl, vcpu, &exit) {
                PsciAction::Continue => {}
                PsciAction::Off => return None,
                PsciAction::Outcome(o) => return Some(o),
            },
            LuigiExitKind::Kick => {}
            LuigiExitKind::Shutdown => {
                return Some(Outcome::Error(format!(
                    "vCPU {}: VM shut down without an hvc #1 test result (pc={:#x})",
                    ctl.index, pc
                )));
            }
            other => {
                return Some(Outcome::Error(format!(
                    "vCPU {}: unexpected exit {other:?} pc={:#x} addr={:#x} value={:#x}",
                    ctl.index, pc, exit.addr_or_reg, exit.value
                )));
            }
        }
    }
}

fn vcpu_thread(shared: Arc<Shared>, ctl: Arc<VcpuCtl>) {
    loop {
        let args = {
            let mut g = ctl.state.lock().unwrap_or_else(|e| e.into_inner());
            g.idle = true;
            ctl.cv.notify_all();
            loop {
                if g.stop || shared.stop.load(Ordering::Acquire) {
                    return;
                }
                if let Some(a) = g.start.take() {
                    g.idle = false;
                    g.power = true;
                    break a;
                }
                g = ctl.cv.wait(g).unwrap_or_else(|e| e.into_inner());
            }
        };
        let outcome = run_vcpu(Arc::clone(&shared), Arc::clone(&ctl), args);
        if let Some(o) = outcome {
            report_outcome(&shared, o);
        }
        {
            let mut g = ctl.state.lock().unwrap_or_else(|e| e.into_inner());
            if !g.stop {
                g.power = false;
            }
        }
        if shared.stop.load(Ordering::Acquire) {
            return;
        }
    }
}

impl SmpVm {
    fn new(cpus: u32, elf: &[u8]) -> SmpVm {
        let cfg = LuigiVmConfig {
            max_insns: 64,
            optimize: 1,
            max_regs: 0,
            trap_brk: 0,
            trap_hvc: 1,
            cntfrq_hz: 62_500_000,
            max_vcpus: cpus,
            default_cache: 0,
        };
        // SAFETY: valid config pointer.
        let vm = unsafe { luigi_vm_create(&cfg) };
        assert!(!vm.is_null(), "luigi_vm_create: {}", last_err());
        let image = parse_elf(elf).expect("invalid kernel ELF");
        // KVM maps whole pages, so use the page-aligned part of a slightly larger, lazily zeroed allocation.
        let mut backing = vec![0u8; RAM_SIZE + 4096].into_boxed_slice();
        let start = backing.as_ptr().align_offset(4096);
        let ram = &mut backing[start..start + RAM_SIZE];
        for (vaddr, data) in &image.segments {
            let off = vaddr.checked_sub(RAM_BASE).expect("ELF segment below RAM") as usize;
            assert!(off + data.len() <= RAM_SIZE, "ELF segment outside RAM");
            ram[off..off + data.len()].copy_from_slice(data);
        }
        let cfg_off = (CFG_PA - RAM_BASE) as usize;
        ram[cfg_off..cfg_off + 8].copy_from_slice(&u64::from(cpus).to_le_bytes());
        // SAFETY: `vm` is live, `ram` points to `RAM_SIZE` bytes that live until after `luigi_vm_destroy`.
        let r = unsafe { luigi_mem_map(vm, RAM_BASE, ram.as_mut_ptr(), RAM_SIZE as u64, 0) };
        assert_eq!(r, 0, "luigi_mem_map: {}", last_err());
        let mut vcpus = Vec::new();
        for index in 0..cpus {
            // SAFETY: valid VM handle.
            let vcpu = unsafe { luigi_vcpu_create(vm, index) };
            assert!(!vcpu.is_null(), "luigi_vcpu_create({index}): {}", last_err());
            vcpus.push(Arc::new(VcpuCtl {
                index,
                vcpu: Raw(vcpu),
                state: Mutex::new(CtlState {
                    power: false,
                    idle: false,
                    start: None,
                    irq: false,
                    stop: false,
                }),
                cv: Condvar::new(),
                last_pc: AtomicU64::new(0),
            }));
        }
        let shared = Arc::new(Shared {
            vcpus,
            log: Mutex::new(Vec::new()),
            outcome: Mutex::new(None),
            outcome_cv: Condvar::new(),
            stop: AtomicBool::new(false),
        });
        let mut threads = Vec::new();
        for ctl in &shared.vcpus {
            let s = Arc::clone(&shared);
            let c = Arc::clone(ctl);
            threads.push(
                thread::Builder::new()
                    .name(format!("m7-vcpu-{}", ctl.index))
                    .spawn(move || vcpu_thread(s, c))
                    .expect("spawn vcpu thread"),
            );
        }
        // Wait for every vCPU thread to reach its idle loop before starting CPU 0.
        let deadline = Instant::now() + Duration::from_secs(5);
        for ctl in &shared.vcpus {
            let mut g = ctl.state.lock().unwrap_or_else(|e| e.into_inner());
            while !g.idle {
                let now = Instant::now();
                assert!(now < deadline, "vCPU {} thread did not become idle", ctl.index);
                let (ng, _) = ctl
                    .cv
                    .wait_timeout(g, deadline - now)
                    .unwrap_or_else(|e| e.into_inner());
                g = ng;
            }
        }
        SmpVm {
            vm: Raw(vm),
            ram: backing,
            entry: image.entry,
            shared,
            threads: Some(threads),
        }
    }

    fn run(&mut self) -> Outcome {
        let entry = self.entry;
        let r = post_start(&self.shared.vcpus[0], entry, 0);
        assert_eq!(r, 0, "could not start CPU 0");
        let deadline = Instant::now() + WATCHDOG;
        let outcome = {
            let mut g = self.shared.outcome.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(o) = g.clone() {
                    break o;
                }
                let now = Instant::now();
                if now >= deadline {
                    break Outcome::Timeout;
                }
                let (ng, res) = self
                    .shared
                    .outcome_cv
                    .wait_timeout(g, deadline - now)
                    .unwrap_or_else(|e| e.into_inner());
                g = ng;
                if res.timed_out() && g.is_none() {
                    break Outcome::Timeout;
                }
            }
        };
        if matches!(outcome, Outcome::Timeout) {
            eprintln!("smp watchdog: timeout after {}s, kicking vCPUs", WATCHDOG.as_secs());
        }
        stop_all(&self.shared);
        if let Some(threads) = self.threads.take() {
            for thread in threads {
                let _ = thread.join();
            }
        }
        if matches!(outcome, Outcome::Timeout) {
            for ctl in &self.shared.vcpus {
                eprintln!(
                    "smp watchdog: vCPU {} last_pc={:#x}",
                    ctl.index,
                    ctl.last_pc.load(Ordering::Relaxed)
                );
            }
        }
        outcome
    }

    fn dump(&self) -> String {
        let log = String::from_utf8_lossy(&self.shared.log.lock().unwrap_or_else(|e| e.into_inner())).into_owned();
        let mut out = format!("log:\n{log}\n");
        for ctl in &self.shared.vcpus {
            let mut st = LuigiVcpuState::default();
            // SAFETY: vCPU threads are joined and the handle is valid; reading state is safe.
            let r = unsafe { luigi_vcpu_get_state(ctl.vcpu.0, &mut st) };
            if r == 0 {
                out.push_str(&format!(
                    "cpu {} pc={:#x} x0={:#x} x1={:#x} x2={:#x} pstate={:#x}\n",
                    ctl.index, st.pc, st.x[0], st.x[1], st.x[2], st.pstate
                ));
            } else {
                out.push_str(&format!("cpu {} state error: {}\n", ctl.index, last_err()));
            }
        }
        out
    }
}

impl Drop for SmpVm {
    fn drop(&mut self) {
        if let Some(threads) = self.threads.take() {
            stop_all(&self.shared);
            for thread in threads {
                let _ = thread.join();
            }
        }
        for ctl in &self.shared.vcpus {
            // SAFETY: handle was created by `luigi_vcpu_create` and no thread references it any more.
            unsafe { luigi_vcpu_destroy(ctl.vcpu.0) };
        }
        // SAFETY: `vm` was created by `luigi_vm_create` and is destroyed exactly once after its vCPUs.
        unsafe { luigi_vm_destroy(self.vm.0) };
        let _ = &self.ram;
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

/// The kernels spin at barriers, so with too few host CPUs each round waits for the host scheduler and the full number of
/// rounds takes minutes. Run fewer rounds there.
fn reduced(cpus: u32) -> bool {
    thread::available_parallelism().is_ok_and(|host| host.get() < 2 * cpus as usize)
}

fn build_kernel(name: &str, reduced: bool) -> Vec<u8> {
    let root = workspace_root();
    let m7 = root.join("tests/baremetal/m7");
    let out_dir = root.join("target/luigi/m7-tests");
    std::fs::create_dir_all(&out_dir).expect("cannot create m7 test dir");
    let out_elf = out_dir.join(format!("{name}.elf"));
    let status = Command::new("clang")
        .args([
            "--target=aarch64-none-elf",
            "-march=armv8.1-a",
            "-mgeneral-regs-only",
            "-ffreestanding",
            "-fno-builtin",
            "-nostdlib",
            "-static",
            "-fno-pic",
            "-fno-stack-protector",
            "-O2",
            "-fuse-ld=lld",
        ])
        .args(reduced.then_some("-DM7_REDUCED"))
        .arg("-I")
        .arg(&m7)
        .arg("-T")
        .arg(m7.join("link.ld"))
        .arg(m7.join("start.S"))
        .arg(m7.join("m7_common.c"))
        .arg(m7.join(format!("{name}.c")))
        .arg("-o")
        .arg(&out_elf)
        .status()
        .expect("failed to invoke clang");
    assert!(status.success(), "clang failed building {name}.elf");
    std::fs::read(&out_elf).expect("cannot read compiled kernel ELF")
}

fn run_kernel_test(name: &str, cpus: u32) {
    let guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _ = &guard;
    let elf = build_kernel(name, reduced(cpus));
    let mut vm = SmpVm::new(cpus, &elf);
    let outcome = vm.run();
    if !matches!(outcome, Outcome::Pass { .. }) {
        panic!("{name} with {cpus} vCPUs failed: {}\n{}", outcome.describe(), vm.dump());
    }
}

macro_rules! smp_test {
    ($test:ident, $kernel:literal, $cpus:expr) => {
        #[test]
        #[ignore = "requires /dev/kvm"]
        fn $test() {
            run_kernel_test($kernel, $cpus);
        }
    };
}

smp_test!(smp_boot_2, "smp_boot", 2);
smp_test!(smp_boot_4, "smp_boot", 4);
smp_test!(smp_boot_8, "smp_boot", 8);
smp_test!(litmus_2, "litmus", 2);
smp_test!(litmus_4, "litmus", 4);
smp_test!(litmus_8, "litmus", 8);
smp_test!(atomics_2, "atomics", 2);
smp_test!(atomics_4, "atomics", 4);
smp_test!(atomics_8, "atomics", 8);
smp_test!(tlb_shootdown_2, "tlb_shootdown", 2);
smp_test!(tlb_shootdown_4, "tlb_shootdown", 4);
smp_test!(tlb_shootdown_8, "tlb_shootdown", 8);
smp_test!(quiescent_2, "quiescent", 2);
smp_test!(quiescent_4, "quiescent", 4);
smp_test!(quiescent_8, "quiescent", 8);
smp_test!(smc_2, "smc", 2);
smp_test!(smc_4, "smc", 4);
smp_test!(smc_8, "smc", 8);
smp_test!(ipi_2, "ipi", 2);
smp_test!(ipi_4, "ipi", 4);
smp_test!(ipi_8, "ipi", 8);
smp_test!(code_flush_2, "code_flush", 2);
smp_test!(code_flush_4, "code_flush", 4);
smp_test!(code_flush_8, "code_flush", 8);
