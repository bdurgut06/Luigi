//! The architecture suite (`tests/baremetal/arch`) on Luigi: exceptions, system registers, address translation,
//! alignment, debug, timers and the features of ARMv8.0-A to ARMv8.2-A. Each test runs in a VM and a process of its
//! own, because a gap can also make the guest hang.
//!
//! [`KNOWN_GAPS`] lists what Luigi gets wrong today. The test fails if anything else fails, and also if a listed test
//! passes, so the list always tells how far Luigi is from a complete ARMv8.0-A CPU.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use luigi_harness::devices::HarnessDevices;
use luigi_harness::elf;
use luigi_testvec::arch::{FEATURES, Id, IdReg, Need, Version};
use luigi_testvec::arch_suite::{self, LIST_TESTS, Outcome, SELECT_PA, SuiteTest};
use luigi_vmm::{Machine, MachineConfig, StopReason};

/// Tests that fail on Luigi: name and reason.
const KNOWN_GAPS: &[(&str, &str)] = &[
    // Exceptions.
    (
        "exc.hlt_undefined",
        "HLT always stops the VM; without halting debug it is UNDEFINED",
    ),
    (
        "exc.hlt_undefined_el0",
        "the same from EL0, so any guest process can power off the VM",
    ),
    (
        "exc.illegal_return_reserved_mode",
        "ERET to a mode that does not exist goes to EL1h; PSTATE.IL is not modelled",
    ),
    ("exc.illegal_return_to_higher_el", "PSTATE.IL is not modelled"),
    ("exc.illegal_state_from_spsr", "PSTATE.IL is not modelled"),
    (
        "exc.pc_alignment",
        "reported as an Instruction Abort instead of a PC alignment fault",
    ),
    ("exc.sp_alignment_el1", "SCTLR_EL1.SA has no effect (issue #27)"),
    ("exc.sp_alignment_el0", "SCTLR_EL1.SA0 has no effect (issue #27)"),
    // System registers and instructions.
    (
        "sys.sp_el0_undefined_when_in_use",
        "SP_EL0 is accessible with SPSel = 0",
    ),
    (
        "sys.unallocated_instructions_are_undefined",
        "the stub ignores op1 and op2 of most IC, DC and TLBI encodings",
    ),
    (
        "sys.el2_tlbi_is_undefined",
        "TLBI for EL2 runs at EL1, because op1 is ignored",
    ),
    ("sys.isr_el1", "ISR_EL1 is missing"),
    ("sys.rvbar_el1", "RVBAR_EL1 is missing"),
    // Debug (issue #25).
    ("dbg.registers_exist", "the debug registers with op1 = 3 are missing"),
    (
        "dbg.breakpoint_registers",
        "breakpoint and watchpoint registers read 0, and there is only one of each",
    ),
    ("dbg.software_step", "MDSCR_EL1.SS has no effect"),
    ("dbg.hardware_breakpoint", "not implemented"),
    ("dbg.hardware_watchpoint", "not implemented"),
    // Memory.
    (
        "mem.el0_with_mmu_off",
        "a load or store at EL0 with the MMU off never ends",
    ),
    ("mmu.address_size_fault", "TCR_EL1.IPS is ignored"),
    (
        "mmu.par_el1_res1_and_device",
        "PAR_EL1 bit 11 is 0, and Device memory is reported as Inner Shareable",
    ),
    ("align.exclusive", "unaligned load-exclusives do not fault"),
    ("align.ordered", "unaligned LDAR and STLR do not fault"),
    ("align.sctlr_a", "SCTLR_EL1.A has no effect (issue #27)"),
    (
        "align.device_memory",
        "RAM that is mapped as Device memory is treated as Normal memory",
    ),
    ("align.mmu_off", "the same with the MMU off"),
    // Events (issue #26).
    ("event.sevl_wfe", "there is no event register: WFE sleeps like WFI"),
    ("event.sev_wfe", "there is no event register"),
    ("event.event_stream", "CNTKCTL_EL1.EVNTEN has no effect"),
    // Features that work although the ID registers do not advertise them.
    (
        "v81.hierarchical_permission_disable",
        "TCR_EL1.HPD0 works without FEAT_HPDS",
    ),
    ("v82.dc_cvap", "DC CVAP runs without FEAT_DPB"),
    (
        "later.tlbi_outer_shareable_and_range",
        "TLBI ...OS and TLBI R... run without FEAT_TLBIOS and FEAT_TLBIRANGE",
    ),
];

const RAM_BASE: u64 = 0x4000_0000;
/// Enough for the image, and for the addresses up to 0x4300_0000 + 64 KiB that the tests use as plain memory.
const RAM_SIZE: usize = 128 << 20;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2).unwrap().into()
}

/// How long one test may take. Passing tests need well under a second.
const TIME_LIMIT: Duration = Duration::from_secs(10);
/// Tells [`child`] which test to run, and in which image.
const ENV_SELECT: &str = "LUIGI_ARCH_SELECT";
const ENV_IMAGE: &str = "LUIGI_ARCH_IMAGE";

/// Not a test of its own: [`run`] starts this executable again to run one test of the image in `child`.
#[test]
#[ignore = "helper process of the other tests"]
fn child() {
    let (Ok(select), Ok(path)) = (std::env::var(ENV_SELECT), std::env::var(ENV_IMAGE)) else {
        return;
    };
    let image = elf::parse(&std::fs::read(path).unwrap()).expect("invalid ELF");
    let mut vm = Machine::new(MachineConfig {
        ram_base: RAM_BASE,
        ram_size: RAM_SIZE,
        ..MachineConfig::default()
    })
    .expect("cannot create KVM machine");
    for seg in &image.segments {
        vm.write_ram(seg.vaddr, &seg.data);
    }
    vm.write_ram(SELECT_PA, &select.parse::<u32>().unwrap().to_le_bytes());
    vm.context_mut().pc = image.entry;
    // The test harness has started a line already.
    println!();
    let mut devices = HarnessDevices::new(true);
    match vm.run(&mut devices) {
        Ok(StopReason::Stop) => {}
        Ok(other) => println!("  the VM stopped: {other:?}"),
        Err(e) => println!("  the VM failed: {e}"),
    }
}

/// Boots the image with test `select` and returns its output, followed by a line about any abnormal end.
fn run(image: &Path, select: u32) -> String {
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--ignored", "--exact", "child", "--nocapture"])
        .env(ENV_SELECT, select.to_string())
        .env(ENV_IMAGE, image)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("cannot start the helper process");
    let start = Instant::now();
    let mut hung = false;
    // The output is at most a few kilobytes, so the pipes do not fill up while nobody reads them.
    while child.try_wait().unwrap().is_none() {
        if start.elapsed() > TIME_LIMIT {
            hung = true;
            child.kill().unwrap();
            break;
        }
        thread::sleep(Duration::from_millis(5));
    }
    let output = child.wait_with_output().unwrap();
    let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
    if hung {
        text.push_str(&format!("  no end after {TIME_LIMIT:?}\n"));
    } else if !output.status.success() {
        text.push_str(&String::from_utf8_lossy(&output.stderr));
    }
    text
}

/// The lines that the guest printed, without those of the test harness.
fn guest_lines(output: &str) -> String {
    output
        .lines()
        .filter(|l| l.starts_with("  "))
        .map(|l| format!("{}\n", l.trim_end()))
        .collect()
}

fn run_all(image: &Path) -> Vec<(SuiteTest, Outcome, String)> {
    let tests = arch_suite::parse_list(&run(image, LIST_TESTS));
    assert!(tests.len() > 100, "only {} tests in the image", tests.len());
    let next = AtomicUsize::new(0);
    let threads = thread::available_parallelism().map_or(1, |n| (n.get() / 2).clamp(1, 8));
    let mut results: Vec<(usize, Outcome, String)> = thread::scope(|s| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= tests.len() {
                            return done;
                        }
                        let output = run(image, i as u32);
                        done.push((i, arch_suite::outcome(&output), guest_lines(&output)));
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().expect("a test panicked"))
            .collect()
    });
    results.sort_by_key(|r| r.0);
    results
        .into_iter()
        .map(|(i, outcome, output)| (tests[i].clone(), outcome, output))
        .collect()
}

#[test]
#[ignore = "requires /dev/kvm and clang+lld"]
fn architecture_suite() {
    let path = arch_suite::build(&root(), &root().join("target/luigi/arch-kvm")).unwrap();
    let results = run_all(&path);
    let messages = arch_suite::compare(&results, KNOWN_GAPS);

    let count = |o| results.iter().filter(|r| r.1 == o).count();
    println!(
        "{} tests: {} pass, {} fail, {} skipped",
        results.len(),
        count(Outcome::Pass),
        count(Outcome::Fail),
        count(Outcome::Skip)
    );
    assert!(
        messages.is_empty(),
        "{} problems\n{}",
        messages.len(),
        messages.join("\n")
    );
}

/// `luigi_testvec::arch` assumes values for the ID registers that the stub returns as literals.
#[test]
#[ignore = "requires /dev/kvm"]
fn id_registers_match_the_feature_table() {
    // MRS of each register into x1 to x8.
    let regs: [(IdReg, u32); 8] = [
        (IdReg::Pfr0, 0xd538_0400),
        (IdReg::Pfr1, 0xd538_0420),
        (IdReg::Dfr0, 0xd538_0500),
        (IdReg::Isar0, 0xd538_0600),
        (IdReg::Isar1, 0xd538_0620),
        (IdReg::Mmfr0, 0xd538_0700),
        (IdReg::Mmfr1, 0xd538_0720),
        (IdReg::Mmfr2, 0xd538_0740),
    ];
    let mut code: Vec<u32> = regs.iter().zip(1..).map(|(r, rt)| r.1 | rt).collect();
    code.push(0xd420_0000); // brk #0
    let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut vm = Machine::new(MachineConfig {
        ram_base: RAM_BASE,
        ram_size: 16 << 20,
        trap_brk_to_host: true,
        ..MachineConfig::default()
    })
    .expect("cannot create KVM machine");
    vm.write_ram(RAM_BASE, &bytes);
    vm.context_mut().pc = RAM_BASE;
    let stop = vm.run(&mut HarnessDevices::new(false)).unwrap();
    assert!(matches!(stop, StopReason::Brk { imm: 0, .. }), "{stop:?}");
    for ((reg, _), x) in regs.iter().zip(1..) {
        assert_eq!(vm.context().regs[x], reg.value(), "{reg:?}");
    }
}

/// Every feature with an ID register field that is in scope and not covered by test vectors has a test in the suite.
#[test]
#[ignore = "requires /dev/kvm and clang+lld"]
fn every_system_feature_has_a_test() {
    /// Features without a test, because EL1 software cannot see a difference.
    const INVISIBLE: &[&str] = &[
        "FEAT_CSV2",
        "FEAT_CSV3",
        "FEAT_HPDS2",
        "FEAT_IESB",
        "FEAT_LSMAOC",
        "FEAT_Debugv8p1",
        "FEAT_Debugv8p2",
        "FEAT_PMUv3p1",
        "FEAT_ASMv8p2",
        "FEAT_LPA",
        "FEAT_TGran4K",
    ];
    let path = arch_suite::build(&root(), &root().join("target/luigi/arch-list")).unwrap();
    let tests = arch_suite::parse_list(&run(&path, LIST_TESTS));
    for f in FEATURES {
        let needs_test = f.llvm.is_empty() && !matches!(f.need, Need::OutOfScope(_)) && f.id != Id::None;
        if needs_test && !INVISIBLE.contains(&f.name) {
            assert!(
                tests.iter().any(|t| t.feature.name == f.name),
                "{} ({}) has no test",
                f.name,
                f.version.name()
            );
        }
    }
    assert!(FEATURES.iter().any(|f| f.version == Version::V8_2));
}
