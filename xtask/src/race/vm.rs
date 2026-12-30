//! One QEMU per side, each driven by its own thread.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use super::{Config, Contest, Event, Side};
use crate::linux::Console;
use crate::{Result, alpine, guest};

const BOOT_TIMEOUT: Duration = Duration::from_secs(300);
const COMMAND_TIMEOUT: Duration = Duration::from_secs(600);

/// What the race needs to know about this machine.
pub struct Host {
    pub cpu: String,
    /// The CPUs each side runs on, or none if they cannot be split.
    pub pins: Option<[Vec<u32>; 2]>,
}

impl Host {
    pub fn detect() -> Self {
        let info = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
        let cpu = info
            .lines()
            .find_map(|line| line.strip_prefix("model name")?.split_once(": "));
        let cpu = cpu.map_or("this machine", |(_, name)| name);
        // "AMD Ryzen 7 8845HS w/ Radeon 780M Graphics"
        let cpu = cpu.split(" w/ ").next().unwrap_or(cpu).trim().to_owned();
        let taskset = Command::new("taskset").arg("--version").output();
        let pins = match taskset {
            Ok(output) if output.status.success() => split_cores(physical_cores()),
            _ => None,
        };
        Self { cpu, pins }
    }

    /// Host CPUs that one side can use.
    pub fn cpus_per_side(&self) -> u32 {
        match &self.pins {
            Some(pins) => pins[0].len() as u32,
            None => thread::available_parallelism().map_or(1, |n| (n.get() / 2).max(1) as u32),
        }
    }
}

/// Parses a list such as `0-3,8`.
fn parse_cpu_list(text: &str) -> BTreeSet<u32> {
    let ranges = text.trim().split(',').filter_map(|range| {
        let (first, last) = range.split_once('-').unwrap_or((range, range));
        Some(first.parse().ok()?..=last.parse().ok()?)
    });
    ranges.flatten().collect()
}

/// The usable CPUs grouped by physical core, each with a number that is larger for faster cores.
fn physical_cores() -> Vec<(u64, Vec<u32>)> {
    let status = fs::read_to_string("/proc/self/status").unwrap_or_default();
    let allowed = status.lines().find_map(|line| line.strip_prefix("Cpus_allowed_list:"));
    let allowed = parse_cpu_list(allowed.unwrap_or(""));
    let mut cores = Vec::new();
    let mut seen: BTreeSet<u32> = BTreeSet::new();
    for &cpu in &allowed {
        if seen.contains(&cpu) {
            continue;
        }
        let read = |name: &str| fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/{name}")).ok();
        let siblings = read("topology/thread_siblings_list").map_or_else(BTreeSet::new, |s| parse_cpu_list(&s));
        let mut threads: Vec<u32> = siblings.intersection(&allowed).copied().collect();
        if threads.is_empty() {
            threads.push(cpu);
        }
        seen.extend(&threads);
        let speed = ["cpufreq/amd_pstate_prefcore_ranking", "cpufreq/cpuinfo_max_freq"]
            .into_iter()
            .find_map(|name| read(name)?.trim().parse().ok());
        cores.push((speed.unwrap_or(0), threads));
    }
    cores
}

/// Gives both sides the same number of cores, and about the same mix of fast and slow ones.
fn split_cores(mut cores: Vec<(u64, Vec<u32>)>) -> Option<[Vec<u32>; 2]> {
    if cores.len() < 2 {
        return None;
    }
    // Cores with more threads first: performance cores come before efficiency cores.
    cores.sort_by_key(|(speed, threads)| std::cmp::Reverse((threads.len(), *speed)));
    let mut sides = [Vec::new(), Vec::new()];
    for (i, [better, other]) in cores.as_chunks::<2>().0.iter().enumerate() {
        // The better core of a pair goes to each side in turn.
        sides[i % 2].extend(&better.1);
        sides[(i + 1) % 2].extend(&other.1);
    }
    sides.iter_mut().for_each(|side| side.sort_unstable());
    Some(sides)
}

/// Runs `command` on the given CPUs only. `taskset` replaces itself with it, so the process ID stays the same.
fn pin(command: &Command, cpus: &[u32]) -> Command {
    let list: Vec<String> = cpus.iter().map(u32::to_string).collect();
    let mut pinned = Command::new("taskset");
    pinned.arg("-c").arg(list.join(","));
    pinned.arg(command.get_program()).args(command.get_args());
    pinned
}

/// The two running VMs. Dropping this stops both.
pub struct Vms {
    jobs: [Sender<usize>; 2],
    cancel: Arc<AtomicBool>,
    threads: Vec<JoinHandle<()>>,
}

impl Vms {
    /// Starts a contest. The result arrives as an event.
    pub fn run(&self, side: Side, contest: usize) {
        // If the thread is gone, it has sent `Event::Failed`.
        let _ = self.jobs[side as usize].send(contest);
    }
}

impl Drop for Vms {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        // Replacing the senders ends the threads that wait for a job.
        self.jobs = [mpsc::channel().0, mpsc::channel().0];
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

struct Vm {
    side: Side,
    command: Command,
    /// QEMU's own messages.
    log: PathBuf,
    contests: Vec<Contest>,
    cancel: Arc<AtomicBool>,
    events: Sender<(Side, Event)>,
}

pub fn start(
    target: &Path,
    config: &Config,
    contests: &[Contest],
    host: &Host,
    events: &Sender<(Side, Event)>,
) -> Result<Vms> {
    let dir = target.join("race");
    let cache = dir.join("cache");
    fs::create_dir_all(&cache).map_err(|e| format!("cannot create {}: {e}", cache.display()))?;
    let payload = target.join("guest-bench-payload.tar");
    let cancel = Arc::new(AtomicBool::new(false));

    // Everything that can fail comes before the first thread.
    let mut vms = Vec::new();
    for side in Side::BOTH {
        let mut command = alpine::qemu_command(target, side.accel(), config.smp, config.memory_mib, &[&payload])?;
        if let Some(pins) = &host.pins {
            command = pin(&command, &pins[side as usize]);
        }
        let cache = if config.warm_cache {
            cache.as_os_str()
        } else {
            "off".as_ref()
        };
        command.env("LUIGI_CACHE_DIR", cache);
        vms.push(Vm {
            side,
            command,
            log: dir.join(format!("{}.log", side.accel())),
            contests: contests.to_vec(),
            cancel: Arc::clone(&cancel),
            events: events.clone(),
        });
    }
    let mut threads = Vec::new();
    let jobs = [0, 1].map(|_| mpsc::channel());
    let senders = jobs.each_ref().map(|(sender, _)| sender.clone());
    for (vm, (_, jobs)) in vms.into_iter().zip(jobs) {
        threads.push(thread::spawn(move || vm.drive(&jobs)));
    }
    Ok(Vms {
        jobs: senders,
        cancel,
        threads,
    })
}

impl Vm {
    fn send(&self, event: Event) {
        // The receiver is gone only when the race is over.
        let _ = self.events.send((self.side, event));
    }

    fn drive(mut self, jobs: &Receiver<usize>) {
        if let Err(mut error) = self.serve(jobs) {
            let log = fs::read_to_string(&self.log).unwrap_or_default();
            if !log.trim().is_empty() {
                error = format!("{}\n{error}", log.trim());
            }
            self.send(Event::Failed(error));
        }
    }

    fn serve(&mut self, jobs: &Receiver<usize>) -> Result {
        let mut console = self.boot()?;
        self.send(Event::Ready);
        while let Ok(contest) = jobs.recv() {
            let outcome = self.run(&mut console, contest);
            if let Ok(Some(status)) = console.child.try_wait() {
                let error = outcome.err().unwrap_or_default();
                return Err(format!("QEMU stopped: {status}\n{error}"));
            }
            self.send(Event::Ended(outcome));
            self.send(Event::Ready);
        }
        Ok(())
    }

    /// Reports the end of each of the stages that `super::stages` names.
    fn boot(&mut self) -> Result<Console> {
        let log = File::create(&self.log).map_err(|e| format!("cannot create {}: {e}", self.log.display()))?;
        let command = std::mem::replace(&mut self.command, Command::new("true"));
        let mut console = Console::start_with_stderr(command, Stdio::from(log))?;
        self.send(Event::Spawned(console.start));
        console.echo = false;
        console.cancel = Some(Arc::clone(&self.cancel));
        let (side, events) = (self.side, self.events.clone());
        console.tap = Some(Box::new(move |text| {
            let _ = events.send((side, Event::Console(text.to_owned())));
        }));

        let stage_done = || self.send(Event::StageDone(Instant::now()));
        console.wait_until(BOOT_TIMEOUT, "console output", |text| (!text.is_empty()).then_some(()))?;
        stage_done();
        console.wait_for(0, "OpenRC", BOOT_TIMEOUT)?;
        stage_done();
        let login = alpine::wait_for_login(&mut console)?;
        stage_done();
        // From here on the console shows only the commands typed by this program.
        console.tap = None;
        let network = alpine::open_shell(&mut console, login)?;
        let needs_tools = self.contests.iter().any(Contest::needs_tools);
        if needs_tools && network.status != 0 {
            return Err(format!("no network in the guest:\n{}", network.output));
        }
        stage_done();
        if needs_tools {
            guest::set_up_bench(&mut console)?;
            stage_done();
        } else {
            let unpack = "mkdir -p /tmp/guest && cd /tmp/guest && tar x </dev/vdb";
            alpine::run_isolated(&mut console, unpack, BOOT_TIMEOUT)?;
        }
        Ok(console)
    }

    fn run(&self, console: &mut Console, contest: usize) -> Result<Duration> {
        let begun = |at| self.send(Event::Begun(at));
        let outcome = match &self.contests[contest] {
            Contest::Suite(workload) => guest::run_workload(console, *workload, begun)?,
            Contest::Command(command) => {
                let outcome = alpine::run_isolated_with(console, command, COMMAND_TIMEOUT, begun)?;
                outcome.check()?;
                outcome
            }
        };
        Ok(outcome.elapsed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cpu_lists() {
        assert_eq!(Vec::from_iter(parse_cpu_list("0-2,8\n")), [0, 1, 2, 8]);
        assert!(parse_cpu_list("").is_empty());
    }

    #[test]
    fn splits_cores_evenly() {
        // Two fast and one slow core with two threads, two cores with one.
        let cores = vec![
            (5, vec![0, 1]),
            (3, vec![2, 3]),
            (5, vec![4, 5]),
            (2, vec![6]),
            (2, vec![7]),
            (3, vec![8, 9]),
            (1, vec![10]),
        ];
        assert_eq!(split_cores(cores), Some([vec![0, 1, 6, 8, 9], vec![2, 3, 4, 5, 7]]));
        assert_eq!(split_cores(vec![(1, vec![0, 1])]), None);
    }

    #[test]
    fn pins_with_taskset() {
        let mut command = Command::new("qemu");
        command.args(["-smp", "1"]);
        let pinned = pin(&command, &[0, 1, 4]);
        let args: Vec<_> = pinned.get_args().collect();
        assert_eq!(pinned.get_program(), "taskset");
        assert_eq!(args, ["-c", "0,1,4", "qemu", "-smp", "1"]);
    }
}
