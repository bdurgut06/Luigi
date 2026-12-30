//! `cargo xtask race`: Luigi and TCG boot the same guest and run the same workloads side by side in a terminal UI.
//!
//! Both VMs run at the same time, on separate physical cores, and start every run together. `Race` holds the state and
//! decides what runs next; `vm` drives one QEMU per side; `ui` only draws.

use std::fs::{self, OpenOptions};
use std::io::{self, IsTerminal};
use std::path::Path;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use ratatui::DefaultTerminal;
use ratatui::crossterm::event::{self, Event as TerminalEvent, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};

use crate::guest::{self, Workload};
use crate::{Result, alpine};

mod menu;
mod screen;
mod ui;
mod vm;

use menu::Menu;
use screen::Screen;

pub const USAGE: &str = "usage: cargo xtask race [--smp N] [--memory MIB] [--runs N] [--only NAME,...|boot] \
                         [-c COMMAND]... [--warm-cache] [--start] [--output FILE]";

/// Time between two frames.
const FRAME: Duration = Duration::from_millis(50);
/// Pause between two runs, so that the end of the first can be seen.
const PAUSE: Duration = Duration::from_millis(700);
const MAX_RUNS: u32 = 99;

/// The two contestants. Used as an index, so the order is also that of every pair of values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Luigi,
    Tcg,
}

impl Side {
    const BOTH: [Side; 2] = [Side::Luigi, Side::Tcg];

    fn accel(self) -> &'static str {
        match self {
            Side::Luigi => "luigi",
            Side::Tcg => "tcg",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Side::Luigi => "Luigi",
            Side::Tcg => "TCG",
        }
    }
}

/// Something both sides run and are timed on.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Contest {
    Suite(Workload),
    /// A shell command given with `-c`.
    Command(String),
}

impl Contest {
    fn title(&self) -> &str {
        match self {
            Contest::Suite(workload) => workload.title(),
            Contest::Command(command) => command,
        }
    }

    fn note(&self) -> &'static str {
        match self {
            Contest::Suite(Workload::Coremark) => "integer code",
            Contest::Suite(Workload::Sqlite3) => "300k rows in memory",
            Contest::Suite(Workload::Gzip | Workload::Xz | Workload::Zstd) => "compress 32 MiB",
            Contest::Suite(Workload::Gunzip) => "decompress 32 MiB",
            Contest::Suite(Workload::Sha256) => "hash 32 MiB",
            Contest::Suite(Workload::Awk) => "floating point",
            Contest::Suite(Workload::ForkExec) => "1000 processes",
            Contest::Suite(Workload::ShellLoop) => "100k iterations",
            Contest::Command(_) => "your command",
        }
    }

    /// Whether the guest needs the packages and files of `bench.sh setup`. The rest is part of BusyBox.
    fn needs_tools(&self) -> bool {
        !matches!(
            self,
            Contest::Suite(Workload::Awk | Workload::ForkExec | Workload::ShellLoop)
        )
    }
}

#[derive(Clone, Debug)]
struct Config {
    smp: u32,
    memory_mib: u64,
    runs: u32,
    /// Let Luigi keep its translations between races.
    warm_cache: bool,
    /// Every contest on offer and whether it is selected. The boot always counts.
    contests: Vec<(Contest, bool)>,
}

impl Config {
    fn selected(&self) -> Vec<Contest> {
        let chosen = self.contests.iter().filter(|(_, on)| *on);
        chosen.map(|(contest, _)| contest.clone()).collect()
    }

    fn summary(&self) -> String {
        let cpus = if self.smp == 1 { "vCPU" } else { "vCPUs" };
        let cache = if self.warm_cache { ", translation cache on" } else { "" };
        format!("{} {cpus}, {} MiB{cache}", self.smp, self.memory_mib)
    }
}

#[derive(Debug)]
pub struct Args {
    config: Config,
    start: bool,
    output: Option<String>,
}

pub fn parse(args: &[String]) -> Result<Args> {
    let mut config = Config {
        smp: 1,
        memory_mib: guest::BENCH_MEMORY_MIB,
        runs: 3,
        warm_cache: false,
        contests: Vec::new(),
    };
    let mut only: Option<Vec<Workload>> = None;
    let mut commands = Vec::new();
    let (mut start, mut output) = (false, None);
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--start" => start = true,
            "--warm-cache" => config.warm_cache = true,
            option => {
                let value = it.next().ok_or(USAGE)?;
                match option {
                    "--smp" => config.smp = crate::parse_smp(value)?,
                    "--memory" => config.memory_mib = crate::parse_memory_mib(value)?,
                    "--runs" => {
                        config.runs = value
                            .parse()
                            .ok()
                            .filter(|n| (1..=MAX_RUNS).contains(n))
                            .ok_or_else(|| format!("--runs must be between 1 and {MAX_RUNS}: `{value}`"))?;
                    }
                    "--only" => {
                        let list = only.get_or_insert_with(Vec::new);
                        // The boot is always timed, so naming it only leaves the rest out.
                        for name in value.split(',').map(str::trim).filter(|&name| name != "boot") {
                            let workload =
                                Workload::parse(name).ok_or_else(|| format!("unknown workload `{name}`\n{USAGE}"))?;
                            list.push(workload);
                        }
                    }
                    "-c" if value.trim().is_empty() || value.chars().any(char::is_control) => {
                        return Err(format!("`-c` needs a command without control characters: {value:?}"));
                    }
                    "-c" => commands.push(value.clone()),
                    "--output" => output = Some(value.clone()),
                    _ => return Err(USAGE.into()),
                }
            }
        }
    }
    if config.memory_mib < guest::BENCH_MEMORY_MIB {
        return Err(format!(
            "--memory must be at least {} MiB: the guest's files are in RAM",
            guest::BENCH_MEMORY_MIB
        ));
    }
    let suite = Workload::ALL.into_iter().map(|workload| {
        let on = match &only {
            Some(only) => only.contains(&workload),
            None => commands.is_empty(),
        };
        (Contest::Suite(workload), on)
    });
    config.contests = suite.collect();
    let commands = commands.into_iter().map(|command| (Contest::Command(command), true));
    config.contests.extend(commands);
    Ok(Args { config, start, output })
}

/// What a VM thread reports.
#[derive(Debug)]
enum Event {
    /// QEMU was started.
    Spawned(Instant),
    Console(String),
    /// The current boot stage ended.
    StageDone(Instant),
    /// The guest waits for a job.
    Ready,
    Begun(Instant),
    /// The run ended; an error means that the workload failed, not the VM.
    Ended(Result<Duration>),
    /// The VM cannot be used any more.
    Failed(String),
}

const LOGIN_STAGE: usize = 2;

/// Names of the boot stages, in order. The login prompt ends `LOGIN_STAGE`.
fn stages(contests: &[Contest]) -> &'static [&'static str] {
    const ALL: [&str; 5] = ["Kernel", "Root files", "Services", "Network", "Tools"];
    if contests.iter().any(Contest::needs_tools) {
        &ALL
    } else {
        &ALL[..4]
    }
}

#[derive(Clone, Debug, Default)]
struct Score {
    seconds: Vec<f64>,
    error: Option<String>,
}

impl Score {
    /// The median, unless a run failed.
    fn value(&self) -> Option<f64> {
        match self.error {
            Some(_) => None,
            None => guest::median(&self.seconds),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum State {
    Booting,
    Idle,
    /// Running, with the start time once the guest reported it.
    Running(Option<Instant>),
    Dead(String),
}

/// One side's state.
struct Lane {
    state: State,
    screen: Screen,
    spawned: Instant,
    /// When each finished boot stage ended, since `spawned`.
    stages: Vec<Duration>,
    /// The latest finished run.
    last: Option<Duration>,
    scores: Vec<Score>,
}

impl Lane {
    fn new(contests: usize, now: Instant) -> Self {
        Self {
            state: State::Booting,
            screen: Screen::default(),
            spawned: now,
            stages: Vec::new(),
            last: None,
            scores: vec![Score::default(); contests],
        }
    }

    fn boot_time(&self) -> Option<Duration> {
        self.stages.get(LOGIN_STAGE).copied()
    }

    /// Time since the login prompt was reached, or since QEMU started.
    fn boot_clock(&self, now: Instant) -> Duration {
        self.boot_time().unwrap_or(now.saturating_duration_since(self.spawned))
    }

    /// The time of the current run so far, or of the latest one.
    fn run_clock(&self, now: Instant) -> Duration {
        match self.state {
            State::Running(Some(begin)) => now.saturating_duration_since(begin),
            State::Running(None) => Duration::ZERO,
            _ => self.last.unwrap_or_default(),
        }
    }
}

struct Race {
    config: Config,
    contests: Vec<Contest>,
    lanes: [Lane; 2],
    /// Runs handed out so far; run `step` is attempt `step % runs` of contest `step / runs`.
    step: usize,
    /// The contest and attempt that run now or ran last.
    current: Option<(usize, usize)>,
    started: Instant,
    /// When a side last became idle or died.
    settled: Instant,
    finished: Option<Instant>,
}

impl Race {
    fn new(config: Config, now: Instant) -> Self {
        let contests = config.selected();
        let lanes = Side::BOTH.map(|_| Lane::new(contests.len(), now));
        Self {
            config,
            contests,
            lanes,
            step: 0,
            current: None,
            started: now,
            settled: now,
            finished: None,
        }
    }

    fn lane(&self, side: Side) -> &Lane {
        &self.lanes[side as usize]
    }

    fn total_steps(&self) -> usize {
        self.contests.len() * self.config.runs as usize
    }

    fn update(&mut self, side: Side, event: Event, now: Instant) {
        let contest = self.current.map(|(contest, _)| contest);
        let lane = &mut self.lanes[side as usize];
        match event {
            Event::Spawned(at) => lane.spawned = at,
            Event::Console(text) => lane.screen.feed(&text),
            Event::StageDone(at) => lane.stages.push(at.saturating_duration_since(lane.spawned)),
            Event::Ready => {
                lane.state = State::Idle;
                self.settled = now;
            }
            Event::Begun(at) => lane.state = State::Running(Some(at)),
            Event::Ended(outcome) => {
                let score = contest.and_then(|contest| lane.scores.get_mut(contest));
                match (outcome, score) {
                    (Ok(time), Some(score)) => {
                        score.seconds.push(time.as_secs_f64());
                        lane.last = Some(time);
                    }
                    (Err(error), Some(score)) => score.error = Some(error),
                    (_, None) => {}
                }
            }
            Event::Failed(error) => {
                for score in &mut lane.scores {
                    score.error.get_or_insert_with(|| "the VM stopped".into());
                }
                lane.state = State::Dead(error);
                self.settled = now;
            }
        }
    }

    /// Starts the next run if both sides are free. Returns the contest and the sides that take part.
    fn advance(&mut self, now: Instant) -> Option<(usize, Vec<Side>)> {
        let busy = |lane: &Lane| matches!(lane.state, State::Booting | State::Running(_));
        if self.finished.is_some() || self.lanes.iter().any(busy) || now < self.settled + PAUSE {
            return None;
        }
        while self.step < self.total_steps() {
            let runs = self.config.runs as usize;
            let (contest, attempt) = (self.step / runs, self.step % runs);
            self.step += 1;
            // A dead side has an error in every score.
            let failed = |side: &Side| self.lane(*side).scores[contest].error.is_some();
            let sides: Vec<Side> = Side::BOTH.into_iter().filter(|side| !failed(side)).collect();
            if sides.is_empty() {
                continue;
            }
            self.current = Some((contest, attempt));
            for lane in &mut self.lanes {
                lane.last = None;
            }
            for &side in &sides {
                self.lanes[side as usize].state = State::Running(None);
            }
            return Some((contest, sides));
        }
        self.finished = Some(now);
        None
    }

    /// The results so far: the boot, then every contest.
    fn rows(&self) -> Vec<Row<'_>> {
        let boot = Row {
            title: "Boot to login",
            seconds: Side::BOTH.map(|side| self.lane(side).boot_time().map(|time| time.as_secs_f64())),
            failed: Side::BOTH
                .map(|side| self.lane(side).boot_time().is_none() && matches!(self.lane(side).state, State::Dead(_))),
        };
        let contests = self.contests.iter().enumerate().map(|(i, contest)| Row {
            title: contest.title(),
            seconds: Side::BOTH.map(|side| self.lane(side).scores[i].value()),
            failed: Side::BOTH.map(|side| self.lane(side).scores[i].error.is_some()),
        });
        std::iter::once(boot).chain(contests).collect()
    }

    /// The mean speedup and how many workloads are in it. The boot counts only if nothing else ran.
    fn headline(&self) -> Option<(f64, usize)> {
        let rows = self.rows();
        let speedups: Vec<f64> = rows[1..].iter().filter_map(Row::speedup).collect();
        if self.contests.is_empty() {
            return rows[0].speedup().map(|speedup| (speedup, 0));
        }
        geometric_mean(&speedups).map(|mean| (mean, speedups.len()))
    }

    fn errors(&self) -> Vec<String> {
        let mut errors = Vec::new();
        for side in Side::BOTH {
            let lane = self.lane(side);
            if let State::Dead(error) = &lane.state {
                errors.push(format!("{}: {error}", side.name()));
                continue;
            }
            for (contest, score) in self.contests.iter().zip(&lane.scores) {
                if let Some(error) = &score.error {
                    errors.push(format!("{}, {}: {error}", side.name(), contest.title()));
                }
            }
        }
        errors
    }

    /// The results as Markdown, for a post or an issue.
    fn report(&self, host: &str) -> String {
        let mut out = String::from("| Workload | Luigi | TCG | Luigi is |\n|---|---:|---:|---:|\n");
        for row in self.rows() {
            let time = |side: Side| row.time(side);
            let speedup = row.speedup().map_or_else(|| "—".to_owned(), describe_speedup);
            out += &format!(
                "| {} | {} | {} | {speedup} |\n",
                guest::clean_cell(row.title),
                time(Side::Luigi),
                time(Side::Tcg)
            );
        }
        if let Some((mean, count @ 2..)) = self.headline() {
            out += &format!(
                "\nGeometric mean of the {count} workloads without the boot: Luigi is {}.\n",
                describe_speedup(mean)
            );
        }
        let runs = match self.config.runs {
            _ if self.contests.is_empty() => String::new(),
            1 => " One run each.".to_owned(),
            n => format!(" Median of {n} runs, the boot is a single run."),
        };
        out += &format!(
            "\nAlpine arm64 guest, {}, both VMs at the same time on {host}.{runs}\n",
            self.config.summary()
        );
        if self.finished.is_none() {
            out += "\nThe race was stopped early.\n";
        }
        out
    }
}

struct Row<'a> {
    title: &'a str,
    seconds: [Option<f64>; 2],
    failed: [bool; 2],
}

impl Row<'_> {
    /// How many times faster Luigi is.
    fn speedup(&self) -> Option<f64> {
        match self.seconds {
            [Some(luigi), Some(tcg)] if luigi > 0.0 && tcg > 0.0 => Some(tcg / luigi),
            _ => None,
        }
    }

    fn time(&self, side: Side) -> String {
        match self.seconds[side as usize] {
            Some(seconds) => format!("{seconds:.2} s"),
            None if self.failed[side as usize] => "failed".into(),
            None => "—".into(),
        }
    }
}

fn geometric_mean(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let logs: f64 = values.iter().map(|value| value.ln()).sum();
    Some((logs / values.len() as f64).exp())
}

fn describe_speedup(speedup: f64) -> String {
    if speedup >= 1.0 {
        format!("{speedup:.1}× faster")
    } else {
        format!("{:.1}× slower", 1.0 / speedup)
    }
}

/// What to do after a screen is left.
enum Next {
    Again,
    Quit,
}

fn is_quit(key: &KeyEvent) -> bool {
    let ctrl_c = key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL);
    ctrl_c || matches!(key.code, KeyCode::Char('q') | KeyCode::Esc)
}

/// Waits up to a frame for a key press.
fn next_key() -> Result<Option<KeyEvent>> {
    let failed = |e: io::Error| format!("cannot read the terminal: {e}");
    if !event::poll(FRAME).map_err(failed)? {
        return Ok(None);
    }
    match event::read().map_err(failed)? {
        TerminalEvent::Key(key) if key.kind == KeyEventKind::Press => Ok(Some(key)),
        _ => Ok(None),
    }
}

fn draw(terminal: &mut DefaultTerminal, render: impl FnOnce(&mut ratatui::Frame)) -> Result {
    let drawn = terminal.draw(render);
    drawn.map(|_| ()).map_err(|e| format!("cannot draw: {e}"))
}

/// Lets the user change `config`. Returns false to quit.
fn choose(terminal: &mut DefaultTerminal, config: &mut Config, host: &vm::Host) -> Result<bool> {
    let mut menu = Menu::new(host.cpus_per_side());
    loop {
        draw(terminal, |frame| ui::menu(frame, config, &menu, host))?;
        let Some(key) = next_key()? else { continue };
        if is_quit(&key) {
            return Ok(false);
        }
        if menu.press(key.code, config) {
            return Ok(true);
        }
    }
}

/// Runs one race and shows its results. The race is returned however it ended.
fn compete(terminal: &mut DefaultTerminal, target: &Path, config: &Config, host: &vm::Host) -> Result<(Race, Next)> {
    let mut race = Race::new(config.clone(), Instant::now());
    let (tx, events) = mpsc::channel();
    // Dropping the VMs stops them.
    let mut vms = Some(vm::start(target, config, &race.contests, host, &tx)?);
    let next = loop {
        let now = Instant::now();
        while let Ok((side, event)) = events.try_recv() {
            race.update(side, event, now);
        }
        if let (Some((contest, sides)), Some(vms)) = (race.advance(now), &vms) {
            for side in sides {
                vms.run(side, contest);
            }
        }
        if race.finished.is_some() {
            vms = None;
        }
        draw(terminal, |frame| ui::race(frame, &race, host, now))?;
        match next_key()? {
            Some(key) if is_quit(&key) => break Next::Quit,
            Some(key) if key.code == KeyCode::Char('r') && race.finished.is_some() => break Next::Again,
            _ => {}
        }
    };
    Ok((race, next))
}

pub fn race(root: &Path, target: &Path, mut args: Args) -> Result {
    if !(io::stdin().is_terminal() && io::stdout().is_terminal()) {
        return Err("`race` needs a terminal; `cargo xtask guest-bench` runs the same workloads without one".into());
    }
    OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/kvm")
        .map_err(|e| format!("Luigi needs KVM, but /dev/kvm cannot be opened: {e}"))?;
    // Downloads and builds what is missing while the terminal still shows progress.
    alpine::qemu_command(target, Side::Luigi.accel(), 1, guest::BENCH_MEMORY_MIB, &[])?;
    guest::make_bench_payload(root, target)?;
    let host = vm::Host::detect();

    let mut last = None;
    let mut terminal = ratatui::try_init().map_err(|e| format!("cannot set up the terminal: {e}"))?;
    let result = loop {
        let start = std::mem::take(&mut args.start);
        match if start {
            Ok(true)
        } else {
            choose(&mut terminal, &mut args.config, &host)
        } {
            Ok(true) => {}
            Ok(false) => break Ok(()),
            Err(error) => break Err(error),
        }
        match compete(&mut terminal, target, &args.config, &host) {
            Ok((race, next)) => {
                // Quitting a second race early keeps the results of the first.
                if race.finished.is_some() || last.is_none() {
                    last = Some(race);
                }
                if matches!(next, Next::Quit) {
                    break Ok(());
                }
            }
            Err(error) => break Err(error),
        }
    };
    ratatui::restore();
    result?;

    let Some(race) = last else { return Ok(()) };
    if race.rows().iter().any(|row| row.seconds.iter().any(Option::is_some)) {
        let report = race.report(&host.cpu);
        print!("{report}");
        if let Some(path) = &args.output {
            fs::write(path, &report).map_err(|e| format!("cannot write {path}: {e}"))?;
        }
    }
    let errors = race.errors();
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|&s| s.to_owned()).collect()
    }

    pub(super) fn config(list: &[&str]) -> Config {
        parse(&args(list)).unwrap().config
    }

    #[test]
    fn parses_options() {
        let parsed = parse(&[]).unwrap();
        assert!(!parsed.start);
        assert_eq!(parsed.config.selected().len(), Workload::ALL.len());
        assert_eq!((parsed.config.smp, parsed.config.runs), (1, 3));

        let parsed = parse(&args(&[
            "--only", "awk,gzip", "--start", "--runs", "5", "-c", "ls | wc", "--smp", "4", "--output", "x.md",
        ]))
        .unwrap();
        assert!(parsed.start);
        assert_eq!((parsed.config.smp, parsed.config.runs), (4, 5));
        assert_eq!(parsed.output.as_deref(), Some("x.md"));
        let titles: Vec<String> = parsed.config.selected().iter().map(|c| c.title().to_owned()).collect();
        assert_eq!(titles, ["gzip -6", "awk (FP)", "ls | wc"]);

        assert_eq!(config(&["-c", "true"]).selected().len(), 1);
        assert!(config(&["--only", "boot"]).selected().is_empty());
    }

    #[test]
    fn rejects_bad_options() {
        for bad in [
            &["--runs", "0"][..],
            &["--runs"],
            &["--smp", "65"],
            &["--memory", "512"],
            &["--only", "nope"],
            &["-c", "a\nb"],
            &["-c", ""],
            &["extra"],
        ] {
            assert!(parse(&args(bad)).is_err(), "{bad:?}");
        }
    }

    /// Boots a side with the given time to the login prompt.
    fn boot(race: &mut Race, side: Side, seconds: u64) {
        let start = race.started;
        race.update(side, Event::Spawned(start), start);
        for _ in stages(&race.contests) {
            let at = start + Duration::from_secs(seconds);
            race.update(side, Event::StageDone(at), start);
        }
        race.update(side, Event::Ready, start);
    }

    fn finish(race: &mut Race, side: Side, outcome: Result<u64>, now: Instant) {
        race.update(side, Event::Begun(now), now);
        race.update(side, Event::Ended(outcome.map(Duration::from_secs)), now);
        race.update(side, Event::Ready, now);
    }

    #[test]
    fn runs_every_contest_on_both_sides() {
        let start = Instant::now();
        let mut race = Race::new(config(&["--only", "awk,gzip", "--runs", "3"]), start);
        boot(&mut race, Side::Luigi, 5);
        let later = start + PAUSE;
        assert_eq!(race.advance(later), None, "TCG still boots");
        boot(&mut race, Side::Tcg, 15);
        assert_eq!(race.advance(start), None, "the pause is not over");

        let mut now = later;
        for step in 0..6 {
            assert_eq!(race.advance(now), Some((step / 3, Side::BOTH.to_vec())));
            finish(&mut race, Side::Luigi, Ok(1), now);
            assert_eq!(race.advance(now + PAUSE), None, "TCG still runs");
            finish(&mut race, Side::Tcg, Ok([4, 9, 2][step % 3]), now);
            now += PAUSE;
        }
        assert_eq!(race.advance(now), None);
        assert!(race.finished.is_some());
        assert_eq!(race.rows()[1].seconds, [Some(1.0), Some(4.0)]);
        let (mean, count) = race.headline().unwrap();
        assert!((mean - 4.0).abs() < 1e-9 && count == 2);

        let report = race.report("a CPU");
        assert!(
            report.contains("| Boot to login | 5.00 s | 15.00 s | 3.0× faster |"),
            "{report}"
        );
        assert!(
            report.contains("| gzip -6 | 1.00 s | 4.00 s | 4.0× faster |"),
            "{report}"
        );
        assert!(report.contains("Median of 3 runs"), "{report}");
        assert!(!report.contains("stopped early"), "{report}");
    }

    #[test]
    fn a_failed_workload_is_not_repeated() {
        let start = Instant::now();
        let mut race = Race::new(config(&["--only", "awk", "--runs", "2"]), start);
        boot(&mut race, Side::Luigi, 5);
        boot(&mut race, Side::Tcg, 15);
        let now = start + PAUSE;
        assert!(race.advance(now).is_some());
        finish(&mut race, Side::Luigi, Err("boom".into()), now);
        finish(&mut race, Side::Tcg, Ok(1), now);
        assert_eq!(race.advance(now + PAUSE), Some((0, vec![Side::Tcg])));
        assert_eq!(race.errors(), ["Luigi, awk (FP): boom"]);
        assert_eq!(race.headline(), None);
    }

    #[test]
    fn a_dead_side_does_not_stop_the_other() {
        let start = Instant::now();
        let mut race = Race::new(config(&["--only", "awk", "--runs", "1"]), start);
        race.update(Side::Luigi, Event::Failed("no KVM".into()), start);
        boot(&mut race, Side::Tcg, 15);
        let now = start + PAUSE;
        assert_eq!(race.advance(now), Some((0, vec![Side::Tcg])));
        finish(&mut race, Side::Tcg, Ok(1), now);
        assert_eq!(race.advance(now + PAUSE), None);
        assert!(race.finished.is_some());
        assert!(
            race.report("a CPU")
                .contains("| Boot to login | failed | 15.00 s | — |")
        );
    }

    #[test]
    fn describes_speedups_both_ways() {
        assert_eq!(describe_speedup(2.0), "2.0× faster");
        assert_eq!(describe_speedup(0.5), "2.0× slower");
        assert_eq!(geometric_mean(&[]), None);
    }
}
