//! Draws the menu, the race and its results. Nothing here changes any state.

use std::collections::HashMap;
use std::env;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use ratatui::Frame;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Layout, Margin, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Paragraph, Wrap};

use super::menu::{Menu, Setting};
use super::vm::Host;
use super::{Config, Lane, Race, Row, Side, State, describe_speedup, stages};

const SURFACE: Color = Color::Rgb(0x0f, 0x14, 0x12);
const TRACK: Color = Color::Rgb(0x22, 0x2b, 0x27);
const BORDER: Color = Color::Rgb(0x3a, 0x47, 0x41);
const FAINT: Color = Color::Rgb(0x66, 0x75, 0x6d);
const MUTED: Color = Color::Rgb(0x98, 0xa7, 0x9f);
const INK: Color = Color::Rgb(0xe8, 0xee, 0xea);
const WARNING: Color = Color::Rgb(0xe5, 0xb5, 0x4a);

/// Colours of the two sides. They also differ for colour-blind viewers, and every bar has a name beside it.
const FILL: [Color; 2] = [Color::Rgb(0x35, 0xb8, 0x5e), Color::Rgb(0x4a, 0x86, 0xf0)];
/// The same hues, lighter, for large digits and names.
const BRIGHT: [Color; 2] = [Color::Rgb(0x6c, 0xe0, 0x8f), Color::Rgb(0x8d, 0xb5, 0xff)];

const MIN_WIDTH: u16 = 80;
const MIN_HEIGHT: u16 = 24;
/// Rows of a panel with large digits: border, title, gap, digits, gap, status, border.
const PANEL_HEIGHT: u16 = 11;
const SMALL_PANEL_HEIGHT: u16 = 4;
/// How long the bars of the results take to grow.
const REVEAL: Duration = Duration::from_millis(900);

fn fg(color: Color) -> Style {
    Style::new().fg(color)
}

fn bold(color: Color) -> Style {
    fg(color).add_modifier(Modifier::BOLD)
}

// ---- Terminal colours ----

fn has_truecolor() -> bool {
    static TRUECOLOR: OnceLock<bool> = OnceLock::new();
    *TRUECOLOR.get_or_init(|| {
        let var = |name| env::var(name).unwrap_or_default();
        let term = var("TERM");
        matches!(var("COLORTERM").as_str(), "truecolor" | "24bit")
            || ["direct", "kitty", "ghostty", "alacritty", "foot", "wezterm"]
                .iter()
                .any(|name| term.contains(name))
    })
}

/// The nearest colour of the 256-colour palette's cube and grey ramp.
fn to_indexed(color: Color) -> Color {
    let Color::Rgb(r, g, b) = color else { return color };
    let distance = |x: [u8; 3]| -> u32 {
        let pairs = [(x[0], r), (x[1], g), (x[2], b)];
        pairs.iter().map(|&(a, b)| u32::from(a.abs_diff(b)).pow(2)).sum()
    };
    const LEVELS: [u8; 6] = [0, 95, 135, 175, 215, 255];
    let cube = (0..216u8).map(|i| {
        let level = |n: u8| LEVELS[usize::from(n % 6)];
        (16 + i, [level(i / 36), level(i / 6), level(i)])
    });
    let greys = (0..24u8).map(|i| (232 + i, [8 + 10 * i; 3]));
    let nearest = cube.chain(greys).min_by_key(|&(_, rgb)| distance(rgb));
    nearest.map_or(color, |(index, _)| Color::Indexed(index))
}

fn reduce_colors(buffer: &mut Buffer) {
    // A frame has few colours but thousands of cells.
    let mut known = HashMap::new();
    let mut reduce = |color| *known.entry(color).or_insert_with(|| to_indexed(color));
    for cell in &mut buffer.content {
        cell.fg = reduce(cell.fg);
        cell.bg = reduce(cell.bg);
    }
}

// ---- Large characters ----

/// A 3×5 bitmap font; every pixel is two columns wide.
fn glyph(ch: char) -> [&'static str; 5] {
    match ch {
        '0' => ["###", "#.#", "#.#", "#.#", "###"],
        '1' => ["##.", ".#.", ".#.", ".#.", "###"],
        '2' => ["###", "..#", "###", "#..", "###"],
        '3' => ["###", "..#", "###", "..#", "###"],
        '4' => ["#.#", "#.#", "###", "..#", "..#"],
        '5' => ["###", "#..", "###", "..#", "###"],
        '6' => ["###", "#..", "###", "#.#", "###"],
        '7' => ["###", "..#", "..#", "..#", "..#"],
        '8' => ["###", "#.#", "###", "#.#", "###"],
        '9' => ["###", "#.#", "###", "..#", "###"],
        '.' => [".", ".", ".", ".", "#"],
        '×' => ["...", "#.#", ".#.", "#.#", "..."],
        'L' => ["#..", "#..", "#..", "#..", "###"],
        'U' => ["#.#", "#.#", "#.#", "#.#", "###"],
        'I' => ["#", "#", "#", "#", "#"],
        'G' => ["###", "#..", "#.#", "#.#", "###"],
        'T' => ["###", ".#.", ".#.", ".#.", ".#."],
        'C' => ["###", "#..", "#..", "#..", "###"],
        _ => ["", "", "", "", ""],
    }
}

fn large_width(text: &str) -> u16 {
    let glyphs = text.chars().map(|ch| 2 * glyph(ch)[0].len() as u16 + 2);
    glyphs.sum::<u16>().saturating_sub(2)
}

fn large(buffer: &mut Buffer, x: u16, y: u16, text: &str, color: Color) {
    let mut left = x;
    for ch in text.chars() {
        let rows = glyph(ch);
        for (dy, row) in (0u16..).zip(rows) {
            for (dx, pixel) in (0u16..).zip(row.chars()) {
                if pixel == '#' {
                    buffer.set_string(left + 2 * dx, y + dy, "██", fg(color));
                }
            }
        }
        left += 2 * rows[0].len() as u16 + 2;
    }
}

// ---- Small parts ----

fn seconds(time: Duration) -> String {
    format!("{:.2}", time.as_secs_f64())
}

fn clock(time: Duration) -> String {
    format!("{:02}:{:02}", time.as_secs() / 60, time.as_secs() % 60)
}

fn shorten(text: &str, width: usize) -> String {
    if text.chars().count() <= width {
        return text.to_owned();
    }
    let kept: String = text.chars().take(width.saturating_sub(1)).collect();
    kept + "…"
}

fn spinner(now: Instant, since: Instant) -> char {
    const FRAMES: [char; 8] = ['⣷', '⣯', '⣟', '⡿', '⢿', '⣻', '⣽', '⣾'];
    let tick = now.saturating_duration_since(since).as_millis() / 100;
    FRAMES[tick as usize % FRAMES.len()]
}

/// The end of the time axis: the first round number that is not below `value`.
fn axis_end(value: f64) -> f64 {
    let mut decade = 1.0;
    loop {
        for step in [1.0, 2.0, 3.0, 5.0, 8.0] {
            if value <= step * decade {
                return step * decade;
            }
        }
        decade *= 10.0;
    }
}

/// Columns of a bar; a bar that is not empty has at least one.
fn bar_length(fraction: f64, width: u16) -> u16 {
    if fraction <= 0.0 {
        return 0;
    }
    ((fraction.min(1.0) * f64::from(width)).round() as u16).clamp(1.min(width), width)
}

fn bar(buffer: &mut Buffer, x: u16, y: u16, length: u16, color: Color) {
    buffer.set_string(x, y, "▇".repeat(usize::from(length)), fg(color));
}

fn header(frame: &mut Frame, area: Rect, race: &Race, now: Instant) {
    let end = race.finished.unwrap_or(now);
    let left = Line::from(vec![
        Span::styled("Luigi", bold(BRIGHT[0])),
        Span::styled(" vs ", fg(MUTED)),
        Span::styled("TCG", bold(BRIGHT[1])),
        Span::styled(format!("   Alpine arm64, {}", race.config.summary()), fg(MUTED)),
    ]);
    frame.render_widget(left, area);
    let elapsed = clock(end.saturating_duration_since(race.started));
    frame.render_widget(Line::styled(elapsed, fg(MUTED)).right_aligned(), area);
}

fn keys(frame: &mut Frame, area: Rect, keys: &[(&str, &str)]) {
    let mut spans = Vec::new();
    for (key, action) in keys {
        spans.push(Span::styled(*key, bold(INK)));
        spans.push(Span::styled(format!(" {action}   "), fg(MUTED)));
    }
    frame.render_widget(Line::from(spans), area);
}

/// Prepares the background. Returns the area to draw in, or none if the terminal is too small.
fn begin(frame: &mut Frame) -> Option<Rect> {
    let area = frame.area();
    frame.render_widget(Block::new().style(Style::new().bg(SURFACE).fg(INK)), area);
    if area.width < MIN_WIDTH || area.height < MIN_HEIGHT {
        let text = format!(
            "This needs {MIN_WIDTH}×{MIN_HEIGHT} characters; the terminal has {}×{}. A running race goes on.",
            area.width, area.height
        );
        frame.render_widget(Paragraph::new(text).wrap(Wrap { trim: true }), area);
        return None;
    }
    Some(area.inner(Margin::new(2, 0)))
}

fn end(frame: &mut Frame) {
    if !has_truecolor() {
        reduce_colors(frame.buffer_mut());
    }
}

// ---- Menu ----

pub fn menu(frame: &mut Frame, config: &Config, menu: &Menu, host: &Host) {
    if let Some(area) = begin(frame) {
        draw_menu(frame, area, config, menu, host);
    }
    end(frame);
}

fn draw_menu(frame: &mut Frame, area: Rect, config: &Config, menu: &Menu, host: &Host) {
    let roomy = area.height >= 30;
    let [_, logo, _, intro, _, lists, help, footer] = Layout::vertical([
        Constraint::Length(if roomy { 2 } else { 1 }),
        Constraint::Length(5),
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Length(if roomy { 2 } else { 1 }),
        Constraint::Fill(1),
        Constraint::Length(if roomy { 2 } else { 1 }),
        Constraint::Length(1),
    ])
    .areas(area);

    let buffer = frame.buffer_mut();
    let versus = logo.x + large_width("LUIGI") + 4;
    large(buffer, logo.x, logo.y, "LUIGI", BRIGHT[0]);
    buffer.set_string(versus, logo.y + 2, "vs", fg(MUTED));
    large(buffer, versus + 6, logo.y, "TCG", BRIGHT[1]);

    let text = "Two arm64 emulators boot the same Linux and run the same programs, side by side.";
    frame.render_widget(Line::styled(shorten(text, area.width.into()), fg(INK)), intro);

    let [left, right] = Layout::horizontal([Constraint::Length(46), Constraint::Fill(1)]).areas(lists);
    let selected = config.contests.iter().filter(|(_, on)| *on).count();
    let mut lines = vec![Line::from(vec![
        Span::styled("Workloads", bold(INK)),
        Span::styled(format!("  {selected} of {}", config.contests.len()), fg(MUTED)),
    ])];
    // Keep the cursor visible if commands make the list longer than the screen.
    let visible = usize::from(left.height).saturating_sub(1);
    let first = (menu.cursor.min(config.contests.len() - 1) + 1).saturating_sub(visible);
    for (i, (contest, on)) in config.contests.iter().enumerate().skip(first).take(visible) {
        let here = menu.cursor == i;
        let title = shorten(contest.title(), 20);
        lines.push(Line::from(vec![
            Span::styled(if here { "› " } else { "  " }, bold(INK)),
            Span::styled(if *on { "■ " } else { "□ " }, fg(if *on { FILL[0] } else { FAINT })),
            Span::styled(
                format!("{title:<21}"),
                if here {
                    bold(INK)
                } else {
                    fg(if *on { INK } else { MUTED })
                },
            ),
            Span::styled(contest.note(), fg(if *on { MUTED } else { FAINT })),
        ]));
    }
    frame.render_widget(Paragraph::new(lines), left);

    let mut lines = vec![Line::styled("Settings", bold(INK))];
    for setting in Setting::ALL {
        let here = menu.setting(config) == Some(setting);
        let value = setting.value(config);
        let value = if here {
            format!("‹ {value} ›")
        } else {
            format!("  {value}")
        };
        lines.push(Line::from(vec![
            Span::styled(if here { "› " } else { "  " }, bold(INK)),
            Span::styled(
                format!("{:<18}", setting.label()),
                if here { bold(INK) } else { fg(MUTED) },
            ),
            Span::styled(value, if here { bold(INK) } else { fg(INK) }),
        ]));
    }
    lines.push(Line::default());
    lines.push(Line::styled(format!("  {}", shorten(&host.cpu, 28)), fg(MUTED)));
    let pinning = match &host.pins {
        Some(pins) => format!("  Each VM has its own {} CPUs", pins[0].len()),
        None => "  The VMs share all CPUs".into(),
    };
    lines.push(Line::styled(pinning, fg(MUTED)));
    frame.render_widget(Paragraph::new(lines), right);

    let text = match menu.setting(config) {
        Some(setting) => setting.help(),
        None if selected == 0 => "Nothing selected: only the boot is timed.",
        None => "The boot to the login prompt is always timed.",
    };
    frame.render_widget(Line::styled(text, fg(MUTED)), help);
    keys(
        frame,
        footer,
        &[
            ("Enter", "start"),
            ("↑↓", "move"),
            ("Space", "select"),
            ("a", "all or none"),
            ("←→", "change"),
            ("q", "quit"),
        ],
    );
}

// ---- Race ----

pub fn race(frame: &mut Frame, race: &Race, host: &Host, now: Instant) {
    if let Some(area) = begin(frame) {
        let [_, top, _, body, _, footer] = Layout::vertical([
            Constraint::Length(if area.height >= 30 { 1 } else { 0 }),
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Fill(1),
            Constraint::Length(1),
            Constraint::Length(1),
        ])
        .areas(area);
        header(frame, top, race, now);
        match race.finished {
            Some(finished) => {
                draw_results(frame, body, race, host, now.saturating_duration_since(finished));
                keys(frame, footer, &[("r", "race again"), ("q", "quit and print the table")]);
            }
            None => {
                if race.current.is_none() {
                    draw_boot(frame, body, race, now);
                } else {
                    draw_runs(frame, body, race, now);
                }
                draw_progress(frame, footer, race);
            }
        }
    }
    end(frame);
}

fn draw_progress(frame: &mut Frame, area: Rect, race: &Race) {
    let [left, right] = Layout::horizontal([Constraint::Fill(1), Constraint::Length(10)]).areas(area);
    if race.current.is_none() {
        let text = "Loading. Both VMs boot at the same time; the clock stops at the login prompt.";
        frame.render_widget(Line::styled(shorten(text, left.width.into()), fg(MUTED)), left);
    } else {
        // The run in progress is not done yet.
        let busy = race.lanes.iter().any(|lane| matches!(lane.state, State::Running(_)));
        let done = race.step - usize::from(busy);
        let total = race.total_steps();
        let label = format!("{done} of {total} runs done");
        let width = left.width.saturating_sub(label.len() as u16 + 4);
        let buffer = frame.buffer_mut();
        buffer.set_string(left.x, left.y, "━".repeat(width.into()), fg(TRACK));
        let filled = bar_length(done as f64 / total as f64, width);
        buffer.set_string(left.x, left.y, "━".repeat(filled.into()), fg(INK));
        buffer.set_string(left.x + width + 2, left.y, label, fg(MUTED));
    }
    let quit = Line::from(vec![Span::styled("q", bold(INK)), Span::styled(" quit", fg(MUTED))]);
    frame.render_widget(quit.right_aligned(), right);
}

/// Draws a side's frame and returns the area inside.
fn panel(frame: &mut Frame, area: Rect, side: Side, detail: &str) -> Rect {
    let mut title = vec![Span::styled(format!(" {} ", side.name()), bold(BRIGHT[side as usize]))];
    if !detail.is_empty() {
        title.push(Span::styled(format!("{detail} "), fg(MUTED)));
    }
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(fg(BORDER))
        .title(Line::from(title));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    inner.inner(Margin::new(1, 0))
}

fn halves(area: Rect) -> [Rect; 2] {
    Layout::horizontal([Constraint::Fill(1), Constraint::Fill(1)])
        .spacing(1)
        .areas(area)
}

fn draw_error(frame: &mut Frame, area: Rect, error: &str) {
    let text = Paragraph::new(format!("× The VM stopped\n{error}"));
    frame.render_widget(text.style(fg(WARNING)).wrap(Wrap { trim: true }), area);
}

/// A large time with its unit, or a small one if there is no room.
fn large_time(frame: &mut Frame, area: Rect, time: Duration, color: Color) {
    let text = seconds(time);
    let width = large_width(&text);
    let buffer = frame.buffer_mut();
    if area.height < 5 || width > area.width {
        buffer.set_string(area.x, area.y, format!("{text} s"), bold(color));
        return;
    }
    large(buffer, area.x, area.y, &text, color);
    if width + 2 < area.width {
        buffer.set_string(area.x + width + 1, area.y + 4, "s", bold(color));
    }
}

fn draw_boot(frame: &mut Frame, area: Rect, race: &Race, now: Instant) {
    let names = stages(&race.contests);
    for (side, area) in Side::BOTH.into_iter().zip(halves(area)) {
        let lane = race.lane(side);
        let color = side as usize;
        let detail = if lane.boot_time().is_some() {
            "boot to login"
        } else {
            "booting"
        };
        let inner = panel(frame, area, side, detail);
        if let State::Dead(error) = &lane.state {
            draw_error(frame, inner, error);
            continue;
        }
        let roomy = inner.height >= 24;
        let [_, digits, _, bar_area, status, _, console] = Layout::vertical([
            Constraint::Length(u16::from(roomy)),
            Constraint::Length(5),
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Fill(1),
        ])
        .areas(inner);
        large_time(frame, digits, lane.boot_clock(now), BRIGHT[color]);
        draw_stages(frame, bar_area, lane, names.len(), color, now);

        let line = match names.get(lane.stages.len()) {
            None => Line::styled("✓ Ready", fg(INK)),
            Some(name) => {
                let what = match *name {
                    "Kernel" => "Starting the kernel",
                    "Root files" => "Unpacking the root filesystem",
                    "Services" => "Starting services",
                    "Network" => "Logging in, setting up the network",
                    _ => "Installing the benchmark tools",
                };
                Line::from(vec![
                    Span::styled(format!("{} ", spinner(now, lane.spawned)), fg(FILL[color])),
                    Span::styled(what, fg(INK)),
                    Span::styled(format!("  {} of {}", lane.stages.len() + 1, names.len()), fg(MUTED)),
                ])
            }
        };
        frame.render_widget(line, status);
        draw_console(frame, console, lane);
    }
}

/// One segment per boot stage: done, running or still to come.
fn draw_stages(frame: &mut Frame, area: Rect, lane: &Lane, count: usize, color: usize, now: Instant) {
    let buffer = frame.buffer_mut();
    let count = count as u16;
    // The gap after each segment counts as part of it, so that the last one ends at the edge.
    let edge = |i: u16| area.x + i * (area.width + 1) / count;
    for i in 0..count {
        let (x, width) = (edge(i), edge(i + 1) - edge(i) - 1);
        let done = lane.stages.len() as u16;
        buffer.set_string(
            x,
            area.y,
            "━".repeat(width.into()),
            fg(if i < done { FILL[color] } else { TRACK }),
        );
        if i == done {
            // A runner that moves through the segment says that something happens, not how much is left.
            let tick = now.saturating_duration_since(lane.spawned).as_millis() / 80;
            let at = (tick % u128::from(width)) as u16;
            let length = 3.min(width - at);
            buffer.set_string(x + at, area.y, "━".repeat(length.into()), fg(BRIGHT[color]));
        }
    }
}

fn draw_console(frame: &mut Frame, area: Rect, lane: &Lane) {
    let width = usize::from(area.width);
    let lines = lane.screen.tail(area.height.into()).into_iter().map(|line| {
        // OpenRC: " * Mounting /run ... [ ok ]"
        let Some(rest) = line.strip_prefix(" * ") else {
            return Line::styled(shorten(&line, width), fg(MUTED));
        };
        let (text, status) = match rest.rfind(" [ ") {
            Some(at) if rest.ends_with(']') => (rest[..at].trim_end(), &rest[at + 1..]),
            _ => (rest, ""),
        };
        let text = shorten(text.trim_end_matches([' ', '.']), width.saturating_sub(9));
        let gap = width.saturating_sub(2 + text.chars().count() + status.chars().count());
        let color = if status == "[ ok ]" { FILL[0] } else { WARNING };
        Line::from(vec![
            Span::styled("* ", fg(FAINT)),
            Span::styled(text, fg(MUTED)),
            Span::raw(" ".repeat(gap)),
            Span::styled(status.to_owned(), fg(color)),
        ])
    });
    frame.render_widget(Paragraph::new(lines.collect::<Vec<_>>()), area);
}

fn draw_runs(frame: &mut Frame, area: Rect, race: &Race, now: Instant) {
    let Some((contest, attempt)) = race.current else { return };
    let rows = race.rows();
    // Large digits only if the whole table still fits below them.
    let table_height = rows.len() as u16 + 1;
    let large = area.height >= PANEL_HEIGHT + 5 + table_height;
    let panel_height = if large { PANEL_HEIGHT } else { SMALL_PANEL_HEIGHT };
    let [panels, _, lanes, _, table] = Layout::vertical([
        Constraint::Length(panel_height),
        Constraint::Length(u16::from(large)),
        Constraint::Length(3),
        Constraint::Length(1),
        Constraint::Fill(1),
    ])
    .areas(area);

    let title = race.contests[contest].title();
    let detail = match race.config.runs {
        1 => String::new(),
        runs => format!("run {} of {runs}", attempt + 1),
    };
    for (side, area) in Side::BOTH.into_iter().zip(halves(panels)) {
        let inner = panel(frame, area, side, &detail);
        draw_run(frame, inner, race, side, title, now);
    }
    draw_lanes(frame, lanes, race, contest, now);
    draw_table(frame, table, &rows, Some(contest + 1), 1.0);
}

fn draw_run(frame: &mut Frame, area: Rect, race: &Race, side: Side, title: &str, now: Instant) {
    let lane = race.lane(side);
    if let State::Dead(error) = &lane.state {
        draw_error(frame, area, error);
        return;
    }
    let other = &race.lanes[1 - side as usize];
    let time = lane.run_clock(now);
    let contest = race.current.map_or(0, |(contest, _)| contest);
    let status = match (&lane.state, lane.last) {
        (State::Running(_), _) => Line::from(vec![
            Span::styled(format!("{} ", spinner(now, race.started)), fg(FILL[side as usize])),
            Span::styled("Running", fg(INK)),
        ]),
        _ if lane.scores[contest].error.is_some() => Line::styled("× Failed", fg(WARNING)),
        (_, Some(time)) => {
            let rest = match (&other.state, other.last) {
                (State::Running(Some(_)), _) => "first to finish".to_owned(),
                (_, Some(theirs)) if time < theirs => format!("{} s ahead", seconds(theirs - time)),
                _ => String::new(),
            };
            Line::from(vec![Span::styled("✓ Done  ", fg(INK)), Span::styled(rest, fg(MUTED))])
        }
        _ => Line::default(),
    };
    let color = BRIGHT[side as usize];
    let title = shorten(title, area.width.into());
    if area.height < PANEL_HEIGHT - 2 {
        let [first, second] = Layout::vertical([Constraint::Length(1); 2]).areas(area);
        frame.render_widget(Line::styled(title, bold(INK)), first);
        frame.render_widget(
            Line::styled(format!("{} s", seconds(time)), bold(color)).right_aligned(),
            first,
        );
        frame.render_widget(status, second);
        return;
    }
    let [first, _, digits, _, last] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Length(5),
        Constraint::Length(1),
        Constraint::Length(1),
    ])
    .areas(area);
    frame.render_widget(Line::styled(title, bold(INK)), first);
    large_time(frame, digits, time, color);
    frame.render_widget(status, last);
}

/// Both sides' current times as bars on one axis.
fn draw_lanes(frame: &mut Frame, area: Rect, race: &Race, contest: usize, now: Instant) {
    const NAME: u16 = 7;
    let times = Side::BOTH.map(|side| race.lane(side).run_clock(now).as_secs_f64());
    // Earlier runs tell how long the axis has to be, so it seldom changes.
    let earlier = race
        .lanes
        .iter()
        .flat_map(|lane| lane.scores[contest].seconds.iter().copied());
    let end = axis_end(earlier.chain(times).fold(0.1, f64::max));
    let width = area.width - NAME;
    let buffer = frame.buffer_mut();
    for side in Side::BOTH {
        let i = side as usize;
        let y = area.y + i as u16;
        buffer.set_string(area.x, y, side.name(), bold(BRIGHT[i]));
        buffer.set_string(area.x + NAME, y, "▇".repeat(width.into()), fg(TRACK));
        bar(buffer, area.x + NAME, y, bar_length(times[i] / end, width), FILL[i]);
    }
    let y = area.y + 2;
    let [middle, last] = [end / 2.0, end].map(|value| format!("{value} s"));
    buffer.set_string(area.x + NAME, y, "0 s", fg(FAINT));
    buffer.set_string(area.x + NAME + width / 2, y, middle, fg(FAINT));
    buffer.set_string(area.right() - last.len() as u16, y, last, fg(FAINT));
}

// ---- Results ----

fn draw_results(frame: &mut Frame, area: Rect, race: &Race, host: &Host, since: Duration) {
    let [hero, _, table] =
        Layout::vertical([Constraint::Length(5), Constraint::Length(1), Constraint::Fill(1)]).areas(area);

    let mut x = hero.x;
    let mut lines = Vec::new();
    match race.headline() {
        Some((speedup, count)) => {
            let text = format!("{speedup:.1}×");
            let winner = if speedup >= 1.0 { Side::Luigi } else { Side::Tcg };
            large(frame.buffer_mut(), hero.x, hero.y, &text, BRIGHT[winner as usize]);
            x += large_width(&text) + 4;
            lines.push(Line::styled(
                format!("Luigi is {} than TCG", describe_speedup(speedup)),
                bold(INK),
            ));
            lines.push(match count {
                0 => Line::styled("Boot to the login prompt", fg(MUTED)),
                1 => Line::styled("One workload, boot not included", fg(MUTED)),
                n => Line::styled(format!("Geometric mean of {n} workloads, no boot"), fg(MUTED)),
            });
        }
        None => lines.push(Line::styled("No workload finished on both sides", bold(WARNING))),
    }
    lines.push(Line::styled(host.cpu.clone(), fg(MUTED)));
    let runs = match race.config.runs {
        _ if race.contests.is_empty() => "Both VMs ran at the same time".to_owned(),
        1 => "One run each, VMs side by side".to_owned(),
        n => format!("Median of {n} runs, VMs side by side"),
    };
    lines.push(Line::styled(runs, fg(MUTED)));
    if let Some(error) = race.errors().first() {
        let error = error.lines().next().unwrap_or("");
        lines.push(Line::styled(format!("× {error}"), fg(WARNING)));
    }
    let text = Rect {
        x,
        width: hero.right().saturating_sub(x),
        ..hero
    };
    frame.render_widget(Paragraph::new(lines), text);

    // Ease out, so that the bars slow down as they reach their length.
    let t = (since.as_secs_f64() / REVEAL.as_secs_f64()).min(1.0);
    draw_table(frame, table, &race.rows(), None, 1.0 - (1.0 - t).powi(3));
}

/// The table of all contests. Each row's bars are relative to its slower side, since the times differ too much for one
/// axis. `current` is the row to mark; `reveal` scales the bars.
fn draw_table(frame: &mut Frame, area: Rect, rows: &[Row], current: Option<usize>, reveal: f64) {
    const TITLE: u16 = 23;
    const TIME: u16 = 9;
    const SPEEDUP: u16 = 14;
    if area.height < 2 {
        return;
    }
    let bars = Rect {
        x: area.x + TITLE,
        width: area.width - TITLE - 2 * TIME - SPEEDUP,
        ..area
    };
    let right = |buffer: &mut Buffer, end: u16, y: u16, text: &str, style: Style| {
        buffer.set_string(end - text.chars().count() as u16, y, text, style);
    };
    let time_end = [bars.right() + TIME, bars.right() + 2 * TIME];
    let buffer = frame.buffer_mut();
    buffer.set_string(bars.x, area.y, "shorter is better", fg(FAINT));
    for side in Side::BOTH {
        right(
            buffer,
            time_end[side as usize],
            area.y,
            side.name(),
            bold(BRIGHT[side as usize]),
        );
    }
    right(buffer, area.right(), area.y, "Luigi is", fg(MUTED));

    let count = rows.len() as u16;
    let space = area.height - 1;
    // Two bars and a gap per row, or both bars in one line with or without a gap.
    let step = [3, 2].into_iter().find(|step| count * step <= space + 1).unwrap_or(1);
    let visible = usize::from((space + u16::from(step > 1)) / step);
    let first = (current.unwrap_or(0) + 2).min(rows.len()).saturating_sub(visible);
    for (i, row) in rows.iter().enumerate().skip(first).take(visible) {
        let y = area.y + 1 + (i - first) as u16 * step;
        let here = current == Some(i);
        let started = row.seconds.iter().any(Option::is_some) || row.failed.contains(&true);
        let title = shorten(row.title, usize::from(TITLE) - 4);
        buffer.set_string(area.x, y, if here { "› " } else { "  " }, bold(INK));
        let style = if here {
            bold(INK)
        } else {
            fg(if started { INK } else { FAINT })
        };
        buffer.set_string(area.x + 2, y, title, style);

        let slower = row.seconds.iter().flatten().copied().fold(0.0, f64::max);
        // With one time there is nothing to compare yet.
        if row.speedup().is_some() {
            let lengths = row
                .seconds
                .map(|time| bar_length(time.unwrap_or(0.0) / slower * reveal, bars.width));
            if step < 3 {
                double_bar(buffer, bars.x, y, lengths);
            } else {
                for side in Side::BOTH {
                    let i = side as usize;
                    bar(buffer, bars.x, y + i as u16, lengths[i], FILL[i]);
                }
            }
        }
        for side in Side::BOTH {
            let i = side as usize;
            let style = fg(match row.seconds[i] {
                Some(_) => INK,
                None if row.failed[i] => WARNING,
                None => FAINT,
            });
            right(buffer, time_end[i], y, &row.time(side), style);
        }
        if let Some(speedup) = row.speedup() {
            let color = if speedup >= 1.0 { BRIGHT[0] } else { BRIGHT[1] };
            right(buffer, area.right(), y, &describe_speedup(speedup), bold(color));
        }
    }
}

/// Luigi's bar in the upper half of a line and TCG's in the lower half.
fn double_bar(buffer: &mut Buffer, x: u16, y: u16, [luigi, tcg]: [u16; 2]) {
    let both = luigi.min(tcg);
    buffer.set_string(x, y, "▀".repeat(both.into()), fg(FILL[0]).bg(FILL[1]));
    let (rest, symbol, color) = if luigi > tcg {
        (luigi - tcg, "▀", FILL[0])
    } else {
        (tcg - luigi, "▄", FILL[1])
    };
    buffer.set_string(x + both, y, symbol.repeat(rest.into()), fg(color));
}

#[cfg(test)]
mod tests {
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    use super::super::tests::config;
    use super::super::{Event, PAUSE};
    use super::*;

    fn host() -> Host {
        Host {
            cpu: "Test CPU".into(),
            pins: Some([vec![0, 1], vec![2, 3]]),
        }
    }

    /// Draws at several sizes, also too small ones, and returns the text of an 80×24 screen.
    fn render(draw: impl Fn(&mut Frame)) -> String {
        let mut shown = String::new();
        for (width, height) in [(1, 1), (40, 10), (200, 24), (80, 60), (120, 36), (200, 70), (80, 24)] {
            let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
            terminal.draw(|frame| draw(frame)).unwrap();
            shown = terminal.backend().to_string();
        }
        shown
    }

    fn show(race: &Race, now: Instant) -> String {
        render(|frame| super::race(frame, race, &host(), now))
    }

    #[test]
    fn draws_the_menu() {
        let config = config(&["-c", "echo a command that is much too long for the list"]);
        let mut menu = Menu::new(4);
        for cursor in 0..config.contests.len() + Setting::ALL.len() {
            menu.cursor = cursor;
            let text = render(|frame| super::menu(frame, &config, &menu, &host()));
            assert!(text.contains("Settings") && text.contains("Test CPU"), "{text}");
        }
    }

    #[test]
    fn draws_every_part_of_a_race() {
        let start = Instant::now();
        let at = |seconds: f64| start + Duration::from_secs_f64(seconds);
        let mut race = Race::new(config(&["--runs", "1"]), start);
        race.update(
            Side::Luigi,
            Event::Console(" * Mounting /run ... [ ok ]\r\n".into()),
            start,
        );
        for stage in 0..5 {
            let text = show(&race, at(f64::from(stage)));
            assert!(text.contains("Mounting /run") && text.contains("[ ok ]"), "{text}");
            race.update(Side::Luigi, Event::StageDone(at(f64::from(stage))), start);
            race.update(Side::Tcg, Event::StageDone(at(f64::from(stage) * 40.0)), start);
        }
        for side in Side::BOTH {
            race.update(side, Event::Ready, start);
        }
        let mut now = at(200.0);
        while race.advance(now).is_some() {
            assert!(show(&race, now).contains("Running"));
            for (side, seconds) in Side::BOTH.into_iter().zip([5.0, 125.0]) {
                race.update(side, Event::Begun(now), now);
                show(&race, now + Duration::from_secs(1000));
                race.update(side, Event::Ended(Ok(Duration::from_secs_f64(seconds))), now);
                race.update(side, Event::Ready, now);
                show(&race, now);
            }
            now += PAUSE;
        }
        show(&race, now);
        let text = show(&race, now + REVEAL);
        assert!(text.contains("Luigi is 25.0× faster than TCG"), "{text}");
        assert!(text.contains("shell loop") && text.contains("Boot to login"), "{text}");
    }

    #[test]
    fn draws_dead_sides() {
        let start = Instant::now();
        let mut race = Race::new(config(&[]), start);
        race.update(Side::Luigi, Event::Failed("no KVM\nmore".into()), start);
        assert!(show(&race, start).contains("no KVM"));
        race.update(Side::Tcg, Event::Failed("gone".into()), start);
        assert_eq!(race.advance(start + PAUSE), None);
        let text = show(&race, start + PAUSE);
        assert!(
            text.contains("No workload finished") && text.contains("failed"),
            "{text}"
        );
    }

    #[test]
    fn scales_bars_and_axes() {
        assert_eq!(axis_end(0.4), 1.0);
        assert_eq!(axis_end(3.5), 5.0);
        assert_eq!(axis_end(12.0), 20.0);
        assert_eq!(bar_length(0.0, 40), 0);
        assert_eq!(bar_length(0.001, 40), 1);
        assert_eq!(bar_length(7.0, 40), 40);
    }

    #[test]
    fn finds_the_nearest_palette_color() {
        assert_eq!(to_indexed(Color::Rgb(0, 0, 0)), Color::Indexed(16));
        assert_eq!(to_indexed(Color::Rgb(0x5f, 0xd7, 0x87)), Color::Indexed(78));
        assert_eq!(to_indexed(Color::Rgb(18, 18, 18)), Color::Indexed(233));
        assert_eq!(to_indexed(Color::Reset), Color::Reset);
    }
}
