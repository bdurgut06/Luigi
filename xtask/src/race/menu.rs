//! The start screen's cursor and keys.

use ratatui::crossterm::event::KeyCode;

use super::{Config, MAX_RUNS};
use crate::guest;

const MAX_MEMORY_MIB: u64 = 8192;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Setting {
    Cpus,
    Memory,
    Runs,
    Cache,
}

impl Setting {
    pub const ALL: [Setting; 4] = [Setting::Cpus, Setting::Memory, Setting::Runs, Setting::Cache];

    pub fn label(self) -> &'static str {
        match self {
            Setting::Cpus => "vCPUs",
            Setting::Memory => "Memory",
            Setting::Runs => "Runs each",
            Setting::Cache => "Translation cache",
        }
    }

    pub fn value(self, config: &Config) -> String {
        match self {
            Setting::Cpus => config.smp.to_string(),
            Setting::Memory => format!("{} MiB", config.memory_mib),
            Setting::Runs => config.runs.to_string(),
            Setting::Cache => (if config.warm_cache { "on" } else { "off" }).into(),
        }
    }

    pub fn help(self) -> &'static str {
        match self {
            Setting::Cpus => "Virtual CPUs of each VM. The workloads use one; the boot can use more.",
            Setting::Memory => "RAM of each VM. The guest's files are in RAM too.",
            Setting::Runs => "Runs of every workload. The median counts.",
            Setting::Cache => "On: Luigi keeps its translations, so the next race starts warm.",
        }
    }
}

/// The cursor counts through the contests first, then the settings.
pub struct Menu {
    pub cursor: usize,
    max_smp: u32,
}

impl Menu {
    pub fn new(max_smp: u32) -> Self {
        Self {
            cursor: 0,
            max_smp: max_smp.clamp(1, 64),
        }
    }

    pub fn setting(&self, config: &Config) -> Option<Setting> {
        let index = self.cursor.checked_sub(config.contests.len())?;
        Setting::ALL.get(index).copied()
    }

    /// Handles a key. Returns true if the race should start.
    pub fn press(&mut self, key: KeyCode, config: &mut Config) -> bool {
        let contests = config.contests.len();
        let len = contests + Setting::ALL.len();
        match key {
            KeyCode::Enter => return true,
            KeyCode::Up | KeyCode::Char('k') => self.cursor = (self.cursor + len - 1) % len,
            KeyCode::Down | KeyCode::Char('j') => self.cursor = (self.cursor + 1) % len,
            KeyCode::Tab | KeyCode::BackTab => self.cursor = if self.cursor < contests { contests } else { 0 },
            KeyCode::Char('a') => {
                let on = !config.contests.iter().all(|(_, on)| *on);
                config.contests.iter_mut().for_each(|(_, selected)| *selected = on);
            }
            KeyCode::Left | KeyCode::Char('h') => self.change(config, false),
            KeyCode::Right | KeyCode::Char('l') => self.change(config, true),
            KeyCode::Char(' ') => match config.contests.get_mut(self.cursor) {
                Some((_, on)) => *on = !*on,
                None => self.change(config, true),
            },
            _ => {}
        }
        false
    }

    /// Values given on the command line can lie outside the menu's limits; stepping never makes that worse.
    fn change(&self, config: &mut Config, up: bool) {
        match self.setting(config) {
            Some(Setting::Cpus) if up => config.smp = (config.smp * 2).min(self.max_smp.max(config.smp)),
            Some(Setting::Cpus) => config.smp = (config.smp / 2).max(1),
            Some(Setting::Memory) if up => {
                config.memory_mib = (config.memory_mib * 2).min(MAX_MEMORY_MIB.max(config.memory_mib));
            }
            Some(Setting::Memory) => config.memory_mib = (config.memory_mib / 2).max(guest::BENCH_MEMORY_MIB),
            Some(Setting::Runs) if up => config.runs = (config.runs + 1).min(MAX_RUNS),
            Some(Setting::Runs) => config.runs = (config.runs - 1).max(1),
            Some(Setting::Cache) => config.warm_cache = !config.warm_cache,
            None => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::config;
    use super::*;

    #[test]
    fn selects_contests_and_changes_settings() {
        let mut config = config(&[]);
        let mut menu = Menu::new(8);
        menu.press(KeyCode::Char(' '), &mut config);
        assert_eq!(config.selected().len(), config.contests.len() - 1);
        menu.press(KeyCode::Char('a'), &mut config);
        assert_eq!(config.selected().len(), config.contests.len());
        menu.press(KeyCode::Char('a'), &mut config);
        assert!(config.selected().is_empty());

        menu.press(KeyCode::Tab, &mut config);
        assert_eq!(menu.setting(&config), Some(Setting::Cpus));
        for _ in 0..9 {
            menu.press(KeyCode::Right, &mut config);
        }
        assert_eq!(config.smp, 8);
        for _ in 0..9 {
            menu.press(KeyCode::Left, &mut config);
        }
        assert_eq!(config.smp, 1);
        menu.press(KeyCode::Down, &mut config);
        menu.press(KeyCode::Left, &mut config);
        assert_eq!(config.memory_mib, 1024);
        menu.press(KeyCode::Up, &mut config);
        menu.press(KeyCode::Up, &mut config);
        assert_eq!(menu.setting(&config), None);
        assert!(menu.press(KeyCode::Enter, &mut config));
    }
}
