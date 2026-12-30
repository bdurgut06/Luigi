//! The part of a terminal that the guest's boot messages need.

use std::collections::VecDeque;

const MAX_LINES: usize = 200;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Parser {
    #[default]
    Text,
    Escape,
    /// Inside `ESC [`, before the final byte.
    Csi,
}

/// The last lines of console output. Knows the cursor movements within a line that Alpine's progress bar uses.
#[derive(Default)]
pub struct Screen {
    done: VecDeque<String>,
    line: Vec<char>,
    column: usize,
    saved: usize,
    parser: Parser,
}

impl Screen {
    pub fn feed(&mut self, text: &str) {
        for ch in text.chars() {
            match self.parser {
                Parser::Text => self.put(ch),
                Parser::Escape => {
                    self.parser = Parser::Text;
                    match ch {
                        '[' => self.parser = Parser::Csi,
                        '7' => self.saved = self.column,
                        '8' => self.column = self.saved,
                        _ => {}
                    }
                }
                Parser::Csi => {
                    if ('@'..='~').contains(&ch) {
                        self.parser = Parser::Text;
                        if ch == 'K' {
                            self.line.truncate(self.column);
                        }
                    }
                }
            }
        }
    }

    fn put(&mut self, ch: char) {
        match ch {
            '\x1b' => self.parser = Parser::Escape,
            '\r' => self.column = 0,
            '\x08' => self.column = self.column.saturating_sub(1),
            '\n' => {
                let line: String = self.line.drain(..).collect();
                self.done.push_back(line.trim_end().to_owned());
                if self.done.len() > MAX_LINES {
                    self.done.pop_front();
                }
                self.column = 0;
            }
            ch if ch.is_control() => {}
            ch => {
                if self.line.len() <= self.column {
                    self.line.resize(self.column + 1, ' ');
                }
                self.line[self.column] = ch;
                self.column += 1;
            }
        }
    }

    /// The last `count` lines, without blank ones.
    pub fn tail(&self, count: usize) -> Vec<String> {
        let current: String = self.line.iter().collect();
        let lines = self.done.iter().cloned().chain(std::iter::once(current));
        let lines: Vec<String> = lines.filter(|line| !line.trim().is_empty()).collect();
        lines[lines.len().saturating_sub(count)..].to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redraws_a_progress_bar_in_place() {
        let mut screen = Screen::default();
        screen.feed("\x1b7  0%      \x1b8\x1b[0K\x1b7 50% ##   \x1b8");
        assert_eq!(screen.tail(5), [" 50% ##   "]);
        screen.feed("\x1b[0K\x1b7100% ####\x1b8\r\n");
        assert_eq!(screen.tail(5), ["100% ####"]);
    }

    #[test]
    fn keeps_the_last_lines_without_blank_ones() {
        let mut screen = Screen::default();
        screen.feed("one\r\n\r\n * two ...\x1b[32m [ ok ]\x1b[0m\r\nthr");
        screen.feed("ee");
        assert_eq!(screen.tail(2), [" * two ... [ ok ]", "three"]);
        for i in 0..2 * MAX_LINES {
            screen.feed(&format!("{i}\n"));
        }
        assert_eq!(screen.tail(usize::MAX).len(), MAX_LINES);
    }
}
