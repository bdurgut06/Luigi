//! `LUIGI_PERF_MAP=1`: `/tmp/perf-<pid>.map` entries for hosted translations.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::PathBuf;

/// Formats one perf map line: `start size name` in hexadecimal without `0x`.
pub fn perf_line(start: u64, size: u64, name: &str) -> String {
    format!("{start:x} {size:x} {name}\n")
}

pub struct PerfMap {
    writer: Option<BufWriter<File>>,
    lines_since_flush: u32,
}

impl PerfMap {
    pub fn from_env() -> PerfMap {
        let enabled = matches!(std::env::var("LUIGI_PERF_MAP").as_deref(), Ok("1") | Ok("true"));
        let writer = if enabled { open_map() } else { None };
        PerfMap {
            writer,
            lines_since_flush: 0,
        }
    }

    /// Records a translated block; `name` is the guest PC in hexadecimal.
    pub fn record(&mut self, start: u64, size: u64, pc: u64) {
        let Some(writer) = self.writer.as_mut() else {
            return;
        };
        let name = format!("guest_{pc:016x}");
        let _ = writer.write_all(perf_line(start, size, &name).as_bytes());
        self.lines_since_flush += 1;
        if self.lines_since_flush >= 2048 {
            self.flush();
        }
    }

    pub fn flush(&mut self) {
        if let Some(writer) = self.writer.as_mut() {
            let _ = writer.flush();
        }
        self.lines_since_flush = 0;
    }

    /// Truncates the map after a code-cache reset: host addresses are reused by the new generation.
    pub fn reset(&mut self) {
        let Some(writer) = self.writer.as_mut() else {
            return;
        };
        let _ = writer.flush();
        let file = writer.get_mut();
        let _ = file.set_len(0);
        let _ = file.seek(SeekFrom::Start(0));
        self.lines_since_flush = 0;
    }
}

impl Drop for PerfMap {
    fn drop(&mut self) {
        self.flush();
    }
}

fn open_map() -> Option<BufWriter<File>> {
    let path = PathBuf::from(format!("/tmp/perf-{}.map", std::process::id()));
    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(path)
        .ok()?;
    Some(BufWriter::new(file))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perf_line_has_no_0x_prefixes() {
        assert_eq!(
            perf_line(0x7f00_0000_1000, 0x2c, "guest_0000000040000000"),
            "7f0000001000 2c guest_0000000040000000\n"
        );
    }
}
