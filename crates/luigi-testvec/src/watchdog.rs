//! Per-test deadline watchdog for guest-running KVM tests.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Generous limit: a passing test takes seconds, a spinning guest never ends.
const TIMEOUT_SECS: u64 = 300;

/// Kills the test process if it does not finish within [`TIMEOUT_SECS`].
///
/// Disarmed on drop, including while unwinding from a panic. [`Self::set_index`] lets the timeout report the
/// current vector index.
pub struct Watchdog {
    stop: Option<Sender<()>>,
    handle: Option<JoinHandle<()>>,
    index: Arc<AtomicUsize>,
}

impl Watchdog {
    pub fn new(name: &str) -> Watchdog {
        let (tx, rx) = mpsc::channel::<()>();
        let index = Arc::new(AtomicUsize::new(usize::MAX));
        let thread_index = Arc::clone(&index);
        let label = name.to_string();
        let timeout = Duration::from_secs(TIMEOUT_SECS);
        let handle = thread::Builder::new()
            .name(format!("watchdog-{name}"))
            .spawn(move || match rx.recv_timeout(timeout) {
                Ok(()) | Err(RecvTimeoutError::Disconnected) => {}
                Err(RecvTimeoutError::Timeout) => {
                    let idx = thread_index.load(Ordering::Relaxed);
                    if idx == usize::MAX {
                        eprintln!("watchdog: {label} timed out after {TIMEOUT_SECS}s");
                    } else {
                        eprintln!("watchdog: {label} timed out after {TIMEOUT_SECS}s at vector index {idx}");
                    }
                    std::process::exit(101);
                }
            })
            .expect("failed to spawn watchdog thread");
        Watchdog {
            stop: Some(tx),
            handle: Some(handle),
            index,
        }
    }

    /// Records the current vector index for timeout diagnostics.
    pub fn set_index(&self, idx: usize) {
        self.index.store(idx, Ordering::Relaxed);
    }
}

impl Drop for Watchdog {
    fn drop(&mut self) {
        self.stop.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}
