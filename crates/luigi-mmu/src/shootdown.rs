//! Single-producer single-consumer shootdown rings (`docs/smp.md` §3).

use core::sync::atomic::Ordering;

use crate::proto::{SHOOTDOWN_OPS, ShootdownRing};

impl ShootdownRing {
    /// Appends one operation from the source side.
    ///
    /// The ring holds at most [`SHOOTDOWN_OPS`] operations that the target has not completed yet. If it is full, the
    /// operation is dropped and `overflow` is set, so the target invalidates everything instead.
    pub fn push(&self, kind: u64, arg: u64) {
        let posted = self.posted.load(Ordering::Relaxed);
        let done = self.done.load(Ordering::Acquire);
        if posted.wrapping_sub(done) < SHOOTDOWN_OPS as u64 {
            let op = &self.ops[(posted % SHOOTDOWN_OPS as u64) as usize];
            op.kind.store(kind, Ordering::Relaxed);
            op.arg.store(arg, Ordering::Relaxed);
        } else {
            self.overflow.store(1, Ordering::SeqCst);
        }
        self.posted.store(posted.wrapping_add(1), Ordering::Release);
    }

    /// Takes all operations posted since the last call, calling `apply(kind, arg)` for each one.
    ///
    /// Returns true if the caller must flush everything instead: the source overflowed the ring or more than
    /// [`SHOOTDOWN_OPS`] operations were open at once. Always advances `done` to the `posted` value it read.
    pub fn take(&self, apply: &mut dyn FnMut(u64, u64)) -> bool {
        let posted = self.posted.load(Ordering::Acquire);
        let done = self.done.load(Ordering::Relaxed);
        let overflow = self.overflow.swap(0, Ordering::AcqRel) != 0;
        let open = posted.wrapping_sub(done);
        let flush = overflow || open > SHOOTDOWN_OPS as u64;
        if !flush {
            let mut n = done;
            while n != posted {
                let op = &self.ops[(n % SHOOTDOWN_OPS as u64) as usize];
                let kind = op.kind.load(Ordering::Relaxed);
                let arg = op.arg.load(Ordering::Relaxed);
                apply(kind, arg);
                n = n.wrapping_add(1);
            }
        }
        self.done.store(posted, Ordering::Release);
        flush
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::atomic::AtomicUsize;
    use std::thread;

    #[test]
    fn preserves_order_and_advances_done() {
        let ring = ShootdownRing::default();
        for i in 0..5u64 {
            ring.push(1, 100 + i);
        }
        let mut got = Vec::new();
        let flush = ring.take(&mut |kind, arg| got.push((kind, arg)));
        assert!(!flush);
        assert_eq!(got, (0..5).map(|i| (1, 100 + i)).collect::<Vec<_>>());
        assert_eq!(ring.done.load(Ordering::Acquire), 5);
        assert_eq!(ring.posted.load(Ordering::Acquire), 5);
        assert!(!ring.take(&mut |_, _| panic!("no operations pending")));
    }

    #[test]
    fn overflow_drops_and_flushes() {
        let ring = ShootdownRing::default();
        for i in 0..(SHOOTDOWN_OPS as u64 + 3) {
            ring.push(2, i);
        }
        let mut applied = 0;
        let flush = ring.take(&mut |_, _| applied += 1);
        assert!(flush);
        assert_eq!(applied, 0);
        assert_eq!(ring.done.load(Ordering::Acquire), SHOOTDOWN_OPS as u64 + 3);
        assert_eq!(ring.overflow.load(Ordering::Acquire), 0);
        // The ring works again after the flush.
        ring.push(3, 7);
        let mut got = Vec::new();
        assert!(!ring.take(&mut |kind, arg| got.push((kind, arg))));
        assert_eq!(got, vec![(3, 7)]);
    }

    #[test]
    fn wraps_around_the_operation_array() {
        let ring = ShootdownRing::default();
        for batch in 0..5u64 {
            for i in 0..(SHOOTDOWN_OPS as u64 - 1) {
                ring.push(4, batch * 100 + i);
            }
            let mut got = Vec::new();
            assert!(!ring.take(&mut |kind, arg| got.push((kind, arg))));
            assert_eq!(got.len(), SHOOTDOWN_OPS - 1);
            assert_eq!(got[0], (4, batch * 100));
            assert_eq!(got[got.len() - 1], (4, batch * 100 + SHOOTDOWN_OPS as u64 - 2));
        }
    }

    #[test]
    fn many_sources_and_one_target_stress() {
        const SOURCES: usize = 4;
        const OPS_PER_SOURCE: u64 = 20_000;

        let rings: [ShootdownRing; SOURCES] = std::array::from_fn(|_| ShootdownRing::default());
        let finished = AtomicUsize::new(0);
        // Per source: which sequence numbers the target applied, and whether a flush was ever requested.
        let mut seen: Vec<HashSet<u64>> = (0..SOURCES).map(|_| HashSet::new()).collect();
        let mut flushed = vec![false; SOURCES];

        thread::scope(|scope| {
            let mut handles = Vec::new();
            for (src, ring) in rings.iter().enumerate() {
                let finished = &finished;
                handles.push(scope.spawn(move || {
                    for seq in 0..OPS_PER_SOURCE {
                        ring.push(src as u64 + 1, seq);
                    }
                    finished.fetch_add(1, Ordering::SeqCst);
                }));
            }

            let drain = |seen: &mut Vec<HashSet<u64>>, flushed: &mut [bool]| {
                for (src, ring) in rings.iter().enumerate() {
                    let kind = src as u64 + 1;
                    let batch_flush = ring.take(&mut |op_kind, arg| {
                        assert_eq!(op_kind, kind);
                        seen[src].insert(arg);
                    });
                    flushed[src] |= batch_flush;
                }
            };

            loop {
                drain(&mut seen, &mut flushed);
                let settled = finished.load(Ordering::SeqCst) == SOURCES
                    && rings
                        .iter()
                        .all(|ring| ring.done.load(Ordering::Acquire) >= ring.posted.load(Ordering::SeqCst));
                if settled {
                    break;
                }
                thread::yield_now();
            }

            for handle in handles {
                handle.join().unwrap();
            }
        });

        for (src, ring) in rings.iter().enumerate() {
            assert_eq!(ring.done.load(Ordering::Acquire), OPS_PER_SOURCE);
            if flushed[src] {
                continue;
            }
            assert_eq!(seen[src].len() as u64, OPS_PER_SOURCE, "source {src} lost an operation");
            for seq in 0..OPS_PER_SOURCE {
                assert!(seen[src].contains(&seq), "source {src} missed operation {seq}");
            }
        }
    }
}
