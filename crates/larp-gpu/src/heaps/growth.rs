use std::ops::ControlFlow::{self, Continue};
use std::sync::{Mutex, MutexGuard};

/// A caller with a miss holds the returned guard until it publishes the new
/// heap or records a failure. Hits and permanent refusals need no growth lock.
pub(super) fn lock_to_grow<T>(
    growing: &Mutex<()>,
    mut take_free: impl FnMut() -> ControlFlow<T>,
) -> ControlFlow<T, MutexGuard<'_, ()>> {
    take_free()?;
    let guard = growing.lock().unwrap_or_else(|e| e.into_inner());
    take_free()?;
    Continue(guard)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ops::ControlFlow::Break;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    #[test]
    fn simultaneous_misses_create_only_the_heaps_needed() {
        const WORKERS: usize = 8;
        for pieces_per_heap in [WORKERS, 2] {
            let growing = Mutex::new(());
            let free = Mutex::new(Vec::new());
            let created = AtomicUsize::new(0);
            let first_misses = Barrier::new(WORKERS);
            let take = || {
                // Every worker observes the empty pool before any worker can grow it.
                assert!(free.lock().unwrap().is_empty());
                first_misses.wait();
                let mut first = true;
                let decision = lock_to_grow(&growing, || {
                    if std::mem::take(&mut first) {
                        Continue(())
                    } else {
                        free.lock().unwrap().pop().map_or(Continue(()), Break)
                    }
                });
                match decision {
                    Break(piece) => piece,
                    Continue(_guard) => {
                        let heap = created.fetch_add(1, Relaxed);
                        free.lock()
                            .unwrap()
                            .extend((1..pieces_per_heap).map(|slot| (heap, slot)));
                        (heap, 0)
                    }
                }
            };
            let mut pieces = std::thread::scope(|s| {
                let threads: Vec<_> = (0..WORKERS).map(|_| s.spawn(take)).collect();
                threads
                    .into_iter()
                    .map(|t| t.join().unwrap())
                    .collect::<Vec<_>>()
            });
            pieces.sort_unstable();
            pieces.dedup();
            assert_eq!(pieces.len(), WORKERS);
            assert_eq!(created.load(Relaxed), WORKERS / pieces_per_heap);
        }
    }

    #[test]
    fn a_refusal_published_after_the_miss_uses_the_existing_fallback() {
        let growing = Mutex::new(());
        let mut answers = [Continue(()), Break(None::<usize>)].into_iter();
        assert!(matches!(
            lock_to_grow(&growing, || answers.next().unwrap()),
            Break(None)
        ));
        assert!(growing.try_lock().is_ok());
    }
}
