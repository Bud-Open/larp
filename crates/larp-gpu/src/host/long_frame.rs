//! `LARP_LONG_FRAMES=1` (off by default): a log line for every frame of 50 ms or more, with what
//! its own time went to, so the lines around a hitch say what it was. The once-a-second frame-rate
//! lines average a hitch away.
//!
//! Port of Darner's long-frame log (`a07f92c2` / PR #7; idea from VIctory-xmem PR #258).
//! A child of `host` because the counters are private to `host.rs`.
//!
//! The counters are zeroed by the once-a-second line, which calls [`taken`] so the next frame's
//! difference starts from 0. Off: one relaxed load a frame. On: six relaxed loads and an
//! uncontended lock a frame, no allocation; a line only for a long frame, at most 5,000 a run.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{COPY_BACK, PREPARING, SUBMISSION_US};

/// A frame at least this long gets a line.
const LONG_MS: f32 = 50.0;
/// At most this many lines in a run.
const MAX_LINES: u64 = 5000;
/// Counters read: submission preparing and GPU wait (microseconds), title copies (microseconds,
/// bytes), copy-back (microseconds, bytes).
const N: usize = 6;

/// Last frame's reading; `None` until the first frame, and after a line zeroed the counters.
static LAST: Mutex<Option<[u64; N]>> = Mutex::new(None);
static TOLD: AtomicU64 = AtomicU64::new(0);

/// What `LARP_LONG_FRAMES` asks: on when it is `1` (spaces around it ignored).
fn asked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on(std::env::var("LARP_LONG_FRAMES").ok().as_deref()))
}

fn on(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// A frame of `ms` gets a line when it is long and `told` lines were written before it.
fn due(ms: f32, told: u64) -> bool {
    ms >= LONG_MS && told < MAX_LINES
}

/// What a counter grew by. Submitting threads take time back from `PREPARING[0]`, so a counter can
/// go down between two frames: that reads as 0.
fn spent(now: u64, before: u64) -> u64 {
    now.saturating_sub(before)
}

fn round(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

fn read() -> [u64; N] {
    [
        SUBMISSION_US[0].load(Ordering::Relaxed),
        SUBMISSION_US[1].load(Ordering::Relaxed),
        PREPARING[0].load(Ordering::Relaxed),
        PREPARING[1].load(Ordering::Relaxed),
        COPY_BACK[0].load(Ordering::Relaxed),
        COPY_BACK[1].load(Ordering::Relaxed),
    ]
}

/// The once-a-second line zeroed the counters: the next frame counts from 0.
pub(super) fn taken() {
    if asked() {
        *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some([0; N]);
    }
}

/// A frame was presented, `interval_ms` after the one before.
pub(super) fn frame(interval_ms: f32) {
    if !asked() {
        return;
    }
    let now = read();
    let before = LAST.lock().unwrap_or_else(|e| e.into_inner()).replace(now);
    let Some(before) = before else { return };
    if !due(interval_ms, TOLD.load(Ordering::Relaxed)) {
        return;
    }
    TOLD.fetch_add(1, Ordering::Relaxed);
    let d: [u64; N] = std::array::from_fn(|i| spent(now[i], before[i]));
    tracing::info!(
        ms = round(f64::from(interval_ms)),
        preparing_ms = round(d[0] as f64 / 1e3),
        gpu_wait_ms = round(d[1] as f64 / 1e3),
        copy_ms = round(d[2] as f64 / 1e3),
        copy_mb = round(d[3] as f64 / 1e6),
        copy_back_ms = round(d[4] as f64 / 1e3),
        copy_back_mb = round(d[5] as f64 / 1e6),
        "long frame"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_is_long_from_fifty_ms() {
        assert!(!due(49.9, 0));
        assert!(due(50.0, 0));
        assert!(due(400.0, 0));
    }

    #[test]
    fn the_cap_stops_the_lines() {
        assert!(due(60.0, MAX_LINES - 1));
        assert!(!due(60.0, MAX_LINES));
    }

    #[test]
    fn a_counter_that_went_back_reads_zero() {
        assert_eq!(spent(130, 100), 30);
        assert_eq!(spent(100, 130), 0);
    }

    #[test]
    fn only_one_switches_it_on() {
        assert!(on(Some("1")));
        assert!(on(Some(" 1 ")));
        assert!(!on(Some("0")));
        assert!(!on(Some("")));
        assert!(!on(None));
    }

    #[test]
    fn figures_round_to_two_places() {
        assert_eq!(round(12.3456), 12.35);
        assert_eq!(round(0.004), 0.0);
    }
}
