//! Asking the kernel's write watch without clearing it (`LARP_WATCH_NO_RESET`).
//!
//! `GetWriteWatch` with `WRITE_WATCH_FLAG_RESET` answers which pages of a range
//! were written and re-arms the watch across the whole range it was asked about:
//! the kernel changes the protection of every page in it, whether or not anything
//! was written there. `crate::watch` asks over wide runs — one asking ahead covers
//! the ranges of a whole submission's refreshes — so a reset costs protection
//! changes for thousands of pages that say nothing, and under Wine every call of
//! those takes the process's lock over its memory map (`crate::vmcalls`).
//!
//! With the switch on the asking is made with flag `0`: the kernel answers and
//! leaves its dirty bits alone. Only the pages it named are cleared afterwards,
//! with `ResetWriteWatch`, in contiguous runs of its granularity. A page the kernel
//! named is cleared before anything copies it, so a later write of it is either
//! already in that copy or found by the next asking. Pages the kernel does not
//! name stay watched, exactly as they are today. Nothing is cleared on a failing
//! asking: the guard path takes those pages instead (`crate::watch::writes`).
//!
//! Unset (or `0`) keeps today's asking, which resets the whole range itself.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Counted here rather than in `crate::vmcalls`: these are calls of our own making
/// beside an asking, not the asking itself.
static ASKS: AtomicU64 = AtomicU64::new(0);
static PAGES: AtomicU64 = AtomicU64::new(0);
static RUNS: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
/// A clearing the kernel refused is said once: it means those pages stay dirty,
/// which costs copies rather than correctness.
static SAID: AtomicBool = AtomicBool::new(false);

/// The kernel's page, the least unit it reports; the run's addresses are rounded onto it.
const MIN_GRANULARITY: usize = 4096;

/// How many askings pass before the switch says what it cleared, so a run can tell
/// the clearing from the asking it spared.
const EVERY: u64 = 512;

/// Whether the value turns the switch on. Trimmed first: a value set from a `.cmd`
/// file keeps its spaces, and it must still turn the asking over.
fn parse(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_some_and(|v| {
        v.eq_ignore_ascii_case("1")
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("yes")
    })
}

/// `LARP_WATCH_NO_RESET`, read once. Off unless named as on.
fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(std::env::var("LARP_WATCH_NO_RESET").ok().as_deref());
        if on {
            tracing::info!(
                "watch: LARP_WATCH_NO_RESET=1, the kernel's dirty bits are cleared only where it found writes"
            );
        }
        on
    })
}

/// The flag to pass to `GetWriteWatch`: `WRITE_WATCH_FLAG_RESET` (1) today, `0`
/// with the switch on.
pub(crate) fn ask_flag() -> u32 {
    u32::from(!on())
}

/// The address runs to clear, as `(start, bytes)`.
///
/// The kernel answers its addresses in ascending order; they are ordered and
/// de-duplicated here anyway, so no run is made from an out-of-order answer. Each
/// run lies on the kernel's granularity: its start is rounded down and its end up.
/// Pages between two named addresses are cleared with them — a page the kernel
/// never reports is not dirty, so clearing it costs nothing and keeps the call's
/// range aligned, which `ResetWriteWatch` requires.
///
/// Pure: unit-tested without Windows or title memory.
pub(crate) fn runs(found: &[usize], granularity: usize) -> Vec<(usize, usize)> {
    let gran = granularity.max(MIN_GRANULARITY);
    let mut addresses: Vec<usize> = found.to_vec();
    addresses.sort_unstable();
    addresses.dedup();
    let mut out: Vec<(usize, usize)> = Vec::new();
    for at in addresses {
        let start = at / gran * gran;
        let end = start.saturating_add(gran);
        match out.last_mut() {
            // Same or contiguous granularity block: coalesce into the current run.
            Some(run) if start <= run.0.saturating_add(run.1) => {
                let new_end = run.0.saturating_add(run.1).max(end);
                run.1 = new_end - run.0;
            }
            _ => out.push((start, end - start)),
        }
    }
    out
}

/// Clears the kernel's dirty bits for the pages it named. `found` is the whole
/// answer buffer, `count` how many entries of it the kernel filled, `granularity`
/// the unit it reported.
pub(crate) fn reset_found(found: &[usize], count: usize, granularity: usize) {
    let gran = granularity.max(MIN_GRANULARITY);
    let clear = runs(&found[..count], gran);
    ASKS.fetch_add(1, Ordering::Relaxed);
    let mut pages = 0u64;
    for (start, bytes) in &clear {
        // SAFETY: an address the kernel named as written, inside a reservation it
        // watches, with a size of whole pages of its granularity.
        let ok = unsafe {
            windows_sys::Win32::System::Memory::ResetWriteWatch(
                *start as *const std::ffi::c_void,
                *bytes,
            )
        } == 0;
        if ok {
            pages += (bytes / gran) as u64;
        } else {
            FAILED.fetch_add(1, Ordering::Relaxed);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    start = format!("{start:#x}"),
                    bytes,
                    "write watch: ResetWriteWatch refused (said once); those pages stay dirty and are copied again"
                );
            }
        }
    }
    RUNS.fetch_add(clear.len() as u64, Ordering::Relaxed);
    PAGES.fetch_add(pages, Ordering::Relaxed);
    let asks = ASKS.load(Ordering::Relaxed);
    if asks.is_multiple_of(EVERY) {
        tracing::info!(
            asks,
            pages = PAGES.load(Ordering::Relaxed),
            runs = RUNS.load(Ordering::Relaxed),
            failed = FAILED.load(Ordering::Relaxed),
            "write watch: asked without resetting, cleared only what the kernel found"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{parse, runs};
    const GRAN: usize = 4096;

    #[test]
    fn only_an_explicit_value_turns_it_on() {
        for v in ["1", "on", "ON", "true", "yes", " 1 ", "1\t"] {
            assert!(parse(Some(v)), "{v:?} should turn the asking over");
        }
        for v in ["", "0", "off", "OFF", "maybe", "2"] {
            assert!(
                !parse(Some(v)),
                "{v:?} should leave today's asking in place"
            );
        }
        assert!(!parse(None));
    }

    #[test]
    fn contiguous_pages_clear_as_one_run() {
        // The kernel answers whole pages of its own granularity, 4 KiB apart.
        let found = [0x10_0000, 0x10_1000, 0x10_2000, 0x40_0000];
        assert_eq!(
            runs(&found, GRAN),
            vec![(0x10_0000, 3 * GRAN), (0x40_0000, GRAN)]
        );
    }

    #[test]
    fn pages_64_kib_apart_are_not_one_run() {
        // `watch`'s own unit is 64 KiB; the kernel's answer is 4 KiB. Pages with a
        // gap of un-named pages between them stay separate runs.
        let found = [0x10_0000, 0x11_0000];
        assert_eq!(
            runs(&found, GRAN),
            vec![(0x10_0000, GRAN), (0x11_0000, GRAN)]
        );
    }

    #[test]
    fn an_out_of_order_or_repeated_answer_makes_whole_runs() {
        let found = [0x40_0000, 0x20_1000, 0x20_0000, 0x20_1000];
        assert_eq!(
            runs(&found, GRAN),
            vec![(0x20_0000, 2 * GRAN), (0x40_0000, GRAN)]
        );
    }

    #[test]
    fn unaligned_addresses_in_same_block_coalesce_once() {
        let found = [0x10_0000, 0x10_0040, 0x10_0fff, 0x10_1080];
        assert_eq!(runs(&found, GRAN), vec![(0x10_0000, 2 * GRAN)]);
    }

    #[test]
    fn nothing_named_clears_nothing() {
        assert!(runs(&[], GRAN).is_empty());
    }

    #[test]
    fn a_partial_answer_clears_only_the_pages_the_kernel_filled() {
        // The buffer is room for the whole asking; only the first `count` entries are answers.
        let found = [0x10_0000, 0x10_1000, 0, 0];
        assert_eq!(runs(&found[..2], GRAN), vec![(0x10_0000, 2 * GRAN)]);
    }

    #[test]
    fn a_granularity_below_a_page_clears_whole_pages() {
        assert_eq!(runs(&[0x10_0000], 0), vec![(0x10_0000, 4096)]);
    }
}
