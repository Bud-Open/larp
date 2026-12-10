//! The graphics pipelines draws have asked for, across runs, made and kept
//! at the start (`LARP_KEEP_USED`, on unless `0`; bounded to the
//! `LARP_KEEP_USED_MAX` most recently used keys, default `4096`).
//!
//! A graphics pipeline made at the menu with nothing asking for it is
//! released, its blob on disk (`super::make`, [`super::make::Pending`]'s
//! making), and the first draw with it makes it again on the thread that
//! asks. Loaded from a blob that is milliseconds for one; a place seen for
//! the first time in a run draws with hundreds in a frame, one after the
//! other on that thread, and a blob the host refuses is compiled there.
//! One PC (Ryzen 5 7500F, RTX 3080 Ti, 2026-12-05): frames of 0.4 to 7.4 s
//! every 10 to 25 s of driving, the card at 0 % meanwhile, in every run
//! anew, and none for four minutes once the places had been seen.
//!
//! So the key of every graphics pipeline a draw asks for is written to
//! `used-pipelines.txt` in the pipelines' folder, a line each, as it is
//! first asked in a run (including keys written by earlier runs so the
//! file's order reflects last use). At the next start the workers keep up
//! to `LARP_KEEP_USED_MAX` most recently used keys and prune the rest so
//! the file and resident pipeline count stay bounded.

use std::collections::HashSet;
use std::io::Write;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

const FILE: &str = "used-pipelines.txt";
/// The keys kept without `LARP_KEEP_USED_MAX`.
const MAX: usize = 4096;

/// `LARP_KEEP_USED`: on unless it is `0`.
fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_KEEP_USED").map_or(true, |v| v.trim() != "0"))
}

/// `LARP_KEEP_USED_MAX`: how many keys are kept ([`MAX`] unless a positive number).
fn max() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("LARP_KEEP_USED_MAX")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|n| *n > 0)
            .unwrap_or(MAX)
    })
}

/// The `max` most recently used keys of the file's text, the most recent
/// last: its whole lines of a key's form (a line cut short by a run that
/// ended while writing is left out), each key at its last line.
fn recent(text: &str, max: usize) -> Vec<&str> {
    let mut seen = HashSet::new();
    let mut keys: Vec<&str> = text
        .lines()
        .rev()
        .filter(|l| l.len() == 32 && l.bytes().all(|b| b.is_ascii_hexdigit()))
        .filter(|l| seen.insert(*l))
        .take(max)
        .collect();
    keys.reverse();
    keys
}

/// What a run knows of the list.
struct Used {
    /// The keys earlier runs left, as this start kept them.
    earlier: HashSet<String>,
    /// Those this run has written.
    noted: HashSet<String>,
    /// The file, to append to.
    file: Option<std::fs::File>,
}

impl Used {
    /// Reads the list in `dir`, keeps its `max` most recent keys and, when
    /// the file held more lines than those, writes it again with them alone.
    fn open(dir: &Path, max: usize) -> Used {
        let _ = std::fs::create_dir_all(dir);
        let path = dir.join(FILE);
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let kept = recent(&text, max);
        if text.lines().count() > kept.len() {
            let whole: String = kept.iter().map(|k| format!("{k}\n")).collect();
            let tmp = dir.join(format!("{FILE}.tmp"));
            if std::fs::write(&tmp, whole).and_then(|()| std::fs::rename(&tmp, &path)).is_err() {
                let _ = std::fs::remove_file(&tmp);
            }
        }
        let earlier = kept.into_iter().map(str::to_owned).collect();
        let file = match std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            Ok(f) => Some(f),
            Err(e) => {
                tracing::warn!(path = %path.display(), error = %e, "pipelines: could not open used-pipelines.txt for writing");
                None
            }
        };
        Used { earlier, noted: HashSet::new(), file }
    }

    /// A draw asked for `key`: written once a run, at the file's end.
    fn note(&mut self, key: &str) {
        if !self.noted.insert(key.to_owned()) {
            return;
        }
        if let Some(file) = self.file.as_mut() {
            let _ = file.write_all(format!("{key}\n").as_bytes());
        }
    }
}

/// The list, once the pipelines' folder is known ([`with`]).
static USED: Mutex<Option<Used>> = Mutex::new(None);

fn with<T>(dir: Option<&Path>, f: impl FnOnce(&mut Used) -> T) -> Option<T> {
    let mut used = USED.lock().unwrap_or_else(|e| e.into_inner());
    if used.is_none() {
        let dir = dir?;
        let limit = max();
        let read = Used::open(dir, limit);
        tracing::info!(
            keys = read.earlier.len(),
            at_most = limit,
            "pipelines: the graphics pipelines draws of earlier runs asked for are made at the start and kept (LARP_KEEP_USED, LARP_KEEP_USED_MAX)"
        );
        *used = Some(read);
    }
    used.as_mut().map(f)
}

/// Whether a draw of an earlier run asked for the pipeline with `key`: it
/// is made at the start and kept.
pub(crate) fn wanted(key: &str, dir: Option<&Path>) -> bool {
    on() && with(dir, |used| used.earlier.contains(key)).unwrap_or(false)
}

/// A draw asked for the graphics pipeline with `key` for the first time in
/// this run: written down so its recency is refreshed for the next start.
pub(crate) fn note(key: &str, dir: Option<&Path>) {
    if on() {
        with(dir, |used| used.note(key));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: &str = "0123456789abcdef0123456789abcdef";
    const B: &str = "ffffffffffffffffffffffffffffffff";
    const C: &str = "00112233445566778899aabbccddeeff";

    #[test]
    fn the_most_recent_keys_are_kept_each_at_its_last_line() {
        let text = format!("{A}\n\n{B}\n0123456789abcdef\nnot a key at all, thirty-two long!\n{A}\n{C}\n");
        assert_eq!(recent(&text, 10), [B, A, C]);
        assert_eq!(recent(&text, 2), [A, C]);
        assert!(recent("", 2).is_empty());
    }

    #[test]
    fn a_start_forgets_what_is_past_the_limit_and_a_draw_renews_a_key() {
        let dir = std::env::temp_dir().join(format!("larp-used-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut first = Used::open(&dir, 2);
        assert!(first.earlier.is_empty());
        for key in [A, B, C, A, A] {
            first.note(key);
        }
        drop(first);
        assert_eq!(std::fs::read_to_string(dir.join(FILE)).unwrap(), format!("{A}\n{B}\n{C}\n"));
        let mut second = Used::open(&dir, 2);
        assert!(!second.earlier.contains(A) && second.earlier.contains(B) && second.earlier.contains(C));
        assert_eq!(std::fs::read_to_string(dir.join(FILE)).unwrap(), format!("{B}\n{C}\n"));
        second.note(B);
        drop(second);
        let third = Used::open(&dir, 1);
        assert!(third.earlier.contains(B) && !third.earlier.contains(C));
        drop(third);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn open_creates_missing_directory_and_persists_keys() {
        let root = std::env::temp_dir().join(format!("larp-used-cold-{}", std::process::id()));
        let dir = root.join("nested").join("pipelines");
        let _ = std::fs::remove_dir_all(&root);
        assert!(!dir.exists());

        let mut first = Used::open(&dir, 4);
        assert!(dir.is_dir(), "Used::open must create missing pipelines directory");
        first.note(A);
        first.note(B);
        drop(first);

        let text = std::fs::read_to_string(dir.join(FILE)).expect("used-pipelines.txt must be written");
        assert_eq!(text, format!("{A}\n{B}\n"));

        let second = Used::open(&dir, 4);
        assert!(second.earlier.contains(A) && second.earlier.contains(B));
        drop(second);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
