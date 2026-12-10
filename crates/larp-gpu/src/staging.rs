//! Upload memory for bytes the CPU sends to buffers in the card's memory.
//! A user cuts a piece of `n` bytes, writes the bytes into it, and queues a
//! copy out of it; the submission that takes the copy marks the piece taken
//! by its number. Pieces are cut from arenas of [`ARENA`] bytes, and an arena
//! is cut from again once nothing waits in it and the highest submission
//! that took a piece of it has finished. A piece of more than
//! [`ARENA_PIECE_MOST`] bytes is an upload buffer of its own, which the
//! caller retires once its copy is on a queue.
//!
//! Each user keeps its own [`Staging`] behind its own lock (the buffer
//! objects' uploads, `crate::shadow`; the fed heap, `crate::heapfeed`): the
//! arenas are written only under it.
//!
//! The lock protects the arenas; the host's call that makes upload memory is
//! made with no lock held, since the submitting thread waits for the users'
//! locks. So [`Staging::cut`] never makes memory: where no arena has room
//! and none is free, or the piece is a buffer of its own, it says what is
//! wanted ([`Want`]). The user lets its lock go, has it made
//! ([`Want::make`]), takes the lock again and cuts the piece from what was
//! made ([`Staging::cut_with`]). Arenas are only ever added: one made by a
//! thread that another thread's arena overtook meanwhile is a spare.
//!
//! What the users keep for it: a piece's bytes are read and its copy queued
//! in one section of the user's lock, the cut included, so that a later
//! copy holds later bytes whichever threads make them.

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::host;

/// Bytes of an upload arena.
const ARENA: u64 = 16 << 20;
/// An upload of more than this gets a buffer of its own.
const ARENA_PIECE_MOST: u64 = 4 << 20;

/// Upload memory cut for one upload: the CPU writes the piece, and the
/// copy of the submission that takes it reads it.
pub(crate) struct Piece {
    pub(crate) buffer: ID3D12Resource,
    /// Where the piece begins in `buffer`.
    pub(crate) offset: u64,
    /// Where the CPU writes it (`buffer`'s mapping at `offset`).
    pub(crate) data: *mut u8,
    /// The arena it was cut from; none for a buffer of its own.
    pub(crate) arena: Option<usize>,
}

/// One arena of upload memory.
struct Arena {
    buffer: ID3D12Resource,
    data: *mut u8,
    /// Bytes cut since it was last (re)started.
    used: u64,
    /// Pieces cut and not yet taken by a submission or early copy-queue flush.
    waiting: u32,
    /// The highest submission that took a piece of it: it is used again
    /// once that one has finished and nothing waits in it.
    sent_in: u64,
    /// The highest `copy_fence` value signalled behind an early copy-queue
    /// flush that read a piece of it (0 if none): must also be completed
    /// before this arena is reused.
    copy_sent_in: u64,
}

/// Whether an arena (other than the current one) has no pinned pieces and all
/// GPU work (both host submissions and early copy-queue flushes) reading from
/// it has completed.
fn arena_reusable(waiting: u32, sent_in: u64, finished: u64, copy_sent_in: u64, copy_done: u64) -> bool {
    waiting == 0 && sent_in <= finished && (copy_sent_in == 0 || copy_sent_in <= copy_done)
}

/// A user's arenas.
pub(crate) struct Staging {
    arenas: Vec<Arena>,
    /// The arena pieces are cut from now.
    current: Option<usize>,
    /// The name its arenas are given on the host.
    name: &'static str,
    /// Told of every upload buffer made: whether an arena, and its bytes.
    made: fn(bool, u64),
}

// SAFETY: the arenas' mappings are written only by the holder of the
// `Staging` (each user keeps it behind its own lock); D3D12 objects are
// free-threaded.
unsafe impl Send for Staging {}

impl Staging {
    /// No arenas yet. `name`: what its arenas are called on the host;
    /// `made`: told of each upload buffer made (whether an arena, bytes).
    pub(crate) const fn new(name: &'static str, made: fn(bool, u64)) -> Staging {
        Staging { arenas: Vec::new(), current: None, name, made }
    }

    /// Upload memory for `len` bytes: from an arena, or a buffer of its own
    /// over [`ARENA_PIECE_MOST`]. Makes nothing: where that takes upload
    /// memory not yet made, what is wanted, which the caller makes with its
    /// lock let go and cuts from with [`Staging::cut_with`].
    pub(crate) fn cut(&mut self, len: u64) -> Result<Piece, Want> {
        let (name, made) = (self.name, self.made);
        let want = |own| Want { len, own, name, made };
        if len > ARENA_PIECE_MOST {
            return Err(want(true));
        }
        let piece = len.max(1).next_multiple_of(16);
        if self.current.is_none_or(|i| self.arenas[i].used + piece > ARENA) {
            let finished = crate::host::finished();
            let mut copy_done: Option<u64> = None;
            let current = self.current;
            let free = self.arenas.iter().enumerate().position(|(i, a)| {
                if Some(i) == current || a.waiting != 0 || a.sent_in > finished {
                    return false;
                }
                if a.copy_sent_in == 0 {
                    return true;
                }
                let done = *copy_done.get_or_insert_with(crate::host::copy_completed);
                arena_reusable(a.waiting, a.sent_in, finished, a.copy_sent_in, done)
            });
            let Some(i) = free else {
                return Err(want(false));
            };
            self.arenas[i].used = 0;
            self.current = Some(i);
        }
        Ok(self.cut_current(piece))
    }

    /// Upload memory for `len` bytes from `made` (a [`Want`]'s, made with
    /// no lock held): a buffer of its own is the piece; an arena is added
    /// to the arenas, becomes the current one if that has no room for the
    /// piece, and the piece is cut from the current one. `Err(made)`, with
    /// nothing changed, where `made` cannot hold the piece (an arena for a
    /// piece over [`ARENA_PIECE_MOST`], a buffer of its own shorter than
    /// `len`): never for the `len` of the [`Want`] it was made for. The
    /// caller drops it with its lock let go.
    pub(crate) fn cut_with(&mut self, len: u64, made: Made) -> Result<Piece, Made> {
        if made.own {
            if made.len < len {
                return Err(made);
            }
            return Ok(Piece { buffer: made.buffer, offset: 0, data: made.data, arena: None });
        }
        if len > ARENA_PIECE_MOST {
            return Err(made);
        }
        self.arenas.push(Arena {
            buffer: made.buffer,
            data: made.data,
            used: 0,
            waiting: 0,
            sent_in: 0,
            copy_sent_in: 0,
        });
        let piece = len.max(1).next_multiple_of(16);
        if self.current.is_none_or(|i| self.arenas[i].used + piece > ARENA) {
            self.current = Some(self.arenas.len() - 1);
        }
        Ok(self.cut_current(piece))
    }

    /// [`Staging::cut_with`] of `made` where there is some and it holds the
    /// piece, else [`Staging::cut`]. What of `made` is not used stays in it,
    /// for the caller to drop with its lock let go.
    pub(crate) fn cut_from(&mut self, len: u64, made: &mut Option<Made>) -> Result<Piece, Want> {
        match made.take().map(|m| self.cut_with(len, m)) {
            Some(Ok(piece)) => Ok(piece),
            Some(Err(m)) => {
                *made = Some(m);
                self.cut(len)
            }
            None => self.cut(len),
        }
    }

    /// A piece of `piece` bytes (on 16) from the current arena, which has
    /// room for it.
    fn cut_current(&mut self, piece: u64) -> Piece {
        let i = self.current.expect("an arena with room is current");
        let a = &mut self.arenas[i];
        let at = a.used;
        a.used += piece;
        a.waiting += 1;
        // SAFETY: inside the arena's mapping (`ARENA` bytes).
        Piece { buffer: a.buffer.clone(), offset: at, data: unsafe { a.data.add(at as usize) }, arena: Some(i) }
    }

    /// A piece cut from arena `arena` (a [`Piece`]'s) is taken by
    /// submission `number`: the arena is used again once that one has
    /// finished. Nothing for a buffer of its own.
    pub(crate) fn taken(&mut self, arena: Option<usize>, number: u64) {
        if let Some(i) = arena {
            let a = &mut self.arenas[i];
            a.waiting = a.waiting.saturating_sub(1);
            a.sent_in = a.sent_in.max(number);
        }
    }

    /// A piece cut from arena `arena` (a [`Piece`]'s) was flushed on the copy
    /// queue ahead of a host submission, signalled at `copy_fence_val`: the
    /// arena cannot be reused until `copy_fence` reaches `copy_fence_val` (as
    /// well as any submission recorded in `sent_in`). Nothing for a buffer of
    /// its own.
    pub(crate) fn taken_by_copy(&mut self, arena: Option<usize>, copy_fence_val: u64) {
        if let Some(i) = arena {
            let a = &mut self.arenas[i];
            a.waiting = a.waiting.saturating_sub(1);
            a.copy_sent_in = a.copy_sent_in.max(copy_fence_val);
        }
    }
}

/// Upload memory a [`Staging::cut`] wants made: an arena, or a buffer of
/// its own of `len` bytes.
pub(crate) struct Want {
    len: u64,
    own: bool,
    name: &'static str,
    made: fn(bool, u64),
}

/// Allocates CPU-written, GPU-read staging memory.
///
/// Under Wine/Proton (`on_wine == true`) when `rebar_enabled == true`
/// (`LARP_STAGING_REBAR=1`, default `0` for A/B testing) and local card
/// memory stays within the placeable budget (`cardmem::may_place`), prefers
/// a card-mapped buffer (`D3D12_HEAP_TYPE_GPU_UPLOAD` / ReBAR) and falls back
/// to a standard `UPLOAD` buffer when unavailable or out of VRAM.
fn allocate_staging<T>(
    rebar_enabled: bool,
    on_wine: bool,
    within_budget: impl FnOnce() -> bool,
    try_card: impl FnOnce() -> Option<T>,
    try_upload: impl FnOnce() -> Option<T>,
) -> Option<T> {
    if rebar_enabled && on_wine && within_budget() {
        try_card().or_else(try_upload)
    } else {
        try_upload()
    }
}

impl Want {
    /// Makes it on the host, with no lock of the user's held (the host's
    /// call may wait). `None` if the host made no upload buffer.
    pub(crate) fn make(self) -> Option<Made> {
        let host = host()?;
        let bytes = if self.own { self.len } else { ARENA };
        let (buffer, data) = allocate_staging(
            crate::perf_flags::staging_rebar(),
            crate::host::on_wine(),
            || crate::cardmem::may_place(bytes),
            || host.card_mapped_buffer(crate::hostmem::Pool::Upload, bytes),
            || host.upload_buffer(crate::hostmem::Pool::Upload, bytes),
        )?;
        if !self.own {
            let name = self.name;
            crate::host::name(&buffer, || name.into());
        }
        (self.made)(!self.own, bytes);
        Some(Made { buffer, data, own: self.own, len: bytes })
    }
}

/// Upload memory made for a [`Want`], for [`Staging::cut_with`].
pub(crate) struct Made {
    buffer: ID3D12Resource,
    data: *mut u8,
    own: bool,
    len: u64,
}

#[cfg(test)]
mod tests {
    use super::arena_reusable;

    #[test]
    fn arena_reusable_enforces_waiting_submission_and_copy_fence() {
        // Still pinned by an in-flight cut/flush -> never reusable.
        assert!(!arena_reusable(1, 5, 10, 0, 10));
        assert!(!arena_reusable(1, 5, 10, 7, 10));

        // Legacy submission-only arena (copy_sent_in == 0).
        assert!(!arena_reusable(0, 6, 5, 0, 0));
        assert!(arena_reusable(0, 5, 5, 0, 0));

        // Early-flushed arena must wait for copy_fence even if host submission finished.
        assert!(!arena_reusable(0, 5, 10, 8, 7));
        assert!(arena_reusable(0, 5, 10, 8, 8));
        assert!(arena_reusable(0, 5, 10, 8, 9));

        // Mixed arena must satisfy BOTH sent_in <= finished and copy_sent_in <= copy_done.
        assert!(!arena_reusable(0, 12, 10, 8, 10));
        assert!(!arena_reusable(0, 10, 10, 12, 10));
        assert!(arena_reusable(0, 10, 10, 10, 10));
    }

    #[test]
    fn allocate_staging_gates_card_mapped_on_rebar_flag_wine_budget_and_falls_back() {
        use super::allocate_staging;

        // Opt-in flag disabled (default): must never try budget or card-mapped.
        let mut budget_called = false;
        let mut card_called = false;
        let got = allocate_staging(
            false,
            true,
            || {
                budget_called = true;
                true
            },
            || {
                card_called = true;
                Some("card_mapped")
            },
            || Some("upload"),
        );
        assert_eq!(got, Some("upload"));
        assert!(!budget_called);
        assert!(!card_called);

        // Opt-in flag enabled under Wine + within budget: prefers card-mapped.
        let mut fallback_called = false;
        let got = allocate_staging(
            true,
            true,
            || true,
            || Some("card_mapped"),
            || {
                fallback_called = true;
                Some("upload")
            },
        );
        assert_eq!(got, Some("card_mapped"));
        assert!(!fallback_called);

        // Falls back to upload if card-mapped fails.
        assert_eq!(
            allocate_staging(true, true, || true, || None, || Some("upload")),
            Some("upload")
        );

        // Over budget under Wine: skips card-mapped.
        let mut card_called = false;
        let got = allocate_staging(
            true,
            true,
            || false,
            || {
                card_called = true;
                Some("card_mapped")
            },
            || Some("upload"),
        );
        assert_eq!(got, Some("upload"));
        assert!(!card_called);

        // Native Windows even with flag enabled: skips budget and card-mapped.
        let mut budget_called = false;
        let mut card_called = false;
        let got = allocate_staging(
            true,
            false,
            || {
                budget_called = true;
                true
            },
            || {
                card_called = true;
                Some("card_mapped")
            },
            || Some("upload"),
        );
        assert_eq!(got, Some("upload"));
        assert!(!budget_called);
        assert!(!card_called);
    }
}
