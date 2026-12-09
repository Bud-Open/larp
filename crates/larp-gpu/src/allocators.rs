//! The host's command allocators, shared by the lists a thread records one
//! after another in a frame.
//!
//! D3D12's rules: an allocator backs any number of lists, but only one of
//! them may be recording at a time; it may be reset only once the card
//! runs no list recorded from it; a list may be reset onto any allocator of
//! its type once it is closed, its earlier submission still running or
//! not. Its memory grows with what is recorded and is reused, not given
//! back, at its reset.
//!
//! So an allocator is taken by a thread for the frame (`crate::queue`'s
//! presents) it is taken in, and every list that thread opens in that frame
//! records from it while no other list is recording from it (a second list
//! the thread has open at the same time takes a second allocator). Each
//! list opened on it holds a [`Lease`] until its recording is done with:
//! the list is opened again (its submission has finished by then), given
//! back once its flight has landed, or dropped. When the frame has moved on
//! and every lease is back, the allocator is reset and kept for the next
//! thread that needs one. The lists the card may still run hold their
//! leases, and only those: that is what keeps an allocator from being reset
//! under them, whichever thread recorded, submitted or landed them.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;

/// The kinds of allocator: for direct lists (both host queues run them,
/// `crate::queues::COMPUTE_TYPE`) and for the copy queue's.
pub(crate) const DIRECT: usize = 0;
pub(crate) const COPY: usize = 1;
const KINDS: [D3D12_COMMAND_LIST_TYPE; 2] = [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COPY];

/// One allocator and what it is used for.
struct Pooled {
    allocator: ID3D12CommandAllocator,
    kind: usize,
    state: Mutex<State>,
    /// When it was made ([`retire`]).
    born: Instant,
}

// SAFETY: D3D12 allocators may be used from any thread; every use of this
// one (a list opened on it, its reset) is claimed under `state` first, so
// two threads never use it at once.
unsafe impl Send for Pooled {}
// SAFETY: as above.
unsafe impl Sync for Pooled {}

#[derive(Default)]
struct State {
    /// Leases out: lists recorded from it since its reset whose recording
    /// is not done with.
    leases: u32,
    /// One of those lists is recording.
    recording: bool,
    /// In a thread's allocators for the frame ([`Taken`]): lists may still
    /// be opened on it.
    taken: bool,
    /// The last frame a list was opened on it, for the counts.
    frame: u64,
}

impl Drop for Pooled {
    fn drop(&mut self) {
        COUNTS[ALIVE].fetch_sub(1, Relaxed);
    }
}

/// What a list holds of the allocator it was opened on, until its recording
/// is done with: dropped, it gives the allocator back.
pub(crate) struct Lease {
    pooled: Arc<Pooled>,
    /// The list is recording (opened and not closed yet).
    recording: AtomicBool,
}

impl Lease {
    /// The list was closed: the allocator may take another list.
    pub(crate) fn closed(&self) {
        if self.recording.swap(false, Relaxed) {
            lock(&self.pooled).recording = false;
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = lock(&self.pooled);
        if *self.recording.get_mut() {
            state.recording = false;
        }
        state.leases -= 1;
        if state.leases == 0 && !state.taken {
            drop(state);
            free(self.pooled.clone());
        }
    }
}

fn lock(pooled: &Pooled) -> std::sync::MutexGuard<'_, State> {
    pooled.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// Allocators reset, with no list recorded from them, by kind, each with
/// the time it was kept (in the order kept: the first waited longest).
static FREE: Mutex<[Vec<(Arc<Pooled>, Instant)>; 2]> = Mutex::new([Vec::new(), Vec::new()]);

/// Allocators let go since the start ([`retire`]).
static RETIRED: AtomicU64 = AtomicU64::new(0);

/// An allocator older than this is let go at its reset instead of kept.
const MAX_AGE: Duration = Duration::from_secs(120);
/// An allocator kept reset this long with no thread taking it is let go.
const IDLE: Duration = Duration::from_secs(30);

/// Whether allocators are let go after [`MAX_AGE`] / [`IDLE`] (upstream #4460):
/// on by default under Wine only; `LARP_ALLOCATOR_RETIRE=0` keeps them, `=1`
/// lets them go on native Windows too. Under vkd3d-proton/RADV a reset
/// allocator keeps its command buffers' memory, so VRAM use outside the
/// layer's pools grows for the whole session.
fn retire() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("LARP_ALLOCATOR_RETIRE").ok();
        let on = retire_from(value.as_deref(), crate::host::on_wine);
        tracing::info!(
            on,
            "command allocators: let go at their reset after {} s, and after {} s kept with no thread \
             taking them (LARP_ALLOCATOR_RETIRE; default on under Wine)",
            MAX_AGE.as_secs(),
            IDLE.as_secs()
        );
        on
    })
}

/// [`retire`] from the variable's value: an on/off word decides, anything
/// else leaves it to `wine`.
fn retire_from(value: Option<&str>, wine: impl FnOnce() -> bool) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => false,
        Some("1" | "on" | "true" | "yes") => true,
        _ => wine(),
    }
}

/// How many of `kept` (times, in the order kept) waited `idle` or longer at
/// `now`: the first that many.
fn waited_too_long(kept: impl IntoIterator<Item = Instant>, now: Instant, idle: Duration) -> usize {
    kept.into_iter().take_while(|&at| now.saturating_duration_since(at) >= idle).count()
}

/// Lets allocators go on a thread of their own (freeing a full one takes a
/// few milliseconds in vkd3d-proton and RADV).
fn let_go(gone: Vec<Arc<Pooled>>) {
    if gone.is_empty() {
        return;
    }
    RETIRED.fetch_add(gone.len() as u64, Relaxed);
    static TO: OnceLock<Mutex<Option<std::sync::mpsc::Sender<Vec<Arc<Pooled>>>>>> = OnceLock::new();
    let to = TO.get_or_init(|| {
        let (send, receive) = std::sync::mpsc::channel::<Vec<Arc<Pooled>>>();
        let spawned = std::thread::Builder::new().name("larp-allocators-let-go".into()).spawn(move || {
            for gone in receive {
                drop(gone);
            }
        });
        Mutex::new(spawned.ok().map(|_| send))
    });
    let sent = match &*to.lock().unwrap_or_else(|e| e.into_inner()) {
        Some(send) => send.send(gone).map_err(|e| e.0),
        None => Err(gone),
    };
    // No thread: they go here.
    drop(sent);
}

/// Keeps a reset allocator for reuse, or lets it (and any kept too long) go.
fn keep(pooled: Arc<Pooled>) {
    let retire = retire();
    if retire && pooled.born.elapsed() >= MAX_AGE {
        let_go(vec![pooled]);
        return;
    }
    let kind = pooled.kind;
    let now = Instant::now();
    let gone = {
        let mut free = FREE.lock().unwrap_or_else(|e| e.into_inner());
        free[kind].push((pooled, now));
        if retire {
            let n = waited_too_long(free[kind].iter().map(|&(_, at)| at), now, IDLE);
            free[kind].drain(..n).map(|(p, _)| p).collect()
        } else {
            Vec::new()
        }
    };
    let_go(gone);
}

/// Allocators with no lease and no thread holding them, waiting for
/// `allocator.Reset()` on the background reset thread (or on demand in
/// [`take`]), by kind.
static NEEDS_RESET: (Mutex<[Vec<Arc<Pooled>>; 2]>, Condvar) =
    (Mutex::new([Vec::new(), Vec::new()]), Condvar::new());

fn parse_env_enabled(val: Option<&str>) -> bool {
    match val {
        Some(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"),
        None => true,
    }
}

/// Whether `ID3D12CommandAllocator::Reset()` is offloaded to the normal-priority
/// `larp-alloc-reset` worker (`LARP_ASYNC_ALLOC_RESET`, default on; `0`/`off` disables).
fn async_reset_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_env_enabled(std::env::var("LARP_ASYNC_ALLOC_RESET").ok().as_deref());
        tracing::info!(on, "command allocators: async reset worker (LARP_ASYNC_ALLOC_RESET)");
        on
    })
}

fn reset_allocator(pooled: &Pooled) {
    // SAFETY: every list recorded from it since its reset gave its lease
    // back: none is recording, and none the card may still run.
    if let Err(e) = unsafe { pooled.allocator.Reset() } {
        crate::host::fail(format_args!("a command allocator did not reset ({e})"));
    }
    COUNTS[RESET].fetch_add(1, Relaxed);
}

fn reset_worker() {
    loop {
        let pooled = {
            let mut queue = NEEDS_RESET.0.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(p) = queue[DIRECT].pop().or_else(|| queue[COPY].pop()) {
                    break p;
                }
                queue = NEEDS_RESET.1.wait(queue).unwrap_or_else(|e| e.into_inner());
            }
        };
        reset_allocator(&pooled);
        keep(pooled);
    }
}

fn ensure_reset_thread() {
    static THREAD: std::sync::Once = std::sync::Once::new();
    THREAD.call_once(|| {
        // Intentionally runs at default THREAD_PRIORITY_NORMAL (never
        // BELOW_NORMAL) to avoid WDDM priority inversion inside
        // ID3D12CommandAllocator::Reset.
        if let Err(e) = std::thread::Builder::new()
            .name("larp-alloc-reset".into())
            .spawn(reset_worker)
        {
            tracing::warn!(error = %e, "command allocators: no thread to reset allocators");
        }
    });
}

/// Resets an allocator no lease and no thread holds and keeps it for reuse.
/// (Nothing else can reach it: no thread takes it, no list is on it.)
fn free(pooled: Arc<Pooled>) {
    if async_reset_enabled() {
        ensure_reset_thread();
        let kind = pooled.kind;
        let mut queue = NEEDS_RESET.0.lock().unwrap_or_else(|e| e.into_inner());
        let was_empty = queue[0].is_empty() && queue[1].is_empty();
        queue[kind].push(pooled);
        drop(queue);
        if was_empty {
            NEEDS_RESET.1.notify_one();
        }
        return;
    }
    reset_allocator(&pooled);
    keep(pooled);
}

/// A thread's allocators for the frame, by kind.
struct Taken {
    frame: u64,
    by_kind: [Vec<Arc<Pooled>>; 2],
}

impl Taken {
    /// The frame moved on (or the thread ends): its allocators take no
    /// more lists, and those with no lease out are reset.
    fn let_go(&mut self) {
        for pooled in self.by_kind.iter_mut().flat_map(std::mem::take) {
            let mut state = lock(&pooled);
            state.taken = false;
            if state.leases == 0 {
                drop(state);
                free(pooled);
            }
        }
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        self.let_go();
    }
}

thread_local! {
    static TAKEN: RefCell<Taken> = const { RefCell::new(Taken { frame: 0, by_kind: [Vec::new(), Vec::new()] }) };
}

/// Opens a list on an allocator of `kind` of this thread's (`with` resets a
/// list onto it, or makes one on it): the lease it holds, and what `with`
/// gave.
fn open_with<T>(
    kind: usize,
    with: impl FnOnce(&ID3D12CommandAllocator) -> windows::core::Result<T>,
) -> windows::core::Result<(Lease, T)> {
    let frame = crate::queue::presented();
    let pooled = TAKEN
        .try_with(|taken| -> windows::core::Result<Arc<Pooled>> {
            let mut taken = taken.borrow_mut();
            if taken.frame != frame {
                taken.let_go();
                taken.frame = frame;
            }
            let found = taken.by_kind[kind].iter().find(|p| claim(p, frame)).cloned();
            match found {
                Some(p) => Ok(p),
                None => {
                    let p = take(kind, true)?;
                    claim(&p, frame);
                    taken.by_kind[kind].push(p.clone());
                    Ok(p)
                }
            }
        })
        .unwrap_or_else(|_| {
            // The thread is ending: one allocator for this list alone.
            let p = take(kind, false)?;
            claim(&p, frame);
            Ok(p)
        })?;
    let lease = Lease { pooled, recording: AtomicBool::new(true) };
    COUNTS[LISTS].fetch_add(1, Relaxed);
    let made = with(&lease.pooled.allocator)?;
    Ok((lease, made))
}

/// Claims `pooled` for a list to record on, if none is recording on it.
fn claim(pooled: &Pooled, frame: u64) -> bool {
    let mut state = lock(pooled);
    if state.recording {
        return false;
    }
    state.recording = true;
    state.leases += 1;
    if state.frame != frame {
        state.frame = frame;
        COUNTS[USED].fetch_add(1, Relaxed);
    }
    true
}

/// A reset allocator of `kind`, kept or made, taken by a thread (`taken`)
/// or by one list alone.
fn take(kind: usize, taken: bool) -> windows::core::Result<Arc<Pooled>> {
    let from_free = FREE.lock().unwrap_or_else(|e| e.into_inner())[kind].pop().map(|(p, _)| p);
    let kept = match from_free {
        Some(p) => Some(p),
        None => {
            let pending = NEEDS_RESET.0.lock().unwrap_or_else(|e| e.into_inner())[kind].pop();
            if let Some(ref p) = pending {
                reset_allocator(p);
            }
            pending
        }
    };
    let pooled = match kept {
        Some(p) => p,
        None => {
            let Some(host) = crate::host::host() else {
                return Err(windows::core::Error::empty());
            };
            crate::made::at(if kind == COPY { "copy command allocator" } else { "command allocator" }, 0);
            // SAFETY: plain object creation.
            let allocator: ID3D12CommandAllocator = unsafe { host.device.CreateCommandAllocator(KINDS[kind]) }?;
            COUNTS[ALIVE].fetch_add(1, Relaxed);
            Arc::new(Pooled { allocator, kind, state: Mutex::default(), born: Instant::now() })
        }
    };
    lock(&pooled).taken = taken;
    Ok(pooled)
}

/// Opens the closed list `list`, of `kind`, for recording on one of this
/// thread's allocators: the lease it holds until its recording is done
/// with. The list's earlier submission need not have finished.
pub(crate) fn open(kind: usize, list: &ID3D12GraphicsCommandList) -> windows::core::Result<Lease> {
    // SAFETY: a closed list of ours, onto an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { list.Reset(allocator, None) }).map(|(lease, ())| lease)
}

/// A new list of `kind`, open for recording on one of this thread's
/// allocators, and its lease.
pub(crate) fn create(kind: usize, device: &ID3D12Device) -> windows::core::Result<(Lease, ID3D12GraphicsCommandList)> {
    // SAFETY: plain object creation, on an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { device.CreateCommandList(0, KINDS[kind], allocator, None) })
}

/// A new list of `kind`, closed, on no allocator ([`open`] opens it).
pub(crate) fn closed_list(kind: usize, device: &ID3D12Device) -> windows::core::Result<ID3D12GraphicsCommandList> {
    use windows::core::Interface;
    // SAFETY: plain object creation.
    unsafe { device.cast::<ID3D12Device4>()?.CreateCommandList1(0, KINDS[kind], D3D12_COMMAND_LIST_FLAG_NONE) }
}

const USED: usize = 0;
const RESET: usize = 1;
const LISTS: usize = 2;
const SKIPPED: usize = 3;
const ALIVE: usize = 4;
/// Since the last report: allocators a list was opened on in a frame
/// (counted once a frame each), allocator resets, lists opened on them,
/// host lists a submission did not send as they held nothing
/// ([`skipped`]); and allocators alive.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// A submission did not send a host list: it was given back with nothing
/// recorded since (a title list submitted again with no reset).
pub(crate) fn skipped() {
    COUNTS[SKIPPED].fetch_add(1, Relaxed);
}

/// Since the last report (diagnostics): host lists sent that hold no work
/// by `crate::host::HostList::untouched` (no draw, dispatch, copy, clear,
/// texture state or bottom-of-pipe write; barriers on no texture and state
/// alone do not count).
#[cfg(feature = "diagnostics")]
static UNTOUCHED: AtomicU64 = AtomicU64::new(0);

/// A host list with no work by that measure was sent (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn sent_untouched() {
    UNTOUCHED.fetch_add(1, Relaxed);
}

/// The report's line, per frame (every build, beside the host objects
/// made).
pub(crate) fn log(frames: f64) {
    let [used, reset, lists, skipped] = [USED, RESET, LISTS, SKIPPED].map(|i| COUNTS[i].swap(0, Relaxed));
    let free = FREE.lock().unwrap_or_else(|e| e.into_inner()).iter().map(Vec::len).sum::<usize>();
    #[cfg(feature = "diagnostics")]
    let untouched = format!(
        "; host lists sent that hold no work (no draw, dispatch, copy, clear, texture state or bottom-of-pipe write) {:.1}",
        UNTOUCHED.swap(0, Relaxed) as f64 / frames
    );
    #[cfg(not(feature = "diagnostics"))]
    let untouched = "";
    tracing::debug!(
        "command allocators a frame: {:.1} recorded into, {:.1} lists opened on them ({:.1} an allocator), {:.1} reset; \
         {} alive, {free} of them reset and free, {} let go since the start; host lists not sent as they held nothing {:.1}{untouched}",
        used as f64 / frames,
        lists as f64 / frames,
        lists as f64 / used.max(1) as f64,
        reset as f64 / frames,
        COUNTS[ALIVE].load(Relaxed),
        RETIRED.load(Relaxed),
        skipped as f64 / frames,
    );
}
