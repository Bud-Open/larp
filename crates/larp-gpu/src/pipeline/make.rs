//! Host pipelines are made by workers, from the start on: every pipeline
//! the list of an earlier run names ([`listed`], `super::created`) and
//! every one the title creates is queued at once, and the title is kept at
//! its menu until the queue is empty ([`holding_input`]), with the count
//! across the top of the picture ([`progress`]). Translating a shader and
//! the host driver's compile take from milliseconds to seconds each, and
//! the title draws with any of its 84,000 pipelines with no word before:
//! made at the first draw, each held the title's thread for its making
//! (one run: 1,050 first uses in 19 minutes of driving, 809 made by
//! title threads).
//!
//! A draw or dispatch whose pipeline is still not made (a first run has no
//! list, and the title creates its second batch 23 s before its world)
//! asks for it ahead of the queue and waits ([`ready`]).
//!
//! A graphics pipeline made before any draw asked for it is released as
//! soon as it is made ([`Pending::make`]): what its making leaves is its
//! cached blob on disk (`super::blobs`), compiled if the host had none or
//! refused the one it had, and the first draw with it makes it again from
//! that blob, in milliseconds, on the thread that asks ([`claim`]). Kept
//! alive, each of the 95,000 held its own cache of the driver's code and
//! its SPIR-V in the host's memory for the whole run (11.7 GB resident in
//! one run, the size of the blobs on disk), for the few thousand a
//! session draws with.
//!
//! A compute pipeline is kept from its making on, as the title holds its
//! own: it creates each of its few thousand before its world. They are the
//! slowest to make again from a blob, a thread that dispatches with one not
//! made makes it itself, and a dispatch dropped meanwhile loses what later
//! passes and frames read ([`Pending::lasting`]).

use std::cmp::{Ordering as CmpOrdering, Reverse};
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queue_state: AtomicU8,
    made: OnceLock<Option<HostPipeline>>,
    /// What identifies it across runs (shader containers and state).
    key: String,
    /// The frame a draw or dispatch first asked for it in ([`first_ask`]).
    asked: AtomicU64,
    /// It was made with nothing asking for it and released
    /// ([`Pending::make`]): the title's creation of it queues it no more
    /// ([`queue`]), the first draw or dispatch with it does.
    warmed: AtomicBool,
    /// Draws and dispatches dropped while it was being made: how many, the
    /// first and the last frame ([`note_dropped`]).
    #[cfg(feature = "diagnostics")]
    dropped: Mutex<Option<(u64, u64, u64)>>,
    /// A budgeted wait already dropped a draw with this non-quad pipeline:
    /// never budget-drop it again (`ready` waits in full), so a one-time draw
    /// unknown to [`Pending::lasting`] can only be lost once per pipeline (#335).
    /// `quad_mask` variants (`base.is_some()`) never set this flag and keep
    /// their 0 ms async `base` fallback (`ea553e7`).
    dropped_once: AtomicBool,
    /// The quad mask variant of this one's pipeline ([`Pending::quad_of`]),
    /// made with its graphics state.
    base: Option<Arc<Pending>>,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        let key = key_of(shaders.iter().map(|s| (s.stage, s.hash.as_str())), graphics.as_deref());
        Pending {
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            made: OnceLock::new(),
            key,
            asked: AtomicU64::new(u64::MAX),
            warmed: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            dropped: Mutex::new(None),
            dropped_once: AtomicBool::new(false),
            base: None,
        }
    }

    /// What the quad mask variant of `base`'s host pipeline is made from
    /// (`super::quad_pipeline`): the same shaders and graphics state, and a key
    /// of its own.
    pub(crate) fn quad_of(base: &Arc<Pending>) -> Pending {
        Pending {
            shaders: base.shaders.clone(),
            graphics: None,
            queue_state: AtomicU8::new(NOT_QUEUED),
            made: OnceLock::new(),
            key: quad_key(&base.key),
            asked: AtomicU64::new(u64::MAX),
            warmed: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            dropped: Mutex::new(None),
            dropped_once: AtomicBool::new(false),
            base: Some(base.clone()),
        }
    }

    /// What identifies it across runs ([`key_of`]).
    pub(crate) fn key(&self) -> &str {
        &self.key
    }

    /// Makes the host pipeline, and keeps it if it is a compute pipeline,
    /// if a draw has asked for it or if it cannot be made (which is kept
    /// as the answer); a graphics pipeline nothing has asked for is
    /// released, its blob on disk, and stands as not queued again. That
    /// choice is made under the queue's lock, where a first ask queues it
    /// ([`start`]): an ask before the choice is seen by it, and one after
    /// finds the pipeline not queued.
    fn make(&self) {
        if self.made.get().is_some() {
            return;
        }
        if let Some(why) = left_out(&self.shaders) {
            tracing::info!(pipeline = %self.key, reason = why, "pipeline: left out");
            let _ = self.made.set(None);
            let (lock, done) = &DONE;
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            done.notify_all();
            return;
        }
        let host = || match &self.base {
            None => HostPipeline::new(&self.shaders, self.graphics.as_deref(), false),
            Some(base) => {
                let made = HostPipeline::new(&self.shaders, base.graphics.as_deref(), true);
                if let Some(p) = &made {
                    tracing::debug!(shaders = ?self.shaders, pixel_stage_added = p.quad_stage, "quad mask variant: made");
                    #[cfg(feature = "diagnostics")]
                    crate::draw::quad_variant_made(p.quad_stage);
                }
                made
            }
        };
        // A graphics pipeline nothing has asked for is made only for its
        // blob (released below), so not at all when its blob is there
        // already (`super::blobs::unless_on_disk`): at a start after the
        // first, the listed ones were all read and created from their blobs
        // and released again, 102,687 in 43 to 47 s of the menu's hold
        // (two runs: 17 GB of blobs read). A draw asking for it
        // since makes it now; one asking later finds it released.
        // One a draw of an earlier run asked for is made now and kept
        // (`super::used`): its first draw of this run does not wait.
        let wanted = !self.computes() && super::used::wanted(&self.key, super::blobs::dir().map(|d| d.as_path()));
        let warming = !self.computes() && !wanted && self.asked.load(Ordering::Relaxed) == u64::MAX;
        let (mut made, passed) = super::blobs::unless_on_disk(warming, host);
        if passed {
            let released = {
                let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                let asked = self.asked.load(Ordering::Relaxed) != u64::MAX;
                if !asked {
                    self.warmed.store(true, Ordering::Relaxed);
                    self.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
                }
                !asked
            };
            if released {
                let (lock, done) = &DONE;
                let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
                done.notify_all();
                return;
            }
            made = host();
        }
        let compute = made.is_some() && self.computes();
        let keep = made.is_none() || compute || wanted || {
            let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            let asked = self.asked.load(Ordering::Relaxed) != u64::MAX;
            if !asked {
                self.warmed.store(true, Ordering::Relaxed);
                self.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
            }
            asked
        };
        if keep {
            let kept = if compute { &KEPT_COMPUTE } else { &KEPT_FOR_DRAWS };
            kept.fetch_add(u64::from(made.is_some()), Ordering::Relaxed);
            let _ = self.made.set(made);
        } else {
            RELEASED.fetch_add(1, Ordering::Relaxed);
            drop(made);
        }
        {
            let (lock, done) = &DONE;
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            done.notify_all();
        }
        #[cfg(feature = "diagnostics")]
        if let Some((count, first, last)) = self.dropped.lock().unwrap_or_else(|e| e.into_inner()).take() {
            tracing::debug!(
                count,
                first,
                last,
                shaders = %self.named(),
                "pipeline: made after draws or dispatches with it were dropped while it was being made"
            );
        }
    }

    /// Whether it is a compute pipeline.
    fn computes(&self) -> bool {
        matches!(self.shaders.as_slice(), [only] if only.stage == "compute")
    }

    /// Total console shader container size in bytes (used for LPT compute scheduling).
    fn shader_bytes(&self) -> usize {
        self.shaders.iter().map(|s| s.container_len()).sum()
    }

    /// Whether any shader of this pipeline is actively being translated by another
    /// thread right now (used by [`Queue::pop`] to avoid `OnceLock` convoys).
    fn has_translating_shader(&self) -> bool {
        self.shaders.iter().any(|s| s.is_translating())
    }

    /// Whether what a draw or dispatch with it would have written can be
    /// lost for good when it is dropped ([`wait_lasting`]): a dispatch's
    /// results are read by later passes and frames, and the title's
    /// decoration bake draws its characters' skin once, while it loads.
    fn lasting(&self) -> bool {
        self.computes()
            || self.shaders.iter().any(|s| crate::draw::BAKE_PIXEL_SHADERS.contains(&s.hash.as_str()))
    }

    /// Its shaders with the title's names for them, from their containers
    /// (diagnostics).
    #[cfg(feature = "diagnostics")]
    fn named(&self) -> String {
        let named: Vec<String> = self
            .shaders
            .iter()
            .map(|s| {
                let name = s.container_bytes().and_then(|b| entry_name(&b).map(str::to_owned));
                format!("{} {} {}", s.stage, s.hash, name.as_deref().unwrap_or("?"))
            })
            .collect();
        named.join(", ")
    }
}

/// What identifies a title pipeline across runs: its shaders, by stage and
/// container hash, and all its graphics state holds.
pub(crate) fn key_of<'a>(shaders: impl Iterator<Item = (&'a str, &'a str)>, graphics: Option<&GraphicsState>) -> String {
    let mut key = blake3::Hasher::new();
    for (stage, hash) in shaders {
        key.update(stage.as_bytes());
        key.update(hash.as_bytes());
    }
    key.update(graphics.map(|g| g.describe()).unwrap_or_default().as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

/// The title's name of a shader (`PS_<name>_<hash>_Wrapped`), as its
/// container holds it (diagnostics).
#[cfg(feature = "diagnostics")]
fn entry_name(container: &[u8]) -> Option<&str> {
    const END: &[u8] = b"_Wrapped";
    let end = container.windows(END.len()).position(|w| w == END)? + END.len();
    let start = container[..end]
        .iter()
        .rposition(|b| !(b.is_ascii_alphanumeric() || *b == b'_'))
        .map_or(0, |i| i + 1);
    std::str::from_utf8(&container[start..end]).ok()
}

/// A draw or dispatch with `p` was dropped while it was being made
/// (diagnostics): its first such drop is said at once, with the shaders'
/// names; how many there were, and in which frames, when it is made. (The
/// frame lines' counts of drops by reason cover one second in five.)
#[cfg(feature = "diagnostics")]
pub(crate) fn note_dropped(p: &Pending) {
    let frame = crate::frame::current();
    let mut dropped = p.dropped.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((count, _, last)) = dropped.as_mut() {
        *count += 1;
        *last = frame;
        return;
    }
    *dropped = Some((1, frame, frame));
    drop(dropped);
    tracing::debug!(
        frame,
        lasting = p.lasting(),
        shaders = %p.named(),
        "pipeline: a draw or dispatch dropped while it is being made (the first with this pipeline)"
    );
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// Graphics pipelines kept for the draws that asked for them, compute
/// pipelines (all kept), and the graphics pipelines released as soon as
/// made because nothing had asked ([`Pending::make`]).
static KEPT_FOR_DRAWS: AtomicU64 = AtomicU64::new(0);
static KEPT_COMPUTE: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads.
const WAIT_BUDGET: Duration = Duration::from_millis(500);

/// Consecutive presented frames with >= 500 draws (steady 3D world rendering,
/// past menus, loading screens, and post-settings frame resets).
static STEADY_WORLD_FRAMES: AtomicU64 = AtomicU64::new(0);

/// Minimum draws per frame that indicate active 3D world rendering.
const STEADY_WORLD_MIN_DRAWS: u64 = 500;

/// Minimum consecutive steady-world frames before newly-seen non-lasting
/// graphics PSOs compile asynchronously on background workers instead of
/// falling back to unbounded `wait_for()`.
const STEADY_WORLD_THRESHOLD: u64 = 120;

fn advance_steady_world(cur: u64, frame_draws: u64) -> u64 {
    if frame_draws >= STEADY_WORLD_MIN_DRAWS {
        cur.saturating_add(1).min(STEADY_WORLD_THRESHOLD)
    } else {
        0
    }
}

/// Called once per present with the number of draws recorded in that frame.
pub(crate) fn note_present(frame_draws: u64) {
    let cur = STEADY_WORLD_FRAMES.load(Ordering::Relaxed);
    let next = advance_steady_world(cur, frame_draws);
    if next != cur {
        STEADY_WORLD_FRAMES.store(next, Ordering::Relaxed);
        if cur < STEADY_WORLD_THRESHOLD
            && next >= STEADY_WORLD_THRESHOLD
            && async_world_psos_enabled(pipeline_wait_budget().is_some())
        {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::info!(
                    threshold_frames = STEADY_WORLD_THRESHOLD,
                    min_draws = STEADY_WORLD_MIN_DRAWS,
                    "pipelines: steady 3D world active; non-lasting graphics PSOs compile asynchronously (LARP_ASYNC_WORLD_PSOS)"
                );
            }
        }
    }
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    let frame = crate::frame::current();
    if p.asked.load(Ordering::Relaxed) == u64::MAX
        && p.asked.compare_exchange(u64::MAX, frame, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        // The next start makes it at the menu and keeps it (`super::used`).
        if !p.computes() {
            super::used::note(&p.key, super::blobs::dir().map(|d| d.as_path()));
        }
        if let Some(base) = &p.base {
            // The next start makes the variant with its pipeline ([`listed`]).
            super::created::note_quad(&base.key);
        }
    }
    if p.made.get().is_none() {
        start(p, REQUESTED);
        let budget = pipeline_wait_budget();
        let steady_world_async = async_world_psos_enabled(budget.is_some())
            && STEADY_WORLD_FRAMES.load(Ordering::Relaxed) >= STEADY_WORLD_THRESHOLD;
        match budgeted_wait(
            p.lasting(),
            p.base.is_some(),
            p.dropped_once.load(Ordering::Relaxed),
            budget,
            steady_world_async,
        ) {
            BudgetedWait::SkipQuadVariant => {
                // `quad_mask` variant: `draw::State::quad_pipeline` seamlessly falls
                // back to the already-compiled `base` pipeline while workers compile
                // this variant in the background. Spend 0 ms of the frame's wait
                // budget and NEVER set `dropped_once` so movement stays hitch-free.
            }
            BudgetedWait::SkipSteadyWorld => {
                // Already queued on `REQUESTED` for background workers; in steady
                // 3D open-world gameplay (>= 120 consecutive frames with >= 500 draws),
                // non-lasting graphics PSOs stay async instead of falling back to
                // unbounded `wait_for()` stalls on subsequent draws.
            }
            BudgetedWait::Wait(budget) => {
                wait_budgeted(p, frame, budget);
                if p.made.get().is_none() {
                    // This non-quad pipeline has now lost a draw to the budget once;
                    // outside steady-world async mode the next ask waits in full, so
                    // an unknown one-time draw during loading can only be lost once (#335).
                    p.dropped_once.store(true, Ordering::Relaxed);
                }
            }
            BudgetedWait::DefaultPath => {
                if waits_for_all() {
                    wait_for(p, frame);
                } else {
                    wait(p, frame);
                    if p.made.get().is_none() && p.lasting() && p.asked.load(Ordering::Relaxed) == frame {
                        wait_lasting(p, frame);
                    }
                }
            }
        }
    }
    p.made.get()?.as_ref()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BudgetedWait {
    SkipQuadVariant,
    SkipSteadyWorld,
    Wait(Duration),
    DefaultPath,
}

fn budgeted_wait(
    lasting: bool,
    is_quad_variant: bool,
    dropped_once: bool,
    budget: Option<Duration>,
    steady_world_async: bool,
) -> BudgetedWait {
    if lasting {
        return BudgetedWait::DefaultPath;
    }
    match budget {
        Some(_) if is_quad_variant => BudgetedWait::SkipQuadVariant,
        Some(d) if !dropped_once => BudgetedWait::Wait(d),
        _ if steady_world_async => BudgetedWait::SkipSteadyWorld,
        _ => BudgetedWait::DefaultPath,
    }
}

fn parse_async_world_psos(raw: Option<&str>, has_budget: bool) -> bool {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => false,
        Some("1" | "on" | "true" | "yes") => true,
        _ => has_budget,
    }
}

/// Whether non-lasting graphics pipelines stay async in steady 3D world gameplay
/// (`LARP_ASYNC_WORLD_PSOS`). Defaults to on when `LARP_PIPELINE_WAIT_MS > 0`
/// and off otherwise; explicit `0`/`off`/`false`/`no` disables it.
fn async_world_psos_enabled(has_budget: bool) -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let enabled = parse_async_world_psos(
            std::env::var("LARP_ASYNC_WORLD_PSOS").ok().as_deref(),
            has_budget,
        );
        if enabled {
            tracing::info!(
                "pipelines: steady-world async graphics PSOs enabled (LARP_ASYNC_WORLD_PSOS=1; set 0 to disable)"
            );
        } else if has_budget {
            tracing::info!(
                "pipelines: steady-world async graphics PSOs disabled by LARP_ASYNC_WORLD_PSOS=0"
            );
        }
        enabled
    })
}

fn parse_wait_budget(raw: Option<&str>) -> Option<Duration> {
    let ms = raw?.trim().parse::<u64>().ok()?;
    (ms > 0).then(|| Duration::from_millis(ms))
}

/// Opt-in per-frame wait budget (`LARP_PIPELINE_WAIT_MS=<ms>`) for
/// non-lasting graphics pipelines. Unset or 0 keeps the default wait path.
fn pipeline_wait_budget() -> Option<Duration> {
    static BUDGET: OnceLock<Option<Duration>> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let budget = parse_wait_budget(std::env::var("LARP_PIPELINE_WAIT_MS").ok().as_deref());
        if let Some(d) = budget {
            tracing::info!(
                budget_ms = d.as_millis() as u64,
                "pipelines: graphics pipelines use opt-in per-frame wait budget (LARP_PIPELINE_WAIT_MS)"
            );
        }
        budget
    })
}

/// Whether a draw or dispatch whose pipeline is being made waits for it,
/// however long that takes: nothing is dropped for a pipeline that is
/// being made. On where the title's watchdog can be fed
/// ([`feed_watchdog_at`]: this build of the title); otherwise the frame's
/// budget ([`wait`]) and the waits past it ([`wait_lasting`]).
///
/// Two cold runs dropped the first frames of work the title
/// sets up once and then carries from frame to frame (hair strands, the
/// sky's and the lights' caches), and stayed wrong minutes after every
/// pipeline was made (hair broken, the scene darker); a warm run,
/// same build, dropped almost nothing and was right. A warm run's late
/// pipeline is rare (18 first drops in all of it) and costs one load or
/// compile (a tenth of a second mostly; graphics ones are made on the
/// waiting thread), so it is waited for too.
fn waits_for_all() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = HEARTBEAT.load(Ordering::Relaxed) != 0;
        tracing::info!(
            on,
            "pipelines: draws and dispatches wait for every pipeline being made, however long (where the title's \
             watchdog is fed)"
        );
        on
    })
}

/// The title's watchdog heartbeat (0: not known for this build).
static HEARTBEAT: AtomicUsize = AtomicUsize::new(0);

/// The title's watchdog heartbeat is at `at` (`larp_loader::watchdog_heartbeat`).
pub(crate) fn feed_watchdog_at(at: usize) {
    HEARTBEAT.store(at, Ordering::Relaxed);
    feeder();
}

/// Whether the watchdog is fed for the whole run and not only while a title
/// thread waits for a pipeline: with GPU-based validation on
/// (`LARP_D3D12_GBV` with the debug layer; `crate::host`). Validation
/// patches every shader, a pipeline's first use then takes a third of a
/// second to a second with no title thread in [`wait_for`], and the
/// world's first frame outlasts the watchdog's 30 seconds (one run
/// was ended by the watchdog). A frame's time under validation
/// says nothing the watchdog should judge.
fn feeds_always() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("LARP_D3D12_DEBUG").is_some()
            && std::env::var_os("LARP_D3D12_GBV").is_some()
    })
}

/// Title threads waiting in [`wait_for`] now.
static IN_WAIT: AtomicU64 = AtomicU64::new(0);

/// A stretch of time in which title threads waited for pipelines
/// ([`wait_for`]), from the first wait to the last one's end with less
/// than a second between waits.
struct Episode {
    began: Instant,
    frame: u64,
    /// Library loads and compiles so far when it began, and those made by
    /// title threads ([`MADE_HERE`]).
    made: u64,
    here: u64,
    waits: u64,
    longest: Duration,
    /// When the last wait ended (`None` while one is under way).
    ended: Option<Instant>,
    /// When it was last said while under way ([`tell_episode`]).
    told: Option<Instant>,
}

static EPISODE: Mutex<Option<Episode>> = Mutex::new(None);

/// Library loads and compiles so far.
fn made_so_far() -> u64 {
    super::blobs::MADE.load(Ordering::Relaxed) + super::blobs::LOADED.load(Ordering::Relaxed)
}

/// Episodes under a second, and their milliseconds (said in the
/// "host pipelines: all made" line).
static SHORT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Waits for `p` until it is made: on this thread if no worker has taken
/// it, else until the worker is done. The watchdog is fed meanwhile
/// ([`feeder`]).
///
/// A compute pipeline is made here too, not put at the front of the queue
/// for a worker: in one cold run a thread that waited hid the title's next
/// dispatch, so one pipeline was made at a time (240 compute
/// pipelines, one or two in flight, 7 of the 8 workers idle). With every
/// pipeline queued at creation ([`created`]) the workers are all busy, and
/// a pipeline put at the front waited for one of them to come free; made
/// here, the title's next need is a compiler of its own beside the
/// workers. (The budgeted waits leave compute to the workers: a compile
/// can take many seconds, and those waits can end.)
fn wait_for(p: &Arc<Pending>, frame: u64) {
    let _zone = larp_tracy::zone!("pipeline: wait until made");
    feeder();
    if IN_WAIT.fetch_add(1, Ordering::Relaxed) == 0 {
        let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
        match episode.as_mut() {
            Some(e) => e.ended = None,
            None => {
                *episode = Some(Episode {
                    began: Instant::now(),
                    frame,
                    made: made_so_far(),
                    here: MADE_HERE.load(Ordering::Relaxed),
                    waits: 0,
                    longest: Duration::ZERO,
                    ended: None,
                    told: None,
                })
            }
        }
    }
    let started = Instant::now();
    if claim(p) {
        let _noted = crate::stall::doing(crate::stall::Doing::PipelineMake, frame);
        make_here(p);
    } else {
        let _noted = crate::stall::doing(crate::stall::Doing::PipelineWait, frame);
        let (lock, done) = &DONE;
        let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut said = Duration::from_secs(60);
        while p.made.get().is_none() {
            held = done.wait_timeout(held, Duration::from_secs(1)).unwrap_or_else(|e| e.into_inner()).0;
            if started.elapsed() >= said {
                said *= 2;
                tracing::warn!(
                    s = started.elapsed().as_secs(),
                    being_made = waiting(),
                    shaders = ?p.shaders,
                    "pipeline: a draw or dispatch is still waiting for it"
                );
            }
        }
    }
    let waited = started.elapsed();
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = episode.as_mut() {
        e.waits += 1;
        e.longest = e.longest.max(waited);
        if IN_WAIT.fetch_sub(1, Ordering::Relaxed) == 1 {
            e.ended = Some(Instant::now());
        }
    } else {
        IN_WAIT.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Ends the episode if no wait is under way and the last ended a second
/// ago or more: said in a line if it took a second or more.
fn end_episode() {
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(e) = episode.as_ref() else { return };
    let Some(ended) = e.ended else { return };
    if IN_WAIT.load(Ordering::Relaxed) != 0 || ended.elapsed() < Duration::from_secs(1) {
        return;
    }
    let took = ended.duration_since(e.began);
    if took >= Duration::from_secs(1) {
        tracing::debug!(
            frames_begun_meanwhile = crate::frame::current().saturating_sub(e.frame),
            first_frame = e.frame,
            s = format_args!("{:.1}", took.as_secs_f64()),
            pipelines_made_meanwhile = made_so_far().saturating_sub(e.made),
            made_by_title_threads = MADE_HERE.load(Ordering::Relaxed).saturating_sub(e.here),
            waits = e.waits,
            longest_s = format_args!("{:.1}", e.longest.as_secs_f64()),
            still_being_made = waiting(),
            "pipelines: title threads waited for pipelines being made"
        );
    } else {
        SHORT[0].fetch_add(1, Ordering::Relaxed);
        SHORT[1].fetch_add(took.as_millis() as u64, Ordering::Relaxed);
    }
    *episode = None;
}

/// Says an episode under way every 30 s (its end is said by
/// [`end_episode`]; in one run it never ended, and no single wait reached
/// the minute that [`wait_for`] warns at): how long so far, the pipelines
/// made meanwhile (by anyone: loaded or compiled), and who is making what.
fn tell_episode() {
    const EVERY: Duration = Duration::from_secs(30);
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(e) = episode.as_mut() else { return };
    if e.told.unwrap_or(e.began).elapsed() < EVERY {
        return;
    }
    e.told = Some(Instant::now());
    let workers = WORKERS.load(Ordering::Relaxed);
    let busy = BUSY.load(Ordering::Relaxed);
    tracing::debug!(
        s = e.began.elapsed().as_secs(),
        first_frame = e.frame,
        frames_begun_meanwhile = crate::frame::current().saturating_sub(e.frame),
        pipelines_made_meanwhile = made_so_far().saturating_sub(e.made),
        made_by_title_threads = MADE_HERE.load(Ordering::Relaxed).saturating_sub(e.here),
        waits_ended = e.waits,
        title_threads_waiting = IN_WAIT.load(Ordering::Relaxed),
        title_threads_making = HERE_NOW.load(Ordering::Relaxed),
        workers_making = busy,
        workers_idle = workers.saturating_sub(busy),
        being_made = waiting(),
        "pipelines: title threads are waiting for pipelines being made (every 30 s while it lasts)"
    );
}

/// Starts, once, the thread that feeds the title's watchdog twice a second
/// while pipelines are queued or being made ([`WAITING`]) or a title thread
/// waits for one, or all the time ([`feeds_always`]) (its heartbeat changes,
/// as when the title advances: the watchdog ends the title after 30 seconds
/// without a change), and ends the wait episodes ([`end_episode`]).
///
/// While the queue is not empty, and not only while a title thread waits
/// in here: at its start the title maps its memory pool for some hundred
/// frames' worth of time without ending a frame, in no call of ours, and
/// that stretch grows with what the workers compile beside it (2.3 s with
/// every pipeline loaded from its blob in one run; with the blobs refused
/// and compiled anew, 88 s in another, and three more were ended by
/// the watchdog 30 s into it with no wait of ours under way).
fn feeder() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("larp-watchdog-feed".into()).spawn(|| {
            let mut fed = false;
            loop {
                std::thread::sleep(Duration::from_millis(500));
                let at = HEARTBEAT.load(Ordering::Relaxed);
                if at != 0
                    && (WAITING.load(Ordering::Relaxed) != 0
                        || IN_WAIT.load(Ordering::Relaxed) != 0
                        || AT_PHASES.load(Ordering::Relaxed)
                        || feeds_always())
                {
                    // SAFETY: the heartbeat of this build of the title
                    // (`larp_loader::watchdog_heartbeat`), an aligned
                    // 8-byte value in its mapped data; the title only
                    // stores times there and compares them.
                    unsafe { (*(at as *const AtomicU64)).fetch_add(1, Ordering::Relaxed) };
                    FEEDS.fetch_add(1, Ordering::Relaxed);
                    if !fed {
                        fed = true;
                        if feeds_always() {
                            tracing::info!("title's watchdog: fed for the whole run (GPU-based validation is on)");
                        } else {
                            tracing::info!("title's watchdog: fed while pipelines are being made");
                        }
                    }
                }
                end_episode();
                tell_episode();
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "title's watchdog: no thread to feed it");
        }
    });
}

/// Times the watchdog was fed ([`feeder`]).
static FEEDS: AtomicU64 = AtomicU64::new(0);

/// The waits past the frame's budget ([`wait_lasting`]) go only to work
/// the title asks for once (as first made they did not):
///
/// - Only in the frame a pipeline is first asked for. A program the title
///   runs every frame asks again in the next one and loses one frame's
///   output; one it runs once has no next frame. At world entry in one cold run
///   753 pipelines' lasting work and 562 others
///   were dropped in one frame; "made after drops" showed most of them
///   running every frame (CS_ComputeImposterTransform: 16,294 dispatches
///   dropped over 54 frames), and 15 of the 17 waits were lost, at
///   4 s a frame, until the 60 s the run had were gone.
/// - The pipeline waited for goes to the front of the queue: it waited
///   behind the 1,145 asked for before it, which a 4 s wait cannot outlast.
/// - In place of 60 s per run: waits bank a quarter of the time that
///   passes, up to this, so later once-work (a character baked as it
///   streams in) still finds some, and frames are held for no more than a
///   quarter of any long stretch.
const LASTING_BANK: Duration = Duration::from_secs(8);

/// Puts `p`, asked for and not taken by a worker yet, at the front of the queue.
fn bump(p: &Arc<Pending>) {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if p.queue_state.load(Ordering::Relaxed) == REQUESTED {
        // The entry further back is passed over once a worker has taken it.
        queue.requested.push_front(p.clone());
    }
}

/// A draw or dispatch keeps what it would write when its pipeline is still
/// being made:
///
/// - A graphics pipeline no worker has taken yet is made by the title's
///   thread that waits for it, within the frame's wait ([`wait`]), not
///   behind the queued ones. In one run the workers were
///   at the compute programs a change had made new (1,757 queued), and the
///   decoration bake's first draw (`PS_BakeDecorations`) waited
///   its 500 ms for one of them to come free and was dropped: its pipeline
///   was made 0.8 s after its first bind, the driver's part in 11 ms.
///   Graphics pipelines took a driver at most 2.1 s in those runs
///   (90% under 0.45 s); compute pipelines up to 14 s (90% under 2.6 s),
///   and are left to the workers.
/// - A draw or dispatch whose loss lasts ([`Pending::lasting`]) waits on
///   past the frame's wait ([`wait_lasting`]).
///
/// Takes `p` from the queue for the calling thread to make, if it is queued
/// and no worker has taken it ([`Queue::pop`] passes it over then); whether
/// it did.
fn claim(p: &Pending) -> bool {
    let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let state = p.queue_state.load(Ordering::Relaxed);
    if state != QUEUED && state != REQUESTED {
        return false;
    }
    p.queue_state.store(MAKING, Ordering::Relaxed);
    true
}

/// Makes `p` on this thread ([`claim`]ed): counted as a worker counts it,
/// and the last one made says the queue ran out as a worker would (in one run
/// title threads made the last ones of world entry, and the "all
/// made" line after it never came).
fn make_here(p: &Pending) {
    HERE_NOW.fetch_add(1, Ordering::Relaxed);
    p.make();
    HERE_NOW.fetch_sub(1, Ordering::Relaxed);
    MADE_HERE.fetch_add(1, Ordering::Relaxed);
    finished();
}

/// Pipelines made by the title's threads that waited for them ([`claim`]).
static MADE_HERE: AtomicU64 = AtomicU64::new(0);
/// Title threads making a pipeline now ([`make_here`]), workers making one
/// now, and workers started ([`workers`]).
static HERE_NOW: AtomicU64 = AtomicU64::new(0);
static BUSY: AtomicU64 = AtomicU64::new(0);
static WORKERS: AtomicU64 = AtomicU64::new(0);

/// Pipelines being made now, by workers and by title threads.
pub(crate) fn making_now() -> u64 {
    BUSY.load(Ordering::Relaxed) + HERE_NOW.load(Ordering::Relaxed)
}

/// What all of a frame's waits past its budget may take ([`wait_lasting`]).
const LASTING_FRAME: Duration = Duration::from_secs(4);

/// Waits on for `p` after the frame's budget ([`wait`]) when what its draw
/// or dispatch writes would be lost for good: up to [`LASTING_FRAME`] for
/// all of a frame's such waits together, and what is banked
/// ([`LASTING_BANK`]), so no frame is held anywhere near the title's watchdog (about 30 s
/// without its main thread advancing, `larp-loader` `hooks`). A compute
/// pipeline is waited for, not made here: one can take a driver many
/// seconds, and a wait can end.
fn wait_lasting(p: &Arc<Pending>, frame: u64) {
    let _zone = larp_tracy::zone!("pipeline: wait past the frame's budget");
    /// The frame `frame_spent` is of; what was taken of it; what is
    /// banked ([`LASTING_BANK`]) and when that was last counted.
    struct Spent {
        frame: u64,
        frame_spent: Duration,
        bank: Option<(Duration, Instant)>,
    }
    static SPENT: Mutex<Spent> = Mutex::new(Spent {
        frame: u64::MAX,
        frame_spent: Duration::ZERO,
        bank: None,
    });
    let left = {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.frame != frame {
            (spent.frame, spent.frame_spent) = (frame, Duration::ZERO);
        }
        let now = Instant::now();
        let (banked, at) = spent.bank.unwrap_or((LASTING_BANK, now));
        let room = (banked + now.duration_since(at) / 4).min(LASTING_BANK);
        spent.bank = Some((room, now));
        let left = LASTING_FRAME.saturating_sub(spent.frame_spent).min(room);
        spent.frame_spent += left;
        if let Some((banked, _)) = spent.bank.as_mut() {
            *banked = banked.saturating_sub(left);
        }
        left
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    if !p.computes() && claim(p) {
        make_here(p);
    } else {
        bump(p);
        until_made(p, left);
    }
    let waited = started.elapsed().min(left);
    {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.frame == frame {
            spent.frame_spent = spent.frame_spent.saturating_sub(left - waited);
        }
        if let Some((banked, _)) = spent.bank.as_mut() {
            *banked = (*banked + (left - waited)).min(LASTING_BANK);
        }
    }
    let kept = p.made.get().is_some();
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::debug!(
            frame,
            ms = waited.as_millis() as u64,
            kept,
            "pipeline: a draw or dispatch whose loss would last waited for it past the frame's budget (the first)"
        );
    });
    KEPT[usize::from(!kept)].fetch_add(1, Ordering::Relaxed);
    KEPT_MS.fetch_add(waited.as_millis() as u64, Ordering::Relaxed);
}

/// Waits past the frames' budgets ([`wait_lasting`]) that ended with the
/// pipeline made, and those that did not; and their milliseconds.
static KEPT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static KEPT_MS: AtomicU64 = AtomicU64::new(0);

/// Waits until `p` is made or `left` has passed.
fn until_made(p: &Pending, left: Duration) {
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// The key of the quad mask variant of the pipeline with `key`.
fn quad_key(key: &str) -> String {
    blake3::hash(format!("{key} quad mask").as_bytes()).to_hex()[..32].to_owned()
}

/// Title pipelines by key: the title's creation of one the list named
/// gets the one queued or made already, and so does a second creation of
/// the same.
static SHARED: Mutex<Option<HashMap<String, Arc<Pending>>>> = Mutex::new(None);

/// The one pipeline with `p`'s key.
pub(crate) fn shared(p: Pending) -> Arc<Pending> {
    let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    shared.get_or_insert_with(HashMap::new).entry(p.key.clone()).or_insert_with(|| Arc::new(p)).clone()
}

/// Inserts a batch of pipelines into `SHARED` under a single lock acquisition.
fn shared_batch(items: Vec<Pending>) -> Vec<Arc<Pending>> {
    if items.is_empty() {
        return Vec::new();
    }
    let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    let map = shared.get_or_insert_with(HashMap::new);
    map.reserve(items.len());
    items
        .into_iter()
        .map(|p| map.entry(p.key.clone()).or_insert_with(|| Arc::new(p)).clone())
        .collect()
}

/// Hands `p` to the workers unless it is queued or made, or one of its
/// shaders is skipped (`LARP_SKIP_PIPELINES`).
fn queue(p: &Arc<Pending>) {
    // One made and released already has its blob: its first draw makes it.
    if p.warmed.load(Ordering::Relaxed) {
        return;
    }
    if super::skipped_shader(&p.shaders).is_none() && !p.shaders.is_empty() {
        start(p, QUEUED);
    }
}

/// Hands a batch of pipelines to the workers under a single queue lock.
fn queue_batch(items: &[Arc<Pending>]) {
    if items.is_empty() {
        return;
    }
    if !workers() {
        for p in items {
            if !p.warmed.load(Ordering::Relaxed)
                && super::skipped_shader(&p.shaders).is_none()
                && !p.shaders.is_empty()
                && p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED
            {
                p.make();
            }
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let mut added = 0u64;
    for p in items {
        if p.warmed.load(Ordering::Relaxed)
            || super::skipped_shader(&p.shaders).is_some()
            || p.shaders.is_empty()
        {
            continue;
        }
        if queue.push(p, QUEUED) == Some(true) {
            added += 1;
        }
    }
    if added > 0 {
        // Increment WAITING while still holding QUEUE so no worker can pop and
        // finish an item from this batch before WAITING reflects it.
        PEAK.fetch_max(WAITING.fetch_add(added, Ordering::Relaxed) + added, Ordering::Relaxed);
        AVAILABLE.notify_all();
    }
}

/// At the title's creation of a pipeline: the one with its key, queued for
/// the workers. The first creation starts the listed ones ([`listed`]).
pub(crate) fn created(p: Pending) -> Arc<Pending> {
    static LISTED: std::sync::Once = std::sync::Once::new();
    LISTED.call_once(listed);
    CREATED[usize::from(p.computes())].fetch_add(1, Ordering::Relaxed);
    let p = shared(p);
    queue(&p);
    p
}

/// Queues every pipeline the list of earlier runs names
/// (`super::created`), on a thread of its own, and starts the progress
/// ([`progress`]). The title creates its first pipelines in its first
/// seconds, before its menu; from then the workers have the whole set, the
/// second batch included, which the title itself creates only when its
/// world loads.
///
/// Prewarm quad mask variants ([`Pending::quad_of`]) only for pipeline
/// keys a previous draw requested. Many pipelines share render targets
/// with fading draws but never use the mask. A first request for a new
/// variant is handled by [`ready`], including its usual cache lookup.
/// Round-robin interleaves graphics/mesh pipelines by primary shader hash so
/// consecutive entries use distinct shaders and workers don't collide on the
/// same shader `OnceLock`.
fn interleave_by_shader(items: Vec<Arc<Pending>>) -> Vec<Arc<Pending>> {
    if items.len() <= 2 {
        return items;
    }
    let mut buckets: Vec<VecDeque<Arc<Pending>>> = Vec::new();
    let mut index: HashMap<String, usize> = HashMap::new();
    for p in items {
        let key = p.shaders.first().map_or("", |s| s.hash.as_str());
        if let Some(&idx) = index.get(key) {
            buckets[idx].push_back(p);
        } else {
            let idx = buckets.len();
            index.insert(key.to_owned(), idx);
            let mut q = VecDeque::with_capacity(4);
            q.push_back(p);
            buckets.push(q);
        }
    }
    let total: usize = buckets.iter().map(VecDeque::len).sum();
    let mut out = Vec::with_capacity(total);
    let mut active: Vec<usize> = (0..buckets.len()).collect();
    while !active.is_empty() {
        let mut next = Vec::with_capacity(active.len());
        for idx in active {
            if let Some(p) = buckets[idx].pop_front() {
                out.push(p);
                if !buckets[idx].is_empty() {
                    next.push(idx);
                }
            }
        }
        active = next;
    }
    out
}

fn listed() {
    HOLD.store(true, Ordering::Relaxed);
    let spawned = std::thread::Builder::new().name("larp-pipelines-listed".into()).spawn(|| {
        let began = Instant::now();
        // Read the three catalog files concurrently.
        let (list, bytes, with_variant) = std::thread::scope(|scope| {
            let h_list = scope.spawn(super::created::list);
            let h_bytes = scope.spawn(super::created::container_bytes);
            let h_quads = scope.spawn(super::created::quads);
            (
                h_list.join().unwrap_or_default(),
                h_bytes.join().unwrap_or_default(),
                h_quads.join().unwrap_or_default(),
            )
        });
        let mut stored = super::created::ListedShaders::new(&bytes);
        // Resolve every listed recipe's shaders once into Arc<Shader>s, then
        // build Pending descriptors (graphics state parse + key_of) in parallel.
        let mut resolved: Vec<(usize, Vec<Arc<Shader>>)> = Vec::with_capacity(list.len());
        let mut without_shader = 0u64;
        for (idx, listed) in list.iter().enumerate() {
            let shaders: Option<Vec<Arc<Shader>>> = listed
                .shaders
                .iter()
                .map(|(stage, hash)| stored.resolve(stage, hash))
                .collect();
            match shaders {
                Some(shaders) => resolved.push((idx, shaders)),
                None => without_shader += 1,
            }
        }
        drop(stored);
        drop(bytes);

        let build_threads = std::thread::available_parallelism().map_or(1, |n| n.get().clamp(1, 8));
        let (compute_resolved, graphics_resolved): (Vec<_>, Vec<_>) = resolved
            .into_iter()
            .partition(|(_, shaders)| matches!(shaders.as_slice(), [only] if only.stage == "compute"));

        let mut queued = 0u64;
        let mut variants = 0u64;
        let mut compute_queued = false;
        let mut enqueue_compute = |queued: &mut u64| {
            if compute_queued || compute_resolved.is_empty() {
                return;
            }
            compute_queued = true;
            let compute_pending: Vec<Pending> = compute_resolved
                .iter()
                .map(|(_, shaders)| Pending::new(shaders.clone(), None))
                .collect();
            let compute_shared = shared_batch(compute_pending);
            *queued += compute_shared.len() as u64;
            queue_batch(&compute_shared);
        };

        if !graphics_resolved.is_empty() {
            const BATCH: usize = 2048;
            let list_ref = &list;
            let with_variant_ref = &with_variant;
            for wave in graphics_resolved.chunks(BATCH * build_threads) {
                let chunk_size = wave.len().div_ceil(build_threads).max(1);
                let built: Vec<Vec<Pending>> = std::thread::scope(|scope| {
                    let handles: Vec<_> = wave
                        .chunks(chunk_size)
                        .map(|chunk| {
                            scope.spawn(move || {
                                let mut out = Vec::with_capacity(chunk.len());
                                for (idx, shaders) in chunk {
                                    out.push(Pending::new(shaders.clone(), list_ref[*idx].graphics()));
                                }
                                out
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap_or_default()).collect()
                });
                let total_wave: usize = built.iter().map(Vec::len).sum();
                let mut flat = Vec::with_capacity(total_wave);
                for part in built {
                    flat.extend(part);
                }
                let shared_items = shared_batch(flat);
                queued += shared_items.len() as u64;
                let mut quad_items = Vec::new();
                for p in &shared_items {
                    if p.graphics.is_some() && with_variant_ref.contains(p.key()) {
                        quad_items.push(Pending::quad_of(p));
                    }
                }
                let interleaved = interleave_by_shader(shared_items);
                queue_batch(&interleaved);
                // Queue compute right after the first graphics wave is live so
                // graphics and bounded compute run side-by-side instead of all
                // workers piling onto the largest compute shaders at t=0.
                enqueue_compute(&mut queued);
                if !quad_items.is_empty() {
                    let shared_quads = shared_batch(quad_items);
                    variants += shared_quads.len() as u64;
                    queue_batch(&shared_quads);
                }
            }
        }
        enqueue_compute(&mut queued);
        tracing::info!(
            listed = list.len(),
            queued,
            quad_mask_variants = variants,
            without_a_stored_shader = without_shader,
            ms = began.elapsed().as_millis() as u64,
            "pipelines: those of the title's creations in earlier runs are queued"
        );
        LISTED_QUEUED.store(true, Ordering::Relaxed);
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread to queue the listed ones");
        LISTED_QUEUED.store(true, Ordering::Relaxed);
    }
    progress();
}

/// Whether [`listed`] has queued all it had.
static LISTED_QUEUED: AtomicBool = AtomicBool::new(false);

/// Whether the title is kept at its menu ([`holding_input`]).
static HOLD: AtomicBool = AtomicBool::new(false);

/// Whether the title gets no input yet: from its first creation of a
/// pipeline until the workers' queue has been empty for [`HOLD_EMPTY`]
/// with the listed pipelines queued. The title's menu shows and its world
/// does not start; the menu's own first batch is created within 4 s of
/// the first creation (58,003 graphics pipelines), far
/// faster than the workers make it, so a queue that long empty has no
/// more coming before a button is pressed. Held once: the pipelines the title creates
/// later (the second batch of a first run, with no list; tens in play)
/// are made beside the title.
pub fn holding_input() -> bool {
    HOLD.load(Ordering::Relaxed)
}

const HOLD_EMPTY: Duration = Duration::from_secs(3);

/// Whether the title stands in [`wait_until_all_made`] (its watchdog is
/// fed meanwhile, [`feeder`]).
static AT_PHASES: AtomicBool = AtomicBool::new(false);

/// Returns when no pipeline is queued or being made: called on the
/// title's thread where the title itself waits for all its pipeline jobs,
/// at the end of the routine that builds its render phases
/// (`frame_render_phases_create`).
/// That routine's constructors create the
/// title's second batch, some 23,500 pipelines, after the start is
/// pressed, and then wait with no limit for the console's compiles; here
/// a creation returns at once, so that wait is over at once and the world
/// started 23 s later with the batch still being made. In a run whose
/// list named the batch ([`listed`]) the queue is empty by then, and this
/// returns at once; in a first run the title stands on its loading screen
/// until the batch is made, the count at the top ([`progress`]).
pub fn wait_until_all_made() {
    let began = Instant::now();
    let waiting = WAITING.load(Ordering::Relaxed);
    feeder();
    AT_PHASES.store(true, Ordering::Relaxed);
    while WAITING.load(Ordering::Relaxed) > 0 {
        std::thread::sleep(Duration::from_millis(50));
    }
    AT_PHASES.store(false, Ordering::Relaxed);
    tracing::info!(
        queued_at_its_start = waiting,
        ms = began.elapsed().as_millis() as u64,
        "pipelines: the title's render phases are built, it was held until every queued pipeline was made"
    );
    super::shed_dxil();
}

/// Pipelines made of those ever queued (by workers and by title threads).
static FINISHED: AtomicU64 = AtomicU64::new(0);

/// One left the queue made.
fn finished() {
    FINISHED.fetch_add(1, Ordering::Relaxed);
    if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
        say_drained();
    }
}

/// Starts the thread that shows the queue's progress across the top of
/// the picture while pipelines are being made, a bar and "made / of" for
/// the batch since the queue was last empty (while the title is held, and
/// later for a batch of [`SHOWN_FROM`] or more), and that ends the hold.
fn progress() {
    /// A batch smaller than this after the hold is not shown: a handful
    /// made in play would flash the bar.
    const SHOWN_FROM: u64 = 10;
    let spawned = std::thread::Builder::new().name("larp-pipelines-progress".into()).spawn(|| {
        // What was finished when the batch began, and since when the queue is empty.
        let mut batch_from = FINISHED.load(Ordering::Relaxed);
        let mut empty_since: Option<Instant> = None;
        let mut shown: Option<(u64, u64)> = None;
        loop {
            std::thread::sleep(Duration::from_millis(250));
            let waiting = WAITING.load(Ordering::Relaxed);
            let made = FINISHED.load(Ordering::Relaxed).saturating_sub(batch_from);
            let of = made + waiting;
            let hold = HOLD.load(Ordering::Relaxed);
            if waiting == 0 {
                let since = *empty_since.get_or_insert_with(Instant::now);
                if hold && LISTED_QUEUED.load(Ordering::Relaxed) && since.elapsed() >= HOLD_EMPTY {
                    HOLD.store(false, Ordering::Relaxed);
                    tracing::info!(
                        made,
                        loaded_with_blob = super::blobs::LOADED.load(Ordering::Relaxed),
                        skipped_with_blob = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
                        created_without_blob = super::blobs::MADE.load(Ordering::Relaxed),
                        "pipelines: every queued one is made, the title gets its input"
                    );
                    if std::env::var_os("LARP_PRELOAD").is_some_and(|v| v != "0") {
                        preload_done(made);
                    }
                }
                if !HOLD.load(Ordering::Relaxed) {
                    batch_from = FINISHED.load(Ordering::Relaxed);
                    if shown.take().is_some() {
                        crate::overlay::hide_top();
                    }
                    continue;
                }
            } else {
                empty_since = None;
            }
            if (hold || of >= SHOWN_FROM) && shown != Some((made, of)) {
                shown = Some((made, of));
                crate::overlay::show_at_top(progress_panel(made, of));
            }
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread for their progress, the title is not held at its menu");
        HOLD.store(false, Ordering::Relaxed);
    }
}

/// The progress panel: the count, and a bar under it.
fn progress_panel(made: u64, of: u64) -> crate::overlay::Panel {
    use crate::overlay::{Band, Panel, Row, Span, Tone};
    const COLUMNS: u16 = 40;
    let title = larp_core::i18n::text("overlay.compiling_pipelines");
    let count = format!("{made} / {of}");
    let count_w = larp_core::i18n::display_width(&count) as u16;
    let filled = if of == 0 { u16::MAX } else { (made * u64::from(u16::MAX) / of) as u16 };
    Panel {
        columns: COLUMNS,
        rows: vec![
            Row {
                band: Band::Plain,
                spans: vec![
                    Span { column: 0, text: title.into(), tone: Tone::Text },
                    Span { column: COLUMNS.saturating_sub(count_w), text: count, tone: Tone::Value },
                ],
            },
            Row { band: Band::Meter { parts: vec![(filled, [120, 170, 255])], mark: None, thick: 4 }, spans: Vec::new() },
        ],
    }
}

/// Title pipelines created (with shaders): graphics and mesh, compute.
static CREATED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The frame a wait budget belongs to (none before the first wait) and what
/// was waited of it, or is taken by a thread waiting now.
type FrameSpent = (Option<u64>, Duration);

/// Waits for `p` while frame `frame` has budget left ([`WAIT_BUDGET`]).
///
/// The frame's budget is one for all threads together: a thread that
/// waits takes what is left of it and gives back what it did not use.
/// Counted only when a wait had ended, the budget was one per thread: each
/// of the title's five recording threads began its first wait of a frame
/// with nothing counted yet and waited the whole half second, 2.5 s of
/// waiting in every frame in which pipelines were being made (several runs:
/// "2504 ms waiting for pipelines" in each such frame).
///
/// The budget is the newest frame's: a thread still recording an older
/// frame when a newer one has begun gets nothing. Reset for it, the count
/// went back to that older frame, the next thread on the newer frame reset
/// it again, and each of them waited a whole budget (#4270 / #4283).
fn run_with_frame_budget(
    spent_lock: &Mutex<FrameSpent>,
    budget: Duration,
    frame: u64,
    f: impl FnOnce(Duration),
) {
    let left = {
        let mut spent = spent_lock.lock().unwrap_or_else(|e| e.into_inner());
        match spent.0 {
            Some(newest) if frame < newest => Duration::ZERO,
            Some(newest) if frame == newest => {
                let left = budget.saturating_sub(spent.1);
                spent.1 += left;
                left
            }
            // No frame yet, or a newer one: its budget begins, taken whole.
            _ => {
                *spent = (Some(frame), budget);
                budget
            }
        }
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    f(left);
    let waited = started.elapsed().min(left);
    {
        let mut spent = spent_lock.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == Some(frame) {
            spent.1 = spent.1.saturating_sub(left - waited);
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::PipelineWaitUs,
        started.elapsed().as_micros() as u64,
    );
}

fn wait(p: &Pending, frame: u64) {
    let _zone = larp_tracy::zone!("pipeline: wait in the frame's budget");
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now).
    static SPENT: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
    run_with_frame_budget(&SPENT, WAIT_BUDGET, frame, |left| {
        // (A graphics pipeline takes a driver well under the budget mostly;
        // one made here can take longer, and the frame's budget is spent then.)
        if !p.computes() && claim(p) {
            make_here(p);
        } else {
            until_made(p, left);
        }
    });
}

/// Waits up to `budget` per title frame (shared across all threads) for a
/// worker to finish `p`, never calling `make_here()` on the title thread.
fn wait_budgeted(p: &Pending, frame: u64, budget: Duration) {
    let _zone = larp_tracy::zone!("pipeline: budgeted worker wait");
    static SPENT: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
    run_with_frame_budget(&SPENT, budget, frame, |left| {
        until_made(p, left);
    });
}

/// Where a pipeline stands with the makers.
const NOT_QUEUED: u8 = 0;
/// Listed, or created by the title, and asked for by nothing yet.
const QUEUED: u8 = 1;
/// A draw or dispatch asks for it now ([`ready`]): ahead of the queued.
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

/// Console shader container size above which a compute pipeline is treated as
/// heavy (large ray-tracing / complex compute shaders whose driver compiles use
/// significant RAM and CPU cache when many run simultaneously).
const HEAVY_COMPUTE_BYTES: usize = 96 * 1024;

/// Workers currently compiling/loading a compute pipeline, and the subset
/// compiling a heavy compute pipeline (`>= HEAVY_COMPUTE_BYTES`).
static COMPUTE_BUSY: AtomicUsize = AtomicUsize::new(0);
static HEAVY_COMPUTE_BUSY: AtomicUsize = AtomicUsize::new(0);

/// Concurrency caps `(max_compute, max_heavy_compute)` when other work is
/// available: keeps 2-3 heavy compute shaders progressing from t=0 without
/// letting all workers pile onto 9 giant 300 KB shaders simultaneously and
/// thrash L3/RAM/NVIDIA's compiler while starving graphics pipelines.
fn compute_caps(workers: usize) -> (usize, usize) {
    let workers = workers.max(1);
    let max_compute = (workers / 2).clamp(2, 6).min(workers);
    let max_heavy = (workers / 3).clamp(1, 3).min(max_compute);
    (max_compute, max_heavy)
}

/// An unrequested heavy compute pipeline ordered largest-shader-first (LPT) so
/// slow multi-second compiles start early without trailing alone at the end.
struct ComputeEntry {
    size: usize,
    seq: u64,
    pending: Arc<Pending>,
}

impl PartialEq for ComputeEntry {
    fn eq(&self, other: &Self) -> bool {
        self.size == other.size && self.seq == other.seq
    }
}

impl Eq for ComputeEntry {}

impl PartialOrd for ComputeEntry {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for ComputeEntry {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.size.cmp(&other.size).then_with(|| Reverse(self.seq).cmp(&Reverse(other.seq)))
    }
}

struct Queue {
    queued: VecDeque<Arc<Pending>>,
    queued_compute: VecDeque<Arc<Pending>>,
    queued_heavy_compute: BinaryHeap<ComputeEntry>,
    requested: VecDeque<Arc<Pending>>,
    seq: u64,
}

impl Queue {
    const fn new() -> Self {
        Self {
            queued: VecDeque::new(),
            queued_compute: VecDeque::new(),
            queued_heavy_compute: BinaryHeap::new(),
            requested: VecDeque::new(),
            seq: 0,
        }
    }

    /// Queues a pipeline, or puts a queued one among those asked for.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else if p.computes() {
            let size = p.shader_bytes();
            if size >= HEAVY_COMPUTE_BYTES {
                let seq = self.seq;
                self.seq = self.seq.wrapping_add(1);
                self.queued_heavy_compute.push(ComputeEntry { size, seq, pending: p.clone() });
            } else {
                self.queued_compute.push_back(p.clone());
            }
        } else {
            self.queued.push_back(p.clone());
        }
        Some(prev == NOT_QUEUED)
    }

    fn pop_requested(&mut self) -> Option<Arc<Pending>> {
        while let Some(p) = self.requested.pop_front() {
            if p.queue_state.load(Ordering::Relaxed) == REQUESTED {
                p.queue_state.store(MAKING, Ordering::Relaxed);
                return Some(p);
            }
        }
        None
    }

    fn pop_heavy_compute(&mut self) -> Option<Arc<Pending>> {
        while let Some(entry) = self.queued_heavy_compute.pop() {
            if entry.pending.queue_state.load(Ordering::Relaxed) == QUEUED {
                entry.pending.queue_state.store(MAKING, Ordering::Relaxed);
                return Some(entry.pending);
            }
        }
        None
    }

    fn pop_normal_compute(&mut self) -> Option<Arc<Pending>> {
        while let Some(p) = self.queued_compute.pop_front() {
            if p.queue_state.load(Ordering::Relaxed) == QUEUED {
                p.queue_state.store(MAKING, Ordering::Relaxed);
                return Some(p);
            }
        }
        None
    }

    fn pop_graphics(&mut self) -> Option<Arc<Pending>> {
        while self
            .queued
            .front()
            .is_some_and(|p| p.queue_state.load(Ordering::Relaxed) != QUEUED)
        {
            self.queued.pop_front();
        }
        if self.queued.is_empty() {
            return None;
        }
        const SCAN_WINDOW: usize = 32;
        let mut chosen = 0usize;
        if self.queued[0].has_translating_shader() {
            let limit = self.queued.len().min(SCAN_WINDOW);
            for idx in 1..limit {
                let cand = &self.queued[idx];
                if cand.queue_state.load(Ordering::Relaxed) == QUEUED && !cand.has_translating_shader() {
                    chosen = idx;
                    break;
                }
            }
        }
        let p = if chosen == 0 {
            self.queued.pop_front()?
        } else {
            self.queued.remove(chosen)?
        };
        p.queue_state.store(MAKING, Ordering::Relaxed);
        Some(p)
    }

    fn pop_with_caps(
        &mut self,
        compute_busy: usize,
        heavy_busy: usize,
        max_compute: usize,
        max_heavy: usize,
    ) -> Option<Arc<Pending>> {
        // 1. Live draws/dispatches always take highest priority.
        if let Some(p) = self.pop_requested() {
            return Some(p);
        }
        // 2. Keep up to `max_heavy` heavy compute shaders running continuously
        //    so long compiles start early without thrashing memory/L3.
        if heavy_busy < max_heavy
            && compute_busy < max_compute
            && let Some(p) = self.pop_heavy_compute()
        {
            return Some(p);
        }
        // 3. Keep up to `max_compute` total compute workers busy while graphics
        //    pipelines stream in parallel on the remaining workers.
        if compute_busy < max_compute
            && let Some(p) = self.pop_normal_compute()
        {
            return Some(p);
        }
        // 4. Graphics/mesh pipelines (with anti-convoy OnceLock skip).
        if let Some(p) = self.pop_graphics() {
            return Some(p);
        }
        // 5. No graphics waiting: drain remaining normal compute first, then
        //    heavy compute so no worker sits idle.
        if let Some(p) = self.pop_normal_compute() {
            return Some(p);
        }
        self.pop_heavy_compute()
    }

    fn pop(&mut self) -> Option<Arc<Pending>> {
        let workers = WORKERS.load(Ordering::Relaxed) as usize;
        let (max_compute, max_heavy) = compute_caps(workers);
        self.pop_with_caps(
            COMPUTE_BUSY.load(Ordering::Relaxed),
            HEAVY_COMPUTE_BUSY.load(Ordering::Relaxed),
            max_compute,
            max_heavy,
        )
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();

/// Queues `p`, or puts it ahead of the queued for a draw that asks. Queue
/// changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    // An ask looks under the lock ([`Queue::push`]): a worker may be about
    // to release the pipeline it is making ([`Pending::make`]).
    if priority != REQUESTED && p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.make();
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.push(p, priority) {
        if new {
            PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        }
        AVAILABLE.notify_one();
    }
}

fn next() -> (Arc<Pending>, bool, bool) {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if let Some(p) = queue.pop() {
            let is_compute = p.computes();
            let is_heavy = is_compute && p.shader_bytes() >= HEAVY_COMPUTE_BYTES;
            // Increment inside the QUEUE lock so simultaneously waking workers
            // immediately observe updated compute / heavy-compute concurrency.
            if is_compute {
                COMPUTE_BUSY.fetch_add(1, Ordering::Relaxed);
                if is_heavy {
                    HEAVY_COMPUTE_BUSY.fetch_add(1, Ordering::Relaxed);
                }
            }
            return (p, is_compute, is_heavy);
        }
        queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

/// How many workers make pipelines: three quarters of the logical
/// processors, 2 to 24. A worker is busy for the whole of a compile (the
/// driver's compiler runs on the calling thread), and the whole set is
/// made while the title stands at its menu ([`holding_input`]), where it
/// has little to do itself. On a 32-thread PC (16 cores) the
/// driver's compiles run side by side, at a cost each: the 176 compute
/// pipelines over 0.2 s that one run made one or two at a time took 344 s
/// there, 427 s with eight in flight (1.24 times as long each)
/// and 710 s with 24 (an offline warm of that time on an empty cache, our
/// translation on the same threads, 2.06 times): 8 / 1.24 = 6.5 and
/// 24 / 2.06 = 11.7 compiles' worth at once. Offline, 32 threads made the
/// 83,579 listed pipelines anew in 253 s.
fn worker_count() -> usize {
    let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
    let env_val = std::env::var("LARP_PRELOAD_THREADS")
        .or_else(|_| std::env::var("LARP_PRELOAD_CPU"))
        .ok();
    let workers = match env_val.as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("low") => (logical / 4).max(1),
        Some("medium" | "med") => (logical / 2).max(2),
        Some("high") => (logical * 3 / 4).clamp(2, 24),
        Some("max" | "full") => logical.clamp(2, 32),
        Some(n) => n.parse::<usize>().ok().map(|v| v.clamp(1, 32)).unwrap_or((logical * 3 / 4).clamp(2, 24)),
        None => (logical * 3 / 4).clamp(2, 24),
    };
    tracing::info!(workers, "host pipeline workers: started");
    workers
}

/// The pipeline workers' stack size, if not the default (2 MiB).
///
/// The host driver compiles on these threads: under Wine, vkd3d-proton's
/// DXIL to SPIR-V translation recurses deep enough to pass 2 MiB on some of
/// the title's programs (taken from the Darner fork, `0a7cc751e`).
/// `LARP_WORKER_STACK_MB=<n>` sets it (`0`: the default); unset, 64 MiB
/// under Wine, the default elsewhere. Reserved, not committed: it costs
/// address space, not memory.
fn worker_stack() -> Option<usize> {
    let mb = std::env::var("LARP_WORKER_STACK_MB").ok().and_then(|v| v.trim().parse::<usize>().ok());
    match mb {
        Some(0) => None,
        Some(mb) => Some(mb.min(1024) << 20),
        None => crate::host::on_wine().then_some(64 << 20),
    }
}

/// Starts the workers ([`worker_count`]) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        let workers = worker_count();
        for i in 0..workers {
            let mut builder = std::thread::Builder::new().name(format!("larp-pipelines-{i}"));
            if let Some(stack) = worker_stack() {
                builder = builder.stack_size(stack);
            }
            let spawned = builder.spawn(|| {
                    // Below the title's own threads (loading, recording).
                    // SAFETY: a plain call on our own thread.
                    unsafe {
                        use windows::Win32::System::Threading::*;
                        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                    }
                    loop {
                        let asked = Instant::now();
                        let (p, is_compute, is_heavy) = next();
                        let began = Instant::now();
                        BUSY.fetch_add(1, Ordering::Relaxed);
                        p.make();
                        if is_compute {
                            if is_heavy {
                                HEAVY_COMPUTE_BUSY.fetch_sub(1, Ordering::Relaxed);
                            }
                            COMPUTE_BUSY.fetch_sub(1, Ordering::Relaxed);
                        }
                        BUSY.fetch_sub(1, Ordering::Relaxed);
                        let ns = |d: Duration| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
                        WORKER_NS[0].fetch_add(ns(began - asked), Ordering::Relaxed);
                        WORKER_NS[1].fetch_add(ns(began.elapsed()), Ordering::Relaxed);
                        finished();
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "host pipeline workers: one not started");
            } else {
                WORKERS.fetch_add(1, Ordering::Relaxed);
                running = true;
            }
        }
        running
    })
}

/// The workers' time since the start, in ns: waiting for a pipeline to
/// make, and making them (of which the translations' and the host's are
/// `TRANSLATION_NS` and the blobs' counts). Read by [`say_drained`].
static WORKER_NS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: the "host pipelines: all made" line, after
/// a batch of 10 or more.
fn say_drained() {
    use super::blobs::{LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::debug!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            made_by_title_threads = MADE_HERE.load(Ordering::Relaxed),
            kept_for_draws = KEPT_FOR_DRAWS.load(Ordering::Relaxed),
            kept_compute = KEPT_COMPUTE.load(Ordering::Relaxed),
            released_unasked = RELEASED.load(Ordering::Relaxed),
            not_made_blob_on_disk = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
            lasting_waits_kept = KEPT[0].load(Ordering::Relaxed),
            lasting_waits_lost = KEPT[1].load(Ordering::Relaxed),
            lasting_wait_ms = KEPT_MS.load(Ordering::Relaxed),
            created_graphics = CREATED[0].load(Ordering::Relaxed),
            created_compute = CREATED[1].load(Ordering::Relaxed),
            short_wait_episodes = SHORT[0].load(Ordering::Relaxed),
            short_wait_episode_ms = SHORT[1].load(Ordering::Relaxed),
            watchdog_feeds = FEEDS.load(Ordering::Relaxed),
            resident_gb = format_args!("{:.1}", crate::host::private_resident() as f64 / 1e9),
            workers_waiting_s = WORKER_NS[0].load(Ordering::Relaxed) / 1_000_000_000,
            workers_making_s = WORKER_NS[1].load(Ordering::Relaxed) / 1_000_000_000,
            translating_s = super::TRANSLATION_NS[0].load(Ordering::Relaxed) / 1_000_000_000,
            waiting_for_translations_s =
                super::TRANSLATION_NS[1].load(Ordering::Relaxed) / 1_000_000_000,
            "host pipelines: all made"
        );
    }
}

/// Breakable-glass alpha prepass pixel shader that crashes AMD's `amdxc64`
/// shader compiler on RX 9060 XT / 9070 XT (RDNA 3/4). Skipped automatically
/// on AMD GPUs unless `LARP_AMD_GLASS_PREPASS=1`.
const AMD_GLASS_PREPASS: &str = "cad3ecfdcdcf2a7d";

/// Shader hashes whose pipelines are skipped via `LARP_LEAVE_OUT=<hash>[,...]`.
fn leave_out() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        std::env::var("LARP_LEAVE_OUT")
            .unwrap_or_default()
            .split(',')
            .map(|h| h.trim().to_ascii_lowercase())
            .filter(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
            .collect()
    })
}

fn amd_glass_left_out(shaders: &[Arc<Shader>]) -> bool {
    static KEEP: OnceLock<bool> = OnceLock::new();
    if *KEEP.get_or_init(|| std::env::var_os("LARP_AMD_GLASS_PREPASS").is_some_and(|v| v == "1")) {
        return false;
    }
    static IS_AMD: OnceLock<bool> = OnceLock::new();
    let is_amd = *IS_AMD.get_or_init(|| crate::host::host().is_some_and(|h| h.is_amd()));
    is_amd && shaders.iter().any(|s| s.hash.eq_ignore_ascii_case(AMD_GLASS_PREPASS))
}

fn left_out(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    if !leave_out().is_empty() && shaders.iter().any(|s| leave_out().contains(&s.hash)) {
        return Some("named in LARP_LEAVE_OUT");
    }
    if amd_glass_left_out(shaders) {
        return Some("AMD amdxc64 breakable-glass prepass crash workaround (LARP_AMD_GLASS_PREPASS=1 keeps it)");
    }
    None
}

/// `LARP_PRELOAD=1` (off unless set): the run only makes the pipelines the
/// list of earlier runs names, then leaves before any input, once the
/// list and the blobs are on disk; the next start finds them all and its
/// hold at the menu is short. `LARP_PRELOAD_FLUSH_S` (default 10): how long
/// it waits for the blob writer before leaving.
fn preload_done(made: u64) {
    super::blobs::save_created();
    // Wait up to LARP_PRELOAD_FLUSH_S for the blob writer pool to drain,
    // returning immediately once the queue is empty.
    let flush_s = std::env::var("LARP_PRELOAD_FLUSH_S")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);
    super::blobs::flush_queue(Duration::from_secs(flush_s));
    tracing::info!(made, "pipelines: preload done, leaving");
    std::process::exit(0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_wait_budget_handles_opt_in_values() {
        assert_eq!(parse_wait_budget(None), None);
        assert_eq!(parse_wait_budget(Some("")), None);
        assert_eq!(parse_wait_budget(Some("0")), None);
        assert_eq!(parse_wait_budget(Some(" 0 ")), None);
        assert_eq!(parse_wait_budget(Some("-5")), None);
        assert_eq!(parse_wait_budget(Some("invalid")), None);
        assert_eq!(parse_wait_budget(Some("8")), Some(Duration::from_millis(8)));
        assert_eq!(parse_wait_budget(Some(" 12 ")), Some(Duration::from_millis(12)));
    }

    #[test]
    fn budgeted_wait_skips_quad_variants_with_zero_wait() {
        let b = Some(Duration::from_millis(4));
        assert_eq!(budgeted_wait(false, true, false, b, false), BudgetedWait::SkipQuadVariant);
        assert_eq!(budgeted_wait(false, true, false, b, true), BudgetedWait::SkipQuadVariant);
        // Even if `dropped_once` were somehow true, quad_mask variants keep 0ms base fallback.
        assert_eq!(budgeted_wait(false, true, true, b, false), BudgetedWait::SkipQuadVariant);
        assert_eq!(budgeted_wait(false, true, true, b, true), BudgetedWait::SkipQuadVariant);
        // First encounter of non-quad non-lasting pipeline uses the frame wait budget.
        assert_eq!(budgeted_wait(false, false, false, b, false), BudgetedWait::Wait(Duration::from_millis(4)));
        assert_eq!(budgeted_wait(false, false, false, b, true), BudgetedWait::Wait(Duration::from_millis(4)));
        // Unknown non-quad pipelines that were already budget-dropped once fall through to full wait (#335)
        // during loading/menus, but stay async once steady 3D world rendering is active.
        assert_eq!(budgeted_wait(false, false, true, b, false), BudgetedWait::DefaultPath);
        assert_eq!(budgeted_wait(false, false, true, b, true), BudgetedWait::SkipSteadyWorld);
        // Lasting pipelines (compute + BAKE_PIXEL_SHADERS) ALWAYS wait in full, even in steady world.
        assert_eq!(budgeted_wait(true, false, false, b, false), BudgetedWait::DefaultPath);
        assert_eq!(budgeted_wait(true, false, false, b, true), BudgetedWait::DefaultPath);
        assert_eq!(budgeted_wait(true, false, true, b, true), BudgetedWait::DefaultPath);
        assert_eq!(budgeted_wait(true, true, false, b, true), BudgetedWait::DefaultPath);
        // Without a wait budget and without steady_world_async, default wait path is preserved.
        assert_eq!(budgeted_wait(false, true, false, None, false), BudgetedWait::DefaultPath);
        assert_eq!(budgeted_wait(false, false, false, None, false), BudgetedWait::DefaultPath);
        assert_eq!(budgeted_wait(false, false, false, None, true), BudgetedWait::SkipSteadyWorld);
    }

    #[test]
    fn parse_async_world_psos_defaults_with_budget_and_respects_overrides() {
        assert!(parse_async_world_psos(None, true));
        assert!(!parse_async_world_psos(None, false));
        assert!(parse_async_world_psos(Some(""), true));
        assert!(!parse_async_world_psos(Some(""), false));
        for off in ["0", " 0 ", "off", "OFF", "false", "no"] {
            assert!(!parse_async_world_psos(Some(off), true));
            assert!(!parse_async_world_psos(Some(off), false));
        }
        for on in ["1", " 1 ", "on", "ON", "true", "yes"] {
            assert!(parse_async_world_psos(Some(on), true));
            assert!(parse_async_world_psos(Some(on), false));
        }
    }

    #[test]
    fn advance_steady_world_requires_120_consecutive_heavy_frames_and_resets_on_light_frame() {
        let mut cur = 0;
        for _ in 0..119 {
            cur = advance_steady_world(cur, 500);
        }
        assert_eq!(cur, 119);
        assert!(cur < STEADY_WORLD_THRESHOLD);
        cur = advance_steady_world(cur, 850);
        assert_eq!(cur, STEADY_WORLD_THRESHOLD);
        // Saturates at threshold.
        assert_eq!(advance_steady_world(cur, 1200), STEADY_WORLD_THRESHOLD);
        // Menu / loading / transition frame resets streak immediately.
        assert_eq!(advance_steady_world(cur, 499), 0);
        assert_eq!(advance_steady_world(cur, 0), 0);
    }

    fn synthetic_pending(stage: &'static str, payload: &[u8]) -> Arc<Pending> {
        let s = super::super::shader(stage, payload);
        Arc::new(Pending::new(vec![s], None))
    }

    #[test]
    fn queue_caps_heavy_compute_and_runs_graphics_in_parallel() {
        let mut q = Queue::new();
        let gfx1 = synthetic_pending("vertex", b"gfx-vertex-shader-1");
        let gfx2 = synthetic_pending("vertex", b"gfx-vertex-shader-2");
        let cs_small = synthetic_pending("compute", &[1u8; 64]);
        let cs_heavy_big = synthetic_pending("compute", &[2u8; HEAVY_COMPUTE_BYTES + 4096]);
        let cs_heavy_mid = synthetic_pending("compute", &[3u8; HEAVY_COMPUTE_BYTES + 128]);
        let req = synthetic_pending("vertex", b"requested-vertex-shader");

        assert_eq!(q.push(&gfx1, QUEUED), Some(true));
        assert_eq!(q.push(&gfx2, QUEUED), Some(true));
        assert_eq!(q.push(&cs_small, QUEUED), Some(true));
        assert_eq!(q.push(&cs_heavy_big, QUEUED), Some(true));
        assert_eq!(q.push(&cs_heavy_mid, QUEUED), Some(true));
        assert_eq!(q.push(&req, REQUESTED), Some(true));

        // 1. Requested always wins regardless of compute caps.
        assert!(Arc::ptr_eq(&q.pop_with_caps(0, 0, 2, 1).unwrap(), &req));
        // 2. First heavy compute (largest first) allowed while heavy_busy < max_heavy (0 < 1).
        assert!(Arc::ptr_eq(&q.pop_with_caps(0, 0, 2, 1).unwrap(), &cs_heavy_big));
        // 3. With heavy_busy == max_heavy (1 == 1), next compute worker gets small compute, not second heavy.
        assert!(Arc::ptr_eq(&q.pop_with_caps(1, 1, 2, 1).unwrap(), &cs_small));
        // 4. With compute_busy == max_compute (2 == 2), remaining workers get graphics pipelines.
        assert!(Arc::ptr_eq(&q.pop_with_caps(2, 1, 2, 1).unwrap(), &gfx1));
        assert!(Arc::ptr_eq(&q.pop_with_caps(2, 1, 2, 1).unwrap(), &gfx2));
        // 5. Once graphics are empty, idle workers still pick up remaining heavy compute.
        assert!(Arc::ptr_eq(&q.pop_with_caps(2, 1, 2, 1).unwrap(), &cs_heavy_mid));
        assert!(q.pop_with_caps(0, 0, 2, 1).is_none());
    }

    #[test]
    fn queue_skips_pipeline_whose_shader_is_actively_translating() {
        let mut q = Queue::new();
        let busy_shader = super::super::shader("vertex", b"currently-translating-shader-test");
        let free_shader = super::super::shader("vertex", b"idle-shader-test");
        let p_busy_1 = Arc::new(Pending::new(vec![busy_shader.clone()], None));
        let p_busy_2 = Arc::new(Pending::new(vec![busy_shader.clone()], None));
        let p_free = Arc::new(Pending::new(vec![free_shader], None));

        busy_shader.translating.store(true, Ordering::Relaxed);
        q.push(&p_busy_1, QUEUED);
        q.push(&p_busy_2, QUEUED);
        q.push(&p_free, QUEUED);

        // Must jump past the two pipelines blocked on `busy_shader` and pop `p_free`.
        assert!(Arc::ptr_eq(&q.pop().unwrap(), &p_free));
        // When all remaining pipelines share the translating shader, still pops without starving.
        assert!(Arc::ptr_eq(&q.pop().unwrap(), &p_busy_1));
        assert!(Arc::ptr_eq(&q.pop().unwrap(), &p_busy_2));
        busy_shader.translating.store(false, Ordering::Relaxed);
        assert!(q.pop().is_none());
    }

    #[test]
    fn interleave_by_shader_spreads_identical_primary_shaders() {
        let a = super::super::shader("vertex", b"interleave-shader-a");
        let b = super::super::shader("vertex", b"interleave-shader-b");
        let c = super::super::shader("vertex", b"interleave-shader-c");
        let items = vec![
            Arc::new(Pending::new(vec![a.clone()], None)),
            Arc::new(Pending::new(vec![a.clone()], None)),
            Arc::new(Pending::new(vec![a.clone()], None)),
            Arc::new(Pending::new(vec![b.clone()], None)),
            Arc::new(Pending::new(vec![b.clone()], None)),
            Arc::new(Pending::new(vec![c.clone()], None)),
        ];
        let out = interleave_by_shader(items);
        assert_eq!(out.len(), 6);
        let hashes: Vec<&str> = out.iter().map(|p| p.shaders[0].hash.as_str()).collect();
        // First 3 slots must each be a distinct shader (a, b, c).
        assert_ne!(hashes[0], hashes[1]);
        assert_ne!(hashes[1], hashes[2]);
        assert_ne!(hashes[0], hashes[2]);
    }

    #[test]
    fn a_thread_still_on_an_older_frame_takes_none_of_a_newer_frames_budget() {
        let budget = Duration::from_millis(500);
        let spent: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
        let mut ran = 0;
        run_with_frame_budget(&spent, budget, 11, |left| {
            assert_eq!(left, budget);
            ran += 1;
        });
        let after_11 = *spent.lock().unwrap();
        assert_eq!(after_11.0, Some(11));
        assert!(after_11.1 < budget);
        run_with_frame_budget(&spent, budget, 10, |_| ran += 1);
        assert_eq!(ran, 1, "the older frame waited");
        assert_eq!(*spent.lock().unwrap(), after_11);
        run_with_frame_budget(&spent, budget, 11, |left| {
            assert_eq!(left, budget - after_11.1);
            ran += 1;
        });
        assert_eq!(ran, 2);
        run_with_frame_budget(&spent, budget, 12, |left| {
            assert_eq!(left, budget);
            ran += 1;
        });
        assert_eq!(ran, 3);
        assert_eq!(spent.lock().unwrap().0, Some(12));
    }

    #[test]
    fn a_frame_whose_budget_is_taken_gives_a_second_thread_nothing() {
        let budget = Duration::from_millis(500);
        let spent: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
        run_with_frame_budget(&spent, budget, 7, |left| {
            assert_eq!(left, budget);
            run_with_frame_budget(&spent, budget, 7, |_| panic!("a second budget in one frame"));
        });
    }
}
