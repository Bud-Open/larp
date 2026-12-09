//! Compiled host pipelines kept on disk, one cached blob each.
//!
//! Each host pipeline's own cache, `GetCachedBlob`, is kept in a file of
//! its own, named by a hash of all that its host description holds
//! ([`name`]: kind, root signature, the translated shaders' code, which
//! changes when a translation does, and the graphics state), and handed
//! back at creation as `D3D12_CACHED_PIPELINE_STATE`. A pipeline is
//! written once, when it is made, and nothing written is written again.
//!
//! The host's pipeline library, which this replaced, is written whole at
//! every save: 5.35 GB with the pipelines of earlier translations in it,
//! over 79 s under Proton, and a run that ended before a save did lost all
//! it had compiled (two runs compiled the same 2,500 one after
//! the other).
//!
//! - An entry is `blobs/<first two hex digits>/<the rest>` beside the
//!   library's file: a header of ours (a tag, the blob's length and a hash
//!   of it), then the host's blob. A file that is short, of another tag or
//!   whose hash does not match is counted as damaged and taken as absent.
//! - Entries are written once, by one writer thread below normal priority
//!   fed by a channel, to a temporary name and renamed when complete: a
//!   file under an entry's name is always whole. The one lock shared with
//!   creation is the map of blobs still queued, held for a lookup, an
//!   insert or a removal and never over a disk call. What the queue holds
//!   when the process is killed is lost and compiled again by the next run.
//! - The host refuses a blob of another adapter, driver or vkd3d-proton
//!   build (`D3D12_ERROR_ADAPTER_NOT_FOUND`, `D3D12_ERROR_DRIVER_VERSION_MISMATCH`,
//!   also for a blob it finds damaged) or of another description
//!   (`E_INVALIDARG`): vkd3d-proton's `d3d12_cached_pipeline_state_validate`.
//!   The pipeline is then created without it, the code counted, and the
//!   entry replaced.
//!   Under vkd3d-proton each such host has a folder of its own
//!   ([`vkd3d_host`]), so only a blob it finds damaged is refused there.
//! - Under vkd3d-proton a pipeline made without a library has a
//!   `VkPipelineCache` of its own, and its blob holds that cache's data and
//!   the pipeline's SPIR-V, while vkd3d-proton keeps no cache of its own
//!   ([`prepare_host`]); with its own cache a blob holds no driver data.
//! - The list of the title's creations (`created`) is appended to by the
//!   writer (at most every 20 s, from the sweep), and at the end.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;

/// The cache's folder for pipelines: the entries in `blobs/` under it, the
/// lists of the title's creations (`super::created`) beside them.
static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps compiled pipelines and the lists of the title's creations in
/// `dir` from now on.
pub fn use_pipeline_cache(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// The folder they are kept in, if any.
pub(crate) fn dir() -> Option<&'static PathBuf> {
    DIR.get()
}

/// The entries' folder: one of its own with the GPU capture library in
/// the process, which the host takes no other run's pipelines with
/// (`crate::pix`), and under vkd3d-proton one for each host the blobs are
/// made for ([`vkd3d_host`]).
fn entries() -> Option<PathBuf> {
    static ENTRIES: OnceLock<PathBuf> = OnceLock::new();
    let dir = DIR.get()?;
    Some(
        ENTRIES
            .get_or_init(|| {
                if crate::pix::capturing() {
                    dir.join("blobs-pix")
                } else if let Some(host) = vkd3d_host() {
                    dir.join(format!("blobs-{host}"))
                } else {
                    dir.join("blobs")
                }
            })
            .clone(),
    )
}

const SHARD_COUNT: usize = 256;

fn hex_nibble(b: u8) -> Option<usize> {
    match b {
        b'0'..=b'9' => Some(usize::from(b - b'0')),
        b'a'..=b'f' => Some(usize::from(b - b'a' + 10)),
        b'A'..=b'F' => Some(usize::from(b - b'A' + 10)),
        _ => None,
    }
}

fn shard_of(name: &str) -> Option<(usize, &str)> {
    let b = name.as_bytes();
    if b.len() < 2 {
        return None;
    }
    let hi = hex_nibble(b[0])?;
    let lo = hex_nibble(b[1])?;
    Some(((hi << 4) | lo, &name[2..]))
}

/// Lazily-scanned 256-bucket directory index for the blob folder.
/// Replaces ~100,000 per-file `metadata()` / `ENOENT` syscalls with at most
/// 256 `read_dir()` scans (which on Windows read file sizes directly from
/// `WIN32_FIND_DATAW` without extra syscalls) and avoids calling
/// `create_dir_all` more than once per shard.
struct Shards {
    dir: PathBuf,
    /// Per shard (00..=ff): map of filename -> `is_file && len > HEADER`.
    entries: [OnceLock<RwLock<HashMap<String, bool>>>; SHARD_COUNT],
    /// Whether the shard's subdirectory is known to exist on disk.
    dirs_created: [AtomicBool; SHARD_COUNT],
}

impl Shards {
    fn new(dir: PathBuf) -> Self {
        Self {
            dir,
            entries: [const { OnceLock::new() }; SHARD_COUNT],
            dirs_created: [const { AtomicBool::new(false) }; SHARD_COUNT],
        }
    }

    fn bucket(&self, shard: usize) -> &RwLock<HashMap<String, bool>> {
        self.entries[shard].get_or_init(|| {
            let mut map = HashMap::new();
            let subdir = self.dir.join(format!("{shard:02x}"));
            if let Ok(read_dir) = std::fs::read_dir(&subdir) {
                self.dirs_created[shard].store(true, Relaxed);
                for entry in read_dir.flatten() {
                    let name = entry.file_name();
                    let Some(name) = name.to_str() else { continue };
                    if name.ends_with(".tmp") {
                        continue;
                    }
                    let valid_size = entry
                        .metadata()
                        .is_ok_and(|m| m.is_file() && m.len() > HEADER as u64);
                    map.insert(name.to_owned(), valid_size);
                }
            }
            RwLock::new(map)
        })
    }

    fn contains_valid(&self, name: &str) -> Option<bool> {
        let (shard, tail) = shard_of(name)?;
        Some(
            self.bucket(shard)
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .get(tail)
                .copied()
                .unwrap_or(false),
        )
    }

    fn contains_any(&self, name: &str) -> Option<bool> {
        let (shard, tail) = shard_of(name)?;
        Some(
            self.bucket(shard)
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .contains_key(tail),
        )
    }

    fn record_written(&self, name: &str) {
        let Some((shard, tail)) = shard_of(name) else { return };
        self.bucket(shard)
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(tail.to_owned(), true);
    }
}

fn shards() -> Option<&'static Arc<Shards>> {
    static SHARDS: OnceLock<Arc<Shards>> = OnceLock::new();
    let dir = entries()?;
    Some(SHARDS.get_or_init(|| Arc::new(Shards::new(dir))))
}

struct Pending {
    map: Mutex<Option<HashMap<String, Arc<[u8]>>>>,
    /// Mirror of `map.len()`, updated under `map`'s lock with `Release` so
    /// warm multi-worker lookups avoid acquiring the mutex when nothing is pending.
    len: AtomicUsize,
}

impl Pending {
    const fn new() -> Self {
        Self { map: Mutex::new(None), len: AtomicUsize::new(0) }
    }

    fn contains_key(&self, name: &str) -> bool {
        if self.len.load(Acquire) == 0 {
            return false;
        }
        self.map
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|m| m.contains_key(name))
    }

    fn get(&self, name: &str) -> Option<Arc<[u8]>> {
        if self.len.load(Acquire) == 0 {
            return None;
        }
        self.map
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|m| m.get(name).cloned())
    }
}

/// Extracts `blob`'s host bytes, returning empty when pointer or length is null/zero.
///
/// # Safety
/// `blob` must be a live COM blob returned by `GetCachedBlob()`.
unsafe fn blob_bytes(blob: &windows::Win32::Graphics::Direct3D::ID3DBlob) -> &[u8] {
    // SAFETY: caller ensures `blob` is live; null/zero pointers yield an empty slice.
    unsafe {
        let ptr = blob.GetBufferPointer().cast::<u8>();
        let len = blob.GetBufferSize();
        if ptr.is_null() || len == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(ptr, len)
        }
    }
}

/// Under vkd3d-proton, what it takes a cached blob by, as 16 hex digits:
/// a hash of the blob header's version, vendor and device, its build, its
/// shader interface key and the driver's cache UUID
/// (`struct vkd3d_pipeline_blob`, `d3d12_cached_pipeline_state_validate`:
/// a blob that differs in one of them is refused), read from the blob of
/// a pipeline of our own (`crate::indirect::own_pipeline`). `None` on
/// Windows, where a blob's layout is the driver's own, and if that
/// pipeline or its blob is not to be had.
///
/// The entries of each such host are in a folder of their own, so a run
/// of one neither is refused the other's nor writes its own over them:
/// the interface key differs by `VKD3D_CONFIG` (`fault`,
/// `descriptor_qa_checks`) and by the extensions left to vkd3d-proton
/// (`VKD3D_DISABLE_EXTENSIONS`), the UUID by driver version. In one folder,
/// 818 compute pipelines of one run were refused the blobs an earlier run
/// of another interface key had written under their names, and compiled
/// for 5 s each at the load.
fn vkd3d_host() -> Option<&'static str> {
    static HOST: OnceLock<Option<String>> = OnceLock::new();
    HOST.get_or_init(|| {
        if !crate::host::on_wine() {
            return None;
        }
        let Some(pso) = crate::indirect::own_pipeline() else {
            tracing::warn!("pipeline blobs: no pipeline of ours to read the host from, the entries are in `blobs`");
            return None;
        };
        // SAFETY: a live pipeline; the header is copied out before the blob is let go.
        let header = unsafe { pso.GetCachedBlob() }.ok().and_then(|blob| {
            // SAFETY: the blob's own bytes, alive until it is released.
            let bytes = unsafe { blob_bytes(&blob) };
            // Version, vendor, device (12 bytes), a checksum of the
            // contents (4), then build, interface key and UUID (32).
            (bytes.len() >= 48).then(|| [&bytes[..12], &bytes[16..48]].concat())
        });
        let Some(header) = header else {
            tracing::warn!("pipeline blobs: no cached blob of our own pipeline to read the host from, the entries are in `blobs`");
            return None;
        };
        // FNV-1a, 64 bits.
        let hash = header.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
        let word = |at: usize| u64::from_le_bytes(header[at..at + 8].try_into().unwrap_or_default());
        let host = format!("{hash:016x}");
        tracing::info!(
            folder = %format!("blobs-{host}"),
            build = %format!("{:x}", word(12)),
            interface_key = %format!("{:x}", word(20)),
            cache_uuid = %header[28..44].iter().map(|b| format!("{b:02x}")).collect::<String>(),
            "pipeline blobs: this host's entries (vkd3d-proton's build, its shader interface key and the driver's cache UUID)"
        );
        Some(host)
    })
    .as_deref()
}

/// Appends the title's creations the list on disk lacks
/// (`super::created::save`), and says so.
pub(crate) fn save_created() {
    match super::created::save() {
        Some(Ok((new, listed))) if new > 0 => {
            tracing::debug!(new, listed, "pipeline creations: listed for the next start")
        }
        Some(Err(e)) => tracing::warn!(error = %e, "pipeline creations: the list for the next start is not saved"),
        _ => {}
    }
}

/// The option of vkd3d-proton's `VKD3D_CONFIG` that has it keep compiled
/// pipelines in the application's library.
const APP_CACHE: &str = "pipeline_library_app_cache";

/// Called before the host device is made: under Wine (vkd3d-proton), with
/// pipelines kept on disk, asks vkd3d-proton to keep no cache of its own,
/// so that a pipeline's cached blob holds what it is made from.
///
/// vkd3d-proton keeps a shader cache of its own (`vkd3d-proton.cache` in
/// the working folder) and then gives the application a library of names
/// only: it enforces `global_pipeline_cache` (`device_workarounds.c`,
/// "shader_cache is used, global_pipeline_cache is enforced"), with which
/// `CreatePipelineLibrary` stores neither the SPIR-V nor the driver's
/// compiled pipeline (`d3d12_device_CreatePipelineLibrary`). Its own cache
/// on an NVIDIA card holds shader module identifiers only (2,407 entries of
/// 200 bytes in one), which answer only while the driver's cache
/// still has the pipeline; else the DXIL is converted and compiled again.
/// Measured offline under Proton on the RTX 5090 with the driver's cache
/// off, 11 compute pipelines, made by one process and loaded by the next:
/// as before, a library of 1,816 bytes and every load as slow as a compile
/// (1.7-2.6 s for the 300 KB programs); with this option, 4.2 MB and each
/// load 1-23 ms. A pipeline made without a library then has a
/// `VkPipelineCache` of its own, and its cached blob holds that cache's
/// data and the pipeline's SPIR-V (`vkd3d_serialize_pipeline_state`).
/// vkd3d-proton reads `VKD3D_CONFIG` once, when the first
/// device is made, from this process's environment.
pub(crate) fn prepare_host() {
    if DIR.get().is_none() || !crate::host::on_wine() {
        return;
    }
    let config = std::env::var("VKD3D_CONFIG").unwrap_or_default();
    if config.split([',', ';']).any(|o| o.trim() == APP_CACHE) {
        return;
    }
    let config = if config.trim().is_empty() { APP_CACHE.to_owned() } else { format!("{config},{APP_CACHE}") };
    // SAFETY: on Windows the standard library sets the variable under its
    // own lock with SetEnvironmentVariableW, which is safe to call while
    // other threads run; nothing holds a pointer into the environment.
    unsafe { std::env::set_var("VKD3D_CONFIG", &config) };
    tracing::info!(
        config,
        "vkd3d-proton: keeps compiled pipelines in their cached blobs, not in a cache of its own"
    );
}

/// Host pipelines made, and created from their blobs, since the start.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOADED: AtomicU64 = AtomicU64::new(0);

/// The pipeline creations running now: thread, what (load, make), the
/// pipeline, and since when (`crate::host::now_us`).
static CALLS: Mutex<Vec<(u32, &'static str, String, u64)>> = Mutex::new(Vec::new());

thread_local! {
    /// The pipeline this thread is making (its shaders), for [`CALLS`].
    static LABEL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Names the pipeline this thread makes next: its shaders.
pub(crate) fn label(text: String) {
    LABEL.with(|l| *l.borrow_mut() = text);
}

/// The pipeline this thread is making ([`label`]).
fn label_now() -> String {
    LABEL.with(|l| l.borrow().clone())
}

/// A creation of this thread, listed in [`CALLS`] until dropped.
struct Call(u32, u64, #[allow(dead_code)] larp_tracy::Zone);

fn call(what: &'static str, name: &str) -> Call {
    let (thread, since) = (crate::host::thread_id(), crate::host::now_us());
    let label = LABEL.with(|l| l.borrow().clone());
    let zone = larp_tracy::Zone::at(match what {
        "load" => larp_tracy::location!("pipeline: load"),
        _ => larp_tracy::location!("pipeline: create"),
    });
    zone.text(format_args!("{label}"));
    CALLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((thread, what, format!("{name} {label}"), since));
    Call(thread, since, zone)
}

impl Drop for Call {
    fn drop(&mut self) {
        CALLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|c| (c.0, c.3) != (self.0, self.1));
    }
}

/// For the report when the host device is removed: the pipeline creations
/// running at that moment.
pub(crate) fn removal_note() -> String {
    use std::fmt::Write;
    let now = crate::host::now_us();
    let mut text = String::from("pipelines: ");
    let calls = CALLS.lock().unwrap_or_else(|e| e.into_inner());
    if calls.is_empty() {
        text.push_str("no creation running");
    }
    for (i, (thread, what, name, since)) in calls.iter().enumerate() {
        let _ = write!(
            text,
            "{}{what} of {name} running for {:.1} ms on thread {thread}",
            if i == 0 { "" } else { ", " },
            now.saturating_sub(*since) as f64 / 1000.0
        );
    }
    text
}

/// A pipeline's name on disk: the hash of what its host
/// description holds.
pub(crate) fn name(kind: &str, root: &[u8], code: &[&[u8]], state: &str) -> String {
    name_with_suffix(kind, root, code, state, "")
}

/// Same as [`name`], returning the 32-byte ASCII hex hash on the stack with
/// zero heap allocation.
pub(crate) fn name_hex_with_suffix(
    kind: &str,
    root: &[u8],
    code: &[&[u8]],
    state: &str,
    suffix: &str,
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    for part in [kind.as_bytes(), root].into_iter().chain(code.iter().copied()) {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    let state_len = state.len() + suffix.len();
    h.update(&(state_len as u64).to_le_bytes());
    h.update(state.as_bytes());
    if !suffix.is_empty() {
        h.update(suffix.as_bytes());
    }
    let hex = h.finalize().to_hex();
    let mut out = [0u8; 32];
    out.copy_from_slice(&hex.as_bytes()[..32]);
    out
}

/// Same as [`name`], appending `suffix` to `state` without allocating a combined string.
pub(crate) fn name_with_suffix(
    kind: &str,
    root: &[u8],
    code: &[&[u8]],
    state: &str,
    suffix: &str,
) -> String {
    let hex = name_hex_with_suffix(kind, root, code, state, suffix);
    // SAFETY: BLAKE3 `to_hex()` produces pure ASCII hex bytes.
    unsafe { String::from_utf8_unchecked(hex.to_vec()) }
}

/// The entry's file for the pipeline named `name` ([`name`], 32 hex
/// digits).
fn path_of(dir: &Path, name: &str) -> PathBuf {
    let split = name.len().min(2);
    dir.join(&name[..split]).join(&name[split..])
}

/// An entry's header: [`TAG`], the blob's length (u64, little-endian) and
/// the first 16 bytes of its blake3 hash; the blob follows.
const TAG: &[u8; 8] = b"VICBLOB1";
const HEADER: usize = 8 + 8 + 16;

fn header(blob: &[u8]) -> [u8; HEADER] {
    let mut header = [0u8; HEADER];
    header[..8].copy_from_slice(TAG);
    header[8..16].copy_from_slice(&(blob.len() as u64).to_le_bytes());
    header[16..].copy_from_slice(&blake3::hash(blob).as_bytes()[..16]);
    header
}

thread_local! {
    /// This thread makes a pipeline only for its blob ([`unless_on_disk`]),
    /// and whether [`pipeline`] passed one over because it had one.
    static WARMING: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
}

/// `make`'s result and whether it was passed over: with `warming`, a
/// graphics or mesh pipeline [`pipeline`] is asked for on this thread
/// meanwhile is not created if its entry is on disk or queued for the
/// writer ([`on_disk`]); `make` then sees the creation fail, and says
/// nothing of it ([`passed_over`]). For a pipeline made at the menu for
/// its blob alone (`super::make`): at a start after the first, every one.
pub(crate) fn unless_on_disk<T>(warming: bool, make: impl FnOnce() -> T) -> (T, bool) {
    WARMING.set((warming, false));
    let made = make();
    let (_, passed) = WARMING.replace((false, false));
    (made, passed)
}

/// Whether [`pipeline`] passed over the creation it was last asked for on
/// this thread ([`unless_on_disk`]): not a failure, and not to be tried
/// another way.
pub(crate) fn passed_over() -> bool {
    WARMING.get().1
}

/// Fast-path warmup check before building `Plan` or D3D12 descriptors: if this
/// thread is warming and `name` is already on disk or pending persistence,
/// marks the pipeline passed over and returns `true`.
pub(crate) fn skip_if_warming_on_disk(name: &str) -> bool {
    if WARMING.get().0 && on_disk(name) {
        WARMING.set((true, true));
        PASSED_OVER.fetch_add(1, Relaxed);
        return true;
    }
    false
}

/// Whether the entry named `name` is queued for the writer or on disk at
/// its full header's length (a damaged one is found when it is read).
fn on_disk(name: &str) -> bool {
    if QUEUED.contains_key(name) {
        return true;
    }
    if let Some(shards) = shards()
        && let Some(found) = shards.contains_valid(name)
    {
        return found;
    }
    entries().is_some_and(|dir| {
        std::fs::metadata(path_of(&dir, name)).is_ok_and(|m| m.is_file() && m.len() > HEADER as u64)
    })
}

/// What [`read`] found for a pipeline.
enum Found {
    /// The host's blob.
    Blob(Arc<[u8]>),
    /// No entry.
    Absent,
    /// An entry that is short, of another tag or whose hash does not match.
    Damaged,
}

/// The entry named `name`: still in the writer's queue, or on disk.
fn read(name: &str) -> Found {
    if let Some(blob) = QUEUED.get(name) {
        return Found::Blob(blob);
    }
    let Some(dir) = entries() else { return Found::Absent };
    if let Some(shards) = shards()
        && shards.contains_any(name) == Some(false)
    {
        return Found::Absent;
    }
    let _zone = larp_tracy::zone!("pipeline blob: read");
    let began = Instant::now();
    let bytes = std::fs::read(path_of(&dir, name));
    let found = match bytes {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Found::Absent,
        Err(_) => Found::Damaged,
        Ok(bytes) => {
            let whole = bytes.len() >= HEADER
                && &bytes[..8] == TAG
                && u64::from_le_bytes(bytes[8..16].try_into().unwrap_or_default()) == (bytes.len() - HEADER) as u64
                && bytes[16..HEADER] == blake3::hash(&bytes[HEADER..]).as_bytes()[..16];
            if whole { Found::Blob(Arc::from(&bytes[HEADER..])) } else { Found::Damaged }
        }
    };
    COUNTS.read.add(began.elapsed());
    found
}

/// A time measured many times: how many, the total and the longest, in
/// microseconds.
struct Timed([AtomicU64; 3]);

impl Timed {
    const fn new() -> Timed {
        Timed([const { AtomicU64::new(0) }; 3])
    }

    fn add(&self, took: Duration) {
        let us = took.as_micros() as u64;
        self.0[0].fetch_add(1, Relaxed);
        self.0[1].fetch_add(us, Relaxed);
        self.0[2].fetch_max(us, Relaxed);
    }

    fn n(&self) -> u64 {
        self.0[0].load(Relaxed)
    }

    /// "<n> in <total> ms, longest <longest> ms".
    fn text(&self) -> String {
        let ms = |i: usize| self.0[i].load(Relaxed) as f64 / 1e3;
        format!("{} in {:.1} ms, longest {:.1} ms", self.n(), ms(1), ms(2))
    }
}

/// The kinds of pipeline [`pipeline`] is given.
const KINDS: [&str; 3] = ["compute", "graphics", "mesh"];

struct Counts {
    /// Pipelines whose entry was not on disk, was damaged, or was refused
    /// by the host (and created without it).
    absent: AtomicU64,
    damaged: AtomicU64,
    /// Entries written, and their bytes (header included); writes that
    /// failed; `GetCachedBlob` calls that failed.
    written: AtomicU64,
    written_bytes: AtomicU64,
    write_failed: AtomicU64,
    blob_failed: AtomicU64,
    /// Entries in the writer's queue now, and the most at once.
    queue: AtomicU64,
    queue_peak: AtomicU64,
    write: Timed,
    get_blob: Timed,
    read: Timed,
    /// Creation by kind ([`KINDS`]): with a blob (accepted), and without.
    with_blob: [Timed; 3],
    without: [Timed; 3],
    /// The bytes of the blobs pipelines were created with, by kind: what a
    /// pipeline kept alive holds on the host's side is about its blob.
    blob_bytes: [AtomicU64; 3],
}

static COUNTS: Counts = Counts {
    absent: AtomicU64::new(0),
    damaged: AtomicU64::new(0),
    written: AtomicU64::new(0),
    written_bytes: AtomicU64::new(0),
    write_failed: AtomicU64::new(0),
    blob_failed: AtomicU64::new(0),
    queue: AtomicU64::new(0),
    queue_peak: AtomicU64::new(0),
    write: Timed::new(),
    get_blob: Timed::new(),
    read: Timed::new(),
    with_blob: [const { Timed::new() }; 3],
    without: [const { Timed::new() }; 3],
    blob_bytes: [const { AtomicU64::new(0) }; 3],
};

/// Blobs the host refused at creation, by result code.
static REFUSED: Mutex<BTreeMap<i32, u64>> = Mutex::new(BTreeMap::new());

/// Pipelines not created because their entry was there ([`unless_on_disk`]).
pub(crate) static PASSED_OVER: AtomicU64 = AtomicU64::new(0);

/// Blobs handed to the writer and not on disk yet, by name: a second
/// pipeline of the same name meanwhile is given this one.
static QUEUED: Pending = Pending::new();

/// The pipeline named `name`, of `kind`: by `create` with its cached blob
/// if there is one, else (or if the host refuses it) by `create(None)`,
/// its blob then queued for the writer. Returned at once in every case.
pub(crate) fn pipeline(
    name: &str,
    kind: &str,
    create: impl Fn(Option<&[u8]>) -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    if WARMING.get().0 && kind != "compute" && on_disk(name) {
        WARMING.set((true, true));
        PASSED_OVER.fetch_add(1, Relaxed);
        return Err(windows::core::Error::from(windows::Win32::Foundation::E_ABORT));
    }
    let kind = KINDS.iter().position(|&k| k == kind).unwrap_or(KINDS.len() - 1);
    let began = Instant::now();
    let (found, replace) = match read(name) {
        Found::Blob(blob) => {
            let created = Instant::now();
            let made = {
                let _call = call("load", name);
                create(Some(&blob))
            };
            match made {
                Ok(pso) => {
                    COUNTS.with_blob[kind].add(created.elapsed());
                    COUNTS.blob_bytes[kind].fetch_add(blob.len() as u64, Relaxed);
                    LOADED.fetch_add(1, Relaxed);
                    crate::host::trail(|| {
                        format!(
                            "pipeline blobs: created {} from its blob in {:.1} ms",
                            label_now(),
                            began.elapsed().as_secs_f64() * 1e3
                        )
                    });
                    return Ok(pso);
                }
                Err(e) => {
                    let first = {
                        let mut refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
                        let first = refused.is_empty();
                        *refused.entry(e.code().0).or_default() += 1;
                        first
                    };
                    if first {
                        tracing::debug!(
                            error = %e,
                            "pipeline blobs: the host refused a cached blob (another driver, adapter or vkd3d-proton \
                             build, or a damaged blob), the pipeline is made without it and its entry replaced; the \
                             counts line has them by code"
                        );
                    }
                    (format!("its blob refused: {e}"), true)
                }
            }
        }
        Found::Absent => {
            COUNTS.absent.fetch_add(1, Relaxed);
            ("no blob".to_owned(), false)
        }
        Found::Damaged => {
            COUNTS.damaged.fetch_add(1, Relaxed);
            ("its blob damaged".to_owned(), true)
        }
    };
    let created = Instant::now();
    let pso = {
        let _call = call("make", name);
        create(None)?
    };
    COUNTS.without[kind].add(created.elapsed());
    MADE.fetch_add(1, Relaxed);
    crate::host::trail(|| {
        format!(
            "pipeline blobs: made {} in {:.1} ms ({found})",
            label_now(),
            began.elapsed().as_secs_f64() * 1e3
        )
    });
    if DIR.get().is_none() {
        return Ok(pso);
    }
    let asked = Instant::now();
    let getting = larp_tracy::zone!("pipeline blob: get from the host");
    // SAFETY: a live pipeline; the blob is copied out before it is let go.
    let blob = unsafe { pso.GetCachedBlob() }.map(|blob| {
        // SAFETY: the blob's own bytes, alive until it is released.
        let bytes = unsafe { blob_bytes(&blob) };
        Arc::<[u8]>::from(bytes)
    });
    drop(getting);
    COUNTS.get_blob.add(asked.elapsed());
    match blob {
        Ok(blob) if !blob.is_empty() => queue(name, blob, replace),
        Ok(_) => {
            COUNTS.blob_failed.fetch_add(1, Relaxed);
        }
        Err(e) => {
            if COUNTS.blob_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(error = %e, "pipeline blobs: the host gave none for a pipeline, it is compiled again by the next run");
            }
        }
    }
    Ok(pso)
}

/// What the writer pool is given.
enum Job {
    /// An entry: written unless one is there already, or over it
    /// (`replace`: the one there was refused or damaged).
    Entry {
        dir: PathBuf,
        shards: Option<Arc<Shards>>,
        name: String,
        hdr: [u8; HEADER],
        blob: Arc<[u8]>,
        replace: bool,
    },
    /// The list of the title's creations, and the counts' line after it.
    Created,
}

/// Hands `blob` to the writer pool.
fn queue(name: &str, blob: Arc<[u8]>, replace: bool) {
    let Some(dir) = entries() else { return };
    // Compute the header checksum on the compiling worker thread while `blob`
    // is hot in CPU cache, rather than serializing hashing on the writer pool.
    let hdr = header(&blob);
    let shards = shards().cloned();
    {
        let mut guard = QUEUED.map.lock().unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(HashMap::new);
        map.insert(name.to_owned(), blob.clone());
        QUEUED.len.store(map.len(), Release);
    }
    COUNTS.queue_peak.fetch_max(COUNTS.queue.fetch_add(1, Relaxed) + 1, Relaxed);
    if !send(Job::Entry { dir, shards, name: name.to_owned(), hdr, blob: blob.clone(), replace }) {
        forget(name, &blob);
    }
}

/// Removes a completed job's blob if a later job has not replaced it.
fn forget(name: &str, blob: &Arc<[u8]>) {
    let mut guard = QUEUED.map.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = guard.as_mut()
        && map.get(name).is_some_and(|entry| Arc::ptr_eq(entry, blob))
    {
        map.remove(name);
        QUEUED.len.store(map.len(), Release);
    }
    COUNTS.queue.fetch_sub(1, Relaxed);
}

struct WriterPool {
    queue: Mutex<VecDeque<Job>>,
    available: Condvar,
}

/// Sends `job` to the writer pool, started on first use; whether it went.
fn send(job: Job) -> bool {
    static WRITERS: OnceLock<Option<Arc<WriterPool>>> = OnceLock::new();
    let pool = WRITERS.get_or_init(|| {
        let pool = Arc::new(WriterPool {
            queue: Mutex::new(VecDeque::new()),
            available: Condvar::new(),
        });
        let count = std::thread::available_parallelism()
            .map_or(2, |n| (n.get() / 4).clamp(2, 4));
        let mut started = 0usize;
        for id in 0..count {
            let pool = Arc::clone(&pool);
            let spawned = std::thread::Builder::new()
                .name(format!("larp-pipeline-blobs-{id}"))
                .spawn(move || {
                    // Below the title's threads and ours that it waits for.
                    // SAFETY: a plain call on our own thread.
                    unsafe {
                        use windows::Win32::System::Threading::*;
                        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                    }
                    let mut writer = WriterBuf { id, scratch: Vec::new() };
                    loop {
                        let job = {
                            let mut q = pool.queue.lock().unwrap_or_else(|e| e.into_inner());
                            loop {
                                if let Some(job) = q.pop_front() {
                                    break job;
                                }
                                q = pool.available.wait(q).unwrap_or_else(|e| e.into_inner());
                            }
                        };
                        match job {
                            Job::Entry { dir, shards, name, hdr, blob, replace } => {
                                let published = write_framed(
                                    &dir,
                                    shards.as_deref(),
                                    &name,
                                    &hdr,
                                    &blob,
                                    replace,
                                    &mut writer,
                                );
                                // Record in the shard index BEFORE removing from `QUEUED`
                                // so concurrent readers never observe an absent gap.
                                if published && let Some(shards) = &shards {
                                    shards.record_written(&name);
                                }
                                forget(&name, &blob);
                            }
                            Job::Created => {
                                save_created();
                                say("a save of the list");
                            }
                        }
                    }
                });
            match spawned {
                Ok(_) => started += 1,
                Err(e) => {
                    if started == 0 {
                        tracing::warn!(error = %e, "pipeline blobs: a writer thread failed to start");
                    }
                }
            }
        }
        if started == 0 {
            tracing::warn!("pipeline blobs: no thread to write them, pipelines are not kept");
            None
        } else {
            Some(pool)
        }
    });
    let Some(pool) = pool.as_ref() else { return false };
    pool.queue.lock().unwrap_or_else(|e| e.into_inner()).push_back(job);
    pool.available.notify_one();
    true
}

struct WriterBuf {
    id: usize,
    scratch: Vec<u8>,
}

/// Writes the pre-framed entry named `name` to a temporary file beside it and
/// renames over it when complete. Returns whether the entry is on disk after
/// the call.
fn write_framed(
    dir: &Path,
    shards: Option<&Shards>,
    name: &str,
    hdr: &[u8; HEADER],
    blob: &[u8],
    replace: bool,
    writer: &mut WriterBuf,
) -> bool {
    let _zone = larp_tracy::zone!("pipeline blob: write");
    let path = path_of(dir, name);
    if !replace {
        let already = match shards.and_then(|s| s.contains_valid(name)) {
            Some(v) => v,
            None => path.is_file(),
        };
        if already {
            return true;
        }
    }
    let began = Instant::now();
    let tmp = path.with_extension(format!("{}-{}.tmp", std::process::id(), writer.id));
    let shard = shard_of(name).map(|(s, _)| s);
    let ensure_dir = || -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        if let (Some(shards), Some(s)) = (shards, shard) {
            shards.dirs_created[s].store(true, Relaxed);
        }
        Ok(())
    };
    let needs_dir = match (shards, shard) {
        (Some(shards), Some(s)) => !shards.dirs_created[s].load(Relaxed),
        _ => true,
    };
    let dir_ready = if needs_dir { ensure_dir() } else { Ok(()) };
    writer.scratch.clear();
    writer.scratch.reserve(HEADER + blob.len());
    writer.scratch.extend_from_slice(hdr);
    writer.scratch.extend_from_slice(blob);
    let written = dir_ready
        .and_then(|()| {
            use std::io::Write;
            let mut file = match std::fs::File::create(&tmp) {
                Ok(f) => f,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    ensure_dir()?;
                    std::fs::File::create(&tmp)?
                }
                Err(e) => return Err(e),
            };
            file.write_all(&writer.scratch)
        })
        .and_then(|()| std::fs::rename(&tmp, &path));
    COUNTS.write.add(began.elapsed());
    match written {
        Ok(()) => {
            COUNTS.written.fetch_add(1, Relaxed);
            COUNTS.written_bytes.fetch_add((HEADER + blob.len()) as u64, Relaxed);
            true
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            if COUNTS.write_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(error = %e, path = %path.display(), "pipeline blobs: an entry was not written");
            }
            false
        }
    }
}

/// Waits up to `max_wait` for the writer queue to drain.
pub(crate) fn flush_queue(max_wait: Duration) {
    let began = Instant::now();
    while COUNTS.queue.load(Relaxed) > 0 && began.elapsed() < max_wait {
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Called once a second by the host's sweep: at most
/// every 20 s, when the title created pipelines the list lacks or
/// entries were written since the last time, the writer appends to the
/// list and says the counts.
pub(crate) fn save_soon() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    static WRITTEN: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    if now < LAST.load(Relaxed) + 20_000 {
        return;
    }
    let written = COUNTS.written.load(Relaxed);
    if !super::created::waiting() && WRITTEN.load(Relaxed) == written {
        return;
    }
    LAST.store(now, Relaxed);
    WRITTEN.store(written, Relaxed);
    send(Job::Created);
}

/// At the end (`end_title`): waits up to 2 s for the
/// writer's queue to be written, then says the counts.
pub(crate) fn end() {
    flush_queue(Duration::from_secs(2));
    say("the end");
}

/// The counts' line, said `at` a save of the list, the end, or the
/// diagnostics report.
fn say(at: &str) {
    let refused = {
        let refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
        let n: u64 = refused.values().sum();
        let codes: Vec<String> = refused.iter().map(|(code, n)| format!("{n} with {:#x}", *code as u32)).collect();
        if codes.is_empty() { "0".to_owned() } else { format!("{n} ({})", codes.join(", ")) }
    };
    let by_kind = |timed: &[Timed; 3]| {
        KINDS.iter().zip(timed).map(|(kind, t)| format!("{kind} {}", t.text())).collect::<Vec<_>>().join("; ")
    };
    let blob_mb = KINDS
        .iter()
        .zip(&COUNTS.blob_bytes)
        .map(|(kind, b)| format!("{kind} {:.0}", b.load(Relaxed) as f64 / 1e6))
        .collect::<Vec<_>>()
        .join("; ");
    let loaded: u64 = COUNTS.with_blob.iter().map(Timed::n).sum();
    let made: u64 = COUNTS.without.iter().map(Timed::n).sum();
    tracing::debug!(
        at,
        loaded_with_blob = loaded,
        made_without = made,
        no_entry = COUNTS.absent.load(Relaxed),
        damaged = COUNTS.damaged.load(Relaxed),
        refused = %refused,
        written = COUNTS.written.load(Relaxed),
        written_mb = format_args!("{:.1}", COUNTS.written_bytes.load(Relaxed) as f64 / 1e6),
        write_failed = COUNTS.write_failed.load(Relaxed),
        no_blob_from_host = COUNTS.blob_failed.load(Relaxed),
        queue_now = COUNTS.queue.load(Relaxed),
        queue_peak = COUNTS.queue_peak.load(Relaxed),
        writes = %COUNTS.write.text(),
        get_cached_blob = %COUNTS.get_blob.text(),
        reads = %COUNTS.read.text(),
        create_with_blob = %by_kind(&COUNTS.with_blob),
        create_without = %by_kind(&COUNTS.without),
        blob_mb = %blob_mb,
        "pipeline blobs since the start: pipelines created with their blob and made without one (no entry \
         on disk, a damaged entry, or a blob the host refused, by result code), entries written by the writer \
         thread and their MB, its queue now and at most, and the times: writes, GetCachedBlob, reads, creation \
         with a blob and without by kind, and the MB of the blobs created with by kind"
    );
}

/// The diagnostics report's line (`copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    say("the diagnostics report");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn name_hex_with_suffix_matches_concatenated_name() {
        let joined = name("graphics", b"root", &[b"vs", b"ps"], "state+suffix");
        let split = name_with_suffix("graphics", b"root", &[b"vs", b"ps"], "state", "+suffix");
        assert_eq!(joined, split);
        let hex = name_hex_with_suffix("graphics", b"root", &[b"vs", b"ps"], "state", "+suffix");
        assert_eq!(std::str::from_utf8(&hex).unwrap(), joined);
    }

    #[test]
    fn shards_index_tracks_existing_and_newly_written_blobs_and_ignores_tmp() {
        let dir = std::env::temp_dir().join(format!("larp-blob-shards-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let existing = "ab0123456789abcdef0123456789abcd";
        let fresh = "abfedcba9876543210fedcba98765432";
        let tiny = "ab000000000000000000000000000001";

        let mut writer = WriterBuf { id: 0, scratch: Vec::new() };
        let hdr = header(b"payload-bytes");
        assert!(write_framed(&dir, None, existing, &hdr, b"payload-bytes", false, &mut writer));
        std::fs::write(path_of(&dir, tiny), b"short").unwrap();
        std::fs::write(dir.join("ab").join("stale.tmp"), vec![0u8; HEADER + 8]).unwrap();

        let shards = Shards::new(dir.clone());
        assert_eq!(shards.contains_valid(existing), Some(true));
        assert_eq!(shards.contains_any(existing), Some(true));
        assert_eq!(shards.contains_valid(tiny), Some(false));
        assert_eq!(shards.contains_any(tiny), Some(true));
        assert_eq!(shards.contains_any(fresh), Some(false));
        assert_eq!(shards.contains_any("abstale.tmp"), Some(false));

        assert!(write_framed(&dir, Some(&shards), fresh, &hdr, b"payload-bytes", false, &mut writer));
        shards.record_written(fresh);
        assert_eq!(shards.contains_valid(fresh), Some(true));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
