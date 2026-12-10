//! The console's DirectStorage (`XCRDAPI.dll`): a factory that opens files
//! and creates request queues and status arrays the title polls. Its
//! interfaces have grown since 2020 (new interface ids, new slots); the
//! slots here are the ones the title calls, read from its call
//! sites. Slots nobody has needed yet log their offset.
//!
//! Submitted requests of every queue run on one pool of workers, as the
//! console's hardware runs them: in parallel, started in queue order,
//! queues served by weighted round robin over their priorities (about 10x
//! per level, counted in bytes), with at most the staging buffer's worth of
//! compressed source in flight. Each request reads its source (a file or
//! memory), inflates zlib data and/or unpacks BCPack data, and writes the
//! destination, an address (a request whose destination is physical pages
//! fails, [`execute`]). Completion is what stays
//! in order: a status entry is written once every request enqueued before
//! it on its queue has finished, with the first failure (in queue order)
//! since the previous status entry, or success.
//!
//! A BCPack request from a file is served from the decoded-result store
//! when it holds the same request's bytes, and its decoded bytes are kept
//! there when not ([`store`]); every other request is decoded.
//! Diagnostics builds count the requests and their time ([`stats`]).
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::{CStr, c_char, c_void};
use std::os::windows::fs::FileExt;
use std::os::windows::io::FromRawHandle;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

use larp_formats::bcpack::{self, Tables};
use larp_gpu::mips::Destination;

mod destinations;
mod stats;
mod store;

use stats::{Phase, Served, Stamp};

use super::xasync::{E_INVALIDARG, E_NOTIMPL, E_PENDING};
use super::xgameruntime::{Guid, HRESULT, Methods, Object, S_OK, add_ref, missing, put};
use crate::{HleModule, hle_export};

/// The factory interface the title asks for.
const FACTORY: Guid = Guid::new(
    0x6295_9d11,
    0xd45f,
    0x4884,
    [0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae],
);
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_HANDLE_EOF)`: the source ends early.
const END_OF_FILE: HRESULT = 0x8007_0026_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_INVALID_DATA)`: a bad compressed stream.
const INVALID_DATA: HRESULT = 0x8007_000D_u32 as i32;

type Out = *mut *mut c_void;

static FACTORY_OBJECT: Object = Object::new("dstorage factory", &FACTORY_VTABLE);

pub extern "system" fn DStorageGetFactory(iid: *const Guid, out: Out) -> HRESULT {
    // SAFETY: the title passes a GUID (null tolerated).
    match unsafe { iid.as_ref() } {
        Some(&iid) if iid == FACTORY => {
            put(out, std::ptr::from_ref(&FACTORY_OBJECT).cast_mut().cast())
        }
        iid => {
            tracing::warn!(iid = ?iid.map(Guid::to_string), "DStorageGetFactory: unknown interface");
            E_NOINTERFACE
        }
    }
}

/// One of our objects with state: the runtime's object header (method
/// table first), a reference count, then `T`.
#[repr(C)]
struct Instance<T> {
    base: Object,
    refs: AtomicU32,
    state: T,
}

impl<T> Instance<T> {
    fn create(base: Object, state: T) -> *mut c_void {
        Box::into_raw(Box::new(Instance {
            base,
            refs: AtomicU32::new(1),
            state,
        }))
        .cast()
    }
}

extern "system" fn add_ref_instance<T>(this: *const Instance<T>) -> u32 {
    // SAFETY: an instance we created and the title still holds.
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

extern "system" fn release<T>(this: *mut Instance<T>) -> u32 {
    // SAFETY: as above.
    let left = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference; created by `Instance::create`.
        drop(unsafe { Box::from_raw(this) });
    }
    left
}

fn iid_text(iid: *const Guid) -> String {
    // SAFETY: the title passes a GUID (null tolerated).
    unsafe { iid.as_ref() }.map_or_else(|| "null".into(), Guid::to_string)
}

/// `HRESULT_FROM_WIN32` of a host error.
fn from_win32(error: &std::io::Error) -> HRESULT {
    error
        .raw_os_error()
        .map_or(E_INVALIDARG, |e| (0x8007_0000 | (e as u32 & 0xffff)) as i32)
}

// The factory.

type Factory = *const Object;

/// Opens `path` for reading; the file object owns the handle.
///
/// The handle is opened for random access (`FILE_FLAG_RANDOM_ACCESS`): the
/// title's archive reads are scattered through its packs, so the host's
/// sequential read-ahead would only fetch bytes the next request does not
/// name. It leaves the file cache alone (`FILE_FLAG_NO_BUFFERING` is only
/// for a read past it, [`read_direct`]).
extern "system" fn open_file(_: Factory, path: *const u16, iid: *const Guid, out: Out) -> HRESULT {
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 1;
    const OPEN_EXISTING: u32 = 3;
    const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
    if path.is_null() {
        return E_INVALIDARG;
    }
    // Goes through `files`, so paths on our virtual drives work too.
    let handle = super::files::CreateFileW(
        path,
        GENERIC_READ,
        FILE_SHARE_READ,
        std::ptr::null(),
        OPEN_EXISTING,
        FILE_FLAG_RANDOM_ACCESS,
        std::ptr::null_mut(),
    );
    // SAFETY: the title passes a NUL-terminated path.
    let name = unsafe {
        let len = (0..).take_while(|&i| *path.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(path, len))
    };
    if handle as isize == -1 {
        let error = std::io::Error::last_os_error();
        tracing::warn!(path = name, %error, "dstorage: opening a file failed");
        return from_win32(&error);
    }
    tracing::debug!(path = name, iid = iid_text(iid), "dstorage: file opened");
    // SAFETY: a handle we just opened and nobody else owns.
    let file = unsafe { std::fs::File::from_raw_handle(handle) };
    let id = store::FileId::of(&name, &file);
    let file = Instance::create(
        Object::new("dstorage file", &FILE_VTABLE),
        File::new(file, id),
    );
    put(out, file)
}

/// `(capacity, name, iid, out)`.
extern "system" fn create_status_array(
    _: Factory,
    capacity: u32,
    name: *const c_char,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    tracing::debug!(
        capacity,
        name = text(name),
        iid = iid_text(iid),
        "dstorage: status array"
    );
    let entries = (0..capacity).map(|_| AtomicI32::new(S_OK)).collect();
    let array = Instance::create(
        Object::new("dstorage status array", &STATUS_VTABLE),
        StatusArray { entries },
    );
    put(out, array)
}

/// The queue's description: as in 2020 (source type, capacity, priority,
/// name), plus a field the title sets to 1.
#[repr(C)]
struct QueueDesc {
    source_type: u64,
    capacity: u16,
    priority: i8,
    name: *const c_char,
    unknown: u64,
}

extern "system" fn create_queue(
    _: Factory,
    desc: *const QueueDesc,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    // SAFETY: the title passes its description (null tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let name = text(desc.name);
    tracing::debug!(
        source = desc.source_type,
        capacity = desc.capacity,
        priority = desc.priority,
        name,
        unknown = desc.unknown,
        iid = iid_text(iid),
        "dstorage: queue"
    );
    let Some(scheduler) = scheduler() else {
        return E_OUTOFMEMORY;
    };
    let mut lanes = scheduler.lock();
    let id = lanes.next_id;
    lanes.next_id += 1;
    let lane = Lane::new(desc.priority, desc.capacity);
    let shared = Arc::clone(&lane.unsubmitted);
    lanes.lanes.insert(id, lane);
    drop(lanes);
    put(
        out,
        Instance::create(
            Object::new("dstorage queue", &QUEUE_VTABLE),
            Queue {
                id,
                commands: shared,
            },
        ),
    )
}

fn staging_override() -> Option<u64> {
    static BYTES: OnceLock<Option<u64>> = OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var("LARP_DSTORAGE_STAGING_MB")
            .or_else(|_| std::env::var("DARNER_DSTORAGE_STAGING_MB"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|mb| mb.clamp(16, 512) << 20)
    })
}

/// The title asks for 32 MiB and stops if this fails.
extern "system" fn set_staging_buffer_size(_: Factory, size: u32) -> HRESULT {
    let effective = staging_override().unwrap_or_else(|| u64::from(size));
    tracing::debug!(requested = size, effective, "dstorage: staging buffer size");
    if let Some(scheduler) = scheduler() {
        scheduler.lock().staging = effective;
    }
    S_OK
}

fn text(name: *const c_char) -> String {
    if name.is_null() {
        return String::new();
    }
    // SAFETY: a NUL-terminated name from the title.
    unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned()
}

static FACTORY_VTABLE: Methods<16> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),            // 0x18 (2020: queue creation)
    open_file as *const (),               // 0x20
    create_status_array as *const (),     // 0x28
    missing::<6> as *const (),            // 0x30 (2020: CPU affinity)
    missing::<7> as *const (),            // 0x38 (2020: debug flags)
    set_staging_buffer_size as *const (), // 0x40
    missing::<9> as *const (),
    create_queue as *const (), // 0x50
    missing::<11> as *const (),
    missing::<12> as *const (),
    missing::<13> as *const (),
    missing::<14> as *const (),
    missing::<15> as *const (),
]);

// Files.

struct File {
    file: std::fs::File,
    /// What the decoded-result store knows it by (`None`: its size and
    /// time could not be read; nothing of it is stored).
    id: Option<store::FileId>,
    /// How the workers read it ([`Io`]).
    io: Io,
    /// The workers' own handles, opened again from `file` when a worker
    /// first reads (`None` in a slot: the host refused, the read goes through
    /// `file`). One for `Io::Overlapped`, one for each worker for
    /// `Io::Handles` and `Io::Direct`, none for `Io::One`.
    others: Box<[OnceLock<Option<std::fs::File>>]>,
}

/// How files are read (`LARP_DSTORAGE_IO`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Io {
    /// Unset or `one`: all workers through the title's handle. The host does
    /// the reads of a handle one after the other.
    One,
    /// `handles`: a handle for each worker, so their reads go side by side.
    Handles,
    /// `overlapped`: one handle opened for overlapped reads, whose reads the
    /// host does side by side.
    Overlapped,
    /// `direct`: the compressed sources past the host's file cache, straight
    /// into aligned buffers ([`read_direct_source`]), side by side.
    Direct,
}

impl Io {
    fn chosen() -> Io {
        static CHOSEN: OnceLock<Io> = OnceLock::new();
        *CHOSEN.get_or_init(|| {
            let io = match std::env::var("LARP_DSTORAGE_IO").as_deref().map(str::trim) {
                Ok(v) if v.eq_ignore_ascii_case("handles") => Io::Handles,
                Ok(v) if v.eq_ignore_ascii_case("overlapped") => Io::Overlapped,
                Ok(v) if v.eq_ignore_ascii_case("direct") => Io::Direct,
                _ => Io::One,
            };
            tracing::info!(?io, "dstorage: how files are read (LARP_DSTORAGE_IO: one, handles, overlapped, direct)");
            io
        })
    }
}

impl File {
    fn new(file: std::fs::File, id: Option<store::FileId>) -> File {
        File::with_io(file, id, Io::chosen())
    }

    fn with_io(file: std::fs::File, id: Option<store::FileId>, io: Io) -> File {
        let others = match io {
            Io::One => 0,
            Io::Overlapped => 1,
            Io::Handles | Io::Direct => workers(),
        };
        File {
            file,
            id,
            io,
            others: (0..others).map(|_| OnceLock::new()).collect(),
        }
    }

    /// Reads at `offset`; as [`FileExt::seek_read`].
    fn read_at(&self, out: &mut [u8], offset: u64) -> std::io::Result<usize> {
        match (self.other_handle(), self.io) {
            (Some(file), Io::Overlapped) => read_overlapped(file, out, offset),
            // A direct handle reads whole sectors only: the plain handle
            // serves the reads that are not through it.
            (_, Io::Direct) => self.file.seek_read(out, offset),
            (file, _) => file.unwrap_or(&self.file).seek_read(out, offset),
        }
    }

    /// This worker's handle, opened to read as `io` says, if there is one.
    fn other_handle(&self) -> Option<&std::fs::File> {
        match self.others.len() {
            0 => None,
            n => self.others[this_thread() % n]
                .get_or_init(|| reopen(&self.file, read_flags(self.io)))
                .as_ref(),
        }
    }

    /// The handle a read past the file cache (`FILE_FLAG_NO_BUFFERING`) goes
    /// through: one opened again from the title's own handle, so paths on our
    /// virtual drives keep working and the title's access rights are kept
    /// (never a new `File::open` by path). `None` when it could not be
    /// reopened, or not for `Io::Direct`: the read falls back to the plain
    /// handle.
    fn direct_handle(&self) -> Option<&std::fs::File> {
        match self.io {
            Io::Direct => self.other_handle(),
            _ => None,
        }
    }
}

/// A number for this thread, in the order the threads first read: the slot of
/// its own handle ([`File::other_handle`]).
fn this_thread() -> usize {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    thread_local! {
        static ME: usize = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    ME.with(|me| *me)
}

/// The flags a worker's handle is opened again with, for a read as `io` says.
///
/// Every way of reading but `Io::Direct` asks for random access
/// (`FILE_FLAG_RANDOM_ACCESS`): it keeps the host from reading further ahead
/// than the request names, the archives being read at scattered offsets.
/// `Io::Direct` reads past the file cache (`FILE_FLAG_NO_BUFFERING`) with its
/// reads side by side (`FILE_FLAG_OVERLAPPED`).
fn read_flags(io: Io) -> u32 {
    const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
    match io {
        Io::One | Io::Handles => FILE_FLAG_RANDOM_ACCESS,
        Io::Overlapped => FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
        Io::Direct => FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING,
    }
}

/// Every disk's sectors are at most this; a read past the file cache has its
/// offsets, sizes and addresses as multiples of it.
const SECTOR: usize = 4096;
const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;

/// Another handle to `file`, for reading; `None` if the host gives none
/// (then the title's first one is used).
///
/// It shares writing and deleting as well as reading, although it only reads.
/// A new handle must share every access another open handle to the file
/// already has, so one that shared reading alone was refused (os error 32, a
/// sharing violation) whenever the title also held its archive open for
/// writing, or with delete access.
fn reopen(file: &std::fs::File, flags: u32) -> Option<std::fs::File> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{GENERIC_READ, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, ReOpenFile,
    };
    let share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    // SAFETY: a file we hold open.
    let handle = unsafe { ReOpenFile(file.as_raw_handle(), GENERIC_READ, share, flags) };
    if handle == INVALID_HANDLE_VALUE {
        tracing::warn!(
            error = %std::io::Error::last_os_error(),
            flags,
            "dstorage: a file could not be opened again"
        );
        return None;
    }
    // SAFETY: a handle just opened, ours alone.
    Some(unsafe { std::fs::File::from_raw_handle(handle) })
}

/// A read through a handle opened for overlapped reads, waited for.
fn read_overlapped(file: &std::fs::File, out: &mut [u8], offset: u64) -> std::io::Result<usize> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{CloseHandle, ERROR_HANDLE_EOF, ERROR_IO_PENDING};
    use windows_sys::Win32::Storage::FileSystem::ReadFile;
    use windows_sys::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};
    use windows_sys::Win32::System::Threading::CreateEventW;
    /// Set when this thread's read is done.
    struct Event(windows_sys::Win32::Foundation::HANDLE);
    impl Drop for Event {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: our own event.
                unsafe { CloseHandle(self.0) };
            }
        }
    }
    thread_local! {
        static DONE: Event =
            // SAFETY: a plain manual-reset event.
            Event(unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) });
    }
    DONE.with(|done| {
        if done.0.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        let mut overlapped = OVERLAPPED {
            hEvent: done.0,
            ..Default::default()
        };
        overlapped.Anonymous.Anonymous.Offset = offset as u32;
        overlapped.Anonymous.Anonymous.OffsetHigh = (offset >> 32) as u32;
        let len = out.len().min(1 << 30) as u32;
        let mut n = 0;
        // SAFETY: `out` and `overlapped` stay until the read is done, which
        // is waited for.
        let mut read = unsafe {
            ReadFile(
                file.as_raw_handle(),
                out.as_mut_ptr(),
                len,
                std::ptr::null_mut(),
                &mut overlapped,
            )
        } != 0;
        let mut error = std::io::Error::last_os_error();
        if read || error.raw_os_error() == Some(ERROR_IO_PENDING as i32) {
            // SAFETY: as above.
            read =
                unsafe { GetOverlappedResult(file.as_raw_handle(), &overlapped, &mut n, 1) } != 0;
            error = std::io::Error::last_os_error();
        }
        match error.raw_os_error() {
            _ if read => Ok(n as usize),
            Some(code) if code == ERROR_HANDLE_EOF as i32 => Ok(0),
            _ => Err(error),
        }
    })
}

/// A read past the file cache, the fallback for a raw read: of the whole
/// sectors around the bytes, into a buffer of this thread's unless `out` takes
/// them as they are. [`read_direct_source`] is what every read here uses (no
/// copy, no cap); this stays the plain, threaded fallback for a read a caller
/// passes straight through, and is not reached from the paths this layer
/// serves.
#[allow(dead_code)]
fn read_direct(file: &std::fs::File, out: &mut [u8], offset: u64) -> std::io::Result<usize> {
    /// Read at a time.
    const MOST: usize = 1 << 20;
    let sector = SECTOR as u64;
    if offset.is_multiple_of(sector)
        && out.len().is_multiple_of(SECTOR)
        && (out.as_ptr() as usize).is_multiple_of(SECTOR)
    {
        return read_overlapped(file, out, offset);
    }
    thread_local! {
        static BUFFER: std::cell::RefCell<Vec<u8>> = std::cell::RefCell::new(vec![0; MOST + SECTOR]);
    }
    BUFFER.with_borrow_mut(|buffer| {
        let skip = buffer.as_ptr().align_offset(SECTOR);
        let before = (offset % sector) as usize;
        let len = (before + out.len()).next_multiple_of(SECTOR).min(MOST);
        let aligned = &mut buffer[skip..skip + len];
        let read = read_overlapped(file, aligned, offset - before as u64)?;
        let n = read.saturating_sub(before).min(out.len());
        out[..n].copy_from_slice(&aligned[before..before + n]);
        Ok(n)
    })
}

static FILE_VTABLE: Methods<8> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<File> as *const (),
    release::<File> as *const (),
    missing::<3> as *const (),
    missing::<4> as *const (),
    missing::<5> as *const (),
    missing::<6> as *const (),
    missing::<7> as *const (),
]);

// Status arrays.

struct StatusArray {
    entries: Box<[AtomicI32]>,
}

type Array = *mut Instance<StatusArray>;

/// The result of the requests before entry `index`: pending, the first
/// failure, or success.
extern "system" fn status_result(this: Array, index: u32) -> HRESULT {
    // SAFETY: an array we created and the title still holds.
    let entries = &unsafe { &*this }.state.entries;
    entries
        .get(index as usize)
        .map_or(E_INVALIDARG, |e| e.load(Ordering::Acquire))
}

/// The title polls this (entry 0, a `Sleep(1)` loop) and never
/// reads the result itself.
///
/// The poll is lock-free here: the entry is read with `Acquire` and the
/// writer stores it with `Release` (`Lane::flush`), so a poll either sees a
/// finished entry or waits `Sleep(1)` and sees it next round. RedHex's
/// `da5e21e6` also skips a `notify_all` when no poll waits (`POLL_WAITERS`,
/// over its `WRITTEN` condvar); that is N/A here, as this base never parks a
/// poll on a condvar.
extern "system" fn is_complete(this: Array, index: u32) -> bool {
    status_result(this, index) != E_PENDING
}

static STATUS_VTABLE: Methods<5> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<StatusArray> as *const (),
    release::<StatusArray> as *const (),
    is_complete as *const (),   // 0x18
    status_result as *const (), // 0x20
]);

// Queues.

/// A queue object: its lane in the scheduler, and the commands enqueued and
/// not yet submitted, shared with its lane.
struct Queue {
    id: u64,
    commands: Arc<Unsubmitted>,
}

impl Drop for Queue {
    fn drop(&mut self) {
        close_lane(self.id);
    }
}

type QueueRef = *const Instance<Queue>;

/// Every queue's requests, run by a pool of workers.
///
/// **Lock order.** `lanes` is taken before `destinations`, never the other
/// way round; a queue's commands mutex ([`Unsubmitted`]) is never held beside
/// either. The enqueue fast path and the pager's question
/// ([`destination_in_flight`]) take `destinations` alone, so neither waits
/// behind the workers' scheduler lock.
struct Scheduler {
    lanes: Mutex<Lanes>,
    /// The address ranges queued or running reads write. It has a lock of
    /// its own because it is indexed at enqueue, before the request is
    /// submitted (the streaming pager asks about a range the moment the
    /// title enqueues it), and because the pager asks while holding its
    /// allocator's lock: an enqueue must not have to wait for `lanes`.
    ///
    /// The same mutex as [`Lanes::destinations`] (that is how a `finish` or a
    /// close removes a range with `lanes` held).
    destinations: Arc<Mutex<destinations::Destinations>>,
    /// Requests to start, or staging space freed.
    work: Condvar,
    /// A request finished (for full queues and `close`).
    finished: Condvar,
}

/// Priority weights per class (low, normal, high and real-time), as the
/// console's: about 10x per level, counted against request sizes.
const PRIORITY_CLASSES: usize = 4;
const COST: [u64; PRIORITY_CLASSES] = [1000, 100, 10, 1];
/// The console's default staging buffer.
const STAGING: u64 = 32 << 20;
/// Maximum smaller requests that may bypass a blocked minimum-virtual-time
/// winner before `Lanes::start` pauses bypasses so in-flight staging drains.
const MAX_HOL_BYPASS: usize = 4;

#[derive(Clone, Copy)]
struct BlockedWinner {
    lane: u64,
    seq: u64,
    bypasses: usize,
}

struct Lanes {
    lanes: HashMap<u64, Lane>,
    /// The address ranges queued or running reads write: the same index as
    /// [`Scheduler::destinations`], which the enqueue path and the pager take
    /// without this lock (taken here after `lanes`, never before).
    destinations: Arc<Mutex<destinations::Destinations>>,
    next_id: u64,
    /// Submission order over all queues.
    next_seq: u64,
    /// Bytes of staging held by running requests, and the limit.
    staged: u64,
    staging: u64,
    /// A start waited for staging space since the last finish.
    starved: bool,
    /// Blocked minimum-virtual-time winner and its bypass count for HoL fairness.
    blocked: Option<BlockedWinner>,
    /// Weighted round robin: each class's virtual time (bytes × cost), and
    /// the time of the last start; within a class, the lane clock of the
    /// last start.
    clock: [u64; PRIORITY_CLASSES],
    now: u64,
    lane_now: [u64; PRIORITY_CLASSES],
    /// Submitted reads waiting or running, over all queues, kept as reads
    /// move through those states: `/report`'s depth is O(1).
    pending: usize,
    /// Blocked in a full queue's wait or in [`close_lane`] right now. Zero
    /// means there is none to wake, so a finished request skips the notify.
    finished_waiters: usize,
}

/// A queue's commands enqueued and not yet submitted by the title, and the
/// counts its capacity check reads, shared between the queue object (which
/// pushes them) and the lane in the scheduler (which submits them).
///
/// **Lock order.** A command is enqueued by the title's threads while the
/// workers run others, so the two locks are kept apart:
/// NEVER take `scheduler.lanes` while holding `commands`, and NEVER take
/// `commands` while holding `scheduler.lanes`. What the capacity check needs
/// outside `commands` is atomic ([`Unsubmitted::queued`],
/// [`Unsubmitted::in_flight`], [`Unsubmitted::closed`]), so an enqueue that
/// finds room takes no scheduler lock at all; a submit drains `commands`
/// into a local vector and lets it go before it takes `scheduler.lanes`; and
/// [`close_lane`] drains after it has let go of `scheduler.lanes`.
///
/// **Nested order elsewhere.** Within `scheduler.lanes`, `lanes` is always
/// touched before `destinations` (a command is indexed as it is enqueued and
/// unindexed as it finishes or is dropped), and `destinations` is never held
/// across a wait. `commands` is never nested in either.
/// Pending unsubmitted command buffer plus a recycled spare backing allocation
/// so repeated submissions retain high-water vector capacity without holding
/// `commands` while `Lanes::submit` runs.
#[derive(Default)]
struct PendingCommands {
    active: Vec<Command>,
    spare: Vec<Command>,
}

struct Unsubmitted {
    /// Enqueued and not yet submitted, in enqueue order, with a recycled spare
    /// buffer retained across submissions.
    commands: Mutex<PendingCommands>,
    /// `commands.active.len()`, for the capacity checks made without its lock.
    queued: AtomicUsize,
    /// Submitted reads, status entries and reads running: with `queued`,
    /// the lane's count of entries. Kept incrementally as commands are
    /// submitted, finish, are reported written, or are cleared by a close.
    in_flight: AtomicUsize,
    /// The queue's capacity, which never changes.
    capacity: usize,
    /// Set by [`close_lane`] before it clears anything: nothing more is
    /// enqueued from then on.
    closed: AtomicBool,
}

// SAFETY: as for `Lane`: the commands point into title memory and our own
// objects, which stay valid until the title has seen them complete, and the
// mutex serializes every access to the list.
unsafe impl Send for Unsubmitted {}
unsafe impl Sync for Unsubmitted {}

impl Unsubmitted {
    fn new(capacity: usize) -> Unsubmitted {
        Unsubmitted {
            commands: Mutex::new(PendingCommands::default()),
            queued: AtomicUsize::new(0),
            in_flight: AtomicUsize::new(0),
            capacity,
            closed: AtomicBool::new(false),
        }
    }

    /// The most entries the queue holds (one slot stays free of it).
    fn room(&self) -> usize {
        self.capacity.max(2)
    }

    fn lock(&self) -> MutexGuard<'_, PendingCommands> {
        self.commands.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Whether [`queue`] could hold a command, or why it could not.
enum Room {
    /// Pushed.
    Open,
    /// The queue is full: the command comes back for the slow path.
    Full(Command),
    /// The queue was closed: the command comes back so its mip destination,
    /// if any, can be landed failed outside locks.
    Closed(Command),
}

/// Pushes `command` if the queue has room, without the scheduler's lock: the
/// commands mutex serializes the enqueuers, so the check and the push are
/// one. The slow path ([`queue`]) is for a full queue.
fn try_enqueue(shared: &Unsubmitted, command: Command) -> Room {
    let mut pending = shared.lock();
    if shared.closed.load(Ordering::Acquire) {
        return Room::Closed(command);
    }
    // One slot stays free, as the console's count of empty slots says.
    if shared.in_flight.load(Ordering::Relaxed) + pending.active.len() + 1 >= shared.room() {
        return Room::Full(command);
    }
    pending.active.push(command);
    shared.queued.store(pending.active.len(), Ordering::Relaxed);
    Room::Open
}

/// Takes the commands enqueued and not submitted; the caller must not hold
/// `scheduler.lanes` (see the lock order on [`Unsubmitted`]). Swaps in the
/// recycled spare buffer so repeated submissions retain vector capacity.
///
/// They are not counted again until [`Lanes::submit`] places them, so for
/// the moment between the two a queue may take a command more than its
/// capacity (the count only throttles enqueuers). That undercount is the
/// safe direction: over-counting would make a full queue wait for a finish
/// that only its own drained batch could bring.
fn take_commands(shared: &Unsubmitted) -> Vec<Command> {
    let mut pending = shared.lock();
    if pending.active.is_empty() {
        return Vec::new();
    }
    let taken = std::mem::take(&mut pending.active);
    pending.active = std::mem::take(&mut pending.spare);
    shared.queued.store(0, Ordering::Relaxed);
    taken
}

/// Returns an empty `commands` buffer after [`Lanes::submit`] drains it so its
/// heap allocation is reused on the next submission (called after releasing
/// `scheduler.lanes` to uphold [`Unsubmitted`]'s lock order).
fn recycle_commands(shared: &Unsubmitted, mut commands: Vec<Command>) {
    commands.clear();
    if commands.capacity() == 0 || shared.closed.load(Ordering::Acquire) {
        return;
    }
    let mut pending = shared.lock();
    if shared.closed.load(Ordering::Acquire) {
        return;
    }
    if pending.active.is_empty() && pending.active.capacity() < commands.capacity() {
        pending.active = commands;
    } else if commands.capacity() > pending.spare.capacity() {
        pending.spare = commands;
    }
}

/// Wakes the workers for the reads just submitted: none when there are none,
/// one for one, all for more than one.
fn wake_workers(scheduler: &Scheduler, reads: usize) {
    match reads {
        0 => {}
        1 => scheduler.work.notify_one(),
        _ => scheduler.work.notify_all(),
    }
}

/// A queue's requests in the scheduler.
struct Lane {
    class: usize,
    capacity: usize,
    /// Bytes started, for round robin among the lanes of a class.
    clock: u64,
    /// Enqueued, not yet submitted; shared with the queue object.
    unsubmitted: Arc<Unsubmitted>,
    /// Submitted, by sequence number: reads not started (with when they
    /// were submitted, and their destination: [`Command::Read`]), status
    /// entries not written, reads running, and failures not yet reported.
    reads: VecDeque<(u64, Request, Stamp, Option<Destination>)>,
    statuses: VecDeque<(u64, Status)>,
    /// Reads running, each with its destination range if it names an
    /// address ([`Request::address_destination`]).
    running: BTreeMap<u64, Option<(usize, usize)>>,
    failures: BTreeMap<u64, HRESULT>,
    closed: bool,
}

// SAFETY: requests point into title memory and our own objects, which stay
// valid until the title has seen them complete; status arrays count their
// references atomically.
unsafe impl Send for Lane {}

/// A read a worker runs.
struct Job {
    lane: u64,
    seq: u64,
    request: Request,
    /// Its destination ([`Command::Read`]), taken when it has run.
    into: Option<Destination>,
    staging: u64,
    queued: Stamp,
}

// SAFETY: as for `Lane`.
unsafe impl Send for Job {}

/// How many workers unpack where they share the frame's processors: a
/// quarter of them, 2 at least and 8 at most.
///
/// One cache serves all the cores (a Ryzen 7 9800X3D), so there is no half
/// of them the frame is not on for the workers to take. When the camera
/// turns the title asks for the textures of what comes into view, hundreds
/// of requests a second, and every worker decodes at once, each taking the
/// write watch's lock for the pages it writes, as the threads a frame waits
/// for do; with as many workers as processors one of them loses its
/// processor with the lock held. A quarter of them measured 28 → 20 % of
/// the frames over 60 ms in their swings (RedHex `6dd2a611`, SandBar
/// `6e848a4d`), at the cost of throughput while the camera turns.
fn shared_workers(processors: usize) -> usize {
    (processors / 4).clamp(2, 8)
}

#[cfg(windows)]
fn total_ram_gib() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut mem = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: `dwLength` is initialized to the struct size and Windows fills the buffer.
    (unsafe { GlobalMemoryStatusEx(&mut mem) } != 0).then_some(mem.ullTotalPhys >> 30)
}

#[cfg(not(windows))]
fn total_ram_gib() -> Option<u64> {
    None
}

/// Physical-RAM worker tiers matching `larp_gpu::pipeline::make::memory_cap`.
/// Explicit positive `LARP_DSTORAGE_WORKERS` stays uncapped by RAM (`clamp(1, 64)`).
fn memory_cap(ram_gib: Option<u64>) -> usize {
    match ram_gib {
        Some(gb) if gb <= 16 => 4,
        Some(gb) if gb <= 24 => 6,
        Some(gb) if gb <= 32 => 12,
        Some(gb) if gb <= 64 => 16,
        Some(_) => 24,
        None => 8,
    }
}

fn dstorage_workers_for(ram_gib: Option<u64>, parallelism: usize) -> usize {
    default_worker_count(parallelism).max(1).min(memory_cap(ram_gib))
}

/// How many workers run the submitted requests (`LARP_DSTORAGE_WORKERS`).
///
/// `auto`: [`shared_workers`] of the processors; a positive integer, 1 to 64
/// (as many as asked); unset, or anything else: `default_worker_count` capped
/// by installed RAM tiers ([`memory_cap`]). Read once, when the scheduler first starts.
fn workers() -> usize {
    static WORKERS: OnceLock<usize> = OnceLock::new();
    *WORKERS.get_or_init(|| {
        let all = std::thread::available_parallelism().map_or(4, |n| n.get());
        let asked = std::env::var("LARP_DSTORAGE_WORKERS")
            .or_else(|_| std::env::var("DARNER_DSTORAGE_WORKERS"))
            .ok();
        let ram_gib = total_ram_gib();
        let workers = match asked.as_deref().map(str::trim) {
            Some("auto") => shared_workers(all),
            Some(value) if value.parse::<i64>().is_ok_and(|n| n > 0) => workers_from(Some(value), all),
            _ => dstorage_workers_for(ram_gib, all),
        };
        tracing::info!(
            workers,
            all,
            ram_gib,
            asked = asked.as_deref(),
            "dstorage: workers (LARP_DSTORAGE_WORKERS; auto: a quarter of the processors)"
        );
        workers
    })
}

/// Default worker count when `LARP_DSTORAGE_WORKERS` is unset (PR #526):
/// reserves 2 logical cores for frame/render threads on 6+ thread CPUs.
fn default_worker_count(parallelism: usize) -> usize {
    if parallelism >= 6 {
        (parallelism - 2).max(2)
    } else {
        parallelism
    }
}

/// [`workers`] from the switch's value and the processor count.
fn workers_from(value: Option<&str>, all: usize) -> usize {
    match value.map(str::trim) {
        Some("auto") => shared_workers(all),
        Some(value) => match value.parse::<i64>() {
            Ok(n) if n > 0 => n.min(64) as usize,
            _ => default_worker_count(all),
        },
        None => default_worker_count(all),
    }
}

/// The priority each worker thread takes on startup
/// (`LARP_DSTORAGE_PRIORITY`): the Win32 `THREAD_PRIORITY` value, clamped
/// to -2..=2 (below normal, below normal, normal, above normal, highest).
/// Unset: 0, normal priority. Read once, when the scheduler first starts.
fn priority() -> i32 {
    static PRIORITY: OnceLock<i32> = OnceLock::new();
    *PRIORITY.get_or_init(|| {
        let asked = std::env::var("LARP_DSTORAGE_PRIORITY").ok();
        let priority = priority_from(asked.as_deref());
        tracing::info!(
            priority,
            asked = asked.as_deref(),
            "dstorage: worker priority (LARP_DSTORAGE_PRIORITY)"
        );
        priority
    })
}

/// [`priority`] from the switch's value: unset or not a number is normal
/// priority, and anything else is clamped to -2..=2.
fn priority_from(value: Option<&str>) -> i32 {
    value
        .and_then(|v| v.trim().parse::<i32>().ok())
        .unwrap_or(0)
        .clamp(-2, 2)
}

/// The scheduler, with its workers started on first use; `None` if not
/// even one worker could start.
fn scheduler() -> Option<&'static Scheduler> {
    static SCHEDULER: OnceLock<Option<Scheduler>> = OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let scheduler = SCHEDULER
        .get_or_init(|| {
            let destinations = Arc::new(Mutex::new(destinations::Destinations::default()));
            Some(Scheduler {
                lanes: Mutex::new(Lanes {
                    lanes: HashMap::new(),
                    destinations: Arc::clone(&destinations),
                    next_id: 0,
                    next_seq: 0,
                    staged: 0,
                    staging: staging_override().unwrap_or(STAGING),
                    starved: false,
                    blocked: None,
                    clock: [0; PRIORITY_CLASSES],
                    now: 0,
                    lane_now: [0; PRIORITY_CLASSES],
                    pending: 0,
                    finished_waiters: 0,
                }),
                destinations,
                work: Condvar::new(),
                finished: Condvar::new(),
            })
        })
        .as_ref()?;
    STARTED.call_once(|| {
        let workers = workers();
        let priority = priority();
        let started = (0..workers)
            .filter(|i| {
                std::thread::Builder::new()
                    .name(format!("dstorage {i}"))
                    .spawn(move || {
                        // Set before any work: the worker takes the priority
                        // the switch names for the whole of its life.
                        #[cfg(windows)]
                        if priority != 0 {
                            use windows_sys::Win32::System::Threading::{
                                GetCurrentThread, SetThreadPriority,
                            };
                            // SAFETY: this thread's own pseudo-handle.
                            unsafe { SetThreadPriority(GetCurrentThread(), priority) };
                        }
                        #[cfg(not(windows))]
                        let _ = priority;
                        work(scheduler)
                    })
                    .is_ok()
            })
            .count();
        tracing::debug!(workers = started, priority, "dstorage: workers started");
        #[cfg(feature = "diagnostics")]
        larp_gpu::on_report(stats::report);
    });
    Some(scheduler)
}

/// The address ranges queued or running reads write, locked.
fn ranges(
    destinations: &Mutex<destinations::Destinations>,
) -> MutexGuard<'_, destinations::Destinations> {
    destinations.lock().unwrap_or_else(|e| e.into_inner())
}

/// The range a command names, if it is a read by address.
fn command_destination(command: &Command) -> Option<(usize, usize)> {
    match command {
        Command::Read(r, _) => r.address_destination(),
        Command::Status(_) => None,
    }
}

impl Scheduler {
    fn lock(&self) -> MutexGuard<'_, Lanes> {
        self.lanes.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Keeps BCPack requests' decoded bytes in `dir` (a folder of the cache)
/// across runs ([`store`]).
pub fn use_cache(dir: std::path::PathBuf) {
    store::open(dir);
}

/// Requests waiting for a worker and running, over every queue.
#[cfg(feature = "diagnostics")]
fn depth_now() -> (usize, usize) {
    let Some(scheduler) = scheduler() else {
        return (0, 0);
    };
    let lanes = scheduler.lock();
    lanes
        .lanes
        .values()
        .fold((0, 0), |(w, r), l| (w + l.reads.len(), r + l.running.len()))
}

/// A worker: runs the next read of the most deserving queue.
fn work(scheduler: &'static Scheduler) {
    let mut lanes = scheduler.lock();
    loop {
        let Some(mut job) = lanes.start() else {
            lanes = scheduler.work.wait(lanes).unwrap_or_else(|e| e.into_inner());
            continue;
        };
        drop(lanes);
        stats::started(job.queued);
        let result = execute(&job.request, job.into.as_ref());
        if matches!(job.into, Some(Destination::Buffer(_))) && job.staging > 0 {
            let mut lanes = scheduler.lock();
            lanes.release_staging(&mut job);
            if std::mem::take(&mut lanes.starved) {
                scheduler.work.notify_all();
            }
        }
        // A read into a mip handle's transient buffer: its bytes are in
        // (or failed), and the buffer it completes is detiled and its copy
        // queued here, before the status entry after it is written
        // (`Lanes::finish`): a view the title writes after the status never
        // names a level whose copy is not queued. Its hold on the buffer's
        // memory goes with it.
        if let Some(into) = job.into.take() {
            larp_gpu::mips::landed(into, result.is_ok());
        }
        stats::finished(&job.request, *result.as_ref().unwrap_or(&Served::Failed));
        lanes = scheduler.lock();
        lanes.finish(&job, result.map(drop));
        if std::mem::take(&mut lanes.starved) {
            scheduler.work.notify_all();
        }
        // A full queue's enqueue or a `close` waits for a finish: woken only
        // when there is one, not on every request done.
        if lanes.finished_waiters > 0 {
            scheduler.finished.notify_all();
        }
    }
}

impl Lanes {
    /// Starts the next read of the class with the least virtual time, from
    /// its lane that has started the fewest bytes, if the staging buffer
    /// has room for it (or nothing else holds any). If the winning lane's
    /// front request exceeds remaining staging, allows up to `MAX_HOL_BYPASS`
    /// smaller front requests from other lanes to bypass, then pauses bypasses
    /// until in-flight staging drains enough for the blocked winner (or
    /// `staged == 0` for oversized requests).
    fn start(&mut self) -> Option<Job> {
        if let Some(blocked) = self.blocked {
            let still_front = self
                .lanes
                .get(&blocked.lane)
                .and_then(|l| l.reads.front())
                .is_some_and(|(seq, ..)| *seq == blocked.seq);
            if !still_front {
                self.blocked = None;
            }
        }

        let clock = self.clock;
        let staged = self.staged;
        let staging = self.staging;
        let key = |l: &Lane, seq: u64| (clock[l.class], l.class, l.clock, seq);
        let fits = |bytes: u64| staged == 0 || staged.saturating_add(bytes) <= staging;

        let (_, winner_id, winner_seq, winner_staging) = self
            .lanes
            .iter()
            .filter_map(|(&id, l)| {
                let (seq, req, _, _) = l.reads.front()?;
                Some((key(l, *seq), id, *seq, staging_bytes(req)))
            })
            .min_by_key(|&(k, _, _, _)| k)?;

        let id = if fits(winner_staging) {
            if self.blocked.is_some_and(|b| b.seq == winner_seq) {
                self.blocked = None;
            }
            winner_id
        } else {
            // Preserve accumulated bypasses if another blocked leader takes
            // over while `staged > 0` so alternating leaders cannot starve.
            let bypasses = self.blocked.map_or(0, |b| b.bypasses);
            if self.blocked.is_none_or(|b| b.seq != winner_seq) {
                self.blocked = Some(BlockedWinner {
                    lane: winner_id,
                    seq: winner_seq,
                    bypasses,
                });
            }
            if bypasses >= MAX_HOL_BYPASS {
                self.starved = true;
                stats::refused();
                return None;
            }
            let Some(bypass_id) = self
                .lanes
                .iter()
                .filter_map(|(&id, l)| {
                    let (seq, req, _, _) = l.reads.front()?;
                    fits(staging_bytes(req)).then_some((key(l, *seq), id))
                })
                .min_by_key(|&(k, _)| k)
                .map(|(_, id)| id)
            else {
                self.starved = true;
                stats::refused();
                return None;
            };
            if let Some(blocked) = &mut self.blocked {
                blocked.bypasses += 1;
            }
            bypass_id
        };
        let lane = self.lanes.get_mut(&id)?;
        let class = lane.class;
        let (seq, request, queued, into) = lane.reads.pop_front()?;
        let staging = staging_bytes(&request);
        lane.running.insert(seq, request.address_destination());
        self.staged += staging;
        let size = u64::from(request.destination_size.max(request.source_size)).max(1);
        self.now = self.clock[class];
        self.clock[class] += size * COST[class];
        self.lane_now[class] = lane.clock;
        lane.clock += size;
        Some(Job {
            lane: id,
            seq,
            request,
            into,
            staging,
            queued,
        })
    }

    fn release_staging(&mut self, job: &mut Job) {
        self.staged -= std::mem::take(&mut job.staging);
    }

    fn finish(&mut self, job: &Job, result: Result<(), HRESULT>) {
        self.staged -= job.staging;
        // The read is done: it counts as waiting or running no more.
        self.pending = self.pending.saturating_sub(1);
        if let Some(lane) = self.lanes.get_mut(&job.lane) {
            if let Some(dest) = lane.running.remove(&job.seq) {
                ranges(&self.destinations).remove(dest);
            }
            lane.unsubmitted.in_flight.fetch_sub(1, Ordering::Relaxed);
            if let Err(hr) = result {
                lane.failures.insert(job.seq, hr);
            }
            lane.flush();
        }
    }

    /// Moves a queue's commands, drained by the caller, to the workers;
    /// `early` when the title has not asked for it ([`queue`]). Returns how
    /// many of them were reads (and any unrun commands if closed/gone),
    /// so `mips::landed(false)` can run outside the scheduler lock.
    ///
    /// `commands` comes from [`take_commands`] before the caller took this
    /// lock (the lock order on [`Unsubmitted`]); a lane that has closed drops
    /// them here, which releases their arrays and files.
    fn submit(&mut self, id: u64, commands: &mut Vec<Command>, early: bool) -> usize {
        if self.lanes.get(&id).is_none_or(|l| l.closed) {
            // Gone (`close` removed it) or closed: the batch never runs. Its
            // ranges were indexed at enqueue, so unindex them here; caller
            // drops unrun commands (`mips::landed(false)`).
            let mut ranges = ranges(&self.destinations);
            for command in commands.iter() {
                ranges.remove(command_destination(command));
            }
            return 0;
        }
        // A class that had nothing waiting starts from now, not from the
        // credit it left behind (looked at before the lane is borrowed).
        let class = self.lanes[&id].class;
        if !self
            .lanes
            .values()
            .any(|l| l.class == class && !l.reads.is_empty())
        {
            self.clock[class] = self.clock[class].max(self.now);
        }
        let Some(lane) = self.lanes.get_mut(&id) else {
            return 0;
        };
        if lane.reads.is_empty() {
            lane.clock = lane.clock.max(self.lane_now[class]);
        }
        let _ = early;
        let held = commands.len();
        let mut reads = 0;
        let now = Stamp::now();
        for command in commands.drain(..) {
            let seq = self.next_seq;
            self.next_seq += 1;
            match command {
                Command::Read(request, into) => {
                    lane.reads.push_back((seq, request, now, into));
                    reads += 1;
                }
                Command::Status(mut status) => {
                    status.submitted = now;
                    lane.statuses.push_back((seq, status));
                }
            }
        }
        // The commands are the lane's submitted entries now (each gives its
        // count back as it finishes, is reported written, or is cleared by a
        // close).
        lane.unsubmitted
            .in_flight
            .fetch_add(held, Ordering::Relaxed);
        self.pending += reads;
        lane.flush();
        stats::depth(self.lanes.values().map(|l| l.reads.len()).sum());
        reads
    }

    /// Ends a queue's hold on what it had not started: nothing enqueued
    /// runs, and the counts it held go back (the reads running are counted
    /// until they finish, [`Lanes::finish`]).
    ///
    /// Returns the queue's commands, to be dropped after the scheduler's
    /// lock is let go: dropping them takes the commands lock, which must
    /// never be taken here (the lock order on [`Unsubmitted`]).
    fn closed(&mut self, id: u64) -> Option<(Arc<Unsubmitted>, Vec<Destination>)> {
        let lane = self.lanes.get_mut(&id)?;
        lane.closed = true;
        // Nothing more is enqueued from here on.
        lane.unsubmitted.closed.store(true, Ordering::Release);
        let cleared = lane.reads.len();
        let mut dropped = Vec::new();
        let mut ranges = ranges(&self.destinations);
        for (_, r, _, into) in lane.reads.drain(..) {
            ranges.remove(r.address_destination());
            if let Some(into) = into {
                dropped.push(into);
            }
        }
        drop(ranges);
        lane.statuses.clear(); // releases their arrays (atomic counts, no lock)
        // The reads running are the only entries left in flight; each gives
        // its count back as it finishes.
        lane.unsubmitted
            .in_flight
            .store(lane.running.len(), Ordering::Relaxed);
        self.pending = self.pending.saturating_sub(cleared);
        Some((Arc::clone(&lane.unsubmitted), dropped))
    }
}

impl Lane {
    fn new(priority: i8, capacity: u16) -> Lane {
        Lane {
            class: priority.clamp(-1, 2).wrapping_add(1) as usize,
            capacity: usize::from(capacity),
            clock: 0,
            unsubmitted: Arc::new(Unsubmitted::new(usize::from(capacity))),
            reads: VecDeque::new(),
            statuses: VecDeque::new(),
            running: BTreeMap::new(),
            failures: BTreeMap::new(),
            closed: false,
        }
    }

    /// Writes the status entries whose earlier reads have all finished.
    fn flush(&mut self) {
        while let Some(&(seq, _)) = self.statuses.front() {
            let waiting = self.reads.front().map(|r| r.0);
            if waiting.into_iter().chain(self.running.first_key_value().map(|r| *r.0)).any(|s| s < seq) {
                return;
            }
            let Some((_, status)) = self.statuses.pop_front() else {
                return;
            };
            self.unsubmitted.in_flight.fetch_sub(1, Ordering::Relaxed);
            let later = self.failures.split_off(&seq);
            let first = std::mem::replace(&mut self.failures, later)
                .into_values()
                .next();
            status
                .entry()
                .store(first.unwrap_or(S_OK), Ordering::Release);
            stats::status_written(status.submitted);
        }
    }
}

/// Staging bytes a request holds while it runs: what it buffers between
/// the file and the destination. Plain file reads have a bounce buffer too;
/// zlib before BCPack also holds the inflated source alongside the input.
fn staging_bytes(request: &Request) -> u64 {
    let file = request.options & MEMORY_SOURCE == 0;
    let two_stages = request.options & ZLIB != 0 && request.options & BCPACK != 0;
    u64::from(file) * u64::from(request.source_size)
        + u64::from(two_stages) * u64::from(request.intermediate_size)
}

/// Notifies `larp_gpu::mips` that an unrun read's transient mip buffer failed
/// so its buffer and open mip-change counter are released. Must be called
/// without holding the scheduler lock.
fn drop_unrun(command: Command) {
    if let Command::Read(_, Some(into)) = command {
        larp_gpu::mips::landed(into, false);
    }
}

fn drop_unrun_batch(commands: &mut Vec<Command>) {
    for command in commands.drain(..) {
        drop_unrun(command);
    }
}

/// Ends a queue: what was not started is dropped, and this waits for the
/// reads already running (they write title memory).
///
/// Takes `scheduler.lanes` only, never the commands lock: the commands the
/// queue still held are drained after the lock is let go (the lock order on
/// [`Unsubmitted`]).
fn close_lane(id: u64) {
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let Some((shared, mut dropped)) = lanes.closed(id) else {
        return;
    };
    drop(lanes);
    // Its commands are no longer the title's: the list is drained with the
    // scheduler's lock let go (the lock order on `Unsubmitted`). The reads
    // among them were indexed as they were enqueued, so their ranges are
    // unindexed now, before they are dropped (a status releases its array).
    let mut commands = take_commands(&shared);
    {
        let mut ranges = ranges(&scheduler.destinations);
        for command in &commands {
            if let Command::Read(r, _) = command {
                ranges.remove(r.address_destination());
            }
        }
    }
    drop_unrun_batch(&mut commands);
    for into in dropped.drain(..) {
        larp_gpu::mips::landed(into, false);
    }
    let mut lanes = scheduler.lock();
    while lanes.lanes.get(&id).is_some_and(|l| !l.running.is_empty()) {
        lanes.finished_waiters += 1;
        lanes = scheduler
            .finished
            .wait(lanes)
            .unwrap_or_else(|e| e.into_inner());
        lanes.finished_waiters -= 1;
    }
    lanes.lanes.remove(&id);
    // Anything waiting for room or for the reads that ran on this queue
    // re-checks and finds it gone (`finished_waiters` is exact under this
    // lock: each waiter counts itself while holding it).
    if lanes.finished_waiters > 0 {
        scheduler.finished.notify_all();
    }
}

/// A read request as the title builds it, 0x48 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
struct Request {
    options: u64,
    /// An address, or with `PAGE_DESTINATION` an array of 64 KiB page
    /// numbers (such a request fails, [`execute`]).
    destination: *mut c_void,
    /// With `PAGE_DESTINATION`, the low 16 bits are where in the first page
    /// the destination starts.
    _page_offset: u64,
    destination_size: u32,
    /// Our file object, or with `MEMORY_SOURCE` an address.
    source: *const c_void,
    offset: u64,
    source_size: u32,
    /// Compressed size between two decompression stages; unused here.
    intermediate_size: u32,
    /// Matched by cancellation; the title leaves it 0.
    tag: u64,
    name: *const c_char,
}

impl Request {
    /// The range of title memory the read writes, if it names it by address
    /// (not with `PAGE_DESTINATION`).
    fn address_destination(&self) -> Option<(usize, usize)> {
        (self.options & PAGE_DESTINATION == 0).then_some((self.destination as usize, self.destination_size as usize))
    }
}

/// Whether a read the layer serves, enqueued and not finished or dropped,
/// writes title memory in `[at, at + len)` by address: the streaming
/// allocator's question before it hands a released block out again
/// (`larp_gpu::pager` `install`).
pub fn destination_in_flight(at: usize, len: usize) -> bool {
    let Some(scheduler) = scheduler() else {
        return false;
    };
    ranges(&scheduler.destinations).meets(at, len)
}

// Request options.
/// Inflate zlib (RFC 1950) data.
const ZLIB: u64 = 1;
/// Bits 1-4: decode BCPack data of this BC format number (0: none).
const BCPACK: u64 = 0xf << 1;
/// The destination is physical pages: the title's streaming pager's pool
/// named its pages so, and it does not run (`larp_gpu::pager`), so every
/// read names its destination by address. A request with it fails, said
/// once ([`execute`]).
const PAGE_DESTINATION: u64 = 1 << 21;
const MEMORY_SOURCE: u64 = 1 << 22;
// Bits 5-20 select a further transform, bit 23 a source in physical pages;
// The title's packages need neither, so requests with them fail.

enum Command {
    /// A read, with where its address destination lies, asked at its
    /// enqueue (`larp_gpu::mips::destination`; none for page
    /// destinations): from then on the request names that memory, and one
    /// in a mip handle's transient buffer holds the buffer's memory until
    /// the request has run (`larp_gpu::mips::landed`) or is dropped
    /// unrun (a queue closed).
    Read(Request, Option<Destination>),
    Status(Status),
}


/// A status entry to write, holding a reference on its array.
struct Status {
    array: Array,
    index: u32,
    /// When the title submitted it.
    submitted: Stamp,
}

impl Drop for Status {
    fn drop(&mut self) {
        release(self.array);
    }
}

impl Status {
    fn entry(&self) -> &AtomicI32 {
        // SAFETY: we hold a reference; the index was checked when enqueued.
        &unsafe { &*self.array }.state.entries[self.index as usize]
    }
}

extern "system" fn enqueue_request(this: QueueRef, request: *const Request) {
    // SAFETY: the title passes its request (null tolerated).
    let Some(&request) = (unsafe { request.as_ref() }) else {
        return;
    };
    let into = request
        .address_destination()
        .map(|(at, len)| larp_gpu::mips::destination(at, len));
    queue(this, Command::Read(request, into));
}

extern "system" fn enqueue_status(this: QueueRef, array: Array, index: u32) {
    // SAFETY: the title passes an array we created (null tolerated).
    let Some(entries) = (unsafe { array.as_ref() }).map(|a| &a.state.entries) else {
        return;
    };
    let Some(entry) = entries.get(index as usize) else {
        tracing::warn!(index, "dstorage: status entry out of range");
        return;
    };
    entry.store(E_PENDING, Ordering::Release);
    add_ref_instance(array);
    queue(
        this,
        Command::Status(Status {
            array,
            index,
            submitted: Stamp::now(),
        }),
    );
}

/// Adds a command to the queue; blocks while the queue is full. A queue's
/// requests start at the title's Submit and not before.
///
/// The title fills a batch of up to 4,095 requests into a queue of 4,159
/// (`g_xmem_stream_batch_request_limit` 4095, set by sub_1428CB7D0; the
/// queue line in the log says its capacity) and only at its own Submit
/// (`xmem_pager_submit_vfn` 0x1400E88F0) makes their destinations: first
/// `xmem_pager_flush` 0x140F2C470 maps the batch's pages in its CPU window
/// (`XMemMapPhysicalPagesScatter`) and its GPU window (the page-mapping
/// copies) and writes each mapped page's physical frame into
/// `g_xmem_pager_page_frames` (`xmem_pager_set_page_frame` 0x1455AA6A0,
/// called only there), the array a page-destination request names; then
/// it enqueues the status entry and submits. A request started before
/// that reads the page array of the last mapping of those pages (no code
/// clears an entry when a page is unmapped: `xmem_pager_take_page_frame`
/// 0x14221BA60 leaves it) or zeros (`filled`), and an address destination
/// in the CPU window is written before its pages are mapped there: the
/// bytes go to the pages of the range's previous owner, and the pages the
/// title's resource gets keep what they held. The title sees the request
/// complete all the same and places the resource.
///
/// A queue submits on its own only when it is full and the title could
/// otherwise wait for room forever (never with the title's batches, which
/// fit).
fn queue(this: QueueRef, command: Command) {
    // SAFETY: a queue we created and the title still holds.
    let queue = &unsafe { &*this }.state;
    let id = queue.id;
    let shared = &queue.commands;
    let dest = command_destination(&command);
    // The streaming pager must not hand this range out again before the read
    // lands, and it asks as soon as the title enqueues it: index it first
    // (under `destinations` alone, never `lanes`: the enqueue need not wait
    // for the workers). Indexing before the push is what keeps a submit that
    // drains in between honest: it can only unindex a range that is there.
    let Some(scheduler) = scheduler() else {
        drop_unrun(command);
        return;
    };
    if let Some(dest) = dest {
        ranges(&scheduler.destinations).add(Some(dest));
    }
    let enqueued = match try_enqueue(shared, command) {
        Room::Open => true,
        Room::Closed(command) => {
            drop_unrun(command);
            false
        }
        Room::Full(command) => match wait_for_room(scheduler, id, shared, command) {
            Ok(()) => true,
            Err(command) => {
                drop_unrun(command);
                false
            }
        },
    };
    if !enqueued {
        // Nothing will run it, so nothing will land: not in flight.
        if let Some(dest) = dest {
            ranges(&scheduler.destinations).remove(Some(dest));
        }
    }
}

/// The slow path of [`queue`]: waits for the queue to have room, submitting
/// itself when nothing but its own unsubmitted commands fill it (they are
/// what could free one). `Ok(())`: the command is enqueued; `Err(command)`:
/// the queue closed.
///
/// Neither lock is held while the other is taken (the lock order on
/// [`Unsubmitted`]), and the decision to wait is made under the same lock as
/// the wait: a finish cannot slip between the two and its notify be lost.
fn wait_for_room(
    scheduler: &'static Scheduler,
    id: u64,
    shared: &Unsubmitted,
    mut command: Command,
) -> Result<(), Command> {
    loop {
        let drain = {
            let mut lanes = scheduler.lock();
            let Some(lane) = lanes.lanes.get(&id).filter(|l| !l.closed) else {
                return Err(command); // closed: dropped (a status releases its array)
            };
            // Read without the commands lock: `queued` is the list's length
            // and `in_flight` its submitted entries.
            let queued = lane.unsubmitted.queued.load(Ordering::Relaxed);
            let in_flight = lane.unsubmitted.in_flight.load(Ordering::Relaxed);
            // The console's one free slot, as the fast path checks it.
            let has_room = in_flight + queued + 1 < lane.capacity.max(2);
            if !has_room {
                if queued > 0 && lane.reads.is_empty() && lane.running.is_empty() {
                    true // only its own unsubmitted commands: it submits them
                } else {
                    lanes.finished_waiters += 1;
                    lanes = scheduler
                        .finished
                        .wait(lanes)
                        .unwrap_or_else(|e| e.into_inner());
                    lanes.finished_waiters -= 1;
                    continue;
                }
            } else {
                false
            }
        };
        if drain {
            // Drained before the scheduler's lock is taken next, never while
            // it is held (the lock order on [`Unsubmitted`]).
            let mut commands = take_commands(shared);
            if !commands.is_empty() {
                tracing::warn!(
                    queue = id,
                    commands = commands.len(),
                    "dstorage: a queue full of commands that are not submitted submits itself"
                );
                let reads = {
                    let mut lanes = scheduler.lock();
                    lanes.submit(id, &mut commands, true)
                };
                drop_unrun_batch(&mut commands);
                recycle_commands(shared, commands);
                wake_workers(scheduler, reads);
            }
            continue;
        }
        // Room, as of the check above: the fast path first.
        match try_enqueue(shared, command) {
            Room::Open => return Ok(()),
            Room::Closed(command) => return Err(command),
            Room::Full(returned) => command = returned,
        }
    }
}

extern "system" fn submit(this: QueueRef) {
    let _zone = larp_tracy::zone!("dstorage: the title submits");
    // SAFETY: as above.
    let queue = &unsafe { &*this }.state;
    let id = queue.id;
    // Drained before the scheduler's lock is taken, never while it is held
    // (the lock order on `Unsubmitted`).
    let mut commands = take_commands(&queue.commands);
    let Some(scheduler) = scheduler() else {
        drop_unrun_batch(&mut commands);
        return;
    };
    tracing::trace!(commands = commands.len(), "dstorage: submit");
    let reads = {
        let mut lanes = scheduler.lock();
        lanes.submit(id, &mut commands, false)
    };
    drop_unrun_batch(&mut commands);
    recycle_commands(&queue.commands, commands);
    wake_workers(scheduler, reads);
}

/// Ends the queue whatever its reference count: what was not started never
/// completes, and this returns once the reads already running have
/// finished. The title calls this, not `Release`.
extern "system" fn close(this: QueueRef) {
    // SAFETY: as above.
    close_lane(unsafe { &*this }.state.id);
}

/// Says why a request failed; its result.
fn fail(request: &Request, hr: HRESULT, why: &str) -> HRESULT {
    tracing::warn!(
        options = format_args!("{:#x}", request.options),
        offset = request.offset,
        source_size = request.source_size,
        destination_size = request.destination_size,
        intermediate_size = request.intermediate_size,
        tag = request.tag,
        name = text(request.name),
        hr = format_args!("{:#010x}", hr as u32),
        "dstorage: request failed: {why}"
    );
    hr
}

/// Reads, inflates and/or unpacks, and writes one request; how it was
/// served.
fn execute(request: &Request, into: Option<&Destination>) -> Result<Served, HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: request", "{} B", request.destination_size);
    let options = request.options;
    let fail = |hr: HRESULT, why: &str| fail(request, hr, why);
    if options & PAGE_DESTINATION != 0 {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                options = format_args!("{options:#x}"),
                destination_size = request.destination_size,
                name = text(request.name),
                "dstorage: requests that name their destination by physical pages are not supported: they fail \
                 with their destinations unwritten"
            );
        });
        return Err(E_NOTIMPL);
    }
    if options & !(ZLIB | BCPACK | MEMORY_SOURCE) != 0 {
        return Err(fail(E_NOTIMPL, "unsupported options"));
    }
    if request.source.is_null() || request.destination.is_null() {
        return Err(fail(E_INVALIDARG, "no source or destination"));
    }
    let bc = ((options & BCPACK) >> 1) as u8;
    let size = request.destination_size as usize;
    if options & (ZLIB | BCPACK) == 0 {
        if request.source_size > request.destination_size {
            return Err(fail(E_INVALIDARG, "source larger than destination"));
        }
        let size = request.source_size as usize;
        if !matches!(into, Some(Destination::Title | Destination::Buffer(_))) {
            return Err(fail(E_INVALIDARG, "copying"));
        }
        // A file read into a title address is the kernel's write, and the
        // kernel does not fault into the GPU side's guard: a block guarded
        // again between `kernel_write_begins` and the read (the guard over all
        // the views of a page protects other views from other threads) made
        // the read fail with ERROR_INVALID_USER_BUFFER, and the title stops
        // at the failed request (runs amd-C and amd-C2, seconds after the
        // world's first frame). It is read beside and copied in: our copy
        // faults into the guard like the title's own writes.
        // Opening title pages before file I/O leaves them exposed throughout
        // the disk wait, and reports a write even if no bytes could be read.
        // The file is read into a spare buffer of ours, never into the title's
        // pages: `into_destination` copies it in when the pages are opened.
        let bytes = if options & MEMORY_SOURCE == 0 {
            Some(read_file(request, size).map_err(|hr| fail(hr, "reading the plain source"))?)
        } else {
            None
        };
        return stats::timed(Phase::Write, || {
            into_destination(request, into, size, |out| {
                if let Some(data) = &bytes { out.copy_from_slice(data); }
                else { read_into(request, out)?; }
                Ok(size)
            })
        })
        .map(|()| Served::Plain)
        .map_err(|hr| fail(hr, "copying"));
    }
    let tables = if bc != 0 { Some(bcpack_tables()?) } else { None };
    // The store: a BCPack request from a file it holds is written from
    // there, through the same destination path as a decode.
    let wanted = store::wanted(request, file_id(request));
    let stored = wanted.as_ref().and_then(|w| stats::timed(Phase::Store, || w.get()));
    if let (Some(wanted), Some(stored)) = (&wanted, stored) {
        let bytes = stored.bytes();
        if store::check() {
            let mut decoded = Scratch::zeroed(size);
            let n = unpacked_source(request, bc)
                .and_then(|source| unpack(request, bc, tables, &source, &mut decoded))
                .ok();
            wanted.checked(request, bytes, n.map(|n| &decoded[..n]));
        }
        let n = bytes.len().min(size);
        stats::timed(Phase::Write, || {
            into_destination(request, into, size, |out| {
                out[..n].copy_from_slice(&bytes[..n]);
                Ok(n)
            })
        })?;
        return Ok(Served::Stored);
    }
    let source = unpacked_source(request, bc)?;
    let mut kept = None;
    stats::timed(Phase::Write, || {
        into_destination(request, into, size, |out| {
            let n = unpack(request, bc, tables, &source, out)?;
            if let Some(wanted) = &wanted {
                kept = stats::timed(Phase::Store, || wanted.keep(&out[..n]));
            }
            Ok(n)
        })
    })?;
    if let (Some(wanted), Some(kept)) = (wanted, kept) {
        wanted.put(kept);
    }
    tracing::trace!(
        options = format_args!("{options:#x}"),
        offset = request.offset,
        size,
        "dstorage: request done"
    );
    Ok(Served::Decoded)
}

/// The store's name for a request's file (none for a memory source).
fn file_id(request: &Request) -> Option<&store::FileId> {
    if request.options & MEMORY_SOURCE != 0 {
        return None;
    }
    // SAFETY: a file object we created; the title keeps it open until the
    // request completes.
    unsafe { &*request.source.cast::<Instance<File>>() }
        .state
        .id
        .as_ref()
}

/// A compressed request's source as the last stage takes it: read, and
/// with zlib before BCPack (the console's order) inflated.
fn unpacked_source(request: &Request, bc: u8) -> Result<Held, HRESULT> {
    let source = read_source(request).map_err(|hr| fail(request, hr, "reading the source"))?;
    if bc != 0 && request.options & ZLIB != 0 {
        let mut packed = Scratch::dirty(request.intermediate_size as usize);
        let n = inflate(&source, &mut packed).map_err(|hr| fail(request, hr, "zlib"))?;
        packed.truncate(n);
        return Ok(Held::Scratch(packed));
    }
    Ok(source)
}

/// The last stage into `out` (the destination's size): BCPack with
/// `tables`, else zlib. Returns the bytes it produced.
fn unpack(request: &Request, bc: u8, tables: Option<&Tables>, source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    match tables {
        Some(tables) => stats::timed(Phase::Unpack, || bcpack::decode(bc, source, out, tables))
            .map(|()| out.len())
            .map_err(|e| fail(request, INVALID_DATA, &e.to_string())),
        None => {
            let n = inflate(source, out).map_err(|hr| fail(request, hr, "zlib"))?;
            crate::exitgame::patch_inflated(&mut out[..n]);
            Ok(n)
        }
    }
}

/// Inflates a zlib stream into `out`, returning the bytes written. A stream
/// that ends short of `out` passes: the title's chunks fill it exactly, and
/// nothing says that is required.
fn inflate(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: inflate");
    stats::timed(Phase::Inflate, || inflate_into(source, out))
}

fn inflate_into(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    thread_local! {
        static INFLATE: std::cell::RefCell<zlib_rs::Inflate> =
            std::cell::RefCell::new(zlib_rs::Inflate::new(true, 15));
    }
    INFLATE.with_borrow_mut(|state| {
        state.reset(true);
        // `Inflate::decompress` cannot distinguish a valid empty stream from
        // an insufficient buffer when `avail_out == 0`, so use a 1-byte scratch
        // destination and verify `written <= out_len` afterward.
        let out_len = out.len();
        let mut scratch = [0u8; 1];
        let dest = if out_len == 0 { &mut scratch[..] } else { out };
        let (mut in_pos, mut out_pos) = (0usize, 0usize);
        let status = loop {
            match state.decompress(
                &source[in_pos..],
                &mut dest[out_pos..],
                zlib_rs::InflateFlush::NoFlush,
            ) {
                Ok(zlib_rs::Status::StreamEnd) => break Ok(zlib_rs::Status::StreamEnd),
                Ok(zlib_rs::Status::Ok) => {
                    let next_in = state.total_in() as usize;
                    let next_out = state.total_out() as usize;
                    if next_in == in_pos && next_out == out_pos {
                        break Ok(zlib_rs::Status::BufError);
                    }
                    in_pos = next_in;
                    out_pos = next_out;
                }
                other => break other,
            }
        };
        let written = state.total_out() as usize;
        match status {
            Ok(zlib_rs::Status::StreamEnd) if written <= out_len => Ok(written),
            other => {
                tracing::debug!(?other, "dstorage: zlib stream");
                Err(INVALID_DATA)
            }
        }
    })
}

/// The BCPack format's constant tables, parsed once for the process. If
/// they do not parse every BCPack request fails: one warning, then debug.
fn bcpack_tables() -> Result<&'static Tables, HRESULT> {
    static TABLES: OnceLock<Result<Tables, String>> = OnceLock::new();
    static WARNED: AtomicBool = AtomicBool::new(false);
    match TABLES.get_or_init(load_bcpack_tables) {
        Ok(tables) => Ok(tables),
        Err(why) if !WARNED.swap(true, Ordering::Relaxed) => {
            tracing::warn!("dstorage: BCPack requests fail: {why}");
            Err(E_NOTIMPL)
        }
        Err(_) => {
            tracing::trace!("dstorage: BCPack request failed: no tables");
            Err(E_NOTIMPL)
        }
    }
}

/// The tables larp ships with.
fn load_bcpack_tables() -> Result<Tables, String> {
    Tables::builtin().map_err(|e| format!("the built-in BCPack tables: {e}"))
}

/// A compressed request's source: borrowed from memory, or read from the
/// file.
fn read_source(request: &Request) -> Result<Held, HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: read the source");
    let size = request.source_size as usize;
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `size` bytes until completion.
        let bytes = unsafe { std::slice::from_raw_parts(request.source.cast(), size) };
        return Ok(Held::Borrowed(bytes));
    }
    Ok(Held::Scratch(read_file(request, size)?))
}

/// A request's source bytes: the title's own memory, or a buffer of ours.
enum Held {
    Borrowed(&'static [u8]),
    Scratch(Scratch),
}

impl std::ops::Deref for Held {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Held::Borrowed(bytes) => bytes,
            Held::Scratch(bytes) => bytes,
        }
    }
}

/// Reads `size` bytes at the request's offset from its file into a buffer of
/// ours: past the file cache with `LARP_DSTORAGE_IO=direct` when a handle
/// for that could be reopened (no copy, [`read_direct_source`]), else
/// through the title's handle into a spare buffer ([`Scratch::dirty`]).
///
/// A direct read that ends short of the request is tried again buffered: an
/// unbuffered read must be whole sectors, so a file that ends inside the
/// last one reports the end even where the bytes are there.
fn read_file(request: &Request, size: usize) -> Result<Scratch, HRESULT> {
    if let Some(file) = source_file(request).and_then(File::direct_handle) {
        match read_direct_source(file, request.offset, size) {
            Ok(Some(scratch)) => return Ok(scratch),
            Ok(None) => {}
            Err(END_OF_FILE) => {}
            Err(hr) => return Err(hr),
        }
    }
    let mut bytes = Scratch::dirty(size);
    read_into(request, &mut bytes)?;
    Ok(bytes)
}

/// The request's file, if it names one.
fn source_file(request: &Request) -> Option<&'static File> {
    if request.source.is_null() || request.options & MEMORY_SOURCE != 0 {
        return None;
    }
    // SAFETY: a file object we created; the title keeps it open until the
    // request completes.
    Some(&unsafe { &*request.source.cast::<Instance<File>>() }.state)
}

/// Reads `size` bytes at `offset` of `file`, past the file cache, into a
/// buffer of ours whose start is 4 KiB-aligned, and returns it named to just
/// those bytes; `None` only when no such buffer could be had, so the caller
/// reads as it otherwise would. A file that ends before the request does
/// fails as [`read_into`] does (`END_OF_FILE`).
///
/// `FILE_FLAG_NO_BUFFERING` reads need offsets, sizes and addresses that are
/// multiples of the disk's sector (as [`SECTOR`] covers): what is read is the
/// whole sectors around the request's bytes, and the request's own bytes are
/// a sub-slice of what was read ([`Scratch`]'s `start`/`len`). No copy.
fn read_direct_source(
    file: &std::fs::File,
    offset: u64,
    size: usize,
) -> Result<Option<Scratch>, HRESULT> {
    if size == 0 {
        return Ok(None);
    }
    stats::timed(Phase::Read, || {
        let before = (offset % SECTOR as u64) as usize;
        // One more sector, so an aligned start is always inside the buffer.
        let aligned_len = (before + size).next_multiple_of(SECTOR);
        let mut scratch = Scratch::dirty(aligned_len + SECTOR);
        let pad = scratch.bytes.as_ptr().align_offset(SECTOR);
        if pad + aligned_len > scratch.bytes.len() {
            return Ok(None); // cannot happen (`pad < SECTOR`), but never read out of it
        }
        let (mut done, mut tries) = (0, 0);
        let end = before + size;
        let result = loop {
            if done >= end {
                break Ok(());
            }
            let at = offset - before as u64 + done as u64;
            let want = aligned_len - done;
            let error = match read_overlapped(
                file,
                &mut scratch.bytes[pad + done..pad + aligned_len],
                at,
            ) {
                Ok(0) => break Err(END_OF_FILE),
                Ok(n) => {
                    done += n;
                    // An unbuffered read completes whole unless the file
                    // ends: a short one is the end, and reading on from a
                    // size that is not the sector's would be refused anyway.
                    if done < end && n < want {
                        break Err(END_OF_FILE);
                    }
                    continue;
                }
                Err(error) => error,
            };
            // As [`read_into`]: the host can refuse a read for a moment.
            tracing::warn!(
                %error,
                offset,
                size,
                done,
                tries,
                "dstorage: a direct read of the file failed"
            );
            if tries == READ_RETRIES {
                break Err(from_win32(&error));
            }
            std::thread::sleep(std::time::Duration::from_millis(1 << tries));
            tries += 1;
        };
        result?;
        scratch.start = pad + before;
        scratch.len = size;
        Ok(Some(scratch))
    })
}

/// Buffers a worker keeps between requests (`LARP_DSTORAGE_BUFFERS`, on
/// unless `0`). A zeroed allocation per read costs a page fault per page; a
/// few kept buffers do not, and the title's streaming is bursts of the same
/// sizes. Per thread, at most `SPARE_COUNT` buffers of at most `SPARE_MAX`
/// bytes; larger reads allocate as before and keep nothing (the budget is
/// below).
///
/// `bytes` is the whole buffer as the spare ones keep it: initialized and
/// zeroed up to its length, the high-water mark of what the requests that had
/// it asked for. A request uses `bytes[start..start + len]` of it
/// ([`Scratch::zeroed`], [`Scratch::dirty`]), so a buffer taken again is
/// neither zeroed nor cut short; only a request that asks for more than
/// `bytes.len()` extends it.
struct Scratch {
    bytes: Vec<u8>,
    /// Where the request's bytes start in `bytes`.
    start: usize,
    /// How many they are.
    len: usize,
    keep: bool,
}

const SPARE_COUNT: usize = 3;
const SPARE_MAX: usize = 32 << 20;

/// The bytes all workers together keep in spare buffers
/// (`LARP_DSTORAGE_BUFFER_BUDGET`: megabytes, 256 unless set; `0`: no bound).
/// A worker per core keeping three buffers of up to 32 MB is a lot held for
/// the run; reuse past a few hundred megabytes between them saves little, and
/// this names how much may be kept. A buffer that does not fit is freed at
/// the end of its request.
fn spare_budget() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| {
        let mb = std::env::var("LARP_DSTORAGE_BUFFER_BUDGET")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(256);
        tracing::info!(
            mb,
            "dstorage: spare buffers kept by the workers, all together, at most \
             (LARP_DSTORAGE_BUFFER_BUDGET; 0: no bound)"
        );
        mb
    }) << 20
}

/// The bytes of spare buffers the workers keep now.
static KEPT: AtomicU64 = AtomicU64::new(0);

/// Whether `more` bytes fit under `budget` beside `kept` (0: no bound).
fn within(kept: u64, more: u64, budget: u64) -> bool {
    budget == 0 || kept.saturating_add(more) <= budget
}

/// A spare buffer of `capacity` bytes may be kept if that leaves at most
/// `budget` bytes kept in all (0: no bound). True: it is counted as kept and
/// the caller keeps it; [`scratch_left`] is called when it leaves the spares.
fn scratch_keep(capacity: u64, budget: u64) -> bool {
    let mut now = KEPT.load(Ordering::Relaxed);
    loop {
        if !within(now, capacity, budget) {
            return false;
        }
        match KEPT.compare_exchange_weak(now, now + capacity, Ordering::Relaxed, Ordering::Relaxed)
        {
            Ok(_) => return true,
            Err(seen) => now = seen,
        }
    }
}

/// A spare buffer of `capacity` bytes that [`scratch_keep`] counted is not
/// kept any more (taken for a request, or dropped with its thread).
fn scratch_left(capacity: u64) {
    KEPT.fetch_sub(capacity, Ordering::Relaxed);
}

/// A worker's spare buffers; those it still holds when its thread ends are
/// let go of in the count of the bytes kept.
struct Spares(Vec<Vec<u8>>);

impl Drop for Spares {
    fn drop(&mut self) {
        for b in &self.0 {
            scratch_left(b.capacity() as u64);
        }
    }
}

thread_local! {
    static SPARE: std::cell::RefCell<Spares> = const { std::cell::RefCell::new(Spares(Vec::new())) };
}

fn buffers_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_DSTORAGE_BUFFERS").is_none_or(|v| v != "0"))
}

impl Scratch {
    /// `len` zero bytes. Every request that overwrites all the bytes it uses
    /// takes [`Scratch::dirty`] instead and zeroes nothing; this stays for the
    /// tests, and for any caller that does want zeroed bytes.
    #[cfg_attr(not(test), allow(dead_code))]
    fn zeroed(len: usize) -> Scratch {
        let mut scratch = Scratch::with_room(len);
        // Extended only if needed (new bytes are zero already); what an
        // earlier request wrote is zeroed.
        let had = scratch.bytes.len().min(len);
        if scratch.bytes.len() < len {
            scratch.bytes.resize(len, 0);
        }
        scratch.bytes[..had].fill(0);
        (scratch.start, scratch.len) = (0, len);
        scratch
    }

    /// `len` bytes to be overwritten whole before they are read, so a spare
    /// buffer taken need not be zeroed again; only the never-initialized tail
    /// of one shorter than `len` is extended.
    fn dirty(len: usize) -> Scratch {
        let mut scratch = Scratch::with_room(len);
        // Extended only when it is too short: the tail was never written, so
        // no byte the request reads is left uninitialized.
        if scratch.bytes.len() < len {
            scratch.bytes.resize(len, 0);
        }
        (scratch.start, scratch.len) = (0, len);
        scratch
    }

    /// A buffer with room for at least `len` bytes, holding none yet: a spare
    /// one kept (and no longer counted as kept), or a new one that asks for
    /// the next larger request's room too. Its `bytes` stays as it is, so a
    /// request only extends or zeroes what it needs.
    fn with_room(len: usize) -> Scratch {
        if !buffers_on() || len > SPARE_MAX {
            // Neither kept nor reused: the request's own buffer, extended to
            // its `len` by the caller.
            return Scratch {
                bytes: Vec::new(),
                start: 0,
                len: 0,
                keep: false,
            };
        }
        let spare = SPARE.with_borrow_mut(|spare| {
            let spare = &mut spare.0;
            let best = (0..spare.len())
                .filter(|&i| spare[i].capacity() >= len)
                .min_by_key(|&i| spare[i].capacity());
            best.map(|i| spare.swap_remove(i))
        });
        let bytes = match spare {
            Some(bytes) => {
                scratch_left(bytes.capacity() as u64);
                bytes
            }
            // Room for the next larger request too.
            None => Vec::with_capacity(len.next_power_of_two().clamp(64 << 10, SPARE_MAX)),
        };
        Scratch {
            bytes,
            start: 0,
            len: 0,
            keep: true,
        }
    }

    fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }
}

impl std::ops::Deref for Scratch {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.bytes[self.start..self.start + self.len]
    }
}

impl std::ops::DerefMut for Scratch {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.bytes[self.start..self.start + self.len]
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if self.keep {
            // Returned whole, as its length is the initialized high-water
            // mark (`bytes.clear()` would forget it): the next request that
            // takes it zips through the bytes it overwrites anyway.
            let bytes = std::mem::take(&mut self.bytes);
            // A thread that is ending has nowhere to keep it: dropped.
            let _ = SPARE.try_with(|spare| {
                let mut spare = spare.borrow_mut();
                if spare.0.len() < SPARE_COUNT
                    && scratch_keep(bytes.capacity() as u64, spare_budget())
                {
                    spare.0.push(bytes);
                }
            });
        }
    }
}

/// Fills `out` (the source size) from the request's file or memory.
fn read_into(request: &Request, out: &mut [u8]) -> Result<(), HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: read");
    stats::timed(Phase::Read, || read_from(request, out))
}

/// How often a read the host refuses is tried again (about 0.25 s in all).
const READ_RETRIES: u32 = 8;

fn read_from(request: &Request, out: &mut [u8]) -> Result<(), HRESULT> {
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `out.len()` bytes until completion.
        out.copy_from_slice(unsafe { std::slice::from_raw_parts(request.source.cast(), out.len()) });
        return Ok(());
    }
    // SAFETY: a file object we created; the title keeps it open.
    let file = &unsafe { &*request.source.cast::<Instance<File>>() }.state;
    let mut done = 0;
    let mut tries = 0;
    loop {
        if done == out.len() {
            break Ok(());
        }
        match file.read_at(&mut out[done..], request.offset + done as u64) {
            Ok(0) => break Err(END_OF_FILE),
            Ok(n) => {
                done += n;
                continue;
            }
            Err(error) => {
                // A busy host can refuse a read for a moment (the title never
                // learns of a failed read, so it is tried again).
                tracing::warn!(
                    %error,
                    offset = request.offset,
                    size = out.len(),
                    done,
                    tries,
                    "dstorage: a read of the file failed"
                );
                if tries == READ_RETRIES {
                    break Err(from_win32(&error));
                }
                std::thread::sleep(std::time::Duration::from_millis(1 << tries));
                tries += 1;
            }
        }
    }
}

/// Runs `fill` on the destination's first `len` bytes; `fill` returns how
/// many it produced. GPU-visible destinations are host memory like the
/// rest (GPU address = CPU address), so the address is written in place.
/// `into` is where the destination lies, asked at the request's enqueue
/// ([`Command::Read`]). One inside a mip handle's transient buffer
/// (`larp_gpu::mips::read_into`) is the layer's own memory: written
/// there, with nothing announced. One that is a handle, or that runs past
/// such a buffer, is no memory to write: the request fails.
fn into_destination(
    request: &Request,
    into: Option<&Destination>,
    len: usize,
    fill: impl FnOnce(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<(), HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: into the destination");
    match into {
        Some(Destination::Title) => {}
        Some(Destination::Buffer(_)) => {
            // SAFETY: the buffer holds the request's `destination_size`
            // bytes, at least `len`, and the request's hold keeps them until
            // it has run.
            let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), len) };
            return fill(out).map(drop);
        }
        // (None: a page destination, which `execute` fails before.)
        Some(Destination::Refused) | None => return Err(E_INVALIDARG),
    }
    // Opens the guarded blocks. `fill` writes from user mode (a file read is
    // read beside first, see `execute`), so a block guarded again meanwhile
    // faults into the guard instead of failing the write.
    larp_gpu::kernel_write_begins(request.destination as usize, len);
    // SAFETY: the title's destination holds `destination_size` bytes, at
    // least `len`, and nothing else writes it until completion.
    let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), len) };
    let done = fill(out);
    // The GPU side is told the bytes changed once they are in: `fill` reads
    // the file and decodes, and told before it a submission or a texture
    // drain that began meanwhile took the destination half written, with
    // nothing to tell it again. (After a failure too: part may be written.)
    larp_gpu::kernel_wrote(request.destination as usize, len);
    done.map(drop)
}

/// Slots by the 2020 order, which the argument shapes at
/// the title's call sites match (0x18, 0x20, 0x30 and 0x40 are called).
static QUEUE_VTABLE: Methods<12> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<Queue> as *const (),
    release::<Queue> as *const (),
    enqueue_request as *const (), // 0x18
    enqueue_status as *const (),  // 0x20
    missing::<5> as *const (),    // 0x28 (2020: fence signal)
    submit as *const (),          // 0x30
    missing::<7> as *const (),    // 0x38 (2020: cancel by tag)
    close as *const (),           // 0x40
    missing::<9> as *const (),    // 0x48 (2020: error event)
    missing::<10> as *const (),   // 0x50 (2020: error record)
    missing::<11> as *const (),   // 0x58 (2020: queue info)
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dstorage",
        dlls: &["xcrdapi.dll"],
        exports: vec![hle_export!(DStorageGetFactory)],
    }
}

#[cfg(test)]
mod queue_tests {
    use super::*;

    /// Every way of reading gives a file's bytes, from several threads at
    /// once, at offsets that are not sectors (the direct way is read through
    /// `read_direct_source`, so here it is the plain handle's read).
    #[test]
    fn every_way_of_reading_a_file_gives_its_bytes() {
        let path = std::env::temp_dir().join(format!("larp-io-{}.bin", std::process::id()));
        let data: Vec<u8> = (0..300_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        for io in [Io::One, Io::Handles, Io::Overlapped, Io::Direct] {
            let file = std::sync::Arc::new(File::with_io(std::fs::File::open(&path).unwrap(), None, io));
            let threads: Vec<_> = (0..4usize)
                .map(|t| {
                    let (file, data) = (file.clone(), data.clone());
                    std::thread::spawn(move || {
                        for k in 0..50usize {
                            let (at, len) = ((t * 7919 + k * 4001) % 200_000, 1 + (k * 977) % 50_000);
                            let mut out = vec![0u8; len];
                            let mut done = 0;
                            while done < len {
                                let n = file.read_at(&mut out[done..], (at + done) as u64).unwrap();
                                assert!(n > 0, "{io:?}");
                                done += n;
                            }
                            assert_eq!(out, data[at..at + len], "{io:?}");
                        }
                    })
                })
                .collect();
            for thread in threads {
                thread.join().unwrap();
            }
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn the_staging_gate_charges_plain_files_and_the_overlapping_decode_buffers() {
        let base = Request {
            options: 0, destination: std::ptr::null_mut(), _page_offset: 0, destination_size: 64 << 20,
            source: std::ptr::null(), offset: 0, source_size: 8 << 20, intermediate_size: 24 << 20,
            tag: 0, name: std::ptr::null(),
        };
        let size = |options| staging_bytes(&Request { options, ..base });
        assert_eq!(size(0) * 4, STAGING);
        assert_eq!(size(MEMORY_SOURCE), 0);
        assert_eq!(size(ZLIB), 8 << 20);
        assert_eq!(size(ZLIB | 2), STAGING);
        assert_eq!(size(MEMORY_SOURCE | ZLIB | 2), 24 << 20);
    }

    fn queue_for_test() -> *mut Instance<Queue> {
        let desc = QueueDesc { source_type: 0, capacity: 8, priority: 0, name: std::ptr::null(), unknown: 1 };
        let mut raw = std::ptr::null_mut();
        assert_eq!(create_queue(std::ptr::null(), &desc, std::ptr::null(), &mut raw), S_OK);
        raw.cast()
    }

    /// The worker floor: a quarter of the processors, 2 at least and 8 at
    /// most (RedHex `6dd2a611`: 4 on a 16-thread Ryzen 7 9800X3D).
    #[test]
    fn shared_workers_are_a_quarter_of_the_processors_within_bounds() {
        assert_eq!(shared_workers(16), 4);
        assert_eq!(shared_workers(12), 3);
        assert_eq!(shared_workers(4), 2);
        assert_eq!(shared_workers(1), 2);
        assert_eq!(shared_workers(64), 8);
    }

    /// The workers switch: `auto` is [`shared_workers`], a positive number is
    /// itself clamped to 1..=64, and unset (or not a positive number) uses
    /// [`default_worker_count`] (reserving 2 cores on 6+ thread CPUs).
    #[test]
    fn the_workers_switch_is_auto_a_count_or_every_processor() {
        assert_eq!(workers_from(None, 16), 14, "unset: default_worker_count reserves 2 cores");
        assert_eq!(workers_from(None, 4), 4, "unset on <6 cores: all cores");
        assert_eq!(workers_from(Some("auto"), 16), 4);
        assert_eq!(workers_from(Some(" auto "), 12), 3, "trimmed");
        assert_eq!(workers_from(Some("4"), 16), 4);
        assert_eq!(workers_from(Some("1"), 16), 1);
        assert_eq!(workers_from(Some("64"), 16), 64);
        assert_eq!(workers_from(Some("65"), 16), 64, "clamped");
        assert_eq!(workers_from(Some("100000"), 16), 64, "clamped");
        assert_eq!(workers_from(Some("0"), 16), 14, "not positive: default");
        assert_eq!(workers_from(Some("-4"), 16), 14, "not positive: default");
        assert_eq!(workers_from(Some("many"), 16), 14, "not a number: default");
        assert_eq!(workers_from(Some(""), 16), 14, "empty: default");
    }

    /// The priority switch: unset is normal (0), and anything else is clamped
    /// to -2..=2, the Win32 thread priorities around normal.
    #[test]
    fn the_priority_switch_is_clamped_around_normal() {
        assert_eq!(priority_from(None), 0, "unset: normal");
        assert_eq!(priority_from(Some("2")), 2, "highest");
        assert_eq!(priority_from(Some("-2")), -2, "below normal");
        assert_eq!(priority_from(Some("0")), 0);
        assert_eq!(priority_from(Some(" -1 ")), -1, "trimmed");
        assert_eq!(priority_from(Some("7")), 2, "clamped");
        assert_eq!(priority_from(Some("-15")), -2, "clamped");
        assert_eq!(priority_from(Some("high")), 0, "not a number: normal");
        assert_eq!(priority_from(Some("")), 0);
    }

    /// A `Lanes` for the scheduler's own tests.
    fn lanes(staging: u64) -> Lanes {
        Lanes {
            lanes: HashMap::new(),
            destinations: Arc::new(Mutex::new(destinations::Destinations::default())),
            next_id: 0,
            next_seq: 0,
            staged: 0,
            staging,
            starved: false,
            blocked: None,
            clock: [0; PRIORITY_CLASSES],
            now: 0,
            lane_now: [0; PRIORITY_CLASSES],
            pending: 0,
            finished_waiters: 0,
        }
    }

    /// Enqueues a read on a lane, as `try_enqueue` does (the tests' lanes are
    /// large, so a push never finds them full).
    fn read(lanes: &mut Lanes, id: u64, options: u64, size: u32) {
        let mut r = Request {
            options,
            destination: std::ptr::null_mut(),
            _page_offset: 0,
            destination_size: size,
            source: std::ptr::null(),
            offset: 0,
            source_size: 0,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        };
        r.source_size = size;
        let shared = Arc::clone(&lanes.lanes[&id].unsubmitted);
        assert!(matches!(
            try_enqueue(&shared, Command::Read(r, None)),
            Room::Open
        ));
    }

    /// Submits a lane's enqueued commands as the title's submit does.
    fn submitted(lanes: &mut Lanes, id: u64) -> usize {
        let shared = Arc::clone(&lanes.lanes[&id].unsubmitted);
        let mut commands = take_commands(&shared);
        let reads = lanes.submit(id, &mut commands, false);
        recycle_commands(&shared, commands);
        reads
    }

    /// `pending` is kept as commands are submitted, finish and are cleared by
    /// a close: `/report`'s depth reads it instead of walking every lane.
    #[test]
    fn pending_is_counted_as_reads_move_through_their_stages() {
        let mut lanes = lanes(STAGING);
        lanes.lanes.insert(0, Lane::new(0, 64));
        lanes.lanes.insert(1, Lane::new(0, 64));
        assert_eq!(lanes.pending, 0);
        read(&mut lanes, 0, 0, 16);
        read(&mut lanes, 0, 0, 16);
        read(&mut lanes, 1, 0, 16);
        assert_eq!(lanes.pending, 0, "none submitted yet");
        assert_eq!(submitted(&mut lanes, 0), 2, "two reads");
        assert_eq!(submitted(&mut lanes, 1), 1);
        assert_eq!(lanes.pending, 3, "+reads on submit");
        let first = lanes.start().unwrap();
        let second = lanes.start().unwrap();
        assert_eq!(lanes.pending, 3, "starting is not finishing");
        lanes.finish(&first, Ok(()));
        assert_eq!(lanes.pending, 2, "-1 on finish");
        lanes.finish(&second, Ok(()));
        assert_eq!(lanes.pending, 1);
        // A close clears what was not started; the running read still counts
        // until it finishes.
        let running = lanes.start().unwrap();
        read(&mut lanes, 0, 0, 16);
        submitted(&mut lanes, 0);
        assert_eq!(lanes.pending, 2);
        let (shared, _dropped) = lanes.closed(0).expect("a lane");
        assert_eq!(lanes.pending, 1, "-cleared reads on close");
        assert!(
            shared.closed.load(Ordering::Acquire),
            "nothing is enqueued on a closed queue"
        );
        lanes.finish(&running, Ok(()));
        assert_eq!(lanes.pending, 0, "the last read running is counted out");
    }

    /// A finished request wakes a full queue's waiters only when there is one:
    /// the count is raised around the wait and let go after it.
    #[test]
    fn finished_waiters_are_counted_around_the_wait() {
        let mut lanes = lanes(STAGING);
        assert_eq!(lanes.finished_waiters, 0, "nothing waits");
        lanes.finished_waiters += 1;
        assert_eq!(lanes.finished_waiters, 1, "a wait counts itself");
        lanes.finished_waiters -= 1;
        assert_eq!(lanes.finished_waiters, 0, "and is let go");
    }

    /// A full queue's enqueue blocks until a read of its queue finishes, and
    /// the finish wakes it only because the wait counted itself
    /// (`finished_waiters`): a skipped notify would leave it waiting for good.
    #[test]
    fn an_enqueue_in_a_full_queue_is_woken_by_a_finish() {
        let desc = QueueDesc {
            source_type: 0,
            capacity: 4,
            priority: 0,
            name: std::ptr::null(),
            unknown: 1,
        };
        let mut raw = std::ptr::null_mut();
        assert_eq!(
            create_queue(std::ptr::null(), &desc, std::ptr::null(), &mut raw),
            S_OK
        );
        let queue = raw.cast::<Instance<Queue>>();
        let shared = {
            // SAFETY: a queue we just created and hold.
            let state = unsafe { &(*queue).state };
            Arc::clone(&state.commands)
        };
        // Three unsubmitted reads fill a queue of four to within one slot.
        let source = [7u8; 16];
        let mut outs = [[0u8; 16]; 3];
        for out in &mut outs {
            let r = Request {
                options: MEMORY_SOURCE,
                destination: out.as_mut_ptr().cast(),
                _page_offset: 0,
                destination_size: 16,
                source: source.as_ptr().cast(),
                offset: 0,
                source_size: 16,
                intermediate_size: 0,
                tag: 0,
                name: std::ptr::null(),
            };
            enqueue_request(queue, &r);
        }
        assert_eq!(shared.queued.load(Ordering::Relaxed), 3, "three held");
        // A fourth enqueue finds the queue full and submits the three itself,
        // then waits; the completion of those reads (below) wakes it.
        let mut last = [0u8; 16];
        let start = std::time::Instant::now();
        let at = raw as usize;
        let (dest, src) = (last.as_mut_ptr() as usize, source.as_ptr() as usize);
        let enqueue = std::thread::spawn(move || {
            let queue = at as QueueRef;
            let request = Request {
                options: MEMORY_SOURCE,
                destination: dest as *mut c_void,
                _page_offset: 0,
                destination_size: 16,
                source: src as *const c_void,
                offset: 0,
                source_size: 16,
                intermediate_size: 0,
                tag: 0,
                name: std::ptr::null(),
            };
            // SAFETY: the test holds the queue and both buffers until this
            // thread joins.
            enqueue_request(queue, &request);
        });
        // Waits at most a few seconds: the workers run the three reads.
        while start.elapsed() < std::time::Duration::from_secs(20) {
            if shared.queued.load(Ordering::Relaxed) == 1 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        enqueue.join().expect("the enqueue");
        assert_eq!(
            shared.queued.load(Ordering::Relaxed),
            1,
            "the fourth is held"
        );
        close(queue);
        release(queue);
        for out in &outs {
            assert_eq!(&out[..], &source[..]);
        }
    }

    /// A buffer taken for bytes a request overwrites whole is not zeroed
    /// again, and is reused by the next such request as it is (only extended
    /// when the request asks for more than it was ever used for).
    #[test]
    fn a_dirty_buffer_is_reused_without_zeroing() {
        std::thread::spawn(|| {
            let spare = || SPARE.with_borrow(|s| s.0.len());
            let mut first = Scratch::dirty(100_000);
            let at = first.bytes.as_ptr();
            let high_water = first.bytes.len();
            first.fill(0xAB);
            drop(first);
            assert_eq!(spare(), 1, "kept");

            // Reused through a smaller request: the memory is the same one,
            // its high-water mark unchanged, and nothing was zeroed.
            let second = Scratch::dirty(90_000);
            assert_eq!(second.bytes.as_ptr(), at, "the same memory");
            assert_eq!((second.start, second.len), (0, 90_000));
            assert_eq!(second.bytes.len(), high_water, "not shrunk on reuse");
            assert!(second.iter().all(|&b| b == 0xAB), "not zeroed again");
            drop(second);

            // A request past the high-water mark extends only the tail.
            let third = Scratch::dirty(high_water + 5_000);
            assert_eq!(third.bytes.as_ptr(), at, "the same memory");
            assert_eq!((third.start, third.len), (0, high_water + 5_000));
            assert_eq!(third.bytes.len(), high_water + 5_000);
            assert!(
                third[..high_water].iter().all(|&b| b == 0xAB),
                "the old bytes stay"
            );
            assert!(
                third[high_water..].iter().all(|&b| b == 0),
                "the new tail is zero"
            );
            let capacity = third.bytes.capacity();
            drop(third);

            // `zeroed` over that buffer zeroes every byte it names, and keeps
            // its bytes (the high-water mark) as they are.
            let fourth = Scratch::zeroed(capacity + 1);
            assert!(fourth.iter().all(|&b| b == 0), "zeroed again");
            assert!(
                fourth.bytes.len() > capacity,
                "its bytes hold the request's"
            );
        })
        .join()
        .expect("the worker");
    }

    /// `truncate` shortens what the request sees, never what the buffer keeps.
    #[test]
    fn truncate_shortens_only_the_requests_view() {
        std::thread::spawn(|| {
            let mut scratch = Scratch::dirty(10_000);
            scratch.bytes.fill(0xCD);
            scratch.truncate(4_000);
            assert_eq!((scratch.len, scratch.bytes.len()), (4_000, 10_000));
            scratch.truncate(50_000);
            assert_eq!(scratch.len, 4_000, "never longer than it was");
        })
        .join()
        .expect("the worker");
    }

    /// A source read past the file cache (`FILE_FLAG_NO_BUFFERING`) at an
    /// unaligned offset and size is the file's bytes exactly: the sectors
    /// around them are read into a 4 KiB-aligned spare buffer, and the
    /// request's bytes are named in it.
    #[test]
    fn a_direct_source_read_is_zero_copy_and_aligned() {
        // Well past the 1 MiB `read_direct` reads at a time: one read, no cap.
        let plain: Vec<u8> = (0..(3 << 20) + 400_000)
            .map(|i| (i * 7 + i / 251) as u8)
            .collect();
        let dir = std::env::temp_dir().join(format!(
            "larp-dstorage-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::SystemTime::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("data.bin");
        std::fs::write(&path, &plain).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let sector = SECTOR;
        for (at, len) in [
            (0usize, 4096usize),
            (1, 100),
            (4095, 2),
            (1234, 200_000),
            (12_345, 3 << 20),
            (1, 4097),
        ] {
            let scratch = read_direct_source(&file, at as u64, len)
                .expect("read")
                .expect("no end reached");
            assert_eq!(&scratch[..], &plain[at..at + len], "{at} {len}");
            assert_eq!(scratch.len, len, "{at} {len}");
            // Named inside the buffer; what was read starts 4 KiB-aligned
            // (the request's bytes sit `at % SECTOR` into it).
            assert!(scratch.start + len <= scratch.bytes.len());
            assert_eq!(
                scratch.start % sector,
                (scratch.bytes.as_ptr().align_offset(sector) + at % sector) % sector
            );
            let read_start = scratch.bytes.as_ptr() as usize + scratch.start - at % sector;
            assert_eq!(read_start % sector, 0, "{at} {len}");
            assert_eq!(
                &scratch.bytes[scratch.start..scratch.start + len],
                &plain[at..at + len]
            );
        }
        // A file that ends before the request does fails as a plain read.
        assert!(matches!(
            read_direct_source(&file, 0, plain.len() + 4096),
            Err(END_OF_FILE)
        ));
        assert!(matches!(
            read_direct_source(&file, plain.len() as u64 - 1, 2),
            Err(END_OF_FILE)
        ));
        drop(file);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The skipped wakeup is structural: `work` is notified only when a read
    /// was submitted (`wake_workers` sends none for none), so a process with
    /// nothing to run neither wakes a worker nor takes its lock. The
    /// `finished` side is `finished_waiters`, counted around every wait.
    #[test]
    fn a_wakeup_is_skipped_only_when_nothing_waits() {
        let scheduler = scheduler().unwrap();
        // Nobody waits for a finish right now: the worker loop's notify is
        // skipped (`finished_waiters == 0`), which cannot be shown by waking,
        // only by the count the waiters keep under the lock.
        assert_eq!(scheduler.lock().finished_waiters, 0, "nothing waits");
        // No submission: no worker is woken (`wake_workers(scheduler, 0)`).
        wake_workers(scheduler, 0);
        wake_workers(scheduler, 1);
    }

    #[test]
    fn cancelling_a_queue_leaves_an_overlapping_running_read_protected() {
        let (a, b) = (queue_for_test(), queue_for_test());
        let mut bytes = [0u8; 96];
        let source = [1u8; 32];
        let at = bytes.as_ptr() as usize;
        let r = Request {
            options: MEMORY_SOURCE, destination: bytes.as_mut_ptr().cast(), _page_offset: 0, destination_size: 32,
            source: source.as_ptr().cast(), offset: 0, source_size: 32, intermediate_size: 0, tag: 0, name: std::ptr::null(),
        };
        enqueue_request(a, &r);
        enqueue_request(b, &r);
        enqueue_request(b, &Request { destination: bytes[64..].as_mut_ptr().cast(), ..r });
        assert!(destination_in_flight(at + 64, 32));

        let scheduler = scheduler().unwrap();
        let job = {
            let mut lanes = scheduler.lock();
            // SAFETY: the test holds its newly created queue until `release`.
            let id = unsafe { (*a).state.id };
            let shared = Arc::clone(&lanes.lanes[&id].unsubmitted);
            let mut commands = take_commands(&shared);
            lanes.submit(id, &mut commands, false);
            assert!(ranges(&lanes.destinations).meets(at, 32));
            let job = lanes.start().expect("the submitted read");
            assert_eq!(job.lane, id);
            job
        };
        close(b);
        assert!(!destination_in_flight(at + 64, 32));
        assert!(destination_in_flight(at + 31, 1));
        scheduler.lock().finish(&job, Err(E_INVALIDARG));
        assert!(!destination_in_flight(at, 32));
        release(a);
        release(b);
    }

    #[test]
    fn default_worker_count_reserves_cores_at_six_or_more() {
        assert_eq!(default_worker_count(1), 1);
        assert_eq!(default_worker_count(4), 4);
        assert_eq!(default_worker_count(5), 5);
        assert_eq!(default_worker_count(6), 4);
        assert_eq!(default_worker_count(8), 6);
        assert_eq!(default_worker_count(16), 14);
    }

    #[test]
    fn start_bypasses_head_of_line_blocking_across_lanes_and_allows_first_large_request() {
        let mut lanes = lanes(16 << 20);
        lanes.lanes.insert(1, Lane::new(1, 8));
        lanes.lanes.insert(2, Lane::new(0, 8));

        // First large request (> staging) is still allowed when staged == 0.
        read(&mut lanes, 1, 0, 20 << 20);
        submitted(&mut lanes, 1);
        let mut large = lanes.start().expect("first large request allowed");
        assert_eq!(large.lane, 1);
        assert_eq!(lanes.staged, 20 << 20);
        lanes.release_staging(&mut large);
        assert_eq!(lanes.staged, 0);
        assert_eq!(large.staging, 0);
        lanes.finish(&large, Ok(()));
        assert_eq!(lanes.staged, 0);

        // Hold 10 MiB in flight; high-priority lane 1 wants 12 MiB (doesn't fit),
        // normal-priority lane 2 wants 4 MiB (fits) -> lane 2 starts instead of HoL blocking.
        read(&mut lanes, 2, 0, 10 << 20);
        submitted(&mut lanes, 2);
        let hold = lanes.start().expect("10 MiB request fits");
        assert_eq!(lanes.staged, 10 << 20);

        read(&mut lanes, 1, 0, 12 << 20);
        submitted(&mut lanes, 1);
        read(&mut lanes, 2, 0, 4 << 20);
        submitted(&mut lanes, 2);

        let small = lanes.start().expect("smaller lane 2 request bypasses HoL");
        assert_eq!(small.lane, 2);
        assert_eq!(lanes.staged, 14 << 20);
        assert!(!lanes.starved);

        // Now only lane 1's 12 MiB remains and doesn't fit -> starved.
        assert!(lanes.start().is_none());
        assert!(lanes.starved);

        lanes.finish(&hold, Ok(()));
        lanes.finish(&small, Ok(()));
        assert_eq!(lanes.staged, 0);
        let now_fits = lanes.start().expect("lane 1 fits once staging freed");
        assert_eq!(now_fits.lane, 1);
        lanes.finish(&now_fits, Ok(()));
    }

    #[test]
    fn start_prevents_hol_starvation_under_sustained_small_requests() {
        let mut lanes = lanes(16 << 20);
        lanes.lanes.insert(1, Lane::new(1, 32));
        lanes.lanes.insert(2, Lane::new(0, 64));

        read(&mut lanes, 2, 0, 10 << 20);
        submitted(&mut lanes, 2);
        let hold = lanes.start().expect("10 MiB hold starts");
        assert_eq!(lanes.staged, 10 << 20);

        read(&mut lanes, 1, 0, 12 << 20);
        submitted(&mut lanes, 1);
        for _ in 0..8 {
            read(&mut lanes, 2, 0, 2 << 20);
        }
        submitted(&mut lanes, 2);

        let mut bypasses = 0usize;
        for _ in 0..(MAX_HOL_BYPASS + 4) {
            if let Some(job) = lanes.start() {
                assert_eq!(job.lane, 2, "only small fitting requests may bypass hold");
                bypasses += 1;
                lanes.finish(&job, Ok(()));
                read(&mut lanes, 2, 0, 2 << 20);
                submitted(&mut lanes, 2);
            } else {
                assert!(lanes.starved);
                break;
            }
        }
        assert_eq!(bypasses, MAX_HOL_BYPASS);

        lanes.finish(&hold, Ok(()));
        assert_eq!(lanes.staged, 0);
        let large = lanes
            .start()
            .expect("blocked large winner starts immediately after drain");
        assert_eq!(large.lane, 1);
        assert_eq!(large.staging, 12 << 20);
        lanes.finish(&large, Ok(()));
    }

    #[test]
    fn dstorage_worker_memory_cap_tiers() {
        assert_eq!(dstorage_workers_for(Some(15), 32), 4);
        assert_eq!(dstorage_workers_for(Some(23), 32), 6);
        assert_eq!(dstorage_workers_for(Some(31), 32), 12);
        assert_eq!(dstorage_workers_for(Some(63), 32), 16);
        assert_eq!(dstorage_workers_for(Some(128), 32), 24);
        assert_eq!(dstorage_workers_for(None, 32), 8);
        assert_eq!(dstorage_workers_for(Some(63), 8), 6);
    }

    #[test]
    fn submit_retains_unsubmitted_command_capacity_across_batches() {
        let mut lanes = lanes(STAGING);
        lanes.lanes.insert(1, Lane::new(0, 16));
        let shared = Arc::clone(&lanes.lanes[&1].unsubmitted);
        let mut kept_cap = None;
        let mut kept_ptr = None;
        for batch in 0..3 {
            for _ in 0..4 {
                read(&mut lanes, 1, 0, 16);
            }
            let _ = batch;
            {
                let pending = shared.lock();
                let cap = *kept_cap.get_or_insert(pending.active.capacity());
                let ptr = *kept_ptr.get_or_insert(pending.active.as_ptr());
                assert_eq!(pending.active.capacity(), cap);
                assert_eq!(pending.active.as_ptr(), ptr);
            }
            assert_eq!(submitted(&mut lanes, 1), 4);
            let pending = shared.lock();
            assert!(pending.active.is_empty());
            assert_eq!(pending.active.capacity(), kept_cap.unwrap());
            assert_eq!(pending.active.as_ptr(), kept_ptr.unwrap());
        }
        assert_eq!(lanes.next_seq, 12);
        // Submitting an empty queue preserves capacity and does not advance seq.
        assert_eq!(submitted(&mut lanes, 1), 0);
        assert_eq!(lanes.next_seq, 12);
        assert_eq!(shared.lock().active.capacity(), kept_cap.unwrap());
    }

    #[test]
    fn queue_priority_preserves_all_four_console_classes() {
        let classes = [-1, 0, 1, 2].map(|priority| Lane::new(priority, 8).class);
        assert_eq!(classes, [0, 1, 2, 3]);
        assert_eq!(Lane::new(i8::MIN, 8).class, 0);
        assert_eq!(Lane::new(i8::MAX, 8).class, 3);
    }

    #[test]
    fn realtime_lane_has_its_own_virtual_clock_after_high_starts() {
        let mut lanes = lanes(32 << 20);
        lanes.lanes.insert(1, Lane::new(1, 8));
        lanes.lanes.insert(2, Lane::new(1, 8));
        lanes.lanes.insert(3, Lane::new(2, 8));
        read(&mut lanes, 1, 0, 1 << 20);
        read(&mut lanes, 2, 0, 1 << 20);
        read(&mut lanes, 3, 0, 1 << 20);
        submitted(&mut lanes, 1);
        submitted(&mut lanes, 2);
        submitted(&mut lanes, 3);

        // The first high-priority request ties at virtual time zero and starts
        // before real-time. Once high advances its class clock, real-time must
        // win before another high lane; the old three-class clamp merged them.
        let high = lanes.start().expect("high-priority request starts");
        assert_eq!(high.lane, 1);
        lanes.finish(&high, Ok(()));

        let realtime = lanes.start().expect("real-time request starts next");
        assert_eq!(realtime.lane, 3);
        lanes.finish(&realtime, Ok(()));
    }

    fn mip_handle_with_buffer(len: u64) -> (u64, *mut u8) {
        let handle = larp_gpu::mips::hand_out(&larp_gpu::mips::Range {
            kind: larp_gpu::mips::Kind::Whole,
            texinfo: 0x1000,
            class: 0,
            desc: [0; 14],
            first: 0,
            size: len,
            cpu_read: true,
            shifted: false,
            content: None,
        });
        let ptr = larp_gpu::mips::read_into(handle, 0, len);
        larp_gpu::mips::issued(handle);
        assert!(larp_gpu::mips::reads_pending(handle));
        assert!(matches!(
            larp_gpu::mips::destination(ptr as usize, len as usize),
            Destination::Buffer(_)
        ));
        (handle, ptr)
    }

    #[test]
    fn close_lane_releases_unsubmitted_mip_destinations() {
        let q = queue_for_test();
        let (handle, ptr) = mip_handle_with_buffer(64);
        let req = Request {
            options: MEMORY_SOURCE,
            destination: ptr.cast(),
            _page_offset: 0,
            destination_size: 64,
            source: std::ptr::null(),
            offset: 0,
            source_size: 64,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        };
        enqueue_request(q, &req);
        close(q);

        assert!(
            !larp_gpu::mips::reads_pending(handle),
            "closing a queue with an unsubmitted mip read must land it failed"
        );
        assert!(
            matches!(larp_gpu::mips::destination(ptr as usize, 64), Destination::Title),
            "transient mip buffer must be removed after unsubmitted read is dropped"
        );
        larp_gpu::mips::release(handle);
        release(q);
    }

    #[test]
    fn close_lane_releases_submitted_unstarted_mip_destinations() {
        let q = queue_for_test();
        let (handle, ptr) = mip_handle_with_buffer(64);
        let scheduler = scheduler().unwrap();

        let source_size = {
            let mut lanes = scheduler.lock();
            lanes.staged += 1;
            u32::try_from(lanes.staging.max(1)).unwrap_or(u32::MAX)
        };

        let req = Request {
            options: 0,
            destination: ptr.cast(),
            _page_offset: 0,
            destination_size: 64,
            source: std::ptr::null(),
            offset: 0,
            source_size,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        };
        enqueue_request(q, &req);
        {
            // SAFETY: test holds `q` until `release(q)`.
            let q_id = unsafe { (*q).state.id };
            let mut commands = take_commands(unsafe { &(*q).state.commands });
            let mut lanes = scheduler.lock();
            lanes.submit(q_id, &mut commands, false);
            assert_eq!(lanes.lanes[&q_id].reads.len(), 1);
        }

        close(q);
        {
            let mut lanes = scheduler.lock();
            lanes.staged -= 1;
            scheduler.work.notify_all();
        }

        assert!(
            !larp_gpu::mips::reads_pending(handle),
            "closing a queue with a submitted unstarted mip read must land it failed"
        );
        assert!(
            matches!(larp_gpu::mips::destination(ptr as usize, 64), Destination::Title),
            "transient mip buffer must be removed after queued read is dropped"
        );
        larp_gpu::mips::release(handle);
        release(q);
    }

    #[test]
    fn enqueue_on_closed_queue_releases_mip_destination() {
        let q = queue_for_test();
        close(q);

        let (handle, ptr) = mip_handle_with_buffer(64);
        let req = Request {
            options: MEMORY_SOURCE,
            destination: ptr.cast(),
            _page_offset: 0,
            destination_size: 64,
            source: std::ptr::null(),
            offset: 0,
            source_size: 64,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        };
        enqueue_request(q, &req);

        assert!(
            !larp_gpu::mips::reads_pending(handle),
            "enqueueing onto an already-closed queue must land the mip destination failed"
        );
        assert!(
            matches!(larp_gpu::mips::destination(ptr as usize, 64), Destination::Title),
            "transient mip buffer must be removed when enqueue drops a read on a closed queue"
        );
        larp_gpu::mips::release(handle);
        release(q);
    }

    #[test]
    fn submit_after_lane_removed_by_close_unindexes_destination_and_lands_failed() {
        let q = queue_for_test();
        let (handle, ptr) = mip_handle_with_buffer(64);
        let req = Request {
            options: MEMORY_SOURCE,
            destination: ptr.cast(),
            _page_offset: 0,
            destination_size: 64,
            source: std::ptr::null(),
            offset: 0,
            source_size: 64,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        };
        enqueue_request(q, &req);

        // Simulate `Submit` draining commands before `Close` removes the lane.
        let mut commands = take_commands(unsafe { &(*q).state.commands });
        let q_id = unsafe { (*q).state.id };
        close(q);

        let scheduler = scheduler().expect("scheduler initialized");
        let reads = {
            let mut lanes = scheduler.lock();
            assert!(!lanes.lanes.contains_key(&q_id));
            lanes.submit(q_id, &mut commands, false)
        };
        assert_eq!(reads, 0);
        drop_unrun_batch(&mut commands);

        assert!(
            !larp_gpu::mips::reads_pending(handle),
            "missing-lane submit must land mip read failed"
        );
        assert!(
            matches!(larp_gpu::mips::destination(ptr as usize, 64), Destination::Title),
            "transient mip buffer must be unindexed even after lane was removed"
        );
        assert!(
            !ranges(&scheduler.lock().destinations).meets(ptr as usize, 64),
            "destination range must be unindexed on missing-lane submit"
        );
        larp_gpu::mips::release(handle);
        release(q);
    }
}
