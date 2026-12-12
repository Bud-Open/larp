//! Fences: a 64-bit value and the events waiting for it. Nothing runs on a
//! GPU yet, so only signals (the title's, later our queues') move one.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::object::{self, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

/// Bounded fallback for [`drain_active_signals`] if a slot's thread handle
/// could not be opened or a thread is suspended during process teardown.
const REWIND_DRAIN_TIMEOUT: Duration = Duration::from_millis(250);
const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;

/// Cumulative number of D3D12 fence rewinds (`set(new < prev)`) observed across
/// all fences. Updated only on the cold rewind path (zero hot-path cost).
static REWIND_COUNT: AtomicU64 = AtomicU64::new(0);

/// Returns the cumulative number of fence rewinds (`set(new < prev)`).
#[allow(dead_code)]
pub(crate) fn rewind_count() -> u64 {
    REWIND_COUNT.load(Ordering::Relaxed)
}

pub(crate) const FENCE_IIDS: [Iid; 4] = [
    guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// Per-thread 64-byte-aligned slot recording the `Fence` address currently in
/// an unlocked Win32 `SetEvent` section (`0` when idle). Each thread writes
/// only its own slot, avoiding cross-core cache-line contention on the fast
/// path while letting rare rewinds (`set(new < prev)`) drain in-flight signals
/// targeting the same fence.
#[repr(align(64))]
struct ThreadSlot {
    active_fence: AtomicUsize,
    /// Owned `THREAD_SYNCHRONIZE` handle for the thread owning this slot (`0`
    /// if `OpenThread` failed). Closed in `Drop` only once every cloned
    /// `Arc<ThreadSlot>` (including any active `drain_active_signals` scan)
    /// has finished with it.
    thread_handle: usize,
}

impl Drop for ThreadSlot {
    fn drop(&mut self) {
        if self.thread_handle != 0 {
            // SAFETY: owned handle opened with `OpenThread` in `ThreadSlotHandle::new`.
            unsafe {
                windows_sys::Win32::Foundation::CloseHandle(self.thread_handle as *mut c_void);
            }
        }
    }
}

fn open_current_thread_sync_handle() -> usize {
    // SAFETY: queries the calling thread ID and opens an owned `THREAD_SYNCHRONIZE`
    // handle to it; returns null on failure.
    let handle = unsafe {
        let tid = windows_sys::Win32::System::Threading::GetCurrentThreadId();
        windows_sys::Win32::System::Threading::OpenThread(
            windows_sys::Win32::System::Threading::THREAD_SYNCHRONIZE,
            0,
            tid,
        )
    };
    if handle.is_null() { 0 } else { handle as usize }
}

fn slot_thread_exited(slot: &ThreadSlot) -> bool {
    if slot.thread_handle == 0 {
        return false;
    }
    // SAFETY: `slot.thread_handle` stays open for the lifetime of `Arc<ThreadSlot>`.
    let rc = unsafe {
        windows_sys::Win32::System::Threading::WaitForSingleObject(
            slot.thread_handle as *mut c_void,
            0,
        )
    };
    rc == windows_sys::Win32::Foundation::WAIT_OBJECT_0
}

/// Global registry of live thread slots. Strict leaf lock (`waiters -> SIGNAL_SLOTS`).
static SIGNAL_SLOTS: Mutex<Vec<Arc<ThreadSlot>>> = Mutex::new(Vec::new());

struct ThreadSlotHandle(Arc<ThreadSlot>);

impl ThreadSlotHandle {
    fn new() -> Self {
        let slot = Arc::new(ThreadSlot {
            active_fence: AtomicUsize::new(0),
            thread_handle: open_current_thread_sync_handle(),
        });
        SIGNAL_SLOTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Arc::clone(&slot));
        Self(slot)
    }
}

impl Drop for ThreadSlotHandle {
    fn drop(&mut self) {
        self.0.active_fence.store(0, Ordering::Release);
        let mut slots = SIGNAL_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        slots.retain(|s| !Arc::ptr_eq(s, &self.0));
    }
}

thread_local! {
    static SIGNAL_SLOT: ThreadSlotHandle = ThreadSlotHandle::new();
}

/// Runs `f` while this thread's private `ThreadSlot` pins `fence`.
/// Returns `None` if thread-local storage is already tearing down, in which
/// case callers fall back to signaling under `Fence::waiters`.
#[inline]
fn with_signal_guard<R>(fence: &Fence, f: impl FnOnce() -> R) -> Option<R> {
    struct Reset<'a> {
        slot: &'a ThreadSlot,
        prev: usize,
    }
    impl Drop for Reset<'_> {
        #[inline]
        fn drop(&mut self) {
            self.slot.active_fence.store(self.prev, Ordering::Release);
        }
    }

    let fence_addr = std::ptr::from_ref(fence) as usize;
    SIGNAL_SLOT
        .try_with(|handle| {
            let slot: &ThreadSlot = &handle.0;
            // Without a thread handle no rewind can tell a suspended thread
            // from an exited one. Use the existing locked fallback instead.
            if slot.thread_handle == 0 {
                return None;
            }
            let prev = slot.active_fence.swap(fence_addr, Ordering::SeqCst);
            let _reset = Reset { slot, prev };
            Some(f())
        })
        .ok()
        .flatten()
}

/// Panic-safe guard advancing `Fence::rewind_seq` from odd back to even before
/// `Fence::waiters` is unlocked.
struct RewindClearGuard<'a>(&'a AtomicU64);

impl Drop for RewindClearGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Release);
    }
}

/// Waits for every live thread currently executing an unlocked `SetEvent`
/// section for `fence` to finish before a rewind lowers `Fence::value`.
/// Skips and scrubs slots whose thread has already terminated (e.g. via
/// `TerminateThread` during detach). Returns `true` if every slot drained or
/// belonged to a confirmed-exited thread; returns `false` on `timeout` without
/// scrubbing live/unknown slots so callers can fail closed and avoid lowering
/// `Fence::value` while a preempted thread may still call `SetEvent`.
#[cold]
#[inline(never)]
fn drain_active_signals_with_timeout(fence: &Fence, timeout: Duration) -> bool {
    // One budget for the entire snapshot, not one timeout per thread.
    let start = Instant::now();
    drain_active_signals_until(fence, timeout, || start.elapsed())
}

fn drain_active_signals_until(fence: &Fence, timeout: Duration, mut elapsed: impl FnMut() -> Duration) -> bool {
    let fence_addr = std::ptr::from_ref(fence) as usize;
    let slots: Vec<Arc<ThreadSlot>> = {
        let guard = SIGNAL_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        guard.clone()
    };
    let mut dead_slots: Vec<Arc<ThreadSlot>> = Vec::new();
    let mut drained = true;
    for slot in &slots {
        let mut spins = 0u32;
        while slot.active_fence.load(Ordering::SeqCst) == fence_addr {
            #[cfg(test)]
            test_hooks::on_rewind_drain_wait();
            if spins < 64 {
                std::hint::spin_loop();
                spins += 1;
                continue;
            }
            if slot_thread_exited(slot) {
                let _ = slot.active_fence.compare_exchange(
                    fence_addr,
                    0,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                dead_slots.push(Arc::clone(slot));
                tracing::warn!(fence_addr, "fence: rewind drain skipped terminated thread slot");
                break;
            }
            if elapsed() >= timeout {
                drained = false;
                tracing::warn!(
                    fence_addr,
                    timeout_ms = timeout.as_millis() as u64,
                    "fence: rewind drain hit bounded timeout; keeping existing fence value (fail-closed)"
                );
                break;
            }
            std::thread::yield_now();
        }
        if !drained {
            break;
        }
    }
    if !dead_slots.is_empty() {
        let mut guard = SIGNAL_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|s| !dead_slots.iter().any(|d| Arc::ptr_eq(s, d)));
    }
    drained
}

/// Scrubs any stale `active_fence == fence_addr` pins left by terminated
/// threads (and prunes exited thread slots) while holding `SIGNAL_SLOTS`
/// across `Box<Fence>` deallocation so heap address reuse cannot inherit a
/// stale pin.
fn scrub_released_fence_pins(
    fence_addr: usize,
) -> std::sync::MutexGuard<'static, Vec<Arc<ThreadSlot>>> {
    let mut slots = SIGNAL_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    slots.retain(|slot| {
        let _ = slot.active_fence.compare_exchange(
            fence_addr,
            0,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        !slot_thread_exited(slot)
    });
    slots
}

#[repr(C)]
struct Fence {
    object: Object,
    /// Titles also read it straight from memory, at the fence's GPU
    /// address.
    value: AtomicU64,
    flags: u32,
    /// Even during normal monotonic operation; odd while a rare D3D12 fence
    /// rewind (`set(new < prev)`) is draining in-flight signals under
    /// `waiters`. Monotonic `set()` calls never write to this field.
    rewind_seq: AtomicU64,
    /// Events to set once the value reaches theirs (handles as integers).
    /// Also serializes value publication with waiter selection so D3D12
    /// fence rewinds cannot wake a waiter registered after a rewind.
    /// Strict leaf lock with respect to Win32 `SetEvent` (which runs unlocked
    /// unless TLS is already tearing down).
    waiters: Mutex<Vec<(u64, usize)>>,
    /// Signalled whenever [`set`] publishes a new fence value so null-event
    /// blocking callers of `SetEventOnCompletion` wake without lost signals.
    changed: Condvar,
    /// Null-event callers inside the wait on `changed`, so tests can tell
    /// when a waiter has blocked. Changed only while holding `waiters`.
    #[cfg(test)]
    blocked: std::sync::atomic::AtomicUsize,
}

fn fence<'a>(this: This) -> &'a Fence {
    // SAFETY: called from fence methods only.
    unsafe { &*this.cast::<Fence>() }
}

pub(crate) extern "system" fn create(
    _: This,
    initial: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::debug!(initial, flags, "fence: made");
    let fence = Box::new(Fence {
        object: Object::new(&FUNCTIONS),
        value: AtomicU64::new(initial),
        flags,
        rewind_seq: AtomicU64::new(0),
        waiters: Mutex::new(Vec::new()),
        changed: Condvar::new(),
        #[cfg(test)]
        blocked: std::sync::atomic::AtomicUsize::new(0),
    });
    object::hand_out(FENCE, fence, iid, &FENCE_IIDS, out)
}

fn set_event(event: usize) {
    // SAFETY: the title passed an event handle.
    unsafe { windows_sys::Win32::System::Threading::SetEvent(event as *mut c_void) };
}

type WakeAddress = unsafe extern "system" fn(*const c_void);
type WaitAddress = unsafe extern "system" fn(*const c_void, *const c_void, usize, u32) -> i32;

struct AddressWait {
    wake: Option<WakeAddress>,
    wait: Option<WaitAddress>,
}

fn address_wait() -> &'static AddressWait {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW};

    static API: OnceLock<AddressWait> = OnceLock::new();
    API.get_or_init(|| {
        let name = windows::core::w!("api-ms-win-core-synch-l1-2-0.dll");
        // SAFETY: NUL-terminated library and procedure names. A loaded
        // API set remains available for the life of the process.
        unsafe {
            let mut module = GetModuleHandleW(name.as_ptr());
            if module.is_null() {
                module = LoadLibraryW(name.as_ptr());
            }
            if module.is_null() {
                return AddressWait { wake: None, wait: None };
            }
            type Procedure = unsafe extern "system" fn() -> isize;
            AddressWait {
                wake: GetProcAddress(module, c"WakeByAddressAll".as_ptr().cast())
                    .map(|proc| std::mem::transmute::<Procedure, WakeAddress>(proc)),
                wait: GetProcAddress(module, c"WaitOnAddress".as_ptr().cast())
                    .map(|proc| std::mem::transmute::<Procedure, WaitAddress>(proc)),
            }
        }
    })
}

pub(crate) fn wake_address(addr: *const c_void) {
    if let Some(wake) = address_wait().wake {
        #[cfg(test)]
        test_hooks::on_wake_address(addr as usize);
        // SAFETY: the live address is a key for waking blocked threads.
        unsafe { wake(addr) };
    }
}

/// Wait for a value change, or the timeout if address waits are unavailable.
///
/// # Safety
///
/// `addr` and `cmp` must be valid, readable, and properly aligned for `size`
/// bytes for the full duration of the call, and `size` must be one of the
/// widths accepted by `WaitOnAddress` (1, 2, 4, or 8 bytes).
pub unsafe fn wait_on_address(addr: *const c_void, cmp: *const c_void, size: usize, timeout_ms: u32) -> bool {
    if let Some(wait) = address_wait().wait {
        #[cfg(test)]
        if size == std::mem::size_of::<u64>() {
            // SAFETY: the caller contract guarantees `cmp` is readable for `size` bytes.
            let compared = unsafe { cmp.cast::<u64>().read_unaligned() };
            test_hooks::before_wait_on_address(compared);
        }
        // SAFETY: the caller passes live equally sized values.
        unsafe { wait(addr, cmp, size, timeout_ms) != 0 }
    } else {
        std::thread::sleep(std::time::Duration::from_millis(u64::from(timeout_ms)));
        false
    }
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        FENCE,
        iid,
        object::is(iid, &FENCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed_held::<Fence, _>(this, || scrub_released_fence_pins(this as usize))
}

/// An owned COM reference to a [`Fence`], keeping it alive while a queue holds
/// a wait or signal (or a deferred late signal) against it even if the title
/// releases its own reference first.
pub(crate) struct FenceRef(usize);

impl FenceRef {
    /// Retains an additional COM reference to `this` (a live [`Fence`]).
    pub(crate) fn retain(this: This) -> Self {
        object::add_ref(this);
        Self(this as usize)
    }

    pub(crate) fn as_this(&self) -> This {
        self.0 as This
    }

    pub(crate) fn addr(&self) -> usize {
        self.0
    }
}

impl Drop for FenceRef {
    fn drop(&mut self) {
        release(self.as_this());
    }
}
/// The title's call: the value.
extern "system" fn completed(this: This) -> u64 {
    let _zone = larp_tracy::zone_fine!("fence: completed value");
    fence(this).value.load(Ordering::Acquire)
}
/// The value, for the layer's own looks.
pub(crate) fn value(this: This) -> u64 {
    fence(this).value.load(Ordering::Acquire)
}
impl Fence {
    /// Blocks until `self.value` reaches at least `value` (`SetEventOnCompletion`
    /// with a null event handle). Uses the lock-free `rewind_seq` + `value` fast
    /// path when already reached and quiescent; otherwise invokes `settle` once
    /// without holding `self.waiters`, then waits on `self.changed` under
    /// `self.waiters` so signals from [`set`] cannot be lost.
    fn wait_null_event_with(&self, value: u64, settle: impl FnOnce()) -> HRESULT {
        let seq0 = self.rewind_seq.load(Ordering::Acquire);
        if (seq0 & 1) == 0 && self.value.load(Ordering::Acquire) >= value {
            #[cfg(test)]
            test_hooks::after_fast_load();
            if self.rewind_seq.load(Ordering::Acquire) == seq0
                && self.value.load(Ordering::Acquire) >= value
            {
                return S_OK;
            }
        }
        // If a rewind was observed (odd `seq0` or `rewind_seq` changed across
        // the fast-path check), re-check under `waiters` before calling
        // `settle` so a rewind that still leaves `value` reached (e.g. `9 -> 3`
        // while waiting for `2`) returns `S_OK` without needlessly settling.
        if (seq0 & 1) != 0 || self.rewind_seq.load(Ordering::Acquire) != seq0 {
            let waiters = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
            if self.value.load(Ordering::Acquire) >= value {
                return S_OK;
            }
            drop(waiters);
        }
        settle();
        let waiters = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(test)]
        self.blocked.fetch_add(1, Ordering::Relaxed);
        let _waiters = self
            .changed
            .wait_while(waiters, |_| self.value.load(Ordering::Acquire) < value)
            .unwrap_or_else(|e| e.into_inner());
        #[cfg(test)]
        self.blocked.fetch_sub(1, Ordering::Relaxed);
        S_OK
    }
}

extern "system" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    let _zone = larp_tracy::zone!("fence: SetEventOnCompletion");
    let fence = fence(this);
    if event.is_null() {
        return fence.wait_null_event_with(value, || {
            // With submissions sent to the card and not waited for
            // (`crate::host::late`) the signal may be behind them: settle
            // them without holding `fence.waiters` before blocking.
            if crate::host::late() {
                crate::host::settle_for_fence();
            }
        });
    }
    // Lock-free fast path when no rewind is in progress and `fence.value` has
    // already reached `value`. Read-only pre-screen avoids touching TLS when
    // unreached; non-null events pin this thread's private `ThreadSlot` and
    // re-validate `rewind_seq` (`SeqCst`) + `value` (`Acquire`) before calling
    // `SetEvent`, so a concurrent rewind either drains our in-flight `SetEvent`
    // before lowering `value` or forces us onto the mutex slow path.
    let seq0 = fence.rewind_seq.load(Ordering::Acquire);
    if (seq0 & 1) == 0 && fence.value.load(Ordering::Acquire) >= value {
        #[cfg(test)]
        test_hooks::after_fast_load();
        let signaled = with_signal_guard(fence, || {
            let seq1 = fence.rewind_seq.load(Ordering::SeqCst);
            if (seq1 & 1) == 0 && fence.value.load(Ordering::Acquire) >= value {
                #[cfg(test)]
                test_hooks::before_fast_set_event();
                set_event(event as usize);
                true
            } else {
                false
            }
        });
        if signaled == Some(true) {
            return S_OK;
        }
    }
    #[cfg(test)]
    test_hooks::before_slow_waiters_lock();
    let mut waiters = Some(fence.waiters.lock().unwrap_or_else(|e| e.into_inner()));
    if fence.value.load(Ordering::Acquire) >= value {
        let signaled_unlocked = with_signal_guard(fence, || {
            drop(waiters.take());
            set_event(event as usize);
        })
        .is_some();
        if !signaled_unlocked {
            // Thread-local storage is tearing down; `waiters` is still held.
            set_event(event as usize);
        }
        return S_OK;
    }
    waiters.as_mut().unwrap().push((value, event as usize));
    #[cfg(feature = "diagnostics")]
    crate::copystat::fence_asked(event as usize);
    S_OK
}
/// Sets the fence to `value` and wakes all reached waiters.
///
/// Returns `false` if a rewind (`value < prev`) could not drain an unverified/live
/// concurrent signal slot within `REWIND_DRAIN_TIMEOUT`; in that fail-closed case
/// `Fence::value` is left unchanged and no reached/post-signal hooks run.
#[must_use = "a timed-out rewind has not been delivered"]
pub(crate) fn set(this: This, value: u64) -> bool {
    let delivered = set_with_rewind_timeout(this, value, REWIND_DRAIN_TIMEOUT);
    #[cfg(test)]
    if !delivered {
        test_hooks::timed_out();
    }
    delivered
}

fn set_with_rewind_timeout(this: This, value: u64, rewind_timeout: Duration) -> bool {
    let fence = fence(this);
    let mut inline = [0usize; 8];
    let mut inline_len = 0usize;
    let mut overflow: Vec<usize> = Vec::new();
    {
        let mut waiters = Some(fence.waiters.lock().unwrap_or_else(|e| e.into_inner()));
        let prev = fence.value.load(Ordering::Relaxed);
        let clear_rewind = if value < prev {
            // Rewind (`new < prev`): bump `rewind_seq` to odd and drain every
            // in-flight unlocked `SetEvent` targeting this fence before
            // lowering `value`. If a live/unknown slot cannot be drained within
            // `rewind_timeout`, fail closed and keep `prev` so an already
            // revalidated thread cannot deliver a spurious post-rewind wake.
            let n = REWIND_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
            if n == 1 || n.is_power_of_two() {
                tracing::info!(
                    prev,
                    value,
                    total_rewinds = n,
                    "fence: rewind observed (value < prev)"
                );
            }
            fence.rewind_seq.fetch_add(1, Ordering::SeqCst);
            let guard = RewindClearGuard(&fence.rewind_seq);
            if !drain_active_signals_with_timeout(fence, rewind_timeout) {
                drop(guard);
                drop(waiters);
                return false;
            }
            Some(guard)
        } else {
            None
        };
        // Publish `value` and select reached waiters under the same lock so a
        // concurrent D3D12 fence rewind can never let an older signal wake a
        // waiter registered after the rewind.
        fence.value.store(value, Ordering::Release);
        {
            let list = waiters.as_mut().unwrap();
            if !list.is_empty() {
                list.retain(|&(wanted, event)| {
                    let reached = wanted <= value;
                    if reached {
                        if inline_len < inline.len() {
                            inline[inline_len] = event;
                            inline_len += 1;
                        } else {
                            overflow.push(event);
                        }
                    }
                    !reached
                });
            }
        }
        // Advance `rewind_seq` back to even while `waiters` is still held.
        drop(clear_rewind);
        if inline_len > 0 {
            let signaled_unlocked = with_signal_guard(fence, || {
                drop(waiters.take());
                #[cfg(test)]
                test_hooks::before_unlocked_set_signal();
                for &event in inline[..inline_len].iter().chain(overflow.iter()) {
                    set_event(event);
                }
            })
            .is_some();
            if !signaled_unlocked {
                // Thread-local storage is tearing down; `waiters` is still held.
                for &event in inline[..inline_len].iter().chain(overflow.iter()) {
                    set_event(event);
                }
            }
        }
        drop(waiters);
    }
    // Wake `WaitOnAddress` spin-waiters (#4477), blocking null-event waiters,
    // and post-signal hooks strictly after `with_signal_guard` and `waiters`
    // have both been released so no lock is acquired while pinned and fail-closed
    // rewind timeouts never emit spurious wakes.
    wake_address((&raw const fence.value).cast());
    fence.changed.notify_all();
    crate::framewaits::reached(this as usize, value);
    #[cfg(feature = "diagnostics")]
    for &event in inline[..inline_len].iter().chain(overflow.iter()) {
        crate::copystat::fence_set(event);
    }
    true
}
pub(crate) extern "system" fn signal(this: This, value: u64) -> HRESULT {
    if !set(this, value) {
        return E_FAIL;
    }
    #[cfg(test)]
    test_hooks::on_signal_release_held();
    // A queue may have waited for it: what it held runs now.
    crate::queue::release_held(false, crate::queue::Releaser::Fence);
    S_OK
}

extern "system" fn creation_flags(this: This) -> u32 {
    fence(this).flags
}
/// Where the value lives (GPU addresses are CPU addresses).
extern "system" fn gpu_address(this: This) -> u64 {
    (&raw const fence(this).value) as u64
}

/// IUnknown 3, object 4, device child 1, fence 3, fence 1 (2, a console
/// one among them).
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<FENCE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = completed as *const (); // 0x40
    f[9] = set_event_on_completion as *const (); // 0x48
    f[10] = signal as *const (); // 0x50
    f[11] = creation_flags as *const (); // 0x58
    f[12] = gpu_address as *const (); // 0x60
    Table(f)
};

#[cfg(test)]
mod test_hooks {
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::LocalKey;

    type Hook = Box<dyn FnMut()>;

    pub(super) fn after_timeout(f: impl FnMut() + 'static) -> ScopedHook {
        install(&AFTER_TIMEOUT, f)
    }

    pub(super) fn timed_out() {
        fire(&AFTER_TIMEOUT);
    }
    type U64Hook = Box<dyn FnMut(u64)>;

    static WAKE_WATCHER_COUNT: AtomicUsize = AtomicUsize::new(0);
    static WAKE_WATCHERS: Mutex<Vec<(usize, Arc<AtomicUsize>)>> = Mutex::new(Vec::new());

    thread_local! {
        static AFTER_TIMEOUT: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static AFTER_FAST_LOAD: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static BEFORE_FAST_SET_EVENT: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static BEFORE_SLOW_WAITERS_LOCK: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static ON_REWIND_DRAIN_WAIT: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static BEFORE_UNLOCKED_SET_SIGNAL: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static ON_SIGNAL_RELEASE_HELD: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static BEFORE_WAIT_ON_ADDRESS: RefCell<Option<U64Hook>> = const { RefCell::new(None) };
    }

    pub(super) struct WakeWatcher {
        addr: usize,
        count: Arc<AtomicUsize>,
    }

    impl Drop for WakeWatcher {
        fn drop(&mut self) {
            let mut watchers = WAKE_WATCHERS.lock().unwrap_or_else(|e| e.into_inner());
            watchers.retain(|(a, c)| !(*a == self.addr && Arc::ptr_eq(c, &self.count)));
            WAKE_WATCHER_COUNT.fetch_sub(1, Ordering::Release);
        }
    }

    pub(super) fn watch_wake_address(addr: usize) -> (Arc<AtomicUsize>, WakeWatcher) {
        let count = Arc::new(AtomicUsize::new(0));
        WAKE_WATCHER_COUNT.fetch_add(1, Ordering::Release);
        WAKE_WATCHERS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((addr, Arc::clone(&count)));
        (Arc::clone(&count), WakeWatcher { addr, count })
    }

    pub(super) fn on_wake_address(addr: usize) {
        if WAKE_WATCHER_COUNT.load(Ordering::Acquire) == 0 {
            return;
        }
        let watchers = WAKE_WATCHERS.lock().unwrap_or_else(|e| e.into_inner());
        for (watched_addr, count) in watchers.iter() {
            if *watched_addr == addr {
                count.fetch_add(1, Ordering::SeqCst);
            }
        }
    }

    pub(super) struct ScopedHook(&'static LocalKey<RefCell<Option<Hook>>>);

    impl Drop for ScopedHook {
        fn drop(&mut self) {
            let _ = self.0.try_with(|cell| {
                *cell.borrow_mut() = None;
            });
        }
    }

    pub(super) struct ScopedU64Hook(&'static LocalKey<RefCell<Option<U64Hook>>>);

    impl Drop for ScopedU64Hook {
        fn drop(&mut self) {
            let _ = self.0.try_with(|cell| {
                *cell.borrow_mut() = None;
            });
        }
    }

    fn install(key: &'static LocalKey<RefCell<Option<Hook>>>, f: impl FnMut() + 'static) -> ScopedHook {
        key.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(f));
        });
        ScopedHook(key)
    }

    fn fire(key: &'static LocalKey<RefCell<Option<Hook>>>) {
        let _ = key.try_with(|cell| {
            let hook = cell.borrow_mut().take();
            if let Some(mut f) = hook {
                f();
                let mut slot = cell.borrow_mut();
                if slot.is_none() {
                    *slot = Some(f);
                }
            }
        });
    }

    pub(super) fn on_after_fast_load(f: impl FnMut() + 'static) -> ScopedHook {
        install(&AFTER_FAST_LOAD, f)
    }
    pub(super) fn on_before_fast_set_event(f: impl FnMut() + 'static) -> ScopedHook {
        install(&BEFORE_FAST_SET_EVENT, f)
    }
    pub(super) fn on_before_slow_waiters_lock(f: impl FnMut() + 'static) -> ScopedHook {
        install(&BEFORE_SLOW_WAITERS_LOCK, f)
    }
    pub(super) fn on_drain_wait(f: impl FnMut() + 'static) -> ScopedHook {
        install(&ON_REWIND_DRAIN_WAIT, f)
    }
    pub(super) fn on_before_unlocked_set_signal(f: impl FnMut() + 'static) -> ScopedHook {
        install(&BEFORE_UNLOCKED_SET_SIGNAL, f)
    }
    pub(super) fn on_before_wait_on_address(f: impl FnMut(u64) + 'static) -> ScopedU64Hook {
        BEFORE_WAIT_ON_ADDRESS.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(f));
        });
        ScopedU64Hook(&BEFORE_WAIT_ON_ADDRESS)
    }

    pub(super) fn after_fast_load() {
        fire(&AFTER_FAST_LOAD);
    }
    pub(super) fn before_fast_set_event() {
        fire(&BEFORE_FAST_SET_EVENT);
    }
    pub(super) fn before_slow_waiters_lock() {
        fire(&BEFORE_SLOW_WAITERS_LOCK);
    }
    pub(super) fn on_rewind_drain_wait() {
        fire(&ON_REWIND_DRAIN_WAIT);
    }
    pub(super) fn before_unlocked_set_signal() {
        fire(&BEFORE_UNLOCKED_SET_SIGNAL);
    }
    pub(super) fn before_wait_on_address(compared: u64) {
        let _ = BEFORE_WAIT_ON_ADDRESS.try_with(|cell| {
            let hook = cell.borrow_mut().take();
            if let Some(mut f) = hook {
                f(compared);
                let mut slot = cell.borrow_mut();
                if slot.is_none() {
                    *slot = Some(f);
                }
            }
        });
    }

    pub(super) fn install_on_signal_release_held(f: impl FnMut() + 'static) -> ScopedHook {
        install(&ON_SIGNAL_RELEASE_HELD, f)
    }

    pub(super) fn on_signal_release_held() {
        fire(&ON_SIGNAL_RELEASE_HELD);
    }
}

/// Own the creation reference for a queue or relay test.
#[cfg(test)]
pub(crate) fn test_fence(initial: u64) -> FenceRef {
    let mut out = std::ptr::null();
    assert_eq!(create(std::ptr::null(), initial, 0, &FENCE_IIDS[0], &mut out), S_OK);
    FenceRef(out as usize)
}

/// A synthetic live pin, unregistered on drop even if an assertion unwinds.
#[cfg(test)]
pub(crate) fn pin_for_test(this: This) -> impl Drop {
    let slot = ThreadSlotHandle::new();
    slot.0.active_fence.store(this as usize, Ordering::SeqCst);
    slot
}

/// Release the synthetic pin only after the first delivery actually failed.
#[cfg(test)]
pub(crate) fn pin_until_timeout_for_test(this: This) -> impl Drop {
    let mut pin = Some(pin_for_test(this));
    test_hooks::after_timeout(move || {
        assert!(pin.take().is_some(), "delivery timed out again after unpinning");
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::sync::{Arc, mpsc};
    use std::time::{Duration, Instant};

    struct TestFence(This);
    // SAFETY: `Fence` synchronizes all mutable fields via atomics, `Mutex`, and `Condvar`.
    unsafe impl Send for TestFence {}
    unsafe impl Sync for TestFence {}

    impl TestFence {
        fn new(initial: u64) -> Self {
            let mut out: This = std::ptr::null();
            let hr = create(std::ptr::null(), initial, 0, &FENCE_IIDS[0], &mut out);
            assert_eq!(hr, S_OK);
            assert!(!out.is_null());
            Self(out)
        }

        fn ptr(&self) -> This {
            self.0
        }

        /// Waits until exactly `count` null-event callers are blocked in the
        /// fence's wait. Read under `waiters`, which a caller holds from
        /// counting itself until the wait releases it, so each one counted
        /// is waiting on `changed`. The first such call makes the host
        /// device first (see [`HANG_GUARD`]).
        fn wait_until_blocked(&self, count: usize) {
            let fence = fence(self.0);
            let start = std::time::Instant::now();
            loop {
                let waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
                let blocked = fence.blocked.load(Ordering::Relaxed);
                drop(waiters);
                if blocked == count {
                    return;
                }
                assert!(
                    start.elapsed() < HANG_GUARD,
                    "{blocked} waiters blocked after {HANG_GUARD:?}, wanted {count}"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    impl Drop for TestFence {
        fn drop(&mut self) {
            release(self.0);
        }
    }

    #[derive(Clone, Copy)]
    struct SendEvent(usize);
    impl SendEvent {
        fn as_ptr(self) -> *mut c_void {
            self.0 as *mut c_void
        }
    }

    fn wait_until_true(flag: &AtomicBool, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        while !flag.load(Ordering::Acquire) {
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        true
    }

    /// How long a waiter may take to return once its value is reached
    /// before the test calls it hung. Only a guard against a hang: the
    /// first null-event wait in the process makes the host device
    /// (`crate::host::settle_for_fence`), which a loaded runner has taken
    /// seconds for, so no test asserts how soon a waiter returns.
    const HANG_GUARD: Duration = Duration::from_secs(120);

    /// A thread blocked in `SetEventOnCompletion(target, NULL)`.
    struct Waiter {
        target: u64,
        returned: mpsc::Receiver<HRESULT>,
    }

    impl Waiter {
        fn spawn(f: &Arc<TestFence>, target: u64) -> Self {
            let f = Arc::clone(f);
            let (send, returned) = mpsc::channel();
            std::thread::spawn(move || {
                let hr = set_event_on_completion(f.ptr(), target, std::ptr::null_mut());
                let _ = send.send(hr);
            });
            Self { target, returned }
        }

        /// The call has not returned. Only meaningful once the waiter has
        /// blocked ([`TestFence::wait_until_blocked`]): before that it
        /// passes whatever the fence does. A fence that woke it early may
        /// not have returned yet; [`Self::short_while`] gives it the chance.
        fn assert_blocked(&self) {
            assert!(
                matches!(self.returned.try_recv(), Err(mpsc::TryRecvError::Empty)),
                "the waiter for {} returned before the fence reached it",
                self.target
            );
        }

        /// The call returns S_OK; waits for it.
        fn assert_returns_ok(&self) {
            match self.returned.recv_timeout(HANG_GUARD) {
                Ok(hr) => assert_eq!(hr, S_OK),
                Err(mpsc::RecvTimeoutError::Timeout) => panic!(
                    "the waiter for {} still blocked {HANG_GUARD:?} after the fence reached it",
                    self.target
                ),
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    panic!("the waiter for {} panicked", self.target)
                }
            }
        }

        /// Time for a waiter woken too early to return, before
        /// [`Self::assert_blocked`]. A fence that wakes no one early never
        /// fails on it, however long a thread is held up.
        fn short_while() {
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    #[test]
    fn null_event_returns_immediately_when_value_already_reached() {
        let f = TestFence::new(5);
        assert_eq!(set_event_on_completion(f.ptr(), 5, std::ptr::null_mut()), S_OK);
        assert_eq!(set_event_on_completion(f.ptr(), 3, std::ptr::null_mut()), S_OK);
    }

    #[test]
    fn null_event_blocks_until_set_reaches_target_value() {
        let f = Arc::new(TestFence::new(0));
        let waiter = Waiter::spawn(&f, 5);
        f.wait_until_blocked(1);

        // Intermediate value below target must not unblock the waiter.
        assert!(set(f.ptr(), 3));
        Waiter::short_while();
        waiter.assert_blocked();

        assert!(set(f.ptr(), 5));
        waiter.assert_returns_ok();
    }

    #[test]
    fn null_event_wakes_multiple_waiters_at_their_respective_thresholds() {
        let f = Arc::new(TestFence::new(0));
        let w3 = Waiter::spawn(&f, 3);
        let w5a = Waiter::spawn(&f, 5);
        let w5b = Waiter::spawn(&f, 5);
        f.wait_until_blocked(3);

        assert!(set(f.ptr(), 3));
        w3.assert_returns_ok();
        Waiter::short_while();
        w5a.assert_blocked();
        w5b.assert_blocked();

        assert!(set(f.ptr(), 5));
        w5a.assert_returns_ok();
        w5b.assert_returns_ok();
    }

    #[test]
    fn null_event_does_not_lose_signal_between_initial_check_and_wait() {
        // Exercises the window between the initial unlocked check and entering
        // `Condvar::wait` (including confirming `settle` runs without holding
        // `waiters`, so calling `set` inside or concurrently with `settle`
        // cannot deadlock or lose the wakeup).
        let f = Arc::new(TestFence::new(0));
        let settle_calls = AtomicUsize::new(0);
        let ptr = f.ptr();
        let hr = fence(ptr).wait_null_event_with(7, || {
            settle_calls.fetch_add(1, Ordering::Relaxed);
            assert!(set(ptr, 7));
        });
        assert_eq!(hr, S_OK);
        assert_eq!(settle_calls.load(Ordering::Relaxed), 1);

        // Repeated concurrent check-to-wait stress rounds: signaller races
        // directly against the waiter entering `wait_null_event_with`.
        for round in 1..=64u64 {
            let target = 10 + round;
            let f_s = Arc::clone(&f);
            let signaller = std::thread::spawn(move || {
                assert!(set(f_s.ptr(), target));
            });
            let hr = fence(f.ptr()).wait_null_event_with(target, || {
                std::thread::yield_now();
            });
            assert_eq!(hr, S_OK);
            signaller.join().unwrap();
        }
    }

    #[test]
    fn non_null_event_registration_and_signal_behavior_unchanged() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let f = TestFence::new(1);
        // SAFETY: creating an unnamed manual-reset Win32 event.
        let ev_already = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        let ev_later = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert!(!ev_already.is_null() && !ev_later.is_null());

        assert_eq!(set_event_on_completion(f.ptr(), 1, ev_already), S_OK);
        assert_eq!(unsafe { WaitForSingleObject(ev_already, 0) }, WAIT_OBJECT_0);

        assert_eq!(set_event_on_completion(f.ptr(), 4, ev_later), S_OK);
        assert_eq!(unsafe { WaitForSingleObject(ev_later, 0) }, WAIT_TIMEOUT);

        assert!(set(f.ptr(), 4));
        assert_eq!(unsafe { WaitForSingleObject(ev_later, 1000) }, WAIT_OBJECT_0);

        unsafe {
            CloseHandle(ev_already);
            CloseHandle(ev_later);
        }
    }

    #[test]
    fn fast_path_signals_immediately_without_queuing_waiters() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let f = TestFence::new(10);
        // SAFETY: manual-reset Win32 event.
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert!(!event.is_null());

        assert_eq!(set_event_on_completion(f.ptr(), 10, event), S_OK);
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(set_event_on_completion(f.ptr(), 5, std::ptr::null_mut()), S_OK);
        assert!(fence(f.ptr()).waiters.lock().unwrap().is_empty());
        assert_eq!(fence(f.ptr()).rewind_seq.load(Ordering::Acquire), 0);

        unsafe { CloseHandle(event) };
    }

    #[test]
    fn set_and_set_event_on_completion_race_never_loses_wakeup() {
        use std::sync::Barrier;
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, ResetEvent, WaitForSingleObject};

        const ITERS: u64 = 5_000;
        let f = Arc::new(TestFence::new(0));
        // SAFETY: creating a manual-reset Win32 event.
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert!(!event.is_null());

        let ready = Arc::new(Barrier::new(2));
        let done_step = Arc::new(Barrier::new(2));

        let f_sig = Arc::clone(&f);
        let r_sig = Arc::clone(&ready);
        let d_sig = Arc::clone(&done_step);
        let signaler = std::thread::spawn(move || {
            for target in 1..=ITERS {
                r_sig.wait();
                assert!(set(f_sig.ptr(), target));
                d_sig.wait();
            }
        });

        for target in 1..=ITERS {
            // SAFETY: valid event handle.
            unsafe { ResetEvent(event) };
            ready.wait();
            assert_eq!(set_event_on_completion(f.ptr(), target, event), S_OK);
            // SAFETY: valid event handle; must become signaled promptly with zero lost wakeups.
            let waited = unsafe { WaitForSingleObject(event, 5_000) };
            assert_eq!(waited, WAIT_OBJECT_0, "lost fence wakeup at target {target}");
            done_step.wait();
        }

        signaler.join().unwrap();
        // SAFETY: valid event handle.
        unsafe { CloseHandle(event) };
        assert!(fence(f.ptr()).waiters.lock().unwrap().is_empty());
        assert_eq!(fence(f.ptr()).rewind_seq.load(Ordering::Acquire), 0);
    }

    #[test]
    fn rewind_never_wakes_waiter_registered_after_rewind() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let f = TestFence::new(0);
        // SAFETY: manual-reset Win32 event.
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert!(!event.is_null());

        assert!(set(f.ptr(), 9));
        assert!(set(f.ptr(), 3));
        assert_eq!(set_event_on_completion(f.ptr(), 8, event), S_OK);
        // Must remain unsignaled after rewind to 3.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_TIMEOUT);

        assert!(set(f.ptr(), 8));
        assert_eq!(unsafe { WaitForSingleObject(event, 1_000) }, WAIT_OBJECT_0);
        assert_eq!(fence(f.ptr()).rewind_seq.load(Ordering::Acquire) & 1, 0);
        unsafe { CloseHandle(event) };
    }

    #[test]
    fn concurrent_rewind_after_fast_path_load_never_signals_stale_event() {
        use std::sync::Barrier;
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let f = Arc::new(TestFence::new(9));
        // SAFETY: manual-reset Win32 event.
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert!(!event.is_null());
        let ev = SendEvent(event as usize);

        let fast_loaded = Arc::new(Barrier::new(2));
        let rewind_finished = Arc::new(Barrier::new(2));

        let f_w = Arc::clone(&f);
        let b_loaded = Arc::clone(&fast_loaded);
        let b_rewound = Arc::clone(&rewind_finished);
        let waiter = std::thread::spawn(move || {
            let _hook = test_hooks::on_after_fast_load(move || {
                // Fast path observed stale pre-rewind value `9 >= 8`; pause
                // while main thread rewinds to `3` and returns.
                b_loaded.wait();
                b_rewound.wait();
            });
            assert_eq!(set_event_on_completion(f_w.ptr(), 8, ev.as_ptr()), S_OK);
        });

        fast_loaded.wait();
        assert!(set(f.ptr(), 3));
        assert_eq!(value(f.ptr()), 3);
        rewind_finished.wait();
        waiter.join().unwrap();

        // Waiter must have re-checked after the rewind, left `event` unsignaled,
        // and registered `(8, event)` under `waiters`.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_TIMEOUT);
        assert_eq!(fence(f.ptr()).waiters.lock().unwrap().len(), 1);

        assert!(set(f.ptr(), 8));
        assert_eq!(unsafe { WaitForSingleObject(event, 1_000) }, WAIT_OBJECT_0);
        assert!(fence(f.ptr()).waiters.lock().unwrap().is_empty());
        assert_eq!(fence(f.ptr()).rewind_seq.load(Ordering::Acquire) & 1, 0);
        unsafe { CloseHandle(event) };
    }

    #[test]
    fn concurrent_rewind_drains_in_flight_fast_path_signal_before_returning() {
        use std::sync::Barrier;
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
        use windows_sys::Win32::System::Threading::{CreateEventW, ResetEvent, WaitForSingleObject};

        let f = Arc::new(TestFence::new(9));
        // SAFETY: manual-reset Win32 event.
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert!(!event.is_null());
        let ev = SendEvent(event as usize);

        let before_signal = Arc::new(Barrier::new(2));
        let release_signal = Arc::new(Barrier::new(2));
        let drain_entered = Arc::new(Barrier::new(2));
        let rewind_done = Arc::new(AtomicBool::new(false));

        let f_fast = Arc::clone(&f);
        let b_sig = Arc::clone(&before_signal);
        let b_rel = Arc::clone(&release_signal);
        let fast_thread = std::thread::spawn(move || {
            let _hook = test_hooks::on_before_fast_set_event(move || {
                // Fast path pinned its `ThreadSlot` and re-validated `9 >= 8`;
                // pause right before calling `SetEvent`.
                b_sig.wait();
                b_rel.wait();
            });
            assert_eq!(set_event_on_completion(f_fast.ptr(), 8, ev.as_ptr()), S_OK);
        });

        before_signal.wait();

        let f_rew = Arc::clone(&f);
        let b_drain = Arc::clone(&drain_entered);
        let done_rew = Arc::clone(&rewind_done);
        let rewinder = std::thread::spawn(move || {
            let notified = AtomicBool::new(false);
            let _hook = test_hooks::on_drain_wait(move || {
                if !notified.swap(true, Ordering::AcqRel) {
                    b_drain.wait();
                }
            });
            assert!(set(f_rew.ptr(), 3));
            done_rew.store(true, Ordering::Release);
        });

        // Deterministically observe that `set(3)` is blocked draining the
        // in-flight fast-path signal and has neither lowered `value` nor returned.
        drain_entered.wait();
        assert!(!rewind_done.load(Ordering::Acquire));
        assert_eq!(value(f.ptr()), 9);

        // Release `fast_thread` to complete `SetEvent` and exit its slot.
        release_signal.wait();
        rewinder.join().unwrap();

        // Once `set(3)` returns, the pre-rewind `SetEvent` has already completed;
        // resetting `event` immediately after `set(3)` observes no late signal.
        assert_eq!(value(f.ptr()), 3);
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        unsafe { ResetEvent(event) };

        fast_thread.join().unwrap();
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_TIMEOUT);
        assert!(fence(f.ptr()).waiters.lock().unwrap().is_empty());
        assert_eq!(fence(f.ptr()).rewind_seq.load(Ordering::Acquire) & 1, 0);
        unsafe { CloseHandle(event) };
    }

    #[test]
    fn concurrent_rewind_after_fast_path_load_null_event_rechecks_under_lock() {
        use std::sync::Barrier;

        // Case 1: rewind 9 -> 3 while null-event caller waits for 8 => must not
        // return stale `S_OK`; must block until `set(8)` reaches target.
        {
            let f = Arc::new(TestFence::new(9));
            let loaded = Arc::new(Barrier::new(2));
            let rewound = Arc::new(Barrier::new(2));
            let done = Arc::new(AtomicBool::new(false));

            let (f_w, b_l, b_r, done_w) = (
                Arc::clone(&f),
                Arc::clone(&loaded),
                Arc::clone(&rewound),
                Arc::clone(&done),
            );
            let caller = std::thread::spawn(move || {
                let _hook = test_hooks::on_after_fast_load(move || {
                    b_l.wait();
                    b_r.wait();
                });
                let hr = set_event_on_completion(f_w.ptr(), 8, std::ptr::null_mut());
                done_w.store(true, Ordering::Release);
                hr
            });

            loaded.wait();
            assert!(set(f.ptr(), 3));
            rewound.wait();
            f.wait_until_blocked(1);

            // Intermediate value below 8 must keep the caller blocked.
            assert!(set(f.ptr(), 7));
            Waiter::short_while();
            assert!(!done.load(Ordering::Acquire));

            assert!(set(f.ptr(), 8));
            assert!(wait_until_true(&done, HANG_GUARD));
            assert_eq!(caller.join().unwrap(), S_OK);
            assert_eq!(fence(f.ptr()).rewind_seq.load(Ordering::Acquire) & 1, 0);
        }

        // Case 2: rewind 9 -> 3 while null-event caller waits for 2 => still
        // returns `S_OK` after locked re-check without calling `settle`.
        {
            let f = Arc::new(TestFence::new(9));
            let loaded = Arc::new(Barrier::new(2));
            let rewound = Arc::new(Barrier::new(2));
            let settle_calls = Arc::new(AtomicUsize::new(0));

            let (f_w, b_l, b_r, sc) = (
                Arc::clone(&f),
                Arc::clone(&loaded),
                Arc::clone(&rewound),
                Arc::clone(&settle_calls),
            );
            let caller = std::thread::spawn(move || {
                let _hook = test_hooks::on_after_fast_load(move || {
                    b_l.wait();
                    b_r.wait();
                });
                fence(f_w.ptr()).wait_null_event_with(2, || {
                    sc.fetch_add(1, Ordering::Relaxed);
                })
            });

            loaded.wait();
            assert!(set(f.ptr(), 3));
            rewound.wait();
            assert_eq!(caller.join().unwrap(), S_OK);
            assert_eq!(settle_calls.load(Ordering::Relaxed), 0);
            assert_eq!(fence(f.ptr()).rewind_seq.load(Ordering::Acquire) & 1, 0);
        }
    }

    #[test]
    fn concurrent_rewind_drains_in_flight_unlocked_set_wakeup() {
        use std::sync::Barrier;
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
        use windows_sys::Win32::System::Threading::{CreateEventW, ResetEvent, WaitForSingleObject};

        let f = Arc::new(TestFence::new(0));
        // SAFETY: manual-reset Win32 event.
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert!(!event.is_null());

        assert_eq!(set_event_on_completion(f.ptr(), 8, event), S_OK);
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_TIMEOUT);

        let before_signal = Arc::new(Barrier::new(2));
        let release_signal = Arc::new(Barrier::new(2));
        let drain_entered = Arc::new(Barrier::new(2));
        let rewind_done = Arc::new(AtomicBool::new(false));

        let f_sig = Arc::clone(&f);
        let b_sig = Arc::clone(&before_signal);
        let b_rel = Arc::clone(&release_signal);
        let signaler = std::thread::spawn(move || {
            let _hook = test_hooks::on_before_unlocked_set_signal(move || {
                b_sig.wait();
                b_rel.wait();
            });
            assert!(set(f_sig.ptr(), 9));
        });

        before_signal.wait();

        let f_rew = Arc::clone(&f);
        let b_drain = Arc::clone(&drain_entered);
        let done_rew = Arc::clone(&rewind_done);
        let rewinder = std::thread::spawn(move || {
            let notified = AtomicBool::new(false);
            let _hook = test_hooks::on_drain_wait(move || {
                if !notified.swap(true, Ordering::AcqRel) {
                    b_drain.wait();
                }
            });
            assert!(set(f_rew.ptr(), 3));
            done_rew.store(true, Ordering::Release);
        });

        drain_entered.wait();
        assert!(!rewind_done.load(Ordering::Acquire));
        assert_eq!(value(f.ptr()), 9);

        release_signal.wait();
        rewinder.join().unwrap();

        assert_eq!(value(f.ptr()), 3);
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        unsafe { ResetEvent(event) };

        signaler.join().unwrap();
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_TIMEOUT);
        assert_eq!(fence(f.ptr()).rewind_seq.load(Ordering::Acquire) & 1, 0);
        unsafe { CloseHandle(event) };
    }

    #[test]
    fn drain_skips_terminated_thread_slot_via_thread_synchronize() {
        // Simulate a thread terminated (e.g. `TerminateThread` during detach)
        // while its `ThreadSlot` still held a pin to `f` and TLS destructors
        // never ran: `drain_active_signals` must detect the exited thread via
        // `THREAD_SYNCHRONIZE`, scrub `active_fence`, prune the slot, and
        // finish promptly instead of spinning forever.
        let f = TestFence::new(10);
        let fence_addr = f.ptr() as usize;

        let handle_val: usize = std::thread::spawn(open_current_thread_sync_handle)
            .join()
            .unwrap();
        assert_ne!(handle_val, 0, "OpenThread(THREAD_SYNCHRONIZE) should succeed");

        let abandoned = Arc::new(ThreadSlot {
            active_fence: AtomicUsize::new(fence_addr),
            thread_handle: handle_val,
        });
        SIGNAL_SLOTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Arc::clone(&abandoned));
        let _registration = ThreadSlotHandle(Arc::clone(&abandoned));

        let start = Instant::now();
        assert!(set(f.ptr(), 3));
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "rewind drain must not spin on an exited thread slot"
        );
        assert_eq!(value(f.ptr()), 3);
        assert_eq!(abandoned.active_fence.load(Ordering::Acquire), 0);
        let still_registered = SIGNAL_SLOTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|s| Arc::ptr_eq(s, &abandoned));
        assert!(!still_registered, "terminated thread slot must be pruned");
    }

    #[test]
    fn drain_timeout_fails_closed_without_lowering_value_or_scrubbing_live_slot() {
        // If `OpenThread` had failed (`thread_handle == 0`) or a live thread is
        // preempted longer than the bounded drain timeout, `drain_active_signals`
        // must fail closed: return `false`, leave the slot's pin untouched, and
        // refuse to lower `Fence::value` so no preempted thread can produce a
        // spurious post-rewind completion.
        let f = TestFence::new(10);
        let fence_addr = f.ptr() as usize;

        let pinned = Arc::new(ThreadSlot {
            active_fence: AtomicUsize::new(fence_addr),
            thread_handle: 0,
        });
        SIGNAL_SLOTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Arc::clone(&pinned));
        let _registration = ThreadSlotHandle(Arc::clone(&pinned));

        let start = Instant::now();
        assert!(
            !drain_active_signals_with_timeout(fence(f.ptr()), Duration::from_millis(20)),
            "unverified pinned slot must report drain timeout"
        );
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "bounded drain fallback must return promptly"
        );
        assert_eq!(
            pinned.active_fence.load(Ordering::Acquire),
            fence_addr,
            "timeout must not scrub a slot whose thread was not confirmed exited"
        );

        let start_set = Instant::now();
        assert!(
            !set_with_rewind_timeout(f.ptr(), 3, Duration::from_millis(20)),
            "rewind fail-closed must return false when drain times out"
        );
        assert!(
            start_set.elapsed() < Duration::from_secs(1),
            "rewind fail-closed must return promptly"
        );
        assert_eq!(
            value(f.ptr()),
            10,
            "rewind must keep previous fence value when drain times out"
        );
        assert_eq!(
            fence(f.ptr()).rewind_seq.load(Ordering::Acquire) & 1,
            0,
            "rewind_seq must return to even after fail-closed rewind"
        );
        assert_eq!(pinned.active_fence.load(Ordering::Acquire), fence_addr);

        drop(_registration);
    }

    #[test]
    fn signal_rewind_timeout_fails_closed_without_releasing_held() {
        // Public COM `signal()` boundary: when a rewind cannot drain an
        // unverified live signal slot within `REWIND_DRAIN_TIMEOUT`, `signal()`
        // must fail closed with `E_FAIL`, preserve `Fence::value`, and must
        // NOT invoke `queue::release_held`.
        let f = TestFence::new(10);
        let fence_addr = f.ptr() as usize;

        let pinned = Arc::new(ThreadSlot {
            active_fence: AtomicUsize::new(fence_addr),
            thread_handle: 0,
        });
        SIGNAL_SLOTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Arc::clone(&pinned));
        let _registration = ThreadSlotHandle(Arc::clone(&pinned));

        let release_held_calls = Arc::new(AtomicUsize::new(0));
        let calls_hook = Arc::clone(&release_held_calls);
        let _hook = test_hooks::install_on_signal_release_held(move || {
            calls_hook.fetch_add(1, Ordering::SeqCst);
        });

        let hr = signal(f.ptr(), 3);
        assert_eq!(
            hr, E_FAIL,
            "public signal() must return E_FAIL on rewind drain timeout"
        );
        assert_eq!(
            value(f.ptr()),
            10,
            "public signal() must keep previous value on rewind drain timeout"
        );
        assert_eq!(
            release_held_calls.load(Ordering::SeqCst),
            0,
            "public signal() must not call queue::release_held on fail-closed timeout"
        );
        assert_eq!(fence(f.ptr()).rewind_seq.load(Ordering::Acquire) & 1, 0);

        drop(_registration);

        // Once the live slot is cleared, the rewind succeeds cleanly and releases held work.
        assert_eq!(signal(f.ptr(), 3), S_OK);
        assert_eq!(value(f.ptr()), 3);
        assert_eq!(release_held_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn release_scrubs_stale_fence_pin_before_free() {
        // Before `Box<Fence>` is freed, `release()` must scrub any matching
        // `active_fence == fence_addr` pin so heap address reuse cannot
        // inherit a stale pin from a terminated thread.
        let mut out: This = std::ptr::null();
        let hr = create(std::ptr::null(), 5, 0, &FENCE_IIDS[0], &mut out);
        assert_eq!(hr, S_OK);
        let fence_addr = out as usize;

        let stale = Arc::new(ThreadSlot {
            active_fence: AtomicUsize::new(fence_addr),
            thread_handle: 0,
        });
        SIGNAL_SLOTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Arc::clone(&stale));
        let _registration = ThreadSlotHandle(Arc::clone(&stale));

        assert_eq!(release(out), 0);
        assert_eq!(
            stale.active_fence.load(Ordering::Acquire),
            0,
            "fence::release must scrub stale active_fence before freeing Box<Fence>"
        );

        drop(_registration);
    }

    #[test]
    fn rewind_drain_shares_one_deadline_across_slots() {
        let f = TestFence::new(10);
        let first = ThreadSlotHandle::new();
        let second = ThreadSlotHandle::new();
        let addr = f.ptr() as usize;
        first.0.active_fence.store(addr, Ordering::SeqCst);
        second.0.active_fence.store(addr, Ordering::SeqCst);
        let mut calls = 0;
        let drained = drain_active_signals_until(fence(f.ptr()), Duration::from_millis(250), || {
            calls += 1;
            if calls == 1 {
                first.0.active_fence.store(0, Ordering::Release);
                Duration::from_millis(200)
            } else {
                assert_eq!(calls, 2, "second slot must not receive a fresh budget");
                Duration::from_millis(250)
            }
        });
        assert!(!drained);
        assert_eq!(calls, 2);
        assert_eq!(second.0.active_fence.load(Ordering::Acquire), addr);
        drop(second);
        assert!(drain_active_signals_with_timeout(fence(f.ptr()), Duration::ZERO));
    }

    #[test]
    fn rewind_sequence_tracks_strict_decreases_only() {
        let f = TestFence::new(5);
        // Other tests can rewind other fences concurrently.
        let seq = || fence(f.ptr()).rewind_seq.load(Ordering::Acquire);
        let before = seq();
        assert!(set(f.ptr(), 5));
        assert!(set(f.ptr(), 9));
        assert_eq!(seq(), before, "monotonic updates must not start a rewind");
        assert!(set(f.ptr(), 4));
        assert!(
            seq() == before + 2,
            "strict rewind must enter and leave one rewind epoch"
        );
    }

    #[test]
    fn waiter_registering_during_rewind_over_wait_on_address_gets_correct_wake() {
        use std::sync::{Condvar, Mutex};
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        const CONDVAR_TIMEOUT: Duration = Duration::from_secs(2);

        struct RewindTestGuard {
            gate: Arc<(Mutex<(bool, bool)>, Condvar)>,
            pinned: Arc<ThreadSlot>,
            stop: Arc<AtomicBool>,
            fence_addr: usize,
            event: usize,
            rewinder: Option<std::thread::JoinHandle<()>>,
            event_waiter: Option<std::thread::JoinHandle<()>>,
            addr_waiter: Option<std::thread::JoinHandle<Vec<u64>>>,
        }

        impl Drop for RewindTestGuard {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::Release);
                {
                    let (lock, cv) = &*self.gate;
                    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    st.1 = true;
                    cv.notify_all();
                }
                self.pinned.active_fence.store(0, Ordering::Release);
                wake_address(self.fence_addr as *const c_void);
                if let Some(h) = self.rewinder.take() {
                    let _ = h.join();
                }
                if let Some(h) = self.event_waiter.take() {
                    let _ = h.join();
                }
                if let Some(h) = self.addr_waiter.take() {
                    let _ = h.join();
                }
                SIGNAL_SLOTS
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .retain(|s| !Arc::ptr_eq(s, &self.pinned));
                if self.event != 0 {
                    unsafe { CloseHandle(self.event as *mut c_void) };
                }
            }
        }

        fn wait_until<T>(
            pair: &(Mutex<T>, Condvar),
            mut pred: impl FnMut(&T) -> bool,
            what: &str,
        ) {
            let (lock, cv) = pair;
            let deadline = Instant::now() + CONDVAR_TIMEOUT;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            while !pred(&st) {
                let remaining = deadline.saturating_duration_since(Instant::now());
                assert!(!remaining.is_zero(), "timed out waiting for {what}");
                let (next, res) = cv.wait_timeout(st, remaining).unwrap_or_else(|e| e.into_inner());
                st = next;
                assert!(!res.timed_out() || pred(&st), "timed out waiting for {what}");
            }
        }

        // Declared before `guard` so `guard` drops first and joins every worker
        // thread before `TestFence` frees `Fence::value`.
        let f = TestFence::new(10);
        let fence_addr = gpu_address(f.ptr()) as usize;
        let ptr_val = f.ptr() as usize;
        let (wake_calls, _wake_watcher) = test_hooks::watch_wake_address(fence_addr);

        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert!(!event.is_null());

        let pinned = Arc::new(ThreadSlot {
            active_fence: AtomicUsize::new(ptr_val),
            thread_handle: 0,
        });
        SIGNAL_SLOTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Arc::clone(&pinned));
        let _registration = ThreadSlotHandle(Arc::clone(&pinned));

        let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let mut guard = RewindTestGuard {
            gate: Arc::clone(&gate),
            pinned: Arc::clone(&pinned),
            stop: Arc::clone(&stop),
            fence_addr,
            event: event as usize,
            rewinder: None,
            event_waiter: None,
            addr_waiter: None,
        };

        let gate_hook = Arc::clone(&gate);
        let pinned_hook = Arc::clone(&pinned);
        let stop_rewinder = Arc::clone(&stop);
        let gate_timed_out = Arc::new(AtomicBool::new(false));
        let gate_timed_out_hook = Arc::clone(&gate_timed_out);
        guard.rewinder = Some(std::thread::spawn(move || {
            let _hook = test_hooks::on_drain_wait(move || {
                let (lock, cv) = &*gate_hook;
                let deadline = Instant::now() + CONDVAR_TIMEOUT;
                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                st.0 = true;
                cv.notify_all();
                while !st.1 && !stop_rewinder.load(Ordering::Acquire) {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        gate_timed_out_hook.store(true, Ordering::Release);
                        break;
                    }
                    let (next, res) = cv.wait_timeout(st, remaining).unwrap_or_else(|e| e.into_inner());
                    st = next;
                    if res.timed_out() && !st.1 && !stop_rewinder.load(Ordering::Acquire) {
                        gate_timed_out_hook.store(true, Ordering::Release);
                        break;
                    }
                }
                pinned_hook.active_fence.store(0, Ordering::Release);
            });
            assert!(set(ptr_val as This, 3));
        }));

        // Wait until `set(3)` is paused mid-rewind inside `drain_active_signals`.
        wait_until(&gate, |st| st.0, "rewinder drain pause");
        assert_eq!(fence(f.ptr()).rewind_seq.load(Ordering::Acquire) & 1, 1);
        assert_eq!(wake_calls.load(Ordering::SeqCst), 0);

        // Register a COM event waiter and handshake deterministically on the slow
        // registration path (past the lock-free `rewind_seq` pre-screen, about to
        // lock `fence.waiters` held by `rewinder`).
        let ev_val = event as usize;
        let com_slow = Arc::new((Mutex::new(false), Condvar::new()));
        let com_slow_hook = Arc::clone(&com_slow);
        guard.event_waiter = Some(std::thread::spawn(move || {
            let _hook = test_hooks::on_before_slow_waiters_lock(move || {
                let (lock, cv) = &*com_slow_hook;
                *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
                cv.notify_all();
            });
            assert_eq!(
                set_event_on_completion(ptr_val as This, 8, ev_val as *mut c_void),
                S_OK
            );
        }));

        wait_until(&com_slow, |entered| *entered, "COM waiter entering slow path");

        // Concurrently wait over `WaitOnAddress` for value >= 8, recording the
        // compared value passed to `wait_on_address` (`(saw_cmp_10, saw_3, saw_cmp_3)`).
        let addr_state = Arc::new((Mutex::new((false, false, false)), Condvar::new()));
        let addr_state_t = Arc::clone(&addr_state);
        let stop_addr = Arc::clone(&stop);
        guard.addr_waiter = Some(std::thread::spawn(move || -> Vec<u64> {
            let addr = fence_addr as *const AtomicU64;
            let mut observed = unsafe { &*addr }.load(Ordering::Acquire);
            assert_eq!(observed, 10);
            let mut seen = Vec::new();
            let hook_state = Arc::clone(&addr_state_t);
            let _wait_hook = test_hooks::on_before_wait_on_address(move |compared| {
                let (lock, cv) = &*hook_state;
                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                if compared == 10 {
                    st.0 = true;
                } else if compared == 3 {
                    st.2 = true;
                }
                cv.notify_all();
            });
            while !stop_addr.load(Ordering::Acquire) {
                // SAFETY: `addr` points to `Fence::value`, live until `guard` joins before `f` drops.
                let woken = unsafe {
                    wait_on_address(
                        addr.cast(),
                        (&raw const observed).cast(),
                        std::mem::size_of::<u64>(),
                        2_000,
                    )
                };
                if stop_addr.load(Ordering::Acquire) {
                    return seen;
                }
                assert!(woken, "WaitOnAddress must wake rather than time out");
                let now = unsafe { &*addr }.load(Ordering::Acquire);
                if now != observed {
                    seen.push(now);
                    observed = now;
                    if now == 3 {
                        let (lock, cv) = &*addr_state_t;
                        lock.lock().unwrap_or_else(|e| e.into_inner()).1 = true;
                        cv.notify_all();
                    }
                }
                if seen.contains(&3) && observed >= 8 {
                    return seen;
                }
            }
            seen
        }));

        // Wait until `addr_waiter` enters `wait_on_address` comparing against 10.
        wait_until(&addr_state, |st| st.0, "WaitOnAddress entering with cmp=10");

        // Release rewind; `rewinder` must call `WakeByAddressAll` once and both
        // waiters must stay unreached for target 8 at `value == 3`.
        {
            let (lock, cv) = &*gate;
            lock.lock().unwrap_or_else(|e| e.into_inner()).1 = true;
            cv.notify_all();
        }
        guard.rewinder.take().unwrap().join().unwrap();
        assert!(
            !gate_timed_out.load(Ordering::Acquire),
            "rewinder drain gate timed out before main released it"
        );
        guard.event_waiter.take().unwrap().join().unwrap();
        assert_eq!(value(f.ptr()), 3);
        assert_eq!(wake_calls.load(Ordering::SeqCst), 1);
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_TIMEOUT);

        // Wait until `addr_waiter` has both observed rewound value `3` AND entered
        // `wait_on_address` comparing against `3` before publishing `8`.
        wait_until(
            &addr_state,
            |st| st.1 && st.2,
            "WaitOnAddress observing 3 and re-entering with cmp=3",
        );

        // Post-rewind signal to 8 must wake both the COM waiter and the WaitOnAddress waiter.
        assert_eq!(signal(f.ptr(), 8), S_OK);
        assert_eq!(wake_calls.load(Ordering::SeqCst), 2);
        assert_eq!(unsafe { WaitForSingleObject(event, 1_000) }, WAIT_OBJECT_0);
        let seen = guard.addr_waiter.take().unwrap().join().unwrap();
        assert!(seen.contains(&3), "WaitOnAddress waiter should observe rewind 3: {seen:?}");
        assert_eq!(seen.last().copied(), Some(8));
    }

    #[test]
    fn failed_rewind_drain_releases_no_held_queue_work_and_keeps_wait_on_address_quiet() {
        use crate::queue::{QueueDesc, create as queue_create};

        let f = TestFence::new(10);
        let progress = TestFence::new(0);
        let fence_addr = f.ptr() as usize;
        let wake_addr = gpu_address(f.ptr()) as usize;
        let (wake_calls, _wake_watcher) = test_hooks::watch_wake_address(wake_addr);

        // Hold real queue work behind `f`: queue waits for `f >= 12` before signaling `progress = 99`.
        // SAFETY: `QueueDesc` is `#[repr(C)]` of four 32-bit integers (`kind=0`).
        let desc: QueueDesc = unsafe { std::mem::zeroed() };
        let queue_iid = crate::object::guid(
            0x0ec870a6,
            0x5d7e,
            0x4c22,
            [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
        );
        let mut q: This = std::ptr::null();
        assert_eq!(queue_create(std::ptr::null(), &raw const desc, &queue_iid, &mut q), S_OK);
        let q_signal: extern "system" fn(This, This, u64) -> HRESULT =
            unsafe { std::mem::transmute(*(*q).table().add(14)) };
        let q_wait: extern "system" fn(This, This, u64) -> HRESULT =
            unsafe { std::mem::transmute(*(*q).table().add(15)) };
        assert_eq!(q_wait(q, f.ptr(), 12), S_OK);
        assert_eq!(q_signal(q, progress.ptr(), 99), S_OK);
        assert_eq!(value(progress.ptr()), 0);

        // Pin an unverified slot so rewind `10 -> 3` runs the full drain timeout
        // (`REWIND_DRAIN_TIMEOUT`) and fails closed.
        let pinned = Arc::new(ThreadSlot {
            active_fence: AtomicUsize::new(fence_addr),
            thread_handle: 0,
        });
        SIGNAL_SLOTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Arc::clone(&pinned));
        let _registration = ThreadSlotHandle(Arc::clone(&pinned));

        let release_held_calls = Arc::new(AtomicUsize::new(0));
        let calls_hook = Arc::clone(&release_held_calls);
        let _hook = test_hooks::install_on_signal_release_held(move || {
            calls_hook.fetch_add(1, Ordering::SeqCst);
        });

        // Fail-closed rewind across the full drain period must return E_FAIL,
        // leave fence at 10, release NO held queue work, and emit ZERO
        // `WakeByAddressAll` calls.
        assert_eq!(signal(f.ptr(), 3), E_FAIL);
        assert_eq!(value(f.ptr()), 10);
        assert_eq!(wake_calls.load(Ordering::SeqCst), 0);
        assert_eq!(release_held_calls.load(Ordering::SeqCst), 0);
        assert_eq!(value(progress.ptr()), 0);

        drop(_registration);

        // Once unpinned, rewind succeeds (emits WakeByAddressAll, still < 12 ->
        // held queue work stays held) and reaching 12 releases it.
        assert_eq!(signal(f.ptr(), 3), S_OK);
        assert_eq!(value(f.ptr()), 3);
        assert_eq!(wake_calls.load(Ordering::SeqCst), 1);
        assert_eq!(release_held_calls.load(Ordering::SeqCst), 1);
        assert_eq!(value(progress.ptr()), 0);
        assert_eq!(signal(f.ptr(), 12), S_OK);
        assert_eq!(wake_calls.load(Ordering::SeqCst), 2);
        assert_eq!(value(progress.ptr()), 99);

        // Release COM ref on `q`.
        let rel: extern "system" fn(This) -> u32 =
            unsafe { std::mem::transmute(*(*q).table().add(2)) };
        rel(q);
    }
}
