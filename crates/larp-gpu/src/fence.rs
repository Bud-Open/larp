//! Fences: a 64-bit value and the events waiting for it. Nothing runs on a
//! GPU yet, so only signals (the title's, later our queues') move one.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{self, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_TIMEOUT)` returned when a null-event blocking
/// fence wait times out before the fence reaches the requested value.
const ERROR_TIMEOUT_HR: HRESULT = 0x8007_05B4_u32 as i32;
use crate::resource::PAGEABLE_IIDS;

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
}

/// Global registry of live thread slots. Strict leaf lock (`state -> SIGNAL_SLOTS`).
static SIGNAL_SLOTS: Mutex<Vec<Arc<ThreadSlot>>> = Mutex::new(Vec::new());

struct ThreadSlotHandle(Arc<ThreadSlot>);

impl ThreadSlotHandle {
    fn new() -> Self {
        let slot = Arc::new(ThreadSlot {
            active_fence: AtomicUsize::new(0),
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
/// case callers fall back to signaling under `Fence::state`.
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
            let prev = slot.active_fence.swap(fence_addr, Ordering::SeqCst);
            let _reset = Reset { slot, prev };
            f()
        })
        .ok()
}

/// Panic-safe guard advancing `Fence::rewind_seq` from odd back to even before
/// `Fence::state` is unlocked.
struct RewindClearGuard<'a>(&'a AtomicU64);

impl Drop for RewindClearGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Release);
    }
}

/// Waits for every thread currently executing an unlocked `SetEvent` section
/// for `fence` to finish before a rewind lowers `Fence::value`.
#[cold]
#[inline(never)]
fn drain_active_signals(fence: &Fence) {
    let fence_addr = std::ptr::from_ref(fence) as usize;
    let slots: Vec<Arc<ThreadSlot>> = {
        let guard = SIGNAL_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        guard.clone()
    };
    for slot in &slots {
        let mut spins = 0u32;
        while slot.active_fence.load(Ordering::SeqCst) == fence_addr {
            #[cfg(test)]
            test_hooks::on_rewind_drain_wait();
            if spins < 64 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
    }
}

struct FenceState {
    /// Events to set once the value reaches theirs (handles as integers).
    waiters: Vec<(u64, usize)>,
    /// Signals queued behind host GPU flights (`crate::host::late_signal`):
    /// `(title_fence_value, host_queue_fences [graphics, compute])`. Allows
    /// cross-queue `Wait(fence, value)` to order directly on the host GPU
    /// timeline without waiting for a GPU -> CPU -> GPU round-trip.
    pending_gpu: Vec<(u64, [u64; 2])>,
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
    /// `state`. Monotonic `set()` calls never write to this field.
    rewind_seq: AtomicU64,
    /// Serializes value publication with waiter / pending-GPU selection so
    /// D3D12 fence rewinds cannot wake a waiter registered after a rewind.
    /// Lock order: `state -> SIGNAL_SLOTS`; Win32 `SetEvent` calls run outside
    /// this lock unless TLS is already tearing down.
    state: Mutex<FenceState>,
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
        state: Mutex::new(FenceState {
            waiters: Vec::new(),
            pending_gpu: Vec::new(),
        }),
    });
    object::hand_out(FENCE, fence, iid, &FENCE_IIDS, out)
}

fn set_event(event: usize) {
    // SAFETY: the title passed an event handle.
    unsafe { windows_sys::Win32::System::Threading::SetEvent(event as *mut c_void) };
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
    object::release_boxed::<Fence>(this)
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
/// Blocks the calling thread until `fence.value` reaches `value` or
/// `timeout_ms` elapses. Only returns `S_OK` when the wait is satisfied or
/// `fence.value >= value`; returns `ERROR_TIMEOUT_HR` on timeout or `E_FAIL`
/// on wait/event failure.
fn wait_null_event<'a>(
    fence: &'a Fence,
    mut state: std::sync::MutexGuard<'a, FenceState>,
    value: u64,
    timeout_ms: u32,
) -> HRESULT {
    if crate::host::late() {
        drop(state);
        crate::host::settle_for_fence();
        state = fence.state.lock().unwrap_or_else(|e| e.into_inner());
        if fence.value.load(Ordering::Acquire) >= value {
            return S_OK;
        }
    }
    // SAFETY: creating an unnamed auto-reset Win32 event for a bounded wait.
    let temp = unsafe {
        windows_sys::Win32::System::Threading::CreateEventW(
            std::ptr::null(),
            0,
            0,
            std::ptr::null(),
        )
    };
    if temp.is_null() {
        tracing::warn!(value, "fence: CreateEventW failed for null-event wait");
        return E_FAIL;
    }
    let handle = temp as usize;
    if fence.value.load(Ordering::Acquire) >= value {
        drop(state);
        // SAFETY: `temp` was created above and never registered.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(temp) };
        return S_OK;
    }
    state.waiters.push((value, handle));
    drop(state);
    // Bounded wait so a lost signal never deadlocks the title forever.
    // SAFETY: `temp` is a valid event handle owned by this frame.
    let waited = unsafe { windows_sys::Win32::System::Threading::WaitForSingleObject(temp, timeout_ms) };
    let removed = {
        let mut state = fence.state.lock().unwrap_or_else(|e| e.into_inner());
        let before = state.waiters.len();
        state.waiters.retain(|&(_, h)| h != handle);
        state.waiters.len() != before
    };
    let signaled = waited == windows_sys::Win32::Foundation::WAIT_OBJECT_0 || !removed;
    if waited != windows_sys::Win32::Foundation::WAIT_OBJECT_0 && !removed {
        // `set()` already popped `handle` out of `waiters` and released the
        // mutex, so it is guaranteed to call `SetEvent(temp)` outside the lock.
        // Wait until that signal lands before closing `temp` so we never
        // trigger a handle use-after-close.
        // SAFETY: `temp` is still open and owned exclusively by this call.
        unsafe {
            windows_sys::Win32::System::Threading::WaitForSingleObject(
                temp,
                windows_sys::Win32::System::Threading::INFINITE,
            );
        }
    }
    // SAFETY: `temp` is neither in `waiters` nor pending an unlocked `SetEvent`.
    unsafe { windows_sys::Win32::Foundation::CloseHandle(temp) };
    let now = fence.value.load(Ordering::Acquire);
    if signaled || now >= value {
        return S_OK;
    }
    if waited == windows_sys::Win32::Foundation::WAIT_TIMEOUT {
        tracing::warn!(value, now, timeout_ms, "fence: null-event blocking wait timed out");
        ERROR_TIMEOUT_HR
    } else {
        tracing::warn!(value, now, waited, "fence: null-event blocking wait failed before reaching value");
        E_FAIL
    }
}

extern "system" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    let _zone = larp_tracy::zone!("fence: SetEventOnCompletion");
    let fence = fence(this);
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
        if event.is_null() {
            if fence.rewind_seq.load(Ordering::Acquire) == seq0
                && fence.value.load(Ordering::Acquire) >= value
            {
                return S_OK;
            }
        } else {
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
    }
    if event.is_null() {
        // Null event means "block the calling thread until the fence reaches `value`".
        let state = fence.state.lock().unwrap_or_else(|e| e.into_inner());
        if fence.value.load(Ordering::Acquire) >= value {
            return S_OK;
        }
        return wait_null_event(fence, state, value, 5_000);
    }
    let mut state = Some(fence.state.lock().unwrap_or_else(|e| e.into_inner()));
    if fence.value.load(Ordering::Acquire) >= value {
        let signaled_unlocked = with_signal_guard(fence, || {
            drop(state.take());
            set_event(event as usize);
        })
        .is_some();
        if !signaled_unlocked {
            // Thread-local storage is tearing down; `state` is still held.
            set_event(event as usize);
        }
        return S_OK;
    }
    state.as_mut().unwrap().waiters.push((value, event as usize));
    #[cfg(feature = "diagnostics")]
    crate::copystat::fence_asked(event as usize);
    S_OK
}
/// Records a signal of `this` to `value` that is already queued on the host
/// GPU behind host queue fences `after` (`[graphics, compute]`).
pub(crate) fn note_pending_signal(this: This, value: u64, after: [u64; 2]) {
    if this.is_null() {
        return;
    }
    let f = fence(this);
    let mut state = f.state.lock().unwrap_or_else(|e| e.into_inner());
    if f.value.load(Ordering::Acquire) < value {
        state.pending_gpu.push((value, after));
    }
}

/// If `this` has already reached `wanted` on the CPU (`Some([0, 0])`) or has a
/// signal `>= wanted` already queued on the host GPU behind `after`, returns
/// `Some(after)` so a waiting queue can order directly on the host GPU timeline
/// instead of stalling for a GPU -> CPU -> GPU round trip.
pub(crate) fn pending_signal_after(this: This, wanted: u64) -> Option<[u64; 2]> {
    if this.is_null() {
        return Some([0; 2]);
    }
    let f = fence(this);
    let seq0 = f.rewind_seq.load(Ordering::Acquire);
    if (seq0 & 1) == 0
        && f.value.load(Ordering::Acquire) >= wanted
        && f.rewind_seq.load(Ordering::Acquire) == seq0
        && f.value.load(Ordering::Acquire) >= wanted
    {
        return Some([0; 2]);
    }
    let state = f.state.lock().unwrap_or_else(|e| e.into_inner());
    // Re-check after locking `state` so a concurrent `set()` that just
    // pruned `pending_gpu` cannot produce a spurious `None`.
    if f.value.load(Ordering::Acquire) >= wanted {
        return Some([0; 2]);
    }
    state
        .pending_gpu
        .iter()
        .find(|&&(v, _)| v >= wanted)
        .map(|&(_, after)| after)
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
        // SAFETY: the caller passes live equally sized values.
        unsafe { wait(addr, cmp, size, timeout_ms) != 0 }
    } else {
        std::thread::sleep(std::time::Duration::from_millis(u64::from(timeout_ms)));
        false
    }
}

/// Whether to install the title's native fence wait detour (`WaitOnAddress`
/// instead of a spin; upstream #4477): `LARP_OPT_FENCE_WAIT`, default on,
/// `0`/`off`/`false`/`no` disables.
pub fn opt_fence_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !matches!(
            std::env::var("LARP_OPT_FENCE_WAIT").ok().as_deref().map(|v| v.trim().to_ascii_lowercase()).as_deref(),
            Some("0" | "off" | "false" | "no")
        );
        tracing::info!(on, "title fence wait via WaitOnAddress (LARP_OPT_FENCE_WAIT)");
        on
    })
}

/// Moves the fence to `value` and sets the events that waited for it.
pub(crate) fn set(this: This, value: u64) {
    let fence = fence(this);
    let mut inline = [0usize; 8];
    let mut inline_len = 0usize;
    let mut overflow: Vec<usize> = Vec::new();
    {
        let mut state = Some(fence.state.lock().unwrap_or_else(|e| e.into_inner()));
        let prev = fence.value.load(Ordering::Relaxed);
        let clear_rewind = if value < prev {
            // Rewind (`new < prev`): bump `rewind_seq` to odd and drain every
            // in-flight unlocked `SetEvent` targeting this fence before
            // lowering `value`.
            fence.rewind_seq.fetch_add(1, Ordering::SeqCst);
            let guard = RewindClearGuard(&fence.rewind_seq);
            drain_active_signals(fence);
            Some(guard)
        } else {
            None
        };
        // Publish `value` and select reached pending signals / waiters under
        // the same lock so a concurrent D3D12 fence rewind can never let an
        // older signal wake a waiter registered after the rewind.
        fence.value.store(value, Ordering::Release);
        wake_address((&raw const fence.value).cast());
        {
            let inner = state.as_mut().unwrap();
            if !inner.pending_gpu.is_empty() {
                inner.pending_gpu.retain(|&(v, _)| v > value);
            }
            if !inner.waiters.is_empty() {
                inner.waiters.retain(|&(wanted, event)| {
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
        // Advance `rewind_seq` back to even while `state` is still held.
        drop(clear_rewind);
        if inline_len > 0 {
            let signaled_unlocked = with_signal_guard(fence, || {
                drop(state.take());
                #[cfg(test)]
                test_hooks::before_unlocked_set_signal();
                for &event in inline[..inline_len].iter().chain(overflow.iter()) {
                    set_event(event);
                }
            })
            .is_some();
            if !signaled_unlocked {
                // Thread-local storage is tearing down; `state` is still held.
                for &event in inline[..inline_len].iter().chain(overflow.iter()) {
                    set_event(event);
                }
            }
        }
        drop(state);
    }
    // Run post-signal hooks strictly after `with_signal_guard` and `state`
    // have both been released so no lock is acquired while pinned.
    crate::framewaits::reached(this as usize, value);
    #[cfg(feature = "diagnostics")]
    for &event in inline[..inline_len].iter().chain(overflow.iter()) {
        crate::copystat::fence_set(event);
    }
}
pub(crate) extern "system" fn signal(this: This, value: u64) -> HRESULT {
    set(this, value);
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
    use std::thread::LocalKey;

    type Hook = Box<dyn FnMut()>;

    thread_local! {
        static AFTER_FAST_LOAD: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static BEFORE_FAST_SET_EVENT: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static ON_REWIND_DRAIN_WAIT: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static BEFORE_UNLOCKED_SET_SIGNAL: RefCell<Option<Hook>> = const { RefCell::new(None) };
    }

    pub(super) struct ScopedHook(&'static LocalKey<RefCell<Option<Hook>>>);

    impl Drop for ScopedHook {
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
    pub(super) fn on_drain_wait(f: impl FnMut() + 'static) -> ScopedHook {
        install(&ON_REWIND_DRAIN_WAIT, f)
    }
    pub(super) fn on_before_unlocked_set_signal(f: impl FnMut() + 'static) -> ScopedHook {
        install(&BEFORE_UNLOCKED_SET_SIGNAL, f)
    }

    pub(super) fn after_fast_load() {
        fire(&AFTER_FAST_LOAD);
    }
    pub(super) fn before_fast_set_event() {
        fire(&BEFORE_FAST_SET_EVENT);
    }
    pub(super) fn on_rewind_drain_wait() {
        fire(&ON_REWIND_DRAIN_WAIT);
    }
    pub(super) fn before_unlocked_set_signal() {
        fire(&BEFORE_UNLOCKED_SET_SIGNAL);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct OwnedFence(This);
    // SAFETY: `Fence` is thread-safe (`AtomicU64` + `Mutex`).
    unsafe impl Send for OwnedFence {}
    unsafe impl Sync for OwnedFence {}
    impl Drop for OwnedFence {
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

    #[test]
    fn pending_gpu_signal_ordering_and_pruning() {
        let mut out: This = std::ptr::null_mut();
        assert_eq!(create(std::ptr::null_mut(), 10, 0, &FENCE_IIDS[0], &mut out), S_OK);
        assert!(!out.is_null());

        // Already reached on CPU -> immediate [0, 0]
        assert_eq!(pending_signal_after(out, 10), Some([0, 0]));
        // Future value not yet queued -> None
        assert_eq!(pending_signal_after(out, 11), None);

        // Already-reached value passed to note_pending_signal is not retained.
        note_pending_signal(out, 10, [99, 99]);
        assert!(fence(out).state.lock().unwrap().pending_gpu.is_empty());

        // Queue GPU-timeline pending signals
        note_pending_signal(out, 11, [42, 7]);
        note_pending_signal(out, 15, [50, 9]);
        assert_eq!(pending_signal_after(out, 11), Some([42, 7]));
        assert_eq!(pending_signal_after(out, 12), Some([50, 9]));
        assert_eq!(pending_signal_after(out, 16), None);

        // Reaching value 12 on CPU prunes 11 and keeps 15
        set(out, 12);
        assert_eq!(pending_signal_after(out, 12), Some([0, 0]));
        assert_eq!(pending_signal_after(out, 15), Some([50, 9]));

        // Reaching 15 prunes remaining pending entry
        set(out, 15);
        assert_eq!(pending_signal_after(out, 15), Some([0, 0]));
        assert!(fence(out).state.lock().unwrap().pending_gpu.is_empty());

        release(out);
    }

    #[test]
    fn null_event_wait_fails_on_timeout_without_reaching_value() {
        let mut out: This = std::ptr::null_mut();
        assert_eq!(create(std::ptr::null_mut(), 1, 0, &FENCE_IIDS[0], &mut out), S_OK);
        let f = fence(out);
        let state = f.state.lock().unwrap();
        let hr = wait_null_event(f, state, 99, 20);
        assert_eq!(hr, ERROR_TIMEOUT_HR);
        assert!(hr < 0, "timeout must return a failing HRESULT");
        assert_eq!(value(out), 1);
        assert!(f.state.lock().unwrap().waiters.is_empty());
        release(out);
    }

    #[test]
    fn null_event_wait_succeeds_when_signaled_before_timeout() {
        let mut out: This = std::ptr::null_mut();
        assert_eq!(create(std::ptr::null_mut(), 5, 0, &FENCE_IIDS[0], &mut out), S_OK);
        let ptr = out as usize;
        let t = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(10));
            set(ptr as This, 20);
        });
        let f = fence(out);
        let state = f.state.lock().unwrap();
        let hr = wait_null_event(f, state, 20, 2_000);
        t.join().unwrap();
        assert_eq!(hr, S_OK);
        assert!(value(out) >= 20);
        assert!(f.state.lock().unwrap().waiters.is_empty());
        release(out);
    }

    #[test]
    fn set_and_set_event_on_completion_race_never_loses_wakeup() {
        use std::sync::Barrier;
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, ResetEvent, WaitForSingleObject};

        const ITERS: u64 = 5_000;
        let mut out: This = std::ptr::null_mut();
        assert_eq!(create(std::ptr::null_mut(), 0, 0, &FENCE_IIDS[0], &mut out), S_OK);
        let f = Arc::new(OwnedFence(out));
        // SAFETY: creating a manual-reset Win32 event.
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert!(!event.is_null());

        let ready = Arc::new(Barrier::new(2));
        let done_step = Arc::new(Barrier::new(2));

        let f_sig = f.clone();
        let r_sig = ready.clone();
        let d_sig = done_step.clone();
        let signaler = std::thread::spawn(move || {
            for target in 1..=ITERS {
                r_sig.wait();
                set(f_sig.0, target);
                d_sig.wait();
            }
        });

        for target in 1..=ITERS {
            // SAFETY: valid event handle.
            unsafe { ResetEvent(event) };
            ready.wait();
            assert_eq!(set_event_on_completion(f.0, target, event), S_OK);
            // SAFETY: valid event handle; must become signaled promptly with zero lost wakeups.
            let waited = unsafe { WaitForSingleObject(event, 5_000) };
            assert_eq!(waited, WAIT_OBJECT_0, "lost fence wakeup at target {target}");
            done_step.wait();
        }

        signaler.join().unwrap();
        // SAFETY: valid event handle.
        unsafe { CloseHandle(event) };
        assert!(fence(f.0).state.lock().unwrap().waiters.is_empty());
        assert_eq!(fence(f.0).rewind_seq.load(Ordering::Acquire), 0);
    }

    #[test]
    fn rewind_never_wakes_waiter_registered_after_rewind() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let mut out: This = std::ptr::null_mut();
        assert_eq!(create(std::ptr::null_mut(), 0, 0, &FENCE_IIDS[0], &mut out), S_OK);
        // SAFETY: manual-reset Win32 event.
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert!(!event.is_null());

        set(out, 9);
        set(out, 3);
        assert_eq!(set_event_on_completion(out, 8, event), S_OK);
        // Must remain unsignaled after rewind to 3.
        let waited = unsafe { WaitForSingleObject(event, 0) };
        assert_eq!(waited, WAIT_TIMEOUT);

        set(out, 8);
        let waited = unsafe { WaitForSingleObject(event, 1_000) };
        assert_eq!(waited, WAIT_OBJECT_0);
        assert_eq!(fence(out).rewind_seq.load(Ordering::Acquire) & 1, 0);
        unsafe { CloseHandle(event) };
        release(out);
    }

    #[test]
    fn null_event_wait_timeout_race_waits_for_unlocked_set_event_before_close() {
        use std::sync::Barrier;

        const ITERS: u64 = 500;
        let mut out: This = std::ptr::null_mut();
        assert_eq!(create(std::ptr::null_mut(), 0, 0, &FENCE_IIDS[0], &mut out), S_OK);
        let f = Arc::new(OwnedFence(out));
        let ready = Arc::new(Barrier::new(2));
        let done_step = Arc::new(Barrier::new(2));

        let f_sig = f.clone();
        let r_sig = ready.clone();
        let d_sig = done_step.clone();
        let signaler = std::thread::spawn(move || {
            for target in 1..=ITERS {
                r_sig.wait();
                set(f_sig.0, target);
                d_sig.wait();
            }
        });

        for target in 1..=ITERS {
            ready.wait();
            let inner = fence(f.0);
            let state = inner.state.lock().unwrap();
            let hr = wait_null_event(inner, state, target, 0);
            assert!(hr == S_OK || hr == ERROR_TIMEOUT_HR, "unexpected hr={hr:#x} at target {target}");
            done_step.wait();
        }

        signaler.join().unwrap();
        let inner = fence(f.0);
        assert!(inner.state.lock().unwrap().waiters.is_empty());
        assert_eq!(inner.rewind_seq.load(Ordering::Acquire), 0);
    }

    #[test]
    fn concurrent_rewind_after_fast_path_load_never_signals_stale_event() {
        use std::sync::Barrier;
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let mut out: This = std::ptr::null_mut();
        assert_eq!(create(std::ptr::null_mut(), 9, 0, &FENCE_IIDS[0], &mut out), S_OK);
        let f = Arc::new(OwnedFence(out));
        // SAFETY: manual-reset Win32 event.
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert!(!event.is_null());
        let ev = SendEvent(event as usize);

        let fast_loaded = Arc::new(Barrier::new(2));
        let rewind_finished = Arc::new(Barrier::new(2));

        let (f_w, b_l, b_r) = (f.clone(), fast_loaded.clone(), rewind_finished.clone());
        let waiter = std::thread::spawn(move || {
            let _hook = test_hooks::on_after_fast_load(move || {
                b_l.wait();
                b_r.wait();
            });
            assert_eq!(set_event_on_completion(f_w.0, 8, ev.as_ptr()), S_OK);
        });

        fast_loaded.wait();
        set(f.0, 3);
        assert_eq!(value(f.0), 3);
        rewind_finished.wait();
        waiter.join().unwrap();

        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_TIMEOUT);
        assert_eq!(fence(f.0).state.lock().unwrap().waiters.len(), 1);

        set(f.0, 8);
        assert_eq!(unsafe { WaitForSingleObject(event, 1_000) }, WAIT_OBJECT_0);
        assert!(fence(f.0).state.lock().unwrap().waiters.is_empty());
        assert_eq!(fence(f.0).rewind_seq.load(Ordering::Acquire) & 1, 0);
        unsafe { CloseHandle(event) };
    }

    #[test]
    fn concurrent_rewind_drains_in_flight_fast_path_signal_before_returning() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicBool;
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
        use windows_sys::Win32::System::Threading::{CreateEventW, ResetEvent, WaitForSingleObject};

        let mut out: This = std::ptr::null_mut();
        assert_eq!(create(std::ptr::null_mut(), 9, 0, &FENCE_IIDS[0], &mut out), S_OK);
        let f = Arc::new(OwnedFence(out));
        // SAFETY: manual-reset Win32 event.
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert!(!event.is_null());
        let ev = SendEvent(event as usize);

        let before_signal = Arc::new(Barrier::new(2));
        let release_signal = Arc::new(Barrier::new(2));
        let drain_entered = Arc::new(Barrier::new(2));
        let rewind_done = Arc::new(AtomicBool::new(false));

        let (f_fast, b_sig, b_rel) = (f.clone(), before_signal.clone(), release_signal.clone());
        let fast_thread = std::thread::spawn(move || {
            let _hook = test_hooks::on_before_fast_set_event(move || {
                b_sig.wait();
                b_rel.wait();
            });
            assert_eq!(set_event_on_completion(f_fast.0, 8, ev.as_ptr()), S_OK);
        });

        before_signal.wait();

        let (f_rew, b_drain, done_rew) = (f.clone(), drain_entered.clone(), rewind_done.clone());
        let rewinder = std::thread::spawn(move || {
            let notified = AtomicBool::new(false);
            let _hook = test_hooks::on_drain_wait(move || {
                if !notified.swap(true, Ordering::AcqRel) {
                    b_drain.wait();
                }
            });
            set(f_rew.0, 3);
            done_rew.store(true, Ordering::Release);
        });

        drain_entered.wait();
        assert!(!rewind_done.load(Ordering::Acquire));
        assert_eq!(value(f.0), 9);

        release_signal.wait();
        rewinder.join().unwrap();

        assert_eq!(value(f.0), 3);
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        unsafe { ResetEvent(event) };

        fast_thread.join().unwrap();
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_TIMEOUT);
        assert!(fence(f.0).state.lock().unwrap().waiters.is_empty());
        assert_eq!(fence(f.0).rewind_seq.load(Ordering::Acquire) & 1, 0);
        unsafe { CloseHandle(event) };
    }

    #[test]
    fn concurrent_rewind_after_fast_path_load_null_event_rechecks_under_lock() {
        use std::sync::Barrier;

        // Case 1: rewind 9 -> 3 while null-event caller waits for 2 => still S_OK
        // after lock re-check without blocking.
        {
            let mut out: This = std::ptr::null_mut();
            assert_eq!(create(std::ptr::null_mut(), 9, 0, &FENCE_IIDS[0], &mut out), S_OK);
            let f = Arc::new(OwnedFence(out));
            let loaded = Arc::new(Barrier::new(2));
            let rewound = Arc::new(Barrier::new(2));

            let (f_w, b_l, b_r) = (f.clone(), loaded.clone(), rewound.clone());
            let caller = std::thread::spawn(move || {
                let _hook = test_hooks::on_after_fast_load(move || {
                    b_l.wait();
                    b_r.wait();
                });
                set_event_on_completion(f_w.0, 2, std::ptr::null_mut())
            });

            loaded.wait();
            set(f.0, 3);
            rewound.wait();
            assert_eq!(caller.join().unwrap(), S_OK);
            assert_eq!(fence(f.0).rewind_seq.load(Ordering::Acquire) & 1, 0);
        }

        // Case 2: rewind 9 -> 3 while null-event caller waits for 8 => must not
        // return stale S_OK; blocks in wait_null_event until `set(8)` arrives.
        {
            let mut out: This = std::ptr::null_mut();
            assert_eq!(create(std::ptr::null_mut(), 9, 0, &FENCE_IIDS[0], &mut out), S_OK);
            let f = Arc::new(OwnedFence(out));
            let loaded = Arc::new(Barrier::new(2));
            let rewound = Arc::new(Barrier::new(2));

            let (f_w, b_l, b_r) = (f.clone(), loaded.clone(), rewound.clone());
            let caller = std::thread::spawn(move || {
                let _hook = test_hooks::on_after_fast_load(move || {
                    b_l.wait();
                    b_r.wait();
                });
                set_event_on_completion(f_w.0, 8, std::ptr::null_mut())
            });

            loaded.wait();
            set(f.0, 3);
            rewound.wait();
            // Wait until the caller registers its temp waiter inside wait_null_event.
            while fence(f.0).state.lock().unwrap().waiters.is_empty() {
                std::thread::yield_now();
            }
            assert_eq!(value(f.0), 3);
            set(f.0, 8);
            assert_eq!(caller.join().unwrap(), S_OK);
            assert!(fence(f.0).state.lock().unwrap().waiters.is_empty());
            assert_eq!(fence(f.0).rewind_seq.load(Ordering::Acquire) & 1, 0);
        }
    }

    #[test]
    fn concurrent_rewind_drains_in_flight_unlocked_set_wakeup() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicBool;
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
        use windows_sys::Win32::System::Threading::{CreateEventW, ResetEvent, WaitForSingleObject};

        let mut out: This = std::ptr::null_mut();
        assert_eq!(create(std::ptr::null_mut(), 0, 0, &FENCE_IIDS[0], &mut out), S_OK);
        let f = Arc::new(OwnedFence(out));
        // SAFETY: manual-reset Win32 event.
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert!(!event.is_null());

        assert_eq!(set_event_on_completion(f.0, 8, event), S_OK);
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_TIMEOUT);

        let before_signal = Arc::new(Barrier::new(2));
        let release_signal = Arc::new(Barrier::new(2));
        let drain_entered = Arc::new(Barrier::new(2));
        let rewind_done = Arc::new(AtomicBool::new(false));

        let (f_sig, b_sig, b_rel) = (f.clone(), before_signal.clone(), release_signal.clone());
        let signaler = std::thread::spawn(move || {
            let _hook = test_hooks::on_before_unlocked_set_signal(move || {
                b_sig.wait();
                b_rel.wait();
            });
            set(f_sig.0, 9);
        });

        before_signal.wait();

        let (f_rew, b_drain, done_rew) = (f.clone(), drain_entered.clone(), rewind_done.clone());
        let rewinder = std::thread::spawn(move || {
            let notified = AtomicBool::new(false);
            let _hook = test_hooks::on_drain_wait(move || {
                if !notified.swap(true, Ordering::AcqRel) {
                    b_drain.wait();
                }
            });
            set(f_rew.0, 3);
            done_rew.store(true, Ordering::Release);
        });

        drain_entered.wait();
        assert!(!rewind_done.load(Ordering::Acquire));
        assert_eq!(value(f.0), 9);

        release_signal.wait();
        rewinder.join().unwrap();

        assert_eq!(value(f.0), 3);
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        unsafe { ResetEvent(event) };

        signaler.join().unwrap();
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_TIMEOUT);
        assert_eq!(fence(f.0).rewind_seq.load(Ordering::Acquire) & 1, 0);
        unsafe { CloseHandle(event) };
    }
}
