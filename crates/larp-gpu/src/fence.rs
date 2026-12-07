//! Fences: a 64-bit value and the events waiting for it. Nothing runs on a
//! GPU yet, so only signals (the title's, later our queues') move one.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::object::{self, E_NOTIMPL, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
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

#[repr(C)]
struct Fence {
    object: Object,
    /// Titles also read it straight from memory, at the fence's GPU
    /// address.
    value: AtomicU64,
    flags: u32,
    /// Events to set once the value reaches theirs (handles as integers).
    /// Also serializes value publication with waiter selection so D3D12
    /// fence rewinds cannot wake a waiter registered after a rewind.
    /// Strict leaf lock: Win32 `SetEvent` calls always run outside this lock.
    waiters: Mutex<Vec<(u64, usize)>>,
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
        waiters: Mutex::new(Vec::new()),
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
/// The title's call: the value.
extern "system" fn completed(this: This) -> u64 {
    let _zone = larp_tracy::zone_fine!("fence: completed value");
    fence(this).value.load(Ordering::Acquire)
}
/// The value, for the layer's own looks.
pub(crate) fn value(this: This) -> u64 {
    fence(this).value.load(Ordering::Acquire)
}
extern "system" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    let _zone = larp_tracy::zone!("fence: SetEventOnCompletion");
    let fence = fence(this);
    // Lock-free fast path when the fence has already reached `value`.
    if fence.value.load(Ordering::Acquire) >= value {
        if !event.is_null() {
            set_event(event as usize);
        }
        return S_OK;
    }
    if event.is_null() {
        // With submissions sent to the card and not waited for
        // (`crate::host::late`) the signal may be behind them: they are
        // settled, which sets it.
        if crate::host::late() {
            crate::host::settle_for_fence();
            if fence.value.load(Ordering::Acquire) >= value {
                return S_OK;
            }
            tracing::warn!(value, "fence: a blocking wait (no event) is not implemented; refused");
            return E_NOTIMPL;
        }
        // shortcut: a null event means "block until reached"; nothing can
        // reach it while no GPU work runs, so fail instead of hanging.
        tracing::warn!(value, "fence: a blocking wait (no event) is not implemented; refused");
        return E_NOTIMPL;
    }
    let reached_now = {
        let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
        if fence.value.load(Ordering::Acquire) >= value {
            true
        } else {
            waiters.push((value, event as usize));
            #[cfg(feature = "diagnostics")]
            crate::copystat::fence_asked(event as usize);
            false
        }
    };
    if reached_now {
        set_event(event as usize);
    }
    S_OK
}
/// Moves the fence to `value` and sets the events that waited for it.
pub(crate) fn set(this: This, value: u64) {
    let fence = fence(this);
    let mut inline = [0usize; 8];
    let mut inline_len = 0usize;
    let mut overflow: Vec<usize> = Vec::new();
    {
        let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
        // Publish `value` and select reached waiters under the same lock so a
        // concurrent D3D12 fence rewind can never let an older signal wake a
        // waiter registered after the rewind.
        fence.value.store(value, Ordering::Release);
        if !waiters.is_empty() {
            waiters.retain(|&(wanted, event)| {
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
    crate::framewaits::reached(this as usize, value);
    for &event in inline[..inline_len].iter().chain(overflow.iter()) {
        set_event(event);
        #[cfg(feature = "diagnostics")]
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
mod tests {
    use super::*;

    #[test]
    fn fast_path_signals_immediately_and_null_event_contract_preserved() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let mut out: This = std::ptr::null_mut();
        assert_eq!(create(std::ptr::null_mut(), 10, 0, &FENCE_IIDS[0], &mut out), S_OK);
        // SAFETY: manual-reset Win32 event.
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert!(!event.is_null());

        assert_eq!(set_event_on_completion(out, 10, event), S_OK);
        let waited = unsafe { WaitForSingleObject(event, 0) };
        assert_eq!(waited, WAIT_OBJECT_0);
        // Already-reached null event returns S_OK; unreached null event preserves E_NOTIMPL.
        assert_eq!(set_event_on_completion(out, 5, std::ptr::null_mut()), S_OK);
        assert_eq!(set_event_on_completion(out, 99, std::ptr::null_mut()), E_NOTIMPL);
        assert!(fence(out).waiters.lock().unwrap().is_empty());

        unsafe { CloseHandle(event) };
        release(out);
    }

    #[test]
    fn set_and_set_event_on_completion_race_never_loses_wakeup() {
        use std::sync::{Arc, Barrier};
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, ResetEvent, WaitForSingleObject};

        struct OwnedFence(This);
        // SAFETY: `Fence` is thread-safe (`AtomicU64` + `Mutex`).
        unsafe impl Send for OwnedFence {}
        unsafe impl Sync for OwnedFence {}
        impl Drop for OwnedFence {
            fn drop(&mut self) {
                release(self.0);
            }
        }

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
        assert!(fence(f.0).waiters.lock().unwrap().is_empty());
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
        unsafe { CloseHandle(event) };
        release(out);
    }
}
