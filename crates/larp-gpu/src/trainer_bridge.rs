//! Cross-crate contract between `victory-loader`'s title-thread native bridge
//! and `victory-gpu`'s F6 trainer (`host/trainer.rs`).
//!
//! `victory-gpu` does not depend on `victory-loader`; `apps/victory/src/run.rs`
//! registers the concrete loader bridge once after the title image is mapped
//! and before any title code executes. Until registered (or in unit tests),
//! all queries fail closed cleanly.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Runtime status of the title-thread native bridge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BridgeState {
    /// No bridge was registered by the launcher (e.g. unit tests or non-game mode).
    Unregistered,
    /// Explicitly disabled by `VICTORY_TRAINER_NATIVES=0`.
    Disabled,
    /// AOB verification, `.pdata` scan, or hook installation did not match this build.
    Unavailable,
    /// Hook installed and native table scanned (`native_count` verified handlers).
    Ready(usize),
    /// A runtime panic tripped the circuit breaker; no further title calls are made.
    Broken,
}

/// Synchronous native invoker available only while running on the title's own
/// thread inside `CHEAT_QUEUE = 4`.
pub trait NativeInvoker {
    /// Whether `hash` was resolved uniquely in the title's executable and is not
    /// on the async/unsafe blocklist.
    fn has_native(&self, hash: u64) -> bool;

    /// Invokes a synchronous RAGE native handler with `args` (each `u64` slot is
    /// 8 bytes; entity refs occupy 2 slots; `f32` lives in the low 32 bits).
    /// Writes the first 4 result slots into `ret` and returns `true` on dispatch.
    fn invoke(&self, hash: u64, args: &[u64], ret: &mut [u64; 4]) -> bool;
}

/// One-shot closure queued from the UI/presenter thread and drained on the
/// title's own thread at the `CHEAT_QUEUE = 4` safe point.
pub type BridgeWork = Box<dyn FnOnce(&dyn NativeInvoker) + Send + 'static>;

/// Function-pointer vtable registered by the launcher (`apps/victory`).
#[derive(Clone, Copy)]
pub struct TrainerBridgeOps {
    pub state: fn() -> BridgeState,
    pub has_native: fn(u64) -> bool,
    pub enqueue: fn(BridgeWork) -> bool,
    pub frames_seen: fn() -> u64,
}

static REGISTERED: OnceLock<TrainerBridgeOps> = OnceLock::new();
static EXECUTED: AtomicU64 = AtomicU64::new(0);

/// Registers the loader's concrete native bridge once at startup.
pub fn register(ops: TrainerBridgeOps) -> bool {
    REGISTERED.set(ops).is_ok()
}

/// Current state of the native bridge.
pub fn state() -> BridgeState {
    match REGISTERED.get() {
        Some(ops) => (ops.state)(),
        None => BridgeState::Unregistered,
    }
}

/// Whether the native bridge is live and has resolved `hash`.
pub fn has_native(hash: u64) -> bool {
    match REGISTERED.get() {
        Some(ops) => (ops.has_native)(hash),
        None => false,
    }
}

/// Enqueues `work` to run on the title's own thread inside `CHEAT_QUEUE = 4`.
/// Returns `false` if the bridge is unregistered, disabled, unavailable, or broken.
pub fn enqueue(work: BridgeWork) -> bool {
    match REGISTERED.get() {
        Some(ops) => (ops.enqueue)(Box::new(move |inv| {
            work(inv);
            EXECUTED.fetch_add(1, Ordering::Relaxed);
        })),
        None => false,
    }
}

/// Number of title `CheatsUpdate` frames observed by the hook so far.
pub fn frames_seen() -> u64 {
    match REGISTERED.get() {
        Some(ops) => (ops.frames_seen)(),
        None => 0,
    }
}

/// Number of queued bridge tasks that have finished running on the title thread.
pub fn executed_count() -> u64 {
    EXECUTED.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unregistered_bridge_fails_closed() {
        assert_eq!(state(), BridgeState::Unregistered);
        assert!(!has_native(0x6471_F11F_F69D_8A77));
        assert!(!enqueue(Box::new(|_| {})));
        assert_eq!(frames_seen(), 0);
        assert_eq!(executed_count(), 0);
    }
}
