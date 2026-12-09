//! Title-thread native execution bridge for the F6 Chinese trainer (V3).
//!
//! Design:
//! 1. **Zero hardcoded native RVAs**: scans the mapped title executable's `.text`
//!    and `.pdata` unwind table once before the title runs, locating every RAGE
//!    script native handler by its argument-count check (`cmp dword [rcx+0x10], 0`
//!    -> `js` -> error block writing the native's 64-bit hash).
//! 2. **Unique AOB hook sites**: verifies both the `CheatsUpdate` call wrapper
//!    and the `CHEAT_QUEUE = 4` deferred-call site appear *exactly once* in the
//!    executable code; any mismatch refuses cleanly without patching a byte.
//! 3. **Title-thread safe point**: redirects `HookCall` (`E8 07 00 00 00`) via
//!    a 14-byte near-page jump stub to [`frame_hook`], which calls the original
//!    `CheatsUpdate` and, only when queued work is waiting (`try_lock`, zero
//!    blocking), submits a 32-byte `Closure` onto the title's own `CHEAT_QUEUE = 4`
//!    via `Site::Defer`.
//! 4. **Circuit breaker & kill-switch**: `VICTORY_TRAINER_NATIVES=0` disables
//!    installation completely; any Rust panic inside queued work trips `BROKEN`
//!    and permanently stops dispatching to the title; known async `Task<T>` and
//!    unsafe natives are hard-blocked at the invoker layer.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Kill-switch environment variable (`=0` / `off` / `false` disables the bridge;
/// also honors legacy `VICTORY_TRAINER_NATIVES`).
pub const ENV: &str = "LARP_TRAINER_NATIVES";
const LEGACY_ENV: &str = "VICTORY_TRAINER_NATIVES";

/// PE section characteristic flag: `IMAGE_SCN_MEM_EXECUTE`.
pub const SCN_MEM_EXECUTE: u32 = 0x2000_0000;

/// The engine's built-in cheat deferred queue index (`mov ecx, 4`).
pub const CHEAT_QUEUE: u32 = 4;

/// Maximum argument slots accepted by a RAGE native `CallContext`.
pub const NATIVE_SLOTS: usize = 32;

/// Maximum byte distance from a function's `.pdata` start to `cmp dword [rcx+0x10], 0`.
pub const MOST_BEFORE: u32 = 0x20;

/// Maximum queued trainer tasks waiting for the title thread before oldest is dropped.
pub const MAX_PENDING: usize = 64;

/// Maximum queued trainer tasks drained in a single `CHEAT_QUEUE = 4` tick.
pub const MAX_PER_TICK: usize = 16;

/// `PLAYER_PED_ID` hash used as a minimum sanity check after scanning natives.
pub const HASH_PLAYER_PED_ID: u64 = 0x6471_F11F_F69D_8A77;

/// Hard blocklist of known async `Task<T>` or script-fiber-only natives that
/// crash or corrupt GC state when invoked outside a script program fiber.
/// All hashes verified against `game_scarlett_master.exe` build `1794606036`.
pub const BLOCKED_ASYNC_NATIVES: &[u64] = &[
    0x797B_3E4A_5637_69F1, // SET_PED_MONEY (loot u16, not player cash)
    0xF6B9_0B9A_3B4F_8493, // VI_GIVE_ITEM_TO_PED_ASYNC (async Task<T>)
    0xE964_9529_58DE_F7B3, // VI_CREATE_VEHICLE_ASYNC (async Task<T>)
    0x84FA_C91E_D5FE_7B56, // VI_CREATE_PED_ASYNC (async Task<T>)
    0xB5D9_3148_0F97_5EE7, // VI_CREATE_OBJECT_ASYNC (async Task<T>)
    0x15B9_93B9_A832_0786, // CREATE_CAMERA (requires active script thread)
    0x2802_AEBA_B198_1F49, // DESTROY_CAM (requires active script thread)
    0x066C_9A3A_33F1_0EBF, // DELETE_PED (takes script ref ptr)
    0x73B5_8F07_1DF5_6F62, // DELETE_VEHICLE (takes script ref ptr)
    0xC9BA_E7E4_AD0B_A2FC, // GET_CLOSEST_VEHICLE (retail +0x4aad563 null-derefs CSeatManagerComponent on trailers/dummy vehicles)
];

/// `cmp dword ptr [rcx + 0x10], 0` at the start of every RAGE native handler.
const COUNT_CHECK: [u8; 4] = [0x83, 0x79, 0x10, 0x00];

/// Status codes mirroring `victory_gpu::trainer_bridge::BridgeState`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    NotInstalled,
    Disabled,
    Unavailable,
    Ready(usize),
    Broken,
}

const MODE_NOT_INSTALLED: u8 = 0;
const MODE_DISABLED: u8 = 1;
const MODE_UNAVAILABLE: u8 = 2;
const MODE_READY: u8 = 3;

/// Callback trait passed to title-thread queued closures.
pub trait RawNativeInvoker {
    fn has_native(&self, hash: u64) -> bool;
    fn invoke(&self, hash: u64, args: &[u64], ret: &mut [u64; 4]) -> bool;
}

/// Type-erased work item executed on the title's own thread inside `CHEAT_QUEUE = 4`.
pub type RawBridgeWork = Box<dyn FnOnce(&dyn RawNativeInvoker) + Send + 'static>;

/// All unique native handlers discovered in the title's `.text` + `.pdata`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NativeTable {
    /// `(hash, handler_rva)` sorted by `hash`.
    entries: Vec<(u64, u32)>,
    /// Hashes that appeared at two or more distinct handlers (excluded).
    pub repeated: usize,
    /// Handler shapes not placed inside a `.pdata` entry within [`MOST_BEFORE`].
    pub unplaced: usize,
}

impl NativeTable {
    /// Looks up `hash` and returns its handler RVA if uniquely found and not blocked.
    pub fn find(&self, hash: u64) -> Option<u32> {
        if is_blocked_native(hash) {
            return None;
        }
        self.entries
            .binary_search_by_key(&hash, |&(h, _)| h)
            .ok()
            .map(|idx| self.entries[idx].1)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Scans executable sections `code` (`(section_rva, bytes)`) against sorted
    /// `.pdata` function ranges `functions` (`[(begin_rva, end_rva)]`).
    pub fn scan(code: &[(usize, &[u8])], functions: &[(u32, u32)]) -> Self {
        let mut found: Vec<(u64, u32)> = Vec::new();
        let mut unplaced = 0usize;
        for &(start, bytes) in code {
            let mut from = 0usize;
            while let Some(rel) = bytes
                .get(from..)
                .and_then(|rest| rest.windows(4).position(|w| w == COUNT_CHECK))
            {
                let at = from + rel;
                from = at + 1;
                let Some(hash) = error_target(bytes, at)
                    .and_then(|t| bytes.get(t..))
                    .and_then(error_hash)
                else {
                    continue;
                };
                let Ok(rva) = u32::try_from(start + at) else {
                    continue;
                };
                match function_start(functions, rva).filter(|&begin| rva - begin <= MOST_BEFORE) {
                    Some(begin) => found.push((hash, begin)),
                    None => unplaced += 1,
                }
            }
        }
        found.sort_unstable();
        found.dedup();
        let mut table = Self {
            entries: Vec::with_capacity(found.len()),
            repeated: 0,
            unplaced,
        };
        for group in found.chunk_by(|a, b| a.0 == b.0) {
            match group {
                [one] => table.entries.push(*one),
                _ => table.repeated += 1,
            }
        }
        table
    }
}

/// Returns `true` if `hash` is explicitly forbidden from trainer invocation.
pub fn is_blocked_native(hash: u64) -> bool {
    BLOCKED_ASYNC_NATIVES.contains(&hash)
}

/// Parses `.pdata` (12-byte `RUNTIME_FUNCTION` records) into sorted `(begin, end)` RVAs.
pub fn functions_of_pdata(pdata: &[u8]) -> Vec<(u32, u32)> {
    let mut fns: Vec<(u32, u32)> = pdata
        .chunks_exact(12)
        .map(|e| {
            (
                u32::from_le_bytes([e[0], e[1], e[2], e[3]]),
                u32::from_le_bytes([e[4], e[5], e[6], e[7]]),
            )
        })
        .filter(|&(begin, end)| begin < end)
        .collect();
    fns.sort_unstable();
    fns
}

fn function_start(functions: &[(u32, u32)], rva: u32) -> Option<u32> {
    let idx = functions.partition_point(|&(begin, _)| begin <= rva).checked_sub(1)?;
    let (begin, end) = functions[idx];
    (rva < end).then_some(begin)
}

/// Extracts the 64-bit native hash written by a handler's negative-count error block:
/// `mov rax, [reg]` (reg != rsp/rbp, mod=0), `mov r2, imm64`, `mov [rax], r2`.
fn error_hash(block: &[u8]) -> Option<u64> {
    let b = block.get(..16)?;
    let load = b[0] == 0x48 && b[1] == 0x8B && (b[2] & 0xF8) == 0 && !matches!(b[2], 4 | 5);
    let movabs = b[3] == 0x48 && (0xB8..=0xBF).contains(&b[4]);
    let store =
        b[13] == 0x48 && b[14] == 0x89 && (b[15] & 0xC7) == 0 && (b[15] >> 3) == (b[4] - 0xB8);
    (load && movabs && store).then(|| {
        u64::from_le_bytes([b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12]])
    })
}

/// Finds the `js` target within 10 bytes after `cmp dword [rcx+0x10], 0` at `at`.
fn error_target(code: &[u8], at: usize) -> Option<usize> {
    let tail = code.get(at + 4..at + 14)?;
    for k in 0..tail.len() {
        if tail[k] == 0x78 {
            let rel = *tail.get(k + 1)? as i8;
            return (at + 4 + k + 2).checked_add_signed(rel as isize);
        }
        if tail[k] == 0x0F && tail.get(k + 1) == Some(&0x88) {
            let rel = i32::from_le_bytes(tail.get(k + 2..k + 6)?.try_into().ok()?);
            return (at + 4 + k + 6).checked_add_signed(rel as isize);
        }
    }
    None
}

/// Unique AOB pattern for `HookCall + CheatsUpdate` (`0x01ba_e8a0` on v1.0.2.1).
///
/// `sub rsp, 0x28; call +7; mov al, 1; add rsp, 0x28; ret;`
/// `push rsi; push rdi; push rbx; sub rsp, 0x30; mov esi, [rip+...]; mov cl, 1; or esi, 8`
const PAT_HOOK_AND_CHEATS_UPDATE: &[Option<u8>] = &[
    Some(0x48), Some(0x83), Some(0xEC), Some(0x28),
    Some(0xE8), Some(0x07), Some(0x00), Some(0x00), Some(0x00),
    Some(0xB0), Some(0x01),
    Some(0x48), Some(0x83), Some(0xC4), Some(0x28),
    Some(0xC3),
    Some(0x56), Some(0x57), Some(0x53),
    Some(0x48), Some(0x83), Some(0xEC), Some(0x30),
    Some(0x8B), Some(0x35), None, None, None, None,
    Some(0xB1), Some(0x01),
    Some(0x83), Some(0xCE), Some(0x08),
];

/// Unique AOB pattern for the typed-cheat `Site::Defer` caller (`0x0301_35af` on v1.0.2.1).
///
/// `mov ecx, 4; lea r9, [copy]; mov byte [x], 1; mov [rdx], rax; mov [rdx+8], r8;`
/// `lea r8, [drop]; mov [rdx+0x10], r9; mov dword [rax], 0; mov [rdx+0x18], r8; call defer`
const PAT_DEFER_CALLER: &[Option<u8>] = &[
    Some(0xB9), Some(0x04), Some(0x00), Some(0x00), Some(0x00),
    Some(0x4C), Some(0x8D), Some(0x0D), None, None, None, None,
    Some(0xC6), Some(0x05), None, None, None, None, Some(0x01),
    Some(0x48), Some(0x89), Some(0x02),
    Some(0x4C), Some(0x89), Some(0x42), Some(0x08),
    Some(0x4C), Some(0x8D), Some(0x05), None, None, None, None,
    Some(0x4C), Some(0x89), Some(0x4A), Some(0x10),
    Some(0xC7), Some(0x00), Some(0x00), Some(0x00), Some(0x00), Some(0x00),
    Some(0x4C), Some(0x89), Some(0x42), Some(0x18),
    Some(0xE8), None, None, None, None,
];

/// Resolved RVAs required to install the title-thread native bridge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BridgeSites {
    /// RVA of the `E8 07 00 00 00` call instruction (`0x01ba_e8a4` on v1.0.2.1).
    pub hook_call: usize,
    /// RVA of `CheatsUpdate` (`0x01ba_e8b0` on v1.0.2.1).
    pub cheats_update: usize,
    /// RVA of `Site::Defer` (`0x002e_5b80` on v1.0.2.1).
    pub defer: usize,
}

fn match_wildcard(haystack: &[u8], pattern: &[Option<u8>]) -> bool {
    haystack.len() >= pattern.len()
        && pattern
            .iter()
            .enumerate()
            .all(|(i, p)| p.is_none_or(|b| haystack[i] == b))
}

/// Locates `pattern` across executable sections, succeeding only when matched
/// **exactly once** across the entire image.
fn find_unique(code: &[(usize, &[u8])], pattern: &[Option<u8>]) -> Result<(usize, usize), &'static str> {
    let first = pattern
        .iter()
        .enumerate()
        .find_map(|(i, p)| p.map(|b| (i, b)))
        .ok_or("pattern has no fixed byte")?;
    let mut found: Option<(usize, usize)> = None;
    for (sec_idx, &(start, bytes)) in code.iter().enumerate() {
        if bytes.len() < pattern.len() {
            continue;
        }
        let max_off = bytes.len() - pattern.len();
        let mut off = 0usize;
        while off <= max_off {
            // Skip ahead quickly using the first fixed byte anchor.
            let Some(rel) = bytes[off + first.0..=max_off + first.0]
                .iter()
                .position(|&b| b == first.1)
            else {
                break;
            };
            let cand = off + rel;
            if match_wildcard(&bytes[cand..], pattern) {
                if found.is_some() {
                    return Err("pattern matched more than once");
                }
                found = Some((sec_idx, start + cand));
            }
            off = cand + 1;
        }
    }
    found.ok_or("pattern not found")
}

/// Resolves [`BridgeSites`] from executable code slices without modifying anything.
pub fn resolve_bridge_sites(code: &[(usize, &[u8])], image_size: usize) -> Result<BridgeSites, String> {
    let (_, hook_wrap) = find_unique(code, PAT_HOOK_AND_CHEATS_UPDATE)
        .map_err(|why| format!("HookCall+CheatsUpdate {why}"))?;
    let hook_call = hook_wrap + 4;
    let cheats_update = hook_wrap + 16;

    let (defer_sec, defer_at) =
        find_unique(code, PAT_DEFER_CALLER).map_err(|why| format!("DeferCaller {why}"))?;
    let (sec_start, sec_bytes) = code[defer_sec];
    let local = defer_at - sec_start;
    let disp_bytes: [u8; 4] = sec_bytes
        .get(local + 48..local + 52)
        .ok_or_else(|| "DeferCaller rel32 truncated".to_owned())?
        .try_into()
        .map_err(|_| "DeferCaller rel32 conversion failed".to_owned())?;
    let rel = i32::from_le_bytes(disp_bytes);
    let defer_signed = (defer_at + 52) as i64 + i64::from(rel);
    let defer = usize::try_from(defer_signed)
        .ok()
        .filter(|&rva| rva > 0 && rva < image_size)
        .ok_or_else(|| format!("Defer target {defer_signed:#x} outside image"))?;
    let defer_in_code = code
        .iter()
        .any(|&(s, b)| defer >= s && defer < s.saturating_add(b.len()));
    if !defer_in_code {
        return Err(format!("Defer target {defer:#x} is not inside an executable section"));
    }

    Ok(BridgeSites {
        hook_call,
        cheats_update,
        defer,
    })
}

/// Whether `LARP_TRAINER_NATIVES` / `VICTORY_TRAINER_NATIVES` allows installing the title-thread native bridge.
/// Enabled by default; `0` / `off` / `false` turns it off completely.
pub fn env_enabled() -> bool {
    let val = std::env::var(ENV).or_else(|_| std::env::var(LEGACY_ENV));
    match val {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"),
        Err(_) => true,
    }
}

/// 14-byte position-independent absolute jump: `jmp qword ptr [rip + 0]; u64(to)`.
pub fn far_jump_stub(to: usize) -> [u8; 14] {
    let mut code = [0xFF, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    code[6..14].copy_from_slice(&(to as u64).to_le_bytes());
    code
}

/// Computes the 4-byte `rel32` displacement for a 5-byte `call` starting at `call_addr`.
pub fn call_rel32(call_addr: usize, target: usize) -> Option<[u8; 4]> {
    let disp = target as i64 - (call_addr as i64 + 5);
    i32::try_from(disp).ok().map(i32::to_le_bytes)
}

/// Engine `CHEAT_QUEUE = 4` 32-byte closure descriptor.
#[repr(C)]
struct DeferClosure {
    data: *mut u32,
    call: unsafe extern "win64" fn(*mut u32),
    copy: unsafe extern "win64" fn(*mut u32, *const u32),
    drop: unsafe extern "win64" fn(*mut u32),
}

/// RAGE script native `scrNativeCallContext`.
#[repr(C)]
struct CallContext {
    args: *mut u64,
    ret: *mut u64,
    count: i32,
    rest: [u32; 23],
}

/// 16-byte aligned argument/return buffer (vector args use aligned `vmovaps`).
#[repr(C, align(16))]
struct AlignedSlots([u64; NATIVE_SLOTS]);

struct InstalledBridge {
    #[cfg(windows)]
    base: usize,
    natives: NativeTable,
    #[cfg(windows)]
    cheats_update: unsafe extern "win64" fn(),
    #[cfg(windows)]
    defer: unsafe extern "win64" fn(u32, *const DeferClosure),
}

static MODE: AtomicU8 = AtomicU8::new(MODE_NOT_INSTALLED);
static BROKEN: AtomicBool = AtomicBool::new(false);
static FRAMES: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
static EXECUTED: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static BRIDGE: OnceLock<InstalledBridge> = OnceLock::new();
static QUEUE: Mutex<VecDeque<RawBridgeWork>> = Mutex::new(VecDeque::new());
#[cfg(windows)]
static TICKET: AtomicU64 = AtomicU64::new(0);

/// Returns the current bridge status.
pub fn status() -> Status {
    if BROKEN.load(Ordering::Acquire) {
        return Status::Broken;
    }
    match MODE.load(Ordering::Acquire) {
        MODE_DISABLED => Status::Disabled,
        MODE_UNAVAILABLE => Status::Unavailable,
        MODE_READY => Status::Ready(BRIDGE.get().map_or(0, |b| b.natives.len())),
        _ => Status::NotInstalled,
    }
}

/// Number of `CheatsUpdate` frames observed since the hook was installed.
pub fn frames_seen() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// Number of queued items dropped due to queue saturation (`MAX_PENDING`).
pub fn dropped_count() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

/// Whether the bridge is ready, not broken, and has uniquely resolved `hash`.
pub fn has_native(hash: u64) -> bool {
    if BROKEN.load(Ordering::Acquire) || MODE.load(Ordering::Acquire) != MODE_READY {
        return false;
    }
    BRIDGE.get().is_some_and(|b| b.natives.find(hash).is_some())
}

/// Enqueues a closure to execute on the title's own thread inside `CHEAT_QUEUE = 4`.
pub fn enqueue(work: RawBridgeWork) -> bool {
    if BROKEN.load(Ordering::Acquire) || MODE.load(Ordering::Acquire) != MODE_READY {
        return false;
    }
    let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if q.len() >= MAX_PENDING {
        q.pop_front();
        DROPPED.fetch_add(1, Ordering::Relaxed);
    }
    q.push_back(work);
    true
}

/// Drains up to [`MAX_PER_TICK`] items from `queue` using `invoker`, tripping
/// `broken` and clearing remaining tasks if any closure panics.
fn drain_queue(
    queue: &Mutex<VecDeque<RawBridgeWork>>,
    broken: &AtomicBool,
    invoker: &dyn RawNativeInvoker,
) -> usize {
    if broken.load(Ordering::Acquire) {
        return 0;
    }
    let mut batch: Vec<RawBridgeWork> = Vec::new();
    if let Ok(mut q) = queue.try_lock() {
        while batch.len() < MAX_PER_TICK {
            let Some(item) = q.pop_front() else { break };
            batch.push(item);
        }
    } else {
        return 0;
    }
    let mut ran = 0usize;
    for item in batch {
        if broken.load(Ordering::Acquire) {
            break;
        }
        let ok = catch_unwind(AssertUnwindSafe(|| item(invoker))).is_ok();
        if !ok {
            broken.store(true, Ordering::Release);
            if let Ok(mut q) = queue.lock() {
                q.clear();
            }
            tracing::error!("victory trainer bridge: panic inside title-thread task; circuit breaker tripped");
            break;
        }
        ran += 1;
    }
    ran
}

/// Executes a synchronous native handler at `entry` with `args` (<= 32 slots).
///
/// # Safety
/// Must be called on a title thread inside `CHEAT_QUEUE = 4` with `entry`
/// pointing to a valid RAGE native handler matching the expected argument slots.
#[cfg(windows)]
unsafe fn call_native_raw(entry: usize, args: &[u64]) -> [u64; 4] {
    let mut arg_slots = AlignedSlots([0u64; NATIVE_SLOTS]);
    let count = args.len().min(NATIVE_SLOTS);
    arg_slots.0[..count].copy_from_slice(&args[..count]);
    let mut ret_slots = AlignedSlots([0u64; NATIVE_SLOTS]);
    let mut ctx = CallContext {
        args: arg_slots.0.as_mut_ptr(),
        ret: ret_slots.0.as_mut_ptr(),
        count: count as i32,
        rest: [0u32; 23],
    };
    // SAFETY: `entry` is a verified RAGE native handler taking `*mut CallContext`.
    let handler: unsafe extern "win64" fn(*mut CallContext) = unsafe { std::mem::transmute(entry) };
    // SAFETY: `ctx` and its 16-byte aligned slot buffers live across the call.
    unsafe { handler(&mut ctx) };
    [ret_slots.0[0], ret_slots.0[1], ret_slots.0[2], ret_slots.0[3]]
}

#[cfg(windows)]
struct LiveNativeInvoker<'a> {
    base: usize,
    natives: &'a NativeTable,
}

#[cfg(windows)]
impl RawNativeInvoker for LiveNativeInvoker<'_> {
    fn has_native(&self, hash: u64) -> bool {
        self.natives.find(hash).is_some()
    }

    fn invoke(&self, hash: u64, args: &[u64], ret: &mut [u64; 4]) -> bool {
        if BROKEN.load(Ordering::Acquire) || args.len() > NATIVE_SLOTS {
            return false;
        }
        let Some(rva) = self.natives.find(hash) else {
            return false;
        };
        let entry = self.base.wrapping_add(rva as usize);
        // SAFETY: invoked exclusively inside `deferred_trampoline` on the title thread.
        *ret = unsafe { call_native_raw(entry, args) };
        true
    }
}

#[cfg(windows)]
unsafe extern "win64" fn copy_ticket(to: *mut u32, from: *const u32) {
    if !to.is_null() && !from.is_null() {
        // SAFETY: the title's queue slot and our static `TICKET` are valid 4-byte targets.
        unsafe { to.write_unaligned(from.read_unaligned()) };
    }
}

#[cfg(windows)]
unsafe extern "win64" fn drop_ticket(_ticket: *mut u32) {}

#[cfg(windows)]
unsafe extern "win64" fn deferred_trampoline(_ticket: *mut u32) {
    if BROKEN.load(Ordering::Acquire) {
        return;
    }
    let Some(bridge) = BRIDGE.get() else {
        return;
    };
    let invoker = LiveNativeInvoker {
        base: bridge.base,
        natives: &bridge.natives,
    };
    let ran = drain_queue(&QUEUE, &BROKEN, &invoker);
    if ran > 0 && EXECUTED.fetch_add(ran as u64, Ordering::Relaxed) == 0 {
        tracing::info!(
            ran,
            "victory trainer bridge: first title-thread task batch executed in CHEAT_QUEUE=4"
        );
    }
}

#[cfg(windows)]
extern "win64" fn frame_hook() {
    let Some(bridge) = BRIDGE.get() else {
        return;
    };
    // SAFETY: original `CheatsUpdate` called where the title itself calls it.
    unsafe { (bridge.cheats_update)() };
    if FRAMES.fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::info!("victory trainer bridge: first title CheatsUpdate frame observed");
    }
    if BROKEN.load(Ordering::Acquire) {
        return;
    }
    // Never block the title thread: if the UI thread holds `QUEUE`, check next frame.
    let has_work = QUEUE.try_lock().is_ok_and(|q| !q.is_empty());
    if !has_work {
        return;
    }
    let closure = DeferClosure {
        data: TICKET.as_ptr().cast(),
        call: deferred_trampoline,
        copy: copy_ticket,
        drop: drop_ticket,
    };
    // SAFETY: `bridge.defer` is the verified `Site::Defer` function; it copies the
    // 4-byte ticket via `copy_ticket` before returning and runs `deferred_trampoline`
    // at the safe rest point of `CHEAT_QUEUE = 4`.
    unsafe { (bridge.defer)(CHEAT_QUEUE, &closure) };
}

/// Summary returned by [`install`] for startup logging.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InstallReport {
    Disabled,
    Unavailable(String),
    Ready {
        native_count: usize,
        repeated: usize,
        unplaced: usize,
        sites: BridgeSites,
    },
}

/// Scans the mapped title image for hook sites and native handlers, then installs
/// the `CheatsUpdate` -> `CHEAT_QUEUE = 4` title-thread bridge.
///
/// Fails closed without patching a single byte if `VICTORY_TRAINER_NATIVES=0`,
/// if any AOB pattern is missing/ambiguous, or if `.pdata` scanning fails.
///
/// # Safety
/// `base` must be the mapped title PE image described by `info`, and no title
/// thread may be executing yet.
#[cfg(windows)]
pub unsafe fn install(base: usize, info: &larp_pe::ImageInfo) -> InstallReport {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let fail_unavailable = |why: String| -> InstallReport {
        MODE.store(MODE_UNAVAILABLE, Ordering::Release);
        tracing::warn!(reason = %why, "larp trainer bridge: unavailable");
        InstallReport::Unavailable(why)
    };

    if !env_enabled() {
        MODE.store(MODE_DISABLED, Ordering::Release);
        tracing::info!(env = ENV, "larp trainer bridge: disabled by env");
        return InstallReport::Disabled;
    }
    if BRIDGE.get().is_some() {
        return match status() {
            Status::Ready(n) => InstallReport::Ready {
                native_count: n,
                repeated: 0,
                unplaced: 0,
                sites: BridgeSites {
                    hook_call: 0,
                    cheats_update: 0,
                    defer: 0,
                },
            },
            _ => InstallReport::Unavailable("bridge already initialized".to_owned()),
        };
    }

    let img_size = info.size_of_image as usize;
    let fits = |s: &&larp_pe::SectionInfo| {
        u64::from(s.rva) + u64::from(s.virtual_size) <= u64::from(info.size_of_image)
    };
    let section_slice = |s: &larp_pe::SectionInfo| -> &[u8] {
        // SAFETY: caller guarantees `base..base + size_of_image` is mapped and idle.
        unsafe { std::slice::from_raw_parts((base + s.rva as usize) as *const u8, s.virtual_size as usize) }
    };

    let code: Vec<(usize, &[u8])> = info
        .sections
        .iter()
        .filter(|s| s.characteristics & SCN_MEM_EXECUTE != 0)
        .filter(fits)
        .map(|s| (s.rva as usize, section_slice(s)))
        .collect();
    let sites = match resolve_bridge_sites(&code, img_size) {
        Ok(s) => s,
        Err(why) => return fail_unavailable(why),
    };

    let pdata_fns = info
        .sections
        .iter()
        .filter(fits)
        .find(|s| s.name == ".pdata")
        .map(|s| functions_of_pdata(section_slice(s)))
        .unwrap_or_default();
    let natives = NativeTable::scan(&code, &pdata_fns);
    if natives.len() < 1000 || natives.find(HASH_PLAYER_PED_ID).is_none() {
        return fail_unavailable(format!(
            "native scan incomplete (found {}, PLAYER_PED_ID present={})",
            natives.len(),
            natives.find(HASH_PLAYER_PED_ID).is_some()
        ));
    }

    let call_addr = base + sites.hook_call;
    let stub_page = match crate::tls::near(call_addr, 0) {
        Ok(p) => p,
        Err(e) => return fail_unavailable(format!("near stub allocation failed: {e}")),
    };
    let stub_addr = stub_page as usize;
    let Some(rel_bytes) = call_rel32(call_addr, stub_addr) else {
        return fail_unavailable("near stub out of rel32 range".to_owned());
    };
    let jump = far_jump_stub(frame_hook as *const () as usize);
    // SAFETY: `stub_page` is a freshly allocated RW page owned by us.
    unsafe { std::ptr::copy_nonoverlapping(jump.as_ptr(), stub_page, jump.len()) };
    let mut old_prot = 0u32;
    // SAFETY: marking our own 4 KiB stub page RX before exposing it to the title.
    if unsafe { VirtualProtect(stub_page.cast(), 4096, PAGE_EXECUTE_READ, &mut old_prot) } == 0 {
        return fail_unavailable("VirtualProtect(RX) on trainer stub failed".to_owned());
    }
    // SAFETY: flushing instruction cache for the newly written jump stub.
    unsafe { FlushInstructionCache(GetCurrentProcess(), stub_page.cast(), jump.len()) };

    let native_count = natives.len();
    let repeated = natives.repeated;
    let unplaced = natives.unplaced;
    // SAFETY: `sites.cheats_update` and `sites.defer` were uniquely AOB-verified inside `.text`.
    let cheats_update: unsafe extern "win64" fn() =
        unsafe { std::mem::transmute(base + sites.cheats_update) };
    let defer: unsafe extern "win64" fn(u32, *const DeferClosure) =
        unsafe { std::mem::transmute(base + sites.defer) };
    let _ = BRIDGE.set(InstalledBridge {
        base,
        natives,
        cheats_update,
        defer,
    });

    // SAFETY: title is not running yet; `patch_bytes` verifies `[0x07, 0, 0, 0]` before writing.
    if let Err(e) = unsafe { crate::callhook::patch_bytes(call_addr + 1, &[0x07, 0, 0, 0], &rel_bytes) } {
        return fail_unavailable(format!("patch HookCall failed: {e}"));
    }

    MODE.store(MODE_READY, Ordering::Release);
    tracing::info!(
        native_count,
        repeated,
        unplaced,
        hook_call = format_args!("{:#x}", sites.hook_call),
        cheats_update = format_args!("{:#x}", sites.cheats_update),
        defer = format_args!("{:#x}", sites.defer),
        "victory trainer bridge: ready"
    );
    InstallReport::Ready {
        native_count,
        repeated,
        unplaced,
        sites,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    fn synth_handler(hash: u64, far_js: bool) -> Vec<u8> {
        let mut c = vec![0x56, 0x57, 0x48, 0x83, 0xEC, 0x28];
        c.extend(COUNT_CHECK);
        c.extend([0x48, 0x89, 0xCE]);
        if far_js {
            c.extend([0x0F, 0x88]);
            c.extend(1i32.to_le_bytes());
        } else {
            c.extend([0x78, 0x01]);
        }
        c.push(0xC3);
        c.extend([0x48, 0x8B, 0x06, 0x48, 0xB9]);
        c.extend(hash.to_le_bytes());
        c.extend([0x48, 0x89, 0x08, 0xC3]);
        c
    }

    #[test]
    fn abi_layouts_match_rage9_expectations() {
        assert_eq!(std::mem::size_of::<DeferClosure>(), 32);
        assert_eq!(std::mem::align_of::<AlignedSlots>(), 16);
        assert_eq!(std::mem::offset_of!(CallContext, args), 0x00);
        assert_eq!(std::mem::offset_of!(CallContext, ret), 0x08);
        assert_eq!(std::mem::offset_of!(CallContext, count), 0x10);
    }

    #[test]
    fn native_scanner_extracts_unique_handlers_and_drops_duplicates_or_unplaced() {
        let mut code = Vec::new();
        let mut fns = Vec::new();
        let mut add_fn = |bytes: &[u8], with_pdata: bool| -> u32 {
            let begin = 0x1000 + code.len() as u32;
            code.extend_from_slice(bytes);
            if with_pdata {
                fns.push((begin, begin + bytes.len() as u32));
            }
            code.resize(code.len().next_multiple_of(64), 0xCC);
            begin
        };
        let r1 = add_fn(&synth_handler(0xAAAA_1111_2222_3333, false), true);
        let r2 = add_fn(&synth_handler(0xBBBB_4444_5555_6666, true), true);
        let _dup1 = add_fn(&synth_handler(0xCCCC_0000_0000_0001, false), true);
        let _dup2 = add_fn(&synth_handler(0xCCCC_0000_0000_0001, false), true);
        let _unp = add_fn(&synth_handler(0xDDDD_0000_0000_0002, false), false);
        let _blk = add_fn(&synth_handler(BLOCKED_ASYNC_NATIVES[0], false), true);

        let table = NativeTable::scan(&[(0x1000, &code)], &fns);
        assert_eq!(table.find(0xAAAA_1111_2222_3333), Some(r1));
        assert_eq!(table.find(0xBBBB_4444_5555_6666), Some(r2));
        assert_eq!(table.find(0xCCCC_0000_0000_0001), None);
        assert_eq!(table.find(0xDDDD_0000_0000_0002), None);
        // Blocked async/unsafe native is refused even when present in `.text`.
        assert_eq!(table.find(BLOCKED_ASYNC_NATIVES[0]), None);
        assert_eq!(table.repeated, 1);
        assert_eq!(table.unplaced, 1);
    }

    #[test]
    fn bridge_sites_require_unique_aob_and_in_code_defer_target() {
        let mut code = vec![0xCCu8; 0x1000];
        let hook_off = 0x100usize;
        for (i, b) in PAT_HOOK_AND_CHEATS_UPDATE.iter().enumerate() {
            code[hook_off + i] = b.unwrap_or(0x11);
        }
        let defer_caller_off = 0x400usize;
        for (i, b) in PAT_DEFER_CALLER.iter().enumerate() {
            code[defer_caller_off + i] = b.unwrap_or(0x00);
        }
        // Point Defer rel32 back to 0x1000 + 0x0200 (inside `.text`).
        let rel = (0x200i32) - ((defer_caller_off + 52) as i32);
        code[defer_caller_off + 48..defer_caller_off + 52].copy_from_slice(&rel.to_le_bytes());

        let sites = resolve_bridge_sites(&[(0x1000, &code)], 0x10_0000).expect("unique sites");
        assert_eq!(sites.hook_call, 0x1000 + hook_off + 4);
        assert_eq!(sites.cheats_update, 0x1000 + hook_off + 16);
        assert_eq!(sites.defer, 0x1000 + 0x200);

        // Duplicating HookCall+CheatsUpdate MUST fail closed.
        let mut dup = code.clone();
        for (i, b) in PAT_HOOK_AND_CHEATS_UPDATE.iter().enumerate() {
            dup[0x800 + i] = b.unwrap_or(0x22);
        }
        assert!(resolve_bridge_sites(&[(0x1000, &dup)], 0x10_0000).is_err());

        // Pointing Defer outside executable section MUST fail closed.
        let mut bad_defer = code.clone();
        let bad_rel = 0x5000i32;
        bad_defer[defer_caller_off + 48..defer_caller_off + 52]
            .copy_from_slice(&bad_rel.to_le_bytes());
        assert!(resolve_bridge_sites(&[(0x1000, &bad_defer)], 0x10_0000).is_err());
    }

    #[test]
    fn drain_queue_trips_circuit_breaker_on_panic_and_clears_remaining() {
        struct DummyInvoker;
        impl RawNativeInvoker for DummyInvoker {
            fn has_native(&self, _: u64) -> bool {
                true
            }
            fn invoke(&self, _: u64, _: &[u64], _: &mut [u64; 4]) -> bool {
                true
            }
        }
        let q = Mutex::new(VecDeque::<RawBridgeWork>::new());
        let broken = AtomicBool::new(false);
        let ran = Arc::new(AtomicUsize::new(0));
        let r1 = ran.clone();
        let r3 = ran.clone();
        {
            let mut lock = q.lock().unwrap();
            lock.push_back(Box::new(move |_| {
                r1.fetch_add(1, Ordering::Relaxed);
            }));
            lock.push_back(Box::new(|_| panic!("simulated title callback panic")));
            lock.push_back(Box::new(move |_| {
                r3.fetch_add(10, Ordering::Relaxed);
            }));
        }
        let count = drain_queue(&q, &broken, &DummyInvoker);
        assert_eq!(count, 1);
        assert_eq!(ran.load(Ordering::Relaxed), 1);
        assert!(broken.load(Ordering::Acquire));
        assert!(q.lock().unwrap().is_empty());
        // Subsequent drains refuse to run while broken.
        q.lock().unwrap().push_back(Box::new(|_| {}));
        assert_eq!(drain_queue(&q, &broken, &DummyInvoker), 0);
    }

    #[test]
    fn far_jump_and_rel32_encoding_are_exact() {
        assert_eq!(
            far_jump_stub(0x0123_4567_89AB_CDEF),
            [0xFF, 0x25, 0, 0, 0, 0, 0xEF, 0xCD, 0xAB, 0x89, 0x67, 0x45, 0x23, 0x01]
        );
        assert_eq!(call_rel32(0x1000, 0x1005), Some([0, 0, 0, 0]));
        assert_eq!(call_rel32(0x1000, 0x1000), Some((-5i32).to_le_bytes()));
        assert_eq!(call_rel32(0x1000, 0x1_0000_1005), None);
    }

    #[test]
    fn retail_exe_bridge_sites_and_6805_natives_verify_when_present() {
        let Some(dir) = std::env::var_os("LARP_GAME_DIR").or_else(|| std::env::var_os("VICTORY_GAME_DIR")) else {
            return;
        };
        let path = std::path::Path::new(&dir).join("game_scarlett_master.exe");
        let Ok(data) = std::fs::read(&path) else {
            return;
        };
        let info = larp_pe::ImageInfo::parse(&data).expect("valid PE32+");
        let sec_bytes = |s: &larp_pe::SectionInfo| {
            let len = s.file_size.min(s.virtual_size) as usize;
            &data[s.file_offset as usize..s.file_offset as usize + len]
        };
        let code: Vec<(usize, &[u8])> = info
            .sections
            .iter()
            .filter(|s| s.characteristics & SCN_MEM_EXECUTE != 0)
            .map(|s| (s.rva as usize, sec_bytes(s)))
            .collect();
        let sites = resolve_bridge_sites(&code, info.size_of_image as usize).expect("retail sites");
        assert_eq!(sites.hook_call, 0x01ba_e8a4);
        assert_eq!(sites.cheats_update, 0x01ba_e8b0);
        assert_eq!(sites.defer, 0x002e_5b80);

        let pdata = info
            .sections
            .iter()
            .find(|s| s.name == ".pdata")
            .map(sec_bytes)
            .expect(".pdata section");
        let natives = NativeTable::scan(&code, &functions_of_pdata(pdata));
        assert!(natives.len() >= 6800, "expected >=6800 natives, got {}", natives.len());
        // Spot-check core V3 hashes verified on v1.0.2.1.
        for &(hash, expected_rva) in &[
            (HASH_PLAYER_PED_ID, 0x0450_4480u32),
            (0x3BD9_0347_5A3C_78C9, 0x03c1_4370), // SET_ENTITY_INVINCIBLE
            (0x4943_58BE_0455_E1F9, 0x04a9_0c30), // SET_PED_INFINITE_AMMO_CLIP
            (0x562E_51A9_867E_ED7D, 0x04a9_3300), // SET_VEHICLE_FIXED
            (0xA2B8_2B1A_A25E_D1FD, 0x04bf_8600), // SET_ATTRIBUTE_BASE_RANK
            (0xD6FB_F21F_5B37_1DC1, 0x04bf_3be0), // GET_ATTRIBUTE_RANK
            (0x5C09_919C_EC2D_CB5D, 0x03e8_a2d0), // _INVENTORY_GET_INVENTORY_ID_FROM_PED
            (0x74C5_D2DA_F356_C98E, 0x0450_8320), // VI_SET_SPECIAL_ABILITY_CHARGE
            (0xCB46_5154_10D6_6217, 0x0450_1440), // VI_GET_SPECIAL_ABILITY_CHARGE
            (0x1430_8F21_7766_3DBB, 0x0450_7fd0), // SET_PLAYER_HEALTH_RECHARGE_MULTIPLIER
            (0x5AF5_C62E_F7A4_07F0, 0x04bd_6370), // SET_PED_MOVE_RATE_OVERRIDE
            (0x9D38_25FF_88C2_ACF0, 0x04a8_6fc0), // GET_VEHICLE_FUEL_STATUS
            (0x6B5A_E56C_DDA2_D72A, 0x04a9_05b0), // SET_VEHICLE_MIN_FUEL_FRACTION
            (0x27AF_2B2C_B362_AC7B, 0x04a9_0d90), // SET_VEHICLE_FUEL_FRACTION
            (0x9076_F447_0511_F663, 0x03c1_4ac0), // SET_ENTITY_PROOFS
            (0x62DC_6767_1EB5_7C32, 0x04a9_2330), // SET_VEHICLE_CAN_BREAK
            (0x00D7_6C63_BC94_B752, 0x04a9_23f0), // SET_VEHICLE_CAN_DEFORM_WHEELS
            (0x989E_1E5C_5BFD_6C63, 0x04a9_3240), // SET_VEHICLE_EXPLODES_ON_HIGH_EXPLOSION_DAMAGE
            (0x8654_434E_3B9D_386C, 0x04a9_4ef0), // SET_VEHICLE_WHEELS_CAN_BREAK_OFF_WHEN_BLOW_UP
            (0x40BE_3B9C_E6EC_01B3, 0x04bd_8670), // SET_PED_CONFIG_FLAG
            (0xF8A2_AA26_6908_7595, 0x04a9_2fe0), // SET_VEHICLE_DOORS_LOCKED
            (0xB0DB_962C_3798_02EB, 0x04a8_6480), // GET_VEHICLE_DOOR_LOCK_STATUS
            (0x88C9_7E5E_37D8_2C5F, 0x03e9_1db0), // SET_PED_WANTED_LEVEL
            (0x01F6_A4A5_A6E8_B0E5, 0x03e9_20d0), // SET_WEATHER_TYPE
            (0xA0A8_2DD5_D52B_BF6E, 0x03e9_2150), // SET_RAIN
            (0x247E_EB50_28B5_3208, 0x03e9_1fc0), // SET_WEATHER_PAUSED
            (0xECE1_B516_27A2_01A3, 0x03e8_3470), // CLEAR_WEATHER_TYPE_PERSIST
            (0x9001_C33C_7F5C_670E, 0x03e8_30b0), // CLEAR_OVERRIDE_WEATHER
            (0x62CC_82FF_B7FE_BD6A, 0x044c_9430), // TASK_VEHICLE_DRIVE_WANDER
            (0x69A0_F5D6_F760_0D04, 0x044c_9390), // TASK_VEHICLE_DRIVE_TO_COORD_LONGRANGE
            (0xE950_0D32_1E10_C3ED, 0x044b_d630), // CLEAR_PED_TASKS
            (0x4696_A1E6_56B0_C1F5, 0x04a8_3e40), // GET_LAST_DRIVEN_VEHICLE
            (0x9C81_75D8_D69C_4A3E, 0x04a8_2e70), // GET_DRIVER_OF_VEHICLE
            (0x53E2_5C7A_DC65_CCAE, 0x03c1_36d0), // SET_ENTITY_COORDS_NO_OFFSET
            (0x61E3_F9C2_08A4_F29D, 0x04bf_8ea0), // SET_PED_INTO_VEHICLE
        ] {
            assert_eq!(natives.find(hash), Some(expected_rva), "hash {hash:#018x}");
        }
    }
}
