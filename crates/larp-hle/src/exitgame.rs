//! The pause menu's "Exit Game" (build 1.0.2.1).
//!
//! The title's interface has a whole quit path: the Game page's Exit item, a
//! "Quit Game" warning, then a `StateDispatchScriptEvent` that sends the
//! scripts `EXIT_GAME`. A console has nowhere to quit to, so there the scripts
//! load the last save again. Here the event ends the title the way the
//! window's close button does (`lifecycle::end_title`: suspended, the pipeline
//! cache saved, then the process ends), and the scripts never get it.
//!
//! How: that state's enter function (slot 8 of its vtable) builds the event
//! from the state and hands the state's hash (`+0x20`) to the script event
//! manager. The slot gets ours, which ends the title for `EXIT_GAME` and calls
//! the title's function for every other event (Store, Photo Mode, New Game).
//!
//! The item itself shows only while `pause_menu.DataProvider.ExitGameVisible`
//! is true, which a console build never sets. That binding is text in the
//! pause menu's interface file (`pause_menu/screens/root/pause_menu_main`),
//! which the title reads through DirectStorage: when an inflated read holds
//! the Exit item's binding exactly as the file has it (the length-prefixed
//! path, then `PREFAB_List_Item_Exit`), `patch_inflated` makes it bind to
//! `SavingAvailable` (as long a name), so the item shows whenever the game can
//! be saved, as Save does. Those 15 bytes in memory are all that changes.
//!
//! `LARP_EXIT_GAME=0` leaves both alone.

use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering};

const PREFERRED: usize = 0x1_4000_0000;
/// `StateDispatchScriptEvent`'s vtable, slot 8 (RVA).
const SLOT: usize = 0x062f_1010;
/// The function that slot holds: builds the event and dispatches it (RVA).
const ENTER: usize = 0x027d_d320;
/// `push rsi; push rdi; sub rsp,38h; lea rdi,[rsp+20h]`.
const ENTER_PROLOGUE: [u8; 11] = [
    0x56, 0x57, 0x48, 0x83, 0xEC, 0x38, 0x48, 0x8D, 0x7C, 0x24, 0x20,
];
/// Where the state keeps the event's hash.
const HASH_AT: usize = 0x20;
/// joaat("EXIT_GAME").
const EXIT_GAME: u32 = 0xF352_993A;
/// The Exit item's binding as the interface file holds it: a string (`fd ff`,
/// length with its NUL), the item's other fields, then the item's name.
const EXIT_BINDING: &[u8] = b"\xfd\xff\x28\x00\x00\x00pause_menu.DataProvider.ExitGameVisible\x00\
\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\x0e\x00\x00\x00\x00\x00\x00\x00\
\xfd\xff\x16\x00\x00\x00PREFAB_List_Item_Exit";
/// Where `ExitGameVisible` starts in it, and what it becomes.
const NAME_AT: usize = 6 + "pause_menu.DataProvider.".len();
const BOUND_TO: &[u8; 15] = b"SavingAvailable";
/// The largest inflated read looked at: the title reads its archives' files
/// in chunks of 64 KiB.
const LOOKED_AT: usize = 0x1_0000;

static WANTED: LazyLock<bool> =
    LazyLock::new(|| !std::env::var("LARP_EXIT_GAME").is_ok_and(|v| v.trim() == "0"));
/// The title's enter function (0: not hooked).
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

type Enter = unsafe extern "system" fn(*mut u8);

unsafe extern "system" fn entered(state: *mut u8) {
    // SAFETY: the title calls slot 8 with its state object, which holds the hash at +0x20.
    let hash = unsafe { (state.add(HASH_AT) as *const u32).read_unaligned() };
    if hash == EXIT_GAME {
        tracing::info!(
            "pause menu: Exit Game chosen; ending the title as its window's close button does"
        );
        crate::modules::lifecycle::end_title("Exit Game in the pause menu", Box::new(|| {}));
        return;
    }
    let original = ORIGINAL.load(Ordering::Acquire);
    // SAFETY: the function the slot held, called as the title would have.
    unsafe { std::mem::transmute::<usize, Enter>(original)(state) }
}

/// Puts `entered` in the slot when the image is build 1.0.2.1 (the slot holds
/// the expected function and its prologue matches).
///
/// # Safety
/// `base` is the mapped, relocated title image and no title thread runs yet.
pub unsafe fn install(base: usize) {
    if !*WANTED {
        return;
    }
    let slot = (base + SLOT) as *mut usize;
    // SAFETY: the caller's promise; both RVAs lie inside the image.
    let (held, prologue) = unsafe {
        (
            slot.read_unaligned(),
            std::slice::from_raw_parts((base + ENTER) as *const u8, ENTER_PROLOGUE.len()),
        )
    };
    if held != base + ENTER || prologue != ENTER_PROLOGUE {
        tracing::warn!(
            held = format_args!("{:#x}", held.wrapping_sub(base) + PREFERRED),
            "pause menu: the script event state differs (another build?): Exit Game is left to the title"
        );
        return;
    }
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let mut old = 0u32;
    // SAFETY: one pointer-sized slot of the image's read-only data.
    if unsafe { VirtualProtect(slot.cast(), 8, PAGE_READWRITE, &mut old) } == 0 {
        tracing::warn!(
            "pause menu: the script event state's slot could not be made writable; Exit Game is left to the title"
        );
        return;
    }
    ORIGINAL.store(held, Ordering::Release);
    // SAFETY: the slot is writable now; no title thread runs yet.
    unsafe {
        slot.write_unaligned(entered as Enter as usize);
        VirtualProtect(slot.cast(), 8, old, &mut old);
    }
    tracing::info!(
        slot = format_args!("{:#x}", PREFERRED + SLOT),
        "pause menu: Exit Game ends the title (LARP_EXIT_GAME=0 leaves it to the title)"
    );
}

/// Makes the Exit item bind to `SavingAvailable` when `out`, an inflated
/// DirectStorage read, holds its binding exactly as the interface file does.
pub fn patch_inflated(out: &mut [u8]) {
    if out.len() < EXIT_BINDING.len() || out.len() > LOOKED_AT || !*WANTED {
        return;
    }
    let last = out.len() - EXIT_BINDING.len();
    let mut from = 0;
    while let Some(found) = out[from..=last].iter().position(|&b| b == EXIT_BINDING[0]) {
        let at = from + found;
        if out[at..].starts_with(EXIT_BINDING) {
            out[at + NAME_AT..at + NAME_AT + BOUND_TO.len()].copy_from_slice(BOUND_TO);
            tracing::info!(
                "pause menu: the Game page shows its Exit item (ExitGameVisible bound to SavingAvailable)"
            );
            return;
        }
        from = at + 1;
        if from > last {
            return;
        }
    }
}
