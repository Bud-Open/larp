//! Descriptor tables as the title describes them: what a table bound by
//! address holds, told where the title makes it.
//!
//! The title's unit is the fill. A flush that needs a table allocates it in
//! the context's transient page, fills it whole in one call
//! (`descriptor_table_fill`, `cctx_descriptor_table_fill_impl`: the table's
//! address and its layout) and binds it in the same call, on the same
//! thread. Nothing writes the table after the fill, and a table bound again
//! with no fill is the same table: the title forgets its cached tables at
//! every list begin and kick.
//! The front end detours both fill functions; after the
//! title's own fill each leaves a note for its thread ([`filled`]), which
//! the bind call of that very address takes ([`noted`]).
//!
//! The persistent tables of the title's global blocks are bound by address
//! with no fill before the bind. Each is a table object made once at the
//! title's init with its address and its layout (the same layout type), and
//! the objects stand in one array of the title's, read here once the title
//! has made them ([`persistent`]). Their entries are written only through
//! the device's `CopyDescriptorsSimple` (`crate::descriptor::copy_simple`),
//! which tells each write here ([`written`]): a table's count of writes is
//! what a list built from it stands under.
//!
//! A bind call's address is so described in one of two ways or not at all
//! ([`Described`]); the lists made from a description are `crate::draw`'s
//! (`State::table_lists`), which drops a draw that reads a table nothing
//! described: there is no derivation from title memory to fall back on.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// What describes a table bound by address.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Described {
    /// Nothing: not the table of the thread's last fill, not a persistent
    /// table.
    #[default]
    None,
    /// The table of a fill, with the layout the fill was given (title data,
    /// `rage_desc_table_layout`).
    Transient(u64),
    /// Persistent table `i` of the title's array.
    Persistent(u32),
}

/// An entry's class in a layout: its run of words (shader resource views,
/// unordered access views, constant buffer views), in the order the title
/// lays them out. An entry of [`entries`] is its index in the table with
/// the class at [`CLASS_SHIFT`].
pub(crate) const SRV: u32 = 0;
pub(crate) const UAV: u32 = 1;
pub(crate) const CBV: u32 = 2;
pub(crate) const CLASS_SHIFT: u32 = 16;
/// The entry's index in the table.
pub(crate) const INDEX: u32 = 0xFFFF;

thread_local! {
    /// The thread's last fill no bind has taken: the table's address and
    /// its layout (0: none).
    static NOTE: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

/// The title has filled the table at `table` (its CPU address, which is the
/// address its bind passes: the layer's heaps have one address for the CPU
/// and the GPU) whole, as `layout` lays it out. Called by the front end's
/// detour of each fill function after the function returned, on the thread
/// that filled; a fill with no bind after it (a table of no slots on a
/// compute flush) leaves a note the next fill replaces.
///
/// The transient fill reads the shader resource views' words by the count
/// at +11 and the unordered access views' by +13; the persistent tables'
/// writer adds +10 and +12 to those runs. A transient layout with either
/// set would be read in the wrong words by the title's own fill: counted,
/// and the first said.
pub fn filled(table: u64, layout: u64) {
    add(N::Fills, 1);
    if layout != 0 {
        // SAFETY: the layout the title's fill has just read, title data.
        let [a, b] = unsafe { [((layout + 10) as *const u8).read(), ((layout + 12) as *const u8).read()] };
        if a | b != 0 {
            add(N::OddLayouts, 1);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    layout = format_args!("{layout:#x}"),
                    "descriptor tables: a transient table's layout has bytes +10 or +12 set, which its fill does not read \
                     (said once; counted)"
                )
            });
        }
    }
    NOTE.set((table, layout));
}

/// The layout of the calling thread's last fill, if it filled the table at
/// `table`, which the thread binds now: the note is taken. A table with a
/// note is a table just filled, whatever was bound at its address before.
pub(crate) fn noted(table: u64) -> Option<u64> {
    let (at, layout) = NOTE.get();
    (at == table && layout != 0).then(|| {
        NOTE.set((0, 0));
        layout
    })
}

/// What describes `table`, bound with no fill of the calling thread's
/// before it: the persistent table at that address, else nothing.
pub(crate) fn unfilled(table: u64) -> Described {
    persistent().and_then(|p| p.at(table)).map_or(Described::None, Described::Persistent)
}

#[derive(Default)]
struct LayoutCacheEntry {
    layout: u64,
    persistent: bool,
    header_qword: u64,
    raw_bytes: Vec<u8>,
    count: u32,
    entries: Vec<u32>,
}

const LAYOUT_CACHE_LEN: usize = 128;

thread_local! {
    /// Per-thread direct-mapped cache of decoded `rage_desc_table_layout` entries.
    /// Keyed by explicit `(layout, persistent)` (`layout != 0`) and validated on every hit
    /// against the current header qword at `layout + 8` and raw descriptor words at `layout + 24`,
    /// preserving exact `"read from its layout now"` semantics even if object-scoped layouts are freed
    /// and their virtual address is reused.
    static LAYOUT_CACHE: std::cell::RefCell<[LayoutCacheEntry; LAYOUT_CACHE_LEN]> = const {
        std::cell::RefCell::new(
            [const {
                LayoutCacheEntry {
                    layout: 0,
                    persistent: false,
                    header_qword: 0,
                    raw_bytes: Vec::new(),
                    count: 0,
                    entries: Vec::new(),
                }
            }; LAYOUT_CACHE_LEN],
        )
    };
}

/// The size in slots of the table `described` describes, with its entries
/// put into `out` (each its index in the table, its class at
/// [`CLASS_SHIFT`]), read from its layout now. None for no description or
/// no layout. An entry at or past the table's size is left out (said once).
pub(crate) fn entries(described: Described, out: &mut Vec<u32>) -> Option<u32> {
    let (layout, persistent) = match described {
        Described::None => return None,
        Described::Transient(layout) => (layout, false),
        Described::Persistent(i) => (*persistent()?.layouts.get(i as usize)?, true),
    };
    entries_for_layout(layout, persistent, out)
}

fn entries_for_layout(layout: u64, persistent: bool, out: &mut Vec<u32>) -> Option<u32> {
    if layout == 0 {
        return None;
    }
    let bucket = ((layout ^ u64::from(persistent)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 57) as usize;
    // SAFETY: `layout` points to a live `rage_desc_table_layout` header whose
    // first 16 bytes include `count` (+8..+10) and run counts (+10..=+15).
    let header_qword = unsafe { ((layout + 8) as *const u64).read_unaligned() };
    LAYOUT_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        let slot = &mut cache[bucket];
        if slot.layout == layout && slot.persistent == persistent && slot.header_qword == header_qword {
            // SAFETY: `header_qword` matches, so the layout's raw word count at
            // `layout + 24` is still `slot.raw_bytes.len()`. Validate raw bytes
            // in L1D before serving cached entries in case the same address
            // was reused by a new object with identical header counts.
            let current_raw = if slot.raw_bytes.is_empty() {
                &[][..]
            } else {
                unsafe { std::slice::from_raw_parts((layout + 24) as *const u8, slot.raw_bytes.len()) }
            };
            if current_raw == slot.raw_bytes.as_slice() {
                out.extend_from_slice(&slot.entries);
                return Some(slot.count);
            }
        }
        let count = (header_qword & 0xFFFF) as u32;
        let byte = |at: u64| -> u32 { ((header_qword >> ((at - 8) * 8)) & 0xFF) as u32 };
        // The runs as the title's code that fills such a table reads them.
        let runs = if persistent {
            [(SRV, byte(10) + byte(11)), (UAV, byte(12) + byte(13)), (CBV, byte(15))]
        } else {
            [(SRV, byte(11)), (UAV, byte(13)), (CBV, byte(15))]
        };
        let total_words: usize = runs.iter().map(|r| r.1 as usize).sum();
        let raw_len = total_words * 4;
        // SAFETY: `layout + 24` holds `total_words` u32 entries of the live layout.
        let raw_slice = if raw_len == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts((layout + 24) as *const u8, raw_len) }
        };
        slot.raw_bytes.clear();
        slot.raw_bytes.extend_from_slice(raw_slice);

        slot.entries.clear();
        slot.entries.reserve(total_words);
        let mut word_idx = 0usize;
        for (class, n) in runs {
            for _ in 0..n {
                let off = word_idx * 4;
                word_idx += 1;
                let word = u32::from_le_bytes([
                    slot.raw_bytes[off],
                    slot.raw_bytes[off + 1],
                    slot.raw_bytes[off + 2],
                    slot.raw_bytes[off + 3],
                ]);
                let k = word >> 16 & 0x3FF;
                if k >= count {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!(
                            layout = format_args!("{layout:#x}"),
                            k,
                            count,
                            "descriptor tables: a layout names an entry past the table's size; left out (said once)"
                        )
                    });
                    continue;
                }
                slot.entries.push(k | class << CLASS_SHIFT);
            }
        }
        slot.layout = layout;
        slot.persistent = persistent;
        slot.header_qword = header_qword;
        slot.count = count;
        out.extend_from_slice(&slot.entries);
        Some(count)
    })
}

/// The front end's place of the title's array of persistent table objects
/// ([`persistent_tables`]): the array's address, its count, the address of
/// the byte that says they are made, and in an object the offsets of the
/// layout pointer and of the table's address.
static OBJECTS: [AtomicUsize; 5] = [const { AtomicUsize::new(0) }; 5];

/// Where the title keeps its persistent tables: `count` pointers from
/// `array` to table objects, each with its layout pointer at `layout_at`
/// (the low two bits the table's root index) and its table's address at
/// `table_at`; an object is null for a block that has no layout. The title
/// makes them all in one call at its init and then sets the byte at `made`:
/// the array is read once that byte is set. Called by the front end before
/// the title runs.
pub fn persistent_tables(array: usize, count: usize, made: usize, layout_at: usize, table_at: usize) {
    for (slot, value) in OBJECTS.iter().zip([array, count, made, layout_at, table_at]) {
        slot.store(value, Relaxed);
    }
}

/// One persistent table.
struct Table {
    start: u64,
    end: u64,
    index: u32,
}

/// The persistent tables, by address, and by its index in the title's
/// array each one's layout (0: no table there) and count of writes.
struct Persistent {
    tables: Vec<Table>,
    layouts: Box<[u64]>,
    writes: Box<[AtomicU64]>,
    /// The first table's start and the last one's end.
    low: u64,
    high: u64,
}

impl Persistent {
    /// The index of the table that begins at `table`.
    fn at(&self, table: u64) -> Option<u32> {
        let i = self.tables.partition_point(|t| t.start < table);
        self.tables.get(i).filter(|t| t.start == table).map(|t| t.index)
    }
}

static PERSISTENT: OnceLock<Persistent> = OnceLock::new();

/// The persistent tables, read from the title's array once the title has
/// made its objects; none before (or without the front end's place of it).
fn persistent() -> Option<&'static Persistent> {
    if let Some(p) = PERSISTENT.get() {
        return Some(p);
    }
    let [array, count, made, layout_at, table_at] = OBJECTS.each_ref().map(|a| a.load(Relaxed));
    // SAFETY: a byte of the title's image, which the front end placed.
    if array == 0 || count == 0 || made == 0 || unsafe { (made as *const u8).read_volatile() } == 0 {
        return None;
    }
    let mut tables = Vec::with_capacity(count);
    let mut layouts = vec![0u64; count].into_boxed_slice();
    for i in 0..count {
        // SAFETY: the title's array of `count` pointers, in its image.
        let object = unsafe { ((array + 8 * i) as *const usize).read_volatile() };
        if object == 0 {
            continue;
        }
        // SAFETY: a table object the title made, which lives until its
        // shutdown.
        let (layout, start) = unsafe {
            (((object + layout_at) as *const u64).read() & !3, ((object + table_at) as *const u64).read())
        };
        if layout == 0 || start == 0 {
            continue;
        }
        // SAFETY: the object's layout, title data.
        let slots = u64::from(unsafe { ((layout + 8) as *const u16).read_unaligned() });
        layouts[i] = layout;
        tables.push(Table { start, end: start + 32 * slots, index: i as u32 });
    }
    tables.sort_by_key(|t| t.start);
    let (low, high) = (tables.first().map_or(0, |t| t.start), tables.iter().map(|t| t.end).max().unwrap_or(0));
    let writes = (0..count).map(|_| AtomicU64::new(0)).collect();
    let p = PERSISTENT.get_or_init(|| Persistent { tables, layouts, writes, low, high });
    tracing::debug!(
        tables = p.tables.len(),
        "descriptor tables: the persistent ones read from the title's table objects, {:#x} to {:#x}",
        p.low,
        p.high
    );
    Some(p)
}

/// The count of writes into persistent table `i` so far.
pub(crate) fn writes(i: u32) -> u64 {
    PERSISTENT.get().and_then(|p| p.writes.get(i as usize)).map_or(0, |w| w.load(Relaxed))
}

/// The device wrote the view descriptors `[dst, dst + len)` (bytes): each
/// persistent table it meets has its count of writes moved.
pub(crate) fn written(dst: u64, len: u64) {
    let Some(p) = PERSISTENT.get() else {
        return;
    };
    let end = dst + len;
    if end <= p.low || dst >= p.high {
        return;
    }
    // Tables are disjoint: from the last that begins at or before `dst`.
    let from = p.tables.partition_point(|t| t.start <= dst).saturating_sub(1);
    for t in p.tables[from..].iter().take_while(|t| t.start < end) {
        if t.end > dst {
            p.writes[t.index as usize].fetch_add(1, Relaxed);
        }
    }
}

/// What is counted of tables' lists, since the start.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum N {
    /// Fills noted ([`filled`]).
    Fills,
    /// Lists built, of transient and of persistent tables, and the entries
    /// in them.
    BuiltTransient,
    BuiltPersistent,
    Entries,
    /// Of those entries, the ones named by their bytes' place in the heap
    /// view (`crate::draw`'s `bytes_word`); and the views made of such
    /// bytes at a bind, for a stage whose program takes the entry's word as
    /// a slot alone, and those of them for a program that takes every entry
    /// of the table so (a replacement shader, a table reached at a place
    /// the code computes).
    Bytes,
    ByteViews,
    ByteViewsEvery,
    /// Binds that found their table's list standing with nothing owed by
    /// the entries their stage reads, and of them those with no entry of
    /// the list owed (no entry read).
    Found,
    Skipped,
    /// Binds that made entries their stage reads readable, and those
    /// entries.
    Worked,
    WorkedEntries,
    /// Standing lists whose entries were taken again (a record's staged
    /// slot may have moved), whose entries' work became owed again (the
    /// host list's bits of buffer views or of texture views emptied), and
    /// whose entries of buffer objects' copies' work did (a write lock on
    /// an object opened).
    Retaken,
    Emptied,
    Opened,
    /// Lists copied forward into the scratch chunk a bind reads.
    Copied,
    /// Transient lists built from the list of the fill before at their
    /// root slot (`crate::draw`'s `State::stand`): those lists, the entries
    /// they carried from it, and the lists that kept its place (no word
    /// changed).
    Carries,
    Carried,
    CarriesInPlace,
    /// Diagnostics builds' check: carried entries
    /// whose word was found again as a build finds it, and those found
    /// another.
    #[cfg(feature = "diagnostics")]
    CarryCompared,
    #[cfg(feature = "diagnostics")]
    CarryDifferent,
    /// Of the carried words a build finds another for, not counted
    /// different: a slot of a set of views of per-frame memory that ended
    /// (the list's word shows the same view until the list ends).
    #[cfg(feature = "diagnostics")]
    CarrySetEnded,
    /// Root arguments at a bind (`crate::draw`'s `Sent`): tables, views and
    /// blocks of constants sent to the host list, and those not sent as the
    /// list had them.
    RootTables,
    RootTablesSame,
    RootViews,
    RootViewsSame,
    RootConstants,
    RootConstantsSame,
    /// Draws and dispatches dropped for a table nothing described.
    Dropped,
    /// Fills whose layout has +10 or +12 set.
    OddLayouts,
}

const COUNTS: usize = N::OddLayouts as usize + 1;

static TOTAL: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// A thread's counts not yet in [`TOTAL`], and how many were added since
/// they last went there.
struct Local {
    counts: [Cell<u64>; COUNTS],
    adds: Cell<u32>,
}

thread_local! {
    static LOCAL: Local = const { Local { counts: [const { Cell::new(0) }; COUNTS], adds: Cell::new(0) } };
}

/// A thread's counts go to the total after this many additions.
const TOGETHER: u32 = 256;

/// Counts `by` of `n`. The recording threads count at every bind of every
/// table, so each counts for itself and adds to the total [`TOGETHER`] at a
/// time (a report is short of what its threads still hold: under that many
/// additions each); and only where a report is printed (a diagnostics
/// build, or with the card's time). What is rare and says a premise is
/// wrong is counted at once, always.
pub(crate) fn add(n: N, by: u64) {
    if matches!(n, N::Dropped | N::OddLayouts) {
        TOTAL[n as usize].fetch_add(by, Relaxed);
        return;
    }
    if !(cfg!(feature = "diagnostics") || crate::cardzones::times()) {
        return;
    }
    LOCAL.with(|l| {
        let c = &l.counts[n as usize];
        c.set(c.get() + by);
        l.adds.set(l.adds.get() + 1);
        if l.adds.get() == TOGETHER {
            l.adds.set(0);
            for (total, mine) in TOTAL.iter().zip(&l.counts) {
                match mine.replace(0) {
                    0 => {}
                    v => {
                        total.fetch_add(v, Relaxed);
                    }
                }
            }
        }
    });
}

/// The counts since the last call with `seen`, per frame.
fn since(seen: &Mutex<[u64; COUNTS]>, frames: f64) -> [f64; COUNTS] {
    let mut seen = seen.lock().unwrap_or_else(|e| e.into_inner());
    std::array::from_fn(|i| {
        let now = TOTAL[i].load(Relaxed);
        let n = now.wrapping_sub(seen[i]);
        seen[i] = now;
        n as f64 / frames
    })
}

/// The counts as a report's text.
fn text(v: &[f64; COUNTS]) -> String {
    let at = |n: N| v[n as usize];
    format!(
        "{:.0} fills noted; lists built {:.0} of transient tables, {:.0} of persistent ones ({:.0} entries, {:.0} of \
         them views named by their bytes' place in the heap view; {:.1} views made of such bytes for a stage whose program \
         takes the entry as a slot alone, {:.1} of them for a program that takes every entry of the table so); binds of a standing list: {:.0} with nothing owed by the entries their stage reads ({:.0} of them with no entry of the \
         list owed: none read), {:.0} that made {:.0} entries readable; {:.0} standing lists taken again (a staged slot \
         may have moved), {:.0} with their entries' work owed again (bits emptied), {:.0} with their buffer objects' \
         entries' work owed again (a write lock on an object opened); {:.1} lists copied forward into a bind's scratch \
         chunk; {:.1} draws or dispatches dropped for a table nothing described; {:.1} fills whose layout has +10 or +12 \
         set; {:.0} transient lists built from the list of the fill before at their root slot, {:.0} entries carried \
         from it, {:.0} of those lists in its place (no word changed); root arguments at a bind, sent and not sent as \
         the host list had them: tables {:.0} and {:.0}, views {:.0} and {:.0}, blocks of constants {:.0} and {:.0}{}",
        at(N::Fills),
        at(N::BuiltTransient),
        at(N::BuiltPersistent),
        at(N::Entries),
        at(N::Bytes),
        at(N::ByteViews),
        at(N::ByteViewsEvery),
        at(N::Found),
        at(N::Skipped),
        at(N::Worked),
        at(N::WorkedEntries),
        at(N::Retaken),
        at(N::Emptied),
        at(N::Opened),
        at(N::Copied),
        at(N::Dropped),
        at(N::OddLayouts),
        at(N::Carries),
        at(N::Carried),
        at(N::CarriesInPlace),
        at(N::RootTables),
        at(N::RootTablesSame),
        at(N::RootViews),
        at(N::RootViewsSame),
        at(N::RootConstants),
        at(N::RootConstantsSame),
        carry_check_text(v),
    )
}

/// The check's counts, for [`text`].
fn carry_check_text(_v: &[f64; COUNTS]) -> String {
    #[cfg(feature = "diagnostics")]
    return format!(
        "; check: {:.0} carried words compared with the word a build finds, {:.3} different, {:.3} more a slot of \
         an ended set of views of per-frame memory",
        _v[N::CarryCompared as usize],
        _v[N::CarryDifferent as usize],
        _v[N::CarrySetEnded as usize],
    );
    #[cfg(not(feature = "diagnostics"))]
    String::new()
}

/// The diagnostics report's line (`crate::descriptor::host::drawstat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    static SEEN: Mutex<[u64; COUNTS]> = Mutex::new([0; COUNTS]);
    tracing::debug!("  descriptor tables from the title's fills per frame: {}", text(&since(&SEEN, frames)));
}

/// Behind the report of the card's time (`LARP_CARD_TIMES`): the counts
/// since the last report, `frames` being the frames of that time.
pub(crate) fn report(frames: f64) {
    static SEEN: Mutex<[u64; COUNTS]> = Mutex::new([0; COUNTS]);
    tracing::info!(
        "descriptor tables from the title's fills (LARP_CARD_TIMES), per frame over {frames:.0} frames: {}",
        text(&since(&SEEN, frames))
    );
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    fn make_layout(count: u16, counts: [u8; 6], words: &[u32]) -> Vec<u8> {
        // Header is 24 bytes: u16 count at +8, bytes +10..=+15 are counts, words at +24.
        let mut buf = vec![0u8; 24 + words.len() * 4];
        buf[8..10].copy_from_slice(&count.to_le_bytes());
        buf[10..16].copy_from_slice(&counts);
        for (i, &w) in words.iter().enumerate() {
            let off = 24 + i * 4;
            buf[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        buf
    }

    #[test]
    fn transient_layout_cache_miss_and_hit_and_out_of_range_match() {
        let words = [
            1u32 << 16, // SRV slot 1
            2u32 << 16, // SRV slot 2
            5u32 << 16, // UAV slot 5 (out of range, skipped)
            0u32 << 16, // CBV slot 0
        ];
        let buf = make_layout(4, [1, 2, 1, 1, 0, 1], &words);
        let addr = buf.as_ptr() as u64;

        let mut miss = Vec::new();
        assert_eq!(entries(Described::Transient(addr), &mut miss), Some(4));
        let expected = vec![1 | (SRV << CLASS_SHIFT), 2 | (SRV << CLASS_SHIFT), CBV << CLASS_SHIFT];
        assert_eq!(miss, expected);

        let mut hit = Vec::new();
        assert_eq!(entries(Described::Transient(addr), &mut hit), Some(4));
        assert_eq!(hit, expected);
    }

    #[test]
    fn transient_vs_persistent_cache_keys_do_not_collide() {
        let words = [0u32 << 16, 1u32 << 16, 2u32 << 16, 3u32 << 16];
        let buf = make_layout(4, [1, 1, 1, 0, 0, 1], &words);
        let addr = buf.as_ptr() as u64;

        let mut t1 = Vec::new();
        assert_eq!(entries_for_layout(addr, false, &mut t1), Some(4));
        let expected_transient = vec![SRV << CLASS_SHIFT, 1 | (CBV << CLASS_SHIFT)];
        assert_eq!(t1, expected_transient);

        let mut p1 = Vec::new();
        assert_eq!(entries_for_layout(addr, true, &mut p1), Some(4));
        let expected_persistent = vec![
            SRV << CLASS_SHIFT,
            1 | (SRV << CLASS_SHIFT),
            2 | (UAV << CLASS_SHIFT),
            3 | (CBV << CLASS_SHIFT),
        ];
        assert_eq!(p1, expected_persistent);

        let mut t1_hit = Vec::new();
        assert_eq!(entries_for_layout(addr, false, &mut t1_hit), Some(4));
        assert_eq!(t1_hit, expected_transient);

        let mut p1_hit = Vec::new();
        assert_eq!(entries_for_layout(addr, true, &mut p1_hit), Some(4));
        assert_eq!(p1_hit, expected_persistent);
    }

    #[test]
    fn same_address_layout_reuse_refreshes_cache() {
        let mut buf = make_layout(4, [0, 1, 0, 1, 0, 0], &[1u32 << 16, 2u32 << 16, 0]);
        let addr = buf.as_ptr() as u64;

        let mut out = Vec::new();
        assert_eq!(entries_for_layout(addr, false, &mut out), Some(4));
        assert_eq!(out, vec![1 | (SRV << CLASS_SHIFT), 2 | (UAV << CLASS_SHIFT)]);

        // Case 1: same header qword, mutated word at +24.
        buf[24..28].copy_from_slice(&(3u32 << 16).to_le_bytes());
        out.clear();
        assert_eq!(entries_for_layout(addr, false, &mut out), Some(4));
        assert_eq!(out, vec![3 | (SRV << CLASS_SHIFT), 2 | (UAV << CLASS_SHIFT)]);

        // Case 2: mutated header counts and slot count at the exact same address.
        buf[8..10].copy_from_slice(&6u16.to_le_bytes());
        buf[10..16].copy_from_slice(&[0, 2, 0, 0, 0, 1]);
        buf[24..28].copy_from_slice(&(4u32 << 16).to_le_bytes());
        buf[28..32].copy_from_slice(&(5u32 << 16).to_le_bytes());
        buf[32..36].copy_from_slice(&(1u32 << 16).to_le_bytes());
        out.clear();
        assert_eq!(entries_for_layout(addr, false, &mut out), Some(6));
        assert_eq!(
            out,
            vec![4 | (SRV << CLASS_SHIFT), 5 | (SRV << CLASS_SHIFT), 1 | (CBV << CLASS_SHIFT)]
        );
    }
}
