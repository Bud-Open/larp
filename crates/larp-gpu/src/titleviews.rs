//! The title's views of its physical pages, as the runtime maps them
//! (`larp_hle` xmem: each allocation of physical pages a section, each
//! mapping a view of consecutive pages of it): which title memory views
//! show now ([`shown`], what makes it readable in place), and which other
//! addresses show the same bytes ([`aliases_of_block`], for the write
//! guards).

use std::collections::BTreeMap;
use std::sync::RwLock;
use std::sync::atomic::{
    AtomicBool, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};

/// The unit of [`Views::by_section`]: the write guards' block.
const ALIAS_BLOCK: usize = 64 << 10;

/// Maximum number of coalesced contiguous spans published in the lock-free
/// [`SHOWN`] cache. Beyond this, [`shown`] falls back to [`VIEWS`]'s read lock.
const SHOWN_INLINE: usize = 64;

#[inline]
fn is_whole_aligned(at: usize, len: usize, offset: u64) -> bool {
    at.is_multiple_of(ALIAS_BLOCK) && offset.is_multiple_of(ALIAS_BLOCK as u64) && len.is_multiple_of(ALIAS_BLOCK)
}

/// If `(at, len, offset)` qualifies for the block-aligned alias index, returns
/// `(section_block, block_count)`.
#[inline]
fn aligned_blocks(at: usize, len: usize, offset: u64) -> Option<(u64, usize)> {
    if !at.is_multiple_of(ALIAS_BLOCK) || !offset.is_multiple_of(ALIAS_BLOCK as u64) {
        return None;
    }
    let blocks = len / ALIAS_BLOCK;
    (blocks > 0).then_some((offset / ALIAS_BLOCK as u64, blocks))
}

/// View-level index of one section's block-aligned mappings, bucketed by
/// power-of-two block count (`block_count.ilog2()`).
///
/// Storing one entry per mapped view rather than one `BTreeSet` per 64 KiB
/// block avoids O(len / 64 KiB) heap allocations on every view map/unmap while
/// keeping alias queries bounded to O(active_classes * log(views_in_section)).
#[derive(Default)]
struct SectionIndex {
    /// Active size classes sorted by `class = block_count.ilog2()`, each
    /// mapping `(section_block, view_base) -> block_count`.
    classes: Vec<(u8, BTreeMap<(u64, usize), usize>)>,
    count: usize,
    /// Active non-empty views in this section not fully covered by `classes`
    /// (unaligned base/offset or non-block-multiple length). While > 0,
    /// `insert_view` conservatively keeps `watch::views_mapped` enabled.
    unindexed: usize,
    /// True once any two indexed views in this section overlap in section-block
    /// space; cleared whenever `count <= 1`.
    has_overlap: bool,
}

impl SectionIndex {
    fn is_empty(&self) -> bool {
        self.count == 0 && self.unindexed == 0
    }

    fn overlaps_range(&self, start_block: u64, end_block: u64) -> bool {
        debug_assert!(start_block < end_block);
        for &(class, ref map) in &self.classes {
            let max_len = (1u64 << (u32::from(class) + 1)) - 1;
            let lo = start_block.saturating_sub(max_len - 1);
            if map.range((lo, 0)..(end_block, 0)).any(|(&(b, _), &n)| b.saturating_add(n as u64) > start_block) {
                return true;
            }
        }
        false
    }

    /// Inserts an aligned view and returns whether it overlapped an existing one.
    fn insert(&mut self, sec_block: u64, view_at: usize, block_count: usize) -> bool {
        debug_assert!(block_count > 0);
        let end_block = sec_block.saturating_add(block_count as u64);
        let overlaps = self.count > 0 && self.overlaps_range(sec_block, end_block);
        if overlaps {
            self.has_overlap = true;
        }
        let class = block_count.ilog2() as u8;
        let inserted = match self.classes.binary_search_by_key(&class, |&(c, _)| c) {
            Ok(i) => self.classes[i].1.insert((sec_block, view_at), block_count).is_none(),
            Err(i) => {
                let mut map = BTreeMap::new();
                map.insert((sec_block, view_at), block_count);
                self.classes.insert(i, (class, map));
                true
            }
        };
        self.count += usize::from(inserted);
        overlaps
    }

    fn remove(&mut self, sec_block: u64, view_at: usize, block_count: usize) {
        let class = block_count.ilog2() as u8;
        if let Ok(i) = self.classes.binary_search_by_key(&class, |&(c, _)| c)
            && self.classes[i].1.remove(&(sec_block, view_at)).is_some()
        {
            self.count -= 1;
            if self.classes[i].1.is_empty() {
                self.classes.remove(i);
            }
            if self.count <= 1 {
                self.has_overlap = false;
            }
        }
    }

    /// Appends sorted, unique virtual block addresses mapped to `sec_block`
    /// (excluding `exclude_at`) into `out`, clearing `out` first so callers
    /// walking a range can reuse a single scratch buffer.
    fn aliases_at_into(&self, sec_block: u64, exclude_at: usize, out: &mut Vec<usize>) {
        out.clear();
        for &(class, ref map) in &self.classes {
            let max_len = (1u64 << (u32::from(class) + 1)) - 1;
            let lo = sec_block.saturating_sub(max_len - 1);
            for (&(v_blk, v_at), &v_cnt) in map.range((lo, 0)..=(sec_block, usize::MAX)) {
                if v_blk.saturating_add(v_cnt as u64) > sec_block {
                    let alias = v_at + ((sec_block - v_blk) as usize) * ALIAS_BLOCK;
                    if alias != exclude_at {
                        out.push(alias);
                    }
                }
            }
        }
        if out.len() > 1 {
            out.sort_unstable();
            out.dedup();
        }
    }

    /// Sorted, unique virtual block addresses mapped to `sec_block`, excluding `exclude_at`.
    fn aliases_at(&self, sec_block: u64, exclude_at: usize) -> Vec<usize> {
        let mut out = Vec::new();
        self.aliases_at_into(sec_block, exclude_at, &mut out);
        out
    }
}

/// Lock-free seqlock cache of coalesced `[start, end)` mapped spans for [`shown`].
///
/// Adjacent views (e.g. hundreds of 4 MiB views across a 6.1 GiB region)
/// coalesce into a handful of contiguous spans. Readers verify an even
/// sequence number with zero locks and zero atomic RMWs, falling back to
/// [`VIEWS`]'s read lock while a writer updates or if `spans.len() > SHOWN_INLINE`.
struct ShownCache {
    seq: AtomicUsize,
    count: AtomicUsize,
    slots: [(AtomicUsize, AtomicUsize); SHOWN_INLINE],
}

impl ShownCache {
    const fn new() -> Self {
        Self {
            seq: AtomicUsize::new(0),
            count: AtomicUsize::new(0),
            slots: [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; SHOWN_INLINE],
        }
    }

    /// Publishes `spans` into the lock-free snapshot (caller holds `VIEWS` write lock).
    fn publish(&self, spans: &BTreeMap<usize, usize>) {
        let n = spans.len();
        if n > SHOWN_INLINE && self.count.load(Relaxed) == usize::MAX {
            return;
        }
        let s = self.seq.load(Relaxed);
        self.seq.store(s.wrapping_add(1), Relaxed);
        std::sync::atomic::fence(Release);
        if n <= SHOWN_INLINE {
            for (i, (&start, &end)) in spans.iter().enumerate() {
                self.slots[i].0.store(start, Relaxed);
                self.slots[i].1.store(end, Relaxed);
            }
            self.count.store(n, Relaxed);
        } else {
            self.count.store(usize::MAX, Relaxed);
        }
        self.seq.store(s.wrapping_add(2), Release);
    }

    #[inline]
    fn try_contains(&self, at: usize, end: usize) -> Option<bool> {
        let s1 = self.seq.load(Acquire);
        if s1 & 1 != 0 {
            return None;
        }
        let count = self.count.load(Relaxed);
        if count > SHOWN_INLINE {
            return None;
        }
        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            if self.slots[mid].0.load(Relaxed) <= at {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let found = lo > 0 && {
            let (b, e) = (self.slots[lo - 1].0.load(Relaxed), self.slots[lo - 1].1.load(Relaxed));
            b <= at && end <= e
        };
        std::sync::atomic::fence(Acquire);
        (self.seq.load(Relaxed) == s1).then_some(found)
    }
}

struct Views {
    /// By address: bytes, the section's handle, the offset in it.
    views: BTreeMap<usize, (usize, usize, u64)>,
    /// Maximal coalesced contiguous non-empty `[start, end)` spans of `views`.
    spans: BTreeMap<usize, usize>,
    /// By section handle: block-aligned views of that section (e.g. Bink's
    /// video planes mapped at more than one address for [`aliases_of_block`]).
    by_section: BTreeMap<usize, SectionIndex>,
}

static VIEWS: RwLock<Views> = RwLock::new(Views::new());
static SHOWN: ShownCache = ShownCache::new();
static HAS_VIEWS: AtomicBool = AtomicBool::new(false);

impl Views {
    const fn new() -> Self {
        Self { views: BTreeMap::new(), spans: BTreeMap::new(), by_section: BTreeMap::new() }
    }

    fn add_index(&mut self, at: usize, (len, section, offset): (usize, usize, u64)) -> bool {
        if len == 0 {
            return false;
        }
        let index = self.by_section.entry(section).or_default();
        if !is_whole_aligned(at, len, offset) {
            index.unindexed += 1;
        }
        let overlaps = aligned_blocks(at, len, offset).is_some_and(|(blk, n)| index.insert(blk, at, n));
        overlaps || index.unindexed > 0
    }

    fn remove_index(&mut self, at: usize, (len, section, offset): (usize, usize, u64)) {
        if len == 0 {
            return;
        }
        if let Some(index) = self.by_section.get_mut(&section) {
            if !is_whole_aligned(at, len, offset) {
                index.unindexed = index.unindexed.saturating_sub(1);
            }
            if let Some((sec_block, blocks)) = aligned_blocks(at, len, offset) {
                index.remove(sec_block, at, blocks);
            }
            if index.is_empty() {
                self.by_section.remove(&section);
            }
        }
    }

    fn add_span(&mut self, at: usize, len: usize) -> bool {
        let end = at.saturating_add(len);
        if len == 0 || end <= at {
            return false;
        }
        let (mut new_start, mut new_end) = (at, end);
        if let Some((&ps, &pe)) = self.spans.range(..=at).next_back() {
            if pe >= end {
                return false;
            }
            if pe >= at {
                self.spans.remove(&ps);
                new_start = ps;
            }
        }
        while let Some((&ns, &ne)) = self.spans.range(new_start..=new_end).next() {
            self.spans.remove(&ns);
            new_end = new_end.max(ne);
        }
        self.spans.insert(new_start, new_end);
        true
    }

    fn remove_span(&mut self, r_start: usize, r_len: usize) -> bool {
        let r_end = r_start.saturating_add(r_len);
        if r_len == 0 || r_end <= r_start {
            return false;
        }
        let Some((&s, &e)) = self.spans.range(..=r_start).next_back().filter(|&(_, &e)| e > r_start) else {
            return false;
        };
        self.spans.remove(&s);
        if s < r_start {
            self.spans.insert(s, r_start);
        }
        if r_end < e {
            self.spans.insert(r_end, e);
        }
        if let Some((&vb, &(vlen, ..))) = self.views.range(..=r_start).next_back()
            && vb.saturating_add(vlen) > r_start
        {
            self.add_span(vb, vlen);
        }
        let after = r_start.saturating_add(1);
        if after < r_end && self.views.range(after..r_end).next().is_some() {
            let rest: Vec<(usize, usize)> = self.views.range(after..r_end).map(|(&b, &(n, ..))| (b, n)).collect();
            for (vb, vlen) in rest {
                self.add_span(vb, vlen);
            }
        }
        true
    }

    /// Inserts or replaces a view and returns `(spans_changed, needs_notify)`.
    fn insert_view(&mut self, at: usize, len: usize, section: usize, offset: u64) -> (bool, bool) {
        let spans_changed = if let Some(old) = self.views.insert(at, (len, section, offset)) {
            self.remove_index(at, old);
            if old.0 == len { false } else { self.remove_span(at, old.0) | self.add_span(at, len) }
        } else {
            self.add_span(at, len)
        };
        let may_alias = self.add_index(at, (len, section, offset));
        if len == 0 {
            return (spans_changed, false);
        }
        let (end, after) = (at.saturating_add(len), at.saturating_add(1));
        let needs_notify = may_alias || (after < end && self.views.range(after..end).next().is_some());
        (spans_changed, needs_notify)
    }

    /// Removes all views touching `[at, at + len)`. Returns `(views_changed, spans_changed)`.
    fn remove_views(&mut self, at: usize, len: usize) -> (bool, bool) {
        if len == 0 || self.views.is_empty() {
            return (false, false);
        }
        let (end, after) = (at.saturating_add(len), at.saturating_add(1));
        let first = self
            .views
            .range(..=at)
            .next_back()
            .filter(|(b, w)| (**b).saturating_add(w.0) > at)
            .map(|(&b, _)| b);
        let has_more = after < end && self.views.range(after..end).next().is_some();
        if !has_more {
            let Some(base) = first else { return (false, false) };
            return match self.views.remove(&base) {
                Some(view) => {
                    self.remove_index(base, view);
                    (true, self.remove_span(base, view.0))
                }
                None => (false, false),
            };
        }
        let gone: Vec<usize> = first.into_iter().chain(self.views.range(after..end).map(|(&b, _)| b)).collect();
        let (mut vc, mut sc) = (false, false);
        for base in gone {
            if let Some(view) = self.views.remove(&base) {
                self.remove_index(base, view);
                sc |= self.remove_span(base, view.0);
                vc = true;
            }
        }
        (vc, sc)
    }

    fn contains_span(&self, at: usize, end: usize) -> bool {
        self.spans.range(..=at).next_back().is_some_and(|(_, &span_end)| end <= span_end)
    }

    fn aliases_of_block(&self, block: usize) -> Vec<usize> {
        let Some((&base, &(len, section, offset))) =
            self.views.range(..=block).next_back().filter(|(b, w)| (**b).saturating_add(w.0) > block)
        else {
            return Vec::new();
        };
        let sec_off = offset + (block - base) as u64;
        if !sec_off.is_multiple_of(ALIAS_BLOCK as u64) {
            return Vec::new();
        }
        let Some(index) = self.by_section.get(&section) else {
            return Vec::new();
        };
        if !index.has_overlap
            && aligned_blocks(base, len, offset).is_some_and(|(_, blocks)| block - base < blocks * ALIAS_BLOCK)
        {
            return Vec::new();
        }
        index.aliases_at(sec_off / ALIAS_BLOCK as u64, block)
    }

    fn aliases_of_range(&self, at: usize, len: usize, fewer_than: usize, mut each: impl FnMut(usize)) {
        if len == 0 || fewer_than == 0 {
            return;
        }
        let first = at / ALIAS_BLOCK;
        let end = at.saturating_add(len).div_ceil(ALIAS_BLOCK);
        // Cached view covering the previous block: (base, (bytes, section, offset), index).
        let mut view: Option<(usize, (usize, usize, u64), Option<&SectionIndex>)> = None;
        let mut scratch: Vec<usize> = Vec::new();
        for block in (first..end).map(|b| b * ALIAS_BLOCK) {
            if !view.is_some_and(|(base, w, _)| base <= block && base.saturating_add(w.0) > block) {
                view = self
                    .views
                    .range(..=block)
                    .next_back()
                    .filter(|(b, w)| (**b).saturating_add(w.0) > block)
                    .map(|(&b, &w)| (b, w, self.by_section.get(&w.1)));
            }
            let Some((base, (vlen, _, offset), Some(index))) = view else {
                continue;
            };
            let sec_off = offset + (block - base) as u64;
            if !sec_off.is_multiple_of(ALIAS_BLOCK as u64) {
                continue;
            }
            if !index.has_overlap
                && aligned_blocks(base, vlen, offset).is_some_and(|(_, blocks)| block - base < blocks * ALIAS_BLOCK)
            {
                continue;
            }
            index.aliases_at_into(sec_off / ALIAS_BLOCK as u64, block, &mut scratch);
            if scratch.len() < fewer_than {
                for &alias in &scratch {
                    each(alias);
                }
            }
        }
    }
}

/// The other addresses (block starts) whose views show the same section
/// bytes as the block at `block` (a block start), if a view holds it.
pub(crate) fn aliases_of_block(block: usize) -> Vec<usize> {
    if !HAS_VIEWS.load(Acquire) {
        return Vec::new();
    }
    views_read().aliases_of_block(block)
}

/// For each block of `[at, at + len)` (block starts, from the one `at` lies
/// in): the other addresses that show its bytes, as [`aliases_of_block`] gives
/// them, where they are fewer than `fewer_than` (else none). Takes `VIEWS`
/// once for the whole range and reuses the covering view lookup and scratch
/// buffer across consecutive blocks.
pub(crate) fn aliases_of_range(at: usize, len: usize, fewer_than: usize, each: impl FnMut(usize)) {
    if len == 0 || !HAS_VIEWS.load(Acquire) {
        return;
    }
    views_read().aliases_of_range(at, len, fewer_than, each);
}

fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    VIEWS.read().unwrap_or_else(|e| e.into_inner())
}

fn views_write() -> std::sync::RwLockWriteGuard<'static, Views> {
    VIEWS.write().unwrap_or_else(|e| e.into_inner())
}

/// The runtime mapped `[at, at + len)` as a view of `section` from
/// `offset` on. Call after [`crate::title_memory_remapped`] of the range.
pub fn title_memory_view(at: usize, len: usize, section: usize, offset: u64) {
    let needs_notify = {
        let mut v = views_write();
        let (spans_changed, notify) = v.insert_view(at, len, section, offset);
        if spans_changed {
            SHOWN.publish(&v.spans);
        }
        HAS_VIEWS.store(!v.views.is_empty(), Release);
        notify
    };
    if needs_notify {
        // Writable from now on: guarded blocks at other addresses of these
        // bytes are noted written (`crate::watch`; not under our lock, which
        // the guards take after their own).
        crate::watch::views_mapped(at, len);
    }
}

/// What `[at, at + len)` showed is gone ([`crate::title_memory_remapped`]):
/// the views that touch it are forgotten (the runtime tells again those it
/// maps anew).
pub(crate) fn views_gone(at: usize, len: usize) {
    if len == 0 || !HAS_VIEWS.load(Acquire) {
        return;
    }
    let mut v = views_write();
    let (views_changed, spans_changed) = v.remove_views(at, len);
    if spans_changed {
        SHOWN.publish(&v.spans);
    }
    if views_changed {
        HAS_VIEWS.store(!v.views.is_empty(), Release);
    }
}

/// Whether views the runtime mapped show every byte of `[at, at + len)`
/// now (`crate::safecopy::read`: what makes a step's source readable
/// in place). Holds only while the caller excludes changes of the mapping
/// over the range (`crate::watch::title_memory_reading_now`).
pub(crate) fn shown(at: usize, len: usize) -> bool {
    let Some(end) = at.checked_add(len.max(1)) else {
        return false;
    };
    SHOWN.try_contains(at, end).unwrap_or_else(|| views_read().contains_span(at, end))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::sync::Barrier;

    /// Reference implementation mirroring the original `BTreeMap` + per-block
    /// `BTreeSet` table, used for randomized equivalence testing and benchmarks.
    #[derive(Default)]
    struct ReferenceViews {
        views: BTreeMap<usize, (usize, usize, u64)>,
        by_bytes: BTreeMap<(usize, u64), BTreeSet<usize>>,
    }

    impl ReferenceViews {
        fn index(&mut self, at: usize, (len, section, offset): (usize, usize, u64), add: bool) {
            let Some((sec_block, blocks)) = aligned_blocks(at, len, offset) else { return };
            for i in 0..blocks {
                let (key, addr) = ((section, (sec_block + i as u64) * ALIAS_BLOCK as u64), at + i * ALIAS_BLOCK);
                if add {
                    self.by_bytes.entry(key).or_default().insert(addr);
                } else if let Some(set) = self.by_bytes.get_mut(&key) {
                    set.remove(&addr);
                    if set.is_empty() {
                        self.by_bytes.remove(&key);
                    }
                }
            }
        }

        fn insert_view(&mut self, at: usize, len: usize, section: usize, offset: u64) {
            if let Some(old) = self.views.insert(at, (len, section, offset)) {
                self.index(at, old, false);
            }
            self.index(at, (len, section, offset), true);
        }

        fn remove_views(&mut self, at: usize, len: usize) {
            if len == 0 || self.views.is_empty() {
                return;
            }
            let (end, after) = (at.saturating_add(len), at.saturating_add(1));
            let first = self.views.range(..=at).next_back().filter(|(b, w)| (**b).saturating_add(w.0) > at).map(|(&b, _)| b);
            let gone: Vec<usize> = first.into_iter().chain((after < end).then(|| self.views.range(after..end).map(|(&b, _)| b)).into_iter().flatten()).collect();
            for base in gone {
                if let Some(view) = self.views.remove(&base) {
                    self.index(base, view, false);
                }
            }
        }

        fn shown(&self, at: usize, len: usize) -> bool {
            let Some(end) = at.checked_add(len.max(1)) else { return false };
            let Some((&base, &(bytes, ..))) = self.views.range(..=at).next_back().filter(|(b, w)| (**b).saturating_add(w.0) > at) else { return false };
            let mut reached = base.saturating_add(bytes);
            while reached < end {
                let Some(&(bytes, ..)) = self.views.get(&reached).filter(|w| w.0 > 0) else { return false };
                reached = reached.saturating_add(bytes);
            }
            true
        }

        fn aliases_of_block(&self, block: usize) -> Vec<usize> {
            let Some((&base, &(_, section, offset))) = self.views.range(..=block).next_back().filter(|(b, w)| (**b).saturating_add(w.0) > block) else { return Vec::new() };
            let key = (section, offset + (block - base) as u64);
            self.by_bytes.get(&key).map(|s| s.iter().copied().filter(|&a| a != block).collect()).unwrap_or_default()
        }
    }

    #[test]
    fn coalescing_overflow_aliases_and_global_api() {
        let (mut views, cache, mut reference) = (Views::new(), ShownCache::new(), ReferenceViews::default());
        let check = |v: &Views, c: &ShownCache, at: usize, len: usize| {
            let end = at.checked_add(len.max(1)).unwrap();
            let slow = v.contains_span(at, end);
            if let Some(fast) = c.try_contains(at, end) {
                assert_eq!(fast, slow, "cache/slow mismatch at {at:#x}+{len:#x}");
            }
            slow
        };

        // Adjacent views coalesce into one span; removing one splits cleanly; len=0 is a safe no-op.
        assert_eq!(views.insert_view(0x10_0000, ALIAS_BLOCK, 1, 0), (true, false));
        assert_eq!(views.insert_view(0x11_0000, ALIAS_BLOCK, 2, 0), (true, false));
        cache.publish(&views.spans);
        assert_eq!(views.spans.len(), 1);
        assert!(check(&views, &cache, 0x10_0000, 2 * ALIAS_BLOCK) && check(&views, &cache, 0x11_FFFF, 0));
        assert!(!check(&views, &cache, 0x12_0000, 0) && !check(&views, &cache, 0x10_0000, 2 * ALIAS_BLOCK + 1));
        assert_eq!(views.remove_views(0x10_0000, ALIAS_BLOCK), (true, true));
        assert_eq!(views.remove_views(0x11_0000, 0), (false, false));
        cache.publish(&views.spans);
        assert!(!check(&views, &cache, 0x10_0000, 1) && check(&views, &cache, 0x11_0000, ALIAS_BLOCK));

        // Overflow SHOWN_INLINE (> 64 spans) -> fallback, then shrink back to inline mode.
        for i in 0..(SHOWN_INLINE + 16) {
            views.insert_view(0x1000_0000 + i * 2 * ALIAS_BLOCK, ALIAS_BLOCK, 10, (i * ALIAS_BLOCK) as u64);
        }
        cache.publish(&views.spans);
        assert_eq!(cache.count.load(Relaxed), usize::MAX);
        assert!(cache.try_contains(0x1000_0000, 0x1000_0001).is_none());
        for i in 0..(SHOWN_INLINE + 16) {
            let b = 0x1000_0000 + i * 2 * ALIAS_BLOCK;
            assert!(check(&views, &cache, b, ALIAS_BLOCK) && !check(&views, &cache, b + ALIAS_BLOCK, ALIAS_BLOCK));
        }
        for i in 20..(SHOWN_INLINE + 16) {
            views.remove_views(0x1000_0000 + i * 2 * ALIAS_BLOCK, ALIAS_BLOCK);
        }
        cache.publish(&views.spans);
        assert!((9..=SHOWN_INLINE).contains(&cache.count.load(Relaxed)));
        for i in 0..20 {
            let b = 0x1000_0000 + i * 2 * ALIAS_BLOCK;
            assert_eq!(cache.try_contains(b, b + ALIAS_BLOCK), Some(true));
            assert_eq!(cache.try_contains(b + ALIAS_BLOCK, b + ALIAS_BLOCK + 1), Some(false));
        }

        // Cross-size-class aliases, unaligned views, and notify-skipping.
        let mut aviews = Views::new();
        for (at, len, sec, off, expect_notify) in [
            (0x1_0000_0000, 64 * ALIAS_BLOCK, 7, 0u64, false),
            (0x2_0000_0000, 2 * ALIAS_BLOCK, 7, (3 * ALIAS_BLOCK) as u64, true),
            (0x3_0000_0000, ALIAS_BLOCK, 7, (4 * ALIAS_BLOCK) as u64, true),
            (0x4_0000_1000, 2 * ALIAS_BLOCK, 7, (ALIAS_BLOCK - 0x1000) as u64, true),
        ] {
            assert_eq!(aviews.insert_view(at, len, sec, off).1, expect_notify);
            reference.insert_view(at, len, sec, off);
        }
        for b in [
            0x1_0000_0000, 0x1_0003_0000, 0x1_0004_0000, 0x1_0005_0000,
            0x2_0000_0000, 0x2_0001_0000, 0x3_0000_0000, 0x4_0000_2000, 0x4_0001_2000,
        ] {
            assert_eq!(aviews.aliases_of_block(b), reference.aliases_of_block(b), "at {b:#x}");
        }
        for (at, len) in [(0x2_0000_0000, 2 * ALIAS_BLOCK), (0x3_0000_0000, ALIAS_BLOCK)] {
            aviews.remove_views(at, len);
            reference.remove_views(at, len);
        }
        assert_eq!(aviews.aliases_of_block(0x4_0000_2000), reference.aliases_of_block(0x4_0000_2000));
        assert_eq!(aviews.aliases_of_block(0x1_0001_0000), reference.aliases_of_block(0x1_0001_0000));

        // Aligned view added after an existing unaligned/partial view in the same
        // section must keep `needs_notify = true` until the unindexed view is gone.
        let mut uviews = Views::new();
        assert!(uviews.insert_view(0x2_0000, 0x2_0000, 99, 0x1000).1);
        assert!(uviews.insert_view(0x1_0000, 0x1_0000, 99, 0).1);
        uviews.remove_views(0x2_0000, 0x2_0000);
        assert!(!uviews.insert_view(0x3_0000, 0x1_0000, 99, 0x2_0000).1);
        // Partial trailing block (`len % ALIAS_BLOCK != 0`) also keeps notify on.
        assert!(uviews.insert_view(0x4_0000, 0x1_8000, 100, 0).1);
        assert!(uviews.insert_view(0x6_0000, 0x1_0000, 100, 0x1_0000).1);

        // Global static API round-trip on an isolated high address range.
        let (base, alias, section) = (0x6A00_0000_0000usize, 0x6B00_0000_0000usize, 0x7FFF_1234usize);
        title_memory_view(base, 2 * ALIAS_BLOCK, section, 0);
        assert!(shown(base, 2 * ALIAS_BLOCK) && aliases_of_block(base).is_empty());
        title_memory_view(alias, ALIAS_BLOCK, section, ALIAS_BLOCK as u64);
        assert_eq!(aliases_of_block(base + ALIAS_BLOCK), vec![alias]);
        assert_eq!(aliases_of_block(alias), vec![base + ALIAS_BLOCK]);
        views_gone(base, 2 * ALIAS_BLOCK);
        views_gone(alias, ALIAS_BLOCK);
        assert!(!shown(base, 1) && !shown(alias, 1));
    }

    #[test]
    fn aliases_of_range_matches_per_block_lookup() {
        let mut views = Views::new();
        let (section, base) = (0x5ec7_1001, 0x7400_0000_0000);
        let b = ALIAS_BLOCK;
        views.insert_view(base, 8 * b, section, 0);
        views.insert_view(base + 16 * b, 8 * b, section, 4 * b as u64);
        views.insert_view(base + 30 * b + 0x1000, 2 * b, section, 0);
        // A block shown at 5 other addresses: listed under 6, not under 5.
        for i in 0..5 {
            views.insert_view(base + (40 + i) * b, b, section, 2 * b as u64);
        }
        let by_block = |at: usize, len: usize, fewer_than: usize| -> Vec<usize> {
            (at / b..at.saturating_add(len).div_ceil(b))
                .flat_map(|blk| {
                    let aliases = views.aliases_of_block(blk * b);
                    if aliases.len() < fewer_than { aliases } else { Vec::new() }
                })
                .collect()
        };
        let by_range = |at: usize, len: usize, fewer_than: usize| -> Vec<usize> {
            let mut out = Vec::new();
            views.aliases_of_range(at, len, fewer_than, |a| out.push(a));
            out
        };
        for (at, len) in [
            (base, 8 * b),
            (base + 16 * b, 8 * b),
            (base + 4 * b + 0x10, 20 * b),
            (base, 46 * b),
            (base + 29 * b, 3 * b),
        ] {
            for fewer_than in [5, 6, 64] {
                assert_eq!(
                    by_range(at, len, fewer_than),
                    by_block(at, len, fewer_than),
                    "at {at:#x} len {len:#x} under {fewer_than}"
                );
            }
        }
        assert_eq!(
            by_range(base + 16 * b, 4 * b, 64),
            (4..8).map(|i| base + i * b).collect::<Vec<_>>()
        );
        // Range with no mapped views or zero length (including unaligned base) has no aliases.
        assert!(by_range(0x7500_0000_0000, 8 * b, 64).is_empty());
        assert!(by_range(base + 16 * b + 0x100, 0, 64).is_empty());
    }

    #[test]
    fn randomized_equivalence_with_reference() {
        let (mut views, cache, mut reference) = (Views::new(), ShownCache::new(), ReferenceViews::default());
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        const SLOTS: usize = 48;
        const BASE: usize = 0x10_0000_0000;
        let publish = |sc: bool, v: &Views| {
            if sc {
                cache.publish(&v.spans);
            }
        };

        for _ in 0..800 {
            if next() % 10 < 5 {
                let at = BASE + ((next() as usize) % SLOTS) * ALIAS_BLOCK;
                let len = [1usize, 2, 3, 4, 7, 8, 16][(next() as usize) % 7] * ALIAS_BLOCK;
                let (section, mut sec_off) = (((next() as usize) % 4) + 1, (next() % 24) * ALIAS_BLOCK as u64);
                if next() % 10 == 0 {
                    sec_off += 0x1000;
                }
                let in_place = (next() % 5) == 0 && views.views.get(&at).is_some_and(|&(old, ..)| len <= old);
                if !in_place {
                    publish(views.remove_views(at, len).1, &views);
                    reference.remove_views(at, len);
                }
                let (sc, notify) = views.insert_view(at, len, section, sec_off);
                publish(sc, &views);
                reference.insert_view(at, len, section, sec_off);
                if !notify {
                    for b in at / ALIAS_BLOCK..at.saturating_add(len).div_ceil(ALIAS_BLOCK) {
                        assert!(reference.aliases_of_block(b * ALIAS_BLOCK).is_empty());
                    }
                }
            } else {
                let (at, len) = (BASE + ((next() as usize) % SLOTS) * ALIAS_BLOCK, ((next() as usize) % 6) * ALIAS_BLOCK);
                publish(views.remove_views(at, len).1, &views);
                reference.remove_views(at, len);
            }
            for _ in 0..8 {
                let at = BASE + (next() as usize) % ((SLOTS + 4) * ALIAS_BLOCK);
                let len = [0, 1, 16, 4096, ALIAS_BLOCK, 3 * ALIAS_BLOCK][(next() as usize) % 6];
                let (expected, end) = (reference.shown(at, len), at + len.max(1));
                assert_eq!(views.contains_span(at, end), expected);
                assert_eq!(cache.try_contains(at, end), Some(expected));
                let block = BASE + ((next() as usize) % (SLOTS + 2)) * ALIAS_BLOCK;
                assert_eq!(views.aliases_of_block(block), reference.aliases_of_block(block));
            }
        }
    }

    #[test]
    fn concurrent_shown_seqlock_stress() {
        let (views, cache, done, start) =
            (RwLock::new(Views::new()), ShownCache::new(), AtomicBool::new(false), Barrier::new(5));
        let (pinned_base, pinned_len) = (0x20_0000_0000usize, 8 * ALIAS_BLOCK);
        {
            let mut v = views.write().unwrap();
            v.insert_view(pinned_base, pinned_len, 1, 0);
            cache.publish(&v.spans);
        }
        let check = |at: usize| {
            cache.try_contains(at, at + 1).unwrap_or_else(|| views.read().unwrap().contains_span(at, at + 1))
        };
        std::thread::scope(|s| {
            for r in 0..4usize {
                let (done, start, check) = (&done, &start, &check);
                s.spawn(move || {
                    start.wait();
                    for i in 0usize.. {
                        if done.load(Acquire) {
                            break;
                        }
                        assert!(check(pinned_base + ((i + r * 997) % pinned_len)));
                        assert!(!check(0x70_0000_0000usize + (i & 0xFFF)));
                    }
                });
            }
            let (views, cache, done, start) = (&views, &cache, &done, &start);
            s.spawn(move || {
                start.wait();
                for round in 0..400usize {
                    let mut v = views.write().unwrap();
                    let base = 0x30_0000_0000 + (round % 80) * 2 * ALIAS_BLOCK;
                    let sc = if round % 3 == 0 {
                        v.remove_views(base, ALIAS_BLOCK).1
                    } else {
                        v.insert_view(base, ALIAS_BLOCK, 2, (round * ALIAS_BLOCK) as u64).0
                    };
                    if sc {
                        cache.publish(&v.spans);
                    }
                }
                done.store(true, Release);
            });
        });
    }

    #[test]
    #[ignore = "benchmark"]
    fn benchmark_titleviews_shown_and_map_joined() {
        use std::sync::Mutex;
        use std::time::{Duration, Instant};

        let (mut old_ref, mut new_views, new_cache) =
            (ReferenceViews::default(), Views::new(), ShownCache::new());
        for region in 0..4usize {
            let region_base = 0x1_0000_0000usize * (region + 1);
            for i in 0..375usize {
                let (len, at, off) = (64 * ALIAS_BLOCK, region_base + i * 64 * ALIAS_BLOCK, (i * 64 * ALIAS_BLOCK) as u64);
                old_ref.insert_view(at, len, region + 1, off);
                new_views.insert_view(at, len, region + 1, off);
            }
        }
        new_cache.publish(&new_views.spans);
        let (old_lock, new_lock) = (Mutex::new(old_ref), RwLock::new(new_views));
        let probes = [
            (0x1_1234_0000usize, 0x1000usize),
            (0x2_3FFF_F000usize, 0x2000usize),
            (0x4_2000_0000usize, 0x4000usize),
            (0x9_0000_0000usize, 0x1000usize),
        ];
        let run_8t = |f: &(dyn Fn(usize, usize) -> bool + Sync)| -> Duration {
            let t = Instant::now();
            std::thread::scope(|s| {
                for _ in 0..8usize {
                    s.spawn(|| {
                        let mut hits = 0usize;
                        for i in 0..500_000usize {
                            let (at, len) = probes[i & 3];
                            hits += usize::from(f(at, len));
                        }
                        std::hint::black_box(hits);
                    });
                }
            });
            t.elapsed()
        };
        let old_shown_dt = run_8t(&|at, len| old_lock.lock().unwrap().shown(at, len));
        let new_shown_dt = run_8t(&|at, len| {
            let end = at + len.max(1);
            new_cache.try_contains(at, end).unwrap_or_else(|| new_lock.read().unwrap().contains_span(at, end))
        });

        let run_map = |f: &mut dyn FnMut(usize, u64, usize)| -> Duration {
            let t = Instant::now();
            for chunk in 0..50usize {
                let (base, off) = (0x10_0000_0000 + chunk * 64 * ALIAS_BLOCK, (chunk * 64 * ALIAS_BLOCK) as u64);
                for pages in 1..=64usize {
                    f(base, off, pages);
                }
            }
            t.elapsed()
        };
        let mut r = ReferenceViews::default();
        let old_map_dt = run_map(&mut |base, off, pages| {
            if pages > 1 {
                r.remove_views(base, (pages - 1) * ALIAS_BLOCK);
            }
            r.insert_view(base, pages * ALIAS_BLOCK, 1, off);
            for p in 0..pages {
                std::hint::black_box(r.aliases_of_block(base + p * ALIAS_BLOCK));
            }
        });
        let (mut v, c) = (Views::new(), ShownCache::new());
        let new_map_dt = run_map(&mut |base, off, pages| {
            if pages > 1 && v.remove_views(base, (pages - 1) * ALIAS_BLOCK).1 {
                c.publish(&v.spans);
            }
            let (sc, notify) = v.insert_view(base, pages * ALIAS_BLOCK, 1, off);
            if sc {
                c.publish(&v.spans);
            }
            if notify {
                for p in 0..pages {
                    std::hint::black_box(v.aliases_of_block(base + p * ALIAS_BLOCK));
                }
            }
        });

        eprintln!(
            "shown() 8T x 500k (1500 views / 6 GiB): old={:.2} ms -> new={:.2} ms ({:.2}x)\n\
             map_joined 50x64 growth (3200 steps): old={:.2} ms -> new={:.2} ms ({:.2}x)",
            old_shown_dt.as_secs_f64() * 1e3,
            new_shown_dt.as_secs_f64() * 1e3,
            old_shown_dt.as_secs_f64() / new_shown_dt.as_secs_f64(),
            old_map_dt.as_secs_f64() * 1e3,
            new_map_dt.as_secs_f64() * 1e3,
            old_map_dt.as_secs_f64() / new_map_dt.as_secs_f64(),
        );
    }
}
