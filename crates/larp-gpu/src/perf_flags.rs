//! Environment-variable feature flags for GPU CPU-overhead optimizations
//! and opt-in VFR A/B switches.

use std::sync::OnceLock;

#[inline]
pub(crate) fn env_bool(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = std::env::var_os(var).is_none_or(|v| {
            v != "0" && !v.eq_ignore_ascii_case("off") && !v.eq_ignore_ascii_case("false")
        });
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

#[inline]
pub(crate) fn env_bool_default_off(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = std::env::var_os(var).is_some_and(|v| {
            v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
        });
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

/// Default ON (`LARP_FAST_HEAP_TABLES=0` disables): fast-path cache check
/// `(list.id(), self.heaps)` in `draw::State::heap_buffers` and `view_shifts`.
#[inline]
pub(crate) fn fast_heap_tables() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_FAST_HEAP_TABLES", "fast heap table cache")
}

/// Default ON (`LARP_OPT_LIST_REUSE=0` disables): skip double `HostList::clear`
/// on reset, guard `own_back`, and batch `recycle` locks.
#[inline]
pub(crate) fn opt_list_reuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_LIST_REUSE", "command-list reset/recycle fast path")
}

/// Default OFF (`LARP_FG_PACE_4X=1` enables): PR #4715 overlapping 4X DLSS
/// FG batch handoff pacer for VFR A/B testing alongside `LARP_FG_PACE_MADE`.
#[inline]
pub(crate) fn fg_pace_4x() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(&ON, "LARP_FG_PACE_4X", "4X FG overlapping batch handoff pacer")
}

/// Default OFF (`LARP_STAGING_REBAR=1` enables): PR #4042 Wine `GPU_UPLOAD`
/// ReBAR staging arenas within local VRAM budget for VFR A/B testing.
#[inline]
pub(crate) fn staging_rebar() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(&ON, "LARP_STAGING_REBAR", "Wine GPU_UPLOAD ReBAR staging")
}
