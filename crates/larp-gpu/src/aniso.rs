//! Forced anisotropic filtering on dynamic console samplers (`LARP_ANISO`,
//! falling back to `DARNER_ANISO`), off by default (`0`).
//!
//! Supported values: `off`, `0`, `1` (all disable) or `2`..=`16` (numeric values
//! `>= 2` are clamped to `2..=16`).
//!
//! Only plain trilinear (`D3D12_FILTER_MIN_MAG_MIP_LINEAR`, `0x15`) and already
//! anisotropic (`filter & 0x40 != 0`) dynamic samplers with a non-flat LOD range
//! are upgraded/raised; comparison samplers, min/max reduction samplers, flat-LOD
//! samplers (`MinLOD >= MaxLOD`), and point/nearest/mixed filters are preserved
//! untouched. Static samplers in root signatures are never modified (`Cache: NONE`).

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;

const SUMMARY_SAMPLERS: u64 = 256;
const SUMMARY_AFTER: Duration = Duration::from_secs(30);

/// Parses `LARP_ANISO` / `DARNER_ANISO`: `0` is off, else clamped to `2..=16`.
pub(crate) fn parse_level(value: &str) -> u32 {
    match value.trim().parse::<u32>() {
        Ok(n) if n >= 2 => n.min(16),
        _ => 0,
    }
}

fn configured_level() -> u32 {
    for var in ["LARP_ANISO", "DARNER_ANISO"] {
        if let Some(raw) = std::env::var_os(var)
            && let Some(s) = raw.to_str()
            && !s.trim().is_empty()
        {
            return parse_level(s);
        }
    }
    0
}

fn cell() -> &'static AtomicU32 {
    static CELL: OnceLock<AtomicU32> = OnceLock::new();
    CELL.get_or_init(|| AtomicU32::new(configured_level()))
}

#[inline]
fn level() -> u32 {
    cell().load(Relaxed)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    Upgraded,
    Raised,
    Enough,
    Comparison,
    Reduction,
    FlatLod,
    Other,
}

fn apply(mut desc: D3D12_SAMPLER_DESC, level: u32) -> (D3D12_SAMPLER_DESC, Verdict) {
    let filter = desc.Filter.0;
    let reduction = (filter >> 7) & 3;
    let verdict = if reduction == 1 || desc.ComparisonFunc != D3D12_COMPARISON_FUNC_NEVER {
        Verdict::Comparison
    } else if reduction != 0 {
        Verdict::Reduction
    } else if desc.MinLOD >= desc.MaxLOD {
        Verdict::FlatLod
    } else if filter & 0x40 != 0 {
        if desc.MaxAnisotropy < level {
            desc.MaxAnisotropy = level;
            Verdict::Raised
        } else {
            Verdict::Enough
        }
    } else if filter & 0x15 == 0x15 {
        desc.Filter = D3D12_FILTER_ANISOTROPIC;
        desc.MaxAnisotropy = level;
        Verdict::Upgraded
    } else {
        Verdict::Other
    };
    (desc, verdict)
}

#[derive(Default)]
struct Stats {
    first: Option<Instant>,
    announced: bool,
    summarised: bool,
    total: u64,
    upgraded: u64,
    raised: u64,
    enough: u64,
    kept: [u64; 4],
}

impl Stats {
    fn add(&mut self, verdict: Verdict) {
        self.total += 1;
        match verdict {
            Verdict::Upgraded => self.upgraded += 1,
            Verdict::Raised => self.raised += 1,
            Verdict::Enough => self.enough += 1,
            Verdict::Comparison => self.kept[0] += 1,
            Verdict::Reduction => self.kept[1] += 1,
            Verdict::FlatLod => self.kept[2] += 1,
            Verdict::Other => self.kept[3] += 1,
        }
    }

    fn summary(&self) -> String {
        format!(
            "LARP_ANISO: {} samplers; trilinear made anisotropic {}, anisotropic raised {}, anisotropic already enough {}; kept: comparison {}, min/max {}, flat LOD range {}, other filters {}",
            self.total, self.upgraded, self.raised, self.enough, self.kept[0], self.kept[1], self.kept[2], self.kept[3]
        )
    }
}

fn stats() -> &'static Mutex<Stats> {
    static STATS: OnceLock<Mutex<Stats>> = OnceLock::new();
    STATS.get_or_init(Mutex::default)
}

/// Applies forced anisotropy (`LARP_ANISO` / `DARNER_ANISO`) to a console-made
/// dynamic sampler descriptor. Off (`0`, default) returns `desc` unchanged after
/// a single relaxed atomic load.
pub(crate) fn adjust(desc: D3D12_SAMPLER_DESC) -> D3D12_SAMPLER_DESC {
    let level = level();
    if level == 0 {
        return desc;
    }
    let (out, verdict) = apply(desc, level);
    let mut stats = stats().lock().unwrap_or_else(|e| e.into_inner());
    let first = *stats.first.get_or_insert_with(Instant::now);
    if !stats.announced {
        stats.announced = true;
        tracing::info!(level, "sampler: forced anisotropic filtering active (LARP_ANISO)");
    }
    stats.add(verdict);
    if !stats.summarised && (stats.total >= SUMMARY_SAMPLERS || first.elapsed() >= SUMMARY_AFTER) {
        stats.summarised = true;
        tracing::info!("{}", stats.summary());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(words: impl FnOnce(&mut [u32; 27])) -> D3D12_SAMPLER_DESC {
        let mut w = [0u32; 27];
        w[1] = 1; // bilinear
        w[2] = 1;
        w[3] = 2; // linear mips
        w[10] = 1000.0f32.to_bits();
        w[13] = 1;
        words(&mut w);
        crate::sampler::console(&w)
    }

    #[test]
    fn parse_level_clamps_and_handles_off_values() {
        for off in ["", "off", "nonsense", "0", "1", "-4", "2.5", "NaN"] {
            assert_eq!(parse_level(off), 0, "{off:?}");
        }
        assert_eq!(parse_level("2"), 2);
        assert_eq!(parse_level(" 8 "), 8);
        assert_eq!(parse_level("16"), 16);
        assert_eq!(parse_level("99"), 16);
    }

    #[test]
    fn trilinear_becomes_anisotropic_and_existing_aniso_only_raises() {
        let own = desc(|_| {});
        assert_eq!(own.Filter, D3D12_FILTER_MIN_MAG_MIP_LINEAR);
        let (d, v) = apply(own, 8);
        assert_eq!((d.Filter, d.MaxAnisotropy, v), (D3D12_FILTER_ANISOTROPIC, 8, Verdict::Upgraded));
        let mut back = d;
        back.Filter = own.Filter;
        back.MaxAnisotropy = own.MaxAnisotropy;
        assert_eq!(format!("{back:?}"), format!("{own:?}"));

        let four = desc(|w| (w[1], w[2], w[13]) = (3, 3, 4));
        assert_eq!(four.MaxAnisotropy, 4);
        assert_eq!(apply(four, 16).0.MaxAnisotropy, 16);
        assert_eq!(apply(four, 16).1, Verdict::Raised);
        assert_eq!(apply(four, 2).0.MaxAnisotropy, 4);
        assert_eq!(apply(four, 2).1, Verdict::Enough);
    }

    #[test]
    fn comparison_reduction_flat_lod_and_point_samplers_stay_untouched() {
        let kept = |d: D3D12_SAMPLER_DESC, why: Verdict| {
            let (out, v) = apply(d, 16);
            assert_eq!(v, why);
            assert_eq!(format!("{out:?}"), format!("{d:?}"));
        };
        kept(desc(|w| w[16] = 4), Verdict::Comparison);
        kept(desc(|w| (w[1], w[2], w[16]) = (3, 3, 4)), Verdict::Comparison);
        kept(desc(|w| w[5] = 1), Verdict::Reduction);
        kept(desc(|w| w[5] = 2), Verdict::Reduction);
        kept(desc(|w| w[3] = 0), Verdict::FlatLod);
        kept(desc(|w| (w[9], w[10]) = (3.0f32.to_bits(), 3.0f32.to_bits())), Verdict::FlatLod);
        kept(desc(|w| (w[1], w[2], w[3]) = (0, 0, 2)), Verdict::Other);
        kept(desc(|w| (w[1], w[2], w[3]) = (0, 0, 1)), Verdict::Other);
        kept(desc(|w| w[3] = 1), Verdict::Other);
        kept(desc(|w| w[1] = 0), Verdict::Other);
        kept(desc(|w| w[2] = 0), Verdict::Other);
    }

    #[test]
    fn default_unset_leaves_descriptor_untouched() {
        if level() != 0 {
            return;
        }
        for d in [desc(|_| {}), desc(|w| (w[1], w[2], w[13]) = (3, 3, 2)), desc(|w| w[16] = 4)] {
            assert_eq!(format!("{:?}", adjust(d)), format!("{d:?}"));
        }
    }
}
