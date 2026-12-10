//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

use windows::Win32::Graphics::Direct3D12::*;

/// The fields both forms share.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fields {
    /// Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    mag: u32,
    min: u32,
    /// None 0, point 1, linear 2.
    mip: u32,
    /// Plain 0, minimum 1, maximum 2.
    mode: u32,
    /// Host address modes.
    address: [u32; 3],
    anisotropy: u32,
    /// Host comparison function.
    compare: u32,
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    border: [f32; 4],
}

impl Fields {
    fn host(&self) -> D3D12_SAMPLER_DESC {
        let linear = |f: u32| u32::from(f == 1 || f == 3);
        let aniso = self.mag >= 2 || self.min >= 2;
        // The console compares when the instruction says so, with the
        // sampler's function; the host needs a comparison sampler for that.
        // A sampler given a real test (less ... greater-or-equal) is one;
        // never, always and none are plain samplers.
        const LESS: u32 = 2;
        const GREATER_EQUAL: u32 = 7;
        let compares = (LESS..=GREATER_EQUAL).contains(&self.compare);
        let reduction = match self.mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let filter = if aniso {
            0x55
        } else {
            linear(self.min) << 4 | linear(self.mag) << 2 | u32::from(self.mip == 2)
        };
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER((reduction << 7 | filter) as i32),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(self.address[0] as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(self.address[1] as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(self.address[2] as i32),
            MipLODBias: self.bias,
            MaxAnisotropy: if aniso {
                self.anisotropy.clamp(1, 16)
            } else {
                1
            },
            ComparisonFunc: D3D12_COMPARISON_FUNC(self.compare.max(1) as i32),
            BorderColor: self.border,
            MinLOD: self.min_lod,
            // Without a mip filter the console samples mip 0 only.
            MaxLOD: if self.mip == 0 {
                self.min_lod
            } else {
                self.max_lod
            },
        }
    }
}

/// Whether secondary LOD bias passthrough (`MipLODBiasSecondary`, word 12) is
/// enabled (`LARP_SAMPLER_BIAS2`, default `1`; set `0`/`off`/`false`/`no` to
/// fall back to word 11 alone).
fn parse_bias2(val: Option<&str>) -> bool {
    match val.map(str::trim) {
        None | Some("") => true,
        Some(v) if matches!(v.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no") => false,
        Some(_) => true,
    }
}

fn bias2_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_bias2(std::env::var("LARP_SAMPLER_BIAS2").ok().as_deref());
        tracing::info!(
            on,
            "sampler: console MipLODBiasSecondary passthrough (LARP_SAMPLER_BIAS2)"
        );
        on
    })
}

/// The host's level bias for the console description's two, its LOD bias
/// (word 11) and its secondary LOD bias (word 12): their sum, within what
/// the host takes.
///
/// The title's `+0x12B96B0` (`CreateSamplerX`) writes its upscaler bias as a
/// raw IEEE `f32` at `+0x30` (word 12 of the 27-word console descriptor),
/// symmetric with word 11 (`f(11)`), while leaving word 11 zero. In the
/// console's hardware sampler, `LOD_BIAS` (bits 0–13, signed 5.8) and
/// `LOD_BIAS_SEC` (bits 14–19, signed 1.4) both add to the computed mip level,
/// so word 12 is clamped to `LOD_BIAS_SEC`'s `[-2.0, 1.9375]` range before
/// adding to word 11. Non-finite words (`NaN`/`Inf`) are sanitized to `0.0`.
fn level_bias(first: f32, second: f32, use_secondary: bool) -> f32 {
    /// `LOD_BIAS_SEC`'s range: six bits, four of them fraction.
    const SECOND: (f32, f32) = (-2.0, 31.0 / 16.0);
    let number = |v: f32| if v.is_finite() { v } else { 0.0 };
    let sec = if use_secondary {
        number(second).clamp(SECOND.0, SECOND.1)
    } else {
        0.0
    };
    let sum = number(first) + sec;
    sum.clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX)
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words.
pub(crate) fn console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    let f = |i: usize| f32::from_bits(words[i]);
    Fields {
        mag: words[1],
        min: words[2],
        mip: words[3],
        mode: words[5],
        address: [words[6], words[7], words[8]],
        min_lod: f(9),
        max_lod: f(10),
        bias: level_bias(f(11), f(12), bias2_enabled()),
        anisotropy: words[13],
        compare: words[16],
        border: [f(17), f(18), f(19), f(20)],
    }
    .host()
}

#[cfg(test)]
mod tests {
    use super::{console, level_bias, parse_bias2};

    /// A console description with these two bias words and nothing else.
    fn described(first: f32, second: f32) -> [u32; 27] {
        let mut words = [0u32; 27];
        words[11] = first.to_bits();
        words[12] = second.to_bits();
        words
    }

    #[test]
    fn the_secondary_bias_reaches_the_host_sampler() {
        // As the title writes its upscaler's bias: the second word alone.
        assert_eq!(console(&described(0.0, -2.0)).MipLODBias, -2.0);
        assert_eq!(console(&described(0.0, -1.585)).MipLODBias, -1.585);
        // A description with none has none.
        assert_eq!(console(&described(0.0, 0.0)).MipLODBias, 0.0);
        // The first alone, as before, and the two together.
        assert_eq!(console(&described(0.5, 0.0)).MipLODBias, 0.5);
        assert_eq!(console(&described(0.5, -1.5)).MipLODBias, -1.0);
    }

    #[test]
    fn a_bias_stays_within_what_the_hardware_and_the_host_take() {
        // The second stops at its field's ends.
        assert_eq!(level_bias(0.0, -2.585, true), -2.0);
        assert_eq!(level_bias(0.0, 3.0, true), 1.9375);
        // The sum stops at the host's.
        assert_eq!(level_bias(-15.0, -2.0, true), -16.0);
        assert_eq!(level_bias(15.0, 1.0, true), 15.99);
        // A word that is no number is none.
        assert_eq!(level_bias(f32::NAN, -2.0, true), -2.0);
        assert_eq!(level_bias(0.5, f32::INFINITY, true), 0.5);
        assert_eq!(console(&described(0.5, f32::NAN)).MipLODBias, 0.5);
        assert_eq!(console(&described(0.5, f32::NEG_INFINITY)).MipLODBias, 0.5);
        // Rollback switch disables word 12 and keeps word 11 clamped.
        assert_eq!(level_bias(0.5, -2.0, false), 0.5);
        assert_eq!(level_bias(f32::NAN, -2.0, false), 0.0);
        assert!(parse_bias2(None));
        assert!(parse_bias2(Some("1")));
        assert!(!parse_bias2(Some("0")));
        assert!(!parse_bias2(Some("off")));
    }
}
