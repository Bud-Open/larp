//! Swap-chain pixel encoding for the F6 Chinese trainer overlay (`trainer.rs`).
//!
//! Supports arbitrary sRGB `[u8; 3]` colours encoded accurately into SDR (`RGBA8`,
//! `BGRA8`, `RGB10A2`), HDR10 PQ (`RGB10A2` via Rec.2020 + ST.2084 capped at
//! `paper_white`), and scRGB linear float (`RGBA16F` scaled by `paper_white / 80`).

use std::sync::OnceLock;
use windows::Win32::Graphics::Dxgi::Common::*;

/// Encodes a non-negative finite `f32` into IEEE 754 binary16 (round-to-nearest-even).
fn half_f16(v: f32) -> u16 {
    if !v.is_finite() || v <= 0.0 {
        return 0;
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x7f_ffff;
    if exp <= 0 {
        return 0;
    }
    if exp >= 31 {
        return 0x7bff;
    }
    let mut h = ((exp as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
        h += 1;
    }
    h as u16
}

/// Precomputed sRGB `[0..=255]` to linear `[0.0..=1.0]` lookup table.
fn srgb_linear_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        std::array::from_fn(|i| {
            let c = i as f32 / 255.0;
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        })
    })
}

/// Swap-chain format encoder converting sRGB `[u8; 3]` pixels into native
/// backbuffer texel bytes (4 bytes for 8/10-bit formats, 8 bytes for `RGBA16F`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct PixelEncoder {
    format: DXGI_FORMAT,
    hdr: bool,
    paper_white: f32,
    bytes: usize,
    fp16_scale: f32,
}

impl PixelEncoder {
    pub(crate) fn for_format(format: DXGI_FORMAT, hdr: bool, paper_white: f32) -> Option<Self> {
        let bytes = match format {
            DXGI_FORMAT_R8G8B8A8_UNORM
            | DXGI_FORMAT_B8G8R8A8_UNORM
            | DXGI_FORMAT_R10G10B10A2_UNORM => 4,
            DXGI_FORMAT_R16G16B16A16_FLOAT => 8,
            _ => return None,
        };
        let fp16_scale = if hdr { (paper_white / 80.0).clamp(0.5, 16.0) } else { 1.0 };
        Some(Self {
            format,
            hdr,
            paper_white,
            bytes,
            fp16_scale,
        })
    }

    pub(crate) fn current(format: DXGI_FORMAT) -> Option<Self> {
        Self::for_format(format, crate::hdr::hdr_active(), crate::hdr::paper_white())
    }

    pub(crate) const fn pixel_bytes(&self) -> usize {
        self.bytes
    }

    /// Encodes an opaque sRGB `[r, g, b]` pixel into `dst[..self.pixel_bytes()]`.
    #[inline]
    pub(crate) fn encode_rgb(&self, rgb: [u8; 3], dst: &mut [u8]) {
        let [r, g, b] = rgb;
        match self.format {
            DXGI_FORMAT_R8G8B8A8_UNORM => {
                dst[..4].copy_from_slice(&[r, g, b, 0xFF]);
            }
            DXGI_FORMAT_B8G8R8A8_UNORM => {
                dst[..4].copy_from_slice(&[b, g, r, 0xFF]);
            }
            DXGI_FORMAT_R10G10B10A2_UNORM => {
                let word = if self.hdr {
                    crate::hdr::pq_word(rgb, self.paper_white)
                } else {
                    let ten = |v: u8| u32::from(v) * 1023 / 255;
                    ten(r) | (ten(g) << 10) | (ten(b) << 20) | (3 << 30)
                };
                dst[..4].copy_from_slice(&word.to_le_bytes());
            }
            DXGI_FORMAT_R16G16B16A16_FLOAT => {
                let lut = srgb_linear_lut();
                let r16 = half_f16(lut[usize::from(r)] * self.fp16_scale).to_le_bytes();
                let g16 = half_f16(lut[usize::from(g)] * self.fp16_scale).to_le_bytes();
                let b16 = half_f16(lut[usize::from(b)] * self.fp16_scale).to_le_bytes();
                dst[..8].copy_from_slice(&[r16[0], r16[1], g16[0], g16[1], b16[0], b16[1], 0, 0x3C]);
            }
            _ => {}
        }
    }

    /// Convenience helper returning the encoded bytes for a single sRGB pixel.
    #[cfg(test)]
    pub(crate) fn encode_vec(&self, rgb: [u8; 3]) -> Vec<u8> {
        let mut out = vec![0u8; self.bytes];
        self.encode_rgb(rgb, &mut out);
        out
    }
}
