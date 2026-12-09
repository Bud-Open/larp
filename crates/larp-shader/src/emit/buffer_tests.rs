//! Typed buffer accesses as the console's buffer unit makes them, after
//! cool_fox 9a6c829d6 (whose `valu_tests` these follow):
//!
//! - Normalized buffer codes load as the float nearest their quotient
//!   (`lower.rs` `norm_quotient`, `exact_norm`; VIctory da82e444). The
//!   method itself is checked for every code of every width it takes, on
//!   the CPU, by a model of the emitted arithmetic (`u32` integers,
//!   conversions of integers below 2^24 to `f32`).
//! - d16 data through a typed view of an integer format the program picks
//!   from the view heap keeps its 16 bits (`lower.rs` `integer_view`,
//!   `shader.rs` `VIEW_INTEGER`; VIctory 4243a96a).
//!
//! On Windows, synthetic console programs are translated and run on the
//! host GPU and on WARP, their results compared bit for bit.

/// `(Q, r)`: `Q = floor(a * 2^32 / d)` as the translation computes it in
/// 32 bits, `d = 2^w - 1`, and the remainder of `a * (2^32 mod d)` by `d`.
fn quotient(a: u32, w: u32) -> (u32, u32) {
    let d = (1u64 << w) - 1;
    let (kk, r) = ((1u64 << 32) / d, (1u64 << 32) % d);
    let mut q = a.wrapping_mul(kk as u32);
    let mut rem = a;
    if r != 1 {
        let t = a.wrapping_mul(r as u32);
        q = q.wrapping_add(t / d as u32);
        rem = t % d as u32;
    }
    (q, rem)
}

/// A model of `Lower::norm_quotient` (widths but 11 and 12).
fn model_quotient(a: u32, w: u32) -> u32 {
    let (q, _) = quotient(a, w);
    let top = ((q >> 8) as f32).to_bits();
    let e = top >> 23;
    let shift = if q < 1 << 24 { 0 } else { e.wrapping_sub(127 + 15) };
    let up = (q << 1) >> shift & 1;
    let m = (q >> shift) + up;
    let scale = f32::from_bits((shift + 127 - 32) << 23);
    (m as f32 * scale).to_bits()
}

/// A model of `Lower::exact_norm`.
fn model_exact(a: u32, w: u32) -> u32 {
    let d = (1u64 << w) - 1;
    let kk = (1u64 << 32) / d;
    let (mut q, mut rem) = quotient(a, w);
    let mut bias = 127 + 23 - 32u32;
    if kk < 1 << 24 && q < 1 << 24 {
        let t = rem << 8;
        q = (q << 8) | (t / d as u32);
        rem = t % d as u32;
        bias = 127 + 23 - 40;
    }
    let shift = 1 + (25..32).filter(|&bit| q >= 1 << bit).count() as u32;
    let mant = q >> shift;
    let half = q >> (shift - 1) & 1;
    let rest = (q & ((1 << (shift - 1)) - 1)) | rem;
    let up = half & if rest != 0 { 1 } else { mant & 1 };
    let mant = mant + up;
    let carry = mant >> 24;
    let mant = mant >> carry;
    let bits = (bias + shift + carry) << 23 | (mant & 0x7F_FFFF);
    if a == 0 { 0 } else { bits }
}

/// The bits of the float nearest to `a / d`, ties to even, by exact
/// integer comparison of the candidates around the host's quotient.
fn nearest(a: u32, d: u32) -> u32 {
    if a == 0 {
        return 0;
    }
    let f = (f64::from(a) / f64::from(d)) as f32;
    // |m * 2^e * d - a| as an exact rational over 2^-e: compare
    // |m * d - a * 2^-e| at a common scale (the floats here lie in (0, 1)).
    let error = |bits: u32| -> u128 {
        let (exp, frac) = (bits >> 23 & 0xFF, bits & 0x7F_FFFF);
        let m = u128::from(frac | 0x80_0000);
        let k = 150 - exp; // value = m / 2^k
        let lhs = m * u128::from(d);
        let rhs = u128::from(a) << k;
        lhs.abs_diff(rhs)
    };
    let b = f.to_bits();
    let mut best = b;
    for c in [b - 1, b + 1] {
        let (ec, eb) = (error(c), error(best));
        if ec < eb || (ec == eb && c & 1 == 0) {
            best = c;
        }
    }
    best
}

/// Exact single-rounded IEEE-754 binary32 fused multiply-add (`a * b + c`) for
/// CPU unit tests without CRT software-`fmaf` double-rounding differences.
fn ieee_fma_f32(a: f32, b: f32, c: f32) -> f32 {
    let unpack = |x: f32| -> Option<(i32, i128)> {
        let bits = x.to_bits();
        let exp = ((bits >> 23) & 0xFF) as i32;
        if exp == 0 {
            return None; // tests never pass nonzero subnormals
        }
        let sig = ((bits & 0x7F_FFFF) | 0x80_0000) as i128;
        let signed = if (bits >> 31) != 0 { -sig } else { sig };
        Some((exp - 150, signed))
    };
    let (pa, pb) = match (unpack(a), unpack(b)) {
        (Some(pa), Some(pb)) => (pa, pb),
        _ => return c,
    };
    let (pe, psig) = (pa.0 + pb.0, pa.1 * pb.1);
    let Some((ce, csig)) = unpack(c) else {
        let m = psig.unsigned_abs();
        let shift = 127 - m.leading_zeros() as i32;
        let drop = shift - 23;
        let mut mant = if drop > 0 { m >> drop } else { m << (-drop) };
        let mut exp = pe + shift + 127;
        if drop > 0 {
            let half = (m >> (drop - 1)) & 1;
            let rest = m & ((1u128 << (drop - 1)) - 1);
            if half != 0 && (rest != 0 || (mant & 1) != 0) {
                mant += 1;
                if (mant >> 24) != 0 {
                    mant >>= 1;
                    exp += 1;
                }
            }
        }
        let sign = if psig < 0 { 1u32 << 31 } else { 0 };
        return f32::from_bits(sign | ((exp as u32) << 23) | (mant as u32 & 0x7F_FFFF));
    };
    let mut base = pe.min(ce);
    if pe - ce > 64 {
        base = pe - 64;
    } else if ce - pe > 64 {
        base = ce - 64;
    }
    let align = |sig: i128, exp: i32| -> i128 {
        let d = exp - base;
        if d >= 0 {
            sig << (d + 4)
        } else {
            let mag = sig.unsigned_abs();
            let lost = (-d) as u32;
            let shifted = mag >> lost.min(126);
            let rem = if lost >= 127 {
                mag != 0
            } else {
                (mag & ((1u128 << lost) - 1)) != 0
            };
            let out = ((shifted << 4) | u128::from(rem)) as i128;
            if sig < 0 { -out } else { out }
        }
    };
    let a_val = align(psig, pe);
    let c_val = align(csig, ce);
    base -= 4;
    let sum = a_val + c_val;
    if sum == 0 {
        return 0.0;
    }
    let m = sum.unsigned_abs();
    let shift = 127 - m.leading_zeros() as i32;
    let drop = shift - 23;
    let mut mant = if drop > 0 { m >> drop } else { m << (-drop) };
    let mut exp = base + shift + 127;
    if drop > 0 {
        let half = (m >> (drop - 1)) & 1;
        let rest = m & ((1u128 << (drop - 1)) - 1);
        if half != 0 && (rest != 0 || (mant & 1) != 0) {
            mant += 1;
            if (mant >> 24) != 0 {
                mant >>= 1;
                exp += 1;
            }
        }
    }
    let sign = if sum < 0 { 1u32 << 31 } else { 0 };
    f32::from_bits(sign | ((exp as u32) << 23) | (mant as u32 & 0x7F_FFFF))
}

/// A model of `Lower::fast_norm_div` (2-FMA Newton-Raphson), returning `(bits, min_nonzero_exp)`.
fn model_fast_norm_div(a: u32, d: u32, negative: bool) -> (u32, i32) {
    let f = if negative && a != 0 { -(a as f32) } else { a as f32 };
    let top = d as f32;
    let r = (1.0f64 / f64::from(d)) as f32;
    let q0 = f * r;
    let res = ieee_fma_f32(q0, -top, f);
    let q = ieee_fma_f32(res, r, q0);
    let mut min_exp = i32::MAX;
    for v in [q0, res, q] {
        let bits = v.to_bits() & 0x7FFF_FFFF;
        if bits != 0 {
            let exp = ((bits >> 23) as i32) - 127;
            min_exp = min_exp.min(exp);
        }
    }
    (q.to_bits(), min_exp)
}

/// Every code of every width from 2 to 16 gives the nearest float by the
/// method `norm_quotient` takes for its width, by `exact_norm` for any, and
/// by the 2-FMA Newton-Raphson fast path (`host_nvidia() && fast_norm_opt()`).
/// Also proves every nonzero intermediate stays far above f32 subnormal range
/// (`exp >= -33 >> -126`, strictly safe under `LARP_DENORMALS=flush` FTZ).
#[test]
fn normalized_quotients_are_nearest_for_every_code() {
    let mut global_min_exp = i32::MAX;
    for w in 2..=16u32 {
        let d = (1u32 << w) - 1;
        for a in 0..=d {
            let want = if a == d { 1.0f32.to_bits() } else { nearest(a, d) };
            if a < d {
                let exact = model_exact(a, w);
                assert_eq!(exact, want, "exact_norm: {w}-bit code {a}: {exact:#010x}, want {want:#010x}");
                if !matches!(w, 11 | 12) {
                    let got = model_quotient(a, w);
                    assert_eq!(got, want, "norm_quotient: {w}-bit code {a}: {got:#010x}, want {want:#010x}");
                }
            }
            let (fast_pos, exp_pos) = model_fast_norm_div(a, d, false);
            assert_eq!(fast_pos, want, "fast_norm_div(+): {w}-bit code {a}: {fast_pos:#010x}, want {want:#010x}");
            let (fast_neg, exp_neg) = model_fast_norm_div(a, d, true);
            let want_neg = if a == 0 { 0 } else { want | 0x8000_0000 };
            assert_eq!(fast_neg, want_neg, "fast_norm_div(-): {w}-bit code {a}: {fast_neg:#010x}, want {want_neg:#010x}");
            global_min_exp = global_min_exp.min(exp_pos).min(exp_neg);
        }
    }
    assert!(
        global_min_exp >= -40,
        "fast_norm_div intermediate exponent {global_min_exp} too close to f32 FTZ subnormal threshold (-126)"
    );
}

/// Bitwise reference for RDNA2 `v_cvt_f16_f32` (round to nearest even,
/// overflow to ±Inf, NaN keeps top 10 payload bits quieted).
fn ref_f16_rne(x: u32) -> u32 {
    let sign = (x >> 16) & 0x8000;
    let a = x & 0x7FFF_FFFF;
    let rebased = a.wrapping_sub(0x3800_0000);
    let lsb = (rebased >> 13) & 1;
    let normal = ((rebased.wrapping_add(0xFFF).wrapping_add(lsb)) >> 13).min(0x7C00);
    let normal = if a == 0x7F80_0000 { 0x7C00 } else { normal };

    let e = a >> 23;
    let shift = 126u32.wrapping_sub(e).min(31);
    let mant = if e == 0 { 0 } else { (a & 0x7F_FFFF) | 0x80_0000 };
    let q = mant >> shift;
    let s1 = shift.wrapping_sub(1) & 31;
    let half = (mant >> s1) & 1;
    let below = (1u32 << s1).wrapping_sub(1);
    let rest = u32::from((mant & below) != 0);
    let tie = rest | (q & 1);
    let den = q.wrapping_add(half & tie);

    let mut r = if a < 0x3880_0000 { den } else { normal };
    if a > 0x7F80_0000 {
        r = ((a >> 13) & 0x3FF) | 0x7E00;
    }
    r | sign
}

fn model_f16_rne(x: u32, ftz: bool, hw_rne: bool) -> u32 {
    let maybe_ftz = |v: f32| -> f32 {
        if !ftz {
            return v;
        }
        let b = v.to_bits();
        if (b & 0x7F80_0000) == 0 && (b & 0x007F_FFFF) != 0 {
            f32::from_bits(b & 0x8000_0000)
        } else {
            v
        }
    };
    let legacy_f32_to_f16 = |v: f32| -> u32 {
        let b = v.to_bits();
        let sign = (b >> 16) & 0x8000;
        let a = b & 0x7FFF_FFFF;
        if a > 0x7F80_0000 {
            return 0x7FFF;
        }
        if a == 0x7F80_0000 {
            return sign | 0x7C00;
        }
        if hw_rne {
            return ref_f16_rne(b);
        }
        if a >= 0x4780_0000 {
            return sign | 0x7BFF;
        }
        if a < 0x3880_0000 {
            let e = a >> 23;
            if e < 102 {
                return sign;
            }
            let shift = 126 - e;
            let mant = (a & 0x007F_FFFF) | 0x0080_0000;
            return sign | (mant >> shift);
        }
        sign | ((a - 0x3800_0000) >> 13)
    };

    let sign = (x >> 16) & 0x8000;
    let a = x & 0x7FFF_FFFF;
    let e = (a & 0x7F80_0000).max(0x3880_0000);
    let scale = f32::from_bits((264u32 << 23) - e);
    let inv = f32::from_bits(e - (10u32 << 23));
    let af = maybe_ftz(f32::from_bits(a));
    let scaled = maybe_ftz(af * scale);
    let rounded = scaled.round_ties_even();
    let r = maybe_ftz(rounded * inv);
    let hw = legacy_f32_to_f16(r);
    let mut res = if a >= 0x477F_F000 { 0x7C00 } else { hw };
    if a > 0x7F80_0000 {
        res = ((a >> 13) & 0x3FF) | 0x7E00;
    }
    res | sign
}

/// The `Round_ne` + `dx.op.legacyF32ToF16` lowering in `Lower::f16_bits_nearest`
/// matches the bitwise RNE reference across every binary16 representation's
/// f32 neighborhood (exact values, ±1 ULP, midpoint ties, subnormal and
/// overflow boundaries, f32 denormals, infinities, and NaN payloads) under
/// both FTZ and non-FTZ float arithmetic and both RTZ and RNE host
/// `legacyF32ToF16` implementations.
#[test]
fn f16_rne_lowering_matches_reference_across_boundaries() {
    let mut samples: Vec<u32> = Vec::with_capacity(1 << 18);
    for h in 0u32..=0x7BFF {
        let f = if h < 0x0400 {
            (h as f32) * f32::from_bits(0x3380_0000) // h * 2^-24
        } else {
            let exp = ((h >> 10) + 112) << 23;
            let mant = (h & 0x3FF) << 13;
            f32::from_bits(exp | mant)
        };
        let b = f.to_bits();
        let half_ulp_f = if h < 0x0400 {
            (h as f32 + 0.5) * f32::from_bits(0x3380_0000)
        } else {
            f32::from_bits(b | 0x1000)
        };
        let mid = half_ulp_f.to_bits();
        for center in [b, mid] {
            for delta in [-1i32, 0, 1] {
                let u = center.wrapping_add(delta as u32);
                samples.push(u);
                samples.push(u | 0x8000_0000);
            }
        }
    }
    for extra in [
        0x0000_0000u32,
        0x0000_0001,
        0x007F_FFFF,
        0x0080_0000,
        0x3300_0000, // 2^-25 (tie to 0)
        0x387F_F000, // 2^-14 - 2^-25 (tie to min normal 0x0400)
        0x477F_EFFF, // largest finite -> 65504.0 (0x7BFF)
        0x477F_F000, // exact 65520.0 -> +Inf (0x7C00)
        0x4780_0000, // 65536.0 -> +Inf
        0x7F7F_FFFF, // f32::MAX
        0x7F80_0000, // +Inf
        0x7F80_0001, // sNaN low payload
        0x7F80_2000, // sNaN top payload
        0x7FBF_E000, // sNaN high payload
        0x7FC0_0000, // canonical qNaN
        0x7FD5_4000, // qNaN non-canonical payload
        0x7FFF_FFFF, // max payload NaN
    ] {
        samples.push(extra);
        samples.push(extra | 0x8000_0000);
    }

    for ftz in [false, true] {
        for hw_rne in [false, true] {
            for &x in &samples {
                let want = ref_f16_rne(x);
                let got = model_f16_rne(x, ftz, hw_rne);
                assert_eq!(
                    got, want,
                    "f16_bits_nearest mismatch (ftz={ftz}, hw_rne={hw_rne}) for {x:#010x}: got {got:#06x}, want {want:#06x}"
                );
            }
        }
    }
}

/// Host-side codegen check: `host_nvidia() && LARP_FAST_NORM=1` switches MTBUF
/// UNORM/SNORM normalization to 2-FMA (shrinking DXIL and removing integer UDiv),
/// while `!host_nvidia()` or `LARP_FAST_NORM=0` preserves `norm_quotient`.
#[test]
fn fast_norm_gating_respects_host_nvidia_and_switch() {
    use super::lower::{Parts, lower, with_host_nvidia};
    use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
    use crate::{io, ir, resource, structure};

    let build = || {
        // s_mov_b32 s5, 0x80; s_load_dwordx4 s[8:11], s[4:5], 0;
        // tbuffer_load_format_xyzw v[0:3], off, s[8:11], 0 format:50 (10_10_10_2 UNORM);
        // tbuffer_load_format_xy v[4:5], off, s[8:11], 0 format:25 (16_16 SNORM);
        // v_add_f32 v0, v0, v4; buffer_store_dword v0, off, s[8:11], 0; s_endpgm
        let mut words: Vec<u32> = vec![
            0xBE80_0380 | (5u32 << 16),
            0x3D << 26 | 0x02 << 18 | (8 << 6) | (4 >> 1),
            125 << 25,
            // mtbuf format_xyzw (op 3) format=50 (2_10_10_10 UNORM) -> v[0:3], srsrc=s[8:11]
            0x3A << 26 | (50u32 << 19) | (3u32 << 16),
            (0x80 << 24) | ((8u32 >> 2) << 16) | (0u32 << 8),
            // mtbuf format_xy (op 1) format=25 (16_16 SNORM) -> v[4:5], srsrc=s[8:11]
            0x3A << 26 | (25u32 << 19) | (1u32 << 16),
            (0x80 << 24) | ((8u32 >> 2) << 16) | (4u32 << 8),
            // Sum all channels v0..v5 so 10-bit UNORM (UDiv) & 16-bit SNORM are live:
            (0x03 << 25) | (0 << 17) | (1 << 9) | 0x100, // v_add_f32 v0, v0, v1
            (0x03 << 25) | (0 << 17) | (2 << 9) | 0x100, // v_add_f32 v0, v0, v2
            (0x03 << 25) | (0 << 17) | (3 << 9) | 0x100, // v_add_f32 v0, v0, v3
            (0x03 << 25) | (0 << 17) | (4 << 9) | 0x100, // v_add_f32 v0, v0, v4
            (0x03 << 25) | (0 << 17) | (5 << 9) | 0x100, // v_add_f32 v0, v0, v5
            // buffer_store_dword v0, off, s[8:11], 0
            0x38 << 26 | 0x1C << 18,
            (0x80 << 24) | ((8u32 >> 2) << 16),
            0xBF81_0000,
        ];
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: [1, 1, 1],
            }),
            code: words.drain(..).flat_map(u32::to_le_bytes).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        let parts = Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        };
        lower(&parts).expect("lower").dxil
    };

    let prev = super::TEST_FAST_NORM.replace(Some(true));
    let nv_on = with_host_nvidia(true, build);
    let non_nv = with_host_nvidia(false, build);
    super::TEST_FAST_NORM.set(Some(false));
    let nv_off = with_host_nvidia(true, build);
    super::TEST_FAST_NORM.set(prev);

    assert_eq!(non_nv, nv_off, "non-NVIDIA and LARP_FAST_NORM=0 must emit identical norm_quotient DXIL");
    assert!(
        nv_on.len() < nv_off.len(),
        "expected NVIDIA fast_norm DXIL ({} B) smaller than norm_quotient ({} B)",
        nv_on.len(),
        nv_off.len()
    );
}

#[cfg(windows)]
mod gpu {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::core::Interface;

    use super::super::host::Host;
    use super::super::{HostShader, lower, validator};
    use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
    use crate::{io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;

    /// SOP2 `op sdst, ssrc0, ssrc1`.
    const fn sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
        0x8000_0000
            | (op as u32 & 0x7F) << 23
            | (sdst as u32 & 0x7F) << 16
            | (ssrc1 as u32) << 8
            | ssrc0 as u32
    }

    /// SOPC `op ssrc0, ssrc1`.
    const fn sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
        0xBF00_0000 | (op as u32 & 0x7F) << 16 | (ssrc1 as u32) << 8 | ssrc0 as u32
    }

    /// SOP1 `s_mov_b32 sdst, src0`.
    const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
        0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
    }

    /// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0` (soffset = null).
    const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
        [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), 125 << 25]
    }

    /// VOP1 `op vdst, src0` (`src0`: 0..105 = SGPR, 256..511 = VGPR).
    const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
        0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    /// MUBUF `buffer_store_dword vdata, off, s[srsrc:srsrc+3], 0 offset:byte_off`.
    const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    /// MTBUF `op vdata, off, s[srsrc:srsrc+3], 0 format:format` (at byte 0).
    const fn mtbuf(op: u8, vdata: u8, srsrc: u8, format: u8) -> [u32; 2] {
        [
            0x3A << 26 | (format as u32 & 0x7F) << 19 | (op as u32 & 7) << 16,
            0x80 << 24 | (op as u32 >> 3 & 1) << 21 | (srsrc as u32 >> 2 & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    const fn sgpr(n: u8) -> u16 {
        n as u16
    }

    const fn vgpr(n: u8) -> u16 {
        256 + n as u16
    }

    /// MUBUF `op vdata, vaddr, s[srsrc:srsrc+3], 0 [idxen] offset:byte_off`
    /// (soffset the inline constant 0).
    const fn mubuf(op: u8, vdata: u8, vaddr: u8, srsrc: u8, idxen: bool, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | (op as u32 >> 7 & 1) << 25 | (op as u32 & 0x7F) << 18 | (idxen as u32) << 13 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
        ]
    }

    /// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], s<soffset>`.
    const fn s_load_dwordx4_at(dst: u8, base: u8, soffset: u8) -> [u32; 2] {
        [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), (soffset as u32) << 25]
    }

    /// A one-thread console compute program: 4 dwords of root constants in
    /// `s0..s3` (copied to `v1..v4`), the descriptor of a raw buffer from a
    /// table (user data `s4`) in `s[8:11]`; runs `body`, then stores `v0` to
    /// byte 0 of the buffer. Translated, and validated where `dxil.dll` is.
    fn build_valu_cs(body: &[u32]) -> HostShader {
        build_cs(body, false)
    }

    /// [`build_valu_cs`], with `heap` the view heap's address in `s6` (a
    /// `ResourceHeap` parameter; the body sets `s7`), for descriptors the
    /// body picks from it.
    fn build_cs(body: &[u32], heap: bool) -> HostShader {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        for i in 0..4u8 {
            words.push(vop1(0x001, i + 1, sgpr(i)));
        }
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 8, 0));
        words.push(S_ENDPGM);
        let mut native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
                threads: [1, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        if heap {
            native.layout.push(RootParam {
                root: RootType::ResourceHeap,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 6,
                slot: 2,
            });
            native.io = StageIo::Cs(ComputeIo {
                rsrc2: 8 << 1, // 8 user SGPRs: s0..s7
                threads: [1, 1, 1],
            });
        }
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        let l = lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower");
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil: l.dxil,
            user_data: l.user_data,
            static_samplers: Vec::new(),
            samplers: l.samplers,
            root_cbvs: l.root_cbvs,
            root_srvs: l.root_srvs,
            root_uavs: l.root_uavs,
            root_indexed_views: res.root_indexed_views.clone(),
            code_table: l.code_table,
            half_views: l.half_views,
            half_accesses: l.half_accesses,
            lds_meetings: l.lds_meetings,
            constant_reads: l.constant_reads,
            slot_views: l.slot_views,
        };
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    }

    /// Stores `v1` to the buffer, then reads it back into `v0` with the
    /// tbuffer load `op` in buffer format `format`.
    fn tbuffer_load_of_v1(op: u8, format: u8) -> HostShader {
        let mut body = buffer_store_dword(1, 8, 0).to_vec();
        body.extend(mtbuf(op, 0, 8, format));
        build_valu_cs(&body)
    }

    fn device(warp: bool) -> Result<Host, String> {
        let err = |e: windows::core::Error| e.message().to_string();
        // SAFETY: plain D3D12/DXGI calls with valid out pointers.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(err)?;
            let mut device: Option<ID3D12Device> = None;
            if warp {
                let adapter: IDXGIAdapter = factory.EnumWarpAdapter().map_err(err)?;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
            } else {
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
                if let Some(made) = &device
                    && let Ok(adapter) = factory.EnumAdapterByLuid::<IDXGIAdapter1>(made.GetAdapterLuid())
                    && let Ok(desc) = adapter.GetDesc1()
                    && (desc.Flags & 2 != 0 || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c))
                {
                    return Err("the default device is the software adapter".to_owned());
                }
            }
            let device = device.ok_or("no device")?;
            let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
            device
                .CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut sm).cast(), size_of_val(&sm) as u32)
                .map_err(err)?;
            if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
                return Err(format!("SM {:#x} only", sm.HighestShaderModel.0));
            }
            Ok(Host { device })
        }
    }

    fn buffer(device: &ID3D12Device, bytes: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if heap == D3D12_HEAP_TYPE_DEFAULT {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: valid descriptions and out pointer.
        unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }
            .expect("CreateCommittedResource");
        r.expect("a buffer")
    }

    fn transition(r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: a borrowed pointer the barrier never releases.
                    pResource: unsafe { std::mem::transmute_copy(r) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: from,
                    StateAfter: to,
                }),
            },
        }
    }

    /// What the view heap holds besides the raw view of the buffer at slot
    /// 0: at `slot`, a typed view of `format` of 4 elements, and the host's
    /// table of strides by slot ([`super::super::SLOT_STRIDES`]) its
    /// `stride` there. An unordered view of the buffer from byte 64 (for
    /// stores; the translation reads a view the program picks from the heap
    /// and does not write as a shader resource), or with `read` a shader
    /// resource view of other memory whose first two dwords are those.
    #[derive(Clone, Copy)]
    struct Typed {
        slot: u32,
        format: DXGI_FORMAT,
        stride: u32,
        read: Option<[u32; 2]>,
    }

    /// Runs `shader` once per case (the case in its root constants) on
    /// `host`; the dword it stores, per case. The table's list (t252), the
    /// shifts (t253) and every other root view the translation declares
    /// read zeros (the table's descriptor is the raw view at heap slot 0),
    /// but the table of strides, which holds `typed`'s.
    fn run(host: &Host, shader: &HostShader, cases: &[[u32; 4]], typed: Option<Typed>) -> Result<Vec<u32>, String> {
        let (root, pso) = host.compute_pipeline(shader)?;
        let device = &host.device;
        let n = cases.len() as u64;
        // SAFETY: D3D12 calls on live objects with valid descriptions; the
        // list's resources outlive its execution (waited for below).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .map_err(|e| e.to_string())?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| e.to_string())?;
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .map_err(|e| e.to_string())?;
            let target = buffer(device, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let back = buffer(device, 4 * n.max(1), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 16,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: 64,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateUnorderedAccessView(&target, None, Some(&uav), cpu);
            for k in 1..16 {
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + k * step };
                device.CreateUnorderedAccessView(&target, None, Some(&uav), at);
            }
            let strides = buffer(device, 1 << 16, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut p = std::ptr::null_mut();
            strides.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, 1 << 16);
            let mut _source = None;
            if let Some(t) = typed {
                p.cast::<u32>().add(t.slot as usize).write(t.stride);
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + t.slot as usize * step };
                match t.read {
                    None => {
                        let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            Format: t.format,
                            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_UAV { FirstElement: 8, NumElements: 4, ..Default::default() },
                            },
                        };
                        device.CreateUnorderedAccessView(&target, None, Some(&view), at);
                    }
                    Some(words) => {
                        let b = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                        let mut q = std::ptr::null_mut();
                        b.Map(0, None, Some(&mut q)).map_err(|e| e.to_string())?;
                        std::ptr::write_bytes(q.cast::<u8>(), 0, 256);
                        std::ptr::copy_nonoverlapping(words.as_ptr(), q.cast::<u32>(), 2);
                        b.Unmap(0, None);
                        let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                            Format: t.format,
                            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: 4, ..Default::default() },
                            },
                        };
                        device.CreateShaderResourceView(&b, Some(&view), at);
                        _source = Some(b);
                    }
                }
            }
            strides.Unmap(0, None);
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            // Root views after the user data, by slot then kind, as
            // `Host::root_signature_for` declares them.
            let mut views: Vec<(u8, u8)> = shader
                .root_cbvs
                .iter()
                .map(|&r| (r, 0))
                .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                .collect();
            views.sort_unstable();
            views.dedup();
            let zero_va = zeros.GetGPUVirtualAddress();
            let mut scratch = Vec::new();
            for (k, &(slot, kind)) in views.iter().enumerate() {
                let param = 1 + k as u32;
                match kind {
                    0 => list.SetComputeRootConstantBufferView(param, zero_va),
                    1 if slot == super::super::SLOT_STRIDES => {
                        list.SetComputeRootShaderResourceView(param, strides.GetGPUVirtualAddress())
                    }
                    1 => list.SetComputeRootShaderResourceView(param, zero_va),
                    _ => {
                        let b = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                        list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                        scratch.push(b);
                    }
                }
            }
            let dwords = shader.user_data_dwords().max(1) as usize;
            for (i, case) in cases.iter().enumerate() {
                let mut ud = vec![0u32; dwords];
                for u in &shader.user_data {
                    ud[u.index as usize] = match (u.root, u.slot) {
                        (RootType::Constants, 0) => case[u.dword as usize],
                        (RootType::Table, 1) | (RootType::ResourceHeap, 2) => 0,
                        other => return Err(format!("unexpected user data {other:?}")),
                    };
                }
                list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
                list.Dispatch(1, 1, 1);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.CopyBufferRegion(&back, 4 * i as u64, &target, 0, 4);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
            list.Close().map_err(|e| e.to_string())?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
            queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = device.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {e}"));
                }
                if start.elapsed().as_secs() > 60 {
                    return Err("the dispatches did not complete".to_owned());
                }
                std::thread::yield_now();
            }
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            let out = std::slice::from_raw_parts(p.cast::<u32>(), cases.len()).to_vec();
            back.Unmap(0, None);
            Ok(out)
        }
    }

    /// [`run`] on the hardware adapter and WARP (those there are), checking
    /// each result with `check(backend, case, result)`.
    fn run_cases(shader: &HostShader, cases: &[[u32; 4]], check: impl FnMut(&str, [u32; 4], u32)) {
        run_cases_with(shader, cases, None, check);
    }

    /// [`run_cases`] with a typed view in the heap ([`Typed`]).
    fn run_cases_with(
        shader: &HostShader,
        cases: &[[u32; 4]],
        typed: Option<Typed>,
        mut check: impl FnMut(&str, [u32; 4], u32),
    ) {
        let _one = super::super::host::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut ran = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let host = match device(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("no SM 6.6 {label} device ({e}); skipped");
                    continue;
                }
            };
            let got = run(&host, shader, cases, typed).unwrap_or_else(|e| panic!("{label}: {e}"));
            for (case, got) in cases.iter().zip(got) {
                check(label, *case, got);
            }
            ran += 1;
        }
        assert!(ran > 0, "no SM 6.6 device");
    }

    /// Codes of the normalized formats sampled below: every code of up to
    /// 10 bits; for 16 bits a stride, the RX 6700 XT's division misses
    /// (257, 261, ...) and the ends.
    fn normalized_codes(bits: u32) -> Vec<u32> {
        if bits <= 10 {
            return (0..1 << bits).collect();
        }
        let edges = [1, 2, 3, 255, 256, 257, 261, 265, 269, 511, 512, 1000, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF];
        (0..=0xFFFF).step_by(257).chain(edges).collect()
    }

    /// A normalized format's ends load as exactly 1.0 and -1.0, the signed
    /// formats' two lowest codes both -1.0.
    #[test]
    fn normalized_buffer_formats_load_their_ends_exactly() {
        // tbuffer_load_format_x; (format, dword stored, value loaded).
        let cases: &[(u8, u32, f32)] = &[
            (1, 0xFF, 1.0),   // 8_UNORM
            (7, 0xFFFF, 1.0), // 16_UNORM
            (2, 0x7F, 1.0),   // 8_SNORM: the top, the one above the lowest, the lowest
            (2, 0x81, -1.0),
            (2, 0x80, -1.0),
            (8, 0x7FFF, 1.0), // 16_SNORM
            (8, 0x8001, -1.0),
            (8, 0x8000, -1.0),
        ];
        for &(format, stored, want) in cases {
            let shader = tbuffer_load_of_v1(0, format);
            run_cases(&shader, &[[stored, 0, 0, 0]], |backend, _, got| {
                assert_eq!(got, want.to_bits(), "{backend}: format {format} of {stored:#x} = {got:#010x}, want {want}");
            });
        }
    }

    /// Every normalized code loads as the float nearest its exact quotient,
    /// as the console's buffer unit converts it, not as the host divides:
    /// unsigned and signed, 8, 10 (the x channel of 2_10_10_10) and 16
    /// bits, the signed formats' two lowest codes -1.0.
    #[test]
    fn normalized_buffer_formats_load_correctly_rounded_quotients() {
        // (format, bits, signed): 8_UNORM, 16_UNORM, 8_SNORM, 16_SNORM,
        // 2_10_10_10_UNORM and _SNORM.
        for (format, bits, signed) in [(1u8, 8u32, false), (7, 16, false), (2, 8, true), (8, 16, true), (50, 10, false), (51, 10, true)] {
            let shader = tbuffer_load_of_v1(0, format);
            let cases: Vec<[u32; 4]> = normalized_codes(bits).iter().map(|&a| [a, 0, 0, 0]).collect();
            run_cases(&shader, &cases, |backend, [a, ..], got| {
                // The magnitude's nearest quotient, its sign; the ends 1.0
                // and -1.0 (and the lowest code -1.0 too).
                let (m, d, negative) = if signed {
                    let top = (1i32 << (bits - 1)) - 1;
                    let s = (((a << (32 - bits)) as i32) >> (32 - bits)).max(-top);
                    (s.unsigned_abs(), top as u32, s < 0)
                } else {
                    (a, (1u32 << bits) - 1, false)
                };
                let q = if m == d { 1.0f32.to_bits() } else { super::nearest(m, d) };
                let want = if negative { q | 0x8000_0000 } else { q };
                let sign = if signed { "signed" } else { "unsigned" };
                assert_eq!(got, want, "{backend}: {bits}-bit {sign} normalized {a:#x} loads as {got:#010x}, want {want:#010x}");
            });
        }
    }

    /// A title truncates `x * (2^n - 1)` back to the code it stored (a
    /// material index read from a vertex colour's alpha, as
    /// `v_mul_legacy_f32` by 255.0 then `v_cvt_u32_f32`): every code comes
    /// back as itself, which a quotient one ulp low breaks.
    #[test]
    fn normalized_codes_truncate_back_to_themselves() {
        for (format, bits) in [(1u8, 8u32), (7, 16)] {
            let scale = (((1u32 << bits) - 1) as f32).to_bits();
            let mut body = buffer_store_dword(1, 8, 0).to_vec();
            body.extend(mtbuf(0, 0, 8, format));
            // v_mul_legacy_f32 v0, literal, v0; v_cvt_u32_f32 v0, v0.
            body.extend([0x07 << 25 | 0xFF, scale]);
            body.push(vop1(0x07, 0, vgpr(0)));
            let shader = build_valu_cs(&body);
            let cases: Vec<[u32; 4]> = normalized_codes(bits).iter().map(|&a| [a, 0, 0, 0]).collect();
            run_cases(&shader, &cases, |backend, [a, ..], got| {
                assert_eq!(got, a, "{backend}: {bits}-bit code {a} comes back as {got}");
            });
        }
    }

    /// d16 data through a typed view the program picks from the view heap,
    /// as the face network keeps its tensors (`R16G16B16A16_UINT`): stored
    /// (`buffer_store_format_d16_xyzw` at element 0 of the unordered view at
    /// slot 1, then the memory read back raw) and loaded
    /// (`buffer_load_format_d16_xyzw` of the view at slot 2), each channel's
    /// 16 bits through a view of an integer format, unsigned or signed, as
    /// they are; through a float view (`R16G16B16A16_FLOAT`) halves, as
    /// before.
    #[test]
    fn d16_data_of_integer_views_picked_from_the_heap_keeps_its_bits() {
        use super::super::{VIEW_INTEGER, VIEW_SIGNED};
        // s7 = 0, the heap address's high half; v_mov_b32 v5, 0: element 0;
        // s[12:15] the descriptor at byte s3 of the view heap.
        let program = |access: [u32; 2], out: [u32; 2]| {
            let mut body = vec![s_mov_b32(7, 0x80), vop1(0x001, 5, 128)];
            body.extend(s_load_dwordx4_at(12, 6, 3));
            body.extend(access);
            body.extend(out);
            build_cs(&body, true)
        };
        // buffer_store_format_d16_xyzw v[1:2], v5, s[12:15] idxen, then
        // buffer_load_dword v0, off, s[8:11] offset:64 / 68.
        let store = mubuf(0x87, 1, 5, 12, true, 0);
        let stores = [mubuf(0x0C, 0, 0, 8, false, 64), mubuf(0x0C, 0, 0, 8, false, 68)];
        // buffer_load_format_d16_xyzw v[6:7], v5, s[12:15] idxen, then
        // v_mov_b32 v0, v6 / v7 (and once more, for two words).
        let load = mubuf(0x83, 6, 5, 12, true, 0);
        let loads = [6, 7].map(|r| [vop1(0x001, 0, vgpr(r)), vop1(0x001, 0, vgpr(r))]);
        // (format, the table's dword, two dwords of data)
        let views = [
            (DXGI_FORMAT_R16G16B16A16_UINT, 8 | VIEW_INTEGER, [0xBEEF_1234u32, 0x8001_7FFF]),
            (DXGI_FORMAT_R16G16B16A16_SINT, 8 | VIEW_INTEGER | VIEW_SIGNED, [0xBEEF_1234, 0x8001_7FFF]),
            (DXGI_FORMAT_R16G16B16A16_FLOAT, 8, [0x4000_3C00, 0x3555_C200]),
        ];
        let mut wrong = Vec::new();
        for (format, stride, data) in views {
            for k in 0..2 {
                for (what, slot, access, out, read) in [
                    ("stored", 1u32, store, stores[k], None),
                    ("loaded", 2, load, loads[k], Some(data)),
                ] {
                    let typed = Typed { slot, format, stride, read };
                    let case = [data[0], data[1], 0, 32 * slot];
                    run_cases_with(&program(access, out), &[case], Some(typed), |backend, _, got| {
                        let want = data[k];
                        if got != want {
                            wrong.push(format!(
                                "{backend}: {format:?} ({stride:#x}), dword {k} {what}: {got:#010x}, want {want:#010x}"
                            ));
                        }
                    });
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// `v_fmac_f16` / `v_mac_f16` apply bit 2 of `v.abs` and `v.neg` to the
    /// implicit destination accumulator and write only the selected half.
    #[test]
    fn v_fmac_f16_applies_accumulator_abs_and_neg_modifiers() {
        let v_fmac_f16 = |opsel: u8, abs: u8, neg: u8| -> [u32; 2] {
            let w0 = (0x35u32 << 26)
                | (0x136u32 << 16)
                | (u32::from(opsel & 0xF) << 11)
                | (u32::from(abs & 7) << 8);
            let w1 = (u32::from(neg & 7) << 29) | vgpr(1) as u32 | ((vgpr(2) as u32) << 9);
            [w0, w1]
        };
        let prog = |opsel, abs, neg| {
            let mut body = vec![vop1(0x001, 0, vgpr(3))]; // v_mov_b32 v0, v3 (initial acc)
            body.extend(v_fmac_f16(opsel, abs, neg));
            build_valu_cs(&body)
        };
        // a = 2.0h (0x4000), b = 3.0h (0x4200) -> a*b = 6.0h.
        let cases = [
            // (opsel, abs, neg, initial v3, expected v0)
            (0u8, 0u8, 0b100u8, 0x1234_4500u32, 0x1234_3C00u32), // 6 + (-5.0) = +1.0h; hi preserved
            (0, 0b100, 0, 0x0000_C500, 0x0000_4980),             // 6 + |-5.0| = +11.0h
            (0, 0b100, 0b100, 0x0000_C500, 0x0000_3C00),         // 6 + (-|-5.0|) = +1.0h
            (0, 0b100, 0b100, 0x0000_4500, 0x0000_3C00),         // 6 + (-|+5.0|) = +1.0h
            (0b1000, 0, 0b100, 0x4500_1234, 0x3C00_1234),        // hi half: 6 + (-5.0) = 1.0h; lo kept
        ];
        for (opsel, abs, neg, acc, want) in cases {
            let shader = prog(opsel, abs, neg);
            let input = [0x4000, 0x4200, acc, 0];
            run_cases(&shader, &[input], |backend, _, got| {
                assert_eq!(
                    got, want,
                    "{backend}: opsel={opsel:#x} abs={abs:#b} neg={neg:#b} acc={acc:#010x}: got {got:#010x}, want {want:#010x}"
                );
            });
        }
    }

    /// `v_fmac_f32` / `v_mac_f32` / `v_mac_legacy_f32` apply bit 2 of `v.abs`
    /// and `v.neg` to the implicit destination accumulator in VOP3 form.
    #[test]
    fn v_fmac_f32_applies_accumulator_abs_and_neg_modifiers() {
        let v_fmac_f32 = |abs: u8, neg: u8| -> [u32; 2] {
            let w0 = (0x35u32 << 26) | (0x12bu32 << 16) | (u32::from(abs & 7) << 8);
            let w1 = (u32::from(neg & 7) << 29) | vgpr(1) as u32 | ((vgpr(2) as u32) << 9);
            [w0, w1]
        };
        let prog = |abs, neg| {
            let mut body = vec![vop1(0x001, 0, vgpr(3))]; // v_mov_b32 v0, v3 (initial acc)
            body.extend(v_fmac_f32(abs, neg));
            build_valu_cs(&body)
        };
        // a = 2.0f32, b = 3.0f32 -> a * b = 6.0f32.
        let cases = [
            // (abs, neg, initial acc, expected result)
            (0u8, 0b100u8, 5.0f32, 1.0f32),   // 6 + (-5.0) = +1.0
            (0b100, 0, -5.0f32, 11.0f32),     // 6 + |-5.0| = +11.0
            (0b100, 0b100, -5.0f32, 1.0f32),  // 6 + (-|-5.0|) = +1.0
            (0b100, 0b100, 5.0f32, 1.0f32),   // 6 + (-|+5.0|) = +1.0
        ];
        for (abs, neg, acc, want) in cases {
            let shader = prog(abs, neg);
            let input = [2.0f32.to_bits(), 3.0f32.to_bits(), acc.to_bits(), 0];
            let want_bits = want.to_bits();
            run_cases(&shader, &[input], |backend, _, got| {
                assert_eq!(
                    got, want_bits,
                    "{backend}: abs={abs:#b} neg={neg:#b} acc={acc}: got {:#010x}, want {want_bits:#010x}",
                    got
                );
            });
        }
    }

    /// Typed `d16` accesses on a `ResourceHeap` descriptor selected via
    /// `s_cselect_b32` (`Source::Select`) still read `SLOT_STRIDES` and preserve
    /// exact bits for integer formats.
    #[test]
    fn d16_integer_view_through_select_keeps_its_bits() {
        use super::super::{VIEW_INTEGER, VIEW_SIGNED};
        let program = |access: [u32; 2], out: [u32; 2]| {
            let mut body = vec![s_mov_b32(7, 0x80), vop1(0x001, 5, 128)];
            body.extend(s_load_dwordx4_at(12, 6, 3));
            body.extend(s_load_dwordx4(16, 6));
            // s_cmp_lg_u32 s3, 0 -> SCC = 1 when slot != 0; select s[12:15] over s[16:19].
            body.push(sopc(0x07, 3, 0x80));
            for k in 0..4u8 {
                body.push(sop2(0x0A, 20 + k, 12 + k, 16 + k));
            }
            body.extend(access);
            body.extend(out);
            build_cs(&body, true)
        };
        let store = mubuf(0x87, 1, 5, 20, true, 0);
        let stores = [mubuf(0x0C, 0, 0, 8, false, 64), mubuf(0x0C, 0, 0, 8, false, 68)];
        let load = mubuf(0x83, 6, 5, 20, true, 0);
        let loads = [6, 7].map(|r| [vop1(0x001, 0, vgpr(r)), vop1(0x001, 0, vgpr(r))]);
        let views = [
            (DXGI_FORMAT_R16G16B16A16_UINT, 8 | VIEW_INTEGER, [0xBEEF_1234u32, 0x8001_7FFF]),
            (DXGI_FORMAT_R16G16B16A16_SINT, 8 | VIEW_INTEGER | VIEW_SIGNED, [0xBEEF_1234, 0x8001_7FFF]),
            (DXGI_FORMAT_R16G16B16A16_FLOAT, 8, [0x4000_3C00, 0x3555_C200]),
        ];
        let mut wrong = Vec::new();
        for (format, stride, data) in views {
            for k in 0..2 {
                for (what, slot, access, out, read) in [
                    ("stored", 1u32, store, stores[k], None),
                    ("loaded", 2, load, loads[k], Some(data)),
                ] {
                    let typed = Typed { slot, format, stride, read };
                    let case = [data[0], data[1], 0, 32 * slot];
                    run_cases_with(&program(access, out), &[case], Some(typed), |backend, _, got| {
                        let want = data[k];
                        if got != want {
                            wrong.push(format!(
                                "{backend}: {format:?} ({stride:#x}), dword {k} {what}: {got:#010x}, want {want:#010x}"
                            ));
                        }
                    });
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// VOP2 `op vdst, src0, vsrc1`.
    const fn vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
        (op as u32 & 0x3F) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    /// VOP3 `op vdst, src0, src1, src2`.
    const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
        [
            (0x35u32 << 26) | (op as u32 & 0x3FF) << 16 | vdst as u32,
            (src0 as u32 & 0x1FF) | ((src1 as u32 & 0x1FF) << 9) | ((src2 as u32 & 0x1FF) << 18),
        ]
    }

    /// Native DXIL `IMin`/`IMax`/`UMin`/`UMax` lowering for vector and scalar
    /// min/max/min3/max3/med3 instructions matches RDNA2 bit for bit (including SCC).
    #[test]
    fn native_dxil_int_minmax_and_med3_match_rdna2() {
        let edges: [u32; 7] = [i32::MIN as u32, i32::MAX as u32, u32::MAX, 0, 1, 0x8000_0001, 0x7FFF_FFFE];
        let mut pairs = Vec::new();
        for &a in &edges {
            for &b in &edges {
                pairs.push([a, b, 0, 0]);
            }
        }
        let bin2_ops: &[(u8, &str, fn(u32, u32) -> u32)] = &[
            (0x11, "v_min_i32", |a, b| (a as i32).min(b as i32) as u32),
            (0x12, "v_max_i32", |a, b| (a as i32).max(b as i32) as u32),
            (0x13, "v_min_u32", |a, b| a.min(b)),
            (0x14, "v_max_u32", |a, b| a.max(b)),
        ];
        for &(op, name, model) in bin2_ops {
            let shader = build_valu_cs(&[vop2(op, 0, vgpr(1), 2)]);
            run_cases(&shader, &pairs, |backend, [a, b, ..], got| {
                let want = model(a, b);
                assert_eq!(got, want, "{backend} {name}({a:#010x}, {b:#010x}): got {got:#010x}, want {want:#010x}");
            });
        }
        // s_min_i32: verify both the scalar min result and its SCC (`src0 < src1`).
        let smin_val = build_valu_cs(&[sop2(0x06, 16, 0, 1), vop1(0x001, 0, sgpr(16))]);
        run_cases(&smin_val, &pairs, |backend, [a, b, ..], got| {
            let want = (a as i32).min(b as i32) as u32;
            assert_eq!(got, want, "{backend} s_min_i32 val({a:#010x}, {b:#010x})");
        });
        let smin_scc = build_valu_cs(&[sop2(0x06, 16, 0, 1), sop2(0x0A, 17, 129, 128), vop1(0x001, 0, sgpr(17))]);
        run_cases(&smin_scc, &pairs, |backend, [a, b, ..], got| {
            let want = u32::from((a as i32) < (b as i32));
            assert_eq!(got, want, "{backend} s_min_i32 scc({a:#010x}, {b:#010x})");
        });

        let triples = [
            [i32::MIN as u32, i32::MAX as u32, 0],
            [i32::MAX as u32, 0x8000_0001, 0x7FFF_FFFE],
            [u32::MAX, 0, 1],
            [0x8000_0001, 1, u32::MAX],
            [42, 42, 7],
            [0x7FFF_FFFE, 0x7FFF_FFFE, 0x7FFF_FFFE],
        ];
        let med_cases: Vec<[u32; 4]> = triples.iter().map(|&[a, b, c]| [a, b, c, 0]).collect();
        let med3_ops: &[(u16, &str, fn(u32, u32, u32) -> u32)] = &[
            (0x152, "v_min3_i32", |a, b, c| (a as i32).min(b as i32).min(c as i32) as u32),
            (0x153, "v_min3_u32", |a, b, c| a.min(b).min(c)),
            (0x155, "v_max3_i32", |a, b, c| (a as i32).max(b as i32).max(c as i32) as u32),
            (0x156, "v_max3_u32", |a, b, c| a.max(b).max(c)),
            (0x158, "v_med3_i32", |a, b, c| {
                let mut arr = [a as i32, b as i32, c as i32];
                arr.sort_unstable();
                arr[1] as u32
            }),
            (0x159, "v_med3_u32", |a, b, c| a.min(b).max(a.max(b).min(c))),
        ];
        for &(op, name, model) in med3_ops {
            let shader = build_valu_cs(&vop3(op, 0, vgpr(1), vgpr(2), vgpr(3)));
            run_cases(&shader, &med_cases, |backend, [a, b, c, ..], got| {
                let want = model(a, b, c);
                assert_eq!(
                    got, want,
                    "{backend} {name}({a:#010x}, {b:#010x}, {c:#010x}): got {got:#010x}, want {want:#010x}"
                );
            });
        }
    }

    /// Native DXIL `Ubfe`/`Ibfe` (both dynamic and constant `(off, w)`),
    /// constant `s_bfe_u32`/`s_bfe_i32`, and masked 24-bit `v_mul_u32_u24` /
    /// `v_mad_u32_u24` match RDNA2 across boundary bit widths and upper-byte inputs.
    #[test]
    fn native_dxil_bfe_and_u24_match_rdna2() {
        let model_bfe = |a: u32, off: u32, w: u32, signed: bool| -> u32 {
            let off = off & 31;
            let w = w & 31;
            if w == 0 {
                0
            } else if off + w < 32 {
                if signed {
                    (((a << (32 - w - off)) as i32) >> (32 - w)) as u32
                } else {
                    (a << (32 - w - off)) >> (32 - w)
                }
            } else if signed {
                ((a as i32) >> off) as u32
            } else {
                a >> off
            }
        };
        let vals = [0x8000_0001u32, 0xFEDC_BA98, 0x7FFF_FFFF, 0x0000_0000, 0x1234_5678];
        let params: [(u32, u32); 9] = [
            (0, 0),
            (4, 0),
            (0, 31),
            (4, 8),
            (20, 20),
            (31, 1),
            (31, 31),
            (1, 31),
            (16, 16),
        ];
        // Dynamic v_bfe_u32 / v_bfe_i32
        let mut dyn_cases = Vec::new();
        for &a in &vals {
            for &(off, w) in &params {
                dyn_cases.push([a, off, w, 0]);
                // Also pass unmasked >31 off/w to confirm `& 31` wrapping.
                dyn_cases.push([a, off | 0xE0, w | 0xC0, 0]);
            }
        }
        for (op, name, signed) in [(0x148u16, "v_bfe_u32", false), (0x149u16, "v_bfe_i32", true)] {
            let shader = build_valu_cs(&vop3(op, 0, vgpr(1), vgpr(2), vgpr(3)));
            run_cases(&shader, &dyn_cases, |backend, [a, off, w, ..], got| {
                let want = model_bfe(a, off, w, signed);
                assert_eq!(got, want, "{backend} dyn {name}({a:#010x}, {off}, {w}): got {got:#010x}, want {want:#010x}");
            });
        }
        // Constant inline v_bfe_u32 / v_bfe_i32 covering inline 0..=31 codes (128 + n)
        let const_cases: Vec<[u32; 4]> = vals.iter().map(|&a| [a, 0, 0, 0]).collect();
        for &(off, w) in &params {
            for (op, name, signed) in [(0x148u16, "v_bfe_u32", false), (0x149u16, "v_bfe_i32", true)] {
                let shader = build_valu_cs(&vop3(op, 0, vgpr(1), 128 + off as u16, 128 + w as u16));
                run_cases(&shader, &const_cases, |backend, [a, ..], got| {
                    let want = model_bfe(a, off, w, signed);
                    assert_eq!(got, want, "{backend} const {name}({a:#010x}, {off}, {w}): got {got:#010x}, want {want:#010x}");
                });
            }
        }
        // Constant literal s_bfe_u32 / s_bfe_i32 (width bits 16..22, including 32 and 64)
        for &(off, w) in &[(0u32, 0u32), (0, 32), (0, 64), (16, 32), (4, 8), (31, 1)] {
            let imm = (off & 31) | ((w & 0x7F) << 16);
            for (op, name, signed) in [(0x27u8, "s_bfe_u32", false), (0x28u8, "s_bfe_i32", true)] {
                let body = [sop2(op, 16, 0, 0xFF), imm, vop1(0x001, 0, sgpr(16))];
                let shader = build_valu_cs(&body);
                run_cases(&shader, &const_cases, |backend, [a, ..], got| {
                    let want = if (w & 0x7F) == 0 {
                        0
                    } else if (off & 31) == 0 && (w & 0x7F) >= 32 {
                        a
                    } else {
                        model_bfe(a, off, w.min(31), signed)
                    };
                    // When w >= 32 and off > 0, off + w >= 32 always holds.
                    let want = if (w & 0x7F) >= 32 && (off & 31) > 0 {
                        if signed { ((a as i32) >> (off & 31)) as u32 } else { a >> (off & 31) }
                    } else {
                        want
                    };
                    assert_eq!(got, want, "{backend} {name}({a:#010x}, off={off}, w={w}): got {got:#010x}, want {want:#010x}");
                });
            }
        }
        // v_mul_u32_u24 & v_mad_u32_u24 with non-zero top 8 bits
        let u24_cases = [
            [0xFF00_0003u32, 0xAA00_0005, 0x1234_5678, 0],
            [0x80FF_FFFF, 0x01FF_FFFF, 0xFFFF_FFFF, 0],
            [0xFF00_0000, 0xFF12_3456, 7, 0],
        ];
        let mul_u24 = build_valu_cs(&[vop2(0x0B, 0, vgpr(1), 2)]);
        run_cases(&mul_u24, &u24_cases, |backend, [a, b, ..], got| {
            let want = (a & 0x00FF_FFFF).wrapping_mul(b & 0x00FF_FFFF);
            assert_eq!(got, want, "{backend} v_mul_u32_u24({a:#010x}, {b:#010x})");
        });
        let mad_u24 = build_valu_cs(&vop3(0x143, 0, vgpr(1), vgpr(2), vgpr(3)));
        run_cases(&mad_u24, &u24_cases, |backend, [a, b, d, ..], got| {
            let want = (a & 0x00FF_FFFF).wrapping_mul(b & 0x00FF_FFFF).wrapping_add(d);
            assert_eq!(got, want, "{backend} v_mad_u32_u24({a:#010x}, {b:#010x}, {d:#010x})");
        });
    }
}
