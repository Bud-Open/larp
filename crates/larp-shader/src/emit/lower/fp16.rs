//! Native SM 6.2 FP16 (`half` / `i16`) lowering helpers and verification
//! tests for hardware that supports native 16-bit shader ops (`LARP_NATIVE_FP16=1`,
//! PR #759 `c6b195a`).

use super::super::bitcode::{Attr, Bin, Cast, V, pred};
use super::{Lower, Why, host_float_bits, host_native16, inline_f16};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, Reg, Value};

impl Lower<'_> {
    /// Whether this lowering emits native SM 6.2 16-bit float ops (`half` / `i16`).
    pub(super) fn native_f16(&self) -> bool {
        super::super::native_fp16()
            && (super::super::shader_opt() & super::super::bitcode::opt::NATIVE_F16 != 0)
            && host_native16()
    }

    /// Removes and returns any cached low/high native `half` values for `v`.
    pub(super) fn remove_f16(&mut self, v: Value) -> (Option<V>, Option<V>) {
        (
            self.f16_vals.remove(&(v, false)),
            self.f16_vals.remove(&(v, true)),
        )
    }

    /// Restores cached low/high native `half` values for `v`.
    pub(super) fn restore_f16(&mut self, v: Value, saved: (Option<V>, Option<V>)) {
        if let Some(lo) = saved.0 {
            self.f16_vals.insert((v, false), lo);
        } else {
            self.f16_vals.remove(&(v, false));
        }
        if let Some(hi) = saved.1 {
            self.f16_vals.insert((v, true), hi);
        } else {
            self.f16_vals.remove(&(v, true));
        }
    }

    /// Extracts low or high 16 bits from an `i32` SSA value as a DXIL `half`.
    pub(super) fn half_from_i32(&mut self, mut x: V, high: bool) -> V {
        let c = self.cur;
        if high {
            let k16 = self.s.m.i32(16);
            x = self.s.m.bin(c, Bin::LShr, x, k16);
        }
        let i16t = self.s.m.int(16);
        let f16t = self.s.m.half();
        let i16v = self.s.m.cast(c, Cast::Trunc, x, i16t);
        self.s.m.cast(c, Cast::Bitcast, i16v, f16t)
    }

    /// Zero-extends a DXIL `half` into the low 16 bits of an `i32`.
    pub(super) fn half_to_i32_low(&mut self, h: V) -> V {
        let c = self.cur;
        let i16t = self.s.m.int(16);
        let i16v = self.s.m.cast(c, Cast::Bitcast, h, i16t);
        self.s.m.cast(c, Cast::ZExt, i16v, self.s.t.i32)
    }

    /// Converts an `f32` to native DXIL `half` via `FpTrunc`, preserving the sign
    /// and quieted top payload bits of NaN inputs to match RDNA2 and `f16_bits` (#3656).
    pub(super) fn native_f32_to_f16(&mut self, f: V) -> V {
        let c = self.cur;
        let f16t = self.s.m.half();
        let h = self.s.m.cast(c, Cast::FpTrunc, f, f16t);
        let x = self.as_int(f);
        let (k13, k16) = (self.s.m.i32(13), self.s.m.i32(16));
        let (sign_mask, abs_mask) = (self.s.m.i32(0x8000), self.s.m.i32(0x7FFF_FFFF));
        let (infinity, low10, quiet) = (
            self.s.m.i32(0x7F80_0000),
            self.s.m.i32(0x3FF),
            self.s.m.i32(0x7E00),
        );
        let t = self.s.m.bin(c, Bin::LShr, x, k16);
        let sign = self.s.m.bin(c, Bin::And, t, sign_mask);
        let a = self.s.m.bin(c, Bin::And, x, abs_mask);
        let is_nan = self.s.m.cmp(c, pred::IUGT, a, infinity);
        let payload = self.s.m.bin(c, Bin::LShr, a, k13);
        let payload = self.s.m.bin(c, Bin::And, payload, low10);
        let nan = self.s.m.bin(c, Bin::Or, payload, quiet);
        let nan = self.s.m.bin(c, Bin::Or, nan, sign);
        let hw = self.half_to_i32_low(h);
        let r = self.s.m.select(c, is_nan, nan, hw);
        self.half_from_i32(r, false)
    }

    /// Emits `dx.op.unary.f16` for native `half`.
    pub(super) fn unary_f16(&mut self, op: u32, h: V) -> V {
        let f16t = self.s.m.half();
        self.s.op(self.cur, "unary.f16", Attr::ReadNone, f16t, op, &[h])
    }

    /// Emits `dx.op.binary.f16` for native `half`.
    pub(super) fn binary_f16(&mut self, op: u32, a: V, b: V) -> V {
        let f16t = self.s.m.half();
        self.s.op(self.cur, "binary.f16", Attr::ReadNone, f16t, op, &[a, b])
    }

    /// Emits `dx.op.tertiary.f16` FMad (`46`) for native `half`.
    pub(super) fn fmad_f16(&mut self, a: V, b: V, c: V) -> V {
        let f16t = self.s.m.half();
        self.s
            .op(self.cur, "tertiary.f16", Attr::ReadNone, f16t, 46, &[a, b, c])
    }

    /// Native `half` maximum (`max`) or minimum preserving RDNA2 signed-zero ordering.
    pub(super) fn half_max_min(&mut self, max: bool, a: V, b: V) -> V {
        let c = self.cur;
        let r = self.binary_f16(if max { 35 } else { 36 }, a, b);
        if self.s.m.half_nonzero_k(a) || self.s.m.half_nonzero_k(b) {
            return r;
        }
        let i16t = self.s.m.int(16);
        let f16t = self.s.m.half();
        let ia = self.s.m.cast(c, Cast::Bitcast, a, i16t);
        let ib = self.s.m.cast(c, Cast::Bitcast, b, i16t);
        let either = self.s.m.bin(c, Bin::Or, ia, ib);
        let mag = self.s.m.i16(0x7FFF);
        let either = self.s.m.bin(c, Bin::And, either, mag);
        let zero = self.s.m.i16(0);
        let zeros = self.s.m.cmp(c, pred::EQ, either, zero);
        let op = if max { Bin::And } else { Bin::Or };
        let sign = self.s.m.bin(c, op, ia, ib);
        let signed = self.s.m.cast(c, Cast::Bitcast, sign, f16t);
        self.s.m.select(c, zeros, signed, r)
    }

    /// Whether a native 16-bit `half` value is NaN, tested in 16-bit integer
    /// arithmetic so drivers cannot fold `fcmp uno` under fast-math.
    pub(super) fn is_nan_f16(&mut self, h: V) -> V {
        let c = self.cur;
        let i16t = self.s.m.int(16);
        let bits = self.s.m.cast(c, Cast::Bitcast, h, i16t);
        let mask = self.s.m.i16(0x7FFF);
        let abs = self.s.m.bin(c, Bin::And, bits, mask);
        let inf = self.s.m.i16(0x7C00);
        self.s.m.cmp(c, pred::IUGT, abs, inf)
    }

    /// Decodes IEEE-754 binary16 bits into `f32` for constant ordering checks.
    pub(super) fn f16_bits_to_f32(bits: u16) -> f32 {
        let sign = u32::from(bits >> 15) << 31;
        let exp = (bits >> 10) & 0x1F;
        let mant = bits & 0x3FF;
        let f32_bits = match exp {
            0 if mant == 0 => sign,
            0 => {
                let mut m = u32::from(mant);
                let mut e = 127 - 14;
                while (m & 0x400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                sign | (e << 23) | ((m & 0x3FF) << 13)
            }
            0x1F => sign | (0xFF << 23) | (u32::from(mant) << 13),
            _ => sign | ((u32::from(exp) + 112) << 23) | (u32::from(mant) << 13),
        };
        f32::from_bits(f32_bits)
    }

    /// Native 16-bit `half` median of three (`v_med3_f16`, adapted from
    /// revictory `85eb295`). Uses `half_max_min` so signed-zero ordering stays
    /// exact even for `+0.0` bounds while nonzero constants emit bare `FMin`/`FMax`.
    pub(super) fn med3_f16(&mut self, a: V, b: V, third: V) -> V {
        let c = self.cur;
        if host_float_bits() & 4 != 0 {
            let k = [a, b, third].map(|x| self.s.m.half_k(x).map(Self::f16_bits_to_f32));
            let ordered = match k {
                [None, Some(x), Some(y)] => Some((a, b, third, x, y)),
                [Some(x), None, Some(y)] => Some((b, a, third, x, y)),
                [Some(x), Some(y), None] => Some((third, a, b, x, y)),
                _ => None,
            };
            if let Some((v, p, q, x, y)) = ordered
                && !x.is_nan()
                && !y.is_nan()
                && x != y
            {
                let (low, high) = if x < y { (p, q) } else { (q, p) };
                let t = self.half_max_min(true, v, low);
                return self.half_max_min(false, t, high);
            }
        }
        let lo = self.half_max_min(false, a, b);
        let hi = self.half_max_min(true, a, b);
        let t = self.half_max_min(false, hi, third);
        let median = self.half_max_min(true, lo, t);
        let least = self.half_max_min(false, lo, third);
        let nan_a = self.is_nan_f16(a);
        let nan_b = self.is_nan_f16(b);
        let nan_3 = self.is_nan_f16(third);
        let nan_ab = self.s.m.bin(c, Bin::Or, nan_a, nan_b);
        let nan = self.s.m.bin(c, Bin::Or, nan_ab, nan_3);
        self.s.m.select(c, nan, least, median)
    }

    /// Reads an operand as a native DXIL `half`, using `f16_vals` when safe and applying `abs`/`neg`.
    pub(super) fn half_f16_op(
        &mut self,
        inst: &Inst,
        op: &Operand,
        k: usize,
        high: bool,
        abs: bool,
        neg: bool,
    ) -> Result<V, Why> {
        let c = self.cur;
        if let Operand::Const(kc @ 240..=248) = *op {
            // An inline FP16 constant occupies the low word of its 32-bit source.
            let mut bits = if high { 0 } else { inline_f16(kc) as u16 };
            if abs {
                bits &= 0x7FFF;
            }
            if neg {
                bits ^= 0x8000;
            }
            return Ok(self.s.m.f16(bits));
        }
        let mut h = match self.src0 {
            Some(x) if k == 0 => self.half_from_i32(x, high),
            _ => {
                let reg_val = match *op {
                    Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
                    Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
                    _ => None,
                };
                if !self.free_on
                    && let Some(val) = reg_val
                    && let Some(&cached) = self.f16_vals.get(&(val, high))
                {
                    cached
                } else {
                    let raw = self.f16_operand(inst, op)?;
                    self.half_from_i32(raw, high)
                }
            }
        };
        if abs {
            h = self.unary_f16(6, h);
        }
        if neg {
            let nz = self.s.m.f16(0x8000);
            h = self.s.m.bin(c, Bin::Sub, nz, h);
        }
        Ok(h)
    }

    /// Source `k` of a 16-bit float instruction as a native `half` with `opsel`/`abs`/`neg`.
    pub(super) fn half_f16_src(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let mut high = v.opsel >> k & 1 != 0;
        if let Some(sd) = v.sdwa {
            match sd.src_sel.get(k).copied().unwrap_or(6) {
                4 | 6 => {}
                5 => high = true,
                _ => return Err("a byte select on a 16-bit operation"),
            }
        }
        self.half_f16_op(inst, &op, k, high, v.abs >> k & 1 != 0, v.neg >> k & 1 != 0)
    }

    /// Writes a native `half` result into `inst`'s destination half and caches `(new, half)` when unguarded.
    pub(super) fn write_half_native(&mut self, inst: &Inst, h: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a 16-bit result outside a VGPR");
        };
        let high = v.opsel >> 3 & 1 != 0;
        let x = self.half_to_i32_low(h);
        self.write_half(inst, x, guard)?;
        if guard.is_none()
            && !self.free_on
            && v.sdwa.is_none()
            && let Some(new) = inst.write(Reg::V(reg))
        {
            self.f16_vals.insert((new, high), h);
            if let Some(old) = inst.read(Reg::V(reg))
                && let Some(&other) = self.f16_vals.get(&(old, !high))
            {
                self.f16_vals.insert((new, !high), other);
            }
        }
        Ok(())
    }

    /// Lowers a VOP3P `v_pk_*_f16` instruction natively in DXIL `half`.
    pub(super) fn packed16_native(
        &mut self,
        inst: &Inst,
        op: &str,
        guard: Option<V>,
        n: usize,
    ) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let c = self.cur;
        let mut h_res = [self.s.m.f16(0); 2];
        let mut halves = Vec::with_capacity(2);
        for (idx, high) in [false, true].into_iter().enumerate() {
            let mut xs = Vec::with_capacity(n);
            for k in 0..n {
                let sop = *v.src.get(k).ok_or("a missing operand")?;
                let sel = if high { v.opsel_hi } else { v.opsel } >> k & 1 != 0;
                let neg = (if high { v.neg_hi } else { v.neg }) >> k & 1 != 0;
                xs.push(self.half_f16_op(inst, &sop, k, sel, false, neg)?);
            }
            let mut r = match op {
                "add_f16" => self.s.m.bin(c, Bin::Add, xs[0], xs[1]),
                "mul_f16" => self.s.m.bin(c, Bin::Mul, xs[0], xs[1]),
                "min_f16" => self.half_max_min(false, xs[0], xs[1]),
                "max_f16" => self.half_max_min(true, xs[0], xs[1]),
                _ => self.fmad_f16(xs[0], xs[1], xs[2]),
            };
            if v.clamp {
                r = self.unary_f16(7, r);
            }
            h_res[idx] = r;
            halves.push(self.half_to_i32_low(r));
        }
        let k16 = self.s.m.i32(16);
        let hi = self.s.m.bin(c, Bin::Shl, halves[1], k16);
        let r = self.s.m.bin(c, Bin::Or, halves[0], hi);
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a packed result outside a VGPR");
        };
        self.write(inst, Reg::V(reg), r, guard);
        if guard.is_none()
            && !self.free_on
            && v.sdwa.is_none()
            && let Some(new) = inst.write(Reg::V(reg))
        {
            self.f16_vals.insert((new, false), h_res[0]);
            self.f16_vals.insert((new, true), h_res[1]);
        }
        Ok(())
    }
}

#[cfg(test)]
fn with_native_fp16_switch<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            super::super::TEST_NATIVE_FP16.with(|c| c.set(self.0));
        }
    }
    let prev = super::super::TEST_NATIVE_FP16.with(|c| c.replace(Some(on)));
    let _guard = Reset(prev);
    f()
}

#[cfg(test)]
mod unit_tests {
    use super::super::with_host_native16;
    use super::with_native_fp16_switch;
    use crate::dxbc::{Container, FourCC};
    use crate::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};
    use crate::{io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;
    const S_SETREG_IMM32_MODE_R2: u32 = 0xBA80_0881;

    const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
        0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    const fn vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
        (op as u32 & 0x3F) << 25
            | (vdst as u32) << 17
            | (vsrc1 as u32) << 9
            | (src0 as u32 & 0x1FF)
    }

    const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
        [
            0x35 << 26 | (op as u32 & 0x3FF) << 16 | vdst as u32,
            (src0 as u32 & 0x1FF)
                | (src1 as u32 & 0x1FF) << 9
                | (src2 as u32 & 0x1FF) << 18,
        ]
    }

    const fn vop3p(
        op: u16,
        vdst: u8,
        src0: u16,
        src1: u16,
        src2: u16,
        opsel: u8,
        opsel_hi: u8,
    ) -> [u32; 2] {
        [
            0x33 << 26
                | (op as u32 & 0x7F) << 16
                | ((opsel_hi >> 2 & 1) as u32) << 14
                | ((opsel & 7) as u32) << 11
                | vdst as u32,
            ((opsel_hi & 3) as u32) << 27
                | (src0 as u32 & 0x1FF)
                | (src1 as u32 & 0x1FF) << 9
                | (src2 as u32 & 0x1FF) << 18,
        ]
    }

    const fn vgpr(n: u8) -> u16 {
        256 + n as u16
    }

    fn lower_cs_shader(body: &[u32]) -> super::super::super::shader::Shader {
        let mut words = Vec::new();
        for i in 0..4u8 {
            words.push(vop1(0x001, i + 1, u16::from(i)));
        }
        words.extend_from_slice(body);
        words.extend_from_slice(&[0xD834_0000, 0x0000_0000, S_ENDPGM]); // ds_write_b32 v0, v0; s_endpgm
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 12,
            layout: vec![RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 15,
                threads: [32, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource");
        let io = io::raise(&p, &native).expect("io");
        super::super::lower_shader(&super::super::Parts {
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
        .expect("lower_shader")
    }

    fn lower_cs_dxil(body: &[u32]) -> Vec<u8> {
        let mut words = Vec::new();
        for i in 0..4u8 {
            words.push(vop1(0x001, i + 1, u16::from(i)));
        }
        words.extend_from_slice(body);
        words.extend_from_slice(&[0xD834_0000, 0x0000_0000, S_ENDPGM]); // ds_write_b32 v0, v0; s_endpgm
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 12,
            layout: vec![RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 15,
                threads: [32, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource");
        let io = io::raise(&p, &native).expect("io");
        super::super::lower(&super::super::Parts {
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
        .expect("lower")
        .dxil
    }

    fn sfi0_flags(dxil: &[u8]) -> u64 {
        let parsed = Container::parse(dxil).expect("parse DXBC");
        let sfi0 = parsed.part(FourCC::SFI0).expect("SFI0 part");
        u64::from_le_bytes(sfi0.data.try_into().expect("SFI0 len"))
    }

    #[test]
    fn pr759_native_fp16_gating_sfi0_and_explicit_round16_fallback() {
        let mut scalar_and_packed = Vec::new();
        scalar_and_packed.push(vop2(0x32, 5, vgpr(1), 2)); // v_add_f16
        scalar_and_packed.extend_from_slice(&vop3(0x34b, 6, vgpr(5), vgpr(2), vgpr(3))); // v_fma_f16
        scalar_and_packed.extend_from_slice(&vop3p(0x00e, 7, vgpr(6), vgpr(3), vgpr(4), 0, 7)); // v_pk_fma_f16
        scalar_and_packed.extend_from_slice(&vop3p(0x021, 8, vgpr(7), vgpr(2), vgpr(3), 0, 3)); // v_fma_mixlo_f16
        scalar_and_packed.push(vop1(0x001, 9, vgpr(8))); // v_mov_b32 (propagates f16_vals)
        scalar_and_packed.extend_from_slice(&vop3(0x311, 0, vgpr(9), vgpr(5), 0)); // v_pack_b32_f16

        // 1) Switch OFF + host_native16 ON -> SFI0 0x4_0000 MUST remain 0.
        let off = with_native_fp16_switch(false, || with_host_native16(true, || lower_cs_dxil(&scalar_and_packed)));
        assert_eq!(sfi0_flags(&off) & 0x4_0000, 0, "LARP_NATIVE_FP16=0 must not set native 16-bit flag");

        // 2) Switch ON + host_native16 OFF -> SFI0 0x4_0000 MUST remain 0.
        let no_hw = with_native_fp16_switch(true, || with_host_native16(false, || lower_cs_dxil(&scalar_and_packed)));
        assert_eq!(sfi0_flags(&no_hw) & 0x4_0000, 0, "host_native16=false must not set native 16-bit flag");

        // 3) Switch ON + host_native16 ON -> emits native half and sets SFI0 0x4_0000.
        let on = with_native_fp16_switch(true, || with_host_native16(true, || lower_cs_dxil(&scalar_and_packed)));
        assert_ne!(sfi0_flags(&on) & 0x4_0000, 0, "LARP_NATIVE_FP16=1 + host_native16 must set SFI0 0x4_0000");

        // 4) Explicit RTZ (MODE=3) must fall back to software exact path and leave SFI0 0x4_0000 clear.
        let rtz_words = [
            S_SETREG_IMM32_MODE_R2,
            3,
            vop1(0x00a, 5, vgpr(1)),
            vop2(0x32, 6, vgpr(5), 2),
            vop3p(0x00f, 0, vgpr(6), vgpr(3), 0, 0, 3)[0],
            vop3p(0x00f, 0, vgpr(6), vgpr(3), 0, 0, 3)[1],
        ];
        let rtz = with_native_fp16_switch(true, || with_host_native16(true, || lower_cs_dxil(&rtz_words)));
        assert_eq!(sfi0_flags(&rtz) & 0x4_0000, 0, "explicit RTZ must fall back to exact software f16");

        // 5) Explicit RNE (MODE=0) on v_cvt_f16_f32 avoids FpTrunc and leaves SFI0 0x4_0000 clear.
        let rne_words = [S_SETREG_IMM32_MODE_R2, 0, vop1(0x00a, 0, vgpr(1))];
        let rne = with_native_fp16_switch(true, || with_host_native16(true, || lower_cs_dxil(&rne_words)));
        assert_eq!(sfi0_flags(&rne) & 0x4_0000, 0, "explicit RNE v_cvt_f16_f32 must avoid FpTrunc");

        // 6) #3656 hardening: v_mul_f16 with omod != 0 falls back to f32 path so omod scales before narrowing.
        // Target v0 because lower_cs_* exports v0 via ds_write_b32 v0, v0 (preventing DCE).
        let mul_omod_words = [
            vop3(0x135, 0, vgpr(1), vgpr(2), 0)[0],
            vop3(0x135, 0, vgpr(1), vgpr(2), 0)[1] | (3u32 << 27), // omod=3 (div:2)
        ];
        let mul_omod = with_native_fp16_switch(true, || with_host_native16(true, || lower_cs_dxil(&mul_omod_words)));
        assert_eq!(
            sfi0_flags(&mul_omod) & 0x4_0000,
            0,
            "v_mul_f16 with omod != 0 must fall back to f32 path (#3656)"
        );
        let mul_omod_sh = with_native_fp16_switch(true, || with_host_native16(true, || lower_cs_shader(&mul_omod_words)));
        assert!(
            mul_omod_sh.m.has_i32_const_operand(0x3F00_0000) || mul_omod_sh.m.has_f32_mul(),
            "v_mul_f16 omod fallback must remain live in lowered IR (not DCE'd)"
        );

        // 7) #3656 hardening: native FpTrunc on v_cvt_f16_f32 emits NaN quieting & sign preservation (0x7E00).
        let cvt_sh = with_native_fp16_switch(true, || with_host_native16(true, || lower_cs_shader(&[vop1(0x00a, 0, vgpr(1))])));
        assert!(
            cvt_sh.m.has_i32_const_operand(0x7E00),
            "native v_cvt_f16_f32 must preserve quieted NaN payload (0x7E00)"
        );
    }
}

#[cfg(all(test, windows))]
mod tests {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::core::Interface;

    use super::super::super::host::Host;
    use super::super::super::{HostShader, validator};
    use super::super::with_host_native16;
    use super::with_native_fp16_switch;
    use crate::dxbc::{Container, FourCC};
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;
    const S_SETREG_IMM32_MODE_R2: u32 = 0xBA80_0881;

    const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
        0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
    }

    const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
        [
            0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
            125 << 25,
        ]
    }

    const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
        0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    const fn vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
        (op as u32 & 0x3F) << 25
            | (vdst as u32) << 17
            | (vsrc1 as u32) << 9
            | (src0 as u32 & 0x1FF)
    }

    #[allow(clippy::too_many_arguments)]
    const fn vop3_mod(
        op: u16,
        vdst: u8,
        src0: u16,
        src1: u16,
        src2: u16,
        abs: u8,
        neg: u8,
        omod: u8,
        clamp: bool,
    ) -> [u32; 2] {
        [
            0x35 << 26
                | (op as u32 & 0x3FF) << 16
                | (clamp as u32) << 15
                | (abs as u32 & 7) << 8
                | vdst as u32,
            (neg as u32 & 7) << 29
                | (omod as u32 & 3) << 27
                | (src0 as u32 & 0x1FF)
                | (src1 as u32 & 0x1FF) << 9
                | (src2 as u32 & 0x1FF) << 18,
        ]
    }

    const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
        vop3_mod(op, vdst, src0, src1, src2, 0, 0, 0, false)
    }

    const fn vop3p(
        op: u16,
        vdst: u8,
        src0: u16,
        src1: u16,
        src2: u16,
        opsel: u8,
        opsel_hi: u8,
    ) -> [u32; 2] {
        [
            0x33 << 26
                | (op as u32 & 0x7F) << 16
                | ((opsel_hi >> 2 & 1) as u32) << 14
                | ((opsel & 7) as u32) << 11
                | vdst as u32,
            ((opsel_hi & 3) as u32) << 27
                | (src0 as u32 & 0x1FF)
                | (src1 as u32 & 0x1FF) << 9
                | (src2 as u32 & 0x1FF) << 18,
        ]
    }

    const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    const fn sgpr(n: u8) -> u16 {
        n as u16
    }

    const fn vgpr(n: u8) -> u16 {
        256 + n as u16
    }

    fn build_cs(body: &[u32]) -> HostShader {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        for i in 0..4u8 {
            words.push(vop1(0x001, i + 1, sgpr(i)));
        }
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 8, 0));
        words.push(S_ENDPGM);
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 12,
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
                rsrc2: 5 << 1,
                threads: [1, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))
            .expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        let l = super::super::lower(&super::super::Parts {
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
        let mut dxil = l.dxil;
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            v.validate(&mut dxil).expect("DXIL validation failed");
        }
        HostShader {
            stage: HwStage::Cs,
            dxil,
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
        }
    }

    fn build_cs_native16(on: bool, body: &[u32]) -> HostShader {
        with_native_fp16_switch(true, || with_host_native16(on, || build_cs(body)))
    }

    fn sfi0_flags(dxil: &[u8]) -> u64 {
        let parsed = Container::parse(dxil).expect("parse DXBC");
        let sfi0 = parsed.part(FourCC::SFI0).expect("SFI0 part");
        u64::from_le_bytes(sfi0.data.try_into().expect("SFI0 len"))
    }

    fn device(warp: bool) -> Result<Host, String> {
        let err = |e: windows::core::Error| e.message().to_string();
        // SAFETY: plain D3D12/DXGI calls with valid out pointers.
        unsafe {
            let factory: IDXGIFactory4 =
                CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(err)?;
            let mut device: Option<ID3D12Device> = None;
            if warp {
                let adapter: IDXGIAdapter = factory.EnumWarpAdapter().map_err(err)?;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
            } else {
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
                if let Some(made) = &device
                    && let Ok(adapter) =
                        factory.EnumAdapterByLuid::<IDXGIAdapter1>(made.GetAdapterLuid())
                    && let Ok(desc) = adapter.GetDesc1()
                    && (desc.Flags & 2 != 0 || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c))
                {
                    return Err("the default device is the software adapter".to_owned());
                }
            }
            let device = device.ok_or("no device")?;
            let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_SHADER_MODEL,
                    (&raw mut sm).cast(),
                    size_of_val(&sm) as u32,
                )
                .map_err(err)?;
            if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
                return Err(format!("SM {:#x} only", sm.HighestShaderModel.0));
            }
            let mut o4 = D3D12_FEATURE_DATA_D3D12_OPTIONS4::default();
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS4,
                    (&raw mut o4).cast(),
                    size_of_val(&o4) as u32,
                )
                .map_err(err)?;
            if !o4.Native16BitShaderOpsSupported.as_bool() {
                return Err("Native16BitShaderOpsSupported is false".to_owned());
            }
            Ok(Host { device })
        }
    }

    fn buffer(
        device: &ID3D12Device,
        bytes: u64,
        heap: D3D12_HEAP_TYPE,
        state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let props = D3D12_HEAP_PROPERTIES {
            Type: heap,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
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
        unsafe {
            device.CreateCommittedResource(
                &props,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                None,
                &mut r,
            )
        }
        .expect("CreateCommittedResource");
        r.expect("a buffer")
    }

    fn transition(
        r: &ID3D12Resource,
        from: D3D12_RESOURCE_STATES,
        to: D3D12_RESOURCE_STATES,
    ) -> D3D12_RESOURCE_BARRIER {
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

    fn run(host: &Host, shader: &HostShader, cases: &[[u32; 4]]) -> Result<Vec<u32>, String> {
        let (root, pso) = host.compute_pipeline(shader)?;
        let device = &host.device;
        let out_bytes = 4 * cases.len() as u64;
        // SAFETY: valid D3D12 calls; buffers live until the fence completes.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .map_err(|e| e.to_string())?;
            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .map_err(|e| e.to_string())?;
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .map_err(|e| e.to_string())?;
            let target = buffer(
                device,
                256,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            let back = buffer(
                device,
                out_bytes.max(256),
                D3D12_HEAP_TYPE_READBACK,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let zeros = buffer(
                device,
                256,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
            );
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
            device.CreateUnorderedAccessView(
                &target,
                None,
                Some(&uav),
                heap.GetCPUDescriptorHandleForHeapStart(),
            );
            let tables = buffer(
                device,
                256,
                D3D12_HEAP_TYPE_UPLOAD,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            let mut p = std::ptr::null_mut();
            tables.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, 256);
            tables.Unmap(0, None);
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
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
            for (k, &(slot, kind)) in views.iter().enumerate() {
                let param = 1 + k as u32;
                match kind {
                    0 => list.SetComputeRootConstantBufferView(param, zero_va),
                    1 if slot == super::super::super::SLOT_STRIDES => {
                        list.SetComputeRootShaderResourceView(param, tables.GetGPUVirtualAddress())
                    }
                    1 => list.SetComputeRootShaderResourceView(param, zero_va),
                    _ => list.SetComputeRootUnorderedAccessView(param, zero_va),
                }
            }
            let dwords = shader.user_data_dwords().max(1) as usize;
            for (i, case) in cases.iter().enumerate() {
                let mut ud = vec![0u32; dwords];
                for u in &shader.user_data {
                    ud[u.index as usize] = match (u.root, u.slot) {
                        (RootType::Constants, 0) => case[u.dword as usize],
                        (RootType::Table, 1) => 0,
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
            let fence: ID3D12Fence = device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .map_err(|e| e.to_string())?;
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
            let mut out_ptr = std::ptr::null_mut();
            back.Map(0, None, Some(&mut out_ptr))
                .map_err(|e| e.to_string())?;
            let out = std::slice::from_raw_parts(out_ptr.cast::<u32>(), cases.len()).to_vec();
            back.Unmap(0, None);
            Ok(out)
        }
    }

    fn run_cases(shader: &HostShader, cases: &[[u32; 4]], mut check: impl FnMut(&str, usize, u32)) {
        let _one = super::super::super::host::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut ran = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let host = match device(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("no SM 6.6 + native16 {label} device ({e}); skipped");
                    continue;
                }
            };
            let got = run(&host, shader, cases).unwrap_or_else(|e| panic!("{label}: {e}"));
            for (idx, &val) in got.iter().enumerate() {
                check(label, idx, val);
            }
            ran += 1;
        }
        assert!(ran > 0, "no SM 6.6 + native16 device");
    }

    #[test]
    fn scalar_native_f16_ops_and_signed_zero_validate_and_run() {
        let mut words = Vec::new();
        words.push(vop2(0x32, 5, vgpr(1), 2));
        words.push(vop2(0x35, 6, vgpr(5), 3));
        words.extend_from_slice(&vop3(0x34b, 7, vgpr(6), vgpr(2), vgpr(3)));
        words.extend_from_slice(&vop3(0x139, 8, vgpr(7), vgpr(1), 0));
        words.extend_from_slice(&vop3(0x13a, 9, vgpr(8), vgpr(4), 0));
        words.push(vop1(0x054, 10, vgpr(9)));
        words.push(vop1(0x055, 11, vgpr(10)));
        words.extend_from_slice(&vop3_mod(0x18a, 11, vgpr(4), 0, 0, 0, 0, 1, true));
        words.push(vop1(0x00b, 0, vgpr(11)));

        let chain = build_cs_native16(true, &words);
        assert_ne!(sfi0_flags(&chain.dxil) & 0x4_0000, 0);

        let mut math_words = Vec::new();
        math_words.push(vop2(0x32, 5, vgpr(1), 2));
        math_words.push(vop2(0x35, 6, vgpr(5), 3));
        math_words.extend_from_slice(&vop3(0x34b, 7, vgpr(6), vgpr(2), vgpr(3)));
        math_words.extend_from_slice(&vop3(0x139, 8, vgpr(7), vgpr(1), 0));
        math_words.extend_from_slice(&vop3(0x13a, 9, vgpr(8), vgpr(4), 0));
        math_words.push(vop1(0x054, 10, vgpr(9)));
        math_words.push(vop1(0x055, 11, vgpr(10)));
        math_words.push(vop1(0x00b, 0, vgpr(11)));
        let math = build_cs_native16(true, &math_words);
        assert_ne!(sfi0_flags(&math.dxil) & 0x4_0000, 0);
        run_cases(
            &math,
            &[[0x3c03, 0x4000, 0x3800, 0x4400]],
            |label, _, got| {
                let f = f32::from_bits(got);
                let want = (1.0f32 / (3.5f32 + 1.0f32 / 256.0f32)).sqrt();
                assert!((f - want).abs() < 2e-3, "{label}: scalar math chain gave {f}, want {want}");
            },
        );

        let mut cvt_words = Vec::new();
        cvt_words.extend_from_slice(&vop3_mod(0x18a, 5, vgpr(1), 0, 0, 0, 0, 1, true));
        cvt_words.push(vop1(0x00b, 0, vgpr(5)));
        let cvt = build_cs_native16(true, &cvt_words);
        assert_ne!(sfi0_flags(&cvt.dxil) & 0x4_0000, 0);
        run_cases(
            &cvt,
            &[
                [0.25f32.to_bits(), 0, 0, 0],
                [0.75f32.to_bits(), 0, 0, 0],
                [(-0.5f32).to_bits(), 0, 0, 0],
            ],
            |label, idx, got| {
                let want = [0.5f32, 1.0f32, 0.0f32][idx].to_bits();
                assert_eq!(got, want, "{label}: v_cvt_f16_f32 omod+clamp case {idx}");
            },
        );

        let max_z = build_cs_native16(true, &vop3(0x139, 0, vgpr(1), vgpr(2), 0));
        let min_z = build_cs_native16(true, &vop3(0x13a, 0, vgpr(1), vgpr(2), 0));
        run_cases(&max_z, &[[0x8000, 0x0000, 0, 0]], |label, _, got| {
            assert_eq!(got & 0xFFFF, 0x0000, "{label}: max(-0.0h, +0.0h) must be +0.0h");
        });
        run_cases(&min_z, &[[0x8000, 0x0000, 0, 0]], |label, _, got| {
            assert_eq!(got & 0xFFFF, 0x8000, "{label}: min(-0.0h, +0.0h) must be -0.0h");
        });
    }

    #[test]
    fn packed_native_f16_chain_validates_and_runs() {
        let mut words = Vec::new();
        words.extend_from_slice(&vop3(0x12f, 5, vgpr(1), vgpr(2), 0));
        words.extend_from_slice(&vop3p(0x00e, 6, vgpr(5), vgpr(3), vgpr(4), 0, 7));
        words.extend_from_slice(&vop3p(0x00f, 7, vgpr(6), vgpr(3), 0, 0, 3));
        words.extend_from_slice(&vop3(0x311, 0, vgpr(7), vgpr(5), 0));

        let sh = build_cs_native16(true, &words);
        assert_ne!(sfi0_flags(&sh.dxil) & 0x4_0000, 0);
        run_cases(
            &sh,
            &[[1.0f32.to_bits(), 2.0f32.to_bits(), 0x4200_4000, 0x3c00_3800]],
            |label, _, got| {
                assert_eq!(got, 0x3c00_4480, "{label}: packed native f16 chain");
            },
        );
    }

    #[test]
    fn fma_mix_cmp_mov_and_cndmask_native_f16_validate_and_run() {
        let mut words = Vec::new();
        words.extend_from_slice(&vop3p(0x021, 5, vgpr(1), vgpr(2), vgpr(3), 0, 3));
        words.extend_from_slice(&vop3p(0x022, 5, vgpr(1), vgpr(2), vgpr(3), 3, 3));
        words.push(vop1(0x001, 6, vgpr(5)));
        words.extend_from_slice(&vop3p_cmp_lt_f16(0x6A, vgpr(6), vgpr(6), 2));
        words.extend_from_slice(&vop3(0x101, 7, vgpr(5), vgpr(1), 0x6A));
        words.extend_from_slice(&vop3(0x0cd, 0x6A, vgpr(7), vgpr(7), 0));
        words.extend_from_slice(&vop3(0x101, 0, vgpr(7), vgpr(6), 0x6A));

        let sh = build_cs_native16(true, &words);
        assert_ne!(sfi0_flags(&sh.dxil) & 0x4_0000, 0);
        run_cases(
            &sh,
            &[[0x4000_3c00, 0x4200_4000, 0.5f32.to_bits(), 0]],
            |label, _, got| {
                assert_eq!(got, 0x4000_3c00, "{label}: mix + cmp + mov + cndmask");
            },
        );
    }

    const fn vop3p_cmp_lt_f16(sdst: u8, src0: u16, src1: u16, opsel: u8) -> [u32; 2] {
        [
            0x35 << 26 | 0x0c9 << 16 | ((opsel as u32 & 7) << 11) | sdst as u32,
            (src0 as u32 & 0x1FF) | (src1 as u32 & 0x1FF) << 9,
        ]
    }

    #[test]
    fn explicit_round16_rtz_and_rne_modes_fall_back_exact() {
        let rtz_words = [
            S_SETREG_IMM32_MODE_R2,
            3,
            vop1(0x00a, 5, vgpr(1)),
            vop2(0x32, 6, vgpr(5), 2),
            vop3p(0x00f, 0, vgpr(6), vgpr(3), 0, 0, 3)[0],
            vop3p(0x00f, 0, vgpr(6), vgpr(3), 0, 0, 3)[1],
        ];
        let rtz_sh = build_cs_native16(true, &rtz_words);
        assert_eq!(sfi0_flags(&rtz_sh.dxil) & 0x4_0000, 0);

        let rne_words = [S_SETREG_IMM32_MODE_R2, 0, vop1(0x00a, 0, vgpr(1))];
        let rne_sh = build_cs_native16(true, &rne_words);
        run_cases(
            &rne_sh,
            &[[0x3f7f_ffff, 0, 0, 0], [0x3c00_3000, 0, 0, 0]],
            |label, idx, got| {
                let want = [0x3c00, 0x2002][idx];
                assert_eq!(got & 0xFFFF, want, "{label}: explicit RNE cvt_f16_f32 case {idx}");
            },
        );
    }

    #[test]
    fn disabled_host_native16_emits_no_16bit_flag() {
        let words = [vop2(0x32, 5, vgpr(1), 2), vop1(0x00b, 0, vgpr(5))];
        let sh = build_cs_native16(false, &words);
        assert_eq!(sfi0_flags(&sh.dxil) & 0x4_0000, 0);
    }
}
