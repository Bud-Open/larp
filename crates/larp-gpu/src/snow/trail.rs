//! Real-time GPU snow depth & road/surface footprint + tire-rut trail ring buffer.
//!
//! Bound once per shader-visible view heap at fixed dynamic slot `dynamic_base + 2`
//! (`HEAP_VIEW_SLOT + 2u` in HLSL), right after `heap_view` (`+0`) and `loop_report` (`+1`).
//!
//! # GPU / CPU Synchronization
//! Uses an 8-slot lock-free ring (`36 KiB` total = 4 KiB control header + 8 × 4 KiB immutable
//! snapshot slots) inside one mapped buffer:
//! - Byte `0..8`: control header `[SNOW_RING_MAGIC ("SNO2"), active_slot (0..7)]`.
//! - Byte `(slot + 1) * 4096`: complete 4 KiB `"SNOW"` snapshot (`64 B` header + `120 × 32 B` stamps).
//!
//! On each update, the CPU writes into the next retired slot `(active + 1) & 7` (at least 7 updates
//! / frames old, safely past swapchain GPU frame latency), issues an `Ordering::Release` fence,
//! and atomically publishes the new `active_slot` dword so GPU shaders never observe torn headers
//! or half-written stamps. When snow mode is `Off`, no per-frame writes occur after the initial
//! zeroing of the ring buffer on first view-heap creation.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering, fence};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{host, name};
use crate::hostmem::Pool;

/// Fixed dynamic slot offset from `HostHeap::dynamic_base` (`+0` heap view, `+1` loop report,
/// `+2` snow parameters & trail ring buffer).
pub(crate) const SNOW_TRAIL_SLOT_OFFSET: u32 = 2;

/// Multi-slot ring control header magic (`"SNO2"` in ASCII).
pub(crate) const SNOW_RING_MAGIC: u32 = 0x534E_4F32;

/// Per-slot snapshot magic (`"SNOW"` in ASCII) checked by `4dbdfd3682bc9ad1.pixel.hlsl`
/// and `76cf21306691cd0c.pixel.hlsl`.
pub(crate) const SNOW_TRAIL_MAGIC: u32 = 0x534E_4F57;

/// Maximum active world-space footprint / tire-segment stamps held in each 4 KiB snapshot slot.
/// Layout: `64 B` header + `120 * 32 B = 3,840 B` stamps + `192 B` tail pad = `4,096 B`.
pub(crate) const SNOW_TRAIL_MAX_STAMPS: usize = 120;
pub(crate) const SNOW_SLOT_BYTES: u64 = 4096;
pub(crate) const SNOW_RING_SLOTS: usize = 8;
pub(crate) const SNOW_TRAIL_BYTES: u64 = SNOW_SLOT_BYTES * (1 + SNOW_RING_SLOTS as u64);
pub(crate) const SNOW_TRAIL_DWORDS: usize = (SNOW_SLOT_BYTES as usize) / 4;
/// Minimum completed-present frame distance before a ring slot may be overwritten.
const MIN_RETIRE_FRAMES: u64 = 4;

pub(crate) const STAMP_KIND_FOOT_LEFT: u32 = 1;
pub(crate) const STAMP_KIND_FOOT_RIGHT: u32 = 2;
pub(crate) const STAMP_KIND_TIRE_SEG: u32 = 3;

const FOOT_STEP_METERS: f32 = 0.24;
const FOOT_HALF_STANCE: f32 = 0.145;
const FOOT_HALF_WIDTH: f32 = 0.130;
const FOOT_Z_OFFSET: f32 = 0.94;
const FOOT_TELEPORT_SKIP: f32 = 6.0;

const VEH_SEG_METERS: f32 = 0.45;
const VEH_HALF_TRACK: f32 = 0.86;
const VEH_TIRE_HALF_WIDTH: f32 = 0.195;
const VEH_Z_OFFSET: f32 = 0.72;
const VEH_TELEPORT_SKIP: f32 = 10.0;
const BBOX_PAD_METERS: f32 = 1.85;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TrailStamp {
    /// Foot center `(x, y)` or tire segment start `(x, y)`.
    pub(crate) ax: f32,
    pub(crate) ay: f32,
    /// Foot forward unit vector `(fx, fy)` or tire segment end `(x, y)`.
    pub(crate) bx: f32,
    pub(crate) by: f32,
    /// Estimated ground elevation Z (prevents bridge/overpass bleed).
    pub(crate) ground_z: f32,
    /// Foot half-width or tire half-width in meters.
    pub(crate) radius: f32,
    /// Pressure weight in `[0.0, 1.0]`.
    pub(crate) strength: f32,
    /// `STAMP_KIND_*` (`1` = left foot, `2` = right foot, `3` = tire segment).
    pub(crate) kind: u32,
}

/// CPU-side snow depth & trail ring tracker.
#[derive(Clone, Debug)]
pub(crate) struct SnowTrailTracker {
    stamps: VecDeque<TrailStamp>,
    prev_ped: Option<(usize, f32, f32, f32)>,
    next_right_foot: bool,
    prev_veh: Option<(usize, f32, f32, f32, Option<((f32, f32), (f32, f32))>)>,
    seq: u32,
    dirty: bool,
    last_depth: f32,
    last_track_strength: f32,
    last_fall_intensity: f32,
    last_blizzard: f32,
    last_active: bool,
    last_actor_xyz: [f32; 3],
    last_actor_mode: u32,
    epoch: std::time::Instant,
    last_anim_flush: std::time::Instant,
}

impl Default for SnowTrailTracker {
    fn default() -> Self {
        let now = std::time::Instant::now();
        Self {
            stamps: VecDeque::with_capacity(SNOW_TRAIL_MAX_STAMPS),
            prev_ped: None,
            next_right_foot: false,
            prev_veh: None,
            seq: 0,
            dirty: false,
            last_depth: 0.0,
            last_track_strength: 0.0,
            last_fall_intensity: 0.0,
            last_blizzard: 0.0,
            last_active: false,
            last_actor_xyz: [0.0; 3],
            last_actor_mode: 0,
            epoch: now,
            last_anim_flush: now,
        }
    }
}

impl SnowTrailTracker {
    pub(crate) fn clear(&mut self) {
        let had_data = !self.stamps.is_empty() || self.prev_ped.is_some() || self.prev_veh.is_some();
        self.stamps.clear();
        self.prev_ped = None;
        self.prev_veh = None;
        if had_data {
            self.dirty = true;
        }
    }

    #[cfg(test)]
    pub(crate) fn stamp_count(&self) -> usize {
        self.stamps.len()
    }

    /// Marks the buffer dirty when snow enable / depth / track / fall / blizzard changes.
    pub(crate) fn set_params(
        &mut self,
        active: bool,
        snow_depth: f32,
        track_strength: f32,
        fall_intensity: f32,
        blizzard: f32,
    ) {
        if self.last_active != active
            || (self.last_depth - snow_depth).abs() > 1e-4
            || (self.last_track_strength - track_strength).abs() > 1e-4
            || (self.last_fall_intensity - fall_intensity).abs() > 1e-4
            || (self.last_blizzard - blizzard).abs() > 1e-4
        {
            self.last_active = active;
            self.last_depth = snow_depth;
            self.last_track_strength = track_strength;
            self.last_fall_intensity = fall_intensity;
            self.last_blizzard = blizzard;
            self.dirty = true;
        }
    }

    fn is_effect_running(&self) -> bool {
        self.last_active || self.last_fall_intensity > 0.01 || self.last_blizzard > 0.01
    }

    fn push_stamp(&mut self, stamp: TrailStamp) {
        if self.stamps.len() >= SNOW_TRAIL_MAX_STAMPS {
            self.stamps.pop_front();
        }
        self.stamps.push_back(stamp);
        self.dirty = true;
    }

    /// Records on-foot walking/running steps, alternating left and right boot stamps.
    /// Also seeds a standing boot-well immediately when snow starts or after teleporting.
    pub(crate) fn record_foot(&mut self, ped_id: usize, x: f32, y: f32, z: f32) {
        self.prev_veh = None;
        let Some((prev_id, px, py, _pz)) = self.prev_ped else {
            self.prev_ped = Some((ped_id, x, y, z));
            if self.stamps.is_empty() {
                let gz = z - FOOT_Z_OFFSET;
                self.push_stamp(TrailStamp {
                    ax: x - FOOT_HALF_STANCE,
                    ay: y,
                    bx: 0.0,
                    by: 1.0,
                    ground_z: gz,
                    radius: FOOT_HALF_WIDTH,
                    strength: 1.0,
                    kind: STAMP_KIND_FOOT_LEFT,
                });
                self.push_stamp(TrailStamp {
                    ax: x + FOOT_HALF_STANCE,
                    ay: y,
                    bx: 0.0,
                    by: 1.0,
                    ground_z: gz,
                    radius: FOOT_HALF_WIDTH,
                    strength: 1.0,
                    kind: STAMP_KIND_FOOT_RIGHT,
                });
            }
            return;
        };
        if prev_id != ped_id {
            self.prev_ped = Some((ped_id, x, y, z));
            return;
        }
        let dx = x - px;
        let dy = y - py;
        let dist = dx.hypot(dy);
        if dist > FOOT_TELEPORT_SKIP {
            self.prev_ped = Some((ped_id, x, y, z));
            return;
        }
        if dist < FOOT_STEP_METERS {
            return;
        }
        let inv = 1.0 / dist;
        let fx = dx * inv;
        let fy = dy * inv;
        // Right vector in Z-up XY plane (forward x up = (fy, -fx)).
        let rx = fy;
        let ry = -fx;
        let side = if self.next_right_foot { 1.0 } else { -1.0 };
        let kind = if self.next_right_foot { STAMP_KIND_FOOT_RIGHT } else { STAMP_KIND_FOOT_LEFT };
        self.next_right_foot = !self.next_right_foot;

        self.push_stamp(TrailStamp {
            ax: x + rx * (side * FOOT_HALF_STANCE),
            ay: y + ry * (side * FOOT_HALF_STANCE),
            bx: fx,
            by: fy,
            ground_z: z - FOOT_Z_OFFSET,
            radius: FOOT_HALF_WIDTH,
            strength: 1.0,
            kind,
        });
        self.prev_ped = Some((ped_id, x, y, z));
    }

    /// Records continuous dual left/right wheel track segments while driving a vehicle.
    pub(crate) fn record_vehicle(&mut self, veh_id: usize, x: f32, y: f32, z: f32) {
        self.prev_ped = None;
        let Some((prev_id, px, py, _pz, prev_wheels)) = self.prev_veh else {
            self.prev_veh = Some((veh_id, x, y, z, None));
            return;
        };
        if prev_id != veh_id {
            self.prev_veh = Some((veh_id, x, y, z, None));
            return;
        }
        let dx = x - px;
        let dy = y - py;
        let dist = dx.hypot(dy);
        if dist > VEH_TELEPORT_SKIP {
            self.prev_veh = Some((veh_id, x, y, z, None));
            return;
        }
        if dist < VEH_SEG_METERS {
            return;
        }
        let inv = 1.0 / dist;
        let fx = dx * inv;
        let fy = dy * inv;
        let rx = fy;
        let ry = -fx;

        let cur_l = (x - rx * VEH_HALF_TRACK, y - ry * VEH_HALF_TRACK);
        let cur_r = (x + rx * VEH_HALF_TRACK, y + ry * VEH_HALF_TRACK);
        let (start_l, start_r) = prev_wheels.unwrap_or((
            (px - rx * VEH_HALF_TRACK, py - ry * VEH_HALF_TRACK),
            (px + rx * VEH_HALF_TRACK, py + ry * VEH_HALF_TRACK),
        ));
        let gz = z - VEH_Z_OFFSET;

        self.push_stamp(TrailStamp {
            ax: start_l.0,
            ay: start_l.1,
            bx: cur_l.0,
            by: cur_l.1,
            ground_z: gz,
            radius: VEH_TIRE_HALF_WIDTH,
            strength: 1.0,
            kind: STAMP_KIND_TIRE_SEG,
        });
        self.push_stamp(TrailStamp {
            ax: start_r.0,
            ay: start_r.1,
            bx: cur_r.0,
            by: cur_r.1,
            ground_z: gz,
            radius: VEH_TIRE_HALF_WIDTH,
            strength: 1.0,
            kind: STAMP_KIND_TIRE_SEG,
        });
        self.prev_veh = Some((veh_id, x, y, z, Some((cur_l, cur_r))));
    }

    /// Packs the 4 KiB GPU payload if dirty (or active & player moved >= 5 cm) and publishes
    /// into the next retired slot of the 8-slot lock-free GPU ring.
    pub(crate) fn flush_if_dirty(&mut self, player_xyz: [f32; 3], actor_mode: u32) -> bool {
        if self.is_effect_running() {
            let moved2 = (player_xyz[0] - self.last_actor_xyz[0]).powi(2)
                + (player_xyz[1] - self.last_actor_xyz[1]).powi(2)
                + (player_xyz[2] - self.last_actor_xyz[2]).powi(2);
            if moved2 >= 0.0025 || actor_mode != self.last_actor_mode {
                self.last_actor_xyz = player_xyz;
                self.last_actor_mode = actor_mode;
                self.dirty = true;
            }
            if (self.last_fall_intensity > 0.01 || (self.last_active && self.last_blizzard > 0.01))
                && self.last_anim_flush.elapsed() >= std::time::Duration::from_millis(16)
            {
                self.last_anim_flush = std::time::Instant::now();
                self.dirty = true;
            }
        }
        if !self.dirty {
            return false;
        }
        let next_seq = self.seq.wrapping_add(1);
        let packed = self.pack_dwords(player_xyz, actor_mode);
        if !publish_dwords(&packed) {
            return false;
        }
        self.dirty = false;
        self.seq = next_seq;
        true
    }

    /// Packs the current parameters + active stamp ring into exact 1,024-dword (`4096 B`) format.
    pub(crate) fn pack_dwords(
        &self,
        player_xyz: [f32; 3],
        actor_mode: u32,
    ) -> [u32; SNOW_TRAIL_DWORDS] {
        let mut out = [0u32; SNOW_TRAIL_DWORDS];
        let trails_on = self.last_active && self.last_track_strength > 0.01;
        let count = if trails_on { self.stamps.len().min(SNOW_TRAIL_MAX_STAMPS) } else { 0 };

        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        if count > 0 {
            let fade_tail = if count >= SNOW_TRAIL_MAX_STAMPS { 16usize } else { 0usize };
            for (idx, s) in self.stamps.iter().take(count).enumerate() {
                let fade = if fade_tail > 0 && idx < fade_tail {
                    (idx as f32 + 1.0) / (fade_tail as f32)
                } else {
                    1.0
                };
                let eff_strength = (s.strength * fade).clamp(0.0, 1.0);
                min_x = min_x.min(s.ax);
                min_y = min_y.min(s.ay);
                max_x = max_x.max(s.ax);
                max_y = max_y.max(s.ay);
                if s.kind == STAMP_KIND_TIRE_SEG {
                    min_x = min_x.min(s.bx);
                    min_y = min_y.min(s.by);
                    max_x = max_x.max(s.bx);
                    max_y = max_y.max(s.by);
                }
                let base = 16 + idx * 8;
                out[base] = s.ax.to_bits();
                out[base + 1] = s.ay.to_bits();
                out[base + 2] = s.bx.to_bits();
                out[base + 3] = s.by.to_bits();
                out[base + 4] = s.ground_z.to_bits();
                out[base + 5] = s.radius.to_bits();
                out[base + 6] = eff_strength.to_bits();
                out[base + 7] = s.kind;
            }
            min_x -= BBOX_PAD_METERS;
            min_y -= BBOX_PAD_METERS;
            max_x += BBOX_PAD_METERS;
            max_y += BBOX_PAD_METERS;
        } else {
            min_x = 1.0e9;
            min_y = 1.0e9;
            max_x = -1.0e9;
            max_y = -1.0e9;
        }

        // Header dword[0..16] (64 bytes)
        out[0] = SNOW_TRAIL_MAGIC;
        out[1] = count as u32;
        out[2] = u32::from(trails_on);
        out[3] = self.last_fall_intensity.max(0.0).to_bits();
        out[4] = self.last_depth.to_bits();
        out[5] = if trails_on { self.last_track_strength } else { 0.0 }.to_bits();
        out[6] = self.last_blizzard.max(0.0).to_bits();
        out[7] = (self.epoch.elapsed().as_secs_f32() % 3600.0).to_bits();
        out[8] = min_x.to_bits();
        out[9] = min_y.to_bits();
        out[10] = max_x.to_bits();
        out[11] = max_y.to_bits();
        out[12] = player_xyz[0].to_bits();
        out[13] = player_xyz[1].to_bits();
        out[14] = player_xyz[2].to_bits();
        out[15] = actor_mode;
        out
    }
}

struct GpuBuf {
    buffer: ID3D12Resource,
    /// Permanently mapped CPU-writable upload/card address (`SNOW_TRAIL_BYTES` = 36 KiB).
    data: usize,
}

// SAFETY: D3D12 resources are free-threaded; `data` is a permanently mapped host pointer
// synchronized by `RING_STATE` on the CPU writer side and atomic slot switching for GPU readers.
unsafe impl Send for GpuBuf {}
unsafe impl Sync for GpuBuf {}

struct RingPublishState {
    latest: [u32; SNOW_TRAIL_DWORDS],
    active_slot: usize,
    slot_used_frame: [Option<u64>; SNOW_RING_SLOTS],
}

static GPU_BUF: OnceLock<Option<GpuBuf>> = OnceLock::new();
static RING_STATE: Mutex<RingPublishState> = Mutex::new(RingPublishState {
    latest: [0u32; SNOW_TRAIL_DWORDS],
    active_slot: 0,
    slot_used_frame: [None; SNOW_RING_SLOTS],
});

fn slot_byte_offset(slot: usize) -> usize {
    (slot % SNOW_RING_SLOTS + 1) * (SNOW_SLOT_BYTES as usize)
}

/// Writes `payload` into `base + slot_byte_offset(slot)`, drains x86 write-combining buffers
/// via `_mm_sfence` + release barrier, and atomically publishes control dword[1] (`active_slot`).
///
/// # Safety
/// `base` must point to at least `SNOW_TRAIL_BYTES` writable, 4-byte-aligned mapped bytes.
unsafe fn write_ring_slot(base: *mut u8, slot: usize, payload: &[u32; SNOW_TRAIL_DWORDS]) {
    let slot_idx = (slot % SNOW_RING_SLOTS) as u32;
    let dst = unsafe { base.add(slot_byte_offset(slot)) };
    unsafe {
        std::ptr::copy_nonoverlapping(
            payload.as_ptr().cast::<u8>(),
            dst,
            SNOW_SLOT_BYTES as usize,
        );
    }
    fence(Ordering::Release);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 `_mm_sfence` drains write-combined upload buffers before publishing `slot_idx`.
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
    let ctrl = base.cast::<AtomicU32>();
    // SAFETY: `base` is 4-byte aligned (D3D12 mapped buffer is >= 256-byte aligned) and >= 8 bytes.
    unsafe {
        (*ctrl).store(SNOW_RING_MAGIC, Ordering::Relaxed);
        (*ctrl.add(1)).store(slot_idx, Ordering::Release);
    }
}

fn ensure_gpu_buf() -> Option<&'static GpuBuf> {
    GPU_BUF
        .get_or_init(|| {
            let h = host()?;
            let made = h
                .card_mapped_buffer(Pool::Bind, SNOW_TRAIL_BYTES)
                .or_else(|| h.upload_buffer(Pool::Bind, SNOW_TRAIL_BYTES))?;
            let (buffer, data) = made;
            name(&buffer, || "snow trail ring".into());
            let mut state = RING_STATE.lock().unwrap_or_else(|e| e.into_inner());
            let cur_frame = crate::frame::current();
            let slot = state.active_slot;
            state.slot_used_frame[slot] = Some(cur_frame);
            // SAFETY: `data` is mapped for `SNOW_TRAIL_BYTES` bytes. Zeroing once guarantees
            // recycled slab memory never leaks stale magic bytes into unused ring slots.
            unsafe {
                std::ptr::write_bytes(data, 0, SNOW_TRAIL_BYTES as usize);
                write_ring_slot(data, slot, &state.latest);
            }
            Some(GpuBuf { buffer, data: data as usize })
        })
        .as_ref()
}

fn publish_dwords(dwords: &[u32; SNOW_TRAIL_DWORDS]) -> bool {
    let mut state = RING_STATE.lock().unwrap_or_else(|e| e.into_inner());
    state.latest = *dwords;
    let cur_frame = crate::frame::current();
    // Pick the next ring slot that is either unused or at least `MIN_RETIRE_FRAMES` old so
    // in-flight GPU draws never race a CPU overwrite of their active snapshot slot.
    let mut chosen = None;
    for step in 1..=SNOW_RING_SLOTS {
        let cand = (state.active_slot + step) % SNOW_RING_SLOTS;
        let retired = match state.slot_used_frame[cand] {
            None => true,
            Some(f) => cur_frame.saturating_sub(f) >= MIN_RETIRE_FRAMES,
        };
        if retired {
            chosen = Some(cand);
            break;
        }
    }
    let Some(next_slot) = chosen else {
        // All 8 slots were published within the last 3 frames (e.g. burst toggles in one frame);
        // keep `state.latest` queued and leave caller dirty so the next frame retries cleanly.
        return false;
    };
    state.active_slot = next_slot;
    state.slot_used_frame[next_slot] = Some(cur_frame);
    if let Some(gpu) = GPU_BUF.get().and_then(|o| o.as_ref()) {
        // SAFETY: `gpu.data` is permanently mapped for `SNOW_TRAIL_BYTES` bytes; `next_slot`
        // is retired past swapchain GPU frame latency and serialized by `RING_STATE`.
        unsafe {
            write_ring_slot(gpu.data as *mut u8, next_slot, &state.latest);
        }
    }
    true
}

/// Binds the 36 KiB read-only raw ring buffer SRV into `heap` at fixed slot `first_dynamic + 2`.
pub(crate) fn show(heap: &crate::descriptor::host::HostHeap, first_dynamic: u32) {
    let slot = first_dynamic + SNOW_TRAIL_SLOT_OFFSET;
    if let Some(gpu) = ensure_gpu_buf() {
        heap.raw_at(slot, &gpu.buffer, 0, SNOW_TRAIL_BYTES);
    } else {
        heap.null_raw_at(slot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foot_and_vehicle_trail_packing_bbox_and_teleport_guard() {
        let mut t = SnowTrailTracker::default();
        t.set_params(true, 1.5, 1.0, 0.75, 0.0);
        t.record_foot(1, 0.0, 0.0, 10.0);
        assert_eq!(t.stamp_count(), 2); // immediate standing stance boot-well
        t.record_foot(1, 0.15, 0.0, 10.0); // below 0.24m threshold
        assert_eq!(t.stamp_count(), 2);

        t.record_foot(1, 0.5, 0.0, 10.0); // left foot
        t.record_foot(1, 1.0, 0.0, 10.0); // right foot
        assert_eq!(t.stamp_count(), 4);

        // Teleport jump (> 6m) must reset anchor without emitting a bogus stamp
        t.record_foot(1, 100.0, 50.0, 10.0);
        assert_eq!(t.stamp_count(), 4);

        // Vehicle emits paired left + right continuous segments
        t.record_vehicle(42, 10.0, 20.0, 5.0);
        t.record_vehicle(42, 10.0, 21.0, 5.0);
        assert_eq!(t.stamp_count(), 6);

        let dwords = t.pack_dwords([10.0, 21.0, 5.0], 2);
        assert_eq!(dwords[0], SNOW_TRAIL_MAGIC);
        assert_eq!(dwords[1], 6);
        assert_eq!(dwords[2], 1);
        assert_eq!(dwords[15], 2);
        assert!((f32::from_bits(dwords[4]) - 1.5).abs() < 1e-5);
        assert!((f32::from_bits(dwords[5]) - 1.0).abs() < 1e-5);
        let min_x = f32::from_bits(dwords[8]);
        let max_x = f32::from_bits(dwords[10]);
        let max_y = f32::from_bits(dwords[11]);
        assert!(min_x < 0.0 && max_x > 11.5 && max_y > 21.5);

        // Turning trails off zeros count and collapses bbox to empty sentinel
        t.set_params(true, 0.4, 0.0, 1.85, 1.0);
        let dwords_off = t.pack_dwords([10.0, 21.0, 5.0], 0);
        assert_eq!(dwords_off[1], 0);
        assert_eq!(dwords_off[2], 0);
        assert!((f32::from_bits(dwords_off[3]) - 1.85).abs() < 1e-5);
        assert!((f32::from_bits(dwords_off[6]) - 1.0).abs() < 1e-5);
        assert!(f32::from_bits(dwords_off[8]) > f32::from_bits(dwords_off[10]));
    }

    #[test]
    fn off_state_does_not_flush_on_movement_or_repeated_clear() {
        let mut t = SnowTrailTracker::default();
        assert!(!t.flush_if_dirty([100.0, 200.0, 5.0], 1));
        t.clear();
        assert!(!t.flush_if_dirty([100.0, 200.0, 5.0], 1));

        t.set_params(true, 1.2, 1.0, 0.78, 0.0);
        assert!(t.flush_if_dirty([100.0, 200.0, 5.0], 1));
        // Turning back off flushes exactly once, then stays idle even if actor moves.
        t.set_params(false, 0.0, 0.0, 0.0, 0.0);
        assert!(t.flush_if_dirty([0.0, 0.0, 0.0], 0));
        assert!(!t.flush_if_dirty([500.0, 600.0, 10.0], 1));
    }

    #[test]
    fn ring_slot_publish_preserves_previous_slots_and_updates_control_header() {
        let mut backing = vec![0u32; (SNOW_TRAIL_BYTES as usize) / 4];
        let mut payload0 = [0u32; SNOW_TRAIL_DWORDS];
        payload0[0] = SNOW_TRAIL_MAGIC;
        payload0[1] = 3;
        let mut payload1 = [0u32; SNOW_TRAIL_DWORDS];
        payload1[0] = SNOW_TRAIL_MAGIC;
        payload1[1] = 7;

        // SAFETY: `backing` is 4-byte aligned and exactly `SNOW_TRAIL_BYTES` bytes long.
        unsafe {
            write_ring_slot(backing.as_mut_ptr().cast::<u8>(), 0, &payload0);
            write_ring_slot(backing.as_mut_ptr().cast::<u8>(), 1, &payload1);
        }
        assert_eq!(backing[0], SNOW_RING_MAGIC);
        assert_eq!(backing[1], 1);
        // Slot 0 remains intact while slot 1 holds the newly published snapshot.
        assert_eq!(backing[SNOW_TRAIL_DWORDS], SNOW_TRAIL_MAGIC);
        assert_eq!(backing[SNOW_TRAIL_DWORDS + 1], 3);
        assert_eq!(backing[SNOW_TRAIL_DWORDS * 2], SNOW_TRAIL_MAGIC);
        assert_eq!(backing[SNOW_TRAIL_DWORDS * 2 + 1], 7);
    }
}
