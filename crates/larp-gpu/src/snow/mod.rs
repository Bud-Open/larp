//! Standalone opt-in Snow, Ground Accumulation, Footprints & Blizzard controller
//! with a lightweight top-right interactive overlay panel (`F11`).
//!
//! Completely decoupled from any trainer UI or native-call bridge.
//!
//! # Experimental / Work-in-Progress Status
//! This snow and blizzard system is still **incomplete (WIP)**:
//! - Rigid paved roads currently receive deferred G-Buffer snow overlay + 24-step POM
//!   footprint/tire indentations via `shaders/snow-enhanced/4dbdfd3682bc9ad1.pixel.hlsl`
//!   and do **not** yet physically elevate road geometry to submerge character legs or
//!   vehicle tires (soft terrain such as sand/mud/dirt/grass uses native `CSnowTracks`
//!   3D vertex deformation).
//! - Built and tested **only on Linux** (Wayland / Proton + vkd3d-proton + NVIDIA RTX 5090).
//!   Native Windows and AMD GPUs are untested.
//!
//! # Safety & Controls
//! - Strictly gated by BOTH the retail title build hash (`RETAIL_BUILD_HASH`) AND per-subsystem
//!   AOB signature checks, with image-size bounds checks plus `VirtualQuery` / `Read/WriteProcessMemory`
//!   page guards.
//! - Zero title-memory writes while snow is off (default). Deferred `CFallenSnow` Pass 4 is not
//!   dispatched when off (`0.00 ms`); if the optional `76cf21306691cd0c` replacement is installed,
//!   it performs two dependent `Load4` ring-header reads and skips all snowfall shading when off.
//! - In-game panel (when `LARP_SNOW_HOTKEYS != 0`, default `1`):
//!   - `F11`: open / close the top-right Snow & Blizzard Panel
//!   - `Up / Down`: move row; `Left / Right` or `Enter`: adjust live; `Esc` / `F11`: close panel
//! - Startup env vars:
//!   - `LARP_SNOW_PRESET=off|light|medium|heavy|deep|blizzard|ground_only|fall_only`
//!   - `LARP_SNOW_TRACKS=off|light|standard|deep` (default `standard`)
//!   - `LARP_SNOW_HOTKEYS=1|0` (default `1`)

pub(crate) mod trail;

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::System::Diagnostics::Debug::{ReadProcessMemory, WriteProcessMemory};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
    PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
    PAGE_WRITECOPY, VirtualQuery,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use crate::overlay::{Band, Panel, Row, Span, Tone};

use self::trail::SnowTrailTracker;

/// Retail build blake3 hash that all RVAs and AOB signatures below target.
const RETAIL_BUILD_HASH: &str =
    "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

const USER_ADDR_MIN: usize = 0x0001_0000;
const USER_ADDR_MAX: usize = 0x0000_7FFF_FFFF_FFFF;

// ----------------------------------------------------------------------------
// Verified retail RVAs (all gated by RETAIL_BUILD_HASH + image bounds + AOBs)
// ----------------------------------------------------------------------------

const RVA_WEATHER_COUNT: usize = 0x0ab4_5e80;
const RVA_WEATHER_TYPES_PTR: usize = 0x0ab4_5eb8;
const WEATHER_TYPE_STRIDE: usize = 0x38;
const WEATHER_TYPE_NAME_HASH_OFF: usize = 0x00;
const WEATHER_COUNT_MAX: u32 = 512;
const RVA_WEATHER_PREV: usize = 0x0ab4_6190;
const RVA_WEATHER_NEXT: usize = 0x0ab4_6194;
const RVA_WEATHER_FORCE: usize = 0x0ab4_61cc;
const RVA_WEATHER_RAIN_OVR: usize = 0x0ab4_6410;
const RVA_WEATHER_OVERRIDE: usize = 0x0ab4_6418;
const RVA_WEATHER_FORCE_FLAG: usize = 0x0ab4_61ac;
const RVA_WEATHER_WETNESS_A: usize = 0x0ab4_6220;
const RVA_WEATHER_WETNESS_B: usize = 0x0ab4_622c;

const HURRICANE_WEATHER_HASH: u32 = 0x0365_3f47;

const RVA_RAIN_GLOBAL_OVR: usize = 0x09e6_ffd0;
const RVA_SNOW_EMITTER_OVR: usize = 0x09e6_ffd8;
const RVA_SNOW_OVR: usize = 0x0ab4_6408;

const RVA_FALLEN_SNOW_MGR: usize = 0x092e_32c8;
const RVA_WHITE_TEX2DARRAY: usize = 0x075e_ac58;
const FALLEN_SNOW_STRUCT_LEN: usize = 0x850;
const FALLEN_SNOW_SLICE_CAP_0: usize = 0x092;
const FALLEN_SNOW_SLICE_CAP_1: usize = 0x0a2;
const FALLEN_SNOW_SLICE_CAP_2: usize = 0x0b2;
const FALLEN_SNOW_RADIUS_CUR: usize = 0x124;
const FALLEN_SNOW_FALLBACK_ARR: usize = 0x158;
const FALLEN_SNOW_MODE: usize = 0x220;
const FALLEN_SNOW_ENABLED: usize = 0x228;
const FALLEN_SNOW_CB_2A8: usize = 0x2a8;
const FALLEN_SNOW_CB_2B0: usize = 0x2b0;
const FALLEN_SNOW_PASS4_FLAG: usize = 0x808;
const FALLEN_SNOW_TEMP_BYPASS: usize = 0x810;
const FALLEN_SNOW_DEBUG_WHITE: usize = 0x811;
const FALLEN_SNOW_SLICE0_RADIUS: f32 = 3840.0;

const RVA_SNOW_TRACKS_MGR: usize = 0x0918_84f8;
const SNOW_TRACKS_STRUCT_LEN: usize = 0x330;
const SNOW_TRACKS_MAT_PTR: usize = 0x0d8;
const SNOW_TRACKS_MAT_CNT: usize = 0x0e0;
const SNOW_TRACKS_PROF_OBJ: usize = 0x318;
const SNOW_TRACKS_PROF_STRIDE: usize = 0x90;
const SNOW_TRACKS_PROF_DEPTH_OFF: usize = 0x6c;
const SNOW_TRACKS_MAT_NATIVE_SNOW: u8 = 0xa0;

const RVA_LOCAL_PLAYER_PED: usize = 0x0ab5_6e38;
const RVA_PED_ECS_STRIDE: usize = 0x0abb_eecc;
const RVA_PED_ECS_IDX_TABLE: usize = 0x0abb_eed8;
const RVA_PED_ECS_STORE_TABLE: usize = 0x0abb_eee8;
const PED_ECS_ID_OFF: usize = 0x9c;
const PED_ECS_TAG_MASK: u32 = 0x003e_0000;
const PED_ECS_TAG_VALUE: u32 = 0x0006_0000;
const PED_ECS_SLOT_MASK: u32 = 0x0001_ffff;
const ENTITY_TYPE_OFF: usize = 0x30;
const ENTITY_TYPE_VEH: u8 = 2;
const ENTITY_POS_OFF: usize = 0x70;
const ENTITY_ALT_POS_PTR_OFF: usize = 0xf0;
const VEH_ECS_TAG_VALUE: u32 = 0x0004_0000;
const COMP_VEHICLE_ID: usize = 0x47;
const COMP_VEHICLE_FLAGS_OFF: usize = 0x10;
const COMP_VEHICLE_IN_FLAG: u8 = 0x20;
const COMP_VEHICLE_PTR_OFF: usize = 0x898;

const SECTOR_SIZE: f32 = 32.0;
const WORLD_XY_LIMIT: f32 = 50_000.0;
const WORLD_Z_MIN: f32 = -500.0;
const WORLD_Z_MAX: f32 = 10_000.0;

// ----------------------------------------------------------------------------
// Per-subsystem AOB signatures
// ----------------------------------------------------------------------------

struct AobSite {
    name: &'static str,
    rva: usize,
    bytes: &'static [u8],
}

const AOB_WEATHER_CNT: AobSite = AobSite {
    name: "WEATHER_CNT",
    rva: 0x0237_1e66,
    bytes: &[0x39, 0x0d, 0x14, 0x40, 0x7d, 0x08, 0x76, 0x4f],
};
const AOB_WEATHER_SET: AobSite = AobSite {
    name: "WEATHER_SET",
    rva: 0x0237_1e9b,
    bytes: &[
        0x89, 0x3d, 0xef, 0x42, 0x7d, 0x08, 0x89, 0x3d, 0xed, 0x42, 0x7d, 0x08, 0x89, 0x3d, 0x1f,
        0x43, 0x7d, 0x08, 0xe8, 0xfe, 0xef, 0xff, 0xff, 0x40, 0x80,
    ],
};
const AOB_WEATHER_TYPES_PTR: AobSite = AobSite {
    name: "WEATHER_TYPES_PTR",
    rva: 0x01cd_5238,
    bytes: &[
        0x8b, 0x15, 0x42, 0x0c, 0xe7, 0x08, 0xb8, 0xff, 0xff, 0xff, 0xff, 0x48, 0x85, 0xd2, 0x74,
        0x1b, 0x4c, 0x8b, 0x0d, 0x69, 0x0c, 0xe7, 0x08,
    ],
};
const AOB_RAIN_GLOBAL_OVR: AobSite = AobSite {
    name: "RAIN_GLOBAL_OVR",
    rva: 0x00e5_faeb,
    bytes: &[
        0xc5, 0xf8, 0x57, 0xc0, 0xc5, 0xf8, 0x2e, 0x05, 0xd9, 0x04, 0x01, 0x09, 0x0f, 0x83, 0x83,
        0xfe, 0xff, 0xff, 0xe9, 0x83, 0xfe, 0xff, 0xff, 0xb9, 0x4c, 0x54, 0xf8, 0x62,
    ],
};
const AOB_SNOW_EMITTER_OVR: AobSite = AobSite {
    name: "SNOW_EMITTER_OVR",
    rva: 0x00e5_f985,
    bytes: &[
        0xc5, 0xfa, 0x10, 0x05, 0x4b, 0x06, 0x01, 0x09, 0xc5, 0xfa, 0x10, 0x15, 0xbf, 0xa6, 0xce,
        0x09, 0xc5, 0xc0, 0x57, 0xff, 0xbb, 0xff, 0xff, 0xff, 0xff,
    ],
};
const AOB_SNOW_OVR: AobSite = AobSite {
    name: "SNOW_OVR",
    rva: 0x01f6_d020,
    bytes: &[
        0x48, 0x83, 0xec, 0x28, 0xc5, 0xfa, 0x10, 0x05, 0xdc, 0x93, 0xbd, 0x08, 0xc5, 0xf0, 0x57,
        0xc9, 0xc5, 0xf8, 0x2e, 0xc1, 0x73, 0x5e, 0x8b, 0x0d, 0x54, 0x91, 0xbd, 0x08,
    ],
};
const AOB_FALLEN_SNOW_MGR: AobSite = AobSite {
    name: "FALLEN_SNOW_MGR",
    rva: 0x00f6_c919,
    bytes: &[
        0x48, 0x8b, 0x0d, 0xa8, 0x69, 0x37, 0x08, 0xe8, 0x4b, 0x09, 0x00, 0x00, 0x48, 0x8b, 0x0d,
        0xa4, 0x62, 0x9b, 0x09, 0x48, 0x85, 0xc9, 0x74, 0x05,
    ],
};
const AOB_WHITE_TEX2DARRAY: AobSite = AobSite {
    name: "WHITE_TEX2DARRAY",
    rva: 0x05bf_eed5,
    bytes: &[
        0x48, 0x89, 0x05, 0x7c, 0xbd, 0x9e, 0x01, 0x41, 0xb6, 0x02, 0xbf, 0x0c, 0x00, 0x00, 0x00,
        0xb0, 0xff, 0xb2, 0x1c, 0x41, 0xb8, 0x01, 0x00, 0x00, 0x00,
    ],
};
const AOB_SNOW_TRACKS_MAT: AobSite = AobSite {
    name: "SNOW_TRACKS_MAT",
    rva: 0x006d_bad0,
    bytes: &[
        0x48, 0x8b, 0x05, 0x21, 0xca, 0xaa, 0x08, 0x44, 0x0f, 0xb7, 0x88, 0xe0, 0x00, 0x00, 0x00,
        0x48, 0x8b, 0x80, 0xd8, 0x00, 0x00, 0x00,
    ],
};
const AOB_SNOW_TRACKS_PROF: AobSite = AobSite {
    name: "SNOW_TRACKS_PROF",
    rva: 0x050e_d9d4,
    bytes: &[
        0x4c, 0x8b, 0xb3, 0x18, 0x03, 0x00, 0x00, 0x41, 0x0f, 0xb7, 0x4e, 0x08, 0x4d, 0x8b, 0x0e,
        0xba, 0x70, 0x08, 0x00, 0x00, 0x48, 0x39, 0xc8, 0x48,
    ],
};
const AOB_LOCAL_PED: AobSite = AobSite {
    name: "LOCAL_PED",
    rva: 0x0301_19e7,
    bytes: &[
        0x48, 0x8b, 0x35, 0x4a, 0x54, 0xb4, 0x07, 0x48, 0x85, 0xf6, 0x74, 0x0f, 0x8b, 0x8e, 0x9c,
        0x00, 0x00, 0x00,
    ],
};
const AOB_UNPACK_WORLD_POS: AobSite = AobSite {
    name: "UNPACK_WORLD_POS",
    rva: 0x04dc_3790,
    bytes: &[
        0xc5, 0xf9, 0x6f, 0x01, 0xc5, 0xf9, 0x69, 0xc8, 0xc5, 0xf1, 0x72, 0xe1, 0x10, 0xc5, 0xf8,
        0x5b, 0xc9, 0xc5, 0xf1, 0xc6, 0xc9, 0x03, 0xc4, 0xe2, 0x79, 0x98, 0x0d, 0xe1, 0x64, 0x39,
        0x01, 0xc5, 0xf8, 0x29, 0x0a, 0xc3,
    ],
};
const AOB_GET_CUR_VEH: AobSite = AobSite {
    name: "GET_CUR_VEH",
    rva: 0x04dd_7510,
    bytes: &[
        0x48, 0x83, 0xec, 0x28, 0xe8, 0x27, 0x00, 0x00, 0x00, 0x48, 0x85, 0xc0, 0x74, 0x0f, 0xf6,
        0x40, 0x10, 0x20, 0x74, 0x09, 0x48, 0x8b, 0x80, 0x98, 0x08, 0x00, 0x00,
    ],
};
const AOB_ECS_COMP_47: AobSite = AobSite {
    name: "ECS_COMP_47",
    rva: 0x04dd_7554,
    bytes: &[
        0x0f, 0xaf, 0x0d, 0x71, 0x79, 0xde, 0x05, 0x48, 0x8b, 0x05, 0x76, 0x79, 0xde, 0x05, 0x83,
        0xc1, 0x47, 0x0f, 0xb7, 0x04, 0x48, 0x48, 0x3d, 0xff,
    ],
};

// ----------------------------------------------------------------------------
// Presets & calibrated tiers
// ----------------------------------------------------------------------------

/// Falling snow tiers (`0 = off`, `1 = light`, `2 = medium`, `3 = heavy`, `4 = blizzard`).
/// Tuple: `(rain_global_ovr, snow_emitter_ovr, snow_ovr, shader_fall, is_blizzard, ui_label)`.
const SNOW_FALL_TIERS: [(f32, f32, f32, f32, bool, &str); 5] = [
    (-1.0, -1.0, -1.0, 0.00, false, "关 Off"),
    (0.00, -1.0, 0.35, 0.40, false, "小雪 Light"),
    (0.00, -1.0, 0.70, 0.78, false, "中雪 Medium"),
    (0.00, -1.0, 1.00, 1.25, false, "大雪 Heavy"),
    (0.00, -1.0, 1.00, 1.95, true, "暴风雪 Blizzard"),
];

/// Ground snow thickness tiers (`0 = off`, `1 = 5cm`, `2 = 12cm`, `3 = 22cm`, `4 = 50cm`).
/// Tuple: `(shader_depth, ui_label)`.
const SNOW_DEPTH_TIERS: [(f32, &str); 5] = [
    (0.0, "关 Off"),
    (0.50, "浅雪 5cm"),
    (1.20, "中雪 12cm"),
    (2.20, "厚雪 22cm"),
    (5.00, "暴雪 50cm"),
];

/// Road & surface POM footprint + tire-rut carving strength tiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackPreset {
    Off = 0,
    Light = 1,
    Standard = 2,
    Deep = 3,
}

impl TrackPreset {
    fn from_env(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "none" => Some(Self::Off),
            "light" | "shallow" | "1" => Some(Self::Light),
            "standard" | "std" | "normal" | "2" => Some(Self::Standard),
            "deep" | "heavy" | "3" => Some(Self::Deep),
            _ => None,
        }
    }

    fn step(self, dir: isize) -> Self {
        match ((self as isize) + dir).rem_euclid(4) {
            0 => Self::Off,
            1 => Self::Light,
            2 => Self::Standard,
            _ => Self::Deep,
        }
    }

    fn strength(self) -> f32 {
        match self {
            Self::Off => 0.0,
            Self::Light => 0.65,
            Self::Standard => 1.05,
            Self::Deep => 1.50,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Light => "light",
            Self::Standard => "standard",
            Self::Deep => "deep",
        }
    }

    fn ui_label(self) -> &'static str {
        match self {
            Self::Off => "关 Off",
            Self::Light => "浅压 Light",
            Self::Standard => "标准 Std",
            Self::Deep => "深压 Deep",
        }
    }
}

/// Top-level quick presets selectable via `LARP_SNOW_PRESET` or Row 0 in the `F11` panel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnowPreset {
    Off = 0,
    Light = 1,
    Medium = 2,
    Heavy = 3,
    Deep = 4,
    Blizzard = 5,
    GroundOnly = 6,
    FallOnly = 7,
}

const ALL_PRESETS: [SnowPreset; 8] = [
    SnowPreset::Off,
    SnowPreset::Light,
    SnowPreset::Medium,
    SnowPreset::Heavy,
    SnowPreset::Deep,
    SnowPreset::Blizzard,
    SnowPreset::GroundOnly,
    SnowPreset::FallOnly,
];

impl SnowPreset {
    fn from_env(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "off" | "0" | "none" => Some(Self::Off),
            "light" | "5cm" | "1" => Some(Self::Light),
            "medium" | "med" | "12cm" | "2" => Some(Self::Medium),
            "heavy" | "22cm" | "3" => Some(Self::Heavy),
            "deep" | "50cm" | "4" => Some(Self::Deep),
            "blizzard" | "storm" | "hurricane" | "5" => Some(Self::Blizzard),
            "ground_only" | "snow_only" | "ground" | "6" => Some(Self::GroundOnly),
            "fall_only" | "falling_only" | "7" => Some(Self::FallOnly),
            _ => None,
        }
    }

    fn from_tiers(fall_idx: usize, depth_idx: usize) -> Option<Self> {
        ALL_PRESETS.into_iter().find(|p| p.tiers() == (fall_idx, depth_idx))
    }

    fn step(self, dir: isize) -> Self {
        ALL_PRESETS[((self as isize) + dir).rem_euclid(ALL_PRESETS.len() as isize) as usize]
    }

    fn tiers(self) -> (usize, usize) {
        match self {
            Self::Off => (0, 0),
            Self::Light => (1, 1),
            Self::Medium => (2, 2),
            Self::Heavy => (3, 3),
            Self::Deep => (3, 4),
            Self::Blizzard => (4, 4),
            Self::GroundOnly => (0, 4),
            Self::FallOnly => (2, 0),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Light => "light (5cm)",
            Self::Medium => "medium (12cm)",
            Self::Heavy => "heavy (22cm)",
            Self::Deep => "deep (50cm)",
            Self::Blizzard => "blizzard (hurricane + 50cm)",
            Self::GroundOnly => "ground_only (50cm)",
            Self::FallOnly => "fall_only (medium)",
        }
    }

    fn ui_label(self) -> &'static str {
        match self {
            Self::Off => "关 Off",
            Self::Light => "小雪 + 5cm",
            Self::Medium => "中雪 + 12cm",
            Self::Heavy => "大雪 + 22cm",
            Self::Deep => "大雪 + 50cm",
            Self::Blizzard => "暴风雪 + 50cm",
            Self::GroundOnly => "仅积雪 50cm",
            Self::FallOnly => "仅飘雪 (中雪)",
        }
    }
}

/// Interactive rows in the `F11` top-right Snow & Blizzard Panel.
const PANEL_ROW_COUNT: usize = 5;
const ROW_PRESET: usize = 0;
const ROW_FALL: usize = 1;
const ROW_DEPTH: usize = 2;
const ROW_TRACKS: usize = 3;
const ROW_RESET: usize = 4;

/// Calibrated native `CSnowTracks` / `DeepSurface` 3D terrain vertex displacement parameters
/// for deformable soft materials (sand, mud, dirt, grass). Byte-exact restored on disable.
#[derive(Clone, Copy, Debug)]
struct Snow3dDeformTier {
    obj44: f32,
    stamp_28: f32,
    stamp_2c: f32,
    stamp_30: f32,
    stamp_34: f32,
    stamp_54: f32,
    stamp_60: f32,
    stamp_7c: f32,
    stamp_80: f32,
    gpu_64: f32,
    gpu_68: f32,
    gpu_6c: f32,
    gpu_70: f32,
    gpu_74: f32,
}

const SNOW_3D_DEFORM_PRESETS: [Snow3dDeformTier; 5] = [
    Snow3dDeformTier {
        obj44: 2.10, stamp_28: 1.0, stamp_2c: 2.0, stamp_30: 4.0, stamp_34: 1.0,
        stamp_54: 1.4, stamp_60: 0.5, stamp_7c: 0.75, stamp_80: 0.10,
        gpu_64: 0.45, gpu_68: 0.70, gpu_6c: 1.00, gpu_70: 0.00, gpu_74: 2.60,
    },
    Snow3dDeformTier {
        obj44: 2.10, stamp_28: 0.85, stamp_2c: 1.6, stamp_30: 3.2, stamp_34: 0.85,
        stamp_54: 1.1, stamp_60: 0.45, stamp_7c: 0.65, stamp_80: 0.10,
        gpu_64: 0.45, gpu_68: 0.70, gpu_6c: 0.75, gpu_70: 0.00, gpu_74: 2.60,
    },
    Snow3dDeformTier {
        obj44: 2.85, stamp_28: 1.45, stamp_2c: 2.8, stamp_30: 5.4, stamp_34: 1.40,
        stamp_54: 1.9, stamp_60: 0.80, stamp_7c: 1.05, stamp_80: 0.18,
        gpu_64: 0.75, gpu_68: 1.00, gpu_6c: 1.60, gpu_70: 0.06, gpu_74: 3.20,
    },
    Snow3dDeformTier {
        obj44: 3.80, stamp_28: 2.20, stamp_2c: 4.0, stamp_30: 7.5, stamp_34: 2.00,
        stamp_54: 2.6, stamp_60: 1.20, stamp_7c: 1.40, stamp_80: 0.28,
        gpu_64: 1.10, gpu_68: 1.30, gpu_6c: 2.40, gpu_70: 0.15, gpu_74: 3.80,
    },
    Snow3dDeformTier {
        obj44: 4.80, stamp_28: 3.20, stamp_2c: 6.0, stamp_30: 10.5, stamp_34: 2.80,
        stamp_54: 3.8, stamp_60: 1.80, stamp_7c: 1.80, stamp_80: 0.38,
        gpu_64: 1.60, gpu_68: 1.80, gpu_6c: 3.20, gpu_70: 0.25, gpu_74: 4.80,
    },
];

// ----------------------------------------------------------------------------
// Safe in-process memory access (`VirtualQuery` + `Read/WriteProcessMemory`)
// ----------------------------------------------------------------------------

fn is_valid_user_range(addr: usize, len: usize) -> bool {
    len > 0
        && addr >= USER_ADDR_MIN
        && addr.checked_add(len).is_some_and(|end| end <= USER_ADDR_MAX)
}

fn is_readable_protect(protect: u32) -> bool {
    if (protect & (PAGE_GUARD | PAGE_NOACCESS)) != 0 {
        return false;
    }
    matches!(
        protect & 0xff,
        PAGE_READONLY
            | PAGE_READWRITE
            | PAGE_WRITECOPY
            | PAGE_EXECUTE_READ
            | PAGE_EXECUTE_READWRITE
            | PAGE_EXECUTE_WRITECOPY
    )
}

fn is_writable_protect(protect: u32) -> bool {
    if (protect & (PAGE_GUARD | PAGE_NOACCESS)) != 0 {
        return false;
    }
    matches!(
        protect & 0xff,
        PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
    )
}

fn check_pages(addr: usize, len: usize, want_write: bool) -> bool {
    if !is_valid_user_range(addr, len) {
        return false;
    }
    let end = addr + len;
    let mut cur = addr;
    while cur < end {
        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: querying our own process virtual address space with a valid output struct.
        let queried = unsafe {
            VirtualQuery(
                cur as *const c_void,
                &mut mbi,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if queried == 0 || mbi.State != MEM_COMMIT || mbi.RegionSize == 0 {
            return false;
        }
        let ok = if want_write {
            is_writable_protect(mbi.Protect)
        } else {
            is_readable_protect(mbi.Protect)
        };
        if !ok {
            return false;
        }
        let region_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
        if region_end <= cur {
            return false;
        }
        cur = region_end;
    }
    true
}

fn safe_read_bytes(addr: usize, out: &mut [u8]) -> bool {
    if !check_pages(addr, out.len(), false) {
        return false;
    }
    let mut read = 0usize;
    // SAFETY: `check_pages` verified committed readable non-guard pages.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            addr as *const c_void,
            out.as_mut_ptr().cast(),
            out.len(),
            &mut read,
        )
    };
    ok != 0 && read == out.len()
}

fn safe_write_bytes(addr: usize, data: &[u8]) -> bool {
    if !check_pages(addr, data.len(), true) {
        return false;
    }
    let mut written = 0usize;
    // SAFETY: `check_pages` verified committed writable non-guard pages.
    let ok = unsafe {
        WriteProcessMemory(
            GetCurrentProcess(),
            addr as *mut c_void,
            data.as_ptr().cast(),
            data.len(),
            &mut written,
        )
    };
    ok != 0 && written == data.len()
}

fn read_u8(addr: usize) -> Option<u8> {
    let mut b = [0u8; 1];
    safe_read_bytes(addr, &mut b).then_some(b[0])
}
fn read_u16(addr: usize) -> Option<u16> {
    let mut b = [0u8; 2];
    safe_read_bytes(addr, &mut b).then(|| u16::from_le_bytes(b))
}
fn read_u32(addr: usize) -> Option<u32> {
    let mut b = [0u8; 4];
    safe_read_bytes(addr, &mut b).then(|| u32::from_le_bytes(b))
}
fn read_i32(addr: usize) -> Option<i32> {
    let mut b = [0u8; 4];
    safe_read_bytes(addr, &mut b).then(|| i32::from_le_bytes(b))
}
fn read_u64(addr: usize) -> Option<u64> {
    let mut b = [0u8; 8];
    safe_read_bytes(addr, &mut b).then(|| u64::from_le_bytes(b))
}
fn read_f32(addr: usize) -> Option<f32> {
    let mut b = [0u8; 4];
    safe_read_bytes(addr, &mut b).then(|| f32::from_le_bytes(b))
}
fn write_u8(addr: usize, v: u8) -> bool {
    safe_write_bytes(addr, &[v])
}
fn write_u16(addr: usize, v: u16) -> bool {
    safe_write_bytes(addr, &v.to_le_bytes())
}
fn write_u32(addr: usize, v: u32) -> bool {
    safe_write_bytes(addr, &v.to_le_bytes())
}
fn write_i32(addr: usize, v: i32) -> bool {
    safe_write_bytes(addr, &v.to_le_bytes())
}
fn write_u64(addr: usize, v: u64) -> bool {
    safe_write_bytes(addr, &v.to_le_bytes())
}
fn write_f32(addr: usize, v: f32) -> bool {
    safe_write_bytes(addr, &v.to_le_bytes())
}

/// Bounds-checked image RVA resolver: rejects any RVA extending past `image_size`.
fn image_rva(base: usize, image_size: usize, rva: usize, len: usize) -> Option<usize> {
    let end = rva.checked_add(len)?;
    if end > image_size {
        return None;
    }
    base.checked_add(rva)
}

fn verify_aob(base: usize, image_size: usize, site: &AobSite) -> bool {
    let Some(addr) = image_rva(base, image_size, site.rva, site.bytes.len()) else {
        return false;
    };
    let mut buf = vec![0u8; site.bytes.len()];
    if !safe_read_bytes(addr, &mut buf) {
        return false;
    }
    let matched = buf.as_slice() == site.bytes;
    if !matched {
        tracing::warn!(site = site.name, rva = format_args!("{:#x}", site.rva), "snow mod: AOB mismatch");
    }
    matched
}

// ----------------------------------------------------------------------------
// Player & vehicle world coordinate resolvers (for footprints & tire ruts)
// ----------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
struct WorldPos {
    x: f32,
    y: f32,
    z: f32,
}

impl WorldPos {
    fn is_valid(self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.z.is_finite()
            && self.x.abs() <= WORLD_XY_LIMIT
            && self.y.abs() <= WORLD_XY_LIMIT
            && (WORLD_Z_MIN..=WORLD_Z_MAX).contains(&self.z)
    }
}

fn unpack_sector_pos(raw: [u8; 16]) -> Option<WorldPos> {
    let local_x = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let local_y = f32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    let world_z = f32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    let packed_w = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
    if !local_x.is_finite()
        || !local_y.is_finite()
        || !world_z.is_finite()
        || local_x.abs() > 4096.0
        || local_y.abs() > 4096.0
    {
        return None;
    }
    let sector_x = (packed_w & 0xffff) as u16 as i16;
    let sector_y = (packed_w >> 16) as u16 as i16;
    let pos = WorldPos {
        x: f32::from(sector_x) * SECTOR_SIZE + local_x,
        y: f32::from(sector_y) * SECTOR_SIZE + local_y,
        z: world_z,
    };
    pos.is_valid().then_some(pos)
}

fn read_unpacked_vec3(addr: usize) -> Option<WorldPos> {
    let mut raw = [0u8; 12];
    if !safe_read_bytes(addr, &mut raw) {
        return None;
    }
    let pos = WorldPos {
        x: f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
        y: f32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
        z: f32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
    };
    pos.is_valid().then_some(pos)
}

fn read_entity_pos(entity: usize) -> Option<WorldPos> {
    if !is_valid_user_range(entity, ENTITY_ALT_POS_PTR_OFF + 8) {
        return None;
    }
    if let Some(alt_ptr) = read_u64(entity + ENTITY_ALT_POS_PTR_OFF).map(|p| p as usize)
        && is_valid_user_range(alt_ptr, 16)
        && read_u32(alt_ptr + 0x0c).is_some_and(|flag| flag != 0)
        && let Some(pos) = read_unpacked_vec3(alt_ptr)
    {
        return Some(pos);
    }
    let mut raw = [0u8; 16];
    safe_read_bytes(entity + ENTITY_POS_OFF, &mut raw).then(|| unpack_sector_pos(raw)).flatten()
}

fn resolve_local_ped_ecs_id(base: usize, image_size: usize) -> Option<(usize, u32)> {
    let ped = read_u64(image_rva(base, image_size, RVA_LOCAL_PLAYER_PED, 8)?)? as usize;
    if !is_valid_user_range(ped, 0x100) {
        return None;
    }
    let ecs_id = read_u32(ped.checked_add(PED_ECS_ID_OFF)?)?;
    if (ecs_id & PED_ECS_TAG_MASK) != PED_ECS_TAG_VALUE {
        return None;
    }
    Some((ped, ecs_id))
}

fn resolve_ped_ecs_component(
    base: usize,
    image_size: usize,
    ecs_id: u32,
    comp_id: usize,
) -> Option<usize> {
    let slot = (ecs_id & PED_ECS_SLOT_MASK) as usize;
    let stride = read_u32(image_rva(base, image_size, RVA_PED_ECS_STRIDE, 4)?)? as usize;
    if stride == 0 || comp_id >= stride {
        return None;
    }
    let idx_table = read_u64(image_rva(base, image_size, RVA_PED_ECS_IDX_TABLE, 8)?)? as usize;
    let idx_off = slot.checked_mul(stride)?.checked_add(comp_id)?.checked_mul(2)?;
    let comp_idx = read_u16(idx_table.checked_add(idx_off)?)?;
    if comp_idx == 0xffff {
        return None;
    }
    let store_table = read_u64(image_rva(base, image_size, RVA_PED_ECS_STORE_TABLE, 8)?)? as usize;
    let store_entry = store_table.checked_add(comp_id.checked_mul(0x10)?)?;
    let elem_base = read_u64(store_entry)? as usize;
    let elem_size = read_u64(store_entry.checked_add(8)?)? as usize;
    if elem_base < USER_ADDR_MIN || elem_size == 0 || elem_size > 0x0100_0000 {
        return None;
    }
    let comp = elem_base.checked_add((comp_idx as usize).checked_mul(elem_size)?)?;
    is_valid_user_range(comp, 0x40).then_some(comp)
}

fn resolve_current_vehicle(base: usize, image_size: usize, ped_ecs_id: u32) -> Option<(usize, u32)> {
    let comp = resolve_ped_ecs_component(base, image_size, ped_ecs_id, COMP_VEHICLE_ID)?;
    if !is_valid_user_range(comp, COMP_VEHICLE_PTR_OFF + 8) {
        return None;
    }
    let flags = read_u8(comp + COMP_VEHICLE_FLAGS_OFF)?;
    if (flags & COMP_VEHICLE_IN_FLAG) == 0 {
        return None;
    }
    let veh = read_u64(comp + COMP_VEHICLE_PTR_OFF)? as usize;
    if !is_valid_user_range(veh, ENTITY_ALT_POS_PTR_OFF + 8) {
        return None;
    }
    if read_u8(veh + ENTITY_TYPE_OFF) != Some(ENTITY_TYPE_VEH) {
        return None;
    }
    let veh_ecs_id = read_u32(veh + PED_ECS_ID_OFF)?;
    if (veh_ecs_id & PED_ECS_TAG_MASK) != VEH_ECS_TAG_VALUE {
        return None;
    }
    Some((veh, veh_ecs_id))
}

// ----------------------------------------------------------------------------
// Saved vanilla snapshots (byte-exact restore on disable)
// ----------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
struct VerifiedSubsystems {
    snow_falling: bool,
    rain_global_ovr: bool,
    snow_ground: bool,
    snow_tracks: bool,
    weather: bool,
    weather_types: bool,
    coords: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct SavedFallenSnow {
    mgr_ptr: usize,
    slice_cap_0: u16,
    slice_cap_1: u16,
    slice_cap_2: u16,
    radius_cur: f32,
    fallback_arr: u64,
    mode: u32,
    enabled: u8,
    cb_2b0: u64,
    pass4_flag: u8,
    temp_bypass: u8,
    debug_white: u8,
}

#[derive(Clone, Debug, PartialEq)]
struct SavedSnowTracks {
    mgr_ptr: usize,
    mat_ptr: usize,
    mat_cnt: usize,
    orig_mats: Vec<(usize, u8)>,
    prof_obj_ptr: Option<usize>,
    prof0_addr: Option<usize>,
    orig_prof0_bytes: [u8; SNOW_TRACKS_PROF_STRIDE],
    prof_obj_scale_addr: Option<usize>,
    orig_prof_obj_scale: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct SavedWeather {
    prev: u32,
    next: u32,
    force: i32,
    override_idx: i32,
    force_flag: u8,
    rain_ovr: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct SavedPrecipOverrides {
    rain_global_ovr: Option<f32>,
    weather_rain_ovr: Option<f32>,
    wetness_a: Option<f32>,
    wetness_b: Option<f32>,
    snow_emitter_ovr: f32,
    snow_ovr: f32,
}

// ----------------------------------------------------------------------------
// Standalone SnowController + F11 Interactive Panel
// ----------------------------------------------------------------------------

struct SnowController {
    image: Option<(usize, usize)>,
    verified: VerifiedSubsystems,
    fall_idx: usize,
    depth_idx: usize,
    tracks: TrackPreset,
    hotkeys_enabled: bool,
    panel_open: bool,
    selected_row: usize,
    prev_keys: u8,
    swallow_until_release: u8,
    was_focused: bool,
    last_retry: Instant,
    applied_once: bool,
    restore_pending: bool,
    last_status: String,
    saved_fallen_snow: Option<SavedFallenSnow>,
    saved_snow_tracks: Option<SavedSnowTracks>,
    saved_blizzard_weather: Option<SavedWeather>,
    saved_precip: Option<SavedPrecipOverrides>,
    trail: SnowTrailTracker,
}

impl SnowController {
    fn from_env() -> Self {
        let preset = std::env::var("LARP_SNOW_PRESET")
            .ok()
            .and_then(|v| SnowPreset::from_env(&v))
            .unwrap_or(SnowPreset::Off);
        let (fall_idx, depth_idx) = preset.tiers();
        let tracks = std::env::var("LARP_SNOW_TRACKS")
            .ok()
            .and_then(|v| TrackPreset::from_env(&v))
            .unwrap_or(TrackPreset::Standard);
        let hotkeys_enabled = std::env::var("LARP_SNOW_HOTKEYS")
            .ok()
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
            .unwrap_or(true);
        let now = Instant::now();
        Self {
            image: None,
            verified: VerifiedSubsystems::default(),
            fall_idx,
            depth_idx,
            tracks,
            hotkeys_enabled,
            panel_open: false,
            selected_row: ROW_PRESET,
            prev_keys: 0,
            swallow_until_release: 0,
            was_focused: false,
            last_retry: now - Duration::from_secs(1),
            applied_once: false,
            restore_pending: false,
            last_status: "已关闭 · 原版状态 (Off)".to_owned(),
            saved_fallen_snow: None,
            saved_snow_tracks: None,
            saved_blizzard_weather: None,
            saved_precip: None,
            trail: SnowTrailTracker::default(),
        }
    }

    fn is_off(&self) -> bool {
        self.fall_idx == 0 && self.depth_idx == 0
    }

    fn current_preset(&self) -> Option<SnowPreset> {
        SnowPreset::from_tiers(self.fall_idx, self.depth_idx)
    }

    fn set_preset(&mut self, preset: SnowPreset) {
        let (f, d) = preset.tiers();
        self.fall_idx = f;
        self.depth_idx = d;
    }

    fn summary_label(&self) -> String {
        if let Some(p) = self.current_preset() {
            p.name().to_owned()
        } else {
            format!("custom(fall={}, depth={})", self.fall_idx, self.depth_idx)
        }
    }

    fn rva(&self, rva: usize, len: usize) -> Option<usize> {
        let (base, size) = self.image?;
        image_rva(base, size, rva, len)
    }

    fn read_img_u8(&self, rva: usize) -> Option<u8> {
        read_u8(self.rva(rva, 1)?)
    }
    fn read_img_u32(&self, rva: usize) -> Option<u32> {
        read_u32(self.rva(rva, 4)?)
    }
    fn read_img_i32(&self, rva: usize) -> Option<i32> {
        read_i32(self.rva(rva, 4)?)
    }
    fn read_img_u64(&self, rva: usize) -> Option<u64> {
        read_u64(self.rva(rva, 8)?)
    }
    fn read_img_f32(&self, rva: usize) -> Option<f32> {
        read_f32(self.rva(rva, 4)?)
    }
    fn write_img_u8(&self, rva: usize, v: u8) -> bool {
        self.rva(rva, 1).is_some_and(|a| write_u8(a, v))
    }
    fn write_img_u32(&self, rva: usize, v: u32) -> bool {
        self.rva(rva, 4).is_some_and(|a| write_u32(a, v))
    }
    fn write_img_i32(&self, rva: usize, v: i32) -> bool {
        self.rva(rva, 4).is_some_and(|a| write_i32(a, v))
    }
    fn write_img_f32(&self, rva: usize, v: f32) -> bool {
        self.rva(rva, 4).is_some_and(|a| write_f32(a, v))
    }

    fn register_title(&mut self, base: usize, image_size: usize, build_hash: &str) -> bool {
        if build_hash != RETAIL_BUILD_HASH {
            tracing::info!(
                build_hash,
                "snow mod: disabled (build hash does not match supported retail title)"
            );
            return false;
        }
        let v = |site: &AobSite| verify_aob(base, image_size, site);
        self.verified = VerifiedSubsystems {
            snow_falling: v(&AOB_SNOW_EMITTER_OVR) && v(&AOB_SNOW_OVR),
            rain_global_ovr: v(&AOB_RAIN_GLOBAL_OVR),
            snow_ground: v(&AOB_FALLEN_SNOW_MGR) && v(&AOB_WHITE_TEX2DARRAY),
            snow_tracks: v(&AOB_SNOW_TRACKS_MAT) && v(&AOB_SNOW_TRACKS_PROF),
            weather: v(&AOB_WEATHER_CNT) && v(&AOB_WEATHER_SET),
            weather_types: v(&AOB_WEATHER_TYPES_PTR),
            coords: v(&AOB_LOCAL_PED)
                && v(&AOB_UNPACK_WORLD_POS)
                && v(&AOB_GET_CUR_VEH)
                && v(&AOB_ECS_COMP_47),
        };
        self.image = Some((base, image_size));
        tracing::info!(
            preset = self.summary_label(),
            tracks = self.tracks.name(),
            hotkeys = self.hotkeys_enabled,
            falling = self.verified.snow_falling,
            ground = self.verified.snow_ground,
            deform = self.verified.snow_tracks,
            weather = self.verified.weather,
            coords = self.verified.coords,
            "snow mod: armed (experimental/WIP; press F11 for Snow & Blizzard panel)"
        );
        self.update_fast_gate();
        true
    }

    fn update_fast_gate(&self) {
        let need_tick = self.image.is_some() && (!self.is_off() || self.restore_pending);
        SNOW_TICK_ACTIVE.store(need_tick, Ordering::Relaxed);
    }

    /// Builds the sleek top-right Snow & Blizzard interactive `overlay::Panel`.
    fn build_panel(&self) -> Panel {
        const COLS: u16 = 46;
        let row_line = |idx: usize, label: &str, value: String, active_tone: Tone| -> Row {
            let selected = self.selected_row == idx;
            let prefix = if selected { "> " } else { "  " };
            let left = format!("{prefix}{label}");
            let val_w = larp_core::i18n::display_width(&value) as u16;
            let val_col = COLS.saturating_sub(val_w);
            Row {
                band: if selected { Band::Selected } else { Band::Plain },
                spans: vec![
                    Span {
                        column: 0,
                        text: left,
                        tone: if selected { Tone::Heading } else { Tone::Text },
                    },
                    Span {
                        column: val_col,
                        text: value,
                        tone: if selected { Tone::Value } else { active_tone },
                    },
                ],
            }
        };

        let preset_text = match self.current_preset() {
            Some(p) => format!("< {} >", p.ui_label()),
            None => "< 自定义 Custom >".to_owned(),
        };
        let fall_text = format!("< {} >", SNOW_FALL_TIERS[self.fall_idx].5);
        let depth_text = format!("< {} >", SNOW_DEPTH_TIERS[self.depth_idx].1);
        let track_text = format!("< {} >", self.tracks.ui_label());
        let reset_text = "[ Enter 执行 ]".to_owned();

        let status_tone = if self.is_off() { Tone::Dim } else { Tone::Now };
        let rows = vec![
            Row {
                band: Band::Title,
                spans: vec![
                    Span {
                        column: 0,
                        text: "降雪与暴风雪  Snow & Blizzard".to_owned(),
                        tone: Tone::Heading,
                    },
                    Span {
                        column: COLS.saturating_sub(11),
                        text: "[实验未完善]".to_owned(),
                        tone: Tone::Later,
                    },
                ],
            },
            row_line(
                ROW_PRESET,
                "快捷预设 Preset",
                preset_text,
                if self.is_off() { Tone::Dim } else { Tone::Now },
            ),
            row_line(
                ROW_FALL,
                "空中飘雪 Snowfall",
                fall_text,
                if self.fall_idx > 0 { Tone::Value } else { Tone::Dim },
            ),
            row_line(
                ROW_DEPTH,
                "地面积雪 Depth",
                depth_text,
                if self.depth_idx > 0 { Tone::Value } else { Tone::Dim },
            ),
            row_line(
                ROW_TRACKS,
                "脚印车辙 Tracks",
                track_text,
                if self.tracks != TrackPreset::Off { Tone::Value } else { Tone::Dim },
            ),
            row_line(ROW_RESET, "一键关闭还原 Reset Off", reset_text, Tone::Text),
            Row { band: Band::Rule, spans: vec![] },
            Row {
                band: Band::Plain,
                spans: vec![Span {
                    column: 0,
                    text: format!("状态: {}", self.last_status),
                    tone: status_tone,
                }],
            },
            Row {
                band: Band::Plain,
                spans: vec![Span {
                    column: 0,
                    text: "↑↓选行  ←→调节  Enter确认  F11/Esc收起".to_owned(),
                    tone: Tone::Dim,
                }],
            },
        ];

        Panel { columns: COLS, rows }.fit(COLS)
    }

    fn refresh_panel(&self) {
        if self.panel_open {
            crate::overlay::show_top_right(self.build_panel());
        } else {
            crate::overlay::hide_top_right();
        }
    }

    /// Processes edge-triggered panel keys fed from `gameinput.rs`.
    /// Returns `true` while panel navigation keys should be swallowed from the title
    /// (including still-held closing keys until released).
    #[allow(clippy::too_many_arguments)]
    fn handle_keys(
        &mut self,
        focused: bool,
        menu_blocked: bool,
        f11: bool,
        up: bool,
        down: bool,
        left: bool,
        right: bool,
        enter: bool,
        esc: bool,
    ) -> bool {
        if !self.hotkeys_enabled || self.image.is_none() {
            return false;
        }
        let mask: u8 = (u8::from(f11))
            | (u8::from(up) << 1)
            | (u8::from(down) << 2)
            | (u8::from(left) << 3)
            | (u8::from(right) << 4)
            | (u8::from(enter) << 5)
            | (u8::from(esc) << 6);

        if !focused {
            self.was_focused = false;
            self.prev_keys = u8::MAX;
            self.swallow_until_release = 0;
            return self.panel_open;
        }
        if !self.was_focused {
            // First focused poll after focus gain: sync held keys without synthesizing rising edges.
            self.was_focused = true;
            self.prev_keys = mask;
            self.swallow_until_release &= mask;
            return self.panel_open || self.swallow_until_release != 0;
        }

        // Clear released keys from the post-close swallow latch.
        self.swallow_until_release &= mask;

        if menu_blocked {
            if self.panel_open {
                self.panel_open = false;
                self.refresh_panel();
            }
            self.prev_keys = mask;
            return false;
        }

        let rising = mask & !self.prev_keys;
        self.prev_keys = mask;

        if (rising & 1) != 0 {
            if self.panel_open {
                self.panel_open = false;
                // Swallow any nav keys still held when closing via F11 until they release.
                self.swallow_until_release |= mask & !1;
                self.refresh_panel();
                return self.swallow_until_release != 0;
            }
            self.panel_open = true;
            self.refresh_panel();
            return true;
        }
        if !self.panel_open {
            return self.swallow_until_release != 0;
        }

        let mut changed_ui = false;
        let mut need_apply = false;
        let mut tracks_changed = false;

        if (rising & (1 << 6)) != 0 {
            // Esc closes panel cleanly and keeps swallowing Esc/nav keys until released!
            self.panel_open = false;
            self.swallow_until_release |= mask & !1;
            self.refresh_panel();
            return true;
        }
        if (rising & (1 << 1)) != 0 {
            self.selected_row = (self.selected_row + PANEL_ROW_COUNT - 1) % PANEL_ROW_COUNT;
            changed_ui = true;
        }
        if (rising & (1 << 2)) != 0 {
            self.selected_row = (self.selected_row + 1) % PANEL_ROW_COUNT;
            changed_ui = true;
        }

        let step_dir: isize = if (rising & (1 << 3)) != 0 {
            -1
        } else if (rising & (1 << 4)) != 0 || ((rising & (1 << 5)) != 0 && self.selected_row != ROW_RESET)
        {
            1
        } else {
            0
        };

        if step_dir != 0 {
            match self.selected_row {
                ROW_PRESET => {
                    let cur = self.current_preset().unwrap_or(SnowPreset::Off);
                    self.set_preset(cur.step(step_dir));
                    need_apply = true;
                    changed_ui = true;
                }
                ROW_FALL => {
                    let n = SNOW_FALL_TIERS.len() as isize;
                    self.fall_idx = ((self.fall_idx as isize) + step_dir).rem_euclid(n) as usize;
                    need_apply = true;
                    changed_ui = true;
                }
                ROW_DEPTH => {
                    let n = SNOW_DEPTH_TIERS.len() as isize;
                    self.depth_idx = ((self.depth_idx as isize) + step_dir).rem_euclid(n) as usize;
                    need_apply = true;
                    changed_ui = true;
                }
                ROW_TRACKS => {
                    self.tracks = self.tracks.step(step_dir);
                    tracks_changed = true;
                    changed_ui = true;
                }
                _ => {}
            }
        } else if (rising & (1 << 5)) != 0 && self.selected_row == ROW_RESET {
            if !self.is_off() || self.restore_pending {
                self.fall_idx = 0;
                self.depth_idx = 0;
                need_apply = true;
                changed_ui = true;
            }
        }

        if need_apply {
            let _ = self.apply(true);
        } else if tracks_changed {
            if !self.is_off() {
                self.sync_trail_params();
            }
            tracing::info!(tracks = self.tracks.name(), "snow mod: track strength changed");
        }
        if changed_ui {
            self.refresh_panel();
        }
        true
    }

    /// Resolves the live Hurricane weather index strictly by matching `HURRICANE_WEATHER_HASH`
    /// in the live `CWeatherType` table (never falls back to an unverified slot index).
    fn resolve_hurricane_idx(&self) -> Option<u32> {
        if !self.verified.weather_types {
            return None;
        }
        let count = self.read_img_u32(RVA_WEATHER_COUNT)?;
        if !(1..=WEATHER_COUNT_MAX).contains(&count) {
            return None;
        }
        let types_ptr = self.read_img_u64(RVA_WEATHER_TYPES_PTR)? as usize;
        let table_bytes = (count as usize).checked_mul(WEATHER_TYPE_STRIDE)?;
        if !is_valid_user_range(types_ptr, table_bytes) {
            return None;
        }
        for idx in 0..count {
            let entry = types_ptr + (idx as usize) * WEATHER_TYPE_STRIDE;
            if read_u32(entry + WEATHER_TYPE_NAME_HASH_OFF) == Some(HURRICANE_WEATHER_HASH) {
                return Some(idx);
            }
        }
        None
    }

    fn live_player_pos(&self) -> Option<(usize, WorldPos, u32)> {
        if !self.verified.coords {
            return None;
        }
        let (base, image_size) = self.image?;
        let (ped, ped_ecs_id) = resolve_local_ped_ecs_id(base, image_size)?;
        if let Some((veh, _)) = resolve_current_vehicle(base, image_size, ped_ecs_id)
            && let Some(pos) = read_entity_pos(veh)
        {
            return Some((veh, pos, 2));
        }
        let pos = read_entity_pos(ped)?;
        Some((ped, pos, 1))
    }

    /// Restores `CSnowTracks` only after re-verifying every live sub-pointer matches the
    /// captured snapshot; uses non-short-circuiting `&=` so one failed write never skips others.
    fn restore_snow_tracks(&mut self) -> bool {
        let Some(saved) = self.saved_snow_tracks.as_ref() else {
            return true;
        };
        if !self.verified.snow_tracks {
            return false;
        }
        let Some(live_mgr_u64) = self.read_img_u64(RVA_SNOW_TRACKS_MGR) else {
            return false;
        };
        let live_mgr = live_mgr_u64 as usize;
        if live_mgr != saved.mgr_ptr || !is_valid_user_range(live_mgr, SNOW_TRACKS_STRUCT_LEN) {
            self.saved_snow_tracks = None;
            return false;
        }
        let live_mat_ptr = read_u64(live_mgr + SNOW_TRACKS_MAT_PTR).unwrap_or(0) as usize;
        let live_mat_cnt = read_u16(live_mgr + SNOW_TRACKS_MAT_CNT).unwrap_or(0) as usize;
        let mut ok = true;
        if live_mat_ptr == saved.mat_ptr
            && live_mat_cnt == saved.mat_cnt
            && is_valid_user_range(live_mat_ptr, live_mat_cnt)
        {
            for &(idx, orig_b) in &saved.orig_mats {
                if idx < live_mat_cnt {
                    ok &= write_u8(live_mat_ptr + idx, orig_b);
                }
            }
        } else {
            ok = false;
        }

        let live_prof_obj = read_u64(live_mgr + SNOW_TRACKS_PROF_OBJ).unwrap_or(0) as usize;
        if saved.prof_obj_ptr == Some(live_prof_obj) && is_valid_user_range(live_prof_obj, 0x48) {
            let live_prof_arr = read_u64(live_prof_obj).unwrap_or(0) as usize;
            let live_prof_cnt = read_u16(live_prof_obj + 0x8).unwrap_or(0) as usize;
            if let Some(prof0_addr) = saved.prof0_addr {
                if live_prof_cnt > 0
                    && live_prof_arr == prof0_addr
                    && is_valid_user_range(prof0_addr, SNOW_TRACKS_PROF_STRIDE)
                {
                    ok &= safe_write_bytes(prof0_addr, &saved.orig_prof0_bytes);
                } else {
                    ok = false;
                }
            }
            if let Some(scale_addr) = saved.prof_obj_scale_addr {
                if scale_addr == live_prof_obj + 0x44 && is_valid_user_range(scale_addr, 4) {
                    ok &= write_f32(scale_addr, saved.orig_prof_obj_scale);
                } else {
                    ok = false;
                }
            }
        } else if saved.prof_obj_ptr.is_some() {
            ok = false;
        }

        if ok {
            self.saved_snow_tracks = None;
        }
        ok
    }

    fn apply_snow_tracks(&mut self, depth_idx: usize) -> bool {
        if !self.verified.snow_tracks {
            return false;
        }
        let mgr = self.read_img_u64(RVA_SNOW_TRACKS_MGR).unwrap_or(0) as usize;
        if !is_valid_user_range(mgr, SNOW_TRACKS_STRUCT_LEN) {
            return false;
        }
        let Some(mat_ptr) = read_u64(mgr + SNOW_TRACKS_MAT_PTR).map(|p| p as usize) else {
            return false;
        };
        let Some(mat_cnt) = read_u16(mgr + SNOW_TRACKS_MAT_CNT).map(|c| c as usize) else {
            return false;
        };
        if mat_cnt == 0 || mat_cnt > 2048 || !is_valid_user_range(mat_ptr, mat_cnt) {
            return false;
        }

        let Some(live_prof_obj_u64) = read_u64(mgr + SNOW_TRACKS_PROF_OBJ) else {
            return false;
        };
        let live_prof_obj = live_prof_obj_u64 as usize;
        let (prof_obj_ptr, prof0_addr, prof_obj_scale_addr) =
            if is_valid_user_range(live_prof_obj, 0x48) {
                let Some(prof_arr_u64) = read_u64(live_prof_obj) else {
                    return false;
                };
                let Some(prof_cnt_u16) = read_u16(live_prof_obj + 0x8) else {
                    return false;
                };
                let prof_arr = prof_arr_u64 as usize;
                let prof_cnt = prof_cnt_u16 as usize;
                let p0 = (prof_cnt > 0 && is_valid_user_range(prof_arr, SNOW_TRACKS_PROF_STRIDE))
                    .then_some(prof_arr);
                (Some(live_prof_obj), p0, Some(live_prof_obj + 0x44))
            } else {
                (None, None, None)
            };

        let same_targets = self.saved_snow_tracks.as_ref().is_some_and(|s| {
            s.mgr_ptr == mgr
                && s.mat_ptr == mat_ptr
                && s.mat_cnt == mat_cnt
                && s.prof_obj_ptr == prof_obj_ptr
                && s.prof0_addr == prof0_addr
                && s.prof_obj_scale_addr == prof_obj_scale_addr
        });
        if !same_targets {
            let mut mat_buf = vec![0u8; mat_cnt];
            if !safe_read_bytes(mat_ptr, &mut mat_buf) {
                return false;
            }
            let mut orig_mats = Vec::new();
            for (i, &b) in mat_buf.iter().enumerate() {
                if (b & 0x0f) != 0x0f {
                    orig_mats.push((i, b));
                }
            }
            let mut orig_prof0_bytes = [0u8; SNOW_TRACKS_PROF_STRIDE];
            if let Some(p0) = prof0_addr
                && !safe_read_bytes(p0, &mut orig_prof0_bytes)
            {
                return false;
            }
            let orig_prof_obj_scale = match prof_obj_scale_addr {
                Some(addr) => match read_f32(addr) {
                    Some(v) => v,
                    None => return false,
                },
                None => 0.0,
            };
            self.saved_snow_tracks = Some(SavedSnowTracks {
                mgr_ptr: mgr,
                mat_ptr,
                mat_cnt,
                orig_mats,
                prof_obj_ptr,
                prof0_addr,
                orig_prof0_bytes,
                prof_obj_scale_addr,
                orig_prof_obj_scale,
            });
        }

        let tier = SNOW_3D_DEFORM_PRESETS[depth_idx.min(SNOW_3D_DEFORM_PRESETS.len() - 1)];
        let mut ok = true;
        if let Some(saved) = &self.saved_snow_tracks {
            for &(idx, _) in &saved.orig_mats {
                ok &= write_u8(saved.mat_ptr + idx, SNOW_TRACKS_MAT_NATIVE_SNOW);
            }
            if let Some(p0) = saved.prof0_addr
                && is_valid_user_range(p0, SNOW_TRACKS_PROF_STRIDE)
            {
                ok &= write_f32(p0 + 0x28, tier.stamp_28);
                ok &= write_f32(p0 + 0x2c, tier.stamp_2c);
                ok &= write_f32(p0 + 0x30, tier.stamp_30);
                ok &= write_f32(p0 + 0x34, tier.stamp_34);
                ok &= write_f32(p0 + 0x54, tier.stamp_54);
                ok &= write_f32(p0 + 0x60, tier.stamp_60);
                ok &= write_f32(p0 + 0x7c, tier.stamp_7c);
                ok &= write_f32(p0 + 0x80, tier.stamp_80);
                ok &= write_f32(p0 + 0x64, tier.gpu_64);
                ok &= write_f32(p0 + 0x68, tier.gpu_68);
                ok &= write_f32(p0 + SNOW_TRACKS_PROF_DEPTH_OFF, tier.gpu_6c);
                ok &= write_f32(p0 + 0x70, tier.gpu_70);
                ok &= write_f32(p0 + 0x74, tier.gpu_74);
            }
            if let Some(scale_addr) = saved.prof_obj_scale_addr
                && is_valid_user_range(scale_addr, 4)
            {
                ok &= write_f32(scale_addr, tier.obj44);
            }
        }
        ok
    }

    fn restore_fallen_snow(&mut self) -> bool {
        let ok_tracks = self.restore_snow_tracks();
        let Some(saved) = self.saved_fallen_snow else {
            return ok_tracks;
        };
        if !self.verified.snow_ground {
            return false;
        }
        let Some(live_mgr_u64) = self.read_img_u64(RVA_FALLEN_SNOW_MGR) else {
            return false;
        };
        let live_mgr = live_mgr_u64 as usize;
        if live_mgr != saved.mgr_ptr || !is_valid_user_range(live_mgr, FALLEN_SNOW_STRUCT_LEN) {
            self.saved_fallen_snow = None;
            return false;
        }
        let mut ok = true;
        ok &= write_u32(live_mgr + FALLEN_SNOW_MODE, saved.mode);
        ok &= write_u8(live_mgr + FALLEN_SNOW_ENABLED, saved.enabled);
        ok &= write_u64(live_mgr + FALLEN_SNOW_FALLBACK_ARR, saved.fallback_arr);
        ok &= write_f32(live_mgr + FALLEN_SNOW_RADIUS_CUR, saved.radius_cur);
        ok &= write_u16(live_mgr + FALLEN_SNOW_SLICE_CAP_0, saved.slice_cap_0);
        ok &= write_u16(live_mgr + FALLEN_SNOW_SLICE_CAP_1, saved.slice_cap_1);
        ok &= write_u16(live_mgr + FALLEN_SNOW_SLICE_CAP_2, saved.slice_cap_2);
        ok &= write_u64(live_mgr + FALLEN_SNOW_CB_2B0, saved.cb_2b0);
        ok &= write_u8(live_mgr + FALLEN_SNOW_PASS4_FLAG, saved.pass4_flag);
        ok &= write_u8(live_mgr + FALLEN_SNOW_TEMP_BYPASS, saved.temp_bypass);
        ok &= write_u8(live_mgr + FALLEN_SNOW_DEBUG_WHITE, saved.debug_white);
        if ok {
            self.saved_fallen_snow = None;
        }
        ok && ok_tracks
    }

    fn restore_blizzard_weather(&mut self) -> bool {
        let Some(saved) = self.saved_blizzard_weather else {
            return true;
        };
        if !self.verified.weather {
            return false;
        }
        let mut ok = true;
        ok &= self.write_img_u32(RVA_WEATHER_PREV, saved.prev);
        ok &= self.write_img_u32(RVA_WEATHER_NEXT, saved.next);
        ok &= self.write_img_i32(RVA_WEATHER_FORCE, saved.force);
        ok &= self.write_img_i32(RVA_WEATHER_OVERRIDE, saved.override_idx);
        ok &= self.write_img_u8(RVA_WEATHER_FORCE_FLAG, saved.force_flag);
        ok &= self.write_img_f32(RVA_WEATHER_RAIN_OVR, saved.rain_ovr);
        if ok {
            self.saved_blizzard_weather = None;
        }
        ok
    }

    fn sync_trail_params(&mut self) {
        let ground_on = self.depth_idx > 0;
        let shader_depth = SNOW_DEPTH_TIERS[self.depth_idx].0;
        let track_strength = self.tracks.strength();
        let (_, _, _, shader_fall, is_blizzard, _) = SNOW_FALL_TIERS[self.fall_idx];
        let blizzard = if is_blizzard { 1.0 } else { 0.0 };
        self.trail.set_params(ground_on, shader_depth, track_strength, shader_fall, blizzard);
        let (xyz, mode) = if ground_on {
            self.live_player_pos()
                .map(|(_, pos, m)| ([pos.x, pos.y, pos.z], m))
                .unwrap_or(([0.0; 3], 0))
        } else {
            ([0.0; 3], 0)
        };
        self.trail.flush_if_dirty(xyz, mode);
    }

    /// Applies `(self.fall_idx, self.depth_idx, self.tracks)` to engine memory + GPU trail ring.
    fn apply(&mut self, log_change: bool) -> bool {
        if self.image.is_none() {
            return false;
        }
        let fall_idx = self.fall_idx;
        let depth_idx = self.depth_idx;
        let (target_rain_ovr, target_emit, target_snow_ovr, _, is_blizzard, _) =
            SNOW_FALL_TIERS[fall_idx];

        // 0. Snapshot original precipitation + wetness ONCE before Blizzard or snowfall mutates them.
        if fall_idx > 0 && self.verified.snow_falling && self.saved_precip.is_none() {
            if let (Some(snow_emitter_ovr), Some(snow_ovr)) = (
                self.read_img_f32(RVA_SNOW_EMITTER_OVR),
                self.read_img_f32(RVA_SNOW_OVR),
            ) {
                self.saved_precip = Some(SavedPrecipOverrides {
                    rain_global_ovr: self
                        .verified
                        .rain_global_ovr
                        .then(|| self.read_img_f32(RVA_RAIN_GLOBAL_OVR))
                        .flatten(),
                    weather_rain_ovr: self
                        .verified
                        .weather
                        .then(|| self.read_img_f32(RVA_WEATHER_RAIN_OVR))
                        .flatten(),
                    wetness_a: self
                        .verified
                        .weather
                        .then(|| self.read_img_f32(RVA_WEATHER_WETNESS_A))
                        .flatten(),
                    wetness_b: self
                        .verified
                        .weather
                        .then(|| self.read_img_f32(RVA_WEATHER_WETNESS_B))
                        .flatten(),
                    snow_emitter_ovr,
                    snow_ovr,
                });
            }
        }

        // 1. Blizzard Hurricane backing (engage or exact restore)
        let mut ok_weather = true;
        if is_blizzard {
            if self.verified.weather
                && self.verified.snow_falling
                && let Some(hurr_idx) = self.resolve_hurricane_idx()
            {
                if self.saved_blizzard_weather.is_none()
                    && let (
                        Some(prev),
                        Some(next),
                        Some(force),
                        Some(override_idx),
                        Some(force_flag),
                        Some(rain_ovr),
                    ) = (
                        self.read_img_u32(RVA_WEATHER_PREV),
                        self.read_img_u32(RVA_WEATHER_NEXT),
                        self.read_img_i32(RVA_WEATHER_FORCE),
                        self.read_img_i32(RVA_WEATHER_OVERRIDE),
                        self.read_img_u8(RVA_WEATHER_FORCE_FLAG),
                        self.saved_precip
                            .and_then(|s| s.weather_rain_ovr)
                            .or_else(|| self.read_img_f32(RVA_WEATHER_RAIN_OVR)),
                    )
                {
                    self.saved_blizzard_weather = Some(SavedWeather {
                        prev,
                        next,
                        force,
                        override_idx,
                        force_flag,
                        rain_ovr,
                    });
                }
                if self.saved_blizzard_weather.is_some() {
                    ok_weather &= self.write_img_u32(RVA_WEATHER_PREV, hurr_idx);
                    ok_weather &= self.write_img_u32(RVA_WEATHER_NEXT, hurr_idx);
                    ok_weather &= self.write_img_i32(RVA_WEATHER_FORCE, hurr_idx as i32);
                    ok_weather &= self.write_img_i32(RVA_WEATHER_OVERRIDE, -1);
                    ok_weather &= self.write_img_u8(RVA_WEATHER_FORCE_FLAG, 1);
                    ok_weather &= self.write_img_f32(RVA_WEATHER_RAIN_OVR, 0.0);
                    if self.saved_precip.is_some_and(|s| s.wetness_a.is_some()) {
                        ok_weather &= self.write_img_f32(RVA_WEATHER_WETNESS_A, 0.0);
                    }
                    if self.saved_precip.is_some_and(|s| s.wetness_b.is_some()) {
                        ok_weather &= self.write_img_f32(RVA_WEATHER_WETNESS_B, 0.0);
                    }
                }
            }
        } else {
            ok_weather &= self.restore_blizzard_weather();
        }

        // 2. Precipitation / snowfall overrides (apply only fields with captured originals)
        let mut ok_fall = true;
        if fall_idx > 0 {
            if self.verified.snow_falling
                && let Some(saved) = self.saved_precip
            {
                if self.verified.rain_global_ovr && saved.rain_global_ovr.is_some() {
                    ok_fall &= self.write_img_f32(RVA_RAIN_GLOBAL_OVR, target_rain_ovr);
                }
                if self.verified.weather {
                    if saved.weather_rain_ovr.is_some() {
                        ok_fall &= self.write_img_f32(RVA_WEATHER_RAIN_OVR, 0.0);
                    }
                    if saved.wetness_a.is_some() {
                        ok_fall &= self.write_img_f32(RVA_WEATHER_WETNESS_A, 0.0);
                    }
                    if saved.wetness_b.is_some() {
                        ok_fall &= self.write_img_f32(RVA_WEATHER_WETNESS_B, 0.0);
                    }
                }
                ok_fall &= self.write_img_f32(RVA_SNOW_EMITTER_OVR, target_emit);
                ok_fall &= self.write_img_f32(RVA_SNOW_OVR, target_snow_ovr);
            } else {
                ok_fall = false;
            }
        } else if let Some(saved) = self.saved_precip {
            let mut restored = true;
            if self.verified.rain_global_ovr
                && let Some(r) = saved.rain_global_ovr
            {
                restored &= self.write_img_f32(RVA_RAIN_GLOBAL_OVR, r);
            }
            if self.verified.weather {
                if let Some(r) = saved.weather_rain_ovr {
                    restored &= self.write_img_f32(RVA_WEATHER_RAIN_OVR, r);
                }
                if let Some(w) = saved.wetness_a {
                    restored &= self.write_img_f32(RVA_WEATHER_WETNESS_A, w);
                }
                if let Some(w) = saved.wetness_b {
                    restored &= self.write_img_f32(RVA_WEATHER_WETNESS_B, w);
                }
            }
            if self.verified.snow_falling {
                restored &= self.write_img_f32(RVA_SNOW_EMITTER_OVR, saved.snow_emitter_ovr);
                restored &= self.write_img_f32(RVA_SNOW_OVR, saved.snow_ovr);
            }
            if restored {
                self.saved_precip = None;
            }
            ok_fall &= restored;
        }

        // 3. Ground snow (`CFallenSnow` Pass 4 + `CSnowTracks` 3D soft-surface deformation)
        if depth_idx == 0 {
            let ok_ground_restore = self.restore_fallen_snow();
            let all_restored = ok_weather && ok_fall && ok_ground_restore;
            if self.is_off() {
                self.trail.clear();
                self.applied_once = false;
                self.restore_pending = !all_restored;
                self.last_status = if all_restored {
                    "已关闭 · 原版状态 (Off)".to_owned()
                } else {
                    "正在还原原版状态...".to_owned()
                };
            } else {
                self.applied_once = true;
                self.restore_pending = false;
                self.last_status = format!("仅飘雪 · {}", SNOW_FALL_TIERS[fall_idx].5);
            }
            self.sync_trail_params();
            self.update_fast_gate();
            if log_change {
                tracing::info!(
                    preset = self.summary_label(),
                    tracks = self.tracks.name(),
                    restored = all_restored,
                    "snow mod: applied"
                );
            }
            return all_restored;
        }

        let mut ok_ground = false;
        if self.verified.snow_ground {
            let mgr = self.read_img_u64(RVA_FALLEN_SNOW_MGR).unwrap_or(0) as usize;
            let white_arr = self.read_img_u64(RVA_WHITE_TEX2DARRAY).unwrap_or(0);
            if is_valid_user_range(mgr, FALLEN_SNOW_STRUCT_LEN)
                && is_valid_user_range(white_arr as usize, 0x70)
            {
                let snap_ok = if self.saved_fallen_snow.is_none_or(|s| s.mgr_ptr != mgr) {
                    if let (
                        Some(slice_cap_0),
                        Some(slice_cap_1),
                        Some(slice_cap_2),
                        Some(radius_cur),
                        Some(fallback_arr),
                        Some(mode),
                        Some(enabled),
                        Some(cb_2b0),
                        Some(pass4_flag),
                        Some(temp_bypass),
                        Some(debug_white),
                    ) = (
                        read_u16(mgr + FALLEN_SNOW_SLICE_CAP_0),
                        read_u16(mgr + FALLEN_SNOW_SLICE_CAP_1),
                        read_u16(mgr + FALLEN_SNOW_SLICE_CAP_2),
                        read_f32(mgr + FALLEN_SNOW_RADIUS_CUR),
                        read_u64(mgr + FALLEN_SNOW_FALLBACK_ARR),
                        read_u32(mgr + FALLEN_SNOW_MODE),
                        read_u8(mgr + FALLEN_SNOW_ENABLED),
                        read_u64(mgr + FALLEN_SNOW_CB_2B0),
                        read_u8(mgr + FALLEN_SNOW_PASS4_FLAG),
                        read_u8(mgr + FALLEN_SNOW_TEMP_BYPASS),
                        read_u8(mgr + FALLEN_SNOW_DEBUG_WHITE),
                    ) {
                        self.saved_fallen_snow = Some(SavedFallenSnow {
                            mgr_ptr: mgr,
                            slice_cap_0,
                            slice_cap_1,
                            slice_cap_2,
                            radius_cur,
                            fallback_arr,
                            mode,
                            enabled,
                            cb_2b0,
                            pass4_flag,
                            temp_bypass,
                            debug_white,
                        });
                        true
                    } else {
                        false
                    }
                } else {
                    true
                };

                if snap_ok {
                    let cb_2a8 = read_u64(mgr + FALLEN_SNOW_CB_2A8).unwrap_or(0);
                    let ok_cb = if is_valid_user_range(cb_2a8 as usize, 0x30) {
                        write_u64(mgr + FALLEN_SNOW_CB_2B0, cb_2a8)
                    } else {
                        true
                    };
                    ok_ground = write_u64(mgr + FALLEN_SNOW_FALLBACK_ARR, white_arr)
                        && write_f32(mgr + FALLEN_SNOW_RADIUS_CUR, FALLEN_SNOW_SLICE0_RADIUS)
                        && write_u16(mgr + FALLEN_SNOW_SLICE_CAP_0, 0)
                        && write_u16(mgr + FALLEN_SNOW_SLICE_CAP_1, 0)
                        && write_u16(mgr + FALLEN_SNOW_SLICE_CAP_2, 0)
                        && ok_cb
                        && write_u8(mgr + FALLEN_SNOW_PASS4_FLAG, 1)
                        && write_u8(mgr + FALLEN_SNOW_TEMP_BYPASS, 1)
                        && write_u8(mgr + FALLEN_SNOW_DEBUG_WHITE, 0)
                        && write_u8(mgr + FALLEN_SNOW_ENABLED, 1)
                        && write_u32(mgr + FALLEN_SNOW_MODE, 3);
                    let _ = self.apply_snow_tracks(depth_idx);
                }
            }
        }

        self.applied_once = true;
        self.restore_pending = false;
        self.last_status = if ok_ground {
            if is_blizzard {
                format!("已生效 · 飓风干雪 + {}", SNOW_DEPTH_TIERS[depth_idx].1)
            } else if fall_idx > 0 {
                format!("已生效 · {} + {}", SNOW_FALL_TIERS[fall_idx].5, SNOW_DEPTH_TIERS[depth_idx].1)
            } else {
                format!("已生效 · 仅{}", SNOW_DEPTH_TIERS[depth_idx].1)
            }
        } else {
            "等待进入开放世界加载雪地...".to_owned()
        };
        self.sync_trail_params();
        self.update_fast_gate();
        if log_change {
            tracing::info!(
                preset = self.summary_label(),
                tracks = self.tracks.name(),
                ground_applied = ok_ground,
                "snow mod: applied"
            );
        }
        ok_weather && ok_fall && ok_ground
    }

    fn tick(&mut self) {
        let now = Instant::now();
        if self.is_off() {
            if self.restore_pending && now.duration_since(self.last_retry) >= Duration::from_millis(250) {
                self.last_retry = now;
                let _ = self.apply(false);
                if self.panel_open {
                    self.refresh_panel();
                }
            }
            return;
        }
        if self.image.is_none() {
            return;
        }
        let fall_idx = self.fall_idx;
        let depth_idx = self.depth_idx;
        let (target_rain_ovr, target_emit, target_snow_ovr, shader_fall, is_blizzard, _) =
            SNOW_FALL_TIERS[fall_idx];

        let mut need_reapply = !self.applied_once;
        if fall_idx > 0 && self.verified.snow_falling {
            let rain_mismatch = self.verified.rain_global_ovr
                && self
                    .read_img_f32(RVA_RAIN_GLOBAL_OVR)
                    .is_none_or(|v| (v - target_rain_ovr).abs() > 0.02);
            if rain_mismatch
                || self
                    .read_img_f32(RVA_SNOW_EMITTER_OVR)
                    .is_none_or(|v| (v - target_emit).abs() > 0.02)
                || self
                    .read_img_f32(RVA_SNOW_OVR)
                    .is_none_or(|v| (v - target_snow_ovr).abs() > 0.02)
            {
                need_reapply = true;
            }
        }
        if is_blizzard
            && self.verified.weather
            && self.verified.snow_falling
            && let Some(hurr_idx) = self.resolve_hurricane_idx()
            && (self.read_img_i32(RVA_WEATHER_FORCE) != Some(hurr_idx as i32)
                || self.read_img_u8(RVA_WEATHER_FORCE_FLAG) != Some(1))
        {
            need_reapply = true;
        }
        if depth_idx > 0 && self.verified.snow_ground {
            let mgr = self.read_img_u64(RVA_FALLEN_SNOW_MGR).unwrap_or(0) as usize;
            let white_arr = self.read_img_u64(RVA_WHITE_TEX2DARRAY).unwrap_or(0);
            if is_valid_user_range(mgr, FALLEN_SNOW_STRUCT_LEN)
                && is_valid_user_range(white_arr as usize, 0x70)
            {
                let cb_2a8 = read_u64(mgr + FALLEN_SNOW_CB_2A8).unwrap_or(0);
                let cb_drift = is_valid_user_range(cb_2a8 as usize, 0x30)
                    && read_u64(mgr + FALLEN_SNOW_CB_2B0) != Some(cb_2a8);
                if read_u32(mgr + FALLEN_SNOW_MODE) != Some(3)
                    || read_u8(mgr + FALLEN_SNOW_ENABLED) != Some(1)
                    || read_u64(mgr + FALLEN_SNOW_FALLBACK_ARR) != Some(white_arr)
                    || cb_drift
                    || read_u8(mgr + FALLEN_SNOW_PASS4_FLAG) != Some(1)
                    || read_u8(mgr + FALLEN_SNOW_TEMP_BYPASS) != Some(1)
                    || read_u8(mgr + FALLEN_SNOW_DEBUG_WHITE) != Some(0)
                    || read_u16(mgr + FALLEN_SNOW_SLICE_CAP_0) != Some(0)
                    || read_u16(mgr + FALLEN_SNOW_SLICE_CAP_1) != Some(0)
                    || read_u16(mgr + FALLEN_SNOW_SLICE_CAP_2) != Some(0)
                    || read_f32(mgr + FALLEN_SNOW_RADIUS_CUR)
                        .is_none_or(|r| (r - FALLEN_SNOW_SLICE0_RADIUS).abs() > 1.0)
                {
                    need_reapply = true;
                }
            } else if now.duration_since(self.last_retry) >= Duration::from_millis(250) {
                self.last_retry = now;
                need_reapply = true;
            }
        }

        if need_reapply {
            let _ = self.apply(false);
            if self.panel_open {
                self.refresh_panel();
            }
        }

        if fall_idx > 0
            && self.verified.snow_falling
            && self.verified.weather
            && let Some(saved) = self.saved_precip
        {
            if saved.weather_rain_ovr.is_some() {
                let _ = self.write_img_f32(RVA_WEATHER_RAIN_OVR, 0.0);
            }
            if saved.wetness_a.is_some() {
                let _ = self.write_img_f32(RVA_WEATHER_WETNESS_A, 0.0);
            }
            if saved.wetness_b.is_some() {
                let _ = self.write_img_f32(RVA_WEATHER_WETNESS_B, 0.0);
            }
        }

        let blizzard_f = if is_blizzard { 1.0 } else { 0.0 };
        if depth_idx > 0 {
            let shader_depth = SNOW_DEPTH_TIERS[depth_idx].0;
            let track_strength = self.tracks.strength();
            self.trail.set_params(true, shader_depth, track_strength, shader_fall, blizzard_f);
            if let Some((actor_id, pos, actor_mode)) = self.live_player_pos() {
                if track_strength > 0.01 {
                    if actor_mode == 2 {
                        self.trail.record_vehicle(actor_id, pos.x, pos.y, pos.z);
                    } else {
                        self.trail.record_foot(actor_id, pos.x, pos.y, pos.z);
                    }
                }
                self.trail.flush_if_dirty([pos.x, pos.y, pos.z], actor_mode);
            } else {
                self.trail.flush_if_dirty([0.0; 3], 0);
            }
        } else if fall_idx > 0 {
            self.trail.set_params(false, 0.0, 0.0, shader_fall, blizzard_f);
            self.trail.flush_if_dirty([0.0; 3], 0);
        }
    }
}

static SNOW_TICK_ACTIVE: AtomicBool = AtomicBool::new(false);
static CONTROLLER: OnceLock<Mutex<SnowController>> = OnceLock::new();

fn controller() -> &'static Mutex<SnowController> {
    CONTROLLER.get_or_init(|| Mutex::new(SnowController::from_env()))
}

/// Registers the mapped title image for the opt-in standalone snow/blizzard module.
/// Remains completely inert unless `build_hash` matches `RETAIL_BUILD_HASH`.
pub fn register_title(base: usize, image_size: usize, build_hash: &str) {
    let mut ctrl = controller().lock().unwrap_or_else(|e| e.into_inner());
    let _ = ctrl.register_title(base, image_size, build_hash);
}

/// Handles focus-gated keys from `larp_hle::modules::gameinput` (`F11` toggles the top-right
/// Snow & Blizzard Panel; arrows/`Enter`/`Esc` navigate while open). Returns `true` when panel
/// navigation keys should be hidden from the game (including until closing keys release).
#[allow(clippy::too_many_arguments)]
pub fn handle_keys(
    focused: bool,
    menu_blocked: bool,
    f11: bool,
    up: bool,
    down: bool,
    left: bool,
    right: bool,
    enter: bool,
    esc: bool,
) -> bool {
    let mut ctrl = controller().lock().unwrap_or_else(|e| e.into_inner());
    ctrl.handle_keys(focused, menu_blocked, f11, up, down, left, right, enter, esc)
}

/// Per-present tick hook. Zero-cost atomic early return when unarmed or snow is off.
pub(crate) fn tick() {
    if !SNOW_TICK_ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    if let Ok(mut ctrl) = controller().try_lock() {
        ctrl.tick();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_preset_and_track_parsing_and_stepping() {
        assert_eq!(SnowPreset::from_env("off"), Some(SnowPreset::Off));
        assert_eq!(SnowPreset::from_env("LIGHT"), Some(SnowPreset::Light));
        assert_eq!(SnowPreset::from_env("50cm"), Some(SnowPreset::Deep));
        assert_eq!(SnowPreset::from_env("blizzard"), Some(SnowPreset::Blizzard));
        assert_eq!(SnowPreset::from_env("snow_only"), Some(SnowPreset::GroundOnly));
        assert_eq!(SnowPreset::from_env("fall_only"), Some(SnowPreset::FallOnly));
        assert_eq!(SnowPreset::from_env("invalid"), None);

        let mut p = SnowPreset::Off;
        for _ in 0..8 {
            p = p.step(1);
        }
        assert_eq!(p, SnowPreset::Off);
        assert_eq!(SnowPreset::Off.step(-1), SnowPreset::FallOnly);

        assert_eq!(TrackPreset::from_env("std"), Some(TrackPreset::Standard));
        assert_eq!(TrackPreset::from_env("deep"), Some(TrackPreset::Deep));
        assert_eq!(TrackPreset::Off.step(-1), TrackPreset::Deep);
    }

    #[test]
    fn panel_navigation_custom_mix_focus_latch_and_esc_swallow_until_release() {
        let mut ctrl = SnowController::from_env();
        ctrl.hotkeys_enabled = true;
        ctrl.image = Some((0x1_0000_0000, 0x1000));

        // Refocusing while F11 is already held must NOT open the panel spuriously.
        assert!(!ctrl.handle_keys(false, false, false, false, false, false, false, false, false));
        assert!(!ctrl.handle_keys(true, false, true, false, false, false, false, false, false));
        assert!(!ctrl.panel_open);
        assert!(!ctrl.handle_keys(true, false, false, false, false, false, false, false, false));

        // Clean F11 press opens panel.
        assert!(ctrl.handle_keys(true, false, true, false, false, false, false, false, false));
        assert!(ctrl.panel_open);
        assert!(ctrl.handle_keys(true, false, false, false, false, false, false, false, false));

        // Row 0 -> Right selects Light (1, 1)
        assert!(ctrl.handle_keys(true, false, false, false, false, false, true, false, false));
        assert_eq!((ctrl.fall_idx, ctrl.depth_idx), (1, 1));
        assert!(ctrl.handle_keys(true, false, false, false, false, false, false, false, false));

        // Down to Row 2 (Depth) and step Right twice -> custom mix (fall=1, depth=3)
        assert!(ctrl.handle_keys(true, false, false, false, true, false, false, false, false));
        assert!(ctrl.handle_keys(true, false, false, false, false, false, false, false, false));
        assert!(ctrl.handle_keys(true, false, false, false, true, false, false, false, false));
        assert!(ctrl.handle_keys(true, false, false, false, false, false, false, false, false));
        assert_eq!(ctrl.selected_row, ROW_DEPTH);
        assert!(ctrl.handle_keys(true, false, false, false, false, false, true, false, false));
        assert!(ctrl.handle_keys(true, false, false, false, false, false, false, false, false));
        assert!(ctrl.handle_keys(true, false, false, false, false, false, true, false, false));
        assert!(ctrl.handle_keys(true, false, false, false, false, false, false, false, false));
        assert_eq!((ctrl.fall_idx, ctrl.depth_idx), (1, 3));
        assert!(ctrl.current_preset().is_none());

        let panel = ctrl.build_panel();
        assert!(panel.rows.len() >= 8);
        assert!(panel.columns >= 46);

        // Esc closes panel AND keeps swallowing Esc across subsequent held frames until released!
        assert!(ctrl.handle_keys(true, false, false, false, false, false, false, false, true));
        assert!(!ctrl.panel_open);
        assert!(ctrl.handle_keys(true, false, false, false, false, false, false, false, true));
        assert!(!ctrl.handle_keys(true, false, false, false, false, false, false, false, false));

        // Opening F10 settings menu auto-closes snow panel and yields input.
        assert!(ctrl.handle_keys(true, false, true, false, false, false, false, false, false));
        assert!(ctrl.panel_open);
        assert!(!ctrl.handle_keys(true, true, false, false, false, false, false, false, false));
        assert!(!ctrl.panel_open);
    }

    #[test]
    fn build_hash_and_image_size_gates_reject_invalid_targets() {
        let mut ctrl = SnowController::from_env();
        assert!(!ctrl.register_title(0x1_0000_0000, 0x1000, "0000000000000000"));
        assert!(ctrl.image.is_none());
        assert!(image_rva(0x1_0000_0000, 0x1000, RVA_WEATHER_FORCE, 4).is_none());
        assert_eq!(image_rva(0x1_0000_0000, 0x2000, 0x1000, 4), Some(0x1_0000_1000));
    }

    #[test]
    fn fallen_snow_and_snow_tracks_apply_and_exact_restore() {
        let mut fake_image = vec![0u8; RVA_WEATHER_OVERRIDE + 0x100];
        let mut fallen_mgr = vec![0u8; FALLEN_SNOW_STRUCT_LEN];
        let mut white_tex = vec![0u8; 0x80];
        let mut cb_2a8 = vec![0u8; 0x40];
        let mut tracks_mgr = vec![0u8; SNOW_TRACKS_STRUCT_LEN];
        let mut mats = vec![0x0fu8; 16];
        mats[2] = 0x13;
        mats[7] = 0x24;
        let mut prof0 = vec![0u8; SNOW_TRACKS_PROF_STRIDE];
        for (i, b) in prof0.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(3).wrapping_add(1);
        }
        let orig_prof0 = prof0.clone();
        let mut prof_obj = vec![0u8; 0x60];

        fallen_mgr[FALLEN_SNOW_SLICE_CAP_0..FALLEN_SNOW_SLICE_CAP_0 + 2]
            .copy_from_slice(&4u16.to_le_bytes());
        fallen_mgr[FALLEN_SNOW_RADIUS_CUR..FALLEN_SNOW_RADIUS_CUR + 4]
            .copy_from_slice(&210.0f32.to_le_bytes());
        fallen_mgr[FALLEN_SNOW_CB_2A8..FALLEN_SNOW_CB_2A8 + 8]
            .copy_from_slice(&(cb_2a8.as_mut_ptr() as u64).to_le_bytes());
        fallen_mgr[FALLEN_SNOW_CB_2B0..FALLEN_SNOW_CB_2B0 + 8]
            .copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());

        prof_obj[0..8].copy_from_slice(&(prof0.as_mut_ptr() as u64).to_le_bytes());
        prof_obj[8..10].copy_from_slice(&4u16.to_le_bytes());
        prof_obj[0x44..0x48].copy_from_slice(&2.10f32.to_le_bytes());

        tracks_mgr[SNOW_TRACKS_MAT_PTR..SNOW_TRACKS_MAT_PTR + 8]
            .copy_from_slice(&(mats.as_mut_ptr() as u64).to_le_bytes());
        tracks_mgr[SNOW_TRACKS_MAT_CNT..SNOW_TRACKS_MAT_CNT + 2]
            .copy_from_slice(&(mats.len() as u16).to_le_bytes());
        tracks_mgr[SNOW_TRACKS_PROF_OBJ..SNOW_TRACKS_PROF_OBJ + 8]
            .copy_from_slice(&(prof_obj.as_mut_ptr() as u64).to_le_bytes());

        let base = fake_image.as_mut_ptr() as usize;
        fake_image[RVA_FALLEN_SNOW_MGR..RVA_FALLEN_SNOW_MGR + 8]
            .copy_from_slice(&(fallen_mgr.as_mut_ptr() as u64).to_le_bytes());
        fake_image[RVA_WHITE_TEX2DARRAY..RVA_WHITE_TEX2DARRAY + 8]
            .copy_from_slice(&(white_tex.as_mut_ptr() as u64).to_le_bytes());
        fake_image[RVA_SNOW_TRACKS_MGR..RVA_SNOW_TRACKS_MGR + 8]
            .copy_from_slice(&(tracks_mgr.as_mut_ptr() as u64).to_le_bytes());
        fake_image[RVA_SNOW_EMITTER_OVR..RVA_SNOW_EMITTER_OVR + 4]
            .copy_from_slice(&(-1.0f32).to_le_bytes());
        fake_image[RVA_SNOW_OVR..RVA_SNOW_OVR + 4].copy_from_slice(&(-1.0f32).to_le_bytes());
        fake_image[RVA_RAIN_GLOBAL_OVR..RVA_RAIN_GLOBAL_OVR + 4]
            .copy_from_slice(&(-1.0f32).to_le_bytes());

        let mut ctrl = SnowController::from_env();
        ctrl.image = Some((base, fake_image.len()));
        ctrl.verified = VerifiedSubsystems {
            snow_falling: true,
            rain_global_ovr: true,
            snow_ground: true,
            snow_tracks: true,
            weather: false,
            weather_types: false,
            coords: false,
        };

        ctrl.set_preset(SnowPreset::Deep);
        assert!(ctrl.apply(false));
        assert_eq!(read_u32(fallen_mgr.as_ptr() as usize + FALLEN_SNOW_MODE), Some(3));
        assert_eq!(read_u8(fallen_mgr.as_ptr() as usize + FALLEN_SNOW_PASS4_FLAG), Some(1));
        assert_eq!(read_u8(fallen_mgr.as_ptr() as usize + FALLEN_SNOW_TEMP_BYPASS), Some(1));
        assert_eq!(mats[2], SNOW_TRACKS_MAT_NATIVE_SNOW);
        assert_eq!(mats[7], SNOW_TRACKS_MAT_NATIVE_SNOW);
        assert_eq!(mats[0], 0x0f);
        assert!((read_f32(prof0.as_ptr() as usize + SNOW_TRACKS_PROF_DEPTH_OFF).unwrap() - 3.20).abs() < 1e-4);
        assert!((read_f32(prof_obj.as_ptr() as usize + 0x44).unwrap() - 4.80).abs() < 1e-4);

        // Simulate late CB_2A8 allocation or engine drift overwriting ENABLED / FALLBACK_ARR / CB_2B0.
        assert!(write_u8(fallen_mgr.as_ptr() as usize + FALLEN_SNOW_ENABLED, 0));
        assert!(write_u64(fallen_mgr.as_ptr() as usize + FALLEN_SNOW_FALLBACK_ARR, 0));
        assert!(write_u64(fallen_mgr.as_ptr() as usize + FALLEN_SNOW_CB_2B0, 0));
        ctrl.tick();
        assert_eq!(read_u8(fallen_mgr.as_ptr() as usize + FALLEN_SNOW_ENABLED), Some(1));
        assert_eq!(
            read_u64(fallen_mgr.as_ptr() as usize + FALLEN_SNOW_FALLBACK_ARR),
            Some(white_tex.as_ptr() as u64)
        );
        assert_eq!(
            read_u64(fallen_mgr.as_ptr() as usize + FALLEN_SNOW_CB_2B0),
            Some(cb_2a8.as_ptr() as u64)
        );

        ctrl.set_preset(SnowPreset::Off);
        assert!(ctrl.apply(false));
        assert_eq!(read_u32(fallen_mgr.as_ptr() as usize + FALLEN_SNOW_MODE), Some(0));
        assert_eq!(read_u8(fallen_mgr.as_ptr() as usize + FALLEN_SNOW_PASS4_FLAG), Some(0));
        assert_eq!(read_u16(fallen_mgr.as_ptr() as usize + FALLEN_SNOW_SLICE_CAP_0), Some(4));
        assert!((read_f32(fallen_mgr.as_ptr() as usize + FALLEN_SNOW_RADIUS_CUR).unwrap() - 210.0).abs() < 1e-4);
        assert_eq!(mats[2], 0x13);
        assert_eq!(mats[7], 0x24);
        assert_eq!(prof0, orig_prof0);
        assert!((read_f32(prof_obj.as_ptr() as usize + 0x44).unwrap() - 2.10).abs() < 1e-4);
        assert!((read_f32(base + RVA_SNOW_OVR).unwrap() - (-1.0)).abs() < 1e-4);
        assert!((read_f32(base + RVA_RAIN_GLOBAL_OVR).unwrap() - (-1.0)).abs() < 1e-4);
        assert!(ctrl.saved_fallen_snow.is_none());
        assert!(ctrl.saved_snow_tracks.is_none());
    }

    #[test]
    fn blizzard_hurricane_weather_wetness_apply_and_exact_restore() {
        let mut fake_image = vec![0u8; RVA_WEATHER_OVERRIDE + 0x100];
        let mut weather_types = vec![0u8; 64 * WEATHER_TYPE_STRIDE];
        let slot45 = 45 * WEATHER_TYPE_STRIDE;
        weather_types[slot45..slot45 + 4].copy_from_slice(&HURRICANE_WEATHER_HASH.to_le_bytes());

        let base = fake_image.as_mut_ptr() as usize;
        fake_image[RVA_WEATHER_COUNT..RVA_WEATHER_COUNT + 4].copy_from_slice(&64u32.to_le_bytes());
        fake_image[RVA_WEATHER_TYPES_PTR..RVA_WEATHER_TYPES_PTR + 8]
            .copy_from_slice(&(weather_types.as_mut_ptr() as u64).to_le_bytes());
        fake_image[RVA_WEATHER_PREV..RVA_WEATHER_PREV + 4].copy_from_slice(&17u32.to_le_bytes());
        fake_image[RVA_WEATHER_NEXT..RVA_WEATHER_NEXT + 4].copy_from_slice(&17u32.to_le_bytes());
        fake_image[RVA_WEATHER_FORCE..RVA_WEATHER_FORCE + 4].copy_from_slice(&(-1i32).to_le_bytes());
        fake_image[RVA_WEATHER_OVERRIDE..RVA_WEATHER_OVERRIDE + 4]
            .copy_from_slice(&(-1i32).to_le_bytes());
        fake_image[RVA_WEATHER_FORCE_FLAG] = 0;
        fake_image[RVA_WEATHER_RAIN_OVR..RVA_WEATHER_RAIN_OVR + 4]
            .copy_from_slice(&(-1.0f32).to_le_bytes());
        fake_image[RVA_WEATHER_WETNESS_A..RVA_WEATHER_WETNESS_A + 4]
            .copy_from_slice(&0.80f32.to_le_bytes());
        fake_image[RVA_WEATHER_WETNESS_B..RVA_WEATHER_WETNESS_B + 4]
            .copy_from_slice(&0.45f32.to_le_bytes());
        fake_image[RVA_SNOW_EMITTER_OVR..RVA_SNOW_EMITTER_OVR + 4]
            .copy_from_slice(&(-1.0f32).to_le_bytes());
        fake_image[RVA_SNOW_OVR..RVA_SNOW_OVR + 4].copy_from_slice(&(-1.0f32).to_le_bytes());
        fake_image[RVA_RAIN_GLOBAL_OVR..RVA_RAIN_GLOBAL_OVR + 4]
            .copy_from_slice(&(-1.0f32).to_le_bytes());

        let mut ctrl = SnowController::from_env();
        ctrl.image = Some((base, fake_image.len()));
        ctrl.verified = VerifiedSubsystems {
            snow_falling: true,
            rain_global_ovr: true,
            snow_ground: false,
            snow_tracks: false,
            weather: true,
            weather_types: true,
            coords: false,
        };

        ctrl.set_preset(SnowPreset::Blizzard);
        let _ = ctrl.apply(false);
        assert_eq!(read_i32(base + RVA_WEATHER_FORCE), Some(45));
        assert_eq!(read_u8(base + RVA_WEATHER_FORCE_FLAG), Some(1));
        assert!((read_f32(base + RVA_WEATHER_RAIN_OVR).unwrap() - 0.0).abs() < 1e-5);
        assert!((read_f32(base + RVA_WEATHER_WETNESS_A).unwrap() - 0.0).abs() < 1e-5);
        assert!((read_f32(base + RVA_WEATHER_WETNESS_B).unwrap() - 0.0).abs() < 1e-5);
        assert!((read_f32(base + RVA_SNOW_OVR).unwrap() - 1.0).abs() < 1e-5);

        ctrl.set_preset(SnowPreset::GroundOnly);
        let _ = ctrl.apply(false);
        assert_eq!(read_u32(base + RVA_WEATHER_PREV), Some(17));
        assert_eq!(read_u32(base + RVA_WEATHER_NEXT), Some(17));
        assert_eq!(read_i32(base + RVA_WEATHER_FORCE), Some(-1));
        assert_eq!(read_u8(base + RVA_WEATHER_FORCE_FLAG), Some(0));
        assert!((read_f32(base + RVA_WEATHER_RAIN_OVR).unwrap() - (-1.0)).abs() < 1e-5);
        assert!((read_f32(base + RVA_WEATHER_WETNESS_A).unwrap() - 0.80).abs() < 1e-5);
        assert!((read_f32(base + RVA_WEATHER_WETNESS_B).unwrap() - 0.45).abs() < 1e-5);
        assert!((read_f32(base + RVA_RAIN_GLOBAL_OVR).unwrap() - (-1.0)).abs() < 1e-5);
        assert!((read_f32(base + RVA_SNOW_OVR).unwrap() - (-1.0)).abs() < 1e-5);

        weather_types[slot45..slot45 + 4].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(ctrl.resolve_hurricane_idx(), None);
    }
}
