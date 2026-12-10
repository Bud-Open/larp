//! In-game F6 Trainer overlay v3 for GTA 6 (`game_scarlett_master.exe` v1.0.2.1-CYBERLEEK).
//!
//! Four-tab architecture (`TAB` switches between `[1基础传送]`, `[2金钱弹药载具]`, `[3属性技能]`, `[4内存扫描]`):
//! 1. `[1基础传送]`: AOB-verified direct memory controls (time scale, clock/freeze, weather,
//!    God Mode health, infinite stamina, max armor, wanted/never wanted) + RAGE 9 32m
//!    sector-packed world coordinates & synchronized safe teleport.
//! 2. `[2金钱弹药载具]`: Dual-protagonist pure-memory carried cash editor (Jason `0xC0000003`
//!    & Lucia `0xC0000002`, single `u32` slot write at `item + 0x18`, AOB-gated on
//!    `CInventoryManager`) + title-thread native-bridged ammo & vehicle controls.
//! 3. `[3属性技能]`: Title-thread native-bridged combat/physical skills, max health, vitals
//!    `0..=5`, verified muscle attribute `#29`, and safe `CPedAttributeComponent` (ECS Comp `8`)
//!    slot inspection & clamped adjustment (never blind-writing all 37 slots).
//! 4. `[4内存扫描]`: Background memory scanner & per-frame value freezer.
//!
//! Hotkey: `F6` (`VK_F6 = 0x75`), mutually exclusive with `F1` settings menu and
//! coexisting peacefully with `F3` stats panel. Rendered on the existing D3D12 backbuffer
//! copy path (`host/font.rs`) with zero shader changes.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::trainer_bridge::{self, BridgeState, NativeInvoker};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows_sys::Win32::System::Diagnostics::Debug::{ReadProcessMemory, WriteProcessMemory};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
    PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
    PAGE_WRITECOPY, VirtualQuery,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    VK_BACK, VK_DECIMAL, VK_DELETE, VK_DOWN, VK_ESCAPE, VK_F6, VK_LEFT, VK_NUMPAD0, VK_NUMPAD9,
    VK_OEM_MINUS, VK_OEM_PERIOD, VK_RETURN, VK_RIGHT, VK_SUBTRACT, VK_TAB, VK_UP,
};

use super::trainer_font::PixelEncoder;
#[cfg(test)]
use super::trainer_zh_font;
use super::trainer_zh_font::{GLYPH_H, HALF_W, LINE_H, char_cols, lookup};
#[cfg(test)]
use super::trainer_zh_font::has_glyph;
use super::{Host, transition};

const COLUMNS: u32 = 68;
const LINES: u32 = 31;
const RIM: u32 = 14;
const UPLOADS: usize = 4;
const REFRESH_EVERY: Duration = Duration::from_millis(250);
const MAX_HITS_SHOWN: usize = 8;
const MAX_CANDIDATES: usize = 250_000;
const MAX_SCAN_BYTES: usize = 4 * 1024 * 1024 * 1024;
const MAX_REGION_BYTES: usize = 512 * 1024 * 1024;
const SCAN_CHUNK_BYTES: usize = 256 * 1024;
const MAX_FROZEN: usize = 16;
const FLOAT_EPSILON: f32 = 0.05;

const USER_ADDR_MIN: usize = 0x0001_0000;
const USER_ADDR_MAX: usize = 0x0000_7FFF_FFFF_FFFF;

// ============================================================================
// Verified static RVAs for game_scarlett_master.exe (v1.0.2.1-CYBERLEEK)
// Every RVA below is cross-checked by its RIP-relative instruction AOB below.
// ============================================================================

/// `fwTimer`: 7 time-warp float channels (`+0x6dd88f0..+0x6dd8908`), mode (`+0xab778b0`:
/// `0 = min`, `!= 0 = max`), and combined `sm_fTimeScale` (`+0x6df5b80`).
/// Channel 5 (`+0x6dd8904`) has only a single rare writer (`+0xf88e13`) and is initialized
/// to `1.0f` in `fwTimer::Init` (`+0x2226246`).
const RVA_TIMER_CHANNEL_5: usize = 0x06dd_8904;
const RVA_TIMER_MODE: usize = 0x0ab7_78b0;
const RVA_TIMER_COMBINED: usize = 0x06df_5b80;

/// `CClock`: game clock hours/minutes/seconds (`+0xab5cdd0/d4/d8`), sub-minute ms
/// accumulator (`+0x7f028f0`), and `ms_bClockPaused` (`+0x92e0031`).
const RVA_CLOCK_HOUR: usize = 0x0ab5_cdd0;
const RVA_CLOCK_MIN: usize = 0x0ab5_cdd4;
const RVA_CLOCK_SEC: usize = 0x0ab5_cdd8;
const RVA_CLOCK_SUB_MS: usize = 0x07f0_28f0;
const RVA_CLOCK_PAUSED: usize = 0x092e_0031;

/// `CWeather` (`g_weather` @ `+0xab45e80`): weather type count, heap type table
/// pointer (`+0xab45eb8`, stride `0x38`, `+0x00` = `u32 name_hash`), prev/next/force/override
/// indices, force flag, and verified engine setter/clear entrypoints.
/// Note: `CWeather` cycle arrays hold up to 256 entries and `weather.xml` can register >64 types,
/// so `WEATHER_COUNT_MAX` is `512` (never artificially capped at 64).
static WEATHER_OVERRIDE_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Returns `true` while the F6 trainer (or benchmark weather pin / Blizzard Hurricane lock)
/// holds an explicit weather override, so `apps/larp::weather` stays hands-off.
pub fn weather_override_active() -> bool {
    WEATHER_OVERRIDE_ACTIVE.load(Ordering::Acquire)
}

const RVA_WEATHER_COUNT: usize = 0x0ab4_5e80;
const RVA_WEATHER_TYPES_PTR: usize = 0x0ab4_5eb8;
const RVA_WEATHER_ALIAS_COUNT: usize = 0x0ab4_5ed4;
const RVA_WEATHER_ALIAS_PTR: usize = 0x0ab4_5ed8;
const WEATHER_TYPE_STRIDE: usize = 0x38;
const WEATHER_TYPE_NAME_HASH_OFF: usize = 0x00;
const WEATHER_TYPE_PRECIP_HASH_OFF: usize = 0x0c;
const WEATHER_TYPE_VOLUMETRIC_PTR_OFF: usize = 0x30;
const WEATHER_PRECIP_DRY_HASH: u32 = 0x03ab_85b6;
const WEATHER_COUNT_MAX: u32 = 512;
const WEATHER_ALIAS_COUNT_MAX: u32 = 256;
const RVA_WEATHER_PREV: usize = 0x0ab4_6190;
const RVA_WEATHER_NEXT: usize = 0x0ab4_6194;
const RVA_WEATHER_FORCE: usize = 0x0ab4_61cc;
const RVA_WEATHER_RAIN_OVR: usize = 0x0ab4_6410;
const RVA_WEATHER_OVERRIDE: usize = 0x0ab4_6418;
const RVA_WEATHER_FORCE_FLAG: usize = 0x0ab4_61ac;
/// Engine `CWeather::SetWeatherNow(idx: u32, flags: u32)` (`0x02371e60`, refreshes
/// clouds/precipitation/wind via `0x1d906e0` and updates prev/next/force/force_flag).
const RVA_WEATHER_SET_FN: usize = 0x0237_1e60;
/// Engine `CWeather::ClearForceWeather()` (`0x02370e70`, clears `0xab461cc = -1`,
/// active transition, and pause bit `0xab461d0`).
const RVA_WEATHER_CLEAR_FORCE_FN: usize = 0x0237_0e70;
/// Global precipitation rain override (`f32`, `-1.0` = engine volumetric cloud sampling;
/// `0.0..=1.0` = force immediate rain even inside volumetric cloud gaps).
const RVA_RAIN_GLOBAL_OVR: usize = 0x09e6_ffd0;
/// Precipitation emitter `[4]` (`0x62f8544c`) falling-snow override (`f32`, `-1.0` = off, `1.0` = on).
const RVA_SNOW_EMITTER_OVR: usize = 0x09e6_ffd8;
/// `CWeather` snow intensity override (`f32`, `-1.0` = off, `1.0` = sets `SNOW_CUR` `0x0ab46208 = 1.0`).
const RVA_SNOW_OVR: usize = 0x0ab4_6408;
/// `CFallenSnow` singleton pointer (`*mut CFallenSnow`, struct size `0x850`).
const RVA_FALLEN_SNOW_MGR: usize = 0x092e_32c8;
/// Engine built-in `1x1x6` `Texture2DArray` (`tag=0x61`, slice 0 = pure white `0xFFFFFFFF`).
const RVA_WHITE_TEX2DARRAY: usize = 0x075e_ac58;
/// Verified `CFallenSnow` struct offsets (from `0x54da140`, `0xf6d430`, `0xf6d640`, `0x3a07860`, `0x3a07f30`).
const FALLEN_SNOW_STRUCT_LEN: usize = 0x850;
const FALLEN_SNOW_SLICE_CAP_0: usize = 0x092; // u16: fallback tile slice (default 4 -> 0)
const FALLEN_SNOW_SLICE_CAP_1: usize = 0x0a2; // u16
const FALLEN_SNOW_SLICE_CAP_2: usize = 0x0b2; // u16
const FALLEN_SNOW_RADIUS_CUR: usize = 0x124; // f32: 210.0 -> 3840.0 (N=16 -> byte1=0 slice 0)
const FALLEN_SNOW_FALLBACK_ARR: usize = 0x158; // u64: fallback Texture2DArray*
const FALLEN_SNOW_MODE: usize = 0x220; // u32: 0=off (0.00ms GPU), 3=active + streams FallenSnow txd
const FALLEN_SNOW_ENABLED: usize = 0x228; // u8: 1=render enabled
const FALLEN_SNOW_CB_2A8: usize = 0x2a8; // u64: thick + normal-bumped infinite-range snow CB
const FALLEN_SNOW_CB_2B0: usize = 0x2b0; // u64: active mode=3 CB slot
const FALLEN_SNOW_PASS4_FLAG: usize = 0x808; // u8: 1=Pass 4 (4dbdfd3682bc9ad1, bypasses null 0x9165038 world mask)
const FALLEN_SNOW_TEMP_BYPASS: usize = 0x810; // u8: 1=bypass 4.0C..2.5C temperature check
const FALLEN_SNOW_DEBUG_WHITE: usize = 0x811; // u8: 0=textured snow
const FALLEN_SNOW_SLICE0_RADIUS: f32 = 3840.0;

/// `CSnowTracks` singleton pointer (`*mut CSnowTracks`, struct size `>= 0x330`).
const RVA_SNOW_TRACKS_MGR: usize = 0x0918_84f8;
const SNOW_TRACKS_STRUCT_LEN: usize = 0x330;
const SNOW_TRACKS_MAT_PTR: usize = 0x0d8; // u64: physical material -> deformation slot table
const SNOW_TRACKS_MAT_CNT: usize = 0x0e0; // u16: material count (653 in retail)
const SNOW_TRACKS_PROF_OBJ: usize = 0x318; // u64: master profile set (`+0x0` ptr, `+0x8` u16 cnt)
const SNOW_TRACKS_PROF_STRIDE: usize = 0x90;
const SNOW_TRACKS_PROF_DEPTH_OFF: usize = 0x6c; // f32: physical deformation depth scale
const SNOW_TRACKS_MAT_NATIVE_SNOW: u8 = 0xa0; // matches mat_id 94 (slot 0 = native snow, flag=0xA0)

/// Local player `CPed*` (`g_pLocalPlayerPed`) and GTA 6 ECS lookup tables.
const RVA_LOCAL_PLAYER_PED: usize = 0x0ab5_6e38;
const RVA_ECS_MGR_ARRAY: usize = 0x0abb_f3b0; // stride 0x238 per entity type (`(ecs_id >> 17) & 0x1f`)
const RVA_PED_ECS_STRIDE: usize = 0x0abb_eecc;
const RVA_PED_ECS_IDX_TABLE: usize = 0x0abb_eed8;
const RVA_PED_ECS_STORE_TABLE: usize = 0x0abb_eee8;
/// Vehicle ECS lookup tables verified from `GetVehComp_01` (`+0x04db7a10`) & `GetVehPhysComp`
/// (`+0x04ec2d10`): identical layout to Ped ECS with tag `VEH_ECS_TAG_VALUE (0x40000)`.
const RVA_VEH_ECS_STRIDE: usize = 0x0abb_dfe4;
const RVA_VEH_ECS_IDX_TABLE: usize = 0x0abb_dff0;
const RVA_VEH_ECS_STORE_TABLE: usize = 0x0abb_e000;
const VEH_TYPE_OFF: usize = 0xfa; // u8: 0..=6 cars/trucks/quads, 7..=8 bikes, >=9 boats/aircraft/trains
const VEH_GROUND_TYPE_MAX: u8 = 8; // ground wheeled vehicles eligible for planted downforce gravity
const VEH_COMP_BASE_ID: usize = 0x01; // VehComp_01 (`+0x04db7a10`): +0x448 m_fGravity, +0x460 TopSpeed
const VEH_BASE_GRAVITY_OFF: usize = 0x448;
const VEH_BASE_TOP_SPEED_OFF: usize = 0x460;
const VEH_COMP_PHYS_ID: usize = 0x0c; // PhysComp_0c (`+0x04ec2d10`): +0xb8 f0 power, +0xc8 f4 grip, +0xd9 dirty
const VEH_PHYS_POWER_F0_OFF: usize = 0xb8;
const VEH_PHYS_GRIP_F4_OFF: usize = 0xc8; // <0 boosts sub-1.0 surface friction toward 1.0 (`0x03839af0`)
const VEH_PHYS_PERF_DIRTY_OFF: usize = 0xd9;
const RVA_VEH_BASE_COMP_FN: usize = 0x04db_7a10;
const RVA_VEH_TOP_SPEED_WRITE: usize = 0x03d5_2930;
const RVA_VEH_GRAVITY_WRITE: usize = 0x011d_95b8;
const RVA_VEH_PHYS_COMP_FN: usize = 0x04ec_2d10;
const RVA_VEH_PERF_WRITE_FN: usize = 0x0104_88a0;
const RVA_VEH_PHYS_F4_LOAD: usize = 0x0529_95ba;
const RVA_VEH_TIRE_GRIP_F4: usize = 0x0383_9af0;

/// ECS component indices & offsets verified from CHEAT2 (`+0x30119e0`) and CHEAT3/4 (`+0x2367300`):
const PED_ECS_ID_OFF: usize = 0x9c;
const PED_ECS_TAG_MASK: u32 = 0x003e_0000;
const PED_ECS_TAG_VALUE: u32 = 0x0006_0000;
const PED_ECS_SLOT_MASK: u32 = 0x0001_ffff;
const ECS_MGR_STRIDE: usize = 0x238;
const COMP_STAMINA_ID: usize = 0x44; // +0x18 -> obfuscated sprint stamina meter (verified live + 0x50dbe50)
const COMP_STAMINA_METER_OFF: usize = 0x18;
const COMP_ARMOR_ID: usize = 0x2a; // +0x10d30 -> obfuscated armor meter
const COMP_ARMOR_METER_OFF: usize = 0x10d30;
const COMP_WANTED_ID: usize = 0x4a; // +0x5f28 points, +0x5f2c level, +0x5f30 prev_level
const WANTED_POINTS_OFF: usize = 0x5f28;
const WANTED_LEVEL_OFF: usize = 0x5f2c;
const WANTED_PREV_LEVEL_OFF: usize = 0x5f30;
const RVA_MAX_WANTED_POINTS: usize = 0x0a02_06c8;
const RVA_MAX_WANTED_LEVEL: usize = 0x0a02_06cc;
/// Engine `CWanted::SetWantedLevel(CPed*, i32, u8, u8, u8)` called on `CHEAT_QUEUE = 4`
/// (verified byte-exact against retail `game_scarlett_master.exe` 1.0.2.1).
const RVA_SET_WANTED: usize = 0x0236_7480;

/// Relationship manager (`[base + 0x0a94_b7a8]`) per-character Criminal Profile (`f32` at `+0x14c`).
const RVA_RELATIONSHIP_MGR: usize = 0x0a94_b7a8;
const REL_BUCKETS_OFF: usize = 0x148;
const REL_TABLE_OFF: usize = 0x150;
const REL_BUCKET_BYTES: usize = 0x1710;
const REL_SLOT_BYTES: usize = 0x170;
const REL_PROFILE_OFF: usize = 0x14c;
const KEY_JASON: u32 = 0x257e_5bac;
const KEY_LUCIA: u32 = 0x2fe5_af54;

/// Four official GTA 6 Criminal Profile tiers (`专业 / 老练 / 暴力 / 疯狂`).
const CRIME_PROFILE_PRESETS: [(&str, f32); 4] = [
    ("专业", 90.0),
    ("老练", -25.0),
    ("暴力", -60.0),
    ("疯狂", -90.0),
];

fn crime_profile_tier_label(score: f32) -> &'static str {
    CRIME_PROFILE_PRESETS
        .iter()
        .min_by(|a, b| (a.1 - score).abs().total_cmp(&(b.1 - score).abs()))
        .map_or("专业", |p| p.0)
}

/// RAGE 9 entity transform, vehicle, physics, and ECS synchronization offsets
/// (verified statically against `UnpackWorldPos` +0x4dc3790, `CEntity::GetPosition` +0x50b6bf0,
/// `CPhysical::SetPosition` +0x52ae150, `GetCurrentVehicle` +0x4dd7510, `phInst::SetMatrix`
/// +0x506e5d5, `phMat` sync +0x51d2b04, and `CPed::UpdatePhysicsFromMatrix` +0x1a3a870).
const ENTITY_TYPE_OFF: usize = 0x30;
const ENTITY_TYPE_VEH: u8 = 2;
const ENTITY_TYPE_PED: u8 = 3;
const ENTITY_PHINST_OFF: usize = 0x38;
const ENTITY_POS_OFF: usize = 0x70;
const ENTITY_OVERRIDE_FLAGS_OFF: usize = 0xee;
const ENTITY_OVERRIDE_FLAG_MASK: u8 = 0x40;
const ENTITY_ALT_POS_PTR_OFF: usize = 0xf0;
const VEH_ECS_TAG_VALUE: u32 = 0x0004_0000;

const COMP_PED_MOTION_ID: usize = 0x2c; // +0x1d30 (16B) fall/move delta cleared on teleport
const COMP_PED_MOTION_DELTA_OFF: usize = 0x1d30;
const COMP_PED_DIRTY_ID: usize = 0x32; // +0x23a |= 0x02
const COMP_PED_DIRTY_OFF: usize = 0x23a;
const COMP_PED_RAGDOLL_ID: usize = 0x38; // +0x28 -> ragdoll phInst*
const COMP_PED_RAGDOLL_PHINST_OFF: usize = 0x28;
const COMP_VEHICLE_ID: usize = 0x47; // +0x10 & 0x20 -> in vehicle; +0x898 -> CVehicle*
const COMP_VEHICLE_FLAGS_OFF: usize = 0x10;
const COMP_VEHICLE_IN_FLAG: u8 = 0x20;
const COMP_VEHICLE_PTR_OFF: usize = 0x898;
const COMP_VEHICLE_LAST_PTR_OFF: usize = 0x8a8;
const COMP_VEHICLE_PERSONAL_PTR_OFF: usize = 0x8f8;
/// Verified safe vehicle spatial-grid lookup & `CVehicle* -> scrGuid128` RVAs (v1.0.2.1):
/// replaces retail `GET_CLOSEST_VEHICLE` (which null-derefs `CSeatManagerComponent` at `+0x4aad563`
/// whenever a trailer/dummy vehicle is in radius) with strict `sub_type == 0` + seat-manager null guard.
const RVA_VEH_SPATIAL_GRID: usize = 0x0a9e_c940;
const RVA_VEH_SPATIAL_QUERY_FN: usize = 0x04f8_d270;
const RVA_ENT_TO_HANDLE_FN: usize = 0x002a_6520;
/// Verified safe `scrGuid128* -> CVehicle*` resolver (`0x00d3_5050`): looks up the engine's
/// authoritative handle table (`0x0043_72d0`) and RTTI-checks `CVehicle` (`0xf820aaa9`),
/// returning `0` immediately for invalid/despawned/non-vehicle handles without dereferencing
/// any cached entity pointer.
const RVA_HANDLE_TO_VEH_FN: usize = 0x00d3_5050;
const RVA_VEH_IS_MISSION_FN: usize = 0x0506_c670;
const VEH_SUBTYPE_OFF: usize = 0xfa; // 0 = 4-wheel automobile
const VEH_MODEL_INFO_OFF: usize = 0x20;
const ECS_MGR_SEAT_MGR_SLOT_OFF: usize = 0x77; // verified @ +0x4eb37a4 (`CSeatManagerComponent`)

const ECS_MGR_OVERRIDE_SLOT_OFF: usize = 0x41; // +0x11d == 0 -> unpacked Vec3V at +0x90
const ECS_MGR_HEALTH_SLOT_OFF: usize = 0x4d;
const ECS_MGR_DIRTY_SLOT_OFF: usize = 0x68; // +0x85 = 1
const ECS_OVERRIDE_GUARD_OFF: usize = 0x11d;
const ECS_OVERRIDE_POS_OFF: usize = 0x90;
const ECS_DIRTY_FLAG_OFF: usize = 0x85;

const PHINST_FLAGS_OFF: usize = 0x1a; // |= 0x04
const PHINST_BODY_PTR_OFF: usize = 0x20; // +0x210 unpacked Vec3V
const PHINST_BODY_POS_OFF: usize = 0x210;
const PHINST_MAT_PTR_OFF: usize = 0x28; // +0x30 cur packed, +0x70 prev packed, +0xd0 = 1
const PHINST_MAT_CUR_POS_OFF: usize = 0x30;
const PHINST_MAT_PREV_POS_OFF: usize = 0x70;
const PHINST_MAT_DIRTY_OFF: usize = 0xd0;
const PHINST_POS_OFF: usize = 0x80; // phInst::m_Matrix.d packed 16B

const SECTOR_SIZE: f32 = 32.0;
const WORLD_XY_LIMIT: f32 = 50_000.0;
const WORLD_Z_MIN: f32 = -500.0;
const WORLD_Z_MAX: f32 = 10_000.0;
const SAFE_LIFT_Z_METERS: f32 = 1.5;
const PH_SYNC_MAX_DRIFT: f32 = 64.0;
const TP_SLOT_COUNT: usize = 3;
const TP_UNDO_MAX: usize = 8;
const TP_NUDGE_STEPS: [f32; 2] = [10.0, 50.0];

/// V3 Dual-protagonist carried cash Swiss-table offsets (verified on build `1794606036`
/// via balance native `+0x00a28872` -> global `CInventoryManager*` @ `+0x0a922bd8`).
const RVA_CASH_MANAGER: usize = 0x0a92_2bd8;
const CASH_MGR_INV_COUNT_OFF: usize = 0x77c8;
const CASH_MGR_INV_GROUPS_OFF: usize = 0x77d0;
const CASH_INV_TAG_OFF: usize = 0x0c;
const CASH_INV_ITEMS_OFF: usize = 0x10;
const CASH_ITEMS_COUNT_OFF: usize = 0x60;
const CASH_ITEMS_GROUPS_OFF: usize = 0x68;
const CASH_ITEM_AMOUNT_OFF: usize = 0x18;
const CASH_ITEM_PARENT_OFF: usize = 0x30;
const CASH_ITEM_DEF_OFF: usize = 0x38;
const CASH_ITEM_SLOT_HASH_OFF: usize = 0x40;
const CASH_DEF_NAME_OFF: usize = 0x08;
const CASH_DEF_CAT_OFF: usize = 0x10;
const CASH_MAX_GROUPS: usize = 4096;
const CASH_SOFT_CAP: u32 = 20_000;
const CASH_MAX_SAFE: u32 = 999_999_999;
const INV_ID_JASON: u32 = 0xC000_0003;
const INV_ID_LUCIA: u32 = 0xC000_0002;
const CHAR_HASH_JASON: u32 = 0x072B_3FF4; // joaat("player_jason")
const CHAR_HASH_LUCIA: u32 = 0xD058_819F; // joaat("player_lucia")
const HASH_CURRENCY_CASH: u32 = 0x7C40_7083; // joaat("currency_cash")
const HASH_CURRENCY_CAT: u32 = 0xBE97_63A8; // joaat("currency")

/// V3 `CPedAttributeComponent` ECS Component `8` offsets (verified via `+0x0525f330`,
/// `FindAttribute` `+0x0070bb10`, `GetAttributeRank` `+0x0594f070`, `SetAttributeBaseRank`
/// `+0x018af670` and `SetAttributeXp` `+0x0105c540`).
const COMP_ATTR_ID: usize = 0x08;
const ATTR_SLOTS_OFF: usize = 0x30;
const ATTR_SLOT_COUNT: usize = 37;
const ATTR_IDX_HEALTH: usize = 0; // PA_Health
const ATTR_IDX_STAMINA: usize = 1; // PA_Stamina
const ATTR_IDX_MELEE_STAMINA: usize = 2; // PA_MeleeStamina
const ATTR_IDX_SPECIAL_ABILITY: usize = 3; // PA_SpecialAbility
const ATTR_IDX_MUSCLE: usize = 29; // SA_BodyMuscle
const ATTR_IDX_HEALTH_MAX: usize = 30; // PA_HealthMax
const ATTR_IDX_STAMINA_MAX: usize = 31; // PA_StaminaMax
const ATTR_IDX_MELEE_STAMINA_MAX: usize = 32; // PA_MeleeStaminaMax
const ATTR_IDX_SPECIAL_ABILITY_MAX: usize = 33; // PA_SpecialAbilityMax
const ATTR_IDX_SHOOTING: usize = 35; // PA_ShootingSkill
const ATTR_DEF_PTR_OFF: usize = 0x10; // def -> [+0x10] xp_table_obj -> u16[+0x10] count
const ATTR_BASE_RANK_OFF: usize = 0x18;
const ATTR_BONUS_RANK_OFF: usize = 0x1c;
const ATTR_MIN_RANK_OFF: usize = 0x20;
const ATTR_MAX_RANK_OFF: usize = 0x28;
const ATTR_XP_OFF: usize = 0x2c;

/// `[HealthComp + 0x20] + 0x7c`: player natural health recharge multiplier float
/// (written directly by `SET_PLAYER_HEALTH_RECHARGE_MULTIPLIER` `+0x04510a20` -> `+0x05b12b40`).
const HEALTH_INNER_RECHARGE_MULT_OFF: usize = 0x7c;
/// `[HealthComp + 0x20] + 0x84`: `fRechargeMaxPercentOverride` (`< 0.0` falls back to vanilla
/// ~50% single-segment cap in `GetHealthRegenCap` `+0x003871b0`; `1.0` lifts cap to 100%).
const HEALTH_INNER_RECHARGE_MAX_PCT_OFF: usize = 0x84;

/// `PedSpecialAbility` (`ECS Comp 0x41`) contains strictly **2** ability pointer slots
/// (`+0x70` = slot 0, `+0x78` = slot 1); `+0x80` stores a non-pointer sentinel (`0x00FFFFFF`).
/// `VI_GET/SET/CHARGE_SPECIAL_ABILITY` index `[comp_41 + slot*8 + 0x70]` with NO bounds check,
/// so `slot >= 2` causes an immediate Win32 AV on the title thread. Never exceed `2`.
const SPECIAL_ABILITY_SLOT_COUNT: u64 = 2;

/// Maximum rate accepted by `SET_PED_MOVE_RATE_OVERRIDE` (`+0x04be35e3` compares `[0x616264c] = 1.15f`
/// and returns immediately without writing for any value `> 1.15f`).
const MOVE_RATE_NATIVE_MAX: f32 = 1.15;

/// Guard rails for on-foot horizontal stride acceleration (`compute_stride_boost`).
const STRIDE_MIN_DT: f32 = 0.001;
const STRIDE_MAX_DT: f32 = 0.120;
const STRIDE_MIN_HORIZ: f32 = 0.008;
const STRIDE_MAX_HORIZ: f32 = 1.20;
const STRIDE_MIN_MPS: f32 = 0.35;
const STRIDE_MAX_MPS: f32 = 12.0;
const STRIDE_MAX_ABS_DZ: f32 = 0.35;
const STRIDE_MAX_SLOPE: f32 = 0.65;
const STRIDE_MAX_EXTRA_STEP: f32 = 0.45;

const NATIVE_POLL_EVERY: Duration = Duration::from_millis(400);

/// Verified RAGE 9 synchronous native hashes for `game_scarlett_master.exe` v1.0.2.1 (`1794606036`).
/// Every hash and argument slot layout was directly disassembled against the retail binary.
mod native_hash {
    // Core / protagonist
    pub(super) const PLAYER_PED_ID: u64 = 0x6471_F11F_F69D_8A77;
    pub(super) const VI_GET_PLAYER_CHARACTER_HASH: u64 = 0x6BB6_83FC_651C_CE47;
    pub(super) const INVENTORY_GET_INVENTORY_ID_FROM_PED: u64 = 0x5C09_919C_EC2D_CB5D;

    // Weapons / ammo
    pub(super) const SET_PED_INFINITE_AMMO_CLIP: u64 = 0x4943_58BE_0455_E1F9;
    pub(super) const REFILL_AMMO_IN_CURRENT_PED_WEAPON: u64 = 0x543F_AA0B_F5D5_4848;
    pub(super) const GET_CURRENT_PED_WEAPON: u64 = 0x465F_E2AB_C578_1BB4;
    pub(super) const GET_PED_AMMO_TYPE_FROM_WEAPON: u64 = 0xCD94_608B_8015_2C74;
    pub(super) const SET_PED_AMMO_BY_TYPE: u64 = 0xEE18_9281_A02E_1E0F;

    // Vehicle
    pub(super) const GET_VEHICLE_PED_IS_USING: u64 = 0xE5D1_5782_9F6B_52FE;
    /// Verified at `0x04a83e40` -> `0x04ab1610`: 0 args, returns current or last-driven vehicle (`+0x8a8`).
    pub(super) const GET_LAST_DRIVEN_VEHICLE: u64 = 0x4696_A1E6_56B0_C1F5;
    /// Verified at `0x04a82e70` -> `0x0213cc40`: 2 slots `[veh[0], veh[1]]` -> driver ped handle (0 if empty).
    pub(super) const GET_DRIVER_OF_VEHICLE: u64 = 0x9C81_75D8_D69C_4A3E;
    /// Verified at `0x03c136d0` -> `0x05872c60`: 8 slots `[ent[0], ent[1], xy, z, 0, 0, 0, f32_arg(0.0)]`.
    pub(super) const SET_ENTITY_COORDS_NO_OFFSET: u64 = 0x53E2_5C7A_DC65_CCAE;
    /// Verified at `0x04bf8ea0` -> `0x04c03010` (`cmp edi, -1` = driver seat):
    /// 5 slots `[ped[0], ped[1], veh[0], veh[1], seat_i32_as_u32_as_u64]`. 100% synchronous.
    pub(super) const SET_PED_INTO_VEHICLE: u64 = 0x61E3_F9C2_08A4_F29D;
    pub(super) const SEAT_DRIVER: u64 = u32::MAX as u64; // -1i32
    pub(super) const GET_VEHICLE_ENGINE_HEALTH: u64 = 0xBC4D_DF7E_6F24_0053;
    pub(super) const GET_VEHICLE_BODY_HEALTH: u64 = 0x81CC_3E91_BDEE_C47A;
    pub(super) const GET_VEHICLE_FUEL_STATUS: u64 = 0x9D38_25FF_88C2_ACF0;
    pub(super) const SET_ENTITY_INVINCIBLE: u64 = 0x3BD9_0347_5A3C_78C9;
    pub(super) const SET_ENTITY_PROOFS: u64 = 0x9076_F447_0511_F663;
    pub(super) const SET_VEHICLE_STRONG: u64 = 0x3607_7FC2_54CE_AAEA;
    pub(super) const SET_VEHICLE_TYRES_CAN_BURST: u64 = 0xCAEF_901A_142F_5B16;
    pub(super) const SET_VEHICLE_CAN_BE_VISIBLY_DAMAGED: u64 = 0x17EE_ABE3_B407_ECE5;
    pub(super) const SET_VEHICLE_CAN_BREAK: u64 = 0x62DC_6767_1EB5_7C32;
    pub(super) const SET_VEHICLE_CAN_DEFORM_WHEELS: u64 = 0x00D7_6C63_BC94_B752;
    pub(super) const SET_VEHICLE_EXPLODES_ON_HIGH_EXPLOSION_DAMAGE: u64 = 0x989E_1E5C_5BFD_6C63;
    pub(super) const SET_VEHICLE_WHEELS_CAN_BREAK_OFF_WHEN_BLOW_UP: u64 = 0x8654_434E_3B9D_386C;
    pub(super) const SET_VEHICLE_FIXED: u64 = 0x562E_51A9_867E_ED7D;
    pub(super) const SET_VEHICLE_ENGINE_HEALTH: u64 = 0x74B9_AB10_7423_A466;
    pub(super) const SET_VEHICLE_BODY_HEALTH: u64 = 0x0D73_985F_AA33_551B;
    pub(super) const SET_VEHICLE_PETROL_TANK_HEALTH: u64 = 0x1C41_36B3_954D_6E71;
    pub(super) const SET_VEHICLE_MIN_FUEL_FRACTION: u64 = 0x6B5A_E56C_DDA2_D72A;
    pub(super) const SET_VEHICLE_FUEL_FRACTION: u64 = 0x27AF_2B2C_B362_AC7B;
    pub(super) const SET_VEHICLE_TYRE_FIXED: u64 = 0xE96D_F8FD_94B9_3678;
    pub(super) const SET_VEHICLE_DIRT_LEVEL: u64 = 0x116E_A2F5_8A73_CB9F;
    pub(super) const WASH_DECALS_FROM_VEHICLE: u64 = 0x4DBA_312A_4981_EA48;
    pub(super) const REMOVE_DECALS_FROM_VEHICLE: u64 = 0x28D1_EA2E_EAD3_4512;
    pub(super) const SET_VEHICLE_ON_GROUND_PROPERLY: u64 = 0xFE1F_80AD_8D9C_CCDA;
    pub(super) const SET_VEHICLE_CHEAT_POWER_INCREASE: u64 = 0xAD41_E5E7_3182_066B;
    /// Verified at `0x04a8be69` -> `0x04aa60f0` -> `0x0310fa10` -> `0x03d52930`:
    /// writes `[VehComp_01 + 0x460]` clamped `-99.0..=100.0` (stock `0.0`); scales drive force
    /// (`1.0 + val * 0.01`) and top speed per-vehicle without touching shared `CHandlingData`.
    pub(super) const MODIFY_VEHICLE_TOP_SPEED: u64 = 0x8B35_3295_CA52_6C73;
    pub(super) const SET_VEHICLE_FORWARD_SPEED: u64 = 0x60ED_0918_0606_D50B;
    pub(super) const SET_VEHICLE_HAS_UNBREAKABLE_LIGHTS: u64 = 0xFD75_FA0D_36FC_7AA1;
    pub(super) const SET_PED_CAN_BE_KNOCKED_OFF_VEHICLE: u64 = 0xE4B8_83B7_859A_CA96;
    pub(super) const SET_PED_CONFIG_FLAG: u64 = 0x40BE_3B9C_E6EC_01B3;
    /// Verified at `0x04a92fe0` -> `0x00fc4fd0` -> `0x00fc5030` (`[veh, lock_state]`, `0..=20`).
    pub(super) const SET_VEHICLE_DOORS_LOCKED: u64 = 0xF8A2_AA26_6908_7595;
    /// Verified at `0x04a86480` -> `0x04aabff0` (`[veh] -> u32 [comp+0xf4c]`).
    pub(super) const GET_VEHICLE_DOOR_LOCK_STATUS: u64 = 0xB0DB_962C_3798_02EB;
    /// Verified at `0x044c9430` -> `0x01b7e0e0` -> `0x01b7e490` -> `0x012129f0` (100% synchronous,
    /// zero `scrThread` dependency; allocates `CTaskVehicleCruiseNew` + `CTaskControlVehicle`).
    /// Args: `[ped[0], ped[1], veh[0], veh[1], speed_f32_bits, driving_style_i32, p4_bool]`.
    pub(super) const TASK_VEHICLE_DRIVE_WANDER: u64 = 0x62CC_82FF_B7FE_BD6A;
    /// Verified at `0x044c9390` -> `0x044da330` -> `0x044da3a0` -> `0x002fa380`
    /// (`CTaskVehicleGotoLongrange` + `CTaskControlVehicle`, task ID `0xd3`; 100% synchronous,
    /// zero `scrThread` dependency).
    /// Args (10 slots): `[ped[0], ped[1], veh[0], veh[1], pack_xy(x,y), pack_z(z),
    /// speed_f32_bits, stop_range_f32_bits, driving_style_i32, p6_bool]`.
    pub(super) const TASK_VEHICLE_DRIVE_TO_COORD_LONGRANGE: u64 = 0x69A0_F5D6_F760_0D04;
    /// Verified at `0x044bd630` -> `0x044f7490` -> `0x044f74c0` -> `0x05c79e80` (gentle task clear:
    /// aborts `CPedTaskManager` priorities `0..=5` while keeping the player seated in the vehicle;
    /// 100% synchronous, zero `scrThread` dependency).
    /// Args: `[ped[0], ped[1], b_clear_motion]`.
    pub(super) const CLEAR_PED_TASKS: u64 = 0xE950_0D32_1E10_C3ED;
    /// Default normal-traffic driving style hardcoded on `0x01b7e18c` / `0x01b7e263` fast path
    /// (`DF_StopForCars | DF_StopForPeds | DF_StopAtLights (0x80) | 0x104000`).
    pub(super) const AUTO_DRIVE_STYLE_NORMAL: u64 = 0x0010_4083;
    /// Verified GTA 6 engine ignore-red-lights + swerve-around-cars driving style (`0x143a66c1e`,
    /// `0x143c7431a`, `0x1449c7a4a`, `0x142f217a0`): clears `DF_StopAtLights (0x80)` and sets
    /// `DF_SwerveAroundAllCars (0x04)` while keeping road-following (`0x104000 | 0x01 | 0x02`)
    /// so short A/B benchmark loops stay ~45-70s/lap with minimal red-light phase noise.
    pub(super) const AUTO_DRIVE_STYLE_BENCH: u64 = 0x0010_4007;
    /// Verified at `0x0056085d` (`IsPedImmuneToKnockOff`) + `0x01267470`:
    /// `CPedConfigFlag 1107` (`0x453`, `[comp+0x9a] & 0x08`) paired with
    /// `SET_PED_CAN_BE_KNOCKED_OFF_VEHICLE(ped, 1)` makes knock-off/ejection immunity
    /// unconditional even on high-speed frontal impacts and rollovers.
    pub(super) const PED_CONFIG_FLAG_ANTI_EJECT: u64 = 1107;
    /// Verified at `0x0385e800` (`CanPedJackPed`, called by all 8 AI drag/jack task gates):
    /// `test byte [CPedConfigFlags + 0x2f], 0x20` (`(0x2f - 0x10) * 8 + 5 = 253`) returns `0`
    /// immediately to block NPCs and police from dragging the player out of any vehicle
    /// (including convertibles/motorbikes). Verified allowed by all 4 `0x01267470` guard tables.
    pub(super) const PED_CONFIG_FLAG_DONT_DRAG_OUT: u64 = 253;
    /// `CARLOCK_UNLOCKED = 1` (safe default restore state).
    pub(super) const CARLOCK_UNLOCKED: u32 = 1;
    /// `CARLOCK_CANNOT_ENTER = 10` (`0x0a`): verified across all 75 `+0xf4c` references in
    /// retail `.text`: blocks normal entry (`0xd66510`), forced/smash entry (`0xd66770`),
    /// jacking (`0x6035a0`), and AI enter probe (`0x3ffe60`), while `CanPedExitVehicle`
    /// (`0x036fe7d0`) and `0x0381d730` ONLY block `lockState == 4` (never `10`), so the
    /// player can always exit normally with Y/F; on exit we immediately restore `CARLOCK_UNLOCKED`.
    pub(super) const CARLOCK_CANNOT_ENTER: u32 = 10;

    // Wanted / Weather (synchronous, verified against retail 1.0.2.1 handlers)
    /// Verified at `0x03e91db0` -> `0x03e952c0` -> `0x02367480(ped, level, 1, 1, 1)`.
    /// Args: `[ped[0], ped[1], level as u64]`. Handles `0` (clear), raise, and lower.
    pub(super) const SET_PED_WANTED_LEVEL: u64 = 0x88C9_7E5E_37D8_2C5F;
    /// Verified at `0x03e920d0` -> `0x03e950f0` -> `0x02371e60(idx, force_flag)`.
    /// Args: `[name_hash, immediate, persist, transition, time_f32_bits, force_flag, clear_wetness]`.
    pub(super) const SET_WEATHER_TYPE: u64 = 0x01F6_A4A5_A6E8_B0E5;
    /// Verified at `0x03e92150` -> `0x03e950e0` -> writes `f32` to `0x0ab46410` (`< 0.0` disables override).
    pub(super) const SET_RAIN: u64 = 0xA0A8_2DD5_D52B_BF6E;
    /// Verified at `0x03e91fc0` -> `0x03e95250` -> `0x023721a0(paused)`.
    pub(super) const SET_WEATHER_PAUSED: u64 = 0x247E_EB50_28B5_3208;
    /// Verified at `0x03e83470` -> `0x03eb8510` -> `0x02370c10`.
    pub(super) const CLEAR_WEATHER_TYPE_PERSIST: u64 = 0xECE1_B516_27A2_01A3;
    /// Verified at `0x03e830b0` -> `0x03eb87d0` -> `0x02372030`.
    pub(super) const CLEAR_OVERRIDE_WEATHER: u64 = 0x9001_C33C_7F5C_670E;

    // Skills / attributes / vitals
    pub(super) const SET_PED_ACCURACY: u64 = 0xE2B6_2149_8510_47A3;
    pub(super) const SET_PLAYER_LOCAL_ACCURACY_FLOOR_MODIFIER: u64 = 0x0431_9582_B159_6E77;
    pub(super) const SET_STAMINA_DEPLETION_MULTIPLIER: u64 = 0x7A27_6DB4_10A5_C2DD;
    pub(super) const SET_STAMINA_RECHARGE_MULTIPLIER: u64 = 0xC575_4B5B_CBA3_6066;
    pub(super) const RESTORE_PED_STAMINA: u64 = 0x7640_5DE0_98A9_7F2F;
    pub(super) const SET_PED_MAX_TIME_UNDERWATER: u64 = 0xD726_1ADD_945B_D73A;
    pub(super) const SET_PED_MAX_TIME_IN_WATER: u64 = 0xF99D_EEC2_BC37_AE96;
    pub(super) const SET_PED_MOVE_RATE_OVERRIDE: u64 = 0x5AF5_C62E_F7A4_07F0;
    pub(super) const SET_PLAYER_HEALTH_RECHARGE_MULTIPLIER: u64 = 0x1430_8F21_7766_3DBB;
    /// Verified at `0x04bd74c2` -> `0x04be2830`: args `[ped[0], ped[1], f32_arg(pct)]` (`1.0` = 100%,
    /// `-1.0` = restore vanilla ~50% cap) writing `[HealthInner + 0x84]`.
    pub(super) const SET_PLAYER_HEALTH_RECHARGE_MAX_PERCENT: u64 = 0xDAF0_7979_EB8F_CFB3;
    pub(super) const VI_CHARGE_SPECIAL_ABILITY: u64 = 0x8C63_A232_9E25_363C;
    pub(super) const VI_SET_SPECIAL_ABILITY_CHARGE: u64 = 0x74C5_D2DA_F356_C98E;
    pub(super) const VI_GET_SPECIAL_ABILITY_CHARGE: u64 = 0xCB46_5154_10D6_6217;
    pub(super) const GET_ATTRIBUTE_RANK: u64 = 0xD6FB_F21F_5B37_1DC1;
    pub(super) const SET_ATTRIBUTE_BASE_RANK: u64 = 0xA2B8_2B1A_A25E_D1FD;
    pub(super) const VI_GET_PED_VITAL: u64 = 0x8A0D_0444_46E8_FB87;
    pub(super) const VI_GET_PED_VITAL_MAX: u64 = 0x9B2B_5774_6024_69A3;
    pub(super) const VI_SET_PED_VITAL: u64 = 0xC335_7AF4_A6E5_DEC9;

    pub(super) const AMMO_TYPE_HASHES: [u32; 8] = [
        0x743D_4F54, // AMMO_PISTOL
        0x0D05_319F, // AMMO_RIFLE
        0x6C7D_23B8, // AMMO_SMG
        0x9008_3D3B, // AMMO_SHOTGUN
        0x4C98_087B, // AMMO_SNIPER
        0x6435_6159, // AMMO_REVOLVER
        0x6AA1_343F, // AMMO_MG
        0x5633_F9D5, // AMMO_MOLOTOV
    ];
}

// ============================================================================
// AOB verification signatures (exact bytes from game_scarlett_master.exe 1.0.2.1)
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub(crate) struct AobSite {
    pub(crate) name: &'static str,
    pub(crate) rva: usize,
    pub(crate) pattern: &'static [Option<u8>],
}

macro_rules! aob_byte {
    (_) => {
        None
    };
    ($b:expr) => {
        Some($b)
    };
}

macro_rules! aob {
    ($($tok:tt),+ $(,)?) => {
        &[$(aob_byte!($tok)),+]
    };
}

const AOB_TIMER_MODE: AobSite = AobSite {
    name: "TIMER_MODE",
    rva: 0x0222_6615,
    pattern: aob![0x8b, 0x05, 0x95, 0x12, 0x95, 0x08, 0xc5, 0xf8, 0x2e, 0xf0],
};
const AOB_TIMER_SCALE: AobSite = AobSite {
    name: "TIMER_SCALE",
    rva: 0x0222_665b,
    pattern: aob![
        0xc5, 0xfa, 0x10, 0x15, 0xa1, 0x22, 0xbb, 0x04, 0xc5, 0xfa, 0x10, 0x0d, 0x9d, 0x22, 0xbb,
        0x04, 0x85, 0xc0, 0x74, 0x1a, 0xc5, 0xfa, 0x5f, 0xc7
    ],
};
const AOB_TIMER_STORE: AobSite = AobSite {
    name: "TIMER_STORE",
    rva: 0x0222_66ad,
    pattern: aob![0xc5, 0x7a, 0x11, 0x05, 0xcb, 0xf4, 0xbc, 0x04],
};
const AOB_CLOCK_HMS: AobSite = AobSite {
    name: "CLOCK_HMS",
    rva: 0x0036_2140,
    pattern: aob![
        0xc5, 0xfb, 0x10, 0x0d, 0x8c, 0xac, 0x7f, 0x0a, 0xc5, 0xea, 0x2a, 0x05, 0x80, 0xac, 0x7f,
        0x0a, 0xb9, 0x70, 0x40, 0x66, 0x59, 0x45, 0x31, 0xc0
    ],
};
const AOB_CLOCK_PAUSED: AobSite = AobSite {
    name: "CLOCK_PAUSED",
    rva: 0x0301_3890,
    pattern: aob![
        0x8a, 0x05, 0x9b, 0xc7, 0x2c, 0x06, 0x0a, 0x05, 0xc4, 0x0c, 0xff, 0x04, 0x24, 0x01, 0xc3
    ],
};
const AOB_WEATHER_CNT: AobSite = AobSite {
    name: "WEATHER_CNT",
    rva: 0x0237_1e66,
    pattern: aob![0x39, 0x0d, 0x14, 0x40, 0x7d, 0x08, 0x76, 0x4f],
};
const AOB_WEATHER_SET: AobSite = AobSite {
    name: "WEATHER_SET",
    rva: 0x0237_1e9b,
    pattern: aob![
        0x89, 0x3d, 0xef, 0x42, 0x7d, 0x08, 0x89, 0x3d, 0xed, 0x42, 0x7d, 0x08, 0x89, 0x3d, 0x1f,
        0x43, 0x7d, 0x08, 0xe8, 0xfe, 0xef, 0xff, 0xff, 0x40, 0x80
    ],
};
/// Prologue of `CWeather::SetWeatherNow` (`0x02371e60`) for direct safe title-thread fallback.
const AOB_WEATHER_SET_PROLOGUE: AobSite = AobSite {
    name: "WEATHER_SET_PROLOGUE",
    rva: 0x0237_1e60,
    pattern: aob![
        0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x39, 0x0d, 0x14, 0x40, 0x7d, 0x08, 0x76, 0x4f
    ],
};
/// `CWeather::FindWeatherTypeByHash` (`0x01cd5238`): reads `0xab45e80` count and `0xab45eb8` array ptr.
const AOB_WEATHER_TYPES_PTR: AobSite = AobSite {
    name: "WEATHER_TYPES_PTR",
    rva: 0x01cd_5238,
    pattern: aob![
        0x8b, 0x15, 0x42, 0x0c, 0xe7, 0x08, 0xb8, 0xff, 0xff, 0xff, 0xff, 0x48, 0x85, 0xd2, 0x74,
        0x1b, 0x4c, 0x8b, 0x0d, 0x69, 0x0c, 0xe7, 0x08
    ],
};
/// `CWeather::FindWeatherTypeByHash` alias-remap prologue (`0x01cd5210`): reads `0xab45ed4` count and `0xab45ed8` pair ptr.
const AOB_WEATHER_ALIAS: AobSite = AobSite {
    name: "WEATHER_ALIAS",
    rva: 0x01cd_5210,
    pattern: aob![
        0x8b, 0x05, 0xbe, 0x0c, 0xe7, 0x08, 0x48, 0x85, 0xc0, 0x74, 0x1d, 0x48, 0x8b, 0x15, 0xb6,
        0x0c, 0xe7, 0x08
    ],
};
/// Prologue of `CWeather::ClearForceWeather` (`0x02370e70`).
const AOB_WEATHER_CLEAR_FORCE: AobSite = AobSite {
    name: "WEATHER_CLEAR_FORCE",
    rva: 0x0237_0e70,
    pattern: aob![
        0x48, 0x83, 0xec, 0x28, 0xc5, 0xf0, 0x57, 0xc9, 0xb9, 0xff, 0xff, 0xff, 0xff, 0x41, 0xb0,
        0x01, 0xc7, 0x05, 0x42, 0x53, 0x7d, 0x08, 0xff, 0xff, 0xff, 0xff
    ],
};
/// Precipitation rain global override check (`0x00e5faeb`): compares `0.0f` vs `[0x09e6ffd0]`
/// immediately ahead of snow emitter hash `0x62f8544c`.
const AOB_RAIN_GLOBAL_OVR: AobSite = AobSite {
    name: "RAIN_GLOBAL_OVR",
    rva: 0x00e5_faeb,
    pattern: aob![
        0xc5, 0xf8, 0x57, 0xc0, 0xc5, 0xf8, 0x2e, 0x05, 0xd9, 0x04, 0x01, 0x09, 0x0f, 0x83, 0x83,
        0xfe, 0xff, 0xff, 0xe9, 0x83, 0xfe, 0xff, 0xff, 0xb9, 0x4c, 0x54, 0xf8, 0x62
    ],
};
/// Precipitation emitter `[4]` snow override read (`0x00e5f985`): loads `[0x09e6ffd8]` & `[0x0ab4a054]`.
const AOB_SNOW_EMITTER_OVR: AobSite = AobSite {
    name: "SNOW_EMITTER_OVR",
    rva: 0x00e5_f985,
    pattern: aob![
        0xc5, 0xfa, 0x10, 0x05, 0x4b, 0x06, 0x01, 0x09, 0xc5, 0xfa, 0x10, 0x15, 0xbf, 0xa6, 0xce,
        0x09, 0xc5, 0xc0, 0x57, 0xff, 0xbb, 0xff, 0xff, 0xff, 0xff
    ],
};
/// `CWeather` snow override read (`0x01f6d020`): loads `[0x0ab46408]` (`SNOW_OVR`) & `[0x0ab46190]`.
const AOB_SNOW_OVR: AobSite = AobSite {
    name: "SNOW_OVR",
    rva: 0x01f6_d020,
    pattern: aob![
        0x48, 0x83, 0xec, 0x28, 0xc5, 0xfa, 0x10, 0x05, 0xdc, 0x93, 0xbd, 0x08, 0xc5, 0xf0, 0x57,
        0xc9, 0xc5, 0xf8, 0x2e, 0xc1, 0x73, 0x5e, 0x8b, 0x0d, 0x54, 0x91, 0xbd, 0x08
    ],
};
/// `CFallenSnow` per-frame update dispatch (`0x00f6c919`): loads `[0x092e32c8]` & calls `0x00f6d270`.
const AOB_FALLEN_SNOW_MGR: AobSite = AobSite {
    name: "FALLEN_SNOW_MGR",
    rva: 0x00f6_c919,
    pattern: aob![
        0x48, 0x8b, 0x0d, 0xa8, 0x69, 0x37, 0x08, 0xe8, 0x4b, 0x09, 0x00, 0x00, 0x48, 0x8b, 0x0d,
        0xa4, 0x62, 0x9b, 0x09, 0x48, 0x85, 0xc9, 0x74, 0x05
    ],
};
/// Built-in `1x1x6` pure white `Texture2DArray` (`tag=0x61`) store (`0x05bfeed5`) -> `[0x075eac58]`.
const AOB_WHITE_TEX2DARRAY: AobSite = AobSite {
    name: "WHITE_TEX2DARRAY",
    rva: 0x05bf_eed5,
    pattern: aob![
        0x48, 0x89, 0x05, 0x7c, 0xbd, 0x9e, 0x01, 0x41, 0xb6, 0x02, 0xbf, 0x0c, 0x00, 0x00, 0x00,
        0xb0, 0xff, 0xb2, 0x1c, 0x41, 0xb8, 0x01, 0x00, 0x00, 0x00
    ],
};
/// `CSnowTracks` material lookup (`0x006dbad0`): loads `[0x091884f8]`, `mat_cnt (+0xe0)` & `mat_ptr (+0xd8)`.
const AOB_SNOW_TRACKS_MAT: AobSite = AobSite {
    name: "SNOW_TRACKS_MAT",
    rva: 0x006d_bad0,
    pattern: aob![
        0x48, 0x8b, 0x05, 0x21, 0xca, 0xaa, 0x08, 0x44, 0x0f, 0xb7, 0x88, 0xe0, 0x00, 0x00, 0x00,
        0x48, 0x8b, 0x80, 0xd8, 0x00, 0x00, 0x00
    ],
};
/// `CSnowTracks` per-frame profile copy (`0x050ed9d4`): loads `prof_obj (+0x318)`, count `+0x8`, array `+0x0`.
const AOB_SNOW_TRACKS_PROF: AobSite = AobSite {
    name: "SNOW_TRACKS_PROF",
    rva: 0x050e_d9d4,
    pattern: aob![
        0x4c, 0x8b, 0xb3, 0x18, 0x03, 0x00, 0x00, 0x41, 0x0f, 0xb7, 0x4e, 0x08, 0x4d, 0x8b, 0x0e,
        0xba, 0x70, 0x08, 0x00, 0x00, 0x48, 0x39, 0xc8, 0x48
    ],
};
const AOB_LOCAL_PED: AobSite = AobSite {
    name: "LOCAL_PED",
    rva: 0x0301_19e7,
    pattern: aob![
        0x48, 0x8b, 0x35, 0x4a, 0x54, 0xb4, 0x07, 0x48, 0x85, 0xf6, 0x74, 0x0f, 0x8b, 0x8e, 0x9c,
        0x00, 0x00, 0x00
    ],
};
const AOB_HEALTH_ECS: AobSite = AobSite {
    name: "HEALTH_ECS",
    rva: 0x0504_9640,
    pattern: aob![
        0xb8, 0x11, 0x05, 0x00, 0x00, 0x48, 0x8d, 0x15, 0x64, 0x5d, 0xb7, 0x05, 0xc4, 0xe2, 0x78,
        0xf7, 0xc1, 0x4c, 0x69, 0xc0, 0x38, 0x02, 0x00, 0x00
    ],
};
const AOB_HEALTH_CHAIN: AobSite = AobSite {
    name: "HEALTH_CHAIN",
    rva: 0x01a5_96e8,
    pattern: aob![0x48, 0x8b, 0x40, 0x20, 0x48, 0x8b, 0x40, 0x68, 0x48, 0x83, 0xc4, 0x28],
};
const AOB_METER_ENCODE: AobSite = AobSite {
    name: "METER_ENCODE",
    rva: 0x00d5_dde9,
    pattern: aob![
        0xc4, 0xe3, 0x7b, 0xf0, 0x50, 0x08, 0x12, 0xc5, 0xf9, 0x7e, 0xc1, 0xf7, 0xd1, 0xc4, 0x63,
        0x7b, 0xf0, 0xc1, 0x10, 0x89, 0xd1, 0x80, 0xe1, 0x0f, 0x80, 0xc1, 0x02, 0x41, 0xd3, 0xc8,
        0x41, 0x31, 0xd0, 0x44
    ],
};
const AOB_ECS_COMP_2A: AobSite = AobSite {
    name: "ECS_COMP_2A",
    rva: 0x04ed_a714,
    pattern: aob![
        0x0f, 0xaf, 0x0d, 0xb1, 0x47, 0xce, 0x05, 0x48, 0x8b, 0x05, 0xb6, 0x47, 0xce, 0x05, 0x83,
        0xc1, 0x2a, 0x0f, 0xb7, 0x04, 0x48, 0x48, 0x3d, 0xff
    ],
};
const AOB_ECS_COMP_44: AobSite = AobSite {
    name: "ECS_COMP_44",
    rva: 0x050d_be64,
    pattern: aob![
        0x0f, 0xaf, 0x0d, 0x61, 0x30, 0xae, 0x05, 0x48, 0x8b, 0x05, 0x66, 0x30, 0xae, 0x05, 0x83,
        0xc1, 0x44, 0x0f, 0xb7, 0x04, 0x48, 0x48, 0x3d, 0xff
    ],
};
const AOB_ECS_COMP_4A: AobSite = AobSite {
    name: "ECS_COMP_4A",
    rva: 0x04f6_8b94,
    pattern: aob![
        0x0f, 0xaf, 0x0d, 0x31, 0x63, 0xc5, 0x05, 0x48, 0x8b, 0x05, 0x36, 0x63, 0xc5, 0x05, 0x83,
        0xc1, 0x4a, 0x0f, 0xb7, 0x04, 0x48, 0x48, 0x3d, 0xff
    ],
};
const AOB_WANTED_MAX: AobSite = AobSite {
    name: "WANTED_MAX",
    rva: 0x0582_f086,
    pattern: aob![
        0x89, 0x0d, 0x40, 0x16, 0x7f, 0x04, 0x83, 0xf9, 0x06, 0x7c, 0x13, 0x8b, 0x0d, 0x25, 0x5c,
        0x61, 0x04, 0x89, 0x0d, 0x2b, 0x16, 0x7f, 0x04
    ],
};
const AOB_SET_WANTED: AobSite = AobSite {
    name: "SET_WANTED",
    rva: RVA_SET_WANTED,
    pattern: aob![
        0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xec,
        0xd8, 0x01, 0x00, 0x00, 0x48, 0x89, 0xce, 0x85, 0xd2, 0x0f, 0x84, 0xf9, 0x00, 0x00, 0x00,
        0x48, 0x85, 0xf6, 0x0f, 0x84, 0x70, 0x02, 0x00, 0x00, 0x8b, 0x9e, 0x9c, 0x00, 0x00, 0x00,
        0x40, 0x8a, 0xac
    ],
};
/// Verifies `mov rax, [rip+0x080f8211]` (`+0x0a94_b7a8` = `RELATIONSHIP_MGR`) inside `SetTier`.
const AOB_REL_SET_TIER: AobSite = AobSite {
    name: "REL_SET_TIER",
    rva: 0x0285_3590,
    pattern: aob![
        0x48, 0x8b, 0x05, 0x11, 0x82, 0x0f, 0x08, 0x48, 0x85, 0xc0, 0x74, 0x2b, 0x80, 0xb8, 0x90,
        0x01, 0x00, 0x00, 0x00, 0x75, 0x22, 0x80, 0xb8, 0x91, 0x01, 0x00, 0x00, 0x00, 0x75, 0x19,
        0x39, 0x88, 0x94, 0x01, 0x00, 0x00, 0x74, 0x11, 0x89, 0x88, 0x94, 0x01, 0x00, 0x00
    ],
};
const AOB_UNPACK_WORLD_POS: AobSite = AobSite {
    name: "UNPACK_WORLD_POS",
    rva: 0x04dc_3790,
    pattern: aob![
        0xc5, 0xf9, 0x6f, 0x01, 0xc5, 0xf9, 0x69, 0xc8, 0xc5, 0xf1, 0x72, 0xe1, 0x10, 0xc5, 0xf8,
        0x5b, 0xc9, 0xc5, 0xf1, 0xc6, 0xc9, 0x03, 0xc4, 0xe2, 0x79, 0x98, 0x0d, 0xe1, 0x64, 0x39,
        0x01, 0xc5, 0xf8, 0x29, 0x0a, 0xc3
    ],
};
const AOB_SETPOS_PACK: AobSite = AobSite {
    name: "SETPOS_PACK",
    rva: 0x052a_e190,
    pattern: aob![
        0xc4, 0xe2, 0x79, 0x18, 0x0d, 0xf7, 0xc0, 0xea, 0x00, 0xc4, 0xe2, 0x79, 0x18, 0x1d, 0x36,
        0x8d, 0xd1, 0x00, 0xc5, 0xf8, 0x28, 0x07, 0xc5, 0xf8, 0x53, 0xd1, 0xc4, 0xe2, 0x69, 0xbc,
        0xd9
    ],
};
const AOB_GET_CUR_VEH: AobSite = AobSite {
    name: "GET_CUR_VEH",
    rva: 0x04dd_7510,
    pattern: aob![
        0x48, 0x83, 0xec, 0x28, 0xe8, 0x27, 0x00, 0x00, 0x00, 0x48, 0x85, 0xc0, 0x74, 0x0f, 0xf6,
        0x40, 0x10, 0x20, 0x74, 0x09, 0x48, 0x8b, 0x80, 0x98, 0x08, 0x00, 0x00
    ],
};
const AOB_ECS_COMP_47: AobSite = AobSite {
    name: "ECS_COMP_47",
    rva: 0x04dd_7554,
    pattern: aob![
        0x0f, 0xaf, 0x0d, 0x71, 0x79, 0xde, 0x05, 0x48, 0x8b, 0x05, 0x76, 0x79, 0xde, 0x05, 0x83,
        0xc1, 0x47, 0x0f, 0xb7, 0x04, 0x48, 0x48, 0x3d, 0xff
    ],
};
const AOB_PHINST_SETMAT: AobSite = AobSite {
    name: "PHINST_SETMAT",
    rva: 0x0506_e5d5,
    pattern: aob![
        0xc5, 0xf8, 0x29, 0x6e, 0x50, 0xc5, 0xf8, 0x29, 0x86, 0x80, 0x00, 0x00, 0x00, 0xbd, 0xff,
        0xff, 0xff, 0xff
    ],
};
const AOB_PHMAT_SYNC: AobSite = AobSite {
    name: "PHMAT_SYNC",
    rva: 0x051d_2b04,
    pattern: aob![
        0xc6, 0x81, 0xd0, 0x00, 0x00, 0x00, 0x01, 0xc4, 0xc1, 0x7c, 0x10, 0x00, 0xc4, 0xc1, 0x7c,
        0x10, 0x48, 0x20
    ],
};
const AOB_ECS_DIRTY: AobSite = AobSite {
    name: "ECS_DIRTY",
    rva: 0x04e2_9d60,
    pattern: aob![
        0xb8, 0x11, 0x05, 0x00, 0x00, 0x48, 0x8d, 0x15, 0x44, 0x56, 0xd9, 0x05, 0xc4, 0xe2, 0x78,
        0xf7, 0xc1, 0x4c, 0x69, 0xc0, 0x38, 0x02, 0x00, 0x00
    ],
};
const AOB_CASH_MANAGER: AobSite = AobSite {
    name: "CASH_MANAGER",
    rva: 0x00a2_8872,
    pattern: aob![
        0x48, 0x8b, 0x0d, 0x5f, 0xa3, 0xef, 0x09, 0x89, 0xfa, 0x48, 0x89, 0xc3, 0xe8, 0xcd, 0xc4,
        0x11, 0x00, 0x48, 0x85, 0xc0, 0x0f, 0x84, 0x91, 0x00
    ],
};
const AOB_ATTR_COMP: AobSite = AobSite {
    name: "ATTR_COMP",
    rva: 0x0525_f330,
    pattern: aob![
        0x89, 0xc8, 0x25, 0x00, 0x00, 0x3e, 0x00, 0x3d, 0x00, 0x00, 0x06, 0x00, 0x75, 0x23, 0x81,
        0xe1, 0xff, 0xff, 0x01, 0x00, 0x0f, 0xaf, 0x0d, 0x81, 0xfb, 0x95, 0x05, 0x48, 0x8b, 0x05,
        0x86, 0xfb, 0x95, 0x05, 0x83, 0xc1, 0x08, 0x0f, 0xb7, 0x04, 0x48, 0x48, 0x3d, 0xff
    ],
};
const AOB_VEH_GRID_REF: AobSite = AobSite {
    name: "VEH_GRID_REF",
    rva: 0x04ab_37ef,
    pattern: aob![
        0x48, 0x8b, 0x0d, 0x4a, 0x91, 0xf3, 0x05, 0x48, 0x8d, 0x54, 0x24, 0x50, 0x4c, 0x8d, 0x4c,
        0x24, 0x60, 0xc5, 0xf8, 0x28, 0xd6, 0xc6, 0x44, 0x24
    ],
};
const AOB_VEH_SPATIAL_QUERY: AobSite = AobSite {
    name: "VEH_SPATIAL_QUERY",
    rva: RVA_VEH_SPATIAL_QUERY_FN,
    pattern: aob![
        0x48, 0x83, 0xec, 0x58, 0xc4, 0xe2, 0x79, 0x18, 0xc2, 0x4c, 0x8d, 0x44, 0x24, 0x40, 0x8b,
        0x84, 0x24, 0x80, 0x00, 0x00
    ],
};
const AOB_ENT_TO_HANDLE: AobSite = AobSite {
    name: "ENT_TO_HANDLE",
    rva: RVA_ENT_TO_HANDLE_FN,
    pattern: aob![
        0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x38, 0xc5, 0xf8, 0x57, 0xc0, 0x48, 0x89,
        0xd6, 0x48, 0x89, 0xcf, 0xc5, 0xf8, 0x29, 0x44, 0x24
    ],
};
const AOB_HANDLE_TO_VEH: AobSite = AobSite {
    name: "HANDLE_TO_VEH",
    rva: RVA_HANDLE_TO_VEH_FN,
    pattern: aob![
        0x56, 0x48, 0x83, 0xec, 0x20, 0xe8, 0x76, 0x22, 0x70, 0xff, 0x48, 0x85, 0xc0, 0x74, 0x1e,
        0x48, 0x89, 0xc6, 0x48, 0x8b, 0x00, 0xba, 0xa9, 0xaa
    ],
};
const AOB_VEH_IS_MISSION: AobSite = AobSite {
    name: "VEH_IS_MISSION",
    rva: RVA_VEH_IS_MISSION_FN,
    pattern: aob![
        0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89, 0xce, 0x89, 0xd1, 0xe8, 0xc1, 0x9c, 0xd4, 0xff,
        0x48, 0x85, 0xc0, 0x74, 0x18, 0x48, 0x05, 0x80, 0x06
    ],
};
const AOB_HEALTH_REGEN_MAX_PCT: AobSite = AobSite {
    name: "HEALTH_REGEN_MAX_PCT",
    rva: 0x0038_71d5,
    pattern: aob![
        0x48, 0x8b, 0x48, 0x20, 0xc5, 0xf8, 0x57, 0xc0, 0xc5, 0xfa, 0x10, 0xb1, 0x84, 0x00, 0x00,
        0x00, 0xc5, 0xf8, 0x2e, 0xf0
    ],
};
const AOB_VEH_BASE_COMP: AobSite = AobSite {
    name: "VEH_BASE_COMP",
    rva: RVA_VEH_BASE_COMP_FN,
    // Full `GetVehComp_01` body verifying tag `0x40000`, stride/idx/store RIP operands, `inc ecx`
    // (`comp_id = 1`), and `+0x10/+0x18` element stride/base offsets.
    pattern: aob![
        0x89, 0xc8, 0x25, 0x00, 0x00, 0x3e, 0x00, 0x3d, 0x00, 0x00, 0x04, 0x00, 0x75, 0x33, 0x81,
        0xe1, 0xff, 0xff, 0x01, 0x00, 0x0f, 0xaf, 0x0d, 0xb9, 0x65, 0xe0, 0x05, 0x48, 0x8b, 0x05,
        0xbe, 0x65, 0xe0, 0x05, 0xff, 0xc1, 0x0f, 0xb7, 0x04, 0x48, 0x48, 0x3d, 0xff, 0xff, 0x00,
        0x00, 0x74, 0x11, 0x48, 0x8b, 0x0d, 0xb9, 0x65, 0xe0, 0x05, 0x48, 0x0f, 0xaf, 0x41, 0x18,
        0x48, 0x03, 0x41, 0x10, 0xc3
    ],
};
const AOB_VEH_TOP_SPEED_WRITE: AobSite = AobSite {
    name: "VEH_TOP_SPEED_WRITE",
    rva: RVA_VEH_TOP_SPEED_WRITE,
    // Verifies `[VehComp_01 + 0x460]` top-speed write operand.
    pattern: aob![
        0xc5, 0xfa, 0x10, 0x81, 0x60, 0x04, 0x00, 0x00, 0xc5, 0xf8, 0x2e, 0xc1, 0x75, 0x03, 0x7a,
        0x01, 0xc3, 0xc5, 0xfa, 0x11, 0x89, 0x60, 0x04, 0x00, 0x00, 0xc3
    ],
};
const AOB_VEH_GRAVITY_WRITE: AobSite = AobSite {
    name: "VEH_GRAVITY_WRITE",
    rva: RVA_VEH_GRAVITY_WRITE,
    // Verifies `[VehComp_01 + 0x448]` `m_fGravity` write operand.
    pattern: aob![
        0xc5, 0xc2, 0x59, 0xc6, 0xc5, 0xf8, 0x28, 0x74, 0x24, 0x20, 0xc5, 0xf8, 0x28, 0x7c, 0x24,
        0x30, 0xc5, 0xfa, 0x11, 0x86, 0x48, 0x04, 0x00, 0x00
    ],
};
const AOB_VEH_PHYS_COMP: AobSite = AobSite {
    name: "VEH_PHYS_COMP",
    rva: RVA_VEH_PHYS_COMP_FN,
    // Full `GetVehPhysComp` body verifying tag `0x40000`, stride/idx/store RIP operands,
    // `add ecx, 0xc` (`comp_id = 0x0c`), and `+0xc0/+0xc8` element stride/base offsets.
    pattern: aob![
        0x89, 0xc8, 0x25, 0x00, 0x00, 0x3e, 0x00, 0x3d, 0x00, 0x00, 0x04, 0x00, 0x75, 0x3a, 0x81,
        0xe1, 0xff, 0xff, 0x01, 0x00, 0x0f, 0xaf, 0x0d, 0xb9, 0xb2, 0xcf, 0x05, 0x48, 0x8b, 0x05,
        0xbe, 0xb2, 0xcf, 0x05, 0x83, 0xc1, 0x0c, 0x0f, 0xb7, 0x04, 0x48, 0x48, 0x3d, 0xff, 0xff,
        0x00, 0x00, 0x74, 0x17, 0x48, 0x8b, 0x0d, 0xb8, 0xb2, 0xcf, 0x05, 0x48, 0x0f, 0xaf, 0x81,
        0xc8, 0x00, 0x00, 0x00, 0x48, 0x03, 0x81, 0xc0, 0x00, 0x00, 0x00, 0xc3
    ],
};
const AOB_VEH_PERF_WRITE: AobSite = AobSite {
    name: "VEH_PERF_WRITE",
    rva: RVA_VEH_PERF_WRITE_FN,
    pattern: aob![
        0xc5, 0xfc, 0x10, 0x02, 0xc5, 0xfc, 0x11, 0x41, 0x40, 0xc6, 0x41, 0x61, 0x01, 0xc5, 0xf8,
        0x77, 0xc3
    ],
};
const AOB_VEH_PHYS_F4_LOAD: AobSite = AobSite {
    name: "VEH_PHYS_F4_LOAD",
    rva: RVA_VEH_PHYS_F4_LOAD,
    // Verifies wheel traction loop loads `f4 = [rdi + 0x10]` (`PhysComp_0c + 0x88`, persistent
    // `+0xc8`) into `xmm2` and passes it to `0x4731b0 -> 0x3839a70`.
    pattern: aob![
        0xc5, 0xfa, 0x10, 0x57, 0x10, 0x4c, 0x8b, 0x8e, 0x78, 0x11, 0x00, 0x00, 0x48, 0x81, 0xc6,
        0xe0, 0x0a, 0x00, 0x00, 0x48, 0x89, 0xc2, 0xc7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x80, 0xbf,
        0x48, 0x89, 0xf1, 0xe8, 0xd0, 0x9b, 0x1d, 0xfb
    ],
};
const AOB_VEH_TIRE_GRIP_F4: AobSite = AobSite {
    name: "VEH_TIRE_GRIP_F4",
    rva: RVA_VEH_TIRE_GRIP_F4,
    pattern: aob![
        0xc5, 0xf8, 0x2e, 0xc2, 0x76, 0x1b, 0xc4, 0xe2, 0x79, 0x18, 0x05, 0xd9, 0xd3, 0x78, 0x02,
        0xc4, 0xe2, 0x79, 0x18, 0xd2, 0xc5, 0xc0, 0x5c, 0xc8, 0xc4, 0xe2, 0x71, 0xa8, 0xd7, 0xc5,
        0xf8, 0x5d, 0xfa
    ],
};

// ============================================================================
// Memory safety guards (`VirtualQuery` + `Read/WriteProcessMemory`)
// ============================================================================

pub(crate) fn is_valid_user_range(addr: usize, len: usize) -> bool {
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

pub(crate) fn can_read(addr: usize, len: usize) -> bool {
    check_pages(addr, len, false)
}

pub(crate) fn can_write(addr: usize, len: usize) -> bool {
    check_pages(addr, len, true)
}

/// Returns the non-zero `AllocationBase` if `[addr, addr + len)` lies entirely within one
/// committed `MEM_PRIVATE` writable (non-guard) allocation.
pub(crate) fn query_private_rw_alloc_base(addr: usize, len: usize) -> Option<usize> {
    if !is_valid_user_range(addr, len) {
        return None;
    }
    let end = addr + len;
    let mut cur = addr;
    let mut alloc_base: Option<usize> = None;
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
        if queried == 0
            || mbi.State != MEM_COMMIT
            || mbi.Type != MEM_PRIVATE
            || !is_writable_protect(mbi.Protect)
            || mbi.RegionSize == 0
        {
            return None;
        }
        let base = mbi.AllocationBase as usize;
        if base == 0 {
            return None;
        }
        match alloc_base {
            None => alloc_base = Some(base),
            Some(prev) if prev != base => return None,
            Some(_) => {}
        }
        let region_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
        if region_end <= cur {
            return None;
        }
        cur = region_end;
    }
    alloc_base
}

pub(crate) fn safe_read_bytes(addr: usize, out: &mut [u8]) -> bool {
    if !can_read(addr, out.len()) {
        return false;
    }
    let mut read = 0usize;
    // SAFETY: `can_read` verified committed readable pages, and `ReadProcessMemory` safely
    // fails instead of faulting if page protection races.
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

pub(crate) fn safe_write_bytes(addr: usize, data: &[u8]) -> bool {
    // CRITICAL: verify `MEM_COMMIT` + `PAGE_READWRITE | PAGE_EXECUTE_READWRITE` and
    // `!PAGE_GUARD` *before* calling `WriteProcessMemory` so read-only/code/guard pages
    // are strictly never modified.
    if !can_write(addr, data.len()) {
        return false;
    }
    let mut written = 0usize;
    // SAFETY: `can_write` verified committed writable non-guard pages, and
    // `WriteProcessMemory` safely copies `data` into our own process.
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
fn write_u64(addr: usize, v: u64) -> bool {
    safe_write_bytes(addr, &v.to_le_bytes())
}
fn write_i32(addr: usize, v: i32) -> bool {
    safe_write_bytes(addr, &v.to_le_bytes())
}
fn write_f32(addr: usize, v: f32) -> bool {
    safe_write_bytes(addr, &v.to_le_bytes())
}

// ============================================================================
// AOB verification engine
// ============================================================================

pub(crate) fn match_aob(data: &[u8], pattern: &[Option<u8>]) -> bool {
    data.len() >= pattern.len()
        && pattern
            .iter()
            .zip(data.iter())
            .all(|(want, got)| want.is_none_or(|b| b == *got))
}

pub(crate) fn verify_site(base: usize, image_size: usize, site: &AobSite) -> bool {
    if base == 0 || site.pattern.is_empty() {
        return false;
    }
    let Some(end_rva) = site.rva.checked_add(site.pattern.len()) else {
        return false;
    };
    if end_rva > image_size {
        return false;
    }
    let Some(addr) = base.checked_add(site.rva) else {
        return false;
    };
    let mut buf = vec![0u8; site.pattern.len()];
    if !safe_read_bytes(addr, &mut buf) {
        tracing::debug!(site = site.name, rva = format_args!("{:#x}", site.rva), "f6 trainer: AOB read failed");
        return false;
    }
    let matched = match_aob(&buf, site.pattern);
    if !matched {
        tracing::debug!(site = site.name, rva = format_args!("{:#x}", site.rva), "f6 trainer: AOB mismatch");
    }
    matched
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct VerifiedFeatures {
    pub(crate) local_ped: bool,
    pub(crate) time_scale: bool,
    pub(crate) clock: bool,
    pub(crate) weather: bool,
    pub(crate) weather_types: bool,
    pub(crate) weather_alias: bool,
    pub(crate) weather_set_fn: bool,
    pub(crate) weather_clear_fn: bool,
    pub(crate) rain_global_ovr: bool,
    pub(crate) snow_falling: bool,
    pub(crate) snow_ground: bool,
    pub(crate) snow_tracks: bool,
    pub(crate) health: bool,
    pub(crate) health_regen_cap: bool,
    pub(crate) stamina: bool,
    pub(crate) armor: bool,
    pub(crate) wanted: bool,
    pub(crate) wanted_native: bool,
    pub(crate) crime_profile: bool,
    pub(crate) coords: bool,
    pub(crate) teleport: bool,
    pub(crate) cash: bool,
    pub(crate) attr_comp: bool,
    pub(crate) veh_summon: bool,
    pub(crate) veh_phys: bool,
}

impl VerifiedFeatures {
    pub(crate) fn verify_image(base: usize, size: usize) -> Self {
        let v = |site: &AobSite| verify_site(base, size, site);
        let local_ped = v(&AOB_LOCAL_PED);
        let meter_enc = v(&AOB_METER_ENCODE);
        let coords =
            local_ped && v(&AOB_UNPACK_WORLD_POS) && v(&AOB_GET_CUR_VEH) && v(&AOB_ECS_COMP_47);
        let teleport = coords
            && v(&AOB_SETPOS_PACK)
            && v(&AOB_PHINST_SETMAT)
            && v(&AOB_PHMAT_SYNC)
            && v(&AOB_ECS_DIRTY);
        let weather = v(&AOB_WEATHER_CNT) && v(&AOB_WEATHER_SET);
        let features = Self {
            local_ped,
            time_scale: v(&AOB_TIMER_MODE) && v(&AOB_TIMER_SCALE) && v(&AOB_TIMER_STORE),
            clock: v(&AOB_CLOCK_HMS) && v(&AOB_CLOCK_PAUSED),
            weather,
            weather_types: weather && v(&AOB_WEATHER_TYPES_PTR),
            weather_alias: weather && v(&AOB_WEATHER_TYPES_PTR) && v(&AOB_WEATHER_ALIAS),
            weather_set_fn: weather && v(&AOB_WEATHER_SET_PROLOGUE),
            weather_clear_fn: weather && v(&AOB_WEATHER_CLEAR_FORCE),
            rain_global_ovr: v(&AOB_RAIN_GLOBAL_OVR),
            snow_falling: v(&AOB_SNOW_EMITTER_OVR) && v(&AOB_SNOW_OVR),
            snow_ground: v(&AOB_FALLEN_SNOW_MGR) && v(&AOB_WHITE_TEX2DARRAY),
            snow_tracks: v(&AOB_SNOW_TRACKS_MAT) && v(&AOB_SNOW_TRACKS_PROF),
            health: local_ped && v(&AOB_HEALTH_ECS) && v(&AOB_HEALTH_CHAIN) && meter_enc,
            health_regen_cap: local_ped
                && v(&AOB_HEALTH_ECS)
                && v(&AOB_HEALTH_CHAIN)
                && meter_enc
                && v(&AOB_HEALTH_REGEN_MAX_PCT),
            stamina: local_ped && v(&AOB_ECS_COMP_44) && meter_enc,
            armor: local_ped && v(&AOB_ECS_COMP_2A) && meter_enc,
            wanted: local_ped && v(&AOB_ECS_COMP_4A) && v(&AOB_WANTED_MAX),
            wanted_native: local_ped && v(&AOB_SET_WANTED),
            crime_profile: v(&AOB_REL_SET_TIER),
            coords,
            teleport,
            cash: v(&AOB_CASH_MANAGER),
            attr_comp: local_ped && v(&AOB_ATTR_COMP),
            veh_summon: coords
                && v(&AOB_VEH_GRID_REF)
                && v(&AOB_VEH_SPATIAL_QUERY)
                && v(&AOB_ENT_TO_HANDLE)
                && v(&AOB_VEH_IS_MISSION),
            veh_phys: coords
                && v(&AOB_HANDLE_TO_VEH)
                && v(&AOB_VEH_BASE_COMP)
                && v(&AOB_VEH_TOP_SPEED_WRITE)
                && v(&AOB_VEH_GRAVITY_WRITE)
                && v(&AOB_VEH_PHYS_COMP)
                && v(&AOB_VEH_PERF_WRITE)
                && v(&AOB_VEH_PHYS_F4_LOAD)
                && v(&AOB_VEH_TIRE_GRIP_F4),
        };
        tracing::info!(
            base = format_args!("{base:#x}"),
            size = format_args!("{size:#x}"),
            verified = features.count(),
            local_ped = features.local_ped,
            time_scale = features.time_scale,
            clock = features.clock,
            weather = features.weather,
            rain_global_ovr = features.rain_global_ovr,
            snow_falling = features.snow_falling,
            snow_ground = features.snow_ground,
            snow_tracks = features.snow_tracks,
            health = features.health,
            stamina = features.stamina,
            armor = features.armor,
            wanted = features.wanted,
            wanted_native = features.wanted_native,
            crime_profile = features.crime_profile,
            coords = features.coords,
            teleport = features.teleport,
            cash = features.cash,
            attr_comp = features.attr_comp,
            "f6 trainer: AOB verification completed"
        );
        features
    }

    pub(crate) fn count(self) -> usize {
        [
            self.time_scale,
            self.clock,
            self.weather,
            self.health,
            self.stamina,
            self.armor,
            self.wanted,
            self.teleport,
            self.cash,
            self.attr_comp,
        ]
        .into_iter()
        .filter(|b| *b)
        .count()
    }

    /// True once the mapped title passed AOB verification including the local-player-ped
    /// anchor required to bind scanner writes to a live world/player lifetime.
    pub(crate) fn scanner_supported(self) -> bool {
        self.local_ped && self.count() > 0
    }
}

// ============================================================================
// Rockstar `rage::Obfuscated<f32>` meter segment math (verified @ +0xd5dd60 / +0x54130c0)
// ============================================================================

/// Decodes segment current value (`+0x04` with key `+0x08`, matches `+0x54130d8..+0x5413103`).
pub(crate) fn decode_meter_current(enc: u32, key: u32) -> f32 {
    let k = key.rotate_right(0x12);
    let shift = (k & 0xf) + 2;
    let v = (enc ^ k).rotate_right(0x10).rotate_left(shift);
    f32::from_bits(!v)
}

/// Encodes segment current value (`+0x04` with key `+0x08`, matches `+0xd5dde9..+0xd5de0a`).
pub(crate) fn encode_meter_current(val: f32, key: u32) -> u32 {
    let k = key.rotate_right(0x12);
    let shift = (k & 0xf) + 2;
    let v = (!val.to_bits()).rotate_right(0x10).rotate_right(shift);
    v ^ k
}

/// Decodes segment base max (`+0x0c` with key `+0x10`, matches `+0x5413078..+0x541309d`).
pub(crate) fn decode_meter_base_max(enc: u32, key: u32) -> f32 {
    let k = key.rotate_right(0x12);
    let shift = (k & 0xf) + 3;
    let v = (enc ^ k).rotate_left(shift).rotate_right(0x10);
    f32::from_bits(!v)
}

/// Encodes segment base max (`+0x0c` with key `+0x10`, exact inverse of [`decode_meter_base_max`]).
pub(crate) fn encode_meter_base_max(val: f32, key: u32) -> u32 {
    let k = key.rotate_right(0x12);
    let shift = (k & 0xf) + 3;
    let v = (!val.to_bits()).rotate_left(0x10).rotate_right(shift);
    v ^ k
}

/// Decodes segment multiplier (`+0x1c` with key `+0x20`, matches `+0xd5dd8f..+0xd5ddb7`).
pub(crate) fn decode_meter_mult(enc: u32, key: u32) -> f32 {
    let k = key.rotate_right(0x11);
    let shift = (k & 0xf) + 5;
    let v = (enc ^ k).rotate_left(shift).rotate_right(0x10);
    f32::from_bits(!v)
}

/// Encodes segment multiplier (`+0x1c` with key `+0x20`, exact inverse of [`decode_meter_mult`]).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn encode_meter_mult(val: f32, key: u32) -> u32 {
    let k = key.rotate_right(0x11);
    let shift = (k & 0xf) + 5;
    let v = (!val.to_bits()).rotate_left(0x10).rotate_right(shift);
    v ^ k
}

/// Decodes segment cap (`+0x14` with key `+0x18`, matches `+0xd5ddc5..+0xd5dde1`).
pub(crate) fn decode_meter_cap(enc: u32, key: u32) -> f32 {
    let k = key.rotate_right(0x11);
    let shift = (k & 0xf) + 4;
    let v = (enc ^ k).rotate_right(0x10).rotate_left(shift);
    f32::from_bits(!v)
}

/// Encodes segment cap (`+0x14` with key `+0x18`, exact inverse of [`decode_meter_cap`]).
pub(crate) fn encode_meter_cap(val: f32, key: u32) -> u32 {
    let k = key.rotate_right(0x11);
    let shift = (k & 0xf) + 4;
    let v = (!val.to_bits()).rotate_right(shift).rotate_left(0x10);
    v ^ k
}

/// Decodes segment flag byte (`+0x3e` with key `+0x3f`, matches `+0xd5dd63..+0xd5dd7a`).
pub(crate) fn decode_meter_flag(enc: u8, key: u8) -> u8 {
    let k = key.rotate_left(1);
    let shift = ((k & 3) + 1) as u32;
    (enc ^ k).rotate_left(shift)
}

fn u32_at(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

/// Computes `(current, target_full)` from a 0x44-byte meter segment (matches `+0xd5dd60`).
pub(crate) fn decode_segment_cur_and_full(seg: &[u8; 0x44]) -> Option<(f32, f32)> {
    let cur = decode_meter_current(u32_at(seg, 0x04), u32_at(seg, 0x08));
    let base_max = decode_meter_base_max(u32_at(seg, 0x0c), u32_at(seg, 0x10));
    let mult = decode_meter_mult(u32_at(seg, 0x1c), u32_at(seg, 0x20));
    let flag = decode_meter_flag(seg[0x3e], seg[0x3f]);
    let mut full = base_max * mult;
    if (flag & 0x10) == 0 {
        let cap = decode_meter_cap(u32_at(seg, 0x14), u32_at(seg, 0x18));
        full = full.min(cap);
    }
    if cur.is_finite()
        && full.is_finite()
        && full > 0.0
        && full < 1_000_000.0
        && cur >= -1000.0
        && cur < 1_000_000.0
    {
        Some((cur, full))
    } else {
        None
    }
}

fn read_meter_totals(meter_addr: usize) -> Option<(f32, f32)> {
    let count = read_u32(meter_addr.checked_add(0x04)?)? as usize;
    if !(1..=16).contains(&count) {
        return None;
    }
    let segs = read_u64(meter_addr.checked_add(0x08)?)? as usize;
    if !is_valid_user_range(segs, count * 0x44) {
        return None;
    }
    let mut cur_sum = 0.0_f32;
    let mut full_sum = 0.0_f32;
    for i in 0..count {
        let mut seg = [0u8; 0x44];
        if !safe_read_bytes(segs + i * 0x44, &mut seg) {
            return None;
        }
        let (cur, full) = decode_segment_cur_and_full(&seg)?;
        cur_sum += cur;
        full_sum += full;
    }
    Some((cur_sum, full_sum))
}

fn refill_meter_to_full(meter_addr: usize) -> bool {
    let Some(count) = read_u32(meter_addr.wrapping_add(0x04)).map(|c| c as usize) else {
        return false;
    };
    if !(1..=16).contains(&count) {
        return false;
    }
    let Some(segs) = read_u64(meter_addr.wrapping_add(0x08)).map(|p| p as usize) else {
        return false;
    };
    if !is_valid_user_range(segs, count * 0x44) {
        return false;
    }
    let mut full_sum = 0.0_f32;
    let mut writes: Vec<(usize, u32)> = Vec::with_capacity(count);
    for i in 0..count {
        let seg_addr = segs + i * 0x44;
        let mut seg = [0u8; 0x44];
        if !safe_read_bytes(seg_addr, &mut seg) {
            return false;
        }
        let Some((_cur, full)) = decode_segment_cur_and_full(&seg) else {
            return false;
        };
        let key = u32_at(&seg, 0x08);
        let enc = encode_meter_current(full, key);
        writes.push((seg_addr + 0x04, enc));
        full_sum += full;
    }
    let mut any_ok = true;
    for (addr, enc) in writes {
        any_ok &= write_u32(addr, enc);
    }
    let _ = write_f32(meter_addr.wrapping_add(0x40), full_sum);
    any_ok
}

/// Smoothly heals an obfuscated multi-segment `HealthMeter` by `delta` HP without resurrecting
/// a dead ped (`cur <= 0.5`) or overflowing any segment's `full` cap. Returns `(new_cur, full)`.
pub(crate) fn heal_meter_by_delta(meter_addr: usize, delta: f32) -> Option<(f32, f32)> {
    if !delta.is_finite() || delta <= 0.0 {
        return read_meter_totals(meter_addr);
    }
    let count = read_u32(meter_addr.checked_add(0x04)?)? as usize;
    if !(1..=16).contains(&count) {
        return None;
    }
    let segs = read_u64(meter_addr.checked_add(0x08)?)? as usize;
    if !is_valid_user_range(segs, count * 0x44) {
        return None;
    }
    let mut seg_info: Vec<(usize, f32, f32, u32)> = Vec::with_capacity(count);
    let mut cur_sum = 0.0_f32;
    let mut full_sum = 0.0_f32;
    for i in 0..count {
        let seg_addr = segs + i * 0x44;
        let mut seg = [0u8; 0x44];
        if !safe_read_bytes(seg_addr, &mut seg) {
            return None;
        }
        let (cur, full) = decode_segment_cur_and_full(&seg)?;
        let key = u32_at(&seg, 0x08);
        cur_sum += cur;
        full_sum += full;
        seg_info.push((seg_addr, cur, full, key));
    }
    // Never resurrect a dead ped (`cur <= 0.5`) and avoid redundant writes when already full.
    if cur_sum <= 0.5 || cur_sum >= full_sum - 0.05 {
        return Some((cur_sum, full_sum));
    }
    let mut remaining = delta;
    let mut new_sum = 0.0_f32;
    let mut any_written = false;
    for (seg_addr, cur, full, key) in seg_info {
        let missing = (full - cur).max(0.0);
        let desired = if remaining > 0.0 && missing > 0.0 {
            let add = remaining.min(missing);
            remaining -= add;
            (cur + add).min(full)
        } else {
            cur
        };
        let actual = if (desired - cur).abs() > 1e-4 {
            if write_u32(seg_addr + 0x04, encode_meter_current(desired, key)) {
                any_written = true;
                desired
            } else {
                cur
            }
        } else {
            cur
        };
        new_sum += actual;
    }
    if any_written {
        let _ = write_f32(meter_addr.wrapping_add(0x40), new_sum);
    }
    Some((new_sum, full_sum))
}

/// Raises or resets a `HealthMeter`'s effective max capacity to `target_max` and fills it
/// to full by proportionally updating each segment's obfuscated `base_max` (`+0x0c`),
/// `cap` (`+0x14`), and `cur` (`+0x04`), plus all four cached meter totals (`+0x34..=+0x40`).
///
/// Why direct segment update is required on GTA 6 v1.0.2.1: `SET_PED_MAX_HEALTH`
/// (`+0x04bd9830` -> `+0x01a44aa0`) scales only `base_max` and never raises `cap`, so
/// `HealthMeter_recompute` (`+0x008dc4a0`) immediately clamps back to `min(base*mult, cap)`.
pub(crate) fn set_meter_max_and_fill(meter_addr: usize, target_max: f32) -> bool {
    if !target_max.is_finite() || !(50.0..=100_000.0).contains(&target_max) {
        return false;
    }
    let Some(count) = read_u32(meter_addr.wrapping_add(0x04)).map(|c| c as usize) else {
        return false;
    };
    if !(1..=16).contains(&count) {
        return false;
    }
    let Some(segs) = read_u64(meter_addr.wrapping_add(0x08)).map(|p| p as usize) else {
        return false;
    };
    if !is_valid_user_range(segs, count * 0x44) {
        return false;
    }

    struct SegPlan {
        seg_addr: usize,
        old_full: f32,
        mult: f32,
        key_cur: u32,
        key_base: u32,
        key_cap: u32,
    }

    let mut plans: Vec<SegPlan> = Vec::with_capacity(count);
    let mut old_total_full = 0.0_f32;
    for i in 0..count {
        let seg_addr = segs + i * 0x44;
        let mut seg = [0u8; 0x44];
        if !safe_read_bytes(seg_addr, &mut seg) {
            return false;
        }
        let Some((_cur, full)) = decode_segment_cur_and_full(&seg) else {
            return false;
        };
        let mult = decode_meter_mult(u32_at(&seg, 0x1c), u32_at(&seg, 0x20));
        if !mult.is_finite() || mult <= 1e-4 || mult > 10_000.0 {
            return false;
        }
        old_total_full += full;
        plans.push(SegPlan {
            seg_addr,
            old_full: full,
            mult,
            key_cur: u32_at(&seg, 0x08),
            key_base: u32_at(&seg, 0x10),
            key_cap: u32_at(&seg, 0x18),
        });
    }
    if !old_total_full.is_finite() || old_total_full <= 1e-4 {
        return false;
    }

    let mut base_sum = 0.0_f32;
    let mut eff_sum = 0.0_f32;
    let mut cap_sum = 0.0_f32;
    let mut all_ok = true;
    for plan in &plans {
        let weight = plan.old_full / old_total_full;
        let new_eff = (target_max * weight).max(1.0);
        let new_base = new_eff / plan.mult;
        let new_cap = new_eff;
        all_ok &= write_u32(
            plan.seg_addr + 0x0c,
            encode_meter_base_max(new_base, plan.key_base),
        );
        all_ok &= write_u32(
            plan.seg_addr + 0x14,
            encode_meter_cap(new_cap, plan.key_cap),
        );
        all_ok &= write_u32(
            plan.seg_addr + 0x04,
            encode_meter_current(new_eff, plan.key_cur),
        );
        base_sum += new_base;
        eff_sum += new_eff;
        cap_sum += new_cap;
    }
    let _ = write_f32(meter_addr.wrapping_add(0x34), base_sum);
    let _ = write_f32(meter_addr.wrapping_add(0x38), eff_sum);
    let _ = write_f32(meter_addr.wrapping_add(0x3c), cap_sum);
    let _ = write_f32(meter_addr.wrapping_add(0x40), eff_sum);
    all_ok
}

// ============================================================================
// Layer 1 static game-state resolvers & mutators (all AOB-gated)
// ============================================================================

fn resolve_local_ped_ecs_id(base: usize) -> Option<(usize, u32)> {
    let ped = read_u64(base.checked_add(RVA_LOCAL_PLAYER_PED)?)? as usize;
    if !is_valid_user_range(ped, 0x100) {
        return None;
    }
    let ecs_id = read_u32(ped.checked_add(PED_ECS_ID_OFF)?)?;
    if (ecs_id & PED_ECS_TAG_MASK) != PED_ECS_TAG_VALUE {
        return None;
    }
    Some((ped, ecs_id))
}

fn resolve_ped_ecs_component(base: usize, ecs_id: u32, comp_id: usize) -> Option<usize> {
    let slot = (ecs_id & PED_ECS_SLOT_MASK) as usize;
    let stride = read_u32(base.checked_add(RVA_PED_ECS_STRIDE)?)? as usize;
    if stride == 0 || comp_id >= stride {
        return None;
    }
    let idx_table = read_u64(base.checked_add(RVA_PED_ECS_IDX_TABLE)?)? as usize;
    let idx_off = slot.checked_mul(stride)?.checked_add(comp_id)?.checked_mul(2)?;
    let comp_idx = read_u16(idx_table.checked_add(idx_off)?)?;
    if comp_idx == 0xffff {
        return None;
    }
    let store_table = read_u64(base.checked_add(RVA_PED_ECS_STORE_TABLE)?)? as usize;
    let store_entry = store_table.checked_add(comp_id.checked_mul(0x10)?)?;
    let elem_base = read_u64(store_entry)? as usize;
    let elem_size = read_u64(store_entry.checked_add(8)?)? as usize;
    if elem_base < USER_ADDR_MIN || elem_size == 0 || elem_size > 0x0100_0000 {
        return None;
    }
    let comp = elem_base.checked_add((comp_idx as usize).checked_mul(elem_size)?)?;
    is_valid_user_range(comp, 0x40).then_some(comp)
}

/// Generic ECS component resolver via `RVA_ECS_MGR_ARRAY` (`stride 0x238`, entity type
/// `(ecs_id >> 17) & 0x1f`, slot byte at `mgr + mgr_slot_off`). Shared by Health (`+0x4d`),
/// Transform Dirty (`+0x68`), and Transform Override (`+0x41`).
fn resolve_entity_ecs_component(
    base: usize,
    ecs_id: u32,
    mgr_slot_off: usize,
    min_len: usize,
) -> Option<usize> {
    let ent_type = ((ecs_id >> 17) & 0x1f) as usize;
    let mgr = base.checked_add(RVA_ECS_MGR_ARRAY)?.checked_add(ent_type * ECS_MGR_STRIDE)?;
    let stride = read_u32(mgr.checked_add(0x14)?)? as usize;
    if stride == 0 {
        return None;
    }
    let comp_slot = read_u8(mgr.checked_add(mgr_slot_off)?)? as usize;
    if comp_slot == 0xff || comp_slot >= stride {
        return None;
    }
    let idx_table = read_u64(mgr.checked_add(0x20)?)? as usize;
    let slot = (ecs_id & PED_ECS_SLOT_MASK) as usize;
    let idx_off = slot.checked_mul(stride)?.checked_add(comp_slot)?.checked_mul(2)?;
    let comp_idx = read_u16(idx_table.checked_add(idx_off)?)?;
    if comp_idx == 0xffff {
        return None;
    }
    let store_table = read_u64(mgr.checked_add(0x30)?)? as usize;
    let store_entry = store_table.checked_add(comp_slot * 0x10)?;
    let elem_base = read_u64(store_entry)? as usize;
    let elem_size = read_u64(store_entry.checked_add(8)?)? as usize;
    if elem_base < USER_ADDR_MIN || elem_size == 0 || elem_size > 0x0100_0000 {
        return None;
    }
    let comp = elem_base.checked_add((comp_idx as usize).checked_mul(elem_size)?)?;
    is_valid_user_range(comp, min_len).then_some(comp)
}

/// Vehicle ECS component resolver mirroring `GetVehPhysComp` (`+0x04ec2d10`).
fn resolve_veh_ecs_component(
    base: usize,
    ecs_id: u32,
    comp_id: usize,
    min_len: usize,
) -> Option<usize> {
    if (ecs_id & PED_ECS_TAG_MASK) != VEH_ECS_TAG_VALUE {
        return None;
    }
    let slot = (ecs_id & PED_ECS_SLOT_MASK) as usize;
    let stride = read_u32(base.checked_add(RVA_VEH_ECS_STRIDE)?)? as usize;
    if stride == 0 || comp_id >= stride {
        return None;
    }
    let idx_table = read_u64(base.checked_add(RVA_VEH_ECS_IDX_TABLE)?)? as usize;
    let idx_off = slot.checked_mul(stride)?.checked_add(comp_id)?.checked_mul(2)?;
    let comp_idx = read_u16(idx_table.checked_add(idx_off)?)?;
    if comp_idx == 0xffff {
        return None;
    }
    let store_table = read_u64(base.checked_add(RVA_VEH_ECS_STORE_TABLE)?)? as usize;
    let store_entry = store_table.checked_add(comp_id.checked_mul(0x10)?)?;
    let elem_base = read_u64(store_entry)? as usize;
    let elem_size = read_u64(store_entry.checked_add(8)?)? as usize;
    if elem_base < USER_ADDR_MIN || elem_size < min_len || elem_size > 0x0100_0000 {
        return None;
    }
    let comp = elem_base.checked_add((comp_idx as usize).checked_mul(elem_size)?)?;
    is_valid_user_range(comp, min_len).then_some(comp)
}

/// Outcome of resolving a 128-bit vehicle handle through the engine's authoritative
/// `0x00d3_5050(&handle) -> CVehicle*` handle table lookup (zero cached raw pointers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VehHandleLookup {
    /// Engine handle table confirmed this handle is no longer a live vehicle (despawned/freed).
    Gone,
    /// Resolver or component table was transiently unreadable.
    Unavailable,
    /// Authoritative live vehicle + per-vehicle ECS tuning components (`VehComp_01` & `PhysComp_0c`).
    Live {
        veh_type: u8,
        base_comp: Option<usize>,
        phys_comp: Option<usize>,
    },
}

/// Safely resolves a vehicle handle `[u64; 2]` to its live `VehComp_01` (gravity/downforce) and
/// `PhysComp_0c` (surface tire grip `f4`) via AOB-verified `0x00d3_5050(&handle)` strictly on the
/// title thread. Never dereferences cached pointers.
fn resolve_veh_tune_comps_by_handle(base: usize, veh: [u64; 2]) -> VehHandleLookup {
    if veh[0] == 0 && veh[1] == 0 {
        return VehHandleLookup::Gone;
    }
    type HandleToVehFn = unsafe extern "C" fn(*const [u64; 2]) -> usize;
    let Some(fn_addr) = base.checked_add(RVA_HANDLE_TO_VEH_FN) else {
        return VehHandleLookup::Unavailable;
    };
    if !can_read(fn_addr, 24) {
        return VehHandleLookup::Unavailable;
    }
    // SAFETY: AOB-verified retail `0x00d3_5050(&handle)` called strictly on title thread;
    // returns `0` for invalid, despawned, or non-vehicle handles.
    let veh_ptr = unsafe {
        let f: HandleToVehFn = std::mem::transmute(fn_addr);
        f(&veh as *const [u64; 2])
    };
    if veh_ptr == 0 {
        return VehHandleLookup::Gone;
    }
    if !is_valid_user_range(veh_ptr, 0x100)
        || read_u8(veh_ptr + ENTITY_TYPE_OFF) != Some(ENTITY_TYPE_VEH)
    {
        return VehHandleLookup::Unavailable;
    }
    let Some(veh_ecs_id) = read_u32(veh_ptr + PED_ECS_ID_OFF) else {
        return VehHandleLookup::Unavailable;
    };
    let Some(veh_type) = read_u8(veh_ptr + VEH_TYPE_OFF) else {
        return VehHandleLookup::Unavailable;
    };
    let base_comp = resolve_veh_ecs_component(
        base,
        veh_ecs_id,
        VEH_COMP_BASE_ID,
        VEH_BASE_TOP_SPEED_OFF + 4,
    );
    let phys_comp = resolve_veh_ecs_component(
        base,
        veh_ecs_id,
        VEH_COMP_PHYS_ID,
        VEH_PHYS_PERF_DIRTY_OFF + 1,
    );
    if base_comp.is_none() && phys_comp.is_none() {
        return VehHandleLookup::Unavailable;
    }
    VehHandleLookup::Live { veh_type, base_comp, phys_comp }
}

fn read_veh_top_speed(base_comp: usize) -> Option<f32> {
    let v = read_f32(base_comp.checked_add(VEH_BASE_TOP_SPEED_OFF)?)?;
    v.is_finite().then_some(v)
}

fn write_veh_top_speed(base_comp: usize, top_speed: f32) -> bool {
    if !top_speed.is_finite() {
        return false;
    }
    let clamped = top_speed.clamp(-99.0, 100.0);
    let Some(addr) = base_comp.checked_add(VEH_BASE_TOP_SPEED_OFF) else {
        return false;
    };
    write_f32(addr, clamped)
        && read_f32(addr).is_some_and(|v| (v - clamped).abs() <= 0.01)
}

fn read_veh_power_f0(phys_comp: usize) -> Option<f32> {
    let v = read_f32(phys_comp.checked_add(VEH_PHYS_POWER_F0_OFF)?)?;
    v.is_finite().then_some(v)
}

/// Writes ONLY `PhysComp_0c + 0xb8` (`f0`) without touching `+0xd9`; dirty notification is tracked
/// separately via `mark_veh_phys_dirty` so a dirty-write failure never loses the captured baseline.
fn write_veh_power_f0_value(phys_comp: usize, f0: f32) -> bool {
    if !f0.is_finite() {
        return false;
    }
    let Some(f0_addr) = phys_comp.checked_add(VEH_PHYS_POWER_F0_OFF) else {
        return false;
    };
    write_f32(f0_addr, f0) && read_f32(f0_addr).is_some_and(|v| (v - f0).abs() <= 0.01)
}

/// Sets `PhysComp_0c + 0xd9 = 1` so the engine's dirty recompute (`0x4fdae50 -> 0x12a2a0`) copies
/// persistent `+0xb8..+0xd4` into live `+0x78..+0x94`.
fn mark_veh_phys_dirty(phys_comp: usize) -> bool {
    let Some(dirty_addr) = phys_comp.checked_add(VEH_PHYS_PERF_DIRTY_OFF) else {
        return false;
    };
    write_u8(dirty_addr, 1) && read_u8(dirty_addr) == Some(1)
}

/// Field-only `PhysComp_0c + 0xb8` (`f0`) write + dirty byte `+0xd9 = 1` with readback check.
/// Avoids retail `SET_VEHICLE_CHEAT_POWER_INCREASE` (`0x4a9e620` -> `0x515da50`), which rewrites
/// all 32 bytes and compounds `f1` / forces `f2 = 1.0` on vehicles with preset flags `0x04/0x08/0x10`.
fn write_veh_power_f0(phys_comp: usize, f0: f32) -> bool {
    write_veh_power_f0_value(phys_comp, f0) && mark_veh_phys_dirty(phys_comp)
}

fn read_veh_grip_f4(phys_comp: usize) -> Option<f32> {
    let v = read_f32(phys_comp.checked_add(VEH_PHYS_GRIP_F4_OFF)?)?;
    v.is_finite().then_some(v)
}

fn write_veh_grip_f4_value(phys_comp: usize, f4: f32) -> bool {
    if !f4.is_finite() {
        return false;
    }
    let Some(f4_addr) = phys_comp.checked_add(VEH_PHYS_GRIP_F4_OFF) else {
        return false;
    };
    write_f32(f4_addr, f4) && read_f32(f4_addr).is_some_and(|v| (v - f4).abs() <= 0.01)
}

fn read_veh_gravity(base_comp: usize) -> Option<f32> {
    let v = read_f32(base_comp.checked_add(VEH_BASE_GRAVITY_OFF)?)?;
    v.is_finite().then_some(v)
}

fn write_veh_gravity(base_comp: usize, gravity: f32) -> bool {
    if !gravity.is_finite() {
        return false;
    }
    let Some(addr) = base_comp.checked_add(VEH_BASE_GRAVITY_OFF) else {
        return false;
    };
    write_f32(addr, gravity)
        && read_f32(addr).is_some_and(|v| (v - gravity).abs() <= 0.01)
}

/// Resolves player `HealthInner` via `+0x5049640` + `+0x1a596e8` (`[comp+0x20]`).
/// Holds `meter*` at `+0x68` and natural health recharge multiplier `f32` at `+0x7c`
/// (cap override `f32` at `+0x84` is gated separately by `AOB_HEALTH_REGEN_MAX_PCT`).
fn resolve_health_inner(base: usize, ecs_id: u32) -> Option<usize> {
    let comp = resolve_entity_ecs_component(base, ecs_id, ECS_MGR_HEALTH_SLOT_OFF, 0x28)?;
    let inner = read_u64(comp.checked_add(0x20)?)? as usize;
    is_valid_user_range(inner, HEALTH_INNER_RECHARGE_MULT_OFF + 4).then_some(inner)
}

fn write_health_regen_cap_raw(inner: usize, max_pct: f32) -> bool {
    if !max_pct.is_finite()
        || !(-2.0..=2.0).contains(&max_pct)
        || !is_valid_user_range(inner, HEALTH_INNER_RECHARGE_MAX_PCT_OFF + 4)
    {
        return false;
    }
    write_f32(inner.wrapping_add(HEALTH_INNER_RECHARGE_MAX_PCT_OFF), max_pct)
}

fn read_health_regen_cap_raw(inner: usize) -> Option<f32> {
    if !is_valid_user_range(inner, HEALTH_INNER_RECHARGE_MAX_PCT_OFF + 4) {
        return None;
    }
    read_f32(inner.wrapping_add(HEALTH_INNER_RECHARGE_MAX_PCT_OFF)).filter(|v| v.is_finite())
}

/// Resolves player Health meter via `+0x5049640` + `+0x1a596e8` (`[comp+0x20] -> [+0x68]`).
fn resolve_health_meter(base: usize, ecs_id: u32) -> Option<usize> {
    let inner = resolve_health_inner(base, ecs_id)?;
    let meter = read_u64(inner.checked_add(0x68)?)? as usize;
    is_valid_user_range(meter, 0x48).then_some(meter)
}

fn resolve_stamina_meter(base: usize, ecs_id: u32) -> Option<usize> {
    let comp = resolve_ped_ecs_component(base, ecs_id, COMP_STAMINA_ID)?;
    let meter = comp.checked_add(COMP_STAMINA_METER_OFF)?;
    is_valid_user_range(meter, 0x48).then_some(meter)
}

fn resolve_armor_meter(base: usize, ecs_id: u32) -> Option<usize> {
    let comp = resolve_ped_ecs_component(base, ecs_id, COMP_ARMOR_ID)?;
    let meter = comp.checked_add(COMP_ARMOR_METER_OFF)?;
    is_valid_user_range(meter, 0x48).then_some(meter)
}

fn resolve_wanted_comp(base: usize, ecs_id: u32) -> Option<usize> {
    let comp = resolve_ped_ecs_component(base, ecs_id, COMP_WANTED_ID)?;
    is_valid_user_range(comp, WANTED_PREV_LEVEL_OFF + 4).then_some(comp)
}

/// Resolves Jason (`KEY_JASON`) or Lucia (`KEY_LUCIA`) slot in `RELATIONSHIP_MGR`.
fn resolve_crime_profile_slot(base: usize, key: u32) -> Option<usize> {
    let mgr = read_u64(base.checked_add(RVA_RELATIONSHIP_MGR)?)? as usize;
    if !is_valid_user_range(mgr, REL_TABLE_OFF + 8) {
        return None;
    }
    let buckets = (read_u32(mgr.checked_add(REL_BUCKETS_OFF)?)? & 0x0fff_ffff) as usize;
    let table = read_u64(mgr.checked_add(REL_TABLE_OFF)?)? as usize;
    if buckets == 0 || buckets > 64 || !is_valid_user_range(table, buckets.checked_mul(REL_BUCKET_BYTES)?) {
        return None;
    }
    for b in 0..buckets {
        let bucket = table.checked_add(b.checked_mul(REL_BUCKET_BYTES)?)?;
        let mut control = [0u8; 16];
        if !safe_read_bytes(bucket, &mut control) {
            return None;
        }
        for (i, &c) in control.iter().enumerate() {
            if c & 0x80 != 0 {
                continue;
            }
            let slot = bucket.checked_add(0x10)?.checked_add(i.checked_mul(REL_SLOT_BYTES)?)?;
            if is_valid_user_range(slot, REL_PROFILE_OFF + 4) && read_u32(slot) == Some(key) {
                return Some(slot);
            }
        }
    }
    None
}

// ============================================================================
// Layer 1c: Dual-protagonist carried cash & CPedAttributeComponent (AOB-gated)
// ============================================================================

/// Traverses `CInventoryManager`'s Swiss-table for inventory `inv_id` (Jason `0xC0000003`
/// or Lucia `0xC0000002`), then scans its item Swiss-table for the `currency_cash` item
/// filed under the container whose slot hash equals the inventory's tag.
/// Returns the exact address of the single `u32` carried-cash slot (`item + 0x18`).
pub(crate) fn find_cash_slot_from_manager(mgr: usize, inv_id: u32) -> Option<usize> {
    if !is_valid_user_range(mgr, CASH_MGR_INV_GROUPS_OFF + 8) {
        return None;
    }
    let inv_groups_cnt = read_u32(mgr.checked_add(CASH_MGR_INV_COUNT_OFF)?)? as usize;
    if !(1..=CASH_MAX_GROUPS).contains(&inv_groups_cnt) {
        return None;
    }
    let inv_groups = read_u64(mgr.checked_add(CASH_MGR_INV_GROUPS_OFF)?)? as usize;
    const INV_GROUP_BYTES: usize = 16 + 16 * 16; // 16 ctrl bytes + 16 * { u32 id, u32 pad, u64 inv }
    let inv_total = inv_groups_cnt.checked_mul(INV_GROUP_BYTES)?;
    if !is_valid_user_range(inv_groups, inv_total) {
        return None;
    }

    let mut inv_ptr: usize = 0;
    let mut inv_buf = [0u8; INV_GROUP_BYTES];
    'find_inv: for g in 0..inv_groups_cnt {
        let g_addr = inv_groups.checked_add(g * INV_GROUP_BYTES)?;
        if !safe_read_bytes(g_addr, &mut inv_buf) {
            return None;
        }
        for s in 0..16 {
            if (inv_buf[s] & 0x80) != 0 {
                continue;
            }
            let off = 16 + s * 16;
            let key = u32::from_le_bytes([
                inv_buf[off],
                inv_buf[off + 1],
                inv_buf[off + 2],
                inv_buf[off + 3],
            ]);
            if key == inv_id {
                let val = u64::from_le_bytes([
                    inv_buf[off + 8],
                    inv_buf[off + 9],
                    inv_buf[off + 10],
                    inv_buf[off + 11],
                    inv_buf[off + 12],
                    inv_buf[off + 13],
                    inv_buf[off + 14],
                    inv_buf[off + 15],
                ]);
                inv_ptr = val as usize;
                break 'find_inv;
            }
        }
    }
    if !is_valid_user_range(inv_ptr, CASH_INV_ITEMS_OFF + 8) {
        return None;
    }

    let tag = read_u32(inv_ptr.checked_add(CASH_INV_TAG_OFF)?)?;
    let items = read_u64(inv_ptr.checked_add(CASH_INV_ITEMS_OFF)?)? as usize;
    if !is_valid_user_range(items, CASH_ITEMS_GROUPS_OFF + 8) {
        return None;
    }
    let item_groups_cnt = read_u32(items.checked_add(CASH_ITEMS_COUNT_OFF)?)? as usize;
    if !(1..=CASH_MAX_GROUPS).contains(&item_groups_cnt) {
        return None;
    }
    let item_groups = read_u64(items.checked_add(CASH_ITEMS_GROUPS_OFF)?)? as usize;
    const ITEM_GROUP_BYTES: usize = 16 + 16 * 24; // 16 ctrl bytes + 16 * { [u8;16] guid, u64 item }
    let item_total = item_groups_cnt.checked_mul(ITEM_GROUP_BYTES)?;
    if !is_valid_user_range(item_groups, item_total) {
        return None;
    }

    let mut item_buf = [0u8; ITEM_GROUP_BYTES];
    for g in 0..item_groups_cnt {
        let g_addr = item_groups.checked_add(g * ITEM_GROUP_BYTES)?;
        if !safe_read_bytes(g_addr, &mut item_buf) {
            return None;
        }
        for s in 0..16 {
            if (item_buf[s] & 0x80) != 0 {
                continue;
            }
            let off = 16 + s * 24 + 16;
            let item = u64::from_le_bytes([
                item_buf[off],
                item_buf[off + 1],
                item_buf[off + 2],
                item_buf[off + 3],
                item_buf[off + 4],
                item_buf[off + 5],
                item_buf[off + 6],
                item_buf[off + 7],
            ]) as usize;
            if !is_valid_user_range(item, CASH_ITEM_SLOT_HASH_OFF + 4) {
                continue;
            }
            let Some(def) = read_u64(item + CASH_ITEM_DEF_OFF).map(|p| p as usize) else {
                continue;
            };
            if !is_valid_user_range(def, CASH_DEF_CAT_OFF + 4) {
                continue;
            }
            if read_u32(def + CASH_DEF_NAME_OFF) != Some(HASH_CURRENCY_CASH)
                || read_u32(def + CASH_DEF_CAT_OFF) != Some(HASH_CURRENCY_CAT)
            {
                continue;
            }
            let mut at = item;
            for _depth in 0..8 {
                let Some(parent) = read_u64(at + CASH_ITEM_PARENT_OFF).map(|p| p as usize) else {
                    break;
                };
                if parent == 0 || parent == at || !is_valid_user_range(parent, CASH_ITEM_SLOT_HASH_OFF + 4) {
                    break;
                }
                if read_u32(parent + CASH_ITEM_SLOT_HASH_OFF) == Some(tag) {
                    return item.checked_add(CASH_ITEM_AMOUNT_OFF);
                }
                at = parent;
            }
        }
    }
    None
}

pub(crate) fn read_cash_from_base(base: usize, inv_id: u32) -> Option<(usize, u32)> {
    let mgr = read_u64(base.checked_add(RVA_CASH_MANAGER)?)? as usize;
    let slot = find_cash_slot_from_manager(mgr, inv_id)?;
    let amount = read_u32(slot)?;
    Some((slot, amount))
}

pub(crate) fn write_cash_amount_slot(slot_addr: usize, new_val: u32) -> bool {
    let clamped = new_val.min(CASH_MAX_SAFE);
    write_u32(slot_addr, clamped)
}

/// Decoded live fields of one `CAttribute*` entry from `CPedAttributeComponent` (ECS Comp `8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AttrSlotInfo {
    pub(crate) base_rank: i32,
    pub(crate) bonus_rank: i32,
    pub(crate) min_rank: i32,
    pub(crate) max_rank: i32,
    pub(crate) table_max_rank: Option<i32>,
    pub(crate) xp: i32,
}

impl AttrSlotInfo {
    /// Real ceiling enforced by `SetAttributeBaseRank` (`+0x018af670`):
    /// `min(attr.max_rank, xp_table.count - 1)`.
    pub(crate) fn effective_max_rank(self) -> i32 {
        match self.table_max_rank {
            Some(tmax) if tmax >= 0 => self.max_rank.min(tmax),
            _ => self.max_rank,
        }
    }
}

/// Human-readable label for `CPedAttributeComponent` slot `0..=36` decoded directly from
/// the `ePedAttribute` `parEnum` JOAAT table in `game_scarlett_master.exe` v1.0.2.1 (`.rdata`
/// `+0x06530d2c`; slot `#18` is omitted by the engine enum).
pub(crate) fn attr_slot_label(idx: usize) -> &'static str {
    match idx {
        ATTR_IDX_HEALTH => "生命值",
        ATTR_IDX_STAMINA => "体力值",
        ATTR_IDX_MELEE_STAMINA => "近战耐力",
        ATTR_IDX_SPECIAL_ABILITY => "特殊技能",
        4 => "勇气",
        5 => "敏捷",
        6 => "速度",
        7 => "加速度",
        8 => "羁绊",
        9 => "饥饿度",
        10 => "疲劳度",
        11 => "醉酒度",
        12 => "中毒度",
        13 => "体温",
        14 => "体重",
        15 => "过饱度",
        16 => "生病度",
        17 => "脏污度",
        18 => "引擎保留(空)",
        19 => "力量指标",
        20 => "毅力指标",
        21 => "直觉指标",
        22 => "暴躁度",
        23 => "皮肤脏污",
        24 => "生命回复",
        25 => "体力回复",
        26 => "近战回复",
        27 => "特技回复",
        28 => "体质待定#28",
        ATTR_IDX_MUSCLE => "肌肉力量",
        ATTR_IDX_HEALTH_MAX => "生命上限",
        ATTR_IDX_STAMINA_MAX => "体力上限",
        ATTR_IDX_MELEE_STAMINA_MAX => "近战上限",
        ATTR_IDX_SPECIAL_ABILITY_MAX => "特技上限",
        34 => "狩猎能力",
        ATTR_IDX_SHOOTING => "射击技能",
        36 => "技能待定#36",
        _ => "未知槽",
    }
}

/// Safely reads one attribute slot `idx` (`0..=36`) from `CPedAttributeComponent`.
/// Returns `None` for out-of-range indices, null/unallocated slot pointers, or corrupted bounds.
pub(crate) fn read_attr_slot_from_comp(comp: usize, idx: usize) -> Option<AttrSlotInfo> {
    if idx >= ATTR_SLOT_COUNT {
        return None;
    }
    let ptr_off = ATTR_SLOTS_OFF.checked_add(idx.checked_mul(8)?)?;
    if !is_valid_user_range(comp, ptr_off + 8) {
        return None;
    }
    let attr = read_u64(comp.checked_add(ptr_off)?)? as usize;
    if attr == 0 || !is_valid_user_range(attr, ATTR_XP_OFF + 4) {
        return None;
    }
    let base_rank = read_i32(attr + ATTR_BASE_RANK_OFF)?;
    let bonus_rank = read_i32(attr + ATTR_BONUS_RANK_OFF)?;
    let min_rank = read_i32(attr + ATTR_MIN_RANK_OFF).unwrap_or(0);
    let max_rank = read_i32(attr + ATTR_MAX_RANK_OFF)?;
    let xp = read_i32(attr + ATTR_XP_OFF)?;
    if !(-1000..=10_000).contains(&base_rank)
        || !(0..=10_000).contains(&max_rank)
        || !(-1000..=10_000).contains(&min_rank)
    {
        return None;
    }
    // Optional XP table ceiling (`[attr+0x10] -> [+0x10] -> u16[+0x10] - 1`, verified @ +0x18af67d).
    let table_max_rank = read_u64(attr + ATTR_DEF_PTR_OFF)
        .map(|p| p as usize)
        .filter(|&def| is_valid_user_range(def, 0x18))
        .and_then(|def| read_u64(def + 0x10).map(|p| p as usize))
        .filter(|&tbl| is_valid_user_range(tbl, 0x12))
        .and_then(|tbl| read_u16(tbl + 0x10))
        .filter(|&cnt| cnt > 0 && cnt <= 10_000)
        .map(|cnt| i32::from(cnt) - 1);
    Some(AttrSlotInfo {
        base_rank,
        bonus_rank,
        min_rank,
        max_rank,
        table_max_rank,
        xp,
    })
}

/// Clamps `desired` strictly into `min_rank..=effective_max_rank`; refuses slots with `effective_max_rank <= 0`.
pub(crate) fn clamp_attr_target(desired: i32, info: AttrSlotInfo) -> Option<i32> {
    let eff_max = info.effective_max_rank();
    if eff_max <= 0 {
        return None;
    }
    let eff_min = info.min_rank.clamp(0, eff_max);
    Some(desired.clamp(eff_min, eff_max))
}

fn read_ped_attr_slot(base: usize, ecs_id: u32, idx: usize) -> Option<AttrSlotInfo> {
    let comp = resolve_ped_ecs_component(base, ecs_id, COMP_ATTR_ID)?;
    read_attr_slot_from_comp(comp, idx)
}

fn read_live_attr_from_base(base: Option<usize>, idx: usize) -> Option<AttrSlotInfo> {
    let base = base?;
    let (_, ecs_id) = resolve_local_ped_ecs_id(base)?;
    read_ped_attr_slot(base, ecs_id, idx)
}

// ============================================================================
// Layer 1d: Title-thread native bridge helpers (strictly queued via CHEAT_QUEUE=4)
// ============================================================================

/// RAII guard that always clears an in-flight `AtomicBool` even if a closure panics or is dropped.
struct ClearFlag(Arc<AtomicBool>);

impl Drop for ClearFlag {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

#[inline]
fn f32_arg(v: f32) -> u64 {
    u64::from(v.to_bits())
}

/// Packs a 3D world position into two 64-bit native argument slots matching RAGE 9's
/// `XMMWORD PTR [args + 0x20]` (`[x, y, z, 0.0f]`) Vector3 ABI.
#[inline]
fn pack_vec3_slots(pos: WorldPos) -> [u64; 2] {
    let xy = u64::from(pos.x.to_bits()) | (u64::from(pos.y.to_bits()) << 32);
    let z = u64::from(pos.z.to_bits());
    [xy, z]
}

#[inline]
fn ret_f32(ret: &[u64; 4]) -> f32 {
    f32::from_bits(ret[0] as u32)
}

fn invoke_player_ped(inv: &dyn NativeInvoker) -> Option<[u64; 2]> {
    let mut ret = [0u64; 4];
    if !inv.invoke(native_hash::PLAYER_PED_ID, &[], &mut ret) {
        return None;
    }
    let ped = [ret[0], ret[1]];
    (ped[0] != 0 || ped[1] != 0).then_some(ped)
}

fn invoke_ped_vehicle(inv: &dyn NativeInvoker, ped: [u64; 2]) -> Option<[u64; 2]> {
    let mut ret = [0u64; 4];
    if !inv.invoke(native_hash::GET_VEHICLE_PED_IS_USING, &[ped[0], ped[1], 0], &mut ret) {
        return None;
    }
    let veh = [ret[0], ret[1]];
    (veh[0] != 0 || veh[1] != 0).then_some(veh)
}

fn invoke_ped_last_vehicle(inv: &dyn NativeInvoker, ped: [u64; 2]) -> Option<[u64; 2]> {
    let mut ret = [0u64; 4];
    if inv.invoke(native_hash::GET_LAST_DRIVEN_VEHICLE, &[], &mut ret)
        && (ret[0] != 0 || ret[1] != 0)
    {
        return Some([ret[0], ret[1]]);
    }
    ret = [0u64; 4];
    if inv.invoke(native_hash::GET_VEHICLE_PED_IS_USING, &[ped[0], ped[1], 1], &mut ret)
        && (ret[0] != 0 || ret[1] != 0)
    {
        return Some([ret[0], ret[1]]);
    }
    None
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct AlignedVec4([f32; 4]);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SpatialVehHit {
    node_ptr: usize,
    dist_sq: f32,
    _pad: u32,
}

/// Pure safe-read check mirroring `0x144eb3780` (`GetVehicleSeatManagerComponent`):
/// verifies `ecs_id` belongs to a real `CVehicle` (`VEH_ECS_TAG_VALUE`) and has a valid
/// `CSeatManagerComponent` (ECS slot `0x77` != `0xffff`), eliminating the retail null-deref crash.
fn veh_has_seat_manager(base: usize, ecs_id: u32) -> bool {
    if (ecs_id & PED_ECS_TAG_MASK) != VEH_ECS_TAG_VALUE {
        return false;
    }
    let mgr_idx = ((ecs_id >> 17) & 0x1f) as usize;
    let Some(mgr) = base
        .checked_add(RVA_ECS_MGR_ARRAY)
        .and_then(|a| a.checked_add(mgr_idx.checked_mul(ECS_MGR_STRIDE)?))
    else {
        return false;
    };
    let Some(stride) = read_u32(mgr + 0x14) else {
        return false;
    };
    if stride == 0 {
        return false;
    }
    let Some(slot_byte) = read_u8(mgr + ECS_MGR_SEAT_MGR_SLOT_OFF) else {
        return false;
    };
    if slot_byte == 0xff {
        return false;
    }
    let Some(idx_tbl) = read_u64(mgr + 0x20).map(|p| p as usize) else {
        return false;
    };
    let entity_slot = (ecs_id & PED_ECS_SLOT_MASK) as usize;
    let Some(off) = entity_slot
        .checked_mul(stride as usize)
        .and_then(|v| v.checked_add(slot_byte as usize))
        .and_then(|v| v.checked_mul(2))
        .and_then(|v| idx_tbl.checked_add(v))
    else {
        return false;
    };
    read_u16(off).is_some_and(|idx| idx != 0xffff)
}

/// Validates a raw `CVehicle*` as a real, driveable 4-wheel automobile (`entity_type == 2`,
/// `sub_type == 0`, valid `VEH_ECS_TAG_VALUE`, non-null `CSeatManagerComponent`).
fn veh_is_safe_driveable_car(base: usize, veh: usize) -> Option<(u32, usize)> {
    if !is_valid_user_range(veh, 0x100) {
        return None;
    }
    if read_u8(veh + ENTITY_TYPE_OFF) != Some(ENTITY_TYPE_VEH) {
        return None;
    }
    if read_u8(veh + VEH_SUBTYPE_OFF) != Some(0) {
        return None;
    }
    let ecs_id = read_u32(veh + PED_ECS_ID_OFF)?;
    if !veh_has_seat_manager(base, ecs_id) {
        return None;
    }
    let model_info = read_u64(veh + VEH_MODEL_INFO_OFF)? as usize;
    if !is_valid_user_range(model_info, 0x60) {
        return None;
    }
    Some((ecs_id, model_info))
}

fn entity_ptr_to_handle(base: usize, entity: usize) -> Option<[u64; 2]> {
    if !is_valid_user_range(entity, 0x100) {
        return None;
    }
    type EntityToHandleFn = unsafe extern "C" fn(usize, *mut [u64; 2], u32);
    let fn_addr = base.checked_add(RVA_ENT_TO_HANDLE_FN)?;
    if !can_read(fn_addr, 16) {
        return None;
    }
    let mut out = [0u64; 2];
    // SAFETY: AOB-verified retail `0x002a_6520(entity, &out, 2)` called strictly on title thread.
    unsafe {
        let f: EntityToHandleFn = std::mem::transmute(fn_addr);
        f(entity, &mut out, 2);
    }
    (out[0] != 0 || out[1] != 0).then_some(out)
}

fn invoke_vehicle_driver(inv: &dyn NativeInvoker, veh: [u64; 2]) -> Option<[u64; 2]> {
    let mut ret = [0u64; 4];
    if inv.invoke(native_hash::GET_DRIVER_OF_VEHICLE, &[veh[0], veh[1]], &mut ret)
        && (ret[0] != 0 || ret[1] != 0)
    {
        return Some([ret[0], ret[1]]);
    }
    None
}

/// AOB-gated, null-safe protagonist/nearby 4-wheel car resolver running strictly on the title thread:
/// 1) Checks `CPedVehicleComponent +0x8f8` (protagonist personal vehicle) and `+0x8a8` (last driven);
/// 2) Queries `g_VehicleSpatialGrid` (`0x04f8_d270`) with strict `sub_type == 0` + `CSeatManagerComponent`
///    null checks, strictly preferring **unoccupied** personal/parked 4-wheel cars (`GET_DRIVER_OF_VEHICLE == 0`)
///    so patrolling police/traffic cars are skipped whenever any empty car exists.
fn safe_find_protagonist_or_nearby_car(
    inv: &dyn NativeInvoker,
    base: usize,
    search_pos: WorldPos,
    radius: f32,
) -> Option<([u64; 2], &'static str)> {
    // 1) Direct personal/last vehicle pointers on local ped's `CPedVehicleComponent` (ECS 0x47).
    if let Some((_, ped_ecs_id)) = resolve_local_ped_ecs_id(base)
        && let Some(comp) = resolve_ped_ecs_component(base, ped_ecs_id, COMP_VEHICLE_ID)
    {
        for &(off, tag) in &[
            (COMP_VEHICLE_PERSONAL_PTR_OFF, "personal_slot"),
            (COMP_VEHICLE_LAST_PTR_OFF, "last_slot"),
        ] {
            if let Some(veh) = read_u64(comp + off).map(|p| p as usize)
                && veh_is_safe_driveable_car(base, veh).is_some()
                && let Some(h) = entity_ptr_to_handle(base, veh)
            {
                return Some((h, tag));
            }
        }
    }

    // 2) Safe spatial grid scan (`0x0a9e_c940` -> `0x04f8_d270`): strictly 4-wheel cars with seats!
    let grid = read_u64(base.checked_add(RVA_VEH_SPATIAL_GRID)?)? as usize;
    if !is_valid_user_range(grid, 0x40) {
        return None;
    }
    let query_addr = base.checked_add(RVA_VEH_SPATIAL_QUERY_FN)?;
    let mission_addr = base.checked_add(RVA_VEH_IS_MISSION_FN)?;
    if !can_read(query_addr, 16) || !can_read(mission_addr, 16) {
        return None;
    }
    type SpatialQueryFn =
        unsafe extern "C" fn(usize, *const AlignedVec4, f32, *mut SpatialVehHit, u32, u8) -> i32;
    type IsMissionVehFn = unsafe extern "C" fn(usize, u32) -> u8;

    let mut hits = vec![SpatialVehHit::default(); 256];
    let pos16 = AlignedVec4([search_pos.x, search_pos.y, search_pos.z, 0.0]);
    // SAFETY: AOB-verified retail `0x04f8_d270` invoked on title thread with 16B-aligned pos & buffer.
    let count = unsafe {
        let f: SpatialQueryFn = std::mem::transmute(query_addr);
        f(grid, &pos16, radius, hits.as_mut_ptr(), hits.len() as u32, 0)
    };
    if count <= 0 {
        return None;
    }
    let n = (count as usize).min(hits.len());
    // Tier 1: empty personal/mission car; Tier 2: empty parked car; Tier 3: closest occupied car.
    let mut best_empty_personal: Option<([u64; 2], f32)> = None;
    let mut best_empty_any: Option<([u64; 2], f32)> = None;
    let mut best_occupied: Option<([u64; 2], f32)> = None;
    let max_d2 = radius * radius;
    for hit in &hits[..n] {
        if !hit.dist_sq.is_finite() || hit.dist_sq > max_d2 {
            continue;
        }
        let Some(node_field) = hit.node_ptr.checked_sub(0x6f4) else {
            continue;
        };
        let Some(raw) = read_u64(node_field) else {
            continue;
        };
        let veh = (raw as usize) & !0xf;
        let Some((ecs_id, model_info)) = veh_is_safe_driveable_car(base, veh) else {
            continue;
        };
        let Some(h) = entity_ptr_to_handle(base, veh) else {
            continue;
        };
        let has_driver = invoke_vehicle_driver(inv, h).is_some();
        // SAFETY: AOB-verified retail `0x0506_c670(model_info, ecs_id)` on validated car pointer.
        let is_mission = unsafe {
            let f: IsMissionVehFn = std::mem::transmute(mission_addr);
            f(model_info, ecs_id) != 0
        };
        if !has_driver && is_mission {
            if best_empty_personal.is_none_or(|(_, d)| hit.dist_sq < d) {
                best_empty_personal = Some((h, hit.dist_sq));
            }
        } else if !has_driver {
            if best_empty_any.is_none_or(|(_, d)| hit.dist_sq < d) {
                best_empty_any = Some((h, hit.dist_sq));
            }
        } else if best_occupied.is_none_or(|(_, d)| hit.dist_sq < d) {
            best_occupied = Some((h, hit.dist_sq));
        }
    }
    if let Some((h, _)) = best_empty_personal {
        return Some((h, "empty_personal_car"));
    }
    if let Some((h, _)) = best_empty_any {
        return Some((h, "empty_parked_car"));
    }
    if let Some((h, _)) = best_occupied {
        return Some((h, "occupied_car"));
    }
    None
}

/// Resolves the protagonist's personal/last vehicle (even on a fresh save before entering a car),
/// without ever calling retail `GET_CLOSEST_VEHICLE` (which crashes at `+0x4aad563` on trailers).
fn resolve_protagonist_vehicle(
    inv: &dyn NativeInvoker,
    ped: [u64; 2],
    live_pos: Option<WorldPos>,
    remembered: Option<[u64; 2]>,
    veh_find_base: Option<usize>,
) -> Option<([u64; 2], &'static str)> {
    if let Some(v) = invoke_ped_vehicle(inv, ped) {
        return Some((v, "current"));
    }
    if let Some(v) = invoke_ped_last_vehicle(inv, ped) {
        return Some((v, "last_driven"));
    }
    if let Some(v) = remembered {
        return Some((v, "cached"));
    }
    let Some(base) = veh_find_base else {
        return None;
    };
    if let Some(pos) = live_pos
        && (pos.x.abs() > 10.0 || pos.y.abs() > 10.0)
        && let Some(found) = safe_find_protagonist_or_nearby_car(inv, base, pos, 1000.0)
    {
        return Some(found);
    }
    None
}

const SUMMON_SIDE_OFFSET_X: f32 = 4.5;
const SUMMON_SIDE_OFFSET_Y: f32 = 1.5;
const SUMMON_MIN_CLEARANCE: f32 = 4.0;

/// Computes a safe ground destination for a summoned vehicle strictly separated
/// horizontally (`>= 4.0 m`) from the standing protagonist so a summoned vehicle
/// can NEVER drop onto the protagonist's head.
fn compute_summon_dest(
    live_pos: Option<WorldPos>,
    dest_override: Option<WorldPos>,
) -> Option<WorldPos> {
    let mut dest = match (dest_override, live_pos) {
        (Some(d), _) => d,
        (None, Some(p)) => WorldPos {
            x: p.x + SUMMON_SIDE_OFFSET_X,
            y: p.y + SUMMON_SIDE_OFFSET_Y,
            z: p.z,
        },
        (None, None) => return None,
    };
    if let Some(p) = live_pos
        && (dest.x - p.x).hypot(dest.y - p.y) < SUMMON_MIN_CLEARANCE
    {
        dest.x = p.x + SUMMON_SIDE_OFFSET_X;
        dest.y = p.y + SUMMON_SIDE_OFFSET_Y;
        dest.z = p.z;
    }
    Some(dest)
}

/// Moves `veh` to a horizontally offset / cleared ground destination (`>= 4.0 m`
/// away from the standing protagonist), grounds all 4 wheels and repairs it FIRST
/// (evicting any NPC driver if occupied), and THEN seats `ped` cleanly into the
/// driver seat (`-1`) so a summoned vehicle can NEVER drop on the protagonist's head.
fn pull_and_board_vehicle(
    inv: &dyn NativeInvoker,
    ped: [u64; 2],
    veh: [u64; 2],
    dest_opt: Option<WorldPos>,
    live_pos: Option<WorldPos>,
    already_in_veh: bool,
) -> bool {
    let mut ret = [0u64; 4];
    let safe_dest = if already_in_veh {
        dest_opt
    } else {
        dest_opt.and_then(|d| compute_summon_dest(live_pos, Some(d)))
    };

    // 1) Evict any NPC driver cleanly before relocating or boarding.
    if !already_in_veh
        && let Some(npc_driver) = invoke_vehicle_driver(inv, veh)
        && npc_driver != ped
    {
        let _ = inv.invoke(
            native_hash::CLEAR_PED_TASKS,
            &[npc_driver[0], npc_driver[1], 1],
            &mut ret,
        );
        if let Some(d) = safe_dest.or(live_pos) {
            let side = WorldPos { x: d.x + 8.0, y: d.y + 8.0, z: d.z + 1.0 };
            let [sxy, sz] = pack_vec3_slots(side);
            let _ = inv.invoke(
                native_hash::SET_ENTITY_COORDS_NO_OFFSET,
                &[npc_driver[0], npc_driver[1], sxy, sz, 0, 0, 0, f32_arg(0.0)],
                &mut ret,
            );
        }
    }

    // 2) Move vehicle to its offset ground spot (guaranteed >= 4m away from standing
    //    protagonist), ground all 4 wheels, and repair it BEFORE seating the driver.
    if let Some(dest) = safe_dest {
        let [xy, z] = pack_vec3_slots(dest);
        let _ = inv.invoke(
            native_hash::SET_ENTITY_COORDS_NO_OFFSET,
            &[veh[0], veh[1], xy, z, 0, 0, 0, f32_arg(0.0)],
            &mut ret,
        );
        let _ = inv.invoke(
            native_hash::SET_VEHICLE_ON_GROUND_PROPERLY,
            &[veh[0], veh[1], 1, 0, 0],
            &mut ret,
        );
        let _ = inv.invoke(native_hash::SET_VEHICLE_FIXED, &[veh[0], veh[1]], &mut ret);
    }

    // 3) Warp protagonist directly into the grounded driver seat (`-1`).
    if !already_in_veh {
        let _ = inv.invoke(native_hash::CLEAR_PED_TASKS, &[ped[0], ped[1], 0], &mut ret);
        if !inv.invoke(
            native_hash::SET_PED_INTO_VEHICLE,
            &[ped[0], ped[1], veh[0], veh[1], native_hash::SEAT_DRIVER],
            &mut ret,
        ) {
            return false;
        }
    }
    true
}

fn invoke_attr_rank(inv: &dyn NativeInvoker, ped: [u64; 2], idx: usize) -> Option<i32> {
    let mut ret = [0u64; 4];
    inv.invoke(
        native_hash::GET_ATTRIBUTE_RANK,
        &[ped[0], ped[1], idx as u64],
        &mut ret,
    )
    .then_some(ret[0] as i32)
}

fn invoke_special_charge(inv: &dyn NativeInvoker, ped: [u64; 2], slot: u64) -> Option<f32> {
    let mut ret = [0u64; 4];
    if inv.invoke(
        native_hash::VI_GET_SPECIAL_ABILITY_CHARGE,
        &[ped[0], ped[1], slot],
        &mut ret,
    ) {
        let v = ret_f32(&ret);
        if v.is_finite() && (0.0..=10_000.0).contains(&v) {
            return Some(v);
        }
    }
    None
}

/// Directly sets special-ability charge to 100% (`VI_SET_SPECIAL_ABILITY_CHARGE` `0x74C5_D2DA_F356_C98E`,
/// plus fallback `VI_CHARGE_SPECIAL_ABILITY`) across the strictly valid slots `0..SPECIAL_ABILITY_SLOT_COUNT`
/// (`0..2`, matching `PedSpecialAbility` ECS Comp `0x41`) and reads back before->after.
fn fill_special_ability_with_readback(
    inv: &dyn NativeInvoker,
    ped: [u64; 2],
) -> (Option<f32>, Option<f32>, usize) {
    let mut ret = [0u64; 4];
    let mut before: Option<f32> = None;
    for slot in 0..SPECIAL_ABILITY_SLOT_COUNT {
        if let Some(v) = invoke_special_charge(inv, ped, slot) {
            if before.is_none() || v > before.unwrap_or(0.0) {
                before = Some(v);
            }
        }
    }
    let mut ok_calls = 0usize;
    for slot in 0..SPECIAL_ABILITY_SLOT_COUNT {
        if inv.invoke(
            native_hash::VI_SET_SPECIAL_ABILITY_CHARGE,
            &[ped[0], ped[1], slot, f32_arg(1.0)],
            &mut ret,
        ) {
            ok_calls += 1;
        }
        let _ = inv.invoke(
            native_hash::VI_CHARGE_SPECIAL_ABILITY,
            &[ped[0], ped[1], slot, f32_arg(1.0), 0, 0],
            &mut ret,
        );
    }
    let mut after: Option<f32> = None;
    for slot in 0..SPECIAL_ABILITY_SLOT_COUNT {
        if let Some(v) = invoke_special_charge(inv, ped, slot) {
            if after.is_none() || v > after.unwrap_or(0.0) {
                after = Some(v);
            }
        }
    }
    (before, after, ok_calls)
}

fn format_charge_val(v: f32) -> String {
    if v <= 1.5 {
        format!("{:.0}%", (v * 100.0).clamp(0.0, 100.0))
    } else {
        format!("{v:.0}")
    }
}

fn post_native_feedback(slot: &Arc<Mutex<Option<String>>>, msg: impl Into<String>) {
    if let Ok(mut g) = slot.lock() {
        *g = Some(msg.into());
    }
}

/// Telemetry snapshot populated asynchronously on the title thread and read by the UI thread.
#[derive(Clone, Debug, Default)]
struct NativeSnapshot {
    has_ped: bool,
    char_hash: u32,
    live_inv_id: Option<u32>,
    in_vehicle: bool,
    veh_engine_hp: Option<f32>,
    veh_body_hp: Option<f32>,
    veh_fuel_frac: Option<f32>,
    special_charge: Option<f32>,
    selected_attr_idx: usize,
    selected_attr_rank: Option<i32>,
    muscle_rank: Option<i32>,
    vitals_cur: [f32; 6],
    vitals_max: [f32; 6],
    vitals_valid: bool,
}

/// Lowercase ASCII Jenkins One-At-A-Time (JOAAT) hash matching RAGE 9 `0x04fc2180`.
const fn joaat_ascii(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0;
    let mut i = 0;
    while i < bytes.len() {
        let mut b = bytes[i];
        if b >= b'A' && b <= b'Z' {
            b += 32;
        }
        h = h.wrapping_add(b as u32);
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
        i += 1;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h = h.wrapping_add(h << 15);
    h
}

const WEATHER_ZH_TABLE: &[(u32, &str)] = &[
    // Legacy GTA 5 / RDR 2 / GTA 6 compatibility slot hashes (`#0..#16`, plus offline tests)
    (joaat_ascii(b"EXTRASUNNY"), "烈日"),
    (joaat_ascii(b"SUNNY"), "晴朗"),
    (joaat_ascii(b"CLEAR"), "晴空"),
    (joaat_ascii(b"CLEAR_SKY"), "晴空"),
    (joaat_ascii(b"CLEARSKY"), "晴空"),
    (joaat_ascii(b"FAIR"), "晴好"),
    (joaat_ascii(b"BRIGHT"), "明晴"),
    (joaat_ascii(b"HIGHPRESSURE"), "高压晴"),
    (joaat_ascii(b"SUNNY_WINDY"), "晴风"),
    (joaat_ascii(b"CLOUDS"), "多云"),
    (joaat_ascii(b"CLOUDY"), "多云"),
    (joaat_ascii(b"CLOUDS_HIGH"), "高云"),
    (joaat_ascii(b"PARTLY_CLOUDY"), "少云"),
    (joaat_ascii(b"PARTLYCLOUDY"), "少云"),
    (joaat_ascii(b"MOSTLY_CLOUDY"), "厚云"),
    (joaat_ascii(b"MOSTLYCLOUDY"), "厚云"),
    (joaat_ascii(b"SCATTERED_CLOUDS"), "散云"),
    (joaat_ascii(b"SCATTEREDCLOUDS"), "散云"),
    (joaat_ascii(b"BROKEN_CLOUDS"), "碎云"),
    (joaat_ascii(b"FEW_CLOUDS"), "微云"),
    (joaat_ascii(b"OVERCAST"), "阴天"),
    (joaat_ascii(b"OVERCASTDARK"), "暗阴"),
    (joaat_ascii(b"OVERCAST_DARK"), "暗阴"),
    (joaat_ascii(b"OVERCASTBRIGHT"), "亮阴"),
    (joaat_ascii(b"CLEARING"), "转晴"),
    (joaat_ascii(b"SMOG"), "雾霾"),
    (joaat_ascii(b"FOG"), "浓雾"),
    (joaat_ascii(b"FOGGY"), "大雾"),
    (joaat_ascii(b"VERYFOGGY"), "浓雾"),
    (joaat_ascii(b"MIST"), "薄雾"),
    (joaat_ascii(b"MISTY"), "薄雾"),
    (joaat_ascii(b"PATCHYMIST"), "零星薄雾"),
    (joaat_ascii(b"SEAFOG"), "海雾"),
    (joaat_ascii(b"SWAMP_FOG"), "沼泽雾"),
    (joaat_ascii(b"MARSH_FOG"), "湿地雾"),
    (joaat_ascii(b"COASTAL_FOG"), "海岸雾"),
    (joaat_ascii(b"SEA_FOG"), "海雾"),
    (joaat_ascii(b"MORNING_FOG"), "晨雾"),
    (joaat_ascii(b"EVENING_FOG"), "暮雾"),
    (joaat_ascii(b"HAZE"), "薄霾"),
    (joaat_ascii(b"HAZY"), "轻霾"),
    (joaat_ascii(b"HUMID"), "闷湿"),
    (joaat_ascii(b"MUGGY"), "闷热"),
    (joaat_ascii(b"HEAT"), "酷热"),
    (joaat_ascii(b"HEATWAVE"), "热浪"),
    (joaat_ascii(b"DRIZZLE"), "细雨"),
    (joaat_ascii(b"LIGHT_RAIN"), "小雨"),
    (joaat_ascii(b"LIGHTRAIN"), "小雨"),
    (joaat_ascii(b"RAIN_LIGHT"), "小雨"),
    (joaat_ascii(b"SHOWER"), "阵雨"),
    (joaat_ascii(b"SUNSHOWER"), "太阳雨"),
    (joaat_ascii(b"RAIN"), "降雨"),
    (joaat_ascii(b"HEAVY_RAIN"), "暴雨"),
    (joaat_ascii(b"HEAVYRAIN"), "暴雨"),
    (joaat_ascii(b"RAIN_HEAVY"), "暴雨"),
    (joaat_ascii(b"DOWNPOUR"), "倾盆雨"),
    (joaat_ascii(b"MONSOON"), "季风雨"),
    (joaat_ascii(b"THUNDER"), "雷暴"),
    (joaat_ascii(b"THUNDERLIGHTNING"), "雷电"),
    (joaat_ascii(b"THUNDERSTORM"), "雷雨"),
    (joaat_ascii(b"THUNDER_STORM"), "雷雨"),
    (joaat_ascii(b"RAIN_STORM"), "暴风雨"),
    (joaat_ascii(b"STORM"), "风暴"),
    (joaat_ascii(b"SQUALL"), "狂风骤雨"),
    (joaat_ascii(b"HURRICANE"), "飓风"),
    (joaat_ascii(b"TROPICAL"), "热带风暴"),
    (joaat_ascii(b"TROPICAL_STORM"), "热带风暴"),
    (joaat_ascii(b"TROPICALSTORM"), "热带风暴"),
    (joaat_ascii(b"CONVECTION"), "对流云"),
    (joaat_ascii(b"SUPERCELL"), "超级雷暴"),
    (joaat_ascii(b"WINDY"), "大风"),
    (joaat_ascii(b"GALE"), "烈风"),
    (joaat_ascii(b"SANDSTORM"), "沙暴"),
    (joaat_ascii(b"DUST"), "扬尘"),
    (joaat_ascii(b"SMOKE"), "烟雾"),
    (joaat_ascii(b"HAIL"), "冰雹"),
    (joaat_ascii(b"SLEET"), "雨夹雪"),
    (joaat_ascii(b"SNOW"), "下雪"),
    (joaat_ascii(b"SNOWLIGHT"), "小雪"),
    (joaat_ascii(b"BLIZZARD"), "暴雪"),
    (joaat_ascii(b"GROUND_BLIZZARD"), "地吹雪"),
    (joaat_ascii(b"WHITEOUT"), "白朦雪"),
    (joaat_ascii(b"XMAS"), "圣诞雪"),
    (joaat_ascii(b"HALLOWEEN"), "万圣夜"),
    (joaat_ascii(b"NEUTRAL"), "中性"),
    (joaat_ascii(b"DEFAULT"), "默认"),
    (joaat_ascii(b"INTERIOR"), "室内"),
    (joaat_ascii(b"UNDERWATER"), "水下"),
    (joaat_ascii(b"CINEMATIC"), "过场"),
    (joaat_ascii(b"DEBUG"), "调试"),
    // GTA 6 v1.0.2.1 live CWeather table hashes (`#15..#167`, verified from live CWeather + p30 + reg_a)
    (0xa528_5968, "晴朗·旧"),   // #15
    (0xcd48_9a71, "阴天·旧"),   // #16
    // Base / Global full-volumetric weather set (`#17..#47`)
    (0x631a_746f, "高压晴"),    // #17
    (0x6014_de95, "高压晴·暖"), // #18
    (0xcf3a_0f21, "晴空"),      // #19
    (0x8063_d721, "晴空·透"),   // #20
    (0x57f5_3c65, "晴朗"),      // #21
    (0x600e_b461, "薄雾"),      // #22
    (0x9b48_e592, "零星薄雾"),  // #23
    (0x9033_ff87, "大雾"),      // #24
    (0x6563_ba05, "浓雾"),      // #25
    (0x4c62_4f34, "散云"),      // #26
    (0x7447_68b7, "多云"),      // #27
    (0xe606_165b, "厚云"),      // #28
    (0xa3b4_9346, "乌云密布"),  // #29
    (0xbca2_f75c, "阴天·朦"),   // #30
    (0x5ebc_0df0, "阴天"),      // #31
    (0x1fe6_d881, "薄霾"),      // #32
    (0x379a_9462, "热霾"),      // #33
    (0x5299_cda2, "重霾"),      // #34
    (0xc989_b7ca, "暴雨"),      // #35
    (0x2f55_e2be, "中雨"),      // #36
    (0x45fe_30ac, "阵雨"),      // #37
    (0x4c70_f697, "强阵雨"),    // #38
    (0x5f16_1be1, "强阵雨·二"), // #39
    (0x1a53_7e25, "细雨"),      // #40
    (0x6557_9a43, "闷雷"),      // #41
    (0xd321_9601, "雷电"),      // #42
    (0xfa4d_667f, "雷暴"),      // #43
    (0x0669_5aa4, "热带风暴"),  // #44
    (0x0365_3f47, "飓风"),      // #45
    (0xf54c_62ee, "对流散云"),  // #46
    (0xaeb5_ce91, "海雾"),      // #47
    // Winter seasonal variants (`#48..#63`)
    (0x9387_4ce2, "冬·高压晴1"), // #48
    (0x2adb_ad80, "冬·高压晴2"), // #49
    (0xe739_2360, "冬·晴空1"),   // #50
    (0x4965_bb04, "冬·晴空2"),   // #51
    (0x065b_91ae, "冬·晴朗"),    // #52
    (0x6c34_436a, "冬·厚云"),    // #53
    (0x839e_f13c, "冬·薄雾"),    // #54
    (0x649b_7554, "冬·零星雾"),  // #55
    (0xc870_2166, "冬·大雾"),    // #56
    (0xe20f_6b29, "冬·浓雾"),    // #57
    (0xffc3_2da9, "冬·阴天"),    // #58
    (0x84af_b8dc, "冬·散云"),    // #59
    (0x42e1_b4e4, "冬·细雨"),    // #60
    (0x29fe_df36, "冬·雷阵雨"),  // #61
    (0xd8eb_1714, "冬·对流云"),  // #62
    (0x8b0f_7305, "冬·海雾"),    // #63
    // Spring seasonal variants (`#64..#86`)
    (0x4c4e_fb9c, "春·高压晴1"), // #64
    (0x99b2_c992, "春·高压晴2"), // #65
    (0x03b6_a39b, "春·晴空"),    // #66
    (0x5c46_ef51, "春·晴朗"),    // #67
    (0xa710_cc6b, "春·散云"),    // #68
    (0xd544_e88c, "春·厚云"),    // #69
    (0x338d_5a98, "春·阴天"),    // #70
    (0xa12d_089e, "春·多云"),    // #71
    (0x7fd1_ed76, "春·细雨"),    // #72
    (0x53c9_e2f1, "春·中雨"),    // #73
    (0x2ced_daa8, "春·暴雨"),    // #74
    (0xfb24_bc2d, "春·阵雨1"),   // #75
    (0x8a19_0ddb, "春·太阳雨"),  // #76
    (0x36b0_ae4d, "春·阵雨2"),   // #77
    (0xffd5_d8b7, "春·暗阵雨"),  // #78
    (0x15e6_52cd, "春·雷阵雨"),  // #79
    (0x3300_1e02, "春·阵雨3"),   // #80
    (0xc180_6b5a, "春·对流云"),  // #81
    (0xa8ab_a221, "春·薄雾"),    // #82
    (0x5366_16c0, "春·零星雾"),  // #83
    (0x03f7_cf58, "春·大雾"),    // #84
    (0x6753_55ea, "春·浓雾"),    // #85
    (0x5f2a_5843, "春·海雾"),    // #86
    // Summer seasonal variants (`#87..#119`)
    (0xf144_4588, "夏·高压晴"),  // #87
    (0xb6d6_09db, "夏·晴空1"),   // #88
    (0x939f_de02, "夏·晴朗"),    // #89
    (0x194e_77f6, "夏·晴空2"),   // #90
    (0xf0d2_dfee, "夏·散云1"),   // #91
    (0xa169_49be, "夏·散云2"),   // #92
    (0x8c06_5e51, "夏·多云"),    // #93
    (0xf935_5365, "夏·薄霾1"),   // #94
    (0x825b_b78a, "夏·薄霾2"),   // #95
    (0xcfc8_c858, "夏·重霾"),    // #96
    (0x3a56_b2b2, "夏·厚云1"),   // #97
    (0xeb29_ae48, "夏·厚云2"),   // #98
    (0x7ca2_3e01, "夏·乌云"),    // #99
    (0xcc23_0bc1, "夏·阴天1"),   // #100
    (0x1a56_2d08, "夏·阴天2"),   // #101
    (0x0f24_5231, "夏·阴天3"),   // #102
    (0xb277_204a, "夏·中雨"),    // #103
    (0xf5d3_6c70, "夏·暴雨"),    // #104
    (0x2859_1695, "夏·阵雨1"),   // #105
    (0x4049_fa3a, "夏·太阳雨"),  // #106
    (0xabf2_18ce, "夏·阵雨2"),   // #107
    (0xc804_e97e, "夏·暗阵雨"),  // #108
    (0x414e_a9a1, "夏·雷阵雨"),  // #109
    (0xc9fd_cc1f, "夏·阵雨3"),   // #110
    (0x6982_6357, "夏·强阵雨1"), // #111
    (0x638b_5a04, "夏·强阵雨2"), // #112
    (0x6752_3c6f, "夏·细雨"),    // #113
    (0xcf40_f840, "夏·闷雷"),    // #114
    (0x84fd_42dc, "夏·阴雷"),    // #115
    (0x5b0f_c684, "夏·雷电"),    // #116
    (0x770d_508e, "夏·雷暴"),    // #117
    (0x4827_7893, "夏·热带风暴"), // #118
    (0x1cc0_21e0, "夏·对流云"),  // #119
    // Autumn seasonal variants (`#120..#150`, `#153..#154`)
    (0x66a5_c215, "秋·高压晴"),  // #120
    (0xa073_0cc0, "秋·晴空1"),   // #121
    (0x1fef_95b5, "秋·晴空2"),   // #122
    (0x73e2_8c8a, "秋·晴朗"),    // #123
    (0x43f7_d610, "秋·散云1"),   // #124
    (0x5f20_7315, "秋·散云2"),   // #125
    (0xa981_634b, "秋·多云"),    // #126
    (0x5d57_71eb, "秋·厚云"),    // #127
    (0xb6fb_e7b4, "秋·乌云"),    // #128
    (0x39b6_473a, "秋·薄霾"),    // #129
    (0xeb89_e1ab, "秋·阴天1"),   // #130
    (0x4329_ef95, "秋·阴天2"),   // #131
    (0x2fa2_4e77, "秋·中雨"),    // #132
    (0x5048_70d9, "秋·暴雨"),    // #133
    (0x09a1_8f8e, "秋·阵雨1"),   // #134
    (0x8a3b_c54c, "秋·太阳雨"),  // #135
    (0xd724_7f6a, "秋·阵雨2"),   // #136
    (0x0159_6b6e, "秋·暗阵雨"),  // #137
    (0x4686_f736, "秋·雷阵雨"),  // #138
    (0x92b2_c984, "秋·阵雨3"),   // #139
    (0x5888_2776, "秋·强阵雨1"), // #140
    (0x3fd1_fe72, "秋·强阵雨2"), // #141
    (0x748a_55e2, "秋·细雨"),    // #142
    (0xce56_f454, "秋·闷雷"),    // #143
    (0x1270_4df4, "秋·阴雷"),    // #144
    (0x437d_dd7d, "秋·雷电"),    // #145
    (0xcae7_fd46, "秋·雷暴"),    // #146
    (0x0b40_af36, "秋·热带风暴"), // #147
    (0x2392_c7ac, "秋·飓风"),    // #148
    (0x7556_5573, "秋·薄雾"),    // #149
    (0x098e_f45b, "秋·零星雾"),  // #150
    (0xaaf1_1679, "秋·对流云"),  // #153
    (0x9837_eac2, "秋·海雾"),    // #154
    // Special / Cutscene / Scripted volumetric presets (`#151..#152`, `#155..#167`)
    (0xe6bd_6234, "特·大雾1"),   // #151
    (0xb2af_5041, "特·浓雾"),    // #152
    (0x628e_100a, "特·热霾1"),   // #155
    (0x510b_3e60, "特·散云"),    // #156
    (0x666c_0c6d, "特·热霾2"),   // #157
    (0x8547_d6e5, "特·热霾3"),   // #158
    (0x8f5b_d925, "特·阴天1"),   // #159
    (0xc08a_a363, "特·晴空1"),   // #160
    (0x5fc9_7822, "特·多云"),    // #161
    (0x8ae0_60c5, "特·薄雾1"),   // #162
    (0x7cb2_c46a, "特·零星雾"),  // #163
    (0x552c_0d4b, "特·大雾2"),   // #164
    (0xbde8_630a, "特·晴空2"),   // #165
    (0xb5de_659a, "特·阴天2"),   // #166
    (0x3a27_4b89, "特·薄雾2"),   // #167
];

/// Fallback category mapping for `CWeatherType.p30->name_hash` (`[entry + 0x30] -> +0x00`),
/// guaranteeing human-readable Simplified Chinese labels even for future/unknown weather hashes.
const WEATHER_CATEGORY_ZH_TABLE: &[(u32, &str)] = &[
    (0xf5a8_7b65, "高压晴"),   // HIGHPRESSURE
    (0x36a8_3d84, "晴空"),     // CLEAR
    (0x614a_1f91, "晴朗"),     // SUNNY
    (0x2547_e9ac, "薄雾"),     // MIST
    (0x4b3f_b235, "零星薄雾"), // PATCHYMIST
    (0xae73_7644, "大雾"),     // FOGGY
    (0x8da8_eac2, "浓雾"),     // VERYFOGGY
    (0x7e85_4040, "散云"),     // SCATTEREDCLOUDS
    (0x30fd_af5c, "多云"),     // CLOUDS
    (0xd978_b73f, "厚云"),     // live p30 category hash (JOAAT HEAVYCLOUDS = 0x444bd7d3)
    (0x444b_d7d3, "厚云"),     // HEAVYCLOUDS
    (0x5c09_9fcf, "暗云"),     // live p30 category hash (JOAAT DARKCLOUDS = 0xf658051e)
    (0xf658_051e, "暗云"),     // DARKCLOUDS
    (0xbb89_8d2d, "阴天"),     // OVERCAST
    (0xa36c_3a9d, "亮阴"),     // OVERCASTBRIGHT
    (0xe772_2212, "薄霾"),     // live p30 category hash (JOAAT HAZE = 0x149534bc)
    (0x1495_34bc, "薄霾"),     // HAZE
    (0x540f_f6d4, "重霾"),     // live p30 category hash (JOAAT HEAVYHAZE = 0x07620769)
    (0x0762_0769, "重霾"),     // HEAVYHAZE
    (0x54a6_9840, "中雨"),     // RAIN
    (0x7d71_0bf6, "暴雨"),     // HEAVYRAIN
    (0xe726_79d5, "阵雨"),     // SHOWER
    (0x995c_7f44, "细雨"),     // DRIZZLE
    (0xb677_829f, "闷雷"),     // THUNDER
    (0x606d_fa69, "雷电"),     // THUNDERLIGHTNING
    (0x7c1c_4a13, "雷暴"),     // THUNDERSTORM
    (0x6515_d1fa, "热带风暴"), // TROPICALSTORM
    (0x320d_0951, "飓风"),     // HURRICANE
    (0xfd40_6c56, "对流云"),   // CONVECTION
    (0xc54b_d238, "海雾"),     // SEAFOG
];

/// Curated front-of-cycle order for the 26 distinct full-volumetric GTA 6 base weather presets
/// (clear -> clouds -> fog -> haze -> rain -> storm -> hurricane), placed ahead of seasonal variants.
const CORE_WEATHER_PRIORITY_HASHES: &[u32] = &[
    0x631a_746f, // #17 高压晴
    0xcf3a_0f21, // #19 晴空
    0x57f5_3c65, // #21 晴朗
    0x4c62_4f34, // #26 散云
    0xf54c_62ee, // #46 对流散云
    0x7447_68b7, // #27 多云
    0xe606_165b, // #28 厚云
    0xa3b4_9346, // #29 乌云密布
    0x5ebc_0df0, // #31 阴天
    0x600e_b461, // #22 薄雾
    0x9b48_e592, // #23 零星薄雾
    0x9033_ff87, // #24 大雾
    0x6563_ba05, // #25 浓雾
    0xaeb5_ce91, // #47 海雾
    0x1fe6_d881, // #32 薄霾
    0x5299_cda2, // #34 重霾
    0x1a53_7e25, // #40 细雨
    0x45fe_30ac, // #37 阵雨
    0x4c70_f697, // #38 强阵雨
    0x2f55_e2be, // #36 中雨
    0xc989_b7ca, // #35 暴雨
    0x6557_9a43, // #41 闷雷
    0xd321_9601, // #42 雷电
    0xfa4d_667f, // #43 雷暴
    0x0669_5aa4, // #44 热带风暴
    0x0365_3f47, // #45 飓风
];

/// Maps live `CWeather` entry `name_hash` (`[base + 0xab45eb8] + idx * 0x38`) to clear
/// Simplified Chinese weather labels. Completely order-independent: never guesses array indices.
fn weather_hash_to_zh(hash: u32) -> Option<&'static str> {
    WEATHER_ZH_TABLE.iter().find(|&&(h, _)| h == hash).map(|&(_, label)| label)
}

/// Maps live `CWeatherType` volumetric category hash (`[entry + 0x30] -> +0x00`) to Chinese.
fn weather_category_hash_to_zh(cat_hash: u32) -> Option<&'static str> {
    WEATHER_CATEGORY_ZH_TABLE.iter().find(|&&(h, _)| h == cat_hash).map(|&(_, label)| label)
}

fn format_weather_name(idx: u32, hash: Option<u32>, cat_hash: Option<u32>) -> String {
    if let Some(zh) = hash.and_then(weather_hash_to_zh).or_else(|| cat_hash.and_then(weather_category_hash_to_zh)) {
        format!("{zh}(#{idx})")
    } else {
        format!("编号 {idx}")
    }
}

/// Computes the global rain intensity override (`RVA_RAIN_GLOBAL_OVR = 0x09e6ffd0`) for a locked
/// weather preset so convective rain/storm/drizzle presets start raining immediately even inside
/// volumetric cloud gaps, while dry/fog/cloud/auto states cleanly restore `-1.0f` (engine default).
fn weather_target_rain_override(
    hash: Option<u32>,
    cat_hash: Option<u32>,
    precip_hash: Option<u32>,
    is_dry: bool,
) -> f32 {
    if is_dry {
        return -1.0;
    }
    // Check volumetric category first (covers both base #17..#47 and all seasonal variants).
    match cat_hash.unwrap_or(0) {
        0x7d71_0bf6 | 0x6515_d1fa | 0x320d_0951 => return 1.0, // HEAVYRAIN / TROPICALSTORM / HURRICANE
        0x7c1c_4a13 | 0x54a6_9840 => return 0.75,              // THUNDERSTORM / RAIN
        0xe726_79d5 | 0x606d_fa69 | 0xb677_829f => {
            // Heavy shower precip (`0x60ce51bb` / `0x753496ae`) gets stronger rain than light shower.
            return match precip_hash.unwrap_or(0) {
                0x60ce_51bb => 0.85,
                0x7534_96ae => 0.70,
                _ => 0.50,
            };
        }
        0x995c_7f44 => return 0.30, // DRIZZLE
        _ => {}
    }
    // Fallback by weather label / precip_hash for legacy/synthetic tables.
    if let Some(lbl) = hash.and_then(weather_hash_to_zh) {
        if lbl.contains("暴雨") || lbl.contains("风暴") || lbl.contains("飓风") {
            return 1.0;
        }
        if lbl.contains("雷暴") || lbl.contains("强阵雨") || lbl.contains("中雨") || lbl.contains("降雨") {
            return 0.75;
        }
        if lbl.contains("阵雨") || lbl.contains("太阳雨") || lbl.contains("雷电") || lbl.contains("阴雷") {
            return 0.50;
        }
        if lbl.contains("细雨") {
            return 0.30;
        }
    }
    match precip_hash.unwrap_or(0) {
        0 | WEATHER_PRECIP_DRY_HASH => -1.0,
        0x60ce_51bb | 0xf10e_1333 => 1.0,
        0x7534_96ae | 0x2045_4440 => 0.75,
        0x2c20_7b4e | 0x342d_c4b6 | 0xce5f_f86f => 0.30,
        _ => 0.55,
    }
}

/// Falling snow intensity tiers (`0 = 关`, `1 = 小雪`, `2 = 中雪`, `3 = 大雪`, `4 = 暴风雪`).
/// Tuple: `(UI label, short tag, rain_global_ovr, snow_emitter_ovr, snow_ovr, shader_fall, is_blizzard)`.
///
/// Driving pure-white 5-layer parallax HDR snowflakes via `76cf21306691cd0c` (`shader_fall`) while
/// setting `RVA_RAIN_GLOBAL_OVR = 0.0` + `RVA_SNOW_EMITTER_OVR = -1.0` in active snow/blizzard modes:
///   1. Eliminates the RTGI dark-speck native particle bug 100% (pure luminous white in `--rt` & `nodxr`);
///   2. Stops `#45 飓风` Hurricane from flooding wet mirror rain puddles onto snow-covered roads, while
///      preserving 100% of Hurricane's violent wind physics, bending palm trees, storm fog & wind audio!
const SNOW_FALL_PRESETS: [(&str, &str, f32, f32, f32, f32, bool); 5] = [
    ("关", "关", -1.0, -1.0, -1.0, 0.00, false),
    ("小雪", "小雪", 0.00, -1.0, 0.35, 0.40, false),
    ("中雪", "中雪", 0.00, -1.0, 0.70, 0.78, false),
    ("大雪", "大雪", 0.00, -1.0, 1.00, 1.25, false),
    ("暴风雪", "暴风雪", 0.00, -1.0, 1.00, 1.95, true),
];
const SNOW_FALL_DEFAULT_ACTIVE: usize = 2; // 中雪
const HURRICANE_WEATHER_HASH: u32 = 0x0365_3f47;
const HURRICANE_WEATHER_FALLBACK_IDX: u32 = 45;

/// Ground snow thickness tiers (`0 = 关`, `1 = 浅雪 5cm`, `2 = 中雪 12cm`, `3 = 厚雪 22cm`, `4 = 暴雪 50cm`).
/// Tuple: `(UI label, short tag, shader depth scale [1.0=10cm], native CSnowTracks depth)`.
const SNOW_DEPTH_PRESETS: [(&str, &str, f32, f32); 5] = [
    ("关", "关", 0.0, 0.0),
    ("浅雪(5cm)", "浅雪", 0.50, 0.55),
    ("中雪(12cm)", "中雪", 1.20, 1.35),
    ("厚雪(22cm)", "厚雪", 2.20, 2.40),
    ("暴雪(50cm)", "50cm", 5.00, 4.50),
];
const SNOW_DEPTH_DEFAULT_ACTIVE: usize = 2; // 中雪(12cm)

/// One-click snow combo presets `(fall_idx, depth_idx)` cycled by `Row::SnowMode`.
/// Users can also mix any custom `小/中/大雪/暴风雪 × 浅/中/厚/50cm` on the two rows below.
const SNOW_COMBO_PRESETS: [(usize, usize); 7] = [
    (0, 0), // 关
    (1, 1), // 小雪+浅雪 (5cm)
    (2, 2), // 中雪+中雪 (12cm)
    (3, 3), // 大雪+厚雪 (22cm)
    (3, 4), // 大雪+50cm (37cm mid-calf + car tire snowpack)
    (4, 4), // 暴风雪+50cm (Hurricane wind/fog + 100% rain->snow blizzard + 40cm drifts!)
    (0, 4), // 仅50cm (37cm snowpack, no falling flakes)
];

fn snow_combo_label(fall_idx: usize, depth_idx: usize) -> String {
    let f = fall_idx.min(SNOW_FALL_PRESETS.len() - 1);
    let d = depth_idx.min(SNOW_DEPTH_PRESETS.len() - 1);
    match (f, d) {
        (0, 0) => "关".to_owned(),
        (f, 0) => format!("仅{}", SNOW_FALL_PRESETS[f].1),
        (0, d) => format!("仅{}", SNOW_DEPTH_PRESETS[d].1),
        (f, d) => format!("{}+{}", SNOW_FALL_PRESETS[f].1, SNOW_DEPTH_PRESETS[d].1),
    }
}

/// Road & all-surface real-time 3D POM footprint + vehicle tire-rut carving strength presets.
const SNOW_TRACK_PRESETS: [(&str, f32); 4] = [
    ("关", 0.0),
    ("浅压", 0.65),
    ("标准", 1.05),
    ("深压", 1.50),
];
const SNOW_TRACK_DEFAULT_IDX: usize = 2;

/// Calibrated GTA 6 native `CSnowTracks` / `DeepSurface` 3D terrain vertex displacement parameters
/// for each F6 ground-snow depth tier (applies to the 24 native deformable soft ground materials:
/// beach sand, mud, dirt, grass; zero tearing, byte-exact restore on disable).
#[derive(Clone, Copy, Debug)]
struct Snow3dDeformTier {
    /// Global `CSnowTracks` displacement multiplier at `prof_obj + 0x44` (vanilla `2.10`).
    obj44: f32,
    /// Persistent `deepsurface_uav` heightmap stamp weights (`0x50ecc50`: `+0x28/+0x2c/+0x30/+0x34`, `+0x54`, `+0x60`, `+0x7c`, `+0x80`).
    stamp_28: f32,
    stamp_2c: f32,
    stamp_30: f32,
    stamp_34: f32,
    stamp_54: f32,
    stamp_60: f32,
    stamp_7c: f32,
    stamp_80: f32,
    /// Live GPU `trailmapDeformData` cbuffer displacement params (`0x50ed9d4`: `+0x64..+0x74`).
    gpu_64: f32,
    gpu_68: f32,
    gpu_6c: f32,
    gpu_70: f32,
    gpu_74: f32,
}

const SNOW_3D_DEFORM_PRESETS: [Snow3dDeformTier; 5] = [
    // 0: 关 (vanilla native snow slot 0)
    Snow3dDeformTier {
        obj44: 2.10, stamp_28: 1.0, stamp_2c: 2.0, stamp_30: 4.0, stamp_34: 1.0,
        stamp_54: 1.4, stamp_60: 0.5, stamp_7c: 0.75, stamp_80: 0.10,
        gpu_64: 0.45, gpu_68: 0.70, gpu_6c: 1.00, gpu_70: 0.00, gpu_74: 2.60,
    },
    // 1: 浅雪(5cm) — light natural ~8cm 3D depression
    Snow3dDeformTier {
        obj44: 2.10, stamp_28: 0.85, stamp_2c: 1.6, stamp_30: 3.2, stamp_34: 0.85,
        stamp_54: 1.1, stamp_60: 0.45, stamp_7c: 0.65, stamp_80: 0.10,
        gpu_64: 0.45, gpu_68: 0.70, gpu_6c: 0.75, gpu_70: 0.00, gpu_74: 2.60,
    },
    // 2: 中雪(12cm) — crisp ~15cm 3D footprints with subtle snow lip
    Snow3dDeformTier {
        obj44: 2.85, stamp_28: 1.45, stamp_2c: 2.8, stamp_30: 5.4, stamp_34: 1.40,
        stamp_54: 1.9, stamp_60: 0.80, stamp_7c: 1.05, stamp_80: 0.18,
        gpu_64: 0.75, gpu_68: 1.00, gpu_6c: 1.60, gpu_70: 0.06, gpu_74: 3.20,
    },
    // 3: 厚雪(22cm) — verified 143a sweet spot (~25cm real 3D ankle-deep depression, zero tearing)
    Snow3dDeformTier {
        obj44: 3.80, stamp_28: 2.20, stamp_2c: 4.0, stamp_30: 7.5, stamp_34: 2.00,
        stamp_54: 2.6, stamp_60: 1.20, stamp_7c: 1.40, stamp_80: 0.28,
        gpu_64: 1.10, gpu_68: 1.30, gpu_6c: 2.40, gpu_70: 0.15, gpu_74: 3.80,
    },
    // 4: 暴雪(50cm) — verified 143b deep sweet spot (~35cm real 3D snow trench & raised snowbank, zero cliff tearing)
    Snow3dDeformTier {
        obj44: 4.80, stamp_28: 3.20, stamp_2c: 6.0, stamp_30: 10.5, stamp_34: 2.80,
        stamp_54: 3.8, stamp_60: 1.80, stamp_7c: 1.80, stamp_80: 0.38,
        gpu_64: 1.60, gpu_68: 1.80, gpu_6c: 3.20, gpu_70: 0.25, gpu_74: 4.80,
    },
];

/// Snapshot of original `CSnowTracks` deformable material bytes, native snow profile `[0]` bytes,
/// and `prof_obj + 0x44` global displacement multiplier so disabling snow restores exact vanilla memory.
#[derive(Clone, Debug, PartialEq)]
struct SavedSnowTracks {
    mgr_ptr: usize,
    mat_ptr: usize,
    orig_mats: Vec<(usize, u8)>,
    prof0_addr: Option<usize>,
    orig_prof0_bytes: [u8; SNOW_TRACKS_PROF_STRIDE],
    prof_obj_scale_addr: Option<usize>,
    orig_prof_obj_scale: f32,
}

/// Snapshot of original `CFallenSnow` fields saved before activating ground snow so toggling
/// back to `Off` or `FallingOnly` restores exact vanilla state and 0.00 ms deferred pass cost.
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

/// Unified Tab 1 wanted control selector (`永不通缉 <-> 0星(清零) <-> 1..=max星`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WantedControlMode {
    NeverWanted,
    Stars(i32),
}

impl WantedControlMode {
    fn step(self, dir: isize, max_stars: i32) -> Self {
        let max_s = max_stars.clamp(1, 6);
        let states = (max_s + 2) as isize; // 0 = NeverWanted, 1 = 0星, 2..=max_s+1 = 1..=max_s星
        let cur = match self {
            Self::NeverWanted => 0isize,
            Self::Stars(s) => (s.clamp(0, max_s) + 1) as isize,
        };
        let next = (cur + dir).rem_euclid(states);
        if next == 0 {
            Self::NeverWanted
        } else {
            Self::Stars((next - 1) as i32)
        }
    }

    fn short_label(self) -> String {
        match self {
            Self::NeverWanted => "永不通缉".to_owned(),
            Self::Stars(0) => "0星(清零)".to_owned(),
            Self::Stars(n) => format!("{n}星"),
        }
    }
}

/// Tracks the currently locked vehicle for `Row::VehDoorLock` so we always unlock the old
/// vehicle on vehicle switch, on player exit (never trapping the player outside), and on toggle-off.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DoorLockTrack {
    locked_veh: Option<[u64; 2]>,
    restore_status: u32,
}

/// Sanitizes an observed door-lock status before saving it as a restore target so we never
/// restore back into a trapped/blocked lock state (`4` traps inside, `10` blocks re-entry).
fn sanitize_restore_door_lock(observed: u32) -> u32 {
    if observed == 0
        || observed == 4
        || observed == native_hash::CARLOCK_CANNOT_ENTER
        || observed > 20
    {
        native_hash::CARLOCK_UNLOCKED
    } else {
        observed
    }
}

/// Synchronizes anti-drag / door-lock protection on the title thread:
/// - Always sets `CPedConfigFlag 253` (`PCF_DontDragMeOutCar`, verified in `CanPedJackPed`
///   `0x0385e800`) to `enabled`, protecting even in convertibles/motorbikes or with open doors.
/// - While `enabled` and inside a vehicle: unlocks any previously tracked vehicle on switch,
///   records the new vehicle's sanitized pre-lock state, and applies `CARLOCK_CANNOT_ENTER (10)`
///   (blocks NPC/police entry & window smash while leaving player Y/F exit 100% unblocked).
/// - On player exit (`veh_opt.is_none()`) or toggle-off (`!enabled`): immediately restores the
///   tracked vehicle's door lock state so the player can always re-enter freely.
///
/// Returns `(ok_native_calls, vehicle_locked_now)`.
fn sync_veh_door_lock(
    inv: &dyn NativeInvoker,
    ped: [u64; 2],
    veh_opt: Option<[u64; 2]>,
    enabled: bool,
    track_arc: &Arc<Mutex<DoorLockTrack>>,
) -> (usize, bool) {
    let mut ret = [0u64; 4];
    let mut ok = 0usize;
    if inv.invoke(
        native_hash::SET_PED_CONFIG_FLAG,
        &[
            ped[0],
            ped[1],
            native_hash::PED_CONFIG_FLAG_DONT_DRAG_OUT,
            u64::from(enabled),
        ],
        &mut ret,
    ) {
        ok += 1;
    }

    let mut track = track_arc.lock().unwrap_or_else(|e| e.into_inner());
    let mut locked_now = false;
    if enabled {
        match veh_opt {
            Some(veh) => {
                if let Some(old_veh) = track.locked_veh
                    && old_veh != veh
                {
                    let restore = sanitize_restore_door_lock(track.restore_status);
                    if inv.invoke(
                        native_hash::SET_VEHICLE_DOORS_LOCKED,
                        &[old_veh[0], old_veh[1], u64::from(restore)],
                        &mut ret,
                    ) {
                        ok += 1;
                    }
                    track.locked_veh = None;
                }
                if track.locked_veh != Some(veh) {
                    let observed = if inv.invoke(
                        native_hash::GET_VEHICLE_DOOR_LOCK_STATUS,
                        &[veh[0], veh[1]],
                        &mut ret,
                    ) {
                        ret[0] as u32
                    } else {
                        native_hash::CARLOCK_UNLOCKED
                    };
                    track.restore_status = sanitize_restore_door_lock(observed);
                    track.locked_veh = Some(veh);
                }
                if inv.invoke(
                    native_hash::SET_VEHICLE_DOORS_LOCKED,
                    &[veh[0], veh[1], u64::from(native_hash::CARLOCK_CANNOT_ENTER)],
                    &mut ret,
                ) {
                    ok += 1;
                    locked_now = true;
                }
            }
            None => {
                // Player exited vehicle: immediately unlock it so they can re-enter freely.
                if let Some(old_veh) = track.locked_veh.take() {
                    let restore = sanitize_restore_door_lock(track.restore_status);
                    if inv.invoke(
                        native_hash::SET_VEHICLE_DOORS_LOCKED,
                        &[old_veh[0], old_veh[1], u64::from(restore)],
                        &mut ret,
                    ) {
                        ok += 1;
                    }
                }
            }
        }
    } else {
        let prev_locked = track.locked_veh.take();
        if let Some(old_veh) = prev_locked {
            let restore = sanitize_restore_door_lock(track.restore_status);
            if inv.invoke(
                native_hash::SET_VEHICLE_DOORS_LOCKED,
                &[old_veh[0], old_veh[1], u64::from(restore)],
                &mut ret,
            ) {
                ok += 1;
            }
        }
        // Defensive unlock if player is currently seated in a different vehicle still at state 10.
        if let Some(veh) = veh_opt
            && prev_locked != Some(veh)
            && inv.invoke(native_hash::GET_VEHICLE_DOOR_LOCK_STATUS, &[veh[0], veh[1]], &mut ret)
            && (ret[0] as u32) == native_hash::CARLOCK_CANNOT_ENTER
            && inv.invoke(
                native_hash::SET_VEHICLE_DOORS_LOCKED,
                &[veh[0], veh[1], u64::from(native_hash::CARLOCK_UNLOCKED)],
                &mut ret,
            )
        {
            ok += 1;
        }
    }
    (ok, locked_now)
}

/// Result of authoritatively probing whether the player ped is currently in the driver seat.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DrivenVehProbe {
    /// Confirmed not driving any vehicle (on foot OR passenger in another ped's vehicle).
    NotDriving,
    /// Native query transiently failed; cannot distinguish exit from bridge hiccup.
    Unknown,
    /// Confirmed driving this exact vehicle (`GET_DRIVER_OF_VEHICLE(veh) == ped`).
    Driving([u64; 2]),
}

/// Probes whether `ped` is actively driving a vehicle, distinguishing confirmed exit/passenger
/// status (`NotDriving`) from transient native bridge failure (`Unknown`).
fn probe_driven_vehicle(inv: &dyn NativeInvoker, ped: [u64; 2]) -> DrivenVehProbe {
    let mut ret = [0u64; 4];
    if !inv.invoke(native_hash::GET_VEHICLE_PED_IS_USING, &[ped[0], ped[1], 0], &mut ret) {
        return DrivenVehProbe::Unknown;
    }
    let veh = [ret[0], ret[1]];
    if veh[0] == 0 && veh[1] == 0 {
        return DrivenVehProbe::NotDriving;
    }
    ret = [0u64; 4];
    if !inv.invoke(native_hash::GET_DRIVER_OF_VEHICLE, &[veh[0], veh[1]], &mut ret) {
        return DrivenVehProbe::Unknown;
    }
    let driver = [ret[0], ret[1]];
    if driver == ped {
        DrivenVehProbe::Driving(veh)
    } else {
        DrivenVehProbe::NotDriving
    }
}

/// Converts a displayed engine multiplier (`0.5X`..`10.0X`, stock `1.0X`) into the engine's
/// additive `f0` drive-force delta (`1.0 + f0` at `0x28e833` / `0x2e4fce1`):
/// `1.0X -> 0.0` (stock), `0.5X -> -0.5`, `2.0X -> 1.0`, `5.0X -> 4.0`, `10.0X -> 9.0`.
fn veh_power_mult_to_cheat_f0(mult: f32) -> f32 {
    if !mult.is_finite() || (mult - 1.0).abs() <= 0.01 {
        0.0
    } else {
        (mult - 1.0).clamp(-0.9, 9.0)
    }
}

/// Writes `PhysComp_0c + 0xb8` (`f0`) directly when AOB-verified ECS resolution is available.
/// When `veh_phys_base.is_some()`, NEVER degrades to retail `SET_VEHICLE_CHEAT_POWER_INCREASE`
/// (`0x4a9e620` -> `0x515da50`), which alters adjacent `f1`/`f2` on flagged vehicles; native
/// fallback is only used when no AOB-verified image is available.
fn apply_veh_power_f0(
    inv: &dyn NativeInvoker,
    veh: [u64; 2],
    veh_phys_base: Option<usize>,
    f0: f32,
) -> bool {
    if let Some(base) = veh_phys_base {
        return match resolve_veh_tune_comps_by_handle(base, veh) {
            VehHandleLookup::Live { phys_comp: Some(pc), .. } => write_veh_power_f0(pc, f0),
            _ => false,
        };
    }
    let mut ret = [0u64; 4];
    inv.invoke(native_hash::SET_VEHICLE_CHEAT_POWER_INCREASE, &[veh[0], veh[1], f32_arg(f0)], &mut ret)
}

/// Per-field ownership & stock-baseline tracking for a single raw ECS `f32` tuning parameter.
/// Float mutation and `PhysComp_0c + 0xd9` dirty notification are tracked independently so a
/// dirty-byte or readback failure AFTER the float already landed can NEVER lose `orig` or mistake
/// an already-restored float for an external script overwrite.
#[derive(Clone, Copy, Debug, PartialEq)]
struct OwnedF32Field {
    /// Original stock value recorded strictly BEFORE our first write.
    orig: f32,
    /// Last confirmed float value in memory (or pre-attempt value when `uncertain_alt` is `Some`).
    last_written: f32,
    /// `true` while the trainer owns this field; drops to `false` if a script changes it so we
    /// yield instead of fighting or clobbering the script.
    owned: bool,
    /// `true` once the float itself is confirmed at the desired restored/handoff target (or yielded).
    restored: bool,
    /// `true` while a `PhysComp_0c + 0xd9` dirty notification still needs confirmation.
    dirty_pending: bool,
    /// When the last float write returned `false` AND readback returned `None`, memory may hold
    /// either `last_written` or `uncertain_alt`. Retaining the baseline guarantees OFF/exit still
    /// restores if the write actually landed.
    uncertain_alt: Option<f32>,
}

impl OwnedF32Field {
    fn needs_restore(&self, desired: f32) -> bool {
        self.owned
            && (!self.restored
                || self.dirty_pending
                || self.uncertain_alt.is_some()
                || (self.last_written - desired).abs() > 0.01)
    }

    fn matches_known(&self, cur: f32) -> bool {
        (cur - self.last_written).abs() <= VEH_FIELD_TOLERANCE
            || self
                .uncertain_alt
                .is_some_and(|alt| (cur - alt).abs() <= VEH_FIELD_TOLERANCE)
    }
}

/// Per-field state for every native and raw ECS knob modified on a single tuned vehicle.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct VehTuneFields {
    raw_top_speed: Option<OwnedF32Field>,
    raw_power_f0: Option<OwnedF32Field>,
    raw_grip_f4: Option<OwnedF32Field>,
    raw_gravity: Option<OwnedF32Field>,
    /// `true` when the user explicitly adjusted or reset `Row::VehPower` while Max Tune owned this
    /// car, so toggling Max Tune OFF while still driving hands off `Some(live_f0)` (including
    /// `Some(0.0)` after a `5.0X -> 1.0X` reset) rather than reverting to an older boosted `orig`.
    /// Stays `true` across split retries while staying in the same car so completed `0.0` handoffs
    /// are never reverted back to `orig` while another field (`base_comp`) is still pending.
    power_explicit_handoff: bool,
    /// `true` once the explicit live-`VehPower` handoff has actually landed for the current OFF
    /// restore cycle (distinct from `power_explicit_handoff` so `has_raw_dirty()` clears once done
    /// while `power_override` keeps pinning `Some(live_f0)` until the whole restore entry closes).
    power_handoff_done: bool,
    native_top_speed_dirty: bool,
    native_power_dirty: bool,
    native_tyres_dirty: bool,
    native_strong_dirty: bool,
    native_fuel_dirty: bool,
}

impl VehTuneFields {
    fn has_raw_dirty(&self) -> bool {
        (self.power_explicit_handoff && !self.power_handoff_done)
            || [self.raw_top_speed, self.raw_power_f0, self.raw_grip_f4, self.raw_gravity]
                .into_iter()
                .flatten()
                .any(|f| {
                    f.owned && (!f.restored || f.dirty_pending || f.uncertain_alt.is_some())
                })
    }

    fn has_native_dirty(&self) -> bool {
        self.native_top_speed_dirty
            || self.native_power_dirty
            || self.native_tyres_dirty
            || self.native_strong_dirty
            || self.native_fuel_dirty
    }

    fn all_restored(&self) -> bool {
        !self.has_raw_dirty() && !self.has_native_dirty()
    }
}

/// Actually-applied boost effects on the currently tuned vehicle (drives honest UI telemetry).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct VehTuneActiveEffects {
    top_speed: bool,
    power: bool,
    grip: bool,
    downforce: bool,
}

impl VehTuneActiveEffects {
    fn any(self) -> bool {
        self.top_speed || self.power || self.grip || self.downforce
    }

    fn summary_short_zh(self) -> String {
        let mut parts: Vec<&'static str> = Vec::with_capacity(4);
        if self.top_speed {
            parts.push("极速");
        }
        if self.power {
            parts.push("动力");
        }
        if self.grip {
            parts.push("抓地");
        }
        if self.downforce {
            parts.push("下压");
        }
        parts.join("/")
    }
}

/// Retained per-field restore task for a vehicle whose restoration did not fully complete on the
/// first attempt; retried on subsequent title ticks until every field is restored or confirmed gone.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PendingVehRestore {
    veh: [u64; 2],
    fields: VehTuneFields,
    /// `true` only when toggled OFF while still driving this vehicle; if the player remains in
    /// the driver seat on retry, hand off to CURRENT live preferences (never stale captured ones).
    handoff_to_live_prefs: bool,
    attempts: u8,
}

const VEH_MAX_TUNE_PENDING_CAP: usize = 4;
const VEH_MAX_TUNE_NATIVE_RESTORE_MAX_ATTEMPTS: u8 = 20;

/// Tracks the currently driven tuned vehicle so「座驾全满」temporarily boosts ONLY the player's
/// actively driven vehicle and cleanly restores exact stock parameters on exit, switch, or OFF.
#[derive(Clone, Debug, Default, PartialEq)]
struct VehMaxTuneTrack {
    tuned_veh: Option<[u64; 2]>,
    fields: VehTuneFields,
    active_effects: VehTuneActiveEffects,
    pending_restores: Vec<PendingVehRestore>,
}

impl VehMaxTuneTrack {
    fn has_work(&self) -> bool {
        self.tuned_veh.is_some() || !self.pending_restores.is_empty()
    }

    fn queue_pending(&mut self, entry: PendingVehRestore) {
        if entry.fields.all_restored() {
            return;
        }
        if let Some(existing) = self.pending_restores.iter_mut().find(|p| p.veh == entry.veh) {
            existing.handoff_to_live_prefs = entry.handoff_to_live_prefs;
            existing.attempts = entry.attempts;
            // Preserve previously captured pre-boost raw baselines; only fill missing slots.
            if existing.fields.raw_top_speed.is_none() {
                existing.fields.raw_top_speed = entry.fields.raw_top_speed;
            }
            if existing.fields.raw_power_f0.is_none() {
                existing.fields.raw_power_f0 = entry.fields.raw_power_f0;
            }
            if existing.fields.raw_grip_f4.is_none() {
                existing.fields.raw_grip_f4 = entry.fields.raw_grip_f4;
            }
            if existing.fields.raw_gravity.is_none() {
                existing.fields.raw_gravity = entry.fields.raw_gravity;
            }
            if entry.fields.power_explicit_handoff {
                if !existing.fields.power_explicit_handoff || !entry.fields.power_handoff_done {
                    existing.fields.power_handoff_done = entry.fields.power_handoff_done;
                }
                existing.fields.power_explicit_handoff = true;
            }
            existing.fields.native_top_speed_dirty |= entry.fields.native_top_speed_dirty;
            existing.fields.native_power_dirty |= entry.fields.native_power_dirty;
            existing.fields.native_tyres_dirty |= entry.fields.native_tyres_dirty;
            existing.fields.native_strong_dirty |= entry.fields.native_strong_dirty;
            existing.fields.native_fuel_dirty |= entry.fields.native_fuel_dirty;
            return;
        }
        // Preserve every unresolved restore rather than silently discarding a live baseline.
        self.pending_restores.push(entry);
    }

    fn take_pending(&mut self, veh: [u64; 2]) -> Option<PendingVehRestore> {
        let idx = self.pending_restores.iter().position(|p| p.veh == veh)?;
        Some(self.pending_restores.remove(idx))
    }
}

/// Title-thread health regeneration tracker: carries the authoritative UI toggle state and
/// monotonic generation counter so stale queued ticks NEVER cancel a newer OFF reset, and
/// tracks every modified protagonist ped until BOTH `+0x7c` and `+0x84` are confirmed restored.
#[derive(Clone, Debug, Default)]
struct HealthRegenTrack {
    enabled: bool,
    toggle_gen: u64,
    last_tick: Option<Instant>,
    pending_reset: bool,
    /// Peds whose `+0x84` cap was lifted via native bridge and still need cap restoration.
    affected_peds: Vec<[u64; 2]>,
    /// Peds whose `+0x7c` recharge multiplier was raised to `10.0` via native bridge (`player_idx=0`
    /// only updates the active protagonist, so inactive former protagonists stay tracked until active).
    mult_dirty_peds: Vec<[u64; 2]>,
    /// Ped ECS IDs whose raw `HealthInner + 0x7c` / `+0x84` was boosted by presenter memory writes
    /// (cleared per-ECS-ID once that protagonist becomes active while OFF and is restored).
    raw_dirty_ecs: Vec<u32>,
}

impl HealthRegenTrack {
    fn record_affected_ped(&mut self, ped: [u64; 2]) {
        if !self.affected_peds.contains(&ped) {
            self.affected_peds.push(ped);
        }
        if !self.mult_dirty_peds.contains(&ped) {
            self.mult_dirty_peds.push(ped);
        }
    }

    fn record_raw_ecs(&mut self, ecs_id: u32) {
        if !self.raw_dirty_ecs.contains(&ecs_id) {
            self.raw_dirty_ecs.push(ecs_id);
        }
    }

    fn has_pending_reset(&self) -> bool {
        self.pending_reset
            || !self.affected_peds.is_empty()
            || !self.mult_dirty_peds.is_empty()
            || !self.raw_dirty_ecs.is_empty()
    }
}

// Strictly positive, road-planted performance tuning constants (100% disassembly-verified in
// retail `game_scarlett_master.exe` v1.0.2.1):
// - Avoids the old `8.0x` double-stack (`TopSpeed=100` * `f0=3.0`) and unverified `f1/f2/f3`
//   writes that made vehicles feel paper-light and floaty over road bumps.
// - Combines calibrated top speed (`+45%`, `1.45x`) + smooth cheat power (`f0 = 0.85`, `1.85x`,
//   net `2.68x` drive force at `0x28e833`/`0x2e4fce1`), full dry-asphalt surface tire grip
//   (`PhysComp_0c + 0xc8 f4 = -1.0` -> `min(1.0, grip + f4*(grip - 1.0))` at `0x3839af0`), and
//   planted ground-vehicle downforce (`VehComp_01 + 0x448 m_fGravity = stock * 1.45`, clamped to
//   `13.8..=16.0` m/s² — scales rigid-body downforce `0x38271e7`, wheel normal load `0x86ef36`,
//   and suspension spring support `0x3d0238e` proportionally so cars stay glued without sagging).
const VEH_MAX_TUNE_TOP_SPEED: f32 = 45.0; // +45% top speed (`1.45x`, gentle `0x3981234` curve)
const VEH_MAX_TUNE_POWER: f32 = 0.85; // `1.85x` * `1.45x` = `2.68x` crisp planted drive force
const VEH_MAX_TUNE_TIRE_GRIP_F4: f32 = -1.0; // `0x3839af0`: eliminates wet/off-road grip loss (`<= 1.0`)
const VEH_MAX_TUNE_GRAVITY_MULT: f32 = 1.45; // +45% downforce/weight (Rockstar sport flag uses 1.2x)
const VEH_MAX_TUNE_GRAVITY_MIN: f32 = 13.8;
const VEH_MAX_TUNE_GRAVITY_MAX: f32 = 16.0;
const VEH_STOCK_GRAVITY_MIN: f32 = 8.0; // normal ground vehicles sit at 9.8..11.76 m/s²
const VEH_STOCK_GRAVITY_MAX: f32 = 13.5;
const VEH_FIELD_TOLERANCE: f32 = 0.05;

/// Computes planted ground-vehicle downforce gravity from a captured pre-boost stock `m_fGravity`.
/// Returns `None` for non-finite, zero-gravity, or non-standard stock values so special scripts
/// are never clobbered.
fn compute_planted_gravity(orig_gravity: f32) -> Option<f32> {
    if !orig_gravity.is_finite()
        || !(VEH_STOCK_GRAVITY_MIN..=VEH_STOCK_GRAVITY_MAX).contains(&orig_gravity)
    {
        return None;
    }
    Some(
        (orig_gravity * VEH_MAX_TUNE_GRAVITY_MULT)
            .clamp(VEH_MAX_TUNE_GRAVITY_MIN, VEH_MAX_TUNE_GRAVITY_MAX),
    )
}

/// Records `orig` strictly BEFORE mutating memory, checks for external script overwrites
/// (yielding immediately if detected), writes `target`, and tracks `dirty_fn` separately so a
/// failed dirty-byte or readback confirmation NEVER loses the baseline after a write has landed.
#[allow(clippy::too_many_arguments)]
fn apply_owned_raw_f32<R, W, D, A>(
    slot: &mut Option<OwnedF32Field>,
    comp: Option<usize>,
    read_fn: R,
    write_fn: W,
    mut dirty_fn: Option<D>,
    target: f32,
    accept_orig: A,
) -> bool
where
    R: Fn(usize) -> Option<f32>,
    W: Fn(usize, f32) -> bool,
    D: FnMut(usize) -> bool,
    A: Fn(f32) -> bool,
{
    let Some(addr) = comp else {
        return false;
    };
    let Some(cur) = read_fn(addr) else {
        return false;
    };

    if let Some(f) = slot.as_mut() {
        if !f.owned {
            return false;
        }
        if !f.matches_known(cur) {
            f.owned = false;
            f.restored = true;
            f.dirty_pending = false;
            f.uncertain_alt = None;
            return false;
        }
        f.last_written = cur;
        f.uncertain_alt = None;
        let float_ok = if !f.restored && (cur - target).abs() <= 0.01 {
            true
        } else {
            let wrote = write_fn(addr, target);
            let after = read_fn(addr);
            if wrote || after.is_some_and(|v| (v - target).abs() <= 0.01) {
                f.last_written = target;
                f.restored = false;
                f.uncertain_alt = None;
                true
            } else if let Some(v) = after {
                f.uncertain_alt = None;
                if (v - cur).abs() > VEH_FIELD_TOLERANCE {
                    f.last_written = v;
                    f.restored = false;
                    f.dirty_pending = dirty_fn.is_some();
                }
                false
            } else {
                // Write outcome unknown (`wrote == false` & readback failed): retain baseline and
                // record BOTH `cur` and `target` as possible live values so OFF/exit still restores.
                f.last_written = cur;
                f.uncertain_alt = Some(target);
                f.restored = false;
                f.dirty_pending = dirty_fn.is_some();
                false
            }
        };
        if !float_ok {
            return false;
        }
        if let Some(df) = dirty_fn.as_mut() {
            let d_ok = df(addr);
            f.dirty_pending = !d_ok;
            d_ok
        } else {
            f.dirty_pending = false;
            true
        }
    } else {
        if !accept_orig(cur) {
            return false;
        }
        // Persist stock baseline into `*slot` strictly BEFORE mutating memory!
        let f = slot.insert(OwnedF32Field {
            orig: cur,
            last_written: cur,
            owned: true,
            restored: false,
            dirty_pending: dirty_fn.is_some(),
            uncertain_alt: Some(target),
        });
        let wrote = write_fn(addr, target);
        let after = read_fn(addr);
        let landed = wrote || after.is_some_and(|v| (v - target).abs() <= 0.01);
        if landed {
            f.last_written = target;
            f.restored = false;
            f.uncertain_alt = None;
            if let Some(df) = dirty_fn.as_mut() {
                let d_ok = df(addr);
                f.dirty_pending = !d_ok;
                d_ok
            } else {
                f.dirty_pending = false;
                true
            }
        } else if let Some(v) = after {
            if (v - cur).abs() <= VEH_FIELD_TOLERANCE {
                // Readback proves memory was completely untouched; safe to drop baseline slot.
                *slot = None;
            } else {
                f.last_written = v;
                f.restored = false;
                f.uncertain_alt = None;
                f.dirty_pending = dirty_fn.is_some();
            }
            false
        } else {
            // Outcome unknown (`wrote == false` & readback `None`): KEEP `*slot` populated with
            // `orig = cur`, `last_written = cur`, `uncertain_alt = Some(target)` so OFF/exit still
            // restores if the write actually landed!
            false
        }
    }
}

/// Restores a single raw ECS field with independent float & dirty-byte completion tracking:
/// - Takes the dirty-only retry fast path ONLY when the already-landed float still matches the
///   CURRENT `desired` target (so exiting a car after a failed dirty notification on a live handoff
///   rewrites `f.orig` instead of publishing the stale handoff).
/// - Handles `uncertain_alt` from prior write/readback failures without losing `f.orig`.
/// - Yields cleanly if an external script changed the float before restoration.
fn restore_owned_raw_f32<R, W, D>(
    slot: &mut Option<OwnedF32Field>,
    comp: Option<usize>,
    read_fn: R,
    write_fn: W,
    mut dirty_fn: Option<D>,
    target_override: Option<f32>,
) -> bool
where
    R: Fn(usize) -> Option<f32>,
    W: Fn(usize, f32) -> bool,
    D: FnMut(usize) -> bool,
{
    let Some(f) = slot.as_mut() else {
        return true;
    };
    if !f.owned {
        f.dirty_pending = false;
        f.uncertain_alt = None;
        return true;
    }
    let desired = target_override.unwrap_or(f.orig);
    if f.restored && f.uncertain_alt.is_none() && (f.last_written - desired).abs() <= 0.01 {
        if !f.dirty_pending {
            return true;
        }
        let Some(addr) = comp else {
            return false;
        };
        let d_ok = dirty_fn.as_mut().map_or(true, |df| df(addr));
        f.dirty_pending = !d_ok;
        return d_ok;
    }
    // Target changed (e.g., departed car switching from live handoff to stock `f.orig`) or float
    // not yet confirmed at `desired`: clear `restored` BEFORE component check so retry stays armed.
    f.restored = false;

    let Some(addr) = comp else {
        return false;
    };
    let Some(cur) = read_fn(addr) else {
        return false;
    };
    if !f.matches_known(cur) {
        f.owned = false;
        f.restored = true;
        f.dirty_pending = false;
        f.uncertain_alt = None;
        return true;
    }
    // If memory ALREADY holds `desired` (e.g., an uncertain apply never landed and `desired == orig`,
    // or a previous uncertain restore actually landed), avoid redundant float writes and finish
    // any pending dirty notification.
    if (cur - desired).abs() <= 0.01 {
        let was_uncertain_untouched = f.uncertain_alt.is_some()
            && (cur - f.orig).abs() <= 0.01
            && (f.last_written - f.orig).abs() <= 0.01;
        f.last_written = desired;
        f.restored = true;
        f.uncertain_alt = None;
        if was_uncertain_untouched {
            f.dirty_pending = false;
            return true;
        }
        if let Some(df) = dirty_fn.as_mut() {
            let d_ok = df(addr);
            f.dirty_pending = !d_ok;
            return d_ok;
        }
        f.dirty_pending = false;
        return true;
    }

    let wrote = write_fn(addr, desired);
    let after = read_fn(addr);
    let landed = wrote || after.is_some_and(|v| (v - desired).abs() <= 0.01);
    if landed {
        f.last_written = desired;
        f.restored = true;
        f.uncertain_alt = None;
        if let Some(df) = dirty_fn.as_mut() {
            let d_ok = df(addr);
            f.dirty_pending = !d_ok;
            d_ok
        } else {
            f.dirty_pending = false;
            true
        }
    } else if let Some(v) = after {
        f.uncertain_alt = None;
        if (v - cur).abs() > VEH_FIELD_TOLERANCE {
            f.last_written = v;
        } else {
            f.last_written = cur;
        }
        false
    } else {
        f.last_written = cur;
        f.uncertain_alt = Some(desired);
        f.dirty_pending = dirty_fn.is_some();
        false
    }
}

/// Restores a previously tuned vehicle with per-field completion tracking.
/// - Only attempts fields that are still dirty/unrestored so retries NEVER replay already-restored
///   fields.
/// - When `staying_in_same_veh` is `false` (confirmed exit or switch), ALWAYS restores stock
///   baselines and clears protection/fuel regardless of global `VehGod`/`VehInfFuel`/`VehPower`.
/// - When `staying_in_same_veh` is `true` (toggled OFF while still driving the same car), hands
///   off cleanly to the player's CURRENT live `veh_power_mult`/`keep_god`/`keep_inf_fuel`; if the
///   user explicitly adjusted/reset `VehPower` (`fields.power_explicit_handoff`), stock `1.0X`
///   hands off explicit `Some(0.0)` so `5.0X -> reset 1.0X -> OFF` never restores the old `4.0`.
///
/// Returns `(ok_actions, fully_done, confirmed_gone)`.
#[allow(clippy::too_many_arguments)]
fn restore_tuned_vehicle<F, D>(
    inv: &dyn NativeInvoker,
    old_veh: [u64; 2],
    fields: &mut VehTuneFields,
    has_live_resolver: bool,
    resolve: &mut F,
    phys_dirty_fn: &mut D,
    staying_in_same_veh: bool,
    veh_power_mult: f32,
    keep_god: bool,
    keep_inf_fuel: bool,
) -> (usize, bool, bool)
where
    F: FnMut([u64; 2]) -> VehHandleLookup,
    D: FnMut(usize) -> bool,
{
    let lookup = resolve(old_veh);
    if matches!(lookup, VehHandleLookup::Gone) {
        *fields = VehTuneFields::default();
        return (0, true, true);
    }

    let (base_comp, phys_comp) = match lookup {
        VehHandleLookup::Live { base_comp, phys_comp, .. } => (base_comp, phys_comp),
        VehHandleLookup::Unavailable | VehHandleLookup::Gone => (None, None),
    };

    if !staying_in_same_veh {
        // Departed vehicle always restores its pre-boost baseline, never a live player handoff.
        fields.power_explicit_handoff = false;
        fields.power_handoff_done = false;
    }

    let live_f0 = if staying_in_same_veh {
        veh_power_mult_to_cheat_f0(veh_power_mult)
    } else {
        0.0
    };
    let power_override = if staying_in_same_veh
        && (fields.power_explicit_handoff || live_f0.abs() > 0.01)
    {
        Some(live_f0)
    } else {
        None
    };
    let keep_god_here = staying_in_same_veh && keep_god;
    let keep_fuel_here = staying_in_same_veh && keep_inf_fuel;

    // If the user explicitly reset/adjusted `Row::VehPower` while Max Tune held an untracked
    // equal/stronger baseline (e.g., `5.0X` -> Max Tune ON -> reset `1.0X` during resolver miss
    // -> OFF), seed the field once `phys_comp` is reachable (or arm native fallback when no ECS
    // resolver exists) so the explicit handoff NEVER disappears!
    if staying_in_same_veh && fields.power_explicit_handoff && !fields.power_handoff_done {
        if has_live_resolver {
            if fields.raw_power_f0.is_none()
                && !fields.native_power_dirty
                && let Some(addr) = phys_comp
                && let Some(cur) = read_veh_power_f0(addr)
            {
                fields.raw_power_f0 = Some(OwnedF32Field {
                    orig: cur,
                    last_written: cur,
                    owned: true,
                    restored: false,
                    dirty_pending: false,
                    uncertain_alt: None,
                });
            }
        } else {
            fields.native_power_dirty = true;
        }
    }

    let mut ret = [0u64; 4];
    let mut ok = 0usize;

    // 1) Raw ECS fields (field-only writes with independent dirty-byte retry — zero `0x4a9e620`)
    if fields.raw_top_speed.is_some_and(|f| f.needs_restore(f.orig))
        && restore_owned_raw_f32::<_, _, fn(usize) -> bool>(
            &mut fields.raw_top_speed,
            base_comp,
            read_veh_top_speed,
            write_veh_top_speed,
            None,
            None,
        )
    {
        ok += 1;
    }
    if let Some(f) = fields.raw_power_f0 {
        let desired_pow = power_override.unwrap_or(f.orig);
        if f.needs_restore(desired_pow)
            && restore_owned_raw_f32(
                &mut fields.raw_power_f0,
                phys_comp,
                read_veh_power_f0,
                write_veh_power_f0_value,
                Some(&mut *phys_dirty_fn),
                power_override,
            )
        {
            ok += 1;
        }
        if staying_in_same_veh
            && fields.power_explicit_handoff
            && fields.raw_power_f0.is_none_or(|rf| !rf.needs_restore(live_f0))
        {
            fields.power_handoff_done = true;
        }
    }
    if fields.raw_grip_f4.is_some_and(|f| f.needs_restore(f.orig))
        && restore_owned_raw_f32(
            &mut fields.raw_grip_f4,
            phys_comp,
            read_veh_grip_f4,
            write_veh_grip_f4_value,
            Some(&mut *phys_dirty_fn),
            None,
        )
    {
        ok += 1;
    }
    if fields.raw_gravity.is_some_and(|f| f.needs_restore(f.orig))
        && restore_owned_raw_f32::<_, _, fn(usize) -> bool>(
            &mut fields.raw_gravity,
            base_comp,
            read_veh_gravity,
            write_veh_gravity,
            None,
            None,
        )
    {
        ok += 1;
    }

    // 2) Native fallback fields (only set when `!has_live_resolver` native-only fallback ran)
    if fields.native_top_speed_dirty
        && inv.invoke(
            native_hash::MODIFY_VEHICLE_TOP_SPEED,
            &[old_veh[0], old_veh[1], f32_arg(0.0)],
            &mut ret,
        )
    {
        fields.native_top_speed_dirty = false;
        ok += 1;
    }
    if fields.native_power_dirty {
        let target_pow = power_override.unwrap_or(0.0);
        if inv.invoke(
            native_hash::SET_VEHICLE_CHEAT_POWER_INCREASE,
            &[old_veh[0], old_veh[1], f32_arg(target_pow)],
            &mut ret,
        ) {
            fields.native_power_dirty = false;
            if staying_in_same_veh && fields.power_explicit_handoff {
                fields.power_handoff_done = true;
            }
            ok += 1;
        }
    }
    if fields.native_tyres_dirty {
        if keep_god_here {
            fields.native_tyres_dirty = false;
        } else if inv.invoke(
            native_hash::SET_VEHICLE_TYRES_CAN_BURST,
            &[old_veh[0], old_veh[1], 1],
            &mut ret,
        ) {
            fields.native_tyres_dirty = false;
            ok += 1;
        }
    }
    if fields.native_strong_dirty {
        if keep_god_here {
            fields.native_strong_dirty = false;
        } else if inv.invoke(native_hash::SET_VEHICLE_STRONG, &[old_veh[0], old_veh[1], 0], &mut ret)
        {
            fields.native_strong_dirty = false;
            ok += 1;
        }
    }
    if fields.native_fuel_dirty {
        if keep_fuel_here {
            fields.native_fuel_dirty = false;
        } else if inv.invoke(
            native_hash::SET_VEHICLE_MIN_FUEL_FRACTION,
            &[old_veh[0], old_veh[1], f32_arg(0.0)],
            &mut ret,
        ) {
            fields.native_fuel_dirty = false;
            ok += 1;
        }
    }

    (ok, fields.all_restored(), false)
}

/// Production entry point wrapping `sync_veh_max_tune_with_hooks` with the live AOB-gated
/// `0x00d3_5050` handle resolver and `mark_veh_phys_dirty`.
///
/// Returns `(reported_ok_actions, active_effects_now, driven_probe)`.
#[allow(clippy::too_many_arguments)]
fn sync_veh_max_tune(
    inv: &dyn NativeInvoker,
    ped: [u64; 2],
    enabled: bool,
    veh_phys_base: Option<usize>,
    veh_power_mult: f32,
    power_user_touched: bool,
    keep_god: bool,
    keep_inf_fuel: bool,
    track_arc: &Arc<Mutex<VehMaxTuneTrack>>,
) -> (usize, VehTuneActiveEffects, DrivenVehProbe) {
    let mut resolver = |veh: [u64; 2]| match veh_phys_base {
        Some(base) => resolve_veh_tune_comps_by_handle(base, veh),
        None => VehHandleLookup::Unavailable,
    };
    let mut dirty_fn = mark_veh_phys_dirty;
    sync_veh_max_tune_with_hooks(
        inv,
        ped,
        enabled,
        veh_phys_base.is_some(),
        &mut resolver,
        &mut dirty_fn,
        veh_power_mult,
        power_user_touched,
        keep_god,
        keep_inf_fuel,
        track_arc,
    )
}

/// Synchronizes temporary positive-only, road-planted performance tuning on the title thread:
/// - Applies ONLY when `GET_DRIVER_OF_VEHICLE == ped`; never modifies NPC-driven cars.
/// - Immediately restores on confirmed exit/switch/OFF, while deferring ownership decisions
///   whenever `probe_driven_vehicle` returns `DrivenVehProbe::Unknown`.
/// - When `has_live_resolver` is `true`, uses field-only ECS writes (`VehComp_01 + 0x460` top
///   speed, `PhysComp_0c + 0xb8` `f0` power, ground-only `PhysComp_0c + 0xc8` `f4 = -1.0` grip
///   and `VehComp_01 + 0x448` `1.45x` planted downforce) and NEVER degrades to retail `0x4a9e620`
///   on transient resolver misses; also preserves stronger pre-existing boost baselines.
#[allow(clippy::too_many_arguments)]
fn sync_veh_max_tune_with_hooks<F, D>(
    inv: &dyn NativeInvoker,
    ped: [u64; 2],
    enabled: bool,
    has_live_resolver: bool,
    resolve: &mut F,
    phys_dirty_fn: &mut D,
    veh_power_mult: f32,
    power_user_touched: bool,
    keep_god: bool,
    keep_inf_fuel: bool,
    track_arc: &Arc<Mutex<VehMaxTuneTrack>>,
) -> (usize, VehTuneActiveEffects, DrivenVehProbe)
where
    F: FnMut([u64; 2]) -> VehHandleLookup,
    D: FnMut(usize) -> bool,
{
    let driven_probe = probe_driven_vehicle(inv, ped);
    let mut ret = [0u64; 4];
    let mut boost_ok = 0usize;
    let mut restore_ok = 0usize;
    let mut effects = VehTuneActiveEffects::default();
    let mut track = track_arc.lock().unwrap_or_else(|e| e.into_inner());

    // 1) Retry deferred restores for vehicles we are not actively re-boosting right now.
    if !track.pending_restores.is_empty() {
        let pending = std::mem::take(&mut track.pending_restores);
        for mut item in pending {
            if enabled && driven_probe == DrivenVehProbe::Driving(item.veh) {
                track.pending_restores.push(item);
                continue;
            }
            // Defer ownership-sensitive cleanup while driver probe is inconclusive (`Unknown`)
            // so a failed probe never restores a reboarded car or drops a live OFF handoff.
            if driven_probe == DrivenVehProbe::Unknown && (enabled || item.handoff_to_live_prefs) {
                if item.handoff_to_live_prefs && power_user_touched {
                    item.fields.power_explicit_handoff = true;
                    item.fields.power_handoff_done = false;
                }
                track.pending_restores.push(item);
                continue;
            }
            let staying_in_same =
                item.handoff_to_live_prefs && driven_probe == DrivenVehProbe::Driving(item.veh);
            if staying_in_same && power_user_touched {
                item.fields.power_explicit_handoff = true;
                item.fields.power_handoff_done = false;
            }
            let (n_ok, done, _gone) = restore_tuned_vehicle(
                inv,
                item.veh,
                &mut item.fields,
                has_live_resolver,
                resolve,
                phys_dirty_fn,
                staying_in_same,
                veh_power_mult,
                keep_god,
                keep_inf_fuel,
            );
            restore_ok += n_ok;
            if !done {
                if !staying_in_same {
                    item.handoff_to_live_prefs = false;
                }
                item.attempts = item.attempts.saturating_add(1);
                let keep_retrying = item.fields.has_raw_dirty()
                    || has_live_resolver
                    || item.attempts < VEH_MAX_TUNE_NATIVE_RESTORE_MAX_ATTEMPTS;
                if keep_retrying {
                    track.pending_restores.push(item);
                }
            }
        }
    }

    if enabled {
        match driven_probe {
            DrivenVehProbe::Driving(veh) => {
                if let Some(old_veh) = track.tuned_veh
                    && old_veh != veh
                {
                    let mut old_fields = std::mem::take(&mut track.fields);
                    let (_n_ok, done, _gone) = restore_tuned_vehicle(
                        inv,
                        old_veh,
                        &mut old_fields,
                        has_live_resolver,
                        resolve,
                        phys_dirty_fn,
                        false,
                        1.0,
                        false,
                        false,
                    );
                    if !done {
                        track.queue_pending(PendingVehRestore {
                            veh: old_veh,
                            fields: old_fields,
                            handoff_to_live_prefs: false,
                            attempts: 1,
                        });
                    }
                    track.tuned_veh = None;
                    track.active_effects = VehTuneActiveEffects::default();
                }

                let newly_boarded = track.tuned_veh != Some(veh);
                if newly_boarded {
                    if let Some(prev) = track.take_pending(veh) {
                        track.fields = prev.fields;
                    } else if track.pending_restores.len() >= VEH_MAX_TUNE_PENDING_CAP {
                        track.active_effects = VehTuneActiveEffects::default();
                        return (0, VehTuneActiveEffects::default(), driven_probe);
                    } else {
                        track.fields = VehTuneFields::default();
                        let _ = inv.invoke(native_hash::SET_VEHICLE_FIXED, &[veh[0], veh[1]], &mut ret);
                        let _ = inv.invoke(
                            native_hash::SET_VEHICLE_ENGINE_HEALTH,
                            &[veh[0], veh[1], f32_arg(1.0)],
                            &mut ret,
                        );
                        let _ = inv.invoke(
                            native_hash::SET_VEHICLE_BODY_HEALTH,
                            &[veh[0], veh[1], f32_arg(1.0)],
                            &mut ret,
                        );
                        for tyre in 0..8u64 {
                            let _ = inv.invoke(
                                native_hash::SET_VEHICLE_TYRE_FIXED,
                                &[veh[0], veh[1], tyre],
                                &mut ret,
                            );
                        }
                    }
                    track.tuned_veh = Some(veh);
                }

                if power_user_touched {
                    track.fields.power_explicit_handoff = true;
                }
                if track.fields.power_explicit_handoff {
                    track.fields.power_handoff_done = false;
                }

                // Resolve live components AFTER any repair natives and right before raw writes.
                let live_comps = match resolve(veh) {
                    VehHandleLookup::Live { veh_type, base_comp, phys_comp } => {
                        Some((veh_type, base_comp, phys_comp))
                    }
                    _ => None,
                };
                let (is_ground, base_comp, phys_comp) = match live_comps {
                    Some((vt, bc, pc)) => (vt <= VEH_GROUND_TYPE_MAX, bc, pc),
                    None => (false, None, None),
                };

                // Top Speed (+45%): when `has_live_resolver`, use field-only `VehComp_01 + 0x460`
                // and preserve stronger pre-existing baselines (`orig >= 45.0` untouched); never
                // degrade to native fallback on transient resolver misses!
                if has_live_resolver {
                    if apply_owned_raw_f32::<_, _, fn(usize) -> bool, _>(
                        &mut track.fields.raw_top_speed,
                        base_comp,
                        read_veh_top_speed,
                        write_veh_top_speed,
                        None,
                        VEH_MAX_TUNE_TOP_SPEED,
                        |orig| (-99.0..VEH_MAX_TUNE_TOP_SPEED).contains(&orig),
                    ) {
                        effects.top_speed = true;
                        boost_ok += 1;
                    }
                } else if inv.invoke(
                    native_hash::MODIFY_VEHICLE_TOP_SPEED,
                    &[veh[0], veh[1], f32_arg(VEH_MAX_TUNE_TOP_SPEED)],
                    &mut ret,
                ) {
                    track.fields.native_top_speed_dirty = true;
                    effects.top_speed = true;
                    boost_ok += 1;
                }

                // Smooth Power (`f0 = max(0.85, user_f0)`): when `has_live_resolver`, strictly
                // field-only `PhysComp_0c + 0xb8` + dirty `+0xd9 = 1`; NEVER degrades to `0x4a9e620`
                // on transient misses, and preserves stronger pre-existing baselines (`orig > target`)
                // unless the user explicitly touched `VehPower`.
                let power_boost = VEH_MAX_TUNE_POWER.max(veh_power_mult_to_cheat_f0(veh_power_mult));
                let explicit_power = track.fields.power_explicit_handoff;
                if has_live_resolver {
                    if apply_owned_raw_f32(
                        &mut track.fields.raw_power_f0,
                        phys_comp,
                        read_veh_power_f0,
                        write_veh_power_f0_value,
                        Some(&mut *phys_dirty_fn),
                        power_boost,
                        |orig| (-1.0..=20.0).contains(&orig) && (explicit_power || orig < power_boost),
                    ) {
                        effects.power = true;
                        boost_ok += 1;
                    }
                } else if inv.invoke(
                    native_hash::SET_VEHICLE_CHEAT_POWER_INCREASE,
                    &[veh[0], veh[1], f32_arg(power_boost)],
                    &mut ret,
                ) {
                    track.fields.native_power_dirty = true;
                    effects.power = true;
                    boost_ok += 1;
                }

                // Ground-wheeled ONLY (`veh_type <= 8`): full dry-asphalt surface grip (`f4 = -1.0`,
                // lifting sub-1.0 surface friction table `[rax+0x58]` up to 1.0) & planted downforce
                // (`m_fGravity = stock * 1.45`, clamped `13.8..=16.0`).
                if has_live_resolver && is_ground {
                    if apply_owned_raw_f32(
                        &mut track.fields.raw_grip_f4,
                        phys_comp,
                        read_veh_grip_f4,
                        write_veh_grip_f4_value,
                        Some(&mut *phys_dirty_fn),
                        VEH_MAX_TUNE_TIRE_GRIP_F4,
                        |orig| orig >= -0.01,
                    ) {
                        effects.grip = true;
                        boost_ok += 1;
                    }
                    let target_g = track
                        .fields
                        .raw_gravity
                        .map(|f| f.orig)
                        .or_else(|| base_comp.and_then(read_veh_gravity))
                        .and_then(compute_planted_gravity);
                    if let Some(tg) = target_g
                        && apply_owned_raw_f32::<_, _, fn(usize) -> bool, _>(
                            &mut track.fields.raw_gravity,
                            base_comp,
                            read_veh_gravity,
                            write_veh_gravity,
                            None,
                            tg,
                            |orig| compute_planted_gravity(orig).is_some(),
                        )
                    {
                        effects.downforce = true;
                        boost_ok += 1;
                    }
                }

                if inv.invoke(native_hash::SET_VEHICLE_TYRES_CAN_BURST, &[veh[0], veh[1], 0], &mut ret)
                {
                    track.fields.native_tyres_dirty = true;
                    boost_ok += 1;
                }
                if inv.invoke(native_hash::SET_VEHICLE_STRONG, &[veh[0], veh[1], 1], &mut ret) {
                    track.fields.native_strong_dirty = true;
                    boost_ok += 1;
                }
                if apply_veh_inf_fuel(inv, veh, true) > 0 {
                    track.fields.native_fuel_dirty = true;
                    boost_ok += 1;
                }
                track.active_effects = effects;
            }
            DrivenVehProbe::NotDriving => {
                if let Some(old_veh) = track.tuned_veh.take() {
                    let mut old_fields = std::mem::take(&mut track.fields);
                    let (_n_ok, done, _gone) = restore_tuned_vehicle(
                        inv,
                        old_veh,
                        &mut old_fields,
                        has_live_resolver,
                        resolve,
                        phys_dirty_fn,
                        false,
                        1.0,
                        false,
                        false,
                    );
                    if !done {
                        track.queue_pending(PendingVehRestore {
                            veh: old_veh,
                            fields: old_fields,
                            handoff_to_live_prefs: false,
                            attempts: 1,
                        });
                    }
                }
                track.active_effects = VehTuneActiveEffects::default();
            }
            DrivenVehProbe::Unknown => {
                if power_user_touched && track.tuned_veh.is_some() {
                    track.fields.power_explicit_handoff = true;
                    track.fields.power_handoff_done = false;
                }
                effects = track.active_effects;
            }
        }
    } else if let Some(old_veh) = track.tuned_veh.take() {
        let mut old_fields = std::mem::take(&mut track.fields);
        if driven_probe == DrivenVehProbe::Unknown {
            if power_user_touched {
                old_fields.power_explicit_handoff = true;
                old_fields.power_handoff_done = false;
            }
            // Defer restore until driver probe is conclusive so we never clobber a live handoff.
            track.queue_pending(PendingVehRestore {
                veh: old_veh,
                fields: old_fields,
                handoff_to_live_prefs: true,
                attempts: 0,
            });
        } else {
            let staying_in_same = driven_probe == DrivenVehProbe::Driving(old_veh);
            if staying_in_same && power_user_touched {
                old_fields.power_explicit_handoff = true;
                old_fields.power_handoff_done = false;
            }
            let (n_ok, done, _gone) = restore_tuned_vehicle(
                inv,
                old_veh,
                &mut old_fields,
                has_live_resolver,
                resolve,
                phys_dirty_fn,
                staying_in_same,
                veh_power_mult,
                keep_god,
                keep_inf_fuel,
            );
            restore_ok += n_ok;
            if !done {
                track.queue_pending(PendingVehRestore {
                    veh: old_veh,
                    fields: old_fields,
                    handoff_to_live_prefs: staying_in_same,
                    attempts: 1,
                });
            }
        }
        track.active_effects = VehTuneActiveEffects::default();
    }

    let reported_ok = if enabled { boost_ok } else { restore_ok };
    (reported_ok, effects, driven_probe)
}

/// Operating mode for code-level Auto-Drive (`F6` Tab 2 & unattended bench/soak envs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum AutoDriveKind {
    #[default]
    Off,
    /// Stability / soak mode: whole-map random paved-road cruise (`TASK_VEHICLE_DRIVE_WANDER`).
    Wander,
    /// Performance A/B benchmark mode: short (~631m straight / ~700-800m road, ~45-70s/lap)
    /// closed high-load city loop (`TASK_VEHICLE_DRIVE_TO_COORD_LONGRANGE`, ignore red lights).
    FixedRoute,
}

/// Default short (~631m straight / ~700-800m road, ~45-70s/lap) dense-city closed circuit
/// extracted directly from verified live paved-road telemetry (`8,740-13,784` draws/frame).
const BENCH_ROUTE_DEFAULT: &[WorldPos] = &[
    WorldPos { x: -2580.3, y: -6053.2, z: 5.5 },
    WorldPos { x: -2459.4, y: -6079.4, z: 2.1 },
    WorldPos { x: -2347.9, y: -5921.2, z: 2.8 },
    WorldPos { x: -2503.7, y: -5914.7, z: 4.5 },
];

/// Parses custom semicolon- or pipe-delimited waypoints (`x1:y1:z1;x2:y2:z2;...`, minimum 2 valid
/// world coordinates) for `LARP_AUTO_DRIVE_ROUTE` / `VICTORY_AUTO_DRIVE_ROUTE`.
fn parse_route_waypoints(raw: &str) -> Option<Vec<WorldPos>> {
    let mut out = Vec::new();
    for seg in raw.split([';', '|']) {
        let seg = seg.trim();
        if seg.is_empty() {
            continue;
        }
        let sep = if seg.contains(':') { ':' } else { ',' };
        let mut cs = seg.split(sep);
        let x: f32 = cs.next()?.trim().parse().ok()?;
        let y: f32 = cs.next()?.trim().parse().ok()?;
        let z: f32 = cs.next()?.trim().parse().ok()?;
        let pos = WorldPos { x, y, z };
        if !pos.is_valid() {
            return None;
        }
        out.push(pos);
    }
    (out.len() >= 2).then_some(out)
}

fn active_bench_route() -> &'static [WorldPos] {
    static ROUTE: OnceLock<Vec<WorldPos>> = OnceLock::new();
    ROUTE
        .get_or_init(|| {
            std::env::var("LARP_AUTO_DRIVE_ROUTE")
                .or_else(|_| std::env::var("VICTORY_AUTO_DRIVE_ROUTE"))
                .ok()
                .and_then(|raw| parse_route_waypoints(&raw))
                .unwrap_or_else(|| BENCH_ROUTE_DEFAULT.to_vec())
        })
        .as_slice()
}

/// Tracks active AI auto-drive state (`TASK_VEHICLE_DRIVE_WANDER` /
/// `TASK_VEHICLE_DRIVE_TO_COORD_LONGRANGE` / `CLEAR_PED_TASKS`) across vehicle switches,
/// post-boarding confirmation, fixed-route waypoint cycling, lap counting, and stall recovery.
#[derive(Clone, Debug, Default)]
struct AutoDriveTrack {
    active_veh: Option<[u64; 2]>,
    remembered_veh: Option<[u64; 2]>,
    auto_summon_pending: bool,
    last_summon_attempt: Option<Instant>,
    active_kind: AutoDriveKind,
    active_speed_bits: u32,
    engaged_at: Option<Instant>,
    engage_pos: Option<WorldPos>,
    post_board_confirmed: bool,
    stall_anchor: Option<(WorldPos, Instant)>,
    last_reissue: Option<Instant>,
    reissue_count: u32,
    route_wp: usize,
    route_len: usize,
    route_started_loop: bool,
    route_leg_hits: usize,
    route_laps: u32,
    route_lap_start: Option<Instant>,
    wp_stalls: u8,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum AutoDriveSyncOutcome {
    NoChange,
    Engaged,
    ReissuedPostBoard,
    AdvancedWaypoint {
        wp: usize,
        total: usize,
        lap_completed: Option<(u32, f32)>,
    },
    ReissuedStall {
        skipped_wp: Option<(usize, usize)>,
    },
    Stopped,
    WaitingVehicle,
    NativeFailed,
}

fn parse_auto_drive_spec(raw: &str) -> Option<usize> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() {
        return None;
    }
    match s.as_str() {
        "0" | "off" | "false" | "no" | "stop" => Some(0),
        "slow" | "city" | "60" | "60kmh" | "16.7" | "17" => Some(1),
        "1" | "on" | "true" | "yes" | "fast" | "normal" | "90" | "90kmh" | "25" | "soak"
        | "stability" | "wander" => Some(AUTO_DRIVE_DEFAULT_IDX),
        "high" | "highway" | "130" | "130kmh" | "36" | "36.1" => Some(3),
        "bench" | "perf" | "performance" | "route" | "loop" | "circuit" | "fixed" => {
            Some(AUTO_DRIVE_BENCH_IDX)
        }
        _ => {
            let v: f32 = s.trim_end_matches("kmh").trim_end_matches("km/h").parse().ok()?;
            if !v.is_finite() || v <= 0.5 {
                Some(0)
            } else if v <= 20.0 || (v > 50.0 && v <= 75.0) {
                Some(1)
            } else if v <= 31.0 || (v > 75.0 && v <= 110.0) {
                Some(2)
            } else {
                Some(3)
            }
        }
    }
}

fn nearest_waypoint_idx(route: &[WorldPos], pos: WorldPos) -> (usize, f32) {
    let mut best_i = 0usize;
    let mut best_d = f32::INFINITY;
    for (i, wp) in route.iter().enumerate() {
        let d = (pos.x - wp.x).hypot(pos.y - wp.y);
        if d < best_d {
            best_d = d;
            best_i = i;
        }
    }
    (best_i, best_d)
}

fn issue_auto_drive_native(
    inv: &dyn NativeInvoker,
    ped: [u64; 2],
    veh: [u64; 2],
    kind: AutoDriveKind,
    speed_mps: f32,
    route: &[WorldPos],
    route_wp: usize,
) -> bool {
    let mut ret = [0u64; 4];
    match kind {
        AutoDriveKind::Off => false,
        AutoDriveKind::Wander => inv.invoke(
            native_hash::TASK_VEHICLE_DRIVE_WANDER,
            &[
                ped[0],
                ped[1],
                veh[0],
                veh[1],
                f32_arg(speed_mps),
                native_hash::AUTO_DRIVE_STYLE_NORMAL,
                0,
            ],
            &mut ret,
        ),
        AutoDriveKind::FixedRoute => {
            let wp = route[route_wp % route.len()];
            let [xy, z] = pack_vec3_slots(wp);
            inv.invoke(
                native_hash::TASK_VEHICLE_DRIVE_TO_COORD_LONGRANGE,
                &[
                    ped[0],
                    ped[1],
                    veh[0],
                    veh[1],
                    xy,
                    z,
                    f32_arg(speed_mps),
                    f32_arg(AUTO_DRIVE_WP_STOP_RANGE),
                    native_hash::AUTO_DRIVE_STYLE_BENCH,
                    0,
                ],
                &mut ret,
            )
        }
    }
}

/// Synchronizes code-level auto-drive (`TASK_VEHICLE_DRIVE_WANDER` for stability soak,
/// `TASK_VEHICLE_DRIVE_TO_COORD_LONGRANGE` for repeatable fixed-route performance benchmarking,
/// and `CLEAR_PED_TASKS` on stop) on the title thread.
/// Includes a one-shot 3-second post-boarding confirm re-issue (so door-closing animation never
/// stalls a newly boarded vehicle for 30s) plus continuous waypoint advancing & stall recovery.
#[allow(clippy::too_many_arguments)]
fn sync_veh_auto_drive(
    inv: &dyn NativeInvoker,
    ped: [u64; 2],
    veh_opt: Option<[u64; 2]>,
    kind: AutoDriveKind,
    speed_mps: f32,
    route: &[WorldPos],
    live_pos: Option<WorldPos>,
    force_issue: bool,
    force_clear: bool,
    track_arc: &Arc<Mutex<AutoDriveTrack>>,
) -> AutoDriveSyncOutcome {
    let mut ret = [0u64; 4];
    let mut track = track_arc.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();

    if kind != AutoDriveKind::Off && speed_mps > 0.1 {
        let Some(veh) = veh_opt else {
            track.active_veh = None;
            track.active_kind = AutoDriveKind::Off;
            track.active_speed_bits = 0;
            track.engaged_at = None;
            track.engage_pos = None;
            track.post_board_confirmed = false;
            track.stall_anchor = None;
            track.wp_stalls = 0;
            return AutoDriveSyncOutcome::WaitingVehicle;
        };

        let effective_kind = if kind == AutoDriveKind::FixedRoute && route.is_empty() {
            AutoDriveKind::Wander
        } else {
            kind
        };
        let speed_bits = speed_mps.to_bits();
        let same_cruise = track.active_veh == Some(veh)
            && track.active_kind == effective_kind
            && track.active_speed_bits == speed_bits;

        let mut post_board_reissue = false;
        let mut stall_reissue = false;
        let mut skipped_wp: Option<(usize, usize)> = None;

        if same_cruise && !force_issue {
            // 1) Fixed-route continuous waypoint advance (switch to next point at <= 32m so the
            //    AI glides smoothly around the circuit without braking to a halt at each node).
            if effective_kind == AutoDriveKind::FixedRoute
                && let Some(pos) = live_pos
            {
                let n = route.len();
                let cur_wp = track.route_wp % n;
                let target = route[cur_wp];
                if (pos.x - target.x).hypot(pos.y - target.y) <= AUTO_DRIVE_WP_ADVANCE_DIST {
                    let next_wp = (cur_wp + 1) % n;
                    if !issue_auto_drive_native(
                        inv,
                        ped,
                        veh,
                        effective_kind,
                        speed_mps,
                        route,
                        next_wp,
                    ) {
                        return AutoDriveSyncOutcome::NativeFailed;
                    }
                    let mut lap_completed = None;
                    if !track.route_started_loop {
                        // First arrival finishes the approach leg and starts Lap 1 cleanly.
                        track.route_started_loop = true;
                        track.route_leg_hits = 0;
                        track.route_lap_start = Some(now);
                    } else {
                        track.route_leg_hits = track.route_leg_hits.saturating_add(1);
                        if track.route_leg_hits >= n {
                            track.route_leg_hits = 0;
                            track.route_laps = track.route_laps.saturating_add(1);
                            let lap_s =
                                track.route_lap_start.map_or(0.0, |t| t.elapsed().as_secs_f32());
                            track.route_lap_start = Some(now);
                            lap_completed = Some((track.route_laps, lap_s));
                        }
                    }
                    track.route_wp = next_wp;
                    track.route_len = n;
                    track.stall_anchor = Some((pos, now));
                    track.last_reissue = Some(now);
                    track.post_board_confirmed = true;
                    track.wp_stalls = 0;
                    return AutoDriveSyncOutcome::AdvancedWaypoint {
                        wp: next_wp,
                        total: n,
                        lap_completed,
                    };
                }
            }

            // 2) One-shot 3-second post-boarding confirm re-issue: if Auto-Drive was armed on foot
            //    before pressing Y, the door-closing enter task can eat the very first cruise call.
            if !track.post_board_confirmed {
                if let (Some(pos), Some(epos)) = (live_pos, track.engage_pos)
                    && (pos.x - epos.x).hypot(pos.y - epos.y) >= AUTO_DRIVE_POST_BOARD_MIN_DIST
                {
                    track.post_board_confirmed = true;
                }
                if !track.post_board_confirmed
                    && track
                        .engaged_at
                        .is_some_and(|t| t.elapsed() >= Duration::from_secs(AUTO_DRIVE_POST_BOARD_SECS))
                {
                    post_board_reissue = true;
                }
            }

            // 3) Long-run 30-second stall watchdog (and waypoint skip after 2 consecutive stalls).
            if !post_board_reissue
                && let Some(pos) = live_pos
            {
                match track.stall_anchor {
                    Some((anchor, since)) => {
                        let moved = (pos.x - anchor.x).hypot(pos.y - anchor.y);
                        if moved >= AUTO_DRIVE_STALL_MIN_DIST {
                            track.stall_anchor = Some((pos, now));
                            track.wp_stalls = 0;
                        } else if since.elapsed() >= Duration::from_secs(AUTO_DRIVE_STALL_SECS)
                            && track.last_reissue.is_none_or(|t| {
                                t.elapsed() >= Duration::from_secs(AUTO_DRIVE_STALL_SECS)
                            })
                        {
                            stall_reissue = true;
                        }
                    }
                    None => {
                        track.stall_anchor = Some((pos, now));
                    }
                }
            }
        }

        if force_issue || post_board_reissue || stall_reissue || !same_cruise {
            let mut next_wp = track.route_wp;
            let mut init_route = false;
            if effective_kind == AutoDriveKind::FixedRoute {
                let n = route.len();
                if !same_cruise || force_issue {
                    init_route = true;
                    next_wp = if let Some(pos) = live_pos {
                        let (nearest, dist) = nearest_waypoint_idx(route, pos);
                        if dist <= AUTO_DRIVE_WP_ADVANCE_DIST {
                            (nearest + 1) % n
                        } else {
                            nearest
                        }
                    } else {
                        0
                    };
                } else if stall_reissue {
                    let next_stalls = track.wp_stalls.saturating_add(1);
                    if next_stalls >= 2 && n > 1 {
                        next_wp = (track.route_wp + 1) % n;
                        skipped_wp = Some((next_wp, n));
                    }
                }
            }

            if post_board_reissue {
                // Ensure wheels are grounded cleanly before confirming post-boarding cruise.
                let _ = inv.invoke(
                    native_hash::SET_VEHICLE_ON_GROUND_PROPERLY,
                    &[veh[0], veh[1], 1, 0, 0],
                    &mut ret,
                );
            }
            if !issue_auto_drive_native(inv, ped, veh, effective_kind, speed_mps, route, next_wp) {
                return AutoDriveSyncOutcome::NativeFailed;
            }

            track.active_veh = Some(veh);
            track.remembered_veh = Some(veh);
            track.auto_summon_pending = false;
            track.active_kind = effective_kind;
            track.active_speed_bits = speed_bits;
            track.stall_anchor = live_pos.map(|p| (p, now));
            track.last_reissue = Some(now);
            if effective_kind == AutoDriveKind::FixedRoute {
                track.route_wp = next_wp;
                track.route_len = route.len();
                if init_route {
                    let started_on_loop = live_pos.is_some_and(|pos| {
                        let (_, dist) = nearest_waypoint_idx(route, pos);
                        dist <= AUTO_DRIVE_WP_ADVANCE_DIST
                    });
                    track.route_started_loop = started_on_loop;
                    track.route_leg_hits = 0;
                    track.route_laps = 0;
                    track.route_lap_start = started_on_loop.then_some(now);
                    track.wp_stalls = 0;
                } else if skipped_wp.is_some() {
                    track.wp_stalls = 0;
                } else if stall_reissue {
                    track.wp_stalls = track.wp_stalls.saturating_add(1);
                }
            } else {
                track.route_wp = 0;
                track.route_len = 0;
                track.route_started_loop = false;
                track.route_leg_hits = 0;
                track.route_laps = 0;
                track.route_lap_start = None;
                track.wp_stalls = 0;
            }

            if post_board_reissue {
                track.post_board_confirmed = true;
                return AutoDriveSyncOutcome::ReissuedPostBoard;
            }
            if stall_reissue {
                track.reissue_count = track.reissue_count.saturating_add(1);
                track.post_board_confirmed = true;
                return AutoDriveSyncOutcome::ReissuedStall { skipped_wp };
            }
            track.engaged_at = Some(now);
            track.engage_pos = live_pos;
            track.post_board_confirmed = false;
            return AutoDriveSyncOutcome::Engaged;
        }
        AutoDriveSyncOutcome::NoChange
    } else {
        let was_active = track.active_veh.take().is_some();
        track.active_kind = AutoDriveKind::Off;
        track.active_speed_bits = 0;
        track.engaged_at = None;
        track.engage_pos = None;
        track.post_board_confirmed = false;
        track.stall_anchor = None;
        track.wp_stalls = 0;
        track.route_started_loop = false;
        track.route_leg_hits = 0;
        track.route_lap_start = None;
        if was_active || force_clear {
            let ok = inv.invoke(native_hash::CLEAR_PED_TASKS, &[ped[0], ped[1], 0], &mut ret);
            if ok {
                AutoDriveSyncOutcome::Stopped
            } else {
                AutoDriveSyncOutcome::NativeFailed
            }
        } else {
            AutoDriveSyncOutcome::NoChange
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct PeriodicNativeConfig {
    need_snapshot: bool,
    need_veh_telemetry: bool,
    need_skills_telemetry: bool,
    selected_attr_idx: usize,
    inf_ammo_clip: bool,
    auto_refill_ammo: bool,
    veh_god: bool,
    veh_lights: bool,
    veh_seatbelt: bool,
    veh_door_lock: bool,
    veh_inf_fuel: bool,
    veh_max_tune: bool,
    veh_phys_base: Option<usize>,
    veh_power_mult: f32,
    veh_auto_drive_kind: AutoDriveKind,
    veh_auto_drive_mps: f32,
    veh_find_base: Option<usize>,
    live_pos: Option<WorldPos>,
    skill_accuracy: bool,
    skill_stamina_drain: bool,
    skill_inf_breath: bool,
    skill_health_regen: bool,
    god_mode: bool,
    health_base: Option<usize>,
    health_regen_cap_verified: bool,
    skill_focus: bool,
    vitals_lock: bool,
}

impl PeriodicNativeConfig {
    fn has_active_holds(self) -> bool {
        self.inf_ammo_clip
            || self.auto_refill_ammo
            || self.veh_god
            || self.veh_lights
            || self.veh_seatbelt
            || self.veh_door_lock
            || self.veh_inf_fuel
            || self.veh_max_tune
            || (self.veh_power_mult - 1.0).abs() > 0.01
            || (self.veh_auto_drive_kind != AutoDriveKind::Off && self.veh_auto_drive_mps > 0.1)
            || self.skill_accuracy
            || self.skill_stamina_drain
            || self.skill_inf_breath
            || self.skill_health_regen
            || self.skill_focus
            || self.vitals_lock
    }
}

/// Applies full vehicle invincibility + no-damage proofs (bullet/fire/explosion/collision/melee,
/// unbreakable body/panels/wheels/tyres, no high-explosion blow-up, and full engine/body/tank HP).
fn apply_veh_god_and_nodamage(inv: &dyn NativeInvoker, veh: [u64; 2], enabled: bool) -> usize {
    let mut ret = [0u64; 4];
    let mut ok = 0usize;
    let on = u64::from(enabled);
    let off = u64::from(!enabled);
    if inv.invoke(native_hash::SET_ENTITY_INVINCIBLE, &[veh[0], veh[1], on], &mut ret) {
        ok += 1;
    }
    let proof_mask = if enabled { 0xFFu64 } else { 0u64 };
    if inv.invoke(native_hash::SET_ENTITY_PROOFS, &[veh[0], veh[1], proof_mask, on], &mut ret) {
        ok += 1;
    }
    if inv.invoke(native_hash::SET_VEHICLE_STRONG, &[veh[0], veh[1], on], &mut ret) {
        ok += 1;
    }
    if inv.invoke(native_hash::SET_VEHICLE_TYRES_CAN_BURST, &[veh[0], veh[1], off], &mut ret) {
        ok += 1;
    }
    if inv.invoke(
        native_hash::SET_VEHICLE_CAN_BE_VISIBLY_DAMAGED,
        &[veh[0], veh[1], off],
        &mut ret,
    ) {
        ok += 1;
    }
    if inv.invoke(native_hash::SET_VEHICLE_CAN_BREAK, &[veh[0], veh[1], off], &mut ret) {
        ok += 1;
    }
    if inv.invoke(native_hash::SET_VEHICLE_CAN_DEFORM_WHEELS, &[veh[0], veh[1], off], &mut ret) {
        ok += 1;
    }
    if inv.invoke(
        native_hash::SET_VEHICLE_EXPLODES_ON_HIGH_EXPLOSION_DAMAGE,
        &[veh[0], veh[1], off],
        &mut ret,
    ) {
        ok += 1;
    }
    if inv.invoke(
        native_hash::SET_VEHICLE_WHEELS_CAN_BREAK_OFF_WHEN_BLOW_UP,
        &[veh[0], veh[1], off],
        &mut ret,
    ) {
        ok += 1;
    }
    if enabled {
        let _ = inv.invoke(
            native_hash::SET_VEHICLE_ENGINE_HEALTH,
            &[veh[0], veh[1], f32_arg(1.0)],
            &mut ret,
        );
        let _ = inv.invoke(
            native_hash::SET_VEHICLE_BODY_HEALTH,
            &[veh[0], veh[1], f32_arg(1.0)],
            &mut ret,
        );
        let _ = inv.invoke(
            native_hash::SET_VEHICLE_PETROL_TANK_HEALTH,
            &[veh[0], veh[1], f32_arg(1.0)],
            &mut ret,
        );
    }
    ok
}

/// Applies anti-eject / seatbelt protection on the local ped (`SET_PED_CAN_BE_KNOCKED_OFF_VEHICLE`
/// + verified `CPedConfigFlag 1107` so `IsPedImmuneToKnockOff` returns true unconditionally).
fn apply_veh_seatbelt(inv: &dyn NativeInvoker, ped: [u64; 2], enabled: bool) -> usize {
    let mut ret = [0u64; 4];
    let mut ok = 0usize;
    let on = u64::from(enabled);
    if inv.invoke(native_hash::SET_PED_CAN_BE_KNOCKED_OFF_VEHICLE, &[ped[0], ped[1], on], &mut ret)
    {
        ok += 1;
    }
    if inv.invoke(
        native_hash::SET_PED_CONFIG_FLAG,
        &[ped[0], ped[1], native_hash::PED_CONFIG_FLAG_ANTI_EJECT, on],
        &mut ret,
    ) {
        ok += 1;
    }
    ok
}

/// Applies infinite fuel/EV battery lock via `CVehicleFuelComponent` (ECS Comp `0x12`):
/// sets engine minimum fuel floor (`0x6B5A_E56C_DDA2_D72A`) to `1.0` (skips burn in `0x4a900`)
/// and tops up all fuel/battery tanks (`0x27AF_2B2C_B362_AC7B`) + petrol tank health.
fn apply_veh_inf_fuel(inv: &dyn NativeInvoker, veh: [u64; 2], enabled: bool) -> usize {
    let mut ret = [0u64; 4];
    let mut ok = 0usize;
    let floor = if enabled { 1.0_f32 } else { 0.0_f32 };
    if inv.invoke(
        native_hash::SET_VEHICLE_MIN_FUEL_FRACTION,
        &[veh[0], veh[1], f32_arg(floor)],
        &mut ret,
    ) {
        ok += 1;
    }
    if enabled {
        if inv.invoke(
            native_hash::SET_VEHICLE_FUEL_FRACTION,
            &[veh[0], veh[1], f32_arg(1.0)],
            &mut ret,
        ) {
            ok += 1;
        }
        let _ = inv.invoke(
            native_hash::SET_VEHICLE_PETROL_TANK_HEALTH,
            &[veh[0], veh[1], f32_arg(1.0)],
            &mut ret,
        );
    }
    ok
}

fn read_veh_fuel_fraction(inv: &dyn NativeInvoker, veh: [u64; 2]) -> Option<f32> {
    let mut ret = [0u64; 4];
    let mut cap_slot: u64 = 0;
    let mut cur_slot: u64 = 0;
    let cap_ptr = (&mut cap_slot as *mut u64) as u64;
    let cur_ptr = (&mut cur_slot as *mut u64) as u64;
    if inv.invoke(native_hash::GET_VEHICLE_FUEL_STATUS, &[veh[0], veh[1], cap_ptr, cur_ptr], &mut ret)
    {
        let cap = f32::from_bits(cap_slot as u32);
        let cur = f32::from_bits(cur_slot as u32);
        if cap.is_finite() && cur.is_finite() && cap > 0.0 {
            return Some((cur / cap).clamp(0.0, 1.0));
        }
    }
    None
}

fn run_periodic_native_tick(
    inv: &dyn NativeInvoker,
    cfg: PeriodicNativeConfig,
    snap_arc: &Arc<Mutex<NativeSnapshot>>,
    door_lock_track: &Arc<Mutex<DoorLockTrack>>,
    auto_drive_track: &Arc<Mutex<AutoDriveTrack>>,
    max_tune_track: &Arc<Mutex<VehMaxTuneTrack>>,
    health_regen_track: &Arc<Mutex<HealthRegenTrack>>,
) {
    let mut ret = [0u64; 4];
    let Some(ped) = invoke_player_ped(inv) else {
        if cfg.need_snapshot
            && let Ok(mut s) = snap_arc.lock()
        {
            s.has_ped = false;
            s.in_vehicle = false;
            s.veh_engine_hp = None;
            s.veh_body_hp = None;
            s.veh_fuel_frac = None;
            s.vitals_valid = false;
        }
        return;
    };

    // Ammo holds
    if cfg.inf_ammo_clip {
        let _ = inv.invoke(native_hash::SET_PED_INFINITE_AMMO_CLIP, &[ped[0], ped[1], 1], &mut ret);
    }
    if cfg.auto_refill_ammo {
        let _ = inv.invoke(
            native_hash::REFILL_AMMO_IN_CURRENT_PED_WEAPON,
            &[ped[0], ped[1]],
            &mut ret,
        );
    }

    // Seatbelt / anti-eject (ped-level)
    if cfg.veh_seatbelt {
        let _ = apply_veh_seatbelt(inv, ped, true);
    }

    let has_tracked_door_lock = door_lock_track
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .locked_veh
        .is_some();
    let has_tracked_auto_drive = auto_drive_track
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .active_veh
        .is_some();
    let has_tracked_max_tune = max_tune_track
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .has_work();

    // Vehicle holds & telemetry
    let auto_drive_wanted =
        cfg.veh_auto_drive_kind != AutoDriveKind::Off && cfg.veh_auto_drive_mps > 0.1;
    let mut veh_opt = if cfg.veh_god
        || cfg.veh_lights
        || cfg.veh_door_lock
        || has_tracked_door_lock
        || cfg.veh_inf_fuel
        || cfg.veh_max_tune
        || has_tracked_max_tune
        || (cfg.veh_power_mult - 1.0).abs() > 0.01
        || auto_drive_wanted
        || has_tracked_auto_drive
        || cfg.need_veh_telemetry
    {
        invoke_ped_vehicle(inv, ped)
    } else {
        None
    };

    // Passively remember protagonist's personal/last vehicle as soon as we enter the world so
    // summoning after a remote teleport always brings back the protagonist's own vehicle.
    if let Some(v) = veh_opt {
        let mut tr = auto_drive_track.lock().unwrap_or_else(|e| e.into_inner());
        tr.remembered_veh = Some(v);
        tr.auto_summon_pending = false;
    } else if auto_drive_wanted {
        let (want_summon, remembered) = {
            let tr = auto_drive_track.lock().unwrap_or_else(|e| e.into_inner());
            let throttled = tr
                .last_summon_attempt
                .is_some_and(|t| t.elapsed() < Duration::from_secs(2));
            (tr.auto_summon_pending && !throttled, tr.remembered_veh)
        };
        if want_summon && cfg.live_pos.is_some_and(|p| p.x.abs() > 10.0 || p.y.abs() > 10.0) {
            {
                let mut tr = auto_drive_track.lock().unwrap_or_else(|e| e.into_inner());
                tr.last_summon_attempt = Some(Instant::now());
            }
            if let Some((veh, src)) =
                resolve_protagonist_vehicle(inv, ped, cfg.live_pos, remembered, cfg.veh_find_base)
            {
                let _ = inv.invoke(native_hash::SET_ENTITY_INVINCIBLE, &[ped[0], ped[1], 1], &mut ret);
                let _ = apply_veh_god_and_nodamage(inv, veh, true);
                let _ = apply_veh_inf_fuel(inv, veh, true);
                let route = active_bench_route();
                let dest_override =
                    (cfg.veh_auto_drive_kind == AutoDriveKind::FixedRoute && !route.is_empty())
                        .then_some(route[0]);
                let dest = compute_summon_dest(cfg.live_pos, dest_override);
                if pull_and_board_vehicle(inv, ped, veh, dest, cfg.live_pos, false)
                    && let Some(seated_veh) = invoke_ped_vehicle(inv, ped)
                {
                    let mut tr = auto_drive_track.lock().unwrap_or_else(|e| e.into_inner());
                    tr.remembered_veh = Some(seated_veh);
                    tr.auto_summon_pending = false;
                    drop(tr);
                    veh_opt = Some(seated_veh);
                    tracing::info!(
                        src,
                        kind = ?cfg.veh_auto_drive_kind,
                        has_dest = dest.is_some(),
                        "auto_drive: auto-summoned protagonist vehicle and seated driver"
                    );
                }
            }
        } else if remembered.is_none()
            && let Some(pos) = cfg.live_pos
            && (pos.x.abs() > 10.0 || pos.y.abs() > 10.0)
            && let Some((veh, _)) =
                resolve_protagonist_vehicle(inv, ped, Some(pos), None, cfg.veh_find_base)
        {
            auto_drive_track.lock().unwrap_or_else(|e| e.into_inner()).remembered_veh = Some(veh);
        }
    }

    // Anti-drag / door lock sync (locks in-vehicle, unlocks immediately on exit/switch/off)
    if cfg.veh_door_lock || has_tracked_door_lock {
        let _ = sync_veh_door_lock(inv, ped, veh_opt, cfg.veh_door_lock, door_lock_track);
    }

    // Temporary positive-only road-planted vehicle tuning (driver-only; restores on exit/switch/OFF)
    if cfg.veh_max_tune || has_tracked_max_tune {
        let _ = sync_veh_max_tune(
            inv,
            ped,
            cfg.veh_max_tune,
            cfg.veh_phys_base,
            cfg.veh_power_mult,
            false,
            cfg.veh_god,
            cfg.veh_inf_fuel,
            max_tune_track,
        );
    }

    // Code-level Auto-Drive sync (`Wander` stability cruise / `FixedRoute` A/B circuit)
    if auto_drive_wanted || has_tracked_auto_drive {
        if auto_drive_wanted {
            let _ = inv.invoke(native_hash::SET_ENTITY_INVINCIBLE, &[ped[0], ped[1], 1], &mut ret);
        }
        let route = active_bench_route();
        match sync_veh_auto_drive(
            inv,
            ped,
            veh_opt,
            cfg.veh_auto_drive_kind,
            cfg.veh_auto_drive_mps,
            route,
            cfg.live_pos,
            false,
            false,
            auto_drive_track,
        ) {
            AutoDriveSyncOutcome::Engaged => {
                tracing::info!(
                    kind = ?cfg.veh_auto_drive_kind,
                    speed_mps = cfg.veh_auto_drive_mps,
                    route_len = if cfg.veh_auto_drive_kind == AutoDriveKind::FixedRoute {
                        route.len()
                    } else {
                        0
                    },
                    "auto_drive: engaged"
                );
            }
            AutoDriveSyncOutcome::ReissuedPostBoard => {
                tracing::info!(
                    kind = ?cfg.veh_auto_drive_kind,
                    speed_mps = cfg.veh_auto_drive_mps,
                    "auto_drive: post-boarding 3s confirm re-issued"
                );
            }
            AutoDriveSyncOutcome::AdvancedWaypoint { wp, total, lap_completed } => {
                tracing::info!(wp = wp + 1, total, "auto_drive: bench_route advanced waypoint");
                if let Some((lap, lap_s)) = lap_completed {
                    tracing::info!(
                        lap,
                        elapsed_s = format_args!("{lap_s:.1}"),
                        waypoints = total,
                        "auto_drive: bench_route lap completed"
                    );
                }
            }
            AutoDriveSyncOutcome::ReissuedStall { skipped_wp } => {
                tracing::info!(
                    kind = ?cfg.veh_auto_drive_kind,
                    speed_mps = cfg.veh_auto_drive_mps,
                    ?skipped_wp,
                    "auto_drive: stall detected (>30s), re-issued cruise task"
                );
            }
            AutoDriveSyncOutcome::Stopped => {
                tracing::info!("auto_drive: stopped via CLEAR_PED_TASKS");
            }
            _ => {}
        }
    }

    let mut veh_engine_hp = None;
    let mut veh_body_hp = None;
    let mut veh_fuel_frac = None;
    if let Some(veh) = veh_opt {
        if cfg.veh_god {
            let _ = apply_veh_god_and_nodamage(inv, veh, true);
        }
        if cfg.veh_lights {
            let _ = inv.invoke(
                native_hash::SET_VEHICLE_HAS_UNBREAKABLE_LIGHTS,
                &[veh[0], veh[1], 1],
                &mut ret,
            );
        }
        if cfg.veh_inf_fuel {
            let _ = apply_veh_inf_fuel(inv, veh, true);
        }
        if !cfg.veh_max_tune && (cfg.veh_power_mult - 1.0).abs() > 0.01 {
            let f0 = veh_power_mult_to_cheat_f0(cfg.veh_power_mult);
            let _ = apply_veh_power_f0(inv, veh, cfg.veh_phys_base, f0);
        }
        if cfg.need_veh_telemetry {
            if inv.invoke(native_hash::GET_VEHICLE_ENGINE_HEALTH, &[veh[0], veh[1]], &mut ret) {
                let v = ret_f32(&ret);
                if v.is_finite() {
                    veh_engine_hp = Some(v);
                }
            }
            if inv.invoke(native_hash::GET_VEHICLE_BODY_HEALTH, &[veh[0], veh[1]], &mut ret) {
                let v = ret_f32(&ret);
                if v.is_finite() {
                    veh_body_hp = Some(v);
                }
            }
            veh_fuel_frac = read_veh_fuel_fraction(inv, veh);
        }
    }

    // Skill holds
    if cfg.skill_accuracy {
        let _ = inv.invoke(native_hash::SET_PED_ACCURACY, &[ped[0], ped[1], 100], &mut ret);
        let _ = inv.invoke(
            native_hash::SET_PLAYER_LOCAL_ACCURACY_FLOOR_MODIFIER,
            &[0, f32_arg(1.0)],
            &mut ret,
        );
    }
    if cfg.skill_stamina_drain {
        let _ = inv.invoke(
            native_hash::SET_STAMINA_DEPLETION_MULTIPLIER,
            &[ped[0], ped[1], f32_arg(0.0)],
            &mut ret,
        );
        let _ = inv.invoke(
            native_hash::SET_STAMINA_RECHARGE_MULTIPLIER,
            &[ped[0], ped[1], f32_arg(10.0)],
            &mut ret,
        );
        let _ = inv.invoke(
            native_hash::RESTORE_PED_STAMINA,
            &[ped[0], ped[1], f32_arg(100.0)],
            &mut ret,
        );
    }
    if cfg.skill_inf_breath {
        let _ = inv.invoke(
            native_hash::SET_PED_MAX_TIME_UNDERWATER,
            &[ped[0], ped[1], f32_arg(100_000.0)],
            &mut ret,
        );
        let _ = inv.invoke(
            native_hash::SET_PED_MAX_TIME_IN_WATER,
            &[ped[0], ped[1], f32_arg(100_000.0)],
            &mut ret,
        );
    }
    let cur_raw_ecs = cfg
        .health_base
        .and_then(|base| resolve_local_ped_ecs_id(base).map(|(_, id)| id));
    let (want_health_regen, regen_gen, needs_health_reset, prev_affected_peds, regen_dt) = {
        let now = Instant::now();
        let mut htr = health_regen_track.lock().unwrap_or_else(|e| e.into_inner());
        // Authoritative UI toggle generation wins over stale queued `PeriodicNativeConfig` so a
        // queued ON tick can NEVER cancel a newer OFF reset.
        let want_on = if htr.toggle_gen > 0 { htr.enabled } else { cfg.skill_health_regen };
        if want_on {
            htr.pending_reset = false;
            htr.record_affected_ped(ped);
            let dt = htr
                .last_tick
                .map_or(0.0, |prev| now.saturating_duration_since(prev).as_secs_f32().clamp(0.0, 0.6));
            htr.last_tick = Some(now);
            (true, htr.toggle_gen, false, Vec::new(), dt)
        } else {
            htr.last_tick = None;
            let need_for_cur = htr.pending_reset
                || !htr.affected_peds.is_empty()
                || htr.mult_dirty_peds.contains(&ped)
                || cur_raw_ecs.is_some_and(|id| htr.raw_dirty_ecs.contains(&id));
            (false, htr.toggle_gen, need_for_cur, htr.affected_peds.clone(), 0.0)
        }
    };
    if want_health_regen {
        let _ = inv.invoke(
            native_hash::SET_PLAYER_HEALTH_RECHARGE_MULTIPLIER,
            &[0, f32_arg(10.0)],
            &mut ret,
        );
        let _ = inv.invoke(
            native_hash::SET_PLAYER_HEALTH_RECHARGE_MAX_PERCENT,
            &[ped[0], ped[1], f32_arg(1.0)],
            &mut ret,
        );
        // Smooth combat + out-of-combat meter healing strictly on the title-thread safe point
        // (avoids presenter-vs-damage races; ~25% max HP/sec, min 50 HP/sec, never resurrects dead).
        if !cfg.god_mode
            && regen_dt > 0.0
            && let Some(base) = cfg.health_base
            && let Some((_, ecs_id)) = resolve_local_ped_ecs_id(base)
            && let Some(meter) = resolve_health_meter(base, ecs_id)
            && let Some((cur, max)) = read_meter_totals(meter)
            && cur > 0.5
            && cur < max - 0.05
            && max.is_finite()
            && max > 1.0
        {
            let rate = (max * 0.25).max(50.0);
            let _ = heal_meter_by_delta(meter, rate * regen_dt);
        }
    } else if needs_health_reset {
        let ok1 = inv.invoke(
            native_hash::SET_PLAYER_HEALTH_RECHARGE_MULTIPLIER,
            &[0, f32_arg(1.0)],
            &mut ret,
        );
        let local_ecs_inner = cfg.health_base.and_then(|base| {
            let (_, id) = resolve_local_ped_ecs_id(base)?;
            let inner = resolve_health_inner(base, id)?;
            Some((id, inner))
        });
        let inner_opt = local_ecs_inner.map(|(_, inner)| inner);
        if let Some(inner) = inner_opt {
            let _ = write_f32(inner.wrapping_add(HEALTH_INNER_RECHARGE_MULT_OFF), 1.0);
            if cfg.health_regen_cap_verified {
                let _ = write_health_regen_cap_raw(inner, -1.0);
            }
        }
        let mult_ok = inner_opt
            .and_then(|inner| read_f32(inner.wrapping_add(HEALTH_INNER_RECHARGE_MULT_OFF)))
            .map_or(ok1, |v| v.is_finite() && (v - 1.0).abs() <= 0.1);
        let mut targets = prev_affected_peds;
        if !targets.contains(&ped) {
            targets.push(ped);
        }
        let mut remaining_peds = Vec::new();
        for target_ped in targets {
            let ok_cap_native = inv.invoke(
                native_hash::SET_PLAYER_HEALTH_RECHARGE_MAX_PERCENT,
                &[target_ped[0], target_ped[1], f32_arg(-1.0)],
                &mut ret,
            );
            // When `AOB_HEALTH_REGEN_MAX_PCT` is unavailable, multiplier readback alone MUST NOT
            // count as cap restoration: require the native cap reset call itself to succeed.
            let cap_ok = if target_ped == ped
                && cfg.health_regen_cap_verified
                && let Some(inner) = inner_opt
            {
                read_health_regen_cap_raw(inner).is_some_and(|v| v < 0.0)
            } else {
                ok_cap_native
            };
            if !cap_ok {
                remaining_peds.push(target_ped);
            }
        }
        let mut htr = health_regen_track.lock().unwrap_or_else(|e| e.into_inner());
        if htr.toggle_gen == regen_gen && !htr.enabled {
            htr.affected_peds = remaining_peds;
            if mult_ok {
                htr.mult_dirty_peds.retain(|p| *p != ped);
                if let Some((cur_ecs, _)) = local_ecs_inner
                    && !htr.affected_peds.contains(&ped)
                {
                    htr.raw_dirty_ecs.retain(|id| *id != cur_ecs);
                }
            }
            if mult_ok && htr.affected_peds.is_empty() {
                htr.pending_reset = false;
            }
        }
    }
    let mut special_charge: Option<f32> = None;
    if cfg.skill_focus {
        let (_, after, _) = fill_special_ability_with_readback(inv, ped);
        special_charge = after;
    } else if cfg.need_skills_telemetry {
        for slot in 0..SPECIAL_ABILITY_SLOT_COUNT {
            if let Some(v) = invoke_special_charge(inv, ped, slot) {
                if special_charge.is_none() || v > special_charge.unwrap_or(0.0) {
                    special_charge = Some(v);
                }
            }
        }
    }

    // Vitals lock and/or telemetry
    let mut vitals_cur = [0.0_f32; 6];
    let mut vitals_max = [0.0_f32; 6];
    let mut vitals_valid = false;
    if cfg.vitals_lock || cfg.need_skills_telemetry {
        for i in 0..6u64 {
            let mut mx = 0.0_f32;
            let mut cur = 0.0_f32;
            if inv.invoke(native_hash::VI_GET_PED_VITAL_MAX, &[ped[0], ped[1], i], &mut ret) {
                let v = ret_f32(&ret);
                if v.is_finite() && v > 0.0 {
                    mx = v;
                    vitals_valid = true;
                }
            }
            if inv.invoke(native_hash::VI_GET_PED_VITAL, &[ped[0], ped[1], i], &mut ret) {
                let v = ret_f32(&ret);
                if v.is_finite() {
                    cur = v;
                }
            }
            if cfg.vitals_lock && mx > 0.0 && cur < mx {
                let _ = inv.invoke(
                    native_hash::VI_SET_PED_VITAL,
                    &[ped[0], ped[1], f32_arg(mx), i],
                    &mut ret,
                );
                cur = mx;
            }
            vitals_cur[i as usize] = cur;
            vitals_max[i as usize] = mx;
        }
    }

    if !cfg.need_snapshot {
        return;
    }

    let char_hash = if inv.invoke(native_hash::VI_GET_PLAYER_CHARACTER_HASH, &[0], &mut ret) {
        ret[0] as u32
    } else {
        0
    };
    let live_inv_id = if inv.invoke(
        native_hash::INVENTORY_GET_INVENTORY_ID_FROM_PED,
        &[ped[0], ped[1]],
        &mut ret,
    ) {
        let id = ret[0] as u32;
        (id != 0 && id != u32::MAX).then_some(id)
    } else {
        None
    };

    let mut muscle_rank = None;
    let mut selected_attr_rank = None;
    if cfg.need_skills_telemetry {
        if inv.invoke(
            native_hash::GET_ATTRIBUTE_RANK,
            &[ped[0], ped[1], ATTR_IDX_MUSCLE as u64],
            &mut ret,
        ) {
            muscle_rank = Some(ret[0] as i32);
        }
        if inv.invoke(
            native_hash::GET_ATTRIBUTE_RANK,
            &[ped[0], ped[1], cfg.selected_attr_idx as u64],
            &mut ret,
        ) {
            selected_attr_rank = Some(ret[0] as i32);
        }
    }

    if let Ok(mut s) = snap_arc.lock() {
        s.has_ped = true;
        s.char_hash = char_hash;
        s.live_inv_id = live_inv_id;
        s.in_vehicle = veh_opt.is_some();
        s.veh_engine_hp = veh_engine_hp;
        s.veh_body_hp = veh_body_hp;
        s.veh_fuel_frac = veh_fuel_frac;
        if cfg.need_skills_telemetry || cfg.skill_focus {
            s.special_charge = special_charge;
        }
        s.selected_attr_idx = cfg.selected_attr_idx;
        s.selected_attr_rank = selected_attr_rank;
        s.muscle_rank = muscle_rank;
        if cfg.need_skills_telemetry || cfg.vitals_lock {
            s.vitals_cur = vitals_cur;
            s.vitals_max = vitals_max;
            s.vitals_valid = vitals_valid;
        }
    }
}

// ============================================================================
// Layer 1b: RAGE 9 sector-packed world coordinates & safe teleport engine
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct WorldPos {
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) z: f32,
}

impl WorldPos {
    pub(crate) fn is_valid(self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.z.is_finite()
            && self.x.abs() <= WORLD_XY_LIMIT
            && self.y.abs() <= WORLD_XY_LIMIT
            && (WORLD_Z_MIN..=WORLD_Z_MAX).contains(&self.z)
    }

    pub(crate) fn dist_sq(self, other: Self) -> f32 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        let dz = self.z - other.z;
        dx * dx + dy * dy + dz * dz
    }

    pub(crate) fn with_safe_lift(self, lift_z: bool) -> Option<Self> {
        if !self.is_valid() {
            return None;
        }
        let next = Self {
            x: self.x,
            y: self.y,
            z: if lift_z { self.z + SAFE_LIFT_Z_METERS } else { self.z },
        };
        next.is_valid().then_some(next)
    }

    pub(crate) fn nudged(self, dx: f32, dy: f32, dz: f32) -> Option<Self> {
        if !self.is_valid() || !dx.is_finite() || !dy.is_finite() || !dz.is_finite() {
            return None;
        }
        let next = Self {
            x: self.x + dx,
            y: self.y + dy,
            z: self.z + dz,
        };
        next.is_valid().then_some(next)
    }

    fn format_compact(self) -> String {
        format!("{:.1},{:.1},{:.1}", self.x, self.y, self.z)
    }
}

/// Unpacks a 16-byte RAGE 9 sector-packed `Vec3V` (`[local_x, local_y, world_z, packed_w]`),
/// matching `UnpackWorldPos` (`+0x04dc3790`: `sector_x = packed_w as i16`,
/// `sector_y = (packed_w >> 16) as i16`, `world_xy = sector * 32.0 + local_xy`).
pub(crate) fn unpack_sector_pos(raw: [u8; 16]) -> Option<WorldPos> {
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

/// Packs `(x, y, z)` into RAGE 9's 16-byte sector-packed `Vec3V`, matching
/// `CPhysical::SetPosition` (`+0x052ae190..+0x052ae1d7`, `vroundps imm8=3` trunc-to-zero).
pub(crate) fn pack_sector_pos(pos: WorldPos) -> Option<[u8; 16]> {
    if !pos.is_valid() {
        return None;
    }
    let sx = (pos.x / SECTOR_SIZE)
        .trunc()
        .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
    let sy = (pos.y / SECTOR_SIZE)
        .trunc()
        .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
    let local_x = pos.x - f32::from(sx) * SECTOR_SIZE;
    let local_y = pos.y - f32::from(sy) * SECTOR_SIZE;
    if !local_x.is_finite() || !local_y.is_finite() {
        return None;
    }
    let packed_w = u32::from(sx as u16) | (u32::from(sy as u16) << 16);
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&local_x.to_le_bytes());
    out[4..8].copy_from_slice(&local_y.to_le_bytes());
    out[8..12].copy_from_slice(&pos.z.to_le_bytes());
    out[12..16].copy_from_slice(&packed_w.to_le_bytes());
    Some(out)
}

fn pack_unpacked_vec3(pos: WorldPos) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&pos.x.to_le_bytes());
    out[4..8].copy_from_slice(&pos.y.to_le_bytes());
    out[8..12].copy_from_slice(&pos.z.to_le_bytes());
    out
}

pub(crate) fn parse_coord_input(s: &str) -> Option<f32> {
    let t = s.trim();
    if t.is_empty() || t == "-" || t == "." || t == "-." {
        return None;
    }
    let v: f32 = t.parse().ok()?;
    (v.is_finite() && v.abs() <= WORLD_XY_LIMIT).then_some(v)
}

/// Pure-logic bookmark slots, pre-teleport undo stack, safe Z-lift, and step selector.
#[derive(Clone, Debug)]
pub(crate) struct TeleportBook {
    pub(crate) slots: [Option<WorldPos>; TP_SLOT_COUNT],
    pub(crate) selected_slot: usize,
    pub(crate) undo_stack: Vec<WorldPos>,
    pub(crate) safe_lift_z: bool,
    pub(crate) step_idx: usize,
}

impl Default for TeleportBook {
    fn default() -> Self {
        Self {
            slots: [None; TP_SLOT_COUNT],
            selected_slot: 0,
            undo_stack: Vec::new(),
            safe_lift_z: true,
            step_idx: 0,
        }
    }
}

impl TeleportBook {
    pub(crate) fn step_meters(&self) -> f32 {
        TP_NUDGE_STEPS[self.step_idx % TP_NUDGE_STEPS.len()]
    }

    pub(crate) fn cycle_slot(&mut self, dir: isize) {
        let n = TP_SLOT_COUNT as isize;
        self.selected_slot = (self.selected_slot as isize + dir).rem_euclid(n) as usize;
    }

    pub(crate) fn cycle_step(&mut self, dir: isize) {
        let n = TP_NUDGE_STEPS.len() as isize;
        self.step_idx = (self.step_idx as isize + dir).rem_euclid(n) as usize;
    }

    pub(crate) fn save_current_slot(&mut self, pos: WorldPos) -> bool {
        if !pos.is_valid() {
            return false;
        }
        self.slots[self.selected_slot] = Some(pos);
        true
    }

    pub(crate) fn selected_pos(&self) -> Option<WorldPos> {
        self.slots[self.selected_slot]
    }

    pub(crate) fn push_undo(&mut self, pos: WorldPos) {
        if !pos.is_valid() {
            return;
        }
        if self.undo_stack.len() >= TP_UNDO_MAX {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(pos);
    }

    pub(crate) fn peek_undo(&self) -> Option<WorldPos> {
        self.undo_stack.last().copied()
    }

    pub(crate) fn pop_undo(&mut self) -> Option<WorldPos> {
        self.undo_stack.pop()
    }

    pub(crate) fn prepare_target(&self, raw: WorldPos) -> Option<WorldPos> {
        raw.with_safe_lift(self.safe_lift_z)
    }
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

fn read_packed_pos(addr: usize) -> Option<WorldPos> {
    let mut raw = [0u8; 16];
    if !safe_read_bytes(addr, &mut raw) {
        return None;
    }
    unpack_sector_pos(raw)
}

/// Reads an entity's world position following `CEntity::GetPosition` (`+0x050b6bf0`):
/// uses `[entity + 0xf0]` unpacked override when active (`[alt + 0x0c] != 0`), else
/// unpacks sector-packed `[entity + 0x70]`.
pub(crate) fn read_entity_pos(entity: usize) -> Option<WorldPos> {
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
    read_packed_pos(entity + ENTITY_POS_OFF)
}

/// Resolves the local player's current occupied `CVehicle*` via Ped ECS component `0x47`
/// (`GetCurrentVehicle` `+0x04dd7510`), cross-checking type (`2`) and ECS vehicle tag (`0x40000`).
fn resolve_current_vehicle(base: usize, ped_ecs_id: u32) -> Option<(usize, u32)> {
    let comp = resolve_ped_ecs_component(base, ped_ecs_id, COMP_VEHICLE_ID)?;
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

/// Synchronizes an entity's transform (`+0x70`), physics instance (`phInst` / `ph_mat` /
/// `ph_body`), and ECS transform/dirty/ped-motion states to `target`. Every secondary
/// pointer is sanity-checked to lie within `PH_SYNC_MAX_DRIFT` (64 m) of `old_pos` before
/// writing so stale or uninitialized pointers are safely skipped.
pub(crate) fn sync_entity_teleport(
    base: usize,
    entity: usize,
    ecs_id: u32,
    is_ped: bool,
    old_pos: WorldPos,
    target: WorldPos,
) -> bool {
    if !is_valid_user_range(entity, ENTITY_ALT_POS_PTR_OFF + 8) {
        return false;
    }
    let Some(packed) = pack_sector_pos(target) else {
        return false;
    };
    let unpacked = pack_unpacked_vec3(target);
    let max_drift_sq = PH_SYNC_MAX_DRIFT * PH_SYNC_MAX_DRIFT;

    // 1. Entity primary matrix translation column (`CEntity + 0x70`, preserving +0x40..+0x6f rotation).
    if !safe_write_bytes(entity + ENTITY_POS_OFF, &packed) {
        return false;
    }

    // 2. Active physics instance (`phInst = [entity + 0x38]`).
    if let Some(ph_inst) = read_u64(entity + ENTITY_PHINST_OFF).map(|p| p as usize)
        && is_valid_user_range(ph_inst, PHINST_POS_OFF + 16)
        && read_packed_pos(ph_inst + PHINST_POS_OFF)
            .is_some_and(|p| p.dist_sq(old_pos) <= max_drift_sq)
    {
        let _ = safe_write_bytes(ph_inst + PHINST_POS_OFF, &packed);
        if let Some(flags) = read_u8(ph_inst + PHINST_FLAGS_OFF) {
            let _ = write_u8(ph_inst + PHINST_FLAGS_OFF, flags | 0x04);
        }
        // Active physics transform buffer (`ph_mat = [phInst + 0x28]`): update BOTH cur (+0x30)
        // and prev (+0x70) and set dirty (+0xd0 = 1) to prevent swept snap-back.
        if let Some(ph_mat) = read_u64(ph_inst + PHINST_MAT_PTR_OFF).map(|p| p as usize)
            && is_valid_user_range(ph_mat, PHINST_MAT_DIRTY_OFF + 4)
            && read_packed_pos(ph_mat + PHINST_MAT_CUR_POS_OFF)
                .is_some_and(|p| p.dist_sq(old_pos) <= max_drift_sq)
        {
            let _ = safe_write_bytes(ph_mat + PHINST_MAT_CUR_POS_OFF, &packed);
            let _ = safe_write_bytes(ph_mat + PHINST_MAT_PREV_POS_OFF, &packed);
            let _ = write_u8(ph_mat + PHINST_MAT_DIRTY_OFF, 1);
        }
        // Rigid-body world position (`ph_body = [phInst + 0x20]`, unpacked Vec3V at +0x210).
        if let Some(ph_body) = read_u64(ph_inst + PHINST_BODY_PTR_OFF).map(|p| p as usize)
            && is_valid_user_range(ph_body, PHINST_BODY_POS_OFF + 16)
            && read_unpacked_vec3(ph_body + PHINST_BODY_POS_OFF)
                .is_some_and(|p| p.dist_sq(old_pos) <= max_drift_sq)
        {
            let _ = safe_write_bytes(ph_body + PHINST_BODY_POS_OFF, &unpacked);
        }
    }

    // 3. ECS dirty, override, and CPed-specific motion/ragdoll synchronization.
    if base != 0 {
        if let Some(comp) =
            resolve_entity_ecs_component(base, ecs_id, ECS_MGR_DIRTY_SLOT_OFF, ECS_DIRTY_FLAG_OFF + 1)
        {
            let _ = write_u8(comp + ECS_DIRTY_FLAG_OFF, 1);
        }
        if read_u8(entity + ENTITY_OVERRIDE_FLAGS_OFF)
            .is_some_and(|f| (f & ENTITY_OVERRIDE_FLAG_MASK) != 0)
            && let Some(comp) = resolve_entity_ecs_component(
                base,
                ecs_id,
                ECS_MGR_OVERRIDE_SLOT_OFF,
                ECS_OVERRIDE_GUARD_OFF + 1,
            )
            && read_u8(comp + ECS_OVERRIDE_GUARD_OFF) == Some(0)
            && read_unpacked_vec3(comp + ECS_OVERRIDE_POS_OFF)
                .is_some_and(|p| p.dist_sq(old_pos) <= max_drift_sq)
        {
            let _ = safe_write_bytes(comp + ECS_OVERRIDE_POS_OFF, &unpacked);
        }
        if is_ped {
            // Clear fall / movement delta (`comp 0x2c + 0x1d30`).
            if let Some(comp_2c) = resolve_ped_ecs_component(base, ecs_id, COMP_PED_MOTION_ID)
                && is_valid_user_range(comp_2c, COMP_PED_MOTION_DELTA_OFF + 16)
            {
                let _ = safe_write_bytes(comp_2c + COMP_PED_MOTION_DELTA_OFF, &[0u8; 16]);
            }
            // Mark ped spatial dirty (`comp 0x32 + 0x23a |= 0x02`).
            if let Some(comp_32) = resolve_ped_ecs_component(base, ecs_id, COMP_PED_DIRTY_ID)
                && is_valid_user_range(comp_32, COMP_PED_DIRTY_OFF + 1)
                && let Some(flags) = read_u8(comp_32 + COMP_PED_DIRTY_OFF)
            {
                let _ = write_u8(comp_32 + COMP_PED_DIRTY_OFF, flags | 0x02);
            }
            // Sync ragdoll physics instance if present (`comp 0x38 + 0x28 -> +0x80`).
            if let Some(comp_38) = resolve_ped_ecs_component(base, ecs_id, COMP_PED_RAGDOLL_ID)
                && is_valid_user_range(comp_38, COMP_PED_RAGDOLL_PHINST_OFF + 8)
                && let Some(rag) =
                    read_u64(comp_38 + COMP_PED_RAGDOLL_PHINST_OFF).map(|p| p as usize)
                && is_valid_user_range(rag, PHINST_POS_OFF + 16)
                && read_packed_pos(rag + PHINST_POS_OFF)
                    .is_some_and(|p| p.dist_sq(old_pos) <= max_drift_sq)
            {
                let _ = safe_write_bytes(rag + PHINST_POS_OFF, &packed);
            }
        }
    }

    true
}

/// Computes a collision-safe on-foot horizontal stride boost target, effective speed (m/s),
/// and normalized movement direction `(ux, uy)`.
///
/// Guard rails prevent idle jitter, cutscene/teleport chaining, falling/ragdoll launches,
/// sudden 180-degree wall-capsule pushback reversals (`dot(dir, prev_dir) < -0.5`),
/// and wall tunneling (`extra_step <= 0.45m` per frame so RAGE's capsule solver stops cleanly
/// against geometry).
pub(crate) fn compute_stride_boost_with_dir(
    prev: WorldPos,
    cur: WorldPos,
    dt_secs: f32,
    rate: f32,
    prev_dir: Option<(f32, f32)>,
) -> Option<(WorldPos, f32, (f32, f32))> {
    if rate <= 1.01
        || !rate.is_finite()
        || !prev.is_valid()
        || !cur.is_valid()
        || !dt_secs.is_finite()
        || !(STRIDE_MIN_DT..=STRIDE_MAX_DT).contains(&dt_secs)
    {
        return None;
    }
    let dx = cur.x - prev.x;
    let dy = cur.y - prev.y;
    let dz = cur.z - prev.z;
    let horiz = dx.hypot(dy);
    let nat_mps = horiz / dt_secs;
    if !horiz.is_finite()
        || !nat_mps.is_finite()
        || horiz < STRIDE_MIN_HORIZ
        || horiz > STRIDE_MAX_HORIZ
        || nat_mps < STRIDE_MIN_MPS
        || nat_mps > STRIDE_MAX_MPS
    {
        return None;
    }
    if dz.abs() > STRIDE_MAX_ABS_DZ || (dz.abs() / horiz) > STRIDE_MAX_SLOPE {
        return None;
    }
    let dir = (dx / horiz, dy / horiz);
    if let Some((px, py)) = prev_dir
        && (dir.0 * px + dir.1 * py) < -0.5
    {
        // Sudden >120 deg reversal in a single step (e.g. capsule pushback off a wall): skip boost.
        return None;
    }
    let extra_mult = (rate - 1.0).clamp(0.0, 2.5);
    let mut ex = dx * extra_mult;
    let mut ey = dy * extra_mult;
    let mut emag = ex.hypot(ey);
    if emag > STRIDE_MAX_EXTRA_STEP {
        let scale = STRIDE_MAX_EXTRA_STEP / emag;
        ex *= scale;
        ey *= scale;
        emag = STRIDE_MAX_EXTRA_STEP;
    }
    let next = WorldPos {
        x: cur.x + ex,
        y: cur.y + ey,
        z: cur.z,
    };
    if !next.is_valid() {
        return None;
    }
    let eff_mps = (horiz + emag) / dt_secs;
    Some((next, eff_mps, dir))
}

/// Returns `true` for render-only sub-steps (present FPS > sim tick rate) where
/// `tick_move_speed` must preserve the previous anchor & timestamp so the next real
/// simulation step measures the true elapsed `dt` instead of tripping `nat_mps > 12 m/s`.
#[inline]
pub(crate) fn stride_should_keep_anchor(dt_secs: f32, horiz: f32) -> bool {
    (dt_secs < STRIDE_MIN_DT || horiz < STRIDE_MIN_HORIZ) && dt_secs <= STRIDE_MAX_DT
}

#[cfg(test)]
pub(crate) fn compute_stride_boost(
    prev: WorldPos,
    cur: WorldPos,
    dt_secs: f32,
    rate: f32,
) -> Option<(WorldPos, f32)> {
    compute_stride_boost_with_dir(prev, cur, dt_secs, rate, None)
        .map(|(pos, mps, _)| (pos, mps))
}

/// Applies a small on-foot stride step to `ped` and its active physics instance (`phInst` /
/// `ph_mat` / `ph_body`) while preserving `COMP_PED_MOTION` locomotion velocity/animation.
pub(crate) fn apply_ped_stride_step(
    base: usize,
    ped: usize,
    ecs_id: u32,
    old_pos: WorldPos,
    target: WorldPos,
) -> bool {
    if !is_valid_user_range(ped, ENTITY_ALT_POS_PTR_OFF + 8) {
        return false;
    }
    let Some(packed) = pack_sector_pos(target) else {
        return false;
    };
    let unpacked = pack_unpacked_vec3(target);
    let max_drift_sq = PH_SYNC_MAX_DRIFT * PH_SYNC_MAX_DRIFT;

    if !safe_write_bytes(ped + ENTITY_POS_OFF, &packed) {
        return false;
    }
    if let Some(ph_inst) = read_u64(ped + ENTITY_PHINST_OFF).map(|p| p as usize)
        && is_valid_user_range(ph_inst, PHINST_POS_OFF + 16)
        && read_packed_pos(ph_inst + PHINST_POS_OFF)
            .is_some_and(|p| p.dist_sq(old_pos) <= max_drift_sq)
    {
        let _ = safe_write_bytes(ph_inst + PHINST_POS_OFF, &packed);
        if let Some(flags) = read_u8(ph_inst + PHINST_FLAGS_OFF) {
            let _ = write_u8(ph_inst + PHINST_FLAGS_OFF, flags | 0x04);
        }
        if let Some(ph_mat) = read_u64(ph_inst + PHINST_MAT_PTR_OFF).map(|p| p as usize)
            && is_valid_user_range(ph_mat, PHINST_MAT_DIRTY_OFF + 4)
            && read_packed_pos(ph_mat + PHINST_MAT_CUR_POS_OFF)
                .is_some_and(|p| p.dist_sq(old_pos) <= max_drift_sq)
        {
            let _ = safe_write_bytes(ph_mat + PHINST_MAT_CUR_POS_OFF, &packed);
            let _ = safe_write_bytes(ph_mat + PHINST_MAT_PREV_POS_OFF, &packed);
            let _ = write_u8(ph_mat + PHINST_MAT_DIRTY_OFF, 1);
        }
        if let Some(ph_body) = read_u64(ph_inst + PHINST_BODY_PTR_OFF).map(|p| p as usize)
            && is_valid_user_range(ph_body, PHINST_BODY_POS_OFF + 16)
            && read_unpacked_vec3(ph_body + PHINST_BODY_POS_OFF)
                .is_some_and(|p| p.dist_sq(old_pos) <= max_drift_sq)
        {
            let _ = safe_write_bytes(ph_body + PHINST_BODY_POS_OFF, &unpacked);
        }
    }
    if base != 0 {
        if let Some(comp) =
            resolve_entity_ecs_component(base, ecs_id, ECS_MGR_DIRTY_SLOT_OFF, ECS_DIRTY_FLAG_OFF + 1)
        {
            let _ = write_u8(comp + ECS_DIRTY_FLAG_OFF, 1);
        }
        if read_u8(ped + ENTITY_OVERRIDE_FLAGS_OFF)
            .is_some_and(|f| (f & ENTITY_OVERRIDE_FLAG_MASK) != 0)
            && let Some(comp) = resolve_entity_ecs_component(
                base,
                ecs_id,
                ECS_MGR_OVERRIDE_SLOT_OFF,
                ECS_OVERRIDE_GUARD_OFF + 1,
            )
            && read_u8(comp + ECS_OVERRIDE_GUARD_OFF) == Some(0)
            && read_unpacked_vec3(comp + ECS_OVERRIDE_POS_OFF)
                .is_some_and(|p| p.dist_sq(old_pos) <= max_drift_sq)
        {
            let _ = safe_write_bytes(comp + ECS_OVERRIDE_POS_OFF, &unpacked);
        }
        if let Some(comp_32) = resolve_ped_ecs_component(base, ecs_id, COMP_PED_DIRTY_ID)
            && is_valid_user_range(comp_32, COMP_PED_DIRTY_OFF + 1)
            && let Some(flags) = read_u8(comp_32 + COMP_PED_DIRTY_OFF)
        {
            let _ = write_u8(comp_32 + COMP_PED_DIRTY_OFF, flags | 0x02);
        }
    }
    true
}
// ============================================================================

// ============================================================================
// Layer 2 built-in memory scanner & per-frame freezer

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScanKind {
    Int32,
    Float,
}

impl ScanKind {
    fn label(self) -> &'static str {
        match self {
            ScanKind::Int32 => "整数 INT32",
            ScanKind::Float => "浮点 FLOAT",
        }
    }

    fn toggle(self) -> Self {
        match self {
            ScanKind::Int32 => ScanKind::Float,
            ScanKind::Float => ScanKind::Int32,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ScanValue {
    Int32(i32),
    Float(f32),
}

impl ScanValue {
    pub(crate) fn kind(self) -> ScanKind {
        match self {
            ScanValue::Int32(_) => ScanKind::Int32,
            ScanValue::Float(_) => ScanKind::Float,
        }
    }

    pub(crate) fn to_bytes(self) -> [u8; 4] {
        match self {
            ScanValue::Int32(v) => v.to_le_bytes(),
            ScanValue::Float(v) => v.to_le_bytes(),
        }
    }

    pub(crate) fn from_bytes(kind: ScanKind, bytes: [u8; 4]) -> Self {
        match kind {
            ScanKind::Int32 => ScanValue::Int32(i32::from_le_bytes(bytes)),
            ScanKind::Float => ScanValue::Float(f32::from_le_bytes(bytes)),
        }
    }

    pub(crate) fn matches_bytes(self, bytes: [u8; 4]) -> bool {
        match self {
            ScanValue::Int32(target) => i32::from_le_bytes(bytes) == target,
            ScanValue::Float(target) => {
                let got = f32::from_le_bytes(bytes);
                got.is_finite() && (got - target).abs() <= FLOAT_EPSILON
            }
        }
    }

    pub(crate) fn parse(kind: ScanKind, s: &str) -> Option<Self> {
        let t = s.trim();
        if t.is_empty() || t == "-" || t == "." || t == "-." {
            return None;
        }
        match kind {
            ScanKind::Int32 => t.parse::<i32>().ok().map(ScanValue::Int32),
            ScanKind::Float => t
                .parse::<f32>()
                .ok()
                .filter(|v| v.is_finite())
                .map(ScanValue::Float),
        }
    }

    pub(crate) fn add_delta(self, int_delta: i32, float_delta: f32) -> Self {
        match self {
            ScanValue::Int32(v) => ScanValue::Int32(v.saturating_add(int_delta)),
            ScanValue::Float(v) => ScanValue::Float(v + float_delta),
        }
    }

    pub(crate) fn format_short(self) -> String {
        match self {
            ScanValue::Int32(v) => format!("{v}"),
            ScanValue::Float(v) => format!("{v:.2}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HitAction {
    SetTarget,
    Add10k,
    Add100k,
    ToggleFreeze,
}

impl HitAction {
    const ALL: [HitAction; 4] = [
        HitAction::SetTarget,
        HitAction::Add10k,
        HitAction::Add100k,
        HitAction::ToggleFreeze,
    ];

    fn label(self) -> &'static str {
        match self {
            HitAction::SetTarget => "设为目标值",
            HitAction::Add10k => "+10000",
            HitAction::Add100k => "+100000",
            HitAction::ToggleFreeze => "切换冻结",
        }
    }

    fn step(self, dir: isize) -> Self {
        let i = Self::ALL.iter().position(|a| *a == self).unwrap_or(0) as isize;
        Self::ALL[(i + dir).rem_euclid(Self::ALL.len() as isize) as usize]
    }
}

/// Identifies a live world/player lifetime (`image_base` + local `CPed*` + `ecs_id`).
/// Whenever the player enters a loading screen, respawns, or switches characters, this token
/// changes (or becomes `None`), immediately invalidating all scanner hits and freezes so
/// writes can never outlive the original game object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScannerContext {
    pub(crate) image_base: usize,
    pub(crate) ped: usize,
    pub(crate) ecs_id: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScanHit {
    pub(crate) addr: usize,
    pub(crate) alloc_base: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FrozenEntry {
    pub(crate) addr: usize,
    pub(crate) alloc_base: usize,
    pub(crate) value: ScanValue,
    pub(crate) ctx: ScannerContext,
}

/// Scans a contiguous byte buffer at 4-byte alignment for `target`, returning matching
/// virtual addresses (`base_addr + offset`), capped at `max_hits`. Pure, for testing and
/// background chunk scanning.
pub(crate) fn scan_buffer_new(
    buf: &[u8],
    base_addr: usize,
    target: ScanValue,
    max_hits: usize,
    out: &mut Vec<usize>,
) {
    let limit = buf.len() & !3usize;
    let mut off = 0usize;
    while off + 4 <= limit && out.len() < max_hits {
        let b = [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]];
        if target.matches_bytes(b) {
            out.push(base_addr + off);
        }
        off += 4;
    }
}

/// Filters `candidates` against a contiguous byte buffer rooted at `base_addr`.
#[cfg(test)]
pub(crate) fn scan_buffer_next(
    buf: &[u8],
    base_addr: usize,
    candidates: &[usize],
    target: ScanValue,
) -> Vec<usize> {
    candidates
        .iter()
        .copied()
        .filter(|&addr| {
            let Some(off) = addr.checked_sub(base_addr) else {
                return false;
            };
            if off + 4 > buf.len() {
                return false;
            }
            target.matches_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
        })
        .collect()
}

struct ScanShared {
    candidates: Vec<ScanHit>,
    kind: ScanKind,
    epoch: u64,
    ctx: Option<ScannerContext>,
    status: String,
    scanned_mb: u32,
    truncated: bool,
    completed: bool,
}

impl Default for ScanShared {
    fn default() -> Self {
        Self {
            candidates: Vec::new(),
            kind: ScanKind::Int32,
            epoch: 0,
            ctx: None,
            status: "空闲".to_owned(),
            scanned_mb: 0,
            truncated: false,
            completed: false,
        }
    }
}

/// Scans committed `MEM_PRIVATE` RW regions of the current process on a background thread.
fn run_process_new_scan(
    target: ScanValue,
    epoch: u64,
    ctx: Option<ScannerContext>,
    cancel: Arc<AtomicBool>,
    progress_mb: Arc<AtomicU32>,
    running: Arc<AtomicBool>,
    shared: Arc<Mutex<ScanShared>>,
    exclude_ranges: Vec<(usize, usize)>,
) {
    let mut hits: Vec<ScanHit> = Vec::new();
    let mut region_addrs: Vec<usize> = Vec::new();
    let mut chunk = vec![0u8; SCAN_CHUNK_BYTES];
    let chunk_lo = chunk.as_ptr() as usize;
    let chunk_hi = chunk_lo + chunk.len();

    let mut addr = USER_ADDR_MIN;
    let mut total_scanned: usize = 0;
    let mut truncated = false;

    while addr < USER_ADDR_MAX && !cancel.load(Ordering::Relaxed) {
        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: querying our own process address space.
        let queried = unsafe {
            VirtualQuery(
                addr as *const c_void,
                &mut mbi,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if queried == 0 || mbi.RegionSize == 0 {
            break;
        }
        let region_base = mbi.BaseAddress as usize;
        let region_end = region_base.saturating_add(mbi.RegionSize);
        if region_end <= addr {
            break;
        }
        addr = region_end;

        let alloc_base = mbi.AllocationBase as usize;
        let scannable = mbi.State == MEM_COMMIT
            && mbi.Type == MEM_PRIVATE
            && is_writable_protect(mbi.Protect)
            && alloc_base != 0
            && mbi.RegionSize <= MAX_REGION_BYTES;
        if !scannable {
            continue;
        }

        let mut off = 0usize;
        while off < mbi.RegionSize && !cancel.load(Ordering::Relaxed) {
            if total_scanned >= MAX_SCAN_BYTES || hits.len() >= MAX_CANDIDATES {
                truncated = true;
                break;
            }
            let cur = region_base + off;
            let to_read = (mbi.RegionSize - off)
                .min(SCAN_CHUNK_BYTES)
                .min(MAX_SCAN_BYTES - total_scanned);
            let cur_end = cur + to_read;
            let overlaps_self = (cur < chunk_hi && cur_end > chunk_lo)
                || exclude_ranges.iter().any(|&(lo, hi)| cur < hi && cur_end > lo);
            if !overlaps_self {
                let mut got = 0usize;
                // SAFETY: `ReadProcessMemory` safely handles transient unmap/guard races.
                let ok = unsafe {
                    ReadProcessMemory(
                        GetCurrentProcess(),
                        cur as *const c_void,
                        chunk.as_mut_ptr().cast(),
                        to_read,
                        &mut got,
                    )
                };
                if ok != 0 && got >= 4 {
                    let room = MAX_CANDIDATES.saturating_sub(hits.len());
                    region_addrs.clear();
                    scan_buffer_new(&chunk[..got], cur, target, room, &mut region_addrs);
                    hits.extend(
                        region_addrs
                            .drain(..)
                            .map(|hit_addr| ScanHit { addr: hit_addr, alloc_base }),
                    );
                }
            }
            off += to_read;
            total_scanned += to_read;
            progress_mb.store((total_scanned >> 20) as u32, Ordering::Relaxed);
            if (total_scanned & 0x00ff_ffff) == 0 {
                std::thread::yield_now();
            }
        }
        if truncated {
            break;
        }
    }

    let cancelled = cancel.load(Ordering::Relaxed);
    let mb = (total_scanned >> 20) as u32;
    let status = if cancelled {
        format!("已取消 (命中 {} 条, {mb} MB)", hits.len())
    } else if truncated {
        format!("已截断: 命中 {} 条 ({mb} MB)", hits.len())
    } else {
        format!("完成: 命中 {} 条 ({mb} MB)", hits.len())
    };
    if !cancelled && let Ok(mut s) = shared.lock() {
        s.candidates = hits;
        s.kind = target.kind();
        s.epoch = epoch;
        s.ctx = ctx;
        s.scanned_mb = mb;
        s.truncated = truncated;
        s.status = status;
        s.completed = true;
    }
    running.store(false, Ordering::Release);
}

fn run_process_next_scan(
    prev: Vec<ScanHit>,
    target: ScanValue,
    epoch: u64,
    ctx: Option<ScannerContext>,
    cancel: Arc<AtomicBool>,
    running: Arc<AtomicBool>,
    shared: Arc<Mutex<ScanShared>>,
) {
    let mut hits = Vec::new();
    for (i, hit) in prev.into_iter().enumerate() {
        if (i & 0x3ff) == 0 && cancel.load(Ordering::Relaxed) {
            break;
        }
        let mut bytes = [0u8; 4];
        if query_private_rw_alloc_base(hit.addr, 4) == Some(hit.alloc_base)
            && safe_read_bytes(hit.addr, &mut bytes)
            && target.matches_bytes(bytes)
        {
            hits.push(hit);
        }
    }
    let cancelled = cancel.load(Ordering::Relaxed);
    let status = if cancelled {
        format!("筛选已取消 (命中 {} 条)", hits.len())
    } else {
        format!("筛选完成: 命中 {} 条", hits.len())
    };
    if !cancelled && let Ok(mut s) = shared.lock() {
        s.candidates = hits;
        s.kind = target.kind();
        s.epoch = epoch;
        s.ctx = ctx;
        s.truncated = false;
        s.status = status;
        s.completed = true;
    }
    running.store(false, Ordering::Release);
}

// ============================================================================
// Overlay open/close state (keyboard events dispatched via `menu.rs` single queue)
// ============================================================================

static TRAINER_OPEN: AtomicBool = AtomicBool::new(false);

pub fn is_open() -> bool {
    TRAINER_OPEN.load(Ordering::Relaxed)
}

/// Called when `F10` opens so `F10` and `F6` remain mutually exclusive
/// and any in-flight F6 scan is cancelled immediately.
pub fn close_for_menu() {
    TRAINER_OPEN.store(false, Ordering::Relaxed);
    if let Ok(mut t) = global().lock() {
        t.on_close();
    }
}

/// Extra trainer keys watched alongside navigation keys in `gameinput.rs`.
pub const EXTRA_WATCHED_KEYS: [u16; 28] = [
    VK_F6,
    VK_TAB,
    VK_BACK,
    VK_DELETE,
    VK_OEM_PERIOD,
    VK_DECIMAL,
    VK_OEM_MINUS,
    VK_SUBTRACT,
    b'0' as u16,
    b'1' as u16,
    b'2' as u16,
    b'3' as u16,
    b'4' as u16,
    b'5' as u16,
    b'6' as u16,
    b'7' as u16,
    b'8' as u16,
    b'9' as u16,
    VK_NUMPAD0,
    VK_NUMPAD0 + 1,
    VK_NUMPAD0 + 2,
    VK_NUMPAD0 + 3,
    VK_NUMPAD0 + 4,
    VK_NUMPAD0 + 5,
    VK_NUMPAD0 + 6,
    VK_NUMPAD0 + 7,
    VK_NUMPAD0 + 8,
    VK_NUMPAD9,
];

// ============================================================================
// Modern dark-blue F10-matched palette & HD 8-bit antialiased D3D12 renderer
// ============================================================================

const PAL_BG: [u8; 3] = [12, 17, 28]; // #0C111C deep slate-navy panel background
const PAL_BORDER: [u8; 3] = [43, 66, 99]; // #2B4263 crisp thin outer frame
const PAL_HEADER_BG: [u8; 3] = [17, 26, 43]; // #111A2B elevated header / footer band
const PAL_RULE: [u8; 3] = [38, 54, 80]; // #263650 subtle horizontal divider
const PAL_TAB_ACTIVE_BG: [u8; 3] = [22, 60, 110]; // #163C6E active tab pill
const PAL_TAB_ACTIVE_FG: [u8; 3] = [242, 247, 255]; // #F2F7FF bright tab label
const PAL_TAB_INACTIVE_FG: [u8; 3] = [143, 163, 191]; // #8FA3BF muted inactive tab
const PAL_SEL_BG: [u8; 3] = [18, 59, 112]; // #123B70 selected row highlight band
const PAL_SEL_ACCENT: [u8; 3] = [56, 189, 248]; // #38BDF8 left accent bar & cursor
const PAL_SECTION: [u8; 3] = [96, 184, 255]; // #60B8FF section header sky-blue
const PAL_TEXT: [u8; 3] = [226, 232, 240]; // #E2E8F0 soft legible body white
const PAL_MUTED: [u8; 3] = [148, 163, 184]; // #94A3B8 secondary guide & hint text
const PAL_ON: [u8; 3] = [74, 222, 128]; // #4ADE80 emerald active toggle [开]
const PAL_OFF: [u8; 3] = [107, 124, 147]; // #6B7C93 quiet slate toggle [关]
const PAL_VALUE: [u8; 3] = [56, 189, 248]; // #38BDF8 cyan value / selector < ... >
const PAL_ACTION: [u8; 3] = [245, 158, 11]; // #F59E0B warm amber action buttons [...]
const PAL_NOTE: [u8; 3] = [125, 211, 252]; // #7DD3FC crisp feedback status note
const PAL_WARN: [u8; 3] = [248, 113, 113]; // #F87171 coral warning / unverified / fail

pub(crate) const fn box_size(scale: u32) -> (u32, u32) {
    (
        (COLUMNS * HALF_W + 2 * RIM) * scale,
        (LINES * LINE_H + 2 * RIM) * scale,
    )
}

#[inline]
fn blend_srgb(bg: [u8; 3], fg: [u8; 3], alpha: u8) -> [u8; 3] {
    if alpha == 0 {
        return bg;
    }
    if alpha == 255 {
        return fg;
    }
    let a = u32::from(alpha);
    let inv = 255 - a;
    [
        ((u32::from(bg[0]) * inv + u32::from(fg[0]) * a + 127) / 255) as u8,
        ((u32::from(bg[1]) * inv + u32::from(fg[1]) * a + 127) / 255) as u8,
        ((u32::from(bg[2]) * inv + u32::from(fg[2]) * a + 127) / 255) as u8,
    ]
}

fn fill_rect(
    canvas: &mut [[u8; 3]],
    width: u32,
    height: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    color: [u8; 3],
) {
    let x0 = x0.min(width);
    let x1 = x1.min(width);
    let y0 = y0.min(height);
    let y1 = y1.min(height);
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    for y in y0..y1 {
        let row = (y * width) as usize;
        canvas[row + x0 as usize..row + x1 as usize].fill(color);
    }
}

/// Computes per-character semantic foreground colours for a single rendered F6 line,
/// matching the F10 dark-slate aesthetic (section headings, `[开]`/`[关]` badges,
/// `< ... >` selectors, `[...]` action buttons, warnings, and muted guides).
fn line_char_colours(li: usize, line: &str) -> Vec<[u8; 3]> {
    let chars: Vec<char> = line.chars().collect();
    let n = chars.len();
    if n == 0 {
        return Vec::new();
    }

    // Header bar (L00)
    if li == 0 {
        let mut cols = vec![PAL_TEXT; n];
        if let Some(end_b) = chars.iter().position(|&c| c == ']') {
            for c in &mut cols[..=end_b] {
                *c = PAL_SEL_ACCENT;
            }
        }
        // Highlight status badges (`正常`/`就绪`/`10/10` -> green, `未加载`/`未就绪`/`断开` -> warn/amber)
        let mut i = 0usize;
        while i < n {
            if chars[i] == ':' && i + 1 < n {
                let start = i + 1;
                let mut end = start;
                while end < n && chars[end] != ' ' {
                    end += 1;
                }
                let tok: String = chars[start..end].iter().collect();
                let badge = if tok.contains("正常") || tok.contains("就绪") || tok == "10/10" {
                    PAL_ON
                } else if tok.contains("未") || tok.contains("断") || tok.contains("禁") || tok.contains("0/") {
                    PAL_WARN
                } else {
                    PAL_VALUE
                };
                for c in &mut cols[start..end] {
                    *c = badge;
                }
                i = end;
            } else {
                i += 1;
            }
        }
        return cols;
    }

    // Tab bar (L02): active `[...]` bright white, others soft grey, cursor `>` cyan
    if li == 2 {
        let mut cols = vec![PAL_TAB_INACTIVE_FG; n];
        if chars[0] == '>' {
            cols[0] = PAL_SEL_ACCENT;
        }
        if let (Some(l), Some(r)) = (
            chars.iter().position(|&c| c == '['),
            chars.iter().position(|&c| c == ']'),
        ) && l < r
        {
            for c in &mut cols[l..=r] {
                *c = PAL_TAB_ACTIVE_FG;
            }
        }
        return cols;
    }

    // Bottom feedback note (L26)
    if li == (LINES as usize - 2) {
        let warn = line.contains("失败") || line.contains("未通过") || line.contains("禁止") || line.contains("不可用");
        return vec![if warn { PAL_WARN } else { PAL_NOTE }; n];
    }

    // Bottom shortcut footer (L27)
    if li == (LINES as usize - 1) {
        return vec![PAL_MUTED; n];
    }

    let trimmed = line.trim_start();
    // Section headings (e.g. `[基础修改 ...]`, `[犯罪侧写] ...`, `[本页说明]`)
    if trimmed.starts_with('[') && !line.starts_with('>') {
        let mut cols = vec![PAL_SECTION; n];
        if line.contains("未校验") || line.contains("禁止") {
            cols.fill(PAL_WARN);
        }
        return cols;
    }

    // Indented usage / tip lines (non-selectable muted guidance)
    let is_guide = line.starts_with("  ")
        && (trimmed.starts_with("1.")
            || trimmed.starts_with("2.")
            || trimmed.starts_with("3.")
            || trimmed.starts_with("4.")
            || trimmed.starts_with("提示:")
            || trimmed.starts_with("四档")
            || trimmed.starts_with("属性#")
            || trimmed.starts_with('('));
    if is_guide {
        return vec![PAL_MUTED; n];
    }

    let mut cols = vec![PAL_TEXT; n];
    if chars[0] == '>' {
        cols[0] = PAL_SEL_ACCENT;
    }

    // Token-level semantic coloring for `[开]`, `[关]`, `[冻结]`, `[动作]`, `< 档位 >`, and warnings
    let mut i = 0usize;
    while i < n {
        if chars[i] == '['
            && let Some(rel_end) = chars[i + 1..].iter().position(|&c| c == ']')
        {
            let end = i + 1 + rel_end;
            let inner: String = chars[i + 1..end].iter().collect();
            let col = if inner == "开" {
                PAL_ON
            } else if inner == "关" {
                PAL_OFF
            } else if inner == "冻结" {
                PAL_VALUE
            } else {
                PAL_ACTION
            };
            for c in &mut cols[i..=end] {
                *c = col;
            }
            i = end + 1;
            continue;
        }
        if chars[i] == '<'
            && let Some(rel_end) = chars[i + 1..].iter().position(|&c| c == '>')
        {
            let end = i + 1 + rel_end;
            for c in &mut cols[i..=end] {
                *c = PAL_VALUE;
            }
            i = end + 1;
            continue;
        }
        i += 1;
    }

    // Highlight inline warning phrases (`未校验`, `不可用`, `失败`, `未就绪`)
    for kw in &["未校验", "不可用", "失败", "未就绪"] {
        let kw_chars: Vec<char> = kw.chars().collect();
        if kw_chars.len() <= n {
            for start in 0..=n - kw_chars.len() {
                if chars[start..start + kw_chars.len()] == kw_chars[..] {
                    for c in &mut cols[start..start + kw_chars.len()] {
                        *c = PAL_WARN;
                    }
                }
            }
        }
    }

    cols
}

/// Blits a single glyph onto the true-output-resolution sRGB `canvas` with 8-bit alpha
/// anti-aliasing. Uses Windows GDI (`Microsoft YaHei UI` / `Consolas`, `ANTIALIASED_QUALITY`)
/// at the real scaled pixel cell size when available and non-blank, seamlessly falling back
/// to the embedded Noto Sans CJK SC full bitmap font with smooth 2x edge softening otherwise.
fn draw_glyph_aa(
    canvas: &mut [[u8; 3]],
    width: u32,
    height: u32,
    ch: char,
    x0: u32,
    y0: u32,
    cell_w_px: u32,
    cell_h_px: u32,
    scale: u32,
    fg: [u8; 3],
) {
    if ch == ' ' || cell_w_px == 0 || cell_h_px == 0 {
        return;
    }
    let expected = (cell_w_px * cell_h_px) as usize;
    if let Some(mask) = crate::overlay::font::rasterize_unicode(ch, cell_w_px, cell_h_px, false)
        && mask.len() == expected
        && mask.iter().any(|&a| a > 0)
    {
        let x1 = (x0 + cell_w_px).min(width);
        let y1 = (y0 + cell_h_px).min(height);
        for y in y0..y1 {
            let my = (y - y0) as usize;
            let row_off = (y * width) as usize;
            let mask_off = my * cell_w_px as usize;
            for x in x0..x1 {
                let alpha = mask[mask_off + (x - x0) as usize];
                if alpha > 0 {
                    let at = row_off + x as usize;
                    canvas[at] = blend_srgb(canvas[at], fg, alpha);
                }
            }
        }
        return;
    }

    // Embedded fallback (non-Windows or stripped Wine prefix without CJK system fonts).
    let (gw, rows) = lookup(ch);
    let bit_at = |bx: isize, by: isize| -> bool {
        if bx < 0 || by < 0 || bx >= gw as isize || by >= GLYPH_H as isize {
            return false;
        }
        (rows[by as usize] >> (gw - 1 - bx as u32)) & 1 != 0
    };
    let s = scale.max(1);
    let x1 = (x0 + gw * s).min(width);
    let y1 = (y0 + GLYPH_H * s).min(height);
    for y in y0..y1 {
        let dy = y - y0;
        let gy = (dy / s) as isize;
        let sub_y = dy % s;
        let row_off = (y * width) as usize;
        for x in x0..x1 {
            let dx = x - x0;
            let gx = (dx / s) as isize;
            let sub_x = dx % s;
            let alpha: u8 = if bit_at(gx, gy) {
                255
            } else if s >= 2 {
                // Smooth diagonal corners when scaling 2x so fallback stays clean.
                let nx = if sub_x == 0 { gx - 1 } else { gx + 1 };
                let ny = if sub_y == 0 { gy - 1 } else { gy + 1 };
                if bit_at(nx, gy) && bit_at(gx, ny) { 148 } else { 0 }
            } else {
                0
            };
            if alpha > 0 {
                let at = row_off + x as usize;
                canvas[at] = blend_srgb(canvas[at], fg, alpha);
            }
        }
    }
}

/// Renders the 28-line F6 trainer panel at true output resolution `(bw, bh) = box_size(scale)`
/// with F10-matched dark semantic styling, 8-bit antialiased Chinese/ASCII text, and exact
/// SDR / HDR10 PQ / HDR FP16 pixel encoding.
pub(crate) fn painted(
    lines: &[String],
    scale: u32,
    encoder: &PixelEncoder,
    pitch: usize,
) -> Vec<u8> {
    let scale = scale.max(1);
    let (width, height) = box_size(scale);
    let bytes = encoder.pixel_bytes();
    let mut canvas = vec![PAL_BG; (width * height) as usize];

    let border = scale;
    // Crisp outer frame
    fill_rect(&mut canvas, width, height, 0, 0, width, border, PAL_BORDER);
    fill_rect(&mut canvas, width, height, 0, height - border, width, height, PAL_BORDER);
    fill_rect(&mut canvas, width, height, 0, 0, border, height, PAL_BORDER);
    fill_rect(&mut canvas, width, height, width - border, 0, width, height, PAL_BORDER);

    let rim_px = RIM * scale;
    let line_h_px = LINE_H * scale;
    let glyph_h_px = GLYPH_H * scale;
    let y_pad_px = ((LINE_H - GLYPH_H) / 2) * scale;
    let max_x_px = width - rim_px;

    // Elevated top header band (L00) and bottom status/footer band (L26..L27)
    let hdr_bottom = rim_px + line_h_px;
    fill_rect(&mut canvas, width, height, border, border, width - border, hdr_bottom, PAL_HEADER_BG);
    let footer_top = rim_px + (LINES - 2) * line_h_px;
    fill_rect(
        &mut canvas,
        width,
        height,
        border,
        footer_top,
        width - border,
        height - border,
        PAL_HEADER_BG,
    );

    for (li, line) in lines.iter().take(LINES as usize).enumerate() {
        let row_y0 = rim_px + (li as u32) * line_h_px;
        let row_y1 = row_y0 + line_h_px;

        // Render pure '-' separator lines as crisp 1px-scaled horizontal rules
        if !line.is_empty() && line.bytes().all(|b| b == b'-') {
            let mid = row_y0 + line_h_px / 2;
            fill_rect(&mut canvas, width, height, rim_px, mid, max_x_px, mid + scale, PAL_RULE);
            continue;
        }

        let is_selected = line.starts_with('>');
        if is_selected {
            let band_x0 = rim_px.saturating_sub(4 * scale).max(border);
            let band_x1 = (max_x_px + 4 * scale).min(width - border);
            fill_rect(&mut canvas, width, height, band_x0, row_y0, band_x1, row_y1, PAL_SEL_BG);
            fill_rect(
                &mut canvas,
                width,
                height,
                band_x0,
                row_y0,
                band_x0 + 3 * scale,
                row_y1,
                PAL_SEL_ACCENT,
            );
        }

        // Active tab capsule highlight on L02 (`[1基础传送]` etc.)
        if li == 2
            && let (Some(l_idx), Some(r_idx)) = (
                line.chars().position(|c| c == '['),
                line.chars().position(|c| c == ']'),
            )
            && l_idx < r_idx
        {
            let col_before: usize = line.chars().take(l_idx).map(char_cols).sum();
            let col_span: usize = line.chars().skip(l_idx).take(r_idx - l_idx + 1).map(char_cols).sum();
            let px0 = rim_px + (col_before as u32) * HALF_W * scale;
            let px1 = (px0 + (col_span as u32) * HALF_W * scale).min(max_x_px);
            let pill_x0 = px0.saturating_sub(2 * scale).max(border);
            let pill_x1 = (px1 + 2 * scale).min(width - border);
            fill_rect(
                &mut canvas,
                width,
                height,
                pill_x0,
                row_y0 + scale,
                pill_x1,
                row_y1.saturating_sub(scale),
                PAL_TAB_ACTIVE_BG,
            );
            fill_rect(
                &mut canvas,
                width,
                height,
                pill_x0,
                row_y1.saturating_sub(2 * scale),
                pill_x1,
                row_y1.saturating_sub(scale),
                PAL_SEL_ACCENT,
            );
        }

        let char_cols_rgb = line_char_colours(li, line);
        let mut cx_px = rim_px;
        let cy_px = row_y0 + y_pad_px;
        for (idx, ch) in line.chars().enumerate() {
            let cw_px = (char_cols(ch) as u32) * HALF_W * scale;
            if cx_px + cw_px > max_x_px {
                break;
            }
            let fg = char_cols_rgb.get(idx).copied().unwrap_or(PAL_TEXT);
            draw_glyph_aa(
                &mut canvas,
                width,
                height,
                ch,
                cx_px,
                cy_px,
                cw_px,
                glyph_h_px,
                scale,
                fg,
            );
            cx_px += cw_px;
        }
    }

    let mut out = vec![0u8; pitch * height as usize];
    let mut enc_cache: std::collections::HashMap<[u8; 3], [u8; 8]> =
        std::collections::HashMap::with_capacity(512);
    let mut prev_rgb = PAL_BG;
    let mut prev_enc = [0u8; 8];
    encoder.encode_rgb(prev_rgb, &mut prev_enc[..bytes]);
    enc_cache.insert(prev_rgb, prev_enc);
    for y in 0..height as usize {
        let row_src = &canvas[y * width as usize..(y + 1) * width as usize];
        let row_dst = &mut out[y * pitch..y * pitch + width as usize * bytes];
        for (x, &rgb) in row_src.iter().enumerate() {
            if rgb != prev_rgb {
                prev_rgb = rgb;
                prev_enc = *enc_cache.entry(rgb).or_insert_with(|| {
                    let mut buf = [0u8; 8];
                    encoder.encode_rgb(rgb, &mut buf[..bytes]);
                    buf
                });
            }
            row_dst[x * bytes..(x + 1) * bytes].copy_from_slice(&prev_enc[..bytes]);
        }
    }
    out
}

struct Buffers {
    format: DXGI_FORMAT,
    scale: u32,
    pitch: u32,
    uploads: Vec<(ID3D12Resource, *mut u8)>,
    card: ID3D12Resource,
    turn: usize,
    fresh: bool,
    used: bool,
    hdr: bool,
    last_lines: Vec<String>,
}

// SAFETY: D3D12 resources are free-threaded; upload writes happen only under the trainer lock.
unsafe impl Send for Buffers {}

impl Buffers {
    fn new(host: &Host, format: DXGI_FORMAT, scale: u32) -> Option<Self> {
        let (width, height) = box_size(scale);
        let pitch = (width * PixelEncoder::current(format)?.pixel_bytes() as u32).next_multiple_of(256);
        let bytes = u64::from(pitch) * u64::from(height);
        let uploads = (0..UPLOADS)
            .map(|_| host.upload_buffer(crate::hostmem::Pool::Upload, bytes))
            .collect::<Option<Vec<_>>>()?;
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut card: Option<ID3D12Resource> = None;
        // SAFETY: plain committed default buffer creation.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut card,
                )
                .ok()?;
        }
        Some(Self {
            format,
            scale,
            pitch,
            uploads,
            card: card?,
            turn: 0,
            fresh: false,
            used: false,
            hdr: false,
            last_lines: Vec::new(),
        })
    }

    fn write(&mut self, lines: &[String]) {
        let hdr = crate::hdr::hdr_active();
        if self.hdr == hdr && self.last_lines.as_slice() == lines {
            return;
        }
        let Some(encoder) = PixelEncoder::current(self.format) else { return };
        let picture = painted(lines, self.scale, &encoder, self.pitch as usize);
        self.turn = (self.turn + 1) % UPLOADS;
        // SAFETY: mapped upload buffer of exact `picture.len()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                picture.as_ptr(),
                self.uploads[self.turn].1,
                picture.len(),
            );
        }
        self.fresh = true;
        self.hdr = hdr;
        self.last_lines.clear();
        self.last_lines.extend_from_slice(lines);
    }
}

// ============================================================================
// Trainer state machine (static features + scanner + UI)
// ============================================================================

const TIME_SCALES: [f32; 6] = [0.25, 0.50, 0.75, 1.00, 1.50, 2.00];
const CLOCK_PRESETS: [(i32, i32, &str); 4] = [
    (6, 0, "黎明 06:00"),
    (12, 0, "正午 12:00"),
    (18, 30, "黄昏 18:30"),
    (0, 0, "午夜 00:00"),
];
const VEH_POWER_PRESETS: [f32; 7] = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0];
const VEH_BOOST_PRESETS: [f32; 5] = [0.0, 30.0, 45.0, 65.0, 90.0];
const AUTO_DRIVE_PRESETS: &[(AutoDriveKind, f32, &str)] = &[
    (AutoDriveKind::Off, 0.0, "关"),
    (AutoDriveKind::Wander, 16.7, "漫游60"),
    (AutoDriveKind::Wander, 25.0, "漫游90"),
    (AutoDriveKind::Wander, 36.1, "漫游130"),
    (AutoDriveKind::FixedRoute, 25.0, "性能环线"),
];
const AUTO_DRIVE_DEFAULT_IDX: usize = 2; // Stability soak cruise: 25.0 m/s (~90 km/h)
const AUTO_DRIVE_BENCH_IDX: usize = 4; // Performance A/B fixed circuit (~700-800m, ~45-70s/lap)
const AUTO_DRIVE_POST_BOARD_SECS: u64 = 3;
const AUTO_DRIVE_POST_BOARD_MIN_DIST: f32 = 1.5;
const AUTO_DRIVE_STALL_SECS: u64 = 30;
const AUTO_DRIVE_STALL_MIN_DIST: f32 = 2.5;
const AUTO_DRIVE_WP_ADVANCE_DIST: f32 = 32.0;
const AUTO_DRIVE_WP_STOP_RANGE: f32 = 8.0;
const MOVE_RATE_PRESETS: [f32; 6] = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0];
const MAX_HEALTH_PRESETS: [i32; 5] = [200, 500, 1000, 2000, 5000];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CashTargetMode {
    Auto,
    Jason,
    Lucia,
}

impl CashTargetMode {
    const ALL: [CashTargetMode; 3] = [
        CashTargetMode::Auto,
        CashTargetMode::Jason,
        CashTargetMode::Lucia,
    ];

    fn step(self, dir: isize) -> Self {
        let i = Self::ALL.iter().position(|x| *x == self).unwrap_or(0) as isize;
        Self::ALL[(i + dir).rem_euclid(Self::ALL.len() as isize) as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CashPreset {
    Add10k,
    Add100k,
    Add1m,
    SetSafe20k,
    Set999w,
}

impl CashPreset {
    const ALL: [CashPreset; 5] = [
        CashPreset::Add10k,
        CashPreset::Add100k,
        CashPreset::Add1m,
        CashPreset::SetSafe20k,
        CashPreset::Set999w,
    ];

    fn label(self) -> &'static str {
        match self {
            CashPreset::Add10k => "+1万",
            CashPreset::Add100k => "+10万",
            CashPreset::Add1m => "+100万",
            CashPreset::SetSafe20k => "设为2万(安全)",
            CashPreset::Set999w => "设为999万",
        }
    }

    fn apply(self, cur: u32) -> u32 {
        let raw = match self {
            CashPreset::Add10k => cur.saturating_add(10_000),
            CashPreset::Add100k => cur.saturating_add(100_000),
            CashPreset::Add1m => cur.saturating_add(1_000_000),
            CashPreset::SetSafe20k => CASH_SOFT_CAP,
            CashPreset::Set999w => 9_990_000,
        };
        raw.min(CASH_MAX_SAFE)
    }

    fn step(self, dir: isize) -> Self {
        let i = Self::ALL.iter().position(|x| *x == self).unwrap_or(0) as isize;
        Self::ALL[(i + dir).rem_euclid(Self::ALL.len() as isize) as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TrainerTab {
    Main,
    EconomyCombat,
    Skills,
    Scanner,
}

impl TrainerTab {
    const ALL: [TrainerTab; 4] = [
        TrainerTab::Main,
        TrainerTab::EconomyCombat,
        TrainerTab::Skills,
        TrainerTab::Scanner,
    ];

    fn step(self, dir: isize) -> Self {
        let i = Self::ALL.iter().position(|t| *t == self).unwrap_or(0) as isize;
        Self::ALL[(i + dir).rem_euclid(Self::ALL.len() as isize) as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Row {
    TabSwitch,
    // Page 1: Main & Teleport
    TimeScale,
    ClockTime,
    ClockFreeze,
    Weather,
    SnowMode,
    SnowFallRate,
    SnowDepth,
    SnowTrackMode,
    GodMode,
    InfStamina,
    MaxArmor,
    Wanted,
    TpSlot,
    TpSave,
    TpLoad,
    TpUndo,
    TpSafeLift,
    TpStep,
    TpInputX,
    TpInputY,
    TpInputZ,
    TpGo,
    // Page 2: Cash / Ammo / Vehicle
    CashTarget,
    CashPreset,
    InfAmmoClip,
    AutoRefillAmmo,
    RefillAllAmmo,
    VehCombo,
    VehMaxTune,
    VehAutoDrive,
    VehSummon,
    VehInfFuel,
    VehGod,
    VehRepair,
    VehFlip,
    VehPower,
    VehBoost,
    VehLights,
    VehSeatbelt,
    VehDoorLock,
    // Page 3: Skills / Attributes / Vitals
    SkillAccuracy,
    SkillStaminaDrain,
    SkillInfBreath,
    SkillMoveRate,
    SkillHealthRegen,
    SkillFocus,
    SkillMaxHealth,
    SkillMaxAll,
    AttrMuscle,
    AttrSelect,
    AttrApply,
    VitalsRestore,
    VitalsLock,
    CrimeProfileJason,
    CrimeProfileLucia,
    // Page 4: Memory Scanner
    ScanType,
    ScanTarget,
    ScanNew,
    ScanNext,
    ScanAction,
    ScanHit(usize),
}

pub(crate) struct Trainer {
    image: Option<(usize, usize)>,
    verified: VerifiedFeatures,
    // Static feature states (Page 1)
    time_scale_idx: usize,
    clock_preset_idx: usize,
    clock_freeze: bool,
    weather_forced: Option<u32>,
    snow_fall_idx: usize,
    snow_depth_idx: usize,
    snow_track_idx: usize,
    blizzard_saved_weather: Option<Option<u32>>,
    saved_fallen_snow: Option<SavedFallenSnow>,
    saved_snow_tracks: Option<SavedSnowTracks>,
    snow_trail: super::snow_trail::SnowTrailTracker,
    god_mode: bool,
    inf_stamina: bool,
    max_armor: bool,
    never_wanted: bool,
    wanted_mode: WantedControlMode,
    saved_max_wanted: Option<(i32, i32)>,
    last_wanted_clear: Instant,
    // Teleport & coordinates states (Page 1)
    tab: TrainerTab,
    tp_book: TeleportBook,
    tp_input_x: String,
    tp_input_y: String,
    tp_input_z: String,
    // Cash / Ammo / Vehicle states (Page 2)
    cash_target: CashTargetMode,
    cash_preset: CashPreset,
    inf_ammo_clip: bool,
    auto_refill_ammo: bool,
    veh_god: bool,
    veh_power_idx: usize,
    veh_boost_idx: usize,
    veh_lights: bool,
    veh_seatbelt: bool,
    veh_door_lock: bool,
    veh_inf_fuel: bool,
    veh_max_tune: bool,
    veh_auto_drive_idx: usize,
    veh_auto_drive_last_idx: usize,
    door_lock_track: Arc<Mutex<DoorLockTrack>>,
    auto_drive_track: Arc<Mutex<AutoDriveTrack>>,
    max_tune_track: Arc<Mutex<VehMaxTuneTrack>>,
    health_regen_track: Arc<Mutex<HealthRegenTrack>>,
    // Skills / Attributes / Vitals states (Page 3)
    skill_accuracy: bool,
    skill_stamina_drain: bool,
    skill_inf_breath: bool,
    skill_move_rate_idx: usize,
    skill_health_regen: bool,
    last_health_regen_tick: Option<Instant>,
    skill_focus: bool,
    skill_max_health_idx: usize,
    attr_selected_idx: usize,
    attr_desired_rank: i32,
    vitals_lock: bool,
    crime_jason_idx: usize,
    crime_lucia_idx: usize,
    // On-foot horizontal stride accelerator state (zero work when move_rate == 1.0x)
    last_foot_stride: Option<(usize, WorldPos, Instant, Option<(f32, f32)>)>,
    live_move_mps: f32,
    stride_boost_steps: u64,
    // Title-thread native telemetry, real feedback channel & deduplication guards
    native_snap: Arc<Mutex<NativeSnapshot>>,
    native_feedback: Arc<Mutex<Option<String>>>,
    native_poll_inflight: Arc<AtomicBool>,
    native_frame_inflight: Arc<AtomicBool>,
    last_native_poll: Instant,
    // Scanner states (Page 4)
    scan_kind: ScanKind,
    target_input: String,
    hit_action: HitAction,
    candidates: Vec<ScanHit>,
    candidates_kind: Option<ScanKind>,
    candidates_ctx: Option<ScannerContext>,
    last_scanner_ctx: Option<ScannerContext>,
    frozen: Vec<FrozenEntry>,
    scan_shared: Arc<Mutex<ScanShared>>,
    scan_running: Arc<AtomicBool>,
    scan_cancel: Arc<AtomicBool>,
    scan_progress_mb: Arc<AtomicU32>,
    scan_gen: u64,
    scan_status: String,
    #[cfg(test)]
    test_scanner_ctx: Option<Option<ScannerContext>>,
    // UI states
    at: usize,
    note: String,
    changed: bool,
    last_refresh: Instant,
    buffers: Option<Buffers>,
    failed: bool,
}

impl Trainer {
    pub(crate) fn new_headless() -> Self {
        Self {
            image: None,
            verified: VerifiedFeatures::default(),
            time_scale_idx: 3, // 1.00x
            clock_preset_idx: 1,
            clock_freeze: false,
            weather_forced: None,
            snow_fall_idx: 0,  // default Off (0.00 ms)
            snow_depth_idx: 0, // default Off (0.00 ms)
            snow_track_idx: SNOW_TRACK_DEFAULT_IDX,
            blizzard_saved_weather: None,
            saved_fallen_snow: None,
            saved_snow_tracks: None,
            snow_trail: super::snow_trail::SnowTrailTracker::default(),
            god_mode: false,
            inf_stamina: true,
            max_armor: false,
            never_wanted: false,
            wanted_mode: WantedControlMode::Stars(0),
            saved_max_wanted: None,
            last_wanted_clear: Instant::now()
                .checked_sub(Duration::from_secs(1))
                .unwrap_or_else(Instant::now),
            tab: TrainerTab::Main,
            tp_book: TeleportBook::default(),
            tp_input_x: String::new(),
            tp_input_y: String::new(),
            tp_input_z: String::new(),
            cash_target: CashTargetMode::Auto,
            cash_preset: CashPreset::Add10k,
            inf_ammo_clip: false,
            auto_refill_ammo: false,
            veh_god: false,
            veh_power_idx: 1, // 1.0x
            veh_boost_idx: 2, // 45 m/s
            veh_lights: false,
            veh_seatbelt: false,
            veh_door_lock: false,
            veh_inf_fuel: false,
            veh_max_tune: false,
            veh_auto_drive_idx: 0,
            veh_auto_drive_last_idx: AUTO_DRIVE_DEFAULT_IDX,
            door_lock_track: Arc::new(Mutex::new(DoorLockTrack::default())),
            auto_drive_track: Arc::new(Mutex::new(AutoDriveTrack::default())),
            max_tune_track: Arc::new(Mutex::new(VehMaxTuneTrack::default())),
            health_regen_track: Arc::new(Mutex::new(HealthRegenTrack::default())),
            skill_accuracy: true,
            skill_stamina_drain: false,
            skill_inf_breath: false,
            skill_move_rate_idx: 0, // 1.00x
            skill_health_regen: false,
            last_health_regen_tick: None,
            skill_focus: false,
            skill_max_health_idx: 2, // 1000 HP
            attr_selected_idx: ATTR_IDX_MUSCLE,
            attr_desired_rank: 100,
            vitals_lock: false,
            crime_jason_idx: 0,
            crime_lucia_idx: 0,
            last_foot_stride: None,
            live_move_mps: 0.0,
            stride_boost_steps: 0,
            native_snap: Arc::new(Mutex::new(NativeSnapshot::default())),
            native_feedback: Arc::new(Mutex::new(None)),
            native_poll_inflight: Arc::new(AtomicBool::new(false)),
            native_frame_inflight: Arc::new(AtomicBool::new(false)),
            last_native_poll: Instant::now()
                .checked_sub(NATIVE_POLL_EVERY)
                .unwrap_or_else(Instant::now),
            scan_kind: ScanKind::Int32,
            target_input: "407".to_owned(),
            hit_action: HitAction::SetTarget,
            candidates: Vec::new(),
            candidates_kind: None,
            candidates_ctx: None,
            last_scanner_ctx: None,
            frozen: Vec::new(),
            scan_shared: Arc::new(Mutex::new(ScanShared::default())),
            scan_running: Arc::new(AtomicBool::new(false)),
            scan_cancel: Arc::new(AtomicBool::new(false)),
            scan_progress_mb: Arc::new(AtomicU32::new(0)),
            scan_gen: 0,
            scan_status: "空闲".to_owned(),
            #[cfg(test)]
            test_scanner_ctx: None,
            at: 0,
            note: String::new(),
            changed: true,
            last_refresh: Instant::now(),
            buffers: None,
            failed: false,
        }
    }

    /// Re-verifies AOB signatures once the title image base/size is registered.
    fn ensure_verified(&mut self) {
        let current = crate::title_image();
        if current != self.image {
            self.image = current;
            self.verified = match current {
                Some((base, size)) => VerifiedFeatures::verify_image(base, size),
                None => VerifiedFeatures::default(),
            };
            self.changed = true;
        }
    }

    fn rows(&self) -> Vec<Row> {
        match self.tab {
            TrainerTab::Main => vec![
                Row::TabSwitch,
                Row::TimeScale,
                Row::ClockTime,
                Row::ClockFreeze,
                Row::Weather,
                Row::SnowMode,
                Row::SnowFallRate,
                Row::SnowDepth,
                Row::SnowTrackMode,
                Row::GodMode,
                Row::InfStamina,
                Row::MaxArmor,
                Row::Wanted,
                Row::TpSlot,
                Row::TpSave,
                Row::TpLoad,
                Row::TpUndo,
                Row::TpSafeLift,
                Row::TpStep,
                Row::TpInputX,
                Row::TpInputY,
                Row::TpInputZ,
                Row::TpGo,
            ],
            TrainerTab::EconomyCombat => vec![
                Row::TabSwitch,
                Row::CashTarget,
                Row::CashPreset,
                Row::InfAmmoClip,
                Row::AutoRefillAmmo,
                Row::RefillAllAmmo,
                Row::VehCombo,
                Row::VehMaxTune,
                Row::VehAutoDrive,
                Row::VehSummon,
                Row::VehInfFuel,
                Row::VehGod,
                Row::VehRepair,
                Row::VehFlip,
                Row::VehPower,
                Row::VehBoost,
                Row::VehLights,
                Row::VehSeatbelt,
                Row::VehDoorLock,
            ],
            TrainerTab::Skills => vec![
                Row::TabSwitch,
                Row::SkillAccuracy,
                Row::SkillStaminaDrain,
                Row::SkillInfBreath,
                Row::SkillMoveRate,
                Row::SkillHealthRegen,
                Row::SkillFocus,
                Row::SkillMaxHealth,
                Row::SkillMaxAll,
                Row::AttrMuscle,
                Row::AttrSelect,
                Row::AttrApply,
                Row::VitalsRestore,
                Row::VitalsLock,
                Row::CrimeProfileJason,
                Row::CrimeProfileLucia,
            ],
            TrainerTab::Scanner => {
                let mut r = vec![
                    Row::TabSwitch,
                    Row::ScanType,
                    Row::ScanTarget,
                    Row::ScanNew,
                    Row::ScanNext,
                    Row::ScanAction,
                ];
                let shown_hits = self.candidates.len().min(MAX_HITS_SHOWN);
                for i in 0..shown_hits {
                    r.push(Row::ScanHit(i));
                }
                r
            }
        }
    }

    fn current_row(&self) -> Row {
        let rows = self.rows();
        rows[self.at.min(rows.len() - 1)]
    }

    fn set_note(&mut self, msg: impl Into<String>) {
        self.note = sanitize_line(&msg.into(), COLUMNS as usize);
        self.changed = true;
    }

    // ---- Static feature safe accessors (strictly AOB-gated) ----

    fn apply_time_scale(&self) -> bool {
        let Some((base, _)) = self.image else { return false };
        if !self.verified.time_scale {
            return false;
        }
        let scale = TIME_SCALES[self.time_scale_idx];
        let mode = if scale > 1.0 { 1i32 } else { 0i32 };
        let ok1 = write_i32(base + RVA_TIMER_MODE, mode);
        let ok2 = write_f32(base + RVA_TIMER_CHANNEL_5, scale);
        ok1 && ok2
    }

    fn live_time_scale(&self) -> Option<f32> {
        let (base, _) = self.image?;
        if !self.verified.time_scale {
            return None;
        }
        read_f32(base + RVA_TIMER_COMBINED).filter(|v| v.is_finite() && *v >= 0.0 && *v <= 20.0)
    }

    fn live_clock(&self) -> Option<(i32, i32, bool)> {
        let (base, _) = self.image?;
        if !self.verified.clock {
            return None;
        }
        let h = read_i32(base + RVA_CLOCK_HOUR)?;
        let m = read_i32(base + RVA_CLOCK_MIN)?;
        if !(0..=23).contains(&h) || !(0..=59).contains(&m) {
            return None;
        }
        let paused = read_u8(base + RVA_CLOCK_PAUSED).unwrap_or(0) != 0;
        Some((h, m, paused))
    }

    fn write_clock_hm(&self, hour: i32, min: i32) -> bool {
        let Some((base, _)) = self.image else { return false };
        if !self.verified.clock {
            return false;
        }
        let h = hour.rem_euclid(24);
        let m = min.rem_euclid(60);
        write_i32(base + RVA_CLOCK_HOUR, h)
            && write_i32(base + RVA_CLOCK_MIN, m)
            && write_i32(base + RVA_CLOCK_SEC, 0)
            && write_i32(base + RVA_CLOCK_SUB_MS, 0)
    }

    fn apply_clock_freeze(&self) -> bool {
        let Some((base, _)) = self.image else { return false };
        if !self.verified.clock {
            return false;
        }
        write_u8(base + RVA_CLOCK_PAUSED, u8::from(self.clock_freeze))
    }

    fn live_weather(&self) -> Option<(u32, u32, i32)> {
        let (base, _) = self.image?;
        if !self.verified.weather {
            return None;
        }
        let count = read_u32(base + RVA_WEATHER_COUNT)?;
        if !(1..=WEATHER_COUNT_MAX).contains(&count) {
            return None;
        }
        let prev = read_u32(base + RVA_WEATHER_PREV)?;
        let forced = read_i32(base + RVA_WEATHER_FORCE)?;
        Some((prev, count, forced))
    }

    /// Returns `(name_hash, precip_hash, volumetric_p30_ptr)` for live `CWeatherType[idx]`
    /// from `[base + 0xab45eb8] + idx * 0x38` (AOB-gated on `AOB_WEATHER_TYPES_PTR`).
    fn live_weather_entry(&self, idx: u32) -> Option<(u32, u32, usize)> {
        let (base, _) = self.image?;
        if !self.verified.weather_types {
            return None;
        }
        let count = read_u32(base + RVA_WEATHER_COUNT)?;
        if !(1..=WEATHER_COUNT_MAX).contains(&count) || idx >= count {
            return None;
        }
        let types_ptr = read_u64(base + RVA_WEATHER_TYPES_PTR)? as usize;
        if !is_valid_user_range(types_ptr, WEATHER_TYPE_STRIDE) {
            return None;
        }
        let entry = types_ptr.checked_add((idx as usize).checked_mul(WEATHER_TYPE_STRIDE)?)?;
        let name_hash = read_u32(entry + WEATHER_TYPE_NAME_HASH_OFF)?;
        let precip_hash = read_u32(entry + WEATHER_TYPE_PRECIP_HASH_OFF).unwrap_or(0);
        let p30 = read_u64(entry + WEATHER_TYPE_VOLUMETRIC_PTR_OFF).unwrap_or(0) as usize;
        Some((name_hash, precip_hash, p30))
    }

    /// Reads the live JOAAT `name_hash` of weather type `idx`.
    fn live_weather_hash(&self, idx: u32) -> Option<u32> {
        self.live_weather_entry(idx).map(|(h, _, _)| h).filter(|&h| h != 0)
    }

    /// Reads the live volumetric category hash from `CWeatherType[idx].p30->name_hash`
    /// (`[entry + 0x30] -> +0x00`) when `p30` is a valid pointer.
    fn live_weather_category_hash(&self, idx: u32) -> Option<u32> {
        let (_, _, p30) = self.live_weather_entry(idx)?;
        if !is_valid_user_range(p30, 4) {
            return None;
        }
        read_u32(p30).filter(|&h| h != 0)
    }

    /// Returns true if weather `idx` is dry (should clear road wetness/puddles on switch).
    fn live_weather_is_dry(&self, idx: u32) -> bool {
        match self.live_weather_entry(idx) {
            Some((_, precip_hash, p30)) if is_valid_user_range(p30, 4) => {
                precip_hash == 0 || precip_hash == WEATHER_PRECIP_DRY_HASH
            }
            _ => false,
        }
    }

    /// Resolves legacy alias slots (`p30 == NULL`, e.g. `#0..#13`) through the engine's live
    /// alias table `[base + 0xab45ed8]` to their full-volumetric GTA 6 target index (`#17..#45`),
    /// matching `CWeather::FindWeatherTypeByHash` (`0x01cd5210`).
    fn resolve_effective_weather_idx(&self, idx: u32) -> u32 {
        let Some((base, _)) = self.image else { return idx };
        let Some((mut hash, _, p30)) = self.live_weather_entry(idx) else { return idx };
        if hash == 0 || is_valid_user_range(p30, 4) || !self.verified.weather_alias {
            return idx;
        }
        let Some(alias_cnt) = read_u32(base + RVA_WEATHER_ALIAS_COUNT)
            .filter(|&c| (1..=WEATHER_ALIAS_COUNT_MAX).contains(&c))
        else {
            return idx;
        };
        let Some(alias_ptr) = read_u64(base + RVA_WEATHER_ALIAS_PTR).map(|p| p as usize) else {
            return idx;
        };
        let byte_len = (alias_cnt as usize).saturating_mul(8);
        if !is_valid_user_range(alias_ptr, byte_len) {
            return idx;
        }
        let orig_hash = hash;
        for i in 0..(alias_cnt as usize) {
            let pair = alias_ptr + i * 8;
            if read_u32(pair) == Some(hash)
                && let Some(mapped) = read_u32(pair + 4)
            {
                hash = mapped;
            }
        }
        if hash == orig_hash {
            return idx;
        }
        let Some(count) = read_u32(base + RVA_WEATHER_COUNT)
            .filter(|c| (1..=WEATHER_COUNT_MAX).contains(c))
        else {
            return idx;
        };
        for cand in 0..count {
            if self.live_weather_hash(cand) == Some(hash) {
                return cand;
            }
        }
        idx
    }

    /// Builds the ordered list of selectable weather slot indices for F6 Left/Right stepping.
    ///
    /// In retail GTA 6 (`168` slots), `#0..#16` are legacy compatibility stubs with `p30 == NULL`
    /// and zeroed timecycle hashes, while `#17..#167` (`151` slots) are full volumetric GTA 6
    /// weathers. When full `p30 != NULL` slots are present, this skips broken legacy stubs and
    /// places the 26 distinct curated base presets (`高压晴..飓风`) first, followed by remaining
    /// full-effect seasonal/special variants. Falls back to `0..count` on synthetic/legacy tables.
    fn weather_selectable_indices(&self, count: u32) -> Vec<u32> {
        if !self.verified.weather_types {
            return (0..count).collect();
        }
        let mut full_slots: Vec<(u32, u32)> = Vec::new();
        for idx in 0..count {
            if let Some((hash, _, p30)) = self.live_weather_entry(idx)
                && hash != 0
                && is_valid_user_range(p30, 4)
            {
                full_slots.push((idx, hash));
            }
        }
        if full_slots.is_empty() {
            return (0..count).collect();
        }
        let mut ordered = Vec::with_capacity(full_slots.len());
        for &prio_hash in CORE_WEATHER_PRIORITY_HASHES {
            if let Some(&(idx, _)) = full_slots.iter().find(|&&(_, h)| h == prio_hash)
                && !ordered.contains(&idx)
            {
                ordered.push(idx);
            }
        }
        for &(idx, _) in &full_slots {
            if !ordered.contains(&idx) {
                ordered.push(idx);
            }
        }
        ordered
    }

    /// Returns `(1-based display pos, total selectable count)` for weather `idx`.
    fn weather_slot_position(&self, idx: u32, count: u32) -> (usize, usize) {
        let choices = self.weather_selectable_indices(count);
        if let Some(pos) = choices.iter().position(|&c| c == idx) {
            (pos + 1, choices.len())
        } else {
            ((idx + 1) as usize, count as usize)
        }
    }

    fn weather_display_label(&self, idx: u32) -> String {
        format_weather_name(idx, self.live_weather_hash(idx), self.live_weather_category_hash(idx))
    }

    fn apply_weather(&mut self) -> bool {
        self.apply_weather_with_note(false)
    }

    /// Applies `self.weather_forced` using GTA 6's real title-thread weather natives
    /// (`SET_WEATHER_TYPE` / `SET_RAIN` / `CLEAR_WEATHER_TYPE_PERSIST` / `CLEAR_OVERRIDE_WEATHER`)
    /// and AOB-verified engine `CWeather::SetWeatherNow` (`0x02371e60`) / `ClearForceWeather`
    /// (`0x02370e70`) so volumetric clouds, timecycle lighting, precipitation, wetness, and wind
    /// refresh immediately without ever clobbering alias-remapped slots back to broken legacy stubs.
    fn apply_weather_with_note(&mut self, with_note: bool) -> bool {
        let Some((base, _)) = self.image else {
            WEATHER_OVERRIDE_ACTIVE.store(false, Ordering::Release);
            return false;
        };
        if !self.verified.weather {
            WEATHER_OVERRIDE_ACTIVE.store(false, Ordering::Release);
            return false;
        }
        let Some(count) = read_u32(base + RVA_WEATHER_COUNT)
            .filter(|c| (1..=WEATHER_COUNT_MAX).contains(c))
        else {
            return false;
        };
        let target = self.weather_forced.map(|idx| self.resolve_effective_weather_idx(idx));
        if let Some(idx) = target {
            if idx >= count {
                return false;
            }
            self.weather_forced = Some(idx);
        }
        WEATHER_OVERRIDE_ACTIVE.store(target.is_some(), Ordering::Release);

        let target_hash = target.and_then(|idx| self.live_weather_hash(idx));
        let target_cat = target.and_then(|idx| self.live_weather_category_hash(idx));
        let target_precip = target.and_then(|idx| self.live_weather_entry(idx)).map(|(_, ph, _)| ph);
        let target_is_dry = target.is_some_and(|idx| self.live_weather_is_dry(idx));
        let target_rain_ovr = match target {
            Some(_) => weather_target_rain_override(
                target_hash,
                target_cat,
                target_precip,
                target_is_dry,
            ),
            None => -1.0,
        };
        let can_rain_global_ovr = self.verified.rain_global_ovr;
        let target_label = target.map(|idx| format_weather_name(idx, target_hash, target_cat));
        let target_pos = target.map(|idx| self.weather_slot_position(idx, count));
        if let (Some(idx), Some(h)) = (target, target_hash)
            && weather_hash_to_zh(h).is_none()
        {
            tracing::info!(
                idx,
                hash = format_args!("{h:#010x}"),
                cat = format_args!("{:#010x}", target_cat.unwrap_or(0)),
                "f6 trainer: unmapped live weather hash"
            );
        }

        if matches!(trainer_bridge::state(), BridgeState::Ready(_)) {
            let can_set_fn = self.verified.weather_set_fn;
            let can_clear_fn = self.verified.weather_clear_fn;
            let run = move |inv: &dyn NativeInvoker| -> String {
                let mut ret = [0u64; 4];
                match target {
                    Some(idx) => {
                        // Clear any paused state, active weather override (`0xab46418`, which
                        // wins over `force` at the end of `CWeather::Update`), or forced rain
                        // (`0xab46410 >= 0.0`) before applying the requested weather.
                        let _ = inv.invoke(native_hash::SET_WEATHER_PAUSED, &[0], &mut ret);
                        if read_i32(base + RVA_WEATHER_OVERRIDE).is_some_and(|v| v >= 0) {
                            let _ = inv.invoke(native_hash::CLEAR_OVERRIDE_WEATHER, &[], &mut ret);
                        }
                        if read_f32(base + RVA_WEATHER_RAIN_OVR).is_some_and(|v| v >= 0.0) {
                            let _ = inv.invoke(
                                native_hash::SET_RAIN,
                                &[u64::from((-1.0f32).to_bits())],
                                &mut ret,
                            );
                        }

                        let mut applied = false;
                        if let Some(h) = target_hash {
                            // `SET_WEATHER_TYPE(hash, immediate=1, persist=1, transition=0,
                            //  time=0.0, force_flag=1, clear_wetness=is_dry)` -> `0x02371e60(idx, 1)`
                            // Passing `clear_wetness=1` for dry weathers zeroes road wetness/puddles
                            // (`0xab46220`, `0xab4622c`) immediately. Accept any valid remapped
                            // `force` slot (`0..count`) instead of clobbering back to a legacy stub.
                            let ok_native = inv.invoke(
                                native_hash::SET_WEATHER_TYPE,
                                &[u64::from(h), 1, 1, 0, 0, 1, u64::from(target_is_dry)],
                                &mut ret,
                            );
                            if ok_native
                                && read_i32(base + RVA_WEATHER_FORCE)
                                    .is_some_and(|v| v >= 0 && (v as u32) < count)
                            {
                                applied = true;
                            }
                        }
                        if !applied && can_set_fn {
                            type SetWeatherNowFn = unsafe extern "system" fn(u32, u32);
                            // SAFETY: `AOB_WEATHER_SET_PROLOGUE` + `AOB_WEATHER_CNT` + `AOB_WEATHER_SET`
                            // verified exact code bytes at `base + RVA_WEATHER_SET_FN`; executes on
                            // `CHEAT_QUEUE = 4` title thread with `idx < count`.
                            let f: SetWeatherNowFn =
                                unsafe { std::mem::transmute(base + RVA_WEATHER_SET_FN) };
                            unsafe { f(idx, 1) };
                            applied = read_i32(base + RVA_WEATHER_FORCE) == Some(idx as i32);
                        }
                        if !applied {
                            applied = write_u32(base + RVA_WEATHER_PREV, idx)
                                && write_u32(base + RVA_WEATHER_NEXT, idx)
                                && write_i32(base + RVA_WEATHER_FORCE, idx as i32)
                                && write_u8(base + RVA_WEATHER_FORCE_FLAG, 1);
                        }
                        if applied && can_rain_global_ovr {
                            let _ = write_f32(base + RVA_RAIN_GLOBAL_OVR, target_rain_ovr);
                        }
                        let lbl = target_label.clone().unwrap_or_else(|| format!("编号 {idx}"));
                        let (pos, total) = target_pos.unwrap_or(((idx + 1) as usize, count as usize));
                        if applied {
                            if can_rain_global_ovr && target_rain_ovr > 0.0 {
                                format!("天气已锁定: {lbl} ({pos}/{total}) [即时降雨]")
                            } else {
                                format!("天气已锁定: {lbl} ({pos}/{total})")
                            }
                        } else {
                            format!("天气锁定失败: {lbl}")
                        }
                    }
                    None => {
                        let _ = inv.invoke(native_hash::SET_WEATHER_PAUSED, &[0], &mut ret);
                        if read_f32(base + RVA_WEATHER_RAIN_OVR).is_some_and(|v| v >= 0.0) {
                            let _ = inv.invoke(
                                native_hash::SET_RAIN,
                                &[u64::from((-1.0f32).to_bits())],
                                &mut ret,
                            );
                        }
                        if can_rain_global_ovr {
                            let _ = write_f32(base + RVA_RAIN_GLOBAL_OVR, -1.0);
                        }
                        let _ = inv.invoke(native_hash::CLEAR_WEATHER_TYPE_PERSIST, &[], &mut ret);
                        if can_clear_fn
                            && read_i32(base + RVA_WEATHER_FORCE).is_none_or(|v| v >= 0)
                        {
                            type ClearForceFn = unsafe extern "system" fn();
                            // SAFETY: `AOB_WEATHER_CLEAR_FORCE` verified exact code bytes at
                            // `base + RVA_WEATHER_CLEAR_FORCE_FN`; runs on `CHEAT_QUEUE = 4`.
                            let f: ClearForceFn =
                                unsafe { std::mem::transmute(base + RVA_WEATHER_CLEAR_FORCE_FN) };
                            unsafe { f() };
                        }
                        let _ = inv.invoke(native_hash::CLEAR_OVERRIDE_WEATHER, &[], &mut ret);
                        let _ = write_u8(base + RVA_WEATHER_FORCE_FLAG, 0);
                        "天气已恢复自动变化 (已刷新云层/循环)".to_owned()
                    }
                }
            };
            if with_note {
                return self.enqueue_native_action("正在主线程切换天气...", run);
            }
            return trainer_bridge::enqueue(Box::new(move |inv| {
                let _ = run(inv);
            }));
        }

        // Fallback when bridge is not ready (e.g. offline tests or bridge disabled).
        let ok = match target {
            Some(idx) => {
                let ok_base = write_u32(base + RVA_WEATHER_PREV, idx)
                    && write_u32(base + RVA_WEATHER_NEXT, idx)
                    && write_i32(base + RVA_WEATHER_FORCE, idx as i32)
                    && write_i32(base + RVA_WEATHER_OVERRIDE, -1)
                    && write_u8(base + RVA_WEATHER_FORCE_FLAG, 1);
                if ok_base && can_rain_global_ovr {
                    let _ = write_f32(base + RVA_RAIN_GLOBAL_OVR, target_rain_ovr);
                }
                ok_base
            }
            None => {
                if can_rain_global_ovr {
                    let _ = write_f32(base + RVA_RAIN_GLOBAL_OVR, -1.0);
                }
                write_i32(base + RVA_WEATHER_FORCE, -1)
                    && write_i32(base + RVA_WEATHER_OVERRIDE, -1)
                    && write_u8(base + RVA_WEATHER_FORCE_FLAG, 0)
            }
        };
        if with_note {
            if ok {
                match target_label {
                    Some(lbl) => self.set_note(format!("天气已锁定: {lbl} (内存回退)")),
                    None => self.set_note("天气已恢复自动变化 (内存回退)"),
                }
            } else {
                self.set_note("天气写入失败");
            }
        }
        ok
    }

    /// Restores `CSnowTracks` deformable material bytes, native snow profile `[0]` (`0x90` B),
    /// and `prof_obj + 0x44` global displacement scale back to their exact pre-activation vanilla values.
    fn restore_snow_tracks(&mut self) -> bool {
        let Some(saved) = self.saved_snow_tracks.take() else {
            return true;
        };
        let Some((base, _)) = self.image else { return false };
        if !self.verified.snow_tracks {
            return false;
        }
        let live_mgr = read_u64(base + RVA_SNOW_TRACKS_MGR).unwrap_or(0) as usize;
        if live_mgr != saved.mgr_ptr || !is_valid_user_range(live_mgr, SNOW_TRACKS_STRUCT_LEN) {
            return false;
        }
        let mut ok = true;
        for (idx, orig_b) in saved.orig_mats {
            ok &= write_u8(saved.mat_ptr + idx, orig_b);
        }
        if let Some(prof0_addr) = saved.prof0_addr
            && is_valid_user_range(prof0_addr, SNOW_TRACKS_PROF_STRIDE)
        {
            for (i, &b) in saved.orig_prof0_bytes.iter().enumerate() {
                ok &= write_u8(prof0_addr + i, b);
            }
        }
        if let Some(scale_addr) = saved.prof_obj_scale_addr
            && is_valid_user_range(scale_addr, 4)
        {
            ok &= write_f32(scale_addr, saved.orig_prof_obj_scale);
        }
        ok
    }

    /// Remaps `CSnowTracks` deformable materials (`(b & 0xf) != 0xf`) to native snow (`0xA0`)
    /// and applies the calibrated two-stage (`0x50ecc50` stamp + `0x50ed9d4` GPU vertex displacement)
    /// 3D deformation parameters matching `self.snow_depth_idx`.
    fn apply_snow_tracks(&mut self) -> bool {
        let Some((base, _)) = self.image else { return false };
        if !self.verified.snow_tracks {
            return false;
        }
        let mgr = read_u64(base + RVA_SNOW_TRACKS_MGR).unwrap_or(0) as usize;
        if !is_valid_user_range(mgr, SNOW_TRACKS_STRUCT_LEN) {
            return false;
        }
        let mat_ptr = read_u64(mgr + SNOW_TRACKS_MAT_PTR).unwrap_or(0) as usize;
        let mat_cnt = read_u16(mgr + SNOW_TRACKS_MAT_CNT).unwrap_or(0) as usize;
        if mat_cnt == 0 || mat_cnt > 2048 || !is_valid_user_range(mat_ptr, mat_cnt) {
            return false;
        }
        let prof_obj = read_u64(mgr + SNOW_TRACKS_PROF_OBJ).unwrap_or(0) as usize;
        let (prof0_addr, prof_obj_scale_addr) = if is_valid_user_range(prof_obj, 0x48) {
            let prof_arr = read_u64(prof_obj).unwrap_or(0) as usize;
            let prof_cnt = read_u16(prof_obj + 0x8).unwrap_or(0) as usize;
            let p0 = (prof_cnt > 0 && is_valid_user_range(prof_arr, SNOW_TRACKS_PROF_STRIDE))
                .then_some(prof_arr);
            (p0, Some(prof_obj + 0x44))
        } else {
            (None, None)
        };

        if self.saved_snow_tracks.as_ref().is_none_or(|s| s.mgr_ptr != mgr || s.mat_ptr != mat_ptr)
        {
            let mut orig_mats = Vec::new();
            for i in 0..mat_cnt {
                if let Some(b) = read_u8(mat_ptr + i)
                    && (b & 0x0f) != 0x0f
                {
                    orig_mats.push((i, b));
                }
            }
            let mut orig_prof0_bytes = [0u8; SNOW_TRACKS_PROF_STRIDE];
            if let Some(p0) = prof0_addr {
                for (i, slot) in orig_prof0_bytes.iter_mut().enumerate() {
                    *slot = read_u8(p0 + i).unwrap_or(0);
                }
            }
            let orig_prof_obj_scale = prof_obj_scale_addr.and_then(read_f32).unwrap_or(2.10);
            self.saved_snow_tracks = Some(SavedSnowTracks {
                mgr_ptr: mgr,
                mat_ptr,
                orig_mats,
                prof0_addr,
                orig_prof0_bytes,
                prof_obj_scale_addr,
                orig_prof_obj_scale,
            });
        }

        let tier = SNOW_3D_DEFORM_PRESETS[self.snow_depth_idx.min(SNOW_3D_DEFORM_PRESETS.len() - 1)];
        let mut ok = true;
        if let Some(saved) = &self.saved_snow_tracks {
            for &(idx, _) in &saved.orig_mats {
                ok &= write_u8(saved.mat_ptr + idx, SNOW_TRACKS_MAT_NATIVE_SNOW);
            }
            if let Some(p0) = saved.prof0_addr
                && is_valid_user_range(p0, SNOW_TRACKS_PROF_STRIDE)
            {
                // Stage 1: heightmap stamp baking depth/width (`0x50ecc50`)
                ok &= write_f32(p0 + 0x28, tier.stamp_28);
                ok &= write_f32(p0 + 0x2c, tier.stamp_2c);
                ok &= write_f32(p0 + 0x30, tier.stamp_30);
                ok &= write_f32(p0 + 0x34, tier.stamp_34);
                ok &= write_f32(p0 + 0x54, tier.stamp_54);
                ok &= write_f32(p0 + 0x60, tier.stamp_60);
                ok &= write_f32(p0 + 0x7c, tier.stamp_7c);
                ok &= write_f32(p0 + 0x80, tier.stamp_80);
                // Stage 2: live GPU `trailmapDeformData` 3D vertex displacement (`0x50ed9d4`)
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

    /// Syncs current F6 snow depth + road track + falling snow + blizzard flag to the GPU buffer.
    fn sync_snow_trail_params(&mut self) {
        let ground_on = self.snow_depth_idx > 0;
        let (_, _, shader_depth, _) = SNOW_DEPTH_PRESETS[self.snow_depth_idx];
        let (_, track_strength) = SNOW_TRACK_PRESETS[self.snow_track_idx];
        let (_, _, _, _, _, shader_fall, is_blizzard) = SNOW_FALL_PRESETS[self.snow_fall_idx];
        let blizzard = if is_blizzard { 1.0 } else { 0.0 };
        self.snow_trail.set_params(ground_on, shader_depth, track_strength, shader_fall, blizzard);
        let pos = self.live_player_world_pos().unwrap_or(WorldPos { x: 0.0, y: 0.0, z: 0.0 });
        self.snow_trail.flush_if_dirty([pos.x, pos.y, pos.z], u32::from(ground_on));
    }

    fn resolve_hurricane_weather_idx(&self) -> u32 {
        let count = self
            .image
            .and_then(|(base, _)| read_u32(base + RVA_WEATHER_COUNT))
            .filter(|c| (1..=WEATHER_COUNT_MAX).contains(c))
            .unwrap_or(HURRICANE_WEATHER_FALLBACK_IDX + 1);
        for idx in 0..count {
            if self.live_weather_entry(idx).is_some_and(|(h, _, _)| h == HURRICANE_WEATHER_HASH) {
                return idx;
            }
        }
        HURRICANE_WEATHER_FALLBACK_IDX.min(count.saturating_sub(1))
    }

    fn live_player_world_pos(&self) -> Option<WorldPos> {
        let (base, _) = self.image?;
        if !self.verified.coords {
            return None;
        }
        let (ped, ped_ecs_id) = resolve_local_ped_ecs_id(base)?;
        if let Some((veh, _)) = resolve_current_vehicle(base, ped_ecs_id) {
            read_entity_pos(veh)
        } else {
            read_entity_pos(ped)
        }
    }

    /// Restores `CFallenSnow` and `CSnowTracks` back to their exact pre-activation vanilla fields
    /// (returning deferred snow pass GPU cost to 0.00 ms). No-op when ground snow was never enabled.
    fn restore_fallen_snow(&mut self) -> bool {
        let ok_tracks = self.restore_snow_tracks();
        let Some(saved) = self.saved_fallen_snow.take() else {
            return ok_tracks;
        };
        let Some((base, _)) = self.image else { return false };
        if !self.verified.snow_ground {
            return false;
        }
        let live_mgr = read_u64(base + RVA_FALLEN_SNOW_MGR).unwrap_or(0) as usize;
        if live_mgr != saved.mgr_ptr || !is_valid_user_range(live_mgr, FALLEN_SNOW_STRUCT_LEN) {
            return false;
        }
        let ok = write_u32(live_mgr + FALLEN_SNOW_MODE, saved.mode)
            && write_u8(live_mgr + FALLEN_SNOW_ENABLED, saved.enabled)
            && write_u64(live_mgr + FALLEN_SNOW_FALLBACK_ARR, saved.fallback_arr)
            && write_f32(live_mgr + FALLEN_SNOW_RADIUS_CUR, saved.radius_cur)
            && write_u16(live_mgr + FALLEN_SNOW_SLICE_CAP_0, saved.slice_cap_0)
            && write_u16(live_mgr + FALLEN_SNOW_SLICE_CAP_1, saved.slice_cap_1)
            && write_u16(live_mgr + FALLEN_SNOW_SLICE_CAP_2, saved.slice_cap_2)
            && write_u64(live_mgr + FALLEN_SNOW_CB_2B0, saved.cb_2b0)
            && write_u8(live_mgr + FALLEN_SNOW_PASS4_FLAG, saved.pass4_flag)
            && write_u8(live_mgr + FALLEN_SNOW_TEMP_BYPASS, saved.temp_bypass)
            && write_u8(live_mgr + FALLEN_SNOW_DEBUG_WHITE, saved.debug_white);
        ok && ok_tracks
    }

    /// Applies the current `(snow_fall_idx, snow_depth_idx, snow_track_idx)` combination:
    /// - `snow_fall_idx`: `0 = off`, `1..=3` (`小/中/大雪`, pure white `snow_ovr <= 1.0`),
    ///   `4 = 暴风雪` (auto-locks native Hurricane `#45` wind/trees/fog + 100% rain->snow conversion!).
    /// - `snow_depth_idx`: `0 = vanilla restore (0.00 ms)`, `1..=4` (`5/12/22/50cm`) ground snow
    ///   (`CFallenSnow` Pass 4 + 37cm shin/tire burial + `CSnowTracks` 3D deformation + GPU POM trenches).
    fn apply_snow_mode(&mut self, with_note: bool) -> bool {
        let Some((base, _)) = self.image else { return false };
        if !self.verified.snow_falling {
            if with_note {
                self.set_note("降雪组合未通过校验: 已禁止写入");
            }
            return false;
        }
        let (_, _, target_rain_ovr, target_emit, target_snow_ovr, _shader_fall, is_blizzard) =
            SNOW_FALL_PRESETS[self.snow_fall_idx];

        // Engage or cleanly release Hurricane weather backing when entering/leaving Blizzard mode.
        if is_blizzard {
            if self.blizzard_saved_weather.is_none() {
                self.blizzard_saved_weather = Some(self.weather_forced);
            }
            let hurr_idx = self.resolve_hurricane_weather_idx();
            if self.weather_forced != Some(hurr_idx) && self.verified.weather {
                self.weather_forced = Some(hurr_idx);
                let _ = self.apply_weather_with_note(false);
            }
            // Force native rain=0.0 & clear wetness immediately so Hurricane keeps wind/trees/fog with dry snow!
            if matches!(trainer_bridge::state(), BridgeState::Ready(_)) {
                let _ = trainer_bridge::enqueue(Box::new(move |inv: &dyn NativeInvoker| {
                    let mut ret = [0u64; 4];
                    let _ = inv.invoke(native_hash::SET_RAIN, &[u64::from(0.0f32.to_bits())], &mut ret);
                }));
            }
            if self.verified.weather {
                let _ = write_f32(base + RVA_WEATHER_RAIN_OVR, 0.0);
                let _ = write_f32(base + 0x0ab4_6220, 0.0);
                let _ = write_f32(base + 0x0ab4_622c, 0.0);
            }
        } else if let Some(prev_weather) = self.blizzard_saved_weather.take() {
            if self.verified.weather {
                let _ = write_f32(base + RVA_WEATHER_RAIN_OVR, -1.0);
                self.weather_forced = prev_weather;
                let _ = self.apply_weather_with_note(false);
            }
        }

        // Write `RVA_RAIN_GLOBAL_OVR` (drives total precipitation rate) + `RVA_SNOW_EMITTER_OVR`
        // (`>= 1.05` so engine `rain_remaining = clamp(rain - rain*emit, 0, 1) == 0.0`!) +
        // `RVA_SNOW_OVR` (`<= 1.0` so snow particles stay bright pure white!).
        if self.verified.rain_global_ovr {
            if self.snow_fall_idx > 0 {
                let _ = write_f32(base + RVA_RAIN_GLOBAL_OVR, target_rain_ovr);
            } else {
                let restore_rain = self
                    .weather_forced
                    .map(|idx| {
                        weather_target_rain_override(
                            self.live_weather_hash(idx),
                            self.live_weather_category_hash(idx),
                            self.live_weather_entry(idx).map(|(_, ph, _)| ph),
                            self.live_weather_is_dry(idx),
                        )
                    })
                    .unwrap_or(-1.0);
                let _ = write_f32(base + RVA_RAIN_GLOBAL_OVR, restore_rain);
            }
        }
        let ok_fall = write_f32(base + RVA_SNOW_EMITTER_OVR, target_emit)
            && write_f32(base + RVA_SNOW_OVR, target_snow_ovr);

        if self.snow_depth_idx == 0 {
            let _ = self.restore_fallen_snow();
            self.sync_snow_trail_params();
            if with_note {
                let lbl = snow_combo_label(self.snow_fall_idx, self.snow_depth_idx);
                self.set_note(if self.snow_fall_idx == 0 {
                    if ok_fall {
                        "降雪已全关 (原版状态, 零性能开销)".to_owned()
                    } else {
                        "降雪关闭写入失败".to_owned()
                    }
                } else if ok_fall {
                    format!("降雪组合: {lbl} (无地面覆雪)")
                } else {
                    "飘雪写入失败".to_owned()
                });
            }
            return ok_fall;
        }

        if !self.verified.snow_ground {
            self.sync_snow_trail_params();
            if with_note {
                self.set_note("地面积雪未通过校验 (已跳过地面覆雪)");
            }
            return ok_fall;
        }
        let mgr = read_u64(base + RVA_FALLEN_SNOW_MGR).unwrap_or(0) as usize;
        let white_arr = read_u64(base + RVA_WHITE_TEX2DARRAY).unwrap_or(0);
        if !is_valid_user_range(mgr, FALLEN_SNOW_STRUCT_LEN)
            || !is_valid_user_range(white_arr as usize, 0x70)
        {
            self.sync_snow_trail_params();
            if with_note {
                self.set_note("降雪组合: 积雪待命 (等待世界加载)");
            }
            return ok_fall;
        }
        // Snapshot vanilla fields once per `CFallenSnow` instance before modifying.
        if self.saved_fallen_snow.is_none_or(|s| s.mgr_ptr != mgr) {
            let saved = SavedFallenSnow {
                mgr_ptr: mgr,
                slice_cap_0: read_u16(mgr + FALLEN_SNOW_SLICE_CAP_0).unwrap_or(4),
                slice_cap_1: read_u16(mgr + FALLEN_SNOW_SLICE_CAP_1).unwrap_or(4),
                slice_cap_2: read_u16(mgr + FALLEN_SNOW_SLICE_CAP_2).unwrap_or(4),
                radius_cur: read_f32(mgr + FALLEN_SNOW_RADIUS_CUR).unwrap_or(210.0),
                fallback_arr: read_u64(mgr + FALLEN_SNOW_FALLBACK_ARR).unwrap_or(0),
                mode: read_u32(mgr + FALLEN_SNOW_MODE).unwrap_or(0),
                enabled: read_u8(mgr + FALLEN_SNOW_ENABLED).unwrap_or(1),
                cb_2b0: read_u64(mgr + FALLEN_SNOW_CB_2B0).unwrap_or(0),
                pass4_flag: read_u8(mgr + FALLEN_SNOW_PASS4_FLAG).unwrap_or(0),
                temp_bypass: read_u8(mgr + FALLEN_SNOW_TEMP_BYPASS).unwrap_or(0),
                debug_white: read_u8(mgr + FALLEN_SNOW_DEBUG_WHITE).unwrap_or(0),
            };
            self.saved_fallen_snow = Some(saved);
        }
        let cb_2a8 = read_u64(mgr + FALLEN_SNOW_CB_2A8).unwrap_or(0);
        let ok_cb = if is_valid_user_range(cb_2a8 as usize, 0x30) {
            write_u64(mgr + FALLEN_SNOW_CB_2B0, cb_2a8)
        } else {
            true
        };
        let ok_ground = write_u64(mgr + FALLEN_SNOW_FALLBACK_ARR, white_arr)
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
        let _ = self.apply_snow_tracks();
        self.sync_snow_trail_params();
        if with_note {
            let lbl = snow_combo_label(self.snow_fall_idx, self.snow_depth_idx);
            let depth_lbl = SNOW_DEPTH_PRESETS[self.snow_depth_idx].0;
            self.set_note(if ok_fall && ok_ground {
                format!("降雪组合: {lbl} | {depth_lbl} (关回恢复满帧)")
            } else {
                "地面积雪写入失败".to_owned()
            });
        }
        ok_fall && ok_ground
    }

    /// Passive per-frame snow lock enforcement & road/surface trail recorder:
    /// strictly ZERO writes when both falling and ground snow are Off.
    fn tick_snow_mode(&mut self) {
        if (self.snow_fall_idx == 0 && self.snow_depth_idx == 0) || !self.verified.snow_falling {
            return;
        }
        let Some((base, _)) = self.image else { return };
        let (_, _, target_rain_ovr, target_emit, target_snow_ovr, shader_fall, is_blizzard) =
            SNOW_FALL_PRESETS[self.snow_fall_idx];
        let rain_mismatch = self.snow_fall_idx > 0
            && self.verified.rain_global_ovr
            && read_f32(base + RVA_RAIN_GLOBAL_OVR).is_none_or(|v| (v - target_rain_ovr).abs() > 0.02);
        if rain_mismatch
            || read_f32(base + RVA_SNOW_EMITTER_OVR).is_none_or(|v| (v - target_emit).abs() > 0.02)
            || read_f32(base + RVA_SNOW_OVR).is_none_or(|v| (v - target_snow_ovr).abs() > 0.02)
        {
            let _ = self.apply_snow_mode(false);
            return;
        }
        // In Blizzard / active snow mode, keep rain & road wetness zeroed so snow stays matte powdery dry!
        if self.snow_fall_idx > 0 && self.verified.weather {
            let _ = write_f32(base + RVA_WEATHER_RAIN_OVR, 0.0);
            let _ = write_f32(base + 0x0ab4_6220, 0.0);
            let _ = write_f32(base + 0x0ab4_622c, 0.0);
        }
        let blizzard_f = if is_blizzard { 1.0 } else { 0.0 };
        if self.snow_depth_idx > 0 && self.verified.snow_ground {
            let mgr = read_u64(base + RVA_FALLEN_SNOW_MGR).unwrap_or(0) as usize;
            if is_valid_user_range(mgr, FALLEN_SNOW_STRUCT_LEN)
                && (read_u32(mgr + FALLEN_SNOW_MODE) != Some(3)
                    || read_u8(mgr + FALLEN_SNOW_PASS4_FLAG) != Some(1)
                    || read_u8(mgr + FALLEN_SNOW_TEMP_BYPASS) != Some(1)
                    || read_u16(mgr + FALLEN_SNOW_SLICE_CAP_0) != Some(0)
                    || read_f32(mgr + FALLEN_SNOW_RADIUS_CUR)
                        .is_none_or(|r| (r - FALLEN_SNOW_SLICE0_RADIUS).abs() > 1.0))
            {
                let _ = self.apply_snow_mode(false);
            }
            // Record player footsteps or continuous vehicle tire ruts + live immersion anchor.
            let (_, _, shader_depth, _) = SNOW_DEPTH_PRESETS[self.snow_depth_idx];
            let (_, track_strength) = SNOW_TRACK_PRESETS[self.snow_track_idx];
            self.snow_trail.set_params(true, shader_depth, track_strength, shader_fall, blizzard_f);
            if self.verified.coords {
                if let Some((ped, ped_ecs_id)) = resolve_local_ped_ecs_id(base) {
                    if let Some((veh, _)) = resolve_current_vehicle(base, ped_ecs_id) {
                        if let Some(pos) = read_entity_pos(veh) {
                            if track_strength > 0.01 {
                                self.snow_trail.record_vehicle(veh, pos.x, pos.y, pos.z);
                            }
                            self.snow_trail.flush_if_dirty([pos.x, pos.y, pos.z], 2);
                        }
                    } else if let Some(pos) = read_entity_pos(ped) {
                        if track_strength > 0.01 {
                            self.snow_trail.record_foot(ped, pos.x, pos.y, pos.z);
                        }
                        self.snow_trail.flush_if_dirty([pos.x, pos.y, pos.z], 1);
                    }
                }
            } else {
                self.snow_trail.flush_if_dirty([0.0, 0.0, 0.0], 0);
            }
        } else if self.snow_fall_idx > 0 {
            self.snow_trail.set_params(false, 0.0, 0.0, shader_fall, blizzard_f);
            self.snow_trail.flush_if_dirty([0.0, 0.0, 0.0], 0);
        }
    }

    fn live_health(&self) -> Option<(f32, f32)> {
        let (base, _) = self.image?;
        if !self.verified.health {
            return None;
        }
        let (_, ecs_id) = resolve_local_ped_ecs_id(base)?;
        let meter = resolve_health_meter(base, ecs_id)?;
        read_meter_totals(meter)
    }

    fn apply_health_full(&self) -> bool {
        let Some((base, _)) = self.image else { return false };
        if !self.verified.health {
            return false;
        }
        let Some((_, ecs_id)) = resolve_local_ped_ecs_id(base) else { return false };
        let Some(meter) = resolve_health_meter(base, ecs_id) else { return false };
        refill_meter_to_full(meter)
    }

    fn apply_max_health(&self, target_max: f32) -> bool {
        let Some((base, _)) = self.image else { return false };
        if !self.verified.health {
            return false;
        }
        let Some((_, ecs_id)) = resolve_local_ped_ecs_id(base) else { return false };
        let Some(meter) = resolve_health_meter(base, ecs_id) else { return false };
        set_meter_max_and_fill(meter, target_max)
    }

    fn live_health_recharge_mult(&self) -> Option<f32> {
        let (base, _) = self.image?;
        if !self.verified.health {
            return None;
        }
        let (_, ecs_id) = resolve_local_ped_ecs_id(base)?;
        let inner = resolve_health_inner(base, ecs_id)?;
        read_f32(inner.checked_add(HEALTH_INNER_RECHARGE_MULT_OFF)?)
            .filter(|v| v.is_finite() && (0.0..=1000.0).contains(v))
    }

    fn apply_health_regen_overrides(&self, mult: f32, max_pct: f32) -> bool {
        let Some((base, _)) = self.image else { return false };
        if !self.verified.health
            || !mult.is_finite()
            || !(0.0..=1000.0).contains(&mult)
            || !max_pct.is_finite()
            || !(-2.0..=2.0).contains(&max_pct)
        {
            return false;
        }
        let Some((_, ecs_id)) = resolve_local_ped_ecs_id(base) else { return false };
        let Some(inner) = resolve_health_inner(base, ecs_id) else { return false };
        let ok1 = write_f32(inner.wrapping_add(HEALTH_INNER_RECHARGE_MULT_OFF), mult);
        let ok2 = if self.verified.health_regen_cap {
            write_health_regen_cap_raw(inner, max_pct)
        } else {
            true
        };
        if mult > 1.5 && (ok1 || (self.verified.health_regen_cap && ok2)) {
            self.health_regen_track
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .record_raw_ecs(ecs_id);
        } else if mult <= 1.5 && ok1 && ok2 {
            self.health_regen_track
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .raw_dirty_ecs
                .retain(|id| *id != ecs_id);
        }
        ok1 && ok2
    }

    fn tick_smooth_health_regen(&self, dt_secs: f32) {
        if !dt_secs.is_finite() || dt_secs <= 0.0 || !self.verified.health {
            return;
        }
        let Some((base, _)) = self.image else { return };
        let Some((_, ecs_id)) = resolve_local_ped_ecs_id(base) else { return };
        let Some(meter) = resolve_health_meter(base, ecs_id) else { return };
        let Some((cur, max)) = read_meter_totals(meter) else { return };
        if cur > 0.5 && cur < max - 0.05 && max.is_finite() && max > 1.0 {
            // Smooth combat + out-of-combat regeneration (~25% max HP/sec, min 50 HP/sec):
            // refills 1%->100% in ~4s without resurrecting a dead ped (`cur <= 0.5`).
            let rate = (max * 0.25).max(50.0);
            let _ = heal_meter_by_delta(meter, rate * dt_secs);
        }
    }

    fn live_stamina(&self) -> Option<(f32, f32)> {
        let (base, _) = self.image?;
        if !self.verified.stamina {
            return None;
        }
        let (_, ecs_id) = resolve_local_ped_ecs_id(base)?;
        let meter = resolve_stamina_meter(base, ecs_id)?;
        read_meter_totals(meter)
    }

    fn apply_stamina_full(&self) -> bool {
        let Some((base, _)) = self.image else { return false };
        if !self.verified.stamina {
            return false;
        }
        let Some((_, ecs_id)) = resolve_local_ped_ecs_id(base) else { return false };
        let Some(meter) = resolve_stamina_meter(base, ecs_id) else { return false };
        refill_meter_to_full(meter)
    }

    fn live_armor(&self) -> Option<(f32, f32)> {
        let (base, _) = self.image?;
        if !self.verified.armor {
            return None;
        }
        let (_, ecs_id) = resolve_local_ped_ecs_id(base)?;
        let meter = resolve_armor_meter(base, ecs_id)?;
        read_meter_totals(meter)
    }

    fn apply_armor_full(&self) -> bool {
        let Some((base, _)) = self.image else { return false };
        if !self.verified.armor {
            return false;
        }
        let Some((_, ecs_id)) = resolve_local_ped_ecs_id(base) else { return false };
        let Some(meter) = resolve_armor_meter(base, ecs_id) else { return false };
        refill_meter_to_full(meter)
    }

    fn live_wanted(&self) -> Option<(i32, i32)> {
        let (base, _) = self.image?;
        if !self.verified.wanted {
            return None;
        }
        let (_, ecs_id) = resolve_local_ped_ecs_id(base)?;
        let wanted = resolve_wanted_comp(base, ecs_id)?;
        let stars = read_i32(wanted + WANTED_LEVEL_OFF)?;
        let max_stars = read_i32(base + RVA_MAX_WANTED_LEVEL)?;
        if !(0..=10).contains(&stars) || !(0..=10).contains(&max_stars) {
            return None;
        }
        Some((stars, max_stars))
    }

    fn clear_wanted_now(&self) -> bool {
        let Some((base, _)) = self.image else { return false };
        if !self.verified.wanted {
            return false;
        }
        let Some((_, ecs_id)) = resolve_local_ped_ecs_id(base) else { return false };
        let Some(wanted) = resolve_wanted_comp(base, ecs_id) else { return false };
        write_i32(wanted + WANTED_POINTS_OFF, 0)
            && write_i32(wanted + WANTED_LEVEL_OFF, 0)
            && write_i32(wanted + WANTED_PREV_LEVEL_OFF, 0)
    }

    /// Resolves the active upper bound for the wanted star selector (`1..=6`), preferring the
    /// saved pre-never-wanted limit so cycling from `永不通缉` immediately offers `1..=5` stars.
    fn effective_max_wanted(&self) -> i32 {
        self.saved_max_wanted
            .map(|(lvl, _)| lvl)
            .or_else(|| self.live_wanted().map(|(_, m)| m).filter(|&m| m > 0))
            .unwrap_or(5)
            .clamp(1, 6)
    }

    /// Restores `RVA_MAX_WANTED_LEVEL` / `RVA_MAX_WANTED_POINTS` if previously zeroed by
    /// `never_wanted` (or ensures the ceiling is at least `min_level` before raising stars).
    fn restore_max_wanted_if_needed(&mut self, min_level: i32) -> bool {
        let Some((base, _)) = self.image else { return false };
        if !self.verified.wanted {
            return true;
        }
        if let Some((lvl, pts)) = self.saved_max_wanted.take() {
            let safe_lvl = lvl.max(min_level).clamp(1, 6);
            return write_i32(base + RVA_MAX_WANTED_LEVEL, safe_lvl)
                && write_i32(base + RVA_MAX_WANTED_POINTS, pts);
        }
        if min_level > 0
            && let Some(cur_max) = read_i32(base + RVA_MAX_WANTED_LEVEL)
            && cur_max < min_level
        {
            return write_i32(base + RVA_MAX_WANTED_LEVEL, min_level.max(5).clamp(1, 6));
        }
        true
    }

    /// Invokes GTA 6's synchronous `SET_PED_WANTED_LEVEL` (`0x88C9_7E5E_37D8_2C5F`) or
    /// AOB-verified `CWanted::SetWantedLevel(ped, target, 1, 1, 1)` (`0x0236_7480`) on
    /// `CHEAT_QUEUE = 4` so police AI, dispatch, search zones, and HUD stars update cleanly
    /// for clear (`0`), raise, and lower transitions.
    fn set_wanted_level_via_engine(&mut self, target: i32, with_note: bool) -> bool {
        let Some((base, _)) = self.image else { return false };
        let clamped = target.clamp(0, 6);
        if clamped > 0 {
            self.never_wanted = false;
            let _ = self.restore_max_wanted_if_needed(clamped);
        }
        let can_native_fn = self.verified.wanted_native;
        let bridge_ready = matches!(trainer_bridge::state(), BridgeState::Ready(_));
        if bridge_ready && (can_native_fn || self.verified.wanted) {
            if clamped == 0 {
                self.last_wanted_clear = Instant::now();
            }
            let exec = move |inv: &dyn NativeInvoker| -> String {
                let mut ret = [0u64; 4];
                if let Some(ped_handle) = invoke_player_ped(inv)
                    && inv.invoke(
                        native_hash::SET_PED_WANTED_LEVEL,
                        &[ped_handle[0], ped_handle[1], clamped as u64],
                        &mut ret,
                    )
                {
                    return if clamped == 0 {
                        "通缉星级已通过引擎清零 (0星)".to_owned()
                    } else {
                        format!("通缉星级已设为 {clamped}星 (引擎原生)")
                    };
                }
                if can_native_fn {
                    let Some((ped, _)) = resolve_local_ped_ecs_id(base) else {
                        return "通缉设置失败: 尚未进入游戏世界".to_owned();
                    };
                    type SetWantedFn = unsafe extern "system" fn(usize, i32, u8, u8, u8);
                    // SAFETY: `AOB_SET_WANTED` verified exact code bytes at `base + RVA_SET_WANTED`;
                    // executes on GTA 6's own `CHEAT_QUEUE = 4` title thread with live `ped`.
                    let f: SetWantedFn = unsafe { std::mem::transmute(base + RVA_SET_WANTED) };
                    unsafe { f(ped, clamped, 1, 1, 1) };
                    return if clamped == 0 {
                        "通缉星级已通过引擎清零 (0星)".to_owned()
                    } else {
                        format!("通缉星级已设为 {clamped}星 (引擎原生)")
                    };
                }
                "通缉设置失败: 原生接口不可用".to_owned()
            };
            if with_note {
                let pending = if clamped == 0 {
                    "正在主线程清除通缉..."
                } else {
                    "正在主线程设置通缉星级..."
                };
                return self.enqueue_native_action(pending, exec);
            }
            return trainer_bridge::enqueue(Box::new(move |inv| {
                let _ = exec(inv);
            }));
        }

        if clamped == 0 {
            let ok = self.clear_wanted_now();
            if with_note {
                self.set_note(if ok {
                    "通缉星级已写零 (桥接未就绪，已走内存回退)"
                } else {
                    "通缉不可用 (尚未进入游戏世界)"
                });
            }
            return ok;
        }
        if with_note {
            self.set_note(format!("设为 {clamped}星 失败: 需主线程原生桥就绪"));
        }
        false
    }

    fn clear_wanted_via_engine(&mut self, with_note: bool) -> bool {
        self.set_wanted_level_via_engine(0, with_note)
    }

    fn apply_wanted_mode(&mut self, with_note: bool) -> bool {
        match self.wanted_mode {
            WantedControlMode::NeverWanted => {
                self.never_wanted = true;
                let ok = self.apply_never_wanted();
                if with_note {
                    if ok {
                        self.set_note("永不通缉 已开启 (引擎清零 + 上限锁0)");
                    } else {
                        self.never_wanted = false;
                        self.set_note("永不通缉写入失败");
                    }
                }
                ok
            }
            WantedControlMode::Stars(target) => {
                self.never_wanted = false;
                let restored = self.restore_max_wanted_if_needed(target);
                let ok = self.set_wanted_level_via_engine(target, with_note);
                ok || (target == 0 && restored)
            }
        }
    }

    fn live_crime_profile(&self, key: u32) -> Option<f32> {
        let (base, _) = self.image?;
        if !self.verified.crime_profile {
            return None;
        }
        let slot = resolve_crime_profile_slot(base, key)?;
        read_f32(slot + REL_PROFILE_OFF).filter(|v| v.is_finite())
    }

    fn write_crime_profile(&self, key: u32, score: f32) -> Option<(f32, f32)> {
        let (base, _) = self.image?;
        if !self.verified.crime_profile {
            return None;
        }
        let slot = resolve_crime_profile_slot(base, key)?;
        let before = read_f32(slot + REL_PROFILE_OFF).filter(|v| v.is_finite()).unwrap_or(0.0);
        let clamped = score.clamp(-100.0, 100.0);
        if !write_f32(slot + REL_PROFILE_OFF, clamped) {
            return None;
        }
        let after = read_f32(slot + REL_PROFILE_OFF).filter(|v| v.is_finite()).unwrap_or(clamped);
        Some((before, after))
    }

    fn apply_never_wanted(&mut self) -> bool {
        let Some((base, _)) = self.image else { return false };
        if !self.verified.wanted && !self.verified.wanted_native {
            return false;
        }
        if self.never_wanted {
            let mut ok_max = true;
            if self.verified.wanted {
                if self.saved_max_wanted.is_none()
                    && let (Some(lvl), Some(pts)) = (
                        read_i32(base + RVA_MAX_WANTED_LEVEL),
                        read_i32(base + RVA_MAX_WANTED_POINTS),
                    )
                {
                    self.saved_max_wanted = Some((lvl.max(1), pts));
                }
                ok_max = write_i32(base + RVA_MAX_WANTED_LEVEL, 0)
                    && write_i32(base + RVA_MAX_WANTED_POINTS, 0);
            }
            let ok_clear = self.clear_wanted_via_engine(false);
            ok_max || ok_clear
        } else if self.verified.wanted
            && let Some((lvl, pts)) = self.saved_max_wanted.take()
        {
            write_i32(base + RVA_MAX_WANTED_LEVEL, lvl)
                && write_i32(base + RVA_MAX_WANTED_POINTS, pts)
        } else {
            true
        }
    }

    // ---- World coordinates & safe teleport accessors (strictly AOB-gated) ----

    /// Returns `(world_pos, in_vehicle)` for the live local player, or `None` when
    /// unverified, in menus/loading screens, or during invalid pointer transitions.
    pub(crate) fn live_world_pos(&self) -> Option<(WorldPos, bool)> {
        let (base, _) = self.image?;
        if !self.verified.coords {
            return None;
        }
        let (ped, ped_ecs_id) = resolve_local_ped_ecs_id(base)?;
        if read_u8(ped + ENTITY_TYPE_OFF) != Some(ENTITY_TYPE_PED) {
            return None;
        }
        if let Some((veh, _)) = resolve_current_vehicle(base, ped_ecs_id)
            && let Some(pos) = read_entity_pos(veh)
        {
            return Some((pos, true));
        }
        read_entity_pos(ped).map(|pos| (pos, false))
    }

    fn set_tp_inputs_from(&mut self, pos: WorldPos) {
        self.tp_input_x = format!("{:.1}", pos.x);
        self.tp_input_y = format!("{:.1}", pos.y);
        self.tp_input_z = format!("{:.1}", pos.z);
        self.changed = true;
    }

    fn load_current_pos_into_inputs(&mut self) -> bool {
        let Some((pos, _)) = self.live_world_pos() else {
            return false;
        };
        self.set_tp_inputs_from(pos);
        true
    }

    fn parse_tp_inputs(&self) -> Option<WorldPos> {
        let pos = WorldPos {
            x: parse_coord_input(&self.tp_input_x)?,
            y: parse_coord_input(&self.tp_input_y)?,
            z: parse_coord_input(&self.tp_input_z)?,
        };
        pos.is_valid().then_some(pos)
    }

    fn nudge_tp_axis(&mut self, axis: usize, dir: isize) {
        if self.tp_input_x.is_empty() && self.tp_input_y.is_empty() && self.tp_input_z.is_empty() {
            let _ = self.load_current_pos_into_inputs();
        }
        let step = self.tp_book.step_meters() * (dir as f32);
        let cur = self.parse_tp_inputs().unwrap_or(WorldPos {
            x: parse_coord_input(&self.tp_input_x).unwrap_or(0.0),
            y: parse_coord_input(&self.tp_input_y).unwrap_or(0.0),
            z: parse_coord_input(&self.tp_input_z).unwrap_or(0.0),
        });
        let next = match axis {
            0 => cur.nudged(step, 0.0, 0.0),
            1 => cur.nudged(0.0, step, 0.0),
            _ => cur.nudged(0.0, 0.0, step),
        };
        if let Some(p) = next {
            match axis {
                0 => self.tp_input_x = format!("{:.1}", p.x),
                1 => self.tp_input_y = format!("{:.1}", p.y),
                _ => self.tp_input_z = format!("{:.1}", p.z),
            }
            self.changed = true;
        } else {
            self.set_note("目标坐标超出地图安全范围，已拦截微调");
        }
    }

    /// Executes an AOB-gated, pointer-validated teleport for foot or in-vehicle player.
    /// Automatically backs up the pre-teleport position onto `tp_book.undo_stack` when
    /// `record_undo` is true.
    pub(crate) fn execute_teleport(&mut self, raw_target: WorldPos, record_undo: bool) -> bool {
        let Some((base, _)) = self.image else {
            self.set_note("镜像未加载，无法传送");
            return false;
        };
        if !self.verified.teleport {
            self.set_note("安全传送未通过校验: 已禁止写入");
            return false;
        }
        let Some(target) = self.tp_book.prepare_target(raw_target) else {
            self.set_note("目标坐标无效或越界，已拒绝传送");
            return false;
        };
        let Some((ped, ped_ecs_id)) = resolve_local_ped_ecs_id(base) else {
            self.set_note("尚未进入游戏世界，无法传送");
            return false;
        };
        if read_u8(ped + ENTITY_TYPE_OFF) != Some(ENTITY_TYPE_PED) {
            self.set_note("角色指针异常，已取消传送");
            return false;
        }
        let Some(ped_old) = read_entity_pos(ped) else {
            self.set_note("当前角色坐标无效，已取消传送");
            return false;
        };

        let (ok, in_veh, undo_origin) =
            if let Some((veh, veh_ecs_id)) = resolve_current_vehicle(base, ped_ecs_id)
                && let Some(veh_old) = read_entity_pos(veh)
            {
                let veh_ok = sync_entity_teleport(base, veh, veh_ecs_id, false, veh_old, target);
                let _ = sync_entity_teleport(base, ped, ped_ecs_id, true, ped_old, target);
                (veh_ok, true, veh_old)
            } else {
                let ped_ok = sync_entity_teleport(base, ped, ped_ecs_id, true, ped_old, target);
                (ped_ok, false, ped_old)
            };

        if ok {
            self.last_foot_stride = None;
            if record_undo {
                self.tp_book.push_undo(undo_origin);
            }
            let mode = if in_veh { "载具" } else { "步行" };
            let lift = if self.tp_book.safe_lift_z { " +1.5m" } else { "" };
            self.set_note(format!(
                "已传送[{mode}] ({}){lift}",
                target.format_compact()
            ));
            true
        } else {
            self.set_note("坐标写入被拒绝 (内存保护或状态切换)");
            false
        }
    }

    fn switch_tab(&mut self, next: TrainerTab) {
        if self.tab != next {
            self.tab = next;
            self.at = 0;
            self.changed = true;
        }
    }

    // ---- V3 Dual-protagonist cash, ECS attributes, and title-thread native actions ----

    fn snapshot(&self) -> NativeSnapshot {
        self.native_snap
            .lock()
            .map(|s| s.clone())
            .unwrap_or_default()
    }

    fn bridge_short_tag() -> &'static str {
        match trainer_bridge::state() {
            BridgeState::Ready(_) => "就绪",
            BridgeState::Disabled => "禁用",
            BridgeState::Broken => "熔断",
            BridgeState::Unavailable => "不可用",
            BridgeState::Unregistered => "待命",
        }
    }

    fn bridge_long_hint() -> String {
        match trainer_bridge::state() {
            BridgeState::Ready(n) => format!("就绪 {n}项"),
            BridgeState::Disabled => "已禁用".to_owned(),
            BridgeState::Broken => "已熔断".to_owned(),
            BridgeState::Unavailable => "不可用".to_owned(),
            BridgeState::Unregistered => "待命".to_owned(),
        }
    }

    fn require_bridge_ready(&mut self) -> bool {
        match trainer_bridge::state() {
            BridgeState::Ready(_) => true,
            BridgeState::Disabled => {
                self.set_note("原生桥已禁用 (LARP_TRAINER_NATIVES=0)");
                false
            }
            BridgeState::Broken => {
                self.set_note("原生桥已熔断 (遇异常自动降级保护游戏)");
                false
            }
            BridgeState::Unavailable => {
                self.set_note("原生桥不可用 (当前版本或AOB不匹配)");
                false
            }
            BridgeState::Unregistered => {
                self.set_note("原生桥待命中 (等待游戏主循环就绪)");
                false
            }
        }
    }

    fn drain_native_feedback(&mut self) {
        let msg = self
            .native_feedback
            .try_lock()
            .ok()
            .and_then(|mut guard| guard.take());
        if let Some(msg) = msg {
            self.set_note(msg);
        }
    }

    fn enqueue_native_action<F>(&mut self, pending_note: impl Into<String>, work: F) -> bool
    where
        F: FnOnce(&dyn NativeInvoker) -> String + Send + 'static,
    {
        if !self.require_bridge_ready() {
            return false;
        }
        let fb = Arc::clone(&self.native_feedback);
        let enqueued = trainer_bridge::enqueue(Box::new(move |inv| {
            let outcome = work(inv);
            post_native_feedback(&fb, outcome);
        }));
        if enqueued {
            self.set_note(pending_note);
            true
        } else {
            self.set_note("主线程队列繁忙或不可用, 请稍后重试");
            false
        }
    }

    /// Reads `(slot_addr, amount)` for `inv_id` strictly when `verified.cash` passed AOB checks.
    pub(crate) fn live_cash_for(&self, inv_id: u32) -> Option<(usize, u32)> {
        let (base, _) = self.image?;
        if !self.verified.cash {
            return None;
        }
        read_cash_from_base(base, inv_id)
    }

    /// Resolves which protagonist inventory ID should be edited (`Jason` or `Lucia`).
    fn resolve_target_cash_inv(&self, snap: &NativeSnapshot) -> (u32, &'static str) {
        match self.cash_target {
            CashTargetMode::Jason => (INV_ID_JASON, "杰森"),
            CashTargetMode::Lucia => (INV_ID_LUCIA, "露西娅"),
            CashTargetMode::Auto => {
                if let Some(live_id) = snap.live_inv_id {
                    if live_id == INV_ID_JASON {
                        return (INV_ID_JASON, "杰森");
                    }
                    if live_id == INV_ID_LUCIA {
                        return (INV_ID_LUCIA, "露西娅");
                    }
                }
                if snap.char_hash == CHAR_HASH_LUCIA {
                    return (INV_ID_LUCIA, "露西娅");
                }
                if snap.char_hash == CHAR_HASH_JASON {
                    return (INV_ID_JASON, "杰森");
                }
                if self.live_cash_for(INV_ID_JASON).is_none()
                    && self.live_cash_for(INV_ID_LUCIA).is_some()
                {
                    return (INV_ID_LUCIA, "露西娅");
                }
                (INV_ID_JASON, "杰森")
            }
        }
    }

    /// Applies the selected cash preset as a single `u32` write at `item + 0x18`.
    pub(crate) fn apply_cash_preset(&mut self) -> bool {
        if self.image.is_none() {
            self.set_note("镜像未加载, 无法修改现金");
            return false;
        }
        if !self.verified.cash {
            self.set_note("现金修改未通过校验: 已禁止写入");
            return false;
        }
        let snap = self.snapshot();
        let (inv_id, who) = self.resolve_target_cash_inv(&snap);
        let Some((slot_addr, cur)) = self.live_cash_for(inv_id) else {
            self.set_note(format!("{who}现金槽位未找到 (需随身携带>=1美元)"));
            return false;
        };
        let next = self.cash_preset.apply(cur);
        if write_cash_amount_slot(slot_addr, next) {
            self.set_note(format!("已将{who}现金设为 ${next} (消费/拾取刷新HUD)"));
            true
        } else {
            self.set_note("现金写入失败 (内存保护)");
            false
        }
    }

    fn live_attr_slot(&self, idx: usize) -> Option<AttrSlotInfo> {
        let (base, _) = self.image?;
        if !self.verified.attr_comp {
            return None;
        }
        let (_, ecs_id) = resolve_local_ped_ecs_id(base)?;
        read_ped_attr_slot(base, ecs_id, idx)
    }

    fn sync_attr_desired_from_slot(&mut self) {
        if let Some(info) = self.live_attr_slot(self.attr_selected_idx)
            && info.effective_max_rank() > 0
        {
            self.attr_desired_rank = info.effective_max_rank();
        } else {
            self.attr_desired_rank = self.attr_desired_rank.clamp(0, 100);
        }
    }

    /// Per-frame on-foot horizontal stride accelerator (strictly zero work at `1.00X`).
    fn tick_move_speed(&mut self) {
        let rate = MOVE_RATE_PRESETS[self.skill_move_rate_idx];
        if rate <= 1.01 {
            self.last_foot_stride = None;
            self.live_move_mps = 0.0;
            return;
        }
        let Some((base, _)) = self.image else {
            self.last_foot_stride = None;
            self.live_move_mps = 0.0;
            return;
        };
        if !self.verified.teleport {
            self.last_foot_stride = None;
            self.live_move_mps = 0.0;
            return;
        }
        let Some((ped, ped_ecs_id)) = resolve_local_ped_ecs_id(base) else {
            self.last_foot_stride = None;
            self.live_move_mps = 0.0;
            return;
        };
        if read_u8(ped + ENTITY_TYPE_OFF) != Some(ENTITY_TYPE_PED)
            || resolve_current_vehicle(base, ped_ecs_id).is_some()
        {
            self.last_foot_stride = None;
            self.live_move_mps = 0.0;
            return;
        }
        let Some(cur) = read_entity_pos(ped) else {
            self.last_foot_stride = None;
            self.live_move_mps = 0.0;
            return;
        };
        let now = Instant::now();
        if let Some((prev_ped, prev_pos, prev_t, prev_dir)) = self.last_foot_stride
            && prev_ped == ped
        {
            let dt = now.saturating_duration_since(prev_t).as_secs_f32();
            let horiz = (cur.x - prev_pos.x).hypot(cur.y - prev_pos.y);
            // Render-only sub-step (present FPS > sim rate): keep the prior timestamp/anchor
            // until simulation actually advances or `dt > STRIDE_MAX_DT`, preventing shrunk `dt`
            // from tripping `nat_mps > 12 m/s` false teleport skips.
            if stride_should_keep_anchor(dt, horiz) {
                return;
            }
            if let Some((next, eff_mps, dir)) =
                compute_stride_boost_with_dir(prev_pos, cur, dt, rate, prev_dir)
            {
                if apply_ped_stride_step(base, ped, ped_ecs_id, cur, next) {
                    let after = read_entity_pos(ped).unwrap_or(next);
                    self.last_foot_stride = Some((ped, after, now, Some(dir)));
                    self.live_move_mps = if self.live_move_mps <= 0.1 {
                        eff_mps
                    } else {
                        self.live_move_mps * 0.7 + eff_mps * 0.3
                    };
                    self.stride_boost_steps = self.stride_boost_steps.saturating_add(1);
                    return;
                }
            } else if horiz < STRIDE_MIN_HORIZ || dt > STRIDE_MAX_DT {
                self.live_move_mps *= 0.5;
                if self.live_move_mps < 0.1 {
                    self.live_move_mps = 0.0;
                }
            }
        }
        self.last_foot_stride = Some((ped, cur, now, None));
    }

    fn build_periodic_native_config(&self) -> PeriodicNativeConfig {
        let open = is_open();
        let need_veh_telemetry = open && self.tab == TrainerTab::EconomyCombat;
        let need_skills_telemetry = open && self.tab == TrainerTab::Skills;
        let need_snapshot = open && matches!(self.tab, TrainerTab::EconomyCombat | TrainerTab::Skills);
        PeriodicNativeConfig {
            need_snapshot,
            need_veh_telemetry,
            need_skills_telemetry,
            selected_attr_idx: self.attr_selected_idx,
            inf_ammo_clip: self.inf_ammo_clip,
            auto_refill_ammo: self.auto_refill_ammo,
            veh_god: self.veh_god,
            veh_lights: self.veh_lights,
            veh_seatbelt: self.veh_seatbelt,
            veh_door_lock: self.veh_door_lock,
            veh_inf_fuel: self.veh_inf_fuel,
            veh_max_tune: self.veh_max_tune,
            veh_phys_base: self.verified.veh_phys.then(|| self.image.map(|(b, _)| b)).flatten(),
            veh_power_mult: VEH_POWER_PRESETS[self.veh_power_idx],
            veh_auto_drive_kind: AUTO_DRIVE_PRESETS[self.veh_auto_drive_idx].0,
            veh_auto_drive_mps: AUTO_DRIVE_PRESETS[self.veh_auto_drive_idx].1,
            veh_find_base: self.verified.veh_summon.then(|| self.image.map(|(b, _)| b)).flatten(),
            live_pos: self.live_world_pos().map(|(p, _)| p),
            skill_accuracy: self.skill_accuracy,
            skill_stamina_drain: self.skill_stamina_drain,
            skill_inf_breath: self.skill_inf_breath,
            skill_health_regen: self.skill_health_regen,
            god_mode: self.god_mode,
            health_base: self.verified.health.then(|| self.image.map(|(b, _)| b)).flatten(),
            health_regen_cap_verified: self.verified.health_regen_cap,
            skill_focus: self.skill_focus,
            vitals_lock: self.vitals_lock,
        }
    }

    fn tick_native_bridge(&mut self) {
        if !matches!(trainer_bridge::state(), BridgeState::Ready(_)) {
            return;
        }

        // Companion animation speedup: `SET_PED_MOVE_RATE_OVERRIDE` (`+0x4be35e3`) rejects all
        // values `> 1.15f`, so clamp to `MOVE_RATE_NATIVE_MAX` while `tick_move_speed` drives
        // actual on-foot horizontal stride velocity up to 3.0X.
        let move_rate = MOVE_RATE_PRESETS[self.skill_move_rate_idx];
        if (move_rate - 1.0).abs() > 0.01
            && self
                .native_frame_inflight
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            let anim_rate = move_rate.min(MOVE_RATE_NATIVE_MAX);
            // Construct `ClearFlag` OUTSIDE the closure so even if `trainer_bridge` evicts
            // an unexecuted task under queue pressure (e.g. during loading), `Drop` still
            // resets `native_frame_inflight` instead of permanently deadlocking polling.
            let guard = ClearFlag(Arc::clone(&self.native_frame_inflight));
            let enqueued = trainer_bridge::enqueue(Box::new(move |inv| {
                let _guard = guard;
                let mut ret = [0u64; 4];
                if let Some(ped) = invoke_player_ped(inv) {
                    let _ = inv.invoke(
                        native_hash::SET_PED_MOVE_RATE_OVERRIDE,
                        &[ped[0], ped[1], f32_arg(anim_rate)],
                        &mut ret,
                    );
                }
            }));
            if !enqueued {
                self.native_frame_inflight.store(false, Ordering::Release);
            }
        }

        // Periodic (~400ms) telemetry snapshot + interval hold re-apply, strictly 1 job in-flight.
        let cfg = self.build_periodic_native_config();
        let has_tracked_door_lock = self
            .door_lock_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .locked_veh
            .is_some();
        let has_tracked_auto_drive = self
            .auto_drive_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_veh
            .is_some();
        let has_tracked_max_tune = self
            .max_tune_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .has_work();
        let has_pending_health_reset = self
            .health_regen_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .has_pending_reset();
        if !cfg.need_snapshot
            && !cfg.has_active_holds()
            && !has_tracked_door_lock
            && !has_tracked_auto_drive
            && !has_tracked_max_tune
            && !has_pending_health_reset
        {
            return;
        }
        if self.last_native_poll.elapsed() < NATIVE_POLL_EVERY {
            return;
        }
        if self
            .native_poll_inflight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        self.last_native_poll = Instant::now();
        let snap_arc = Arc::clone(&self.native_snap);
        let door_lock_arc = Arc::clone(&self.door_lock_track);
        let auto_drive_arc = Arc::clone(&self.auto_drive_track);
        let max_tune_arc = Arc::clone(&self.max_tune_track);
        let health_regen_arc = Arc::clone(&self.health_regen_track);
        // Construct `ClearFlag` OUTSIDE the closure so dropping an evicted queued task
        // during loading screen STILL clears `native_poll_inflight`.
        let guard = ClearFlag(Arc::clone(&self.native_poll_inflight));
        let enqueued = trainer_bridge::enqueue(Box::new(move |inv| {
            let _guard = guard;
            run_periodic_native_tick(
                inv,
                cfg,
                &snap_arc,
                &door_lock_arc,
                &auto_drive_arc,
                &max_tune_arc,
                &health_regen_arc,
            );
        }));
        if !enqueued {
            self.native_poll_inflight.store(false, Ordering::Release);
        }
    }

    // ---- Scanner operations ----

    /// True only when a supported GTA 6 title image passed AOB verification.
    /// Until then, scanner writes and freezes are blocked (read-only scanning only).
    pub(crate) fn scanner_write_authorized(&self) -> bool {
        self.image.is_some() && self.verified.scanner_supported()
    }

    /// Resolves the live world/player identity token for scanner ownership checks.
    fn live_scanner_context(&self) -> Option<ScannerContext> {
        if !self.scanner_write_authorized() {
            return None;
        }
        #[cfg(test)]
        if let Some(override_ctx) = self.test_scanner_ctx {
            return override_ctx;
        }
        let (base, _) = self.image?;
        let (ped, ecs_id) = resolve_local_ped_ecs_id(base)?;
        Some(ScannerContext {
            image_base: base,
            ped,
            ecs_id,
        })
    }

    fn cancel_active_scan(&mut self) {
        self.scan_cancel.store(true, Ordering::Relaxed);
        self.scan_gen = self.scan_gen.wrapping_add(1);
        if let Ok(mut s) = self.scan_shared.try_lock() {
            s.completed = false;
        }
        if self.scan_running.load(Ordering::Acquire) {
            self.scan_status = "已取消".to_owned();
        }
        self.changed = true;
    }

    fn on_close(&mut self) {
        if self.scan_running.load(Ordering::Acquire) {
            self.cancel_active_scan();
        }
        self.changed = true;
    }

    fn clamp_cursor(&mut self) {
        let max_row = self.rows().len().saturating_sub(1);
        if self.at > max_row {
            self.at = max_row;
        }
    }

    /// Invalidates all scanner hits, freezes, and in-flight scans whenever the live
    /// player/world identity disappears (loading screen / teardown) or changes (respawn /
    /// character switch), preventing writes from outliving the original game object.
    pub(crate) fn reconcile_scanner_context(&mut self) {
        let now = self.live_scanner_context();
        if now != self.last_scanner_ctx {
            let had_live_before = self.last_scanner_ctx.is_some();
            self.last_scanner_ctx = now;
            if had_live_before {
                let had_state = !self.frozen.is_empty()
                    || !self.candidates.is_empty()
                    || self.scan_running.load(Ordering::Acquire);
                self.frozen.clear();
                self.candidates.clear();
                self.candidates_kind = None;
                self.candidates_ctx = None;
                if self.scan_running.load(Ordering::Acquire) {
                    self.cancel_active_scan();
                } else {
                    self.scan_gen = self.scan_gen.wrapping_add(1);
                    if let Ok(mut s) = self.scan_shared.try_lock() {
                        s.completed = false;
                    }
                }
                self.clamp_cursor();
                if had_state {
                    self.scan_status = "已重置 (世界变动)".to_owned();
                    self.set_note("世界或角色切换，已清空扫描结果与冻结项");
                }
            }
        }
        if now.is_none() && !self.frozen.is_empty() {
            self.frozen.clear();
            self.changed = true;
        }
    }

    pub(crate) fn is_frozen(&self, addr: usize) -> bool {
        self.frozen.iter().any(|e| e.addr == addr)
    }

    pub(crate) fn toggle_freeze(
        &mut self,
        addr: usize,
        alloc_base: usize,
        value: ScanValue,
        ctx: ScannerContext,
    ) -> bool {
        if let Some(pos) = self.frozen.iter().position(|e| e.addr == addr) {
            self.frozen.remove(pos);
            false
        } else {
            if self.frozen.len() >= MAX_FROZEN {
                self.frozen.remove(0);
            }
            self.frozen.push(FrozenEntry {
                addr,
                alloc_base,
                value,
                ctx,
            });
            true
        }
    }

    pub(crate) fn apply_freezes(&mut self) {
        self.reconcile_scanner_context();
        let Some(now) = self.live_scanner_context() else {
            if !self.frozen.is_empty() {
                self.frozen.clear();
                self.changed = true;
            }
            return;
        };
        let before = self.frozen.len();
        self.frozen.retain(|entry| {
            entry.ctx == now
                && query_private_rw_alloc_base(entry.addr, 4) == Some(entry.alloc_base)
                && safe_write_bytes(entry.addr, &entry.value.to_bytes())
        });
        if self.frozen.len() != before {
            self.changed = true;
        }
    }

    fn start_new_scan(&mut self) {
        if self.scan_running.load(Ordering::Acquire) {
            self.cancel_active_scan();
            self.set_note("正在取消当前扫描...");
            return;
        }
        let Some(target) = ScanValue::parse(self.scan_kind, &self.target_input) else {
            self.set_note("目标数值格式无效");
            return;
        };
        self.reconcile_scanner_context();
        let ctx = self.live_scanner_context();
        self.scan_gen = self.scan_gen.wrapping_add(1);
        let epoch = self.scan_gen;
        if let Ok(mut s) = self.scan_shared.try_lock() {
            s.completed = false;
        }
        self.scan_cancel.store(false, Ordering::Relaxed);
        self.scan_progress_mb.store(0, Ordering::Relaxed);
        self.scan_running.store(true, Ordering::Release);
        self.scan_status = "正在扫描...".to_owned();
        self.set_note(format!(
            "开始首次扫描: {} = {}",
            self.scan_kind.label(),
            target.format_short()
        ));

        let mut exclude = Vec::new();
        if !self.candidates.is_empty() {
            let lo = self.candidates.as_ptr() as usize;
            exclude.push((lo, lo + self.candidates.capacity() * std::mem::size_of::<ScanHit>()));
        }
        let cancel = Arc::clone(&self.scan_cancel);
        let progress = Arc::clone(&self.scan_progress_mb);
        let running = Arc::clone(&self.scan_running);
        let shared = Arc::clone(&self.scan_shared);
        let _ = std::thread::Builder::new()
            .name("f6 trainer scan".into())
            .spawn(move || {
                run_process_new_scan(target, epoch, ctx, cancel, progress, running, shared, exclude);
            });
    }

    fn start_next_scan(&mut self) {
        if self.scan_running.load(Ordering::Acquire) {
            self.set_note("扫描正在进行，请稍候或按首次扫描取消");
            return;
        }
        self.reconcile_scanner_context();
        if self.candidates.is_empty() || self.candidates_kind != Some(self.scan_kind) {
            self.set_note("当前无候选结果，请先执行首次扫描");
            return;
        }
        let Some(target) = ScanValue::parse(self.scan_kind, &self.target_input) else {
            self.set_note("目标数值格式无效");
            return;
        };
        let ctx = self.live_scanner_context();
        if self.candidates_ctx != ctx {
            self.candidates.clear();
            self.candidates_kind = None;
            self.candidates_ctx = None;
            self.clamp_cursor();
            self.set_note("旧候选结果已过期，请重新首次扫描");
            return;
        }
        let prev = self.candidates.clone();
        self.scan_gen = self.scan_gen.wrapping_add(1);
        let epoch = self.scan_gen;
        if let Ok(mut s) = self.scan_shared.try_lock() {
            s.completed = false;
        }
        self.scan_cancel.store(false, Ordering::Relaxed);
        self.scan_running.store(true, Ordering::Release);
        self.scan_status = "正在筛选...".to_owned();
        self.set_note(format!(
            "从 {} 条候选中筛选数值 {}",
            prev.len(),
            target.format_short()
        ));
        let cancel = Arc::clone(&self.scan_cancel);
        let running = Arc::clone(&self.scan_running);
        let shared = Arc::clone(&self.scan_shared);
        let _ = std::thread::Builder::new()
            .name("f6 trainer next".into())
            .spawn(move || {
                run_process_next_scan(prev, target, epoch, ctx, cancel, running, shared);
            });
    }

    fn poll_scan_results(&mut self) {
        let finished = {
            let mut guard = self.scan_shared.try_lock();
            if let Ok(ref mut s) = guard
                && s.completed
            {
                s.completed = false;
                Some((
                    std::mem::take(&mut s.candidates),
                    s.kind,
                    s.epoch,
                    s.ctx,
                    s.status.clone(),
                ))
            } else {
                None
            }
        };
        if let Some((candidates, kind, epoch, ctx, status)) = finished {
            if epoch != self.scan_gen || kind != self.scan_kind || ctx != self.live_scanner_context()
            {
                return;
            }
            self.candidates = candidates;
            self.candidates_kind = Some(kind);
            self.candidates_ctx = ctx;
            self.scan_status = status.clone();
            self.set_note(format!("扫描{status}"));
            self.clamp_cursor();
        }
    }

    pub(crate) fn apply_hit_action(&mut self, hit_idx: usize, action: HitAction) -> bool {
        self.reconcile_scanner_context();
        if !self.scanner_write_authorized() {
            self.set_note("镜像未通过校验，已禁止内存写入");
            return false;
        }
        let Some(now) = self.live_scanner_context() else {
            self.set_note("尚未进入游戏世界，无法写入");
            return false;
        };
        let Some(kind) = self.candidates_kind.filter(|&k| k == self.scan_kind) else {
            self.set_note("候选结果已失效，请重新首次扫描");
            return false;
        };
        if self.candidates_ctx != Some(now) {
            self.candidates.clear();
            self.candidates_kind = None;
            self.candidates_ctx = None;
            self.clamp_cursor();
            self.set_note("世界已变化，旧候选结果已清空");
            return false;
        }
        let Some(&hit) = self.candidates.get(hit_idx) else {
            self.set_note("该槽位无命中项");
            return false;
        };
        let addr = hit.addr;
        if query_private_rw_alloc_base(addr, 4) != Some(hit.alloc_base) {
            self.set_note("内存分配已变化，已拒绝写入");
            return false;
        }
        let mut raw = [0u8; 4];
        if !safe_read_bytes(addr, &mut raw) {
            self.set_note("目标地址已不可读取");
            return false;
        }
        let cur = ScanValue::from_bytes(kind, raw);
        match action {
            HitAction::SetTarget => {
                let Some(val) = ScanValue::parse(kind, &self.target_input) else {
                    self.set_note("目标数值格式无效");
                    return false;
                };
                if safe_write_bytes(addr, &val.to_bytes()) {
                    if let Some(f) = self.frozen.iter_mut().find(|e| e.addr == addr) {
                        f.value = val;
                    }
                    self.set_note(format!("已写入 {addr:X} = {}", val.format_short()));
                    true
                } else {
                    self.set_note("写入被拒绝 (内存不可写)");
                    false
                }
            }
            HitAction::Add10k => {
                let next = cur.add_delta(10_000, 10_000.0);
                if safe_write_bytes(addr, &next.to_bytes()) {
                    if let Some(f) = self.frozen.iter_mut().find(|e| e.addr == addr) {
                        f.value = next;
                    }
                    self.set_note(format!("+10000 -> {}", next.format_short()));
                    true
                } else {
                    self.set_note("写入被拒绝 (内存不可写)");
                    false
                }
            }
            HitAction::Add100k => {
                let next = cur.add_delta(100_000, 100_000.0);
                if safe_write_bytes(addr, &next.to_bytes()) {
                    if let Some(f) = self.frozen.iter_mut().find(|e| e.addr == addr) {
                        f.value = next;
                    }
                    self.set_note(format!("+100000 -> {}", next.format_short()));
                    true
                } else {
                    self.set_note("写入被拒绝 (内存不可写)");
                    false
                }
            }
            HitAction::ToggleFreeze => {
                let on = self.toggle_freeze(addr, hit.alloc_base, cur, now);
                self.set_note(format!(
                    "冻结{}: {addr:X} ({})",
                    if on { "开启" } else { "关闭" },
                    cur.format_short()
                ));
                true
            }
        }
    }

    // ---- Input handling (testable directly via `handle_key`) ----

    fn edit_numeric_buffer(buf: &mut String, allow_dot: bool, max_len: usize, vk: u16) -> bool {
        let digit = match vk {
            0x30..=0x39 => Some((vk as u8) as char),
            x if (VK_NUMPAD0..=VK_NUMPAD9).contains(&x) => {
                Some((b'0' + (x - VK_NUMPAD0) as u8) as char)
            }
            _ => None,
        };
        if let Some(ch) = digit {
            if buf.len() < max_len {
                buf.push(ch);
            }
            return true;
        }
        match vk {
            VK_BACK => {
                buf.pop();
                true
            }
            VK_DELETE => {
                buf.clear();
                true
            }
            VK_OEM_PERIOD | VK_DECIMAL => {
                if allow_dot && !buf.contains('.') && buf.len() < max_len {
                    if buf.is_empty() || buf == "-" {
                        buf.push('0');
                    }
                    buf.push('.');
                }
                true
            }
            VK_OEM_MINUS | VK_SUBTRACT => {
                if buf.is_empty() {
                    buf.push('-');
                } else if buf.starts_with('-') {
                    buf.remove(0);
                } else if buf.len() < max_len {
                    buf.insert(0, '-');
                }
                true
            }
            _ => false,
        }
    }

    pub(crate) fn handle_digit_or_edit(&mut self, vk: u16) -> bool {
        let allow_dot = self.scan_kind == ScanKind::Float;
        if Self::edit_numeric_buffer(&mut self.target_input, allow_dot, 12, vk) {
            self.changed = true;
            return true;
        }
        false
    }

    pub(crate) fn handle_key(&mut self, vk: u16) {
        let open = is_open();
        if vk == VK_F6 || (open && vk == VK_ESCAPE) {
            let next_open = !open && vk == VK_F6;
            if next_open {
                self.ensure_verified();
                self.reconcile_scanner_context();
                if self.tp_input_x.is_empty()
                    && self.tp_input_y.is_empty()
                    && self.tp_input_z.is_empty()
                {
                    let _ = self.load_current_pos_into_inputs();
                }
            } else {
                self.on_close();
            }
            TRAINER_OPEN.store(next_open, Ordering::Relaxed);
            self.changed = true;
            return;
        }
        if !open {
            return;
        }

        if vk == VK_TAB {
            let next = self.tab.step(1);
            self.switch_tab(next);
            return;
        }

        let rows = self.rows();
        let row = self.current_row();

        // Direct numeric input on target coordinate input rows (X / Y / Z).
        match row {
            Row::TpInputX => {
                if Self::edit_numeric_buffer(&mut self.tp_input_x, true, 10, vk) {
                    self.changed = true;
                    return;
                }
            }
            Row::TpInputY => {
                if Self::edit_numeric_buffer(&mut self.tp_input_y, true, 10, vk) {
                    self.changed = true;
                    return;
                }
            }
            Row::TpInputZ => {
                if Self::edit_numeric_buffer(&mut self.tp_input_z, true, 10, vk) {
                    self.changed = true;
                    return;
                }
            }
            Row::ScanType
            | Row::ScanTarget
            | Row::ScanNew
            | Row::ScanNext
            | Row::ScanAction
            | Row::ScanHit(_) => {
                if self.handle_digit_or_edit(vk) {
                    return;
                }
            }
            _ => {}
        }

        match vk {
            VK_UP => {
                self.at = (self.at + rows.len() - 1) % rows.len();
                self.changed = true;
            }
            VK_DOWN => {
                self.at = (self.at + 1) % rows.len();
                self.changed = true;
            }
            VK_LEFT | VK_RIGHT => {
                let dir: isize = if vk == VK_LEFT { -1 } else { 1 };
                self.adjust_row(row, dir);
            }
            VK_RETURN => self.activate_row(row),
            _ => {}
        }
    }

    fn adjust_row(&mut self, row: Row, dir: isize) {
        match row {
            Row::TabSwitch => {
                let next = self.tab.step(dir);
                self.switch_tab(next);
            }
            Row::TimeScale => {
                if !self.verified.time_scale {
                    self.set_note("时间流速未通过校验: 已禁止写入");
                    return;
                }
                let n = TIME_SCALES.len() as isize;
                self.time_scale_idx = (self.time_scale_idx as isize + dir).rem_euclid(n) as usize;
                if self.apply_time_scale() {
                    self.set_note(format!("时间流速已设为 {:.2}X", TIME_SCALES[self.time_scale_idx]));
                } else {
                    self.set_note("时间流速写入失败 (无数据)");
                }
            }
            Row::ClockTime => {
                if !self.verified.clock {
                    self.set_note("游戏时间未通过校验: 已禁止写入");
                    return;
                }
                let Some((h, m, _)) = self.live_clock() else {
                    self.set_note("时间不可用 (尚未进入游戏世界)");
                    return;
                };
                let next_h = (h + dir as i32).rem_euclid(24);
                if self.write_clock_hm(next_h, m) {
                    self.set_note(format!("游戏时间已设为 {:02}:{:02}", next_h, m));
                } else {
                    self.set_note("游戏时间写入失败");
                }
            }
            Row::ClockFreeze => {
                if !self.verified.clock {
                    self.set_note("游戏时间未通过校验: 已禁止写入");
                    return;
                }
                self.clock_freeze = !self.clock_freeze;
                if self.apply_clock_freeze() {
                    self.set_note(format!(
                        "锁定时间: {}",
                        if self.clock_freeze { "已开启" } else { "已关闭" }
                    ));
                } else {
                    self.clock_freeze = false;
                    self.set_note("锁定时间写入失败");
                }
            }
            Row::Weather => {
                if !self.verified.weather {
                    self.set_note("天气控制未通过校验: 已禁止写入");
                    return;
                }
                let Some((_, count, _)) = self.live_weather() else {
                    let raw = self
                        .image
                        .and_then(|(b, _)| read_u32(b + RVA_WEATHER_COUNT))
                        .unwrap_or(0);
                    self.set_note(format!("天气未就绪 (当前计数:{raw}，等待进入世界)"));
                    return;
                };
                // Cycle: None (AUTO) -> curated full-volumetric GTA 6 weathers (skipping p30==NULL stubs).
                let choices = self.weather_selectable_indices(count);
                let states = (choices.len() + 1) as isize;
                let cur = self
                    .weather_forced
                    .and_then(|w| choices.iter().position(|&idx| idx == w))
                    .map_or(0isize, |pos| (pos + 1) as isize);
                let next = (cur + dir).rem_euclid(states);
                self.weather_forced =
                    if next == 0 { None } else { Some(choices[(next - 1) as usize]) };
                let _ = self.apply_weather_with_note(true);
            }
            Row::SnowMode => {
                if !self.verified.snow_falling {
                    self.set_note("降雪组合未通过校验: 已禁止写入");
                    return;
                }
                let n = SNOW_COMBO_PRESETS.len() as isize;
                let cur = SNOW_COMBO_PRESETS
                    .iter()
                    .position(|&(f, d)| f == self.snow_fall_idx && d == self.snow_depth_idx)
                    .map_or(if dir > 0 { 0isize } else { 1isize }, |i| i as isize);
                let next = (cur + dir).rem_euclid(n) as usize;
                let (f, d) = SNOW_COMBO_PRESETS[next];
                self.snow_fall_idx = f;
                self.snow_depth_idx = d;
                let _ = self.apply_snow_mode(true);
            }
            Row::SnowFallRate => {
                if !self.verified.snow_falling {
                    self.set_note("飘雪等级未通过校验: 已禁止写入");
                    return;
                }
                let n = SNOW_FALL_PRESETS.len() as isize;
                self.snow_fall_idx =
                    (self.snow_fall_idx as isize + dir).rem_euclid(n) as usize;
                let _ = self.apply_snow_mode(true);
            }
            Row::SnowDepth => {
                if !self.verified.snow_falling {
                    self.set_note("积雪厚度未通过校验: 已禁止写入");
                    return;
                }
                let n = SNOW_DEPTH_PRESETS.len() as isize;
                self.snow_depth_idx =
                    (self.snow_depth_idx as isize + dir).rem_euclid(n) as usize;
                let _ = self.apply_snow_mode(true);
            }
            Row::SnowTrackMode => {
                let n = SNOW_TRACK_PRESETS.len() as isize;
                self.snow_track_idx =
                    (self.snow_track_idx as isize + dir).rem_euclid(n) as usize;
                let (lbl, _) = SNOW_TRACK_PRESETS[self.snow_track_idx];
                self.sync_snow_trail_params();
                self.set_note(format!("积雪压迹强度: {lbl} (步行/车全地表生效)"));
            }
            Row::GodMode => {
                if !self.verified.health {
                    self.set_note("无敌锁血未通过校验: 已禁止写入");
                    return;
                }
                self.god_mode = !self.god_mode;
                if self.god_mode {
                    let ok = self.apply_health_full();
                    self.set_note(if ok {
                        "无敌锁血 已开启 (血量锁定满值)"
                    } else {
                        "无敌锁血 已待命 (等待角色进入世界)"
                    });
                } else {
                    self.set_note("无敌锁血 已关闭");
                }
            }
            Row::InfStamina => {
                if !self.verified.stamina {
                    if self.inf_stamina {
                        self.inf_stamina = false;
                        self.set_note("无限体力 已关闭");
                    } else {
                        self.set_note("无限体力未通过校验: 已禁止写入");
                    }
                    return;
                }
                self.inf_stamina = !self.inf_stamina;
                if self.inf_stamina {
                    let ok = self.apply_stamina_full();
                    self.set_note(if ok {
                        "无限体力 已开启 (体力锁定满值)"
                    } else {
                        "无限体力 已待命 (等待角色进入世界)"
                    });
                } else {
                    self.set_note("无限体力 已关闭");
                }
            }
            Row::MaxArmor => {
                if !self.verified.armor {
                    self.set_note("满护甲值未通过校验: 已禁止写入");
                    return;
                }
                self.max_armor = !self.max_armor;
                if self.max_armor {
                    let ok = self.apply_armor_full();
                    self.set_note(if ok {
                        "满护甲值 已开启 (护甲锁定满值)"
                    } else {
                        "满护甲值 已待命 (等待角色进入世界)"
                    });
                } else {
                    self.set_note("满护甲值 已关闭");
                }
            }
            Row::Wanted => {
                if !self.verified.wanted && !self.verified.wanted_native {
                    self.set_note("通缉星级未通过校验: 已禁止写入");
                    return;
                }
                let max_stars = self.effective_max_wanted();
                self.wanted_mode = self.wanted_mode.step(dir, max_stars);
                let _ = self.apply_wanted_mode(true);
            }
            Row::TpSlot | Row::TpSave | Row::TpLoad => {
                self.tp_book.cycle_slot(dir);
                let idx = self.tp_book.selected_slot + 1;
                if let Some(p) = self.tp_book.selected_pos() {
                    self.set_note(format!("已选 槽位{idx}: ({})", p.format_compact()));
                } else {
                    self.set_note(format!("已选 槽位{idx}: 空"));
                }
            }
            Row::TpUndo => {}
            Row::TpSafeLift => {
                self.tp_book.safe_lift_z = !self.tp_book.safe_lift_z;
                self.set_note(if self.tp_book.safe_lift_z {
                    "防掉地底已开启 (传送自动 Z +1.5m)"
                } else {
                    "防掉地底已关闭 (使用精确原 Z 坐标)"
                });
            }
            Row::TpStep => {
                self.tp_book.cycle_step(dir);
                self.set_note(format!(
                    "微调步进已切换为 +/-{:.0}m",
                    self.tp_book.step_meters()
                ));
            }
            Row::TpInputX => self.nudge_tp_axis(0, dir),
            Row::TpInputY => self.nudge_tp_axis(1, dir),
            Row::TpInputZ => self.nudge_tp_axis(2, dir),
            Row::TpGo => {}
            // ---- Page 2: Cash / Ammo / Vehicle ----
            Row::CashTarget => {
                self.cash_target = self.cash_target.step(dir);
                let label = match self.cash_target {
                    CashTargetMode::Auto => "自动识别当前主角",
                    CashTargetMode::Jason => "杰森 (0xC0000003)",
                    CashTargetMode::Lucia => "露西娅 (0xC0000002)",
                };
                self.set_note(format!("已切换现金目标为: {label}"));
            }
            Row::CashPreset => {
                self.cash_preset = self.cash_preset.step(dir);
                self.set_note(format!("快捷加钱已选: {} (按回车写入)", self.cash_preset.label()));
            }
            Row::InfAmmoClip => {
                let next = !self.inf_ammo_clip;
                let ok = self.enqueue_native_action(
                    "正在主线程设置无限弹匣...",
                    move |inv| {
                        let mut ret = [0u64; 4];
                        let Some(ped) = invoke_player_ped(inv) else {
                            return "无限弹匣失败: 未取到主角(未进世界)".to_owned();
                        };
                        let ok = inv.invoke(
                            native_hash::SET_PED_INFINITE_AMMO_CLIP,
                            &[ped[0], ped[1], u64::from(next)],
                            &mut ret,
                        );
                        if !ok {
                            "无限弹匣失败: 原生调用不可用".to_owned()
                        } else if next {
                            "无限弹匣 已开启 (主线程已写入)".to_owned()
                        } else {
                            "无限弹匣 已关闭 (主线程已写入)".to_owned()
                        }
                    },
                );
                if ok {
                    self.inf_ammo_clip = next;
                }
            }
            Row::AutoRefillAmmo => {
                if !self.require_bridge_ready() {
                    return;
                }
                self.auto_refill_ammo = !self.auto_refill_ammo;
                self.set_note(if self.auto_refill_ammo {
                    "自动补弹 已开启 (定时补满当前武器)"
                } else {
                    "自动补弹 已关闭"
                });
            }
            Row::RefillAllAmmo => {}
            Row::VehCombo => {
                let next = !(self.veh_god && self.veh_lights && self.veh_seatbelt && self.veh_inf_fuel);
                let ok = self.enqueue_native_action(
                    if next {
                        "正在主线程一键开启车辆全能合集..."
                    } else {
                        "正在主线程一键关闭车辆全能合集..."
                    },
                    move |inv| {
                        let mut ret = [0u64; 4];
                        let Some(ped) = invoke_player_ped(inv) else {
                            return "车辆合集失败: 未取到主角(未进世界)".to_owned();
                        };
                        let sb_ok = apply_veh_seatbelt(inv, ped, next);
                        let Some(veh) = invoke_ped_vehicle(inv, ped) else {
                            return if next {
                                format!("车辆合集 已待命 (防飞出{sb_ok}/2已写入, 上车全生效)")
                            } else {
                                format!("车辆合集 已关闭 (防飞出{sb_ok}/2已恢复, 未乘载具)")
                            };
                        };
                        let mut ok_cnt = sb_ok;
                        if next {
                            let _ = inv.invoke(
                                native_hash::SET_VEHICLE_FIXED,
                                &[veh[0], veh[1]],
                                &mut ret,
                            );
                            for tyre in 0..8u64 {
                                let _ = inv.invoke(
                                    native_hash::SET_VEHICLE_TYRE_FIXED,
                                    &[veh[0], veh[1], tyre],
                                    &mut ret,
                                );
                            }
                        }
                        ok_cnt += apply_veh_god_and_nodamage(inv, veh, next);
                        if inv.invoke(
                            native_hash::SET_VEHICLE_HAS_UNBREAKABLE_LIGHTS,
                            &[veh[0], veh[1], u64::from(next)],
                            &mut ret,
                        ) {
                            ok_cnt += 1;
                        }
                        ok_cnt += apply_veh_inf_fuel(inv, veh, next);
                        if ok_cnt == 0 {
                            "车辆合集失败: 原生调用不可用".to_owned()
                        } else if next {
                            format!("车辆合集 已开启: 无敌/不损坏/不飞出/无限燃料 ({ok_cnt}项)")
                        } else {
                            format!("车辆合集 已关闭: 4项载具防护已全部恢复 ({ok_cnt}项)")
                        }
                    },
                );
                if ok {
                    self.veh_god = next;
                    self.veh_lights = next;
                    self.veh_seatbelt = next;
                    self.veh_inf_fuel = next;
                }
            }
            Row::VehMaxTune => {
                let next = !self.veh_max_tune;
                let track_arc = Arc::clone(&self.max_tune_track);
                let veh_phys_base = self.verified.veh_phys.then(|| self.image.map(|(b, _)| b)).flatten();
                let veh_power_mult = VEH_POWER_PRESETS[self.veh_power_idx];
                let keep_god = self.veh_god;
                let keep_inf_fuel = self.veh_inf_fuel;
                let ok = self.enqueue_native_action(
                    if next {
                        "正在强化当前座驾动力/抓地/下压力(不发飘)..."
                    } else {
                        "正在还原当前座驾原厂性能参数..."
                    },
                    move |inv| {
                        let Some(ped) = invoke_player_ped(inv) else {
                            return if next {
                                "当前座驾满配 已待命 (进世界上车后自动强化)".to_owned()
                            } else {
                                "当前座驾满配 已关闭".to_owned()
                            };
                        };
                        let (ok_cnt, effects, probe) = sync_veh_max_tune(
                            inv,
                            ped,
                            next,
                            veh_phys_base,
                            veh_power_mult,
                            false,
                            keep_god,
                            keep_inf_fuel,
                            &track_arc,
                        );
                        if next {
                            if effects.any() {
                                let mut parts: Vec<&'static str> = Vec::with_capacity(4);
                                if effects.top_speed {
                                    parts.push("极速+45%");
                                }
                                if effects.power {
                                    parts.push("稳态动力");
                                }
                                if effects.grip {
                                    parts.push("满抓地");
                                }
                                if effects.downforce {
                                    parts.push("下压");
                                }
                                let summary = parts.join("/");
                                format!("当前座驾满配 已开 ({summary}, {ok_cnt}项)")
                            } else if probe == DrivenVehProbe::NotDriving {
                                "当前座驾满配 已待命 (上车强化抓地/下压/动力, 关即还原)".to_owned()
                            } else {
                                "当前座驾满配失败: 原生调用不可用".to_owned()
                            }
                        } else {
                            let pending_left = track_arc
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .pending_restores
                                .len();
                            if pending_left > 0 {
                                format!(
                                    "当前座驾满配 已关 (正自动重试还原 {pending_left} 辆车原厂参数)"
                                )
                            } else {
                                format!("当前座驾满配 已关 (已还原原厂性能参数, {ok_cnt}项)")
                            }
                        }
                    },
                );
                if ok {
                    self.veh_max_tune = next;
                }
            }
            Row::VehAutoDrive => {
                let n = AUTO_DRIVE_PRESETS.len() as isize;
                let next_idx = (self.veh_auto_drive_idx as isize + dir).rem_euclid(n) as usize;
                self.set_auto_drive_idx(next_idx);
            }
            Row::VehSummon => self.summon_player_vehicle(None),
            Row::VehInfFuel => {
                let next = !self.veh_inf_fuel;
                let max_tune_on = self.veh_max_tune;
                let track_arc = Arc::clone(&self.max_tune_track);
                let ok = self.enqueue_native_action(
                    "正在主线程设置载具无限燃料...",
                    move |inv| {
                        let Some(ped) = invoke_player_ped(inv) else {
                            return "无限燃料失败: 未取到主角(未进世界)".to_owned();
                        };
                        let Some(veh) = invoke_ped_vehicle(inv, ped) else {
                            return if next {
                                "无限燃料 已待命 (上车后自动锁满油/电量)".to_owned()
                            } else {
                                "无限燃料 已关闭 (当前未乘载具)".to_owned()
                            };
                        };
                        let max_tune_owns_veh = max_tune_on
                            && probe_driven_vehicle(inv, ped) == DrivenVehProbe::Driving(veh)
                            && track_arc.lock().unwrap_or_else(|e| e.into_inner()).tuned_veh
                                == Some(veh);
                        let effective = next || max_tune_owns_veh;
                        let ok_cnt = apply_veh_inf_fuel(inv, veh, effective);
                        if ok_cnt == 0 {
                            "无限燃料失败: 原生调用不可用".to_owned()
                        } else if next {
                            format!("无限燃料 已开启 (油/电下限锁100%, 写入{ok_cnt}项)")
                        } else if max_tune_owns_veh {
                            "无限燃料 已关闭 (座驾满配开启中, 保持满油)".to_owned()
                        } else {
                            "无限燃料 已关闭 (已恢复正常油/电消耗)".to_owned()
                        }
                    },
                );
                if ok {
                    self.veh_inf_fuel = next;
                }
            }
            Row::VehGod => {
                let next = !self.veh_god;
                let max_tune_on = self.veh_max_tune;
                let track_arc = Arc::clone(&self.max_tune_track);
                let ok = self.enqueue_native_action(
                    "正在主线程设置载具无敌...",
                    move |inv| {
                        let mut ret = [0u64; 4];
                        let Some(ped) = invoke_player_ped(inv) else {
                            return "载具无敌失败: 未取到主角(未进世界)".to_owned();
                        };
                        let Some(veh) = invoke_ped_vehicle(inv, ped) else {
                            return if next {
                                "载具无敌 已待命 (上车后自动生效)".to_owned()
                            } else {
                                "载具无敌 已关闭 (当前未乘载具)".to_owned()
                            };
                        };
                        let ok_cnt = apply_veh_god_and_nodamage(inv, veh, next);
                        let max_tune_owns_veh = max_tune_on
                            && probe_driven_vehicle(inv, ped) == DrivenVehProbe::Driving(veh)
                            && track_arc.lock().unwrap_or_else(|e| e.into_inner()).tuned_veh
                                == Some(veh);
                        if !next && max_tune_owns_veh {
                            let _ = inv.invoke(
                                native_hash::SET_VEHICLE_TYRES_CAN_BURST,
                                &[veh[0], veh[1], 0],
                                &mut ret,
                            );
                            let _ = inv.invoke(
                                native_hash::SET_VEHICLE_STRONG,
                                &[veh[0], veh[1], 1],
                                &mut ret,
                            );
                        }
                        if ok_cnt == 0 {
                            "载具无敌失败: 原生调用不可用".to_owned()
                        } else if next {
                            format!("载具无敌 已开启 (主线程写入 {ok_cnt}/9 项防护)")
                        } else {
                            format!("载具无敌 已关闭 (主线程写入 {ok_cnt}/9 项防护)")
                        }
                    },
                );
                if ok {
                    self.veh_god = next;
                }
            }
            Row::VehRepair | Row::VehFlip => {}
            Row::VehPower => {
                let n = VEH_POWER_PRESETS.len() as isize;
                let next_idx = (self.veh_power_idx as isize + dir).rem_euclid(n) as usize;
                let mult = VEH_POWER_PRESETS[next_idx];
                let max_tune_on = self.veh_max_tune;
                let track_arc = Arc::clone(&self.max_tune_track);
                let veh_phys_base = self.verified.veh_phys.then(|| self.image.map(|(b, _)| b)).flatten();
                let keep_god = self.veh_god;
                let keep_inf_fuel = self.veh_inf_fuel;
                let ok = self.enqueue_native_action(
                    format!("正在主线程设置引擎倍增 {mult:.1}X..."),
                    move |inv| {
                        let Some(ped) = invoke_player_ped(inv) else {
                            return "引擎倍增失败: 未取到主角(未进世界)".to_owned();
                        };
                        if max_tune_on {
                            // Route through Max Tune's ownership-safe driver-only path.
                            let (_ok_cnt, effects, probe) = sync_veh_max_tune(
                                inv,
                                ped,
                                true,
                                veh_phys_base,
                                mult,
                                true,
                                keep_god,
                                keep_inf_fuel,
                                &track_arc,
                            );
                            return if effects.any() {
                                format!("引擎倍增已设为 {mult:.1}X (已同步座驾满配)")
                            } else if probe == DrivenVehProbe::NotDriving {
                                format!("引擎倍增已选 {mult:.1}X (上车后生效)")
                            } else {
                                "引擎倍增失败: 原生调用不可用".to_owned()
                            };
                        }
                        let Some(veh) = invoke_ped_vehicle(inv, ped) else {
                            return format!("引擎倍增已选 {mult:.1}X (上车后生效)");
                        };
                        let ok = apply_veh_power_f0(
                            inv,
                            veh,
                            veh_phys_base,
                            veh_power_mult_to_cheat_f0(mult),
                        );
                        if ok {
                            format!("引擎倍增已设为 {mult:.1}X (主线程已写入)")
                        } else {
                            "引擎倍增失败: 原生调用不可用".to_owned()
                        }
                    },
                );
                if ok {
                    self.veh_power_idx = next_idx;
                }
            }
            Row::VehBoost => {
                let n = VEH_BOOST_PRESETS.len() as isize;
                self.veh_boost_idx = (self.veh_boost_idx as isize + dir).rem_euclid(n) as usize;
                let spd = VEH_BOOST_PRESETS[self.veh_boost_idx];
                if spd <= 0.1 {
                    self.set_note("前冲目标已选: 0m/s (急停, 按回车执行)");
                } else {
                    self.set_note(format!("前冲目标已选: {spd:.0}m/s (按回车推进)"));
                }
            }
            Row::VehLights => {
                let next = !self.veh_lights;
                let ok = self.enqueue_native_action(
                    "正在主线程设置车灯不碎...",
                    move |inv| {
                        let mut ret = [0u64; 4];
                        let Some(ped) = invoke_player_ped(inv) else {
                            return "车灯不碎失败: 未取到主角(未进世界)".to_owned();
                        };
                        let Some(veh) = invoke_ped_vehicle(inv, ped) else {
                            return if next {
                                "车灯不碎 已待命 (上车后生效)".to_owned()
                            } else {
                                "车灯不碎 已关闭".to_owned()
                            };
                        };
                        let ok = inv.invoke(
                            native_hash::SET_VEHICLE_HAS_UNBREAKABLE_LIGHTS,
                            &[veh[0], veh[1], u64::from(next)],
                            &mut ret,
                        );
                        if !ok {
                            "车灯不碎失败: 原生调用不可用".to_owned()
                        } else if next {
                            "车灯不碎 已开启 (主线程已写入)".to_owned()
                        } else {
                            "车灯不碎 已关闭 (主线程已写入)".to_owned()
                        }
                    },
                );
                if ok {
                    self.veh_lights = next;
                }
            }
            Row::VehSeatbelt => {
                let next = !self.veh_seatbelt;
                let ok = self.enqueue_native_action(
                    "正在主线程设置安全带...",
                    move |inv| {
                        let Some(ped) = invoke_player_ped(inv) else {
                            return "安全带失败: 未取到主角(未进世界)".to_owned();
                        };
                        let ok_cnt = apply_veh_seatbelt(inv, ped, next);
                        if ok_cnt == 0 {
                            "安全带失败: 原生调用不可用".to_owned()
                        } else if next {
                            format!("安全带 已开启 (防飞出/防甩下摩托 {ok_cnt}/2 项)")
                        } else {
                            format!("安全带 已关闭 (已恢复碰撞弹出 {ok_cnt}/2 项)")
                        }
                    },
                );
                if ok {
                    self.veh_seatbelt = next;
                }
            }
            Row::VehDoorLock => {
                let next = !self.veh_door_lock;
                let track_arc = Arc::clone(&self.door_lock_track);
                let ok = self.enqueue_native_action(
                    "正在主线程同步锁车防拉...",
                    move |inv| {
                        let Some(ped) = invoke_player_ped(inv) else {
                            return "锁车防拉失败: 未取到主角(未进世界)".to_owned();
                        };
                        let veh_opt = invoke_ped_vehicle(inv, ped);
                        let (ok_cnt, locked_now) =
                            sync_veh_door_lock(inv, ped, veh_opt, next, &track_arc);
                        if ok_cnt == 0 {
                            "锁车防拉失败: 原生调用不可用".to_owned()
                        } else if next {
                            if locked_now {
                                "锁车防拉 已开启 (车门已锁 + 防拽出，下车自动解锁)".to_owned()
                            } else {
                                "锁车防拉 已待命 (防拽已开，上车自动锁门)".to_owned()
                            }
                        } else {
                            "锁车防拉 已关闭 (车门已解锁，防拽标志已还原)".to_owned()
                        }
                    },
                );
                if ok {
                    self.veh_door_lock = next;
                }
            }
            // ---- Page 3: Skills / Attributes / Vitals ----
            Row::SkillAccuracy => {
                let next = !self.skill_accuracy;
                let ok = self.enqueue_native_action(
                    "正在主线程设置射击精准...",
                    move |inv| {
                        let mut ret = [0u64; 4];
                        let Some(ped) = invoke_player_ped(inv) else {
                            return "射击精准失败: 未取到主角(未进世界)".to_owned();
                        };
                        let acc = if next { 100u64 } else { 50u64 };
                        let floor = if next { 1.0_f32 } else { 0.0_f32 };
                        let ok1 = inv.invoke(
                            native_hash::SET_PED_ACCURACY,
                            &[ped[0], ped[1], acc],
                            &mut ret,
                        );
                        let ok2 = inv.invoke(
                            native_hash::SET_PLAYER_LOCAL_ACCURACY_FLOOR_MODIFIER,
                            &[0, f32_arg(floor)],
                            &mut ret,
                        );
                        if ok1 || ok2 {
                            if next {
                                "射击精准 已开启 (主线程已写100精准+下限)".to_owned()
                            } else {
                                "射击精准 已关闭 (主线程已恢复初始)".to_owned()
                            }
                        } else {
                            "射击精准失败: 原生调用不可用".to_owned()
                        }
                    },
                );
                if ok {
                    self.skill_accuracy = next;
                }
            }
            Row::SkillStaminaDrain => {
                let next = !self.skill_stamina_drain;
                let bridge_ready = matches!(trainer_bridge::state(), BridgeState::Ready(_));
                if !self.verified.stamina && !bridge_ready {
                    let _ = self.require_bridge_ready();
                    return;
                }
                self.skill_stamina_drain = next;
                if next && self.verified.stamina {
                    let _ = self.apply_stamina_full();
                }
                let live_st = self.live_stamina();
                let verified_stamina = self.verified.stamina;
                if bridge_ready {
                    let _ = self.enqueue_native_action(
                        "正在主线程同步体力零耗...",
                        move |inv| {
                            let mut ret = [0u64; 4];
                            let Some(ped) = invoke_player_ped(inv) else {
                                return if next {
                                    "体力零耗 已开(纯内存待命, 未取到主角)".to_owned()
                                } else {
                                    "体力零耗 已关闭".to_owned()
                                };
                            };
                            let dep = if next { 0.0_f32 } else { 1.0_f32 };
                            let rec = if next { 10.0_f32 } else { 1.0_f32 };
                            let mut ok_cnt = 0usize;
                            if inv.invoke(
                                native_hash::SET_STAMINA_DEPLETION_MULTIPLIER,
                                &[ped[0], ped[1], f32_arg(dep)],
                                &mut ret,
                            ) {
                                ok_cnt += 1;
                            }
                            if inv.invoke(
                                native_hash::SET_STAMINA_RECHARGE_MULTIPLIER,
                                &[ped[0], ped[1], f32_arg(rec)],
                                &mut ret,
                            ) {
                                ok_cnt += 1;
                            }
                            if next
                                && inv.invoke(
                                    native_hash::RESTORE_PED_STAMINA,
                                    &[ped[0], ped[1], f32_arg(100.0)],
                                    &mut ret,
                                )
                            {
                                ok_cnt += 1;
                            }
                            if ok_cnt == 0 {
                                if next && verified_stamina {
                                    "体力零耗 原生调用不可用 (已降级纯内存锁满)".to_owned()
                                } else {
                                    "体力零耗失败: 原生调用不可用".to_owned()
                                }
                            } else if next {
                                format!("体力零耗 已开启 (纯内存锁满+原生写入{ok_cnt}项)")
                            } else {
                                format!("体力零耗 已关闭 (主线程恢复{ok_cnt}项)")
                            }
                        },
                    );
                } else if next {
                    match live_st {
                        Some((c, m)) => self.set_note(format!(
                            "体力零耗 已开启 (纯内存锁满, 实读 {c:.0}/{m:.0})"
                        )),
                        None => self.set_note("体力零耗 已待命 (等待角色进入世界)"),
                    }
                } else {
                    self.set_note("体力零耗 已关闭");
                }
            }
            Row::SkillInfBreath => {
                let next = !self.skill_inf_breath;
                let ok = self.enqueue_native_action(
                    "正在主线程设置无限闭气...",
                    move |inv| {
                        let mut ret = [0u64; 4];
                        let Some(ped) = invoke_player_ped(inv) else {
                            return "无限闭气失败: 未取到主角(未进世界)".to_owned();
                        };
                        let secs = if next { 100_000.0_f32 } else { 30.0_f32 };
                        let ok1 = inv.invoke(
                            native_hash::SET_PED_MAX_TIME_UNDERWATER,
                            &[ped[0], ped[1], f32_arg(secs)],
                            &mut ret,
                        );
                        let ok2 = inv.invoke(
                            native_hash::SET_PED_MAX_TIME_IN_WATER,
                            &[ped[0], ped[1], f32_arg(secs)],
                            &mut ret,
                        );
                        if ok1 || ok2 {
                            if next {
                                "无限闭气 已开启 (主线程已写入10万秒)".to_owned()
                            } else {
                                "无限闭气 已关闭 (主线程已恢复30秒)".to_owned()
                            }
                        } else {
                            "无限闭气失败: 原生调用不可用".to_owned()
                        }
                    },
                );
                if ok {
                    self.skill_inf_breath = next;
                }
            }
            Row::SkillMoveRate => {
                if !self.verified.teleport {
                    self.set_note("移动速度需传送校验通过: 已禁止写入");
                    return;
                }
                let n = MOVE_RATE_PRESETS.len() as isize;
                let next_idx = (self.skill_move_rate_idx as isize + dir).rem_euclid(n) as usize;
                let mult = MOVE_RATE_PRESETS[next_idx];
                self.skill_move_rate_idx = next_idx;
                self.last_foot_stride = None;
                self.live_move_mps = 0.0;
                if matches!(trainer_bridge::state(), BridgeState::Ready(_)) {
                    let anim_rate = mult.min(MOVE_RATE_NATIVE_MAX);
                    let _ = trainer_bridge::enqueue(Box::new(move |inv| {
                        let mut ret = [0u64; 4];
                        if let Some(ped) = invoke_player_ped(inv) {
                            let _ = inv.invoke(
                                native_hash::SET_PED_MOVE_RATE_OVERRIDE,
                                &[ped[0], ped[1], f32_arg(anim_rate)],
                                &mut ret,
                            );
                        }
                    }));
                }
                if mult <= 1.01 {
                    self.set_note("移动速度已重置为 1.00X (步行步移加速已关闭)");
                } else {
                    self.set_note(format!(
                        "移动速度已设为 {mult:.2}X (步行步移加速已开启)"
                    ));
                }
            }
            Row::SkillHealthRegen => {
                let next = !self.skill_health_regen;
                let target_mult = if next { 10.0_f32 } else { 1.0_f32 };
                let target_max_pct = if next { 1.0_f32 } else { -1.0_f32 };
                let bridge_ready = matches!(trainer_bridge::state(), BridgeState::Ready(_));
                if !self.verified.health && !bridge_ready {
                    let _ = self.require_bridge_ready();
                    return;
                }
                let before = self.live_health_recharge_mult();
                let direct_ok = self.verified.health
                    && self.apply_health_regen_overrides(target_mult, target_max_pct);
                let after_direct = self.live_health_recharge_mult();
                let base_opt = self.verified.health.then(|| self.image.map(|(b, _)| b)).flatten();
                let cap_verified = self.verified.health_regen_cap;
                let regen_track_arc = Arc::clone(&self.health_regen_track);
                self.skill_health_regen = next;
                self.last_health_regen_tick = next.then(Instant::now);
                let toggle_gen = {
                    let mut htr = regen_track_arc.lock().unwrap_or_else(|e| e.into_inner());
                    htr.toggle_gen = htr.toggle_gen.wrapping_add(1).max(1);
                    htr.enabled = next;
                    htr.pending_reset = !next;
                    htr.last_tick = next.then(Instant::now);
                    htr.toggle_gen
                };
                let tag = if next { "已开" } else { "已关" };
                if bridge_ready {
                    let _ = self.enqueue_native_action(
                        "正在主线程设置极速回血(倍率+100%上限)...",
                        move |inv| {
                            let prev_affected_peds = {
                                let htr = regen_track_arc.lock().unwrap_or_else(|e| e.into_inner());
                                if htr.toggle_gen != toggle_gen {
                                    return format!("极速回血{tag}: 已被新开关跳过");
                                }
                                htr.affected_peds.clone()
                            };
                            let mut ret = [0u64; 4];
                            let ok1 = inv.invoke(
                                native_hash::SET_PLAYER_HEALTH_RECHARGE_MULTIPLIER,
                                &[0, f32_arg(target_mult)],
                                &mut ret,
                            );
                            let cur_ped = invoke_player_ped(inv);
                            let inner_opt = base_opt
                                .and_then(resolve_local_ped_ecs_id)
                                .and_then(|(_, id)| resolve_health_inner(base_opt?, id));
                            let after = inner_opt
                                .and_then(|inner| read_f32(inner + HEALTH_INNER_RECHARGE_MULT_OFF))
                                .filter(|v| v.is_finite());
                            let (ok, cap_ok) = if next {
                                let ok2_cur = cur_ped.is_some_and(|ped| {
                                    inv.invoke(
                                        native_hash::SET_PLAYER_HEALTH_RECHARGE_MAX_PERCENT,
                                        &[ped[0], ped[1], f32_arg(target_max_pct)],
                                        &mut ret,
                                    )
                                });
                                if let Some(ped) = cur_ped {
                                    let mut htr =
                                        regen_track_arc.lock().unwrap_or_else(|e| e.into_inner());
                                    if htr.toggle_gen == toggle_gen && htr.enabled {
                                        htr.record_affected_ped(ped);
                                    }
                                }
                                let cap_ok = if cap_verified && let Some(inner) = inner_opt {
                                    read_health_regen_cap_raw(inner)
                                        .is_some_and(|v| (v - target_max_pct).abs() <= 0.1)
                                } else {
                                    ok2_cur
                                };
                                (ok1 && ok2_cur, cap_ok)
                            } else {
                                let mut targets = prev_affected_peds;
                                if let Some(ped) = cur_ped
                                    && !targets.contains(&ped)
                                {
                                    targets.push(ped);
                                }
                                let mut remaining = Vec::new();
                                for target_ped in targets {
                                    let ok_cap_native = inv.invoke(
                                        native_hash::SET_PLAYER_HEALTH_RECHARGE_MAX_PERCENT,
                                        &[target_ped[0], target_ped[1], f32_arg(-1.0)],
                                        &mut ret,
                                    );
                                    let ped_cap_ok = if cur_ped == Some(target_ped)
                                        && cap_verified
                                        && let Some(inner) = inner_opt
                                    {
                                        read_health_regen_cap_raw(inner).is_some_and(|v| v < 0.0)
                                    } else {
                                        ok_cap_native
                                    };
                                    if !ped_cap_ok {
                                        remaining.push(target_ped);
                                    }
                                }
                                let cap_ok = remaining.is_empty() && cur_ped.is_some();
                                let mult_ok =
                                    after.map_or(ok1, |a| (a - target_mult).abs() <= 0.1);
                                {
                                    let mut htr =
                                        regen_track_arc.lock().unwrap_or_else(|e| e.into_inner());
                                    if htr.toggle_gen == toggle_gen && !htr.enabled {
                                        htr.affected_peds = remaining;
                                        if mult_ok
                                            && let Some(ped) = cur_ped
                                        {
                                            htr.mult_dirty_peds.retain(|p| *p != ped);
                                        }
                                        if mult_ok && cap_ok {
                                            htr.pending_reset = false;
                                        }
                                    }
                                }
                                (ok1 && cap_ok, cap_ok)
                            };
                            match after {
                                Some(a) if (a - target_mult).abs() <= 0.1 && cap_ok => {
                                    if next {
                                        match before {
                                            Some(b) => format!(
                                                "极速回血{tag}: {b:.1}X->{a:.1}X + 破除半血上限 + 实战持续回血"
                                            ),
                                            None => format!(
                                                "极速回血{tag}: {a:.1}X + 破除半血上限 + 实战持续回血"
                                            ),
                                        }
                                    } else {
                                        format!("极速回血{tag}: 已还原 {a:.1}X 与默认回血上限")
                                    }
                                }
                                Some(a) if (a - target_mult).abs() <= 0.1 => {
                                    if next {
                                        format!("极速回血{tag}: {a:.1}X 已写入 (上限待主线程同步)")
                                    } else {
                                        format!("极速回血{tag}: 倍率已还原, 正在重试恢复回血上限")
                                    }
                                }
                                Some(a) => match before {
                                    Some(b) => format!(
                                        "极速回血未生效: {b:.1}X->{a:.1}X (目标 {target_mult:.1}X)"
                                    ),
                                    None => format!(
                                        "极速回血未生效: 实读 {a:.1}X (目标 {target_mult:.1}X)"
                                    ),
                                },
                                None if ok => {
                                    format!("极速回血{tag}: 主线程已设 {target_mult:.1}X (无内存回读)")
                                }
                                None => "极速回血失败: 原生调用不可用/无内存回读".to_owned(),
                            }
                        },
                    );
                } else {
                    let cap_restored = if cap_verified {
                        base_opt
                            .and_then(resolve_local_ped_ecs_id)
                            .and_then(|(_, id)| resolve_health_inner(base_opt?, id))
                            .and_then(read_health_regen_cap_raw)
                            .is_some_and(|v| if next { (v - 1.0).abs() <= 0.1 } else { v < 0.0 })
                    } else {
                        // Without cap AOB, pure-memory mode never wrote `+0x84`, so only clear if
                        // no previous bridge session lifted any ped's cap.
                        regen_track_arc
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .affected_peds
                            .is_empty()
                    };
                    if !next && direct_ok && cap_restored {
                        let mut htr = regen_track_arc.lock().unwrap_or_else(|e| e.into_inner());
                        if htr.toggle_gen == toggle_gen && !htr.enabled && htr.affected_peds.is_empty()
                        {
                            htr.pending_reset = false;
                        }
                    }
                    match after_direct {
                        Some(a) if direct_ok && (a - target_mult).abs() <= 0.1 && cap_restored => {
                            if next {
                                self.set_note(format!(
                                    "极速回血{tag}: {a:.1}X + 100%上限 + 实战持续回血(纯内存)"
                                ));
                            } else {
                                self.set_note(format!("极速回血{tag}: 已还原 {a:.1}X 与默认上限"));
                            }
                        }
                        Some(a) => match before {
                            Some(b) => self.set_note(format!(
                                "极速回血未生效: {b:.1}X->{a:.1}X (目标 {target_mult:.1}X)"
                            )),
                            None => self.set_note(format!(
                                "极速回血未生效: 实读 {a:.1}X (目标 {target_mult:.1}X)"
                            )),
                        },
                        None if !direct_ok => {
                            self.set_note("极速回血 已待命 (等待角色进入世界)");
                        }
                        None => {
                            self.set_note("极速回血写入失败 (内存保护或无法回读)");
                        }
                    }
                }
            }
            Row::SkillFocus => {
                if !self.require_bridge_ready() {
                    return;
                }
                self.skill_focus = !self.skill_focus;
                if self.skill_focus {
                    let snap_arc = Arc::clone(&self.native_snap);
                    let _ = self.enqueue_native_action(
                        "正在主线程充能特殊技能...",
                        move |inv| {
                            let Some(ped) = invoke_player_ped(inv) else {
                                return "特殊技能待命: 未取到主角(未进世界)".to_owned();
                            };
                            let (before, after, ok_calls) =
                                fill_special_ability_with_readback(inv, ped);
                            if let Ok(mut s) = snap_arc.lock() {
                                s.special_charge = after;
                            }
                            match (before, after) {
                                (Some(b), Some(a)) => format!(
                                    "特殊技能自动充能已开: {}->{}",
                                    format_charge_val(b),
                                    format_charge_val(a)
                                ),
                                (None, Some(a)) => {
                                    format!("特殊技能自动充能已开: 实读 {}", format_charge_val(a))
                                }
                                _ if ok_calls > 0 => "特殊技能自动充能已开 (主线程已写入)".to_owned(),
                                _ => "特殊技能失败: 原生调用不可用".to_owned(),
                            }
                        },
                    );
                } else {
                    self.set_note("特殊技能自动充能 已关闭");
                }
            }
            Row::SkillMaxHealth => {
                let n = MAX_HEALTH_PRESETS.len() as isize;
                self.skill_max_health_idx =
                    (self.skill_max_health_idx as isize + dir).rem_euclid(n) as usize;
                let hp = MAX_HEALTH_PRESETS[self.skill_max_health_idx];
                self.set_note(format!("血量上限已选: {hp} (按回车纯内存直改生效)"));
            }
            Row::SkillMaxAll | Row::AttrMuscle | Row::VitalsRestore => {}
            Row::AttrSelect => {
                let n = ATTR_SLOT_COUNT as isize;
                self.attr_selected_idx =
                    (self.attr_selected_idx as isize + dir).rem_euclid(n) as usize;
                self.sync_attr_desired_from_slot();
                let idx = self.attr_selected_idx;
                let tag = attr_slot_label(idx);
                if let Some(info) = self.live_attr_slot(idx) {
                    self.set_note(format!(
                        "已选槽#{idx:02} {tag}: 基{} 上限{}",
                        info.base_rank,
                        info.effective_max_rank()
                    ));
                } else {
                    self.set_note(format!("已选槽#{idx:02} {tag} (未分配/无数据)"));
                }
            }
            Row::AttrApply => {
                let max_cap = self
                    .live_attr_slot(self.attr_selected_idx)
                    .map(AttrSlotInfo::effective_max_rank)
                    .filter(|&m| m > 0)
                    .unwrap_or(100);
                let step = if dir > 0 { 10 } else { -10 };
                self.attr_desired_rank = (self.attr_desired_rank + step).clamp(0, max_cap);
                self.set_note(format!(
                    "属性槽 #{:02} 目标等级设为 {} (有效上限 {})",
                    self.attr_selected_idx, self.attr_desired_rank, max_cap
                ));
            }
            Row::VitalsLock => {
                if !self.require_bridge_ready() {
                    return;
                }
                self.vitals_lock = !self.vitals_lock;
                self.set_note(if self.vitals_lock {
                    "体征锁定 已开启 (保活体征 0-5)"
                } else {
                    "体征锁定 已关闭"
                });
            }
            Row::CrimeProfileJason => {
                let n = CRIME_PROFILE_PRESETS.len();
                self.crime_jason_idx = if dir > 0 {
                    (self.crime_jason_idx + 1) % n
                } else {
                    (self.crime_jason_idx + n - 1) % n
                };
                let (lbl, sc) = CRIME_PROFILE_PRESETS[self.crime_jason_idx];
                self.set_note(format!("杰森犯罪侧写预设 -> {lbl} ({sc:+.0}), 按回车立即写入"));
            }
            Row::CrimeProfileLucia => {
                let n = CRIME_PROFILE_PRESETS.len();
                self.crime_lucia_idx = if dir > 0 {
                    (self.crime_lucia_idx + 1) % n
                } else {
                    (self.crime_lucia_idx + n - 1) % n
                };
                let (lbl, sc) = CRIME_PROFILE_PRESETS[self.crime_lucia_idx];
                self.set_note(format!("露西娅犯罪侧写预设 -> {lbl} ({sc:+.0}), 按回车立即写入"));
            }
            Row::ScanType => {
                self.scan_kind = self.scan_kind.toggle();
                if self.scan_kind == ScanKind::Int32
                    && let Some(dot) = self.target_input.find('.')
                {
                    self.target_input.truncate(dot);
                }
                self.cancel_active_scan();
                self.candidates.clear();
                self.candidates_kind = None;
                self.candidates_ctx = None;
                self.scan_status = "空闲".to_owned();
                self.clamp_cursor();
                self.set_note(format!("数值类型已切换为 {} (已清空候选)", self.scan_kind.label()));
            }
            Row::ScanTarget => {
                let cur = ScanValue::parse(self.scan_kind, &self.target_input).unwrap_or(
                    match self.scan_kind {
                        ScanKind::Int32 => ScanValue::Int32(0),
                        ScanKind::Float => ScanValue::Float(0.0),
                    },
                );
                let step_i = if dir > 0 { 10 } else { -10 };
                let step_f = if dir > 0 { 10.0 } else { -10.0 };
                let next = cur.add_delta(step_i, step_f);
                self.target_input = next.format_short();
                self.changed = true;
            }
            Row::ScanNew | Row::ScanNext => {}
            Row::ScanAction => {
                self.hit_action = self.hit_action.step(dir);
                self.changed = true;
            }
            Row::ScanHit(i) => {
                let act = if dir < 0 {
                    HitAction::ToggleFreeze
                } else {
                    HitAction::Add10k
                };
                self.apply_hit_action(i, act);
            }
        }
    }

    fn activate_row(&mut self, row: Row) {
        match row {
            Row::TabSwitch => {
                let next = self.tab.step(1);
                self.switch_tab(next);
            }
            Row::TimeScale => {
                if !self.verified.time_scale {
                    self.set_note("时间流速未通过校验: 已禁止写入");
                    return;
                }
                self.time_scale_idx = 3; // reset 1.00x
                if self.apply_time_scale() {
                    self.set_note("时间流速已重置为 1.00X");
                } else {
                    self.set_note("时间流速写入失败");
                }
            }
            Row::ClockTime => {
                if !self.verified.clock {
                    self.set_note("游戏时间未通过校验: 已禁止写入");
                    return;
                }
                let (h, m, name) = CLOCK_PRESETS[self.clock_preset_idx];
                self.clock_preset_idx = (self.clock_preset_idx + 1) % CLOCK_PRESETS.len();
                if self.write_clock_hm(h, m) {
                    self.set_note(format!("时间已跳转到 {name}"));
                } else {
                    self.set_note("游戏时间写入失败");
                }
            }
            Row::ClockFreeze => self.adjust_row(Row::ClockFreeze, 1),
            Row::Weather => {
                if !self.verified.weather {
                    self.set_note("天气控制未通过校验: 已禁止写入");
                    return;
                }
                self.weather_forced = None;
                let _ = self.apply_weather_with_note(true);
            }
            Row::SnowMode => {
                if !self.verified.snow_falling {
                    self.set_note("降雪组合未通过校验: 已禁止写入");
                    return;
                }
                if self.snow_fall_idx == 0 && self.snow_depth_idx == 0 {
                    self.snow_fall_idx = SNOW_FALL_DEFAULT_ACTIVE;
                    self.snow_depth_idx = SNOW_DEPTH_DEFAULT_ACTIVE;
                } else {
                    self.snow_fall_idx = 0;
                    self.snow_depth_idx = 0;
                }
                let _ = self.apply_snow_mode(true);
            }
            Row::SnowFallRate => {
                if !self.verified.snow_falling {
                    self.set_note("飘雪等级未通过校验: 已禁止写入");
                    return;
                }
                self.snow_fall_idx = if self.snow_fall_idx == 0 {
                    SNOW_FALL_DEFAULT_ACTIVE
                } else {
                    0
                };
                let _ = self.apply_snow_mode(true);
            }
            Row::SnowDepth => {
                if !self.verified.snow_falling {
                    self.set_note("积雪厚度未通过校验: 已禁止写入");
                    return;
                }
                self.snow_depth_idx = if self.snow_depth_idx == 0 {
                    SNOW_DEPTH_DEFAULT_ACTIVE
                } else {
                    0
                };
                let _ = self.apply_snow_mode(true);
            }
            Row::SnowTrackMode => {
                self.snow_trail.clear();
                self.sync_snow_trail_params();
                self.set_note("已清除当前积雪压迹");
            }
            Row::GodMode => {
                if !self.verified.health {
                    self.set_note("无敌锁血未通过校验: 已禁止写入");
                    return;
                }
                let ok = self.apply_health_full();
                self.set_note(if ok {
                    "血量已立刻回满"
                } else {
                    "当前无法读取角色血量"
                });
            }
            Row::InfStamina => {
                if !self.verified.stamina {
                    self.set_note("无限体力未通过校验: 已禁止写入");
                    return;
                }
                let ok = self.apply_stamina_full();
                self.set_note(if ok {
                    "体力已立刻回满"
                } else {
                    "当前无法读取角色体力"
                });
            }
            Row::MaxArmor => {
                if !self.verified.armor {
                    self.set_note("满护甲值未通过校验: 已禁止写入");
                    return;
                }
                let ok = self.apply_armor_full();
                self.set_note(if ok {
                    "护甲已立刻回满"
                } else {
                    "当前无法读取角色护甲"
                });
            }
            Row::Wanted => {
                if !self.verified.wanted && !self.verified.wanted_native {
                    self.set_note("通缉星级未通过校验: 已禁止写入");
                    return;
                }
                let _ = self.apply_wanted_mode(true);
            }
            Row::TpSlot | Row::TpLoad => {
                let idx = self.tp_book.selected_slot + 1;
                if let Some(pos) = self.tp_book.selected_pos() {
                    let _ = self.execute_teleport(pos, true);
                } else {
                    self.set_note(format!("槽位{idx} 为空，请先保存当前位置"));
                }
            }
            Row::TpSave => {
                if !self.verified.coords {
                    self.set_note("世界坐标未通过校验，无法保存");
                    return;
                }
                if let Some((pos, in_veh)) = self.live_world_pos() {
                    if self.tp_book.save_current_slot(pos) {
                        self.set_tp_inputs_from(pos);
                        let idx = self.tp_book.selected_slot + 1;
                        let tag = if in_veh { "载具" } else { "步行" };
                        self.set_note(format!("已存至槽位{idx}[{tag}] ({})", pos.format_compact()));
                    } else {
                        self.set_note("当前坐标越界，拒绝保存");
                    }
                } else {
                    self.set_note("尚未进入游戏世界，无法读取当前坐标");
                }
            }
            Row::TpUndo => {
                let Some(prev) = self.tp_book.peek_undo() else {
                    self.set_note("尚无撤销传送记录");
                    return;
                };
                if self.execute_teleport(prev, false) {
                    let _ = self.tp_book.pop_undo();
                }
            }
            Row::TpSafeLift => self.adjust_row(Row::TpSafeLift, 1),
            Row::TpStep => {
                if !self.verified.coords {
                    self.set_note("世界坐标未通过校验，无法读取");
                    return;
                }
                if self.load_current_pos_into_inputs() {
                    self.set_note("已将当前实时坐标填入目标 X/Y/Z");
                } else {
                    self.set_note("尚未进入游戏世界，无法读取当前坐标");
                }
            }
            Row::TpInputX | Row::TpInputY | Row::TpInputZ | Row::TpGo => {
                let Some(target) = self.parse_tp_inputs() else {
                    self.set_note("目标坐标 X/Y/Z 格式无效或超出安全范围");
                    return;
                };
                let _ = self.execute_teleport(target, true);
            }
            // ---- Page 2: Cash / Ammo / Vehicle ----
            Row::CashTarget => self.adjust_row(Row::CashTarget, 1),
            Row::CashPreset => {
                let _ = self.apply_cash_preset();
            }
            Row::InfAmmoClip => self.adjust_row(Row::InfAmmoClip, 1),
            Row::AutoRefillAmmo => self.adjust_row(Row::AutoRefillAmmo, 1),
            Row::RefillAllAmmo => {
                let _ = self.enqueue_native_action(
                    "正在主线程补满弹药...",
                    |inv| {
                        let mut ret = [0u64; 4];
                        let Some(ped) = invoke_player_ped(inv) else {
                            return "补满弹药失败: 未取到主角(未进世界)".to_owned();
                        };
                        let mut ok_cnt = 0usize;
                        if inv.invoke(
                            native_hash::REFILL_AMMO_IN_CURRENT_PED_WEAPON,
                            &[ped[0], ped[1]],
                            &mut ret,
                        ) {
                            ok_cnt += 1;
                        }
                        // Also resolve current weapon's ammo type on an 8-byte aligned stack slot
                        // (`u64` safely accommodates both 32-bit and 64-bit RAGE `scrValue*` out-params).
                        let mut cur_weapon_slot: u64 = 0;
                        let weapon_ptr = (&mut cur_weapon_slot as *mut u64) as u64;
                        if inv.invoke(
                            native_hash::GET_CURRENT_PED_WEAPON,
                            &[ped[0], ped[1], weapon_ptr, 0, 1],
                            &mut ret,
                        ) {
                            let cur_weapon = cur_weapon_slot as u32;
                            if cur_weapon != 0
                                && inv.invoke(
                                    native_hash::GET_PED_AMMO_TYPE_FROM_WEAPON,
                                    &[ped[0], ped[1], u64::from(cur_weapon)],
                                    &mut ret,
                                )
                            {
                                let ammo_type = ret[0] as u32;
                                if ammo_type != 0
                                    && inv.invoke(
                                        native_hash::SET_PED_AMMO_BY_TYPE,
                                        &[ped[0], ped[1], u64::from(ammo_type), 999, 0],
                                        &mut ret,
                                    )
                                {
                                    ok_cnt += 1;
                                }
                            }
                        }
                        for ammo_hash in native_hash::AMMO_TYPE_HASHES {
                            if inv.invoke(
                                native_hash::SET_PED_AMMO_BY_TYPE,
                                &[ped[0], ped[1], u64::from(ammo_hash), 999, 0],
                                &mut ret,
                            ) {
                                ok_cnt += 1;
                            }
                        }
                        if ok_cnt > 0 {
                            format!("补满弹药完成 (主线程写入 {ok_cnt} 项)")
                        } else {
                            "补满弹药失败: 原生调用不可用".to_owned()
                        }
                    },
                );
            }
            Row::VehCombo => self.adjust_row(Row::VehCombo, 1),
            Row::VehMaxTune => self.adjust_row(Row::VehMaxTune, 1),
            Row::VehAutoDrive => {
                let next_idx = if self.veh_auto_drive_idx == 0 {
                    self.veh_auto_drive_last_idx.clamp(1, AUTO_DRIVE_PRESETS.len() - 1)
                } else {
                    0
                };
                self.set_auto_drive_idx(next_idx);
            }
            Row::VehSummon => self.summon_player_vehicle(None),
            Row::VehInfFuel => self.adjust_row(Row::VehInfFuel, 1),
            Row::VehGod => self.adjust_row(Row::VehGod, 1),
            Row::VehRepair => {
                let _ = self.enqueue_native_action(
                    "正在主线程修复载具...",
                    |inv| {
                        let mut ret = [0u64; 4];
                        let Some(ped) = invoke_player_ped(inv) else {
                            return "修车失败: 未取到主角(未进世界)".to_owned();
                        };
                        let Some(veh) = invoke_ped_vehicle(inv, ped) else {
                            return "修车失败: 当前未乘载具".to_owned();
                        };
                        let mut ok_cnt = 0usize;
                        if inv.invoke(native_hash::SET_VEHICLE_FIXED, &[veh[0], veh[1]], &mut ret) {
                            ok_cnt += 1;
                        }
                        if inv.invoke(
                            native_hash::SET_VEHICLE_ENGINE_HEALTH,
                            &[veh[0], veh[1], f32_arg(1.0)],
                            &mut ret,
                        ) {
                            ok_cnt += 1;
                        }
                        if inv.invoke(
                            native_hash::SET_VEHICLE_BODY_HEALTH,
                            &[veh[0], veh[1], f32_arg(1.0)],
                            &mut ret,
                        ) {
                            ok_cnt += 1;
                        }
                        if inv.invoke(
                            native_hash::SET_VEHICLE_PETROL_TANK_HEALTH,
                            &[veh[0], veh[1], f32_arg(1.0)],
                            &mut ret,
                        ) {
                            ok_cnt += 1;
                        }
                        if inv.invoke(
                            native_hash::SET_VEHICLE_FUEL_FRACTION,
                            &[veh[0], veh[1], f32_arg(1.0)],
                            &mut ret,
                        ) {
                            ok_cnt += 1;
                        }
                        for tyre in 0..8u64 {
                            if inv.invoke(
                                native_hash::SET_VEHICLE_TYRE_FIXED,
                                &[veh[0], veh[1], tyre],
                                &mut ret,
                            ) {
                                ok_cnt += 1;
                            }
                        }
                        if inv.invoke(
                            native_hash::SET_VEHICLE_DIRT_LEVEL,
                            &[veh[0], veh[1], f32_arg(0.0)],
                            &mut ret,
                        ) {
                            ok_cnt += 1;
                        }
                        if inv.invoke(
                            native_hash::WASH_DECALS_FROM_VEHICLE,
                            &[veh[0], veh[1], f32_arg(1.0)],
                            &mut ret,
                        ) {
                            ok_cnt += 1;
                        }
                        if inv.invoke(
                            native_hash::REMOVE_DECALS_FROM_VEHICLE,
                            &[veh[0], veh[1]],
                            &mut ret,
                        ) {
                            ok_cnt += 1;
                        }
                        if ok_cnt == 0 {
                            "修车失败: 原生调用不可用".to_owned()
                        } else {
                            format!("载具已修复/清洗 (主线程写入 {ok_cnt} 项)")
                        }
                    },
                );
            }
            Row::VehFlip => {
                let _ = self.enqueue_native_action("正在主线程翻正载具...", |inv| {
                    let mut ret = [0u64; 4];
                    let Some(ped) = invoke_player_ped(inv) else {
                        return "翻正失败: 未取到主角(未进世界)".to_owned();
                    };
                    let Some(veh) = invoke_ped_vehicle(inv, ped) else {
                        return "翻正失败: 当前未乘载具".to_owned();
                    };
                    let ok = inv.invoke(
                        native_hash::SET_VEHICLE_ON_GROUND_PROPERLY,
                        &[veh[0], veh[1], 1, 0, 0],
                        &mut ret,
                    );
                    if ok {
                        "载具已翻正落地 (主线程已完成)".to_owned()
                    } else {
                        "翻正失败: 原生调用不可用".to_owned()
                    }
                });
            }
            Row::VehPower => {
                self.veh_power_idx = 1; // reset 1.0x
                let max_tune_on = self.veh_max_tune;
                let track_arc = Arc::clone(&self.max_tune_track);
                let veh_phys_base = self.verified.veh_phys.then(|| self.image.map(|(b, _)| b)).flatten();
                let keep_god = self.veh_god;
                let keep_inf_fuel = self.veh_inf_fuel;
                let _ = self.enqueue_native_action("正在重置引擎倍增 1.0X...", move |inv| {
                    let Some(ped) = invoke_player_ped(inv) else {
                        return "引擎倍增已重置为 1.0X".to_owned();
                    };
                    if max_tune_on {
                        let (_ok_cnt, effects, probe) = sync_veh_max_tune(
                            inv,
                            ped,
                            true,
                            veh_phys_base,
                            1.0,
                            true,
                            keep_god,
                            keep_inf_fuel,
                            &track_arc,
                        );
                        return if effects.any() {
                            "引擎倍增已重置为 1.0X (已同步座驾满配)".to_owned()
                        } else if probe == DrivenVehProbe::NotDriving {
                            "引擎倍增已重置为 1.0X (当前未乘载具)".to_owned()
                        } else {
                            "引擎倍增重置失败: 原生调用不可用".to_owned()
                        };
                    }
                    let Some(veh) = invoke_ped_vehicle(inv, ped) else {
                        return "引擎倍增已重置为 1.0X (当前未乘载具)".to_owned();
                    };
                    let ok = apply_veh_power_f0(
                        inv,
                        veh,
                        veh_phys_base,
                        veh_power_mult_to_cheat_f0(1.0),
                    );
                    if ok {
                        "引擎倍增已重置为 1.0X (主线程已写入)".to_owned()
                    } else {
                        "引擎倍增重置失败: 原生调用不可用".to_owned()
                    }
                });
            }
            Row::VehBoost => {
                let spd = VEH_BOOST_PRESETS[self.veh_boost_idx];
                let _ = self.enqueue_native_action("正在主线程执行前冲...", move |inv| {
                    let mut ret = [0u64; 4];
                    let Some(ped) = invoke_player_ped(inv) else {
                        return "前冲失败: 未取到主角(未进世界)".to_owned();
                    };
                    let Some(veh) = invoke_ped_vehicle(inv, ped) else {
                        return "前冲失败: 当前未乘载具".to_owned();
                    };
                    let ok = inv.invoke(
                        native_hash::SET_VEHICLE_FORWARD_SPEED,
                        &[veh[0], veh[1], f32_arg(spd), 0],
                        &mut ret,
                    );
                    if !ok {
                        "前冲失败: 原生调用不可用".to_owned()
                    } else if spd <= 0.1 {
                        "载具急停完成 (0m/s)".to_owned()
                    } else {
                        format!("载具已前冲加速至 {spd:.0}m/s")
                    }
                });
            }
            Row::VehLights => self.adjust_row(Row::VehLights, 1),
            Row::VehSeatbelt => self.adjust_row(Row::VehSeatbelt, 1),
            Row::VehDoorLock => self.adjust_row(Row::VehDoorLock, 1),
            // ---- Page 3: Skills / Attributes / Vitals ----
            Row::SkillAccuracy => self.adjust_row(Row::SkillAccuracy, 1),
            Row::SkillStaminaDrain => self.adjust_row(Row::SkillStaminaDrain, 1),
            Row::SkillInfBreath => self.adjust_row(Row::SkillInfBreath, 1),
            Row::SkillMoveRate => {
                self.skill_move_rate_idx = 0; // reset 1.00x
                self.last_foot_stride = None;
                self.live_move_mps = 0.0;
                if matches!(trainer_bridge::state(), BridgeState::Ready(_)) {
                    let _ = trainer_bridge::enqueue(Box::new(|inv| {
                        let mut ret = [0u64; 4];
                        if let Some(ped) = invoke_player_ped(inv) {
                            let _ = inv.invoke(
                                native_hash::SET_PED_MOVE_RATE_OVERRIDE,
                                &[ped[0], ped[1], f32_arg(1.0)],
                                &mut ret,
                            );
                        }
                    }));
                }
                self.set_note("移动速度已重置为 1.00X (步行步移加速已关闭)");
            }
            Row::SkillHealthRegen => self.adjust_row(Row::SkillHealthRegen, 1),
            Row::SkillFocus => {
                let snap_arc = Arc::clone(&self.native_snap);
                let _ = self.enqueue_native_action("正在主线程瞬间充能特殊技能...", move |inv| {
                    let Some(ped) = invoke_player_ped(inv) else {
                        return "特殊技能失败: 未取到主角(未进世界)".to_owned();
                    };
                    let (before, after, ok_calls) = fill_special_ability_with_readback(inv, ped);
                    if let Ok(mut s) = snap_arc.lock() {
                        s.special_charge = after;
                    }
                    match (before, after) {
                        (Some(b), Some(a)) => format!(
                            "特殊技能充能: {}->{} (主线程回读)",
                            format_charge_val(b),
                            format_charge_val(a)
                        ),
                        (None, Some(a)) => format!("特殊技能已充能: 实读 {}", format_charge_val(a)),
                        _ if ok_calls > 0 => "特殊技能已写入 (该主角无可读技能槽)".to_owned(),
                        _ => "特殊技能失败: 原生调用不可用".to_owned(),
                    }
                });
            }
            Row::SkillMaxHealth => {
                if !self.verified.health {
                    self.set_note("血量上限未通过校验: 已禁止写入");
                    return;
                }
                let hp = MAX_HEALTH_PRESETS[self.skill_max_health_idx] as f32;
                let before = self.live_health();
                if self.apply_max_health(hp) {
                    let after = self.live_health();
                    match (before, after) {
                        (Some((_, bmax)), Some((acur, amax))) => self.set_note(format!(
                            "血量上限已改: {bmax:.0}->{amax:.0} (实读 {acur:.0}/{amax:.0})"
                        )),
                        (None, Some((acur, amax))) => {
                            self.set_note(format!("血量上限已设为 {amax:.0} (实读 {acur:.0}/{amax:.0})"))
                        }
                        _ => self.set_note(format!("血量上限已写入 {hp:.0}, 但回读失败")),
                    }
                } else {
                    self.set_note("血量上限写入失败 (未进世界或内存不可写)");
                }
            }
            Row::SkillMaxAll => {
                // Collect all positive verified protagonist attribute slots (core stats, caps, muscle, shooting),
                // strictly clamped to each allocated slot's engine ceiling (never touching negative statuses).
                let mut core_targets: Vec<(usize, i32)> = Vec::new();
                if self.verified.attr_comp {
                    for idx in [
                        ATTR_IDX_HEALTH,
                        ATTR_IDX_STAMINA,
                        ATTR_IDX_MELEE_STAMINA,
                        ATTR_IDX_SPECIAL_ABILITY,
                        ATTR_IDX_MUSCLE,
                        ATTR_IDX_HEALTH_MAX,
                        ATTR_IDX_STAMINA_MAX,
                        ATTR_IDX_MELEE_STAMINA_MAX,
                        ATTR_IDX_SPECIAL_ABILITY_MAX,
                        ATTR_IDX_SHOOTING,
                    ] {
                        if let Some(info) = self.live_attr_slot(idx)
                            && let Some(cap) = clamp_attr_target(info.effective_max_rank(), info)
                        {
                            core_targets.push((idx, cap));
                        }
                    }
                }
                if core_targets.is_empty() {
                    let muscle_cap = self
                        .live_attr_slot(ATTR_IDX_MUSCLE)
                        .and_then(|i| clamp_attr_target(i.effective_max_rank(), i))
                        .unwrap_or(100);
                    core_targets.push((ATTR_IDX_MUSCLE, muscle_cap));
                }
                let base_attr = self
                    .verified
                    .attr_comp
                    .then(|| self.image.map(|(b, _)| b))
                    .flatten();
                let snap_arc = Arc::clone(&self.native_snap);
                let regen_track_arc = Arc::clone(&self.health_regen_track);
                let (prev_regen_track, regen_gen) = {
                    let mut htr = regen_track_arc.lock().unwrap_or_else(|e| e.into_inner());
                    let prev = htr.clone();
                    htr.toggle_gen = htr.toggle_gen.wrapping_add(1).max(1);
                    htr.enabled = true;
                    htr.pending_reset = false;
                    htr.last_tick = Some(Instant::now());
                    (prev, htr.toggle_gen)
                };
                let ok = self.enqueue_native_action(
                    "正在主线程执行一键全满...",
                    move |inv| {
                        let mut ret = [0u64; 4];
                        let Some(ped) = invoke_player_ped(inv) else {
                            return "一键全满失败: 未取到主角(未进世界)".to_owned();
                        };
                        let _ = inv.invoke(native_hash::SET_PED_ACCURACY, &[ped[0], ped[1], 100], &mut ret);
                        let _ = inv.invoke(
                            native_hash::SET_PLAYER_LOCAL_ACCURACY_FLOOR_MODIFIER,
                            &[0, f32_arg(1.0)],
                            &mut ret,
                        );
                        let _ = inv.invoke(
                            native_hash::SET_STAMINA_DEPLETION_MULTIPLIER,
                            &[ped[0], ped[1], f32_arg(0.0)],
                            &mut ret,
                        );
                        let _ = inv.invoke(
                            native_hash::SET_STAMINA_RECHARGE_MULTIPLIER,
                            &[ped[0], ped[1], f32_arg(10.0)],
                            &mut ret,
                        );
                        let _ = inv.invoke(
                            native_hash::RESTORE_PED_STAMINA,
                            &[ped[0], ped[1], f32_arg(100.0)],
                            &mut ret,
                        );
                        let _ = inv.invoke(
                            native_hash::SET_PED_MAX_TIME_UNDERWATER,
                            &[ped[0], ped[1], f32_arg(100_000.0)],
                            &mut ret,
                        );
                        let _ = inv.invoke(
                            native_hash::SET_PED_MAX_TIME_IN_WATER,
                            &[ped[0], ped[1], f32_arg(100_000.0)],
                            &mut ret,
                        );
                        // Honor the latest regen toggle generation before applying boosts, and
                        // record `ped` so a later OFF/character-switch resets its cap too.
                        let apply_regen = {
                            let mut htr =
                                regen_track_arc.lock().unwrap_or_else(|e| e.into_inner());
                            if htr.toggle_gen == regen_gen && htr.enabled {
                                htr.record_affected_ped(ped);
                                true
                            } else {
                                false
                            }
                        };
                        if apply_regen {
                            let _ = inv.invoke(
                                native_hash::SET_PLAYER_HEALTH_RECHARGE_MULTIPLIER,
                                &[0, f32_arg(10.0)],
                                &mut ret,
                            );
                            let _ = inv.invoke(
                                native_hash::SET_PLAYER_HEALTH_RECHARGE_MAX_PERCENT,
                                &[ped[0], ped[1], f32_arg(1.0)],
                                &mut ret,
                            );
                        }
                        let (_, sp_after, _) = fill_special_ability_with_readback(inv, ped);
                        if let Ok(mut s) = snap_arc.lock() {
                            s.special_charge = sp_after;
                        }
                        let mut attr_ok = 0usize;
                        let attr_tot = core_targets.len();
                        for (idx, cap) in core_targets {
                            let before = read_live_attr_from_base(base_attr, idx)
                                .map(|i| i.base_rank)
                                .or_else(|| invoke_attr_rank(inv, ped, idx));
                            if inv.invoke(
                                native_hash::SET_ATTRIBUTE_BASE_RANK,
                                &[ped[0], ped[1], idx as u64, cap as u64],
                                &mut ret,
                            ) {
                                let after = read_live_attr_from_base(base_attr, idx)
                                    .map(|i| i.base_rank)
                                    .or_else(|| invoke_attr_rank(inv, ped, idx));
                                if after == Some(cap) || (before.is_some() && after != before) {
                                    attr_ok += 1;
                                }
                            }
                        }
                        let mut vit_ok = 0usize;
                        let mut vit_tot = 0usize;
                        for i in 0..6u64 {
                            if inv.invoke(
                                native_hash::VI_GET_PED_VITAL_MAX,
                                &[ped[0], ped[1], i],
                                &mut ret,
                            ) {
                                let mx = ret_f32(&ret);
                                if mx.is_finite() && mx > 0.0 {
                                    vit_tot += 1;
                                    if inv.invoke(
                                        native_hash::VI_SET_PED_VITAL,
                                        &[ped[0], ped[1], f32_arg(mx), i],
                                        &mut ret,
                                    ) {
                                        vit_ok += 1;
                                    }
                                }
                            }
                        }
                        let sp_str = sp_after.map_or_else(|| "--".to_owned(), format_charge_val);
                        format!(
                            "一键全满完成: 主角属性{attr_ok}/{attr_tot} 体征{vit_ok}/{vit_tot} 技能{sp_str}"
                        )
                    },
                );
                if ok {
                    self.skill_accuracy = true;
                    self.skill_stamina_drain = true;
                    self.skill_inf_breath = true;
                    self.skill_health_regen = true;
                    self.last_health_regen_tick = Some(Instant::now());
                    self.skill_focus = true;
                    if self.verified.stamina {
                        let _ = self.apply_stamina_full();
                    }
                    if self.verified.health {
                        let _ = self.apply_health_regen_overrides(10.0, 1.0);
                    }
                } else {
                    *self.health_regen_track.lock().unwrap_or_else(|e| e.into_inner()) =
                        prev_regen_track;
                }
            }
            Row::AttrMuscle => {
                let target_rank = match self.live_attr_slot(ATTR_IDX_MUSCLE) {
                    Some(info) => match clamp_attr_target(info.effective_max_rank(), info) {
                        Some(v) => v,
                        None => {
                            self.set_note("肌肉#29 有效上限为0, 已拒绝写入");
                            return;
                        }
                    },
                    None => 100,
                };
                let base_attr = self
                    .verified
                    .attr_comp
                    .then(|| self.image.map(|(b, _)| b))
                    .flatten();
                let snap_arc = Arc::clone(&self.native_snap);
                let _ = self.enqueue_native_action(
                    format!("正在主线程写入肌肉#29 -> {target_rank}..."),
                    move |inv| {
                        let mut ret = [0u64; 4];
                        let Some(ped) = invoke_player_ped(inv) else {
                            return "肌肉#29失败: 未取到主角(未进世界)".to_owned();
                        };
                        let before_ecs = read_live_attr_from_base(base_attr, ATTR_IDX_MUSCLE);
                        let before_nat = invoke_attr_rank(inv, ped, ATTR_IDX_MUSCLE);
                        let ok = inv.invoke(
                            native_hash::SET_ATTRIBUTE_BASE_RANK,
                            &[ped[0], ped[1], ATTR_IDX_MUSCLE as u64, target_rank as u64],
                            &mut ret,
                        );
                        let after_ecs = read_live_attr_from_base(base_attr, ATTR_IDX_MUSCLE);
                        let after_nat = invoke_attr_rank(inv, ped, ATTR_IDX_MUSCLE);
                        if let Ok(mut s) = snap_arc.lock() {
                            s.muscle_rank = after_nat;
                        }
                        if !ok {
                            return "肌肉#29失败: 原生调用不可用".to_owned();
                        }
                        let b = before_ecs.map(|i| i.base_rank).or(before_nat);
                        let a = after_ecs.map(|i| i.base_rank).or(after_nat);
                        match (b, a) {
                            (Some(bv), Some(av)) if av != bv || av == target_rank => {
                                let xp_tail = after_ecs
                                    .map_or(String::new(), |i| format!(" 经验:{}", i.xp));
                                format!("肌肉#29已改: {bv}->{av} (目标{target_rank}{xp_tail})")
                            }
                            (Some(bv), Some(av)) => format!(
                                "肌肉#29未变化({bv}->{av}): 已到引擎表上限或未分配"
                            ),
                            _ => format!("肌肉#29已调用目标{target_rank} (无法回读槽位)"),
                        }
                    },
                );
            }
            Row::AttrSelect => self.adjust_row(Row::AttrSelect, 1),
            Row::AttrApply => {
                let idx = self.attr_selected_idx;
                let label = attr_slot_label(idx);
                let clamped = if self.verified.attr_comp {
                    let Some(info) = self.live_attr_slot(idx) else {
                        self.set_note(format!("属性槽 #{idx:02} 为空指针/未分配, 已拒绝盲写"));
                        return;
                    };
                    let Some(v) = clamp_attr_target(self.attr_desired_rank, info) else {
                        self.set_note(format!("属性槽 #{idx:02} 有效上限为0, 已拒绝写入"));
                        return;
                    };
                    v
                } else if idx == ATTR_IDX_MUSCLE {
                    self.attr_desired_rank.clamp(0, 100)
                } else {
                    self.set_note("ECS组件8未校验: 非#29槽位已禁止盲写");
                    return;
                };
                self.attr_desired_rank = clamped;
                let base_attr = self
                    .verified
                    .attr_comp
                    .then(|| self.image.map(|(b, _)| b))
                    .flatten();
                let snap_arc = Arc::clone(&self.native_snap);
                let _ = self.enqueue_native_action(
                    format!("正在主线程写入槽#{idx:02} -> {clamped}..."),
                    move |inv| {
                        let mut ret = [0u64; 4];
                        let Some(ped) = invoke_player_ped(inv) else {
                            return format!("槽#{idx:02}失败: 未取到主角(未进世界)");
                        };
                        let before_ecs = read_live_attr_from_base(base_attr, idx);
                        let before_nat = invoke_attr_rank(inv, ped, idx);
                        let ok = inv.invoke(
                            native_hash::SET_ATTRIBUTE_BASE_RANK,
                            &[ped[0], ped[1], idx as u64, clamped as u64],
                            &mut ret,
                        );
                        let after_ecs = read_live_attr_from_base(base_attr, idx);
                        let after_nat = invoke_attr_rank(inv, ped, idx);
                        if let Ok(mut s) = snap_arc.lock() {
                            if s.selected_attr_idx == idx {
                                s.selected_attr_rank = after_nat;
                            }
                            if idx == ATTR_IDX_MUSCLE {
                                s.muscle_rank = after_nat;
                            }
                        }
                        if !ok {
                            return format!("槽#{idx:02}失败: 原生调用不可用");
                        }
                        let b = before_ecs.map(|i| i.base_rank).or(before_nat);
                        let a = after_ecs.map(|i| i.base_rank).or(after_nat);
                        match (b, a) {
                            (Some(bv), Some(av)) if av != bv || av == clamped => {
                                let xp_tail = after_ecs
                                    .map_or(String::new(), |i| format!(" 经验:{}", i.xp));
                                format!("槽#{idx:02} {label}: {bv}->{av} (目标{clamped}{xp_tail})")
                            }
                            (Some(bv), Some(av)) => format!(
                                "槽#{idx:02}未变化({bv}->{av}): 已到引擎表上限或锁定"
                            ),
                            _ => format!("槽#{idx:02}已调用={clamped} (无法回读槽位)"),
                        }
                    },
                );
            }
            Row::VitalsRestore => {
                let _ = self.enqueue_native_action(
                    "正在主线程恢复全部体征 0-5...",
                    |inv| {
                        let mut ret = [0u64; 4];
                        let Some(ped) = invoke_player_ped(inv) else {
                            return "体征恢复失败: 未取到主角(未进世界)".to_owned();
                        };
                        let mut active = 0usize;
                        let mut restored = 0usize;
                        for i in 0..6u64 {
                            if inv.invoke(
                                native_hash::VI_GET_PED_VITAL_MAX,
                                &[ped[0], ped[1], i],
                                &mut ret,
                            ) {
                                let mx = ret_f32(&ret);
                                if mx.is_finite() && mx > 0.0 {
                                    active += 1;
                                    if inv.invoke(
                                        native_hash::VI_SET_PED_VITAL,
                                        &[ped[0], ped[1], f32_arg(mx), i],
                                        &mut ret,
                                    ) {
                                        restored += 1;
                                    }
                                }
                            }
                        }
                        if active > 0 {
                            format!("体征全满完成: {restored}/{active} 项已回满 (主线程回读)")
                        } else {
                            "体征恢复失败: 未找到有效体征槽".to_owned()
                        }
                    },
                );
            }
            Row::VitalsLock => self.adjust_row(Row::VitalsLock, 1),
            Row::CrimeProfileJason => {
                if !self.verified.crime_profile {
                    self.set_note("犯罪侧写未通过校验: 已禁止写入");
                    return;
                }
                let (lbl, sc) = CRIME_PROFILE_PRESETS[self.crime_jason_idx];
                if let Some((was, now)) = self.write_crime_profile(KEY_JASON, sc) {
                    self.set_note(format!(
                        "杰森侧写 {}({was:.0}) -> {lbl}({now:.0}); 重开暂停菜单可见",
                        crime_profile_tier_label(was)
                    ));
                } else {
                    self.set_note("杰森犯罪侧写写入失败 (关系管理器尚未就绪)");
                }
            }
            Row::CrimeProfileLucia => {
                if !self.verified.crime_profile {
                    self.set_note("犯罪侧写未通过校验: 已禁止写入");
                    return;
                }
                let (lbl, sc) = CRIME_PROFILE_PRESETS[self.crime_lucia_idx];
                if let Some((was, now)) = self.write_crime_profile(KEY_LUCIA, sc) {
                    self.set_note(format!(
                        "露西娅侧写 {}({was:.0}) -> {lbl}({now:.0}); 重开暂停菜单可见",
                        crime_profile_tier_label(was)
                    ));
                } else {
                    self.set_note("露西娅犯罪侧写写入失败 (关系管理器尚未就绪)");
                }
            }
            Row::ScanType => self.adjust_row(Row::ScanType, 1),
            Row::ScanTarget => self.start_new_scan(),
            Row::ScanNew => self.start_new_scan(),
            Row::ScanNext => self.start_next_scan(),
            Row::ScanAction => {
                if !self.candidates.is_empty() {
                    let act = self.hit_action;
                    self.apply_hit_action(0, act);
                } else {
                    self.hit_action = self.hit_action.step(1);
                    self.changed = true;
                }
            }
            Row::ScanHit(i) => {
                let act = self.hit_action;
                self.apply_hit_action(i, act);
            }
        }
    }

    /// Enables full soak-test protection whenever Auto-Drive is turned on:
    /// protagonist god mode + stamina + armor + never-wanted + full 6-slot vitals (no hunger)
    /// plus full vehicle invincibility (9-proofs + unbreakable lights + seatbelt + infinite fuel + door lock).
    fn enable_auto_drive_safeguards(&mut self) {
        self.god_mode = true;
        self.inf_stamina = true;
        self.max_armor = true;
        self.never_wanted = true;
        self.wanted_mode = WantedControlMode::NeverWanted;
        self.vitals_lock = true;
        self.veh_god = true;
        self.veh_lights = true;
        self.veh_seatbelt = true;
        self.veh_inf_fuel = true;
        self.veh_door_lock = true;
    }

    /// Pulls the protagonist's personal/last vehicle to `dest_override` (or right to the
    /// protagonist's current coordinates), grounds & repairs it, and seats the protagonist
    /// directly in the driver's seat (`SET_PED_INTO_VEHICLE`, seat `-1`).
    fn summon_player_vehicle(&mut self, dest_override: Option<WorldPos>) {
        let live_pos = self.live_world_pos().map(|(p, _)| p);
        let veh_find_base = self.verified.veh_summon.then(|| self.image.map(|(b, _)| b)).flatten();
        let ad_track = Arc::clone(&self.auto_drive_track);
        let _ = self.enqueue_native_action(
            "正在召唤主角座驾并直接入驾驶座...",
            move |inv| {
                let Some(ped) = invoke_player_ped(inv) else {
                    return "召唤座驾失败: 未取到主角(未进世界)".to_owned();
                };
                let already_in = invoke_ped_vehicle(inv, ped);
                let remembered = ad_track.lock().unwrap_or_else(|e| e.into_inner()).remembered_veh;
                let Some((veh, src)) =
                    resolve_protagonist_vehicle(inv, ped, live_pos, remembered, veh_find_base)
                else {
                    return "召唤座驾失败: 附近及记录中未找到可用载具".to_owned();
                };
                let dest = compute_summon_dest(live_pos, dest_override);
                let ok = pull_and_board_vehicle(inv, ped, veh, dest, live_pos, already_in.is_some());
                if ok {
                    let mut tr = ad_track.lock().unwrap_or_else(|e| e.into_inner());
                    tr.remembered_veh = Some(veh);
                    tr.auto_summon_pending = false;
                    tracing::info!(src, has_dest = dest.is_some(), "vehicle: summoned protagonist vehicle and seated driver");
                    format!("已拉回主角座驾并入座 (来源:{src})")
                } else {
                    "召唤座驾失败: 入座原语返回失败".to_owned()
                }
            },
        );
    }

    /// Switches code-level Auto-Drive to `next_idx` (`0` = off, `1..=3` = stability wander cruise,
    /// `4` = performance fixed-route A/B benchmark loop), automatically enabling full vehicle +
    /// protagonist + no-hunger safeguards and auto-summoning the protagonist's personal vehicle
    /// into the driver's seat when activating on foot.
    fn set_auto_drive_idx(&mut self, next_idx: usize) {
        let next_idx = next_idx.min(AUTO_DRIVE_PRESETS.len() - 1);
        let (kind, speed_mps, label) = AUTO_DRIVE_PRESETS[next_idx];
        self.veh_auto_drive_idx = next_idx;
        if next_idx > 0 {
            self.veh_auto_drive_last_idx = next_idx;
            self.enable_auto_drive_safeguards();
            self.auto_drive_track
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .auto_summon_pending = true;
        } else {
            self.auto_drive_track
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .auto_summon_pending = false;
        }
        let live_pos = self.live_world_pos().map(|(p, _)| p);
        let veh_find_base = self.verified.veh_summon.then(|| self.image.map(|(b, _)| b)).flatten();
        let ad_track = Arc::clone(&self.auto_drive_track);
        let dl_track = Arc::clone(&self.door_lock_track);
        let pending_msg = if next_idx > 0 {
            format!("正在开启自动驾驶 ({label}) 并自动拉车/联锁保护...")
        } else {
            "正在关闭自动驾驶并交还手动控制...".to_owned()
        };
        let _ = self.enqueue_native_action(pending_msg, move |inv| {
            let mut ret = [0u64; 4];
            let Some(ped) = invoke_player_ped(inv) else {
                return if next_idx > 0 {
                    format!("自动驾驶已待命: {label} (进世界后自动拉车开跑)")
                } else {
                    "自动驾驶已关闭 (未进世界)".to_owned()
                };
            };
            let mut veh_opt = invoke_ped_vehicle(inv, ped);
            let route = active_bench_route();
            if next_idx > 0 {
                let _ = inv.invoke(native_hash::SET_ENTITY_INVINCIBLE, &[ped[0], ped[1], 1], &mut ret);
                let _ = apply_veh_seatbelt(inv, ped, true);
                for i in 0..6u64 {
                    if inv.invoke(native_hash::VI_GET_PED_VITAL_MAX, &[ped[0], ped[1], i], &mut ret) {
                        let mx = ret_f32(&ret);
                        if mx.is_finite() && mx > 0.0 {
                            let _ = inv.invoke(
                                native_hash::VI_SET_PED_VITAL,
                                &[ped[0], ped[1], f32_arg(mx), i],
                                &mut ret,
                            );
                        }
                    }
                }
                if veh_opt.is_none()
                    && live_pos.is_some_and(|p| p.x.abs() > 10.0 || p.y.abs() > 10.0)
                {
                    let remembered = ad_track.lock().unwrap_or_else(|e| e.into_inner()).remembered_veh;
                    if let Some((veh, src)) =
                        resolve_protagonist_vehicle(inv, ped, live_pos, remembered, veh_find_base)
                    {
                        let _ = apply_veh_god_and_nodamage(inv, veh, true);
                        let _ = apply_veh_inf_fuel(inv, veh, true);
                        let dest_override = (kind == AutoDriveKind::FixedRoute && !route.is_empty())
                            .then_some(route[0]);
                        let dest = compute_summon_dest(live_pos, dest_override);
                        if pull_and_board_vehicle(inv, ped, veh, dest, live_pos, false)
                            && let Some(seated_veh) = invoke_ped_vehicle(inv, ped)
                        {
                            let mut tr = ad_track.lock().unwrap_or_else(|e| e.into_inner());
                            tr.remembered_veh = Some(seated_veh);
                            tr.auto_summon_pending = false;
                            drop(tr);
                            veh_opt = Some(seated_veh);
                            tracing::info!(src, preset = label, "auto_drive: auto-summoned vehicle from UI/command");
                        }
                    }
                }
                let _ = sync_veh_door_lock(inv, ped, veh_opt, true, &dl_track);
                if let Some(veh) = veh_opt {
                    let _ = apply_veh_god_and_nodamage(inv, veh, true);
                    let _ = inv.invoke(
                        native_hash::SET_VEHICLE_HAS_UNBREAKABLE_LIGHTS,
                        &[veh[0], veh[1], 1],
                        &mut ret,
                    );
                    let _ = apply_veh_inf_fuel(inv, veh, true);
                }
            }
            let effective_pos = if kind == AutoDriveKind::FixedRoute && !route.is_empty() && veh_opt.is_some() {
                Some(route[0])
            } else {
                live_pos
            };
            match sync_veh_auto_drive(
                inv,
                ped,
                veh_opt,
                kind,
                speed_mps,
                route,
                effective_pos,
                next_idx > 0,
                next_idx == 0,
                &ad_track,
            ) {
                AutoDriveSyncOutcome::Engaged
                | AutoDriveSyncOutcome::ReissuedPostBoard
                | AutoDriveSyncOutcome::AdvancedWaypoint { .. }
                | AutoDriveSyncOutcome::ReissuedStall { .. } => {
                    tracing::info!(preset = label, ?kind, speed_mps, "auto_drive: engaged from UI/command");
                    format!("自动驾驶已开启: {label} (已自动入车+全保护)")
                }
                AutoDriveSyncOutcome::WaitingVehicle => {
                    format!("自动驾驶已待命: {label} (入世后将自动拉车开跑)")
                }
                AutoDriveSyncOutcome::Stopped | AutoDriveSyncOutcome::NoChange => {
                    tracing::info!("auto_drive: stopped from UI/command");
                    "自动驾驶已关闭 (已交还手动控制)".to_owned()
                }
                AutoDriveSyncOutcome::NativeFailed => "自动驾驶失败: 原生原语不可用".to_owned(),
            }
        });
    }

    /// Optional controlled-benchmark scene lock (`VICTORY_BENCH_SCENE=HH:MM,W`,
    /// e.g. `12:00,0` locks game clock to 12:00 paused + weather index 0) plus a
    /// 10s periodic clock/weather telemetry log for apples-to-apples comparisons.
    fn tick_bench_scene(&mut self) {
        type SceneSpec = (Option<(i32, i32)>, Option<u32>, Option<[u32; 3]>, Option<usize>);
        static SPEC: OnceLock<Option<SceneSpec>> = OnceLock::new();
        static AUTO_DRIVE_ENV_APPLIED: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        static FILE_PATH: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
        static FILE_STATE: Mutex<(Option<Instant>, Option<SceneSpec>, Option<[u32; 3]>, Option<usize>)> =
            Mutex::new((None, None, None, None));
        static LAST_LOG: Mutex<Option<Instant>> = Mutex::new(None);
        let parse_scene = |raw: &str| -> Option<SceneSpec> {
            let raw = raw.trim();
            if raw.is_empty() || raw == "0" {
                return None;
            }
            let mut hm_opt: Option<(i32, i32)> = None;
            let mut w_opt: Option<u32> = None;
            let mut tp_opt: Option<[u32; 3]> = None;
            let mut ad_opt: Option<usize> = None;
            for tok in raw.split(',') {
                let tok = tok.trim();
                if tok.is_empty() {
                    continue;
                }
                if let Some(rest) = tok.strip_prefix("tp:") {
                    let mut cs = rest.split(':');
                    if let (Some(x), Some(y), Some(z)) = (
                        cs.next().and_then(|s| s.trim().parse::<f32>().ok()),
                        cs.next().and_then(|s| s.trim().parse::<f32>().ok()),
                        cs.next().and_then(|s| s.trim().parse::<f32>().ok()),
                    ) {
                        let pos = WorldPos { x, y, z };
                        if pos.is_valid() {
                            tp_opt = Some([x.to_bits(), y.to_bits(), z.to_bits()]);
                        }
                    }
                    continue;
                }
                if let Some(rest) = tok
                    .strip_prefix("autodrive=")
                    .or_else(|| tok.strip_prefix("auto_drive="))
                    .or_else(|| tok.strip_prefix("autodrive:"))
                {
                    if let Some(idx) = parse_auto_drive_spec(rest) {
                        ad_opt = Some(idx);
                    }
                    continue;
                }
                if hm_opt.is_none()
                    && let Some((h_s, m_s)) = tok.split_once(':')
                    && let (Ok(h), Ok(m)) = (h_s.trim().parse::<i32>(), m_s.trim().parse::<i32>())
                {
                    hm_opt = Some((h.rem_euclid(24), m.rem_euclid(60)));
                    continue;
                }
                if w_opt.is_none()
                    && let Ok(w) = tok.parse::<u32>()
                {
                    w_opt = Some(w);
                }
            }
            (hm_opt.is_some() || w_opt.is_some() || tp_opt.is_some() || ad_opt.is_some())
                .then_some((hm_opt, w_opt, tp_opt, ad_opt))
        };

        // One-shot unattended soak/bench arming (`LARP_AUTO_DRIVE=soak|bench|1|60|90|130` or `VICTORY_AUTO_DRIVE`).
        if !AUTO_DRIVE_ENV_APPLIED.swap(true, Ordering::AcqRel)
            && let Some(raw) = std::env::var("LARP_AUTO_DRIVE")
                .or_else(|_| std::env::var("VICTORY_AUTO_DRIVE"))
                .ok()
            && let Some(idx) = parse_auto_drive_spec(&raw)
            && idx > 0
        {
            self.veh_auto_drive_idx = idx;
            self.veh_auto_drive_last_idx = idx;
            self.enable_auto_drive_safeguards();
            self.auto_drive_track
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .auto_summon_pending = true;
            tracing::info!(
                kind = ?AUTO_DRIVE_PRESETS[idx].0,
                preset = AUTO_DRIVE_PRESETS[idx].2,
                speed_mps = AUTO_DRIVE_PRESETS[idx].1,
                "auto_drive: armed from env with auto-summon + full vehicle/ped/vitals safeguards"
            );
        }

        let mut spec = *SPEC.get_or_init(|| {
            let raw = std::env::var("LARP_BENCH_SCENE")
                .or_else(|_| std::env::var("VICTORY_BENCH_SCENE"))
                .ok()?;
            parse_scene(&raw)
        });
        let file_path = FILE_PATH.get_or_init(|| {
            std::env::var_os("LARP_BENCH_SCENE_FILE")
                .filter(|v| !v.is_empty())
                .or_else(|| std::env::var_os("VICTORY_BENCH_SCENE_FILE").filter(|v| !v.is_empty()))
                .map(std::path::PathBuf::from)
        });
        let mut pending_tp: Option<[u32; 3]> = None;
        let mut pending_ad: Option<usize> = None;
        if let Some(path) = file_path {
            let mut st = FILE_STATE.lock().unwrap_or_else(|e| e.into_inner());
            if st.0.is_none_or(|t| t.elapsed() >= Duration::from_millis(250)) {
                st.0 = Some(Instant::now());
                if let Ok(raw) = std::fs::read_to_string(path) {
                    let parsed = parse_scene(&raw);
                    if parsed != st.1 {
                        st.1 = parsed;
                        if let Some((hm, w, tp, ad)) = parsed {
                            tracing::info!(?hm, ?w, has_tp = tp.is_some(), ?ad, "bench_scene_file: target updated");
                        }
                    }
                }
            }
            if let Some(s) = st.1 {
                spec = Some(s);
                if let Some(tp) = s.2
                    && st.2 != Some(tp)
                {
                    pending_tp = Some(tp);
                }
                if let Some(ad) = s.3
                    && st.3 != Some(ad)
                {
                    pending_ad = Some(ad);
                    st.3 = Some(ad);
                }
            }
        }

        if let Some(ad_idx) = pending_ad {
            self.set_auto_drive_idx(ad_idx);
        }

        if let Some(tp_bits) = pending_tp
            && self.verified.teleport
        {
            let target = WorldPos {
                x: f32::from_bits(tp_bits[0]),
                y: f32::from_bits(tp_bits[1]),
                z: f32::from_bits(tp_bits[2]),
            };
            if self.execute_teleport(target, false) {
                FILE_STATE.lock().unwrap_or_else(|e| e.into_inner()).2 = Some(tp_bits);
                tracing::info!(x = target.x, y = target.y, z = target.z, "bench_scene_file: teleported");
            }
        }

        // Optional one-shot spawn coordinate teleport (`LARP_SPAWN_POS` / `VICTORY_SPAWN_POS=x,y,z` or `x:y:z`)
        // for reproducible multi-round soak testing without locking clock or weather.
        static SPAWN_POS: OnceLock<Option<WorldPos>> = OnceLock::new();
        static SPAWN_DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SPAWN_DONE.load(std::sync::atomic::Ordering::Relaxed)
            && let Some(target) = *SPAWN_POS.get_or_init(|| {
                let raw = std::env::var("LARP_SPAWN_POS")
                    .or_else(|_| std::env::var("VICTORY_SPAWN_POS"))
                    .ok()?;
                let raw = raw.trim();
                let sep = if raw.contains(',') { ',' } else { ':' };
                let mut cs = raw.split(sep);
                let x: f32 = cs.next()?.trim().parse().ok()?;
                let y: f32 = cs.next()?.trim().parse().ok()?;
                let z: f32 = cs.next()?.trim().parse().ok()?;
                let pos = WorldPos { x, y, z };
                pos.is_valid().then_some(pos)
            })
            && self.verified.teleport
            && self.execute_teleport(target, false)
        {
            SPAWN_DONE.store(true, std::sync::atomic::Ordering::Relaxed);
            tracing::info!(x = target.x, y = target.y, z = target.z, "spawn_pos: teleported");
        }

        if let Some((hm_opt, w, _, ad_spec)) = spec {
            if let Some((h, m)) = hm_opt
                && self.verified.clock
            {
                self.clock_freeze = true;
                if self.live_clock().is_none_or(|(lh, lm, paused)| lh != h || lm != m || !paused) {
                    let ok_hm = self.write_clock_hm(h, m);
                    let ok_frz = self.apply_clock_freeze();
                    static LOGGED_FAIL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if (!ok_hm || !ok_frz) && !LOGGED_FAIL.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        tracing::warn!(ok_hm, ok_frz, target_h = h, target_m = m, "bench_scene: failed writing clock/freeze");
                    }
                }
            }
            if let Some(raw_idx) = w
                && self.verified.weather
            {
                let idx = self.resolve_effective_weather_idx(raw_idx);
                self.weather_forced = Some(idx);
                WEATHER_OVERRIDE_ACTIVE.store(true, Ordering::Release);
                if self.live_weather().is_none_or(|(prev, _, forced)| prev != idx || forced != idx as i32) {
                    let _ = self.apply_weather();
                }
            }
            if pending_ad.is_none()
                && file_path.is_none()
                && let Some(ad_idx) = ad_spec
                && ad_idx > 0
                && self.veh_auto_drive_idx == 0
            {
                self.veh_auto_drive_idx = ad_idx;
                self.veh_auto_drive_last_idx = ad_idx;
                self.enable_auto_drive_safeguards();
                self.auto_drive_track
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .auto_summon_pending = true;
            }
        }

        if self.verified.clock || self.verified.weather || self.verified.coords {
            let interval = if file_path.is_some() { Duration::from_secs(5) } else { Duration::from_secs(10) };
            let mut guard = LAST_LOG.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none_or(|t| t.elapsed() >= interval) {
                *guard = Some(Instant::now());
                drop(guard);
                let clk = self.live_clock();
                let wth = self.live_weather();
                let pos = self.live_world_pos().map(|(p, veh)| format!(" pos=({:.2},{:.2},{:.2}) veh={veh}", p.x, p.y, p.z)).unwrap_or_default();
                let ad = match AUTO_DRIVE_PRESETS[self.veh_auto_drive_idx] {
                    (AutoDriveKind::Off, _, _) => String::new(),
                    (AutoDriveKind::Wander, spd, _) => format!(" autodrive=wander({spd:.0}mps)"),
                    (AutoDriveKind::FixedRoute, _, _) => {
                        let tr = self.auto_drive_track.lock().unwrap_or_else(|e| e.into_inner());
                        let total = tr.route_len.max(active_bench_route().len());
                        format!(" autodrive=route(wp={}/{},lap={})", (tr.route_wp % total.max(1)) + 1, total, tr.route_laps)
                    }
                };
                if let Some((h, m, paused)) = clk {
                    if let Some((prev, count, forced)) = wth {
                        tracing::info!(
                            "bench_scene: clock={h:02}:{m:02} paused={paused} weather={prev}/{count} forced={forced}{pos}{ad}"
                        );
                    } else {
                        tracing::info!("bench_scene: clock={h:02}:{m:02} paused={paused}{pos}{ad}");
                    }
                }
            }
        }
    }

    /// Per-frame tick: enforces active locks/freezes even while F6 UI is closed, polls
    /// background scans, and processes F6 keyboard input.
    pub(crate) fn tick_locks(&mut self) {
        self.ensure_verified();
        self.tick_bench_scene();
        if self.verified.time_scale && self.time_scale_idx != 3 {
            let _ = self.apply_time_scale();
        }
        if self.verified.clock && self.clock_freeze {
            let _ = self.apply_clock_freeze();
        }
        if self.verified.health && self.god_mode {
            let _ = self.apply_health_full();
        }
        if self.verified.health && self.skill_health_regen {
            let _ = self.apply_health_regen_overrides(10.0, 1.0);
            // When the native bridge is ready, smooth meter healing runs on the title safe point
            // inside `run_periodic_native_tick`; use presenter fallback only when bridge is absent.
            if !matches!(trainer_bridge::state(), BridgeState::Ready(_)) {
                let now = Instant::now();
                let dt = self.last_health_regen_tick.map_or(0.0, |prev| {
                    now.saturating_duration_since(prev).as_secs_f32().clamp(0.0, 0.1)
                });
                self.last_health_regen_tick = Some(now);
                if !self.god_mode && dt > 0.0 {
                    self.tick_smooth_health_regen(dt);
                }
            } else {
                self.last_health_regen_tick = None;
            }
        } else {
            self.last_health_regen_tick = None;
            let cur_ecs = self
                .verified
                .health
                .then(|| self.image.and_then(|(b, _)| resolve_local_ped_ecs_id(b).map(|(_, id)| id)))
                .flatten();
            let (pending_reset, has_bridge_cap, cur_raw_dirty) = {
                let htr = self.health_regen_track.lock().unwrap_or_else(|e| e.into_inner());
                (
                    htr.pending_reset,
                    !htr.affected_peds.is_empty(),
                    cur_ecs.is_some_and(|id| htr.raw_dirty_ecs.contains(&id)),
                )
            };
            if (pending_reset || cur_raw_dirty)
                && self.verified.health
                && !matches!(trainer_bridge::state(), BridgeState::Ready(_))
                && (self.verified.health_regen_cap || !has_bridge_cap)
                && self.apply_health_regen_overrides(1.0, -1.0)
            {
                let mut htr = self.health_regen_track.lock().unwrap_or_else(|e| e.into_inner());
                if !htr.enabled && htr.affected_peds.is_empty() && htr.raw_dirty_ecs.is_empty() {
                    htr.pending_reset = false;
                }
            }
        }
        if self.verified.stamina && (self.inf_stamina || self.skill_stamina_drain) {
            let _ = self.apply_stamina_full();
        }
        if self.verified.armor && self.max_armor {
            let _ = self.apply_armor_full();
        }
        if self.never_wanted && (self.verified.wanted || self.verified.wanted_native) {
            let needs_clear = self.live_wanted().is_none_or(|(stars, _)| stars > 0);
            if needs_clear && self.last_wanted_clear.elapsed() >= Duration::from_millis(250) {
                let _ = self.clear_wanted_via_engine(false);
            }
        }
        self.tick_snow_mode();
        self.tick_move_speed();
        self.apply_freezes();
    }

    fn tick_background_inner(&mut self) {
        self.drain_native_feedback();
        self.reconcile_scanner_context();
        if !is_open() && self.scan_running.load(Ordering::Acquire) {
            self.cancel_active_scan();
        }
        self.poll_scan_results();
        self.tick_locks();
        self.tick_native_bridge();
        self.drain_native_feedback();
        if is_open() && self.last_refresh.elapsed() >= REFRESH_EVERY {
            self.last_refresh = Instant::now();
            self.changed = true;
        }
    }

    pub(crate) fn lines(&self) -> Vec<String> {
        let cur_row = self.current_row();
        let mark = |r: Row| if cur_row == r { '>' } else { ' ' };
        let onoff = |b: bool| if b { "[开]" } else { "[关]" };
        let mut out = Vec::with_capacity(LINES as usize);

        // L00: Header
        let img_tag = if self.image.is_some() { "正常" } else { "未加载" };
        let br_tag = Self::bridge_short_tag();
        out.push(sanitize_line(
            &format!(
                "[F6 修改器 V3] GTA6 1.0.2.1   镜像:{img_tag} 校验:{}/10 桥:{br_tag}",
                self.verified.count()
            ),
            COLUMNS as usize,
        ));
        // L01: Top rule
        out.push("-".repeat(COLUMNS as usize));
        // L02: Page tab selector (4 pages)
        let tab_bar = match self.tab {
            TrainerTab::Main => "[1基础传送] 2金钱弹药载具 3属性技能 4内存扫描",
            TrainerTab::EconomyCombat => "1基础传送 [2金钱弹药载具] 3属性技能 4内存扫描",
            TrainerTab::Skills => "1基础传送 2金钱弹药载具 [3属性技能] 4内存扫描",
            TrainerTab::Scanner => "1基础传送 2金钱弹药载具 3属性技能 [4内存扫描]",
        };
        out.push(sanitize_line(
            &format!("{} {tab_bar} (TAB切页)", mark(Row::TabSwitch)),
            COLUMNS as usize,
        ));

        match self.tab {
            TrainerTab::Main => {
                // L03: Static cheats header
                out.push(sanitize_line("[基础修改 (已通过 AOB 校验)]", COLUMNS as usize));

                // L04: Time Scale
                let ts_val = if !self.verified.time_scale {
                    "未校验".to_owned()
                } else if let Some(live) = self.live_time_scale() {
                    format!("{:.2}X (当前 {:.2}X)", TIME_SCALES[self.time_scale_idx], live)
                } else {
                    format!("{:.2}X (无数据)", TIME_SCALES[self.time_scale_idx])
                };
                out.push(sanitize_line(
                    &format!("{} 时间流速    {ts_val}", mark(Row::TimeScale)),
                    COLUMNS as usize,
                ));

                // L05: Clock Time
                let clk_val = if !self.verified.clock {
                    "未校验".to_owned()
                } else if let Some((h, m, _)) = self.live_clock() {
                    format!("{h:02}:{m:02}  (左右调小时  回车切预设)")
                } else {
                    "不可用".to_owned()
                };
                out.push(sanitize_line(
                    &format!("{} 游戏时间    {clk_val}", mark(Row::ClockTime)),
                    COLUMNS as usize,
                ));

                // L06: Freeze Clock
                let frz_val = if !self.verified.clock {
                    "未校验".to_owned()
                } else {
                    onoff(self.clock_freeze).to_owned()
                };
                out.push(sanitize_line(
                    &format!("{} 锁定时间    {frz_val}", mark(Row::ClockFreeze)),
                    COLUMNS as usize,
                ));

                // L07: Weather
                let wth_val = if !self.verified.weather {
                    "未校验".to_owned()
                } else if let Some((prev, cnt, forced)) = self.live_weather() {
                    if let Some(target_idx) = self.weather_forced {
                        let name = self.weather_display_label(target_idx);
                        let (pos, total) = self.weather_slot_position(target_idx, cnt);
                        format!("< {name} > (锁定 {pos}/{total}) 左右切档")
                    } else if forced >= 0 && (forced as u32) < cnt {
                        let name = self.weather_display_label(forced as u32);
                        format!("< {name} > (引擎锁) 回车自动")
                    } else {
                        let name = self.weather_display_label(prev);
                        format!("< 自动 > ({name})  左右切档")
                    }
                } else {
                    let raw = self
                        .image
                        .and_then(|(b, _)| read_u32(b + RVA_WEATHER_COUNT))
                        .unwrap_or(0);
                    format!("未就绪(计数:{raw})")
                };
                out.push(sanitize_line(
                    &format!("{} 天气控制    {wth_val}", mark(Row::Weather)),
                    COLUMNS as usize,
                ));

                // L08: Snow Combo (Off / 小雪+浅雪 / 中雪+中雪 / 大雪+厚雪 / 仅厚雪; 0 ms when Off)
                let snow_val = if !self.verified.snow_falling {
                    "未校验".to_owned()
                } else {
                    let lbl = snow_combo_label(self.snow_fall_idx, self.snow_depth_idx);
                    let hint = if self.snow_fall_idx == 0 && self.snow_depth_idx == 0 {
                        "左右切组合 / 回车快开"
                    } else {
                        "左右切组合 / 回车全关"
                    };
                    format!("< {lbl} >  {hint}")
                };
                out.push(sanitize_line(
                    &format!("{} 降雪组合    {snow_val}", mark(Row::SnowMode)),
                    COLUMNS as usize,
                ));

                // L09: Falling Snow Tier (关 / 小雪 / 中雪 / 大雪)
                let fall_lbl = SNOW_FALL_PRESETS[self.snow_fall_idx].0;
                out.push(sanitize_line(
                    &format!(
                        "{} 飘雪等级    < {fall_lbl} >  左右切小/中/大雪",
                        mark(Row::SnowFallRate)
                    ),
                    COLUMNS as usize,
                ));

                // L10: Ground Snow Thickness (关 / 浅雪 5cm / 中雪 12cm / 厚雪 22cm / 暴雪 50cm)
                let depth_lbl = SNOW_DEPTH_PRESETS[self.snow_depth_idx].0;
                out.push(sanitize_line(
                    &format!(
                        "{} 积雪厚度    < {depth_lbl} >  左右切浅/中/厚/50cm",
                        mark(Row::SnowDepth)
                    ),
                    COLUMNS as usize,
                ));

                // L11: Road & All-Surface Snow Footprints / Tire Tracks
                let track_lbl = SNOW_TRACK_PRESETS[self.snow_track_idx].0;
                let stamps = self.snow_trail.stamp_count();
                out.push(sanitize_line(
                    &format!(
                        "{} 积雪压迹    < {track_lbl} > ({stamps}) 回车清除",
                        mark(Row::SnowTrackMode)
                    ),
                    COLUMNS as usize,
                ));

                // L09: God Mode Health
                let hp_val = if !self.verified.health {
                    "未校验".to_owned()
                } else if let Some((cur, max)) = self.live_health() {
                    format!("{} ({cur:.0}/{max:.0})  回车回满", onoff(self.god_mode))
                } else {
                    format!("{} (无数据)", onoff(self.god_mode))
                };
                out.push(sanitize_line(
                    &format!("{} 无敌锁血    {hp_val}", mark(Row::GodMode)),
                    COLUMNS as usize,
                ));

                // L09: Inf Stamina (default ON, toggleable OFF via Left/Right)
                let st_val = if !self.verified.stamina {
                    format!("{} (未校验)", onoff(self.inf_stamina))
                } else if let Some((cur, max)) = self.live_stamina() {
                    format!("{} ({cur:.0}/{max:.0})  左右开关", onoff(self.inf_stamina))
                } else {
                    format!("{} (无数据)  左右开关", onoff(self.inf_stamina))
                };
                out.push(sanitize_line(
                    &format!("{} 无限体力    {st_val}", mark(Row::InfStamina)),
                    COLUMNS as usize,
                ));

                // L10: Max Armor
                let ar_val = if !self.verified.armor {
                    "未校验".to_owned()
                } else if let Some((cur, max)) = self.live_armor() {
                    format!("{} ({cur:.0}/{max:.0})", onoff(self.max_armor))
                } else {
                    format!("{} (无数据)", onoff(self.max_armor))
                };
                out.push(sanitize_line(
                    &format!("{} 满护甲值    {ar_val}", mark(Row::MaxArmor)),
                    COLUMNS as usize,
                ));

                // L11: Wanted
                let wn_val = if !self.verified.wanted && !self.verified.wanted_native {
                    "未校验".to_owned()
                } else {
                    let mode_lbl = self.wanted_mode.short_label();
                    let action_hint = match self.wanted_mode {
                        WantedControlMode::NeverWanted | WantedControlMode::Stars(0) => "回车清零",
                        WantedControlMode::Stars(_) => "回车刷新",
                    };
                    if let Some((stars, max_s)) = self.live_wanted() {
                        let shown_max = if max_s > 0 { max_s } else { self.effective_max_wanted() };
                        format!("< {mode_lbl} > ({stars}/{shown_max}星) {action_hint}")
                    } else {
                        format!("< {mode_lbl} > (无数据) {action_hint}")
                    }
                };
                out.push(sanitize_line(
                    &format!("{} 通缉星级    {wn_val}", mark(Row::Wanted)),
                    COLUMNS as usize,
                ));

                // L12: World coordinates & safe teleport section header
                let live_pos = self.live_world_pos();
                let tp_status = if !self.verified.coords {
                    "未校验"
                } else if !self.verified.teleport {
                    "仅可读 (传送未校验)"
                } else if let Some((_, in_veh)) = live_pos {
                    if in_veh { "载具中" } else { "步行中" }
                } else {
                    "等待进入世界"
                };
                out.push(sanitize_line(
                    &format!("[世界坐标与安全传送]  状态:{tp_status}"),
                    COLUMNS as usize,
                ));

                // L13: Real-time world position display
                let coord_val = if !self.verified.coords {
                    "未校验".to_owned()
                } else if let Some((p, _)) = live_pos {
                    format!("X:{:<9.1} Y:{:<9.1} Z:{:<7.1}", p.x, p.y, p.z)
                } else {
                    "无数据 (等待角色加载)".to_owned()
                };
                out.push(sanitize_line(&format!("  当前坐标    {coord_val}"), COLUMNS as usize));

                // L14: Custom save slot selector (1..3)
                let slot_num = self.tp_book.selected_slot + 1;
                let slot_desc = match self.tp_book.selected_pos() {
                    Some(p) => format!("槽位{slot_num} ({})", p.format_compact()),
                    None => format!("槽位{slot_num} (空)"),
                };
                out.push(sanitize_line(
                    &format!("{} 收藏槽位    < {slot_desc} >", mark(Row::TpSlot)),
                    COLUMNS as usize,
                ));

                // L15: Save current position
                out.push(sanitize_line(
                    &format!(
                        "{} 保存当前位  回车存入槽位{slot_num}  (左右切换槽位1-{TP_SLOT_COUNT})",
                        mark(Row::TpSave)
                    ),
                    COLUMNS as usize,
                ));

                // L16: Teleport to selected slot
                out.push(sanitize_line(
                    &format!(
                        "{} 传回收藏位  回车传回槽位{slot_num}  (自动备份撤销点)",
                        mark(Row::TpLoad)
                    ),
                    COLUMNS as usize,
                ));

                // L17: Undo last teleport
                let undo_desc = if let Some(prev) = self.tp_book.peek_undo() {
                    format!(
                        "[{}层] ({}) 回车退回",
                        self.tp_book.undo_stack.len(),
                        prev.format_compact()
                    )
                } else {
                    "无记录 (传送前自动备份)".to_owned()
                };
                out.push(sanitize_line(
                    &format!("{} 撤销传送    {undo_desc}", mark(Row::TpUndo)),
                    COLUMNS as usize,
                ));

                // L18: Safe Z-lift toggle (+1.5m)
                let lift_hint = if self.tp_book.safe_lift_z {
                    "(+1.5m 防穿地底)"
                } else {
                    "(精确原 Z 坐标)"
                };
                out.push(sanitize_line(
                    &format!(
                        "{} 防掉地底    {} {lift_hint}",
                        mark(Row::TpSafeLift),
                        onoff(self.tp_book.safe_lift_z)
                    ),
                    COLUMNS as usize,
                ));

                // L19: Nudge step selector (10m / 50m) + load live coords
                out.push(sanitize_line(
                    &format!(
                        "{} 微调步进    < +/-{:.0}m >  回车读取当前坐标",
                        mark(Row::TpStep),
                        self.tp_book.step_meters()
                    ),
                    COLUMNS as usize,
                ));

                // L20..L22: Editable Target X / Y / Z inputs
                let fmt_axis = |buf: &str, active: bool| -> String {
                    if buf.is_empty() {
                        if active { "_".to_owned() } else { "(空)".to_owned() }
                    } else if active {
                        format!("{buf}_")
                    } else {
                        buf.to_owned()
                    }
                };
                let x_show = fmt_axis(&self.tp_input_x, cur_row == Row::TpInputX);
                let y_show = fmt_axis(&self.tp_input_y, cur_row == Row::TpInputY);
                let z_show = fmt_axis(&self.tp_input_z, cur_row == Row::TpInputZ);
                out.push(sanitize_line(
                    &format!("{} 目标 X      {x_show:<12} (左右微调 / 0-9输入)", mark(Row::TpInputX)),
                    COLUMNS as usize,
                ));
                out.push(sanitize_line(
                    &format!("{} 目标 Y      {y_show:<12} (左右微调 / 0-9输入)", mark(Row::TpInputY)),
                    COLUMNS as usize,
                ));
                out.push(sanitize_line(
                    &format!("{} 目标 Z      {z_show:<12} (左右微调 / 0-9输入)", mark(Row::TpInputZ)),
                    COLUMNS as usize,
                ));

                // L24: Execute teleport (exact LINES = 28 with 3 footer lines)
                let go_hint = if !self.verified.teleport {
                    "未校验 (已禁止写入)"
                } else {
                    "回车传送至目标坐标 (步行/载具同步)"
                };
                out.push(sanitize_line(
                    &format!("{} [执行传送]  {go_hint}", mark(Row::TpGo)),
                    COLUMNS as usize,
                ));
            }
            TrainerTab::EconomyCombat => {
                let snap = self.snapshot();
                let br_hint = Self::bridge_long_hint();

                // L03: Cash header
                let cash_hdr = if self.verified.cash {
                    "[现金修改 (纯内存直改, 需随身>=1美元, 消费/拾取刷新HUD)]"
                } else {
                    "[现金修改 (未校验: 已禁止写入)]"
                };
                out.push(sanitize_line(cash_hdr, COLUMNS as usize));

                // L04: Protagonist cash target + dual live balance
                let (_, auto_who) = self.resolve_target_cash_inv(&snap);
                let target_tag = match self.cash_target {
                    CashTargetMode::Auto => format!("自动({auto_who})"),
                    CashTargetMode::Jason => "杰森".to_owned(),
                    CashTargetMode::Lucia => "露西娅".to_owned(),
                };
                let fmt_cash = |inv_id: u32| -> String {
                    if !self.verified.cash {
                        "未校验".to_owned()
                    } else if let Some((_, amt)) = self.live_cash_for(inv_id) {
                        format!("${amt}")
                    } else {
                        "--".to_owned()
                    }
                };
                let j_str = fmt_cash(INV_ID_JASON);
                let l_str = fmt_cash(INV_ID_LUCIA);
                out.push(sanitize_line(
                    &format!(
                        "{} 主角钱包    < {target_tag} > 杰森:{j_str} 露西娅:{l_str}",
                        mark(Row::CashTarget)
                    ),
                    COLUMNS as usize,
                ));

                // L05: Cash preset writer
                out.push(sanitize_line(
                    &format!(
                        "{} 快捷加钱    < {} > 回车写入(单槽直改)",
                        mark(Row::CashPreset),
                        self.cash_preset.label()
                    ),
                    COLUMNS as usize,
                ));

                // L06: Ammo & Weapon header
                out.push(sanitize_line(
                    &format!("[弹药与武器 (原生桥: {br_hint})]"),
                    COLUMNS as usize,
                ));

                // L07: Infinite Ammo Clip
                out.push(sanitize_line(
                    &format!(
                        "{} 无限弹匣    {}  免换弹 (主线程定时保活)",
                        mark(Row::InfAmmoClip),
                        onoff(self.inf_ammo_clip)
                    ),
                    COLUMNS as usize,
                ));

                // L08: Auto Refill Ammo
                out.push(sanitize_line(
                    &format!(
                        "{} 自动补弹    {}  定时补满当前武器弹药",
                        mark(Row::AutoRefillAmmo),
                        onoff(self.auto_refill_ammo)
                    ),
                    COLUMNS as usize,
                ));

                // L09: Refill All Ammo Types
                out.push(sanitize_line(
                    &format!(
                        "{} [补满弹药]  回车补满当前武器与8类常用弹药(999发)",
                        mark(Row::RefillAllAmmo)
                    ),
                    COLUMNS as usize,
                ));

                // L10: Vehicle header with live telemetry
                let fmt_vhp = |hp: Option<f32>| -> String {
                    match hp {
                        Some(v) if v <= 1.5 => format!("{:.0}%", (v * 100.0).clamp(0.0, 100.0)),
                        Some(v) => format!("{v:.0}"),
                        None => "--".to_owned(),
                    }
                };
                let veh_status = if !matches!(trainer_bridge::state(), BridgeState::Ready(_)) {
                    "桥接未就绪".to_owned()
                } else if snap.in_vehicle {
                    format!(
                        "载具中 引擎:{} 车:{} 油:{}",
                        fmt_vhp(snap.veh_engine_hp),
                        fmt_vhp(snap.veh_body_hp),
                        fmt_vhp(snap.veh_fuel_frac)
                    )
                } else {
                    "未乘载具".to_owned()
                };
                out.push(sanitize_line(
                    &format!("[载具强化与修复] 状态:{veh_status}"),
                    COLUMNS as usize,
                ));

                // L11: Vehicle 4-in-1 All-in-One Combo
                let combo_on =
                    self.veh_god && self.veh_lights && self.veh_seatbelt && self.veh_inf_fuel;
                out.push(sanitize_line(
                    &format!(
                        "{} 车辆合集    {}  一键无敌/不损坏/不飞出/无限燃料",
                        mark(Row::VehCombo),
                        onoff(combo_on)
                    ),
                    COLUMNS as usize,
                ));

                // L12: Current Vehicle Temporary Positive-Only Road-Planted Performance Tune
                let tune_tail = if self.veh_max_tune {
                    let eff = self
                        .max_tune_track
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .active_effects;
                    if eff.any() {
                        format!("已生效({}, 关/换车还原)", eff.summary_short_zh())
                    } else {
                        "已待命 (上车强化抓地/下压/动力, 关即还原)".to_owned()
                    }
                } else {
                    "仅强化当前车动力/极速/满抓地/下压力(不发飘)".to_owned()
                };
                out.push(sanitize_line(
                    &format!(
                        "{} 座驾全满    {}  {tune_tail}",
                        mark(Row::VehMaxTune),
                        onoff(self.veh_max_tune)
                    ),
                    COLUMNS as usize,
                ));

                // L12: Code-Level Auto-Drive (Stability Wander vs Performance Fixed-Route Loop)
                let (ad_kind, _, ad_lbl) = AUTO_DRIVE_PRESETS[self.veh_auto_drive_idx];
                let ad_state = match ad_kind {
                    AutoDriveKind::Off => "左右切档 漫游(稳)/环线(性能)".to_owned(),
                    AutoDriveKind::Wander if snap.in_vehicle => "稳定性巡航中 (回车关闭)".to_owned(),
                    AutoDriveKind::FixedRoute if snap.in_vehicle => {
                        let tr = self.auto_drive_track.lock().unwrap_or_else(|e| e.into_inner());
                        let total = tr.route_len.max(active_bench_route().len());
                        format!(
                            "环线WP{}/{} 圈{} (回车关)",
                            (tr.route_wp % total.max(1)) + 1,
                            total,
                            tr.route_laps
                        )
                    }
                    _ => "已待命 (上车后自动启动)".to_owned(),
                };
                out.push(sanitize_line(
                    &format!("{} 自动驾驶    < {ad_lbl} >  {ad_state}", mark(Row::VehAutoDrive)),
                    COLUMNS as usize,
                ));

                // L13: Summon & Auto-Board Protagonist's Personal/Last Vehicle
                out.push(sanitize_line(
                    &format!(
                        "{} [召唤座驾]  回车拉主角车到身边并直接入驾驶座",
                        mark(Row::VehSummon)
                    ),
                    COLUMNS as usize,
                ));

                // L13: Vehicle Infinite Fuel (Gas + EV battery)
                out.push(sanitize_line(
                    &format!(
                        "{} 无限燃料    {}  油/电双锁100% + 油箱满血(零耗)",
                        mark(Row::VehInfFuel),
                        onoff(self.veh_inf_fuel)
                    ),
                    COLUMNS as usize,
                ));

                // L13: Vehicle God Mode & No Damage
                out.push(sanitize_line(
                    &format!(
                        "{} 载具无敌    {}  防爆/全免疫/不损坏/不爆胎",
                        mark(Row::VehGod),
                        onoff(self.veh_god)
                    ),
                    COLUMNS as usize,
                ));

                // L14: Repair + Wash + Refuel
                out.push(sanitize_line(
                    &format!(
                        "{} [修车清洗]  回车瞬间满血/修胎/满油/去污清血迹",
                        mark(Row::VehRepair)
                    ),
                    COLUMNS as usize,
                ));

                // L15: Flip Upright
                out.push(sanitize_line(
                    &format!(
                        "{} [翻正载具]  回车将翻倒载具摆正落回地面",
                        mark(Row::VehFlip)
                    ),
                    COLUMNS as usize,
                ));

                // L16: Engine Power Multiplier
                out.push(sanitize_line(
                    &format!(
                        "{} 引擎倍增    < {:.1}X > 左右调倍率(0.5-10X) 回车重置",
                        mark(Row::VehPower),
                        VEH_POWER_PRESETS[self.veh_power_idx]
                    ),
                    COLUMNS as usize,
                ));

                // L17: Forward Boost
                let spd = VEH_BOOST_PRESETS[self.veh_boost_idx];
                let spd_str = if spd <= 0.1 {
                    "0m/s(急停)".to_owned()
                } else {
                    format!("{spd:.0}m/s")
                };
                out.push(sanitize_line(
                    &format!(
                        "{} [前冲加速]  < {spd_str} > 左右调速 回车瞬间推进",
                        mark(Row::VehBoost)
                    ),
                    COLUMNS as usize,
                ));

                // L18: Unbreakable Lights
                out.push(sanitize_line(
                    &format!(
                        "{} 车灯不碎    {}  碰撞不损坏车灯",
                        mark(Row::VehLights),
                        onoff(self.veh_lights)
                    ),
                    COLUMNS as usize,
                ));

                // L19: Seatbelt / Anti-Eject
                out.push(sanitize_line(
                    &format!(
                        "{} 安全带      {}  防撞飞/防穿风挡/防甩下摩托",
                        mark(Row::VehSeatbelt),
                        onoff(self.veh_seatbelt)
                    ),
                    COLUMNS as usize,
                ));

                // L20: Anti-Drag / Vehicle Door Lock (auto-unlocks on exit & switch)
                out.push(sanitize_line(
                    &format!(
                        "{} 锁车防拉    {}  防NPC/警察拉下车 (下车自动解锁)",
                        mark(Row::VehDoorLock),
                        onoff(self.veh_door_lock)
                    ),
                    COLUMNS as usize,
                ));

                // L23..L24: Concise usage note (2 lines; total page lines == LINES = 28)
                out.push(sanitize_line("[本页说明]", COLUMNS as usize));
                out.push(sanitize_line(
                    "  现金直改>=1美元; 自动驾驶自动拉车入座并全无敌+不饥饿; 锁车下车解锁",
                    COLUMNS as usize,
                ));
            }
            TrainerTab::Skills => {
                let snap = self.snapshot();
                let frames = trainer_bridge::frames_seen();
                let execs = trainer_bridge::executed_count();

                // L03: Combat & Physical Skills header with live bridge frame/exec counters
                out.push(sanitize_line(
                    &format!(
                        "[战斗与体能技能 (桥:{br_tag} 帧:{frames} 执:{execs})]"
                    ),
                    COLUMNS as usize,
                ));

                // L04: Shooting Accuracy (enabled by default)
                out.push(sanitize_line(
                    &format!(
                        "{} 射击精准    {}  命中率100 + 精度下限加成 (默认开)",
                        mark(Row::SkillAccuracy),
                        onoff(self.skill_accuracy)
                    ),
                    COLUMNS as usize,
                ));

                // L05: Stamina Zero Depletion (dual-layer direct memory + native)
                let st_tail = match self.live_stamina() {
                    Some((c, m)) => format!("现:{c:.0}/{m:.0}"),
                    None => "无数据".to_owned(),
                };
                out.push(sanitize_line(
                    &format!(
                        "{} 体力零耗    {}  纯内存锁满+0消耗 ({st_tail})",
                        mark(Row::SkillStaminaDrain),
                        onoff(self.skill_stamina_drain)
                    ),
                    COLUMNS as usize,
                ));

                // L06: Unlimited Underwater Breath
                out.push(sanitize_line(
                    &format!(
                        "{} 无限闭气    {}  水下/水中无限呼吸不溺水",
                        mark(Row::SkillInfBreath),
                        onoff(self.skill_inf_breath)
                    ),
                    COLUMNS as usize,
                ));

                // L07: Movement Speed (direct on-foot stride accelerator + 1.15X native anim)
                let mv_rate = MOVE_RATE_PRESETS[self.skill_move_rate_idx];
                let mv_tail = if !self.verified.teleport {
                    "需传送校验".to_owned()
                } else if mv_rate > 1.01 {
                    if self.live_move_mps >= 0.2 {
                        format!("实速:{:.1}m/s 回车重置", self.live_move_mps)
                    } else {
                        "步行生效 回车重置".to_owned()
                    }
                } else {
                    "左右调速(1-3X 步行实效)".to_owned()
                };
                out.push(sanitize_line(
                    &format!(
                        "{} 移动速度    < {mv_rate:.2}X > {mv_tail}",
                        mark(Row::SkillMoveRate),
                    ),
                    COLUMNS as usize,
                ));

                // L08: Player Health Recharge Multiplier + 100% Cap Lift + Combat Smooth Heal
                let regen_tail = match self.live_health_recharge_mult() {
                    Some(v) => format!("100%上限+持续回血({v:.1}X)"),
                    None => "10X+100%上限+实战持续回血".to_owned(),
                };
                out.push(sanitize_line(
                    &format!(
                        "{} 极速回血    {}  {regen_tail}",
                        mark(Row::SkillHealthRegen),
                        onoff(self.skill_health_regen)
                    ),
                    COLUMNS as usize,
                ));

                // L09: Special Ability / Focus (`VI_SET/GET_SPECIAL_ABILITY_CHARGE`)
                let sp_tail = match snap.special_charge {
                    Some(v) => format!("现:{} 回车即满", format_charge_val(v)),
                    None => "回车即满".to_owned(),
                };
                out.push(sanitize_line(
                    &format!(
                        "{} 特殊技能    {}  专注条自动充能 ({sp_tail})",
                        mark(Row::SkillFocus),
                        onoff(self.skill_focus)
                    ),
                    COLUMNS as usize,
                ));

                // L10: Max Health Boost (direct HealthMeter base_max + cap + cur write)
                let hp_tail = match self.live_health() {
                    Some((c, m)) => format!("现:{c:.0}/{m:.0} 回车直改"),
                    None => "回车纯内存直改生效".to_owned(),
                };
                out.push(sanitize_line(
                    &format!(
                        "{} 血量上限    < {} > {hp_tail}",
                        mark(Row::SkillMaxHealth),
                        MAX_HEALTH_PRESETS[self.skill_max_health_idx]
                    ),
                    COLUMNS as usize,
                ));

                // L11: One-Click Max All Safe Skills
                out.push(sanitize_line(
                    &format!(
                        "{} [一键全满]  回车启用全部技能+核心属性(#00-#03/#29-#33/#35)",
                        mark(Row::SkillMaxAll)
                    ),
                    COLUMNS as usize,
                ));

                // L12: Attributes & Vitals header
                let comp_ok = if self.verified.attr_comp { "通过" } else { "未校验" };
                out.push(sanitize_line(
                    &format!("[属性与体征 (ECS组件8校验:{comp_ok} | 回读验证)]"),
                    COLUMNS as usize,
                ));

                // L13: Verified Muscle Attribute #29
                let muscle_info = self.live_attr_slot(ATTR_IDX_MUSCLE);
                let muscle_desc = match (muscle_info, snap.muscle_rank) {
                    (Some(i), _) => format!("基础:{}/上限:{}", i.base_rank, i.effective_max_rank()),
                    (None, Some(r)) => format!("原生:{r}"),
                    (None, None) => "无数据".to_owned(),
                };
                out.push(sanitize_line(
                    &format!(
                        "{} 肌肉力量#29 {muscle_desc}  回车设满(安全上限)",
                        mark(Row::AttrMuscle)
                    ),
                    COLUMNS as usize,
                ));

                // L14: Attribute Slot Browser (0..=36) with verified .text slot names
                let sel_idx = self.attr_selected_idx;
                let sel_name = attr_slot_label(sel_idx);
                out.push(sanitize_line(
                    &format!(
                        "{} 属性浏览    < 槽#{sel_idx:02} {sel_name} > 左右切槽",
                        mark(Row::AttrSelect)
                    ),
                    COLUMNS as usize,
                ));

                // L15: Non-selectable live ECS Comp 8 slot readout
                let sel_info = self.live_attr_slot(sel_idx);
                let nat_rank = if snap.selected_attr_idx == sel_idx {
                    snap.selected_attr_rank
                } else {
                    None
                };
                let slot_detail = if !self.verified.attr_comp {
                    match nat_rank {
                        Some(r) => format!("ECS未校验 (原生值:{r})"),
                        None => "ECS组件8未校验".to_owned(),
                    }
                } else if let Some(i) = sel_info {
                    let nat_tail = nat_rank.map_or(String::new(), |r| format!(" 原生:{r}"));
                    format!(
                        "基:{} 加:{} 上限:{} 经验:{}{nat_tail}",
                        i.base_rank,
                        i.bonus_rank,
                        i.effective_max_rank(),
                        i.xp
                    )
                } else {
                    "空指针/未分配 (禁止写入, 仅可浏览)".to_owned()
                };
                out.push(sanitize_line(
                    &format!("  槽位详情    {slot_detail}"),
                    COLUMNS as usize,
                ));

                // L16: Safe clamped write for selected attribute slot
                out.push(sanitize_line(
                    &format!(
                        "{} 调整该属性  < 目标:{} > 左右微调 回车安全写入",
                        mark(Row::AttrApply),
                        self.attr_desired_rank
                    ),
                    COLUMNS as usize,
                ));

                // L17: Restore All Vitals 0..=5
                out.push(sanitize_line(
                    &format!(
                        "{} [体征全满]  回车恢复全部体征 0-5 至各自原生上限",
                        mark(Row::VitalsRestore)
                    ),
                    COLUMNS as usize,
                ));

                // L18: Lock All Vitals 0..=5
                let vitals_desc = if snap.vitals_valid {
                    let active = snap.vitals_max.iter().filter(|&&m| m > 0.0).count();
                    let full = snap
                        .vitals_cur
                        .iter()
                        .zip(snap.vitals_max.iter())
                        .filter(|&(&c, &m)| m > 0.0 && c + 0.5 >= m)
                        .count();
                    format!("({full}/{active}满)")
                } else {
                    "(无数据)".to_owned()
                };
                out.push(sanitize_line(
                    &format!(
                        "{} 体征锁定    {}  定时保活体征 0-5 {vitals_desc}",
                        mark(Row::VitalsLock),
                        onoff(self.vitals_lock)
                    ),
                    COLUMNS as usize,
                ));

                // L19..L24: Criminal Profile (Jason & Lucia) + concise note (6 lines, exact LINES = 28)
                let cp_hdr = if self.verified.crime_profile {
                    "[犯罪侧写] 左右切四档 回车写入 (重开暂停菜单立即可见)"
                } else {
                    "[犯罪侧写 (未校验: 已禁止写入)]"
                };
                out.push(sanitize_line(cp_hdr, COLUMNS as usize));
                let (j_lbl, j_sc) = CRIME_PROFILE_PRESETS[self.crime_jason_idx];
                let j_live = match self.live_crime_profile(KEY_JASON) {
                    Some(v) => format!("当前:{}({v:+.0})", crime_profile_tier_label(v)),
                    None => "当前:无数据".to_owned(),
                };
                out.push(sanitize_line(
                    &format!("{} 杰森 · 犯罪侧写  < {j_lbl} {j_sc:+.0} >  {j_live}", mark(Row::CrimeProfileJason)),
                    COLUMNS as usize,
                ));
                let (l_lbl, l_sc) = CRIME_PROFILE_PRESETS[self.crime_lucia_idx];
                let l_live = match self.live_crime_profile(KEY_LUCIA) {
                    Some(v) => format!("当前:{}({v:+.0})", crime_profile_tier_label(v)),
                    None => "当前:无数据".to_owned(),
                };
                out.push(sanitize_line(
                    &format!("{} 露西娅 · 犯罪侧写 < {l_lbl} {l_sc:+.0} >  {l_live}", mark(Row::CrimeProfileLucia)),
                    COLUMNS as usize,
                ));
                out.push(sanitize_line(
                    "  四档含义: 专业(+90) / 老练(-25) / 暴力(-60) / 疯狂(-90)",
                    COLUMNS as usize,
                ));
                out.push(sanitize_line(
                    "  提示: 侧写修改后重开暂停菜单立即可见; 移速加速自动跳过载具",
                    COLUMNS as usize,
                ));
                out.push(sanitize_line(
                    "  属性37槽已解码名称(空槽禁写); #02近战耐力/#03特殊技能/#29肌肉/#35射击",
                    COLUMNS as usize,
                ));
            }
            TrainerTab::Scanner => {
                // L03: Scanner header
                let scan_state = if self.scan_running.load(Ordering::Relaxed) {
                    format!("扫描中 {}MB...", self.scan_progress_mb.load(Ordering::Relaxed))
                } else {
                    self.scan_status.clone()
                };
                let scan_hdr = if self.scanner_write_authorized() {
                    "[内存扫描器]"
                } else {
                    "[内存扫描器(只读)]"
                };
                out.push(sanitize_line(
                    &format!(
                        "{scan_hdr} 命中:{} 冻结:{}  {scan_state}",
                        self.candidates.len(),
                        self.frozen.len()
                    ),
                    COLUMNS as usize,
                ));
                // L04..L08: Scanner controls
                out.push(sanitize_line(
                    &format!("{} 数值类型    < {} >", mark(Row::ScanType), self.scan_kind.label()),
                    COLUMNS as usize,
                ));
                let input_show = if self.target_input.is_empty() {
                    "_".to_owned()
                } else {
                    format!("{}_", self.target_input)
                };
                out.push(sanitize_line(
                    &format!("{} 目标数值    {input_show}", mark(Row::ScanTarget)),
                    COLUMNS as usize,
                ));
                let new_label = if self.scan_running.load(Ordering::Relaxed) {
                    "取消当前扫描"
                } else {
                    "搜索可写私有内存 (现金/弹药/任意数值)"
                };
                out.push(sanitize_line(
                    &format!("{} [首次扫描]  {new_label}", mark(Row::ScanNew)),
                    COLUMNS as usize,
                ));
                out.push(sanitize_line(
                    &format!("{} [再次筛选]  从当前结果中继续精确过滤", mark(Row::ScanNext)),
                    COLUMNS as usize,
                ));
                out.push(sanitize_line(
                    &format!(
                        "{} 命中操作    < {} >",
                        mark(Row::ScanAction),
                        self.hit_action.label()
                    ),
                    COLUMNS as usize,
                ));

                // L09..L16: Top 8 candidate hits
                let hit_kind = self.candidates_kind.unwrap_or(self.scan_kind);
                for i in 0..MAX_HITS_SHOWN {
                    if let Some(&hit) = self.candidates.get(i) {
                        let addr = hit.addr;
                        let mut raw = [0u8; 4];
                        let val_str = if safe_read_bytes(addr, &mut raw) {
                            ScanValue::from_bytes(hit_kind, raw).format_short()
                        } else {
                            "无数据".to_owned()
                        };
                        let frz = if self.is_frozen(addr) { "[冻结]" } else { "      " };
                        out.push(sanitize_line(
                            &format!(
                                "{} {}: {:012X}  值:{:<11} {frz} 左:冻结 右:+1万",
                                mark(Row::ScanHit(i)),
                                i + 1,
                                addr,
                                val_str
                            ),
                            COLUMNS as usize,
                        ));
                    } else if i == 0 && self.candidates.is_empty() {
                        out.push(sanitize_line(
                            "  (数字键输入现金/数值 -> 首次扫描 -> 变动后再输入 -> 再次筛选)",
                            COLUMNS as usize,
                        ));
                    } else {
                        out.push(String::new());
                    }
                }

                // L17..L24: Usage guide + padding (8 lines)
                out.push(String::new());
                out.push(sanitize_line("[扫描器使用说明]", COLUMNS as usize));
                out.push(sanitize_line(
                    "  1. 数字键输入现金/弹药数值 -> 选中[首次扫描]按回车",
                    COLUMNS as usize,
                ));
                out.push(sanitize_line(
                    "  2. 回游戏让数值变化 -> 输入新值 -> 选中[再次筛选]按回车",
                    COLUMNS as usize,
                ));
                out.push(sanitize_line(
                    "  3. 命中行支持: 回车执行操作  左键冻结  右键快速 +10000",
                    COLUMNS as usize,
                ));
                out.push(sanitize_line(
                    "  4. 切换角色或读档时自动清空旧候选与冻结项以防崩溃",
                    COLUMNS as usize,
                ));
                out.push(String::new());
                out.push(String::new());
            }
        }

        // Pad shorter tabs to exact `LINES - 3` before the 3-line footer.
        while out.len() + 3 < LINES as usize {
            out.push(String::new());
        }

        // Bottom rule, Note line, Footer
        out.push("-".repeat(COLUMNS as usize));
        out.push(sanitize_line(&self.note, COLUMNS as usize));
        out.push(sanitize_line(
            "F6/ESC关 | TAB切页 | 上下选 | 左右调 | 0-9输入 | 回车执行",
            COLUMNS as usize,
        ));
        debug_assert_eq!(out.len(), LINES as usize);
        out
    }

    fn draw_inner(
        &mut self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
    ) -> bool {
        if self.failed || !is_open() {
            return false;
        }
        let scale = if height >= 2000 { 2 } else { 1 };
        if self
            .buffers
            .as_ref()
            .is_none_or(|b| (b.format, b.scale) != (format, scale))
        {
            std::mem::forget(self.buffers.take());
            self.buffers = Buffers::new(host, format, scale);
            self.failed = self.buffers.is_none();
            self.changed = true;
        }
        if self.buffers.as_ref().is_some_and(|b| b.hdr != crate::hdr::hdr_active()) {
            self.changed = true;
        }
        let lines = if self.changed {
            Some(self.lines())
        } else {
            None
        };
        let Some(buffers) = &mut self.buffers else { return false };
        if let Some(lines) = lines {
            self.changed = false;
            buffers.write(&lines);
        }
        let (bw, bh) = box_size(scale);
        let (w, h) = (bw.min(width), bh.min(height));
        if w == 0 || h == 0 {
            return false;
        }
        let (x, y) = ((width - w) / 2, (height - h) / 2);
        // SAFETY: open command list and live resources; destination box lies within backbuffer.
        unsafe {
            if std::mem::take(&mut buffers.fresh) {
                if std::mem::replace(&mut buffers.used, true) {
                    list.ResourceBarrier(&[transition(
                        &buffers.card,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    )]);
                }
                list.CopyResource(&buffers.card, &buffers.uploads[buffers.turn].0);
                list.ResourceBarrier(&[transition(
                    &buffers.card,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
            }
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&buffers.card),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: format,
                            Width: bw,
                            Height: bh,
                            Depth: 1,
                            RowPitch: buffers.pitch,
                        },
                    },
                },
            };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(back),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let part = D3D12_BOX {
                left: 0,
                top: 0,
                front: 0,
                right: w,
                bottom: h,
                back: 1,
            };
            list.CopyTextureRegion(&to, x, y, 0, &from, Some(&part));
        }
        true
    }
}

/// Preserves all printable Unicode characters (never replacing valid CJK glyphs with `-`)
/// while stripping control characters and clamping cleanly to `max_cols` half-width columns.
fn sanitize_line(s: &str, max_cols: usize) -> String {
    let mut out = String::with_capacity(s.len());
    let mut cols = 0usize;
    for raw in s.chars() {
        let ch = if raw.is_control() { ' ' } else { raw };
        let w = char_cols(ch);
        if cols + w > max_cols {
            break;
        }
        out.push(ch);
        cols += w;
    }
    out
}

fn global() -> &'static Mutex<Trainer> {
    static INSTANCE: OnceLock<Mutex<Trainer>> = OnceLock::new();
    INSTANCE.get_or_init(|| Mutex::new(Trainer::new_headless()))
}

/// Ensures the trainer global instance is initialized at presenter startup.
pub fn init() {
    let _ = global();
}

/// Dispatches one keyboard event from `gameinput.rs` to the trainer.
pub fn handle_key_event(vk: u16) {
    if let Ok(mut t) = global().lock() {
        t.handle_key(vk);
    }
}

/// Per-frame trainer background update (world-context reconciliation, scan polling,
/// active locks/freezes, `BENCH_SCENE_FILE`/`SPAWN_POS`, and UI refresh timer).
pub fn tick_background() {
    if let Ok(mut t) = global().lock() {
        t.tick_background_inner();
    }
}

/// Per-frame trainer overlay draw (called from `host.rs` and `dlssfg.rs` after `overlay::record`).
pub(crate) fn draw(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    extent: (u32, u32),
    format: DXGI_FORMAT,
) -> bool {
    if !is_open() {
        return false;
    }
    if let Ok(mut t) = global().lock() {
        t.draw_inner(host, list, back, extent, format)
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_RELEASE, MEM_RESERVE, VirtualAlloc, VirtualFree, VirtualProtect,
    };

    /// 1. AOB matching (exact + wildcard + mismatch) and unverified write refusal.
    #[test]
    fn aob_match_and_unverified_write_refusal() {
        let pat: &[Option<u8>] = aob![0x48, 0x8b, _, 0x4a, 0x54];
        assert!(match_aob(&[0x48, 0x8b, 0x35, 0x4a, 0x54, 0x90], pat));
        assert!(match_aob(&[0x48, 0x8b, 0x05, 0x4a, 0x54], pat));
        assert!(!match_aob(&[0x48, 0x8b, 0x35, 0x4a, 0x55], pat));
        assert!(!match_aob(&[0x48, 0x8b, 0x35, 0x4a], pat));

        // Verify against a real VirtualAlloc buffer: exact match passes, 1-byte tamper fails.
        // SAFETY: fresh private RW page allocated and freed within this test.
        let mem = unsafe {
            VirtualAlloc(std::ptr::null(), 0x2000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
                as *mut u8
        };
        assert!(!mem.is_null());
        let site = AobSite {
            name: "TEST_SITE",
            rva: 0x100,
            pattern: aob![0xc5, 0xfa, 0x10, 0x15, _, 0x22, 0xbb, 0x04],
        };
        let good = [0xc5u8, 0xfa, 0x10, 0x15, 0xa1, 0x22, 0xbb, 0x04];
        // SAFETY: writing inside our allocated 0x2000-byte buffer.
        unsafe { std::ptr::copy_nonoverlapping(good.as_ptr(), mem.add(0x100), good.len()) };
        assert!(verify_site(mem as usize, 0x2000, &site));
        assert!(!verify_site(mem as usize, 0x104, &site), "out-of-bounds RVA rejected");

        // Mutate one byte -> verify_site MUST reject.
        // SAFETY: inside allocated buffer.
        unsafe { *mem.add(0x100) = 0x90 };
        assert!(!verify_site(mem as usize, 0x2000, &site));

        // Unverified Trainer MUST refuse writing to target memory.
        let mut t = Trainer::new_headless();
        t.image = Some((mem as usize, 0x2000));
        t.verified = VerifiedFeatures::default(); // all false (UNVERIFIED)
        assert!(!t.apply_time_scale());
        assert!(!t.write_clock_hm(12, 0));
        assert!(!t.apply_clock_freeze());
        assert!(!t.apply_weather());
        assert!(!t.apply_health_full());
        assert!(!t.apply_stamina_full());
        assert!(!t.apply_armor_full());
        assert!(!t.clear_wanted_now());
        assert!(!t.apply_never_wanted());
        assert!(t.live_world_pos().is_none());
        assert!(!t.execute_teleport(
            WorldPos {
                x: 100.0,
                y: 200.0,
                z: 30.0
            },
            true
        ));

        // UI reports 未校验 when AOB fails.
        let rendered = t.lines();
        assert!(rendered.iter().any(|l| l.contains("时间流速") && l.contains("未校验")));
        assert!(rendered.iter().any(|l| l.contains("游戏时间") && l.contains("未校验")));
        assert!(rendered.iter().any(|l| l.contains("通缉星级") && l.contains("未校验")));
        assert!(rendered.iter().any(|l| l.contains("当前坐标") && l.contains("未校验")));
        assert!(rendered.iter().any(|l| l.contains("执行传送") && l.contains("未校验")));

        // SAFETY: freeing the allocation we created above.
        unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
    }

    /// 2. Memory safety guards: null/range, PAGE_READONLY, PAGE_NOACCESS, PAGE_GUARD, PAGE_READWRITE.
    #[test]
    fn memory_safety_guards_enforce_permissions() {
        // Invalid addresses rejected cleanly without faulting.
        assert!(!can_read(0, 4));
        assert!(!can_write(0, 4));
        assert!(!can_read(0x1000, 4));
        assert!(!can_write(USER_ADDR_MAX, 8));
        let mut sink = [0u8; 4];
        assert!(!safe_read_bytes(0, &mut sink));
        assert!(!safe_write_bytes(0, &[1, 2, 3, 4]));

        // SAFETY: fresh 1-page allocation owned by this test.
        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
                as *mut u8
        };
        assert!(!page.is_null());
        let addr = page as usize;

        // RW page: both read and write succeed.
        assert!(can_read(addr, 4));
        assert!(can_write(addr, 4));
        assert!(safe_write_bytes(addr, &0x1122_3344u32.to_le_bytes()));
        assert_eq!(read_u32(addr), Some(0x1122_3344));

        // Flip to PAGE_READONLY: read succeeds, write MUST be refused and bytes unchanged.
        let mut old = 0u32;
        // SAFETY: valid page owned by this test.
        assert_ne!(unsafe { VirtualProtect(page.cast(), 0x1000, PAGE_READONLY, &mut old) }, 0);
        assert!(can_read(addr, 4));
        assert!(!can_write(addr, 4));
        assert!(!safe_write_bytes(addr, &0xdead_beefu32.to_le_bytes()));
        assert_eq!(read_u32(addr), Some(0x1122_3344));

        // Flip to PAGE_READWRITE | PAGE_GUARD: BOTH read and write MUST be refused without faulting.
        // SAFETY: valid page owned by this test.
        assert_ne!(
            unsafe {
                VirtualProtect(page.cast(), 0x1000, PAGE_READWRITE | PAGE_GUARD, &mut old)
            },
            0
        );
        assert!(!can_read(addr, 4));
        assert!(!can_write(addr, 4));
        assert!(!safe_read_bytes(addr, &mut sink));
        assert!(!safe_write_bytes(addr, &[9, 9, 9, 9]));

        // Flip to PAGE_NOACCESS: BOTH read and write MUST be refused.
        // SAFETY: valid page owned by this test.
        assert_ne!(unsafe { VirtualProtect(page.cast(), 0x1000, PAGE_NOACCESS, &mut old) }, 0);
        assert!(!can_read(addr, 4));
        assert!(!can_write(addr, 4));
        assert!(!safe_read_bytes(addr, &mut sink));
        assert!(!safe_write_bytes(addr, &[9, 9, 9, 9]));

        // SAFETY: freeing test allocation.
        unsafe { VirtualFree(page.cast(), 0, MEM_RELEASE) };
    }

    /// 3. Rockstar `rage::Obfuscated<f32>` meter segment encode/decode exact round-trip
    ///    and full synthetic meter read + refill verification.
    #[test]
    fn obfuscated_meter_round_trip_and_refill() {
        let keys = [0u32, 1, 0x1234_5678, 0x9e37_79b9, 0xffff_ffff, 0xdead_beef];
        let vals = [0.0_f32, 1.0, 42.5, 100.0, 250.75, 999.25];
        for &key in &keys {
            for &val in &vals {
                let enc = encode_meter_current(val, key);
                let dec = decode_meter_current(enc, key);
                assert_eq!(dec.to_bits(), val.to_bits(), "key={key:#x} val={val}");
            }
        }

        // Helper inverse encoders matching decode_meter_base_max / mult / cap / flag.
        let enc_base_max = |v: f32, key: u32| -> u32 {
            let k = key.rotate_right(0x12);
            let shift = (k & 0xf) + 3;
            (!v.to_bits()).rotate_left(0x10).rotate_right(shift) ^ k
        };
        let enc_mult = |v: f32, key: u32| -> u32 {
            let k = key.rotate_right(0x11);
            let shift = (k & 0xf) + 5;
            (!v.to_bits()).rotate_left(0x10).rotate_right(shift) ^ k
        };
        let enc_cap = |v: f32, key: u32| -> u32 {
            let k = key.rotate_right(0x11);
            let shift = (k & 0xf) + 4;
            (!v.to_bits()).rotate_right(shift).rotate_left(0x10) ^ k
        };
        let enc_flag = |flag: u8, key: u8| -> u8 {
            let k = key.rotate_left(1);
            let shift = ((k & 3) + 1) as u32;
            flag.rotate_right(shift) ^ k
        };

        let mut seg = [0u8; 0x44];
        let (k_cur, k_max, k_cap, k_mul, k_flg) = (0x1357_9bdf, 0x2468_ace0, 0xdead_c0de, 0xfeed_face, 0x5au8);
        seg[0x04..0x08].copy_from_slice(&encode_meter_current(37.5, k_cur).to_le_bytes());
        seg[0x08..0x0c].copy_from_slice(&k_cur.to_le_bytes());
        seg[0x0c..0x10].copy_from_slice(&enc_base_max(200.0, k_max).to_le_bytes());
        seg[0x10..0x14].copy_from_slice(&k_max.to_le_bytes());
        seg[0x14..0x18].copy_from_slice(&enc_cap(150.0, k_cap).to_le_bytes());
        seg[0x18..0x1c].copy_from_slice(&k_cap.to_le_bytes());
        seg[0x1c..0x20].copy_from_slice(&enc_mult(1.0, k_mul).to_le_bytes());
        seg[0x20..0x24].copy_from_slice(&k_mul.to_le_bytes());
        seg[0x3e] = enc_flag(0x00, k_flg); // cap applies -> min(200*1, 150) = 150
        seg[0x3f] = k_flg;

        let mut meter = [0u8; 0x48];
        meter[0x04..0x08].copy_from_slice(&1u32.to_le_bytes());
        meter[0x08..0x10].copy_from_slice(&(seg.as_ptr() as u64).to_le_bytes());
        meter[0x40..0x44].copy_from_slice(&37.5_f32.to_le_bytes());

        let m_addr = meter.as_ptr() as usize;
        assert_eq!(read_meter_totals(m_addr), Some((37.5, 150.0)));
        assert!(refill_meter_to_full(m_addr));
        assert_eq!(read_meter_totals(m_addr), Some((150.0, 150.0)));
        assert_eq!(read_f32(m_addr + 0x40), Some(150.0));
    }

    /// 4. Mini memory scanner full closed loop (`NEW SCAN -> change -> NEXT SCAN -> SET/+10K/+100K -> FREEZE`)
    ///    for both `INT32` (cash) and `FLOAT` (stamina/health) on local Vec buffers.
    #[test]
    fn scanner_full_closed_loop_int32_and_float() {
        // --- INT32 loop (e.g. cash $407 -> spend $1 -> $406 -> +100000 -> FREEZE) ---
        let mut buf = vec![0u8; 4096];
        let write_i32_buf = |b: &mut [u8], off: usize, v: i32| {
            b[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        // Three false positives + one true cash slot at offset 0x240.
        write_i32_buf(&mut buf, 0x040, 407);
        write_i32_buf(&mut buf, 0x120, 407);
        write_i32_buf(&mut buf, 0x240, 407);
        write_i32_buf(&mut buf, 0x800, 2480);

        let base = buf.as_ptr() as usize;
        let mut hits = Vec::new();
        scan_buffer_new(&buf, base, ScanValue::Int32(407), MAX_CANDIDATES, &mut hits);
        assert_eq!(hits.len(), 3);
        assert!(hits.contains(&(base + 0x240)));

        // Spend $1 in game at 0x240 (407 -> 406); other slots stay 407.
        write_i32_buf(&mut buf, 0x240, 406);
        let narrowed = scan_buffer_next(&buf, base, &hits, ScanValue::Int32(406));
        assert_eq!(narrowed, vec![base + 0x240]);

        let alloc_base = query_private_rw_alloc_base(base + 0x240, 4).expect("heap Vec is MEM_PRIVATE RW");
        let live_ctx = ScannerContext {
            image_base: 0x14000_0000,
            ped: 0x2000_0000,
            ecs_id: 0x0006_0001,
        };

        let mut t = Trainer::new_headless();
        t.scan_kind = ScanKind::Int32;
        t.candidates = narrowed
            .iter()
            .map(|&addr| ScanHit { addr, alloc_base })
            .collect();
        t.candidates_kind = Some(ScanKind::Int32);
        t.candidates_ctx = Some(live_ctx);
        t.target_input = "5000".to_owned();

        // Unverified image (AOB:0/7) MUST refuse scanner edits and freezes (read-only until AOB passes).
        assert!(!t.scanner_write_authorized());
        assert!(!t.apply_hit_action(0, HitAction::SetTarget));
        assert!(!t.apply_hit_action(0, HitAction::ToggleFreeze));
        assert_eq!(read_i32(base + 0x240), Some(406));

        // Authorize supported image + live world context.
        t.image = Some((live_ctx.image_base, 0x1000_0000));
        t.verified.local_ped = true;
        t.verified.health = true;
        t.test_scanner_ctx = Some(Some(live_ctx));
        t.last_scanner_ctx = Some(live_ctx);

        // SET -> 5000
        assert!(t.apply_hit_action(0, HitAction::SetTarget));
        assert_eq!(read_i32(base + 0x240), Some(5000));
        // +10000 -> 15000
        assert!(t.apply_hit_action(0, HitAction::Add10k));
        assert_eq!(read_i32(base + 0x240), Some(15_000));
        // +100000 -> 115000
        assert!(t.apply_hit_action(0, HitAction::Add100k));
        assert_eq!(read_i32(base + 0x240), Some(115_000));
        // FREEZE ON -> simulate game spending money -> apply_freezes restores 115000
        assert!(t.apply_hit_action(0, HitAction::ToggleFreeze));
        assert!(t.is_frozen(base + 0x240));
        write_i32_buf(&mut buf, 0x240, 123);
        assert_eq!(read_i32(base + 0x240), Some(123));
        t.apply_freezes();
        assert_eq!(read_i32(base + 0x240), Some(115_000));
        // FREEZE OFF
        assert!(t.apply_hit_action(0, HitAction::ToggleFreeze));
        assert!(!t.is_frozen(base + 0x240));

        // --- FLOAT loop (100.0 -> 87.5 -> SET 250.5 -> FREEZE) ---
        let mut fbuf = vec![0u8; 2048];
        let write_f32_buf = |b: &mut [u8], off: usize, v: f32| {
            b[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        write_f32_buf(&mut fbuf, 0x080, 100.0);
        write_f32_buf(&mut fbuf, 0x300, 99.99); // within FLOAT_EPSILON of 100.0
        write_f32_buf(&mut fbuf, 0x500, 42.0);
        let fbase = fbuf.as_ptr() as usize;
        let falloc = query_private_rw_alloc_base(fbase + 0x300, 4).expect("heap Vec is MEM_PRIVATE RW");

        let mut fhits = Vec::new();
        scan_buffer_new(&fbuf, fbase, ScanValue::Float(100.0), MAX_CANDIDATES, &mut fhits);
        assert_eq!(fhits, vec![fbase + 0x080, fbase + 0x300]);

        write_f32_buf(&mut fbuf, 0x300, 87.5);
        let fnarrow = scan_buffer_next(&fbuf, fbase, &fhits, ScanValue::Float(87.5));
        assert_eq!(fnarrow, vec![fbase + 0x300]);

        t.scan_kind = ScanKind::Float;
        t.candidates = fnarrow
            .iter()
            .map(|&addr| ScanHit { addr, alloc_base: falloc })
            .collect();
        t.candidates_kind = Some(ScanKind::Float);
        t.candidates_ctx = Some(live_ctx);
        t.target_input = "250.5".to_owned();
        assert!(t.apply_hit_action(0, HitAction::SetTarget));
        assert_eq!(read_f32(fbase + 0x300), Some(250.5));
        assert!(t.apply_hit_action(0, HitAction::ToggleFreeze));
        write_f32_buf(&mut fbuf, 0x300, 10.0);
        t.apply_freezes();
        assert_eq!(read_f32(fbase + 0x300), Some(250.5));
    }

    /// 5. F6 toggle state machine, numeric input, and UI font/column hygiene.
    #[test]
    fn f6_state_machine_f1_exclusion_f3_coexistence_and_ui_fit() {
        // Ensure clean initial state.
        close_for_menu();

        let mut t = Trainer::new_headless();

        // Press F6 -> F6 opens.
        t.handle_key(VK_F6);
        assert!(is_open());

        // Cycle all 4 tabs via TAB (`Main -> EconomyCombat -> Skills -> Scanner`), then test numeric input on Scanner.
        assert_eq!(t.tab, TrainerTab::Main);
        t.handle_key(VK_TAB);
        assert_eq!(t.tab, TrainerTab::EconomyCombat);
        t.handle_key(VK_TAB);
        assert_eq!(t.tab, TrainerTab::Skills);
        t.handle_key(VK_TAB);
        assert_eq!(t.tab, TrainerTab::Scanner);
        t.at = 2; // Row::ScanTarget (0: TabSwitch, 1: ScanType, 2: ScanTarget)
        assert_eq!(t.current_row(), Row::ScanTarget);
        t.handle_key(VK_DELETE);
        assert_eq!(t.target_input, "");
        t.handle_key(b'2' as u16);
        t.handle_key(VK_NUMPAD0 + 4);
        t.handle_key(b'8' as u16);
        t.handle_key(VK_NUMPAD0);
        assert_eq!(t.target_input, "2480");
        t.handle_key(VK_BACK);
        assert_eq!(t.target_input, "248");
        // Dot ignored in INT32 mode, accepted in FLOAT mode.
        t.handle_key(VK_OEM_PERIOD);
        assert_eq!(t.target_input, "248");
        t.scan_kind = ScanKind::Float;
        t.handle_key(VK_OEM_PERIOD);
        t.handle_key(b'5' as u16);
        assert_eq!(t.target_input, "248.5");

        // Closing via menu exclusion closes F6 cleanly.
        close_for_menu();
        assert!(!is_open());

        // Re-open F6 and close with ESC -> closed.
        t.handle_key(VK_F6);
        assert!(is_open());
        t.handle_key(VK_ESCAPE);
        assert!(!is_open());

        // UI fit & glyph hygiene across ALL selectable rows in ALL 4 tabs (populated slots + undo + hits).
        let dummy = vec![0u8; 64];
        let dbase = dummy.as_ptr() as usize;
        let dalloc = query_private_rw_alloc_base(dbase, 4).unwrap_or(dbase);
        t.candidates = (0..8)
            .map(|i| ScanHit {
                addr: dbase + i * 4,
                alloc_base: dalloc,
            })
            .collect();
        t.candidates_kind = Some(t.scan_kind);
        t.tp_book.save_current_slot(WorldPos {
            x: 1234.5,
            y: -567.8,
            z: 24.3,
        });
        t.tp_book.push_undo(WorldPos {
            x: -100.0,
            y: 250.5,
            z: 18.0,
        });
        t.tp_input_x = "1234.5".to_owned();
        t.tp_input_y = "-567.8".to_owned();
        t.tp_input_z = "24.3".to_owned();
        t.note = "已将杰森现金设为 $20000 (消费/拾取刷新HUD)".to_owned();
        for tab in TrainerTab::ALL {
            t.tab = tab;
            for at in 0..t.rows().len() {
                t.at = at;
                let lines = t.lines();
                assert_eq!(lines.len(), LINES as usize, "tab={tab:?} at={at}");
                for line in &lines {
                    assert!(
                        trainer_zh_font::str_cols(line) <= COLUMNS as usize,
                        "too wide ({} cols) tab={tab:?}: {line}",
                        trainer_zh_font::str_cols(line)
                    );
                    for ch in line.chars() {
                        assert!(
                            has_glyph(ch),
                            "missing embedded glyph for {:?} in {line}",
                            ch
                        );
                    }
                }
            }
        }
    }

    /// 6. Real multi-threaded `VirtualQuery` + `ReadProcessMemory` `NEW SCAN -> change -> NEXT SCAN`
    ///    against an actual `VirtualAlloc` `MEM_PRIVATE` RW region.
    #[test]
    fn background_process_virtualquery_new_and_next_scan() {
        // SAFETY: fresh private RW page owned and freed by this test.
        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
                as *mut u8
        };
        assert!(!page.is_null());
        let target_addr = page as usize + 0x180;
        let sentinel_a: i32 = 718_281_828;
        let sentinel_b: i32 = 718_281_829;
        assert!(write_i32(target_addr, sentinel_a));

        let mut t = Trainer::new_headless();
        t.scan_kind = ScanKind::Int32;
        t.target_input = sentinel_a.to_string();
        t.start_new_scan();

        let deadline = Instant::now() + Duration::from_secs(10);
        while t.scan_running.load(Ordering::Acquire) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(!t.scan_running.load(Ordering::Acquire), "NEW SCAN timed out");
        t.poll_scan_results();
        assert!(
            t.candidates.iter().any(|h| h.addr == target_addr),
            "expected {target_addr:#x} in {} candidates (status={})",
            t.candidates.len(),
            t.scan_status
        );

        // Mutate value at target_addr and narrow with NEXT SCAN.
        assert!(write_i32(target_addr, sentinel_b));
        t.target_input = sentinel_b.to_string();
        t.start_next_scan();
        let deadline2 = Instant::now() + Duration::from_secs(5);
        while t.scan_running.load(Ordering::Acquire) && Instant::now() < deadline2 {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(!t.scan_running.load(Ordering::Acquire), "NEXT SCAN timed out");
        t.poll_scan_results();
        assert!(
            t.candidates.iter().any(|h| h.addr == target_addr),
            "expected {target_addr:#x} after NEXT SCAN (got {:?})",
            t.candidates
        );

        // SAFETY: freeing test allocation.
        unsafe { VirtualFree(page.cast(), 0, MEM_RELEASE) };
    }

    /// 7. Regression tests for scanner lifetime invalidation, type-switch isolation,
    ///    and close-cancels-scan invariants.
    #[test]
    fn scanner_world_lifetime_type_switch_and_close_cancel_guards() {
        let buf = vec![0u8; 256];
        let slot = buf.as_ptr() as usize + 0x40;
        let alloc_base = query_private_rw_alloc_base(slot, 4).expect("MEM_PRIVATE RW");
        assert!(write_i32(slot, 500));

        let ctx_a = ScannerContext {
            image_base: 0x14000_0000,
            ped: 0x3000_0000,
            ecs_id: 0x0006_0010,
        };
        let ctx_b = ScannerContext {
            image_base: 0x14000_0000,
            ped: 0x3000_9000,
            ecs_id: 0x0006_0011,
        };

        let mut t = Trainer::new_headless();
        t.image = Some((ctx_a.image_base, 0x1000_0000));
        t.verified.local_ped = true;
        t.verified.health = true;
        t.test_scanner_ctx = Some(Some(ctx_a));
        t.last_scanner_ctx = Some(ctx_a);
        t.scan_kind = ScanKind::Int32;
        t.candidates = vec![ScanHit { addr: slot, alloc_base }];
        t.candidates_kind = Some(ScanKind::Int32);
        t.candidates_ctx = Some(ctx_a);
        t.target_input = "999".to_owned();

        // Freeze slot under ctx_a.
        assert!(t.apply_hit_action(0, HitAction::ToggleFreeze));
        assert!(t.is_frozen(slot));

        // Simulate loading screen (no live ped): freezes & hits MUST clear immediately and NOT overwrite reused slot.
        t.test_scanner_ctx = Some(None);
        assert!(write_i32(slot, 42));
        t.apply_freezes();
        assert!(t.frozen.is_empty());
        assert!(t.candidates.is_empty());
        assert_eq!(read_i32(slot), Some(42), "reused object must not be overwritten after teardown");

        // Respawn into ctx_b with stale ctx_a hits injected: one-shot edit MUST be refused.
        t.test_scanner_ctx = Some(Some(ctx_b));
        t.reconcile_scanner_context();
        t.candidates = vec![ScanHit { addr: slot, alloc_base }];
        t.candidates_kind = Some(ScanKind::Int32);
        t.candidates_ctx = Some(ctx_a); // stale context!
        assert!(!t.apply_hit_action(0, HitAction::SetTarget));
        assert_eq!(read_i32(slot), Some(42));

        // Type-switch guard: INT32 hit -> switch to FLOAT -> hits cleared & in-flight INT32 result discarded.
        t.tab = TrainerTab::Scanner;
        t.scan_kind = ScanKind::Int32;
        t.candidates = vec![ScanHit { addr: slot, alloc_base }];
        t.candidates_kind = Some(ScanKind::Int32);
        t.candidates_ctx = Some(ctx_b);
        let stale_gen = t.scan_gen;
        t.at = 1; // Row::ScanType
        t.adjust_row(Row::ScanType, 1);
        assert_eq!(t.scan_kind, ScanKind::Float);
        assert!(t.candidates.is_empty());
        assert_eq!(t.candidates_kind, None);
        // Simulate an in-flight INT32 worker finishing after the type switch.
        {
            let mut s = t.scan_shared.lock().unwrap();
            s.candidates = vec![ScanHit { addr: slot, alloc_base }];
            s.kind = ScanKind::Int32;
            s.epoch = stale_gen;
            s.ctx = Some(ctx_b);
            s.status = "DONE: 1 HITS".to_owned();
            s.completed = true;
        }
        t.poll_scan_results();
        assert!(t.candidates.is_empty(), "stale INT32 scan result must be discarded after FLOAT switch");
        assert!(!t.apply_hit_action(0, HitAction::SetTarget));
        assert_eq!(read_i32(slot), Some(42), "float bits must never be written to cleared INT32 hit");

        // Closing F6 via ESC cancels any active scan immediately.
        TRAINER_OPEN.store(true, Ordering::Relaxed);
        t.scan_running.store(true, Ordering::Release);
        t.scan_cancel.store(false, Ordering::Relaxed);
        t.handle_key(VK_ESCAPE);
        assert!(!is_open());
        assert!(t.scan_cancel.load(Ordering::Relaxed), "ESC close must cancel active scan");

        // Closing F6 via F6 also cancels any active scan immediately.
        TRAINER_OPEN.store(true, Ordering::Relaxed);
        t.scan_running.store(true, Ordering::Release);
        t.scan_cancel.store(false, Ordering::Relaxed);
        t.handle_key(VK_F6);
        assert!(!is_open());
        assert!(t.scan_cancel.load(Ordering::Relaxed), "F6 close must cancel active scan");
    }

    /// 8. RAGE 9 32m sector-packed coordinate round-trip, NaN/Inf/out-of-bounds guards,
    ///    safe Z-lift, and nudge arithmetic.
    #[test]
    fn world_pos_sector_pack_unpack_and_validation_guards() {
        let samples = [
            WorldPos { x: 0.0, y: 0.0, z: 0.0 },
            WorldPos { x: 15.25, y: -15.75, z: 12.5 },
            WorldPos { x: 32.0, y: -32.0, z: 0.0 },
            WorldPos { x: 31.999, y: -32.001, z: -45.0 },
            WorldPos { x: -0.125, y: 64.5, z: 250.0 },
            WorldPos { x: -12_345.75, y: 24_680.25, z: 1024.5 },
            WorldPos { x: 49_999.0, y: -49_999.0, z: 9_998.0 },
        ];
        for p in samples {
            let packed = pack_sector_pos(p).expect("valid pos packs");
            let unpacked = unpack_sector_pos(packed).expect("packed pos unpacks");
            assert!((unpacked.x - p.x).abs() < 1e-3, "x mismatch: {p:?} vs {unpacked:?}");
            assert!((unpacked.y - p.y).abs() < 1e-3, "y mismatch: {p:?} vs {unpacked:?}");
            assert!((unpacked.z - p.z).abs() < 1e-3, "z mismatch: {p:?} vs {unpacked:?}");
        }

        // Verify negative sector encoding matches `vroundps imm8=3` (trunc toward zero):
        // x = -70.5 -> sector_x = -2 (-64.0), local_x = -6.5.
        let p_neg = WorldPos { x: -70.5, y: 98.25, z: 10.0 };
        let raw = pack_sector_pos(p_neg).unwrap();
        let lx = f32::from_le_bytes(raw[0..4].try_into().unwrap());
        let ly = f32::from_le_bytes(raw[4..8].try_into().unwrap());
        let w = u32::from_le_bytes(raw[12..16].try_into().unwrap());
        assert_eq!((w & 0xffff) as u16 as i16, -2);
        assert_eq!((w >> 16) as u16 as i16, 3);
        assert!((lx - (-6.5)).abs() < 1e-5);
        assert!((ly - 2.25).abs() < 1e-5);

        // NaN / Inf / out-of-world positions MUST be rejected.
        for bad in [
            WorldPos { x: f32::NAN, y: 0.0, z: 0.0 },
            WorldPos { x: 0.0, y: f32::INFINITY, z: 0.0 },
            WorldPos { x: 0.0, y: 0.0, z: f32::NEG_INFINITY },
            WorldPos { x: 60_000.0, y: 0.0, z: 10.0 },
            WorldPos { x: 0.0, y: -50_001.0, z: 10.0 },
            WorldPos { x: 0.0, y: 0.0, z: -501.0 },
            WorldPos { x: 0.0, y: 0.0, z: 10_001.0 },
        ] {
            assert!(!bad.is_valid(), "expected invalid: {bad:?}");
            assert!(pack_sector_pos(bad).is_none());
            assert!(bad.with_safe_lift(true).is_none());
        }

        // Corrupt raw buffer with huge local offset must be rejected by unpack.
        let mut corrupt = [0u8; 16];
        corrupt[0..4].copy_from_slice(&9000.0_f32.to_le_bytes());
        assert!(unpack_sector_pos(corrupt).is_none());

        // Safe Z-lift (+1.5m) and ceiling overflow guard.
        let base = WorldPos { x: 100.0, y: -200.0, z: 20.0 };
        let lifted = base.with_safe_lift(true).unwrap();
        assert!((lifted.z - 21.5).abs() < 1e-5);
        assert_eq!(base.with_safe_lift(false), Some(base));
        let near_ceil = WorldPos { x: 0.0, y: 0.0, z: WORLD_Z_MAX - 0.5 };
        assert!(near_ceil.with_safe_lift(true).is_none(), "lift above Z max rejected");

        // Nudge arithmetic & coordinate parser validation.
        assert_eq!(
            base.nudged(10.0, -50.0, 1.5),
            Some(WorldPos { x: 110.0, y: -250.0, z: 21.5 })
        );
        assert!(base.nudged(f32::NAN, 0.0, 0.0).is_none());
        assert!(base.nudged(60_000.0, 0.0, 0.0).is_none());
        assert_eq!(parse_coord_input("-1234.5"), Some(-1234.5));
        assert_eq!(parse_coord_input(""), None);
        assert_eq!(parse_coord_input("-"), None);
        assert_eq!(parse_coord_input("NaN"), None);
        assert_eq!(parse_coord_input("inf"), None);
        assert_eq!(parse_coord_input("999999"), None);
    }

    /// 9. TeleportBook custom save slots, LIFO undo stack eviction, safe lift toggle,
    ///    and coordinate input / nudge keyboard UX.
    #[test]
    fn teleport_book_slots_undo_stack_and_ui_editing() {
        let mut book = TeleportBook::default();
        assert!(book.safe_lift_z, "safe Z-lift defaults to ON");
        assert_eq!(book.step_meters(), 10.0);
        assert!(book.selected_pos().is_none());

        // Save distinct positions to slots 1..3.
        let p1 = WorldPos { x: 10.0, y: 20.0, z: 30.0 };
        let p2 = WorldPos { x: -400.0, y: 500.0, z: 60.0 };
        assert!(book.save_current_slot(p1));
        book.cycle_slot(1);
        assert_eq!(book.selected_slot, 1);
        assert!(book.selected_pos().is_none());
        assert!(book.save_current_slot(p2));
        book.cycle_slot(-1);
        assert_eq!(book.selected_pos(), Some(p1));

        // Invalid position refused by save_current_slot.
        assert!(!book.save_current_slot(WorldPos { x: f32::NAN, y: 0.0, z: 0.0 }));

        // Undo stack caps at TP_UNDO_MAX (8) dropping oldest entry, LIFO pop order.
        for i in 0..(TP_UNDO_MAX + 3) {
            book.push_undo(WorldPos { x: i as f32 * 10.0, y: 0.0, z: 5.0 });
        }
        assert_eq!(book.undo_stack.len(), TP_UNDO_MAX);
        assert_eq!(book.peek_undo().unwrap().x, ((TP_UNDO_MAX + 2) * 10) as f32);
        assert_eq!(book.pop_undo().unwrap().x, ((TP_UNDO_MAX + 2) * 10) as f32);
        // Oldest surviving item is index 3 (30.0).
        while book.undo_stack.len() > 1 {
            let _ = book.pop_undo();
        }
        assert_eq!(book.pop_undo().unwrap().x, 30.0);
        assert!(book.pop_undo().is_none());

        // UI editing for TpInputX/Y/Z and step switching (10m <-> 50m).
        TRAINER_OPEN.store(true, Ordering::Relaxed);
        let mut t = Trainer::new_headless();
        t.tab = TrainerTab::Main;
        let step_idx = t.rows().iter().position(|&r| r == Row::TpStep).unwrap();
        t.at = step_idx;
        t.handle_key(VK_RIGHT);
        assert_eq!(t.tp_book.step_meters(), 50.0);
        t.handle_key(VK_LEFT);
        assert_eq!(t.tp_book.step_meters(), 10.0);

        let x_idx = t.rows().iter().position(|&r| r == Row::TpInputX).unwrap();
        t.at = x_idx;
        t.handle_key(VK_OEM_MINUS);
        t.handle_key(b'4' as u16);
        t.handle_key(b'2' as u16);
        t.handle_key(VK_OEM_PERIOD);
        t.handle_key(b'5' as u16);
        assert_eq!(t.tp_input_x, "-42.5");
        t.handle_key(VK_RIGHT); // +10m -> -32.5
        assert_eq!(t.tp_input_x, "-32.5");
        t.handle_key(VK_BACK);
        assert_eq!(t.tp_input_x, "-32.");
        t.handle_key(VK_DELETE);
        assert_eq!(t.tp_input_x, "");

        let lift_idx = t.rows().iter().position(|&r| r == Row::TpSafeLift).unwrap();
        t.at = lift_idx;
        assert!(t.tp_book.safe_lift_z);
        t.handle_key(VK_RETURN);
        assert!(!t.tp_book.safe_lift_z);
        TRAINER_OPEN.store(false, Ordering::Relaxed);
    }

    /// 10. Synthetic entity + physics synchronization test: verifies packed `+0x70`,
    ///     `+0xf0` alt-pos priority, rotation preservation, `phInst`/`ph_mat`/`ph_body`
    ///     sync, and the 64m drift guard against stale secondary pointers.
    #[test]
    fn synthetic_entity_and_vehicle_teleport_physics_sync() {
        let old_pos = WorldPos { x: 100.0, y: -200.0, z: 25.0 };
        let new_pos = WorldPos { x: -1500.5, y: 3200.25, z: 80.5 };
        let old_packed = pack_sector_pos(old_pos).unwrap();

        let mut entity = vec![0u8; 0x120];
        let mut ph_inst = vec![0u8; 0xa0];
        let mut ph_mat = vec![0u8; 0xe0];
        let mut ph_body = vec![0u8; 0x240];
        let mut alt_pos = vec![0u8; 0x10];

        // Seed rotation matrix (+0x40..+0x70) with recognizable sentinel bytes.
        let rot_sentinel: Vec<u8> = (0u8..0x30).map(|i| i.wrapping_mul(5).wrapping_add(3)).collect();
        entity[0x40..0x70].copy_from_slice(&rot_sentinel);
        entity[ENTITY_TYPE_OFF] = ENTITY_TYPE_PED;
        entity[ENTITY_POS_OFF..ENTITY_POS_OFF + 16].copy_from_slice(&old_packed);
        entity[ENTITY_PHINST_OFF..ENTITY_PHINST_OFF + 8]
            .copy_from_slice(&(ph_inst.as_ptr() as u64).to_le_bytes());

        ph_inst[PHINST_POS_OFF..PHINST_POS_OFF + 16].copy_from_slice(&old_packed);
        ph_inst[PHINST_MAT_PTR_OFF..PHINST_MAT_PTR_OFF + 8]
            .copy_from_slice(&(ph_mat.as_ptr() as u64).to_le_bytes());
        ph_inst[PHINST_BODY_PTR_OFF..PHINST_BODY_PTR_OFF + 8]
            .copy_from_slice(&(ph_body.as_ptr() as u64).to_le_bytes());

        ph_mat[PHINST_MAT_CUR_POS_OFF..PHINST_MAT_CUR_POS_OFF + 16].copy_from_slice(&old_packed);
        ph_mat[PHINST_MAT_PREV_POS_OFF..PHINST_MAT_PREV_POS_OFF + 16].copy_from_slice(&old_packed);
        ph_body[PHINST_BODY_POS_OFF..PHINST_BODY_POS_OFF + 16]
            .copy_from_slice(&pack_unpacked_vec3(old_pos));

        let ent_addr = entity.as_ptr() as usize;
        assert_eq!(read_entity_pos(ent_addr), Some(old_pos));

        // When `[entity + 0xf0]` is active (`[alt + 0x0c] != 0`), read_entity_pos returns it.
        let override_pos = WorldPos { x: 42.0, y: 84.0, z: 12.0 };
        alt_pos[0..12].copy_from_slice(&pack_unpacked_vec3(override_pos)[0..12]);
        alt_pos[0x0c..0x10].copy_from_slice(&1u32.to_le_bytes());
        entity[ENTITY_ALT_POS_PTR_OFF..ENTITY_ALT_POS_PTR_OFF + 8]
            .copy_from_slice(&(alt_pos.as_ptr() as u64).to_le_bytes());
        assert_eq!(read_entity_pos(ent_addr), Some(override_pos));
        // Disable alt override (`flag = 0`) -> falls back to packed `+0x70`.
        alt_pos[0x0c..0x10].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(read_entity_pos(ent_addr), Some(old_pos));

        // Perform synchronized teleport (base = 0 skips ECS tables while testing entity+physics).
        assert!(sync_entity_teleport(0, ent_addr, 0, true, old_pos, new_pos));

        // Primary matrix translation updated, rotation untouched.
        assert_eq!(read_entity_pos(ent_addr), Some(new_pos));
        assert_eq!(&entity[0x40..0x70], &rot_sentinel[..], "rotation matrix must be preserved");
        // phInst / ph_mat (cur + prev + dirty) / ph_body all synchronized.
        assert_eq!(read_packed_pos(ph_inst.as_ptr() as usize + PHINST_POS_OFF), Some(new_pos));
        assert_eq!(ph_inst[PHINST_FLAGS_OFF] & 0x04, 0x04);
        assert_eq!(
            read_packed_pos(ph_mat.as_ptr() as usize + PHINST_MAT_CUR_POS_OFF),
            Some(new_pos)
        );
        assert_eq!(
            read_packed_pos(ph_mat.as_ptr() as usize + PHINST_MAT_PREV_POS_OFF),
            Some(new_pos)
        );
        assert_eq!(ph_mat[PHINST_MAT_DIRTY_OFF], 1);
        assert_eq!(
            read_unpacked_vec3(ph_body.as_ptr() as usize + PHINST_BODY_POS_OFF),
            Some(new_pos)
        );

        // Drift guard: if `ph_body` points to unrelated coordinates >64m away, it MUST NOT be overwritten.
        let far_pos = WorldPos { x: 9000.0, y: -8000.0, z: 300.0 };
        ph_body[PHINST_BODY_POS_OFF..PHINST_BODY_POS_OFF + 16]
            .copy_from_slice(&pack_unpacked_vec3(far_pos));
        let next_pos = WorldPos { x: -1400.0, y: 3100.0, z: 90.0 };
        assert!(sync_entity_teleport(0, ent_addr, 0, true, new_pos, next_pos));
        assert_eq!(read_entity_pos(ent_addr), Some(next_pos));
        assert_eq!(
            read_unpacked_vec3(ph_body.as_ptr() as usize + PHINST_BODY_POS_OFF),
            Some(far_pos),
            "stale ph_body >64m from old_pos must not be corrupted"
        );
    }

    /// 11. Dual-protagonist Cash Swiss-table traversal (Jason `0xC0000003` + Lucia `0xC0000002`),
    ///     decoy currency_cash isolation, single-`u32` write & clamp, and unverified refusal.
    #[test]
    fn cash_swiss_table_dual_protagonist_and_unverified_refusal() {
        const JASON_TAG: u32 = 0x1111_2222;
        const LUCIA_TAG: u32 = 0x3333_4444;
        const DECOY_TAG: u32 = 0x5555_6666;

        let mut def_cash = vec![0u8; 0x20];
        def_cash[CASH_DEF_NAME_OFF..CASH_DEF_NAME_OFF + 4]
            .copy_from_slice(&HASH_CURRENCY_CASH.to_le_bytes());
        def_cash[CASH_DEF_CAT_OFF..CASH_DEF_CAT_OFF + 4]
            .copy_from_slice(&HASH_CURRENCY_CAT.to_le_bytes());

        let mut jason_parent = vec![0u8; 0x50];
        jason_parent[CASH_ITEM_SLOT_HASH_OFF..CASH_ITEM_SLOT_HASH_OFF + 4]
            .copy_from_slice(&JASON_TAG.to_le_bytes());
        let mut lucia_parent = vec![0u8; 0x50];
        lucia_parent[CASH_ITEM_SLOT_HASH_OFF..CASH_ITEM_SLOT_HASH_OFF + 4]
            .copy_from_slice(&LUCIA_TAG.to_le_bytes());
        let mut decoy_parent = vec![0u8; 0x50];
        decoy_parent[CASH_ITEM_SLOT_HASH_OFF..CASH_ITEM_SLOT_HASH_OFF + 4]
            .copy_from_slice(&DECOY_TAG.to_le_bytes());

        let make_item = |amount: u32, parent: &[u8], def: &[u8]| -> Vec<u8> {
            let mut item = vec![0u8; 0x50];
            item[CASH_ITEM_AMOUNT_OFF..CASH_ITEM_AMOUNT_OFF + 4]
                .copy_from_slice(&amount.to_le_bytes());
            item[CASH_ITEM_PARENT_OFF..CASH_ITEM_PARENT_OFF + 8]
                .copy_from_slice(&(parent.as_ptr() as u64).to_le_bytes());
            item[CASH_ITEM_DEF_OFF..CASH_ITEM_DEF_OFF + 8]
                .copy_from_slice(&(def.as_ptr() as u64).to_le_bytes());
            item
        };

        let decoy_item = make_item(20_000, &decoy_parent, &def_cash);
        let jason_item = make_item(407, &jason_parent, &def_cash);
        let lucia_item = make_item(250, &lucia_parent, &def_cash);

        // Shared item Swiss-table with 1 group: ctrl[0]=0x80 (empty), ctrl[1]=0x01 (decoy),
        // ctrl[2]=0x02 (jason), ctrl[3]=0x03 (lucia), ctrl[4..16]=0x80 (empty).
        let mut item_group = vec![0x80u8; 16 + 16 * 24];
        item_group[1] = 0x01;
        item_group[2] = 0x02;
        item_group[3] = 0x03;
        let put_item_slot = |grp: &mut [u8], slot: usize, ptr: usize| {
            let off = 16 + slot * 24 + 16;
            grp[off..off + 8].copy_from_slice(&(ptr as u64).to_le_bytes());
        };
        put_item_slot(&mut item_group, 1, decoy_item.as_ptr() as usize);
        put_item_slot(&mut item_group, 2, jason_item.as_ptr() as usize);
        put_item_slot(&mut item_group, 3, lucia_item.as_ptr() as usize);

        let mut items_map = vec![0u8; 0x80];
        items_map[CASH_ITEMS_COUNT_OFF..CASH_ITEMS_COUNT_OFF + 4]
            .copy_from_slice(&1u32.to_le_bytes());
        items_map[CASH_ITEMS_GROUPS_OFF..CASH_ITEMS_GROUPS_OFF + 8]
            .copy_from_slice(&(item_group.as_ptr() as u64).to_le_bytes());

        let mut jason_inv = vec![0u8; 0x20];
        jason_inv[CASH_INV_TAG_OFF..CASH_INV_TAG_OFF + 4]
            .copy_from_slice(&JASON_TAG.to_le_bytes());
        jason_inv[CASH_INV_ITEMS_OFF..CASH_INV_ITEMS_OFF + 8]
            .copy_from_slice(&(items_map.as_ptr() as u64).to_le_bytes());

        let mut lucia_inv = vec![0u8; 0x20];
        lucia_inv[CASH_INV_TAG_OFF..CASH_INV_TAG_OFF + 4]
            .copy_from_slice(&LUCIA_TAG.to_le_bytes());
        lucia_inv[CASH_INV_ITEMS_OFF..CASH_INV_ITEMS_OFF + 8]
            .copy_from_slice(&(items_map.as_ptr() as u64).to_le_bytes());

        let mut inv_group = vec![0x80u8; 16 + 16 * 16];
        inv_group[0] = 0x10;
        inv_group[5] = 0x20;
        let put_inv_slot = |grp: &mut [u8], slot: usize, id: u32, ptr: usize| {
            let off = 16 + slot * 16;
            grp[off..off + 4].copy_from_slice(&id.to_le_bytes());
            grp[off + 8..off + 16].copy_from_slice(&(ptr as u64).to_le_bytes());
        };
        put_inv_slot(&mut inv_group, 0, INV_ID_JASON, jason_inv.as_ptr() as usize);
        put_inv_slot(&mut inv_group, 5, INV_ID_LUCIA, lucia_inv.as_ptr() as usize);

        let mut mgr = vec![0u8; CASH_MGR_INV_GROUPS_OFF + 16];
        mgr[CASH_MGR_INV_COUNT_OFF..CASH_MGR_INV_COUNT_OFF + 4]
            .copy_from_slice(&1u32.to_le_bytes());
        mgr[CASH_MGR_INV_GROUPS_OFF..CASH_MGR_INV_GROUPS_OFF + 8]
            .copy_from_slice(&(inv_group.as_ptr() as u64).to_le_bytes());

        let mgr_addr = mgr.as_ptr() as usize;
        let j_slot = find_cash_slot_from_manager(mgr_addr, INV_ID_JASON).expect("jason slot");
        let l_slot = find_cash_slot_from_manager(mgr_addr, INV_ID_LUCIA).expect("lucia slot");
        assert_eq!(j_slot, jason_item.as_ptr() as usize + CASH_ITEM_AMOUNT_OFF);
        assert_eq!(l_slot, lucia_item.as_ptr() as usize + CASH_ITEM_AMOUNT_OFF);
        assert_eq!(read_u32(j_slot), Some(407));
        assert_eq!(read_u32(l_slot), Some(250));
        assert!(find_cash_slot_from_manager(mgr_addr, 0xC000_0099).is_none());

        // Single-u32 write updates ONLY Jason's slot; Lucia & decoy remain completely untouched!
        assert!(write_cash_amount_slot(j_slot, CashPreset::Add100k.apply(407)));
        assert_eq!(read_u32(j_slot), Some(100_407));
        assert_eq!(read_u32(l_slot), Some(250));
        assert_eq!(
            read_u32(decoy_item.as_ptr() as usize + CASH_ITEM_AMOUNT_OFF),
            Some(20_000)
        );

        // Overflow clamp to CASH_MAX_SAFE.
        assert!(write_cash_amount_slot(l_slot, u32::MAX));
        assert_eq!(read_u32(l_slot), Some(CASH_MAX_SAFE));

        // Unverified Trainer MUST refuse cash reads & writes.
        let mut t = Trainer::new_headless();
        t.image = Some((mgr_addr, 0x1000));
        t.verified = VerifiedFeatures::default();
        assert!(t.live_cash_for(INV_ID_JASON).is_none());
        assert!(!t.apply_cash_preset());
    }

    /// 12. `CPedAttributeComponent` (ECS Comp `8`) safe slot decode, null/OOB rejection, and clamping.
    #[test]
    fn ped_attribute_component_slot_decode_and_safe_clamp() {
        let mut muscle = vec![0u8; 0x38];
        muscle[ATTR_BASE_RANK_OFF..ATTR_BASE_RANK_OFF + 4].copy_from_slice(&15i32.to_le_bytes());
        muscle[ATTR_BONUS_RANK_OFF..ATTR_BONUS_RANK_OFF + 4].copy_from_slice(&5i32.to_le_bytes());
        muscle[ATTR_MIN_RANK_OFF..ATTR_MIN_RANK_OFF + 4].copy_from_slice(&0i32.to_le_bytes());
        muscle[ATTR_MAX_RANK_OFF..ATTR_MAX_RANK_OFF + 4].copy_from_slice(&100i32.to_le_bytes());
        muscle[ATTR_XP_OFF..ATTR_XP_OFF + 4].copy_from_slice(&1200i32.to_le_bytes());

        // Synthetic XP table ceiling (`table_count = 81` -> `table_max_rank = 80 < max_rank = 100`).
        let mut xp_tbl = vec![0u8; 0x20];
        xp_tbl[0x10..0x12].copy_from_slice(&81u16.to_le_bytes());
        let mut def_obj = vec![0u8; 0x20];
        def_obj[0x10..0x18].copy_from_slice(&(xp_tbl.as_ptr() as u64).to_le_bytes());
        let mut clamped_slot = vec![0u8; 0x38];
        clamped_slot[ATTR_DEF_PTR_OFF..ATTR_DEF_PTR_OFF + 8]
            .copy_from_slice(&(def_obj.as_ptr() as u64).to_le_bytes());
        clamped_slot[ATTR_BASE_RANK_OFF..ATTR_BASE_RANK_OFF + 4]
            .copy_from_slice(&10i32.to_le_bytes());
        clamped_slot[ATTR_MIN_RANK_OFF..ATTR_MIN_RANK_OFF + 4]
            .copy_from_slice(&2i32.to_le_bytes());
        clamped_slot[ATTR_MAX_RANK_OFF..ATTR_MAX_RANK_OFF + 4]
            .copy_from_slice(&100i32.to_le_bytes());

        let mut zero_max = vec![0u8; 0x38];
        zero_max[ATTR_MAX_RANK_OFF..ATTR_MAX_RANK_OFF + 4].copy_from_slice(&0i32.to_le_bytes());

        let mut comp = vec![0u8; ATTR_SLOTS_OFF + ATTR_SLOT_COUNT * 8];
        let set_slot = |c: &mut [u8], idx: usize, ptr: usize| {
            let off = ATTR_SLOTS_OFF + idx * 8;
            c[off..off + 8].copy_from_slice(&(ptr as u64).to_le_bytes());
        };
        set_slot(&mut comp, ATTR_IDX_MUSCLE, muscle.as_ptr() as usize);
        set_slot(&mut comp, ATTR_IDX_HEALTH, clamped_slot.as_ptr() as usize);
        set_slot(&mut comp, 7, zero_max.as_ptr() as usize);

        let comp_addr = comp.as_ptr() as usize;
        let info = read_attr_slot_from_comp(comp_addr, ATTR_IDX_MUSCLE).expect("muscle #29");
        assert_eq!(
            info,
            AttrSlotInfo {
                base_rank: 15,
                bonus_rank: 5,
                min_rank: 0,
                max_rank: 100,
                table_max_rank: None,
                xp: 1200,
            }
        );
        assert_eq!(clamp_attr_target(250, info), Some(100));
        assert_eq!(clamp_attr_target(-10, info), Some(0));
        assert_eq!(clamp_attr_target(42, info), Some(42));

        // Slot #00 with XP table count=81 clamps to min(max_rank=100, table_max=80) = 80 and min=2.
        let hinfo = read_attr_slot_from_comp(comp_addr, ATTR_IDX_HEALTH).expect("health #00");
        assert_eq!(hinfo.table_max_rank, Some(80));
        assert_eq!(hinfo.effective_max_rank(), 80);
        assert_eq!(clamp_attr_target(200, hinfo), Some(80));
        assert_eq!(clamp_attr_target(0, hinfo), Some(2));

        // Null slot #3 and OOB slot #37 return None (never blind-written).
        assert!(read_attr_slot_from_comp(comp_addr, 3).is_none());
        assert!(read_attr_slot_from_comp(comp_addr, ATTR_SLOT_COUNT).is_none());

        // Zero max_rank slot #7 refuses clamping target.
        let zinfo = read_attr_slot_from_comp(comp_addr, 7).expect("slot #7 readable");
        assert_eq!(clamp_attr_target(50, zinfo), None);
    }

    /// 13. V3 native bridge fail-closed guard, preset cycling, attribute wrap, and note glyph hygiene.
    #[test]
    fn v3_native_fail_closed_and_4tab_presets_and_glyphs() {
        let mut t = Trainer::new_headless();
        TRAINER_OPEN.store(true, Ordering::Relaxed);

        // Infinite stamina defaults ON and can always be toggled OFF manually.
        assert!(t.inf_stamina);
        t.adjust_row(Row::InfStamina, -1);
        assert!(!t.inf_stamina);
        t.verified.stamina = true;
        t.adjust_row(Row::InfStamina, 1);
        assert!(t.inf_stamina);
        t.adjust_row(Row::InfStamina, -1);
        assert!(!t.inf_stamina);
        t.verified.stamina = false;

        // Page 2: EconomyCombat presets + fail-closed native actions when bridge is Unregistered.
        t.switch_tab(TrainerTab::EconomyCombat);
        assert_eq!(t.tab, TrainerTab::EconomyCombat);
        t.adjust_row(Row::CashTarget, 1);
        assert_eq!(t.cash_target, CashTargetMode::Jason);
        t.adjust_row(Row::CashTarget, 1);
        assert_eq!(t.cash_target, CashTargetMode::Lucia);
        t.adjust_row(Row::CashPreset, 1);
        assert_eq!(t.cash_preset, CashPreset::Add100k);

        // Unregistered bridge MUST fail closed without enabling toggle flags.
        t.adjust_row(Row::InfAmmoClip, 1);
        assert!(!t.inf_ammo_clip);
        t.adjust_row(Row::VehCombo, 1);
        assert!(!t.veh_god && !t.veh_lights && !t.veh_seatbelt && !t.veh_inf_fuel);
        t.adjust_row(Row::VehInfFuel, 1);
        assert!(!t.veh_inf_fuel);
        t.adjust_row(Row::VehGod, 1);
        assert!(!t.veh_god);
        t.activate_row(Row::RefillAllAmmo);
        t.activate_row(Row::VehRepair);
        t.activate_row(Row::VehFlip);
        t.activate_row(Row::VehBoost);

        // Page 3: Skills presets + attribute browser wrap (0..=36) + fail-closed guard.
        t.switch_tab(TrainerTab::Skills);
        assert_eq!(t.attr_selected_idx, ATTR_IDX_MUSCLE);
        t.adjust_row(Row::AttrSelect, 1);
        assert_eq!(t.attr_selected_idx, 30);
        t.attr_selected_idx = 0;
        t.adjust_row(Row::AttrSelect, -1);
        assert_eq!(t.attr_selected_idx, ATTR_SLOT_COUNT - 1);
        // Non-#29 attribute write refused when ECS Comp 8 unverified.
        t.activate_row(Row::AttrApply);
        assert!(t.note.contains("未校验") || t.note.contains("禁止"));
        // `skill_accuracy` defaults ON so it auto-applies as soon as the native bridge is ready;
        // toggling fails closed (stays true) when the bridge is not ready.
        assert!(t.skill_accuracy);
        t.adjust_row(Row::SkillAccuracy, 1);
        assert!(t.skill_accuracy);
        t.activate_row(Row::SkillMaxAll);
        assert!(t.skill_accuracy);
        assert!(!t.skill_health_regen);

        // Every line & note rendered across Page 2 and Page 3 obeys strict 28-line, 68-col, 100%-glyph budget.
        for tab in [TrainerTab::EconomyCombat, TrainerTab::Skills] {
            t.switch_tab(tab);
            let lines = t.lines();
            assert_eq!(lines.len(), LINES as usize);
            for line in &lines {
                assert!(trainer_zh_font::str_cols(line) <= COLUMNS as usize);
                for ch in line.chars() {
                    assert!(has_glyph(ch), "missing glyph {ch:?} in {line}");
                }
            }
        }
        TRAINER_OPEN.store(false, Ordering::Relaxed);
    }

    /// 14. Exhaustive `HealthMeter` obfuscation codec round-trips (`cur`, `base_max`, `cap`, `mult`)
    ///     and direct multi-segment `set_meter_max_and_fill` resize up (200->1000->5000) & down (5000->200).
    #[test]
    fn health_meter_all_codecs_and_direct_max_health_resize() {
        let keys = [0u32, 1, 0x1234_5678, 0xDEAD_BEEF, 0xA5A5_5A5A, u32::MAX];
        let vals = [0.0_f32, 1.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 5000.0, 1234.5];
        for &k in &keys {
            for &v in &vals {
                assert_eq!(decode_meter_current(encode_meter_current(v, k), k).to_bits(), v.to_bits());
                assert_eq!(decode_meter_base_max(encode_meter_base_max(v, k), k).to_bits(), v.to_bits());
                assert_eq!(decode_meter_cap(encode_meter_cap(v, k), k).to_bits(), v.to_bits());
                assert_eq!(decode_meter_mult(encode_meter_mult(v, k), k).to_bits(), v.to_bits());
            }
        }

        // Build a synthetic 2-segment HealthMeter (each segment 100 HP, active cap = 100, flag = 0).
        let mut segs = vec![0u8; 2 * 0x44];
        let encode_flag = |flag: u8, key: u8| -> u8 {
            let k = key.rotate_left(1);
            let shift = ((k & 3) + 1) as u32;
            flag.rotate_right(shift) ^ k
        };
        let init_seg = |buf: &mut [u8], idx: usize, cur: f32, base: f32, cap: f32, mult: f32, seed: u32| {
            let s = &mut buf[idx * 0x44..(idx + 1) * 0x44];
            let k_cur = seed.wrapping_mul(0x9e37_79b9);
            let k_base = seed.wrapping_mul(0x85eb_ca6b);
            let k_cap = seed.wrapping_mul(0xc2b2_ae35);
            let k_mult = seed.wrapping_mul(0x27d4_eb2f);
            let k_flag = (seed & 0xff) as u8;
            s[0x04..0x08].copy_from_slice(&encode_meter_current(cur, k_cur).to_le_bytes());
            s[0x08..0x0c].copy_from_slice(&k_cur.to_le_bytes());
            s[0x0c..0x10].copy_from_slice(&encode_meter_base_max(base, k_base).to_le_bytes());
            s[0x10..0x14].copy_from_slice(&k_base.to_le_bytes());
            s[0x14..0x18].copy_from_slice(&encode_meter_cap(cap, k_cap).to_le_bytes());
            s[0x18..0x1c].copy_from_slice(&k_cap.to_le_bytes());
            s[0x1c..0x20].copy_from_slice(&encode_meter_mult(mult, k_mult).to_le_bytes());
            s[0x20..0x24].copy_from_slice(&k_mult.to_le_bytes());
            s[0x3e] = encode_flag(0x00, k_flag); // cap clamp active (`flag & 0x10 == 0`)
            s[0x3f] = k_flag;
        };
        init_seg(&mut segs, 0, 80.0, 100.0, 100.0, 1.0, 1);
        init_seg(&mut segs, 1, 60.0, 50.0, 100.0, 2.0, 2);

        let mut meter = vec![0u8; 0x48];
        meter[0x04..0x08].copy_from_slice(&2u32.to_le_bytes());
        meter[0x08..0x10].copy_from_slice(&(segs.as_ptr() as u64).to_le_bytes());
        let maddr = meter.as_ptr() as usize;

        assert_eq!(read_meter_totals(maddr), Some((140.0, 200.0)));

        // Raise 200 -> 1000: BOTH base_max and cap must rise so recompute never clamps back to 200.
        assert!(set_meter_max_and_fill(maddr, 1000.0));
        let (c1, m1) = read_meter_totals(maddr).expect("totals after 1000");
        assert!((c1 - 1000.0).abs() < 1e-2 && (m1 - 1000.0).abs() < 1e-2);
        assert!((read_f32(maddr + 0x38).unwrap() - 1000.0).abs() < 1e-2);
        assert!((read_f32(maddr + 0x3c).unwrap() - 1000.0).abs() < 1e-2);
        assert!((read_f32(maddr + 0x40).unwrap() - 1000.0).abs() < 1e-2);

        // Raise 1000 -> 5000, then cleanly reset back down 5000 -> 200.
        assert!(set_meter_max_and_fill(maddr, 5000.0));
        let (c2, m2) = read_meter_totals(maddr).expect("totals after 5000");
        assert!((c2 - 5000.0).abs() < 1e-1 && (m2 - 5000.0).abs() < 1e-1);

        assert!(set_meter_max_and_fill(maddr, 200.0));
        let (c3, m3) = read_meter_totals(maddr).expect("totals after reset 200");
        assert!((c3 - 200.0).abs() < 1e-2 && (m3 - 200.0).abs() < 1e-2);

        // Out-of-range targets refused safely.
        assert!(!set_meter_max_and_fill(maddr, 0.0));
        assert!(!set_meter_max_and_fill(maddr, f32::NAN));
        assert!(!set_meter_max_and_fill(maddr, 999_999.0));
    }

    /// 15. On-foot horizontal stride accelerator guard rails (idle deadzone, fall skip,
    ///     teleport skip, collision-safe 0.45m per-frame cap) and synthetic physics sync.
    #[test]
    fn movement_speed_stride_boost_guards_and_physics_sync() {
        let p0 = WorldPos { x: 100.0, y: 200.0, z: 10.0 };
        let dt = 1.0 / 60.0;

        // 1.0x is strictly a no-op.
        let walk = WorldPos { x: 100.10, y: 200.0, z: 10.0 };
        assert!(compute_stride_boost(p0, walk, dt, 1.0).is_none());

        // Standing micro-jitter (< 8mm) -> zero write.
        let jitter = WorldPos { x: 100.002, y: 200.001, z: 10.0 };
        assert!(compute_stride_boost(p0, jitter, dt, 2.0).is_none());

        // Normal on-foot movement at 2.0x adds +1.0x horizontal displacement (6m/s -> 12m/s).
        let (next, mps) = compute_stride_boost(p0, walk, dt, 2.0).expect("2.0x boost");
        assert!((next.x - 100.20).abs() < 1e-4);
        assert!((next.y - 200.0).abs() < 1e-4);
        assert!((next.z - 10.0).abs() < 1e-4);
        assert!((mps - 12.0).abs() < 0.1);

        // Falling / jumping (`|dz| > 0.35m` or steep slope) -> skipped.
        let fall = WorldPos { x: 100.10, y: 200.0, z: 9.50 };
        assert!(compute_stride_boost(p0, fall, dt, 2.0).is_none());

        // Teleport / cutscene jump (`horiz > 1.2m`) -> skipped.
        let tp = WorldPos { x: 105.0, y: 200.0, z: 10.0 };
        assert!(compute_stride_boost(p0, tp, dt, 2.0).is_none());

        // Collision-safe cap: large stride at 3.0x (`raw extra = 0.30 * 2.0 = 0.60m`) caps at 0.45m.
        let fast = WorldPos { x: 100.30, y: 200.0, z: 10.0 };
        // Use dt = 0.05s so nat_mps = 6 m/s (< 12 m/s ceiling) and raw extra = 0.60m > 0.45m.
        let (capped, _) = compute_stride_boost(p0, fast, 0.05, 3.0).expect("capped boost");
        assert!(((capped.x - fast.x) - STRIDE_MAX_EXTRA_STEP).abs() < 1e-4);

        // Render-only sub-step timestamp preservation: keep anchor when horiz < 8mm (or dt < 1ms)
        // within STRIDE_MAX_DT, reset only after genuine pause (`dt > STRIDE_MAX_DT`) or real step.
        assert!(stride_should_keep_anchor(0.004, 0.0));
        assert!(stride_should_keep_anchor(0.0005, 0.02));
        assert!(!stride_should_keep_anchor(0.150, 0.0));
        assert!(!stride_should_keep_anchor(0.016, 0.10));

        // Sudden 180-degree wall-capsule pushback reversal (`dot < -0.5`) skips boost for 1 frame,
        // while normal smooth turns (`dot >= -0.5`) boost cleanly.
        let forward_step = WorldPos { x: 100.10, y: 200.0, z: 10.0 };
        let (_, _, dir_fwd) =
            compute_stride_boost_with_dir(p0, forward_step, dt, 2.0, None).expect("forward");
        let pushback = WorldPos { x: 99.90, y: 200.0, z: 10.0 };
        assert!(
            compute_stride_boost_with_dir(p0, pushback, dt, 2.0, Some(dir_fwd)).is_none(),
            "sudden 180 deg pushback must not amplify bounce"
        );
        let smooth_turn = WorldPos { x: 100.07, y: 200.07, z: 10.0 };
        assert!(
            compute_stride_boost_with_dir(p0, smooth_turn, dt, 2.0, Some(dir_fwd)).is_some(),
            "45 deg turn should still boost"
        );

        // Synthetic ped + phInst stride sync updates position while preserving rotation matrix.
        let old_packed = pack_sector_pos(walk).unwrap();
        let mut ped = vec![0u8; 0x120];
        let mut ph_inst = vec![0u8; 0xa0];
        let rot: Vec<u8> = (0u8..0x30).map(|i| i.wrapping_mul(7).wrapping_add(1)).collect();
        ped[0x40..0x70].copy_from_slice(&rot);
        ped[ENTITY_TYPE_OFF] = ENTITY_TYPE_PED;
        ped[ENTITY_POS_OFF..ENTITY_POS_OFF + 16].copy_from_slice(&old_packed);
        ped[ENTITY_PHINST_OFF..ENTITY_PHINST_OFF + 8]
            .copy_from_slice(&(ph_inst.as_ptr() as u64).to_le_bytes());
        ph_inst[PHINST_POS_OFF..PHINST_POS_OFF + 16].copy_from_slice(&old_packed);

        assert!(apply_ped_stride_step(0, ped.as_ptr() as usize, 0, walk, next));
        assert_eq!(read_entity_pos(ped.as_ptr() as usize), Some(next));
        assert_eq!(read_packed_pos(ph_inst.as_ptr() as usize + PHINST_POS_OFF), Some(next));
        assert_eq!(&ped[0x40..0x70], &rot[..]);
    }

    /// 16. Native readback feedback drain, verified attribute slot labels, fail-closed move/max-hp
    ///     guards, and 100% embedded glyph hygiene across all new states.
    #[test]
    fn native_feedback_drain_attr_labels_and_move_maxhp_guards() {
        let mut t = Trainer::new_headless();
        t.tab = TrainerTab::Skills;

        // Real title-thread feedback drains into `t.note` and marks UI dirty.
        t.changed = false;
        post_native_feedback(&t.native_feedback, "槽#00 生命(已验): 1->10 (目标10)");
        t.drain_native_feedback();
        assert!(t.changed);
        assert!(t.note.contains("1->10"));

        // All 37 attribute labels are decoded from ePedAttribute, non-empty, and 100% glyph-covered.
        assert_eq!(attr_slot_label(ATTR_IDX_HEALTH), "生命值");
        assert_eq!(attr_slot_label(ATTR_IDX_STAMINA), "体力值");
        assert_eq!(attr_slot_label(ATTR_IDX_MELEE_STAMINA), "近战耐力");
        assert_eq!(attr_slot_label(ATTR_IDX_SPECIAL_ABILITY), "特殊技能");
        assert_eq!(attr_slot_label(ATTR_IDX_MUSCLE), "肌肉力量");
        assert_eq!(attr_slot_label(ATTR_IDX_STAMINA_MAX), "体力上限");
        assert_eq!(attr_slot_label(ATTR_IDX_SHOOTING), "射击技能");
        assert_eq!(attr_slot_label(18), "引擎保留(空)");
        for idx in 0..ATTR_SLOT_COUNT {
            let lbl = attr_slot_label(idx);
            assert!(!lbl.is_empty());
            for ch in lbl.chars() {
                assert!(has_glyph(ch), "missing glyph {ch:?} in attr_slot_label({idx})={lbl}");
            }
        }

        // SkillMoveRate refuses when `!verified.teleport`, and succeeds without native bridge once verified!
        t.adjust_row(Row::SkillMoveRate, 1);
        assert_eq!(t.skill_move_rate_idx, 0);
        assert!(t.note.contains("禁止写入"));
        t.verified.teleport = true;
        t.adjust_row(Row::SkillMoveRate, 1);
        assert_eq!(t.skill_move_rate_idx, 1);
        assert!(t.note.contains("1.25X"));
        t.activate_row(Row::SkillMoveRate);
        assert_eq!(t.skill_move_rate_idx, 0);

        // SkillMaxHealth refuses when `!verified.health`.
        t.activate_row(Row::SkillMaxHealth);
        assert!(t.note.contains("禁止写入"));
    }

    /// 17. Regression lock for [P0]: `PedSpecialAbility` (ECS Comp `0x41`) only has 2 slots
    ///     (`+0x70` and `+0x78`; `+0x80` is non-pointer sentinel `0x00FFFFFF`). Any call with
    ///     `slot >= 2` would AV on the title thread; verify both `fill_special_ability_with_readback`
    ///     and `run_periodic_native_tick` strictly stay within `0..2`.
    #[test]
    fn special_ability_loops_strictly_bounded_to_two_slots() {
        assert_eq!(SPECIAL_ABILITY_SLOT_COUNT, 2);

        struct BoundedSlotMock {
            max_slot_seen: std::sync::atomic::AtomicU64,
            slots: [std::sync::atomic::AtomicU32; 2],
        }
        impl NativeInvoker for BoundedSlotMock {
            fn has_native(&self, _: u64) -> bool {
                true
            }
            fn invoke(&self, hash: u64, args: &[u64], ret: &mut [u64; 4]) -> bool {
                match hash {
                    native_hash::PLAYER_PED_ID => {
                        ret[0] = 0x1111_2222;
                        ret[1] = 0x3333_4444;
                        true
                    }
                    native_hash::VI_GET_SPECIAL_ABILITY_CHARGE => {
                        let slot = args[2];
                        assert!(
                            slot < SPECIAL_ABILITY_SLOT_COUNT,
                            "OOB special ability GET slot={slot} would AV at [comp_41+0x80]"
                        );
                        self.max_slot_seen.fetch_max(slot, Ordering::Relaxed);
                        ret[0] = u64::from(self.slots[slot as usize].load(Ordering::Relaxed));
                        true
                    }
                    native_hash::VI_SET_SPECIAL_ABILITY_CHARGE => {
                        let slot = args[2];
                        assert!(
                            slot < SPECIAL_ABILITY_SLOT_COUNT,
                            "OOB special ability SET slot={slot} would AV at [comp_41+0x80]"
                        );
                        self.max_slot_seen.fetch_max(slot, Ordering::Relaxed);
                        self.slots[slot as usize].store(args[3] as u32, Ordering::Relaxed);
                        true
                    }
                    native_hash::VI_CHARGE_SPECIAL_ABILITY => {
                        let slot = args[2];
                        assert!(
                            slot < SPECIAL_ABILITY_SLOT_COUNT,
                            "OOB special ability CHARGE slot={slot} would AV at [comp_41+0x80]"
                        );
                        self.max_slot_seen.fetch_max(slot, Ordering::Relaxed);
                        true
                    }
                    _ => false,
                }
            }
        }

        let mock = BoundedSlotMock {
            max_slot_seen: std::sync::atomic::AtomicU64::new(0),
            slots: [
                std::sync::atomic::AtomicU32::new(0.25_f32.to_bits()),
                std::sync::atomic::AtomicU32::new(0.0_f32.to_bits()),
            ],
        };
        let (before, after, ok_calls) = fill_special_ability_with_readback(&mock, [1, 2]);
        assert_eq!(ok_calls, 2);
        assert_eq!(before, Some(0.25));
        assert_eq!(after, Some(1.0));
        assert_eq!(mock.max_slot_seen.load(Ordering::Relaxed), 1);

        // Also exercise `run_periodic_native_tick` in both telemetry-only and skill_focus modes.
        let snap = Arc::new(Mutex::new(NativeSnapshot::default()));
        let door_track = Arc::new(Mutex::new(DoorLockTrack::default()));
        let ad_track = Arc::new(Mutex::new(AutoDriveTrack::default()));
        let mt_track = Arc::new(Mutex::new(VehMaxTuneTrack::default()));
        let hr_track = Arc::new(Mutex::new(HealthRegenTrack::default()));
        let cfg_telemetry = PeriodicNativeConfig {
            need_snapshot: true,
            need_veh_telemetry: false,
            need_skills_telemetry: true,
            selected_attr_idx: ATTR_IDX_MUSCLE,
            inf_ammo_clip: false,
            auto_refill_ammo: false,
            veh_god: false,
            veh_lights: false,
            veh_seatbelt: false,
            veh_door_lock: false,
            veh_inf_fuel: false,
            veh_max_tune: false,
            veh_phys_base: None,
            veh_power_mult: 1.0,
            veh_auto_drive_kind: AutoDriveKind::Off,
            veh_auto_drive_mps: 0.0,
            veh_find_base: None,
            live_pos: None,
            skill_accuracy: false,
            skill_stamina_drain: false,
            skill_inf_breath: false,
            skill_health_regen: false,
            god_mode: false,
            health_base: None,
            health_regen_cap_verified: false,
            skill_focus: false,
            vitals_lock: false,
        };
        run_periodic_native_tick(&mock, cfg_telemetry, &snap, &door_track, &ad_track, &mt_track, &hr_track);
        assert_eq!(snap.lock().unwrap().special_charge, Some(1.0));
        assert_eq!(mock.max_slot_seen.load(Ordering::Relaxed), 1);

        let mut cfg_focus = cfg_telemetry;
        cfg_focus.skill_focus = true;
        run_periodic_native_tick(&mock, cfg_focus, &snap, &door_track, &ad_track, &mt_track, &hr_track);
        assert_eq!(mock.max_slot_seen.load(Ordering::Relaxed), 1);
    }

    /// 18. Vehicle infinite fuel, full no-damage proofs, and anti-eject seatbelt native dispatch
    ///     plus live fuel telemetry fraction calculation (`cur / cap`).
    #[test]
    fn vehicle_inf_fuel_nodamage_and_anti_eject_dispatch_verified() {
        struct VehMock {
            calls: Mutex<Vec<(u64, Vec<u64>)>>,
        }
        impl NativeInvoker for VehMock {
            fn has_native(&self, _: u64) -> bool {
                true
            }
            fn invoke(&self, hash: u64, args: &[u64], ret: &mut [u64; 4]) -> bool {
                self.calls.lock().unwrap().push((hash, args.to_vec()));
                match hash {
                    native_hash::PLAYER_PED_ID => {
                        ret[0] = 0xAA;
                        ret[1] = 0xBB;
                        true
                    }
                    native_hash::GET_VEHICLE_PED_IS_USING => {
                        ret[0] = 0xCC;
                        ret[1] = 0xDD;
                        true
                    }
                    native_hash::GET_VEHICLE_FUEL_STATUS => {
                        // Write capacity=60.0 into *args[2] and current=45.0 into *args[3] -> 75%.
                        unsafe {
                            *(args[2] as *mut u64) = u64::from(60.0_f32.to_bits());
                            *(args[3] as *mut u64) = u64::from(45.0_f32.to_bits());
                        }
                        true
                    }
                    _ => true,
                }
            }
        }

        let mock = VehMock { calls: Mutex::new(Vec::new()) };
        let snap = Arc::new(Mutex::new(NativeSnapshot::default()));
        let door_track = Arc::new(Mutex::new(DoorLockTrack::default()));
        let ad_track = Arc::new(Mutex::new(AutoDriveTrack::default()));
        let mt_track = Arc::new(Mutex::new(VehMaxTuneTrack::default()));
        let hr_track = Arc::new(Mutex::new(HealthRegenTrack::default()));
        let cfg = PeriodicNativeConfig {
            need_snapshot: true,
            need_veh_telemetry: true,
            need_skills_telemetry: false,
            selected_attr_idx: ATTR_IDX_MUSCLE,
            inf_ammo_clip: false,
            auto_refill_ammo: false,
            veh_god: true,
            veh_lights: true,
            veh_seatbelt: true,
            veh_door_lock: false,
            veh_inf_fuel: true,
            veh_max_tune: false,
            veh_phys_base: None,
            veh_power_mult: 1.0,
            veh_auto_drive_kind: AutoDriveKind::Off,
            veh_auto_drive_mps: 0.0,
            veh_find_base: None,
            live_pos: None,
            skill_accuracy: false,
            skill_stamina_drain: false,
            skill_inf_breath: false,
            skill_health_regen: false,
            god_mode: false,
            health_base: None,
            health_regen_cap_verified: false,
            skill_focus: false,
            vitals_lock: false,
        };
        assert!(cfg.has_active_holds());
        run_periodic_native_tick(&mock, cfg, &snap, &door_track, &ad_track, &mt_track, &hr_track);

        let s = snap.lock().unwrap();
        assert!(s.in_vehicle);
        assert!((s.veh_fuel_frac.expect("fuel frac") - 0.75).abs() < 1e-4);

        let calls = mock.calls.lock().unwrap();
        assert!(calls.iter().any(|(h, a)| *h == native_hash::SET_VEHICLE_MIN_FUEL_FRACTION && a[2] == f32_arg(1.0)));
        assert!(calls.iter().any(|(h, a)| *h == native_hash::SET_VEHICLE_FUEL_FRACTION && a[2] == f32_arg(1.0)));
        assert!(calls.iter().any(|(h, a)| *h == native_hash::SET_ENTITY_PROOFS && a[2] == 0xFF && a[3] == 1));
        assert!(calls.iter().any(|(h, a)| *h == native_hash::SET_VEHICLE_CAN_BREAK && a[2] == 0));
        assert!(calls.iter().any(|(h, a)| *h == native_hash::SET_VEHICLE_EXPLODES_ON_HIGH_EXPLOSION_DAMAGE && a[2] == 0));
        assert!(calls.iter().any(|(h, a)| *h == native_hash::SET_PED_CAN_BE_KNOCKED_OFF_VEHICLE && a[2] == 1));
        assert!(calls.iter().any(|(h, a)| *h == native_hash::SET_PED_CONFIG_FLAG && a[2] == native_hash::PED_CONFIG_FLAG_ANTI_EJECT && a[3] == 1));
    }

    #[test]
    fn trainer_hdr10_pq_renders_paper_white_not_10000_nits() {
        let enc = PixelEncoder::for_format(DXGI_FORMAT_R10G10B10A2_UNORM, true, 150.0).unwrap();
        let (width, height) = box_size(1);
        let pitch = (width * enc.pixel_bytes() as u32).next_multiple_of(256) as usize;
        let lines = vec!["[F6 修改器 V3] HDR 测试".to_owned()];
        let picture = painted(&lines, 1, &enc, pitch);
        assert_eq!(picture.len(), pitch * height as usize);
        // Border pixel at (0, 0) uses PQ-encoded PAL_BORDER (never 0xFFFFFFFF = 10,000 nits).
        let border = &picture[0..4];
        assert_eq!(border, enc.encode_vec(PAL_BORDER).as_slice());
        assert_ne!(border, &[0xFF; 4]);
        // Header interior background at (1, 1) uses PQ-encoded PAL_HEADER_BG.
        let hdr_bg = &picture[pitch + 4..pitch + 8];
        assert_eq!(hdr_bg, enc.encode_vec(PAL_HEADER_BG).as_slice());
        // Lower body interior background uses PQ-encoded PAL_BG (capped strictly at paper white).
        let body_y = (RIM + 4 * LINE_H) as usize;
        let body_bg = &picture[body_y * pitch + 4..body_y * pitch + 8];
        assert_eq!(body_bg, enc.encode_vec(PAL_BG).as_slice());
    }

    #[test]
    fn criminal_profile_tiers_and_unverified_refusal() {
        assert_eq!(crime_profile_tier_label(90.0), "专业");
        assert_eq!(crime_profile_tier_label(-25.0), "老练");
        assert_eq!(crime_profile_tier_label(-60.0), "暴力");
        assert_eq!(crime_profile_tier_label(-90.0), "疯狂");
        assert_eq!(crime_profile_tier_label(-88.0), "疯狂");

        let mut t = Trainer::new_headless();
        t.tab = TrainerTab::Skills;
        assert_eq!(t.lines().len(), LINES as usize);
        let rows = t.rows();
        let j_idx = rows.iter().position(|&r| r == Row::CrimeProfileJason).expect("jason row");
        t.at = j_idx;
        t.activate_row(Row::CrimeProfileJason);
        assert!(t.note.contains("未通过校验"));
        assert!(t.live_crime_profile(KEY_JASON).is_none());
        assert!(t.write_crime_profile(KEY_JASON, 90.0).is_none());
    }

    /// 21. Anti-drag / vehicle door-lock full lifecycle: standby on foot, lock in vehicle
    ///     with `CARLOCK_CANNOT_ENTER (10)` (never `4`), auto-unlock old vehicle on switch,
    ///     auto-unlock on exit so player can re-enter, clean restore on toggle-off, and Tab 2 = 28 lines.
    #[test]
    fn vehicle_door_lock_anti_drag_lifecycle_verified() {
        use std::collections::HashMap;

        struct DoorMock {
            cur_veh: Mutex<Option<[u64; 2]>>,
            locks: Mutex<HashMap<[u64; 2], u32>>,
            calls: Mutex<Vec<(u64, Vec<u64>)>>,
        }
        impl NativeInvoker for DoorMock {
            fn has_native(&self, _: u64) -> bool {
                true
            }
            fn invoke(&self, hash: u64, args: &[u64], ret: &mut [u64; 4]) -> bool {
                self.calls.lock().unwrap().push((hash, args.to_vec()));
                match hash {
                    native_hash::PLAYER_PED_ID => {
                        ret[0] = 0x11;
                        ret[1] = 0x22;
                        true
                    }
                    native_hash::GET_VEHICLE_PED_IS_USING => {
                        if let Some(v) = *self.cur_veh.lock().unwrap() {
                            ret[0] = v[0];
                            ret[1] = v[1];
                        } else {
                            ret[0] = 0;
                            ret[1] = 0;
                        }
                        true
                    }
                    native_hash::GET_VEHICLE_DOOR_LOCK_STATUS => {
                        let veh = [args[0], args[1]];
                        let st = *self.locks.lock().unwrap().get(&veh).unwrap_or(&1);
                        ret[0] = u64::from(st);
                        true
                    }
                    native_hash::SET_VEHICLE_DOORS_LOCKED => {
                        let veh = [args[0], args[1]];
                        let st = args[2] as u32;
                        // Never emit CARLOCK_LOCKED_PLAYER_INSIDE (4)!
                        assert_ne!(st, 4, "must never trap player inside vehicle with lockState=4");
                        self.locks.lock().unwrap().insert(veh, st);
                        true
                    }
                    _ => true,
                }
            }
        }

        // Sanitizer never restores back into trapped states (0, 4, 10, >20).
        assert_eq!(sanitize_restore_door_lock(0), native_hash::CARLOCK_UNLOCKED);
        assert_eq!(sanitize_restore_door_lock(1), native_hash::CARLOCK_UNLOCKED);
        assert_eq!(sanitize_restore_door_lock(4), native_hash::CARLOCK_UNLOCKED);
        assert_eq!(
            sanitize_restore_door_lock(native_hash::CARLOCK_CANNOT_ENTER),
            native_hash::CARLOCK_UNLOCKED
        );
        assert_eq!(sanitize_restore_door_lock(99), native_hash::CARLOCK_UNLOCKED);
        assert_eq!(sanitize_restore_door_lock(7), 7);

        let veh_a = [0xAA01, 0x0001];
        let veh_b = [0xBB02, 0x0002];
        let mut init_locks = HashMap::new();
        init_locks.insert(veh_a, 1);
        init_locks.insert(veh_b, 1);
        let mock = DoorMock {
            cur_veh: Mutex::new(None),
            locks: Mutex::new(init_locks),
            calls: Mutex::new(Vec::new()),
        };
        let snap = Arc::new(Mutex::new(NativeSnapshot::default()));
        let track = Arc::new(Mutex::new(DoorLockTrack::default()));
        let ad_track = Arc::new(Mutex::new(AutoDriveTrack::default()));
        let mt_track = Arc::new(Mutex::new(VehMaxTuneTrack::default()));
        let hr_track = Arc::new(Mutex::new(HealthRegenTrack::default()));
        let mut cfg = PeriodicNativeConfig {
            need_snapshot: false,
            need_veh_telemetry: false,
            need_skills_telemetry: false,
            selected_attr_idx: ATTR_IDX_MUSCLE,
            inf_ammo_clip: false,
            auto_refill_ammo: false,
            veh_god: false,
            veh_lights: false,
            veh_seatbelt: false,
            veh_door_lock: true,
            veh_inf_fuel: false,
            veh_max_tune: false,
            veh_phys_base: None,
            veh_power_mult: 1.0,
            veh_auto_drive_kind: AutoDriveKind::Off,
            veh_auto_drive_mps: 0.0,
            veh_find_base: None,
            live_pos: None,
            skill_accuracy: false,
            skill_stamina_drain: false,
            skill_inf_breath: false,
            skill_health_regen: false,
            god_mode: false,
            health_base: None,
            health_regen_cap_verified: false,
            skill_focus: false,
            vitals_lock: false,
        };
        assert!(cfg.has_active_holds());

        // 1) On foot: sets CPedConfigFlag 253 = 1, locks no vehicle.
        run_periodic_native_tick(&mock, cfg, &snap, &track, &ad_track, &mt_track, &hr_track);
        assert_eq!(track.lock().unwrap().locked_veh, None);
        assert!(mock.calls.lock().unwrap().iter().any(|(h, a)| {
            *h == native_hash::SET_PED_CONFIG_FLAG
                && a[2] == native_hash::PED_CONFIG_FLAG_DONT_DRAG_OUT
                && a[3] == 1
        }));

        // 2) Enter veh_a: locks veh_a with CARLOCK_CANNOT_ENTER (10), saves restore = 1.
        *mock.cur_veh.lock().unwrap() = Some(veh_a);
        run_periodic_native_tick(&mock, cfg, &snap, &track, &ad_track, &mt_track, &hr_track);
        assert_eq!(track.lock().unwrap().locked_veh, Some(veh_a));
        assert_eq!(mock.locks.lock().unwrap()[&veh_a], native_hash::CARLOCK_CANNOT_ENTER);

        // 3) Switch directly to veh_b: unlocks veh_a (1) and locks veh_b (10).
        *mock.cur_veh.lock().unwrap() = Some(veh_b);
        run_periodic_native_tick(&mock, cfg, &snap, &track, &ad_track, &mt_track, &hr_track);
        assert_eq!(mock.locks.lock().unwrap()[&veh_a], native_hash::CARLOCK_UNLOCKED);
        assert_eq!(mock.locks.lock().unwrap()[&veh_b], native_hash::CARLOCK_CANNOT_ENTER);
        assert_eq!(track.lock().unwrap().locked_veh, Some(veh_b));

        // 4) Exit veh_b (on foot): immediately auto-unlocks veh_b so player can re-enter!
        *mock.cur_veh.lock().unwrap() = None;
        run_periodic_native_tick(&mock, cfg, &snap, &track, &ad_track, &mt_track, &hr_track);
        assert_eq!(mock.locks.lock().unwrap()[&veh_b], native_hash::CARLOCK_UNLOCKED);
        assert_eq!(track.lock().unwrap().locked_veh, None);

        // 5) Re-enter veh_b then toggle OFF: unlocks veh_b and clears CPedConfigFlag 253 = 0.
        *mock.cur_veh.lock().unwrap() = Some(veh_b);
        run_periodic_native_tick(&mock, cfg, &snap, &track, &ad_track, &mt_track, &hr_track);
        assert_eq!(mock.locks.lock().unwrap()[&veh_b], native_hash::CARLOCK_CANNOT_ENTER);
        cfg.veh_door_lock = false;
        run_periodic_native_tick(&mock, cfg, &snap, &track, &ad_track, &mt_track, &hr_track);
        assert_eq!(mock.locks.lock().unwrap()[&veh_b], native_hash::CARLOCK_UNLOCKED);
        assert_eq!(track.lock().unwrap().locked_veh, None);
        assert!(mock.calls.lock().unwrap().iter().any(|(h, a)| {
            *h == native_hash::SET_PED_CONFIG_FLAG
                && a[2] == native_hash::PED_CONFIG_FLAG_DONT_DRAG_OUT
                && a[3] == 0
        }));

        // 6) Tab 2 layout: Row::VehDoorLock sits directly under Row::VehSeatbelt, strict 28 lines.
        let mut t = Trainer::new_headless();
        t.switch_tab(TrainerTab::EconomyCombat);
        let rows = t.rows();
        let sb = rows.iter().position(|&r| r == Row::VehSeatbelt).expect("seatbelt");
        let dl = rows.iter().position(|&r| r == Row::VehDoorLock).expect("door lock");
        assert_eq!(dl, sb + 1);
        let lines = t.lines();
        assert_eq!(lines.len(), LINES as usize);
        assert!(lines.iter().any(|l| l.contains("锁车防拉")));
        // Fail closed when bridge is unregistered.
        t.adjust_row(Row::VehDoorLock, 1);
        assert!(!t.veh_door_lock);
    }

    /// 22. Wanted star level free selector (`永不通缉 <-> 0星 <-> 1..=5星`) and automatic
    ///     restoration of `RVA_MAX_WANTED_LEVEL`/`RVA_MAX_WANTED_POINTS` when leaving NeverWanted.
    #[test]
    fn wanted_star_level_selector_and_max_restore_verified() {
        // Mode wrap forward & backward across 5-star ceiling.
        let mut m = WantedControlMode::Stars(0);
        m = m.step(-1, 5);
        assert_eq!(m, WantedControlMode::NeverWanted);
        m = m.step(-1, 5);
        assert_eq!(m, WantedControlMode::Stars(5));
        m = m.step(1, 5);
        assert_eq!(m, WantedControlMode::NeverWanted);
        m = m.step(1, 5);
        assert_eq!(m, WantedControlMode::Stars(0));
        for s in 1..=5 {
            m = m.step(1, 5);
            assert_eq!(m, WantedControlMode::Stars(s));
        }

        // Allocate synthetic image region covering `RVA_MAX_WANTED_POINTS`/`RVA_MAX_WANTED_LEVEL`.
        // Verify NeverWanted backs up & zeroes max wanted, and switching to Stars(3) restores it.
        let alloc_size = RVA_MAX_WANTED_LEVEL + 0x1000;
        // SAFETY: isolated anonymous RW reservation solely for unit test memory offsets.
        let base_ptr = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                alloc_size,
                MEM_RESERVE,
                PAGE_NOACCESS,
            )
        };
        assert!(!base_ptr.is_null(), "VirtualAlloc reserve failed");
        let base = base_ptr as usize;
        let page_addr = (base + RVA_MAX_WANTED_POINTS) & !0xFFFusize;
        // SAFETY: committing a single 4 KiB page inside our reserved region.
        let committed = unsafe {
            VirtualAlloc(page_addr as *const c_void, 0x1000, MEM_COMMIT, PAGE_READWRITE)
        };
        assert!(!committed.is_null(), "VirtualAlloc commit failed");

        assert!(write_i32(base + RVA_MAX_WANTED_LEVEL, 5));
        assert!(write_i32(base + RVA_MAX_WANTED_POINTS, 4000));

        let mut t = Trainer::new_headless();
        t.image = Some((base, alloc_size));
        t.verified.wanted = true;
        t.verified.wanted_native = true;

        // Left from Stars(0) -> NeverWanted: backs up (5, 4000) and zeroes max wanted.
        t.adjust_row(Row::Wanted, -1);
        assert_eq!(t.wanted_mode, WantedControlMode::NeverWanted);
        assert!(t.never_wanted);
        assert_eq!(t.saved_max_wanted, Some((5, 4000)));
        assert_eq!(read_i32(base + RVA_MAX_WANTED_LEVEL), Some(0));
        assert_eq!(read_i32(base + RVA_MAX_WANTED_POINTS), Some(0));
        assert_eq!(t.effective_max_wanted(), 5);

        // Right twice -> Stars(0) -> Stars(1): disables never_wanted and restores (5, 4000).
        t.adjust_row(Row::Wanted, 1);
        assert_eq!(t.wanted_mode, WantedControlMode::Stars(0));
        assert!(!t.never_wanted);
        assert_eq!(read_i32(base + RVA_MAX_WANTED_LEVEL), Some(5));
        assert_eq!(read_i32(base + RVA_MAX_WANTED_POINTS), Some(4000));

        t.adjust_row(Row::Wanted, 1);
        assert_eq!(t.wanted_mode, WantedControlMode::Stars(1));
        assert!(!t.never_wanted);
        // Without live bridge, raising stars fails closed cleanly with an informative note.
        assert!(t.note.contains("原生桥"));
        assert_eq!(read_i32(base + RVA_MAX_WANTED_LEVEL), Some(5));

        let lines = t.lines();
        assert_eq!(lines.len(), LINES as usize);
        assert!(lines.iter().any(|l| l.contains("通缉星级") && l.contains("1星")));

        // SAFETY: freeing our test reservation.
        unsafe { VirtualFree(base_ptr, 0, MEM_RELEASE) };
    }

    /// 23. Weather control >64 type count fix, live `CWeather` hash table (`0xab45eb8`, stride
    ///     `0x38`) Chinese name mapping, graceful fallback for unmapped hashes, and apply/auto.
    #[test]
    fn weather_large_count_hash_names_and_apply_verified() {
        // Cross-check JOAAT hash implementation against exact constants observed in retail `.text`.
        assert_eq!(joaat_ascii(b"RAIN"), 0x54a6_9840);
        assert_eq!(joaat_ascii(b"THUNDER"), 0xb677_829f);
        assert_eq!(joaat_ascii(b"SNOW"), 0xefb6_eff6);
        assert_eq!(joaat_ascii(b"CLOUDS_HIGH"), 0x9c2b_9948);
        assert_eq!(joaat_ascii(b"FOG"), 0xd61b_de01);
        assert_eq!(joaat_ascii(b"NEUTRAL"), 0xa4ca_1326);
        assert_eq!(weather_hash_to_zh(joaat_ascii(b"SUNNY")), Some("晴朗"));
        assert_eq!(weather_hash_to_zh(joaat_ascii(b"RAIN")), Some("降雨"));
        assert_eq!(weather_hash_to_zh(joaat_ascii(b"THUNDER")), Some("雷暴"));
        assert_eq!(weather_hash_to_zh(0xDEAD_BEEF), None);
        assert_eq!(format_weather_name(0, Some(joaat_ascii(b"SUNNY")), None), "晴朗(#0)");
        assert_eq!(format_weather_name(79, Some(0xDEAD_BEEF), None), "编号 79");

        // Reserve synthetic image covering `CWeather` globals (`0xab45e80..0xab46500`) and
        // commit only the 2 pages needed, plus a heap array of 80 `WeatherType` structs (>64!).
        let alloc_size = RVA_WEATHER_OVERRIDE + 0x1000;
        // SAFETY: isolated anonymous reservation solely for unit test memory offsets.
        let base_ptr = unsafe {
            VirtualAlloc(std::ptr::null(), alloc_size, MEM_RESERVE, PAGE_NOACCESS)
        };
        assert!(!base_ptr.is_null(), "VirtualAlloc reserve failed");
        let base = base_ptr as usize;
        let commit_start = (base + RVA_WEATHER_COUNT) & !0xFFFusize;
        // SAFETY: committing two 4 KiB pages covering `0xab45e80..0xab46420`.
        let committed = unsafe {
            VirtualAlloc(commit_start as *const c_void, 0x2000, MEM_COMMIT, PAGE_READWRITE)
        };
        assert!(!committed.is_null(), "VirtualAlloc commit failed");

        let count: u32 = 80; // > 64 (would have returned `None` / `不可用` before the fix!)
        let mut weather_types = vec![0u8; count as usize * WEATHER_TYPE_STRIDE];
        let set_entry_hash = |buf: &mut [u8], idx: usize, h: u32| {
            let off = idx * WEATHER_TYPE_STRIDE + WEATHER_TYPE_NAME_HASH_OFF;
            buf[off..off + 4].copy_from_slice(&h.to_le_bytes());
        };
        set_entry_hash(&mut weather_types, 0, joaat_ascii(b"SUNNY"));
        set_entry_hash(&mut weather_types, 1, joaat_ascii(b"RAIN"));
        set_entry_hash(&mut weather_types, 2, joaat_ascii(b"THUNDER"));
        set_entry_hash(&mut weather_types, 79, 0x1234_5678); // unmapped custom weather

        assert!(write_u32(base + RVA_WEATHER_COUNT, count));
        assert!(safe_write_bytes(
            base + RVA_WEATHER_TYPES_PTR,
            &(weather_types.as_ptr() as usize).to_le_bytes(),
        ));
        assert!(write_u32(base + RVA_WEATHER_PREV, 0));
        assert!(write_u32(base + RVA_WEATHER_NEXT, 0));
        assert!(write_i32(base + RVA_WEATHER_FORCE, -1));
        assert!(write_i32(base + RVA_WEATHER_OVERRIDE, -1));
        assert!(write_u8(base + RVA_WEATHER_FORCE_FLAG, 0));

        let mut t = Trainer::new_headless();
        t.image = Some((base, alloc_size));
        t.verified.weather = true;
        t.verified.weather_types = true;

        assert_eq!(t.live_weather(), Some((0, 80, -1)));
        assert_eq!(t.weather_display_label(0), "晴朗(#0)");
        assert_eq!(t.weather_display_label(1), "降雨(#1)");
        assert_eq!(t.weather_display_label(2), "雷暴(#2)");
        assert_eq!(t.weather_display_label(79), "编号 79");

        // Cycle Right: AUTO -> idx 0 (`晴朗(#0)`) -> idx 1 (`降雨(#1)`).
        t.adjust_row(Row::Weather, 1);
        assert_eq!(t.weather_forced, Some(0));
        assert_eq!(read_i32(base + RVA_WEATHER_FORCE), Some(0));
        assert_eq!(read_u8(base + RVA_WEATHER_FORCE_FLAG), Some(1));
        assert!(t.note.contains("晴朗(#0)"));

        t.adjust_row(Row::Weather, 1);
        assert_eq!(t.weather_forced, Some(1));
        assert_eq!(read_i32(base + RVA_WEATHER_FORCE), Some(1));
        let lines = t.lines();
        assert!(lines.iter().any(|l| l.contains("天气控制") && l.contains("降雨(#1)")));

        // Activate (Enter) restores AUTO (`-1`, flag `0`).
        t.activate_row(Row::Weather);
        assert_eq!(t.weather_forced, None);
        assert_eq!(read_i32(base + RVA_WEATHER_FORCE), Some(-1));
        assert_eq!(read_i32(base + RVA_WEATHER_OVERRIDE), Some(-1));
        assert_eq!(read_u8(base + RVA_WEATHER_FORCE_FLAG), Some(0));

        // Keep backing vec alive until after test assertions, then free reservation.
        drop(weather_types);
        // SAFETY: freeing our test reservation.
        unsafe { VirtualFree(base_ptr, 0, MEM_RELEASE) };
    }

    /// 23b. Retail GTA 6 168-slot weather layout: skips broken `p30 == NULL` legacy stubs
    ///      (`#0..#16`), puts curated full-volumetric presets (`高压晴..热带风暴..飓风`) first,
    ///      resolves legacy alias slots via `[base + 0xab45ed8]`, identifies dry vs rainy slots
    ///      for `clear_wetness`, and falls back dynamically to `p30->name_hash` for future hashes.
    #[test]
    fn weather_retail_volumetric_filtering_alias_and_category_fallback() {
        let alloc_size = RVA_WEATHER_OVERRIDE + 0x1000;
        let base_ptr = unsafe {
            VirtualAlloc(std::ptr::null(), alloc_size, MEM_RESERVE, PAGE_NOACCESS)
        };
        assert!(!base_ptr.is_null(), "VirtualAlloc reserve failed");
        let base = base_ptr as usize;
        let commit_start = (base + RVA_WEATHER_COUNT) & !0xFFFusize;
        let committed = unsafe {
            VirtualAlloc(commit_start as *const c_void, 0x2000, MEM_COMMIT, PAGE_READWRITE)
        };
        assert!(!committed.is_null(), "VirtualAlloc commit failed");

        let count: u32 = 168;
        let mut weather_types = vec![0u8; count as usize * WEATHER_TYPE_STRIDE];
        // Backing `p30` volumetric category structs (each starts with its u32 category hash).
        let cat_highpressure: u32 = 0xf5a8_7b65;
        let cat_sunny: u32 = 0x614a_1f91;
        let cat_scattered: u32 = 0x7e85_4040;
        let cat_tropical: u32 = 0x6515_d1fa;
        let cat_hurricane: u32 = 0x320d_0951;
        let set_entry = |buf: &mut [u8], idx: usize, hash: u32, precip: u32, p30: *const u32| {
            let base_off = idx * WEATHER_TYPE_STRIDE;
            buf[base_off + WEATHER_TYPE_NAME_HASH_OFF..base_off + WEATHER_TYPE_NAME_HASH_OFF + 4]
                .copy_from_slice(&hash.to_le_bytes());
            buf[base_off + WEATHER_TYPE_PRECIP_HASH_OFF
                ..base_off + WEATHER_TYPE_PRECIP_HASH_OFF + 4]
                .copy_from_slice(&precip.to_le_bytes());
            buf[base_off + WEATHER_TYPE_VOLUMETRIC_PTR_OFF
                ..base_off + WEATHER_TYPE_VOLUMETRIC_PTR_OFF + 8]
                .copy_from_slice(&(p30 as usize as u64).to_le_bytes());
        };

        // Legacy `#0` (`HIGHPRESSURE`) & `#11` (`HURRICANE`) have `p30 == NULL`.
        set_entry(&mut weather_types, 0, joaat_ascii(b"HIGHPRESSURE"), 0, std::ptr::null());
        set_entry(&mut weather_types, 11, joaat_ascii(b"HURRICANE"), 0, std::ptr::null());
        // Full-volumetric GTA 6 slots (`p30 != NULL`):
        set_entry(&mut weather_types, 17, 0x631a_746f, WEATHER_PRECIP_DRY_HASH, &cat_highpressure);
        set_entry(&mut weather_types, 21, 0x57f5_3c65, WEATHER_PRECIP_DRY_HASH, &cat_sunny);
        set_entry(&mut weather_types, 44, 0x0669_5aa4, 0x60ce_51bb, &cat_tropical);
        set_entry(&mut weather_types, 45, 0x0365_3f47, 0x60ce_51bb, &cat_hurricane);
        set_entry(&mut weather_types, 59, 0x84af_b8dc, WEATHER_PRECIP_DRY_HASH, &cat_scattered);
        // Unmapped future hash with valid `p30` (`TROPICALSTORM`) must NOT show `编号 99`.
        set_entry(&mut weather_types, 99, 0xdead_beef, 0x60ce_51bb, &cat_tropical);

        // Live alias table: `0 (HIGHPRESSURE) -> 17`, `11 (HURRICANE) -> 45`.
        let aliases: [u32; 4] = [
            joaat_ascii(b"HIGHPRESSURE"),
            0x631a_746f,
            joaat_ascii(b"HURRICANE"),
            0x0365_3f47,
        ];

        assert!(write_u32(base + RVA_WEATHER_COUNT, count));
        assert!(safe_write_bytes(
            base + RVA_WEATHER_TYPES_PTR,
            &(weather_types.as_ptr() as usize).to_le_bytes(),
        ));
        assert!(write_u32(base + RVA_WEATHER_ALIAS_COUNT, 2));
        assert!(safe_write_bytes(
            base + RVA_WEATHER_ALIAS_PTR,
            &(aliases.as_ptr() as usize).to_le_bytes(),
        ));
        assert!(write_u32(base + RVA_WEATHER_PREV, 59));
        assert!(write_u32(base + RVA_WEATHER_NEXT, 59));
        assert!(write_i32(base + RVA_WEATHER_FORCE, -1));
        assert!(write_i32(base + RVA_WEATHER_OVERRIDE, 17));

        let mut t = Trainer::new_headless();
        t.image = Some((base, alloc_size));
        t.verified.weather = true;
        t.verified.weather_types = true;
        t.verified.weather_alias = true;

        // Legacy stubs `#0` & `#11` are skipped; curated base presets appear first, then `#59`, `#99`.
        assert_eq!(t.weather_selectable_indices(count), vec![17, 21, 44, 45, 59, 99]);
        // Legacy alias resolution upgrades `#0 -> #17` and `#11 -> #45`.
        assert_eq!(t.resolve_effective_weather_idx(0), 17);
        assert_eq!(t.resolve_effective_weather_idx(11), 45);
        assert_eq!(t.resolve_effective_weather_idx(44), 44);
        // Accurate Chinese names including dynamic `p30` category fallback for unknown `#99`.
        assert_eq!(t.weather_display_label(17), "高压晴(#17)");
        assert_eq!(t.weather_display_label(44), "热带风暴(#44)");
        assert_eq!(t.weather_display_label(45), "飓风(#45)");
        assert_eq!(t.weather_display_label(59), "冬·散云(#59)");
        assert_eq!(t.weather_display_label(99), "热带风暴(#99)");
        // Dry vs rainy detection for `clear_wetness`.
        assert!(t.live_weather_is_dry(17));
        assert!(!t.live_weather_is_dry(44));
        assert!(!t.live_weather_is_dry(45));

        // Stepping Right from AUTO lands directly on full-volumetric `#17 高压晴` (NOT stub `#0`)
        // and clears stale `RVA_WEATHER_OVERRIDE`.
        t.adjust_row(Row::Weather, 1);
        assert_eq!(t.weather_forced, Some(17));
        assert_eq!(read_i32(base + RVA_WEATHER_FORCE), Some(17));
        assert_eq!(read_i32(base + RVA_WEATHER_OVERRIDE), Some(-1));
        let lines = t.lines();
        assert!(lines.iter().any(|l| l.contains("天气控制") && l.contains("高压晴(#17)") && l.contains("1/6")));

        std::hint::black_box(&aliases);
        drop(weather_types);
        unsafe { VirtualFree(base_ptr, 0, MEM_RELEASE) };
    }

    /// 23c. Instant rain global override (`RVA_RAIN_GLOBAL_OVR`) & toggleable snow mode
    ///      (`Off -> FallingOnly -> FallingAndGround -> Off`) with exact vanilla state restore.
    #[test]
    fn weather_instant_rain_override_and_snow_mode_restore() {
        assert_eq!(
            weather_target_rain_override(None, Some(0x7d71_0bf6), Some(0x60ce_51bb), false),
            1.0
        );
        assert_eq!(
            weather_target_rain_override(None, Some(0x54a6_9840), Some(0x2045_4440), false),
            0.75
        );
        assert_eq!(
            weather_target_rain_override(None, Some(0x995c_7f44), Some(0x2c20_7b4e), false),
            0.30
        );
        assert_eq!(
            weather_target_rain_override(None, Some(0xf5a8_7b65), Some(WEATHER_PRECIP_DRY_HASH), true),
            -1.0
        );

        // Synthetic image covering white Tex2DArray (`0x075e_ac58`), CFallenSnow ptr (`0x092e_32c8`),
        // rain/snow emitter overrides (`0x09e6_ffd0/d8`), and CWeather (`0x0ab4_5e80..0x0ab4_6420`).
        let alloc_size = RVA_WEATHER_OVERRIDE + 0x1000;
        let base_ptr = unsafe {
            VirtualAlloc(std::ptr::null(), alloc_size, MEM_RESERVE, PAGE_NOACCESS)
        };
        assert!(!base_ptr.is_null(), "VirtualAlloc reserve failed");
        let base = base_ptr as usize;
        for rva in [RVA_WHITE_TEX2DARRAY, RVA_FALLEN_SNOW_MGR, RVA_RAIN_GLOBAL_OVR, RVA_WEATHER_COUNT] {
            let page = (base + rva) & !0xFFFusize;
            let c = unsafe { VirtualAlloc(page as *const c_void, 0x2000, MEM_COMMIT, PAGE_READWRITE) };
            assert!(!c.is_null(), "VirtualAlloc commit failed at {rva:#x}");
        }

        // Synthetic heap objects for CFallenSnow (`0x850` bytes), white Tex2DArray, and CBs.
        let mut fs_mgr = vec![0u8; FALLEN_SNOW_STRUCT_LEN];
        let white_tex = vec![0xAAu8; 0x80];
        let orig_tex = vec![0x11u8; 0x80];
        let cb_2a8 = vec![0x28u8; 0x40];
        let cb_2b0 = vec![0xB0u8; 0x40];
        let mgr_addr = fs_mgr.as_mut_ptr() as usize;
        let white_addr = white_tex.as_ptr() as u64;
        let orig_tex_addr = orig_tex.as_ptr() as u64;
        let cb_2a8_addr = cb_2a8.as_ptr() as u64;
        let cb_2b0_addr = cb_2b0.as_ptr() as u64;

        assert!(write_u16(mgr_addr + FALLEN_SNOW_SLICE_CAP_0, 4));
        assert!(write_u16(mgr_addr + FALLEN_SNOW_SLICE_CAP_1, 4));
        assert!(write_u16(mgr_addr + FALLEN_SNOW_SLICE_CAP_2, 4));
        assert!(write_f32(mgr_addr + FALLEN_SNOW_RADIUS_CUR, 210.0));
        assert!(write_u64(mgr_addr + FALLEN_SNOW_FALLBACK_ARR, orig_tex_addr));
        assert!(write_u32(mgr_addr + FALLEN_SNOW_MODE, 0));
        assert!(write_u8(mgr_addr + FALLEN_SNOW_ENABLED, 1));
        assert!(write_u64(mgr_addr + FALLEN_SNOW_CB_2A8, cb_2a8_addr));
        assert!(write_u64(mgr_addr + FALLEN_SNOW_CB_2B0, cb_2b0_addr));
        assert!(write_u8(mgr_addr + FALLEN_SNOW_TEMP_BYPASS, 0));

        assert!(write_u64(base + RVA_FALLEN_SNOW_MGR, mgr_addr as u64));
        assert!(write_u64(base + RVA_WHITE_TEX2DARRAY, white_addr));
        assert!(write_f32(base + RVA_RAIN_GLOBAL_OVR, -1.0));
        assert!(write_f32(base + RVA_SNOW_EMITTER_OVR, -1.0));
        assert!(write_f32(base + RVA_SNOW_OVR, -1.0));

        // Weather table: slot 0 dry sunny (`0x631a_746f`), slot 1 heavy rain (`0xc989_b7ca`).
        let cat_dry: u32 = 0xf5a8_7b65;
        let cat_heavy: u32 = 0x7d71_0bf6;
        let mut wtypes = vec![0u8; 2 * WEATHER_TYPE_STRIDE];
        let set_w = |buf: &mut [u8], idx: usize, h: u32, ph: u32, p30: *const u32| {
            let o = idx * WEATHER_TYPE_STRIDE;
            buf[o + WEATHER_TYPE_NAME_HASH_OFF..o + WEATHER_TYPE_NAME_HASH_OFF + 4]
                .copy_from_slice(&h.to_le_bytes());
            buf[o + WEATHER_TYPE_PRECIP_HASH_OFF..o + WEATHER_TYPE_PRECIP_HASH_OFF + 4]
                .copy_from_slice(&ph.to_le_bytes());
            buf[o + WEATHER_TYPE_VOLUMETRIC_PTR_OFF..o + WEATHER_TYPE_VOLUMETRIC_PTR_OFF + 8]
                .copy_from_slice(&(p30 as usize as u64).to_le_bytes());
        };
        set_w(&mut wtypes, 0, 0x631a_746f, WEATHER_PRECIP_DRY_HASH, &cat_dry);
        set_w(&mut wtypes, 1, 0xc989_b7ca, 0x60ce_51bb, &cat_heavy);
        assert!(write_u32(base + RVA_WEATHER_COUNT, 2));
        assert!(write_u64(base + RVA_WEATHER_TYPES_PTR, wtypes.as_ptr() as u64));
        assert!(write_i32(base + RVA_WEATHER_FORCE, -1));
        assert!(write_i32(base + RVA_WEATHER_OVERRIDE, -1));

        let mut t = Trainer::new_headless();
        t.image = Some((base, alloc_size));
        t.verified.weather = true;
        t.verified.weather_types = true;
        t.verified.rain_global_ovr = true;
        t.verified.snow_falling = true;
        t.verified.snow_ground = true;

        // Dry preset keeps global rain override at -1.0; heavy rain forces 1.0 immediately.
        t.adjust_row(Row::Weather, 1);
        assert_eq!(read_f32(base + RVA_RAIN_GLOBAL_OVR), Some(-1.0));
        t.adjust_row(Row::Weather, 1);
        assert_eq!(read_f32(base + RVA_RAIN_GLOBAL_OVR), Some(1.0));
        t.activate_row(Row::Weather);
        assert_eq!(read_f32(base + RVA_RAIN_GLOBAL_OVR), Some(-1.0));

        // SnowFallRate alone: Off -> 小雪 (CFallenSnow stays untouched/0).
        t.adjust_row(Row::SnowFallRate, 1);
        assert_eq!(t.snow_fall_idx, 1);
        assert_eq!(t.snow_depth_idx, 0);
        assert_eq!(read_f32(base + RVA_SNOW_EMITTER_OVR), Some(0.45));
        assert_eq!(read_f32(base + RVA_SNOW_OVR), Some(0.45));
        assert_eq!(read_u32(mgr_addr + FALLEN_SNOW_MODE), Some(0));

        // Independent custom mix: 小雪 + 暴雪(50cm) activates CFallenSnow Pass 4!
        t.adjust_row(Row::SnowDepth, -1); // 0 -> 4 (暴雪 50cm)
        assert_eq!(t.snow_fall_idx, 1);
        assert_eq!(t.snow_depth_idx, 4);
        assert_eq!(snow_combo_label(t.snow_fall_idx, t.snow_depth_idx), "小雪+50cm");
        assert_eq!(read_u32(mgr_addr + FALLEN_SNOW_MODE), Some(3));
        assert_eq!(read_u64(mgr_addr + FALLEN_SNOW_FALLBACK_ARR), Some(white_addr));
        assert_eq!(read_f32(mgr_addr + FALLEN_SNOW_RADIUS_CUR), Some(FALLEN_SNOW_SLICE0_RADIUS));
        assert_eq!(read_u16(mgr_addr + FALLEN_SNOW_SLICE_CAP_0), Some(0));
        assert_eq!(read_u64(mgr_addr + FALLEN_SNOW_CB_2B0), Some(cb_2a8_addr));
        assert_eq!(read_u8(mgr_addr + FALLEN_SNOW_PASS4_FLAG), Some(1));
        assert_eq!(read_u8(mgr_addr + FALLEN_SNOW_TEMP_BYPASS), Some(1));

        // Enter on SnowMode quick-disables both to Off and restores EVERY CFallenSnow field byte-for-byte.
        t.activate_row(Row::SnowMode);
        assert_eq!((t.snow_fall_idx, t.snow_depth_idx), (0, 0));
        assert_eq!(read_f32(base + RVA_SNOW_EMITTER_OVR), Some(-1.0));
        assert_eq!(read_f32(base + RVA_SNOW_OVR), Some(-1.0));
        assert_eq!(read_u32(mgr_addr + FALLEN_SNOW_MODE), Some(0));
        assert_eq!(read_u64(mgr_addr + FALLEN_SNOW_FALLBACK_ARR), Some(orig_tex_addr));
        assert_eq!(read_f32(mgr_addr + FALLEN_SNOW_RADIUS_CUR), Some(210.0));
        assert_eq!(read_u16(mgr_addr + FALLEN_SNOW_SLICE_CAP_0), Some(4));
        assert_eq!(read_u64(mgr_addr + FALLEN_SNOW_CB_2B0), Some(cb_2b0_addr));
        assert_eq!(read_u8(mgr_addr + FALLEN_SNOW_PASS4_FLAG), Some(0));
        assert_eq!(read_u8(mgr_addr + FALLEN_SNOW_TEMP_BYPASS), Some(0));

        // Enter from Off jumps straight to 中雪+中雪 (12cm), then Right cycles to 大雪+厚雪, 大雪+50cm, 暴风雪+50cm.
        t.activate_row(Row::SnowMode);
        assert_eq!((t.snow_fall_idx, t.snow_depth_idx), (2, 2));
        assert_eq!(read_f32(base + RVA_SNOW_EMITTER_OVR), Some(-1.0));
        assert_eq!(read_f32(base + RVA_SNOW_OVR), Some(0.70));
        t.adjust_row(Row::SnowMode, 1);
        assert_eq!((t.snow_fall_idx, t.snow_depth_idx), (3, 3));
        assert_eq!(read_f32(base + RVA_SNOW_EMITTER_OVR), Some(-1.0));
        assert_eq!(read_f32(base + RVA_SNOW_OVR), Some(1.00));
        t.adjust_row(Row::SnowMode, 1);
        assert_eq!((t.snow_fall_idx, t.snow_depth_idx), (3, 4));
        assert_eq!(snow_combo_label(t.snow_fall_idx, t.snow_depth_idx), "大雪+50cm");
        t.adjust_row(Row::SnowMode, 1);
        assert_eq!((t.snow_fall_idx, t.snow_depth_idx), (4, 4));
        assert_eq!(snow_combo_label(t.snow_fall_idx, t.snow_depth_idx), "暴风雪+50cm");
        assert_eq!(read_f32(base + RVA_RAIN_GLOBAL_OVR), Some(0.0));
        assert_eq!(read_f32(base + RVA_SNOW_OVR), Some(1.00));
        t.adjust_row(Row::SnowTrackMode, 1);
        assert_eq!(t.snow_track_idx, 3);
        t.activate_row(Row::SnowTrackMode);
        assert_eq!(t.snow_trail.stamp_count(), 0);
        // Clean off restore
        t.activate_row(Row::SnowMode);
        assert_eq!((t.snow_fall_idx, t.snow_depth_idx), (0, 0));
        assert_eq!(read_u32(mgr_addr + FALLEN_SNOW_MODE), Some(0));

        std::hint::black_box((&fs_mgr, &white_tex, &orig_tex, &cb_2a8, &cb_2b0, &wtypes));
        unsafe { VirtualFree(base_ptr, 0, MEM_RELEASE) };
    }

    /// 24. Strict zero-missing-glyph invariant: embedded CJK table is strictly ascending with
    ///     no duplicates and covers 100% of all 4 tabs, all cursor rows, all 37 attribute labels,
    ///     all weather Chinese labels, criminal profile tiers, anti-drag & wanted strings, and
    ///     `sanitize_line` never substitutes valid Unicode characters with `-`.
    #[test]
    fn zero_missing_glyphs_across_all_ui_and_dynamic_chinese_strings() {
        let cjk = trainer_zh_font::cjk_chars();
        assert!(cjk.len() >= 540, "expected expanded CJK table, got {}", cjk.len());
        for w in cjk.windows(2) {
            assert!(
                w[0] < w[1],
                "trainer_zh_font CJK table not strictly ascending: {:?} >= {:?}",
                w[0],
                w[1]
            );
        }

        // `sanitize_line` must preserve even arbitrary uncommon Unicode characters without `-` fallback.
        let exotic = "测试龥龘字符";
        assert_eq!(sanitize_line(exotic, COLUMNS as usize), exotic);
        assert!(!sanitize_line(exotic, COLUMNS as usize).contains('-'));

        // Verify all 4 tabs & every selectable cursor position have 0 missing embedded glyphs.
        let mut t = Trainer::new_headless();
        for tab in [
            TrainerTab::Main,
            TrainerTab::EconomyCombat,
            TrainerTab::Skills,
            TrainerTab::Scanner,
        ] {
            t.switch_tab(tab);
            let row_count = t.rows().len();
            for at in 0..row_count {
                t.at = at;
                let lines = t.lines();
                assert_eq!(lines.len(), LINES as usize, "tab={tab:?} at={at}");
                for line in &lines {
                    assert!(
                        trainer_zh_font::str_cols(line) <= COLUMNS as usize,
                        "line overflow on {tab:?}: {line}"
                    );
                    for ch in line.chars() {
                        assert!(has_glyph(ch), "missing glyph {ch:?} in line: {line}");
                    }
                }
            }
        }

        // Verify every weather Chinese name in `WEATHER_ZH_TABLE` & `WEATHER_CATEGORY_ZH_TABLE`.
        for &(_, label) in WEATHER_ZH_TABLE.iter().chain(WEATHER_CATEGORY_ZH_TABLE.iter()) {
            for ch in label.chars() {
                assert!(has_glyph(ch), "missing glyph {ch:?} in weather label: {label}");
            }
        }

        // Verify all 37 attribute labels, all criminal profile tiers, and key dynamic notes.
        for idx in 0..ATTR_SLOT_COUNT {
            let lbl = attr_slot_label(idx);
            for ch in lbl.chars() {
                assert!(has_glyph(ch), "missing glyph {ch:?} in attr_slot_label({idx})={lbl}");
            }
        }
        for &(tier, _) in &CRIME_PROFILE_PRESETS {
            for ch in tier.chars() {
                assert!(has_glyph(ch), "missing glyph {ch:?} in crime tier: {tier}");
            }
        }
        for dynamic in [
            "锁车防拉 已开启 (车门已锁 + 防拽出，下车自动解锁)",
            "锁车防拉 已待命 (防拽已开，上车自动锁门)",
            "锁车防拉 已关闭 (车门已解锁，防拽标志已还原)",
            "通缉星级已设为 5星 (引擎原生)",
            "永不通缉 已开启 (引擎清零 + 上限锁0)",
            "天气已恢复自动变化 (已刷新云层/循环)",
            "杰森 · 犯罪侧写",
            "露西娅 · 犯罪侧写",
            "四档含义: 专业(+90) / 老练(-25) / 暴力(-60) / 疯狂(-90)",
            "自动驾驶已开启: 快速90 (已联锁车/人无敌+体征满)",
            "自动驾驶已待命: 高速130 (上车后自动巡航, 保护已开)",
            "自动驾驶已关闭 (已交还手动控制)",
            "自动驾驶失败: 原生原语不可用",
            "正在开启自动驾驶 (市区60) 并联锁车/人无敌与不饥饿...",
            "正在关闭自动驾驶并交还手动控制...",
            "降雪模式: 已关闭 (原版状态, 零性能开销)",
            "降雪模式: 仅飘雪 (雪花粒子开启, 无地面覆雪)",
            "降雪模式: 飘雪+积雪 已开启 (关回可恢复满帧)",
            "降雪模式: 飘雪+积雪 待命 (等待世界加载)",
            "降雪模式未通过校验: 已禁止写入",
            "地面积雪未通过校验 (仅开启飘雪)",
            "天气已锁定: 暴雨(#35) (21/151) [即时降雨]",
            "< 飘雪+积雪 >  回车关回恢复满帧",
            "正在强化当前座驾动力/抓地/下压力(不发飘)...",
            "当前座驾满配 已待命 (进世界上车后自动强化)",
            "当前座驾满配 已待命 (上车强化抓地/下压/动力, 关即还原)",
            "当前座驾满配 已开 (极速+45%/稳态动力/满抓地/下压, 6项)",
            "当前车已满配 (抓地下压稳控, 关/换车还原)",
            "当前车已满配 (动力极速稳控, 关/换车还原)",
            "当前座驾满配 已关 (已还原原厂性能参数, 4项)",
            "当前座驾满配 已关 (正自动重试还原 1 辆车原厂参数)",
            "无限燃料 已关闭 (座驾满配开启中, 保持满油)",
            "极速回血已开: 1.0X->10.0X + 破除半血上限 + 实战持续回血",
            "极速回血已关: 已还原 1.0X 与默认回血上限",
            "极速回血已关: 倍率已还原, 正在重试恢复回血上限",
            "极速回血已关: 已被新开关跳过",
            "引擎倍增已设为 2.0X (已同步座驾满配)",
        ] {
            for ch in dynamic.chars() {
                assert!(has_glyph(ch), "missing glyph {ch:?} in dynamic note: {dynamic}");
            }
        }
    }

    #[test]
    fn auto_drive_safeguards_lifecycle_stall_watchdog_and_clean_stop_verified() {
        struct AdMock {
            cur_veh: Mutex<Option<[u64; 2]>>,
            calls: Mutex<Vec<(u64, Vec<u64>)>>,
        }
        impl NativeInvoker for AdMock {
            fn has_native(&self, _: u64) -> bool {
                true
            }
            fn invoke(&self, hash: u64, args: &[u64], ret: &mut [u64; 4]) -> bool {
                self.calls.lock().unwrap().push((hash, args.to_vec()));
                match hash {
                    native_hash::PLAYER_PED_ID => {
                        ret[0] = 0x101;
                        ret[1] = 0x202;
                        true
                    }
                    native_hash::GET_VEHICLE_PED_IS_USING => {
                        if let Some(v) = *self.cur_veh.lock().unwrap() {
                            ret[0] = v[0];
                            ret[1] = v[1];
                        }
                        true
                    }
                    native_hash::VI_GET_PED_VITAL_MAX => {
                        ret[0] = u64::from(100.0_f32.to_bits());
                        true
                    }
                    native_hash::VI_GET_PED_VITAL => {
                        ret[0] = u64::from(40.0_f32.to_bits());
                        true
                    }
                    _ => true,
                }
            }
        }

        // 1) Spec parsing (stability soak vs performance fixed route)
        assert_eq!(parse_auto_drive_spec("0"), Some(0));
        assert_eq!(parse_auto_drive_spec("off"), Some(0));
        assert_eq!(parse_auto_drive_spec("1"), Some(2));
        assert_eq!(parse_auto_drive_spec("soak"), Some(2));
        assert_eq!(parse_auto_drive_spec("stability"), Some(2));
        assert_eq!(parse_auto_drive_spec("wander"), Some(2));
        assert_eq!(parse_auto_drive_spec("60"), Some(1));
        assert_eq!(parse_auto_drive_spec("90"), Some(2));
        assert_eq!(parse_auto_drive_spec("130"), Some(3));
        assert_eq!(parse_auto_drive_spec("high"), Some(3));
        assert_eq!(parse_auto_drive_spec("bench"), Some(AUTO_DRIVE_BENCH_IDX));
        assert_eq!(parse_auto_drive_spec("perf"), Some(AUTO_DRIVE_BENCH_IDX));
        assert_eq!(parse_auto_drive_spec("route"), Some(AUTO_DRIVE_BENCH_IDX));
        assert_eq!(parse_auto_drive_spec("loop"), Some(AUTO_DRIVE_BENCH_IDX));
        assert_eq!(parse_auto_drive_spec("fixed"), Some(AUTO_DRIVE_BENCH_IDX));

        // 2) Enabling Auto-Drive in F6 automatically arms full vehicle + ped + no-hunger safeguards
        let mut t = Trainer::new_headless();
        t.switch_tab(TrainerTab::EconomyCombat);
        t.set_auto_drive_idx(2);
        assert_eq!(t.veh_auto_drive_idx, 2);
        assert!(t.god_mode && t.inf_stamina && t.max_armor && t.never_wanted && t.vitals_lock);
        assert!(t.veh_god && t.veh_lights && t.veh_seatbelt && t.veh_inf_fuel && t.veh_door_lock);
        assert_eq!(t.lines().len(), LINES as usize);

        // 3) Full native lifecycle: wait on foot -> engage in car -> no duplicate spam -> speed change ->
        //    exit/re-enter resume -> stall watchdog re-issue -> clean stop via CLEAR_PED_TASKS(ped, 0).
        let veh_a = [0xAA01, 0xAA02];
        let mock = AdMock {
            cur_veh: Mutex::new(None),
            calls: Mutex::new(Vec::new()),
        };
        let snap = Arc::new(Mutex::new(NativeSnapshot::default()));
        let door_track = Arc::new(Mutex::new(DoorLockTrack::default()));
        let ad_track = Arc::new(Mutex::new(AutoDriveTrack::default()));
        let mt_track = Arc::new(Mutex::new(VehMaxTuneTrack::default()));
        let hr_track = Arc::new(Mutex::new(HealthRegenTrack::default()));
        let p0 = WorldPos { x: 100.0, y: 200.0, z: 5.0 };
        let mut cfg = PeriodicNativeConfig {
            need_snapshot: false,
            need_veh_telemetry: false,
            need_skills_telemetry: false,
            selected_attr_idx: ATTR_IDX_MUSCLE,
            inf_ammo_clip: false,
            auto_refill_ammo: false,
            veh_god: true,
            veh_lights: true,
            veh_seatbelt: true,
            veh_door_lock: true,
            veh_inf_fuel: true,
            veh_max_tune: false,
            veh_phys_base: None,
            veh_power_mult: 1.0,
            veh_auto_drive_kind: AutoDriveKind::Wander,
            veh_auto_drive_mps: 25.0,
            veh_find_base: None,
            live_pos: Some(p0),
            skill_accuracy: false,
            skill_stamina_drain: false,
            skill_inf_breath: false,
            skill_health_regen: false,
            god_mode: false,
            health_base: None,
            health_regen_cap_verified: false,
            skill_focus: false,
            vitals_lock: true,
        };
        assert!(cfg.has_active_holds());

        // On foot: does not dispatch TASK_VEHICLE_DRIVE_WANDER yet, still tops up vitals & ped invincible.
        run_periodic_native_tick(&mock, cfg, &snap, &door_track, &ad_track, &mt_track, &hr_track);
        assert_eq!(ad_track.lock().unwrap().active_veh, None);
        assert!(mock.calls.lock().unwrap().iter().any(|(h, _)| *h == native_hash::VI_SET_PED_VITAL));
        assert!(
            mock.calls
                .lock()
                .unwrap()
                .iter()
                .any(|(h, a)| *h == native_hash::SET_ENTITY_INVINCIBLE && a[0] == 0x101 && a[2] == 1)
        );
        assert!(
            !mock
                .calls
                .lock()
                .unwrap()
                .iter()
                .any(|(h, _)| *h == native_hash::TASK_VEHICLE_DRIVE_WANDER)
        );

        // Enter vehicle: engages TASK_VEHICLE_DRIVE_WANDER with exact 7-slot ABI & 0x104083 style.
        *mock.cur_veh.lock().unwrap() = Some(veh_a);
        run_periodic_native_tick(&mock, cfg, &snap, &door_track, &ad_track, &mt_track, &hr_track);
        let wander_calls = |calls: &[(u64, Vec<u64>)]| -> Vec<Vec<u64>> {
            calls
                .iter()
                .filter(|(h, _)| *h == native_hash::TASK_VEHICLE_DRIVE_WANDER)
                .map(|(_, a)| a.clone())
                .collect()
        };
        {
            let wc = wander_calls(&mock.calls.lock().unwrap());
            assert_eq!(wc.len(), 1);
            assert_eq!(
                wc[0],
                vec![
                    0x101,
                    0x202,
                    veh_a[0],
                    veh_a[1],
                    f32_arg(25.0),
                    native_hash::AUTO_DRIVE_STYLE_NORMAL,
                    0
                ]
            );
        }

        // Next tick at same speed while moving (>= 1.5m): confirms post-boarding, must NOT spam.
        cfg.live_pos = Some(WorldPos { x: 112.0, y: 200.0, z: 5.0 });
        run_periodic_native_tick(&mock, cfg, &snap, &door_track, &ad_track, &mt_track, &hr_track);
        assert_eq!(wander_calls(&mock.calls.lock().unwrap()).len(), 1);
        assert!(ad_track.lock().unwrap().post_board_confirmed);

        // Speed gear change (25 -> 36.1 m/s): re-issues once with new speed.
        cfg.veh_auto_drive_mps = 36.1;
        run_periodic_native_tick(&mock, cfg, &snap, &door_track, &ad_track, &mt_track, &hr_track);
        assert_eq!(wander_calls(&mock.calls.lock().unwrap()).len(), 2);

        // Simulate stall (>30s without moving): watchdog re-issues cruise task.
        {
            let mut tr = ad_track.lock().unwrap();
            let old = Instant::now().checked_sub(Duration::from_secs(35)).unwrap();
            tr.engaged_at = Some(old);
            tr.post_board_confirmed = true;
            tr.stall_anchor = Some((WorldPos { x: 112.0, y: 200.0, z: 5.0 }, old));
            tr.last_reissue = Some(old);
        }
        run_periodic_native_tick(&mock, cfg, &snap, &door_track, &ad_track, &mt_track, &hr_track);
        assert_eq!(wander_calls(&mock.calls.lock().unwrap()).len(), 3);
        assert_eq!(ad_track.lock().unwrap().reissue_count, 1);

        // Disable Auto-Drive: calls CLEAR_PED_TASKS(ped, 0) cleanly.
        cfg.veh_auto_drive_kind = AutoDriveKind::Off;
        cfg.veh_auto_drive_mps = 0.0;
        run_periodic_native_tick(&mock, cfg, &snap, &door_track, &ad_track, &mt_track, &hr_track);
        assert_eq!(ad_track.lock().unwrap().active_veh, None);
        assert!(mock.calls.lock().unwrap().iter().any(|(h, a)| {
            *h == native_hash::CLEAR_PED_TASKS && a.as_slice() == [0x101, 0x202, 0]
        }));
    }

    #[test]
    fn auto_drive_fixed_route_benchmark_circuit_post_board_and_lap_counting_verified() {
        struct RouteMock {
            calls: Mutex<Vec<(u64, Vec<u64>)>>,
        }
        impl NativeInvoker for RouteMock {
            fn has_native(&self, _: u64) -> bool {
                true
            }
            fn invoke(&self, hash: u64, args: &[u64], _ret: &mut [u64; 4]) -> bool {
                self.calls.lock().unwrap().push((hash, args.to_vec()));
                true
            }
        }

        // Custom route parser accepts `;`/`|`-delimited valid coords and rejects `< 2` or invalid.
        let parsed = parse_route_waypoints("-2580.3:-6053.2:5.5; -2459.4:-6079.4:2.1 | -2347.9:-5921.2:2.8")
            .expect("valid 3-point route");
        assert_eq!(parsed.len(), 3);
        assert!(parse_route_waypoints("-2580.3:-6053.2:5.5").is_none());
        assert!(parse_route_waypoints("999999:0:0;0:0:0").is_none());

        // Verified Vector3 packing matches RAGE 9 `XMMWORD PTR [args + 0x20]` (`[x, y, z, 0.0]`).
        let p_test = WorldPos { x: -2459.4, y: -6079.4, z: 2.1 };
        let [xy, z] = pack_vec3_slots(p_test);
        assert_eq!(f32::from_bits(xy as u32), p_test.x);
        assert_eq!(f32::from_bits((xy >> 32) as u32), p_test.y);
        assert_eq!(f32::from_bits(z as u32), p_test.z);
        assert_eq!(z >> 32, 0);

        let route = BENCH_ROUTE_DEFAULT;
        assert_eq!(route.len(), 4);
        let ped = [0x111, 0x222];
        let veh = [0x333, 0x444];
        let mock = RouteMock { calls: Mutex::new(Vec::new()) };
        let track = Arc::new(Mutex::new(AutoDriveTrack::default()));

        // Start right at WP0 -> immediately targets WP1 with exact 10-slot ABI and ignore-lights style `0x104007`.
        let out = sync_veh_auto_drive(
            &mock,
            ped,
            Some(veh),
            AutoDriveKind::FixedRoute,
            25.0,
            route,
            Some(route[0]),
            false,
            false,
            &track,
        );
        assert_eq!(out, AutoDriveSyncOutcome::Engaged);
        assert_eq!(track.lock().unwrap().route_wp, 1);
        assert!(track.lock().unwrap().route_started_loop);
        {
            let calls = mock.calls.lock().unwrap();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].0, native_hash::TASK_VEHICLE_DRIVE_TO_COORD_LONGRANGE);
            let [wp1_xy, wp1_z] = pack_vec3_slots(route[1]);
            assert_eq!(
                calls[0].1,
                vec![
                    ped[0],
                    ped[1],
                    veh[0],
                    veh[1],
                    wp1_xy,
                    wp1_z,
                    f32_arg(25.0),
                    f32_arg(AUTO_DRIVE_WP_STOP_RANGE),
                    native_hash::AUTO_DRIVE_STYLE_BENCH,
                    0,
                ]
            );
            assert_eq!(native_hash::AUTO_DRIVE_STYLE_BENCH & 0x80, 0);
        }

        // One-shot 3-second post-boarding confirm re-issue when car stayed stationary during enter anim.
        {
            let mut tr = track.lock().unwrap();
            tr.engaged_at = Some(Instant::now().checked_sub(Duration::from_secs(4)).unwrap());
        }
        let out_pb = sync_veh_auto_drive(
            &mock,
            ped,
            Some(veh),
            AutoDriveKind::FixedRoute,
            25.0,
            route,
            Some(route[0]),
            false,
            false,
            &track,
        );
        assert_eq!(out_pb, AutoDriveSyncOutcome::ReissuedPostBoard);
        assert!(track.lock().unwrap().post_board_confirmed);
        // Must NOT spam post-boarding re-issue again.
        let out_pb2 = sync_veh_auto_drive(
            &mock,
            ped,
            Some(veh),
            AutoDriveKind::FixedRoute,
            25.0,
            route,
            Some(route[0]),
            false,
            false,
            &track,
        );
        assert_eq!(out_pb2, AutoDriveSyncOutcome::NoChange);

        // Advance smoothly around all 4 legs (WP1 -> WP2 -> WP3 -> WP0) -> completes Lap 1!
        for &(pos, expect_next, expect_lap) in &[
            (route[1], 2usize, false),
            (route[2], 3usize, false),
            (route[3], 0usize, false),
            (route[0], 1usize, true),
        ] {
            let res = sync_veh_auto_drive(
                &mock,
                ped,
                Some(veh),
                AutoDriveKind::FixedRoute,
                25.0,
                route,
                Some(pos),
                false,
                false,
                &track,
            );
            match res {
                AutoDriveSyncOutcome::AdvancedWaypoint { wp, total, lap_completed } => {
                    assert_eq!(wp, expect_next);
                    assert_eq!(total, 4);
                    if expect_lap {
                        assert_eq!(lap_completed.map(|(l, _)| l), Some(1));
                    } else {
                        assert!(lap_completed.is_none());
                    }
                }
                other => panic!("expected AdvancedWaypoint, got {other:?}"),
            }
        }
        assert_eq!(track.lock().unwrap().route_laps, 1);

        // Two consecutive 30s stalls at the same waypoint -> skips blocked waypoint cleanly.
        let stuck_pos = WorldPos { x: -2520.0, y: -6060.0, z: 3.0 };
        for expect_skip in [None, Some((2usize, 4usize))] {
            {
                let mut tr = track.lock().unwrap();
                let old = Instant::now().checked_sub(Duration::from_secs(35)).unwrap();
                tr.stall_anchor = Some((stuck_pos, old));
                tr.last_reissue = Some(old);
            }
            let res = sync_veh_auto_drive(
                &mock,
                ped,
                Some(veh),
                AutoDriveKind::FixedRoute,
                25.0,
                route,
                Some(stuck_pos),
                false,
                false,
                &track,
            );
            assert_eq!(res, AutoDriveSyncOutcome::ReissuedStall { skipped_wp: expect_skip });
        }

        // Verify F6 Tab 2 renders live FixedRoute WP/lap readout within 28 lines.
        let mut t = Trainer::new_headless();
        t.switch_tab(TrainerTab::EconomyCombat);
        t.set_auto_drive_idx(AUTO_DRIVE_BENCH_IDX);
        t.native_snap.lock().unwrap().in_vehicle = true;
        {
            let mut tr = t.auto_drive_track.lock().unwrap();
            tr.route_wp = 2;
            tr.route_len = 4;
            tr.route_laps = 1;
        }
        let lines = t.lines();
        assert_eq!(lines.len(), LINES as usize);
        assert!(lines.iter().any(|l| l.contains("性能环线") && l.contains("环线WP3/4 圈1")));
        assert!(lines.iter().any(|l| l.contains("[召唤座驾]")));
    }

    #[test]
    fn protagonist_vehicle_summon_and_auto_board_verified() {
        struct SummonMock {
            in_veh: Mutex<Option<[u64; 2]>>,
            personal_veh: Mutex<Option<[u64; 2]>>,
            calls: Mutex<Vec<(u64, Vec<u64>)>>,
        }
        impl NativeInvoker for SummonMock {
            fn has_native(&self, _: u64) -> bool {
                true
            }
            fn invoke(&self, hash: u64, args: &[u64], ret: &mut [u64; 4]) -> bool {
                self.calls.lock().unwrap().push((hash, args.to_vec()));
                match hash {
                    native_hash::PLAYER_PED_ID => {
                        ret[0] = 0x101;
                        ret[1] = 0x202;
                        true
                    }
                    native_hash::GET_VEHICLE_PED_IS_USING => {
                        if args.get(2) == Some(&0)
                            && let Some(v) = *self.in_veh.lock().unwrap()
                        {
                            ret[0] = v[0];
                            ret[1] = v[1];
                        }
                        true
                    }
                    native_hash::GET_LAST_DRIVEN_VEHICLE => {
                        if let Some(v) = *self.personal_veh.lock().unwrap() {
                            ret[0] = v[0];
                            ret[1] = v[1];
                        }
                        true
                    }
                    native_hash::SET_PED_INTO_VEHICLE => {
                        *self.in_veh.lock().unwrap() = Some([args[2], args[3]]);
                        true
                    }
                    _ => true,
                }
            }
        }

        let personal = [0xCAFE_0001, 0xCAFE_0002];
        let mock = SummonMock {
            in_veh: Mutex::new(None),
            personal_veh: Mutex::new(Some(personal)),
            calls: Mutex::new(Vec::new()),
        };
        let snap = Arc::new(Mutex::new(NativeSnapshot::default()));
        let door_track = Arc::new(Mutex::new(DoorLockTrack::default()));
        let ad_track = Arc::new(Mutex::new(AutoDriveTrack {
            auto_summon_pending: true,
            ..Default::default()
        }));

        // Standing on motel balcony (>500m from WP0): FixedRoute auto-summon resolves personal vehicle
        // (`flags=0x401`), seats driver (`SET_PED_INTO_VEHICLE(..., -1)`), moves car+driver onto WP0
        // (`SET_ENTITY_COORDS_NO_OFFSET` + `SET_VEHICLE_ON_GROUND_PROPERLY`), and engages FixedRoute!
        let motel_pos = WorldPos { x: -2352.7, y: -5522.4, z: 7.0 };
        let mt_track = Arc::new(Mutex::new(VehMaxTuneTrack::default()));
        let hr_track = Arc::new(Mutex::new(HealthRegenTrack::default()));
        let cfg = PeriodicNativeConfig {
            need_snapshot: false,
            need_veh_telemetry: false,
            need_skills_telemetry: false,
            selected_attr_idx: ATTR_IDX_MUSCLE,
            inf_ammo_clip: false,
            auto_refill_ammo: false,
            veh_god: true,
            veh_lights: true,
            veh_seatbelt: true,
            veh_door_lock: true,
            veh_inf_fuel: true,
            veh_max_tune: false,
            veh_phys_base: None,
            veh_power_mult: 1.0,
            veh_auto_drive_kind: AutoDriveKind::FixedRoute,
            veh_auto_drive_mps: 25.0,
            veh_find_base: None,
            live_pos: Some(motel_pos),
            skill_accuracy: false,
            skill_stamina_drain: false,
            skill_inf_breath: false,
            skill_health_regen: false,
            god_mode: false,
            health_base: None,
            health_regen_cap_verified: false,
            skill_focus: false,
            vitals_lock: true,
        };
        run_periodic_native_tick(&mock, cfg, &snap, &door_track, &ad_track, &mt_track, &hr_track);

        let tr = ad_track.lock().unwrap();
        assert!(!tr.auto_summon_pending);
        assert_eq!(tr.remembered_veh, Some(personal));
        assert_eq!(tr.active_veh, Some(personal));
        drop(tr);

        let calls = mock.calls.lock().unwrap();
        let idx_seat = calls
            .iter()
            .position(|(h, a)| {
                *h == native_hash::SET_PED_INTO_VEHICLE
                    && a.as_slice() == [0x101, 0x202, personal[0], personal[1], native_hash::SEAT_DRIVER]
            })
            .expect("SET_PED_INTO_VEHICLE(-1) called");
        let [wp0_xy, wp0_z] = pack_vec3_slots(BENCH_ROUTE_DEFAULT[0]);
        let idx_move = calls
            .iter()
            .position(|(h, a)| {
                *h == native_hash::SET_ENTITY_COORDS_NO_OFFSET
                    && a[0] == personal[0]
                    && a[1] == personal[1]
                    && a[2] == wp0_xy
                    && a[3] == wp0_z
            })
            .expect("SET_ENTITY_COORDS_NO_OFFSET(WP0) called");
        let idx_ground = calls
            .iter()
            .position(|(h, a)| {
                *h == native_hash::SET_VEHICLE_ON_GROUND_PROPERLY
                    && a.as_slice() == [personal[0], personal[1], 1, 0, 0]
            })
            .expect("SET_VEHICLE_ON_GROUND_PROPERLY called");
        let idx_drive = calls
            .iter()
            .position(|(h, _)| *h == native_hash::TASK_VEHICLE_DRIVE_TO_COORD_LONGRANGE)
            .expect("TASK_VEHICLE_DRIVE_TO_COORD_LONGRANGE engaged");
        // Safe offset summon order: move car to offset/WP0 -> ground -> seat driver -> engage drive!
        assert!(idx_move < idx_ground && idx_ground < idx_seat && idx_seat < idx_drive);

        // Verify `compute_summon_dest` ALWAYS keeps >= 4.0m horizontal clearance from standing ped
        // (both for default side-summon and when `dest_override` is right on top of the ped).
        let near = WorldPos { x: -2480.97, y: -6128.47, z: 2.73 };
        let side = compute_summon_dest(Some(near), None).unwrap();
        assert!((side.x - near.x).hypot(side.y - near.y) >= SUMMON_MIN_CLEARANCE);
        assert!((side.z - near.z).abs() < 0.01);
        let overlap = compute_summon_dest(Some(near), Some(near)).unwrap();
        assert!((overlap.x - near.x).hypot(overlap.y - near.y) >= SUMMON_MIN_CLEARANCE);

        // Regression test: dropping an unexecuted closure owning `ClearFlag` MUST reset the flag
        // (prevents loading-screen queue eviction from permanently deadlocking `native_poll_inflight`).
        let inflight = Arc::new(AtomicBool::new(true));
        let guard = ClearFlag(Arc::clone(&inflight));
        let task: Box<dyn FnOnce() + Send> = Box::new(move || {
            let _g = guard;
        });
        assert!(inflight.load(Ordering::Acquire));
        drop(task);
        assert!(!inflight.load(Ordering::Acquire));
    }

    /// 25. Pixel-level verification of the F10-matched modern dark palette, left cyan accent
    ///     bar, active tab pill, 8-bit antialiased Chinese rendering, and exact encoding across
    ///     HDR10 PQ `R10G10B10A2`, HDR `R16G16B16A16_FLOAT`, SDR `R8G8B8A8`, and `B8G8R8A8`.
    #[test]
    fn modern_dark_palette_and_antialiased_hdr_sdr_encoding_verified() {
        let mut t = Trainer::new_headless();
        t.tab = TrainerTab::Skills;
        let rows = t.rows();
        t.at = rows.iter().position(|&r| r == Row::CrimeProfileJason).expect("jason row");
        t.set_note("犯罪侧写已更新: 杰森 -> 专业 (+90)");
        let lines = t.lines();
        assert_eq!(lines.len(), LINES as usize);
        assert!(lines.iter().any(|l| l.contains("杰森 · 犯罪侧写")));
        assert!(lines.iter().any(|l| l.contains("露西娅 · 犯罪侧写")));
        assert!(lines.iter().any(|l| l.contains("专业(+90) / 老练(-25) / 暴力(-60) / 疯狂(-90)")));

        // Find the line index of the selected Jason Criminal Profile row (`> 杰森 ...`).
        let sel_li = lines
            .iter()
            .position(|l| l.starts_with("> 杰森"))
            .expect("selected jason row");

        for &(fmt, hdr, pw, scale) in &[
            (DXGI_FORMAT_R8G8B8A8_UNORM, false, 200.0, 1u32),
            (DXGI_FORMAT_B8G8R8A8_UNORM, false, 200.0, 2u32),
            (DXGI_FORMAT_R10G10B10A2_UNORM, true, 180.0, 2u32),
            (DXGI_FORMAT_R16G16B16A16_FLOAT, true, 240.0, 1u32),
        ] {
            let enc = PixelEncoder::for_format(fmt, hdr, pw).expect("supported format");
            let bpp = enc.pixel_bytes();
            let (bw, bh) = box_size(scale);
            let pitch = (bw * bpp as u32).next_multiple_of(256) as usize;
            let pic = painted(&lines, scale, &enc, pitch);
            assert_eq!(pic.len(), pitch * bh as usize);

            let px_at = |x: u32, y: u32| -> &[u8] {
                let off = y as usize * pitch + x as usize * bpp;
                &pic[off..off + bpp]
            };

            // 1) Crisp outer border matches PAL_BORDER (never 0xFFFFFFFF in HDR10 PQ).
            assert_eq!(px_at(0, 0), enc.encode_vec(PAL_BORDER).as_slice());
            if fmt == DXGI_FORMAT_R10G10B10A2_UNORM && hdr {
                assert_ne!(px_at(0, 0), &[0xFF; 4]);
            }

            // 2) Elevated top header band uses PAL_HEADER_BG.
            assert_eq!(px_at(scale, scale), enc.encode_vec(PAL_HEADER_BG).as_slice());

            // 3) Selected row has left cyan accent bar (`PAL_SEL_ACCENT`) and deep blue highlight (`PAL_SEL_BG`).
            let sel_y = RIM * scale + sel_li as u32 * LINE_H * scale + 2 * scale;
            let band_x0 = (RIM * scale).saturating_sub(4 * scale).max(scale);
            assert_eq!(px_at(band_x0, sel_y), enc.encode_vec(PAL_SEL_ACCENT).as_slice());
            // Far right end of the selected row band (past text) stays clean PAL_SEL_BG.
            let band_x_right = bw - RIM * scale;
            assert_eq!(px_at(band_x_right, sel_y), enc.encode_vec(PAL_SEL_BG).as_slice());

            // 4) Non-zero glyph pixels are rendered inside the selected Chinese text band.
            let sel_bg_enc = enc.encode_vec(PAL_SEL_BG);
            let mut lit_pixels = 0usize;
            for dy in 0..(LINE_H * scale) {
                let y = RIM * scale + sel_li as u32 * LINE_H * scale + dy;
                for x in (RIM * scale + 2 * HALF_W * scale)..(RIM * scale + 24 * HALF_W * scale) {
                    if px_at(x, y) != sel_bg_enc.as_slice() {
                        lit_pixels += 1;
                    }
                }
            }
            assert!(
                lit_pixels > 40 * (scale * scale) as usize,
                "expected crisp Chinese glyph coverage on selected row (fmt={fmt:?}, scale={scale}), got {lit_pixels}"
            );

            // 5) HDR10 PQ pixel luminance must strictly stay <= paper_white white (never 10,000 nits).
            if fmt == DXGI_FORMAT_R10G10B10A2_UNORM && hdr {
                let max_pw_word = crate::hdr::pq_word([255, 255, 255], pw);
                let max_r = max_pw_word & 0x3FF;
                let max_g = (max_pw_word >> 10) & 0x3FF;
                let max_b = (max_pw_word >> 20) & 0x3FF;
                for y in (0..bh).step_by(7) {
                    for x in (0..bw).step_by(7) {
                        let w = u32::from_le_bytes(px_at(x, y).try_into().unwrap());
                        assert!((w & 0x3FF) <= max_r);
                        assert!(((w >> 10) & 0x3FF) <= max_g);
                        assert!(((w >> 20) & 0x3FF) <= max_b);
                    }
                }
            }
        }
    }

    /// 28. Smooth combat health regeneration (`heal_meter_by_delta`) + `skill_accuracy` default ON
    ///     + `SET_PLAYER_HEALTH_RECHARGE_MAX_PERCENT` native dispatch.
    #[test]
    fn smooth_health_regen_and_default_accuracy_verified() {
        // Default `skill_accuracy == true` so periodic hold auto-applies once bridge is ready.
        let t = Trainer::new_headless();
        assert!(t.skill_accuracy);
        assert!(t.build_periodic_native_config().has_active_holds());

        // Build a synthetic 2-segment HealthMeter (2 x 100 = 200 HP) currently damaged to 40 + 0 = 40 HP.
        let mut segs = vec![0u8; 2 * 0x44];
        let write_seg = |buf: &mut [u8], idx: usize, cur: f32, full: f32, key: u32| {
            let base = idx * 0x44;
            buf[base + 0x04..base + 0x08]
                .copy_from_slice(&encode_meter_current(cur, key).to_le_bytes());
            buf[base + 0x08..base + 0x0c].copy_from_slice(&key.to_le_bytes());
            buf[base + 0x0c..base + 0x10]
                .copy_from_slice(&encode_meter_base_max(full, key).to_le_bytes());
            buf[base + 0x10..base + 0x14].copy_from_slice(&key.to_le_bytes());
            buf[base + 0x14..base + 0x18]
                .copy_from_slice(&encode_meter_cap(full, key).to_le_bytes());
            buf[base + 0x18..base + 0x1c].copy_from_slice(&key.to_le_bytes());
            buf[base + 0x1c..base + 0x20]
                .copy_from_slice(&encode_meter_mult(1.0, key).to_le_bytes());
            buf[base + 0x20..base + 0x24].copy_from_slice(&key.to_le_bytes());
            buf[base + 0x3c] = 0; // active segment
        };
        write_seg(&mut segs, 0, 40.0, 100.0, 0x1122_3344);
        write_seg(&mut segs, 1, 0.0, 100.0, 0x5566_7788);

        let mut meter = vec![0u8; 0x48];
        meter[0x04..0x08].copy_from_slice(&2u32.to_le_bytes());
        meter[0x08..0x10].copy_from_slice(&(segs.as_ptr() as u64).to_le_bytes());
        meter[0x40..0x44].copy_from_slice(&40.0_f32.to_le_bytes());
        let meter_addr = meter.as_ptr() as usize;

        // Heal +80 HP -> seg0 fills to 100, seg1 rises to 20 (total 120/200).
        let (c1, f1) = heal_meter_by_delta(meter_addr, 80.0).expect("heal 1");
        assert!((c1 - 120.0).abs() < 1e-3 && (f1 - 200.0).abs() < 1e-3);
        let (r1, rf1) = read_meter_totals(meter_addr).expect("readback 1");
        assert!((r1 - 120.0).abs() < 1e-3 && (rf1 - 200.0).abs() < 1e-3);

        // Heal +500 HP -> clamps cleanly to 200/200 without overflow.
        let (c2, f2) = heal_meter_by_delta(meter_addr, 500.0).expect("heal 2");
        assert!((c2 - 200.0).abs() < 1e-3 && (f2 - 200.0).abs() < 1e-3);

        // Dead ped guard: cur = 0.0 must NEVER be resurrected!
        write_seg(&mut segs, 0, 0.0, 100.0, 0x1122_3344);
        write_seg(&mut segs, 1, 0.0, 100.0, 0x5566_7788);
        let (c_dead, _) = heal_meter_by_delta(meter_addr, 50.0).expect("dead guard");
        assert_eq!(c_dead, 0.0);
        assert_eq!(read_meter_totals(meter_addr).unwrap().0, 0.0);

        // Verify `SET_PLAYER_HEALTH_RECHARGE_MAX_PERCENT` uses `[ped[0], ped[1], f32_arg(1.0)]`
        // and multi-protagonist switch (ped A -> ped B) resets BOTH peds on OFF.
        struct RegenMock {
            cur_ped: Mutex<[u64; 2]>,
            calls: Mutex<Vec<(u64, Vec<u64>)>>,
            fail_cap_native: std::sync::atomic::AtomicBool,
        }
        impl NativeInvoker for RegenMock {
            fn has_native(&self, _: u64) -> bool {
                true
            }
            fn invoke(&self, hash: u64, args: &[u64], ret: &mut [u64; 4]) -> bool {
                self.calls.lock().unwrap().push((hash, args.to_vec()));
                if hash == native_hash::PLAYER_PED_ID {
                    let p = *self.cur_ped.lock().unwrap();
                    ret[0] = p[0];
                    ret[1] = p[1];
                }
                if hash == native_hash::SET_PLAYER_HEALTH_RECHARGE_MAX_PERCENT
                    && self.fail_cap_native.load(Ordering::Relaxed)
                {
                    return false;
                }
                true
            }
        }
        let ped_a = [0xAA, 0xBB];
        let ped_b = [0xCC, 0xDD];
        let mock = RegenMock {
            cur_ped: Mutex::new(ped_a),
            calls: Mutex::new(Vec::new()),
            fail_cap_native: std::sync::atomic::AtomicBool::new(false),
        };
        let snap = Arc::new(Mutex::new(NativeSnapshot::default()));
        let door_track = Arc::new(Mutex::new(DoorLockTrack::default()));
        let ad_track = Arc::new(Mutex::new(AutoDriveTrack::default()));
        let mt_track = Arc::new(Mutex::new(VehMaxTuneTrack::default()));
        let hr_track = Arc::new(Mutex::new(HealthRegenTrack::default()));
        let mut cfg = t.build_periodic_native_config();
        cfg.skill_health_regen = true;
        run_periodic_native_tick(&mock, cfg, &snap, &door_track, &ad_track, &mt_track, &hr_track);
        // Switch protagonist to ped_b while ON so BOTH ped_a and ped_b are recorded.
        *mock.cur_ped.lock().unwrap() = ped_b;
        run_periodic_native_tick(&mock, cfg, &snap, &door_track, &ad_track, &mt_track, &hr_track);
        {
            let calls = mock.calls.lock().unwrap();
            assert!(calls.iter().any(|(h, a)| {
                *h == native_hash::SET_PED_ACCURACY && a.as_slice() == [0xAA, 0xBB, 100]
            }));
            assert!(calls.iter().any(|(h, a)| {
                *h == native_hash::SET_PLAYER_HEALTH_RECHARGE_MULTIPLIER
                    && a.as_slice() == [0, f32_arg(10.0)]
            }));
            assert!(calls.iter().any(|(h, a)| {
                *h == native_hash::SET_PLAYER_HEALTH_RECHARGE_MAX_PERCENT
                    && a.as_slice() == [0xAA, 0xBB, f32_arg(1.0)]
            }));
            assert!(calls.iter().any(|(h, a)| {
                *h == native_hash::SET_PLAYER_HEALTH_RECHARGE_MAX_PERCENT
                    && a.as_slice() == [0xCC, 0xDD, f32_arg(1.0)]
            }));
        }
        // Verify stale queued ON config CANNOT cancel a newer OFF toggle (`toggle_gen > 0 && !enabled`),
        // AND when cap reset fails without cap AOB, `pending_reset` stays armed for retry.
        mock.calls.lock().unwrap().clear();
        mock.fail_cap_native.store(true, Ordering::Relaxed);
        {
            let mut htr = hr_track.lock().unwrap();
            htr.toggle_gen = 2;
            htr.enabled = false;
            htr.pending_reset = true;
        }
        // Pass stale `cfg.skill_health_regen = true`!
        cfg.skill_health_regen = true;
        run_periodic_native_tick(&mock, cfg, &snap, &door_track, &ad_track, &mt_track, &hr_track);
        assert!(
            hr_track.lock().unwrap().pending_reset,
            "cap native failure must keep pending_reset armed"
        );
        assert!(
            !mock.calls.lock().unwrap().iter().any(|(h, a)| {
                *h == native_hash::SET_PLAYER_HEALTH_RECHARGE_MULTIPLIER
                    && a.as_slice() == [0, f32_arg(10.0)]
            }),
            "stale queued ON tick must never re-write 10.0x after OFF"
        );

        // Once cap native succeeds, BOTH ped_a AND ped_b restore `-1.0` and pending_reset clears!
        mock.calls.lock().unwrap().clear();
        mock.fail_cap_native.store(false, Ordering::Relaxed);
        cfg.skill_health_regen = false;
        run_periodic_native_tick(&mock, cfg, &snap, &door_track, &ad_track, &mt_track, &hr_track);
        assert!(!hr_track.lock().unwrap().pending_reset);
        assert!(hr_track.lock().unwrap().affected_peds.is_empty());
        {
            let calls = mock.calls.lock().unwrap();
            assert!(calls.iter().any(|(h, a)| {
                *h == native_hash::SET_PLAYER_HEALTH_RECHARGE_MULTIPLIER
                    && a.as_slice() == [0, f32_arg(1.0)]
            }));
            assert!(calls.iter().any(|(h, a)| {
                *h == native_hash::SET_PLAYER_HEALTH_RECHARGE_MAX_PERCENT
                    && a.as_slice() == [0xAA, 0xBB, f32_arg(-1.0)]
            }));
            assert!(calls.iter().any(|(h, a)| {
                *h == native_hash::SET_PLAYER_HEALTH_RECHARGE_MAX_PERCENT
                    && a.as_slice() == [0xCC, 0xDD, f32_arg(-1.0)]
            }));
        }
    }

    /// 29. Temporary positive-only road-planted vehicle tuning (`sync_veh_max_tune` &
    ///     `sync_veh_max_tune_with_resolver`): driver-seat authority, passenger exclusion,
    ///     immediate exit restore, field-only raw ECS `f0/f4/TopSpeed/m_fGravity` (zero `f1/f2`
    ///     drift), scripted zero-gravity yield, ground type `8` vs non-ground `9`, split restore
    ///     failure + reboard, delayed restore after `VehPower` reset, and glyph/layout bounds.
    #[test]
    fn veh_max_tune_temporary_boost_and_restore_lifecycle() {
        struct TuneMock {
            cur_veh: Mutex<Option<[u64; 2]>>,
            cur_driver: Mutex<Option<[u64; 2]>>,
            calls: Mutex<Vec<(u64, Vec<u64>)>>,
            fail_power_restore: std::sync::atomic::AtomicBool,
            fail_driver_probe: std::sync::atomic::AtomicBool,
        }
        impl NativeInvoker for TuneMock {
            fn has_native(&self, _: u64) -> bool {
                true
            }
            fn invoke(&self, hash: u64, args: &[u64], ret: &mut [u64; 4]) -> bool {
                self.calls.lock().unwrap().push((hash, args.to_vec()));
                match hash {
                    native_hash::PLAYER_PED_ID => {
                        ret[0] = 0x10;
                        ret[1] = 0x20;
                        true
                    }
                    native_hash::GET_VEHICLE_PED_IS_USING => {
                        if let Some(v) = *self.cur_veh.lock().unwrap() {
                            ret[0] = v[0];
                            ret[1] = v[1];
                        }
                        true
                    }
                    native_hash::GET_DRIVER_OF_VEHICLE => {
                        if self.fail_driver_probe.load(Ordering::Relaxed) {
                            return false;
                        }
                        if let Some(d) = *self.cur_driver.lock().unwrap() {
                            ret[0] = d[0];
                            ret[1] = d[1];
                        }
                        true
                    }
                    native_hash::SET_VEHICLE_CHEAT_POWER_INCREASE
                        if self.fail_power_restore.load(Ordering::Relaxed)
                            && (args.get(2) == Some(&f32_arg(0.0))
                                || args.get(2) == Some(&f32_arg(4.0))) =>
                    {
                        false
                    }
                    _ => true,
                }
            }
        }

        // 0) Centralized multiplier-to-additive-`f0` conversion (`1.0 + f0` in engine).
        assert_eq!(veh_power_mult_to_cheat_f0(1.0), 0.0);
        assert!((veh_power_mult_to_cheat_f0(0.5) - (-0.5)).abs() < 1e-4);
        assert!((veh_power_mult_to_cheat_f0(2.0) - 1.0).abs() < 1e-4);
        assert!((veh_power_mult_to_cheat_f0(5.0) - 4.0).abs() < 1e-4);
        assert!((veh_power_mult_to_cheat_f0(10.0) - 9.0).abs() < 1e-4);

        let ped = [0x10, 0x20];
        let npc_ped = [0x99, 0x99];
        let veh_a = [0xA1, 0xA2];
        let veh_b = [0xB1, 0xB2];
        let veh_c = [0xC1, 0xC2];
        let mock = TuneMock {
            cur_veh: Mutex::new(None),
            cur_driver: Mutex::new(None),
            calls: Mutex::new(Vec::new()),
            fail_power_restore: std::sync::atomic::AtomicBool::new(false),
            fail_driver_probe: std::sync::atomic::AtomicBool::new(false),
        };
        let snap = Arc::new(Mutex::new(NativeSnapshot::default()));
        let door_track = Arc::new(Mutex::new(DoorLockTrack::default()));
        let ad_track = Arc::new(Mutex::new(AutoDriveTrack::default()));
        let mt_track = Arc::new(Mutex::new(VehMaxTuneTrack::default()));
        let hr_track = Arc::new(Mutex::new(HealthRegenTrack::default()));
        let mut t = Trainer::new_headless();
        t.veh_max_tune = true;
        let mut cfg = t.build_periodic_native_config();
        assert!(cfg.has_active_holds());

        // 1) On foot & as passenger in NPC car: NEVER boosts anything!
        run_periodic_native_tick(&mock, cfg, &snap, &door_track, &ad_track, &mt_track, &hr_track);
        assert_eq!(mt_track.lock().unwrap().tuned_veh, None);
        *mock.cur_veh.lock().unwrap() = Some(veh_a);
        *mock.cur_driver.lock().unwrap() = Some(npc_ped);
        mock.calls.lock().unwrap().clear();
        run_periodic_native_tick(&mock, cfg, &snap, &door_track, &ad_track, &mt_track, &hr_track);
        assert_eq!(mt_track.lock().unwrap().tuned_veh, None);
        assert!(
            !mock
                .calls
                .lock()
                .unwrap()
                .iter()
                .any(|(h, _)| *h == native_hash::MODIFY_VEHICLE_TOP_SPEED
                    || *h == native_hash::SET_VEHICLE_CHEAT_POWER_INCREASE)
        );

        // 2) Drive veh_a with stock `veh_power_mult=1.0`: sets +45% top speed and 0.85 power.
        mock.calls.lock().unwrap().clear();
        *mock.cur_driver.lock().unwrap() = Some(ped);
        run_periodic_native_tick(&mock, cfg, &snap, &door_track, &ad_track, &mt_track, &hr_track);
        assert_eq!(mt_track.lock().unwrap().tuned_veh, Some(veh_a));
        {
            let calls = mock.calls.lock().unwrap();
            assert!(calls.iter().any(|(h, a)| {
                *h == native_hash::MODIFY_VEHICLE_TOP_SPEED
                    && a.as_slice() == [veh_a[0], veh_a[1], f32_arg(VEH_MAX_TUNE_TOP_SPEED)]
            }));
            assert!(calls.iter().any(|(h, a)| {
                *h == native_hash::SET_VEHICLE_CHEAT_POWER_INCREASE
                    && a.as_slice() == [veh_a[0], veh_a[1], f32_arg(VEH_MAX_TUNE_POWER)]
            }));
            assert!(calls.iter().any(|(h, a)| {
                *h == native_hash::SET_VEHICLE_FIXED && a.as_slice() == [veh_a[0], veh_a[1]]
            }));
        }

        // 3) Transient bridge failure on driver probe must NOT falsely restore veh_a.
        mock.calls.lock().unwrap().clear();
        mock.fail_driver_probe.store(true, Ordering::Relaxed);
        run_periodic_native_tick(&mock, cfg, &snap, &door_track, &ad_track, &mt_track, &hr_track);
        assert_eq!(mt_track.lock().unwrap().tuned_veh, Some(veh_a));
        mock.fail_driver_probe.store(false, Ordering::Relaxed);

        // 4) Switch to veh_b with user `veh_power_mult=5.0` (f0 = 4.0) & global god/fuel ON:
        //    departing veh_a ALWAYS restores pure stock 0.0 AND clears tyres/strong/fuel!
        mock.calls.lock().unwrap().clear();
        cfg.veh_power_mult = 5.0;
        cfg.veh_god = true;
        cfg.veh_inf_fuel = true;
        *mock.cur_veh.lock().unwrap() = Some(veh_b);
        *mock.cur_driver.lock().unwrap() = Some(ped);
        run_periodic_native_tick(&mock, cfg, &snap, &door_track, &ad_track, &mt_track, &hr_track);
        assert_eq!(mt_track.lock().unwrap().tuned_veh, Some(veh_b));
        {
            let calls = mock.calls.lock().unwrap();
            assert!(calls.iter().any(|(h, a)| {
                *h == native_hash::MODIFY_VEHICLE_TOP_SPEED
                    && a.as_slice() == [veh_a[0], veh_a[1], f32_arg(0.0)]
            }));
            assert!(calls.iter().any(|(h, a)| {
                *h == native_hash::SET_VEHICLE_CHEAT_POWER_INCREASE
                    && a.as_slice() == [veh_a[0], veh_a[1], f32_arg(0.0)]
            }));
            assert!(calls.iter().any(|(h, a)| {
                *h == native_hash::SET_VEHICLE_TYRES_CAN_BURST
                    && a.as_slice() == [veh_a[0], veh_a[1], 1]
            }));
            assert!(calls.iter().any(|(h, a)| {
                *h == native_hash::SET_VEHICLE_STRONG && a.as_slice() == [veh_a[0], veh_a[1], 0]
            }));
            assert!(calls.iter().any(|(h, a)| {
                *h == native_hash::SET_VEHICLE_MIN_FUEL_FRACTION
                    && a.as_slice() == [veh_a[0], veh_a[1], f32_arg(0.0)]
            }));
            assert!(calls.iter().any(|(h, a)| {
                *h == native_hash::SET_VEHICLE_CHEAT_POWER_INCREASE
                    && a.as_slice() == [veh_b[0], veh_b[1], f32_arg(4.0)]
            }));
        }

        // 5) Toggle OFF while driving veh_b with `veh_power_mult=5.0` and transient power-restore
        //    failure; THEN player resets `veh_power_mult=1.0` before retry -> retry must write
        //    LIVE stock `0.0` (NOT stale `4.0`) and NOT replay already-restored `MODIFY_VEHICLE_TOP_SPEED`!
        mock.calls.lock().unwrap().clear();
        mock.fail_power_restore.store(true, Ordering::Relaxed);
        cfg.veh_god = false;
        cfg.veh_inf_fuel = false;
        cfg.veh_max_tune = false;
        run_periodic_native_tick(&mock, cfg, &snap, &door_track, &ad_track, &mt_track, &hr_track);
        assert_eq!(mt_track.lock().unwrap().tuned_veh, None);
        assert_eq!(mt_track.lock().unwrap().pending_restores.len(), 1);
        assert!(!mt_track.lock().unwrap().pending_restores[0].fields.native_top_speed_dirty);
        assert!(mt_track.lock().unwrap().pending_restores[0].fields.native_power_dirty);

        mock.calls.lock().unwrap().clear();
        mock.fail_power_restore.store(false, Ordering::Relaxed);
        cfg.veh_power_mult = 1.0; // player reset VehPower to stock before retry!
        run_periodic_native_tick(&mock, cfg, &snap, &door_track, &ad_track, &mt_track, &hr_track);
        assert!(!mt_track.lock().unwrap().has_work());
        {
            let calls = mock.calls.lock().unwrap();
            assert!(
                !calls.iter().any(|(h, _)| *h == native_hash::MODIFY_VEHICLE_TOP_SPEED),
                "already-restored top speed must NOT be replayed on retry"
            );
            assert!(calls.iter().any(|(h, a)| {
                *h == native_hash::SET_VEHICLE_CHEAT_POWER_INCREASE
                    && a.as_slice() == [veh_b[0], veh_b[1], f32_arg(0.0)]
            }));
        }

        // 6) FULL RAW-ECS LIFECYCLE TEST via `sync_veh_max_tune_with_resolver`:
        //    - veh_a (type 8 bike, preset flags 0x04|0x10, pre-existing top_speed=12.0, f0=0.25,
        //      f1=0.33, f2=0.50, f3=0.75, f4=0.0, gravity=9.8):
        //      proves ZERO `SET_VEHICLE_CHEAT_POWER_INCREASE` calls, ZERO `f1/f2/f3` corruption,
        //      direct `f0/f4/TopSpeed/m_fGravity` boost, immediate restore on confirmed exit!
        //    - scripted zero-gravity takeover mid-drive -> trainer yields and NEVER clobbers `0.0`!
        //    - split restore failure (`base_comp=None` while `phys_comp=Some`) + reboard pending car!
        //    - veh_c (type 9 non-ground boat/aircraft) -> skips BOTH `f4` grip and `m_fGravity`!
        let g_car = compute_planted_gravity(9.8).expect("stock car gravity");
        assert!((g_car - 14.21).abs() < 0.01, "got {g_car}");
        let g_sport = compute_planted_gravity(11.76).expect("sport car gravity");
        assert!((g_sport - VEH_MAX_TUNE_GRAVITY_MAX).abs() < 0.001, "got {g_sport}");
        assert_eq!(compute_planted_gravity(0.0), None);
        assert_eq!(compute_planted_gravity(20.0), None);
        assert_eq!(compute_planted_gravity(f32::NAN), None);

        let mut base_a = [0u8; 0x480];
        base_a[VEH_BASE_GRAVITY_OFF..VEH_BASE_GRAVITY_OFF + 4]
            .copy_from_slice(&9.8_f32.to_le_bytes());
        base_a[VEH_BASE_TOP_SPEED_OFF..VEH_BASE_TOP_SPEED_OFF + 4]
            .copy_from_slice(&12.0_f32.to_le_bytes());
        let mut phys_a = [0u8; 0x100];
        phys_a[0xb0..0xb4].copy_from_slice(&0x14u32.to_le_bytes()); // preset flags 0x04 | 0x10!
        phys_a[VEH_PHYS_POWER_F0_OFF..VEH_PHYS_POWER_F0_OFF + 4]
            .copy_from_slice(&0.25_f32.to_le_bytes());
        phys_a[0xbc..0xc0].copy_from_slice(&0.33_f32.to_le_bytes());
        phys_a[0xc0..0xc4].copy_from_slice(&0.50_f32.to_le_bytes());
        phys_a[0xc4..0xc8].copy_from_slice(&0.75_f32.to_le_bytes());
        phys_a[VEH_PHYS_GRIP_F4_OFF..VEH_PHYS_GRIP_F4_OFF + 4]
            .copy_from_slice(&0.0_f32.to_le_bytes());

        let mut base_c = [0u8; 0x480];
        base_c[VEH_BASE_GRAVITY_OFF..VEH_BASE_GRAVITY_OFF + 4]
            .copy_from_slice(&9.8_f32.to_le_bytes());
        let mut phys_c = [0u8; 0x100];

        let base_a_ptr = base_a.as_mut_ptr() as usize;
        let phys_a_ptr = phys_a.as_mut_ptr() as usize;
        let base_c_ptr = base_c.as_mut_ptr() as usize;
        let phys_c_ptr = phys_c.as_mut_ptr() as usize;
        let drop_base_a = std::sync::atomic::AtomicBool::new(false);
        let drop_phys_a = std::sync::atomic::AtomicBool::new(false);
        let fail_dirty = std::sync::atomic::AtomicBool::new(false);
        let mut ecs_resolver = |v: [u64; 2]| -> VehHandleLookup {
            if v == veh_a {
                let bc = (!drop_base_a.load(Ordering::Relaxed)).then_some(base_a_ptr);
                let pc = (!drop_phys_a.load(Ordering::Relaxed)).then_some(phys_a_ptr);
                if bc.is_none() && pc.is_none() {
                    VehHandleLookup::Unavailable
                } else {
                    VehHandleLookup::Live { veh_type: 8, base_comp: bc, phys_comp: pc }
                }
            } else if v == veh_c {
                VehHandleLookup::Live {
                    veh_type: 9,
                    base_comp: Some(base_c_ptr),
                    phys_comp: Some(phys_c_ptr),
                }
            } else {
                VehHandleLookup::Gone
            }
        };
        let mut ecs_dirty = |pc: usize| -> bool {
            if fail_dirty.load(Ordering::Relaxed) {
                false
            } else {
                mark_veh_phys_dirty(pc)
            }
        };

        let ecs_track = Arc::new(Mutex::new(VehMaxTuneTrack::default()));
        *mock.cur_veh.lock().unwrap() = Some(veh_a);
        *mock.cur_driver.lock().unwrap() = Some(ped);
        mock.calls.lock().unwrap().clear();

        // 6a) Transient resolver miss on phys_comp followed by recovery: MUST NEVER degrade to
        //     compounding `SET_VEHICLE_CHEAT_POWER_INCREASE` (`0x4a9e620`)!
        drop_phys_a.store(true, Ordering::Relaxed);
        let (_ok, eff_miss, _) = sync_veh_max_tune_with_hooks(
            &mock, ped, true, true, &mut ecs_resolver, &mut ecs_dirty, 1.0, false, false, false,
            &ecs_track,
        );
        assert!(eff_miss.top_speed && eff_miss.downforce && !eff_miss.power && !eff_miss.grip);
        assert!(
            !mock
                .calls
                .lock()
                .unwrap()
                .iter()
                .any(|(h, _)| *h == native_hash::SET_VEHICLE_CHEAT_POWER_INCREASE),
            "transient phys_comp miss MUST NOT fall back to 0x4a9e620"
        );
        assert!(!ecs_track.lock().unwrap().fields.native_power_dirty);

        // 6b) phys_comp recovers while dirty-byte write fails on first boost: float lands (0.85),
        //     baseline `0.25` is STILL recorded before mutation, and next tick clears dirty_pending!
        drop_phys_a.store(false, Ordering::Relaxed);
        fail_dirty.store(true, Ordering::Relaxed);
        let (_ok, eff_dirty_fail, _) = sync_veh_max_tune_with_hooks(
            &mock, ped, true, true, &mut ecs_resolver, &mut ecs_dirty, 1.0, false, false, false,
            &ecs_track,
        );
        assert!(!eff_dirty_fail.power && !eff_dirty_fail.grip);
        assert_eq!(read_veh_power_f0(phys_a_ptr), Some(VEH_MAX_TUNE_POWER));
        let p_slot = ecs_track.lock().unwrap().fields.raw_power_f0.expect("baseline recorded before write");
        assert!((p_slot.orig - 0.25).abs() < 0.001 && p_slot.dirty_pending && !p_slot.restored);

        fail_dirty.store(false, Ordering::Relaxed);
        let (_ok, eff_ok, _) = sync_veh_max_tune_with_hooks(
            &mock, ped, true, true, &mut ecs_resolver, &mut ecs_dirty, 1.0, false, false, false,
            &ecs_track,
        );
        assert_eq!(
            eff_ok,
            VehTuneActiveEffects { top_speed: true, power: true, grip: true, downforce: true }
        );
        assert!(
            !mock.calls.lock().unwrap().iter().any(|(h, _)| {
                *h == native_hash::SET_VEHICLE_CHEAT_POWER_INCREASE
                    || *h == native_hash::MODIFY_VEHICLE_TOP_SPEED
            }),
            "ECS-backed boost must NOT invoke 0x4a9e620 or MODIFY_VEHICLE_TOP_SPEED"
        );
        assert_eq!(read_veh_top_speed(base_a_ptr), Some(VEH_MAX_TUNE_TOP_SPEED));
        assert_eq!(read_veh_power_f0(phys_a_ptr), Some(VEH_MAX_TUNE_POWER));
        assert_eq!(read_veh_grip_f4(phys_a_ptr), Some(VEH_MAX_TUNE_TIRE_GRIP_F4));
        assert!((read_veh_gravity(base_a_ptr).unwrap() - g_car).abs() < 0.01);
        assert_eq!(phys_a[VEH_PHYS_PERF_DIRTY_OFF], 1);
        assert_eq!(f32::from_le_bytes(phys_a[0xbc..0xc0].try_into().unwrap()), 0.33);
        assert_eq!(f32::from_le_bytes(phys_a[0xc0..0xc4].try_into().unwrap()), 0.50);
        assert_eq!(f32::from_le_bytes(phys_a[0xc4..0xc8].try_into().unwrap()), 0.75);

        // 6c) Split restore failure + dirty-byte failure on restore (float 0.25 lands, dirty fails ->
        //     retry MUST finish dirty byte without mistaking restored 0.25 for an external overwrite!).
        drop_base_a.store(true, Ordering::Relaxed);
        fail_dirty.store(true, Ordering::Relaxed);
        phys_a[VEH_PHYS_PERF_DIRTY_OFF] = 0;
        *mock.cur_veh.lock().unwrap() = None;
        *mock.cur_driver.lock().unwrap() = None;
        let _ = sync_veh_max_tune_with_hooks(
            &mock, ped, true, true, &mut ecs_resolver, &mut ecs_dirty, 1.0, false, true, true,
            &ecs_track,
        );
        assert_eq!(ecs_track.lock().unwrap().tuned_veh, None);
        assert_eq!(ecs_track.lock().unwrap().pending_restores.len(), 1);
        assert_eq!(read_veh_power_f0(phys_a_ptr), Some(0.25));
        assert_eq!(read_veh_grip_f4(phys_a_ptr), Some(0.0));
        assert!(ecs_track.lock().unwrap().pending_restores[0].fields.raw_power_f0.unwrap().dirty_pending);

        // Next tick with dirty healthy & base_comp still missing finishes phys dirty notification!
        fail_dirty.store(false, Ordering::Relaxed);
        let _ = sync_veh_max_tune_with_hooks(
            &mock, ped, true, true, &mut ecs_resolver, &mut ecs_dirty, 1.0, false, true, true,
            &ecs_track,
        );
        assert_eq!(phys_a[VEH_PHYS_PERF_DIRTY_OFF], 1);
        assert!(!ecs_track.lock().unwrap().pending_restores[0].fields.raw_power_f0.unwrap().dirty_pending);

        // Reboard pending veh_a when base_comp returns: MUST keep original `orig_gravity = 9.8`!
        drop_base_a.store(false, Ordering::Relaxed);
        *mock.cur_veh.lock().unwrap() = Some(veh_a);
        *mock.cur_driver.lock().unwrap() = Some(ped);
        let (_ok, eff_reboard, _) = sync_veh_max_tune_with_hooks(
            &mock, ped, true, true, &mut ecs_resolver, &mut ecs_dirty, 1.0, false, false, false,
            &ecs_track,
        );
        assert!(eff_reboard.downforce && eff_reboard.grip);
        assert!((ecs_track.lock().unwrap().fields.raw_gravity.unwrap().orig - 9.8).abs() < 0.01);

        // Confirmed exit on foot restores every field back to exact pre-boost stock baselines.
        *mock.cur_veh.lock().unwrap() = None;
        *mock.cur_driver.lock().unwrap() = None;
        let _ = sync_veh_max_tune_with_hooks(
            &mock, ped, true, true, &mut ecs_resolver, &mut ecs_dirty, 1.0, false, true, true,
            &ecs_track,
        );
        assert!(!ecs_track.lock().unwrap().has_work());
        assert_eq!(read_veh_top_speed(base_a_ptr), Some(12.0));
        assert_eq!(read_veh_power_f0(phys_a_ptr), Some(0.25));
        assert_eq!(read_veh_grip_f4(phys_a_ptr), Some(0.0));
        assert_eq!(read_veh_gravity(base_a_ptr), Some(9.8));

        // 6d) Raw ECS `5.0X -> Max Tune ON -> reset 1.0X -> Max Tune OFF` sequence:
        //     Pre-existing f0 is 4.0 (from standalone 5.0X); user resets VehPower to 1.0X while
        //     Max Tune is active, then turns Max Tune OFF -> MUST write explicit 0.0 (NOT old 4.0)!
        //     Also prove Unknown driver probe on OFF defers without dropping handoff!
        assert!(write_veh_power_f0(phys_a_ptr, 4.0));
        *mock.cur_veh.lock().unwrap() = Some(veh_a);
        *mock.cur_driver.lock().unwrap() = Some(ped);
        let _ = sync_veh_max_tune_with_hooks(
            &mock, ped, true, true, &mut ecs_resolver, &mut ecs_dirty, 5.0, false, false, false,
            &ecs_track,
        );
        // User presses Enter on VehPower to reset to 1.0X (`power_user_touched = true`)!
        let _ = sync_veh_max_tune_with_hooks(
            &mock, ped, true, true, &mut ecs_resolver, &mut ecs_dirty, 1.0, true, false, false,
            &ecs_track,
        );
        assert_eq!(read_veh_power_f0(phys_a_ptr), Some(VEH_MAX_TUNE_POWER));
        // Toggle OFF during transient Unknown probe -> deferred with handoff intact!
        mock.fail_driver_probe.store(true, Ordering::Relaxed);
        let _ = sync_veh_max_tune_with_hooks(
            &mock, ped, false, true, &mut ecs_resolver, &mut ecs_dirty, 1.0, false, false, false,
            &ecs_track,
        );
        assert_eq!(ecs_track.lock().unwrap().pending_restores.len(), 1);
        assert!(ecs_track.lock().unwrap().pending_restores[0].handoff_to_live_prefs);
        // Probe recovers (still driving veh_a) -> writes explicit stock 0.0, NOT old 4.0!
        mock.fail_driver_probe.store(false, Ordering::Relaxed);
        let _ = sync_veh_max_tune_with_hooks(
            &mock, ped, false, true, &mut ecs_resolver, &mut ecs_dirty, 1.0, false, false, false,
            &ecs_track,
        );
        assert!(!ecs_track.lock().unwrap().has_work());
        assert_eq!(read_veh_power_f0(phys_a_ptr), Some(0.0));

        // 6e) Scripted zero-gravity takeover mid-drive + stronger pre-existing top speed (80.0):
        //     - `top_speed = 80.0` MUST NOT be downgraded to `45.0`!
        //     - scripted `m_fGravity = 0.0` yields cleanly and stays `0.0` on OFF!
        assert!(write_veh_top_speed(base_a_ptr, 80.0));
        let (_ok, eff_strong_base, _) = sync_veh_max_tune_with_hooks(
            &mock, ped, true, true, &mut ecs_resolver, &mut ecs_dirty, 1.0, false, false, false,
            &ecs_track,
        );
        assert!(!eff_strong_base.top_speed);
        assert_eq!(read_veh_top_speed(base_a_ptr), Some(80.0));
        assert!((read_veh_gravity(base_a_ptr).unwrap() - g_car).abs() < 0.01);
        assert!(write_veh_gravity(base_a_ptr, 0.0));
        let (_ok, eff_zero_g, _) = sync_veh_max_tune_with_hooks(
            &mock, ped, true, true, &mut ecs_resolver, &mut ecs_dirty, 1.0, false, false, false,
            &ecs_track,
        );
        assert!(!eff_zero_g.downforce);
        assert_eq!(read_veh_gravity(base_a_ptr), Some(0.0));
        let _ = sync_veh_max_tune_with_hooks(
            &mock, ped, false, true, &mut ecs_resolver, &mut ecs_dirty, 1.0, false, false, false,
            &ecs_track,
        );
        assert_eq!(read_veh_gravity(base_a_ptr), Some(0.0));
        assert_eq!(read_veh_top_speed(base_a_ptr), Some(80.0));

        // 6f) Non-ground vehicle (type 9 boat/aircraft): boosts top_speed & power ONLY, NEVER grip/gravity!
        *mock.cur_veh.lock().unwrap() = Some(veh_c);
        *mock.cur_driver.lock().unwrap() = Some(ped);
        let (_ok, eff_c, _) = sync_veh_max_tune_with_hooks(
            &mock, ped, true, true, &mut ecs_resolver, &mut ecs_dirty, 1.0, false, false, false,
            &ecs_track,
        );
        assert_eq!(
            eff_c,
            VehTuneActiveEffects { top_speed: true, power: true, grip: false, downforce: false }
        );
        assert_eq!(read_veh_grip_f4(phys_c_ptr), Some(0.0));
        assert_eq!(read_veh_gravity(base_c_ptr), Some(9.8));

        // 6g) Dual write-return + readback failure on `apply_owned_raw_f32`:
        //     - Case A (write actually landed despite returning `false` & readback `None`): baseline
        //       MUST be retained (`uncertain_alt = Some(0.85)`), and restore MUST revert to `0.25`!
        //     - Case B (write did NOT land): restore sees `0.25 == orig` and completes cleanly!
        {
            let mem = std::cell::Cell::new(0.25_f32);
            let reads = std::cell::Cell::new(0u32);
            let mut slot = None;
            let ok_apply = apply_owned_raw_f32::<_, _, fn(usize) -> bool, _>(
                &mut slot,
                Some(0x1000),
                |_| {
                    let n = reads.get();
                    reads.set(n + 1);
                    if n == 0 { Some(mem.get()) } else { None }
                },
                |_, v| {
                    mem.set(v); // write lands in memory!
                    false // yet write_fn reports false AND post-readback returns None!
                },
                None,
                VEH_MAX_TUNE_POWER,
                |orig| orig < VEH_MAX_TUNE_POWER,
            );
            assert!(!ok_apply);
            let f = slot.expect("baseline MUST be persisted before mutation");
            assert!((f.orig - 0.25).abs() < 0.001 && f.uncertain_alt == Some(VEH_MAX_TUNE_POWER));
            assert_eq!(mem.get(), VEH_MAX_TUNE_POWER);
            let ok_restore = restore_owned_raw_f32::<_, _, fn(usize) -> bool>(
                &mut slot,
                Some(0x1000),
                |_| Some(mem.get()),
                |_, v| {
                    mem.set(v);
                    true
                },
                None,
                None,
            );
            assert!(ok_restore);
            assert_eq!(mem.get(), 0.25);

            // Mirror case: write did NOT land -> restore recognizes orig untouched and succeeds.
            let mem2 = std::cell::Cell::new(0.25_f32);
            let reads2 = std::cell::Cell::new(0u32);
            let mut slot2 = None;
            assert!(!apply_owned_raw_f32::<_, _, fn(usize) -> bool, _>(
                &mut slot2,
                Some(0x1000),
                |_| {
                    let n = reads2.get();
                    reads2.set(n + 1);
                    if n == 0 { Some(mem2.get()) } else { None }
                },
                |_, _| false,
                None,
                VEH_MAX_TUNE_POWER,
                |orig| orig < VEH_MAX_TUNE_POWER,
            ));
            assert!(slot2.is_some());
            assert!(restore_owned_raw_f32::<_, _, fn(usize) -> bool>(
                &mut slot2,
                Some(0x1000),
                |_| Some(mem2.get()),
                |_, _| panic!("untouched orig must not require redundant write"),
                None,
                None,
            ));
            assert_eq!(mem2.get(), 0.25);
        }

        // 6h) Reset intent survives BOTH `DrivenVehProbe::Unknown` AND `phys_comp` resolver miss
        //     on an untracked equal baseline (`5.0X` / `f0 = 4.0`)!
        assert!(write_veh_power_f0(phys_a_ptr, 4.0));
        assert!(write_veh_top_speed(base_a_ptr, 12.0));
        assert!(write_veh_gravity(base_a_ptr, 9.8));
        *mock.cur_veh.lock().unwrap() = Some(veh_a);
        *mock.cur_driver.lock().unwrap() = Some(ped);
        let _ = sync_veh_max_tune_with_hooks(
            &mock, ped, true, true, &mut ecs_resolver, &mut ecs_dirty, 5.0, false, false, false,
            &ecs_track,
        );
        // Equal baseline `4.0` is left untracked (`raw_power_f0 == None`).
        assert!(ecs_track.lock().unwrap().fields.raw_power_f0.is_none());
        // User resets `VehPower` to `1.0X` during an `Unknown` driver probe!
        mock.fail_driver_probe.store(true, Ordering::Relaxed);
        let _ = sync_veh_max_tune_with_hooks(
            &mock, ped, true, true, &mut ecs_resolver, &mut ecs_dirty, 1.0, true, false, false,
            &ecs_track,
        );
        assert!(ecs_track.lock().unwrap().fields.power_explicit_handoff);
        // Probe recovers while `phys_comp` is unavailable, and user toggles Max Tune OFF!
        mock.fail_driver_probe.store(false, Ordering::Relaxed);
        drop_phys_a.store(true, Ordering::Relaxed);
        let _ = sync_veh_max_tune_with_hooks(
            &mock, ped, false, true, &mut ecs_resolver, &mut ecs_dirty, 1.0, false, false, false,
            &ecs_track,
        );
        assert_eq!(ecs_track.lock().unwrap().pending_restores.len(), 1);
        assert!(ecs_track.lock().unwrap().pending_restores[0].fields.power_explicit_handoff);
        // `phys_comp` recovers while still driving `veh_a` -> explicit `0.0` lands (NOT stuck `4.0`)!
        drop_phys_a.store(false, Ordering::Relaxed);
        let _ = sync_veh_max_tune_with_hooks(
            &mock, ped, false, true, &mut ecs_resolver, &mut ecs_dirty, 1.0, false, false, false,
            &ecs_track,
        );
        assert!(!ecs_track.lock().unwrap().has_work());
        assert_eq!(read_veh_power_f0(phys_a_ptr), Some(0.0));

        // 6i) Dirty-only retry MUST recheck desired target if player exits after a failed OFF
        //     handoff dirty notification (never publish stale `2.0X`=`1.0` to a departed car!).
        assert!(write_veh_power_f0(phys_a_ptr, 0.0));
        *mock.cur_veh.lock().unwrap() = Some(veh_a);
        *mock.cur_driver.lock().unwrap() = Some(ped);
        let _ = sync_veh_max_tune_with_hooks(
            &mock, ped, true, true, &mut ecs_resolver, &mut ecs_dirty, 1.0, false, false, false,
            &ecs_track,
        );
        assert_eq!(read_veh_power_f0(phys_a_ptr), Some(VEH_MAX_TUNE_POWER));
        // OFF with live `veh_power_mult = 2.0` (`f0 = 1.0`) while dirty byte fails:
        fail_dirty.store(true, Ordering::Relaxed);
        phys_a[VEH_PHYS_PERF_DIRTY_OFF] = 0;
        let _ = sync_veh_max_tune_with_hooks(
            &mock, ped, false, true, &mut ecs_resolver, &mut ecs_dirty, 2.0, false, false, false,
            &ecs_track,
        );
        assert_eq!(read_veh_power_f0(phys_a_ptr), Some(1.0));
        assert_eq!(phys_a[VEH_PHYS_PERF_DIRTY_OFF], 0);
        assert_eq!(ecs_track.lock().unwrap().pending_restores.len(), 1);
        // Player EXITS `veh_a` before retry, and dirty byte recovers -> MUST rewrite stock `0.0`!
        *mock.cur_veh.lock().unwrap() = None;
        *mock.cur_driver.lock().unwrap() = None;
        fail_dirty.store(false, Ordering::Relaxed);
        let _ = sync_veh_max_tune_with_hooks(
            &mock, ped, false, true, &mut ecs_resolver, &mut ecs_dirty, 2.0, false, false, false,
            &ecs_track,
        );
        assert!(!ecs_track.lock().unwrap().has_work());
        assert_eq!(read_veh_power_f0(phys_a_ptr), Some(0.0));
        assert_eq!(phys_a[VEH_PHYS_PERF_DIRTY_OFF], 1);

        // 6j) Split restore after `5.0X -> Max Tune ON -> reset 1.0X -> OFF` where `raw_power_f0`
        //     succeeds (`0.0`) on OFF while `base_comp` (top speed & gravity) is missing until the
        //     next retry: retry MUST keep `f0 = 0.0` (NEVER revert back to old `4.0`!).
        assert!(write_veh_power_f0(phys_a_ptr, 4.0));
        assert!(write_veh_top_speed(base_a_ptr, 12.0));
        assert!(write_veh_gravity(base_a_ptr, 9.8));
        *mock.cur_veh.lock().unwrap() = Some(veh_a);
        *mock.cur_driver.lock().unwrap() = Some(ped);
        let _ = sync_veh_max_tune_with_hooks(
            &mock, ped, true, true, &mut ecs_resolver, &mut ecs_dirty, 5.0, false, false, false,
            &ecs_track,
        );
        // Reset VehPower to 1.0X while Max Tune is ON (`power_explicit_handoff = true`).
        let _ = sync_veh_max_tune_with_hooks(
            &mock, ped, true, true, &mut ecs_resolver, &mut ecs_dirty, 1.0, true, false, false,
            &ecs_track,
        );
        // Toggle OFF while still driving `veh_a`, with `base_comp` missing (`phys_comp` healthy!):
        // `f0` lands `0.0`, while `top_speed` & `gravity` stay pending.
        drop_base_a.store(true, Ordering::Relaxed);
        let _ = sync_veh_max_tune_with_hooks(
            &mock, ped, false, true, &mut ecs_resolver, &mut ecs_dirty, 1.0, false, false, false,
            &ecs_track,
        );
        assert_eq!(read_veh_power_f0(phys_a_ptr), Some(0.0));
        assert_eq!(ecs_track.lock().unwrap().pending_restores.len(), 1);
        assert!(ecs_track.lock().unwrap().pending_restores[0].fields.power_explicit_handoff);
        assert!(ecs_track.lock().unwrap().pending_restores[0].fields.power_handoff_done);
        // Next retry (`base_comp` recovers, player STILL driving under 1.0X): restores `top_speed`
        // & `gravity` and MUST KEEP `f0 == 0.0` (NEVER rewrite old `4.0`)!
        drop_base_a.store(false, Ordering::Relaxed);
        let _ = sync_veh_max_tune_with_hooks(
            &mock, ped, false, true, &mut ecs_resolver, &mut ecs_dirty, 1.0, false, false, false,
            &ecs_track,
        );
        assert!(!ecs_track.lock().unwrap().has_work());
        assert_eq!(read_veh_power_f0(phys_a_ptr), Some(0.0));
        assert_eq!(read_veh_top_speed(base_a_ptr), Some(12.0));
        assert_eq!(read_veh_gravity(base_a_ptr), Some(9.8));

        // 7) Page 2 lines across ALL `active_effects` states obey 31-line, 68-col, 100% glyph rules
        //    and NEVER claim inactive effects on the persistent `座驾全满` row.
        t.switch_tab(TrainerTab::EconomyCombat);
        for (on, eff) in [
            (false, VehTuneActiveEffects::default()),
            (true, VehTuneActiveEffects::default()),
            (true, VehTuneActiveEffects { top_speed: true, power: false, grip: false, downforce: false }),
            (true, VehTuneActiveEffects { top_speed: true, power: true, grip: false, downforce: false }),
            (true, VehTuneActiveEffects { top_speed: true, power: true, grip: true, downforce: true }),
        ] {
            t.veh_max_tune = on;
            t.max_tune_track.lock().unwrap().active_effects = eff;
            let lines = t.lines();
            assert_eq!(lines.len(), LINES as usize);
            let tune_line = lines.iter().find(|l| l.contains("座驾全满")).expect("tune row");
            if on && eff.top_speed && !eff.power && !eff.grip && !eff.downforce {
                assert!(tune_line.contains("极速"), "expected 极速 in {tune_line}");
                assert!(!tune_line.contains("动力"), "must not claim inactive 动力 in {tune_line}");
            }
            for line in &lines {
                assert!(trainer_zh_font::str_cols(line) <= COLUMNS as usize);
                for ch in line.chars() {
                    assert!(has_glyph(ch), "missing glyph {ch:?} in {line}");
                }
            }
        }
    }
}
