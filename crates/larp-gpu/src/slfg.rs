//! DLSS Frame Generation and Reflex through NVIDIA Streamline: the second
//! frame generation backend, ported from Darner (`darner-gpu::streamline`,
//! its Linux/NVIDIA fork "ultimate"), where it is the path that shows
//! generated frames under Proton.
//!
//! `LARP_FG_BACKEND` picks the backend of DLSS frame generation:
//!
//! - `streamline` (the default under Wine): Streamline's `sl.interposer.dll`
//!   and its plugins (`sl.dlss_g.dll`, `sl.reflex.dll`, `sl.pcl.dll`,
//!   `sl.common.dll`, `nvngx_dlssg.dll`) are loaded from a folder
//!   ([`dir`]) when the host device is made; the direct queue is made through
//!   Streamline's device proxy and the swap chain through its DXGI factory
//!   proxy, so the swap chain is Streamline's and DLSS-G generates and paces
//!   the frames itself at each of our presents. Every present is tagged with
//!   the copies of the frame's depth and motion vectors that
//!   [`crate::dlssfg`] takes at the title's upscaler dispatch, and with
//!   constants made from the same camera. Reflex's sleep and PCL markers
//!   ([`crate::reflex`]) go through Streamline (DLSS-G needs them).
//! - `ngx` (the default on Windows): larp's own path, NGX's frame generation
//!   evaluated by the layer and paced by its own thread ([`crate::dlssfg`]).
//!
//! `LARP_STREAMLINE_DIR` names the folder; without it the first of
//! `%LOCALAPPDATA%\darner-ultimate\nvidia-sdk\Streamline\bin\x64` (where
//! Darner's launcher puts the SDK), `<exe>\streamline` and `<exe>\dlss` that
//! holds `sl.interposer.dll`. `LARP_STREAMLINE_VERIFY=0` skips the
//! signature check of the interposer. `LARP_STREAMLINE_LOG=<folder>`:
//! Streamline's own verbose log there. `LARP_SL_BUFFERS` (2..8, default 4):
//! back buffers of the swap chain while Streamline owns it.
//!
//! How many frames are generated follows the layer's frame generation
//! setting (its menu: 2x to 6x), within what DLSS-G says this card gives.
//! Anything missing leaves our plain present as it was, with a warning.

#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub(crate) mod abi;

use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

const INTERPOSER: &str = "sl.interposer.dll";
/// The project id NGX is given (engine "custom", no NVIDIA application id).
const PROJECT_ID: &CStr = c"4e1b7a3c-52d9-4f60-8c2e-91a7d3b5f04c";
const ENGINE_VERSION: &CStr = c"larp 0.1";
/// Frame generation wants viewport 0.
const VIEWPORT_FG: u32 = 0;
/// `D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE`: the state of rest of
/// the input copies of `crate::dlssfg` and `crate::hudless`.
const INPUT_STATE: u32 = 0x40;

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}

/// Whether DLSS frame generation goes through Streamline: only with
/// `LARP_FG_BACKEND=streamline` (or `sl`). Unset or anything else: larp's
/// own NGX path, on Windows and under Wine alike.
pub fn backend_streamline() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_FG_BACKEND")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .is_some_and(|v| v == "streamline" || v == "sl");
        if on {
            tracing::info!("frame generation: Streamline backend asked for (LARP_FG_BACKEND=streamline)");
        }
        on
    })
}

struct Library(windows_sys::Win32::Foundation::HMODULE);

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: this owns the reference LoadLibraryExW took.
        unsafe { windows_sys::Win32::Foundation::FreeLibrary(self.0) };
    }
}

// SAFETY: a module handle.
unsafe impl Send for Library {}
// SAFETY: as above.
unsafe impl Sync for Library {}

struct Sl {
    _library: Library,
    init: abi::SlInit,
    is_feature_supported: abi::SlIsFeatureSupported,
    set_tag_for_frame: abi::SlSetTagForFrame,
    get_feature_requirements: abi::SlGetFeatureRequirements,
    get_feature_version: abi::SlGetFeatureVersion,
    upgrade_interface: abi::SlUpgradeInterface,
    set_constants: abi::SlSetConstants,
    get_native_interface: abi::SlGetNativeInterface,
    get_feature_function: abi::SlGetFeatureFunction,
    get_new_frame_token: abi::SlGetNewFrameToken,
    set_d3d_device: abi::SlSetD3DDevice,
}

static SL: OnceLock<Sl> = OnceLock::new();

#[derive(Default)]
struct Functions {
    dlssg_set_options: Option<abi::SlDlssgSetOptions>,
    dlssg_get_state: Option<abi::SlDlssgGetState>,
    reflex_set_options: Option<abi::SlReflexSetOptions>,
    reflex_sleep: Option<abi::SlReflexSleep>,
    pcl_set_marker: Option<abi::SlPclSetMarker>,
}

static FUNCTIONS: OnceLock<Functions> = OnceLock::new();
/// slInit said DLSS-G and Reflex are supported on this adapter.
static SUPPORTED: AtomicBool = AtomicBool::new(false);
/// The device was handed over and the functions found.
static FG_READY: AtomicBool = AtomicBool::new(false);
static REFLEX_READY: AtomicBool = AtomicBool::new(false);
/// Our swap chain is Streamline's proxy.
static SWAP_CHAIN_PROXIED: AtomicBool = AtomicBool::new(false);
/// Why Streamline is not in, for the menu's status.
static WHY_NOT: OnceLock<String> = OnceLock::new();
/// The card Streamline's support was checked on ([`default_adapter`]).
static CHECKED_ON: OnceLock<windows::Win32::Foundation::LUID> = OnceLock::new();

struct Proxies {
    _device: ID3D12Device,
    queue: ID3D12CommandQueue,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Proxies {}
// SAFETY: as above.
unsafe impl Sync for Proxies {}

static PROXIES: OnceLock<Proxies> = OnceLock::new();

/// Frame generation through Streamline can run: device and swap chain are
/// its proxies.
pub(crate) fn live() -> bool {
    FG_READY.load(Acquire) && SWAP_CHAIN_PROXIED.load(Acquire)
}

/// The device was handed to Streamline for frame generation (its swap chain
/// is made through it when the presenter is made).
pub(crate) fn ready() -> bool {
    FG_READY.load(Acquire)
}

/// Reflex goes through Streamline ([`crate::reflex`]).
pub(crate) fn reflex_ready() -> bool {
    REFLEX_READY.load(Acquire)
}

/// The back buffers of a swap chain Streamline owns.
pub(crate) fn buffers() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("LARP_SL_BUFFERS").ok().and_then(|v| v.trim().parse::<u32>().ok()).filter(|n| (2..=8).contains(n)).unwrap_or(4)
    })
}

/// The folder Streamline is loaded from: `LARP_STREAMLINE_DIR`, else the
/// first of the usual places that holds the interposer.
pub fn dir() -> Option<PathBuf> {
    if let Some(v) = std::env::var_os("LARP_STREAMLINE_DIR").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(v));
    }
    let mut candidates = Vec::new();
    if let Some(exe_dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) {
        candidates.push(exe_dir.join("streamline"));
        candidates.push(exe_dir.join("dlss"));
    }
    if let Some(dlss) = std::env::var_os("LARP_DLSS_PATH").filter(|v| !v.is_empty()) {
        candidates.push(PathBuf::from(dlss));
    }
    candidates.into_iter().find(|d| d.join(INTERPOSER).is_file())
}

/// Loads Streamline and asks for DLSS-G, Reflex and PCL; call once, before
/// the host device is made. Fails soft: logged, and the plain present stays.
pub(crate) fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if !backend_streamline() {
            return;
        }
        match load_and_init() {
            Ok(()) => {}
            Err(why) => {
                tracing::warn!("Streamline frame generation (LARP_FG_BACKEND=streamline): {why}; larp's own present stays");
                let _ = WHY_NOT.set(why);
            }
        }
    });
}

fn load_and_init() -> Result<(), String> {
    let dir = dir().ok_or_else(|| {
        format!("no {INTERPOSER} found (LARP_STREAMLINE_DIR, <exe>\\streamline, <exe>\\dlss)")
    })?;
    let path = std::path::absolute(dir.join(INTERPOSER)).map_err(|e| e.to_string())?;
    if !path.is_file() {
        return Err(format!("no {INTERPOSER} in {}", dir.display()));
    }
    if std::env::var("LARP_STREAMLINE_VERIFY").is_ok_and(|v| v.trim() == "0") {
        tracing::warn!("Streamline: the interposer's signature is not checked (LARP_STREAMLINE_VERIFY=0)");
    } else {
        verify_signature(&path)?;
    }
    let loaded = load(&path)?;
    let _ = SL.set(loaded);
    let sl = SL.get().ok_or("Streamline was loaded twice")?;
    let dir_wide = wide(&dir);
    let paths = [dir_wide.as_ptr()];
    let log_dir = std::env::var_os("LARP_STREAMLINE_LOG").filter(|v| !v.is_empty() && v != "0").map(PathBuf::from);
    let log_wide = log_dir.as_deref().map(wide);
    let features = [abi::FEATURE_DLSS_G, abi::FEATURE_REFLEX, abi::FEATURE_PCL];
    let preferences = abi::Preferences {
        base: abi::BaseStructure::new(abi::PREFERENCES, 1),
        show_console: false,
        log_level: if log_dir.is_some() { abi::LOG_VERBOSE } else { abi::LOG_DEFAULT },
        paths_to_plugins: paths.as_ptr(),
        num_paths_to_plugins: 1,
        path_to_logs_and_data: log_wide.as_ref().map_or(std::ptr::null(), |w| w.as_ptr()),
        allocate_callback: std::ptr::null(),
        release_callback: std::ptr::null(),
        log_message_callback: Some(log_message),
        // No downloads (OTA): only what is in the folder runs.
        flags: abi::DISABLE_CL_STATE_TRACKING
            | abi::DISABLE_DEBUG_TEXT
            | abi::USE_MANUAL_HOOKING
            | abi::USE_DXGI_FACTORY_PROXY
            | abi::USE_FRAME_BASED_RESOURCE_TAGGING,
        features_to_load: features.as_ptr(),
        num_features_to_load: features.len() as u32,
        application_id: 0,
        engine: abi::ENGINE_CUSTOM,
        engine_version: ENGINE_VERSION.as_ptr(),
        project_id: PROJECT_ID.as_ptr(),
        render_api: abi::RENDER_API_D3D12,
    };
    // SAFETY: a filled preferences structure; the library copies what it keeps.
    let code = unsafe { (sl.init)(&preferences, abi::SDK_VERSION) };
    if code != 0 {
        return Err(format!("slInit failed: {} ({code})", abi::result_name(code)));
    }
    let adapter = default_adapter();
    let luid = adapter.as_ref().map(|a| a.1);
    if let Some(luid) = luid {
        let _ = CHECKED_ON.set(luid);
    }
    let supported = |feature: u32, name: &str| -> bool {
        let Some(luid) = luid else { return false };
        let info = abi::AdapterInfo {
            base: abi::BaseStructure::new(abi::ADAPTER_INFO, 1),
            device_luid: std::ptr::from_ref(&luid).cast(),
            device_luid_size: size_of_val(&luid) as u32,
            vk_physical_device: std::ptr::null_mut(),
        };
        // SAFETY: an adapter description that lives through the call.
        let code = unsafe { (sl.is_feature_supported)(feature, &info) };
        let needs = requirements(sl, feature);
        if code == abi::RESULT_OK {
            tracing::info!(requirements = needs, "Streamline: {name} is supported on this GPU");
            true
        } else {
            tracing::warn!(requirements = needs, "Streamline: {name} is not supported here: {} ({code})", abi::result_name(code));
            false
        }
    };
    let framegen = supported(abi::FEATURE_DLSS_G, "DLSS Frame Generation");
    let reflex = supported(abi::FEATURE_REFLEX, "Reflex");
    tracing::info!(
        library = %path.display(),
        adapter = adapter.as_ref().map_or("?", |a| a.0.as_str()),
        framegen,
        reflex,
        "Streamline loaded (manual hooking, no downloads)"
    );
    if !(framegen && reflex) {
        return Err("DLSS Frame Generation or Reflex is not supported on this adapter (see above)".into());
    }
    SUPPORTED.store(true, Release);
    Ok(())
}

fn requirements(sl: &Sl, feature: u32) -> String {
    // SAFETY: plain data; pointers null, counts zero.
    let mut r: abi::FeatureRequirements = unsafe { std::mem::zeroed() };
    r.base = abi::BaseStructure::new(abi::FEATURE_REQUIREMENTS, 2);
    // SAFETY: a structure to fill.
    if unsafe { (sl.get_feature_requirements)(feature, &mut r) } != 0 {
        return "?".into();
    }
    format!(
        "OS {} (needs {}), driver {} (needs {}){}{}",
        r.os_version_detected,
        r.os_version_required,
        r.driver_version_detected,
        r.driver_version_required,
        if r.flags & abi::REQUIRES_HARDWARE_SCHEDULING != 0 { ", hardware GPU scheduling" } else { "" },
        if r.flags & abi::REQUIRES_VSYNC_OFF != 0 { ", v-sync off" } else { "" },
    )
}

/// The card the host device is made on first (`host::create_host_device`,
/// #852): the first hardware card of DXGI's high-performance order, else
/// DXGI's first card. On a hybrid laptop DXGI's first card is often the
/// integrated GPU, which Streamline was asked about before (#617).
fn default_adapter() -> Option<(String, windows::Win32::Foundation::LUID)> {
    // SAFETY: plain factory and adapter queries.
    unsafe {
        let mut listed = Vec::new();
        if let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_FLAGS(0)) {
            // As in create_host_device: the order ends at the first error.
            while let Ok(adapter) = factory.EnumAdapterByGpuPreference::<IDXGIAdapter1>(
                listed.len() as u32,
                DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
            ) {
                listed.push(adapter.GetDesc1().ok());
            }
        }
        let desc = match first_tried(&listed) {
            // A card without a description is tried there too; it has no
            // LUID to check here.
            Some(at) => listed[at]?,
            None => CreateDXGIFactory1::<IDXGIFactory1>()
                .ok()?
                .EnumAdapters1(0)
                .ok()?
                .GetDesc1()
                .ok()?,
        };
        let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        Some((String::from_utf16_lossy(&desc.Description[..len]), desc.AdapterLuid))
    }
}

/// The place of the first card of `listed` that `create_host_device` tries:
/// not a software adapter (a card without a description is tried too).
fn first_tried(listed: &[Option<DXGI_ADAPTER_DESC1>]) -> Option<usize> {
    listed.iter().position(|desc| {
        desc.is_none_or(|desc| desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) == 0)
    })
}

/// Matches Streamline's per-present `setDynamicMFGParams failed` log line on
/// Wine/dxvk-nvapi, which lacks `NvAPI_D3D_SetReflexSync`.
fn is_wine_rsync_mfg_noise(text: &str) -> bool {
    text.contains("setDynamicMFGParams failed")
}

unsafe extern "C" fn log_message(kind: u32, message: *const c_char) {
    if message.is_null() {
        return;
    }
    // SAFETY: a NUL-terminated message for the call.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    let text = text.trim_end();
    // (Every plugin in the folder that was not asked for says so.)
    if text.contains("since it is was not requested by the host") {
        return;
    }
    if is_wine_rsync_mfg_noise(text) && crate::host::on_wine() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                target: "streamline",
                "{text} (suppressed on subsequent presents: Wine/dxvk-nvapi lacks NvAPI_D3D_SetReflexSync)"
            );
        });
        return;
    }
    static SAID: AtomicU64 = AtomicU64::new(0);
    match kind {
        abi::LOG_ERROR | abi::LOG_WARN => {
            // A bound: Streamline repeats itself every frame when unhappy.
            let n = SAID.fetch_add(1, Relaxed);
            if n < 200 || n.is_multiple_of(1000) {
                if kind == abi::LOG_ERROR {
                    tracing::error!(target: "streamline", "{text}");
                } else {
                    tracing::warn!(target: "streamline", "{text}");
                }
            }
        }
        _ => tracing::debug!(target: "streamline", "{text}"),
    }
}

fn wide(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str().encode_wide().chain([0]).collect()
}

/// The interposer is NVIDIA's, by its Authenticode signature.
fn verify_signature(path: &Path) -> Result<(), String> {
    use windows_sys::Win32::Security::WinTrust::*;
    let file = wide(path);
    let mut info = WINTRUST_FILE_INFO {
        cbStruct: size_of::<WINTRUST_FILE_INFO>() as u32,
        pcwszFilePath: file.as_ptr(),
        hFile: std::ptr::null_mut(),
        pgKnownSubject: std::ptr::null_mut(),
    };
    let mut data = WINTRUST_DATA {
        cbStruct: size_of::<WINTRUST_DATA>() as u32,
        dwUIChoice: WTD_UI_NONE,
        fdwRevocationChecks: WTD_REVOKE_NONE,
        dwUnionChoice: WTD_CHOICE_FILE,
        Anonymous: WINTRUST_DATA_0 { pFile: &mut info },
        dwStateAction: WTD_STATEACTION_VERIFY,
        dwProvFlags: WTD_CACHE_ONLY_URL_RETRIEVAL | WTD_REVOCATION_CHECK_NONE,
        ..Default::default()
    };
    let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    // SAFETY: filled structures that live through both calls.
    let code = unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    data.dwStateAction = WTD_STATEACTION_CLOSE;
    // SAFETY: as above; closes the state the first call opened.
    unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    if code == 0 {
        Ok(())
    } else {
        Err(format!(
            "{} is not validly signed ({:#x}; LARP_STREAMLINE_VERIFY=0 skips the check)",
            path.display(),
            code as u32
        ))
    }
}

fn load(path: &Path) -> Result<Sl, String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    let file = wide(path);
    // Its own folder and System32 only, never the current folder.
    // SAFETY: a NUL-terminated full path.
    let module =
        unsafe { LoadLibraryExW(file.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32) };
    if module.is_null() {
        return Err(format!("{INTERPOSER} did not load ({})", std::io::Error::last_os_error()));
    }
    let library = Library(module);
    let find = |name: &CStr| {
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *const c_void)
            .ok_or_else(|| format!("{INTERPOSER} has no {}", name.to_string_lossy()))
    };
    macro_rules! get {
        ($name:literal, $t:ty) => {
            // SAFETY: the export of that name has the header's signature.
            unsafe { std::mem::transmute::<*const c_void, $t>(find($name)?) }
        };
    }
    Ok(Sl {
        init: get!(c"slInit", abi::SlInit),
        is_feature_supported: get!(c"slIsFeatureSupported", abi::SlIsFeatureSupported),
        set_tag_for_frame: get!(c"slSetTagForFrame", abi::SlSetTagForFrame),
        get_feature_requirements: get!(c"slGetFeatureRequirements", abi::SlGetFeatureRequirements),
        get_feature_version: get!(c"slGetFeatureVersion", abi::SlGetFeatureVersion),
        upgrade_interface: get!(c"slUpgradeInterface", abi::SlUpgradeInterface),
        set_constants: get!(c"slSetConstants", abi::SlSetConstants),
        get_native_interface: get!(c"slGetNativeInterface", abi::SlGetNativeInterface),
        get_feature_function: get!(c"slGetFeatureFunction", abi::SlGetFeatureFunction),
        get_new_frame_token: get!(c"slGetNewFrameToken", abi::SlGetNewFrameToken),
        set_d3d_device: get!(c"slSetD3DDevice", abi::SlSetD3DDevice),
        _library: library,
    })
}

fn log_version(sl: &Sl, feature: u32, name: &str) {
    let mut version = abi::FeatureVersion {
        base: abi::BaseStructure::new(abi::FEATURE_VERSION, 1),
        version_sl: abi::Version::default(),
        version_ngx: abi::Version::default(),
    };
    // SAFETY: a structure to fill.
    let code = unsafe { (sl.get_feature_version)(feature, &mut version) };
    if code == 0 {
        tracing::info!(streamline = %version.version_sl, ngx = %version.version_ngx, "Streamline: {name} loaded");
    }
}

/// Why Streamline stays out: the host device was made on another card than
/// its support was checked on (that card could not make the device the
/// layer needs, and `create_host_device` went on to the next one).
fn another_card(
    checked: Option<windows::Win32::Foundation::LUID>,
    made: windows::Win32::Foundation::LUID,
) -> Option<String> {
    let checked = checked?;
    (checked != made)
        .then(|| "the device was made on a different card from the one checked".to_owned())
}

#[cfg(test)]
mod card_tests {
    use super::{another_card, first_tried};
    use windows::Win32::Foundation::LUID;
    use windows::Win32::Graphics::Dxgi::{DXGI_ADAPTER_DESC1, DXGI_ADAPTER_FLAG_SOFTWARE};

    fn luid(low: u32) -> LUID {
        LUID {
            LowPart: low,
            HighPart: 0,
        }
    }

    fn card(low: u32, software: bool) -> DXGI_ADAPTER_DESC1 {
        DXGI_ADAPTER_DESC1 {
            AdapterLuid: luid(low),
            Flags: if software {
                DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32
            } else {
                0
            },
            ..Default::default()
        }
    }

    /// #617: checked on the integrated GPU, device made on the dedicated one.
    #[test]
    fn streamline_stays_out_when_the_device_is_on_another_card() {
        assert_eq!(another_card(Some(luid(1)), luid(1)), None);
        assert_eq!(another_card(None, luid(1)), None);
        assert!(
            another_card(Some(luid(2)), luid(1)).is_some_and(|why| why.contains("different card"))
        );
    }

    #[test]
    fn the_first_hardware_card_of_the_order_is_checked() {
        let order = [
            Some(card(9, true)),
            Some(card(1, false)),
            Some(card(2, false)),
        ];
        assert_eq!(first_tried(&order), Some(1));
        // A card without a description is tried, as create_host_device does.
        assert_eq!(first_tried(&[Some(card(9, true)), None]), Some(1));
        assert_eq!(first_tried(&[Some(card(9, true))]), None);
        assert_eq!(first_tried(&[]), None);
    }
}

/// The host device is made: it is handed to Streamline, and the direct
/// queue is made through Streamline's device proxy. The native queue behind
/// that proxy is returned for the host's own submissions (the swap chain is
/// made on the proxy, [`swap_chain_factory`]); `None`: the host makes its
/// queue as before.
pub(crate) fn device_made(device: &ID3D12Device) -> Option<ID3D12CommandQueue> {
    if !SUPPORTED.load(Acquire) {
        return None;
    }
    // SAFETY: a plain query of the device.
    let made = unsafe { device.GetAdapterLuid() };
    if let Some(why) = another_card(CHECKED_ON.get().copied(), made) {
        SUPPORTED.store(false, Release);
        tracing::warn!("Streamline frame generation: {why}; larp's own present stays");
        let _ = WHY_NOT.set(why);
        return None;
    }
    let sl = SL.get()?;
    // SAFETY: the native device.
    let code = unsafe { (sl.set_d3d_device)(device.as_raw()) };
    if code != 0 {
        tracing::warn!("Streamline: slSetD3DDevice failed: {} ({code}); frame generation through it stays off", abi::result_name(code));
        return None;
    }
    let function = |feature: u32, name: &CStr| -> Option<*mut c_void> {
        let mut f = std::ptr::null_mut();
        // SAFETY: a NUL-terminated name and an out pointer.
        let code = unsafe { (sl.get_feature_function)(feature, name.as_ptr(), &mut f) };
        if code != 0 || f.is_null() {
            tracing::warn!("Streamline: no {} ({}, {code})", name.to_string_lossy(), abi::result_name(code));
            return None;
        }
        Some(f)
    };
    macro_rules! f {
        ($feature:expr, $name:literal, $t:ty) => {
            // SAFETY: the function of that name has the header's signature.
            function($feature, $name).map(|f| unsafe { std::mem::transmute::<*mut c_void, $t>(f) })
        };
    }
    let functions = Functions {
        dlssg_set_options: f!(abi::FEATURE_DLSS_G, c"slDLSSGSetOptions", abi::SlDlssgSetOptions),
        dlssg_get_state: f!(abi::FEATURE_DLSS_G, c"slDLSSGGetState", abi::SlDlssgGetState),
        reflex_set_options: f!(abi::FEATURE_REFLEX, c"slReflexSetOptions", abi::SlReflexSetOptions),
        reflex_sleep: f!(abi::FEATURE_REFLEX, c"slReflexSleep", abi::SlReflexSleep),
        pcl_set_marker: f!(abi::FEATURE_PCL, c"slPCLSetMarker", abi::SlPclSetMarker),
    };
    log_version(sl, abi::FEATURE_DLSS_G, "DLSS Frame Generation");
    log_version(sl, abi::FEATURE_REFLEX, "Reflex");
    let reflex = functions.reflex_set_options.is_some() && functions.reflex_sleep.is_some() && functions.pcl_set_marker.is_some();
    let have = reflex && functions.dlssg_set_options.is_some() && functions.dlssg_get_state.is_some();
    let _ = FUNCTIONS.set(functions);
    REFLEX_READY.store(reflex, Release);
    let queue = if have { proxied_queue(sl, device) } else { None };
    FG_READY.store(queue.is_some(), Release);
    if queue.is_none() {
        tracing::warn!("Streamline: DLSS Frame Generation stays off: the device hand-over did not complete");
    }
    queue
}

fn proxied_queue(sl: &Sl, device: &ID3D12Device) -> Option<ID3D12CommandQueue> {
    let mut raw = device.as_raw();
    // SAFETY: an owned reference of ours; on success `raw` is a new proxy
    // that holds its own reference to the device.
    let code = unsafe { (sl.upgrade_interface)(&mut raw) };
    if code != 0 || raw.is_null() || raw == device.as_raw() {
        tracing::warn!("Streamline: the device was not upgraded: {} ({code})", abi::result_name(code));
        return None;
    }
    // SAFETY: the proxy's one reference, now ours.
    let proxy_device = unsafe { ID3D12Device::from_raw(raw) };
    let desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() };
    // SAFETY: plain queue creation through the proxy.
    let proxy_queue: ID3D12CommandQueue = match unsafe { proxy_device.CreateCommandQueue(&desc) } {
        Ok(q) => q,
        Err(e) => {
            tracing::warn!(error = %e, "Streamline: no queue from the device proxy");
            return None;
        }
    };
    let mut native = std::ptr::null_mut();
    // SAFETY: a proxy queue; the native one comes back with a reference.
    let code = unsafe { (sl.get_native_interface)(proxy_queue.as_raw(), &mut native) };
    if code != 0 || native.is_null() {
        tracing::warn!("Streamline: no native queue behind the proxy: {} ({code})", abi::result_name(code));
        return None;
    }
    // SAFETY: the reference slGetNativeInterface added.
    let native = unsafe { ID3D12CommandQueue::from_raw(native) };
    tracing::info!("Streamline: the direct queue was made through the device proxy (frame generation)");
    let _ = PROXIES.set(Proxies { _device: proxy_device, queue: proxy_queue });
    Some(native)
}

/// Streamline's proxy of `factory` and its proxy of the direct queue, for
/// the swap chain; `None` where frame generation through it is not ready.
pub(crate) fn swap_chain_factory(factory: &IDXGIFactory2) -> Option<(IDXGIFactory2, ID3D12CommandQueue)> {
    if !FG_READY.load(Acquire) {
        return None;
    }
    let sl = SL.get()?;
    let queue = PROXIES.get()?.queue.clone();
    let mut raw = factory.as_raw();
    // SAFETY: as for the device: a new proxy with its own reference.
    let code = unsafe { (sl.upgrade_interface)(&mut raw) };
    if code != 0 || raw.is_null() || raw == factory.as_raw() {
        tracing::warn!("Streamline: the DXGI factory was not upgraded: {} ({code})", abi::result_name(code));
        FG_READY.store(false, Release);
        return None;
    }
    // SAFETY: the proxy's reference, now ours.
    Some((unsafe { IDXGIFactory2::from_raw(raw) }, queue))
}

pub(crate) fn swap_chain_made(proxied: bool, error: Option<&windows::core::Error>) {
    SWAP_CHAIN_PROXIED.store(proxied, Release);
    if proxied {
        tracing::info!(buffers = buffers(), "Streamline: our swap chain is Streamline's proxy; DLSS Frame Generation runs on its presents");
    } else {
        FG_READY.store(false, Release);
        tracing::warn!(
            error = error.map(|e| e.to_string()).unwrap_or_default(),
            "Streamline: the swap chain could not be made through the proxy; made as before, frame generation off"
        );
    }
}

/// Serialize `slGetNewFrameToken` across tick (Reflex), render (PCL) and present threads;
/// Streamline SDK's frame token table is not thread-safe under concurrent calls.
static TOKEN_LOCK: Mutex<()> = Mutex::new(());

fn frame_token(sl: &Sl, index: u32) -> Option<*mut abi::FrameToken> {
    let _guard = TOKEN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut token = std::ptr::null_mut();
    // SAFETY: an out pointer and an index, serialized across threads.
    let code = unsafe { (sl.get_new_frame_token)(&mut token, &index) };
    (code == 0 && !token.is_null()).then_some(token)
}

/// Frame numbers given to Streamline are 32-bit and never 0.
fn index(frame: u64) -> u32 {
    (frame as u32).max(1)
}

// Reflex through Streamline, for `crate::reflex` (same frame numbers, same
// marker kinds: SL's PCL markers are NVAPI's).

/// `slReflexSetOptions`: 0 off, 1 low latency, 2 with boost. The SL result.
pub(crate) fn reflex_set(mode: u32) -> i32 {
    let Some(set) = FUNCTIONS.get().and_then(|f| f.reflex_set_options) else { return -1 };
    let options = abi::ReflexOptions {
        base: abi::BaseStructure::new(abi::REFLEX_OPTIONS, 1),
        mode,
        frame_limit_us: 0,
        use_markers_to_optimize: false,
        virtual_key: 0,
        id_thread: 0,
    };
    // SAFETY: filled options.
    unsafe { set(&options) }
}

/// `slReflexSleep` for frame `frame`.
pub(crate) fn reflex_sleep(frame: u64) -> i32 {
    let (Some(sl), Some(sleep)) = (SL.get(), FUNCTIONS.get().and_then(|f| f.reflex_sleep)) else { return -1 };
    let Some(token) = frame_token(sl, index(frame)) else { return -1 };
    // SAFETY: a live frame token.
    unsafe { sleep(token) }
}

/// `slPCLSetMarker` of `kind` (NVAPI's numbering) for frame `frame`.
pub(crate) fn pcl_marker(frame: u64, kind: u32) -> i32 {
    let (Some(sl), Some(marker)) = (SL.get(), FUNCTIONS.get().and_then(|f| f.pcl_set_marker)) else { return -1 };
    let Some(token) = frame_token(sl, index(frame)) else { return -1 };
    // SAFETY: a live frame token.
    unsafe { marker(kind, token) }
}

// Frame generation at the present.

#[derive(Default)]
struct State {
    /// Frame generation on, and the frames generated to each it was asked.
    on: bool,
    generated: u32,
    /// The most the card generates, as DLSS-G said (0 not asked yet).
    most: u32,
    /// Native DXGI format last passed as `DlssgOptions::hud_less_buffer_format`
    /// (0 while no HUD-less buffer has been seen).
    hudless_format: u32,
    /// Native DXGI format last passed as `DlssgOptions::ui_buffer_format`
    /// (0 while no separate UI colour+alpha buffer has been seen).
    ui_format: u32,
    /// True if `slDLSSGSetOptions` rejected `enable_user_interface_recomposition`.
    ui_recomp_rejected: bool,
    /// True once a `BUFFER_HUDLESS_COLOR` tag has been handed to Streamline, so
    /// frames without one explicitly clear it with a null tag.
    hudless_seen: bool,
    /// True once a `BUFFER_UI_COLOR_AND_ALPHA` tag has been handed to Streamline.
    ui_seen: bool,
    /// The input copies tagged last: kept until a later present.
    kept: Vec<Box<dyn std::any::Any + Send>>,
    /// Render, motion-vector and output sizes of the last usable present.
    previous_sizes: Option<[[u32; 2]; 3]>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static FG_PER: AtomicU32 = AtomicU32::new(1);
static FG_STATUS: AtomicU32 = AtomicU32::new(0);
static TAGGED: AtomicU64 = AtomicU64::new(0);
static HUDLESS_TAGGED: AtomicU64 = AtomicU64::new(0);
static UI_TAGGED: AtomicU64 = AtomicU64::new(0);
static UNTAGGED: AtomicU64 = AtomicU64::new(0);
static SHOWN: AtomicU64 = AtomicU64::new(0);
static PRESENTS: AtomicU64 = AtomicU64::new(0);

/// Whether Streamline's dedicated UI recomposition (`enableUserInterfaceRecomposition`)
/// is requested when both `BUFFER_HUDLESS_COLOR` and `BUFFER_UI_COLOR_AND_ALPHA`
/// are tagged (`LARP_SL_UI_RECOMP=0` disables it while keeping UI alpha tagging).
fn ui_recomposition_allowed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_SL_UI_RECOMP")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

/// Before the present of frame `frame` (its Reflex number) of a picture of
/// `size` (the back buffer's): the frame's constants and tags (including
/// `BUFFER_HUDLESS_COLOR` and `BUFFER_UI_COLOR_AND_ALPHA` when present and
/// matching `size`), and frame generation switched as the layer's setting asks.
/// Call only on a swap chain that is Streamline's ([`live`]).
pub(crate) fn before_present(
    frame: u64,
    size: [u32; 2],
    hudless: Option<ID3D12Resource>,
    hudless_keep: Option<crate::hudless::HudlessCopy>,
    ui: Option<ID3D12Resource>,
) {
    if !live() {
        return;
    }
    let (Some(sl), Some(functions)) = (SL.get(), FUNCTIONS.get()) else { return };
    PRESENTS.fetch_add(1, Relaxed);
    let wanted = crate::dlssfg::asked_count();
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = state.get_or_insert_with(State::default);
    let match_size = |tex: ID3D12Resource| {
        // SAFETY: a live texture from `crate::hudless`.
        let desc = unsafe { tex.GetDesc() };
        ([desc.Width as u32, desc.Height] == size).then_some((tex, desc.Format.0 as u32))
    };
    let hudless = hudless.filter(|_| wanted != 0).and_then(match_size);
    let ui = ui.filter(|_| wanted != 0 && hudless.is_some()).and_then(match_size);
    let inputs = crate::dlssfg::for_streamline(wanted != 0 && frame != 0);
    let previous_sizes = state.previous_sizes.take();
    if frame == 0 {
        // Reflex is not active: no frame number, no markers, no generation.
        if wanted != 0 {
            once!(warn, "Streamline: a present without a Reflex frame number (Reflex refused?): frame generation needs Reflex");
        }
        switch(functions, state, false, wanted, size, state.hudless_format, state.ui_format);
        return;
    }
    let Some(token) = frame_token(sl, index(frame)) else {
        once!(warn, frame, "Streamline: no frame token");
        switch(functions, state, false, wanted, size, state.hudless_format, state.ui_format);
        return;
    };
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    let sizes = inputs.as_ref().map(|f| [f.render, f.vectors_size, size]);
    let tagged = inputs.as_ref().is_some_and(|f| {
        let constants = f.constants(previous_sizes != sizes);
        let mut depth = abi::Resource::texture(f.depth.as_raw(), INPUT_STATE);
        let mut vectors = abi::Resource::texture(f.vectors.as_raw(), INPUT_STATE);
        let mut hudless_res = hudless.as_ref().map(|(tex, _)| abi::Resource::texture(tex.as_raw(), INPUT_STATE));
        let mut ui_res = ui.as_ref().map(|(tex, _)| abi::Resource::texture(tex.as_raw(), INPUT_STATE));
        let mut tags = Vec::with_capacity(4);
        tags.push(abi::ResourceTag::new(&mut depth, abi::BUFFER_DEPTH, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(f.render)));
        tags.push(abi::ResourceTag::new(&mut vectors, abi::BUFFER_MOTION_VECTORS, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(f.vectors_size)));
        if let Some(res) = hudless_res.as_mut() {
            tags.push(abi::ResourceTag::new(res, abi::BUFFER_HUDLESS_COLOR, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(size)));
        } else if state.hudless_seen {
            tags.push(abi::ResourceTag::new(
                std::ptr::null_mut(),
                abi::BUFFER_HUDLESS_COLOR,
                abi::VALID_UNTIL_PRESENT,
                abi::Extent::sized(size),
            ));
        }
        if let Some(res) = ui_res.as_mut() {
            tags.push(abi::ResourceTag::new(res, abi::BUFFER_UI_COLOR_AND_ALPHA, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(size)));
        } else if state.ui_seen {
            tags.push(abi::ResourceTag::new(
                std::ptr::null_mut(),
                abi::BUFFER_UI_COLOR_AND_ALPHA,
                abi::VALID_UNTIL_PRESENT,
                abi::Extent::sized(size),
            ));
        }
        let tagged = tag_frame(
            // SAFETY: constants for this frame and viewport.
            || unsafe { (sl.set_constants)(&constants, token, &viewport) },
            // SAFETY: tags of live textures of ours in their state of rest;
            // the lists that wrote them were submitted before this present.
            || unsafe { (sl.set_tag_for_frame)(token, &viewport, tags.as_ptr(), tags.len() as u32, std::ptr::null_mut()) },
        );
        if tagged {
            if let Some((_, format)) = &hudless {
                state.hudless_seen = true;
                HUDLESS_TAGGED.fetch_add(1, Relaxed);
                once!(
                    info,
                    size = ?size,
                    format = *format,
                    "Streamline: the first frame with HUD-less colour tagged (BUFFER_HUDLESS_COLOR)"
                );
            }
            if let Some((_, format)) = &ui {
                state.ui_seen = true;
                UI_TAGGED.fetch_add(1, Relaxed);
                once!(
                    info,
                    size = ?size,
                    format = *format,
                    "Streamline: the first frame with UI colour and alpha tagged (BUFFER_UI_COLOR_AND_ALPHA)"
                );
            }
            once!(
                info,
                render = ?f.render,
                motion_vectors = ?f.vectors_size,
                back_buffer = ?size,
                camera = f.has_camera(),
                near = constants.camera_near,
                far = constants.camera_far,
                fov = constants.camera_fov,
                depth_inverted = constants.depth_inverted,
                jitter = ?constants.jitter_offset,
                mvec_scale = ?constants.mvec_scale,
                "Streamline: the first frame with depth and motion vectors tagged"
            );
        }
        tagged
    });
    if !tagged && state.on {
        // A menu, load or rejected input invalidates the previous tags.
        let mut tags = Vec::with_capacity(4);
        for kind in [abi::BUFFER_DEPTH, abi::BUFFER_MOTION_VECTORS] {
            tags.push(abi::ResourceTag::new(std::ptr::null_mut(), kind, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(size)));
        }
        if state.hudless_seen {
            tags.push(abi::ResourceTag::new(
                std::ptr::null_mut(),
                abi::BUFFER_HUDLESS_COLOR,
                abi::VALID_UNTIL_PRESENT,
                abi::Extent::sized(size),
            ));
        }
        if state.ui_seen {
            tags.push(abi::ResourceTag::new(
                std::ptr::null_mut(),
                abi::BUFFER_UI_COLOR_AND_ALPHA,
                abi::VALID_UNTIL_PRESENT,
                abi::Extent::sized(size),
            ));
        }
        // SAFETY: null tags.
        unsafe { (sl.set_tag_for_frame)(token, &viewport, tags.as_ptr(), tags.len() as u32, std::ptr::null_mut()) };
    }
    if tagged { &TAGGED } else { &UNTAGGED }.fetch_add(1, Relaxed);
    let hudless_format = hudless.as_ref().map(|(_, format)| *format).unwrap_or(state.hudless_format);
    let ui_format = ui.as_ref().map(|(_, format)| *format).unwrap_or(state.ui_format);
    let hudless_tex = hudless.map(|(tex, _)| tex);
    let ui_tex = ui.map(|(tex, _)| tex);
    if let Some(f) = inputs {
        let kept: Box<dyn std::any::Any + Send> = Box::new((f.keep, hudless_tex, hudless_keep, ui_tex));
        state.kept.push(kept);
        let keep_limit = kept_limit(buffers());
        while state.kept.len() > keep_limit {
            let old = state.kept.remove(0);
            crate::host::retire(old);
        }
    }
    switch(functions, state, tagged, wanted, size, hudless_format, ui_format);
    if tagged && state.on {
        state.previous_sizes = sizes;
    }
}

/// Keeps enough prior tagged input textures alive to cover the proxy
/// swapchain depth plus two frames in flight.
fn kept_limit(swapchain_buffers: u32) -> usize {
    (swapchain_buffers as usize).saturating_add(2)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OptionsKey {
    on: bool,
    generated: u32,
    hudless_format: u32,
    ui_format: u32,
}

/// Decides whether `slDLSSGSetOptions` must be called and which
/// `hud_less_buffer_format` / `ui_buffer_format` to advertise: keeps the last
/// seen formats across frames that momentarily lack a capture (menus, loads)
/// so options do not flap, while updating once a real format arrives or changes.
fn options_need_update(current: OptionsKey, requested: OptionsKey) -> (bool, u32, u32) {
    let desired_hudless =
        if requested.on && requested.hudless_format != 0 { requested.hudless_format } else { current.hudless_format };
    let desired_ui = if requested.on && requested.ui_format != 0 { requested.ui_format } else { current.ui_format };
    let changed = requested.on != current.on
        || requested.generated != current.generated
        || (requested.on && (desired_hudless != current.hudless_format || desired_ui != current.ui_format));
    (changed, desired_hudless, desired_ui)
}

fn tag_frame(set_constants: impl FnOnce() -> i32, set_tags: impl FnOnce() -> i32) -> bool {
    let code = set_constants();
    if code != abi::RESULT_OK {
        once!(warn, "Streamline: slSetConstants: {} ({code})", abi::result_name(code));
        return false;
    }
    let code = set_tags();
    if code != abi::RESULT_OK {
        once!(warn, "Streamline: slSetTagForFrame: {} ({code})", abi::result_name(code));
    }
    code == abi::RESULT_OK
}

fn switch(
    functions: &Functions,
    state: &mut State,
    on: bool,
    wanted: u32,
    size: [u32; 2],
    hudless_format: u32,
    ui_format: u32,
) {
    let Some(set_options) = functions.dlssg_set_options else { return };
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    let on = on && wanted != 0;
    let use_recomp = |h_fmt: u32, u_fmt: u32, rejected: bool| -> bool {
        h_fmt != 0 && u_fmt != 0 && !rejected && ui_recomposition_allowed()
    };
    if on && state.most == 0 {
        let mut options = abi::DlssgOptions::new(abi::DLSSG_ON);
        options.num_back_buffers = buffers();
        options.color_width = size[0];
        options.color_height = size[1];
        options.hud_less_buffer_format = hudless_format;
        options.ui_buffer_format = ui_format;
        options.enable_user_interface_recomposition =
            abi::boolean(use_recomp(hudless_format, ui_format, state.ui_recomp_rejected));
        let mut s = abi::DlssgState::default();
        // SAFETY: a structure to fill, options informing the estimate.
        let code = functions.dlssg_get_state.map_or(-1, |get| unsafe { get(&viewport, &mut s, &options) });
        state.most = if code == 0 { s.num_frames_to_generate_max.clamp(1, 5) } else { 1 };
        tracing::info!(most = state.most, code, "Streamline: DLSS Frame Generation: most frames generated to each on this card");
    }
    let generated = if on { wanted.min(state.most.max(1)) } else { 0 };
    let (changed, desired_hudless, desired_ui) = options_need_update(
        OptionsKey {
            on: state.on,
            generated: state.generated,
            hudless_format: state.hudless_format,
            ui_format: state.ui_format,
        },
        OptionsKey { on, generated, hudless_format, ui_format },
    );
    if !changed {
        return;
    }
    let try_set = |enable: bool, gen_count: u32, recomp: bool| -> i32 {
        let mut options = abi::DlssgOptions::new(if enable { abi::DLSSG_ON } else { abi::DLSSG_OFF });
        options.num_frames_to_generate = gen_count.max(1);
        options.flags = abi::DLSSG_RETAIN_RESOURCES_WHEN_OFF;
        options.num_back_buffers = buffers();
        options.color_width = size[0];
        options.color_height = size[1];
        options.hud_less_buffer_format = desired_hudless;
        options.ui_buffer_format = desired_ui;
        options.enable_user_interface_recomposition = abi::boolean(recomp);
        options.on_error_callback = Some(present_error);
        // SAFETY: filled options for viewport 0, on the presenting thread.
        unsafe { set_options(&viewport, &options) }
    };
    let mut recomp = use_recomp(desired_hudless, desired_ui, state.ui_recomp_rejected);
    let mut code = try_set(on, generated, recomp);
    if on && recomp && code != abi::RESULT_OK && code != abi::RESULT_WARN_OUT_OF_VRAM {
        tracing::warn!(
            code,
            result = abi::result_name(code),
            "Streamline: slDLSSGSetOptions rejected UI recomposition; retrying with UI alpha tagging alone"
        );
        state.ui_recomp_rejected = true;
        recomp = false;
        code = try_set(on, generated, false);
    }
    tracing::info!(
        on,
        times = if on { generated + 1 } else { 1 },
        hudless_format = desired_hudless,
        ui_format = desired_ui,
        ui_recomposition = recomp,
        code,
        result = abi::result_name(code),
        "Streamline: DLSS Frame Generation switched"
    );
    if code == abi::RESULT_OK || code == abi::RESULT_WARN_OUT_OF_VRAM {
        state.on = on;
        state.generated = generated;
        state.hudless_format = desired_hudless;
        state.ui_format = desired_ui;
        if !on {
            FG_PER.store(1, Relaxed);
        }
    }
}

unsafe extern "C" fn present_error(error: *const i32) {
    // SAFETY: the error for the call.
    let code = unsafe { error.as_ref() }.copied().unwrap_or(0);
    once!(warn, hresult = format_args!("{:#x}", code as u32), "Streamline: DLSS Frame Generation: a present failed");
}

/// After the present: what DLSS-G says it showed.
pub(crate) fn after_present() {
    if !live() {
        return;
    }
    let Some(get_state) = FUNCTIONS.get().and_then(|f| f.dlssg_get_state) else { return };
    let on = STATE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|s| s.on);
    if !on {
        return;
    }
    let mut state = abi::DlssgState::default();
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    // SAFETY: a structure to fill, no options.
    let code = unsafe { get_state(&viewport, &mut state, std::ptr::null()) };
    if code != 0 {
        return;
    }
    FG_PER.store(state.num_frames_actually_presented.max(1), Relaxed);
    SHOWN.fetch_add(u64::from(state.num_frames_actually_presented), Relaxed);
    let before = FG_STATUS.swap(state.status, Relaxed);
    if state.status != before {
        tracing::warn!(
            status = format_args!("{:#x}", state.status),
            "Streamline: DLSS Frame Generation status changed (0 ok, 1 output too small, 2 Reflex not seen, 4 HDR format, 8 constants invalid, 16 back buffer index not asked)"
        );
    }
}

/// Before the swap chain's buffers are made again: frame generation off
/// (asked on again at the next present).
pub(crate) fn resizing() {
    if !live() {
        return;
    }
    let Some(set_options) = FUNCTIONS.get().and_then(|f| f.dlssg_set_options) else { return };
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = state.as_mut().filter(|s| s.on) {
        let options = abi::DlssgOptions::new(abi::DLSSG_OFF);
        let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
        // SAFETY: filled options.
        unsafe { set_options(&viewport, &options) };
        s.on = false;
        s.generated = 0;
        s.hudless_format = 0;
        s.ui_format = 0;
        s.previous_sizes = None;
        FG_PER.store(1, Relaxed);
    }
}

/// Frames shown for each of the title's, as DLSS-G last said (1: none
/// generated).
pub fn shown_per_frame() -> u32 {
    if live() { FG_PER.load(Relaxed) } else { 1 }
}

/// For the layer's menu: what Streamline does, or why it does not.
pub(crate) fn status() -> Option<String> {
    if !backend_streamline() {
        return None;
    }
    if let Some(why) = WHY_NOT.get() {
        return Some(format!("Streamline: {why}."));
    }
    if !live() {
        return Some("Streamline: not in (see the log).".to_owned());
    }
    let state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    Some(match state.as_ref() {
        Some(s) if s.on => format!("DLSS-G through Streamline: {}x (shown {}x).", s.generated + 1, FG_PER.load(Relaxed)),
        _ => "DLSS-G through Streamline: off (on at the next frame with the upscaler's inputs).".to_owned(),
    })
}

/// A line for the frame-rate report.
#[allow(dead_code)]
pub(crate) fn line(frames: f64) {
    if !live() {
        return;
    }
    let presents = PRESENTS.swap(0, Relaxed);
    if presents == 0 {
        return;
    }
    tracing::debug!(
        "  Streamline frame generation: {presents} presents ({:.2} per title frame), {} tagged ({} hudless, {} ui), {} without inputs, {} frames shown by DLSS-G, status {:#x}",
        presents as f64 / frames.max(1.0),
        TAGGED.swap(0, Relaxed),
        HUDLESS_TAGGED.swap(0, Relaxed),
        UI_TAGGED.swap(0, Relaxed),
        UNTAGGED.swap(0, Relaxed),
        SHOWN.swap(0, Relaxed),
        FG_STATUS.load(Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_requires_constants_and_resource_tags_from_the_same_frame() {
        assert!(!tag_frame(|| -1, || panic!("must not submit tags if constants were refused")));
        assert!(!tag_frame(|| abi::RESULT_OK, || -1));
        assert!(tag_frame(|| abi::RESULT_OK, || abi::RESULT_OK));
    }

    #[test]
    fn hudless_rest_state_matches_streamline_input_state() {
        assert_eq!(crate::hudless::REST.0 as u32, INPUT_STATE);
    }

    #[test]
    fn options_update_on_first_hudless_and_ui_formats_without_flapping_on_missing_frames() {
        let k = |on, generated, hudless_format, ui_format| OptionsKey {
            on,
            generated,
            hudless_format,
            ui_format,
        };
        assert_eq!(options_need_update(k(false, 0, 0, 0), k(true, 1, 0, 0)), (true, 0, 0));
        assert_eq!(options_need_update(k(true, 1, 0, 0), k(true, 1, 28, 28)), (true, 28, 28));
        assert_eq!(options_need_update(k(true, 1, 28, 28), k(true, 1, 28, 28)), (false, 28, 28));
        assert_eq!(options_need_update(k(true, 1, 28, 28), k(true, 1, 0, 0)), (false, 28, 28));
        assert_eq!(options_need_update(k(true, 1, 28, 28), k(true, 1, 24, 28)), (true, 24, 28));
        assert_eq!(options_need_update(k(true, 1, 28, 28), k(false, 0, 28, 28)), (true, 28, 28));
        assert_eq!(options_need_update(k(false, 0, 28, 28), k(false, 0, 0, 0)), (false, 28, 28));
    }

    #[test]
    fn kept_limit_scales_with_swapchain_buffers_and_saturates() {
        assert_eq!(kept_limit(0), 2);
        assert_eq!(kept_limit(2), 4);
        assert_eq!(kept_limit(4), 6);
        assert_eq!(kept_limit(u32::MAX), (u32::MAX as usize).saturating_add(2));
    }

    #[test]
    fn suppresses_only_wine_rsync_dynamic_mfg_noise() {
        assert!(is_wine_rsync_mfg_noise(
            "[20-14-47][streamline][error][tid:612][3s:687ms:391us]rsync.cpp:660[setDynamicMFGParams] RSYNC: setDynamicMFGParams failed with status 1"
        ));
        assert!(!is_wine_rsync_mfg_noise(
            "generic.cpp:1408[setReflexSyncFG] NvAPI_D3D_SetReflexSync(...) failed error -3"
        ));
        assert!(!is_wine_rsync_mfg_noise(
            "sl.dlss_g: DLSS Frame Generation present failed"
        ));
    }
}
