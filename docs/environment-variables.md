# CLI Commands & Environment Variables Reference

---

## 1. CLI Subcommands (`larp.exe`)

| Command | Description |
|---|---|
| `larp.exe run "<game_exe>" --execute [--console series-x\|series-s] [--stream-budget <MB>]` | Runs the title (normally invoked via `series-s.cmd` / `series-x.cmd`). |
| `larp.exe nv-profile` | Shows the current NVIDIA driver shader heap (`0x001ABC0F`) setting for `larp.exe` (no Admin needed). |
| `larp.exe nv-profile --mb 2048` *(or `1024`)* | Creates/updates the `"Larp (shader heap)"` NVIDIA driver profile (run from **Administrator** PowerShell/CMD). |
| `larp.exe nv-profile --remove` | Removes the `"Larp (shader heap)"` NVIDIA profile (requires Administrator). |
| `larp.exe zip-logs` | Bundles `logs/*.log`, `options.ini`, `controls.ini`, `crashes.log`, and `settings.ini` into `Larp\logs\larp-logs-<timestamp>.zip` with your Windows username stripped out. |
| `larp.exe config` | Displays active `LARP_GAME_DIR`, `LARP_CACHE_DIR`, and `LARP_DATA_DIR` paths. |

---

## 2. Environment Variables (`LARP_*`)

Set these in `Larp\bin\launch.ps1` (or in your shell before running `larp.exe run`):

### Input, Mouse & DualSense
| Variable | Values | Default | Description |
|---|---|---|---|
| `LARP_CONTROLS` | `auto`, `mnk`, `pad` | `auto` | `mnk` forces PC Mouse & Keyboard mode; `pad` disables Raw Input mouse capture; `auto` uses KB+M until a gamepad is used. |
| `LARP_MOUSE_SENS` | float (e.g. `1.0`, `1.5`) | `1.0` | Mouse look sensitivity multiplier (can also be set in `controls.ini`). |
| `LARP_MOUSE_INVERT_Y` | `0`, `1` | `0` | Inverts vertical mouse look when `1`. |
| `LARP_WHEEL_SCROLL_INVERT` | `0`, `1` | `0` | Inverts scroll-wheel weapon/radio cycling direction. |
| `LARP_VEHICLE_AUTO_CENTER` | `0`, `1` | `1` | Set `0` to disable camera auto-center nudge behavior. |
| `LARP_PROMPTS` | `auto`, `playstation`, `keys`, `xbox` | `auto` | In-game button icon style (`auto` = PlayStation symbols if DualSense/DS4 connected; `keys` = PC keyboard key caps). |
| `LARP_DS_TRIGGERS` | `0`, `1` | `0` (`1` in `launch.ps1`) | Enables DualSense adaptive triggers over USB & Bluetooth. |
| `LARP_DS_TRIGGER_RUMBLE` | `0`, `1` | `0` | Mirrors controller rumble onto DualSense triggers. |
| `LARP_DS_LIGHTBAR` | `RRGGBB` hex or `off` | blue | Custom DualSense LED lightbar color (e.g. `FF0080`) or `off`. |

### Display, HDR, Upscaling & Frame Generation
| Variable | Values | Default | Description |
|---|---|---|---|
| `LARP_DISPLAY_MODE` | `windowed`, `borderless`, `fullscreen` | `windowed` | Automatically enters Borderless or Exclusive Fullscreen at startup. |
| `LARP_DISPLAY_REFRESH` | `<Hz>` (`24..500`) | desktop | Target refresh rate when `LARP_DISPLAY_MODE=fullscreen`. |
| `LARP_DARK_TITLE` | `auto`, `1`, `0` | `auto` | Applies Windows 10/11 dark title bar (`auto` follows system theme). |
| `LARP_EXPOSURE` | `-2.0` .. `+2.0` | `0.0` | Live brightness offset in EV (also adjustable live in the `F10` menu). |
| `LARP_HDR` | `0`, `1` | `0` | Enables native HDR10 (`DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`) when Windows HDR is on. |
| `LARP_HDR_MAX_NITS` | `200..10000` | EDID | Overrides display peak luminance reported to the title in HDR10 mode. |
| `LARP_HDR_PAPER_WHITE` | `80..500` | `150` | SDR HUD / UI brightness in nits when `LARP_HDR=1`. |
| `LARP_MFG_UNLOCKER` | `0`, `1` | `0` | Loads `winmm.dll` from `mfg\` before D3D12/NGX init to unlock DLSS Frame Gen on RTX 30-series GPUs. |
| `LARP_MFG_UNLOCKER_DLL` | `<path>` | unset | Explicit path to MFGUnlocker `winmm.dll`. |
| `LARP_CVV` | `0`, `1`, `off`, `on` | `0` (`off`) | Opt-in NVIDIA NVAPI CPU-Visible VRAM (CVV) for NVIDIA GPUs with Resizable BAR / expanded BAR1 (> 256 MiB) when D3D12 `GPU_UPLOAD` is unavailable (e.g. RTX 20 Turing or Windows 10 / pre-24H2 RTX 30/40/50; also toggleable in `F10` -> `nvapi_cvv`, applies on next start). |
| `LARP_FG_HUDLESS` | `0`, `off`, `false`, `no` to disable | on | Frame generation excludes the title's interface (DLSS-G `HUDLess` / FSR `HUDLessColor`) by capturing the frame before the UI composite. Set to `0` only if that capture misbehaves; frame generation then works as before it existed. |
| `LARP_MOUSE_CAMERA` | `direct`, `1`, `native` | unset (right stick) | Opt-in direct 1:1 mouse camera (no stick deadzone/smoothing) ported from Darner; `LARP_MOUSE_CAMERA_SENS` sets radians per mouse count (default `0.0015`). |
| `LARP_MAP_MOUSE` | `0` to disable | on (mouse & keyboard) | Mouse on the world map: click = waypoint, drag = pan, wheel = zoom, right click = back. |
| `LARP_FIRST_PERSON` | `0`, `1` | `0` | The title's own first-person view (also the `F10` `first_person` row and `F7` in game). Game build 1.0.2.1 only. |
| `LARP_TURN_LIMIT` | `1` | unset | Leaves the title's limit on the camera's turn between two frames in place (escape hatch). Without it the limit is removed so motion vectors follow fast camera turns accurately. |
| `LARP_EXIT_GAME` | `0` | unset (on) | Pause menu → **Game** shows the title's own **Exit** item (hidden on consoles); after its "Quit Game" warning the run ends as the window's close button ends it (suspended, pipeline cache saved) instead of the scripts loading the last save. `0` leaves both to the title. Game build 1.0.2.1 only. |

### Mods, AMD Workarounds, Performance & Diagnostics
| Variable | Values | Default | Description |
|---|---|---|---|
| `LARP_NO_MODS` | `0`, `1` | `0` | Skips loading `.dll`/`.asi` files from `mods\` when `1`. |
| `LARP_DENORMALS` | `keep` | flushed | The game's threads (and the XMA decoder) run with denormal floats flushed to zero (MXCSR FTZ/DAZ), as on the console. Without it the game's audio decays into denormals that are 10–100× slower to compute: CPU time climbs over a session and after 20–30 minutes the sound crackles. `keep` turns it off (for comparison only). |
| `LARP_HOST_NAME` | `<file name>` (e.g. `host.exe`) | unset | From the start of `run --execute` until the mods are loaded (a `winmm.dll` proxy beside `larp.exe`, MFG Unlocker, `mods\`; a library loaded early, such as NVIDIA's, can pull the proxy in on its own), the process' main module goes by this file name, in the same folder, for mods that only start in a host program they know (`GetModuleFileNameW(NULL)` in their `DllMain`). Put back right after, so larp's own path is unchanged. `winmm.dll` is delay-loaded, so a proxy beside `larp.exe` is loaded by full path at that point instead of at process start; the log and the run summary name the `winmm.dll` in use. |
| `LARP_TRAINER` | `0`, `1` | `0` | Maps Z-ROX shared controller-hold page at `0x5A52_4F58_0000`. |
| `LARP_AMD_GLASS_PREPASS` | `0`, `1` | `0` | Keeps breakable-glass shader `cad3ecfdcdcf2a7d` on AMD GPUs when `1` (skipped by default on AMD to prevent `amdxc64` crash). |
| `LARP_LEAVE_OUT` | `<hash1>,<hash2>` | unset | Comma-separated 16-hex-char shader hashes whose pipelines should be skipped. |
| `LARP_PRELOAD_THREADS` | `low`, `medium`, `high`, `max`, `<1..32>` | `high` (75%) | Worker thread count for background shader/pipeline compilation. |
| `LARP_PIPELINE_WAIT_MS` | `<ms>` (e.g. `8`) | `0` (off) | Opt-in per-frame wait budget (ms) for non-lasting graphics pipelines to eliminate shader-compilation hitches while driving. |
| `LARP_SENDPREP` | `0`, `1` | `0` (off) | Opt-in group-wise submission pipelining (`sendprep`): splits large closed title submissions into two groups under one submission lock hold so the GPU starts earlier groups while later groups prepare. |
| `LARP_KEEP_USED` | `0`, `1` | `1` (on) | Graphics pipelines a draw asked for in an earlier run (their keys are kept in `used-pipelines.txt` in the pipelines' cache folder, written as they are first drawn with) are made at the menu with the listed ones and kept, so their first draw of a run does not wait for them. `0` = as before: every unasked graphics pipeline with a blob is released at the menu and made again at its first draw. |
| `LARP_LANGUAGE` | `auto`, `en`, `de`, `fr`, `es`, `pl`, `pt-BR`, `tr`, `zh-CN`, `zh-TW` | `auto` (OS UI) | UI/overlay/CLI language (also switchable live in the `F10` menu or via `--lang`). |
| `LARP_DSTORAGE_WORKERS` | `auto`, `<1..64>` | logical cores (-2 on ≥6) | Worker thread count for DirectStorage decompression. `auto`: a quarter of the logical cores, 2 to 8 (fewer workers contending with the frame's threads where they share one cache). |
| `LARP_DSTORAGE_PRIORITY` | `-2..2` | `0` (normal) | Thread priority of the DirectStorage workers (Win32 `THREAD_PRIORITY`: `-2` lowest of the range, `0` normal, `2` highest). |
| `LARP_DSTORAGE_BUFFERS` | `0` | on | Each DirectStorage worker keeps up to three read buffers (32 MiB at most each) between requests instead of allocating a zeroed one each time. `0` = allocate each time. |
| `LARP_DSTORAGE_BUFFER_BUDGET` | `<MiB>`, `0` | `256` | The most all DirectStorage workers keep in such buffers together. `0` = no bound. |
| `LARP_DSTORAGE_IO` | `one`, `handles`, `overlapped`, `direct` | `one` | How the DirectStorage workers read the title's archives. `one`: every worker through the title's own handle (default). `handles`: a handle for each worker (`ReOpenFile`). `overlapped`: one overlapped handle. `direct`: unbuffered sector-aligned reads (`FILE_FLAG_NO_BUFFERING`) past the file cache. |
| `LARP_DSTORAGE_STAGING_MB` | `<16..512>` | `32` | DirectStorage staging buffer size in MiB for fast NVMe drives. |
| `LARP_NO_ADVISOR` | `0`, `1` | `0` | Silences startup NVIDIA shader heap and XMP/EXPO RAM speed warnings. |
| `LARP_D3D12_DEBUG` | `0`, `1` | `0` | Enables the Windows D3D12 debug layer (requires Graphics Tools optional feature). |
| `LARP_KEEP_GAME_TAA` | `1` / `true` / `on` / `yes` | off | Keeps the title's built-in TAA pass enabled when DLSS or FSR is active instead of bypassing it (`taa=0`) to prevent double temporal filtering. |
| `LARP_RR` | `0`, `1` | `0` | NVIDIA only: DLSS Ray Reconstruction (`nvngx_dlssd.dll` in the DLSS folder) in place of DLSS Super Resolution where DLSS answers the title's upscaler. Its guides (diffuse and specular albedo, normals, roughness) are made from the title's G-buffer pass; until they are all found, or when the colour is not HDR, the frame is upscaled by DLSS SR and the log says which input is missing. The title's own ray-tracing denoisers stay on (Ray Reconstruction runs on top of them). Ported from Darner PR #431. |
| `LARP_RR_CAMERA` | `0` to disable | on | Ray Reconstruction gets the title's camera matrices from the reflections' per-view constants; `0` passes an identity camera instead. |
| `LARP_MEMORY_ORPHANS` | `0`, `1` | `0` | When `1`, releases numbered title-memory copies (`memory.rs`) held only by the directory table after `IDLE_FRAMES` frames (`#468`), preventing long-session host buffer retention. |
| `LARP_OWNERLESS_VIEWS` | `<n>`, `0` | `1048576` | How many view-table entries with no resource to free them are kept. A placed view that no longer fits a shape record becomes one, and nothing else frees it: about 15,000 a second once the shapes are full, 16.7 GB after 70 minutes, and the frame time doubles. `0` keeps them all, as before. The oldest past the cap are dropped. A slot still naming a dropped entry reads as no view until the title writes that slot again. |
| `LARP_KEPT_MIPS_MB` | `<MiB>` | unset (as much as the card's budget leaves) | The most memory of the card the store of kept texture mip levels may hold. Unset, kept levels are only dropped when the texture heaps have less free space than the budget asks for, and that free space counts holes a texture may not fit (#889: growth to the ceiling on 8-12 GB cards). `512` is a reasonable value to try on such a card; too low and textures are read again when an area is revisited. |
| `LARP_FEED_DIRECT` | `1`, `on`, `true`, `yes` to enable | `0` (off) | Opt-in: the fed graphics heap's card buffer is placed in a D3D12 `GPU_UPLOAD` heap and mapped once, and each heap announcement writes the title's bytes straight into it on the announcing thread, instead of staging them in upload memory and copying them on the copy queue at the next submission. Needs `GPU_UPLOAD` heaps (e.g. Windows 11 24H2+ or vkd3d-proton with Resizable BAR); without them, or if the buffer cannot be mapped, the feed copies as before (NVAPI CVV is not used for this). Takes effect on restart. |
| `LARP_OWNED_DIRECT` | `1`, `on`, `true`, `yes` to enable | `0` (off) | Opt-in: buffer objects (`bufobj`) and non-readback taken buffers (`wcheap`) are placed directly in D3D12 `GPU_UPLOAD` heaps (`D3D12_HEAP_FLAG_CREATE_NOT_ZEROED`, 1 GiB budget cap) and written straight into write-combined card memory with `_mm_sfence()` instead of staging through `copy_queue`, while small `pieces` uploads (<= 64 KiB) are inlined onto the graphics queue with a trailing `SYNC_COPY` Enhanced Barrier. Excludes readback objects, alias-pool buffers, and NVAPI CVV; falls back automatically to `copy_queue` when `GPU_UPLOAD` is unavailable or the budget is reached. Takes effect on restart. |
| `LARP_SL_UI_RECOMP` | `0`, `off`, `false`, `no` to disable | `1` (on) | Streamline DLSS-G only (`#1971`): enables `enableUserInterfaceRecomposition` when both `BUFFER_HUDLESS_COLOR` and `BUFFER_UI_COLOR_AND_ALPHA` are tagged (with automatic retry without UIR if rejected). Set `0` to keep UI alpha tagging alone. |
