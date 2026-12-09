# Standalone Snow & Blizzard Mod (`feat/snow-and-blizzard`)

> [中文版说明 (`SNOW_MOD.zh-CN.md`)](SNOW_MOD.zh-CN.md)

> [!WARNING]
> **Experimental / Work-in-Progress & Platform Testing Notice**
> - **The snow, ground accumulation, and blizzard system is currently INCOMPLETE (WIP / experimental preview).**
>   - On **soft deformable terrain** (beach sand, mud, dirt, grass), native `CSnowTracks` 3D vertex deformation creates real snow trenches.
>   - On **rigid paved asphalt roads**, current `Plan A` uses a deferred G-Buffer snow overlay + 24-step POM footprint/tire-rut shading — it **cannot yet physically raise road snow geometry to submerge character legs or vehicle wheels**. A deeper true-3D physical snow overhaul is planned for the future.
> - **Linux-Only Tested**: Built and verified **only on Linux** (Wayland / Proton + vkd3d-proton + NVIDIA RTX 5090, 4K DLSS Quality + Hardware DXR + HDR10 + DLSS 4X FG). **Native Windows and AMD GPUs have NOT been tested.**

---

## What This Standalone Branch Changes

Built cleanly on top of upstream `larpcity/larp` `main` (`b82c6f8a`) with **zero dependency on any F6 trainer UI, custom font overlay, or native-call bridge**:

1. **Minimal Host Integration (4 tiny touchpoints + `crates/larp-gpu/src/snow/`)**
   - `crates/larp-gpu/src/snow/trail.rs`: 36 KiB 8-slot lock-free GPU ring (`"SNO2"` control header + 8 × 4 KiB immutable `"SNOW"` snapshots) bound once per view heap at fixed slot `dynamic_base + 2` (`HEAP_VIEW_SLOT + 2u`).
   - `crates/larp-gpu/src/snow/mod.rs`: Standalone build-hash-gated + image-bounds-checked + AOB-verified snow/blizzard controller (`CFallenSnow` Pass 4, `CSnowTracks` 3D soft-terrain deformation, Hurricane weather backing matched strictly by hash, player/vehicle world position tracking, and exact vanilla restore including wetness on disable).
   - Zero title-memory writes while turned Off (`LARP_SNOW_PRESET=off`, default); `CFallenSnow` Pass 4 is not dispatched (`0.00 ms`), and if the optional `76cf21306691cd0c` replacement is installed it performs two dependent `Load4` ring-header reads (control slot + active header) and skips all snowfall shading when `snowFall <= 0.01`.
2. **Pure-Text HLSL Shaders (`shaders/snow-enhanced/`)**
   - `4dbdfd3682bc9ad1.pixel.hlsl`: Procedural C2 snowpack + 24-step POM footprints/dual tire ruts (`(flags & 64u) != 0` dynamic meshes strictly discarded to avoid painted-leg artifacts).
   - `76cf21306691cd0c.pixel.hlsl`: 5-layer pure-white HDR snowfall & diagonal hurricane blizzard streaks composited in scene-linear HDR space before tonemap/PQ OETF and before HUD/UI (zero dark-speck native particle bug under hardware RTGI; skips all snowfall shading for bit-identical output when Off).
   - No compiled `.dxil` binaries are committed — see [`shaders/snow-enhanced/README.md`](shaders/snow-enhanced/README.md) for the `dxc` compile commands.

---

## Controls

### Environment Variables (Startup)

| Variable | Values | Default |
|---|---|---|
| `LARP_SNOW_PRESET` | `off`, `light` (`5cm`), `medium` (`12cm`), `heavy` (`22cm`), `deep` (`50cm`), `blizzard` (Hurricane + `50cm`), `ground_only`, `fall_only` | `off` |
| `LARP_SNOW_TRACKS` | `off`, `light`, `standard`, `deep` | `standard` |
| `LARP_SNOW_HOTKEYS` | `1` (enabled) / `0` (disabled) | `1` |

### In-Game Snow & Blizzard Panel (`F11` — No Modifier Combos Needed)

Press **`F11`** in-game to open or close the lightweight floating **Snow & Blizzard Panel** in the top-right corner (automatically yields & closes if the `F10` settings menu opens, and swallows arrow/`Enter`/`Esc` keys until released so closing never triggers the game pause menu):

- **`↑ / ↓`**: Move selection across the 5 rows (`Preset`, `Snowfall`, `Depth`, `Tracks`, `Reset Off`)
- **`← / →`** or **`Enter`**: Adjust values live in real time — pick a 1-click preset or freely mix any snowfall tier (`Off / Light / Medium / Heavy / Blizzard`) with any ground snow depth (`Off / 5cm / 12cm / 22cm / 50cm`)
- **`Enter` on `Reset Off`**: Instant disable & exact vanilla restore (weather, wetness, `CFallenSnow`, `CSnowTracks`)
- **`Esc`** or **`F11`**: Close the panel (your chosen snow stays active; `0.00 ms` overlay draw cost while closed)

---

## Setup Steps

1. Build `larp.exe` from this branch as usual (`cargo build --release` or `cargo xwin build --release`).
2. Compile the two pure-text HLSL files under [`shaders/snow-enhanced/`](shaders/snow-enhanced/README.md) with `dxc` and place the generated `.dxil` files into your `LARP_SHADER_REPLACE` folder.
3. Launch the game and press **`F11`** in-world (or launch with `LARP_SNOW_PRESET=blizzard`).
4. Note: Because this branch reserves `dynamic_base + 2` for the snow trail buffer, clear or use a separate shader/PSO cache directory if you previously ran a stock build with hardcoded slot assumptions.

## License

GPL-3.0-or-later (matching upstream `larp`). Source code and docs only — no game files, keys, or precompiled binaries.
