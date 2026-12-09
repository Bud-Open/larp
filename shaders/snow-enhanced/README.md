# Standalone Snow & Blizzard HLSL Shaders (`Plan A`)

> [中文版说明](README.zh-CN.md)
>
> **Linux-Only Tested**: Verified on Linux / Proton / NVIDIA RTX 5090 (4K DLSS Quality + Hardware DXR + HDR10 + DLSS 4X FG). Native Windows / AMD untested.
>
> **Work-in-Progress / Incomplete Notice**: The snow, ground accumulation, and blizzard system is still **incomplete / experimental**. Rigid paved roads currently only receive flat G-Buffer snow shading + POM footprint/tire indentations and cannot physically raise the snow surface to bury legs or wheels yet; a true 3D physical snow overhaul is planned.

## Included Pure-Text HLSL Sources

1. **`4dbdfd3682bc9ad1.pixel.hlsl`** (`CFallenSnow` Pass 4 — Deferred G-Buffer Snow Overlay)
   - Uses `#include "view_heap_layout.hlsli"` (`SNOW_TRAIL_SLOT = HEAP_VIEW_SLOT + 2u`, matching `crates/larp-gpu/src/snow/trail.rs`).
   - Analytical C2 procedural snow driven live by `LARP_SNOW_PRESET` / `F11` (`5cm / 12cm / 22cm / 50cm`).
   - 24-step POM + 4-step binary-bisection footprint and dual car-tire ruts driven by the 36 KiB 8-slot lock-free GPU trail ring (`ResourceDescriptorHeap[HEAP_VIEW_SLOT + 2]`).
   - Strictly excludes dynamic objects (`(flags & 64u) != 0` discarded) to prevent painted-on white leg artifacts on flat rigid asphalt, and clamps surface normals (`tnLen2 <= 0.42`) to prevent dark shadow-facet triangles.
2. **`76cf21306691cd0c.pixel.hlsl`** (Final Display Tonemap Pass + Pure-White 5-Layer HDR Snowfall / Blizzard Overlay)
   - Performs two dependent `Load4` reads (ring control + active snapshot header) and skips all snowfall shading for bit-identical output when snowfall is Off (`snowFall <= 0.01`); ground snow Pass 4 (`4dbdfd3682bc9ad1`) is not dispatched at all when Off (`0.00 ms`).
   - Renders 5 parallax layers of pure winter-white snowflakes and diagonal hurricane blizzard snow streaks in scene-linear HDR space before tonemap/PQ OETF and before HUD/UI (eliminating dark-speck native snow particles under hardware RTGI).

## Compiling to `.dxil` (SM 6.6)

Compile both files with `dxc` (referencing `shaders/replace` for `view_heap_layout.hlsli`) and drop the resulting `.dxil` files into your `LARP_SHADER_REPLACE` folder:

```bash
dxc -T ps_6_6 -E main -O3 -I shaders/replace \
  -Fo 4dbdfd3682bc9ad1.pixel.dxil \
  shaders/snow-enhanced/4dbdfd3682bc9ad1.pixel.hlsl

dxc -T ps_6_6 -E main -O3 -I shaders/replace \
  -Fo 76cf21306691cd0c.pixel.dxil \
  shaders/snow-enhanced/76cf21306691cd0c.pixel.hlsl
```
