# Custom Branch Notes (`custom/v10.2.1`)

> [中文版说明](CUSTOM_BRANCH.zh-CN.md)

> [!IMPORTANT]
> **Platform Support & Experimental Status / 平台实测范围与未完善说明**
> - **仅在 Linux（Proton + vkd3d-proton，NVIDIA）环境下完成编译与实机测试。**
> - **This branch has ONLY been built and tested on Linux (Proton + vkd3d-proton, NVIDIA RTX 5090, 4K DLSS Quality + DXR + HDR10 + DLSS 4X FG).** Native Windows and AMD GPUs are **untested**.
> - **Snow / Blizzard System is Still Incomplete (WIP) / 目前下雪系统仍未完善**: The opt-in snowfall, ground snow, and blizzard effects are currently an **experimental preview** and have been decoupled onto [`feat/snow-and-blizzard`](https://github.com/Bud-Open/larp/tree/feat/snow-and-blizzard). Rigid asphalt roads only support flat G-Buffer snow coverage and POM footprint/tire ruts — they do **not** yet physically raise snow geometry to submerge character legs or vehicle wheels.

## What Differs from Upstream `larpcity/larp`

This branch tracks our Linux/Proton + NVIDIA tuning stack (`v10.2.1`) and experimental mods on top of `larp`, kept strictly separate from upstream-bound PR branches (`perf/*`).

1. **Key `v10.2.1` Highlights (Waves 6–8)**
   - **4K Texture Sharpness & Anisotropic Filtering**: `LARP_SAMPLER_BIAS2=1` (-2 LOD bias for 4K DLSS textures) and dynamic anisotropic filtering (`LARP_ANISO=16`, opt-in in source with tested config `16`).
   - **SSR & Ray Tracing Visual/Safety Fixes**: `#3251` exact `v_rcp_f32` rounding for SSR (eliminates 4×4 water/glass reflection squares), `#4426` sun-shadow 1-texel point-sampling fix, inline RT `TMin`/denormal guards (`#3586`/`#4550`), `SHIFT_STRUCTURE` shadow heap guard (`d6fd4bfc`), DXR HLSL `TMin`/`rsqrt` guards (`66796e41`), plus `#3832`/`#4915`/`#4293` compiler fixes.
   - **Static DXR BLAS Acceleration**: `LARP_RT_FAST_TRACE=1` upgrades static rehydrated BLAS builds to `PREFER_FAST_TRACE`.
   - **Memory Optimization (~1 GB RAM Saved)**: `LARP_TRIM_SHADER_BYTES=1` sheds cached DXIL bytes on demand after warmup, paired with `mimalloc` purge/commit tuning.
   - **67 Vectorized Compute Shaders (`shaders/replace/`)**: `ByteAddressBuffer.Load2/Load3/Load4` vectorization and handle hoisting across 67 replacement compute HLSL shaders (pure text HLSL; compile with `dxc`).
   - **Runtime Throughput & Stability**: `LARP_FAST_HEAP_TABLES=1`, `LARP_OPT_LIST_REUSE=1`, `LARP_FILE_BUFFERED=1`, scoped shader cache keys (`pairs.rs` kept global), immediate sampler handle caching, `#3656` FP16 safety guards, `#4178`/`#5145`/`#3372`/`#2004`/`#4011`/`#4620`/`#911`/`#1998` stability fixes, torn pipeline-tail recovery, and opt-in `LARP_MASK_RECIPES=0` / `LARP_MOVREL_WATERFALL=0`.

2. **Linux/Proton Core & Compiler Foundation (Waves 1–5)**
   - Wine command allocator idle retirement (`LARP_ALLOCATOR_RETIRE`), `WaitOnAddress` title fence wait (`LARP_OPT_FENCE_WAIT=1`), Streamline DLSS-G real camera matrix fix (`LARP_SLFG_NO_CAMERA=0`), early copy-queue flushing, owned-slab pooling, lock-free seqlock fast paths, native FP16 lowering (`LARP_NATIVE_FP16=1`), and Wave32 barrier/LDS elimination (`LARP_W32_BARRIER_OPT`).

3. **Dynamic Weather Fix, Built-in F6 Trainer & Experimental Snow/Blizzard**
   - Dynamic weather and season progression fix (`#3715` 1.0.2.1 support) with atomic rollback and clean yield to manual F6 overrides.
   - Built-in F6 overlay (`crates/larp-gpu/src/host/trainer.rs`, `snow_trail.rs`) with time/weather lock, teleport, vehicle tuning, combat options, and experimental snow/blizzard presets (zero runtime cost when turned off).
   - Standalone snow/blizzard HLSL shader sources live under [`shaders/snow-enhanced/`](shaders/snow-enhanced/README.md) (no compiled `.dxil` binaries are committed; compile with `dxc` into your `shader-replace` directory).

## License & Repository Hygiene

- Licensed under **GPL-3.0-or-later** (matching upstream `larp`).
- Contains **source code only** — no copyrighted game files, keys, or prebuilt `.exe` / `.dll` / `.dxil` binaries.
