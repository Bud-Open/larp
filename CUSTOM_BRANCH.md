# Custom Branch Notes (`custom/v10.1.1`)

> [中文版说明](CUSTOM_BRANCH.zh-CN.md)

> [!IMPORTANT]
> **Platform Support & Experimental Status / 平台实测范围与未完善说明**
> - **仅在 Linux（Wayland / Proton + vkd3d-proton + NVIDIA RTX 5090）环境下完成编译与实机测试。**
> - **This branch has ONLY been tested on Linux (NVIDIA RTX 5090, 4K DLSS Quality + DXR + HDR10 + DLSS 4X FG).** Native Windows and AMD GPUs are **untested**.
> - **Snow / Blizzard System is Still Incomplete (WIP) / 目前下雪系统还未完善**: The opt-in snowfall, ground snow, and blizzard effects are currently an **experimental preview**. Rigid asphalt roads only support flat G-Buffer snow coverage and POM footprint/tire ruts — they do **not** yet physically raise snow geometry to submerge character legs or vehicle wheels (true 3D volumetric/mesh snow accumulation is still under design).

## What Differs from Upstream `larpcity/larp`

This branch tracks our personal Linux/NVIDIA tuning stack and experimental mods on top of `larp`, kept strictly separate from upstream-bound PR branches (`perf/*`). If you only want the snow/blizzard mod decoupled from the tuning stack and F6 Trainer, see the standalone [`feat/snow-and-blizzard`](https://github.com/Bud-Open/larp/tree/feat/snow-and-blizzard) branch.

1. **Runtime, Stability & Linux/Proton Fixes (Waves 1–5)**
   - Wine command allocator idle retirement (`LARP_ALLOCATOR_RETIRE`, default ON under Wine, mitigates long-session Proton VRAM creep).
   - Title fence wait via `WaitOnAddress` (`LARP_OPT_FENCE_WAIT=1`, verified ~0.8 CPU core reduction and tighter 4K VFR pacing on Linux/Proton).
   - Streamline DLSS-G real camera matrix fix (`LARP_SLFG_NO_CAMERA=0`) + Linux-tuned graphics-queue present default (`LARP_PRESENT_QUEUE=0`).
   - Early copy-queue flushing, owned-slab pooling, lock-free seqlock fast paths, and mip-lock / wave-batched transfer improvements.

2. **Shader Translator & NVIDIA Visual/Perf Passes**
   - NVIDIA sun-shadow min/max mip 1-texel point-sampling rounding fix (`#4426` core in `lower.rs`), eliminating false `16x16` dark shadow tiles on sunlit surfaces.
   - Native 16-bit FP16 lowering (`LARP_NATIVE_FP16=1`), Wave32 barrier/LDS elimination (`LARP_W32_BARRIER_OPT`), masked-select elision, `i64` pair equality splitting, legacy-mul Tier-1 folding, CFG simplification, and RT local-shadow ballot / SSR WaveWide updates.

3. **Opt-in F6 Trainer, Ground Snow, Footprints & Pure-White HDR Blizzard**
   - Built-in F6 overlay (`crates/larp-gpu/src/host/trainer.rs`, `snow_trail.rs`) with time/weather lock, teleport, and opt-in snowfall/ground-snow/blizzard presets (zero runtime cost when turned off).
   - Standalone pure-text HLSL shader sources live under [`shaders/snow-enhanced/`](shaders/snow-enhanced/README.md) (no compiled `.dxil` binaries are committed; compile with `dxc` into your `shader-replace` directory).

## License & Repository Hygiene

- Licensed under **GPL-3.0-or-later** (matching upstream `larp`).
- Contains **source code only** — no copyrighted game files, keys, or prebuilt `.exe` / `.dll` / `.dxil` binaries.
