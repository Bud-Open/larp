# 自定义分支说明（`custom/v10.2.1`）

> [English Version](CUSTOM_BRANCH.md)

> [!IMPORTANT]
> **平台实测范围与未完善声明**
> - **本分支仅在 Linux（Proton / vkd3d-proton，NVIDIA）环境下完成编译与实机测试**（Wayland / Proton + vkd3d-proton + NVIDIA RTX 5090，真 4K DLSS Quality + 硬件光追 DXR + 原生 HDR10 + DLSS 4X 帧生成）。
> - **原生 Windows 与 AMD 显卡均未在本分支做过实机验证**，在非 Linux / 非 NVIDIA 环境下使用请自行评估风险。
> - **目前下雪 / 积雪 / 暴风雪系统仍未完善（实验性预览）**：已拆出独立解耦分支 [`feat/snow-and-blizzard`](https://github.com/Bud-Open/larp/tree/feat/snow-and-blizzard)；当前地面方案在普通硬质沥青马路上仅能通过延迟 G-Buffer 覆雪与 POM 视差凹槽模拟脚印/车辙，尚无法真正物理抬高雪面深度以没过角色小腿或车轮。
> - 本分支包含部分上游 `larpcity/larp` 定位之外的个人定制与实验性功能，与上游 PR 分支（`perf/*`）完全隔离，互不影响。

---

## 一、相对上游 `larpcity/larp` 的主要增强

### 1. `v10.2.1` 核心特性（Wave 6–8）
- **4K 贴图锐度与各向异性过滤**：默认启用 `LARP_SAMPLER_BIAS2=1`（采样器 LOD 偏置 -2 提升 4K 贴图清晰度），并支持动态各向异性过滤 `LARP_ANISO`（源码默认 `0` opt-in，实测配置 `LARP_ANISO=16`）。
- **SSR 反射与光追画质 / 安全修复**：`#3251` 精确 `v_rcp_f32` 舍入修复（消除水面/玻璃 4×4 反射方块）、`#4426` 太阳阴影 1-texel 点采样修复、内联光追 `TMin` 与次正规端点修复（`#3586`/`#4550`）、`SHIFT_STRUCTURE` 阴影堆护栏（`d6fd4bfc`）、DXR HLSL `TMin`/`rsqrt` 护栏（`66796e41`）以及 `#3832`/`#4915`/`#4293` 编译器修复。
- **静态光追 BLAS 加速**：`LARP_RT_FAST_TRACE=1` 将静态 rehydrated BLAS 升级为 `PREFER_FAST_TRACE`。
- **内存瘦身约 1 GB**：`LARP_TRIM_SHADER_BYTES=1` 在预热后按需释放缓存的 DXIL 字节，配合 `mimalloc` purge/commit 调优显著降低常驻内存。
- **67 支向量化计算着色器（`shaders/replace/`）**：对 67 支替换计算着色器实施 `ByteAddressBuffer.Load2/Load3/Load4` 向量化与句柄提升（仓库仅含纯文本 HLSL，需自行用 `dxc` 编译）。
- **运行时与编译期调优**：`LARP_FAST_HEAP_TABLES=1`、`LARP_OPT_LIST_REUSE=1`、`LARP_FILE_BUFFERED=1`、作用域着色器缓存键（`pairs.rs` 保留全局）、入口块采样器句柄缓存、`#3656` FP16 安全加固、`#4178`/`#5145`/`#3372`/`#2004`/`#4011`/`#4620`/`#911`/`#1998` 稳态修复、管线缓存尾损安全恢复，以及 opt-in 实验开关 `LARP_MASK_RECIPES=0` / `LARP_MOVREL_WATERFALL=0`。

### 2. Linux / Proton 底座与编译器优化（Wave 1–5）
- **Wine 显存分配器回收与低开销同步**：Wine 显存分配器空闲自动回收（`LARP_ALLOCATOR_RETIRE`）、`WaitOnAddress` 主线程栅栏等待（`LARP_OPT_FENCE_WAIT=1`）、Streamline DLSS-G 真实相机矩阵修复（`LARP_SLFG_NO_CAMERA=0`）、早期 Copy 队列冲刷、Owned Slab 池化、原生 16 位 FP16 下沉（`LARP_NATIVE_FP16=1`）与 Wave32 屏障/LDS 消除（`LARP_W32_BARRIER_OPT`）。

### 3. 动态天气修复、内置 F6 修改器与实验性雪景
- **动态天气与季节修复**：合入 `#3715` 1.0.2.1 动态天气与季节推进修复，并与 F6 修改器手动锁定/暴风雪模式原子让路。
- **内置 F6 修改器**（`crates/larp-gpu/src/host/trainer.rs`、`snow_trail.rs`）：支持时间/天气锁定、坐标传送、载具 Max Tune、辅助射击与回血选项，以及多档飘雪/积雪/暴风雪实验性预设（关闭状态零额外帧率损耗）。
- **独立纯文本 HLSL 雪地与暴风雪着色器源码**：位于 [`shaders/snow-enhanced/`](shaders/snow-enhanced/README.zh-CN.md)（仓库不提交任何预编译 `.dxil` 二进制文件，需自行用 `dxc` 编译后放入 `LARP_SHADER_REPLACE` 目录）。

---

## 二、开源协议与仓库规范
- 沿用上游 **GPL-3.0-or-later** 开源协议。
- 本分支**仅包含纯源代码与文档**，不包含任何游戏版权文件、密钥或预编译的 `.exe` / `.dll` / `.dxil` 二进制产物。
