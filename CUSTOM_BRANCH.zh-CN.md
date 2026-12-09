# 自定义分支说明（`custom/v10.1.1`）

> [English Version](CUSTOM_BRANCH.md)

> [!IMPORTANT]
> **平台实测范围与未完善声明**
> - **本分支仅在 Linux（Wayland / Proton + vkd3d-proton + NVIDIA RTX 5090）环境下完成编译与实机测试**（真 4K DLSS Quality + 硬件光追 DXR + 原生 HDR10 + DLSS 4X 帧生成）。
> - **原生 Windows 与 AMD 显卡均未在本分支做过实机验证**，在非 Linux / 非 NVIDIA 环境下使用请自行评估风险。
> - **目前下雪 / 积雪 / 暴风雪系统仍未完善（实验性预览）**：当前地面方案在普通硬质沥青马路上仅能通过延迟 G-Buffer 覆雪与 POM 视差凹槽模拟脚印/车辙，尚无法真正物理抬高雪面深度以没过角色小腿或车轮；真正的 3D 物理厚雪大改仍在规划中。
> - 本分支包含部分上游 `larpcity/larp` 定位之外的个人定制与实验性功能（如 F6 修改器、积雪与暴风雪），与上游 PR 分支（`perf/*`）完全隔离，互不影响；若只需要独立解耦的下雪/暴风雪补丁，请移步 [`feat/snow-and-blizzard`](https://github.com/Bud-Open/larp/tree/feat/snow-and-blizzard) 分支。

---

## 一、相对上游 `larpcity/larp` 的主要增强

### 1. 运行时性能、稳定性与 Linux / Proton 专项优化（Wave 1–5）
- **Wine 显存分配器自动回收**（`LARP_ALLOCATOR_RETIRE`，Wine 下默认开启）：空闲 `120s / 30s` 自动释放命令分配器，缓解 Proton 长时游玩显存缓慢上涨问题。
- **主线程栅栏等待优化**（`LARP_OPT_FENCE_WAIT=1`，默认开启）：使用 `WaitOnAddress` 替代忙等自旋；Linux / Proton 实测显著降低 CPU 占用（约省 0.8 整核）并改善 4K VFR 送显节奏与尾延迟。
- **Streamline DLSS-G 相机矩阵与队列调优**：补齐 Streamline 4X FG 真实相机矩阵修复（`LARP_SLFG_NO_CAMERA=0`，消除车辆后保险杠与车轮闪烁），同时针对 Linux / Proton 默认采用图形队列提交（`LARP_PRESENT_QUEUE=0`）。
- **底层提交与内存优化**：早期 Copy 队列冲刷、Owned Slab 池化、无锁 seqlock 快路径、mip 锁提前释放及按波次批处理传输等。

### 2. 着色器翻译器与 NVIDIA 画质 / 性能补丁
- **NVIDIA 太阳阴影 1-texel 点采样修复（`#4426` 核心）**：修正 `lower.rs` 常量点采样器在非 2 次幂纹理边沿的舍入误差，消除正午阳光下路面、木板、草地与人物身上大面积误判成阴影的 `16×16` 暗块。
- **NVIDIA Wave32 / Blackwell 着色器优化**：原生 16 位 FP16 下沉（`LARP_NATIVE_FP16=1`）、Wave32 冗余屏障/LDS 消除（`LARP_W32_BARRIER_OPT`）、块内死掩码 `select` 消除、`i64` 相等比较拆原生 `i32`、非负因子 `v_mul_legacy_f32` 精确折叠、CFG 简化，以及光追局部阴影 ballot 与 SSR WaveWide 改进。

### 3. 可选 F6 中文修改器、地面踩雪与纯白 HDR 暴风雪
- **内置 F6 修改器**（`crates/larp-gpu/src/host/trainer.rs`、`snow_trail.rs`）：支持时间/天气锁定、坐标传送、以及多档飘雪/积雪/暴风雪一键组合切换（关闭状态零额外帧率损耗）。
- **独立纯文本 HLSL 雪地与暴风雪着色器源码**：位于 [`shaders/snow-enhanced/`](shaders/snow-enhanced/README.zh-CN.md)（仓库不提交任何预编译 `.dxil` 二进制文件，需自行用 `dxc` 编译后放入 `LARP_SHADER_REPLACE` 目录）。

---

## 二、开源协议与仓库规范
- 沿用上游 **GPL-3.0-or-later** 开源协议。
- 本分支**仅包含纯源代码与文档**，不包含任何游戏版权文件、密钥或预编译的 `.exe` / `.dll` / `.dxil` 二进制产物。
