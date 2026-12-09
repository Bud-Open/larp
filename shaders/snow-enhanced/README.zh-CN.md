# 独立积雪与纯白 HDR 暴风雪 HLSL 着色器（方案 A）

> [English Version](README.md)
>
> **仅 Linux 实测说明**：已在 Linux / Proton / NVIDIA RTX 5090（真 4K DLSS Quality + 硬件光追 DXR + HDR10 + DLSS 4X FG）下实拍验收；原生 Windows 与 AMD 显卡未测试。
>
> **未完善 / 实验性说明**：目前下雪、积雪与暴风雪系统仍处于**实验预览 / 未完善阶段**——普通硬质沥青路面目前仅能实现表面覆雪与 POM 视差脚印/车辙凹槽，尚不能真正物理抬高雪面并没过角色小腿或车轮；完整的真 3D 物理厚雪重构仍在后续规划中。

## 包含的纯文本 HLSL 源码

1. **`4dbdfd3682bc9ad1.pixel.hlsl`**（`CFallenSnow` Pass 4 — 延迟 G-Buffer 地面/路面雪层）
   - 引入 `view_heap_layout.hlsli`（`SNOW_TRAIL_SLOT = HEAP_VIEW_SLOT + 2u`，与 `crates/larp-gpu/src/snow/trail.rs` 对齐）。
   - 纯程序化 C2 平滑积雪质感，由 `LARP_SNOW_PRESET` 或 `F11` 快捷键实时驱动四档厚度（`浅雪 5cm / 中雪 12cm / 厚雪 22cm / 暴雪 50cm`）。
   - 读取 36 KiB 8 槽无锁 GPU 轨迹环缓冲（`ResourceDescriptorHeap[HEAP_VIEW_SLOT + 2]`），执行 24 步 POM + 4 步二分求交渲染步行脚印与双轮车辙凹槽。
   - 严格剔除动态物体（`(flags & 64u) != 0` 直接 `discard`），避免平直硬路面上人物裸腿出现“涂白假印”；法线梯度硬钳制（`tnLen2 <= 0.42`），彻底消除平地黑三角噪点。
2. **`76cf21306691cd0c.pixel.hlsl`**（最终显示色调映射 Pass + 5 层纯白 HDR 飘雪/暴风雪叠加）
   - 降雪关闭（`snowFall <= 0.01`）时仅做两次依赖的环形头部 `Load4` 读取并跳过全部飘雪分支，输出画面与原版逐比特一致；地面雪 Pass 4（`4dbdfd3682bc9ad1`）关闭时完全不派发（`0.00 ms`）。
   - 在场景线性 HDR 空间、色调映射与 PQ OETF 之前（且在 HUD/UI 之前）渲染 5 层细密纯白视差雪花与飓风斜飞风雪拉丝，彻底规避硬件光追下原生降雪粒子发黑的问题。

## 使用 `dxc` 编译为 `.dxil`（SM 6.6）

执行下方命令编译（`-I shaders/replace` 用于引用 `view_heap_layout.hlsli`），随后将生成的两枚 `.dxil` 放入你的 `LARP_SHADER_REPLACE` 目录即可：

```bash
dxc -T ps_6_6 -E main -O3 -I shaders/replace \
  -Fo 4dbdfd3682bc9ad1.pixel.dxil \
  shaders/snow-enhanced/4dbdfd3682bc9ad1.pixel.hlsl

dxc -T ps_6_6 -E main -O3 -I shaders/replace \
  -Fo 76cf21306691cd0c.pixel.dxil \
  shaders/snow-enhanced/76cf21306691cd0c.pixel.hlsl
```
