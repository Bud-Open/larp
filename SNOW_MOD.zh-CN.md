# 独立解耦下雪与暴风雪补丁说明（`feat/snow-and-blizzard`）

> [English Version (`SNOW_MOD.md`)](SNOW_MOD.md)

> [!WARNING]
> **未完善 / 实验性说明与平台测试范围**
> - **目前下雪、积雪与暴风雪系统仍未完善，属于早期实验预览版**：
>   - 在**原生可形变软地面**（海滩沙地、泥地、土路、草地）上，调用游戏原生 `CSnowTracks` 3D 顶点形变可产生真实三维雪沟。
>   - 在**普通硬质沥青马路**上，当前方案 A 仅通过延迟 G-Buffer 覆雪与 24 步 POM 视差凹槽模拟脚印与双轮车辙，**尚不能真正物理抬高雪面深度以没过角色小腿或车轮**；完整的真 3D 物理厚雪架构仍在后续规划中。
> - **仅在 Linux 环境下编译与实测**：仅在 Linux（Wayland / Proton + vkd3d-proton + NVIDIA RTX 5090，真 4K DLSS Quality + 硬件光追 DXR + HDR10 + DLSS 4X FG）下验证过；**原生 Windows 与 AMD 显卡均未测试**。

---

## 一、相对上游 `larpcity/larp` 的精简改动

本分支直接基于最新上游 `larpcity/larp` `main`（`b82c6f8a`）构建，**完全不依赖任何 F6 修改器 UI、中文字体叠加层或主线程原生调用桥**：

1. **极简宿主挂载（4 处小钩子 + 独立模块 `crates/larp-gpu/src/snow/`）**
   - `crates/larp-gpu/src/snow/trail.rs`：36 KiB 8 槽无锁 GPU 环形缓冲（`"SNO2"` 控制头 + 8 × 4 KiB 不可变 `"SNOW"` 快照），固定绑定在描述符堆 `dynamic_base + 2`（HLSL 中的 `HEAP_VIEW_SLOT + 2u`），避免 CPU 更新与在飞 GPU 读取竞争撕裂。
   - `crates/larp-gpu/src/snow/mod.rs`：受**构建哈希 + 镜像边界 + 分模块 AOB 字节码三重门禁**保护的独立下雪/暴风雪控制器（含 `CFallenSnow` Pass 4、`CSnowTracks` 软地面 3D 形变、严格按哈希匹配的飓风干暴风雪天气驱动、角色/载具世界坐标追踪，以及关闭时含路面湿度在内的逐项无损还原）。
   - 默认处于 `off` 关闭状态，此时**零游戏内存写入**、`CFallenSnow` 积雪 Pass 完全不派发（`0.00 ms`）；若放入了可选的 `76cf21306691cd0c` 替换着色器，关闭时仅做两次依赖的环形头部 `Load4` 读取便跳过全部飘雪计算。
2. **纯文本 HLSL 着色器源码（`shaders/snow-enhanced/`）**
   - `4dbdfd3682bc9ad1.pixel.hlsl`：程序化 C2 平滑积雪 + 24 步 POM 步行脚印/双轮车辙（严格剔除动态物体 `(flags & 64u) != 0`，杜绝平地人物裸腿涂白假印）。
   - `76cf21306691cd0c.pixel.hlsl`：在场景线性 HDR 空间、色调映射与 HUD 之前叠加 5 层纯白 HDR 细雪与飓风斜飞风雪拉丝（彻底规避硬件光追下原生雪花粒子发黑；关闭时跳过全部雪花渲染，输出画面与原版逐比特一致）。
   - 仓库不提交任何编译后的 `.dxil` 二进制文件，请按 [`shaders/snow-enhanced/README.zh-CN.md`](shaders/snow-enhanced/README.zh-CN.md) 使用 `dxc` 编译。

---

## 二、控制方式

### 启动环境变量

| 环境变量 | 可选值 | 默认值 |
|---|---|---|
| `LARP_SNOW_PRESET` | `off`、`light`（5cm）、`medium`（12cm）、`heavy`（22cm）、`deep`（50cm）、`blizzard`（飓风+50cm）、`ground_only`（仅50cm积雪）、`fall_only`（仅飘雪） | `off` |
| `LARP_SNOW_TRACKS` | `off`、`light`、`standard`、`deep` | `standard` |
| `LARP_SNOW_HOTKEYS` | `1`（启用快捷键）/ `0`（禁用快捷键） | `1` |

### 游戏内极简浮动面板（按 **`F11`** 一键呼出/收起，无需记忆组合键）

按 **`F11`** 在画面**右上角**弹出独立「降雪与暴风雪」可视化面板（不遮挡屏幕中间视角；打开 `F10` 设置菜单时自动让位收起；打开与按 `Esc` 收起期间持续屏蔽方向键/`Enter`/`Esc` 直至松开，不会误开手机或游戏暂停菜单）：

- **`↑ / ↓`**：上下选择 5 行（`快捷预设` / `空中飘雪` / `地面积雪` / `脚印车辙` / `一键关闭还原`）
- **`← / →`** 或 **`Enter`**：实时即时生效——既可一键选预设，也可自由混搭任意飘雪（`关/小/中/大雪/暴风雪`）与任意积雪厚度（`关/5/12/22/50cm`）
- **在 `一键关闭还原` 行按 `Enter`**：瞬间全关并无损还原原版天气、路面湿度与积雪状态
- **`Esc`** 或 **`F11`**：收起面板（已开启的下雪效果保持生效，收起后零面板绘制开销）

---

## 三、使用步骤

1. 按常规方式从本分支编译 `larp.exe`。
2. 参照 [`shaders/snow-enhanced/README.zh-CN.md`](shaders/snow-enhanced/README.zh-CN.md) 用 `dxc` 编译两枚 `.pixel.hlsl`，并将生成的 `.dxil` 放入你的 `LARP_SHADER_REPLACE` 目录。
3. 进入游戏世界后按 **`F11`** 实时切换，或在启动命令中直接指定 `LARP_SNOW_PRESET=blizzard`。

## 开源协议

沿用上游 **GPL-3.0-or-later** 开源协议。仅含纯源码与文档，不含任何游戏文件、密钥或预编译二进制。
