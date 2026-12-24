# xmnpu SDK 补同步：验收口径校准与 E1 哈希时间注（2026-12-24 11:20）

> 事实源：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目`；`sdk/xmnpu/` 为交付快照。
> 本次为 xmnpu v1.0 Round 13 的纯文档口径校准（`tree-97fbfd4fe938f497`）补同步：
> 修正 `reduce_anyd` 已真机 8/8 却被验收文本记成候选的矛盾，并注明 E1 审查笔记
> 登记时/回填后的哈希时间差。**无工具/测试代码改动，无设备操作、无新窗口。**

## 1. notes（5 篇更新 + 本同步记录）

| 文件 | 字节 | sha256 | 说明 |
|---|---:|---|---|
| `notes/xmnpu-reduce-anyd.md` | 43649 | `74834927172d8591d4f336b5ba3141ee222ce8b288b5a7a4504d45201f9a73a0` | 顶部恢复为已 8/8 真机 PASS 历史；新增 §14 12-24 lead 复核 |
| `notes/xmnpu-v1-acceptance.md` | 68470 | `0b39ae1cb3911e019e8cd35cf5901709579aab68897011b8adfd23ddea960352` | 顶部当前口径 + reduce_anyd bullet；§2 行 4/验收 Reduce 行/§3.2/§5 加 12-24 注记 |
| `notes/xmnpu-guard.md` | 411385 | `d7a92c7a9fc36e51e14c04e4581b1bd84977144f9b6af30f51ff586ef9c79ee5` | §9.66 标明审查笔记登记时 `ca36d3e0…`、回填终版 `e8a89a59…` |
| `notes/xmnpu-p2-e1-vmem-loop.md` | 20094 | `698463ddd590cc23c87bbc92f9c7a3123fd51b497d0ac7c2fee64862bc4da5a8` | §8 登记 hash 加“登记时；终版 sha e8a89a59…” |
| `notes/xmnpu-toolchain-status.md` | 145208 | `c09771802222703b2b6cb8a4fabd01f203e6903c3dec3ad70ffd56a356733557` | §66 hash 时间注 + 新增 §68 reduce_anyd 口径复核/回归 |
| `notes/xmnpu-p2-sdk-sync-20261224-reduce-calib.md` | 见文件 | 本文件 | 新增：本次同步记录（不参与自哈希） |

### 无工具改动

本轮不复制/不修改 `sdk/xmnpu/tools/`；不涉及 runner/ELF/plan/guard 工具。设备证据
`artifacts/`、模型、报告均不入 SDK。

## 2. 本轮事实与复核

- **reduce_anyd 校准**：`notes/xmnpu-reduce-anyd.md` §13.1 与 toolchain §68/guard
  §9.40/§9.41 早已记载 **8/8 真机单窗 PASS（2026-12-22 18:37）**、行带化 ELF
  `tile_1179fe1d8031.elf` 入册、旧大 R rb2 ELF fail-closed、本地 `--local-only`
  406/406；但 acceptance 顶部当前口径、§2 行 4、验收 Reduce 行、§3.2、§5 仍写
  “本地 360/360 / 8 ELF 待入册/窗口 / 任意轴 Reduce 未真机”。已补当前 bullet 与
  各处 12-24 注记，保留 12-22 快照历史文本。
- **边界不变**：`reduce_anyd_v1` 是 512-lane 图级组合 helper（`R>7` 行带，
  `MAX_R_PER_NODE=7`/`BAND_ROWS=4`），支持 f16/f32 输入、sum/mean/max/min、
  f16/f32 输出；受 TMA u16 行跨度（`R>1` 时 `stride_a≤65535`，否则
  `E_STRIDE_U16`）与 tail copy 16B 对齐（`E_ALIGN`）约束。不证明任意轴/ONNX
  自动 Reduce、TMA 计数循环、GEMM 或 Gate M2；旧大 R rb2 ELF 仍 fail-closed。
- **E1 哈希时间注**：`notes/xmnpu-guard-review-e1-vmem-loop.md` 登记时
  sha256 `ca36d3e0bfa696475a1de29b6c54f08fdd011ddac854a1f32f062b23190678ed`；
  lead 回填 §8（三档真机/独立复核）后终版
  `e8a89a594178c5dee14f3eb49056e4dfd29cc773162b4bff86c5e3c06bf9e3a6`。
  已在 guard §9.66 / E1 笔记 §8 / toolchain §66 显式注明，不修改历史审查记录。
- **离线回归（2026-12-24 11:22，无设备操作）**：`test_xmnpu_reduce_anyd.py
  --local-only` **406/406**（3.42 s）；`test_xmnpu_guard.py` **209/209**
  （7.827 s）；`test_xmnpu_preflight.py` **65/65**（2.956 s，rc=0）；
  `artifacts/xmnpu/qa/run_local_tests.py` **26/26**（34.3 s）。全绿。
- **无设备操作**：本轮只跑主机离线测试，不调用 adb/su/NPU；S1f 冻结、S1e 未跑、
  AB2b blocker、loop8/TMA 计数循环冻结与 E1 边界均不变。

## 3. SDK 计数与同步清单

- 同步前：**239 tools / 223 notes.md**（`notes/` 226 文件），全 SDK
  **1,337 文件 / 295,730,043 B**。
- 本次复制：5 篇更新 notes + 1 篇新增同步记录（连同本记录共 6 篇写入
  `sdk/xmnpu/notes/`）；无 tools 变更。
- 同步后：**239 tools / 224 notes.md**（`notes/` 227 文件），全 SDK
  **1,338 文件 / 295,742,261 B**（约 295.7 MB）。
- root 与 SDK 的 6 篇 notes SHA-256 一致；`__pycache__`、ELF/plan、`artifacts/`、
  `models/` 与报告未入 SDK。
- 同步收尾：`sdk/README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md` 与
  根 `README.md` 更新计数/时间线和本次记录指针；不改工具代码。

## 4. 相关文档

- `notes/xmnpu-v1-acceptance.md` §0/§2/§3.2/§5；`notes/xmnpu-reduce-anyd.md` §14；
  `notes/xmnpu-guard.md` §9.40/§9.41/§9.66；`notes/xmnpu-p2-e1-vmem-loop.md` §8；
  `notes/xmnpu-toolchain-status.md` §66/§68；
  `notes/xmnpu-p2-sdk-sync-20261224-reduce-calib.md`（本记录）。
