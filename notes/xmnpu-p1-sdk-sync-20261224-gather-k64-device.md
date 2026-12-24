# xmnpu SDK 补同步：P1 Gather K>64 单窗真机（2026-12-24 12:35）

> 事实源：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目`；`sdk/xmnpu/` 为交付快照。
> 本轮为 P1 Gather K>64 单窗真机的收尾补同步（tree-5b43cae08116856e）：
> 冻结单 case `k70_f16_rank4_1x1x1_outer_inner1` 在既有 stock ELF 上唯一真机单窗 PASS。
> **只同步工具/笔记与文档；无新 ELF/guard 规则/waiver，不改 guard/preflight 行为。**

## 1. tools（2 新增）

| 文件 | 字节 | sha256 | 说明 |
|---|---:|---|---|
| `tools/xmnpu_p1_gather_k64_device.py` | 29822 | `2d41bdad2ad1bff51b5f2363095dea786e71ce11a2f3a0b518bca7f2e3344994` | 专用单窗 runner（host pin/guard、动态 boot_id、flock/timeout30、attempts=1、失败 FROZEN） |
| `tools/test_xmnpu_p1_gather_k64_device.py` | 16370 | `4d0441a045c49858b89cb31492165f0b461900557b9fd08b906277c8992df1a4` | host-only mock 测试 25/25（含真实 guard strict PASS、artifact 重现、冻结/无重试） |

## 2. notes（6 更新/新增 + 本同步记录）

| 文件 | 字节 | sha256 | 说明 |
|---|---:|---|---|
| `notes/xmnpu-gather-k64.md` | 10788 | `2d56b247d7dda274dad8b24c3d2e3ce6b5dcb031c609618e4c6e30108d1a0478` | 新增 §6 真机单窗结果、边界与复现 |
| `notes/xmnpu-guard-review-gather-k64.md` | 5739 | `d10fc92a73cb9996002f0df9e5fcb1a0f9862ce6b751330dfdb1ae102d184859` | kc-guard3 只读独立复核 + lead 真机收尾 |
| `notes/xmnpu-guard.md` | 413889 | `d8ff9ba6a67f5330c583a79f2f8bb0c5c0f603df3ad7d6ce7db2df244d25a83d` | 新增 §9.67 |
| `notes/xmnpu-toolchain-status.md` | 149929 | `7fc0f7625abbf4c12cb50672c45ce4ea19c791e0bfae7ebe34efc2455e174a38` | 新增 §70 |
| `notes/xmnpu-v1-acceptance.md` | 70464 | `20e92bd3208d8ff54bc7a065f363d0d266681275495f6f4c0a97843243377010` | 12:35 校准、Gather 单窗真机证据与边界 |
| `notes/xmnpu-general-compiler-roadmap.md` | 12267 | `91d9fab74eb2532a8e4e25244836d438d64f95a45052e838985d0058bea01c56` | 差距/P1 任务注记补单窗真机 |
| `notes/xmnpu-p1-sdk-sync-20261224-gather-k64-device.md` | 见文件 | 本文件 | 本轮同步记录（不参与自哈希） |

## 3. 本轮事实（真机单窗）

- **冻结 case**：`accepted/k70_f16_rank4_1x1x1_outer_inner1`（plan `8a4afa6f…`，4 节点/3 边）
  用既有 stock `gatherHalfTmaSt`（K=64、6）与 DemoAdd copy2d 组合；Y 4096 B，前 140 B
  为 expected（sha `289cbc11…`）尾 3956 B 全零。无新 ELF/guard 规则/waiver。
- **窗口前**：`--check` PASS `strict=True errors=0 warnings=0 infos=0 waived=163`；
  `--no-waiver` 仍 FAIL 163（全为既有 baseline waiver）；无历史 FROZEN/evidence；
  kc-guard3 只读复核 PASS（未改文件/未触设备/未提交）。
- **唯一真机单窗**（2026-12-24 12:22:12）：**PASS**；evidence
  `artifacts/xmnpu/p1_gather_k64/evidence_gather_k64_20261224_122212/`；
  attempts=1、retry=false、variant_switch=false；adb_rc/runner_rc=0/0、0.104 s；
  out 4096 B 前 140 B == expected、尾 3956 B 零（full sha `1bfb668b…`）；health/boot_id
  `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 未变、cleanup rc=0、无 FROZEN。
- **回归（离线）**：Gather 单窗 host 25/25（0.949 s）、前端 `test_xmnpu_onnx_gather_k64.py`
  13/13+诊断、guard 209/209、preflight 65/65、QA 26/26（34.8 s）；
  `--check` PASS（同上）。无新设备操作（仅已完成的唯一窗口）。
- **边界**：只证明此 f16 rank4 K=70 单 case；其他 K>64 shape/i8、运行时索引 Gather/Scatter、
  通用 GEMM、TMA 计数循环/loop8、Gate M2、AB2b blocker、S1f 冻结、S1e NOT RUN 均不变。

## 4. SDK 计数与同步清单

- 同步前：**240 tools / 226 notes.md**（`sdk/xmnpu/notes/` 229 文件），全 SDK
  **1,341 文件 / 295,774,080 B**。
- 本次复制：2 tools + 6 notes + 本同步记录 = 9 个文件写入
  `sdk/xmnpu/tools/`、`sdk/xmnpu/notes/`；无 runner/guard/preflight 代码改动。
- 同步后：**242 tools / 228 notes.md**（`sdk/xmnpu/notes/` 231 文件），全 SDK
  **1,345 文件 / 295,843,233 B**（约 295.9 MB）。
- root 与 SDK 的对应 tools/notes 文件 SHA-256 一致；`__pycache__`、ELF/plan、
  `artifacts/`、`models/` 与报告未入 SDK。
- 同步收尾：`sdk/README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md` 与
  根 `README.md` 更新计数/时间线和本次记录指针。

## 5. 相关文档

- `notes/xmnpu-gather-k64.md` §6；`notes/xmnpu-guard-review-gather-k64.md`；
  `notes/xmnpu-guard.md` §9.67；`notes/xmnpu-toolchain-status.md` §70；
  `notes/xmnpu-v1-acceptance.md` 12:35；`notes/xmnpu-general-compiler-roadmap.md`；
  本同步记录。
