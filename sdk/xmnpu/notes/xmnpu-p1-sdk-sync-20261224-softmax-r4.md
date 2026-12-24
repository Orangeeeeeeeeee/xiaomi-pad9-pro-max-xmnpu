# xmnpu P1 Softmax rank-4 通道轴主机 lowering SDK 同步（2026-12-24 17:55）

## 1. 范围与结论

- Round 25：ONNX `Softmax(axis=1/-3)` on rank-4 NCHW f16 主机 lowering
  （`tools/xmnpu_lowering.py::_lower_softmax`）：物理 NLC `[N,H,W,Cp]`，`rows=N*H*W`、
  `cols=C`、`cp=align16(C)`，复用既有 `xmnpu_ops.softmax_f16`（f32 max/exp/sum，f16 输出）；
  输出 ready 带 `rank=4,N,H,W,C,Cp,logical_shape`、NCHW 逻辑输出、无 `nhwc`。
- 拒绝：rank-4 非通道轴（H/W，含默认 axis=-1 归一化为 3）、NHWC-flag 输入视图、
  其他秩与 `rows>60000`，均 `E_LOWERING`；rank-2/3 last-axis 路径不变。
- 独立复核 kc-ir Team task-28 → task-29：主功能 PASS（独立 probe 17/17）；唯一 MEDIUM
  （`[1,8,8,8]` + dead `Transpose(perm=[0,3,1,2])` + `Softmax(axis=1)` 静默按 C 归一化，
  max_abs 0.26595）在 `_operand_ready_same` 后增 `if r.get("nhwc"): raise _err("E_LOWERING", ...)`
  后修复并加负例；delta PASS。复核笔记 `notes/xmnpu-softmax-rank4-review.md`
  sha256 `ecf4a3925a7576267d51fb6049d6e98602feefac62998ea20330bb272571452e`
  （181 行）。low: rows>60000 只由 probe 覆盖（未固定进仓库测试）、
  rank3 默认 pack 既有不支持、padding 警告既有；均未阻断。
- 仅主机 lowering/interpret：**未触设备、无新 ELF/plan、无 guard/preflight 规则或 waiver
  变更、无新增缓存/产物入库**。既有 ReduceMean 15:14、ReduceProd 17:09、CT16、Gather K>64、
  E1 纯 VMEM、loop8/TMA 冻结、AB2b blocker、S1f 冻结、S1e NOT RUN 边界均不变。

## 2. 同步文件（root → `sdk/xmnpu/`，逐字节一致）

| 文件 | 大小 | sha256 | 状态 |
|---|---:|---|---|
| `tools/xmnpu_lowering.py` | 222,611 | `fb2bcd7ecaec5090d12c6f235c9db49af60442d68d7a5ca625a1b77206a12cab` | 更新（rank-4 axis=1/-3 + NHWC guard） |
| `tools/test_xmnpu_lowering.py` | 60,107 | `f3f31bf01b939dff5fa26c7a3fa065384794acfcb12a6bb1f15fb265ade91ee3` | 更新（117→122，5 checks） |
| `notes/xmnpu-p1-softmax-rank4.md` | 5,731 | `7ecb4118223deb38fc72e60d2a25573d4ef446a416aaf4896c49d030d6834de9` | 新增 |
| `notes/xmnpu-softmax-rank4-review.md` | 13,387 | `ecf4a3925a7576267d51fb6049d6e98602feefac62998ea20330bb272571452e` | 新增（独立复核 + Delta） |
| `notes/xmnpu-lowering.md` | 71,125 | `13032afd55a8169f89700c03d04eb529b2f0fe0227faac35cc061d9639da7de4` | 更新（§18） |
| `notes/xmnpu-toolchain-status.md` | 172,571 | `a89b5d4ba81c7a4f949490534605cc9c8dbf5291968b97ffebf631f9c6d1c518` | 更新（§79） |
| `notes/xmnpu-v1-acceptance.md` | 81,625 | `3d0a342e177b9b7c952353f9bbafc2ed1c1781c45cfab0bbb34222c822c8b054` | 更新（17:50 口径） |
| `notes/xmnpu-p1-sdk-sync-20261224-softmax-r4.md` | 本文 | — | 新增同步记录 |

- 无其他工具/ELF/guard 改动；`tools/xmnpu_ops.py` 等未变。
- 同步产物：增量 2 篇 notes（含复核与本文）、更新 2 工具 + 3 篇 notes，另同步 README/SDK 文档。

## 3. 验证证据

- 主机（代码变更后）：`test_xmnpu_lowering.py` **122/122**（原 117；新增 `softmax_r4`
  `[2,7,3,4]` 非对齐 C、`softmax_r4_c1`、`softmax_r4_axis_neg3`、
  `softmax_r4_axis3_rejected`、`softmax_r4_nhwc_flag_rejected`）；
  `test_xmnpu_ir.py` 34/34、`test_xmnpu_compile.py` 30/30、`test_xmnpu_guard.py` 209/209、
  `test_xmnpu_preflight.py` 65/65、`test_xmnpu_robustness.py --no-write` 40/40、
  QA 26/26（35.7 s）。全部通过。
- 独立复核：kc-ir task-28 独立 probe 17/17（C=7/1/17、axis=-3、下游 ReduceMean+Conv1x1、
  rank2/3 手工 NLC、rows 60000/60200 拒绝、metadata）；fix 后 task-29 delta PASS，
  原反例 `E_LOWERING`、正常 NCHW `[2,7,3,4]` max_abs 2.91e-4。
- 无设备/ADB 操作；无 plan/ELF/meta/evidence 产物变化；`git diff --check` 待收尾检查。

## 4. 文档与计数

- 更新：`README.md`（Softmax host 状态与同步段/计数）、`sdk/README.md`、
  `sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、本同步记录。
- 同步后 sdk/xmnpu 元数据（以实测为准）：
  - `tools/`：247 个 .py；`notes/`：249 篇 .md（notes/ 252 文件）；
  - `sdk/xmnpu` 总文件：1,373（旧 1,370 + 2 篇新笔记 + 本次同步记录）；
  - 总字节：296,328,113 B（旧 296,289,521 B）。
- SDK 旧条目保留为历史，不回改；本轮为最新快照。

## 5. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
tools/mlvenv/bin/python tools/test_xmnpu_ir.py
tools/mlvenv/bin/python tools/test_xmnpu_compile.py
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
```

## 6. 未决/后续

- 仅主机扩展：Softmax rank-4 通道轴未真机；H/W 等非通道轴、NHWC 逻辑视图、rank-5、
  任意 axes、f32/i8/fp8 通用 Softmax、性能与 Gate M2/M3 未达。
- 既有设备冻结边界不变（见 §1）；总计划见 `notes/xmnpu-v1-acceptance.md` §0 与
  `notes/xmnpu-p1-softmax-rank4.md`、`notes/xmnpu-lowering.md` §18。
