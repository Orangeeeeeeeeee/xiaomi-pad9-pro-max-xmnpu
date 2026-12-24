# xmnpu SDK 补同步：P1 Reduce Mean/Sum/Max/Min 主机 lowering（2026-12-24 13:54）

> 事实源：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目`；`sdk/xmnpu/` 为交付快照。
> 本轮为 P1 ONNX Reduce（Mean/Sum/Max/Min 空间 `{2,3}` 与单轴 H/W）主机 lowering 收尾补同步：
> `tools/xmnpu_lowering.py:_lower_reduce` 支持 4 个 op（rank-4 NCHW f16 输入、NLC 对齐缓冲），
> 空 axes + `noop_with_empty_axes=1` alias 输入；`xmnpu_ops.reduce` sum/mean f32 树形累加、
> max/min f16 树形，`inner > MAX_DIM(65535)` 预检。**纯主机/解释验证，未上机**；
> **无新 ELF/plan、无 guard/preflight 规则/waiver 变更、无设备操作。**

## 1. tools（2：更新）

| 文件 | 字节 | sha256 | 说明 |
|---|---:|---|---|
| `tools/xmnpu_lowering.py` | 221361 | `bdd516940b3bffcccc812424adaaf14e71f3111147b5a2dc0f60760f227c9cfa` | `_lower_reduce` 扩展 Mean/Sum/Max/Min、空间/单轴 H/W、noop alias；`inner>MAX_DIM` 预检并拒绝任意轴组合/单轴 keepdims=0/Prod/NHWC |
| `tools/test_xmnpu_lowering.py` | 56540 | `1d53b778c722904c42fa719932265b1001424a5ee31cb534674e39b1b1823694` | 99→114 check：spatial Sum keep0、Max/Min 全负 keep1、W-mean/H-sum keep1、noop、axes/单轴 keep0/Prod/inner 上限诊断 |

## 2. notes（5：3 更新 + 2 新增 + 本同步记录）

| 文件 | 字节 | sha256 | 说明 |
|---|---:|---|---|
| `notes/xmnpu-p1-reduce.md` | 5419 | `4087171f9d03130bd8e18b14ecea1403c7d31743f28cd1cbbab595120d070860` | 新增专题：支持几何、数值路径、边界、测试、独立复核与未真机声明 |
| `notes/xmnpu-reduce-review.md` | 11994 | `7de5a12b4d41a05a64e36756fa44395e0858f2b084d8f19ffeefa05234b8a671` | 新增独立复核报告（143 行）：PASS + MEDIUM inner 上限后修复、delta 复验 PASS |
| `notes/xmnpu-lowering.md` | 68725 | `7f43df37aaab2e5337938d70bf40c439bfcfc4e89e35db161208ac27a78c3d19` | header 13:48/114 项；追加 §17 Reduce 扩展 |
| `notes/xmnpu-toolchain-status.md` | 154376 | `86f5beb76239303ef5281a205d8688e23b5f3ea1f4bd58407a10d171ccb15166` | 追加 §72（主机 lowering，未真机） |
| `notes/xmnpu-v1-acceptance.md` | 73097 | `44a9f6b1b5c74b240bca71f6734caa73fa2913b28df051eb9c0219776a70dc57` | 13:48 校准、顶部 Reduce 结果、§0 当前表与边界更新、§5 历史快照注记 §20–§72 |
| `notes/xmnpu-p1-sdk-sync-20261224-reduce.md` | 见文件 | 本文件 | 本轮同步记录（不参与自哈希） |

## 3. 主机结果与边界

- 支持：`ReduceMean/ReduceSum/ReduceMax/ReduceMin`（rank-4 NCHW f16）空间 axes `{2,3}` keepdims 0/1；
  单轴 `{2}`（H）或 `{3}`（W）keepdims=1；空 axes + `noop_with_empty_axes=1` alias 输入（`reduce_noop`）。
- 数值：sum/mean 先 f32 树形累加（mean 乘 `1/D` 再转 f16），max/min 用 f16 树形归约；
  全负输入确认无零 padding 泄漏。`inner > xops.MAX_DIM(65535)` 在调用前给出结构化 `E_LOWERING`
  （TMA row-stride 限制；复审 MEDIUM 修复）。
- 明确拒绝：缺省/全轴、其他 axes 集合、单轴 keepdims=0、`ReduceProd`、rank≠4、NHWC view、
  `inner>MAX_DIM`；直接 IR 重复 axes/keepdims 非 0/1 未校验（importer 拦截，既有 LOW）。
- 测试：`test_xmnpu_lowering.py` **114/114**（99→114）、`test_xmnpu_ir.py` 34/34、
  `test_xmnpu_compile.py` 28/28、`test_xmnpu_guard.py` 209/209、`test_xmnpu_preflight.py` 65/65、
  QA 26/26（36.1 s）。kc-ir 独立复核（Team task-20/21）最终 PASS（numpy 84/84、ORT 16/16、
  边界探针）；报告 sha `7de5a12b…`。
- 边界：**仅主机 lowering/interpret 语义**；不证明 ONNX Reduce 真机输出，不改变 AB2b blocker、
  loop8/TMA 计数循环冻结、S1f 冻结、S1e NOT RUN、E1 仅纯 VMEM count∈{0,1,2} 或 Gate M2/M3 未达。

## 4. SDK 计数与同步清单

- 同步前：**243 tools / 230 notes.md**（`sdk/xmnpu/notes/` 233 文件），全 SDK
  **1,348 文件 / 295,883,049 B**。
- 本次复制：2 tools（更新）+ 5 notes（3 更新 + 2 新增）+ 本同步记录 = 8 个文件写入
  `sdk/xmnpu/tools/`、`sdk/xmnpu/notes/`；无 runner/guard/preflight 改动。
- 同步后：**243 tools / 233 notes.md**（`sdk/xmnpu/notes/` 236 文件），全 SDK
  **1,351 文件 / 295,923,869 B**。
- root 与 SDK 的对应 tools/notes 文件 SHA-256 一致；`__pycache__`、ELF/plan、`artifacts/`、
  `models/` 与报告未入 SDK。
- 同步收尾：`sdk/README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md` 与根
  `README.md` 更新计数/时间线与本次记录指针。

## 5. 相关文档

- `notes/xmnpu-p1-reduce.md`；`notes/xmnpu-reduce-review.md`；`notes/xmnpu-lowering.md` §17；
  `notes/xmnpu-toolchain-status.md` §72；`notes/xmnpu-v1-acceptance.md` 13:48；本同步记录。
