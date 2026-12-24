# xmnpu SDK 补同步：P1 ConvTranspose（stride=1）主机 lowering（2026-12-24 13:05）

> 事实源：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目`；`sdk/xmnpu/` 为交付快照。
> 本轮为 P1 ConvTranspose stride=1 主机 lowering 收尾补同步（`tree-49d79c4c09e76b9d`，
> Round 16，Team task-18 由 kc-lower 实现、Team task-19 由 kc-ir 独立复核）：
> ONNX importer→IR→lowering 复用既有 Conv 通路，**纯主机/解释验证，未上机**。
> **无新 ELF/guard 规则/waiver，不改 guard/preflight 行为。**

## 1. tools（4：3 更新 + 1 新增）

| 文件 | 字节 | sha256 | 说明 |
|---|---:|---|---|
| `tools/xmnpu_ir.py` | 47545 | `1c844fc1e75ab0cae041c38b7944a11e94f2b9e2b0f9820e863c304539e66452` | `EXTRA_OPS`/`OP_CATEGORY` 加 `ConvTranspose`，`IR_OPS`/`IMPLEMENTED_OPS` 75→76 |
| `tools/xmnpu_lowering.py` | 217670 | `5ffb5f6e0fb53603cfa8a1063cac7d38b6c432ba98a63a313d5a155dc042ad19` | ConvTranspose stride=1 等价映射到 Conv 路径（权重空间翻转 + `effK-1-pad` + 组/dilation/bias） |
| `tools/test_xmnpu_ir.py` | 144393 | `478a6afb5c8bd0bae642ca0451f1aef5bd4009debd974759dfcf9cb53baceced` | IR registry 测试适配 76 ops |
| `tools/test_xmnpu_convtranspose.py` | 14389 | `b2e516e4775ec04f641d2e037414d49a0f8d06528b3b5e3636c3d28c9718abec` | 新增 22 用例：6 数值（含 SAME_UPPER/SAME_LOWER、group/dilation/非对称 pad/1×1 bias）+ 8 诊断；f16 rank-4 N=1 |

## 2. notes（5：4 更新 + 1 新增 + 本同步记录）

| 文件 | 字节 | sha256 | 说明 |
|---|---:|---|---|
| `notes/xmnpu-convtranspose.md` | 4943 | `05d11eeda64ce5cb8289430eaf8fbc8b87b7ed61c38e742d1f42a19dbe643cad` | 新增专题：等价映射、实现、边界、测试、独立复核与未真机声明 |
| `notes/xmnpu-lowering.md` | 66838 | `3086f9740dba83b7811c085061216fdb3d9b5c423d1b36d558fd78d7f7312511` | header 同步、§16 追加 ConvTranspose |
| `notes/xmnpu-ir-v2.md` | 32965 | `c08ac0f6f0c9be79310be33c1876573642a1b6e576f93a68946c78ecbdf92f18` | 75→76、算子表与覆盖注记 |
| `notes/xmnpu-toolchain-status.md` | 152016 | `e3aa4b328e8092b9477d785f7c31f6845b5b0287bf563d9bab8c9dae346e3ba3` | 追加 §71（主机 lowering，未真机） |
| `notes/xmnpu-v1-acceptance.md` | 71666 | `15df95fce2a40e8af395817da1a8833c029c7810976d8c5f299973144c07608b` | 13:05 校准、§0 当前表与边界更新、§2 表 76 ops |
| `notes/xmnpu-p1-sdk-sync-20261224-convtranspose.md` | 见文件 | 本文件 | 本轮同步记录（不参与自哈希） |

## 3. 主机结果与边界

- 实现范围：rank-4 N=1 f16，stride=(1,1)、output_padding=0、常量权重/偏置、
  支持 group≥1、dilation≥1、非对称 pad、auto_pad 由 importer 解析为 pads、1×1/一般 KH×KW。
- 明确拒绝：stride≠1、output_padding≠0、rank≠4、N≠1、动态权重/偏置、权重形状/分组不符、
  负等效 pad。
- 主机测试：`test_xmnpu_convtranspose.py` **22/22**、`test_xmnpu_lowering.py` **99/99**、
  `test_xmnpu_ir.py` **34/34**、`test_xmnpu_compile.py` **28/28**、QA **26/26**（34.2 s）。
- 独立复核：kc-ir 只读复核 PASS，8 组 SAME pads 对照 ORT 逐位一致，数值
  max_abs 2.45e-4–2.80e-4；lead 独立 ORT 对照 12 组合 max_abs ≤5.99e-4；
  无设备操作、无新 ELF/plan/evidence、无 guard 变更。
- 边界：**仅主机 lowering/interpret 语义**；不证明真实 ConvTranspose 内核或真机输出，
  也未实现 stride>1/output_padding>0/动态权重。AB2b blocker、loop8/TMA 计数循环冻结、
  S1f 冻结、S1e NOT RUN、Gate M2/M3 未达均不变。

## 4. SDK 计数与同步清单

- 同步前：**242 tools / 228 notes.md**（`sdk/xmnpu/notes/` 231 文件），全 SDK
  **1,345 文件 / 295,843,233 B**。
- 本次复制：4 tools（3 更新 + 1 新增）+ 5 notes（4 更新 + 1 新增）+ 本同步记录 = 10 个文件写入
  `sdk/xmnpu/tools/`、`sdk/xmnpu/notes/`；无 runner/guard/preflight 改动。
- 同步后：**243 tools / 230 notes.md**（`sdk/xmnpu/notes/` 233 文件），全 SDK
  **1,348 文件 / 295,883,049 B**。
- root 与 SDK 的对应 tools/notes 文件 SHA-256 一致；`__pycache__`、ELF/plan、`artifacts/`、
  `models/` 与报告未入 SDK。
- 同步收尾：`sdk/README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md` 与根
  `README.md` 更新计数/时间线与本次记录指针。

## 5. 相关文档

- `notes/xmnpu-convtranspose.md`；`notes/xmnpu-lowering.md` §16；
  `notes/xmnpu-ir-v2.md`；`notes/xmnpu-toolchain-status.md` §71；
  `notes/xmnpu-v1-acceptance.md` 13:05；本同步记录。
