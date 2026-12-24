# xmnpu SDK 补同步：P4 ORT CPU 性能基线（2026-12-24 11:xx）

> 事实源：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目`；`sdk/xmnpu/` 为交付快照。
> 本次为 P4 ORT CPU 主机基线（`tree-559028cc97834dc4` / Team task-15）与相关验证文档的补同步。
> 不包含设备证据、ELF/plan、模型或报告（`models/` 与 `artifacts/` 不随 SDK 同步）。

## 1. 本轮新增/更新

### tools（2 个新增）

| 文件 | 字节 | sha256 | 说明 |
|---|---:|---|---|
| `tools/xmnpu_ort_baseline.py` | 52911 | `02a48aa15dd3a9f2f4ffc755cf4c068766c46364ac6d2878ea904abf5380377a` | 主机 ORT CPU 23 模型 f32 性能基线工具（1286 行） |
| `tools/test_xmnpu_ort_baseline.py` | 29581 | `87c68ebdee7fc82f3f6ba8b1575ec171402b068c2a88dbd2d5f47178d3906fa7` | 26 项单测/集成（601 行） |

### notes（2 篇新增、3 篇更新 + 本同步记录）

| 文件 | 字节 | sha256 | 说明 |
|---|---:|---|---|
| `notes/xmnpu-ort-baseline.md` | 13815 | `958a6d208366fa6f7a7252b4a5846b3c88fabeb4062aeb174e701f250e35a05b` | 新增：口径/配置/23 模型结果/限制/复现（178 行） |
| `notes/xmnpu-toolchain-status.md` | 142920 | `12ea2c9702fb5715dd5493472bea045266cd0149baa82cd8038a3918e6d5ad70` | 更新：新增 §67（1536 行） |
| `notes/xmnpu-v1-acceptance.md` | 67525 | `7f77728087ceec262ab1440606b0a0204180f1e4c4140a9591069ad64344b88e` | 更新：11:05 校准（640 行） |
| `notes/xmnpu-p4-bench.md` | 11972 | `efeec0055f361771dde56f7d77b65880cb79798ade9c49d6abd439eb4a056d21` | 更新：顶部 ORT 基线交叉指针/不可直接比口径（147 行） |
| `notes/xmnpu-p4-sdk-sync-20261224-ort.md` | 见下 | 本文件 | 新增：本次同步记录（不参与自哈希） |

## 2. 本轮事实与复核

- 工具（`tools/xmnpu_ort_baseline.py`）由 Team task-15 子代理交付；lead 独立复核：
  `test_xmnpu_ort_baseline.py` **26/26 PASS（10.488 s）**；
  `--models all --check` rc=0、23/23 ready（不推理）；全量独立重跑 23/23 ok
  （`/tmp/ort_cpu_baseline_lead.json`）并核对正式报告 sha256
  `6b21ade45302b3756f18ed63ddcbc0b8723ed85d06ffeba3c5dbae46735b790e`。
- 配置：Linux x86_64 / i5-10400F 12 vCPU / Python 3.11.2 / ONNX Runtime 1.32.0
  （CPUExecutionProvider、intra=inter=1 线程）、warmup=2、iterations=5、固定 golden 输入；
  计时仅含 `InferenceSession` 构造与 `session.run`，不含输入构造/磁盘读取。
- 结果：23/23 `status=ok`、`failure_classes={}`；golden 诊断 `match=21`、
  `reference_golden_diff=2`（`mobilenetv2_int8` max_abs 2.2420241832733154、
  `shufflenetv2_int8` 1.2068002223968506；均为 ReferenceEvaluator int32 golden 差异，
  记诊断不记失败）。`tinyyolov3` 在 ORT CPU 可运行且 match，但 xmnpu importer 的 Loop
  限制不变。
- 边界：这是**主机 CPU f32 参考基线**，与设备 f16 `models/reports/p4_bench.json` 的精度
  路径/执行单元/搬运/测量方式不同，**不可直接相除算加速比**；仍缺 ORT GPU、xnnl、
  手写/同精度设备 A/B 与逐算子/内存剖析。报告与 JSON 不进入 SDK（根工作区
  `models/reports/ort_cpu_baseline.json` 7,922 行 / 213,212 B）。
- 无设备操作：本任务全程主机离线，不触 adb/su/NPU，不改变 S1f 冻结、AB2b blocker、
  loop8/TMA 计数循环冻结或 E1 边界。

## 3. SDK 计数与同步清单

- 同步前：`237 tools / 221 notes.md`（notes/ 224 文件），SDK **1,333 文件 / 295,620,085 B**。
- 本次复制：2 个 tools + 5 个 notes（新增 ort 笔记、同步记录，更新 toolchain/acceptance/
  p4-bench；同一内容同时写入 `sdk/xmnpu/tools` 与 `sdk/xmnpu/notes`）；同步记录另计入
  notes 文件数。
- 同步后：**239 tools / 223 notes.md**（notes/ 226 文件），SDK **1,337 文件 / 295,730,043 B**
  （约 296.0 MB；准确字节数在落盘后统一回填）。root 与 SDK 中本轮复制的文件 SHA-256 一致；
  `__pycache__`、ELF/plan、artifacts、models 与报告未入 SDK。
- 离线回归：QA 26/26、guard 209/209、preflight 65/65、ORT 26/26、ORT `--check` 23/23；
  其余最近一次全量离线回归（E1 轮 2026-12-24 10:39）沿用。

## 4. 相关文档

- `notes/xmnpu-ort-baseline.md`（基线与限制）
- `notes/xmnpu-toolchain-status.md` §67（本轮记录）
- `notes/xmnpu-v1-acceptance.md` 11:05 校准（验收 3/4 口径）
- `notes/xmnpu-p4-bench.md` 顶部交叉指针
- `README.md`、`sdk/README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`
