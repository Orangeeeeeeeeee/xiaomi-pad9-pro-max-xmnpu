# P4 严格 ULP 诊断工具与状态说明（xmnpu_ulp_report）

> **口径声明**：本 note 仅描述一个**只读诊断工具**与当前严格 ULP 状态。
> **不修改任何门禁/阈值/验收口径/证据**；不把 atol 门禁通过表述为严格 ULP 达标；
> 不宣告任何新 PASS。严格 ULP 口径决策（Path A/C）仍待用户确认（见
> `notes/xmnpu-p4-ulp-fix.md` 头部状态），本工具不改变该状态。
>
> 分支：`qwen/ulp-diag`（基线 main `08c47f2`）；仅主机/离线，未触设备/ADB/NPU。

## 1. 目的

P4 正确性收口需要把两件事**明确分开**：

1. **atol/rtol 门禁通过**（当前发布门禁，f16 默认 atol=rtol=0.02）；
2. **严格 ≤1–2 ULP 达标**（路线图 §0 目标，当前仅诊断、非门禁）。

`tools/xmnpu_ulp_report.py` 提供可复现的严格 ULP 诊断：输入参考/输出数组文件，
输出 JSON + Markdown，逐对报告 `max_ulp`、`max_ulp_nonzero`、abs 误差、
NaN/Inf/subnormal 计数、`atol_pass` 与 `strict_ulp_pass`（相互独立），
以及不可比情况的结构化错误。

## 2. 工具用法

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"   # 或本工作树

# 单对比较
tools/mlvenv/bin/python tools/xmnpu_ulp_report.py \
    --ref ref.npy --out out.npy [--meta meta.json] [--json report.json] [--md report.md]

# 目录批处理（按相对 stem 配对；未匹配文件记为结构化错误，不静默丢弃）
tools/mlvenv/bin/python tools/xmnpu_ulp_report.py \
    --ref-dir DIR --out-dir DIR [--pattern '*.npy'] [--npz-key KEY] \
    [--json report.json] [--md report.md]
```

- 默认策略镜像 `tools/xmnpu_e2e_model.py`：`atol=rtol=0.02`、`ulp_target=2`
  （`ULP_TARGET`）、`ulp_domain_min_abs=1e-3`（`ULP_NONZERO_ABS_MIN`）。
  可经 `--meta` JSON 或 CLI 覆盖（CLI 优先；来源记录在 `policy_source`）。
- 输出**确定性**：无时间戳，相同输入产生字节相同的 JSON/Markdown（测试覆盖）。
- 退出码：`0` 全部可比；`1` 用法/IO/meta 致命错误；`2` 存在结构化结构错误对。
- **只读**：仅读取输入；拒绝把 `--json`/`--md` 写到任何输入路径；不触设备/网络。

## 3. ULP 定义（确定性、可复现）

- 采用 IEEE-754 **有序整数（单调）键表示**，与 `tools/xmnpu_model_lib.py:1093`
  `ulp_diff` 的 `ieee_ordered_uint` 基一致：
  `key = (~bits & mask)`（符号位为 1）否则 `bits | sign_bit`；±0 归一为正零键。
- ULP 距离 = `|key_ref − key_out|`；相邻可表示值恰差 1，**含 subnormal↔normal
  边界**，故 subnormal 原生正确处理（无 epsilon 技巧）。
- **NaN/Inf 不伪造 ULP**：任一侧非有限的元素被排除出 ULP 统计，计入
  `non_finite_count`（附 nan_ref/nan_out/nan_both/nan_mismatch、
  inf_ref/inf_out/inf_same_sign/inf_mismatch 细分）。
- ULP 基为**输出 dtype**（NPU 输出即 f16）；ref dtype 不同时 ref cast 到输出
  dtype（仓库约定 `ref_cast_to`）；绝对误差在 float64 计算。
- `atol_pass`：所有有限对满足 `|out−ref| ≤ atol + rtol·|ref|`（float64）；
  NaN/NaN 与同号 Inf 记为 close（`tools/xmnpu_model_lib.py` `compare_arrays` 约定）；
  单边 NaN/Inf 或异号 Inf 记 fail。
- `strict_ulp_pass`：要求 `non_finite_count == 0` **且** `max_ulp_nonzero ≤ ulp_target`
  （非零域 = 有限且 `|ref| ≥ ulp_domain_min_abs`）；非零域为空时为 `None`
  （不可判定），存在任何非有限元素时为 `False`。
- `max_ulp`（全有限元素）与 `max_ulp_nonzero`（严格门禁域）分别报告；
  near-zero/subnormal 放大只影响 `max_ulp` 诊断（与既有审计口径一致）。

## 4. 当前严格 ULP 状态（引用既有审计，非本工具新测量）

来源：`notes/xmnpu-p4-ulp-audit.md`、`notes/xmnpu-p4-ulp-fix.md`、
`tools/xmnpu_e2e_model.py`。以下为**历史 host/device 诊断记录**：

- **严格口径（≤2 ULP on |ref|≥1e-3）当前 Fail**；`strict_ulp_required=false`，
  门禁仍为 atol/rtol。
- **atol 门禁当前 Pass**：15 个 v1 f16 模型 + 5 个 extended 模型 device PASS
  （fail_count=0），但 `max_ulp`/`max_ulp_nonzero` 多数远超 2：
  mobilenetv2 15115（`max_ulp_nonzero` 14718）、tinyyolov2 12367、
  super_resolution 942；candy/mosaic 严格 ULP 20681/22266（仅诊断，declared atol=0.6）；
  extended：seq_tagging_mlp 119、embedding_lookup 16。
- 根因（非单点 kernel bug）：f16 存储舍入逐层累积；conv bias device second-rounding
  （主机仿真最大 94–95 ULP，融合 bias 后最大 1 ULP）；累加顺序差异（host f32 accum
  vs ORT/device 可差 1 ULP，单层探针 3 seeds max_ulp_all=1）；near-zero ULP 放大。
- 主机 conv 参考自身字节精确：`test_xmnpu_onnx_conv.py --local-only` 9/9 exact。
- 结论（既有）：strict ≤2 ULP 作为 15 模型发布门禁**当前证据不支持**；
  需 Phase 2（f32 accum + bias 融合自研 conv）或重新定义验收口径，且口径决策待用户确认。

**本工具不改变上述状态**；它把"atol 通过"与"严格 ULP 达标"的区分固化为可复现命令。

## 5. 测试证据

`tools/test_xmnpu_ulp_report.py`（23 项，全部 PASS；1 项条件 SKIP）：

- exact / 1 ULP / 2 ULP（边界通过）/ 3 ULP（**atol_pass=true 且 strict_ulp_pass=false**，
  即本任务要区分的核心情形）；
- subnormal 步进、subnormal↔normal 边界、±0 归一（0 ULP）；
- NaN/Inf：单边 NaN、双 NaN、同号/异号 Inf——不伪造 ULP，`non_finite_count` 细分正确；
- 形状不匹配、文件缺失、非浮点 dtype、空数组 → 结构化错误/空语义；
- 目录批处理（匹配 + 未匹配 ref/out 均记录）、.npz 单数组/多数组/键/坏键；
- meta 与 CLI 策略覆盖及来源记录、坏 meta 致命退出；
- JSON/Markdown 字节稳定性（两次运行字节相同）、stdout JSON 模式；
- 只读保证：输入哈希不变；拒绝写输出到输入路径；
- `py_compile` OK；真实仓库 smoke 条件执行（见 §6 缺口，当前 SKIP）。

复现：

```bash
TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_ulp_diag" \
  tools/mlvenv/bin/python tools/test_xmnpu_ulp_report.py   # PASS 23/23
```

## 6. 数据缺口（如实记录，不伪造）

- **仓库当前不存在任何 `.npy`/`.npz` 数组文件**（已全仓搜索，排除 mlvenv），
  因此真实模型输出无法在本工作树用本工具直接比较；`test_real_repo_smoke` 条件 SKIP。
  要用真实数据，需先把 host/device 输出落盘为 `.npy`（例如经既有 e2e/runner 流程），
  本工具只读消费。
- 本任务不触设备，故无 device 输出可比；§4 数值均为既有审计记录，非新测量。
- 工具不重算模型级 `max_ulp`（那是 `tools/xmnpu_e2e_model.py` 的职责）；
  它只比较给定的数组文件对。

## 7. 限制

- ULP 基为输出 dtype；ref cast 到输出 dtype 度量的是**输出量化误差**，
  不是 f32 参考误差（与仓库 `ref_cast_to` 约定一致）。
- NaN/Inf 元素不参与 ULP 统计；`strict_ulp_pass` 在任何非有限元素存在时为 False。
- 非零域为空（全部 |ref| < 1e-3）时 `strict_ulp_pass=None`（不可判定），不视为 PASS。
- 目录配对按相对 stem；ref/out 后缀可不同（.npy↔.npz），多匹配记 `out_ambiguous` 错误。
- `.npz` 多数组必须 `--npz-key`；该键作用于所有 .npz 读取（ref 与 out 同键）。
- f64 输出的 ULP 计数若超过 2^53 在 float64 中不精确（病态情况，f16 场景不涉及）。
- 输出无时间戳以保证字节稳定；可复现性仅依赖输入文件与策略参数。

## 8. 本分支改动

- 新增 `tools/xmnpu_ulp_report.py`（只读 CLI 诊断工具）。
- 新增 `tools/test_xmnpu_ulp_report.py`（23 项测试）。
- 新增本 note `notes/xmnpu-p4-ulp-diag.md`。
- **未修改** README、`notes/xmnpu-toolchain-status.md`、验收口径、models.json、SDK、
  任何门禁/阈值/默认路径；未宣告新 PASS。