# P4 非 CNN / 异形状模型补齐（xmnpu 通用编译器 v1.0 真实性）

> 执行：kc-p4；日期：2026-12-23；范围：模型库新增 + 本地覆盖矩阵 + CI 骨架 + 本笔记。
> 未触碰共享编译器（`xmnpu_compile.py` / `xmnpu_lowering.py` / `xmnpu_graph_compiler.py` /
> `xmnpu_onnx_min.py` / `xmnpu_onnx_int8.py` / `xmnpu_guard.py`）、未做真机测试、未 git commit。
> 流程更正：探测阶段曾误运行会调用 adb 的 `tools/test_xmnpu_onnx_gather.py`，详见 §10 第 9 条。
> **2026-12-23 17:55 口径更新**：初稿（12:24）记录 3/5 compile+interpret、2 个 lowering 缺口；
> 后续共享 lowering 改动（本任务未参与）已覆盖 `seq_tagging_mlp` 的 rank-3 输入与
> `embedding_lookup` 的 int64 Gather。当前 `tools/test_xmnpu_noncnn.py` 17:50 复核为
> **52/52 PASS**，`models/reports/p4_noncnn_matrix.json`（mtime 17:52:53）为
> **5/5 compile+interpret**；本笔记 §1/§6/§7/§9/§10 已同步该口径。仍仅主机侧，无真机验证。
> **2026-12-24 02:46 真机补证（lead）**：上述 5 个模型已在设备上以
> `tools/xmnpu_noncnn_device.py --run-device --model <id> --window-approved` 逐模型
> 单窗验证，**5/5 真机 PASS**（默认 f16 `atol=rtol=0.02` 门控；无重试、无 FROZEN）；
> 工具/guard/pin 细节、逐模型证据与边界见 §11。§1/§6/§9/§10 中“仅主机/未真机”的表述
> 为 2026-12-23 历史口径，当前状态以本条与 §11 为准。

## 1. 结论

新增 **5 个**控制流无关、固定种子、可复现的非 CNN / 异形状 ONNX 模型（opset 13、静态 shape、
无 If/Loop/Scan/动态维度），已接入模型库（`sources.json` / `manifest.json` / `models.json` /
`onnx/` / `prepared/` / `golden/` / 逐模型报告 / `reports/index.json` / README）。

- 模型库 **23/23** `oracle_ok`；`xmnpu_model_lib.py --verify-download` 23/23 sha256 通过。
- 逐模型覆盖（P1 f16，2026-12-23 17:50 复核）：**5/5 编译通过且本地解释一致**
  （`mlp_tabular`、`attn_pool`、`wide_deep_rec`、`seq_tagging_mlp`、`embedding_lookup`）。
  初稿（12:24）的 2 个 lowering 缺口已由后续共享 lowering 改动覆盖：
  - `seq_tagging_mlp`：初稿 P1 lowering 不支持 rank-3 图输入；当前 compile ok（plan 3,183 B）、
    interpret PASS（max_abs 2.49397e-04，max_ulp 16.0）；
  - `embedding_lookup`：初稿 P1 lowering 无 `Gather`（P0 旧前端仍拒绝 f32 data 的 Gather）；
    当前 int64 indices Gather 已降为 copy2d+gather，compile ok（plan 767 B）、interpret PASS
    （max_abs 5.43892e-05，max_ulp 0.0）。
- 新增 `tools/test_xmnpu_noncnn.py`（无设备；初稿 53 条断言，当前脚本 52 条，17:50 复核
  **52/52 PASS**）和
  `.github/workflows/xmnpu-local-ci.yml`（host 本地回归 + 默认不跑的真机 job）。
- 初稿既有回归结果（12:24；本轮未全部复跑）：`tools/test_xmnpu_model_lib.py` 8/8、`tools/test_xmnpu_e2e_model.py` 27/27、
  `tools/test_xmnpu_guard.py` 184 tests OK、`tools/test_xmnpu_preflight.py` 65 tests OK、
  `tools/test_xmnpu_compile.py` 28 passed、`artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS。

**边界**：初稿（2026-12-23）只做了**主机侧** analyze-only probe / P1 f16 compile / 本地
interpret 与 ORT golden；2026-12-24 02:44–02:45 已由 lead 经真机单窗补齐 **5/5 device PASS**
（§11，仍使用同一份 ORT golden 与 f16 M1 默认 `atol=rtol=0.02` 容差）。该门控不是严格
≤1–2 ULP：`wide_deep_rec`/`seq_tagging_mlp` 的 max_ulp 分别为 119/16（诊断值，见 G4）。
5 个模型为仓库内合成模型，不冒充公开真实模型；2026-12-24 起统一 e2e 注册表为 23 模型
（原 18 + 这 5 个），非 CNN 仅以 `suite=extended` 纳入 host compile/interpret/dry-run
元数据，仍未并入 v1 的 15/18 device 验收矩阵；独立 device 门禁边界见 §10/§11。

## 2. 新增模型

生成器：`models/export_noncnn_models.py`（纯 NumPy RNG + onnx.helper，opset 13、IR 7、全静态）。
运行 `--list` 可打印每个模型的说明与许可。

| id | 家族 | 输入 → 输出 | 图算子（节点数） | 生成种子 | prepared 节点/算子 | raw sha256 | 大小 |
|---|---|---|---|---|---|---:|---:|
| `mlp_tabular` | 表格 MLP | `features` f32 [1,32] → `probs` f32 [1,10] | Gemm×3, Relu×2, Softmax (6) | 20261223 | 6 / 3 | `84c24d6c14805089101885495800158bc7ac73f470e1bc6b26f7218880495b6a` | 18,734 B |
| `attn_pool` | 注意力池化 + 残差 | `query` f32 [1,16] → `embedding` f32 [1,16] | Gemm×2, Softmax, Add, Relu (5) | 20261224 | 5 / 4 | `3bb6fc3dcce08fbfc3a0d257cff94d986307a2670568e4e079baca2d30fb78cd` | 2,697 B |
| `wide_deep_rec` | Wide & Deep 排序 | `user_features` f32 [1,48] → `logits` f32 [1,16] | Gemm×3, Relu, Add (5) | 20261227 | 5 / 3 | `0902a95d61c98b4d211588977c67b88ad30b87c7739f010161c5ee67c9dd57ca` | 12,252 B |
| `seq_tagging_mlp` | 定长 token 标注 | `token_emb` f32 [1,16,8] → `logits` f32 [1,16,2] | Flatten, Gemm×2, Relu, Reshape (5) | 20261225 | 5 / 4 | `7aa6d3cf3d6d74d06cca706975cd79165d1ab4d8500e3ff8f990032cee0a5da9` | 41,957 B |
| `embedding_lookup` | 嵌入查表 | `token_ids` int64 [1,8] → `embeddings` f32 [1,8,8] | Gather×1 (1) | 20261226 | 1 / 1 | `429b9ba975b6c073afa0d9a6ae1dde71ba431ebbf772b1a316bd4cefd2bf24c9` | 2,358 B |

结构（全部无卷积、无控制流）：

- `mlp_tabular`：`Gemm(transB=1)` 32→64 → Relu → 64→32 → Relu → 32→10 → `Softmax(axis=1)`；
  偏置全零。
- `attn_pool`：固定“键/值”的单 query 注意力：`query @ K^T`（K f32 [16,16]，经 Gemm 转置 B）
  → `Softmax(axis=1)` → `@ V`（16→16）→ 残差 Add → Relu。特征维统一为 16，避免 padding 语义歧义。
- `wide_deep_rec`：wide 分支 Gemm 48→16；deep 分支 Gemm 48→32 → Relu → Gemm 32→16；
  两分支 Add → logits。
- `seq_tagging_mlp`：`Flatten(axis=1)` [1,128] → Gemm 128→64 → Relu → Gemm 64→32
  → `Reshape`（常量 shape `[1,16,2]`）。
- `embedding_lookup`：initializer 表 f32 [64,8]，`Gather(axis=0)` 以 int64 token id [1,8]
  查表，输出 [1,8,8]。输入是 ONNX 中少见的 **int64 非浮点输入**，因此同时暴露了
  Gather 的 dtype 支持边界。

## 3. 来源与许可

- 来源：全部 5 个模型由仓库内脚本 `models/export_noncnn_models.py` **原始合成**，无任何
  第三方模型/数据/权重；权重由 `numpy.random.default_rng(seed)` 按上表固定种子生成，
  模型权重为 f32、偏置为 0（见各 `build_*` 函数）。
- 许可/权利：**不含第三方许可素材**；本仓库未附 `LICENSE` 文件（见根 `README.md` 末尾），
  因此不替这些合成模型另行授予许可——`sources.json` / `manifest.json` / `models.json` 中
  `license` 字段如实记录为：
  `in-repo generated (original synthetic ONNX; deterministic seeded weights; no third-party
  data/model/weights); repository has no LICENSE file (no separate license granted)`。
  项目所有者若要在发布时明确许可，可统一改为所选许可证。
- 记录位置：`models/sources.json`（`origin=local_export`、`generator`、`generator_function`、
  `seed`、`category`、`priority=P1`、`license`）、`models/manifest.json`（生成后
  `source=local_export:models/export_noncnn_models.py::<fn>`、sha256、size、license）、
  `models/models.json` 的 `source` 子字段、逐模型 `models/reports/<id>.json` 的 `generated_at`。
- 这些模型是明确标注的**合成**模型，不冒充公开基准；设计目标仅是覆盖非 CNN 家族/非 NCHW
  形状，并给编译器的缺口留下可复现证据。

## 4. golden 机制

- 参考：ONNX Runtime CPUExecutionProvider 1.32.0（本环境 ORT 可用；没有用到需要
  ReferenceEvaluator 的量化/自定义算子），`models/golden/<id>.npz` 由既有
  `tools/xmnpu_model_lib.py --oracle` 生成。
- 固定种子：`default_seed = 0`（库默认）；输入规则是既有库逻辑——f32 输入 uniform[-1,1]，
  int64 输入整数均匀采样 [0, 9]（对各模型输入 shape/dtype 取自 prepared 模型）。
- 重复自检：`--oracle` 默认 `repeat=2`，同一输入连续运行 ORT 两次，`self_check.bitwise_exact`
  全部为 true（5/5 exact）；模型、输入与输出均记录在 `models.json` / golden npz 的
  `__meta__` 中。`tools/test_xmnpu_noncnn.py` 用 `verify_golden()` 重跑 ORT 核对
  golden 可复现（5/5 `status=ok`）。
- golden 与 raw/prepared ONNX **均不入库**（沿用 `models/.gitignore` 的既有策略）；CI 通过
  `export_noncnn_models.py` + `download_models.py` + `--oracle` 现场重建。

## 5. 模型库接入改动

| 文件 | 改动 |
|---|---|
| `models/export_noncnn_models.py` | 新增；5 个 builder + `--only`/`--list`/`--out-dir`；schema/opset/IR 校验；原子写入 |
| `models/sources.json` | 追加 5 项（23 个模型）；记录 origin/generator/seed/license 等 |
| `models/download_models.py` | 新增 `generate_local()`：下载前按 generator 调用导出脚本；manifest 记录 local_export 来源、license 等 |
| `models/manifest.json` | 追加 5 项（23 个模型） |
| `models/models.json` | 5 个新条目 + `model_count/status_counts/op_gap_summary` 23 模型统计；`build_models_json()` 修复为**保留未知顶层登记字段**（见下） |
| `models/onnx/`、`models/prepared/`、`models/golden/` | 5 个模型的新产物（gitignore，本地生成） |
| `models/reports/<new id>.json`、`models/reports/p4_noncnn_matrix.json` | 5 个模型 prepare/oracle/golden 报告 + 覆盖矩阵 |
| `models/reports/index.json` | 23 模型索引；保留 4 个 `bench_reports` 登记并重算计数 |
| `models/README.md` | 说明 23 模型、§9 非 CNN 表、生成/校验/测试命令 |
| `tools/xmnpu_model_lib.py` | 1) 新模型 license/source 字段接入；2) 重建 models.json 时保留未知顶层字段；3) 重建 index 时保留非模型登记（`bench_reports`）并重算计数 |
| `tools/test_xmnpu_model_lib.py` | 模型数断言由硬编码 18 改为「等于 sources.json 模型数且 ≥18」 |
| `tools/test_xmnpu_noncnn.py` | 新增；无设备自检（模型库字段 + golden 复现 + dry-run/compile/interpret + 报告）；当前 52 条断言（初稿 53 条） |
| `models/reports/p4_noncnn_matrix.json` | 新增；覆盖矩阵机器可读文件 |
| `.github/workflows/xmnpu-local-ci.yml` | 新增 host-local + 默认跳过的 device-smoke 工作流 |
| `notes/xmnpu-p4-noncnn.md` | 本文件 |

### 5.1 修复 models.json 重建吞字段的问题

任务过程中发现既有 `build_models_json()` 只构造自己的顶层字段，而 `models.json` 里有其他
阶段维护的登记字段（`effective_model_count`、`excluded_models`、`p1_phase2_models`、
`p1_dispositions`、`p1_disposition_updated_at`、`non_v1_diagnostic_models`、
`non_v1_diagnostic_note`、`local_pass_models_21_50`、`local_pass_updated_at`、`e2e_summary`、
`e2e_updated_at`、`oracle_run`）。仅执行 `--only <新模型>` 重建就把这些字段清空/置 null。
已在 `tools/xmnpu_model_lib.py` 的 `build_models_json()` 中改为：对新构建的核心字段之外
保留旧文件的未知顶层键；并从 HEAD 版本恢复了本次已被清掉的历史字段（恢复后与 HEAD
逐键相等，随后 `--only <5> --oracle` 重跑验证字段仍在）。修复后既有 18 个模型条目内容
与 HEAD 逐项一致，仅新增 5 个条目和 23 模型汇总字段。

## 6. 覆盖矩阵（P1 f16，主机侧）

口径：
- **dry-run**：`xmnpu_compile` CLI 没有 `--dry-run` 标志。覆盖矩阵的干跑用的是 Python API
  `xmnpu_compile.compile_model(..., precision="f16", lowering="p1", analyze_only=True)`
  （导入/校验 + `probe_lowering` probe，不物化 plan）。CLI 的 `--analyze-only` 单独使用时
  只走 P0 诊断；`--precision f16 --analyze-only --json` 可以取得同一 P1 probe 结果。
  初稿曾记录人类可读模式因 `plan_bytes` 缺失触发 `KeyError`（G6）；2026-12-23 17:50 复核
  已修复（同一命令 rc=0）。
- **compile**：P1 f16 编译（`analysis.legacy_ir` 路径）。
- **interpret**：仅在编译产出了 plan 时，用既有 e2e 库的 `run_local`/`interpret` 对比
  ORT golden，默认容差策略 `atol=0.02, rtol=0.02`（f16 扩展策略，细节见 matrix 的
  `interpret.tolerance`）；最大绝对误差与最大 ULP 同时记录，**不将默认 atol/rtol 通过
  伪装成严格 ULP 通过**。

| id | dry-run（P1 probe） | P0 旧前端 compile | P1 f16 compile | 本地 interpret | max_abs | max_ulp | 缺口/诊断 |
|---|---|---|---|---|---|---|---|
| `mlp_tabular` | 通过（analyze_only，lowering_supported=true） | `lowering_unsupported`（Gemm, Softmax） | **ok**，plan 31,315 B | **PASS** | 3.4802e-05 | 1.0 | 无（P0 缺 Gemm/Softmax，P1 已覆盖） |
| `attn_pool` | 通过 | `lowering_unsupported`（Gemm, Softmax） | **ok**，plan 29,868 B | **PASS** | 3.40998e-04 | 1.0 | 无（P0 缺 Gemm/Softmax，P1 已覆盖） |
| `wide_deep_rec` | 通过 | `lowering_unsupported`（Gemm） | **ok**，plan 3,941 B | **PASS** | 7.49648e-04 | 119.0 | P1 功能通过；近零抵消导致 max_ulp 高，默认 atol/rtol 门控通过，**strict_ulp 未通过** |
| `seq_tagging_mlp` | 通过（analyze_only，lowering_supported=true） | `lowering_unsupported`（Flatten, Gemm, Reshape） | **ok**，plan 3,183 B | **PASS** | 2.49397e-04 | 16.0 | 后续 lowering 已支持 rank-3 输入；P0 旧前端仍缺 Flatten/Gemm/Reshape；默认 atol/rtol 通过，**strict_ulp 未通过** |
| `embedding_lookup` | 通过（analyze_only，lowering_supported=true） | exception：`[E_LOWERING] legacy P0 frontend rejected the graph: Gather data 'embedding_table' dtype 'f32' unsupported (i8/f16 only)` | **ok**，plan 767 B（legacy_ops：copy2d、gather） | **PASS** | 5.43892e-05 | 0.0 | 后续 lowering 将 int64 Gather 降为 copy2d+gather；P0 旧前端仍拒 f32 Gather；strict ULP 通过 |

机器可读版本：`models/reports/p4_noncnn_matrix.json`（schema `xmnpu.p4.noncnn_matrix.v1`；
2026-12-23 17:52:53 更新）。
另：P0 对前 4 个模型给出 `lowering_unsupported` 而非崩溃；对 `embedding_lookup` 给出显式
`XmnpuError` 异常——它仍是诊断性失败（未崩溃/未静默降级），但错误类型与其余不同。
初稿曾把 `seq_tagging_mlp` 的 rank-3 输入与 `embedding_lookup` 的 Gather 记为刻意保留的
缺口样例；当前 P1 lowering 已覆盖这两项，矩阵 5/5（见 §7 的 G1/G2 状态）。P0 的上述
限制仍在。

## 7. 缺口与阻塞清单

| # | 缺口/状态 | 影响模型 | 证据 | 后续/建议 |
|---|---|---|---|---|
| G1 | **已由后续 shared lowering 覆盖**：rank-3 序列输入 | `seq_tagging_mlp` | 初稿报错 `graph input 'token_emb' has unsupported rank 3 ([1, 16, 8]); ...`；2026-12-23 17:50 复核：dry-run lowering_supported=true，compile ok（plan 3,183 B），interpret PASS（max_abs 2.49397e-04，max_ulp 16.0） | 保留为 rank-3 回归用例；strict ULP 需另行核查（见 G4） |
| G2 | **已由后续 shared lowering 覆盖**：P1 Gather（int64 indices + f32 data） | `embedding_lookup` | 初稿报错 `lowering: op 'Gather' is not supported by P1 lowering (node 'gather_embedding')`；当前 compile ok（plan 767 B，legacy_ops copy2d+gather），interpret PASS（max_abs 5.43892e-05，max_ulp 0.0） | 保留为 int64 Gather 回归用例 |
| G3 | P0 旧前端 Gather 仅支持 i8/f16 data，f32 表直接 `E_LOWERING` | `embedding_lookup` | P0 error 原文见 §6；当前 P1 已通过，但 P0 仍拒绝 | 属旧前端已知 dtype 限制；若 P0 仍需保留，可把表转为 f16 另导出（但会改变模型语义/名称，不应为通过而伪造）或记录为 P0 限制 |
| G4 | `wide_deep_rec` max_ulp=119（近零抵消）、`seq_tagging_mlp` max_ulp=16；默认 atol/rtol 通过但 strict ULP 不通过 | `wide_deep_rec`、`seq_tagging_mlp` | matrix `interpret.max_ulp` 119.0 / 16.0、`tolerance.basis=atol_rtol`、`strict_ulp=false` | 需要 P1 GEMM/Add/Softmax 的 f16 累加顺序/归约精度核查；当前不把这两个模型标为“≤2 ULP 通过”（`embedding_lookup` max_ulp=0.0） |
| G5 | **已修复（2026-12-24）**：统一 e2e 注册表原固定 18 个，未纳入这 5 个新模型；现 `ALL_MODELS`/`MODEL_SPECS` 为 23（manifest 顺序：原 18 + 这 5 个），`EXTENDED_MODELS=18`、`TARGET_MODELS=5` | 全部 5 个 | `test_xmnpu_e2e_model.py` 29/29 PASS、`test_xmnpu_noncnn.py` 52/52 PASS、`--list-models` 23 行（M1 5 / extended 18）；口径与边界见 §10 第 4 条 | 非 CNN 以 suite=`extended` 进入 host 注册表；虽已有独立单窗真机 5/5 PASS（§11），**未并入 v1 的 15/18 device 验收矩阵**，真机仍走 `tools/xmnpu_noncnn_device.py` 独立门禁 |
| G6 | **已修复**：CLI 人类可读模式的 P1 干跑曾 `KeyError: 'plan_bytes'`（`probe_lowering` 返回无该键） | 所有 P1 模型的 CLI dry-run 展示 | 初稿实测 exit 1；2026-12-23 17:50 复核 `xmnpu_compile.py models/prepared/mlp_tabular.onnx --precision f16 --analyze-only` rc=0（`lowering: ok (analyze-only: no plan compiled)`），`--json` 与 Python API 正常 | 不再阻塞；保留为 CLI 回归注意点 |

说明：`P4` 任务目标要求的“至少 3 个真实可解释的非 CNN/异形状模型”已满足；当前达到
5/5 P1 f16 编译 + interpret 一致（初稿为 3/5 + 2 个明确缺口，缺口由后续 shared lowering
改动覆盖）。**本任务未**修改共享编译器、未改 guard；G1/G2 的修复由对应写范围代理完成，
G3/G4 仍是限制；G5 已于 2026-12-24 修复（见 §10 第 4 条）。

## 8. CI 工作流说明

文件：`.github/workflows/xmnpu-local-ci.yml`。已用 PyYAML 6.0.5 `safe_load` 解析通过，
并对所有 `run` 块做了 `bash -n` 语法检查；本环境未安装 actionlint，未在 GitHub 远端
实际触发过（见 §10 限制）。

- 触发：`push`（路径 `models/**`, `tools/**`, `.github/workflows/**`, `notes/**`）、
  `pull_request`（同上路径）、`workflow_dispatch`（输入 `run_device: boolean`，默认 false）。
- 权限：只读 `contents: read`；`concurrency` 按 ref 取消旧运行；**不引用 secrets、不带任何
  凭据/token**。
- `host-local`（`ubuntu-latest`，Python 3.11，超时 30 分钟）：
  1. `actions/checkout@v4`、`actions/setup-python@v5`；
  2. `pip install "numpy>=2.0" "onnx>=1.16" "onnxruntime>=1.18" pyyaml`（与仓库
     `tools/mlvenv` 当前版本同量级；不使用私有工具链）；
  3. 守卫/预检：仅当 `artifacts/mac-analysis/kernels/elf07_copyKernel.elf` 存在时运行
     `tools/test_xmnpu_guard.py`、`tools/test_xmnpu_preflight.py`；这些脚本依赖被
     `.gitignore` 的 `artifacts/` 本地语料，GitHub 干净 clone 默认缺失，故以
     `::notice` 明确跳过而非伪装通过；
  4. 总是运行真正自包含的三个回归：`tools/test_xmnpu_robustness.py`（23/23，明确
     `No device access`）、`tools/test_xmnpu_conv_guard.py`（11/11，纯本地）、
     `tools/test_xmnpu_e2e_registry.py`（3/3，只读 `models/models.json` 与注册表，
     不依赖 prepared/ONNX/golden 大文件）；该注册表测试校验 manifest/registry 23 模型
     顺序、M1 5 与 extended 18 划分、P4 5 个模型 `suite=extended`/tolerance/
     `strict_ulp_passed=false` 声明及 `--list-models` 23 条；
     `tools/test_xmnpu_compile.py` 与 `tools/test_xmnpu_model_lib.py` 只在未入库资产存在时
     运行（分别检查 `artifacts/mac-analysis/kernels/elf22_DemoAddKernel.elf` 和
     `models/onnx/mnist.onnx` + `models/golden/mobilenetv2_int8.npz`），否则 `::notice`：
     干净 clone 实测前者因 TileIR fallback 缺 `elf22_DemoAddKernel.elf` 为 21/28，
     后者因缺 18 模型资产为 6/8；因此不能宣称它们“自包含”；
  5. 导出 5 个非 CNN 模型并生成/校验 golden：
     `python models/export_noncnn_models.py`；
     `python tools/xmnpu_model_lib.py --only <5 ids> --oracle`；
     `python tools/test_xmnpu_noncnn.py`（当前 52 条断言；初稿 53）；上传
     `models/reports/p4_noncnn_matrix.json` 和 5 份报告（保留 7 天）；
  6. 完整 `tools/test_xmnpu_e2e_model.py`（29/29）仅在未入库的基线模型资产存在时运行
     （`models/prepared/mnist.onnx` 与 `models/golden/mnist.npz`）；干净 clone 以
     `::notice` 跳过，23 模型注册表子集已由第 4 步自包含测试覆盖；
  7. QA：仅当 `artifacts/xmnpu/qa/run_local_tests.py` 存在时运行完整 26 项；干净 clone
     默认跳过并 `::notice`。
- `device-smoke`（`self-hosted`、`linux`、`xmnpu-device`，超时 45 分钟）：
  `if: github.event_name == 'workflow_dispatch' && inputs.run_device == true`，**默认不跑**；
  只接受显式手动调度。步骤只做：检查 `adb` / `ANDROID_NDK_HOME`（或 `ANDROID_NDK_ROOT`）/
  `artifacts/xmnpu/qa/run_device_smoke.sh` → 执行 `bash artifacts/xmnpu/qa/run_device_smoke.sh`。
  设备安全要求由该脚本自身的持锁/最小用例逻辑保证；工作流本身不做 remount、不写系统分区、
  不调用 su、不保存任何 secret。没有相应 self-hosted runner 时该 job 不会被调度/会失败，
  不影响默认 host 工作流。
- 运行范围诚实说明：GitHub 托管 runner 上能跑的是**无私有工具链、无设备、无 gitignore
  语料**的子集（robustness 23/23、conv_guard 11/11、e2e registry 3/3、模型库导出/golden、
  非 CNN 矩阵当前 52 条断言，初稿 53）；守护/预检/完整 QA、compile CLI、model_lib 全量与
  完整 e2e 模型套件只有在带本地 artifacts/18 模型资产的环境（开发机或自建 runner）才有意义，
  CI 会跳过并注明。已在
  初稿（12:24，当时 53 条断言、矩阵 3/5）在 `/tmp/p4_ci_sim` 用 `git archive HEAD` +
  当时改动文件模拟干净 clone，self-contained 步骤全部通过（compile CLI 21/28、
  model_lib 6/8 按预期因缺资产失败并被 workflow 条件跳过）；该干净 clone 模拟未在本轮
  （矩阵改口径后）重跑。当前开发机 17:50 复核 52/52。`device-smoke` 仅作为人工触发的
  占位骨架，未在本机验证 runner。

- **2026-12-24 18:05 后续更新**：`host-local` 的“Self-contained compiler regressions”步骤从
  3 项扩为 **9 项**：在 robustness、conv_guard、e2e registry 之外，新增
  `test_xmnpu_ir.py`（34/34）、`test_xmnpu_onnx_conv.py`（9/9）、`test_xmnpu_onnx_gather.py`
  （12/12）、`test_xmnpu_onnx_gather_k64.py`（13/13 + 诊断）、`test_xmnpu_onnx_slice.py`
  （8/8）、`test_xmnpu_onnx_groupconv.py`（8/8）。这些测试不依赖 `artifacts/`、18 模型
  baseline 或设备。PyYAML `safe_load` 校验通过；以 `git archive e16c61f` 生成的干净树
  （无 artifacts/、无 prepared/golden）逐条运行 9 项全部 rc=0（robustness 40/40，
  合计约 55 s）；**未在 GitHub 远端实际触发**。`device-smoke` 与其余条件步骤不变。

## 9. 复现命令与结果

在仓库根目录：

```bash
PY=tools/mlvenv/bin/python
# 1) 本地生成 + 模型库接入（生成 raw，更新 manifest）
$PY models/export_noncnn_models.py
$PY models/download_models.py --only mlp_tabular,attn_pool,wide_deep_rec,seq_tagging_mlp,embedding_lookup
# 2) prepare + ORT golden + 报告 + models.json（23 模型）
$PY tools/xmnpu_model_lib.py --only mlp_tabular,attn_pool,wide_deep_rec,seq_tagging_mlp,embedding_lookup --oracle
$PY tools/xmnpu_model_lib.py --verify-download          # 期望 download_verify: 23/23 ok
# 3) 覆盖矩阵（含 --analyze-only 干跑 / P1 compile / interpret / P0 诊断）
$PY tools/test_xmnpu_noncnn.py                           # 期望当前 52 passed, 0 failed（5/5 compile+interpret）
# 4) 既有回归
$PY tools/test_xmnpu_model_lib.py                        # 8/8 passed
$PY tools/test_xmnpu_e2e_model.py                        # 27/27 passed
$PY tools/test_xmnpu_guard.py                            # 184 tests OK
$PY tools/test_xmnpu_preflight.py                        # 65 tests OK
$PY tools/test_xmnpu_compile.py                          # 28 passed
$PY artifacts/xmnpu/qa/run_local_tests.py                # 26/26 PASS
# 5) 手工单模型干跑 / 编译（xmnpu_compile CLI 无 --dry-run）
$PY tools/xmnpu_compile.py models/prepared/mlp_tabular.onnx --precision f16 --analyze-only --json
$PY tools/xmnpu_compile.py models/prepared/mlp_tabular.onnx --precision f16 --out /tmp/p4_mlp
# 注意：--precision f16 --analyze-only 不加 --json 当前会 KeyError: 'plan_bytes'（G6）
# 6) 工作流 YAML 语法自检（无 actionlint 时）
$PY - <<'PY'
import yaml; d=yaml.safe_load(open('.github/workflows/xmnpu-local-ci.yml', encoding='utf-8'))
print(list(d['jobs']))
PY
```

检查点（初稿 12:24 实际运行）：
- `download_verify: 23/23 ok`；
- `test_xmnpu_noncnn.py`：`SUMMARY 53 passed, 0 failed`，当时 compile+interpret 为 3 个
  （`mlp_tabular`/`attn_pool`/`wide_deep_rec`）；
- 3 个编译通过模型 plan 大小：31,315 / 29,868 / 3,941 B；
- interpret 误差见 §6 矩阵；golden 复现 5/5；
- `test_xmnpu_guard.py`：`Ran 184 tests ... OK`；
- `test_xmnpu_preflight.py`：`Ran 65 tests ... OK`；
- `test_xmnpu_compile.py`：`28 passed`；
- `test_xmnpu_e2e_model.py`：`27/27 passed`；
- `run_local_tests.py`：`SUMMARY 26/26 PASS, total 35.8s`。
- 干净 clone 模拟（初稿脚本/矩阵）：robustness 23/23、conv_guard 11/11、noncnn 53 passed、golden 5/5；
  compile CLI 21/28、model_lib 6/8（缺未入库 artifacts/18 模型资产，已在 workflow 条件跳过）。
- 工作流：PyYAML `safe_load` 通过，所有 `run` 块 `bash -n` 通过（本机无 actionlint）。

检查点（2026-12-23 17:50–17:53 口径更新复核）：
- `tools/test_xmnpu_noncnn.py`：`SUMMARY 52 passed, 0 failed (compile+interpret:
  mlp_tabular,attn_pool,wide_deep_rec,seq_tagging_mlp,embedding_lookup)`；退出码 0；
- `models/reports/p4_noncnn_matrix.json`：`summary.compile_interpret_pass` 为上述 5 个，
  `gaps = {}`；文件 mtime 17:52:53；
- 5 个模型 plan 大小：31,315 / 29,868 / 3,941 / 3,183 / 767 B；
- interpret：`seq_tagging_mlp` max_abs 2.49397e-04 / max_ulp 16.0；
  `embedding_lookup` max_abs 5.43892e-05 / max_ulp 0.0；
- `tools/xmnpu_compile.py models/prepared/mlp_tabular.onnx --precision f16 --analyze-only`
  （人类可读模式）rc=0，G6 已修复；
- 本轮未重跑 guard/preflight/compile/e2e/QA 全量；沿用初稿记录，不写成 17:50 复跑结果。

## 10. 未决限制与后续

1. **真机验证已补（2026-12-24，见 §11）**：5/5 通过单窗真机验证（`.mida` plan 上机、
   ORT golden 对照、health before/after、cleanup、无 FROZEN），但仍是 M1 默认
   `atol=rtol=0.02` 门控而非 ≤1–2 ULP；没有做性能基准/多帧/稳定性长跑。kc-p4 的初稿
   任务仍禁止 adb，真机窗口由 lead 依门禁执行。每次真机运行需持 `.devlock`、独立
   超时和健康检查，不用旧结果冒充本次验证。
2. **G1/G2 已由后续共享 lowering 覆盖**：本任务初稿（12:24）按当时代码记录 rank-3 输入与
   P1 Gather 为阻塞/缺口；后续对应代理完成修复，当前 `test_xmnpu_noncnn.py` 5/5 通过。
   P0 旧前端仍保留 f32 Gather dtype 限制（G3），不属于本轮 P1 覆盖范围；本任务自身未改
   共享编译器。
3. **P1 精度口径**：`wide_deep_rec` 默认 atol/rtol 通过但 max_ulp=119；`seq_tagging_mlp`
   max_ulp=16；`embedding_lookup` max_ulp=0。若验收要求严格 ≤1–2 ULP，需要 P1 GEMM/Add/
   Softmax f16 累加实现改进。本任务没有放宽/隐藏这些数值。
4. **e2e 注册表已统一（2026-12-24），device 边界未变**：`tools/xmnpu_e2e_model.py` 的
   `ALL_MODELS`/`MODEL_SPECS` 为 23（manifest 顺序：原 18 + 这 5 个），
   `EXTENDED_MODELS=18`（原 13 + 这 5 个），`TARGET_MODELS=5` 与默认 `--models` 仍为
   M1 5 个。5 个非 CNN 以 suite=`extended` 注册，仅用于 host compile/interpret/dry-run
   元数据；tolerance 在 registry 内声明为 f16 `atol=rtol=0.02`、`strict_ulp` 仅诊断
   （不得标成 ≤1–2 ULP）。它们**未并入 v1 的 15/18 device 验收矩阵**，设备执行仍被
   extended 门禁默认拒绝，真机仍走 `tools/xmnpu_noncnn_device.py` 独立门禁；§11 的
   5/5 真机结果是该独立门禁证据，不是 15/18 矩阵扩容。验证：`test_xmnpu_e2e_model.py`
   29/29、`test_xmnpu_noncnn.py` 52/52、`--list-models` 23 行；`--models all --dry-run`
   返回 23 条报告（22 条 dry_run 通过，`tinyyolov3` 仍为既有 `E_COMPILE_ERROR`，属
   v1 非目标，不是本次回归）。重跑 `test_xmnpu_noncnn.py` 会重生成
   `models/reports/p4_noncnn_matrix.json`，将该 5 个模型的 tolerance 字段由
   `declared=false` 更新为注册表声明（`declared=true` + ruling/f16 note/source，40 行，
   无其它变化）；该报告仅根仓库、不随 SDK 同步。
5. **CI 未在 GitHub 实际运行**：本环境无 actionlint，仅有 PyYAML 解析与 `bash -n` 验证；初稿
   在 `/tmp/p4_ci_sim` 干净 clone 模拟中逐条执行了 workflow 的 `host-local` 逻辑
   （自包含步骤通过；依赖 artifacts/18 模型资产的步骤按条件跳过）；当前脚本 52 条断言，
   该干净 clone 模拟未在本轮重跑；`device-smoke` 仅骨架，需要配置
   self-hosted runner 与设备后才可用。
6. **生成物不入库**：`models/onnx|prepared|golden` 被 `.gitignore` 忽略（与既有 18 模型一致）；
   新测试与 CI 会按需重新生成。`models/reports/` 新报告与 `p4_noncnn_matrix.json` 入库。
7. **许可**：仓库无 LICENSE 文件；本批模型为仓库内原始合成，`license` 字段如实说明
   无第三方素材、无单独授权。如需对外发布，请由项目所有者统一决定许可证。
8. **模型非公开基准**：5 个模型是合成单元/小型结构模型，不应当被统计为“公开真实模型”
   （验收口径的公开模型仍以 18 个 ONNX Model Zoo 模型为准）；它们补的是非 CNN/异形状
   家族与编译器缺口证据。
9. **流程瑕疵（adb 误触）**：在 `/tmp/p4_ci_sim` 探测候选测试自包含性时运行了
   `tools/test_xmnpu_onnx_gather.py`。该脚本默认调用 `adb -s 192.168.233.158:5555`：先执行
   `adb shell mkdir -p /data/local/tmp/fsr4_npu/xmnpu/onnxgather`（`check=False`），随后 push
   本地缺失的 runner/ELF，全部在本地 `stat` 阶段失败；host 侧 12/12 通过。没有推入任何文件、
   没有运行内核；`mkdir` 是否到达设备未验证（本任务禁止再触碰 adb）。该测试未纳入 CI；
   教训：即使标称 local 的测试也应先 grep `adb` 再运行。
10. **manifest 顶层 `e2e_summary` 仍为历史 18 模型快照**：`models/models.json` 的
    `e2e_summary.model_count=18`、`e2e_updated_at=2026-12-22T16:53:34+08:00`；5 个新条目
    带 `input_spec`/`golden`/`source` 但无 `tolerance` 块。本次写范围禁止改 `models/`，
    故未修改；统一 e2e registry 的 tolerance 声明在 `tools/xmnpu_e2e_model.py` 中。
    该历史快照不代表本次 registry 未统一，后续如需刷新 manifest 需另行授权。

## 11. 2026-12-24 真机验证（5/5 PASS，lead）

新增工具与门禁：

- `tools/xmnpu_noncnn_device.py`：`--prepare` 生成/刷新 5 模型的 plan、ELF 清单、guard
  审查与 `evidence.json`；`--dry-run` 为无 adb 的 host 预检；`--run-device` 需显式
  `--window-approved`，一次仅一个模型，超时 1–600 s（本次均 60 s）。每个模型执行前先做
  guard recheck、文件/数据校验、设备健康检查（adb/root/boot_id/uptime/boot_completed/
  devlock 空闲/data 可用空间/runner hash），持 `.devlock` 单次执行，运行后重新检查健康并
  清理远端 staged 文件；任一门禁失败即 blocked/fail-closed，不自动重试。
- `tools/test_xmnpu_noncnn_device.py`：13/13 PASS（host mock 覆盖 prepare/dry-run/健康探测、
  单窗批准、FROZEN 冻结与清理；2026-12-24 02:44 复跑）。
- 5 模型 `--prepare`：`PREPARE ready=5 blocked=0`；`--dry-run`：`all_ready=true, adb_used=false`；
  guard 正式审查带既有 ELF policy waiver 5/5 ok（errors=0、missing=0、warnings=0；
  `required_new_elf_pins=[]`、`required_new_plan_pins=[]`）；no-waiver 仅保留既有
  ELF policy waiver 码，plan errors=0。新增 5 个 plan 未被 guard plan pin 表登记，lead 已
  按下表 SHA-256 核对并接受为 P4 诊断/回归计划，未修改 guard pin 表。
- 本地 runner 使用 `tools/npu/out/xmnpu_kgraph_run`（179,896 B，sha256
  `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`），在设备远端
  `/data/local/tmp/fsr4_npu/xmnpu/p4_noncnn/` 下临时 staging，结束后删除该模型目录与
  runner（远端根目录保留，无其他文件）。

首次门禁尝试的假阴性（记录以免误判）：

- 02:42:58 与 02:43:45（UTC 文件名 `T184258`/`T184345`）的 `--run-device` 均在 health
  阶段被 blocked（`ran=False`，未 push、未启动 runner，未写 FROZEN）。原因：设备的
  toybox `flock` 语法与 Linux 不同，旧探测 `flock -n 9`/`exec 9<file` 在 `su -c` 下报
  `Max 1 argument` 或 `Bad file descriptor`。实测可用的只读探测为
  `su -c "{ flock -n 0; } 0< /data/local/tmp/fsr4_npu/.devlock && echo free || echo busy"`；
  已更新探测与 mock 测试并 13/13 复测。上述两次不计入真机窗口、不改变冻结状态。

成功窗口（逐模型串行、单帧、单次执行；无重试）：

| 模型 | plan (sha256 前 16 / bytes / nodes / ELFs) | 输出（payload bytes，sha256 前 16） | device max_abs | max_ulp（诊断） | compare |
|---|---|---|---:|---:|---|
| `wide_deep_rec` | `18fd46ccb47243b1` / 3,941 / 5 / 3 | `logits` 32 B `b90ca5f7567d8701` | 7.4965e-04 | 119 | 16/16 PASS |
| `attn_pool` | `7424e04f839ee0fe` / 29,868 / 82 / 11 | `embedding` 32 B `3facaf1a99bd9d80` | 3.4100e-04 | 1 | 16/16 PASS |
| `mlp_tabular` | `635826fdb67b785f` / 31,315 / 84 / 12 | `probs` 20 B `b1b6b8d5415bd835` | 3.4802e-05 | 1 | 10/10 PASS |
| `seq_tagging_mlp` | `ac4a53669a56979e` / 3,183 / 5 / 3 | `logits` 64 B `b8f7983f015699c0` | 2.4940e-04 | 16 | 32/32 PASS |
| `embedding_lookup` | `3eb844ea77c3c45d` / 767 / 2 / 2 | `embeddings` 128 B `231f16cc8f2a4b6e` | 5.4389e-05 | 0 | 64/64 PASS |

- 结果 JSON：`artifacts/xmnpu/p4_noncnn/<model>/device_result_<UTC时间>.json`（依次为
  `...184449`、`...184526`、`...184537`、`...184545`、`...184553`）；`device/` 下为
  runner log 与拉回的 `out_0.bin`；证据与 local/plan/guard 在 `evidence.json`。5 个
  `device_result` 均 `ok=true, ran=true, verify_ok=true, blocked=false`，
  `compare.fail_count=0`，`extra/missing_outputs=[]`。
- 设备结果：runner exit 0；分别 5/82/84/5/2 节点；`LaunchGraphAsync=0
  StreamSync=0 DeviceSync=0`；launch 1.012 / 2.500 / 2.136 / 1.305 / 1.063 ms，
  单次 run step 0.108 / 0.143 / 0.142 / 0.094 / 0.117 s。compare 的 `dtype_ok=false` 是
  device 输出按 f16 读取而 golden 为 f32 的 schema 说明，数值已按 f16 M1
  `atol=rtol=0.02` 门控比对；不主张 ≤1–2 ULP。`wide_deep_rec` / `seq_tagging_mlp`
  max_ulp 119/16 仍在此表披露（G4 未关闭）。
- 安全证据：5 次 health before/after 均 `boot_id=26dedf3e-08ea-45fa-84f7-a615a0c1101a`
  不变、`uid=0`、uptime 递增、devlock free、data available 约 183 GB；cleanup 都成功；
  `device_FROZEN.json` 不存在；设备未重启、无系统分区写入。
- 边界：仅覆盖这 5 个合成模型 f16 路径与单帧；未验证多帧 reuse、性能重复性、公开真实
  模型或量化；`tools/xmnpu_e2e_model.py` 注册表已于 2026-12-24 统一为 23（原 18 + 这 5 个，
  suite=extended，仅 host registry，见 §10 第 4 条/G5），未并入 v1 的 15/18 device
  验收矩阵。上述 5 个结果使 P4 的
  “非 CNN/异形状模型补齐”从主机覆盖升级为**主机 5/5 + 真机 5/5 PASS**，但非
  v1.0 全量验收闭合（最终验收与差距仍以 `notes/xmnpu-v1-acceptance.md` 为准）。
