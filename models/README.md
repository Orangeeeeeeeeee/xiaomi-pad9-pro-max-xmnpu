# models/ — xmnpu 通用编译器 v1.0 模型库与 golden 工具

本目录是 P0-MODEL / P4 交付：**18 个 ONNX Model Zoo 真实模型 + 5 个本地导出的非 CNN /
异形状模型**（P4 新增，见 §9）的下载清单、静态化准备产物、
golden 参考（非量化 ORT CPU；两个 int8 模型用 ONNX ReferenceEvaluator 规范口径）、逐模型报告与
算子缺口统计。（建库初期为主机侧参考；当前编译/真机状态以 §8/§9、`models/models.json`
`e2e_summary` 与 `notes/xmnpu-v1-acceptance.md` §0 为准。）

> **2026-12-26 Round 92 计数校准**：本模型库的真实模型 = **18 个 ONNX Model Zoo 下载模型**（15 f16 + 2 int8 + `tinyyolov3`）；其中**真机通过 17 = 15 f16 + 2 int8**（2 个 int8 整模型于 2026-12-23 编译+真机 PASS，diff=0/max_abs=0，证据 `models/reports/e2e_evidence_20261223/`，以 `models/models.json` `e2e_summary` 为准）；`tinyyolov3` 为 v1 非目标 local fail。另 **5 个合成非 CNN**（§9，`suite=extended`）走独立设备门禁（f16 atol=rtol=0.02，真机 5/5，登记于 `e2e_summary.p4_noncnn`），**单列且不计入 17**；注册表 23 模型 = 15 + 2 + 5 + 1，device_pass 条目 22 = 17 + 5。下文 §7/§8 为 2026-12-22 快照，其中 int8 "compile/device pending" 已被本校准取代；历史报告 `m1_*_int8.json`（dry_run/fail）保留不改写。

- 规格：`notes/xmnpu-v1-spec.md` §2 精度口径 / §3 模型表
- 工具：`tools/xmnpu_model_lib.py`（prepare / oracle / compare / report / models.json）
- 测试：`tools/test_xmnpu_model_lib.py`（本地真实运行，构造小模型 + 已下载真实模型）
- P4 非 CNN/异形状模型：`notes/xmnpu-p4-noncnn.md`、`tools/test_xmnpu_noncnn.py`、
  `models/export_noncnn_models.py`、`models/reports/p4_noncnn_matrix.json`
- 详细结果与缺口优先级：`notes/xmnpu-model-library.md`
- P4 18 模型完整目录（来源/许可/prepared/golden/真机状态）：`notes/xmnpu-p4-model-catalog.md`
- P4 离线性能基准：`notes/xmnpu-p4-bench.md` / `models/reports/p4_bench.json`
- P4 失败路径健壮性矩阵（23/23）：`notes/xmnpu-p4-robustness.md` / `models/reports/p4_robustness.json`
- P3/P4 最终汇总：`notes/xmnpu-p4-final.md`（15 模型真机表、P3/P4 bench 摘要、队列证据、已知限制）
- P3 内存/IO/批处理基准：`notes/xmnpu-p3-bench.md` / `notes/xmnpu-p3-memory.md` /
  `models/reports/p3_memory_summary.json`、`p3_bench_io.json`、`p3_batch_64x40_smoke.json`
- P4/P3 真机队列记录：`notes/xmnpu-p4-device-queue.md` / `notes/xmnpu-p3-device-queue.md`

## 1. 来源与许可

- 来源：ONNX Model Zoo <https://github.com/onnx/models>（`validated/vision/...` 公开模型；
  研究/互操作使用，具体许可见上游仓库各模型目录）。逐模型来源 URL 记录在 `sources.json`，
  下载后的 sha256/大小/来源记录在 `manifest.json`。
- 本地新增：5 个控制流无关、固定种子的非 CNN / 异形状 ONNX 模型由
  `models/export_noncnn_models.py` 生成（opset 13、静态 shape；仓库内原始合成、无第三方数据/
  权重，仓库未附 LICENSE 文件故不另行授予许可）；逐模型来源/许可/
  生成函数/种子记录在 `sources.json`、`manifest.json`、`models.json` 与 `notes/xmnpu-p4-noncnn.md`。
- 清单：`sources.json`（23 个模型 = 18 个 ONNX Model Zoo + 5 个本地生成；
  id/category/path/url/desc/priority；P0 烟雾：`mnist`、`mobilenetv2`、`super_resolution`）。
- 下载：`models/download_models.py`（断点续传/大小与 sha256 校验/`--only`/`--verify`）。
  本地生成模型在下载前自动调用 `export_noncnn_models.py --only ...`；当前
  `tools/xmnpu_model_lib.py --verify-download` 对照 manifest 23/23 通过。

## 2. 目录与入库策略（大文件不入库）

| 路径 | 内容 | 是否入库 | 体积（当前） |
|---|---|---|---|
| `sources.json` | 23 模型来源/优先级清单（18 Model Zoo + 5 本地生成） | 是 | 小 |
| `export_noncnn_models.py` | P4 非 CNN/异形状模型固定种子导出脚本（生成到 `onnx/`） | 是 | 小 |
| `manifest.json` | 下载/生成结果：url/path/generator/sha256/size/许可 | 是（保留 sha256 可复现校验） | 小 |
| `models.json` | 23 模型汇总：prepare 结果、op 清单/缺口、输入规格、oracle、golden、报告路径 | 是 | ~百 KB |
| `reports/<id>.json` + `reports/index.json` | 逐模型 prepare/op/oracle/golden 报告 + 索引（23 模型 + bench 登记） | 是（`reports/evidence/` 为已有设备证据目录，未改入库策略） | 索引 ~60 KB；报告含证据目录约 196 MB |
| `reports/p4_noncnn_matrix.json` | P4 非 CNN 模型 dry-run/compile/interpret 覆盖矩阵 | 是 | 小 |
| `reports/p3_memory_summary.json`、`p3_bench_io.json`、`p3_batch_64x40_smoke.json` | P3 内存/IO/batch 基准与 smoke 报告（登记在 `index.json` 的 `bench_reports`） | 是 | ~24 KB |
| `onnx/` | 下载的原始 ONNX（未修改） | **否**（`.gitignore`） | ~354 MB |
| `prepared/` | 静态化 + opset 13 的模型 | **否**（`.gitignore`） | ~354 MB |
| `golden/` | golden 输入/输出压缩 npz（`.gitkeep` 除外） | **否**（`.gitignore`） | ~15 MB |

`.gitignore` 仅排除 `onnx/`、`prepared/`、`golden/*`（保留 `golden/.gitkeep`）；manifest 与报告入库。

## 3. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python
$PY models/download_models.py --only mnist,super_resolution   # 单独补下载（断点续传）
$PY models/download_models.py --verify                        # 下载脚本自检 sha256
$PY models/export_noncnn_models.py                            # 本地生成 5 个非 CNN 模型
$PY tools/xmnpu_model_lib.py --verify-download               # 对照 manifest 校验 23/23
$PY tools/xmnpu_model_lib.py --list                          # 列出 23 模型
$PY tools/xmnpu_model_lib.py --info models/prepared/mnist.onnx
$PY tools/xmnpu_model_lib.py --build --force                  # prepare 全部 + 生成 models/models.json
$PY tools/xmnpu_model_lib.py --oracle --only mnist --repeat 2 # ORT CPU 参考 + 保存 golden + 报告
$PY tools/xmnpu_model_lib.py --only mlp_tabular,attn_pool,wide_deep_rec,seq_tagging_mlp,embedding_lookup --oracle
$PY tools/xmnpu_model_lib.py --all --force                    # prepare+oracle+golden+models.json（全流程）
$PY tools/xmnpu_model_lib.py --verify-golden                  # 用固定 seed 重跑 ORT 对比 golden
$PY tools/xmnpu_model_lib.py --compare REF.npz CAND.npz --precision f16
$PY tools/xmnpu_model_lib.py --summary                        # op 缺口汇总
$PY tools/test_xmnpu_model_lib.py                             # 本地测试（真实运行）
$PY tools/test_xmnpu_noncnn.py                                # P4 非 CNN 矩阵（无设备）
```

## 4. prepare 口径

`tools/xmnpu_model_lib.py prepare`（默认 `target_opset=13`、`batch=1`）：

1. **opset 升级到 13**：执行 `onnx.version_converter.convert_version`（如 7/8/9/10/11/12→13）；
   转换器为满足 13 的语义会插入 `Constant` 节点（如 `Unsqueeze` 的 axes 输入），原/新算子统计都保留
   （`prepare.op_counts_original` / `op_counts`）。
2. **动态 batch 静态化**：第 0 维为符号/None 的输入改成 1（`staticized_inputs`，记录 `from→to`）。
   非 batch 动态维（H/W 等）需 `--shape name=1,3,224,224`；未提供则状态 `needs_shape` 并列出
   `dynamic_inputs`（不产出 prepared 文件）。`tinyyolov3`/`tinyyolov2` 等带固定 shape 的模型已在
   `DEFAULT_STATIC_SHAPES` 中登记默认覆盖。
3. **initializer 输入剥离**：`ir_version >= 4` 的模型把同时出现在 `graph.input` 的 initializer 名
   从输入列表移除并记录 `dropped_initializer_inputs`；`ir_version < 4` 的旧模型（squeezenet11、
   emotion_ferplus、resnet18_v2）为通过 `onnx.checker` 必须保留（`initializer_inputs` + warning），
   输入规格/输入列表仍过滤掉 initializer 名，只保留真实输入。
4. **校验**：`onnx.checker` + shape inference + 保存后重新加载检查（`self_check`）。
5. **失败记录**：文件缺失、ORT 无法加载（如未实现的自定义域 op）、checker 失败均写 `errors`
   并置状态 `failed`（不产出 prepared 文件），不中断整个模型库流程。
6. 幂等性：同一输入/参数重复 prepare 产出相同 sha256（onnx 序列化确定性检查见测试）。
   `opset_original` 记录原 opset，`op_gap` 记录自定义/缺失算子。

尚未 `prepare` 的模型状态取值：`not_downloaded`、`needs_shape`、`prepare_failed`、`prepared`
（已 prepare 但未 oracle）、`oracle_ok`（golden 已就绪）、`oracle_failed`。

## 5. 输入生成与 golden 格式

- 固定种子 `seed=0`（可 `--seed` 覆盖），规则按 dtype 默认：
  `float32/float16/float64 → uniform[-1,1]`，`uint8 → randint[0,255]`，
  `int8 → randint[-128,127]`，`int32/int64 → randint[0,9]`，`bool → randint[0,1]`。
  `make_inputs(spec, seed=...)` 的 `seed` 参数覆盖 spec 中记录的 seed（golden 的 `input_spec` 保留原 seed）。
  每个模型生成 `input_spec`（name/shape/dtype/rule/seed）写入 `models.json`。
- 随机数生成：`np.random.default_rng(seed)`，按输入顺序依次生成；可复现。
- golden 文件：非量化 `models/golden/<id>.npz`；量化（`mobilenetv2_int8`/`shufflenetv2_int8`）
  canonical 为 `models/golden/<id>.ref.npz`（alias `<id>.npz` 同内容；旧 ORT golden 保留为
  `<id>.ort.npz`）。键 `in::<name>`（输入）、`out::<name>`（输出）、`__meta__`（JSON：
  id/seed/created_at/provider/ort_version 或 golden_source/reference_backend/onnx_version/
  model_sha256/inputs_spec/accepted_quant_ops）。
  加载函数自动兼容无前缀 npz（`--compare`）。
- `--oracle` 默认 `repeat=2`，自校验两次运行**逐位一致**（`self_check.bitwise_exact`），
  不一致记 `oracle_failed`。

## 6. 误差比较口径（对应 spec §2）

| precision | 适用 | 容差 / 判据 |
|---|---|---|
| `f32` | float32 输出 | `|a-b| <= 1e-4 + 1e-4*|ref|` 逐元素；另报 max_abs/max_rel/max_ulp |
| `f16` | float16 输出（ref f32 先 cast 到 f16 计算 ULP） | 同 f16：`atol=rtol=2e-2` 且 `max_ulp <= 2` |
| `exact` | int8/uint8/int32/bool（量化、lookup、argmax） | 逐位一致（dtype + 全部字节） |
| `auto` | 按输出 dtype 自动：整数/布尔→exact；float16→f16；其余→f32 | `--precision` 可显式覆盖 |

浮点比较函数 `compare_arrays(ref, test, precision, atol, rtol, max_ulp)` 返回
`pass/pass_atol_rtol/pass_ulp/max_abs/max_rel/max_ulp/bitwise_exact/mismatch_count/...`；
ULP 采用 IEEE 有序整数映射（`±0` 差 0，NaN 双向记 mismatch）。`--compare` 退出码 0=通过，1=不一致，2=用法/运行错误。

## 7. 当前结果（2026-12-22）

- 下载：18/18，`tools/xmnpu_model_lib.py --verify-download` 18/18 ok。
- prepare：18/18 成功（全部升级到 opset 13、输入静态 batch=1）；`needs_shape`/`prepare_failed` 0 个。
- oracle：18/18 `oracle_ok`，golden 已保存、报告与 `models.json` 已生成；`--verify-golden` 全部
  逐位一致（f32 误差 0）。非量化 16 模型为 ORT 1.32.0 CPUExecutionProvider 单线程；两 int8 模型
  经 task-80 改用 ONNX 1.24 ReferenceEvaluator（default opset 19 副本 + 规范 QLinearAdd/
  QLinearGlobalAveragePool），旧 ORT golden 与差异（915/1000、774/1000 不同，max_abs 2.242/1.207）
  留档于 `.ort.npz` 与 `legacy_ort_diff`/旧报告 `*_ort_oracle_history.json`（详见
  `notes/xmnpu-model-library.md` §7 第 1 条）。
- 逐模型表、op 缺口与 P1 建议见 `notes/xmnpu-model-library.md`。
- P4 新增的 5 个本地非 CNN 模型同样 `oracle_ok`（golden 来自 ORT CPU，seed=0），
  详见 §9 与 `notes/xmnpu-p4-noncnn.md`。

## 8. P3/P4 bench 报告与最终状态（2026-12-22）

- **最终状态**：15/15 个 v1 f16 模型当前 `models/reports/m1_<id>.json` 均为 `device` / `pass`；
  P4 设备队列 15/15 PASS（`models/reports/p4_device_20261222_100852.json`，另见
  `p4_device_bench_20261222_100852.json`）；P3 队列 12/12 PASS（`models/reports/p3_device_20261222_1134.json`，
  sha256 `1a86ff53ba5e5ef2b69d19360b5edef9507ecb211b450273cf1c557264d5e288`）。
  （2026-12-23 起）两个 int8 模型已整模型编译+真机 PASS（diff=0/max_abs=0，`e2e_evidence_20261223`）；
  `m1_*_int8.json` 保留为历史 dry_run/fail 快照，不改写。`tinyyolov3` 为非 v1 控制流（Loop/NMS）local fail。
  `models/models.json` 的 `e2e` 字段已与 15 个 `m1_*.json` + int8/non-CNN tracked 证据同步（23 模型；
  计数口径见 `device_pass_counts` 与 `e2e_summary`）。
- **`reports/index.json` 登记**：`bench_reports`（schema `xmnpu.reports.bench.v1`，count=4）登记
  `p3_memory_summary.json`、`p3_bench_io.json`、`p3_batch_64x40_smoke.json`、`p3_fsr4_io_bench.json`
  （path/bytes/sha256/schema/摘要）；`report_counts` = models 23 + bench_reports 4 = total 27（2026-12-26 实测 `models/reports/index.json`；12-22 历史快照为 18 + 4 = 22）。
  `fsr4_bench.pattern = models/reports/p3_fsr4_*_bench*.json`，`present = ["p3_fsr4_io_bench.json"]`
  （`p3_fsr4_io_bench_opt.json` 为已合并的中间产物，不单独登记）；`p3_regions_spotcheck.json` 列为
  `known_failure_reports`（experimental `--memplan-regions`，默认关闭，不计入 bench；见
  `notes/xmnpu-p3-memory.md` §3.7.4），详见 `notes/xmnpu-p4-final.md` 与 `notes/xmnpu-v1-acceptance.md`。
- **P3 摘要**：`p3_memory_summary.json`（`xmnpu-p3-memory-summary-v1`，device_ran=false）：buffer 总量
  6,093,246,944 B → default memplan 3,651,401,780 B（-40.07%，1.67×）→ regions 1,210,768,212 B
  （-80.13%，5.03×），plan 91,156,075 → 102,874,649 B（+12.86%）；local e2e regions 15 模型
  all_bitwise_equal/all_base_ok/all_regions_ok=true，total 180.0 s。
  `p3_bench_io.json`（`xmnpu-p3-bench-io-v1`）：960x544 packed plan 22,262,534 B / 12 段 / device 88.9 s /
  14/14 输出 0 mismatch；1920x1080 packed plan 118,404,990 B / 62 段 / device 167.9 s / 14/14 输出
  0 mismatch；IO 去重 1080p 63,110→446 文件、1.72 GB→72.75 MB；pack-in 55/14/1 pools；tests 全过。
  `p3_batch_64x40_smoke.json`（`xmnpu.p3.batch64x40.smoke.v1`，pass）：plan 1,304,957 B sha
  `00675eda6d3a…`，1897 nodes，66 inputs，855 in_files / 6,935,552 B，runner 2.01 s rc0，2 jobs，
  passes 28，all_zero=true，job1_eq_job2=true。
  `p3_fsr4_io_bench.json`（`xmnpu.p3.fsr4_io_bench.v1`，task-96，sha256
  `e3c6b0fb4c98d25445f3688331865d0428dff6eb5c80e652c8255ae3af2a2ffa`，status=pass，device_access=true，
  14/14 输出逐位一致）：960x544 opt_warm vs legacy wall 46.7→36.7 s（-21.4%，stage 10.27→4.689 s、
  runner 22.584→18.106 s，opt_cold 45.2 s -3.2%，warm upload 0，首次 cache tar 442,695,680 B）；
  1920x1080 opt_warm wall 260.7→196.2 s（-24.7%，stage 42.902→19.162 s、runner 145.11→103.987 s，
  opt_cold 226.9 s -13.0%，warm upload 0，首次 cache tar 1,841,500,160 B）。证据：
  `reports/evidence/p3_fsr4_io_bench_20261222_174059/`（首轮 cache 回退归档）与
  `reports/evidence/p3_fsr4_io_bench_20261222_175847/`（opt 重跑归档）；首轮 `su -c` 双引号提前展开
  `$?`/`$f` 导致 cache 回退，已修复为单引号脚本并加单测 `test_fsr4_cache_shell_quoting`（p3_compare
  17/17 PASS）。
- **P4 摘要**（`p4_device_bench_20261222_100852.json`，15/15）：plan 总量 88,092,436 B、147,889 nodes、
  49,894 bufs、buffer 总量 6,093,246,944 B；compile 17,549.08 ms、local interpret 27,340.379 ms、
  instantiate 25,253.022 ms、sync 3,467.153 ms、graph core 28,720.175 ms、run step 106.187 s、
  all steps 367.387 s（push 261.200 s）。15 模型逐行表见 `notes/xmnpu-p4-final.md`。

## 9. P4 非 CNN / 异形状模型（2026-12-24 更新；主机 5/5 + 真机 5/5）

| id | 家族 | 输入 | 主要算子 | P1 f16 compile | interpret | 真机单窗（独立门禁） |
|---|---|---|---|---|---|---|
| `mlp_tabular` | tabular MLP | `features` f32 [1,32] → `probs` [1,10] | Gemm×3, Relu×2, Softmax | ok | PASS（max_abs 3.48e-5, ULP 1） | PASS |
| `attn_pool` | attention pooling + residual | `query` f32 [1,16] → `embedding` [1,16] | Gemm×2, Softmax, Add, Relu | ok | PASS（max_abs 3.41e-4, ULP 1） | PASS |
| `wide_deep_rec` | wide & deep ranker | `user_features` f32 [1,48] → `logits` [1,16] | Gemm×3, Relu, Add | ok | PASS（max_abs 7.50e-4；近零抵消处 ULP=119，默认 atol/rtol 门控通过） | PASS（ULP 119 仅诊断） |
| `seq_tagging_mlp` | 序列标注 MLP | `token_emb` f32 [1,16,8] → `logits` [1,16,2] | Flatten, Gemm×2, Relu, Reshape | ok（plan 3,183 B） | PASS（max_abs 2.49e-4, ULP 16；默认 atol/rtol 门控通过，strict ULP 未通过） | PASS（ULP 16 仅诊断） |
| `embedding_lookup` | 嵌入查表（int64） | `token_ids` int64 [1,8] → `embeddings` [1,8,8] | Gather | ok（plan 767 B；copy2d+gather） | PASS（max_abs 5.44e-5, ULP 0） | PASS |

初稿（12:24）曾记录 `seq_tagging_mlp` 的 rank-3 输入与 `embedding_lookup` 的 Gather 两个
P1 lowering 缺口；后续共享 lowering 改动已覆盖这两项（本任务未改共享编译器）。当前
`tools/test_xmnpu_noncnn.py` **52/52 PASS**、`models/reports/p4_noncnn_matrix.json`
**5/5 compile+interpret**；2026-12-24 02:44–02:45 由 lead 经独立单窗门禁（`tools/xmnpu_noncnn_device.py`）
补齐**真机 5/5 PASS**（M1 f16 默认 `atol=rtol=0.02` 门控，证据见
`artifacts/xmnpu/p4_noncnn/`，不随仓库/ SDK 同步）。`wide_deep_rec`/`seq_tagging_mlp`
max_ulp 119/16 仅诊断，**strict ≤2 ULP 未通过**；P0 旧前端仍拒绝 f32 Gather。
2026-12-24 03:15 起 `tools/xmnpu_e2e_model.py` 统一为 **23 模型**注册表（suite=extended
仅 host compile/interpret/dry-run 元数据），5 个非 CNN 未并入 v1 的 15/18 device 验收矩阵，
真机仍走独立门禁；完整口径见 `notes/xmnpu-p4-noncnn.md` §10/§11 与
`notes/xmnpu-toolchain-status.md` §53/§54。

来源/许可见 `sources.json` 与 `notes/xmnpu-p4-noncnn.md`；golden 为 ORT CPU 固定 seed=0 输出，
`models/golden/`/`onnx/`/`prepared/` 不入库（同原 18 模型策略）。覆盖矩阵完整字段见
`models/reports/p4_noncnn_matrix.json`。
