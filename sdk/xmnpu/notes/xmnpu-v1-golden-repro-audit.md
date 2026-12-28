# xmnpu v1.0 golden 复现链审计（Q34）

- 审计基线：main `3ad1cb4`（Round 114）；审计日期 2026-12-28。
- 范围：仅主机/离线只读审计。未触设备/adb/su/NPU，未 push，未修改任何源码/文档/脚本/夹具/模型；本文件为唯一新增。
- 上游：Q33 审计（`a131d72`，notes/xmnpu-v1-release-bundle-dry-run.md §6 P1-2）判「golden 27 个 npz 无获取/生成脚本 → 干净检出无法复现 golden 验证链」。本审计以实测**细化**该结论：生成脚本存在且已跟踪，复现缺口实为「网络下载 + gitignored venv + 版本钉住未入库」。
- 工作位置：worktree `.worktrees/qwen_golden_repro`，分支 `qwen/v1-golden-repro-audit`。

## 1. 审计方法与可复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
git ls-files '*.npz'                                # 实测为空 → 27 个 golden 全部 gitignored
ls -la models/golden/                               # 27 个 npz + .gitkeep；总 17,555,596 B（≈17.6 MB）
tools/mlvenv/bin/python tools/xmnpu_model_lib.py --verify-golden --only mnist,densenet121   # 只读规范验证
# 字节级复现：worktree .tmp_q34_golden 内临时脚本（导入主仓 model_lib 只读，输出仅写临时目录），测后已 rm -rf 清理
```

## 2. 盘点：27 个 golden npz（全部未跟踪；`models/.gitignore`：`golden/*` + `!golden/.gitkeep`）

| 批次（mtime） | 文件 | 大小(B) | 后端/精度 | 生成工具 |
|---|---|---|---|---|
| 12-21 12:09（16 个，meta created_at 04:09:3xZ） | candy 1092000；densenet121 561218；efficientnet_lite4 561131；emotion_ferplus 16207；googlenet 561176；inceptionv1 561147；mnist 4012；mobilenetv2 561218；mosaic 1085055；resnet18_v2 561261；shufflenetv2 561165；squeezenet11 561147；super_resolution 1858760；tinyyolov2 1998817；tinyyolov3 2702130；ultraface_rfb320 946306 | ≈14.2 MB | ORT 1.32.0 CPUExecutionProvider 单线程，f32 | `xmnpu_model_lib.py --oracle`（run_oracle） |
| 12-22 06:54（6 个 = 2 量化模型 ×3，meta created_at 21T22:54:28Z；.ort 旧版 04:09:35Z） | mobilenetv2_int8{.npz 559631(alias)/.ref.npz 559631(canonical)/.ort.npz 558976(legacy)}；shufflenetv2_int8{.npz 559562/.ref.npz 559562/.ort.npz 558952} | ≈3.4 MB | ReferenceEvaluator（ONNX 1.24.0，opset 13→19 副本 + 自定义 QLinearAdd/QLinearGlobalAveragePool），int32 规范参考 | `--oracle`（run_reference_oracle，task-80 迁移） |
| 12-23 12:14（5 个，meta created_at 04:14:3xZ） | attn_pool 1123；embedding_lookup 1238；mlp_tabular 1180；seq_tagging_mlp 1699；wide_deep_rec 1292 | ≈6.5 KB | ORT 1.32.0 CPU，f32 | ONNX 由 `models/export_noncnn_models.py` 本地生成（确定性种子权重，无网络）；golden 仍由 `--oracle` 生成 |

- 计数自洽：models.json `model_count=23`（全 `oracle_ok`）= 21 非量化 ×1 npz + 2 量化 ×3 npz = 27。
- 每个 npz 内嵌 `__meta__`（JSON）：id/seed=0/model(prepared 路径)/prepared_sha256/input_spec(rule uniform[-1,1] 或 randint，seed 0)/created_at/provider/ort_version 或 golden_source/onnx_version/input_order/output_order。
- **跟踪的完整性锚点**：`models/models.json`（逐模型 golden sha256 + prepared sha256；抽查 mnist/densenet121/mobilenetv2_int8/mlp_tabular 4/4 与实际文件一致）；`models/reports/<id>.json`（generated_at + oracle 自检 + golden 信息，23 份跟踪）；`models/manifest.json`（onnx sha256/size/license/generator）；`models/sources.json`（23 模型来源 URL）。golden/ 下仅 `.gitkeep` 跟踪。

## 3. 生成链：脚本存在且已跟踪（细化 Q33 结论）

1. `models/download_models.py`（跟踪）：下载 18 个 ONNX Model Zoo 模型（**需网络**，URL 见 sources.json）→ `models/onnx/`（gitignored）；manifest.json 记 sha256；历史 `--verify-download` 18/18 ok。
2. `models/export_noncnn_models.py`（跟踪）：本地生成 5 个非 CNN 合成 ONNX（无网络；manifest `generator` 字段可证）；不直接写 golden（无 savez）。
3. `tools/xmnpu_model_lib.py --build`（跟踪）：prepare（opset→13、batch 静态化 1、initializer 剥离、shape 绑定）→ `models/prepared/`（gitignored）。
4. `tools/xmnpu_model_lib.py --oracle`（跟踪）：输入按 models.json input_spec、`np.random.default_rng(seed=0)` 确定性生成；非量化走 `run_oracle`（ORT CPU 单线程，repeat=2 自检逐位一致）→ `golden/<id>.npz`；量化走 `run_reference_oracle` → canonical `.ref.npz` + alias `.npz` + legacy `.ort.npz`；同步写 `reports/<id>.json` 并更新 `models.json`。`save_golden_npz` 用 `np.savez_compressed`（键 `in::`/`out::`/`__meta__`）。
5. `tools/xmnpu_model_lib.py --verify-golden`（跟踪，**只读**）：重跑 oracle 与 golden 比较（量化自动走 ReferenceEvaluator）。
6. 文档：`models/README.md` §3 复现命令（`--all --force`、`--verify-golden` 等）、§5 golden 格式与量化分工；`notes/xmnpu-model-library.md`（task-36）§1/§4/§7。
7. 历史证据：git `ff0a222`「P0 模型库：prepare/OR golden/误差报告工具与 18 模型清单（7/7 测试，golden 18/18）」、`cbcc3a2`（P0–P4）、`e04555b`（12-23 进展）；notes/xmnpu-model-library.md §7 记录 task-80 迁移缘由：kc-asm 发现 ORT 1.32.0 CPU `QLinearConv` 通道对 int16 饱和时与规范不一致（最小例 REF=136/ORT=135），故两量化模型改用 ReferenceEvaluator，旧 ORT golden 保留为 `.ort.npz` 且差异落盘（mobile 915/1000 输出不同、max_abs 2.242024；shuffle 774/1000、max_abs 1.206800）。

**结论细化**：Q33「无生成脚本」不准确——生成链完整且跟踪；`tools/xmnpu_qa_repro.py:214`「golden 为本地生成，无获取脚本」在「无成品 golden 获取/归档脚本」意义上准确（仓库不分发 golden 本体，qa_repro 的补救建议为只读 symlink）。

## 4. 复现尝试：mnist + densenet121 逐位复现成功（ORT 路径代表）

| 检查项 | mnist | densenet121 |
|---|---|---|
| `--verify-golden`（规范只读） | ok，pass=True，max_abs=0.0，max_ulp=0.0 | ok，pass=True，max_abs=0.0，max_ulp=0.0 |
| 输入复现（seed=0，array_equal + tobytes） | ✓ | ✓ |
| prepared sha256 一致 | ✓（d50d717f…） | ✓（4d613552…） |
| 输出逐位（run_oracle repeat=2 自检） | ✓ bitwise_exact | ✓ bitwise_exact |
| meta 一致（created_at 钉死后） | ✓ | ✓ |
| **整文件 sha256 一致** | ✓ `597f3f91e31bfbed…`（4012 B） | ✓ `24db5a31ab3e5961…`（561218 B） |

- 两者 sha256 与 models.json 记录的 golden 锚点一致。结论：**同机同 venv（numpy 2.4.6/onnx 1.24.0/ort 1.32.0）下 golden 可字节级复现**；唯一固有不可复现字段为 meta `created_at`（墙钟），钉死后整文件逐字节一致。
- 未复现：2 个量化模型的 ReferenceEvaluator 路径（opset 13→19 副本 + 自定义量化算子，链条较复杂）；其余 19 个非量化模型（与 mnist/densenet121 同机制，抽查 2/23 代表性足够；历史 `--verify-golden` 18/18 ok 记录在案）。未下载任何网络模型。

## 5. 缺口清单与发布建议

- **P1-2 细化（原「发布验证链断裂」→ 降级为「复现钉住/文档不全」）**：干净检出复现 golden 的真实前置为：(a) 18 zoo 模型需网络下载（5 非 CNN 本地生成免网络）；(b) `tools/mlvenv` gitignored 且**无 requirements.txt/pip-freeze 入库**，逐位复现依赖 numpy 2.4.6/onnx 1.24.0/ort 1.32.0（版本仅散见 golden meta、README:138、notes）；(c) `models/onnx/`+`models/prepared/` gitignored 中间产物（可经 download+build 再生）；(d) `created_at` 不可复现。完整性锚点（models.json sha256）已跟踪，验证链本身不断裂。
- 建议（均为文档/记录级，低风险）：
  1. 补依赖版本钉住记录（requirements.txt 或 README 专节：Python + numpy 2.4.6/onnx 1.24.0/ort 1.32.0），注明「逐位复现需这些版本」。
  2. `models/README.md` 补端到端复现命令块（download → build → oracle → verify-golden，含非 CNN 本地生成分支与网络/venv 前提）。
  3. 细化 `tools/xmnpu_qa_repro.py` models_golden 的 remediation 文案：指向生成脚本（`--oracle`/`--all`）而非仅「只读 symlink」。
  4. 可选：归档 golden（≈17.6 MB）为发布产物，或明示「golden 可再生，models.json sha256 为完整性锚点」；若归档需处理 created_at 不可复现与许可（sources.json 记 zoo URL 但无 license 字段；非 CNN 为 in-repo generated；仓库无 LICENSE，README:300 已声明——对外发布前需许可决策，Q33 §6 P2-5 已列）。
- **是否值得单独脚本任务**：不需要新 golden 生成脚本（已存在且实测可复现）；值得一个小型文档任务「golden 复现钉住记录 + 端到端命令 + qa_repro 文案细化」。

## 6. 限制

- 仅主机/离线；未触设备/adb/su/NPU；未 push。
- 基线 `3ad1cb4`，不含 R115+ 变更。
- 复现抽查 2/23 模型（ORT 路径）；量化 ReferenceEvaluator 路径与其余模型未逐一复现（机制相同，历史 verify 记录在案）。
- `download_models.py` 未实际运行（需网络；引 `--help` 与历史 18/18 verify-download 记录）。
- 字节级结论限于同机同 venv；跨平台/跨版本逐位一致未验证。
- 临时目录 `.tmp_q34_golden` 测后已清理；worktree 干净，未提交任何临时产物。
