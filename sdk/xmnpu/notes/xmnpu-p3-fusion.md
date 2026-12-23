# P3 融合（conv_affine + 点式链）设计与数值契约

> task-86 第 1 项（owner kc-p3）· P3 阶段 · 本地/离线完成；task-108（kc-model，2026-12-22）复用既有
> P3 设备队列证据补齐真机 A/B（不新开设备窗口，见 §4.4）
> 关联：`notes/xmnpu-p3-passes.md`（passes 总览）、`notes/xmnpu-p3-memory.md`（内存规划）、
> `notes/xmnpu-p3-autosplit.md`（大图自动分段）、`notes/xmnpu-lowering.md`
> 实现：`tools/xmnpu_passes.py`（`fold_conv_affine` / `FusedPointwise`）、`tools/xmnpu_p3_compare.py`、
> `tools/xmnpu_compile.py`（opt-in 开关 `--opt/--passes`，最小 hunk，已与 kc-ir 协调）

## 1. 目标与范围

task-86 要求：
1. **conv + f16 BN 融合**（P3-fusion）：识别 Conv→(BN/scale+bias) 模式且数值等价（按约定/需声明），
   或至少在编译侧把成对 `tile_mul` + `tile_add` 合成单点式链/融合并对齐数值；注意 f16 双 RNE 与 single-RNE 差异，
   **默认保守/可验证、不改变默认结果、opt-in**；目标减少节点数/访存与 f16 累积误差；本地 15 模型量化收益。
2. **自动分段/大图切分**：见 `notes/xmnpu-p3-autosplit.md`（同批交付）。
3. 与 kc-ir task-83 合并后补 f32/int8 × `--opt/--memplan` 兼容测试；与 kc-model task-84 对齐 base/opt/memplan 对照脚本。
4. 更新 `notes/xmnpu-p3-*.md` 与 CLI 帮助、跑所有回归。

本批实际交付：
- `conv_affine` pass：把 `Conv → [BatchNormalization] → [Mul(per-channel const)] → [Add(per-channel const)]`
  在 **f32 中合并** 为 Conv 的新权重/偏置（opt-in，默认不在 `DEFAULT_PASSES`）。
- 既有 `fuse` pass（`FusedPointwise` 点式链融合）保持不变，作为编译侧节点/图压缩；lowering 前展开，
  运行时融合内核留待 P2/P3 后端。
- `tools/xmnpu_p3_compare.py`：base / opt / affine / memplan / opt_memplan / affine_memplan 六模式对照工具，
  host-only（无 subprocess/socket/adb），支持 `--local-golden` 用 `xmnpu_e2e_model.run_local` 逐位/容差核对。
- 未实现（明确遗留）：运行时 fused affine kernel、`tile_mul+tile_add` 的 lowering 级单 kernel 合成、
  NHWC 融合、量化传播。

## 2. 设计：`conv_affine`

### 2.1 识别模式（`tools/xmnpu_passes.py` `_pass_conv_affine`）

从只被消费一次、且是浮点 `Conv`（NCHW，权重为有限常量的 f16/f32）的输出开始，沿单消费者链匹配：
- 可选 `BatchNormalization`（5 个输入：x, scale, B, mean, var；仅 `training_mode=0`、`spatial=1`；
  4 个常量必须为有限浮点、可标量扩展；`var+eps>0`）；
- 0..N 个 `Mul` / `Add`，要求：另一侧为常量（可广播到 NCHW 且展开后**只依赖通道轴**、逐位一致、有限浮点、
  无 `-0.0` 歧义），输出 shape/dtype 与当前值相同、不被多次消费、不是图输入，且若输出已经是图输出则在此停止；
- 至少 1 个 Mul/Add（纯 BN 也可通过 BN 分支，但需在链上至少一个 Mul/Add 才 commit；无 BN 的纯 Conv→Add/Mul 同样支持）。

### 2.2 数值合并与契约（**不与原链逐位一致**）

- 在 **f32** 中完成：
  - BN：`sc = scale / sqrt(var + eps)`，`sh = b_bn - mean * sc`（与 lowering 的 `_analyze_bn` 公式一致）；
  - `w2 = w_f32 * sc`（Mul 的 per-channel 因子 `m_c` 依次乘入；随后 Add 与 bias 合并），最终 `b2 = bias*sc + sh`；
  - 合并后的权重按 Conv 的 dtype 存（f16 只做**一次**舍入 `np.float16`）；偏置在存在时以 **f32 常量**保存/新建，
    lowering 再按既有 Conv bias 路径转 f16。
- 原链在 f16 lowering 中会经历：Conv f16 输出 → post-BN 折入 f16（lowering `folded_bn`）→ f16 `Mul`/`Add`
  的逐次舍入；融合后只余 Conv f16（带一次舍入后的合并权重 + 最终 bias）。因此：**声明不逐位一致**，
  预期减少舍入次数、更接近 f32 参考；必须通过 local golden 容差验证。
- 安全/保守边界：任何非有限值、BN 非常规配置、per-channel 常量不满足逐位条件、中间值多消费者、输出是图输出、
  权重非有限等，均**跳过并计数**（`affine_skipped`），绝不近似或静默改图；`fold_conv_affine` 不修改输入图（先 clone）。
- 顺序：`optimize_graph` 中 `conv_affine` 总是在 `fuse` 之前执行（否则 Conv→BN→Mul→Add 链已被 `FusedPointwise` 吞掉）；
  之后 `fuse` 再把剩余点式链（如 Conv→Add 的尾部）融合为 `FusedPointwise`，lowering 前 `expand_fused` 还原。

### 2.3 API / CLI / 报告

```python
import xmnpu_passes as P
res = P.optimize_graph(g, passes=P.AFFINE_PASSES)   # = ("fold","simplify","identity","conv_affine","fuse","dce")
res2 = P.fold_conv_affine(g)                        # 单独调用，返回 PassResult
```

- `xmnpu_compile.compile_model(..., optimize=True, passes=["fold","simplify","identity","conv_affine","fuse","dce"])`
  或 CLI `--opt --passes fold,simplify,identity,conv_affine,fuse,dce`；默认 `--opt` 不启用 conv_affine（`DEFAULT_PASSES` 不含它）。
- `report["optimization"]["stats"]["passes"]["conv_affine"]`：`affine_folded_groups / affine_removed_nodes / affine_folded_bn /
  affine_folded_mul / affine_folded_add / affine_skipped`；`report["optimization"]["applied"]` 列出触发过的 pass
  （如 `["conv_affine","fuse","dce"]`），`notes` 含汇总行。
- 默认分支未改：未启用 `--opt` 时 mnist plan sha 仍为 `5c650c473905…`（`test_xmnpu_passes` 与 `test_xmnpu_compile` 均断言）。

## 3. 15 个 M1 模型收益（host-only，`import_onnx(default_batch=1)`）

数据：`/tmp/kc_p3_run/survey_affine2.json`（默认管线 vs `AFFINE_PASSES`；两者都含 fold/simplify/identity/fuse/dce）。

| 模型 | 输入 节点/vals/constB | 默认管线 节点/vals/constB | conv_affine+fuse 节点/vals/constB | 折叠组 | 删节点 (BN/Mul/Add) | 跳过 | fuse 组 默认→affine |
|---|---|---|---|---|---|---|---|
| densenet121 | 668/2001/32923072 | 426/1275/32584608 | **367/921/32434848** | **59** | **177** (59/59/59) | 3712 | 121/363 → 62/186 |
| emotion_ferplus | 52/89/35030880 | 37/68/35030856 | 37/68/35030856 | 10 | 10 (0/0/10) | 65 | 13/28 → 3/8 |
| mnist | 11/21/34248 | 9/17/23992 | 9/17/23992 | 2 | 2 (0/0/2) | 5 | 2/4 → 0 |
| 其余 12 模型（candy、efficientnet_lite4、googlenet、inceptionv1、mobilenetv2、mosaic、resnet18_v2、shufflenetv2、squeezenet11、super_resolution、tinyyolov2、ultraface_rfb320） | — | 同默认 | 同默认 | 0 | 0 | 4–114 | tinyyolov2 1/2、ultraface 5/12 不变 |

结论：freeze 的 M1 清单里只有 **densenet121 / emotion_ferplus / mnist** 存在可折叠的 Conv→BN/Mul/Add 单消费者
per-channel 链；densenet121 收益最大（删 177 个 BN/Mul/Add 节点，值 -354，常量 -149760 B，fuse 组减半）；
其余 12 模型无可折叠链（BN 不在 Conv 尾部或非单消费者/非常量 affine 参数等），pass 安全跳过。

## 4. 数值与等价性验证（local golden、guard/preflight）

### 4.1 densenet121（tileir，f16）局部仿真

数据：`/tmp/kc_p3_run/densenet_conv_affine_eval.json`（`compile_model` + `EM.run_local` + guard 本地检查）。

| 模式 | plan bytes | plan nodes | local golden ok | max_abs | max_ulp | max_ulp(nonzero) | fail_count | guard |
|---|---|---|---|---|---|---|---|---|
| default | 4353095 | 8042 | True | 0.021592 | 11634 | 561 | 0 | ok (0 errors) |
| opt（默认 passes） | 4353095 | 8042 | True | 0.021592 | 11634 | 561 | 0 | ok (0 errors) |
| **opt + conv_affine** | **4358195** | **7924** | **True** | **0.028683** | **10812** | 1305 | **0** | **ok (0 errors)** |

（default/opt 相同 4353095。plan sha 变化：off lowering 下 default/opt `0ab231787ced…`、affine `ed811a64f559…`；
tileir（M1 冻结）下 base `74a6edaf405d…`、affine `36e446834caa…`。）
说明：affine 路径 max_ulp 从 11634 降到 10812 但 max_abs 从 0.0216 升到 0.0287、非零 ULP 元素数从 561 升到 1305；
仍在容差内（fail_count=0）。guard 本地静态校验 0 错误；真机 A/B 见 §4.4（本地未触设备）。

### 4.2 6 模型 × 6 模式对照（`xmnpu_p3_compare.py --local-golden`）

结果文件：`/tmp/xmnpu_p3_compare_queue.json` / `/tmp/xmnpu_p3_compare_queue.md`
（host-only，含 `emit_ir/emit_plan` 到 /tmp，**无 adb / 无设备访问**；`device_access: false`）。

| 模型（frozen tile_backend） | base sha | base bytes/nodes | affine sha | affine bytes/nodes | affine bitwise vs base（local outputs） | affine local golden max_abs/max_ulp |
|---|---|---|---|---|---|---|
| mnist (off) | `5c650c473905…` | 26354/49 | `f36774507677…` | 26182/49 | True | 0.005829 / 10 |
| super_resolution (off) | `baa804278ab7…` | 3240726/6519 | `baa804278ab7…` | 3240726/6519 | True | 0.001935 / 6519 |
| emotion_ferplus (off) | `feb347374a09…` | 615429/937 | `28deaf6c26a3…` | 606415/937 | True | 0.001531 / 41 |
| densenet121 (tileir) | `74a6edaf405d…` | 4357751/8042 | `36e446834caa…` | 4361315/7924 | **False**（IR fnv 相同，容差内 fail=0） | 0.028683 / 10812 |
| mobilenetv2 (off) | `04a6102f86d8…` | 6862858/11380 | `04a6102f86d8…` | 6862858/11380 | True | 0.042323 / 14718 |
| googlenet (tileir) | `b89729e87660…` | 3071933/5283 | `b89729e87660…` | 3071933/5283 | True | 0.000499 / 6 |

- `opt`、`memplan`、`opt_memplan`：6 模型全部与 base **逐位一致**（`bitwise_equal_to_base=True`，`local.outputs_sha256`）。
- `affine` / `affine_memplan`：仅 densenet121 与 base **不逐位一致**（预期：f16 舍入次数改变），
  但 local golden fail_count=0、IR 层 fnv 一致；其余 5 模型逐位一致。
- 36/36 模式编译成功，error=0；base plan sha 与 `models/reports/m1_<id>.json` 冻结值一致（`resolve_tile_backend` 按模型冻结；
  见 `test_xmnpu_p3_compare.py::test_frozen_base_plan_shas_default6`）。

### 4.3 测试与回归

| 套件 | 结果 |
|---|---|
| `tools/test_xmnpu_passes.py` | **24/24 PASS**（含 conv_affine 单测 f32/f16/f64、输出边界、跳过条件、不改输入图） |
| `tools/test_xmnpu_memplan.py` | 20/20 PASS |
| `tools/test_xmnpu_compile.py` | 28/28 PASS（含大图自动分段测试） |
| `tools/test_xmnpu_p3_compare.py` | **17/17 PASS**（task-108 复跑） |
| `tools/test_xmnpu_p3_compat.py` | **5/5 OK**（task-108 复跑，含 int8 子测；`tools/xmnpu_onnx_int8.py` 已落盘） — f16 opt/memplan 逐位、f32 非量化 `lowering_unsupported`/E_DTYPE、CLI `--opt --memplan --passes` & 默认 sha 不变 |
| `artifacts/xmnpu/qa/run_local_tests.py` | 26/26 PASS |
| `tools/test_xmnpu_guard.py` | **171/171 PASS**（task-108 复跑） |
| `tools/test_xmnpu_preflight.py` | **56/56 PASS**（task-108 复跑） |
| `tools/test_xmnpu_lowering.py` | 99/99 PASS |
| `tools/test_xmnpu_ir.py` | 34/34 PASS |

### 4.4 densenet121 真机 A/B（task-108，复用 P3 队列证据 + 本地复核）

数据：`models/reports/p3_fusion_ab_20261222.json`（新报告；不覆盖旧报告），源设备报告
`models/reports/p3_device_20261222_1134.json` sha256 `1a86ff53…`，run_ts `20261222_1134`
（2026-12-22T03:33:42Z–03:39:24Z，status pass，12/12 队列步骤）。lead 决策 option (b)：**task-108 不新开设备窗口**，
复用既有真机证据并用本次本地 fresh rebuild 交叉复核（plan sha/bytes 与 local outputs sha 完全一致）。

| 项目 | base（tileir） | affine（tileir） |
|---|---|---|
| plan sha256 | `74a6edaf405d…` | `36e446834caa…` |
| plan bytes / nodes | 4,357,751 / 8,042 | 4,361,315 / 7,924 |
| local golden max_abs / max_ulp / fail | 0.021592 / 11634 / 0 | 0.028683 / 10812 / 0 |
| **device golden max_abs / max_ulp / fail** | **0.023545 / 10554 / 0** | **0.027706 / 10428 / 0** |
| device outputs sha256 | `0edc800c978d0490…` | `b3ec99c9c106e296…` |
| host_elapsed_s / guard | 36.245 / 0 errors, waived 4216 | 30.575 / 0 errors, waived 4172 |
| tile ELF | `tile_861b64d7bd92.elf` 235,800B | `tile_59ee74fd916e.elf` 232,896B |

- 真机 base vs affine（逻辑输出 1000 元素）：`bitwise_equal=false`，`n_diff=932/1000`，`max_abs=0.01953125`，
  `max_ulp=13081`，`fail_count=0`（densenet f16 容差 atol=rtol=0.02），`mean_abs=0.00390422809869051`。
- 本地 base vs affine：`n_diff=926/1000`，`max_abs=0.01953125`，`max_ulp=13729`，`fail_count=0`，
  `mean_abs=0.0038532160688191652`；非逐位符合 §2.2 声明（f16 舍入次数不同），非新回归。
- 两次 device run 的健康检查 before/after 均 ok、boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 未变、root uid=0、
  快照 69 files 无变更；raw 输出（runner `--out-file` 4096B f16 物理缓冲）副本在
  `artifacts/xmnpu/p3fusion/device_outputs/densenet121_{base,affine}_out_0.bin`，
  sha256 `b15fb27a…` / `cd21afcd…`，decode 后与报告 device outputs sha 一致。
- **口径限制**：历史队列 `runner_args` 含 `--split-nodes 3000 --no-inspect`（非最终 M3 无手工 split 口径）；
  base/affine 使用完全相同参数，因此 A/B 结论有效，但不能替代 M3 无 split 真机验收。无运行时 fused kernel
  仍是事实（本 A/B 验证的是 conv_affine 图折叠后的 plan 行为与数值）。

## 5. 局限与后续

- **无运行时融合内核**：`conv_affine` 把 BN/Mul/Add 折进 Conv 权重/偏置（减少节点与访存），但 Conv 本身仍是 lowering 现有
  内核；`FusedPointwise` 在 lowering 前展开，未发射单 kernel 融合（需要 P2/P3 TileIR 后端按 `attrs["ops"]` 生成）。
- **非逐位一致**：由 f16 舍入次数差异导致（densenet121 实测）；需要逐位一致的路径保持默认关闭。
  f16 权重一次舍入 vs 原链多次舍入的误差在极端 ULP 边界可能增大（densenet 非零 ULP 元素 561→1305，但 max_ulp 下降）。
- 仅支持 NCHW Conv + 单消费者 per-channel BN/Mul/Add；NHWC、多消费者、非 per-channel 广播、量化图不处理。
- 大权重 f32 重算开销：densenet121 一次 optimize（含 conv_affine）约 300 ms 冷启动（fuse 后总计），只影响编译期。
- 与 kc-ir task-83 的 f32/int8 组合测试：`test_xmnpu_p3_compat.py` 已覆盖 f16 默认/opt/memplan/conv_affine 逐位与 f32
  非量化行为（`lowering_unsupported` + E_LOWERING；`lowering=p1` 抛 E_DTYPE），int8 子测以 `skipUnless` 挂在
  `tools/xmnpu_onnx_int8.py` 上，该文件落盘后自动启用（当前仓库尚无该文件）。
- 设备验证状态：task-108 已按 lead option (b) **复用** P3 队列真机证据补齐 densenet121 base/affine A/B（§4.4），
  未新开设备窗口；历史队列使用 `--split-nodes 3000`，M3 无手工 split 真机口径与更大模型收益仍待后续窗口。
- 下一步设计（见 `notes/xmnpu-p3-fusion-next.md`）：15 模型单 kernel 融合收益量化、TileIR 点式融合内核契约与
  验收、FSR4 1080p runner 104s 构成与常驻/异步优化方案。

## 6. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python

# passes 单测（含 conv_affine）
$PY tools/test_xmnpu_passes.py

# 15 模型 conv_affine 收益扫描（host-only；见 /tmp/kc_p3_run/survey_affine2.py）
$PY tools/xmnpu_compile.py models/prepared/densenet121.onnx --precision f16 \
  --tile-backend tileir --opt --passes fold,simplify,identity,conv_affine,fuse,dce \
  --json --out /tmp/xmnpu_affine_out --report /tmp/xmnpu_affine_report.json

# 6 模型 × 6 模式对照（base/opt/affine/memplan，local golden 逐位/容差）
$PY tools/xmnpu_p3_compare.py \
  --models mnist,super_resolution,emotion_ferplus,densenet121,mobilenetv2,googlenet \
  --modes base,opt,affine,memplan,opt_memplan,affine_memplan --local-golden \
  --json-out /tmp/xmnpu_p3_compare_queue.json --md-out /tmp/xmnpu_p3_compare_queue.md

# compare 单测与冻结 base sha 校验
$PY tools/test_xmnpu_p3_compare.py
```

*最终更新：2026-12-22（kc-p3；task-108 kc-model 补 §4.4 真机 A/B 与复跑回归）*
