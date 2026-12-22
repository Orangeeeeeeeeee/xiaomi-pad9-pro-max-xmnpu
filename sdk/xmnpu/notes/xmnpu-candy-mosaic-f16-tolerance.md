# candy / mosaic f16 误差量化与容差裁决（kc-ir，2026-12-22 00:17；裁决 00:29 更新）

> 范围：纯本地，`tools/mlvenv/bin/python`；**lead 00:19 裁决方案 A：`atol=0.6, rtol=0.02`**
> （仅 candy/mosaic），已更新扩展容差表并重跑本地报告（§8），默认门限指标保留。
> 复现：`tools/mlvenv/bin/python /tmp/kc_ir_patch/tol_report.py`、`.../min_tol.py`（脚本见 /tmp）。

## 1. 口径

- 模型：`models/prepared/candy.onnx`、`models/prepared/mosaic.onnx`；
  输入/参考：`models/golden/{candy,mosaic}.npz` 的 `in::input1`（固定种子）/`out::output1`（ORT CPU f32）。
- 被测输出：`import_onnx → lower_graph(precision="f16") → GC.compile_graph → GC.interpret`，
  经 `unpack_output` 转回 NCHW f32。输出 shape `[1,3,224,224]`，各 150,528 元素。
- 记号：`d=|out-gold|`，`rel=d/|gold|`，`ulp16=np.spacing(|gold|.astype(float16))`。
- 当前 extended 模型门限：`d <= atol + rtol*|gold|`（atol=rtol=0.02）。
- 注：`lower_graph(precision="f32")` 对此二模型给出与 f16 逐位相同的输出
  （lowering 内部仍为 f16 计算），不能作为独立 f32 对照；以下对比对象是 ORT f32 golden。
- 先前的 `row_split_halo`（pad=0 K>1 行带尾行零填充）bug 已于 23:49 修复；
  本分析基于修复后的输出（candy plan `b17438ef…`、mosaic plan `d47526af…`）。

## 2. 总览

| 指标 | candy | mosaic |
|---|---|---|
| max_abs | 0.68718 | 1.33270 |
| mean_abs | 0.06705 | 0.08141 |
| rmse | 0.08688 | 0.11554 |
| signed mean (out-gold) | +0.00609 | +0.00958 |
| corr(out, gold) | 0.99999916 | 0.99999806 |
| max \|gold\| | 346.33 | 317.70 |
| \|gold\| 中位数 / p90 / p99 | 140.92 / 220.53 / 264.93 | 174.34 / 225.61 / 256.60 |
| 默认门限 (atol=rtol=.02) fails | 407 / 150528 (0.2704%) | 368 / 150528 (0.2445%) |
| max(d-0.02\|g\|) | 0.43826 | 0.52050 |
| p99.9(d-0.02\|g\|) | 0.04778 | 0.07374 |

- 误差是连续、量级相关的 f16 累积误差：无 NaN/Inf、无分块/行带/通道块坏区
  （对照 resnet/squeeze 的 stock kernel 坏块特征：corr 0.13、分块集中、值域爆炸）。
- 大输出占主体（|gold|≥100 占 candy 108,204/150,528=71.9%、mosaic 127,697=84.8%），
  在大值处相对误差很小（见 §4）；默认门限失败几乎全部落在 |gold|<10 的小值元素
  （candy 404/407，mosaic 347/368）。

## 3. 按 \|gold\| 幅度分箱

| \|gold\| 区间 | n (candy/mosaic) | candy max_d / mean_d / max_rel / p99_rel / max_ulp | mosaic max_d / mean_d / max_rel / p99_rel / max_ulp |
|---|---|---|---|
| [0,0.1) | 30 / 7 | 0.0991 / 0.0286 / 10.79 / 8.774 / 1.27e4 | 0.1368 / 0.0734 / 5.378 / 5.293 / 7.59e3 |
| [0.1,1) | 311 / 106 | 0.2630 / 0.0414 / 0.7315 / 0.6193 / 1.34e3 | 0.5374 / 0.0826 / 1.551 / 1.192 / 2.83e3 |
| [1,10) | 3,181 / 1,155 | 0.4690 / 0.0387 / 0.3049 / 0.0572 / 480 | 0.5334 / 0.0763 / 0.1991 / 0.1132 / 273 |
| [10,100) | 38,802 / 21,563 | 0.6872 / 0.0551 / 0.0316 / 0.00628 / 42.9 | 1.3327 / 0.0994 / 0.0440 / 0.01137 / 71.8 |
| [100,∞) | 108,204 / 127,697 | 0.6099 / 0.0722 / 0.00527 / 0.00175 / 9.76 | 1.2987 / 0.0784 / 0.01137 / 0.00271 / 19.3 |

- 大值区（|g|≥100）：相对误差最大仅 0.53% / 1.14%，99% ≤0.175% / 0.271%；ULP 最大 9.8 / 19.3。
- 中值区（10–100）：rel 最大 3.2% / 4.4%，p99 ≤0.63% / 1.14%；max_abs 恰好落在该区。
- 小值区（<1）：绝对误差 max ≤0.26 / 0.54（与 f16 输出在 |g|~1–10 时的分辨率同量级），
  故以 |g| 作分母的 rel/ULP 数值大，但绝对误差不大。

## 4. 全量相对误差 / ULP 分位（|ref|≥1e-3，全部元素均满足）

| 分位 | candy rel | candy ULP_sp | candy ULP_rep | mosaic rel | mosaic ULP_sp | mosaic ULP_rep |
|---|---|---|---|---|---|---|
| p50 | 4.38e-4 | 0.644 | 1 | 3.69e-4 | 0.558 | 1 |
| p90 | 1.47e-3 | 2.15 | 2 | 1.61e-3 | 2.37 | 2 |
| p99 | 9.11e-3 | 13.4 | 13 | 7.75e-3 | 11.4 | 11 |
| p99.9 | 0.0984 | 139.6 | 147 | 0.0565 | 80.9 | 82.4 |
| p99.99 | 0.619 | 915 | 1033 | 0.610 | 869 | 707 |
| max | 10.79 | 12,680 | **20,681** | 5.378 | 7,589 | **22,266** |

- 两种 ULP 口径：
  - `ULP_sp = d / np.spacing(|ref|.astype(f16))`（本文 §2/§3/§5 的“ULP”与 `tol_report.py`
    用此口径；局部 f16 网格步数）。
  - `ULP_rep` = `xmnpu_model_lib.ulp_diff`（IEEE ordered-uint 单调整数键差，报告
    `max_ulp`/`max_ulp_nonzero` 的实际口径；ref cast 到 f16）。跨 binade 边界时比
    `ULP_sp` 大；重跑报告 `m1_candy.json`/`m1_mosaic.json` 记录
    `max_ulp=max_ulp_nonzero=20681 / 22266`（|ref|≥1e-3 同值；仅诊断，非门限）。
- `ULP_sp` 分布（candy / mosaic）：≤1: 102,903 / 107,471；≤2: 133,761 / 131,755；
  ≤4: 144,171 / 143,612；≤8: 147,858 / 148,072；≤16: 149,273 / 149,543；
  ≤32: 149,888 / 150,092（共 150,528）。
- `ULP_rep` 分布（candy / mosaic，|ref|≥1e-3，有效 149,827/149,814 个）：≤1: 124,293 /
  123,773；≤2: 138,369 / 136,588；≤4: 145,063 / 144,736；≤8: 148,042 / 148,308；
  ≤16: 149,307 / 149,578；≤32: 149,899 / 150,099。
- 与“把 golden 直接舍入为 f16”的 oracle 比较（`ULP_sp` 口径）：candy 89,687 /
  mosaic 81,410 个元素与之差 >0.5 ULP，最大 1.27e4 / 7.59e3 ULP（仍集中在小 |g|）；
  说明误差来自多层 f16 累积，而不仅最终输出舍入。

## 5. 默认门限失败样本构成

| 项 | candy (407) | mosaic (368) |
|---|---|---|
| |g| 分箱 <0.1 / 0.1–1 / 1–10 / 10–100 / ≥100 | 15 / 178 / 211 / 3 / 0 | 6 / 83 / 258 / 21 / 0 |
| \|g\| 中位数（失败元素） | 1.07 | 2.55 |
| d 中位 / p90 / max | 0.0709 / 0.135 / 0.588 | 0.133 / 0.261 / 0.561 |
| rel 中位 / max | 0.0589 / 10.79 | 0.0457 / 5.378 |
| ULP 中位 / max | 86.8 / 12,680 | 67.6 / 7,589 |
| 超门限量 req=d-0.02\|g\| 中位 / p90 / max | 0.0404 / 0.0884 / 0.438 | 0.0616 / 0.157 / 0.520 |

- 最大绝对误差所在元素（candy max_abs=0.6872 位于 |g|∈[10,100)，ULP≈42.9；
  mosaic max_abs=1.3327 位于 |g|∈[10,100)，ULP≈71.8），均已是深网络的累积效应。
- 最大超门限元素：candy `(0,2,109,113)` out=1.06934, gold=1.53837, d=0.469, rel=.305；
  mosaic `(0,0,29,196)` out=-1.38281, gold=-0.84541, d=0.537, rel=.636。
  均在 |g|<10 小值区。

## 6. 容差组合扫描（atol/rtol，fails 数）

| 容差 | candy | mosaic |
|---|---|---|
| atol=.02, rtol=.02（当前） | 407 | 368 |
| atol=.05, rtol=.02 | 138 | 226 |
| atol=.10, rtol=.02 | 28 | 97 |
| atol=.20, rtol=.02 | 3 | 17 |
| atol=.30, rtol=.02 | 1 | 4 |
| atol=.50, rtol=.02 | 0 | 1 |
| atol=.60, rtol=.02 | 0 | 0 |
| atol=.05, rtol=.05 | 57 | 90 |
| atol=.10, rtol=.05 | 10 | 38 |
| atol=.10, rtol=.25 | 0 | 10 |
| atol=.50, rtol=.05 | 0 | 0 |

- rtol=0.02 下的最小 atol：candy 0.4383、mosaic 0.5205；
  atol=0.02 下的最小 rtol：candy 6.326、mosaic 4.449（不现实，说明必须由 atol 吸收
  小 |g| 元素的累积误差）。
- atol=.05 下最小 rtol：candy 1.511、mosaic 3.056；atol=.10 下：candy 0.240、mosaic 1.065。

## 7. 结论与建议（已由 lead 裁决，见 §8）

1. **不是 lowering/kernel 数值 bug**：corr≈1、误差随 |g| 平滑、大值相对误差
   ≤1.14%、无分块/行带模式；即 f16（10-bit 尾数）在 ~100+ 层卷积/残差网络的逐层累积
   （大值区 f16 单步代表精度 ≈0.03–0.5，网络深度累积到 max_abs 0.69/1.33 属预期量级）。
2. **建议容差（二选一，均 0 fails）**：
   - 方案 A（推荐）：`atol=0.6, rtol=0.02`。保持 2% 相对门限不变，仅给小 |g| 元素
     0.6 的绝对下限；对 |g|≥10 仍严格要求（允许 ≤0.8–7.2 绝对误差/2% 相对误差）。
     最小所需 atol 为 0.438/0.520，0.6 留 ~15% 余量。
   - 方案 B：`atol=0.5, rtol=0.05`（最小 atol 0.392/0.495），对 |g|≥10 更宽松。
3. **不建议继续收紧实现**来追 2e-2 默认门限：那需要 f32 累加/更高精度内核，超出 P1
   f16 目标且会拖慢；若产品要求更严，需作为单独精度优化（例如关键层 f32 累加）。
4. 裁决：见 §8（方案 A）。

## 8. lead 裁决与落盘（2026-12-22 00:19–00:29）

- 裁决：采纳方案 A：**`atol=0.6, rtol=0.02`** 仅用于 candy/mosaic（依据本笔记）；
  其他模型容差不变。P2/P3 补 f32 累加路径以恢复默认 `2e-2` 门限（TODO 写入容差说明/
  `kc_ir_f16_reference`）。
- 代码：`tools/xmnpu_e2e_model.py` 新增 `_CANDY_MOSAIC_F16_NOTE` /
  `EXTENDED_TOLERANCE_OVERRIDES`（candy、mosaic），`_extended_f16_tolerance_decl`
  对其返回 atol=0.6/rtol=0.02、`provisional=False`、`ruling=lead tolerance ruling
  2026-12-22 (synced with kc-ir)`、`basis_detail`、`todo`、`kc_ir_f16_reference`
  （默认门限 fails 407/368、max_abs 0.68718/1.33270、min_atol 0.43826/0.52050 等）；
  其余 11 个 extended 模型仍为默认 2e-2 provisional。
- `models/models.json`：candy/mosaic 的 `tolerance` 同步为 atol=0.6/rtol=0.02、
  `provisional=false`、`ruling`、`todo`、`kc_ir_f16_reference`；其它模型不动。
- 重跑（`tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models candy mosaic
  --local-only`，00:28）：
  - candy：PASS（`status=pass ok=True local=True guard=True`，plan_sha256
    `b17438ef52bb16b0`，max_abs 0.6871796，fail_count 0，max_ulp 20681，
    max_ulp_nonzero 20681，interpret 3193 ms，guard waived 696，report
    `models/reports/m1_candy.json`）。
  - mosaic：PASS（plan_sha256 `d47526afd83c8be9`，max_abs 1.3327026，
    fail_count 0，max_ulp 22266，interpret 2949 ms，guard waived 696，report
    `models/reports/m1_mosaic.json`）。
  - 两报告保留默认 2e-2 下的 fail_count 参考（407/368，见
    `kc_ir_f16_reference`）、all-element ULP 与 per-op 指标；device 未运行
    （extended 模型默认本地门禁）。
