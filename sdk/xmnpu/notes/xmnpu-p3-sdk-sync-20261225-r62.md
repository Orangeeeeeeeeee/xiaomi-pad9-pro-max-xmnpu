# xmnpu P3 SDK 同步记录（Round 62，2026-12-25）

> 口径：仅主机/离线；未触设备/adb/su/NPU；未真机；未 push；不得写 device proven。

## 本轮范围（`ice/integrate-scatternd-ulp @ 06359ba` 基线）

- cherry-pick `ice/scatternd-const-mvp @ 26f60cb`（6 files, +555/-2）：P1 ScatterND 常量索引 host MVP（`tools/xmnpu_onnx_importer.py` `_op_ScatterND`、`tools/xmnpu_ir.py` 注册+`Graph.interpret` 最小 helper、`tools/xmnpu_lowering.py` 显式 `E_LOWERING` 拒绝、`tools/test_xmnpu_onnx_scatter.py` 12/12、`notes/xmnpu-p1-scatternd-mvp.md`）。
- cherry-pick `free-beam/ulp-audit @ c0ea128`（2 files, +111）：`notes/xmnpu-p4-ulp-audit.md` + `tools/xmnpu_ulp_probe.py`（诊断 probe，不改阈值/门禁/验收口径）。
- 不含：ULP Phase2 报告、其他待排队分支；未改 guard/preflight/waiver/默认行为/ELF/plan。

## ScatterND MVP 语义（host-only，已测）

- 支持：ScatterND（opset 13-17）`reduction=none`、`indices` 常量 int64 initializer、全静态 shape、`K == rank(data)`（output_shape == indices[:-1] + data[K:]）、负索引归一化、越界 `E_INDEX_OOB`、重复索引 `E_SCATTER_DUPLICATE_INDEX`。
- 不支持（清晰诊断）：动态 indices/非 int64 indices、reduction!=none、K!=rank、非静态 shape、indices rank<2 等（`E_SCATTER_UNSUPPORTED`/`E_DTYPE_MISMATCH`/`E_SHAPE_MISMATCH`/`E_CONST_REQUIRED` 等）。
- lowering：显式 fail-closed `E_LOWERING`（`ScatterND is not yet supported by xmnpu lowering; host importer/interpret MVP only, no device/runtime lowering`）。无 plan lowering/设备/新 ELF/alias/guard/preflight/waiver 改动。

## ULP 审计（诊断，未改口径）

- `tools/xmnpu_ulp_probe.py`（seed=1/2/42, accum=loop, relu6+hswish, N=4096）：`max_abs=2.441e-04/7.629e-06/1.192e-07`，`max_ulp_all=1`（PASS by probe 输出）。
- 审计结论（见 `notes/xmnpu-p4-ulp-audit.md`）：strict `max_ulp` 仍 Fail（mobilenetv2_100/deeplabv3_mobilenetv2_100 均 nonzero_ulp=1；逐输出阶段 max_ulp 分布 0.05~0.6）；`atol+rtol` Pass。ULP 源头为 fp16 round-to-nearest 累积；`atol=2e-2` 仍为特例放行。Path A/C 未决，验收口径未改。

## 回归（TMPDIR=`.tmp_r62`，日志 `.tmp_r62/logs/regressions.log`，全部 RC=0）

- py_compile PASS；`test_xmnpu_onnx_scatter.py` 12/12；IR 36/36；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP accum PASS + ULP phase1 PASS；Conv diag 6/6；convgen combo 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；`xmnpu_conv_ops.py --check-tpl` 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26（34.9s）。
- 抽查：`test_xmnpu_onnx_gather.py` RESULT 12/12；`test_xmnpu_onnx_slice.py` RESULT 8/8。

## 计数（实测）

- `tools` 顶层 264 py（`tools/` 下全量 307 py）；`notes` 327 md / 330 文件。
- `sdk/xmnpu` tracked (`git ls-files sdk/xmnpu`) = 740 files / 19,136,883 B（本轮预期，提交后以实际为准）；worktree `find -type f` = 740 / 19,136,883 B；`du -sb sdk/xmnpu` = 19,172,352 B。
- 主仓（Round61 合入后实测基线）`sdk/xmnpu`：`find -type f` = 1,465 文件 / 297,516,681 B；`du -sb sdk/xmnpu` = 297,576,869 B；tracked 733 / 19,103,146 B（口径：find/du 含未入库 `artifacts/`）。

## Round61 计数更正（按 lead 实测）

- Round61 文档“合入后预期 1,465 / 297,516,681 B，du 以合入后实测为准”更正为：**合入后实测 1,465 文件 / 297,516,681 B，`du -sb sdk/xmnpu` = 297,576,869 B**（find/du 口径；差 172 B 为实测口径差异）。

## 限制

- 仅主机/离线；未触设备/adb/su/NPU；未真机；不得写 device proven。
- ScatterND 仅 host importer + IR interpret MVP；**无 lowering/设备/新 ELF/runtime/kernel**；lowering fail-closed。
- ULP strict Fail/atol Pass 并存（atol=2e-2 特例）；Path A/C 未决；**验收口径未改**。
- 不提交大二进制/中间产物；不 push。
