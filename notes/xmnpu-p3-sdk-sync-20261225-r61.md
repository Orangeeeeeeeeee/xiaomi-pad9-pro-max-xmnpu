# xmnpu P3/SDK 同步记录（2026-12-25 Round 61，int8 reduce_mean keepdims=1 host lowering 集成）

## 1. 范围

- 主机/离线集成：`ice/int8-reduce-keepdims @ 015fe7a`（base 6778e1b，单提交）cherry-pick 到 `ice/integrate-keepdims`（base `a660c63` / Round60）。无冲突。
- 变更范围（源码/测试/笔记）：`tools/xmnpu_int8_ops.py`、`tools/test_xmnpu_int8_graph_compile.py`、`notes/xmnpu-int8-lowering.md`（§21）。无新增 ELF/plan/guard/preflight/waiver/默认行为改动。
- 语义（保持已验证范围）：`reduce_mean_f32` native lowering 支持 `keepdims=1`，仅 `f32/NHWC/rank4/N=1/axes=[2,3]`，输出逻辑 `[1,C,1,1]` / 物理 `[1,1,1,C]`（与 keepdims=0 同一 flat C 元素缓冲）；计算链路不变（copy2d + tile_add sequential sum + exact /N + flat copy）。`keepdims=0` 契约/行为不变（`[1,C]/NC|logical`）。不支持的 keepdims/shape/layout/axes/N/dtype 仍 fail-closed（`E_INT8_OP_UNSUPPORTED`）。
- 文档/SDK 同步：更新 `notes/xmnpu-toolchain-status.md`（最新增补 + §114）、`notes/xmnpu-v1-acceptance.md`（Round61）、`README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、`notes/xmnpu-int8-lowering.md`，同步 `sdk/xmnpu/` 镜像；顺手修正 Round60 文档中的主仓磁盘口径推算值为 Round60 合入后实测值（find 1,464 文件 / 297,493,454 B，du -sb 297,553,576 B）。
- 未做：未触设备/adb/su/NPU；未真机；未 push；未改 guard/preflight/waiver/阈值/默认 lowering；未扩展 keepdims=1 到其它 axes/rank/N>1/非 f32；未声明真实模型端到端覆盖。

## 2. 计数（实测）

| 项目 | 数值 |
|---|---:|
| `tools/` 顶层 `*.py` | 262 |
| `tools/` 全量 `*.py`（含子目录） | 305 |
| `notes/` `*.md` | 325 |
| `notes/` 全部文件 | 328 |
| `sdk/xmnpu` tracked 文件（`git ls-files sdk/xmnpu`） | 733 |
| `sdk/xmnpu` tracked 字节和 | 19103146 |
| `sdk/xmnpu` 全部文件（`find sdk/xmnpu -type f`） | 733 |
| `sdk/xmnpu` 全部文件字节和 | 19103146 |
| `du -sb sdk/xmnpu` | 19138212 |

主仓磁盘口径（含未入库 `sdk/xmnpu/artifacts`）：Round60 合入后实测 main sdk/xmnpu `find -type f` = 1,464 文件 / 297,493,454 B，`du -sb sdk/xmnpu` = 297,553,576 B；本轮 sdk/xmnpu delta（相对 main@a660c63）= +1 文件 / +23055 B（按 staged diff 实测）=> 合入后实测 1,465 文件 / 297,516,681 B，`du -sb sdk/xmnpu` = 297,576,869 B（find/du 口径；与预计差 172 B，属实测口径差异）。

口径说明：SDK tracked 为 git 跟踪文件；SDK 全部文件含未入库 artifacts（若存在）；主仓磁盘口径同样含未入库 artifacts。禁止写“预计”。

## 3. 主机回归（全部 RC=0，TMPDIR=.tmp_r61）

日志：`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r61/logs/`。

| 项目 | 结果 |
|---|---:|
| py_compile（改动 py） | PASS |
| `tools/test_xmnpu_ir.py` | 36/36 PASS |
| `tools/test_xmnpu_lowering.py` | 311/311 PASS |
| `tools/test_xmnpu_passes.py` | 35/35 PASS |
| guard (`test_xmnpu_guard`) | 209/209 PASS |
| preflight (`test_xmnpu_preflight`) | 65/65 PASS |
| `tools/test_xmnpu_runner_preflight.py` | 14/14 PASS |
| `tools/test_xmnpu_frame_manifest.py` | 13/13 PASS |
| `tools/test_xmnpu_convgen.py` | 43/43 PASS |
| ULP (`test_xmnpu_ulp_accum_sim.py` + `test_xmnpu_ulp_phase1_mobilenet.py`) | 2 PASS |
| Conv diag (`test_xmnpu_p1_conv_diagnostics.py`) | 6/6 PASS |
| convgen 组合 (`test_xmnpu_convgen_phase2_combos.py`) | 1/1 PASS |
| io_cache_plan (`test_xmnpu_io_cache_plan.py`) | 17 PASS |
| memplan (`test_xmnpu_memplan.py`) | 40/40 PASS |
| tilegen (`test_xmnpu_tilegen.py`) | 190/190 PASS |
| `tools/xmnpu_conv_ops.py --check-tpl` | 17/17 PASS (`ok=17 bad=0`) |
| `tools/test_xmnpu_onnx_int8.py` | 3/3 PASS |
| `tools/test_xmnpu_int8_graph_compile.py` | 16/16 PASS |
| `tools/test_xmnpu_int8_quant_dd.py` | PASS |
| `tools/test_xmnpu_int8_qdq.py` | 6/6 PASS |
| `artifacts/xmnpu/qa/run_local_tests.py` | 26/26 PASS |

## 4. 限制

- 仅主机/离线；未触设备/adb/su/NPU；未真机；不得写 device proven。
- keepdims=1 仅 `f32/NHWC/rank4/N=1/axes=[2,3]`，输出 `[1,C,1,1]/NHWC`（物理 `[1,1,1,C]`）；其它 keepdims/axes/rank/N>1/非 f32 仍不支持或走旧路径/拒绝。
- 未改 guard/preflight/waiver/阈值/默认行为/ELF/plan。
- 未 push。
