# Round 60 LayerNorm host lowering 集成 SDK 同步记录（2026-12-25）

- 范围：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` 对应 worktree `ice_integration_ln`（分支 `ice/integrate-ln`，基线 `b4d5ab5`）→ `sdk/xmnpu/` 镜像。
- 目的：集成 `ice/ln-lowering` 的 LayerNorm host lowering（cf6a611/e45c0d3）并同步 Round59 文档时间修正。
- 事实口径（强制）：
  - 仅主机/离线；**未触设备/adb/su/NPU**；未 push；不得写 device proven。
  - 保持源码行为不放宽：未改生产默认行为/guard/阈值/验收口径；未新增 ELF/plan/waiver。
  - LayerNorm 支持 f16/f32、stash_type=1、Scale 必填、Bias 可选、axis 含最后维且连续、rank2/3/4 已声明广播；Div 非常量分母与 Sqrt 输入（非常量/非正）fail-closed `E_LOWERING`；真实 ONNX LN e2e（f16 lowering）max_abs 0.00094–0.00244。
  - 非阻塞小遗留（记录，不改行为）：Abs 正性保守；rank3 scalar docstring。
  - Round59 文档误写时间 15:45 已更正为 15:33（`b4d5ab5` 实际提交时间 +0800）；历史 `notes/xmnpu-sr-fault-diag.md` 等旧时间未改。

## 1. 源提交

| 源分支 | 提交 | 说明 |
|---|---|---|
| `ice/ln-lowering` | `cf6a611` | `xmnpu: P1 LayerNorm host lowering (channel-axis ReduceMean + broadcast)` |
| `ice/ln-lowering` | `e45c0d3` | `xmnpu: harden LN lowering fail-closed + real LN e2e tests` |

cherry-pick 到 `ice/integrate-ln` 无冲突；未集成 int8 keepdims / ULP Phase2 报告 / ULP 审计笔记。

## 2. 同步/变更文件

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `tools/xmnpu_lowering.py` | 334302 | 82c2c5e82b21a76a555fad071c74ef40c4c7e32bcf385cc9ccbd4884e339562d |
| `tools/test_xmnpu_lowering.py` | 154349 | 5e5fbad56090ed5a95d89ff6000fe91e739b58a0eccfb9d5ccae23e3780e9d10 |
| `notes/xmnpu-p1-layernorm-lowering.md` | 6421 | 688d34d1a615b37f7a0221b072562eba9d3b03acd1aa0fc5d63514e7c6ee0207 |
| `notes/xmnpu-toolchain-status.md` | 276796 | 63315d5578ca3c7fc0c92c52d99429fcf876f82b6ce13db725acf0b265ac6312 |
| `notes/xmnpu-v1-acceptance.md` | 120442 | e5060524d05e3aeaacb70d53fef0835974fca8b5a0bd543122e005030d672c46 |
| `README.md` | 55398 | b3c84b626da4ba12d20cdd5dc070da0707956863c2554680e311a961c242e9a9 |
| `sdk/xmnpu/README.md` | 157831 | 907ff3a80f3f9a3a08f324f83da9a05a7d1aff8a24e7cfa8fac2b6a840901eec |
| `sdk/xmnpu/CHANGELOG.md` | 116857 | dda6d9b6182f5bff4b169f33fac82bf5fd9de2ab65aa5a504770f13bb39603b0 |
| `notes/xmnpu-p3-sdk-sync-20261225-r60.md`（本记录） | — | — |

说明：`tools/xmnpu_lowering.py`、`tools/test_xmnpu_lowering.py`、`notes/xmnpu-p1-layernorm-lowering.md` 已同步到 `sdk/xmnpu/` 对应路径；`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md` 同步到 `sdk/xmnpu/notes/`。

## 3. 计数（实测）

| 项 | 值 |
|---|---:|
| `tools/` 顶层 `.py` | 262 |
| `notes/` 中 `.md` 数 | 323 |
| `notes/` 中文件数 | 326 |
| `sdk/xmnpu/` 总文件数（worktree 磁盘口径） | 731 |
| `sdk/xmnpu/` 总字节（worktree 磁盘口径） | 19071636 |
| `sdk/xmnpu/` 总文件数（主仓磁盘口径，含未入库 artifacts，Round60 合入后实测） | 1,464（`find . -not -path './.git/*' -type f`；取代先前基线+净增推算 1,463） |
| `sdk/xmnpu/` 总字节（主仓磁盘口径，Round60 合入后实测） | 297,493,454 B（find -printf sum）；`du -sb .` = 297,553,576 B（取代先前推算 297,478,852 B） |

计数口径与 Round59 相同：worktree `python3 rglob+stat().st_size` 实测；主仓磁盘口径以 Round60 合入 main 后实测为准（find 1,464 / 297,493,454 B，du -sb 297,553,576 B），修正先前“Round59 基线+净增”推算值。

## 4. 主机回归证据（全部 RC=0，TMPDIR=`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r60`）

- py_compile：`tools/xmnpu_lowering.py tools/test_xmnpu_lowering.py tools/xmnpu_onnx_importer.py tools/xmnpu_conv_ops.py tools/xmnpu_ulp_accum_sim.py tools/xmnpu_ulp_phase1_mobilenet.py` PASS
- IR：36/36 PASS（`tools/test_xmnpu_ir.py`）
- lowering：**311/311 PASS**（`tools/test_xmnpu_lowering.py`）
- passes：35/35 PASS（`tools/test_xmnpu_passes.py`）
- guard：209/209 PASS（`tools/test_xmnpu_guard.py`）
- preflight：65/65 PASS（`tools/test_xmnpu_preflight.py`）
- runner_preflight：14/14 PASS
- frame_manifest：13/13 PASS
- convgen：43/43 PASS（`tools/test_xmnpu_convgen.py`，`RESULT 43/43 tests passed`）
- ULP：`test_xmnpu_ulp_accum_sim.py` PASS；`test_xmnpu_ulp_phase1_mobilenet.py` PASS
- Conv 诊断：6/6 PASS（`test_xmnpu_p1_conv_diagnostics.py`）
- convgen 组合：1/1 PASS（`test_xmnpu_convgen_phase2_combos.py`）
- io_cache_plan：17 PASS（`tools/test_xmnpu_io_cache_plan.py`）
- tilegen：190/190 PASS（`tools/test_xmnpu_tilegen.py`）
- `--check-tpl`：17/17 PASS（`template selftest: ok=17 bad=0`）
- QA：26/26 PASS（`artifacts/xmnpu/qa/run_local_tests.py`，34.7s）

日志：`.tmp_r60/logs/r60_batch1b.log`、`r60_batch2.log`、`r60_batch2b.log`、`r60_batch3.log`、`r60_batch3c.log`、`r60_batch3d.log`、`r60_counts_scripts.log`。

## 5. 限制 / 未完成

- 仅主机/离线；未触设备/adb/su/NPU；未 push；不得写 device proven。
- 未集成：int8 keepdims、ULP Phase2 报告、ULP 审计笔记等待排队分支。
- LN lowering 非阻塞小遗留（记录不改行为）：Abs 正性保守；rank3 scalar docstring。
- QA 本次 26/26；worktree 无需补跑设备产物（此前 Round59 曾因缺 gitignored `tools/npu/out/xmnpu_kgraph_run` 失败，该产物本次存在）。
