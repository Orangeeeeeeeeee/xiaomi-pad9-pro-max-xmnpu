# xmnpu P3 SDK 同步记录（Round 63，2026-12-25）

> 口径：仅主机/离线；未触设备/adb/su/NPU；未真机；未 push；不得写 device proven。

## 本轮范围（`ice/integrate-r63 @ ed3656d`，基线 `a61a8d0`）

- cherry-pick `ice/scatterelements-mvp @ 3d8f625` + `5b6a53c`（base a61a8d0）：
  - `tools/xmnpu_onnx_importer.py`：`_op_ScatterElements`（常量 indices/int64/reduction=none/静态 shape、rank 一致、axis 归一化（含负 axis）、indices.shape==updates.shape、`indices.shape[i] <= data.shape[i]` for all `i!=axis`（越界 `E_SHAPE_INFER`）、负索引归一化/OOB `E_INDEX_OOB`、duplicate 目标坐标 `E_SCATTER_DUPLICATE_INDEX`）。
  - `tools/xmnpu_ir.py`：`ScatterElements` 注册（EXTRA_OPS/OP_CATEGORY=index）+ `Graph.interpret` 最小 host 执行（同上语义/约束 fail-closed，结构化 XmnpuError，非原生 IndexError）；重复检测注释修正为“per same full output element index tuple (all coords, with axis replaced by normalized index)”.
  - `tools/xmnpu_lowering.py`：`ScatterElements` 显式 fail-closed `E_LOWERING`（host importer/interpret MVP only, no device/runtime lowering）。无 plan lowering/设备/新 ELF/runtime/kernel。
  - `tools/test_xmnpu_onnx_scatter_elements.py`：16/16（rank2/3、axis 0/1/负 axis、负 indices、f32/f16/i32/u8、非轴维小于 data 合法；负例：dynamic indices、reduction!=none、非 int64 indices、shape/rank mismatch、非轴维超 data、axis 非法、OOB、duplicate；lowering fail-closed；IR interpret 非轴维超界 fail-closed；ScatterND 回归）。
  - `tools/test_xmnpu_onnx_scatter.py`：保持 12/12（动态 indices 用例更新为 ScatterElements 语义）。
  - `tools/test_xmnpu_ir.py`：注册表计数 78（含 ScatterElements）。
  - `notes/xmnpu-p1-scatterelements-mvp.md`。
- 不含：ScatterND lowering（仍暂停）、其他待排队分支；未改 guard/preflight/waiver/阈值/默认行为/ELF/plan/kernel/runtime/设备。

## ScatterElements MVP 语义（host-only，已测）

- 支持：ScatterElements（opset 13-17）`reduction=none`（缺省）、`indices` 常量 int64 initializer、全静态 shape、`indices.shape == updates.shape`、rank 相等、axis 默认 0 且归一化（含负 axis）、`indices.shape[i] <= data.shape[i] (i!=axis)`、负索引按轴 dim 归一化；输出 shape == data.shape。
- 不支持/fail-closed（清晰诊断）：动态 indices（`E_SCATTER_DYNAMIC_INDEX`）、reduction!=none（`E_SCATTER_REDUCTION_UNSUPPORTED`）、非 int64 indices/ dtype 不匹配或不支持（`E_DTYPE`）、rank/shape 约束不满足（`E_SHAPE_INFER`）、axis 非法（`E_ATTR_VALUE`）、OOB（`E_INDEX_OOB`）、duplicate 目标元组（`E_SCATTER_DUPLICATE_INDEX`）。
- lowering：显式 fail-closed `E_LOWERING`（`ScatterElements is not yet supported by xmnpu lowering; host importer/interpret MVP only, no device/runtime lowering`）。**无 plan lowering/设备/新 ELF/alias/kernel/runtime/guard/preflight/waiver 改动**。

## 回归（TMPDIR=`.tmp_r63`，日志 `.tmp_r63/logs/`，全部 RC=0）

- `python -m py_compile`（改动 py）PASS。
- `test_xmnpu_onnx_scatter_elements.py` 16/16 PASS。
- `test_xmnpu_onnx_scatter.py` 12/12 PASS。
- `test_xmnpu_ir.py` 36/36 PASS。
- `test_xmnpu_lowering.py` 311/311 PASS。
- `test_xmnpu_passes.py` 35/35 PASS。
- `test_xmnpu_guard.py` 209/209 OK。
- `test_xmnpu_preflight.py` 65/65 OK。
- `test_xmnpu_runner_preflight.py` 14/14 PASS。
- `test_xmnpu_frame_manifest.py` 13/13 PASS。
- `test_xmnpu_convgen.py` 43/43 PASS。
- `xmnpu_ulp_accum_sim.py --self-test` PASS；`xmnpu_ulp_phase1_mobilenet.py --self-test` PASS。
- `test_xmnpu_p1_conv_diagnostics.py` 6/6 PASS。
- `test_xmnpu_convgen_phase2_combos.py` 1/1 PASS。
- `test_xmnpu_io_cache_plan.py` 17/17 PASS。
- `test_xmnpu_memplan.py` 40/40 PASS。
- `test_xmnpu_tilegen.py` 190/190 PASS。
- `xmnpu_conv_ops.py --check-tpl` 17/17 PASS。
- `test_xmnpu_onnx_int8.py` 3/3 PASS。
- `test_xmnpu_int8_graph_compile.py` 16/16 OK。
- `test_xmnpu_int8_quant_dd.py` PASS（all quant_dd tests PASS）。
- `test_xmnpu_int8_qdq.py` 6/6 OK。
- `artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（35.1s，FAILS=[]）。

## 计数（实测，worktree 文档同步后提交前）

- `tools` 顶层 **265** py（`find tools -maxdepth 1 -name '*.py' | wc -l`）。
- `notes` **330 md / 333 文件**（`find notes -name '*.md' | wc -l` = 330；`find notes -type f | wc -l` = 333；含本文件）。
- `sdk/xmnpu/tools` 顶层 **265** py。
- `sdk/xmnpu/notes` **330 md / 333 文件**（含本文件镜像）。
- `sdk/xmnpu`（worktree 文件系统口径）：`find sdk/xmnpu -type f` = **741 文件 / 19,191,658 B**（字节和）；`du -sb sdk/xmnpu` = **19,227,168 B**（目录元数据口径差异）。
- `sdk/xmnpu`（git tracked 口径，提交前）：`git ls-files sdk/xmnpu | wc -l` = **738 文件**；`git ls-files -z sdk/xmnpu | xargs -0 wc -c` = **19,164,934 B**（本轮新增/修改尚未 staged；提交后 tracked 将包含新增 3 个 sdk 文件并反映修改后字节）。
- 主仓参考（未合入本轮，`/vol1/1000/DeepSeek 工作区/小米Pad项目`）：`find sdk/xmnpu -type f` = **1,470 文件 / 297,561,450 B**；`du -sb` = **297,621,884 B**；tracked 738；untracked 0（主仓当前 clean，无未入库 sdk artifacts）。

## Round62 计数更正（按实测，不掩盖）

- Round62 sync note/SDK 镜像记录 `notes 327 md / 330 文件`，与当前实测不符：实测 Round62 合入后基线（含 `xmnpu-p1-scatternd-mvp.md`）应为 `328 md / 331 文件`（本轮前已存在 scatterelements note 使其变为 329/332）；Round63 增加本 sync note 后为 `330 md / 333 文件`。差异原因：Round62 统计漏计 1 个 notes 文件（目录计数口径漂移）；本轮按实测写明并更正。

## 变更文件 SHA256（worktree，root vs sdk/xmnpu 镜像）

- `tools/xmnpu_ir.py` (56672 B) `ffa59d63b0ee9ef88ed2a64169c077cfda08ee7c6fd9d5e2c79d3603f1b339bc`  mirror=MATCH
- `tools/xmnpu_onnx_importer.py` (249656 B) `0e087d74182ba6b92563de1d17ad2ac335f5b4f11636577f3b15640dcc1029b3`  mirror=MATCH
- `tools/xmnpu_lowering.py` (335447 B) `6066f3def3181895a6b3983c77f94213e66de6ae4e64cb79c1f2621a9289f501`  mirror=MATCH
- `tools/test_xmnpu_ir.py` (156494 B) `ffcfab7a61f74d1f076e0aa8a5f4bb971b06abf3e7788e4f5054f818f61aca40`  mirror=MATCH
- `tools/test_xmnpu_onnx_scatter.py` (10862 B) `a2419f1d43236854fc000944abd77c3bdc085a6358ca3d4f4b55a70017f9d7db`  mirror=MATCH
- `tools/test_xmnpu_onnx_scatter_elements.py` (13969 B) `4b38d7d7d4144ff983027009d9aa1d3b06aacdab0c3010163c8a35d396d34094`  mirror=MATCH
- `notes/xmnpu-p1-scatterelements-mvp.md` (6073 B) `f485cc2b84427ff8ead78d6552df18ce4deb2915fd2e32fde466ca2642be7387`  mirror=MATCH
- `notes/xmnpu-toolchain-status.md` (286172 B) `c84f6992463463bbd40f7fc786c26a5caf12da5d113eba32f4c479373237846b`  mirror=MATCH
- `notes/xmnpu-v1-acceptance.md` (125768 B) `8f3f5ef7a317b36e5d4808b6948aedfa1da1facebf75b3db8cad0b75fe2b0a41`  mirror=MATCH
- `README.md` (58651 B) `929f48e1bc7f8b6e00e55b55b140587216c082912125f391ce71cce76b0485a9`  mirror=MISMATCH 9a7a7866dcd1e30747722a4b406024362835686989c79291c5dfaa8252fa911c
- `sdk/xmnpu/README.md` (158579 B) `9a7a7866dcd1e30747722a4b406024362835686989c79291c5dfaa8252fa911c`  mirror=(sdk file)
- `sdk/xmnpu/CHANGELOG.md` (125882 B) `196505d04347364d5595fd08eeb491ebb893916d97b274efb65c2cfcf106a37f`  mirror=(sdk file)
- `notes/xmnpu-p3-sdk-sync-20261225-r63.md` (6861 B) `44a61a3eb620e6fee2e4a943d067526a3bd3a55c36114800189f84d86deacd91`  mirror=MISMATCH 8080634a32205b96ea4830cd22afdb7a2899fd1c10dad0e522ddb406ca065c1f

（以上为本地实测 sha256sum；镜像列表示 `sdk/xmnpu/<path>` 与 root 同路径字节一致。）

## 限制

- 仅主机/离线；未触设备/adb/su/NPU；未真机；不得写 device proven。
- ScatterElements 仅 host importer + IR interpret MVP；**无 plan lowering/设备/新 ELF/runtime/kernel**；lowering fail-closed `E_LOWERING`。
- ScatterND lowering 仍暂停（本轮未改）。
- 不提交大二进制/中间产物；不 push。
