# xmnpu SDK 同步变更记录

> 事实源是根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目`；`sdk/xmnpu/` 是交付快照。
> 自动同步范围：顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`，以及 runner 源
> `tools/npu/src/xmnpu_kgraph_run.cpp` → `sdk/xmnpu/src/xmnpu_kgraph_run.cpp` 与
> `sdk/xmnpu/tools/npu/src/xmnpu_kgraph_run.cpp`。
> `artifacts/`、`models/`、二进制、缓存、虚拟环境与 git 不在自动同步范围。同步脚本按 SHA-256
> 比较逐文件复制，并在扫描前后检查源文件 mtime/size 稳定性。

## 2026-12-24 02:11:48 补同步（R1c cache flush 修复与 1080p 全图 PASS）

- 触发：R1c 共享 alias 1080p 全图 stale TMA 根因（barrier-only 13/14）与生产 runner 每节点
  `sub_add → barrier(mode 0) → cache_flush` 修复写入 `notes/xmnpu-p3-runner-r1.md` §4.16/§5、
  `notes/xmnpu-toolchain-status.md` §51。
- copied 5（与工作区逐文件 SHA-256 一致）：
  - tools 1：`tools/test_xmnpu_kgraph_runner_cli.py`（63,370 B，sha256
    `4efc9c4f6143de7fbbc7554b2f04d65b907f729225e98d9b3c211228014c606a`，host mock 19/19）；
  - notes 2：`notes/xmnpu-p3-runner-r1.md`（76,347 B，sha256
    `c6e98f3e213216e7fa04d3f1d07f4e8dd457a57b383d33f854341620260a8909`）、
    `notes/xmnpu-toolchain-status.md`（104,372 B，sha256
    `3d3519df08cc6da3df387d1ab016db47f1c70f0a4c69403a0b451df4258a8528`）；
  - runner 2 路径：`src/xmnpu_kgraph_run.cpp`、`tools/npu/src/xmnpu_kgraph_run.cpp`
    （150,990 B，sha256 `775683e35a63211e52ea7d168f2bfa13f3ee07cb88f51a27720615209428ce12`；
    每节点 barrier + cache flush，新 flag `--reuse-subgraph-no-cache-flush` 仅 ablation，
    `R1P` 增 `cache_flushes_added=N`）。
- 同步前后（`tree_stat` 排除 `__pycache__`）：1279 files / 294,203,635 B →
  1279 files / 294,223,701 B；tools 206（same 205 + changed 1）、notes 192 篇（same 190 +
  changed 2）、runner 2 路径 changed；自动同步范围 400 个目标路径 same 395 + copied 5，
  `unstable=[]`。报告副本 `xmnpu-p4-sdk-sync-20261224.md` 随后加入（终版 notes 193 篇），
  不计入 copied。
- 新二进制 `artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_flush`（246,888 B，sha256
  `e3fd69a295fd3315194f69e8f1bddc662297b0ce6265a2fedf0fdf21d904cefe`）与 evidence
  `artifacts/xmnpu/p3fusion/evidence/r1c_flush_1080p_20261224_020313/` 不随 SDK 同步。
- 真机结果（lead，2026-12-24 02:03 单窗）：1080p 62 段 / 185,541 节点，14/14 输出 sha
  逐位等于 R0 baseline（p13 `ebba8f15…`、fnv64 `d9e5a5d1…`、tail zero），host_wall 44.425 s；
  smoke 64x40 19 节点/19 barrier/19 flush PASS。口径：R1c 仍 opt-in，常驻默认推荐 R2；
  旧仅 barrier（`d8d6f1ed…`）/无 barrier 二进制勿用于共享 alias 全图；R1c 多帧未验证，
  cache flush 语义依赖当前 xnrt/driver/libxnumd。
- 自检：root 与 SDK 的 `test_xmnpu_kgraph_runner_cli.py` 各 19/19 PASS（主机 mock，无设备）；
  SHA-256 副本一致；`unstable=[]`。
- 文档：本 CHANGELOG、根 `README.md`、`sdk/README.md`、`sdk/xmnpu/README.md` 与
  `notes/xmnpu-p4-sdk-sync-20261224.md` 已更新；artifacts/新二进制/证据不入 SDK。

## 2026-12-23 23:07:32 补同步（R1c barrier 修复与单窗 PASS）

- 触发：R1c 1500 节点链 split=256 早期错配离线根因（subgraph 连续 kernel 节点间缺
  `midaSubgraphAddBarrierNode`）与 23:03:11–23:03:19 新二进制单窗 PASS 写入
  `notes/xmnpu-p3-runner-r1.md` §4.14/§4.15、`notes/xmnpu-toolchain-status.md` §50。
- copied 5（与工作区逐文件 SHA-256 一致）：
  - tools 1：`tools/test_xmnpu_kgraph_runner_cli.py`（19/19，新增 barrier/复现/清理测试）；
  - notes 2：`notes/xmnpu-p3-runner-r1.md`、`notes/xmnpu-toolchain-status.md`；
  - runner 2 路径：`src/xmnpu_kgraph_run.cpp`、`tools/npu/src/xmnpu_kgraph_run.cpp`
    （barrier 修复，源码 sha256 前缀 `32f419f3a04c`）。
- 同步前后（`tree_stat` 排除 `__pycache__`）：1279 files / 294,174,654 B →
  1279 files / 294,196,421 B；tools 206（same 205 + changed 1）、notes 192 篇（same 190 +
  changed 2）、自动同步范围 400 个目标路径全部一致；`unstable=[]`。
- 新二进制 `artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_barrier`
  sha256 `d8d6f1ed162dcf442640a4c48555f96a70b76d4a5cd3519ee42b76e2f1b2dbe7`（245,848 B，AArch64 PIE）
  与门禁脚本 `r1c_chain_isolation_barrier_device.py` 不随 SDK 同步（位于 `artifacts/`）。
- 真机单窗结果（evidence
  `artifacts/xmnpu/p3fusion/evidence/r1c_chain1500_barrier_20261223_230311/`）：baseline R2（split=3000）
  与 R1c 7 splits（256/512/768/1024/1500/2048/3000）全部 exit 0、out_y 4096 B 逐字节等于 expected
  （sha `d1c8a877…`，mismatch 0、max_abs 0，host_wall 0.335–0.372 s/split）；每段 markers 显示
  `barriers_added=节点数`（s256 各段 256/256）。gate verdict `not_reproduced` 表示 IB 链阈值假说未复现。
  口径：R1c 1500 链通过；R1c 1080p 62 段全图正确性与每节点 +8 B IB 开销未真机复验，默认仍用 R2，
  旧无 barrier 二进制禁用。详见两篇 notes。
- 最终主机回归（23:09–23:12，无设备）：QA 26/26；`test_xmnpu_kgraph_runner_cli.py` 19/19；
  `xmnpu_int8_full_device.py --check --variant all` 两变体 CHECK PASS；`test_xmnpu_int8_graph_compile.py`
  13/13；int8 ops proto PASS；qdq 6/6、qadd 6/6、qgap 5/5、qmm 5/5、slice `--local-only` PASS、
  quant_dd all PASS。
- 文档：本 CHANGELOG、`README.md`（终版同步时间线/最新验证/未决）与
  `notes/xmnpu-p4-sdk-sync-20261223.md` 已更新；报告随后复制到 SDK 不重复计 copied。

## 2026-12-23 22:40:57 补同步（R1c 1500 节点链收尾）

> 历史记录：本节 R1c「根因查清前不再开窗」口径已被随后的 barrier 根因修复取代，
> 最新结果见顶部「2026-12-23 23:07:32 补同步（R1c barrier 修复）」与
> `notes/xmnpu-p3-runner-r1.md` §4.14/§4.15、`notes/xmnpu-toolchain-status.md` §50。

- 触发：22:35:57–22:36:00 的 R1c 1500 节点链真机单窗结果写入
  `notes/xmnpu-p3-runner-r1.md` §4.13 与 `notes/xmnpu-toolchain-status.md` §49。
- copied 2（均为 notes）：`xmnpu-p3-runner-r1.md`、`xmnpu-toolchain-status.md`；
  tools/runner 无变化（206 个 tools 与 2 个 runner 路径均 same）。
- 同步前后（tree_stat 排除 `__pycache__`）：1277 files / 294,145,662 B →
  1277 files / 294,148,797 B；`unstable=[]`；notes 191 篇与工作区逐文件一致。
- 以下 SDK 侧文档在同步完成后写入/更新，不参与上述 copied 计数：
  `README.md`、`CHANGELOG.md`、`notes/xmnpu-p4-sdk-sync-20261223.md`（报告）。
- 结果口径：R1c split=256（6 段，最大段 IB 67,584 B < 114,688 B 阈值）exit 0 但
  `out_y` 前 512 B 错配、后 3584 B 匹配；IB-chain 阈值假设未复现。R2/R2M 仍 PASS；
  根因查清前不再开 R1c 真机窗口。详见两篇 notes。

## 2026-12-23 22:34:59 第二轮主同步

- 同步范围与校验：copied 34（tools 17、notes 15、runner 2）；`unstable=[]`。
- 前后（tree_stat 排除 `__pycache__`）：1271 files / 293,921,558 B →
  1277 files / 294,145,662 B。
- tools 总数 206：new 2、changed 15、same 189。

新 tools（2）：
- `test_xmnpu_r1c_chain_isolation.py`
- `test_xmnpu_r1c_split_scan.py`

变更 tools（15）：
- `test_xmnpu_int8_full_device.py`
- `test_xmnpu_int8_graph_compile.py`
- `test_xmnpu_int8_ops_proto.py`
- `test_xmnpu_kgraph_runner_cli.py`
- `test_xmnpu_memplan.py`
- `test_xmnpu_p2_gemm_static.py`
- `test_xmnpu_p2_gemm_static_device.py`
- `xmnpu_graph_compiler.py`
- `xmnpu_guard.py`
- `xmnpu_int8_device.py`
- `xmnpu_int8_full_device.py`
- `xmnpu_int8_ops_proto.py`
- `xmnpu_memplan.py`
- `xmnpu_p2_gemm_static.py`
- `xmnpu_p2_gemm_static_device.py`

notes 总数 191 篇（另有 3 个既有非 `.md` 文件 `mida_elf_names.txt`、`xnnl_exports.txt`、
`xnnl_exports_flat.txt`）：new 4、changed 11、same 176。

新 notes（4）：
- `xmnpu-guard-review-gemm-s1h.md`
- `xmnpu-guard-review-gemm-s1x.md`
- `xmnpu-guard-review-int8-full.md`
- `xmnpu-guard-review-int8-prefix.md`

变更 notes（11）：
- `xmnpu-guard-review-int8-device.md`
- `xmnpu-guard.md`
- `xmnpu-int8-lowering.md`
- `xmnpu-int8-p1d-design.md`
- `xmnpu-int8-p1d-status.md`
- `xmnpu-isa-gaps.md`
- `xmnpu-layout-ops.md`
- `xmnpu-p2-gemm-static.md`
- `xmnpu-p3-runner-r1.md`
- `xmnpu-p4-noncnn.md`
- `xmnpu-toolchain-status.md`

runner（工具路径 2 个目标文件均变更）：
- `src/xmnpu_kgraph_run.cpp`
- `tools/npu/src/xmnpu_kgraph_run.cpp`

同步后校验：398 个实体（206 tools + 191 notes + 1 runner 源）SHA-256 与工作区 0 mismatch。

## 2026-12-23 17:51:42 第一轮主同步

- copied 79（tools 49、notes 30、runner 2）。
- 报告统计（含 2 个遗留 artifacts pycache）：1221 files / 291,715,269 B →
  1273 files / 293,942,683 B；tools 总数 204；notes 篇数 187（另 3 个非 `.md`）。
  注：第二轮起 tree_stat 排除 `__pycache__`，因此第二轮前值为 1271 files /
  293,921,558 B（差值 21,125 B 即这两个既有 pycache）。
- tools new 31、changed 18、same 155；notes new 21、changed 9；runner 2 个目标文件。

新 tools（31）：
- `test_xmnpu_guard_gemm_v5_registry.py`
- `test_xmnpu_guard_v5safe_registry.py`
- `test_xmnpu_int8_full_device.py`
- `test_xmnpu_int8_graph_compile.py`
- `test_xmnpu_int8_ops_proto.py`
- `test_xmnpu_kgraph_runner_cli.py`
- `test_xmnpu_noncnn.py`
- `test_xmnpu_p1_lowering_extra.py`
- `test_xmnpu_p2_gemm_probe.py`
- `test_xmnpu_p2_gemm_static.py`
- `test_xmnpu_p2_gemm_static_device.py`
- `test_xmnpu_p2_tmaloop_v3.py`
- `test_xmnpu_p2_tmaloop_v4.py`
- `test_xmnpu_p2_tmaloop_v5.py`
- `test_xmnpu_p2_tmaloop_v5_device.py`
- `test_xmnpu_p2_tmaloop_v5safe.py`
- `test_xmnpu_p2_tmaloop_v5safe_device.py`
- `xmnpu_int8_full_device.py`
- `xmnpu_int8_ops_proto.py`
- `xmnpu_p2_gemm_probe.py`
- `xmnpu_p2_gemm_probe_device.py`
- `xmnpu_p2_gemm_static.py`
- `xmnpu_p2_gemm_static_device.py`
- `xmnpu_p2_tmaloop_v3.py`
- `xmnpu_p2_tmaloop_v3_device.py`
- `xmnpu_p2_tmaloop_v4.py`
- `xmnpu_p2_tmaloop_v4_device.py`
- `xmnpu_p2_tmaloop_v5.py`
- `xmnpu_p2_tmaloop_v5_device.py`
- `xmnpu_p2_tmaloop_v5safe.py`
- `xmnpu_p2_tmaloop_v5safe_device.py`

变更 tools（18）：
- `test_xmnpu_guard.py`
- `test_xmnpu_int8_device.py`
- `test_xmnpu_memplan.py`
- `test_xmnpu_model_lib.py`
- `test_xmnpu_onnx_int8.py`
- `test_xmnpu_p3_compat.py`
- `test_xmnpu_preflight.py`
- `xmnpu_compile.py`
- `xmnpu_e2e_model.py`
- `xmnpu_guard.py`
- `xmnpu_int8_ops.py`
- `xmnpu_int8_qdq.py`
- `xmnpu_int8_qmm.py`
- `xmnpu_kgraph_bundle.py`
- `xmnpu_lowering.py`
- `xmnpu_memplan.py`
- `xmnpu_model_lib.py`
- `xmnpu_onnx_int8.py`

新 notes（21）：
- `xmnpu-generality-audit.md`
- `xmnpu-guard-review-gemm-s1b.md`
- `xmnpu-guard-review-gemm-s1c.md`
- `xmnpu-guard-review-gemm-v5.md`
- `xmnpu-guard-review-int8-device.md`
- `xmnpu-guard-review-v5safe.md`
- `xmnpu-int8-device-probe-audit.md`
- `xmnpu-int8-device-probe-plan.md`
- `xmnpu-int8-ops-proto.md`
- `xmnpu-p1-lowering-gaps.md`
- `xmnpu-p2-gemm-audit.md`
- `xmnpu-p2-gemm-probe.md`
- `xmnpu-p2-gemm-static.md`
- `xmnpu-p2-tmaloop-v3-audit.md`
- `xmnpu-p2-tmaloop-v3.md`
- `xmnpu-p2-tmaloop-v4.md`
- `xmnpu-p2-tmaloop-v5-safe.md`
- `xmnpu-p2-tmaloop-v5.md`
- `xmnpu-p3-fusion-next.md`
- `xmnpu-p3-runner-r1.md`
- `xmnpu-p4-noncnn.md`

变更 notes（9）：
- `xmnpu-guard.md`
- `xmnpu-int8-lowering.md`
- `xmnpu-int8-p1d-status.md`
- `xmnpu-p2-reduce-gemm-design.md`
- `xmnpu-p3-bench.md`
- `xmnpu-p3-fusion.md`
- `xmnpu-p3-memory.md`
- `xmnpu-toolchain-status.md`
- `xmnpu-v1-acceptance.md`

runner（2 个目标文件）：
- `src/xmnpu_kgraph_run.cpp`
- `tools/npu/src/xmnpu_kgraph_run.cpp`

## 2026-12-22 18:45 增补快照（历史）

- 上次增补同步：`tools/*.py` 177 个、`notes/*.md` 166 篇、`src/*` 与工作区一致；
  `artifacts/` 仍为 2026-12-18 快照。能力口径见根 `README.md`、`notes/xmnpu-v1-acceptance.md`、
  `notes/xmnpu-p4-final.md`。逐文件名单未保留在本 CHANGELOG，历史差异以当时报告为准。

## 本轮（2026-12-23）验证与已知限制

- root 回归（22:36–22:37，未触设备）：`test_xmnpu_noncnn.py` 52/52；`test_xmnpu_model_lib.py`
  8/8；`test_xmnpu_e2e_model.py` 27/27；`artifacts/xmnpu/qa/run_local_tests.py` 26/26；
  `test_xmnpu_p1_lowering_extra.py` 65/65；`xmnpu_int8_full_device.py --check --variant all`
  rc=0（两变体 CHECK PASS）。
- SDK 自检（22:35，未触设备；注意部分脚本会写 SDK 内相对路径）：`tools/**/*.py` 230 个 AST 语法
  错误 0；`xmnpu_guard --version` 为 `xmnpu_guard 1.0`；`test_xmnpu_conv_guard.py` 11/11；
  `test_xmnpu_robustness.py` 23/23；`test_xmnpu_ir.py` 34/34（models 相关 skip）；
  `test_xmnpu_p1_lowering_extra.py` 51 passed / 2 failed——仅因 SDK 不包含
  `models/prepared/embedding_lookup.onnx` 与 `models/golden/embedding_lookup.npz`，根仓库同一测试
  65/65 PASS。测试产生的 `sdk/xmnpu/tools/__pycache__/` 与 `sdk/xmnpu/models/` 已清理；
  SDK 仅保留 2 个既有的 `artifacts/densecvt/__pycache__/*.pyc`。
- 未决/限制（历史，R1c 根因已由 23:07 barrier 补同步修复并单窗 PASS；R1c 1080p 全图仍未复验）：S1f 已冻结，
  S1e/S1g 未跑；S1h 仅验证 row0 探针数据、非完整 8 行独立 GEMM；P4 非 CNN 5 模型仅主机
  compile+interpret；`models/` 不随 SDK 同步；`artifacts/` 仍是 12-18 旧快照；SDK 侧
  `test_xmnpu_p1_lowering_extra.py` 因缺 models 有 2 项环境性失败。详见
  `notes/xmnpu-p4-sdk-sync-20261223.md`。
