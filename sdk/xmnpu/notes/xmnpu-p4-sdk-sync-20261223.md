# xmnpu P4 SDK 同步与收尾报告（2026-12-23）

本报告记录 2026-12-23 将 v1.0 P0–P4 收尾变更同步进 `sdk/xmnpu/` 的过程、验证证据、文档口径与未决项。
事实源为根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目`；同步只复制源文件与笔记，不复制
`artifacts/` 二进制，不修改共享编译器/守卫源码，不触设备/adb，未执行 git commit。

## 1. 同步范围与约束

- 自动同步范围与首轮一致：顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`，以及
  runner 源 `tools/npu/src/xmnpu_kgraph_run.cpp` → `sdk/xmnpu/src/xmnpu_kgraph_run.cpp` 与
  `sdk/xmnpu/tools/npu/src/xmnpu_kgraph_run.cpp`。
- 不在范围：`artifacts/`（保留 12-18 旧快照，不复制新 ELF/JSON/日志/PNG）、`models/`（模型和
  golden 不随 SDK 同步）、厂商二进制、venv、缓存、git 提交。
- 同步方式：按 SHA-256 逐文件比较后 `shutil.copy2`；扫描前后检查源 mtime/size 稳定性。
  第一/二轮脚本与 JSON 报告为 `/tmp/kc_p4_sdk_sync2.py`（首轮见 `/tmp/sdk_sync_report.json`，第二轮
  `/tmp/sdk_sync_report2.json`）；补同步用 `/tmp/kc_p4_sdk_sync3.py` 与
  `/tmp/sdk_sync_report3.json`。临时 JSON 仅作现场校验，持久名单写入 `sdk/xmnpu/CHANGELOG.md`。
- 本轮本任务未编辑 `xmnpu_compile.py`、`xmnpu_lowering.py`、`xmnpu_graph_compiler.py`、
  `xmnpu_onnx_min.py`、`xmnpu_onnx_int8.py`、`xmnpu_guard.py`；这些文件的变更来自其他代理，本任务只做
  快照同步与文档收尾。

## 2. 同步时间点与差异

| 轮次 | 时间（+08:00） | copied | 统计前 → 后（files / bytes） | tools | notes | runner |
|---|---|---:|---|---|---|---|
| 第一轮主同步 | 2026-12-23 17:51:42 | 79 | 1221 / 291,715,269 → 1273 / 293,942,683（含 2 个遗留 pycache） | 204：new 31，changed 18，same 155 | 187 md：new 21，changed 9（另 3 个非 md） | 2 路径 |
| 第二轮主同步 | 2026-12-23 22:34:59 | 34 | 1271 / 293,921,558 → 1277 / 294,145,662（排除 `__pycache__`） | 206：new 2，changed 15，same 189 | 191 md：new 4，changed 11，same 176 | 2 路径 |
| R1c 收尾补同步 | 2026-12-23 22:40:57 | 2 | 1277 / 294,145,662 → 1277 / 294,148,797（排除 `__pycache__`） | 206：无变化 | 191 md：changed 2（`xmnpu-p3-runner-r1.md`、`xmnpu-toolchain-status.md`） | 无变化 |
| R1c barrier 补同步 | 2026-12-23 23:07:32 | 5 | 1279 / 294,174,654 → 1279 / 294,196,421（排除 `__pycache__`） | 206：changed 1（`test_xmnpu_kgraph_runner_cli.py`） | 192 md：changed 2（`xmnpu-p3-runner-r1.md`、`xmnpu-toolchain-status.md`） | 2 路径 |

- 第一轮统计与第二轮起点差 2 个文件/21,125 B，正是两个既有
  `artifacts/densecvt/__pycache__/*.pyc`（10,855 B + 10,270 B）；第二轮起统计排除 `__pycache__`。
- 第二轮同步的 398 个实体（206 tools + 191 notes + 1 runner 源）SHA-256 与工作区 0 mismatch；
  notes 191 vs 191，missing 0、extra 0。
- 补同步由 lead 22:35–22:36 的 R1c 1500 节点链真机单窗结果触发：同步两篇 notes 后
  `xmnpu-p3-runner-r1.md` 新增 §4.13、`xmnpu-toolchain-status.md` 新增 §49；notes 差异复核为空。
- 第四轮（23:07:32）由 R1c barrier 根因修复与 23:03 真机单窗 PASS 触发：copied 5
  （`tools/test_xmnpu_kgraph_runner_cli.py`、`notes/xmnpu-p3-runner-r1.md`、`notes/xmnpu-toolchain-status.md`
  以及 runner 源两份路径），`unstable=[]`。工具 206 个（115 `xmnpu_*.py` + 91 `test_xmnpu_*.py`）与
  notes 192 篇逐文件一致（自动同步范围共 400 个目标路径、0 mismatch）；`sdk/xmnpu/` 排除
  `__pycache__` 共 1279 files / 294,196,421 B。本报告随后单独复制到 SDK（不重复计入 copied 5）。
- 补同步后写入/更新的 SDK 侧文档：`sdk/xmnpu/CHANGELOG.md`（新建）、`sdk/xmnpu/README.md`、
  本报告 `notes/xmnpu-p4-sdk-sync-20261223.md`（随后复制进 SDK，见 §6）。这些文档不是从根
  `tools/`/`notes/` 自动同步来的；其中本报告在同步完成后生成/复制，故不计入上表 copied。
- 逐文件完整名单（第一轮 tools/notes、第二轮 tools/notes、补同步两篇 notes）见
  `sdk/xmnpu/CHANGELOG.md`。
- **SDK 污染清理**：SDK 自检时 `test_xmnpu_robustness.py` 在 SDK 内新建
  `sdk/xmnpu/models/reports/p4_robustness.json`，Python 导入在同一 `sdk/xmnpu/tools/` 下生成 4 个
  `__pycache__` pyc；均已删除（已先核对绝对路径与文件清单）。SDK 仅保留 2 个既有
  `artifacts/densecvt/__pycache__` pyc。

## 3. 最新口径（README/SDK 必须包含）

### int8 整图真机终版（替代旧“真机链路未审”）

- 22:21–22:25 真机双模型 PASS，attempts=1/retry=false、health OK、boot_id 不变、cleanup OK：
  - shuffle：plan `81787c59…` / 47,400,113 B，manifest `562a700e…`，consts 2,228，
    tar `922036f4…`；out 4096 B（compare 4000 B）sha `3f13694c…`，diff=0、max_abs=0；
    evidence `artifacts/xmnpu/int8_full/evidence_shuffle_int8_20261223_222102/`。
  - mobile：plan `1c4e92dd…` / 113,337,583 B，manifest `9a56bed3…`，consts 4,645，
    tar `1ae894c7…`；out 4096 B（compare 4000 B）sha `08e522ed…`，diff=0、max_abs=0；
    evidence `artifacts/xmnpu/int8_full/evidence_mobile_int8_20261223_222342/`。
- 根因链：gate const-bundle `--in-file` 覆盖（consts.tar 导出）→ memplan written-const pin →
  `xmnpu_graph_compiler.py` 对 copy2d `src_row<seg_max` / `dst_row<seg_max` 的行广播 TMA 截断
  直接拒绝。现 `xmnpu_int8_full_device.py --check --variant all` 两变体 CHECK PASS；
  guard strict errors=0，waived 4604/5651（no-waiver 预期 FAIL 4588/5635）。
- 旧 shuffle 失败窗口（19:37/19:41 等）已被终版替代；不再以旧失败口径描述当前状态。
- 离线验证记录：`test_xmnpu_int8_ops_proto.py` PASS（108 层 QConv host interpret 0 mismatch）、
  `test_xmnpu_int8_graph_compile.py` 13/13、`test_xmnpu_int8_qdq.py` 6/6。

### P2 GEMM 探针 / S1 系列

- S1d 17:57:29 单窗 PASS：row0 2048 B sha `6d7cef74…` == expected；确认 S1c_c 的
  word47 low 0x7000→0 是根因。
- S1f 17:58:01 单窗 FAIL：out sha `3035aac5…` 全 1.0；word8 d44→NOP 使 TMA load 不生效，
  H2 被否定；已按 DEVICE_FAILED 冻结。
- S1e/S1g device NOT RUN；loop8 仍 offline-only（d00 未解码/count 防护未证）。
- S1h 18:42:41 单窗 PASS（guard §9.58；evidence 实际目录为
  `artifacts/xmnpu/p2gemm_static/evidence_s1h_20261223_184241/`）。expected 8 行均等于 row0
  （sha `6d7cef74…`），因此**仅验证 row0 探针数据，不是完整 8 行独立 GEMM**。
  注：lead 已于 22:45 在 root 与 SDK 中把 `notes/xmnpu-toolchain-status.md` §48 第 951 行
  修正为 `..._184241/`，并同步把 `notes/xmnpu-p1-lowering-gaps.md` 测试计数更新为
  65/65、noncnn 52/52（5/5 compile+interpret）；两篇 note 与 SDK 副本一致。

### P3 runner

- R2 `--reuse-stream` 1080p 单帧 PASS：62 段重建 graph+exec，14/14 与 R0 逐位一致，
  host_wall 96.7 s、frame_total 93.3 s。
- R2M `--frames 3` 18:15–18:21 真机 PASS：3 帧×14/14 与 R0 baseline 逐位一致，
  host_wall 285.8 s；每帧仍重建 62 段 graph+exec。evidence
  `artifacts/xmnpu/p3fusion/evidence/r2m_1080p_20261223_1816/`。
- R1c 1500 节点链 22:35:57–22:36:00 真机单窗（历史负结果）：baseline R2（split 3000，1 段）逐字节 PASS；
  R1c split=256（6 段，最大段 IB 67,584 B < 114,688 B 阈值）exit 0、无崩溃/超时，但 out_y
  4096 B 仅后 3584 B 匹配，前 512 B 错配。**IB-chain 阈值假设未复现**；首错即停，512..3000 未跑。
  evidence `artifacts/xmnpu/p3fusion/evidence/r1c_chain1500_20261223_223600/`。
- 当时口径：R2/R2M 仍 PASS；R1c subgraph 路径在阈值以下已错，根因转段间状态/输出回写映射，
  已交 kc-model 离线排查；查清前不再开 R1c 真机窗口。另修正
  `r1c_chain_isolation_device.py` 的 toybox flock 健康检查/preflight 字段 bug（该脚本位于
  `artifacts/`，未复制进 SDK）。详见 `notes/xmnpu-p3-runner-r1.md` §4.13、
  `notes/xmnpu-toolchain-status.md` §47、§49。
- R1c 根因修复与验证（2026-12-23 22:38–23:03，kc-model 离线 + lead 单窗）：根因是
  `create_reuse_subgraphs` 连续 `midaSubgraphAddKernelNode` 时未插入
  `midaSubgraphAddBarrierNode`（libxnumd 不自动补 kernel→kernel TMA RAW 屏障；xnnl 在每个 conv
  后显式 mode=0 barrier），导致 256 节点/段时末节点读到未提交的前驱 buffer。修复为每个 kernel
  sub_add 成功后追加 `sub_barrier`（同 `subGridId`、mode=0；缺符号/失败 fail-closed；新增
  诊断开关 `--reuse-subgraph-no-barrier` 仅复现旧行为），`test_xmnpu_kgraph_runner_cli.py`
  19/19 PASS（含 barrier 路径、无 barrier 复现、失败清理）。新二进制
  `artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_barrier` sha256 `d8d6f1ed…`（245,848 B）；
  门禁副本 `r1c_chain_isolation_barrier_device.py`。
  23:03:11–23:03:19 单窗（evidence `artifacts/xmnpu/p3fusion/evidence/r1c_chain1500_barrier_20261223_230311/`，
  remote 已清理、栈保留、`attempts=1/retry=false`、boot_id 未变、root/devlock OK）：
  baseline R2（split=3000）与 R1c 7 个 splits（256/512/768/1024/1500/2048/3000，6→1 段）全部
  exit 0、out_y 4096 B 逐字节等于 expected（sha256 `d1c8a877…`，mismatch 0，host_wall
  0.335–0.372 s/split）；`seg=0 nodes_added=256 barriers_added=256` 等标记确认每个节点加 barrier。
  gate verdict `not_reproduced` 表示 IB 链阈值假说未复现（修复后无错配），非失败。口径：
  R1c 1500 链 split 256..3000 全部正确；R1c 1080p 62 段全图正确性与每节点 +8 B IB 开销尚未真机复验，
  默认仍用 R2；旧 R1c 二进制（无 barrier）禁用。详见 `notes/xmnpu-p3-runner-r1.md` §4.14/§4.15、
  `notes/xmnpu-toolchain-status.md` §50。

## 4. P4 非 CNN/异形状模型库与 CI（既有交付，随 SDK 同步）

- 新增 5 个控制流无关、静态 shape、opset 13–17 的非 CNN/异形状 ONNX 模型：
  `mlp_tabular`、`attn_pool`、`wide_deep_rec`、`seq_tagging_mlp`、`embedding_lookup`
  （MLP、小注意力、宽深、序列标注、嵌入查表）。来源/许可记录在 `models/sources.json`，
  详细来源、生成脚本、golden 方式与覆盖矩阵见 `notes/xmnpu-p4-noncnn.md` 与 `models/README.md` §9。
- 本地覆盖矩阵：5/5 模型 `compile+interpret` 通过；固定种子、NumPy/ONNX Runtime CPU 参考 golden；
  `tools/test_xmnpu_noncnn.py` 52/52；`models/reports/p4_noncnn_matrix.json` 5/5
  （`mlp_tabular`、`attn_pool`、`wide_deep_rec`、`seq_tagging_mlp`、`embedding_lookup`）。
  仅主机验证，**未真机**；e2e 注册表仍为 18 模型，5 个新模型为独立测试集。
- 已知限制（保持诚实口径）：`wide_deep_rec` / `seq_tagging_mlp` 的 strict ULP 未通过（默认
  atol/rtol 门控通过）；P4 非 CNN 模型未真机；`seq_tagging_mlp` 为 rank-3 输入、`embedding_lookup`
  的 Gather 已被 12-23 lowering 改动覆盖（仅 compile/interpret）。
- CI 骨架：`.github/workflows/xmnpu-local-ci.yml`，Linux runner 上跑无设备/无私有工具链的
  guard/preflight/QA 本地子集；真机步骤标注需设备/NDK，默认不跑；未引用不存在的 secrets 或
  真实凭据。本轮做 YAML/逻辑校验，未在 GitHub runner 实跑。

## 5. 校验记录（命令与结果）

### 根仓库回归（22:36–22:37，无设备）

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
export PYTHONDONTWRITEBYTECODE=1
tools/mlvenv/bin/python tools/test_xmnpu_noncnn.py          # 52/52 PASS；5/5 compile+interpret
tools/mlvenv/bin/python tools/test_xmnpu_model_lib.py       # 8/8 passed
tools/mlvenv/bin/python tools/test_xmnpu_e2e_model.py       # 27/27 passed
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py  # 26/26 PASS，37.8 s
tools/mlvenv/bin/python tools/test_xmnpu_p1_lowering_extra.py  # 65/65 passed
tools/mlvenv/bin/python tools/xmnpu_int8_full_device.py --check --variant all
# rc=0；两变体 CHECK PASS；guard strict errors=0，waived 4604/5651
```

### SDK 自检（22:35–22:37，无设备）

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
export PYTHONDONTWRITEBYTECODE=1
tools/mlvenv/bin/python - <<'PY'
import ast,glob
bad=[]
for p in glob.glob('sdk/xmnpu/tools/**/*.py',recursive=True):
    try: ast.parse(open(p).read(),p)
    except SyntaxError as e: bad.append((p,str(e)))
print('py_files',len(glob.glob('sdk/xmnpu/tools/**/*.py',recursive=True)),'syntax_bad',len(bad))
PY
# 230 files, syntax_bad=0
tools/mlvenv/bin/python sdk/xmnpu/tools/xmnpu_guard.py --version          # xmnpu_guard 1.0
tools/mlvenv/bin/python sdk/xmnpu/tools/test_xmnpu_conv_guard.py         # 11/11
tools/mlvenv/bin/python sdk/xmnpu/tools/test_xmnpu_robustness.py         # 23/23（会写 sdk/xmnpu/models/，已清理）
tools/mlvenv/bin/python sdk/xmnpu/tools/test_xmnpu_ir.py                 # 34/34（models 相关 skip）
tools/mlvenv/bin/python sdk/xmnpu/tools/test_xmnpu_p1_lowering_extra.py
# 51 passed, 2 failed：仅因 sdk/xmnpu/models/prepared/embedding_lookup.onnx 与 golden 不存在
# 根仓库同一测试 65/65 PASS；models/ 按设计不随 SDK 同步
```

### 最终回归（23:09–23:12，主机无设备）

- QA `artifacts/xmnpu/qa/run_local_tests.py`：26/26 PASS（总 35.6 s）。
- `test_xmnpu_kgraph_runner_cli.py`：19/19 PASS（含新增 barrier/复现/失败清理测试）。
- `xmnpu_int8_full_device.py --check --variant all`：shuffle_int8 / mobile_int8 均 CHECK PASS；
  guard strict errors=0（waived 4604/5651；no-waiver 4588/5635，与前一致；不发射设备）。
- `test_xmnpu_int8_graph_compile.py`：13/13 PASS（49.965 s，整图 compile→interpret 逐位 0 mismatch）。
- `test_xmnpu_int8_ops_proto.py`：PASS（shuffle 3416 节点/13 blocks、reduce 160、maxpool 17、
  qadd 1788/12 layers、qconv 257431/108 layers，全部 mismatch 0）。
- int8 算子主机测试：`qdq` 6/6、`qadd` 6/6、`qgap` 5/5、`qmm` 5/5、
  `slice --local-only` LOCAL PASS、`quant_dd` all PASS（均 RC=0）。

### 文件一致性/计数（最终状态）

- root `notes/*.md`：192 篇（含本报告）；`sdk/xmnpu/notes/*.md`：192 篇；`tools`：206 个顶层
  xmnpu/test 脚本；SDK 自动同步范围的 tools/notes 与 root 无差异（下表命令可复核）。
- R1c barrier 补同步完成时（23:07:32，SDK 文档再次更新前）计数为 1279 files / 294,196,421 B
  （排除 `__pycache__`）；自动同步范围 400 个目标路径 0 mismatch（tools 206、notes 192）。
- 最终 SDK 文档再次写入后 `du -sh sdk/xmnpu` 为 284 MB（文件数 1279 不变；含既有 2 个
  artifacts pycache、不含 `__pycache__`，精确字节数随文档微调）。

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
for f in tools/xmnpu_*.py tools/test_xmnpu_*.py; do
  cmp -s "$f" "sdk/xmnpu/$f" || echo "DIFF $f"
done
for f in notes/*.md; do
  cmp -s "$f" "sdk/xmnpu/notes/$(basename "$f")" || echo "DIFF $f"
done
export PYTHONDONTWRITEBYTECODE=1
tools/mlvenv/bin/python tools/test_xmnpu_noncnn.py
```

## 6. 文档更新与未决项

- 已更新：
  - 根 `README.md`：P1 int8 终版 PASS/plan/证据、P2 S1d/S1f/S1e/S1g/S1h、P3 R2/R2M/R1c 负结果、
    `notes/` 篇数 192、`sdk/` 同步记录与正确报告链接 `notes/xmnpu-p4-sdk-sync-20261223.md`。
  - `sdk/README.md`：2026-12-23 终版同步说明（两轮主同步 + R1c 补同步）、终版 206 tools/192 notes，
    `xmnpu/` 行更新为 2026-12-23 快照、`xmnpu/CHANGELOG.md` 与报告指向。
  - `sdk/xmnpu/README.md`：标题改为 2026-12-23 v1.0 终版增量；顶部插入终版同步与最新验证，
    原 12-22/12-18 节保留为历史。
  - `sdk/xmnpu/CHANGELOG.md`（新建）：三轮同步计数与完整 new/changed 名单、历史快照、验证与限制。
  - 本报告：随后复制到 `sdk/xmnpu/notes/xmnpu-p4-sdk-sync-20261223.md`，并复核 `cmp`。
- 未决/风险：
  - R1c 根因已解并修复（subgraph 缺 kernel→kernel barrier），1500 节点链 split 256..3000 单窗逐字节
    PASS（新二进制 `xmnpu_kgraph_run_r1c_barrier` sha `d8d6f1ed…`）；R1c 1080p 62 段全图与
    barrier 开销未复验，默认仍 R2；旧无 barrier 二进制禁用。S1f 冻结，S1e/S1g 未跑；
    S1h 仅 row0 探针；loop8 未验证。
  - P4 非 CNN 5 模型仅主机 compile+interpret；e2e 注册表仍 18 模型；`wide_deep_rec`/`seq_tagging_mlp`
    strict ULP 未通过；CI 未在 GitHub 实跑。
  - SDK 不包含 `models/`，`test_xmnpu_p1_lowering_extra.py` 在 SDK 侧有 2 项环境性失败（根仓库 65/65）。
  - `artifacts/` 仍为 12-18 旧快照；不复制新二进制（含 `xmnpu_kgraph_run_r1c_barrier`、
    `r1c_chain_isolation_device.py`、`r1c_chain_isolation_barrier_device.py`、evidence、
    plan、`models/reports/p4_robustness.json` 等）；SDK 只保留原有 2 个 artifacts pycache。
  - S1h evidence 目录已统一为 `184241`，`p1-lowering-gaps` 计数已更新（22:45 lead 修正并同步 SDK）。
  - 根 README 中既有 `guard 184/184` 为先前记录，本轮未重跑 root guard 全量（本轮跑的是 SDK
    conv_guard 11/11、robustness 23/23、IR 34/34 等）；未执行设备 smoke。
  - 未 git commit（任务约束）。
