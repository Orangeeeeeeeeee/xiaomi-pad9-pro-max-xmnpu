# xmnpu P4 SDK 同步记录（2026-12-24 · R1c cache flush）

## 1. 范围与约束

- 触发：lead 2026-12-24 02:10 分配（Timeline `tree=tree-df678fc951f17e83`，Team task `task-1`），
  同步 R1c cache flush 修复与本轮文档；写范围仅限 `README.md`、`sdk/**`、本笔记。
- 仅做镜像同步：未修改根 `tools/`、`notes/xmnpu-p3-runner-r1.md`、`notes/xmnpu-toolchain-status.md`
  的内容，未修改共享编译器/guard；未 commit；未触设备/adb。
- 同步范围沿用仓库约定：顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`（206 个）、`notes/*.md`
  与本轮新增笔记（终版 193 篇）、runner 源码三处实体（`tools/npu/src/xmnpu_kgraph_run.cpp`
  与 `sdk/xmnpu/src/`、`sdk/xmnpu/tools/npu/src/` 两个 SDK 副本）。
- 边界：`artifacts/`（新 evidence、新二进制、诊断产物）、`models/`、缓存、venv、git 不随 SDK 同步；
  本轮只复制源文件/测试/笔记，不复制任何二进制。

## 2. 同步时间与清单

同步时刻：**2026-12-24 02:11:48 +08:00**（UTC 2026-12-23 18:11:48）。

| 项目 | 同步前 | 同步后（未计本报告与后续文档） |
|---|---:|---:|
| SDK files（`tree_stat` 排除 `__pycache__`） | 1279 | 1279 |
| SDK bytes（同上） | 294,203,635 | 294,223,701 |
| tools | 206 | 206（same 205 + changed 1） |
| notes | 192 | 192（same 190 + changed 2） |
| runner 源码实体 | 2 SDK 路径 | 2 路径 changed |

自动同步范围 400 个目标路径（206 tools + 192 notes + 2 runner）：**same 395 + copied 5**，
`unstable=[]`；复制后全部 SHA-256 与根工作区一致。

copied 5（完整 SHA-256）：

| 类别 | 路径 | bytes | 根/SDK sha256 |
|---|---|---:|---|
| tools | `sdk/xmnpu/tools/test_xmnpu_kgraph_runner_cli.py` | 63,370 | `4efc9c4f6143de7fbbc7554b2f04d65b907f729225e98d9b3c211228014c606a` |
| notes | `sdk/xmnpu/notes/xmnpu-p3-runner-r1.md` | 76,347 | `c6e98f3e213216e7fa04d3f1d07f4e8dd457a57b383d33f854341620260a8909` |
| notes | `sdk/xmnpu/notes/xmnpu-toolchain-status.md` | 104,372 | `3d3519df08cc6da3df387d1ab016db47f1c70f0a4c69403a0b451df4258a8528` |
| runner | `sdk/xmnpu/src/xmnpu_kgraph_run.cpp` | 150,990 | `775683e35a63211e52ea7d168f2bfa13f3ee07cb88f51a27720615209428ce12` |
| runner | `sdk/xmnpu/tools/npu/src/xmnpu_kgraph_run.cpp` | 150,990 | `775683e35a63211e52ea7d168f2bfa13f3ee07cb88f51a27720615209428ce12` |

随后新增本报告 `notes/xmnpu-p4-sdk-sync-20261224.md` 并复制到
`sdk/xmnpu/notes/xmnpu-p4-sdk-sync-20261224.md`（终版 notes 193 篇；报告副本不计入上面的
copied 5）。`sdk/xmnpu/README.md`、`CHANGELOG.md` 与 `sdk/README.md` 的文档更新也不计入
copied；根 `README.md` 不在 SDK 同步范围。

## 3. R1c cache flush 最新口径

来源：`notes/xmnpu-p3-runner-r1.md` §4.16/§5、`notes/xmnpu-toolchain-status.md` §51、
`tools/npu/src/xmnpu_kgraph_run.cpp`、`tools/test_xmnpu_kgraph_runner_cli.py`（均已镜像同步）。

- 故障：barrier-only 二进制 `xmnpu_kgraph_run_r1c_barrier`（sha `d8d6f1ed…`）在 1080p
  62 段 / 185,541 节点上 13/14 正确（p13 错）；共享 alias 的中间 TMA 输出跨 tile 复用导致
  读到旧数据，仅 barrier（mode 0/1，重复 1/2 次）不够。
- 修复（生产 runner）：R1c `--reuse-subgraph` 每节点执行 `sub_add → barrier(mode 0) →
  cache_flush`，cache flush 调用模板为
  `midaSubgraphAddCacheFlushNode(&fh, sub, queue, &params)`，
  `l1c_mode=4, l2c_mode=2, cache_type=20, l1c_va=0, l1c_va_len=0, l1b/l2b_invalid=0`。
  新增 `--reuse-subgraph-no-cache-flush` 仅作 ablation/诊断；缺 flush 符号时 fail-closed；
  `R1P` 增 `cache_flushes_added=N`。
- 测试：`test_xmnpu_kgraph_runner_cli.py` 19/19（mock 校验 12 字段参数、计数与失败清理）；
  本报告编写时 root 与 SDK 副本各重跑一次，均 19/19 PASS（无设备）。
- 生产二进制：`artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_flush`
  （246,888 B，sha256 `e3fd69a295fd3315194f69e8f1bddc662297b0ce6265a2fedf0fdf21d904cefe`），
  **不随 SDK 同步**。
- 真机结果（lead，2026-12-24 02:03 单窗，evidence
  `artifacts/xmnpu/p3fusion/evidence/r1c_flush_1080p_20261224_020313/`）：1080p 62 段 /
  185,541 节点，14/14 输出 sha 逐位等于 R0 baseline（p13 `ebba8f15…`、fnv64
  `d9e5a5d1…`、tail zero），host_wall 44.425 s（单次测量）；smoke 64x40
  19 节点/19 barrier/19 flush PASS。evidence/二进制均不入 SDK。
- 口径：R1c 仍为显式 `--reuse-subgraph` opt-in，常驻默认推荐仍为 R2 `--reuse-stream`
  （R2M `--frames 3` 多帧仍 PASS）；旧无 barrier（1/14）与仅 barrier（13/14，sha
  `d8d6f1ed…`）版本勿用于共享 alias 全图。R1c 1500 节点链的 barrier 修复单窗仍为历史
  依据（§4.15），不能替代共享 alias 的 1080p 验证。

## 4. 校验记录

```bash
# 1) 根与 SDK 副本 SHA-256 对照（5 个目标路径；两个 runner 副本分别比较）
sha256sum tools/npu/src/xmnpu_kgraph_run.cpp \
  sdk/xmnpu/src/xmnpu_kgraph_run.cpp sdk/xmnpu/tools/npu/src/xmnpu_kgraph_run.cpp \
  tools/test_xmnpu_kgraph_runner_cli.py \
  sdk/xmnpu/tools/test_xmnpu_kgraph_runner_cli.py \
  notes/xmnpu-p3-runner-r1.md sdk/xmnpu/notes/xmnpu-p3-runner-r1.md \
  notes/xmnpu-toolchain-status.md sdk/xmnpu/notes/xmnpu-toolchain-status.md
# 结果：每对 sha256 相同（见上表）；root test 与 SDK notes 见对应文件。

# 2) 主机 mock 测试（无需设备/adb）
timeout 300 tools/mlvenv/bin/python tools/test_xmnpu_kgraph_runner_cli.py
# -> test_xmnpu_kgraph_runner_cli: 19/19 PASS（rc=0）

cd sdk/xmnpu
timeout 300 ../../tools/mlvenv/bin/python tools/test_xmnpu_kgraph_runner_cli.py
# -> test_xmnpu_kgraph_runner_cli: 19/19 PASS（rc=0）
```

- 同步时刻扫描：tools 206 / notes 192 / runner 2；same 395 + copied 5，`unstable=[]`。
- 写入本报告并复制后：自动同步范围终版 401 个目标路径（206 tools + 193 notes + 2 runner）
  SHA-256 与根工作区 0 mismatch；root/sdk notes 均 193 篇（含本报告）。
- SDK 测试后仅存在既有 `artifacts/densecvt/__pycache__`（2 个旧 pyc），无新增 `__pycache__`、
  无 `models/`、无新二进制或 evidence；`sdk/xmnpu/tools/npu/out/xmnpu_kgraph_run` 仍是旧快照，
  未用新二进制覆盖。
- 本轮未重跑完整 QA/compiler 回归：未改编译器、内核、guard 或运行时默认路径；改动仅为
  runner 源文件/测试/notes 的镜像和文档。runner 主机测试本身在 root 与 SDK 各通过一次。

## 5. 文档更新

- 根 `README.md`：P3 行与"部分达成/已知差距"中旧的"R1c 1080p 62 段全图未复验/默认 R2"改为
  cache flush 版 1080p 14/14 验证；明确 R1c 仍 opt-in、默认推荐 R2、旧仅 barrier/无 barrier
  版本勿用于共享 alias 全图；`notes/` 192→193；SDK 同步段加入 2026-12-24 补同步与
  `notes/xmnpu-p4-sdk-sync-20261224.md`。
- `sdk/README.md`：新增 2026-12-24 更新段（copied 5、206 tools/193 notes、R1c 14/14 与限制）；
  `xmnpu/` 目录行改为 2026-12-24 增量快照，§1–§51、五轮同步差异、两份 sync 报告。
- `sdk/xmnpu/README.md`：标题改为 2026-12-24 增量，顶部新增 2026-12-24 节（同步清单、
  sha256、计数、cache flush 结果、边界/未决）；2026-12-23 节标为历史并注明 R1c 1080p 已由
  12-24 修复验证。
- `sdk/xmnpu/CHANGELOG.md`：顶部新增 `2026-12-24 02:11:48 补同步` 条目（copied 5、计数、
  新二进制不随 SDK、真机结果、自检、限制）。
- 未修改根工具/测试源码、`notes/xmnpu-p3-runner-r1.md`、`notes/xmnpu-toolchain-status.md`
  内容，未 commit，未触设备/adb。

## 6. 仍有限制/未决

- R1c 仍为 opt-in，默认推荐 R2；R1c 多帧（`--frames N`）未真机验证；`--reuse-subgraph` 与
  `--batch`/`--iters` 的组合仍沿用既有约束。
- cache flush 语义依赖当前 xnrt/driver（`libxnumd`）的调用模板；换驱动/平台需重验。
- 1080p 单窗只说明正确性通过；R1c 相对 R2 的性能/多帧开销未做完整基准（host_wall 44.425 s
  是单次测量，含 setup/launch_sync）。
- 新二进制 `xmnpu_kgraph_run_r1c_flush` 与 evidence 只存在于根 `artifacts/`，SDK 中无法直接取得；
  SDK 安装包不包含 `models/`，相关模型库测试按环境条件跳过。
