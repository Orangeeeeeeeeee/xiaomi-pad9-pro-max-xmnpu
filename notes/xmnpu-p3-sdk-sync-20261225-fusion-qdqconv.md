# Round 58 P3 QDQ/Conv 保守融合原型 SDK 同步记录（2026-12-25）

- 范围：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` → `sdk/xmnpu/` 的自动同步范围
  （顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`）。
- 目的：把 Round 58（`ice/integrate-fusion`，基线 `ab7000b`；按序 cherry-pick `free-beam/fusion-impl`
  的 `6e0b614`/`9cb5917`/`ae315f6`/`ebcba0e`）的 opt-in `qdq_conv` 融合原型、测试与笔记同步进 SDK 快照。
- 事实口径：`qdq_conv` 为 **opt-in** pass（不在 `DEFAULT_PASSES`，**默认关闭**）；仅匹配特定
  `QuantizeLinear->DequantizeLinear->Conv(f32)->QuantizeLinear->DequantizeLinear` 图且满足保守门控/误差界才改写为
  `QuantizeLinear->QLinearConv->DequantizeLinear`。per-channel 对称 int8 权重量化为**近似/非逐位**（误差界门控）。
  **仅主机/离线**；未触设备/ADB/NPU；不得写 device proven。未新增 ELF/plan；未改 guard/preflight/quantization policy/默认 pipeline。

## 1. 同步文件表（root → sdk/xmnpu，SHA-256 一致）

| 根文件 | 字节 | SHA-256（前 16 位） |
|---|---:|---|
| `tools/xmnpu_passes.py` | 138768 | `2176a7384dcd7f1d` |
| `tools/test_xmnpu_passes.py` | 82315 | `646265547b21b89d` |
| `notes/xmnpu-p3-fusion-survey.md` | 4654 | `0a21d43e0411f894` |
| `notes/xmnpu-p3-fusion-qdq.md` | 3536 | `1e68d66183e5351d` |
| `notes/xmnpu-toolchain-status.md`（追 §111） | 见文件 | 见 `sha256sum` |
| `notes/xmnpu-v1-acceptance.md`（Round 58 校准） | 见文件 | 见 `sha256sum` |
| `notes/xmnpu-p3-sdk-sync-20261225-fusion-qdqconv.md`（本记录） | — | — |

- 同步文件数：工具 2 个（修改）、notes 5 篇（新增 3、修改 2，含本记录）。
- 不在自动同步范围：`README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、`sdk/README.md` 为手工维护的交付说明，按本轮结果更新。
- 未同步：`artifacts/`、`models/`（除已跟踪基线外）、二进制、临时脚本/探针/复核报告（`/tmp`、`/vol1/.../.tmp_r58_ice`）。

## 2. 本轮同步计数

| 项 | 同步前（Round 57） | 终版 |
|---|---:|---:|
| `tools/` 顶层 `.py` 数 | 256 | 256 |
| `notes/` 中 `.md` 数 | 315 | 318 |
| `notes/` 中文件数 | 318 | 321 |
| `sdk/xmnpu/tools/` 中顶层 `.py` 数 | 256 | 256 |
| `sdk/xmnpu/notes/` 中 `.md` 数 | 315 | 318 |
| `sdk/xmnpu/notes/` 中文件数 | 318 | 321 |
| `sdk/xmnpu/` 总文件数（本 worktree 磁盘 rglob） | 717 | **720** |
| `sdk/xmnpu/` 总字节（本 worktree 磁盘 rglob） | 18,886,714 | **18,931,931** |
| `sdk/xmnpu/` 总文件数（Round56 主仓磁盘口径，含主仓未入库 sdk/xmnpu/artifacts） | 1,449（Round57 主仓磁盘实测） | **1,452（同口径计算：1,449+3）** |
| `sdk/xmnpu/` 总字节（同上口径） | 297,300,692（Round57 主仓磁盘实测） | **297,345,909（同口径计算：297,300,692 + worktree 新增 45,217 B）** |

说明：tools 数不变（2 个修改）；notes 新增 3 篇 .md（fusion survey、fusion qdq、本 sync note）；未新增二进制/模型资产。
本轮计数为 worktree 实测（`python3` rglob+`stat().st_size` 求和）；“主仓磁盘口径”行按与 Round56 相同方法给出：在主仓当前磁盘实测基数上加本轮 sdk worktree 新增文件/字节增量（不改动主仓未入库 artifacts）。Round57 主仓磁盘实测已更正为 1,449 / 297,300,692 B。

## 3. 验证证据（主机/离线，`TMPDIR=/vol1/1000/DeepSeek 工作区/小米Pad项目/.tmp_r58_ice`）

- **passes**：`test_xmnpu_passes.py` **35/35 PASS**（含新增 qdq_conv 6 用例）。
- **指定回归**：IR 36/36、lowering 291/291、compile 32/32、guard 209/209（`test_xmnpu_guard.py`）、preflight 65/65（`test_xmnpu_preflight.py`）、runner_preflight 14 PASS、QA 26/26。
- **int8 防回归**：`test_xmnpu_int8_qdq.py` 6/6、`test_xmnpu_int8_qadd.py` 6/6、`test_xmnpu_int8_qgap.py` 5/5、`test_xmnpu_int8_qmm.py` 5/5、`test_xmnpu_int8_graph_compile.py` 14/14、`test_xmnpu_int8_quant_dd.py` PASS。
- 日志：`/vol1/1000/DeepSeek 工作区/小米Pad项目/.tmp_r58_ice/regress_r58.log`（及 QA 终端输出）。
- 限制：仅主机/离线；未触设备/ADB/NPU；不得写 device proven。opt-in、默认关闭、仅特定图模式、近似/非逐位、误差界门控；未新增 ELF/plan；未改 guard/preflight/quantization policy/默认 pipeline。

## 4. 复现命令

```bash
cd "/tmp/free_eval/ice_integration_frontend"
export TMPDIR="/vol1/1000/DeepSeek 工作区/小米Pad项目/.tmp_r58_ice"; mkdir -p "$TMPDIR"
tools/mlvenv/bin/python tools/test_xmnpu_passes.py
tools/mlvenv/bin/python tools/test_xmnpu_ir.py
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
tools/mlvenv/bin/python tools/test_xmnpu_compile.py
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python tools/test_xmnpu_runner_preflight.py
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
tools/mlvenv/bin/python tools/test_xmnpu_int8_qdq.py
tools/mlvenv/bin/python tools/test_xmnpu_int8_qadd.py
tools/mlvenv/bin/python tools/test_xmnpu_int8_qgap.py
tools/mlvenv/bin/python tools/test_xmnpu_int8_qmm.py
tools/mlvenv/bin/python tools/test_xmnpu_int8_graph_compile.py
tools/mlvenv/bin/python tools/test_xmnpu_int8_quant_dd.py
```
