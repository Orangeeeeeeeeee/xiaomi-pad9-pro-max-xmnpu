# Round 53 P1 int8 per-tensor QDQ 严格 DD 生产切换同步记录（2026-12-25）

- 范围：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` → `sdk/xmnpu/` 的自动同步范围
  （顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`）。
- 目的：把 Round 53（集成 `free-beam/int8-quantdd-prod`，commits `e8bad25` + `aa8bebb`）的 int8 生产切换、
  测试与文档同步进 SDK 快照。**仅主机/离线**；未触设备/ADB/NPU；无新 ELF/内核字节；仅注册已有
  `int8_quant_dd.elf` alias 与 SHA；未使用 iceman。
- 结论：所有共享文件 root/SDK SHA-256 一致；终版计数见 §2（合并后校验）。

## 1. 同步文件表（root → sdk/xmnpu，SHA-256 一致）

| 根文件 | 字节 | SHA-256（前 16 位） |
|---|---:|---|
| `tools/xmnpu_onnx_int8.py`（quant 默认切严格 DD） | 58470 | `34c81de016b6ffea` |
| `tools/xmnpu_graph_compiler.py`（新增 `quant_dd_u8` 分支） | 95389 | `6e602d17698cf3fe` |
| `tools/xmnpu_int8_quant_dd.py`（make_gc_node / inv2 边界） | 18975 | `d4a892c8bb39cd6c` |
| `tools/xmnpu_guard.py`（注册 alias+SHA） | 636819 | `2da0dcc8a2f7180b` |
| `tools/xmnpu_kgraph_bundle.py`（注册 alias+SHA） | 32592 | `ecad6b6b7706c4fe` |
| `tools/xmnpu_e2e_model.py`（int8 相关改动） | 177778 | `da3fa27dd77a701b` |
| `tools/test_xmnpu_int8_quant_dd.py`（half-provided 等） | 6212 | `f7a92a4d71a1aa23` |
| `tools/test_xmnpu_int8_graph_compile.py`（14 tests） | 37437 | `eb05bbade5ca1343` |
| `notes/xmnpu-p1-int8-quantdd-prod.md`（测试计数 13→14） | 2960 | `272c0eb95e973075` |
| `notes/xmnpu-toolchain-status.md`（追 §106） | 258202 | `a9ccbf4c197fb76a` |
| `notes/xmnpu-v1-acceptance.md`（Round 53 校准） | 107685 | `83b7873a3a5e7017` |
| `notes/xmnpu-p1-sdk-sync-20261225-int8-quantdd.md`（本同步记录） | — | — |

- 同步文件数：工具 8 个（修改）、notes 4 篇（新增 1、修改 3）。
- 不在自动同步范围：`README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、
  `sdk/README.md` 为手工维护的交付说明，按本轮结果更新。
- 未同步：`artifacts/`、`models/`、二进制、临时脚本/探针/复核报告（`/tmp/free_eval/`）。

## 2. 本轮同步计数

| 项 | 同步前 | 终版 |
|---|---:|---:|
| `sdk/xmnpu/tools/` 中 top-level `.py` 数 | 249 | 249 |
| `sdk/xmnpu/notes/` 中 `.md` 数 | 304 | 305 |
| `sdk/xmnpu/notes/` 中文件数 | 307 | 308 |
| `sdk/xmnpu/` 总文件数 | 1431 | **1433** |
| `sdk/xmnpu/` 总字节（文件大小求和） | 297100644 | 以合并后最终求和为准 |

说明：tools 数不变；notes 新增主笔记与同步记录两篇 .md；未新增二进制/模型资产；`build_slice` 仍走近似 `quant.elf`。

## 3. 验证证据

- **实现**：`lower_native_qdq` quant 默认切严格 DD；保留近似路径开关；`make_gc_node` 半提供修正；
  `inv2` 对 `scale=0/inf/nan` IEEE 边界不抛异常。
- **测试**：`tools/test_xmnpu_int8_quant_dd.py` PASS（ELF SHA、recipe/sim/gold 逐位、19 个真实节点
  1,120,576 元素 0 mismatch、反例、压力测试、half-provided）；
  `tools/test_xmnpu_int8_qdq.py` 6/6；`tools/test_xmnpu_int8_graph_compile.py` 14/14；
  guard 209/209；preflight 65/65。
- **全量主机回归** `/tmp/free_eval/integration_int8/regress.log`（`OVERALL_RC=0`）：IR 35/35（5.94s）、
  lowering 291/291、passes 29/29（24.79s）、compile 32/32、guard 209/209、preflight 65/65（3.177s）、
  robustness 40/40、staticn 105/0、QA 26/26（38.0s，exit 0）；int8_quant_dd / int8_qdq / int8_graph_compile 全绿。
- **lead 核对**：free-beam 只读复核 PASS（未使用 iceman）；未修改仓库、未触设备/ADB/NPU。
- **限制**：仅主机/离线；未触设备/ADB/NPU；不得声称 device proven。`build_slice` 仍走近似 `quant.elf`；
  i8/f16 仍走原路径；scale=0 等退化输入不保证 gold 语义。未新增 ELF/内核字节。
- 同步校验（复制后）：`sha256sum` 逐文件比较 root 与 `sdk/xmnpu` 的共享文件一致；`git status` 只包含
  本轮新增/修改文件。

## 4. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_int8_quant_dd.py
tools/mlvenv/bin/python tools/test_xmnpu_int8_qdq.py
tools/mlvenv/bin/python tools/test_xmnpu_int8_graph_compile.py
sha256sum tools/xmnpu_onnx_int8.py tools/xmnpu_graph_compiler.py tools/xmnpu_int8_quant_dd.py \
  tools/xmnpu_guard.py tools/xmnpu_kgraph_bundle.py tools/xmnpu_e2e_model.py \
  tools/test_xmnpu_int8_quant_dd.py tools/test_xmnpu_int8_graph_compile.py \
  notes/xmnpu-p1-int8-quantdd-prod.md notes/xmnpu-toolchain-status.md \
  notes/xmnpu-v1-acceptance.md notes/xmnpu-p1-sdk-sync-20261225-int8-quantdd.md
```
