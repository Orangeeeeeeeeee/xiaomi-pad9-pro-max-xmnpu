# xmnpu Round 29 P3 simplify 相邻 Transpose 任意置换复合 SDK 同步（2026-12-25 01:43）

## 1. 范围与结论

- Round 29（lead 实现并验证；用户指示 iceman 免费模型不稳定、尽量不使用，本轮未依赖
  外部模型复核）：
  - **P3 simplify 相邻 Transpose 复合（仅主机/离线、opt-in）**：`_pass_simplify` 保留
    `Transpose(p)∘Transpose(p⁻¹)` 对消（rule `transpose(transpose_inv(x))`），新增
    任意相邻 Transpose 复合：当内层输出 y 不是图输出/图输入且无其它未删除节点消费时，
    将外层输入改为 x、perm 改为 `[p1[p2[i]] for i in range(rank)]` 并删除内层
    （rule `transpose(transpose_compose)`）；dtype/shape/metadata/perm 异常均保守跳过。
  - **测试**：`tools/test_xmnpu_passes.py` 的 `_eval_graph` 支持 Transpose；删除旧的
    “非逆 perm 不化简”负例，新增 `test_simplify_transpose_compose`（两连非逆、缺省
    reverse perm、三连链、内层共享消费者负例、内层图输出负例；正例比较随机 f16
    输出 bytes），测试 28→**29**。`--only simplify -v` 5/5；全量 passes 29/29。
  - **自检**：rank 3 与 rank 4 的全部置换对（6×6 + 24×24 = 612 组）穷举交叉验证：
    逆置换对消、非逆复合，输出 bytes/dtype/shape 一致，`verify_shapes`/`graph.verify`
    通过。外层 Transpose 输出直接是图输出时按通用保护不化简，属预期。
  - **未触设备/ADB、无新 ELF/plan、无 guard/preflight 规则或 waiver 变更、未做真机
    验证**；默认 `compile_model` 不启用 simplify，默认输出不变。

## 2. 同步文件（root → `sdk/xmnpu/`，逐字节一致）

| 文件 | 大小 (B) | sha256 | 状态 |
|---|---:|---|---|
| `tools/xmnpu_passes.py` | 124,068 | `57eb9d2b8dd9cc334bb3a81ad51f8a0d63226625f784ff533557e6cd8e7a2e71` | 更新（Transpose 复合规则） |
| `tools/test_xmnpu_passes.py` | 69,898 | `dafb56312560b641b885c038954bc7f9809ae65b51d09ccacc56e7015075ab85` | 更新（+ Transpose 复合/负例测试） |
| `notes/xmnpu-p3-simplify-compose.md` | 7,927 | `d4d17cff0337a6393c3ecb086af98f09ef3ddab75b3df094b9ce1f8186a55199` | 新增（实现/证据/限制/612 组自检） |
| `notes/xmnpu-toolchain-status.md` | 182,656 | `ccce1e91bfd6725b352b93bb1851d9fdd6f0e34f7079033721a5e22c63c98bb5` | 更新（§83；01:43 口径） |
| `notes/xmnpu-v1-acceptance.md` | 85,595 | `5f69e55354a8f0e2b3d97dfb075f9e40965d9321ba6d982609ebdf50c455047c` | 更新（01:43 口径） |

- 工具文件数不变（2 个更新）；新增 notes 1 篇（p3-simplify-compose）与本文同步记录
  1 篇；同步更新 2 篇 notes。`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md` 与
  `sdk/README.md` 同步更新；根 `README.md` 的 SDK 行同步更新。自动同步范围
  root/SDK SHA-256 一致。

## 3. 验证证据（全部主机/离线）

- 定向：`tools/test_xmnpu_passes.py --only simplify -v` **5/5**（0.01 s）。
- 提交前工作树全量（2026-12-25 01:40–01:43）：IR **35/35**（5.99 s）、
  lowering **138/138**、passes **29/29**（25.05 s）、compile **30/30**、
  guard **209/209**（7.804 s）、preflight **65/65**（2.959 s）、
  robustness **40/40**（`--no-write`）、QA **26/26**（36.4 s）。
- 612 组置换对穷举：rank 3/4 全排列，逆置换走对消（rule 命中 2 次，节点剩 Relu），
  非逆置换走复合（rule 命中 1 次，外层 Transpose 保留），输出 bytes 一致，所有
  `verify_shapes`/`graph.verify` 通过。
- **未做真机验证**；既有冻结件与 AB2b/loop8/S1f/S1e 状态、Gate M2/M3 口径不变。

## 4. SDK 文档与计数

- 同步并写入本文后，`sdk/xmnpu` 元数据：`tools/` 顶层 `.py` **247** 个；
  `notes/` **260** 篇 `.md`（notes/ 共 263 文件）；`sdk/xmnpu` 总文件
  **1,384**（旧 1,382 + 新增 1 篇 notes + 本文）；总字节
  **296486309 B**（统计包含 sdk/xmnpu 既有 ignored artifacts/out 目录，与上一轮
  “全 SDK”口径一致；root/SDK 自动同步工具/笔记逐文件 SHA-256 一致）。
- 注：本轮新增/修改的 notes 为 `xmnpu-p3-simplify-compose.md`、
  `xmnpu-toolchain-status.md`、`xmnpu-v1-acceptance.md`、
  `xmnpu-p3-sdk-sync-20261225-simplify-compose.md`。
- 计数不含根 `README.md`（仅同步更新其 SDK 行）与 `sdk/README.md`（在
  `sdk/xmnpu` 之外）。

## 5. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python
$PY tools/test_xmnpu_passes.py --only simplify -v
$PY tools/test_xmnpu_passes.py
$PY tools/test_xmnpu_ir.py
$PY tools/test_xmnpu_lowering.py
$PY tools/test_xmnpu_compile.py
$PY tools/test_xmnpu_guard.py
$PY tools/test_xmnpu_preflight.py
$PY tools/test_xmnpu_robustness.py --no-write
$PY artifacts/xmnpu/qa/run_local_tests.py
```

## 6. 未决/后续

- 本轮仅 P3 图优化主机语义；负轴 perm 仍按 ONNX 规范非法并跳过；复合后的单
  Transpose 仍受后端 lowering 支持的 perm 限制；共享内层输出和图输出受保护。
- `free-iceman` 按用户指示不再使用；后续免费模型分派遵守“最多 6 个子代理同时
  工作、每个账号最多 3 个”的约束。xmnpu v1.0 总计划
  `tree-0660ddd2eb4d0074` 其余未完成项继续推进。
