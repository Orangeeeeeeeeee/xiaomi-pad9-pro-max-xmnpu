# xmnpu Round 30 P1 Transpose 通道轴保持 rank-4 置换 SDK 同步（2026-12-25 02:25）

## 1. 范围与结论

- Round 30（lead 实现；free-beam 只读复核，Timeline task `p1-transpose-review`）：
  - **P1 Transpose 通道轴保持 rank-4 主机 lowering（仅主机/离线）**：`_lower_transpose`
    对非 NHWC NCHW rank-4 ready 输入、`perm[1]==1` 的 6 个置换，复用
    `xmnpu_layout_ops.transpose` 物化 NHWC 输出（C/Cp 与 logical shape 元数据保持）；
    identity、NHWC 视图、pixel-shuffle、rank-5 channel shuffle 路径不变。
  - **复核修复**：在调用 `xmnpu_layout_ops.transpose` 前对单节点 dry-run
    `LO.expand_ir`，把 `SystemExit`（`MAX_DIM=65535` / `MAX_TRANSPOSE_NODES=4096` 等
    展开失败）转为 lowering 的 `E_LOWERING`；`xmnpu_layout_ops.transpose` 与
    `expand_ir` 任一不可用也被结构化拒绝。
  - **测试**：`tools/test_xmnpu_lowering.py` 新增 H/W 交换、N/H/W 环换两例，
    C=5 非 16 倍数例，LO 不可用/展开上限两个负例；旧负例 `[0,1,3,2]` 改为
    `[0,2,1,3]`（保留拒绝意图）；测试 138→**148/148**。额外 6 个 `p[1]==1`
    置换自检 6/6。
  - **free-beam 复核**：复核时点 144/144；独立探针覆盖全部 6 个 `p[1]==1` 置换、
    C=5（误差 0.000854）均正确；2 个 Medium 发现（`SystemExit` 未结构化、缺上限
    预校验）已修复并补测，无 q 映射/基础输出 bug 发现。按用户指示未使用 iceman。
  - **未触设备/ADB、无新 ELF/plan、无 guard/preflight 规则或 waiver 变更、未做真机验证**。

## 2. 同步文件（root → `sdk/xmnpu/`，逐字节一致）

| 文件 | 大小 (B) | sha256 | 状态 |
|---|---:|---|---|
| `tools/xmnpu_lowering.py` | 230,635 | `fb24c6b7ab0b0d50050804187359200eec0c294f1acde92ed204ea366fc1314e` | 更新（Transpose + dry-run 预检） |
| `tools/test_xmnpu_lowering.py` | 72,658 | `fccbdeb780e9a3e549e7fde7e522329b38cadc54b2742ac7697bc45d02071b29` | 更新（+4 check，共 148） |
| `notes/xmnpu-p1-transpose-chfixed.md` | 8,191 | `1a8d5b99c93d7b546560bfcd538f94bb4bf59ca974d32acba17c8d2773d02091` | 新增（实现/复核/回归/限制） |
| `notes/xmnpu-toolchain-status.md` | 186,404 | `0b36dcfd9ce0f68d7887a2763bb878992654ece5e2400c4f622e3e48715cec15` | 更新（§84，含复核修复） |
| `notes/xmnpu-v1-acceptance.md` | 86,896 | `a5ed73578522aa4de8c572273bdbddab7a82c6aa85bd785eaa09fc3f347d9d55` | 更新（Round 30 口径） |

- 工具文件数不变（2 个更新）；新增 notes 1 篇（p1-transpose-chfixed）与本文同步记录
  1 篇；同步更新 2 篇 notes。`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md` 与
  `sdk/README.md` 同步更新；根 `README.md` 的 SDK 行同步更新。自动同步范围
  root/SDK SHA-256 一致。

## 3. 验证证据（全部主机/离线）

- `PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_lowering.py`
  → **148 passed, 0 failed**（修复后；复核时点 144/144）。
- 全量主机回归（修复后，2026-12-25 02:20–02:22，日志 `/tmp/round30_regress2.log`）：
  IR **35/35**（5.88 s）、lowering **148/148**、passes **29/29**（24.01 s）、
  compile **30/30**、guard **209/209**（7.800 s）、preflight **65/65**（2.956 s）、
  robustness **40/40**（`--no-write`）、QA **26/26**（34.6 s）。
- 6 个 `p[1]==1` 置换全量自检 6/6（误差 0）；free-beam 独立探针 C=5 非 16 倍数
  误差 0.000854，输出/内部消费/io_layout/拒绝路径/负例改动均核查通过。
- **未做真机验证**；既有冻结件与 AB2b/loop8/S1f/S1e 状态、Gate M2/M3 口径不变。

## 4. SDK 文档与计数

- 同步并写入本文后，`sdk/xmnpu` 元数据：`tools/` 顶层 `.py` **247** 个；
  `notes/` 顶层 `.md` **262** 篇（notes/ 共 265 文件）；`sdk/xmnpu` 总文件
  **1,386**（旧 1,384 + 新增 2 篇 notes）；总字节 **296516487 B**
  （全部常规文件字节求和，与上一轮同口径，包含既有 ignored artifacts/out 目录；
  root/SDK 自动同步 5 个共享文件逐文件 SHA-256 一致）。
- 本轮新增/修改的 notes 为 `xmnpu-p1-transpose-chfixed.md`、
  `xmnpu-toolchain-status.md`、`xmnpu-v1-acceptance.md`、
  `xmnpu-p1-sdk-sync-20261225-transpose-chfixed.md`。
- 计数不含根 `README.md`（仅同步更新其 SDK 行）与 `sdk/README.md`（在
  `sdk/xmnpu` 之外）。

## 5. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_lowering.py
$PY tools/test_xmnpu_ir.py
$PY tools/test_xmnpu_passes.py
$PY tools/test_xmnpu_compile.py
$PY tools/test_xmnpu_guard.py
$PY tools/test_xmnpu_preflight.py
$PY tools/test_xmnpu_robustness.py --no-write
$PY artifacts/xmnpu/qa/run_local_tests.py
```

## 6. 未决/后续

- 仅 f16、rank-4 非 NHWC、`perm[1]==1`；其他置换、NHWC 输入、rank2/3 与其他
  dtype 仍未支持；通用转置为物化 copy，dry-run 通过后仍受既有布局展开实现约束。
- 复制完整 Cp padding 通道，正确性依赖下游只读取逻辑 C 通道；Low 复核建议
  （更多 consumer、NHWC 显式拒绝测试等）留待后续扩展。
- `free-iceman` 按用户指示不再使用；后续免费模型分派遵守“最多 6 个子代理同时
  工作、每个账号最多 3 个”。xmnpu v1.0 总计划 `tree-0660ddd2eb4d0074` 其余
  未完成项继续推进。
