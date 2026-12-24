# xmnpu Round 28 P1 Max/Min 变参（n>=2）主机支持 SDK 同步（2026-12-25 01:20）

## 1. 范围与结论

- Round 28（lead 实现；免费模型 `free-iceman`、`free-beam` 只读复核）：
  - **P1 `Max/Min` 支持 n>=2 输入（仅主机/离线）**：ONNX 前端新增
    `_variadic_minmax_ctx`，检查所有输入 dtype 一致、逐级 NumPy 广播、全常量按输入
    顺序折叠，n<2 仍 `E_GRAPH`；图级 lowering 按输入顺序左折叠为二元 tile 链
    （legacy/TileIR 均可，`tile_ops` 按步递增，2 输入保持原行为）；`verify_shapes`
    校验全部输入的 dtype/广播；P3 二元常量 folder 跳过 n 元 `Max/Min`，避免只算
    前两个输入而丢输入。新增 IR/lowering/passes 测试；**未触设备/ADB、无新 ELF/plan、
    无 guard/preflight 规则或 waiver 变更、未做真机验证**。
  - **独立复核与模型评估**：`free-iceman` 复核 P3 simplify 规则 27/27，
    `free-beam` 复核 P1 逐点 lowering 135/135；两者均未发现新的错改 bug，
    所指出的 ±0 tie-break、Neg padding、负轴 perm、bf16 未化简等均为既有已记录边界；
    评估见 `notes/xmnpu-free-model-eval-20261225.md`。

## 2. 同步文件（root → `sdk/xmnpu/`，逐字节一致）

| 文件 | 大小 (B) | sha256 | 状态 |
|---|---:|---|---|
| `tools/xmnpu_onnx_importer.py` | 227,757 | `f9152c9b41aafe0ed234caa1010c57db388a7e3c468c7c2e07a2dfef79f4ddb4` | 更新（+49/-? n 元 Max/Min 导入） |
| `tools/xmnpu_lowering.py` | 226,389 | `91eeba00639381370d9b6ababb6335284c0a324e674dc8e7ff039c52a278d0aa` | 更新（左折叠二元 tile 链） |
| `tools/xmnpu_passes.py` | 122,774 | `753bfd0605b0c204c096c571ca54a9bbbb7c2866c8b5e463e952f1f1e6ae1834` | 更新（verify_shapes 全输入、n 元 fold 守卫） |
| `tools/test_xmnpu_ir.py` | 147,335 | `b8a6f7a75489a17a8d7b8acdbb5a07ab89eaf8251de65df433451ba428d30d61` | 更新（+67 行，test_import_variadic_max_min） |
| `tools/test_xmnpu_lowering.py` | 68,517 | `570105bfa8c0c353df6ac85bc2e89ec346c20e492175cf73abb6f78602d2b86d` | 更新（+41 行，3 个变参数值/路径断言） |
| `tools/test_xmnpu_passes.py` | 65,061 | `deebe10175283bb44f1a83ab7ed98956530c5196e81553747befd60b9e860bd7` | 更新（+35 行，verify/fold 测试） |
| `notes/xmnpu-p1-variadic.md` | 8,265 | `3863c0cb18ca3708ed6d059da186c12b0093ad70fdcee9ed2534aac39c92c7d8` | 新增（实现/证据/限制） |
| `notes/xmnpu-free-model-eval-20261225.md` | 5,986 | `ebd23f66071391e2e7ba6266186ec2e553725cd32ecae9dcec02df889cb50f7c` | 新增（免费模型实测评估） |
| `notes/xmnpu-toolchain-status.md` | 179,879 | `ddb2d4a47b8747826321ff15d8e71dcefb50b41bce09e5e6f745b54e1e868dde` | 更新（§82；01:20 口径） |
| `notes/xmnpu-v1-acceptance.md` | 84,574 | `b632b627903719514aff28810629d467435da95b1888e5a192c99a3e402a965b` | 更新（01:20 口径） |

- 工具文件数不变（6 个更新）；新增 notes 2 篇（p1-variadic、free-model-eval）
  与本文同步记录 1 篇；同步更新 2 篇 notes。`sdk/xmnpu/README.md` 与
  `CHANGELOG.md` 同步更新为最新快照；根 `README.md` 的 SDK 行同步更新；
  `sdk/README.md` 加本同步条目。`tools/`、`notes/` 与根一致的
  `sdk/xmnpu` 自动同步范围保持 root/SDK SHA-256 一致。

## 3. 验证证据（全部主机/离线）

- 合并后主仓全量（2026-12-25 01:15–01:17）：`tools/test_xmnpu_ir.py` **35/35**
  （5.92 s）、`tools/test_xmnpu_lowering.py` **138/138**、
  `tools/test_xmnpu_passes.py` **28/28**（24.34 s）、
  `tools/test_xmnpu_compile.py` **30/30**、`tools/test_xmnpu_guard.py` **209/209**、
  `tools/test_xmnpu_preflight.py` **65/65**（2.94 s）、
  `tools/test_xmnpu_robustness.py` **40/40**、
  `artifacts/xmnpu/qa/run_local_tests.py` **26/26**（34.6 s）。
- 免费模型只读复核（在 Round 27 根仓基线）：`free-iceman` 27/27，
  `free-beam` 135/135；两者未改仓库；lead 对关键探针和既有测试逐项对照核验。
- **未做真机验证**；无新 guard 规则/ELF/plan/waiver；所有既有冻结件与
  AB2b/loop8/S1f/S1e 状态不变。

## 4. SDK 文档与计数

- 同步并写入本文后，`sdk/xmnpu` 元数据：`tools/` 顶层 `.py` **247** 个；
  `notes/` **258** 篇 `.md`（notes/ 共 261 文件）；`sdk/xmnpu` 总文件
  **1,382**（旧 1,379 + 新增 2 篇 notes + 本文）；总字节
  **296459929 B**（统计包含 sdk/xmnpu 既有 ignored artifacts/out 目录，与上一轮
  “全 SDK”口径一致；root/SDK 自动同步工具/笔记逐文件 SHA-256 一致）。
- 注：本轮新增/修改的 notes 为 `xmnpu-p1-variadic.md`、
  `xmnpu-free-model-eval-20261225.md`、`xmnpu-toolchain-status.md`、
  `xmnpu-v1-acceptance.md`、`xmnpu-p1-sdk-sync-20261225-variadic.md`。
- 计数不含根 `README.md`（仅同步更新其 SDK 行）、`sdk/README.md`（在
  `sdk/xmnpu` 之外）与 `sdk/README.md` 的说明。

## 5. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python
$PY tools/test_xmnpu_ir.py --only variadic
$PY tools/test_xmnpu_lowering.py --only variadic
$PY tools/test_xmnpu_passes.py --only variadic
$PY tools/test_xmnpu_ir.py
$PY tools/test_xmnpu_lowering.py
$PY tools/test_xmnpu_passes.py
$PY tools/test_xmnpu_compile.py
$PY tools/test_xmnpu_guard.py
$PY tools/test_xmnpu_preflight.py
$PY tools/test_xmnpu_robustness.py --no-write
$PY artifacts/xmnpu/qa/run_local_tests.py
```

## 6. 未决/后续

- 变参 `Max/Min` 仅主机/离线：未上真机；非常量跨形广播仍按既有 lowering 限制拒绝；
  P3 不做 n 元常量折叠（全常量由前端折叠）；simplify 幂等仍仅二元。
- 免费模型评估样本有限（每模型初测 + 一项只读验证任务）；`free-beam` 对已记录
  边界的“新 bug”措辞需要在后续任务中通过提供已知边界清单避免重复告警。
- 用户 m17576 的 xmnpu v1.0 后续计划与免费模型并行分工继续推进；总计划树
  `tree-0660ddd2eb4d0074` 其余 22 项未完成条目见根 `README.md`。
