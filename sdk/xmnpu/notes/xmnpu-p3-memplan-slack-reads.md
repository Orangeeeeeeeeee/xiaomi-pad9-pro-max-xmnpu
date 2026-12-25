# P3 内存规划：slack-read 证明（gather 输出 +4096 尾部）

## 1. 背景与目标

P3 `--memplan/--memplan-regions` 的写覆盖证明默认 fail-closed。gather 算子的输出缓冲由图编译器分配为
`payload + 4096`，读取器 TMA box 常覆盖 payload 之后的尾部字节；这些字节从未被 payload 写入，
导致 gather 输出缓冲无法证明并被钉在顶层。

本优化新增 **opt-in** 的 slack-read 证明：仅对满足严格前提的 gather 输出缓冲，把尾部读取视为非语义 slack，
从而允许其进入 arena 复用。默认行为不变。

## 2. 证明前提（全部必须同时满足）

1. buffer `kind` 属于 `REGION_ELIGIBLE_KINDS`，且不是 bad root。
2. 单 writer：`len(writers) == 1`，且该 writer 区间必须为单个 `[0, W)`（`off == 0`）。
3. writer nid == buffer producer nid。
4. producer kernel 为 `gather*...TmaSt`。
5. 写入形成连续前缀 `[0, W)`（M2 已移除 overlap/gap 掩盖）。
6. `size - W == 4096`（恰好是 GC 的 +4096 安全尾；更多或更少都不放行）。
7. 所有读取该 buffer 的节点几何必须 known；任一 unknown/full-view reader 都会禁用 slack（M1）。
8. 读取区间裁剪到 `[0, W)`；完全落在尾部的读取被丢弃。

## 3. M1 soundness 修复

- 旧实现会把 unknown kernel 产生的 full-view 读取裁剪后误判为 slack。
- 现在仅当该 buffer 的所有 read entries 都来自 known geometry（`geos[i]["known"]`）时才放行。
- `__bad_range__`、self read-write、unknown reader、full-view reader、多 writer 都保持 unproven。

## 4. Opt-in 语义与开关

- `plan_memory(..., slack_reads=False)` 默认值，输出与现有 memplan 完全一致。
- `compile_model(..., memplan_slack_reads=False)` 默认值。
- CLI：
  - `xmnpu_compile.py`: `--memplan-slack-reads`（隐含 memplan）
  - `xmnpu_memplan.py`: `--memplan-slack-reads`
- 不改变 plan 字节、节点顺序或 arena 几何；只放宽证明中的 read-coverage。

## 5. 证据

### mnist

- 本地 E2E：unproven 20 -> 7，新增 13 个 proven gather 缓冲。
- E2E：`status=pass`，`max_abs=0.005829215049743652`，`max_ulp=10`，`fail_count=0`，
  与 base/regions 的 `max_abs`/`max_ulp`/`fail_count` 一致。

### mobilenetv2

- memplan：unproven 144 -> 95（`no_writer` 13 不变，`region_uncovered` 131 -> 82）；
  proven 2176 -> 2225。
- 本地 E2E：`status=pass`，`max_abs=0.04232311248779297`，`max_ulp=14718.0`，`fail_count=0`，
  与 regions baseline 一致。

### 测试

- `tools/test_xmnpu_memplan.py` 40/40 PASS。
- 新增覆盖：gather 默认 unproven / opt-in proven；尾部不足；非 gather；多 writer；
  unknown/full-view reader；self read-write；默认 vs opt-in；compile/CLI 开关与 stats 暴露。

## 6. 风险与限制

- GC 的 +4096 假设若被改动，equality 条件必须同步收紧，否则可能误放行。
- 若 gather 输出尾部未来被解释为语义数据，放行会破坏正确性；因此仅对 gather 输出、单 writer 放行。
- 仅主机本地验证；设备 md5/性能仍待真机。
- 其他模型收益尚未系统量化。

## 7. 集成时需要同步的文件（当前分支内不处理 SDK）

- `tools/xmnpu_memplan.py`
- `tools/xmnpu_compile.py`
- `tools/test_xmnpu_memplan.py`
- `notes/xmnpu-p3-memplan-slack-reads.md`
- `notes/xmnpu-toolchain-status.md`（状态更新）
- `sdk/xmnpu/`（如交付内含 memplan/compile 工具快照）

## 8. 用法与复现

```bash
tools/mlvenv/bin/python tools/xmnpu_compile.py ... --memplan --memplan-slack-reads
tools/mlvenv/bin/python tools/xmnpu_memplan.py ... --memplan-slack-reads
tools/mlvenv/bin/python tools/test_xmnpu_memplan.py
tools/mlvenv/bin/python -m py_compile tools/xmnpu_memplan.py tools/xmnpu_compile.py tools/test_xmnpu_memplan.py
git diff --check
```
