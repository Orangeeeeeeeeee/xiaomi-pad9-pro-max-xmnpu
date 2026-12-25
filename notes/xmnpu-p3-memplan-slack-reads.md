# P3 内存规划：slack-read 证明（gather 输出 +4096 尾部）

## 1. 背景与目标

P3 `--memplan/--memplan-regions` 的写覆盖证明默认 fail-closed。gather 算子的输出缓冲由图编译器分配为
`payload + 4096`，读取器 TMA box 常覆盖 payload 之后的尾部字节；这些字节从未被 payload 写入，
导致 13 个 gather 输出缓冲无法证明并被钉在顶层。

本优化新增 **opt-in** 的 slack-read 证明：仅对满足严格前提的 gather 输出缓冲，把尾部读取视为非语义 slack，
从而允许其进入 arena 复用。默认行为不变。

## 2. 证明前提

全部条件必须同时满足（任一不满足即 fail-closed）：

1. buffer `kind` 属于 `REGION_ELIGIBLE_KINDS`，且不是 bad root。
2. 单 writer：`len(writers) == 1`，且 writer nid == buffer producer nid。
3. producer kernel 为 `gather*...TmaSt`。
4. 写入形成无 gap/overlap 异常的连续前缀 `[0, W)`。
5. `size - W == 4096`（恰好是 GC 的 +4096 安全尾；更多或更少都不放行）。
6. 读取区间裁剪到 `[0, W)`；完全落在尾部的读取被丢弃。

## 3. Opt-in 语义

- `plan_memory(..., slack_reads=False)` 默认值，输出与现有 memplan 完全一致。
- `compile_model(..., memplan_slack_reads=False)` 默认值。
- CLI：`--memplan-slack-reads`（隐含 memplan）。
- 不改变 plan 字节、节点顺序或 arena 几何；只放宽证明中的 read-coverage。

## 4. 证据

- mnist 本地 E2E：unproven 20 -> 7，新增 13 个 proven gather 缓冲。
- E2E：`status=pass`，`max_abs=0.005829215049743652`，`max_ulp=10`，`fail_count=0`，
  与 base/regions 的 `max_abs`/`max_ulp`/`fail_count` 一致。
- 单元测试：`tools/test_xmnpu_memplan.py` 39/39 通过，包括：
  - 默认 unproven、opt-in proven；
  - 尾部不足、非 gather producer、多 writer 仍 unproven；
  - 默认 vs opt-in 的 plan 差异仅体现在 qualifying buffer 的子缓冲复用。

## 5. 风险

- GC 的 +4096 假设若被改动，equality 条件必须同步收紧，否则可能误放行。
- 若 gather 输出尾部未来被解释为语义数据，放行会破坏正确性；因此仅对 gather 输出、单 writer 放行。
- 其他模型（mobilenetv2/densenet 等）的收益与 bitwise 尚未验证。
- 设备端 arena 复用后的输出 md5 尚未真机验证。

## 6. 用法与复现

```bash
tools/mlvenv/bin/python tools/xmnpu_compile.py ... --memplan --memplan-slack-reads
tools/mlvenv/bin/python tools/test_xmnpu_memplan.py
tools/mlvenv/bin/python -m py_compile tools/xmnpu_memplan.py tools/xmnpu_compile.py tools/test_xmnpu_memplan.py
git diff --check
```

## 7. 未验证项

- mobilenetv2 / densenet / 其他真实模型的 unproven 变化与 bitwise。
- 真机设备运行与输出 md5。
- 性能/内存改善量化。
