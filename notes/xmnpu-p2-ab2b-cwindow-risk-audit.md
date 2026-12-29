# P2-AB2b P0-B2' C 声明窗超窗风险审计（Q108）

> 主机只读审计；基线 `1614d4e`（含 Q107）；不触设备/不改代码/不 push；仅新增本笔记。

## 结论

P0-B2' 的 C 声明窗超窗风险为**中**：物理上安全（最坏写 0x5800/0x6000 < C 分配界 0x8000，不碰 B），但 dispatch=2 下声明窗超限幅度（0x1000–0x1800）远超 P0-B 已证的 0x800，且 G2（硬件窗 size 上限）未证、G3（dispatch×C box 写映射）未证。单窗可接受，但需 guard 静态断言最坏写末 ≤0x8000 并 fail-closed 标注超窗风险。

## 证据

- P0-B 实际写入：row1 位于 C 偏移 `[0x4800,0x5000)`（`notes/xmnpu-p2-ab2b-p0b-device-result.md` §4），超声明窗 `[0x4000,0x4800)` 达 0x800（一行）；rows2..7 零。设备 runner `RUNNER_RC=0`（无 fault/hang/timeout）；探针外层 rc=1 是 compare 阶段 FAIL（`classification=garbage_or_nan`），**非设备 rc**。
- P0-B 几何：dispatch=1（`notes/xmnpu-p2-ab2b-p0b-cbox2.md`），仅证 dispatch=1 下超窗 0x800 一次未 fault；**不能外推** dispatch=2 的 0x5800/0x6000。
- 窗口字无 size 字段：`0xD2001F0100004000` lo32=base 0x4000、hi32=tag（`tools/xmnpu_p2_tma_probe_p0b.py:82`、`tools/xmnpu_p2_tma_probe_w4b_lite.py:174`）；size 由 box P3[1] 派生。runner `build_tma_desc`（`tools/npu/src/xmnpu_kgraph_run.cpp:851-879`）无窗口 size 校验；`alloc_buffer`（`:495-543`）无写界检查；全文件无运行时 window/box size 断言。
- P0-B 硬件行为：ELF C 窗立即数保持 `[0x4000,0x4800)`（ELF 不变），但硬件写至 0x5000 → **硬件未按声明窗截断**；声明窗 0x800 疑为 plan 级注解，非硬件硬限。但 G2 未证，n=1。
- P0-B2' 分配：C `[0x4000,0x8000)`=16384B；最坏 rows0..2→0x5800、rows0..3→0x6000，均 <0x8000，不碰 B（0x8000）。分配充足，无 OOB。
- guard 现状：P0-B 合同 `tools/xmnpu_guard.py:12984-12987` 主动要求 box2 超声明窗（视为预期）；`:12976-12979` 仅检查单块 c_end 0x5000 ≤ B start 0x8000（**无 dispatch 乘子**）。W4b-lite 合同 `:14211-14219` 要求 C box1。**两合同均无"最坏 C 写末 ≤0x8000"断言**。

## 风险分级与条件

- 物理安全（分配界）：**低**——0x5800/0x6000 <0x8000，无 OOB、不碰 B。
- 声明窗超限：**中**——dispatch=2 超窗 0x1000–0x1800 未测；G2 硬件 size 上限未证；若硬件存在 0x5000<limit<0x5800 的截断/fault 限，可能 fault。
- 数据污染：**低**——spill 行本为 sentinel 0x55（undefined），可被 box2_spill 分类检出并 fail-closed。
- 综合：**中**，单窗可接受，条件：guard 静态断言最坏写末 ≤0x8000；fault/timeout 即 fail-closed FROZEN 不重试；结果标注"超声明窗为已知风险、G2 未证"；设备侧不预设写行、NaN/异常分类 fail-closed。

## guard/合同建议

- 新增静态检查：dispatch=2 + C box2 最坏写末（rows0..3 → 0x6000）≤ C 分配界 0x8000（B 窗 start），fail-closed。
- 显式风险标注：声明窗 `[0x4000,0x4800)` 被 box2/dispatch2 超限为 KNOWN RISK（非硬 fail，因 P0-B 证 0x5000 无 fault），但记录 G2 未证。
- 几何选择：dispatch=1+C box2 风险更低（P0-B 已证 0x5000 无 fault），但不测 G3；dispatch=2 测 G3 但 0x5800/0x6000 未测。若目标是 G3，保留 dispatch=2 + 上述 guard；若保守，先 dispatch=1。
- 最小追加字段：meta 增 `C_worst_write_end`（=0x6000）与 `C_alloc_end`（=0x8000）断言；result 增 `declared_window_overrun_bytes`（=0x1800）记录。

## 不能声称项

- 不能声称"超声明窗 0x800 一次未 fault"可外推至 0x5800/0x6000（仅 n=1、dispatch=1、B8/K=8 几何）；不能声称声明窗 0x800 被硬件用于截断/检查（P0-B 反证硬件未截断，但 G2 未证硬件是否存在更大 size 限）。
- 不能声称 dispatch=2×C box2 写映射（G3）已证；不能声称 P0-B 的 rc=1 是设备 fault（设备 rc=0，rc=1 是探针 compare 阶段 FAIL）。