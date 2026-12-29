# P2-AB2b P0-B2' 单窗 `box2_spill` 结果离线分析

## 结论摘要
- 单窗一次（attempts=1,retry=false），runner rc=0，健康/boot_id/runner SHA 正常；分类 `box2_spill`、ok=false、match=false、failed_at=compare；`cbox2_proven=false`、`production_ready=false`。
- rows0..1 与 H1 expected 4096B 逐字节一致（sha `a3521e7e…`）；row2 为垃圾（lane0=-8.65e7，lane1=-0.177，NaN@lane117 位模式 `0x7f95b39a`）；rows3..7 全 0x55 sentinel。
- C box2 仅被"观察到额外写"（box2_spill），不能证 C box2 正确/生产就绪；rows0..1 H1 仍成立，ELF/C_SETUP 路径未破坏；row2 额外写入为未初始化垃圾，非正常计算。

## 证据核验
- `result.json`/`FROZEN.json`/`runner.txt`/`health_before|after.json` sha 均与 `sha256sums.txt` 一致；`out.bin` sha `f943bff0…`；runner rc=0、elapsed 0.12s、lock acquired；boot_id 未变；cleanup ok。
- pins：ELF `9bda4e7d…`、plan `fc939bff…`、input `ed132985…`、expected `a3521e7e…`、meta `f79096e7…`；guard strict PASS waived=12。
- `out.bin` 16384B：row0 sha `c208…`、row1 `e2e9…`、row2 `df89…`、rows3..7 `9226…`（全 0x55）；`out[0:4096]` 与 expected 逐字节相等。
- runner `changed_vs_0x55=6122` = (2048-8)+(2048-8)+(2048-6)；row2 仅 6 字节为 0x55，散落在 6 个不同 lane（7/39/239/301/445/500），各 lane 其余 3 字节已写；计数与随机垃圾一致，不支持"连续尾部未写"。

## row2 模式/解释
- row2 全 512 lane 非零，NaN 1 个（lane117，字节 `9a b3 95 7f` → `0x7f95b39a`，exp=255/mant≠0，为 signaling NaN），Inf=0；其余 lane 为无结构大/小浮点（-8.65e7、-0.177、3e26 等），fp16 拆分也无清晰语义。
- NaN 位模式非 canonical `0x7fc00000`，更像未初始化寄存器/内存垃圾，而非 0/0 或 ∞-∞ 计算结果。
- rows3..7 全 0x55 sentinel 未触碰：说明额外写仅达 row2，未继续漫延；C TMA box=2+dispatch=2 在硬件上多写了 1 行（row2）垃圾，但未写 rows3..7。
- 与 P0-B（B8 ELF）不同：本窗 ELF 为 W4b-lite K=2，rows0..1 精确；row2 垃圾无法匹配任何 row 假设（`row_hypotheses=[]`）。

## C_SETUP/f10 约束
- ELF 仍含 f10=`0x1006`（stock 3-desc C_SETUP，偏移 520/1232），C window 立即数 `[0x4000,0x4800)` 未改；C box=2 仅 plan 级 TMA 几何（p1/p3[1]=2），内核 C_SETUP 未支持 box>1。
- plan-only box2 不能被 C_SETUP 证：硬件是否按 plan box 写、写几行、写入内容均未由 C_SETUP/f10 保证；本窗仅证"多写了 row2 垃圾"。
- 几何安全：C 分配 `[0x4000,0x8000)`，最坏写至 `0x6000` < 分配末，不越 C 分配、不与 B `[0x8000,0xC000)` 重叠；但声明窗 `[0x4000,0x4800)` 被超出，窗口 size 上限未证。

## 下一步/风险
- 不重试同窗；`FROZEN.json` 保留为失败证据。
- 离线优先：(1) 补 `box2_spill` 单测（rows0..1=H1 + row2 spill→box2_spill；优先级/NaN 子支）；(2) 离线解码 C_SETUP/f10 位域（bits3:1=3 为 3-desc 模式）与 ELF 偏移 520/1232，确认是否支持 box>1；(3) 仅在解码支持 box>1 后提出 C_SETUP/f10 安全可判别实验，且需新 ELF/guard 登记与 lead 批准、单窗持锁 timeout。
- ledger/设计笔记更新建议设备窗后统一修（文案+pin+重 emit），本任务不改其他文件。
- 不得用 `no_extra_write` 作 C box2 已证；不得声称 C box2 正确/生产就绪。