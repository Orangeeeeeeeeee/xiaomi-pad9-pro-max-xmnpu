# P2-AB2b C_SETUP/f10 位域与 C box2 行语义深挖（本地 Qwen，主机只读/离线）

> 2026-12-29；树 `.worktrees/qwen_csetup_f10_decode` 分支 `qwen/p2-csetup-f10-decode` 基线 `af550b1`。仅新增本笔记；不触设备/adb/NPU、不改代码/工具/guard/plan/阈值/现有文档/SDK、不 push。证据级 verified(L2 静态直证)/suggested(推断)/unproven(未证)。

## 结论
1. **f10 位域分解已核实（L2 算术）**，但「bits3:1=C_SETUP 模式 3=3-desc/6=2-desc」仍 **suggested**（Q90 §4 降级、Q104 §4），非已证。f10 在 libxnnl/libxnumd `.text` **无数据消费点**（Q104 §2，仅 .rodata/内核模板常量）→ 不能断言 f10 值「决定」setup registry 模式 3 vs 6；它只是模板字。
2. **任务前提校正（重要）**：ELF 偏移 **520 ≠ C_SETUP f10**。偏移 520=kernel 词17=`0xd001af2300001006`（前缀区 0xd001?f23 config 字，低 32 位恰为 0x1006 属巧合，词型/高 32 位均异）；真正 C_SETUP f10 在偏移 **1232=kernel 词106=`0xf100000000001006`**（C_SETUP 末词，前一词 105=winC `0xd2001f0100004000`）。词17 字段含义未解（unproven）。
3. **C_SETUP 源字段三探针完全一致**：W4b-lite/P0-D-safe/P0-B2' 共用 ELF `9bda4e7d3d0dddd2`，C_f10(词106)/C_window(词105) 字节相同，meta 标 `C_f10_unchanged_in_kernel=True`。P0-B2' 的 C box2 仅 **plan 级**（P3[1]=2），ELF/C_SETUP/窗口未改。
4. **无 C box>1 权威模板/可配置 C_SETUP**：全仓探针 ELF 仅两种 C f10——`0x1006`(3-desc，f00 0x10/0x1b010) 与 `0x100c`(2-desc unary，f00 0x1700c/窗 0x10000)。2-desc unary C_SETUP=24 词且 21/21 前置词与 3-desc 全不同，不可搬（Q103）。**无任何 ELF/模板显示 C_SETUP 可配置为 2 行或不同 f10**（不猜）。
5. **row2 来源=未初始化垃圾**（高置信），非计算结果、非 descriptor/输入副本（详见下）。

## C_SETUP/f10 位域证据表
| 值 | 来源/词数 | bits17:16 | bits15:12 | bit4 | bits3:1 | 等级 |
|---|---|---|---|---|---|---|
| `0x1006` demoC | 3-desc，C_SETUP 23 词(stock 73–95)，窗 0x4000 | 0 | 1 | 0 | **3** | verified(L2) 分解 / suggested 模式 |
| `0x100c` stockC | 2-desc unary，C_SETUP 24 词，窗 0x10000 | 0 | 1 | 0 | **6** | verified(L2) 分解 / suggested 模式 |
| `0x1a00e` gather | 1-desc，P3[1]=1..128 而 f10 固定 | 1 | 10(0xa) | 0 | **7** | verified(L2)；反例否定「低字段=box 行数」 |
- C_SETUP(stock 73–95) 词型混合：config(0xd00?/0xc00?)、窗口(0xd200?/0xd201?)、ALU(0x7020?/0x5020?)、sync(0xd6000102)，末两词 winC(94)+f10C(95)。**各 word 精确语义未解（unproven），不编造含义**。
- demoC vs stockC 仅 bits3:1 异(3 vs 6)，其余位同(0,1,0)；二者 C 均 box=1 → bits3:1 **非 box 行数**（L2/沿用 Q55）。

## row2 来源判断（P0-B2' out.bin row2，sha df8999cd…）
- 2037/2048 字节非零；6 字节 0x55 散布 6 个不同 lane（7/39/239/301/445/500，各 lane 仅 1 字节、余 3 字节已写）→ 与随机垃圾中恰含 0x55 一致（期望 2048/256≈8），**不支持「连续尾部未写」**。
- NaN@lane117=`0x7f95b39a`（exp=255、mant≠0 → signaling NaN，**非 canonical 0x7fc00000**）→ 非 0/0 或 ∞−∞ 计算结果；lane0=−8.65e7、lane1=−0.177、lane2=3.12e26 等无结构大/小浮点，fp16 拆分亦无清晰语义。
- **字节级关联核验**：row2 各代表 lane（0/1/2/117/250/400）在 ELF/输入/expected/meta/xkg 中 **均无命中**；row2 非任何连续输入切片 → 非已知静态数据副本。
- 对比 P0-B row1 垃圾（`p0b-result-analysis.md:30-35`：2 NaN@lane48/49，范围 −3.39e38..2.44e38，无结构）：两者均无结构垃圾+NaN，但 NaN 位置/计数不同 → **随机未初始化内容**，非确定性计算。
- 推断：plan C box2 使 TMA 多写一行，该行 C tile 源（shared/寄存器）**未被内核初始化/计算**（内核仅 store 计算行）→ 写入未初始化垃圾。**非「读 descriptor 区/错误 stride」**（无字节关联、无结构）。G3 写行映射未证，不预设具体行归属。

## 最小安全实验/下一步（不构成批准、不执行设备）
- **现有 ELF 内无可复用 C box>1 模板/C_SETUP 变体**（仅 0x1006/0x100c 两族；2-desc 不可搬 3-desc）。故 plan-only box2 无法由 C_SETUP 证；P0-B2' 仅证「多写 row2 垃圾」。
- 若需新 ELF：改 f10 0x1006→0x100c 须同时换 2-desc C_SETUP（24 词/窗 0x10000/f00 0x1700c），属**不同描述符族**、非最小改动，且 bits3:1 语义未证 → 风险高，**不建议**（V2 已 deferred，禁排窗）。
- **最小可判别（根因路径，需 lead 批准+ds 子代理）**：设备**只读** dump 已知 plan 的 MIBoxTmaLsArgs(0x40B)+内核 f10C/winC，对比 plan C box1 vs box2 下 C 描述符是否变化——判定 C box>1 是「换 f10/扩窗」还是「仅 P3[1]」。持锁/timeout/单窗/异常即停 FROZEN/证据落盘。
- 只读 dump **能看**：f10C/winC 实际值、MIBoxTmaLsArgs E/F/I/J/K/L、C tile 实际写入行数；**不能证**：f10 位语义、C box>1 正确性、窗口 size 上限。
- 不重试同窗；`FROZEN.json` 保留为失败证据。

## 风险与不可证项
- 未证/不可声称：f10 bits3:1 语义、C_SETUP 各 word 含义、窗口 hi32 角色 tag/lo32 基址/size 上限(G2)、G3 dispatch×box 写行映射、C box>1 正确性、row1/row2 权威 oracle。
- **不得**用 no_extra_write 作 C box2 已证；box2_spill 证「多写」不证「正确」；二者均非生产 PASS。不宣称 C box2 已证/生产就绪。
- 声明窗 [0x4000,0x4800) 被 box2/dispatch2 超出（最坏写至 0x6000 < C 分配末 0x8000，无分配 OOB、不与 B 重叠），但窗口 size 上限未证。
- 本笔记仅主机离线；未触设备/未跑 adb/NPU/未改代码/未 push；仅新增本笔记并提交。