# P2-AB2b C box2 只读 dump 设计与 Q119 复核（本地 Qwen，主机只读/离线）

> 2026-12-29；树 `.worktrees/qwen_csetup_dump_design` 分支 `qwen/p2-csetup-dump-design` 基线 `33e8322`。仅新增本笔记；不触设备/adb/NPU、不改代码/工具/guard/plan/阈值/现有文档/SDK、不 push。证据级 verified(L2 静态直证)/suggested(推断)/unproven(未证)。

## Q119 复核结论（主机离线核验，全部通过）
1. **ELF 偏移/词值核实**：偏移 384=词0、520=词17=`0xd001af2300001006`（config 字，低 32=0x1006 属巧合，非 f10）、1224=词105=winC `0xd2001f0100004000`（lo32=0x4000）、1232=词106=f10C `0xf100000000001006`（lo16=0x1006）；词索引=(off−384)/8 成立。
2. **f10 位域核实**：0x1006→bits3:1=3、0x100c→6、0x1a00e→7（算术 verified）；语义仍 suggested（Q90 §4/Q104 §2 降级，libxnnl/libxnumd .text 无数据消费点）。
3. **三探针一致核实**：W4b-lite/P0-D(`ab2b_p0d_b8`)/P0-B2' 共用 ELF sha `9bda4e7d…`（各 SHA256SUMS 直证），C_SETUP/winC 字节相同；P0-B2' C box2 仅 plan 级。
4. **23/24 词核实**：3-desc C_SETUP=23 词（DemoAdd stock [73:96)，`xmnpu-ab2b-probe-ledger.md:39`/`xmnpu-p2-ab2b-c8.md:26`）；2-desc unary=24 词（`AB1_STOCK_WORDS[106:130]`，ledger:40）。
5. **row2 核实**：out.bin row2（sha `df8999cd…`）2037/2048 非零、6 字节 0x55 散布 lane 7/39/239/301/445/500、signaling NaN@lane117=`0x7f95b39a`（exp=255,mant≠0）；rows3–7 全 0x55 未改（sha `9226615d…`）。
6. **修正/精确化（非错误，需收紧表述）**：(a) Q119「仅 P3[1]=2」不精确——C TMA 实参 p1[1] 与 p3[1] 同变（`512,1,1:…:512,1,1,1`→`512,2,1:…:512,2,1,1`）；语义 box 行数仍是 p3[1]。(b)「MIBoxTmaLsArgs(0x40B)」实为 64B（0x40 字节）runner blob（`build_tma_desc` memset 64）；厂商字段跨度 0x3C（Q89 +0x00..+0x38，M 32b）；「0x40B」是 loose 记法。(c) `ab2b_p0b2/meta.json` `device_verified=False` 与证据目录（已执行，RUNNER_RC=0、out.bin 落盘）不符，系陈旧标记。

## 只读 dump 设计（不实现/不运行）
- **关键校正**：64B TMA 描述符由 host 侧 `build_tma_desc`（`tools/npu/src/xmnpu_kgraph_run.cpp:851-879`）从 plan 实参 (va,fmt,p1,p2,p3,gid) 纯函数构建；f10C/winC 是 ELF 静态字（词105/106）。故「box1 vs box2 描述符对比」是**离线**操作，不需设备；现有 runner **无**描述符/寄存器/设备内存 dump 接口（`--dump`/`--out-file` 仅回读 CPU-mapped buffer；mida API 无寄存器/内部内存读；shared/L2B 非 CPU-mapped）。Q119「设备只读 dump 描述符」对此问题冗余。
- **Phase 0（离线，无设备/无代码改动，核心最小实验）**：用干净配对 `ab2b_b8`(C box1) vs `ab2b_p0b_cbox2`(C box2)（同 ELF `2c789098ea`、同 input/expected，仅 C TMA p1[1]/p3[1] 1→2）；解析 xkg 实参、复刻 `build_tma_desc` 构建 64B 描述符、逐字节 diff（VA 须同 runner/同 buffer 布局保持恒定）；另可构造 p0b2(W4b-lite ELF `9bda4e7d`) 的 box1 变体覆盖设备已验证几何。预测（可证伪）：仅 p1[1](字节10-11)、p3[1](字节28-29、36-37) 变；word0(fmt/gid)、VA(21-25)、K/L/M(零) 不变；f10C/winC 同 ELF 不变 → 判定 C box>1=「仅 P3[1](+p1[1])」而非「换 f10/扩窗」。不触发内核、不需新构建/host 工具（仅主机脚本解析+复刻打包）。
- **Phase 1（设备，可选，需 lead 批准+ds 子代理）**：现有证据已答「实际行数」（P0-B2' out.bin：row2 被写、rows3–7 未改）。新增只读窗仅能测 row2 来源确定性：同 input 重跑 p0b2（row2 相同→确定性源，反驳 Q119「随机未初始化」；不同→随机，支持）或换 input（row2 不变→输入无关，符 C tile 未初始化源）。均触发内核（探针）、只读观察。安全门：单窗、flock 持锁、timeout 30、boot_id/runner SHA(`6cccfb7a…`) 核对、异常即停 FROZEN、不重试同窗、证据落盘、清理远端；只写 /data/local/tmp/fsr4_npu，不写系统分区/设备内存（buffer 由 runner 自身 alloc）。
- **判别力/决策表**：离线 diff 仅 p1[1]/p3[1] 字节变→C box2=plan 级 P3[1] 变，描述符问题闭合；f10/winC/其他字段变→意外，复查 build_tma_desc/plan 解析；设备重跑 row2 相同→确定性源（反驳 Q119 row2 结论，查源）；row2 不同（同 input）→随机/未初始化（支持 Q119）；换 input row2 不变→输入无关（符 C tile 源）；任何异常/超时→FROZEN 不重试，离线分析。
- **不能证（即使设备）**：f10 bits3:1 语义、C box2 正确性（无权威 box>1 模板）、窗口 size 上限（lo32=基址仍[推断]）、row2 oracle、G3 dispatch×box 写行映射、C tile/shared 内容（无 CPU 访问）。离线静态同样不能答 f10 语义/C box2 正确性（无消费点、无 oracle）。

## 所需批准与后续
- Phase 0：无需批准（主机离线只读分析）；可由后续任务执行（本任务仅设计，不执行、不写代码）。Phase 1：需 lead 批准+ds 子代理（设备探针，AGENTS §5 默认批准口径）；无需新 runner/guard（现有 runner+plan 足），但新探针变体需 plan/guard pinning。只读 dump 不替代正确性实验；不得用 no_extra_write 证 C box2。
- 本笔记仅主机离线；未触设备/未跑 adb/NPU/未改代码/未 push；仅新增本笔记并提交。