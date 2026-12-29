# Q90：Q89 厂商 TMA 静态解码独立复核（主机只读离线）

基线 Q89(ea5fb7c)。库 sha256 核对一致（libxnnl c3f96635…/libxnumd 135a5fe6…）。工具 NDK llvm-objdump(r27c)；.gnu_debugdata LZMA 取符号（xnnl 1677/xnumd dynsym 1349，与 Q89 1678/1350 差1，计数法差异）；全 .text 反汇编 797164/156913 行（/tmp/q90_work 结束清理）。分级 [L2 直证]/[推断]/[待证]。

## 1. MIBoxTmaLsArgsInit/Update 布局 — 同意（一处精度修正）
- [L2] Init@0x85fbc 位段全吻合：+0x00 `and#7`/`bfi#3,2`/`bfi#5,16`/`bfi#21,1`/`bfi#22,2`/`bfi#24,1`/`bfi#25,1`/`ubfiz#26`(A)/`ubfiz#27`(B)/C[28]；+0x08..+0x30 六数组 E/F/I/J/K/L 16bit 提取吻合；+0x38 `and#0xfffff`(M 20bit)。Update@0x861b4 三处吻合：[0][20:5]=w1/`[0x10][63:40]`=x2(`bfi#40,24`)/`[0x18][15:0]`=w3(`strh`)。
- 修正：D 字段 `orr x8,x8,x9,lsl#32`@0x86008 实为 32bit 写 [63:32]（`and#0x1fffffff` 仅掩低32位，高位不掩）；Q89"[47:32]=D"仅 D≤16bit 成立，建议改注"[63:32]=D（D 16bit 时有效域 [47:32]）"。

## 2. 调用链/库归属 — 同意（机制澄清+归属修正）
- [L2] 地址全吻合：populate@0x60ec7c(444B,13变体)/InitTmaLsDesc@0x571e60/0x571c50/0x57243c/wrapper@0x576df0/Update@0x576f7c/tmaInit@0x670008/tmaConfig@0x65659c/getTmaFormat@0x5723e8。bl 实证：tmaInit@0x6700e4→0x576df0；populate 内 3×bl 0x571e60(0x60ed44/eda4/ee04)；0x571e60 内 2×bl 0x576df0(0x5721b8/0x572264)；0x57243c 内 2×bl 0x576df0(0x572798/0x57283c)；Bmm 三调用点均 bl 0x57243c。getTmaFormat 表@0x45da0 值(3,2,0,0,1,1,2,2,3,3)吻合。无库地址混用（xnnl .text 0x538000+/xnumd .text 0x58000+ 独立）。
- 机制澄清：wrapper→xnumd 末跳为运行时指针派发（0x576ebc `ldr x8,[x26,#0x128]`+0x576f34 `blr x8`），MIBoxTmaLsArgsInit 非 libxnnl dynsym 导入（非 PLT，经 GetFunction@0x5765d8/dlsym）→"wrapper→0x85fbc"为[推断]，静态不可直证 [obj+0x128] 目标。归属修正：0x647d24>0x647dcc 实属 initWeightTmaDesc 非 initInTmaDesc（Q89 归 initIn 3 次，实为 initIn 2 次+initWeight 1 次）。

## 3. 窗口字低32=基址 — 降级 [推断,强]→[待证/推断]
- [L2] 支持事实：窗口字非主机计算（两库 .text 0 命中 0xd200/0xd201 立即数）；xnnl .rodata 含角色 tag B`010f00d2`×1385/C`011f00d2`×4289（远超随机~0.002，非4/8对齐）；Q89 具体值 B_box1(0x2000)×1/C_demo(0x4000)×1/C_stock(0x10000)×59 命中，**B_box8(0x8000)×0**——与"B box8 运行时基址分配"一致✓；中16 0x0f01/0x1f01 差 bit12✓；xnumd 全 0。
- 但低32=基址静态不能证成：.rodata hi16=0xd200 字(step1)15899，lo32 主分布 0x1000000×9136/0x0×4009/0x1ffffff×1083 等与基址值不符（多属其他结构）；4×vs8× 失配排除纯大小缩放但不排除大小运行时计算；规划器代码未定位。升级需：运行时 dump 窗口字+规划器基址相关、硬件 TMA 窗描述符文档、定位赋 0x8000 的规划器。

## 4. f10 bits3:1 — 同意[推断]（非代码直证）
- [L2] 0x1006 bits[3:1]=3/0x100c=6 算术吻合。两库 .text 无代码处理 f10 bits[3:1]（模板字静态）→"3=3-desc/6=2-desc"纯为与 Q55 C_SETUP(23词/0x1006 vs 24词/0x100c)数值关联，6↔2 非直接对应。bits 差异[L2]；mode 语义[推断]（不宜标"强"）。

## 5. 否定性结论 — 抽样基本同意（附范围/限制）
- [L2] 0xd200/0xd201 立即数两库 .text 0 命中；`mov #0x100c` 唯一@0x72217c（后接 `add x8,x0,x8`=偏移量）；xnumd 无 TMA patch（.text 0"patch"，KernelPara::Copy@0x925ec/ParamsCheck@0x92db4 通用）；B_box8 0x8000 全库 0 命中。范围：全 .text(797164/156913行)+.rodata 字节扫描+dynsym/.gnu_debugdata。限制："搜不到≠不存在"——模板 blob 或在独立内核二进制(.mida)/压缩/运行时生成；"无 ADRP 引用 blob 页"需 blob 页址全证（未定位，仅 0xd200 立即数 0 命中间接支持）；"无 C box>1 模板"属内核模板层本两库不可证。

## 6. P0 影响 — 部分修正（P0-B 风险重述）
- P0-A 同意仍需设备。P0-B **修正**：基址口径下 C 窗=0xd200_1f01_4000（基址0x4000），窗 size 独立（beam P0 C box1=[0x4000,0x4800)→0x800）；C box2(0x1000)>窗 size(0x800)→溢出风险升高（非 Q88 size 口径 0x1000<0x4000 安全）。Q89"先试 plan-only(仅 P3[1] 变)"需限定：窗 size 固定 0x800 时 box2 溢出、窗描述符需变→P0-B plan-only 不宜作安全默认，需先设备验证窗 size/硬件文档。
- P0-C 同意基址假设支持设计，但基址既[待证]、"0x8000 已证安全"依赖运行时观测非静态直证；重叠风险已承认；先 base=0x8000 对照合理但属探索性。P0-D 同意独立、dump MIBoxTmaLsArgs(0x40B) 合理。
- **总评（是否支持按当前 P0-B 执行单窗）：不完全支持**——基址前提[待证]+基址口径下 P0-B 溢出风险(box2 0x1000>窗 0x800)；建议先 P0-A/P0-D 设备探针确认窗口语义与 size 再定 P0-B/P0-C，plan-only 仅作探索性带回滚。

**残余不确定性**：窗 lo32 基址vs大小语义；[obj+0x128] 末跳目标；f10 bits[3:1] mode；模板 blob 位置/C box>1 patch（内核模板层）；规划器代码定位；D 字段有效域；0x647d24 函数归属。

引用 Q89(ea5fb7c)/Q88(505f8d7)/Q55(e85869f)/beam P0(2eccdd6/e1859a2)。_主机离线只读；未触设备/未改代码/未 push；仅新增本笔记。Q90。_