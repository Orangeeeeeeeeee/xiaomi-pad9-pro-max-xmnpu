# P2 循环 / TMA 语义支撑笔记（task-75，kc-asm → kc-elem/kc-guard）

状态：**离线静态结论**（未触设备）。写范围：仅本笔记；原型在 `/tmp/kc_asm_alu_loop/alu_loop_probe.elf`。
样本：`artifacts/mac-analysis/kernels/` 686 个 stock ELF + `tools/xmnpu_kernels_asm.py` 验证的 `copyKernel` 配方。

## 1. 已确认可用的 counted loop 骨架（来自 stock copyKernel）

`elf07_copyKernel.elf`（32 words，text `a8ee8822...`，入口 `1d0`）：

| word | 指令 | 作用 |
|---|---|---|
| 0–7 | stock prefix | 保存 s6/s7 等（本内核为 VMEM 拷贝；无需 TMA） |
| 8 | `d02/13 reg=fa low=0x6004` | **读参数流 word4 的 64-bit 到 s250（循环计数初值）** |
| 9–14 | 初始化/常量 | 含 word9 `d20/01 reg=a low=0xffffffff`、word10/11/12/13 `d00`、`d20` 设置 |
| 15 | `d44/02 reg=f7 low=0x00000d` | 条件分支到 word28（epilogue；目标=PC+13） |
| 16 | `d20/01 reg=6 low=1` | 循环入口前设置 |
| 17 | `800/30 reg=0 low=0x1000802` | 循环体：VMEM 读（0x800 op，b4=0x30 u8?） |
| 18 | `d60/01` sync | 等待 |
| 19 | `820/30 reg=0 low=0x1000800` | 写 1 行 |
| 20 | `d20/00 s11=10` | 边界常量 |
| 21–23 | `d02/06 s4,s0,s2`（low 0xa004 / 0x6000 / 0x6002） | **每轮重读指针流** |
| 24–25 | `d20/00 s12=7`、`s13=7` | |
| 26 | `d02/13 reg=fa low=0xc004` | **读流 0xc004 更新 s250**（减/更新由硬件/流实现） |
| 27 | `d4c/02 reg=fa low=0xffff6`（target=17） | **s250!=0 回跳 word17**（PC+offset*8；偏移 20-bit signed） |
| 28 | `d00/21 reg=f7 low=0x80f7` | 循环结束 epilogue（s247=0 哨兵） |
| 29–31 | `d40/01 EXIT` + 2×`d40/00 NOP` | |

结论（**已知硬约束**）：
- **循环计数必须占参数流 word4（u64@slot4）**：`d02/13` 的 low 编码把 64-bit 读取固定在 word4（`0x6004` 初值、`0xc004` 续值）。把 len 移到 slot8 的变体（`.k_arg` `0x0304→0x0308` + 立即数改 `0x6008/0xc008`）在 stock runner 真机测得 `StreamSync=14`（失败）；u32 len@slot4 后接 dummy 造成 word5 高位非零也会计数爆炸（`StreamSync=14`）。见 `notes/xmnpu-param-abi.md`。
- 循环体中 `d02/06` 重读指针流是 VMEM copyKernel 专用；若自写 TMA 循环，可保留 TMA 地址在描述符/固定 stream，不必每轮读指针，但**不可删除** d02/13+tail 更新/回跳。
- **回跳终止条件**：`d4c/02 reg=fa` 依据 s250；s250 由 tail `d02/13 0xc004` 更新（流引擎扣减）。不要手写 `d00` 伪造减 1，除非提交新模板由 guard/真机验证。
- `d44/02`/`d4c/02` 的 low 位移为 **有符号 20-bit word 偏移**，目标 = PC + s20(low)（byte? 反汇编显示 target=instr_index+disp）。`xmnpu_isa` 打印的 target 与本结论不一致时以 `xmnpu_asm` 验证的公式为准；本任务扫描使用 `target = i + s20(low)` 得到 811 条后向边。

## 2. d00 / d02 / d4c 语义边界（当前不能编造）

- 语料统计（686 stock kernels）：后向边 2421 条；常见回跳 `d54/02 reg=0`(1248)、`d4c/02 reg=fa`(413)、`d4c/02 reg=f7`(397)、`d44/02 reg=f7`(362)、`d54/02 reg=fa` 等。
- `d00` 出现在循环尾/体：`d00/13 reg=fa low=0x15024`、`d00/15 reg=fa low=0x16025`、`d00/17 reg=fa low=0x500e`、`d00/20 reg=f7 low=0x250f7`、`d00/21 reg=f7 low=0x210f7`、`d00/06 reg=xx low=(hi<<12)|reg`、`d00/29`、`d00/11` 等。
- `d00` low 观测到字段形态 `(hi16<<16) | (X4<<12) | val12`（例如 `d00/13` 0x15024、`d00/20` 0x250f7），`reg` 常为特殊寄存器 s250/s247 或普通 sreg；目前**没有可靠语义**（哪些是 s250 自减/索引更新/边界比较/寄存器算术均未验证）。`xmnpu_isa` 仅分类、`xmnpu_asm` 无 d00 辅助函数。Task-50/51 的 `d00` 尝试（含 `d20/01` 写 s247）未成功。
- 因此：**ALU-only 计数循环**当前可复用 stock copyKernel 骨架（d02/13 init/refresh + d4c/02 backedge），但改变迭代体为 ALU 时，必须保持 tail 的 s250 更新与 `s247=0` epilogue 约定；**不要生成新的 d00/比较编码**。原型见 §5。
- `d02/06` 读流指针：拷贝类每轮更新 s4/s0/s2 等；TMA 类不需要。`d02/13` 固定 word4→s250；`d44/02 cond` 在 prologue 类似 `s247 len==0` 提前退出（copyKernel）。

## 3. c00/50 + c00/20 绑定与多描述符

已核对的 stock TMA v1 绑定字（`STOCK_DEMO_ADD`，112 words，`PREFIX_LEN=55`、`SUFFIX_START=68`）：

- A：idx14 `c00/50 reg=0x10 low=0x800` + idx15 `c00/20 reg=0x00 low=0x20800`
- B：idx36 `c00/50 reg=0x10 low=0x802` + idx37 `c00/20 reg=0x02 low=0x20802`
- C：idx74 `c00/50 reg=0x06 low=0x804` + idx75 `c00/20 reg=0x02 low=0x20804`

字段事实：
- `c00/50` 低值 = `0x800 + slot`（slot 为参数流字下标）；`c00/20` 低值 = `0x20000 + 0x800 + slot`；描述符 A/B/C 对应 slot0/2/4（本 ABI `[0x0300,0x0302,0x0304,0x0206,0x0207,0x0208]`）。
- `c00/50` 的 `reg` 不固定（A/B 为 s0x10，C 为 s0x06）；`c00/20` 的 `reg` 为绑定目标向量寄存器（A→v0，B/C→v2 等）；**不能从语料推出“第 k 个绑定 → 窗口 k*0x2000”**：多描述符 kernel（如 AtmSmooth 4 描述符 slot0,2,4,6）中 c00/20 reg 有复用 v2，Aisync3DLut 中 c00/50 reg=0xe 配 slot 0x818/0x820/0x81e（slot 不是连续 0,2,4!）；llmBmm 有 5+ 描述符 slot 到 0x83c。**结论：绑定/窗口映射语义未验证；stock DemoAdd 的 0/0x2000/0x4000 三窗口只是已验证配方，不可外推第 4 窗口地址**。
- 5 描述符 stock kernel（如 `elf15_dwConvGeneral_F16_TMA_MultiDescriptors.elf`、`llmBmmSplit`）存在 `.k_arg`/内联 slot 8 及以上的 5+ 描述符，但 guard 的 `tma_pointwise_v1` 仅白名单 stock_DemoAdd 3 描述符；stock DequantAdd 是已观测 5 描述符先例，不能证明新组合/新模板安全。`KERNEL_ARG_4DESC` 用 `[0x0300,0x0302,0x0304,0x0206,0x0207,0x0308]` 在结构上可被 loader 打包，但第 4 描述符绑定（low 0x808/0x20808）与窗口语义未验证 → 只能静态草稿，不可上机。
- **TMA box >512**：stock 证实配方仅到 512 元素/行（f32 4B=2048B、f16 2B=1024B 行宽描述）；语料及笔记只见 ≤512 box 的验证。`xmnpu_tileir` 宽度扩展采用**列向多 tile**（每 tile box≤512），不依赖 >512 box。无 box>512 的静态/真机证据；建议维持 512 上限，P-L1 走“打包 2 行/块、box=2W（≤512）或两 pass 复用窗口”等不超 box 方案。

## 4. 给 kc-elem / kc-guard 的模板建议

1. **`alu_loop_v1`（P-M1）**：
   - 最稳路线：**沿用 copyKernel 的 VMEM 计数循环骨架**（读入→ALU→写出 1 行/迭代，len u64@slot4），做一个已验证的 VMEM 64-bit 循环 ALU 探针（我们的 `/tmp/kc_asm_alu_loop/alu_loop_probe.elf`：`out[i]=i+1` f32，32→38 words? 实际 38 words，校验字段如下），证明 ALU 在循环体内可重复 N 次。
   - 若必须用 TMA 载入+ALU 循环：需要一个**新 ABI 布局**把 len 放回 word4，例如 `.k_arg = [0x0300, 0x0302, 0x0304, 0x0306]`（A@slot0、B@slot2、len u64@slot4、C@slot6）；把 stock suffix C 绑定字 idx74/75 的 low 从 0x804/0x20804 改为 0x806/0x20806（未验证），plan 参数顺序对应 A、B、len、C。body 用 stock TMA 一次加载→ALU 计数循环（需要把 s250 计数逻辑嵌入 body，仍无已验证 d00 编码）——**风险高，建议等新模板由 guard 审核并做小规模真机探针**。
   - 另一种静态可行但尚未验证的骨架：**TMA 加载一次→多轮 ALU**可不用计循环、用固定 N=3 展开（ProbeAluRepeatN3 阶段 0 已做）；等 `alu_loop_v1` 真机通过再替代展开。
2. **`multi_tma_pass_v1`（P-L1）**：先做“同 3 描述符多 pass”（两个 512-lane pass 复用 A/B/C、偏移 +512*elem，TMA box 行宽≤512），避免新增第 4 描述符/未知窗口；若必须第 4 描述符，走 `.k_arg` slot8 的 0x0308 草案但需要新 guard 模板 + 小规模真机验证窗口/绑定。
3. **guard 要求**：新模板不得放宽 stock `tma_pointwise_v1` 的现有模板哈希/二进制布局校验；`alu_loop_v1`/`multi_tma_pass_v1` 应单独白名单 ELF sha256 + 结构校验（ABI、分支目标、stock prefix/suffix、禁止 stock 外 d00），并先经 lead 批准真机。

## 5. 原型 `alu_loop_probe.elf`（VMEM ALU counted-loop）

- 生成：复用 `xmnpu_kernels_asm.build_copy_kernel` hook（`pre_prologue=[movi_v(4,0), movi_v(12,1.0), sync]`、`pre_store=[vec_binary(0x01,reg=4,src_a=4,src_b=12), sync, vec_move_512(reg=0,src=4)]`；`elem_bytes=4,stride=4`；`args=make_arg([0,2,4],dtype=3)`（out@0、in@2、len u64@4））。
- 语义设想：循环第 i 轮先 `v4 += 1.0` 再写出 `out[i]`（`v0` lane 索引由 `movi_v(12,1.0)`? 注意：原版 copyKernel body 先搬运输入; 此原型的 `pre_store` 在 store 前执行，输出为**递增计数**而非 copy；需真机验证）。**未经 guard/lead 放行不可上机**。
- ELF：**1696 B（48 words，kernel 名 `aluLoopProbe`）**，`/tmp/kc_asm_alu_loop/alu_loop_probe.elf`，sha256 `6502085dd8f78a51cc0e60b8126d295fb33d1b1cd29bd849a52f6763d8a22ba2`；未改 `tools/`。
- 反汇编核对（`xmnpu_isa`）：word0–2 = `movi_v(4,0); movi_v(12,1.0); sync`（pre_prologue）；word3–19 = stock prefix（word11 `d02/13 reg=fa low=0x6004`，word12–19 流/条件初始化）；word20 = `800/00` VMEM load；word21 = `602/01 reg=4 low=0xc104`（`v4 += v12`，v12=1.0）；word22 sync；word23 = `512/00 reg=0 low=0x4000`（v4→v0）；word25 = `820/00` store；word26–33 = 流/计数/回跳（word27/28/29 `d02/06`、word32 `d02/13 0xc004`、word33 `d4c/02 reg=fa low=0xffff3`→target 20）；word34 `d00/21 reg=f7`；word35 EXIT；word36–47 NOP。
- 校验：本地 `xmnpu_asm`/`xmnpu_elf` 载入通过；无动态语义仿真。**未上真机/未过 guard**；预期语义为对 out[i] 写第 i 轮计数（1-based），必须以真机对拍为准。
- 备注：本原型是 P-M1 的 VMEM 版本（1 行/轮），验证“ALU 在计数循环体内重复 N（len）+ 64-bit 计数不死循环”；TMA 版本仍需 kc-elem 按 §4 方案确认模板并等待 guard/lead 放行。

## 6. 未决问题

- d00 全家族精确字段语义未解；`d02/13` 是否支持非 word4 的 64-bit stream 读（slot8 变体失败）未解；`d4c/02` cond reg 具体条件语义（==0?）需 kc-guard 审。
- c00/50+c00/20 的 slot→窗口/地址映射（尤其 slot6/8 第四描述符）未验证；TMA box>512 未验证。
- 上述原型与新模板仅离线静态/结构准备；**真机队列等 lead 放行与 kc-guard 模板审阅**。
