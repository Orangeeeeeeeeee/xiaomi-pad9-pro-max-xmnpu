# xmnpu ISA / ABI / loader / 图计划缺口表（P0-GUARD）

> 目的：P0.5 要求的“已知缺口与危险点”清单，供 `tools/xmnpu_guard.py` 的规则、白名单/豁免、
> P1/P2 计划排期直接引用。仅整理**仓库内已有证据**（代码/笔记行号）；未验证项一律标“未验证”，
> 不把推断当结论。设备安全红线见 `AGENTS.md` §2：未验证的 ISA 模式/非法控制流/未知描述符/无界循环不得上真机。
>
> 生成日期：2026-12-21；2026-12-22 追加 #17/#18（task-70/71 守卫）。基线：`notes/xmnpu-toolchain-status.md` §16。
> 相关交付：`tools/xmnpu_guard.py`、`tools/test_xmnpu_guard.py`、`notes/xmnpu-guard.md`。

## 0. 风险级别与阶段定义

- 风险：
  - **S（致命）**：可导致 NPU 挂死/内核崩溃/设备重启或静默错误结果；静态守卫必须硬拦截（ERROR）。
  - **H（高）**：功能错误/性能退化/数据损坏，或未验证编码仅靠白名单放行；strict 下需 ERROR（已有产物走豁免）。
  - **M（中）**：能力缺失/需人工规则/兼容性限制；默认 WARN 或策略提示，不阻塞已知产物。
  - **L（低）**：文档/可维护性/未来扩展项；INFO/WARN。
- 阶段：P1=算子与形状覆盖（Gate M1）；P2=通用生成式内核/ISA 补全/TMA 描述符（Gate M2）；
  其中跨 P3 的调度/异步项在行内注明。

## 1. 缺口与危险点总表

| # | 类别 | 缺口/危险点（现状） | 证据（文件:行） | 风险 | 阶段 | 守卫/计划动作 |
|---|------|--------------------|-----------------|------|------|---------------|
| 1 | 控制流/分支基址 | `d44`/`d4c`/`d54` 家族的分支目标基址：ISA 草案早期按 **next-PC（pc+8）** 猜测，后续真机/汇编证据修正为 **PC-relative（当前指令 PC + 符号扩展 20 位立即数）**；仓库现存 3671 个 kernel 中 234 个以 `d54` 结尾的 kernel 全部存在更早的 EXIT。若按 next-PC 计算会产生假目标（±1 指令偏差），校验器/汇编器回填必须以 PC 为基址。 | `notes/xmnpu-isa-vmem-alu.md:21-24`, `notes/xmnpu-isa-draft.md:23-31`（旧假设）, `notes/xmnpu-asm.md:134-146`, `notes/xmnpu-asm.md:85-103` | S | P1（已修编码）/P2（结构化 CFG 完备） | 守卫：CFG 分支范围/自环/终止检查使用 PC-relative；`d54` 无条件跳转直接硬校验 OOB 与自环。 |
| 2 | 控制流/未验证家族 | 控制流家族未完全验证：仅 `d44 b4=02`（条件分支）、`d4c b4=02`（条件回边）、`d54 b4=02`（无条件跳转）被识别；`d44 b4=04`（reg 0x64 形式）与 `d4c b4=06`（low=0）**未验证**。现有产物 `elf07_copyKernel.elf` 等用到 `d54/02`、exactconv.elf 大量使用 `d4c/06`。 | `notes/xmnpu-isa-vmem-alu.md:171-181`, `notes/xmnpu-toolchain-status.md:85`, `notes/xmnpu-isa-draft.md:201-224` | S | P2（语义/编码确认，补汇编器） | 守卫：`d54/02`→`ISA_CTRL_UNCONFIRMED`（strict ERROR，基线豁免）；`d44/04`、`d4c/06`→`ISA_CTRL_UNVERIFIED`；`d44/02` 仅允许条件下落/条件跳目标。新内核不要生成未验证编码。 |
| 3 | 控制流/终止与到达性 | 可达路径可能 fall-off end、无 EXIT 或不可达代码；`tools/xmnpu_isa.py` 的 `validate_kernel` 仅做词法检查，无 CFG 可达性/循环终止分析；尾部非 NOP 才裁剪，NOP 在中间是停靠点。 | `tools/xmnpu_isa.py:203-240`, `notes/xmnpu-asm.md:209-226`, `tools/xmnpu_loader.py:216-255` | S | P1（守卫）→P2（loop 结构/计数） | 守卫已实现：从索引 0 沿分支做 CFG 可达性；fall-off/无 EXIT 硬错（`CFG_FALLOFF`/`CFG_BRANCH_OOB`/`CFG_SELF_LOOP`），不可达代码/无 EXIT 为 policy（`CFG_UNREACHABLE`/`CFG_NO_EXIT`，strict 可豁免）。禁止无界循环上真机（`AGENTS.md` §2）。 |
| 4 | 无界/间接控制流 | 未发现间接跳转/寄存器索引跳转的已验证编码；现有 d44/d4c/d54 均为直接 20-bit 相对立即数，线性扫描可覆盖全部目标。若未来出现间接形式，静态范围检查会失效。 | `notes/xmnpu-isa-vmem-alu.md:171-181`, `notes/xmnpu-isa-draft.md:23-31` | S | P2（ISA 补全时评审） | 守卫：未知 op/未列 b4/b6 报 `ISA_UNKNOWN_OP`/`ISA_UNKNOWN_SUBOP`，禁止静默接受；任何新增控制流编码需先更新白名单与 CFG 处理。 |
| 5 | 未验证 ISA 家族/mode | 大量指令字 high-byte/b4 未解码：`d00` 标量、`512`（b3=0x13 等）、`524`/`602`（b4=04–09/33/34 等）、`600` f32 SUB 原生、`f16 SUB`、`mode=2`、`d60` 同步细节（diff 中作为 0-payload 假指令出现）。 | `notes/xmnpu-toolchain-status.md:85-86`, `notes/xmnpu-isa-vmem-alu.md:92`, `notes/xmnpu-isa-vmem-alu.md:145-150`, `notes/xmnpu-isa-vmem-alu.md:285-286`, `notes/xmnpu-isa-draft.md:280-301` | S | P1（守卫策略）/P2（ISA 补全+codegen） | 守卫：指令分类白名单 + `ISA_MODE_UNVERIFIED`；UB 内未知/未验证编码 ERROR；实测语料中按 family/b4/mode 白名单豁免（见 §3）。新内核不得使用未验证模式。 |
| 6 | 同步/barrier | `d60` 同步语义仅确认 `d60/01 reg=0 low=0 b5l=1` 且**仅在 exactconv.elf 等产物中实测**；`d60` 其余变体/作用域（intra-block/跨 block/跨 kernel）、同步与 TMA store 的配对均未完全验证。loader 有 block-level 排队规则，但没有静态 barrier 完整性检查。 | `notes/xmnpu-isa-vmem-alu.md:28`, `notes/xmnpu-isa-vmem-alu.md:184-189`, `notes/xmnpu-asm.md:134-146`, `notes/xmnpu-asm.md:239-253`, `notes/xmnpu-toolchain-status.md:88` | S | P2（ISA/同步验证） | 守卫：仅放行已测量的 `d60/01 reg=0 low=0 b5l=1`（`VERIFIED_SYNC`）；其它 d60 编码 `ISA_SYNC_UNVERIFIED`；不猜测 barrier 配对，P2 做同步模型。 |
| 7 | VMEM/load-store | 仅验证三类 VMEM 访存：`0x30/1 u8`、`0x50/2 f16`、`0x00/4 f32`；其余 dtype/宽度（如 sreg 低位寻址组合、未解 `a00/a20/c00`）未验证。 | `notes/xmnpu-isa-vmem-alu.md:16-18`, `notes/xmnpu-isa-vmem-alu.md:285-286` | H | P2 | 守卫：`VERIFIED_VMEM` 集合内放行（`ISA_VMEM_UNVERIFIED` 之外），其它报 `ISA_VMEM_UNVERIFIED`；新增需补实测证据+更新常量。 |
| 8 | TMA/描述符 | TMA 描述符 bit22 必须为 0（内嵌路径 planner 置 bit22=1 曾静默失败）；`a00/a20/c00` 描述符编码未解；`WxR` 简写映射与 `P1:{W,R,1} / P2:{W,R,1,1} / P3:{W,1,1,1}` 多 block 维度已在 multiblock 测试中验证，但 runner `tma:` 简写仅支持对称简单形状，`P*` 语法与真实 `xparam` 构造的一致性 P3 才修。baseline 102 个 plan 中实际只出现 7 字段 `P1/P2/P3` 形式；5 字段 `WxR` 简写 0 次。**2026-12-21 补充：TMA P1/P2 的 W/R 维（copy2d 的 `src_row`）为 0 属未验证 stride0 广播，不是“零维占位”；基线 569826 条 7 字段 TMA 全部 W/R/P3 非零；P1[0]=256 仅 row0 正确、P2[0]=256 半行错（multiblock:55-121），`P1[0]=0` broadcast 明写未真机验证（exact-conv:73,151）；kc-ir lowering 广播物化用 `src_row=0`（xmnpu_lowering.py:364,375）已按 `PLAN_TMA_ZERO_DIM` 拦截（m1 5 模型 10/12/72/74/180 处），要求改 lowering，不豁免。** | `notes/xmnpu-runner.md:126-136`, `notes/xmnpu-runner.md:143`, `notes/xmnpu-runner.md:150`, `notes/xmnpu-toolchain-status.md:88`, `notes/xmnpu-multiblock.md:55-121`, `notes/xmnpu-exact-conv.md:73,151`, `notes/xmnpu-isa-vmem-alu.md:285-286`, `notes/xnnl-kn-add.md:212-235`, `tools/xmnpu_graph_compiler.py:644`, `notes/xmnpu-guard.md §9.9` | S | P2（描述符/codegen）P3（runner 简写修正） | 守卫 plan 规则：`fmt∈{1,2,3}`（否则 `PLAN_TMA_FMT_UNVERIFIED`）、`gid≤0xffff`（16-bit，`PLAN_TMA_GID_RANGE`）、`WxR` 简写报 `PLAN_TMA_WXR_UNVERIFIED`（策略）、`P2[3]==1`/`P3[3]==1`（`PLAN_TMA_P2/P3_FIELD4`）、`P3[2]∈{1,4}`（`PLAN_TMA_P3_STRIDE`）、W/R 非零（`PLAN_TMA_ZERO_DIM`，hard 不豁免）、值≤0xffffffff（`PLAN_U32_OVERFLOW`）。 |
| 9 | ABI 限制/配额 | loader 硬规则：control word 内核数配额、参数数、`xparam`/buffer 大小、grid/block 上限等；同 buffer 不允许重叠/非连续参数（除非规则允许），`float16` 等 dtype 映射见 loader。ABI 只支持 dtype 0–3（u8/i8/±u16?/f32 映射按 loader 代码），mode 仅允许验证过的 `xmnpu_isa` 集合；参数值域 20-bit/32-bit 约束由 loader 检查。 | `tools/xmnpu_loader.py`（硬规则/配额段）, `notes/xmnpu-toolchain-status.md:85-88`, `notes/xmnpu-xnnl-mix.md:92-136` | H | P1（守卫）/P2（ABI 扩展） | 守卫：ELF `.k_abi` 做 dtype/mode/slot 重叠/mem low-byte/对齐检查；plan 检查 arg 数与 ELF `.k_arg` 一致、`type=2` 禁止、参数名已声明、subbuf 范围、quota；不复制 loader 全部运行时资源检查（那属于执行前 loader）。 |
| 10 | 多 block/多 kernel 调度 | 多 block 规则（`grid`/`block`/`shared`/`interleave`/`traversal`/`subgrid`/`gridid`）部分存在但非全部验证；跨 block 的 barrier、TMA store 多 gid 上限、`n>4096` inspection 限制等仍是缺口；图内同 buffer 访问 hazard 允许自动保序，但跨 stream event 未验证。 | `notes/xmnpu-toolchain-status.md:87-88`, `notes/xmnpu-multiblock.md`, `notes/xmnpu-xnnl-mix.md:92-136`, `notes/xmnpu-fsr402-full-chain.md:286-290`, `notes/xmnpu-fsr402-full-chain.md:308-314` | H | P2（多 block 语义）/P3（调度/异步） | 守卫：plan 中 `interleave`/`traversal`/`subgrid`/`gridid` 报 `PLAN_*_UNVERIFIED`（策略、基线豁免）；不把未验证的异步/多 event 当作已验证调度。 |
| 11 | 图计划格式/顺序/资源 | plan 是 xkg 文本/JSON 混合生态：节点 `deps`/`edge` 必须先声明后使用、单节点无重复 id、依赖无环（cycle 在 lax 下 WARN，strict ERROR）；同一 buffer 参数顺序/别名会形成 hazard（同 buffer 保序但跨 stream 未验证）；图中缺 ELF/kernel 必须可诊断（`PLAN_ELF_UNRESOLVED`/`PLAN_KERNEL_MISSING`），现有基线中 `fsr402_e2e/tmp/e2e_64x40/npu/plan.xkg` 引用的 ELF 名在仓库内不存在。**2026-12-21 校正：基线 102 plan 的 41726 次 missing 中 41718 次是设备 push 别名 `convSplitHW.elf`→`conv_raw/conv_16x16_c16_oc16_3x3_f16.elf`（SHA `1c11d990…`，pinned；guard `KNOWN_ELF_ALIASES` + preflight `PINNED_ELF_ALIASES` 精确解析，别名不绕过 SHA 校验），真正缺产物仅 `elem_4054c048.elf`×4 + `elem_6f13dfe9.elf`×4；见 notes/xmnpu-guard.md §9.8。** | `tools/xmnpu_graph_compiler.py:930-995`, `artifacts/xmnpu/kgraph/plans/p_cycle.plan`（负例：`edge n1 n2` 成环）, `artifacts/xmnpu/fsr402_e2e/tmp/e2e_64x40/npu/plan.xkg`（别名 ELF）, `notes/xmnpu-xnnl-mix.md:92-136`, `tools/xmnpu_guard.py:461`, `notes/xmnpu-guard.md §9.8` | M | P1（守卫/诊断）/P3（内存规划、拼图调度） | 守卫：严格解析；未知指令/坏引用/环在 strict 下 ERROR；缺失 ELF 在 strict+无豁免下 ERROR，别名按 pinned SHA 解析，基线负例/缺产物有证据豁免。 |
| 12 | Scatter/异步 DMA | `ScatterNd` 仅 reduction=0、rank 2 路径；内核表 8 种 dtype 与 `xnnl` 行为未完全验证；`scatter` 在 ISA/runner 中尚无独立异步 DMA 描述符与 ABI 抓包；`notes/xmnpu-toolchain-status.md:87` 明示“scatternd ABI 待抓”。 | `notes/xmnpu-toolchain-status.md:87`, `notes/xnnl-fg-semantics.md:89`, `notes/xnnl-fg-semantics.md:154-156`, `notes/xnnl-fg-semantics.md:167-196`, `notes/xmnpu-isa-vmem-alu.md:92` | S | P1（Gather K>64 / Scatter 算子；详见 `notes/xmnpu-general-compiler-roadmap.md:49`）→P2（异步 DMA） | P1 不生成新 scatter 编码；守卫：未知 op/描述符一律拒绝；runner/guard 中 scatter 以保守策略 + 证据表；P2 再引入异步 DMA 描述符静态检查。 |
| 13 | 量化/FP8/类型 | 无 E4M3FN 硬件类型；量化 `dense_cvt`/`quant.elf` 走已验证路径；fp16/f32 混合精度与 `f16 SUB` 未验证；8-bit 量化按逐位一致约定，不允许静默降级。 | `notes/xmnpu-fp8-model.md:190,276,319-329`, `notes/xmnpu-toolchain-status.md:85-86`, `tools/xmnpu_loader.py`（dtype 映射） | H | P1（量化算子覆盖）/P2（fp8 方案） | 守卫：ABI dtype 白名单（0–3）；未知 dtype 报 `ABI_DTYPE_UNSUPPORTED`；plan `u32/u64/ptr/tma` 等参数类型严格解析。 |
| 14 | 参数窗口/对齐/缓冲区 | ABI 参数窗口、slot≥6、non-contiguous 参数（36/3671 kernels 有 stock 非连续参数）、`sreg > 32` 的 stock 豁免、16B 对齐未全测（1..8B）等是已知边界；内核 `.k_text` 16B 对齐、`.k_info` 大小恒为 24（8 是 policy 违例）。 | `notes/xmnpu-asm.md:239-253`, `tools/xmnpu_loader.py`（硬规则/对齐）, `notes/xnnl-fg2-convadd-probe.md:20-30`, `notes/xmnpu-toolchain-status.md:85`, 现有 ELF 语料统计（notes/xmnpu-guard.md §3） | M | P1（对齐/守卫）P2（ABI 扩展） | 守卫：`.k_info` 非 24 报 `ELF_INFO_SIZE_8`；`.k_text` 对齐/大小报 `ELF_TEXT_*`；`.k_arg` 奇数大小报 `ELF_ARG_SIZE_ODD`；ABI 位域/对齐按 whitespace 规则检查。 |
| 15 | 异步/流水/常驻 runner | P3 才引入异步/流水/常驻 runner；当前 loader/runner 无 async event、无跨 stream 同步验证；现有图 `--split-nodes`、TMA box<128KiB、`n>4096` 跳过等规避手段在 baseline 中还需 P3 消除。 | `notes/xmnpu-general-compiler-roadmap.md:72`, `notes/xmnpu-fsr402-full-chain.md:200-314`, `notes/xmnpu-kernel-graph.md:110-128` | H | P3（设计）P2（保守默认） | 守卫：不把异步调度当前置；plan 中未验证调度属性 WARN/ERROR；P3 再补流水/常驻校验规则与豁免表。 |
| 16 | 图数量/失控执行 | 基线有 102 个 plan、226 个 ELF、3671 个 kernel；节点数/图规模增长时无静态资源上限检查；无界循环只靠控制流守卫。 | 语料统计（notes/xmnpu-guard.md §3）、`tools/xmnpu_loader.py` 配额 | M | P1（守卫上限）/P2（预算） | 守卫：plan 节点数/ELF 大小上限 sanity（可调常量），报告计数；不执行代码。 |
| 17 | 大图/单次 instantiate 上限 | `libxnumd` 的 `midaGraphInstantiate` 实测边界：compiled **7081** 节点 / **1,622,452** arg-bytes OK，**7082** / **1,622,560** FAIL；合成 8000 节点单 buffer OK、多 buffer 6000 崩（多资源叠加）。旧 runner inspection n=11020 分配 1.94 GB 致 SIGABRT，已加 `--no-inspect`；大图必须 `--split-nodes 3000` 分段（e2e 在 plan>4096 自动加）。guard 只告警、不改写 plan。 | `notes/xmnpu-fsr402-fast.md:277-286`, `tools/xmnpu_e2e_model.py:2244-2247,2324`, `notes/xmnpu-guard.md §9.24.1`, `notes/xmnpu-runner.md`（图规模上限与自动分段） | S（单次 instantiate 可能崩设备） | P1（守卫 WARN/分段联动）/P3（消除分段规避） | 守卫：`PLAN_LARGE_INSTANTIATE` 在 >4096 节点报**非阻断、不可豁免 WARN**；>7081 消息明确超过已观测单次 instantiate 上限；preflight `--fail-on-warn` 时 rc=1；合法大图不判硬错，但必须分段执行。 |
| 18 | gather 线程块/K 上限 | stock `gather*TmaSt` 功能硬上限 **K≤64**：K=63/64 PASS；K=65/66/80/96/128 FAIL；把 `block_y` 拆到 64/32 的分块变体仍 FAIL。stock launch `block={32,K,1}`，K=112 时 3584 线程>2048。tinyyolov2 fallback `_POOL_GATHER_K_MAX=112` 产生 835 个 `gatherHalfTmaSt` K=112，首段真机 rc=8；修为 64 后新 plan 12,250 nodes K>64=0。 | `notes/xmnpu-mvs-probe.md:24,134-135,294`, `notes/xmnpu-lowering.md:319-325`, `notes/xmnpu-guard.md §9.25`, `tools/xmnpu_guard.py`（E_GATHER_THREADS/HOST_GATHER_THREADS） | S（设备运行失败/挂死风险） | P1（守卫 fail-closed） | 守卫：`E_GATHER_THREADS` hard 不可豁免，命中 `gather*TmaSt` 且 threads>2048、block_y>64、u32 槽 2/5 的 K>64 或无法证明 K≤64 时拒绝；host 同规则报 `HOST_GATHER_THREADS`；不因 `--allow-waiver`/`--lax` 放行。 |

## 2. 证据冲突/历史更正（防止回归）

1. `notes/xmnpu-isa-draft.md:23-31` 的“分支目标 = PC+8+imm”假设已被 `notes/xmnpu-isa-vmem-alu.md:21-24`
   与 `notes/xmnpu-asm.md:134-146` 的实测/回填逻辑推翻；守卫必须按 **PC + sign_extend(imm20)**。
2. `notes/xmnpu-toolchain-status.md` 早期版本未列 `512/524/602` 未解项；§16 更新后已在缺失清单中，
   以 `notes/xmnpu-isa-vmem-alu.md:145-150/297-302/390-505` 为准。
3. 旧 loader 文档 vs 现行 `tools/xmnpu_loader.py` 的硬规则以代码为准（guard 只做静态子集：
   ELF 结构/指令白名单/CFG/ABI/plan，不做设备运行时检查）。
4. TMA `P1/P2` 的 W/R 维（`copy2d` 的 `src_row`）不能按“零维占位/空 stride”理解：0 是零间距
   广播语义，既有真机验证只覆盖非零 stride（基线 569826 条 TMA 中零值=0）；`PLAN_TMA_ZERO_DIM`
   为 hard ERROR，不因 copy2d 特例放行（`notes/xmnpu-guard.md §9.9`、`notes/xmnpu-multiblock.md:55-121`、
   `notes/xmnpu-exact-conv.md:73,151`）。
   **2026-12-23 真机补充（int8 xpad）**：即使 `P1/P2` 非零，TMA box 宽度也被其张量宽
   （`p1[0]/p2[0]`）截断；`copy2d` 的 `src_row=1, copy=678` 实测每行只写 1 字节，并非
   行广播。非对称 copy2d 必须满足 `src_row>=seg_max && dst_row>=seg_max`，否则每行搬运
   被截短；graph compiler 已将该条件设为硬拒绝（`notes/xmnpu-int8-p1d-status.md §19`、
   `notes/xmnpu-layout-ops.md` §4）。`P1[0]=0` 的零 stride 广播仍属未验证，守卫继续拦截。

## 3. 守卫白名单/豁免依据摘要

- 既有 ELF 语料（`artifacts/` 下 226 个 ELF，其中 225 个可解析；`xnumd_elf_rel.elf` 节头越界、
  `elf00_nokernel.elf` 无 kernel）和 102 个 plan 是**基线**。守卫的指令 family/b4/mode 白名单、
  缺失 ELF 豁免、负例 `p_cycle.plan` 豁免均有明确文件名+哈希+原因（见 `tools/xmnpu_guard.py` 常量和
  `notes/xmnpu-guard.md` §3），不是按目录整体放行。
- 任何新产物/新指令编码/新 ABI 必须带实测证据更新白名单；否则 strict 下 ERROR。
- 设备别名 `convSplitHW.elf` → `artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf`
  （SHA-256 `1c11d990910eac79e1b238e7aef3fb4d125feeeb8cb9bcee6782200fafe3a5e8`，kernel `convSplitHW`）
  为由证据的精确别名：仅解析文件名，仍须通过基线 pinned SHA 才能豁免 policy findings。

## 4. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/xmnpu_guard.py scan artifacts --summary
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
# P1 预检入口（plan + ELF 组合；别名默认启用）：
tools/mlvenv/bin/python tools/xmnpu_preflight.py <plan.xkg...> <elf...> --allow-waiver --summary
tools/mlvenv/bin/python tools/xmnpu_preflight.py <plan.xkg...> <elf...> --summary  # 仅基线 policy findings 可剩
```
