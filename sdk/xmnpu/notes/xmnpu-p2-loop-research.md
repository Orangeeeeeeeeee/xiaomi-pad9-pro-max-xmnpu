# P2 内核循环 / TMA-in-loop 调研、模板草案与接口评审（kc-elem，2026-12-22 03:20）

任务：为 P2（通用内核代码生成/多 tile·多行）评估「内核内计数循环」与「节点内多 tile」
可行路线，给出离线证据、guard 模板草案、最小真机探针清单，并回复 kc-ir 的
`notes/xmnpu-p2-tileir-interface.md` 评审 5 问。**未改任何 tools 源码（除本笔记与新测试的
R 守卫属 task-59 收尾）；未触设备；所有真机探针待 lead 放行。**

## 0. 结论（可直接用于排期）

1. **当前唯一真机验证的多 tile / 多行机制仍是 plan 级**：TMA 静态描述符
   `P1={W,R,1}, P2={W,R,1,1}, P3={W,1,1,1}` + `dispatchDim[0]=R`（每 block 一行）+
   多节点/`subbuf` 别名（TileIR §9 宽行列向分 tile 已验证路径）+ 既有 stock 模板。
   本任务不改变这一保底路径。
2. **stock 确有「标量计数循环 + TMA load/store」**（语料 1478 条含 TMA 回边；最短循环 8 words：
   `a00 → sync(1,0,0,4) → a20 → d00/d00 → d4c/02`；见 §2），但循环控制依赖
   **未解码的 `d00` 标量族**、特殊 sreg（s247/s250 等）、`d02` 流与 `d4c/d44/d54` 条件语义，
   且 `d00` 在 kc-isa2 与 kc-asm 记录中均为"未解"（`notes/xmnpu-isa-vmem-alu.md` §9.4/§10.5、
   `notes/xmnpu-asm.md` 注 3–4）。**在 kc-asm 解码并由 kc-guard 定模板之前，不得生成任何
   内核内循环（fail-closed）。**
3. **不依赖循环的替代路线（优先建议）**：**单节点内静态展开多 TMA 描述符**——一个 block 用 k 组
   描述符/窗口 + k 次静态 `a00→ALU→a20` 处理 k 行（或 k 个列 tile），`dispatch` 降为 ceil(R/k)。
   无需分支/计数/TMA 坐标推进解码；stock `unaryABSFloat`（8 个窗口槽 T=0..7 静态展开、无回边）
   是同类先例（但注意 multiblock 勘误 §7.1：旧语料对多行映射的解释已被修正，8 槽映射需重新核对）。
   需要的改动：`subbuf` 已能给偏移别名 VA（`xmnpu_kgraph_run.cpp:1229-1236`），
   runner 已支持 `va5:HEX:NAME`（raw 64B 描述符，VA 补丁于 0x15）与 `tma:`；内核侧需多描述符
   参数槽/绑定配方（kc-asm）+ 新 guard 模板（kc-guard）+ 本地仿真。风险中等，但比循环可控。
4. **档 A（ALU-only 常量计数循环）不减少 plan 节点数**（只减指令/ELF 体积/循环迭代）；对 M1
   大图 `instantiate ~7081` 节点上限痛点帮助有限。建议顺序：
   **静态多描述符（若可行）> 档 B TMA-in-loop > 档 A**；档 A 可在沙箱先出 DSL/编码草案。
5. 接口评审结论见 §6（接受 kc-ir 的 A/B 分工；模板建议新名而非复用 `counted_loop_v1`；
   多行固定 rpb+尾节点策略在静态 shape 下够用，但**必须有节点内多行机制才减节点数**）。

## 1. 背景与验收口径（来自 task-52/route map/kc-ir 接口稿）

- kc-ir 需求数据（`notes/xmnpu-p2-tileir-interface.md` §1）：mobile plan 11,380 节点
  （DemoAdd 9696 + convSplitHW 1583）、tinyyolov2 12,250（DemoAdd 7762 + conv 1060 + gather 3428）、
  densenet 8,042、googlenet 5,283；`midaGraphInstantiate` 经验上限 ~7081 节点 → 目前靠
  `--split-nodes 3000`。收益最大的是逐点多行循环（DemoAdd 占 63–85%）与生成式 Conv/GEMM。
- 当前 guard 只允许两类模板（`tools/xmnpu_guard.py:2582-2650`）：
  - `counted_loop_v1`：**仅** stock copyKernel/fillKernel 计数循环骨架；前缀 15 words 必须精确等于
    `TEMPLATE_COPY_PREFIX15`；meta 必须 = `TEMPLATE_COUNTED_ABI/INFO/ARG`；body 只允许
    copy（3 words：load,sync,store）或 fill（5 words）；`d44/02` 只允许 idx15、`d4c/02` 只允许
    ep-1；其它分支一律 TEMPLATE_CONTROL 拒绝（guard.py:3774-3969）。
  - `tma_pointwise_v1`：单 tile 无循环 TMA 点式骨架（TMA load→`d60/01 b5l=4`→compute→store→
    SYNC7+SYNC3；允许 sync 配方集合 `(1,1),(2,1),(0,3),(2,3),(1,7),(1,4)`），**禁循环**。
- 结论：新循环/TMA-in-loop 必须走**新模板名** + host 结构校验 + 单次真机探针，不能塞进
  `counted_loop_v1` 或 `tma_pointwise_v1`。

## 2. stock 语料证据（离线扫描）

脚本：`/tmp/kc_elem_work/tmaloops.py`、`loops.py`、`mydis.py`（读
`artifacts/mac-analysis/kernels/*.elf`，66 ELF/686 kernels，排除 `xnumd_elf_rel.elf`；用
`tools/xmnpu_elf.py` 解析 `.k_text` + `tools/xmnpu_decode.py` 反汇编）。

- 回边类型统计：`JMP/02` 1248、`BR.LOOP/02` 811、`BR.COND/02` 362；含 TMA 指令的回边 1478
  （`JMP/02` 且 a00+a20：730；`BR.LOOP/02` 且 a00+a20：245+67；`a00` only：120+15；…）。
- 最短 TMA+BR.LOOP 循环（8 words，313 个候选中的最短形态）：
  - `elf17_concatFloat_TMA_block_0.elf` `concatFloat_TMA_thread` loop idx 180..187：
    180 `602/14`（v6 更新）→181 `a00 b4=0x30 low=0x01106000 reg=6`（u8，槽 T=6?，
    SMEM 基址字 0x6000）→183 `d60/01 b5l=4`（load wait）→184 `a20 low=0x01107000 reg=6`
    （store 到 0x7000 槽）→185 `d00/06 r=37 low=0x25` →186 `d00/14 r=250 low=0x23025`
    →187 `d4c/02 reg=250` 回 180。
  - `elf50_rotate90KernelFloat.elf` `rotate90KernelFloat` loop 272..279（f32 版）：
    272 `a00 b4=0x00 low=0x04108000 reg=10` →273 `d60/01 b5l=4` →274
    `a20 low=0x04109000 reg=10` →275 `d00/06 r=36 low=0x16024` →276 `602/14 r=9 low=0x901b`
    →277 `602/14 r=8 low=0x8011` →278 `d00/13 r=250 low=0x15024` →279 `d4c/02 reg=250`
    回 272；f16 版同骨架 `low=0x2108000/0x2109000`，u8 版 `low=0x1108000/0x1109000`
    （仅 b4/b3 变化；窗口基址字 0x800/0x900/0x6000/0x7000 类）。
  - `elf51_SoftmaxFP16.elf` `SoftmaxOtherAxisFP32` loop 199..205 / FP16 loop 191..197 等。
- 循环骨骼涉及但**未解**的指令（引用既有笔记）：
  - `d00` 标量族：`notes/xmnpu-isa-vmem-alu.md` §9.4/§10.5 明确"d00 仍未形成可靠配方"（探针受
    s1/s6/s7 等隐性占用影响）；`notes/xmnpu-asm.md` 注 3（d00/29、d00/20、d02/13 条件链未逐条解）。
  - 特殊 sreg：s247/s250/s251 等（`notes/xmnpu-isa-draft.md` §4/§5；kc-asm probe_m0e 发现
    s0/s2/s4:s5 隐性占用，写 s247/s250 用 `d20/01` 无效，需 `d20/00`/`d00`/`d02`——语料一致）。
  - `d02/06` 流读：copyKernel 循环内每轮读 `[0x6000]/[0x6002]/[0xa004]/[0xc004]`；额外读会挂
    （kc-asm probe4）；`d02/13` 读循环计数。流语义与 TMA 描述符参数槽的关系未解。
  - 分支：`d4c/02` PC 基址有动态探针证据（`notes/xmnpu-phase0-runtime-validation.md`：-10→-9 改
    输出、+2 早退）；`d44/d4c/d54` 统一 PC 基址在 `tools/xmnpu_asm.py` 已用标签回填并在 stock
    copyKernel 复刻中逐字节等价，但 `notes/xmnpu-isa-ctrl-sync.md` 与 `notes/xmnpu-isa-vmem-alu.md`
    §9.4 对 d44/d54 基址仍有"未正式确认/已排除 next-PC"表述——**kc-asm 需给最终口径**。
- stock 静态多 tile 先例：`elf56_unaryABSFloat.elf`（`unaryABSFloat`，无回边）：
  8 个窗口槽 `a00 r1..r8 low=0x04100000..0x04107000`（T=0..7，0x1000 步进）→一次
  `d60/01 b5l=4`→交错 `702/0a`(ABS) + `a20 r1 low=0x04109000` / `a20 rN` 等→SYNC7/SYNC3。
  说明「一个内核体里静态展开多个 TMA 槽/多组 load-store」在设备上跑通过（旧测量 16KB/0.97ms），
  但槽号 T 与行/列坐标的精确映射受 `notes/xmnpu-multiblock.md` §7.1 勘误影响（旧"WxR 简写"
  结论作废），**若要复用必须用显式 P1/P2/P3 + 新探针重测映射**。
- 回边在循环内带 `a00` 但不带 `a20`（或反之）、`JMP/02` 回边（无计数?）等形态说明语料复杂，
  不可凭模式直接生成。

## 3. 方案对比（P2 多行/多 tile 减节点路线）

| 方案 | 减 plan 节点 | 需新 ISA 解码 | 需新 guard 模板 | 风险 | 建议 |
|---|---|---|---|---|---|
| A. 现有 plan 级多节点（TileIR §9/subub alias） | 否（宽行已多节点；R 行本来就 1 节点=R 行） | 否 | 已有 | 低（已真机） | 保底，继续用 |
| B. 节点内静态多 TMA 描述符（k 行或 k 列/block 静态展开） | **是（k×）** | 否（若多描述符参数槽 ABI 可行） | 新（如 `multi_tma_pointwise_v1`） | 中（多描述符绑定/VA 偏移/参数槽） | **优先验证** |
| C. 档 A：ALU-only 常量计数循环 | 否（只减指令数） | 是（d00 计数/分支） | 新 `alu_loop_v1` | 中 | 沙箱草案，列后 |
| D. 档 B：TMA-in-loop（多行多 tile/GEMM K loop） | **是** | 是（d00/坐标推进/流） | 新 `tma_loop_v1` | 高（真机挂起风险） | 等 kc-asm 解码后探针 |
| E. predication/动态边界 | 是 | 是（mask/select 未验证） | 新模板 | 高 | 暂缓（静态 shape 用固定 rpb+尾节点即可） |

**静态多描述符（B）细节草案**：
- 思想：节点 kernel 内 k 组 TMA 描述符（A/B/C 各 k 个，或每组一个窗口槽 T），静态展开
  k 次「`a00`(槽 t) → wait → ALU → `a20`(槽 t) → SYNC7/SYNC3」，1 block 处理 k 行
  （行 r = k*blockIdx + t）；`dispatch=ceil(R/k)`；行余数用最后一个节点/rpb 或 `ceil` 后
  TMA 越界行零填 + 输出只取有效行（像现有 dispatch>R 越界零填）。
- 描述符 VA：行偏移 `t*W*elem`；plan 可用 `subbuf` 别名（`VA=parent.va+off`）或
  `va5:<hex>:<alias>` 生成 raw 64B TMA 描述符；`tma:` 也可若 `subbuf` 名字可直接引用
  （需确认 kgraph_run 的 tma 解析在 subbuf 之后/能查别名 VA）。
- 参数槽：现 V1_ABI 仅 3 个 8B 描述符内联槽（slots 0/2/4）+ 3 u32；需扩展 `.k_arg` 到
  3k 个 8B 槽或 mem 模式参数（`.k_arg` type/mode：mode1 mem 打包），以及内核里 `c00/50`/
  `c00/20` 绑定多个描述符的配方（stock DemoAdd 只有 3 个；更多需 kc-asm 实证）。
- 窗口资源：DSMEM 128KB/shared 0x20000；每槽 tile 2KB(f32)/1KB(f16)/512B(u8)；
  k 行 A+B+C 需 `3*k*tile` ≤ 可用窗口，k≤8 对 f32 为 48KB（stock unary 用 8 槽，先例支持）。
- guard 模板校验点：精确前缀/metadata、每组槽号 T 的静态顺序、sync 配方、无分支/循环、
  `.k_arg` 槽数/描述符数量一致、k/槽/窗口边界。

## 4. 新模板草案（供 kc-asm/kc-guard）

### 4.1 `alu_loop_v1`（档 A，常量计数；沙箱）
- 前缀：沿用已验证的 TileIR/stock 前缀（或 stock DemoAdd 前缀 words[0:55] + 必要 prologue），
  但**计数初始化**必须用 kc-asm 解码后的精确序列（候选：`d20/01 sreg,count` + 已解码的
  递减/比较 `d00/<subop>`；不得凭猜测发 d00 字段）。
- 循环体：仅允许已验证 vreg ALU（`602/00,01,02,03,14,1a,31` 等）、vreg 偏移 `602/14`、
  sync 配方（已证 `(1,1)` 等）；禁止 TMA、禁止 `d02` 流读、禁止嵌套/条件分支。
- 回边：`d4c/02 reg=0xfa`（s250 计数）PC 基址；必要时 `d44/02 reg=0xf7` 早退（count==0）。
- 约束：循环次数为编译期常量（1..1024?）；循环体 ≤64 words；迭代无依赖（或静态展开重命名）；
  guard 校验计数初始化/回边寄存器/目标/sync/op 白名单。
- 现状：**不可生成**——d00 计数指令语义未定；等 kc-asm。

### 4.2 `tma_loop_v1`（档 B）
- 在 `alu_loop_v1` 基础上允许循环体内：`a00`（槽 T 与偏移 vreg 初始化/更新）→ `d60/01 b5l=4`
  → `d60/02?`/sync → ALU → `a20` → `d60/01 b5l=7` + `d60/02 b5l=3` → vreg 偏移更新
  （`602/14`）→ 回边。
- **关键未决**：循环迭代如何推进 GMEM 坐标（stock 通过 TMA 描述符/坐标寄存器/流；现 TileIR 的
  `P1/P2` 静态行映射靠 dispatch，循环内重复 a00 是否会重读同一行/同一 tile 取决于 T 槽与
  vreg 偏移更新语义）——必须由 kc-asm 静态解码 + 探针 `P-L2` 验证后再写模板。
- 约束：描述符静态（不在循环内重写）；循环次数常量；只允许已证同步配方；禁止 d02/d54 等。

## 5. 最小真机探针清单（全部待 lead 放行；每项单次、持锁、timeout、健康前后检查）

| 探针 | 目的 | 规模/输入 | 预期 | 前置 |
|---|---|---|---|---|
| P-M1 静态多描述符（k=2 行） | 验证 1 block 2 行（2 组 TMA 描述符/窗口静态展开） | 1 node，R=4→dispatch=2，f32 add const；行1/2 用不同常量或不同数据；输出 4 行 | 每 block 产 2 行、逐字节=numpy | kc-asm 给多描述符数据槽/绑定配方；kc-guard 新模板；新 ELF provenance |
| P-M2 静态多列（k=2 列 tile） | 宽行 1024 用 1 节点 2 槽（对比现有 2 节点） | W=1024,R=2,f32 affine；2 槽 T; dispatch=2 | 与现有 wide 2-node 结果一致 | 同 P-M1 |
| P-L1 档 A 计数循环（无 TMA） | 验证常量计数循环（count=4，v1+=1） | 1 block，1 word 输出=4；mutate count 3 得 3 | out=count | kc-asm 计数指令解码 + `alu_loop_v1` 模板；先用本地 interpret 无（循环不可仿真）→ 直接真机最小 |
| P-L2 档 B TMA-in-loop（2 次迭代） | 验证循环内重发 TMA/坐标推进 | 1 block ×2 行，desc R=2，P1/P2/P3 显式，core loop 2 次 load→ALU→store | 两行分别正确 | kc-asm 坐标推进解码 + `tma_loop_v1`；先静态核查 + 可能先 1 次迭代（退化=单 tile） |
| 已有 wide c30/c31 | TileIR §9 宽行列向多节点真机 | 已排队（scripts/run_device.sh） | 逐字节 PASS | lead 队列放行（非本笔记新增） |

每个探针执行纪律（按 `AGENTS.md` §2）：先离线静态/guard/必要仿真→报 lead→持
`/data/local/tmp/fsr4_npu/.devlock` flock→外层 timeout（≤30s）→捕获 stdout
`StreamSync/DeviceSync` 与输出→失败立即停并离线分析，不批量试错；不写系统分区；健康前后
检查 `su -c id`/boot_id/uptime/devlock。

## 6. 对 `notes/xmnpu-p2-tileir-interface.md` 的评审意见（回 kc-ir）

**总评**：接口 A/B 与分工清晰，接受；但需把"未验证的循环/TMA 更新"在 lowering 侧 fail-closed
并与 guard 白名单对齐。逐项：

1. **① 命名/位置**：接受新 `tools/xmnpu_tilegen.py` 作为 TileProgram 前端/后端编译入口
   （`TileOp/TileEmit/TileBackend/plan_tiling/T.serial` 都在此文件）；内核字生成、ELF/canonical
   key、`interpret` 的低层仍调用 `tools/xmnpu_tileir.py`，不要复制编码。kc-ir 只写
   `xmnpu_tilegen.py`/lowering hooks；`xmnpu_tileir*.py` 归我。我可以先出 loop DSL/emitter
   patch 草稿（沙箱）发你评审，不并发改共享文件。
2. **② 档 A 是否先行/模板名**：**档 A 不是 M1 节点数痛点的解**（只减指令数/ELF 体积），建议
   优先做不依赖新 ISA 的「静态多描述符/多 tile」；档 A 可先做 DSL 与常量展开语义。模板名：
   **新建 `alu_loop_v1`**（尤其**不要复用 `counted_loop_v1`**：guard 里它是 stock copy/fill
   专用骨架 + meta 精确匹配 + body 仅 3/5 words；也**不要**复用 `tma_pointwise_v1`）。
   档 B 用 `tma_loop_v1`。
3. **③ 固定 rpb + 尾节点策略**：静态 shape 下足够（不需要 runtime predication；余数用较小
   rpb 的尾节点）；但注意两点：**(a)** 当前每节点已覆盖 R 行（dispatch=R、每 block 1 行），
   rpb>1 只在"节点内核内多行（循环或静态多描述符）"成立后才减节点数——纯 lowering 的
   rpb 分组在没有内核支持时只是换种 plan 级展开；(b) 每个 rpb 需要不同 ELF（或 kernel 参数化），
   rpb 取值集合要收敛（如 1/2/4/8/16 + 尾块 1..15），避免 ELF/白名单爆炸。
4. **④ 探针与 DSL 归属**：P2.1 档 A 由我先在沙箱起草 `xmnpu_tilegen.py` 的 `T.serial`
   编译期展开（count 常量、`i` 归纳变量可作偏移/槽索引）、canonical key 含
   (unroll/count/step/loop_mode)；循环内 TMA 在坐标推进未证前编译期拒绝
   (`E_TILE_LOOP_TMA_UNVERIFIED`，lowering 回退 plan 级)。kc-asm 主责计数/TMA 指令语义与
   真机配方；kc-guard 主责 `alu_loop_v1`/`tma_loop_v1`/`multi_tma_pointwise_v1` 契约；lead 排期放行。
   `LoopSpec` 建议加 `mode: "unroll_static"|"counted"|"tma_counted"`，首版默认
   `unroll_static`（等价于静态展开，不需要新 ISA，但节点数仍为 1 节点多 tile！——其实
   静态展开多 TMA 槽可算 mode="unroll_static" 的 B 方案，只是需要多描述符 ABI）。
5. **⑤ 多行策略**：`rows=100 → 7×16行/block + 1×4行/block` 方向对；但 16 行/block 需要
   16 组描述符或循环（见 §3/§4），先从小 k（2/4/8）探针；若静态多描述符验证通过，
   **无需 kc-asm 解码 d00 也能把 DemoAdd 节点减 2–8×**（这是 M1 离线/真机最快收益路径）。
   接口 B 建议：`compile_tile_program(...)` 返回增加 `template: "tma_pointwise_v1"|"alu_loop_v1"|...`、
   `need_guard_review: bool`、`reinterpret`/`interpret`、`elf_bytes`/`elf_name`；
   默认 `tile_mode="off"` 保持旧 plan 字节不变；只有 guard 模板就绪的 recipe 才允许
   lowering 自动启用（fail-closed，否则 E_UNSUPPORTED_TILING 回退 plan 级）。
6. 另：`interpret` 需与 numpy 逐元素一致并覆盖尾块/越界行/归纳变量；canonical key 必须含
   loop count/step/unroll/mode 与多描述符 k，避免同 key 不同几何复用错 ELF（现有
   `canonical_func_key` 对宽行已规范化，需要与 loop 字段兼容）。

## 7. 待办与协调

- 待 kc-asm：① `d00` 计数/更新子操作与 s247/s250/s251 条件链的精确语义；② TMA-in-loop 的
  坐标/窗口推进机制；③ 多描述符 `.k_arg`/`c00` 绑定配方（P-M1）；④ d44/d54 基址最终口径。
- 待 kc-guard：预审 `alu_loop_v1`/`tma_loop_v1`/`multi_tma_pointwise_v1` 模板与 ELF 生成校验。
- 待 lead：真机探针排期放行（本笔记 §5）；M1 队列中 wide c30/c31 结果回填。
- 我下一步（离线）：`T.serial` 静态展开 DSL 沙箱 + 负例；多描述符静态展开的 host 模拟
  （用现有 TileIR interpret 基准）+ 模板校验清单草稿；不触设备、不改生产文件直到评审通过。
