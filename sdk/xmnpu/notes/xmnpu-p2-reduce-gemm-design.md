# P2 下一步设计草稿：任意 D 归约 与 GEMM/MatMul 生成（离线）

> 状态补记（2026-12-23 08:26，kc-elem）：P-G1 单探针（ELF `9b1b771b…` + count1 plan `463ccf1e…`）
> 经 lead 批准仅 count=1 单次真机窗口，2026-12-23 08:14 实测 **FAIL**（runner rc=8，
> `LaunchGraphAsync=0 StreamSync=10 DeviceSync=10 (3806.604 ms)`，无输出；设备健康、boot_id 不变；
> 失败即停未重试，count2/3 未跑）。该 ELF/plan 已交 kc-guard2 冻结不再复用；此前“P-G1 未运行”
> 的假设作废。结果/离线线索/无回边静态展开对照方案（S1/S2/S3）与 gemm_v1 替代路径（静态展开+row_fallback/
> stock 1x1 conv 混合）见 `notes/xmnpu-p2-gemm-probe.md §8–§10`。动态 count 循环/共享 stock-unary+TMA 骨架
> 仍待根因（与 v3a FAIL 同源风险）；新 ELF/plan 须经 guard 登记与新窗口批准，不触设备。

> 状态：**设计草稿（2026-12-22 13:05，kc-elem）**。仅方案/事实核对，未改生产代码、未触设备。
> 输入：`notes/xmnpu-p2-gen-capability.md`（能力矩阵）、`notes/xmnpu-tileir-reduce.md`、
> `notes/xmnpu-tileir-v1.md`、`notes/xmnpu-p2-probes.md` §8/§9、`notes/xmnpu-p2-loop-semantics.md`、
> `notes/xmnpu-p2-tmaloop.md`（task-87/93）、`tools/xmnpu_tileir.py`（canonical key/rowparam emitter）、
> `tools/xmnpu_graph_compiler.py`（buf/alias/copy2d/init）、`notes/xmnpu-p2-tileir-loop.md`（kc-ir 接口）。

## 0. 结论摘要

1. **任意 D 归约**（`reduce_anyd_v1`，组合式，不依赖新硬件语义）可先落地：
   - 输入 X[R,D]（f16/f32，行主序）→ 每行 D 任意（D>512 分 `C=ceil(D/512)` 块，C≤512），
     **不新增内核**：用已有 `tile_reduce`（C 块并行）+ `tile_pointwise` 树形合并 C 个部分和；
     D%512≠0 的尾部通过"身份元填充"（sum/mean=0，max/min=±FLT_MAX 有限常数）处理。
   - 预期新 ELF：`tile_reduce` 的 canonical key 目前包含 `rows/stride_a/stride_c`，任意 D 会为
     每个新 `stride_a=Dp` 产生新 ELF（需 kc-guard2 复核 SHA）；合并用 `tile_pointwise` 的
     width/rows 也依 R 产生新 ELF。可选后备：reduce 增加 opt-in 规范化（body 不含 stride）。
   - 本地即可实现/测试（numpy 参考按"块内 9 级树 + 块间树合并"固定次序）；真机按窗口单次。
2. **GEMM/MatMul**：近期无新硬件语义时只能维持 stock 1x1 conv（f16、OC≤511/512%OC==0）或
   组合式原型；**通用生成式 GEMM 依赖 TMA-in-loop 修复（task-93 P-L2a v2）**。
   推荐目标路线 `gemm_v1`（K-loop 外积累加）：
   - 一个 block 负责 C 的一行 m × N=512 列 tile：A 行一次 TMA 载入 A 窗口（K≤512），
     K 循环内从 A 窗口用 `movi_v(9, off)`+`a00 T=9` 的**同址广播**（rowparam 已验证 09:53 真机）
     取 `A[m,k]` 广播到 512 lanes，同时 TMA 载入 B 第 k 行到 B 窗口（循环内 TMA + 偏移推进），
     `vC += vA*vB`（f32 无 FMA：分离 mul/add 舍入）；循环收尾 `a20→SYNC7+SYNC3` 接后缀 store。
   - 关键未证/前置项（按风险排序）：
     (a) **TMA-in-loop 修复**：完整 TMA setup（cfg 26 words + f00/f10）见 task-93；
     (b) **ABI 槽位冲突**：3 描述符用 slot0/2/4，而 counting loop 的 count 必须是 u64@slot4
         （copyKernel 语义，slot8/u32 变体 StreamSync=14 失败记录）；需新 ABI 方案（见 §3.4）；
     (c) **动态广播偏移**：循环内 `v9` 均匀步进（INT_ADD 全 lane 同值）需探针 P-G1；
     (d) 性能：单 block 每 k 读 B 行（2KB），M 小并行度低；后续 split-K + 合并 / M_tile 复用。
3. 建议实施顺序：N0 `reduce_anyd_v1` 本地实现+测试（可立即做）→ N1 真机窗口 →
   G0 离线探针/生成器（等 task-93 v2 设计/PASS）→ G1 `gemm_v1` 最小 K=2 验证 → G2 形状/性能。
   conv1x1 回退在 `gemm_v1` 真机 PASS + guard 模板 + 性能测量前不动。

## 1. 现状事实（与本设计相关的硬约束）

| 项 | 事实 | 来源 |
|---|---|---|
| `tile_reduce` v1/v2 | 固定 512-lane 行内归约（9 级 C 窗口移位 fold），每 block 一行、`dispatch=R`、`rows×512=n`；kind sum/max/min/mean，f16/f32 in/out；`p6` 为 mean 的 f32 标量槽；输出 `stride_c` 任意（可>1，1 标量/行）；14 个 ELF 真机 PASS（含 `stride_a=600`/`stride_c=3`） | `notes/xmnpu-tileir-reduce.md` |
| reduce canonical key | 含 `rows/stride_a/stride_c/params`；`tile_pointwise` 宽行（width>512）才规范化为 n=512,rows=1,width/stride=512（旧窄 key 不变） | `tileir.py:2253-2285` |
| rowparam 广播 | `movi_v(9, 0x2000+4*idx)` + `a00 low=(b3<<24)\|0x100000\|(9<<12)`：T 字段选偏移 vreg，9 号 vreg 全 lane 同值→a00 读同一 SMEM 地址并广播 512 lanes；**真机 PASS**（v2 c15-c20 及 row-fallback 09:53） | `tileir.py:1283-1292`、`notes/xmnpu-p2-rowfallback.md`、`notes/xmnpu-p2-probes.md` |
| TMA 描述符 | 3D：`P1={stride,R,1}`、`P2={stride,R,1,1}`、`P3={box,1,1,1}`（box 宽度，单位元素；尾块截断 load/store）；`stride/R≤65535`；多行 box (`P3[1]>1`) v2c 失败；无 runtime 坐标/advance 语义证据（P-L2a 原设计 advance 未执行到） | `notes/xmnpu-tileir-v1.md`、`notes/xmnpu-tileir-v2b.md`、`notes/xmnpu-p2-probes.md` §7/§9 |
| TMA 触发/setup | stock DemoAdd/TileIR `t_add_f32_512`：每描述符 bind(2)+cfg(18..22)+`f00@34`/`f10@95`；无 `c00/30`；3-desc slot0/2/4 对应窗口 0x0000/0x2000/0x4000；P-L2a 缺 cfg+f00/f10 导致 c 全零（12:15），task-93 v2（kc-asm）补齐中 | `notes/xmnpu-p2-tmaloop.md` §6、`notes/xmnpu-p2-loopgen.md` §11 |
| 计数循环 ABI | copyKernel 骨架：count u64 必须位于 **slot4**（`d02/13 0x6004` 读、`0xc004` 更新、`d4c/02` 回跳、`d44/02` 早退）；slot8/u32 变体真机 StreamSync=14 失败；count 由 plan `arg=u64:...`/`ptr` buffer 提供 | `notes/xmnpu-p2-loop-semantics.md` §2、`notes/xmnpu-p2-probes.md` |
| V1 ABI 槽位 | `[0x0300,0x0302,0x0304,0x0206,0x0207,0x0208]`：desc A/B/C @slot0/2/4 + u32 p6/p7/p8；rowparam 占用 desc1(B) 窗口 0x2000；`param(slot)` 仅 6/7 | `tileir.py`、`xmnpu_tileir_ops.py` |
| GC 缓冲/别名 | `buf NAME SIZE init`，init ∈ {in,out,zero,hex:...}；`subbuf NAME PARENT OFF SIZE`（TMA desc 引用别名作基址）；别名 TMA 基址对齐未验证（rowfallback 行宽 %16 校验 E_ROW_ALIGN；已证明 p 行参数 8/16/24B 偏移特例可用） | `graph_compiler.py:534-575,1140-1200`、`notes/xmnpu-p2-rowfallback.md` §6.1/§6.2 |
| copy2d | GC 原语：`rows/copy/src_off/dst_off/src_row/dst_row/dtype`；W>512 自动分段；行主序任意 stride 拷贝 | `graph_compiler.py:650-722`、`notes/xmnpu-layout-ops.md` |
| tile_pointwise v1 | in/out dtype f16/f32/u8/i8；expr 常量须**有限**（`_validate_expr`: const value must be finite）；`width≤65535`（>512 列向多节点+别名）；`rows=R`、`stride_a/b/c`；expr 可用 `add/sub/mul/min/max` 等 | `tileir.py:310-370,2258-2285`、`xmnpu_tileir_ops.py` |
| stock conv 1x1 | f16、stride1/dilation1/group1/方核、OC≤511 且 512%OC==0；lowering Gemm/MatMul→conv 已用 | `notes/xmnpu-p2-gen-capability.md` §3 |
| 无 FMA | f32 表达式 `(a*ka + b*kb)+bias` 为分离舍入（elem 内核已验证）；GEMM 累加参考须按 `acc = rn(acc + rn(a*b))` | `notes/xmnpu-elem-kernels.md`、`tileir.py` |

## 2. 任意 D 归约：`reduce_anyd_v1`（组合式，不新增硬件语义）

### 2.1 范围

- 输入 X[R, D]（f16/f32，行主序，dtype d∈{f16,f32}），输出 Y[R]（f16/f32，dtype 同输入；先只同 dtype 输出，out=f32/f16 另加）。
- kind ∈ {sum, mean, max, min}，compute=f32（f16 输入先转 f32；sum/mean 保持 f32 树；f16 输入 f16 累加的逐级窄化可选后续）。
- R≤65535（或行分块，见 2.5），D 任意：`C=ceil(D/512)≤512`（D≤262144；更大递归或分块）。
- mean：p6=1/D（f32 标量；最终与树和相乘一次，舍入序与 reduce v2 mean 相同：先树和再乘）。
- 行主序 X；支持 `stride_a`（行跨度≥D，如 D 连续则 =D）输入视图。

### 2.2 图结构（`tools/xmnpu_reduce_anyd.py` 计划）

```
pad(X[R,D], d) -> Xp[R,Dp]   # 仅 D%512!=0 时；Dp=ceil(D/512)*512
  - 填充常量 idt：sum/mean: 0.0；max: -FLT_MAX(-3.4028234663852886e38)；min: +FLT_MAX
  - 实现：分配 Xp（init=zero 或 out）；用 tile_pointwise 常量表达式填 idt（输入用 dummy 缓冲，
    expr = c(idt) 或 mul(c(1),...)? 需验证 expr 只含 const 时 GC/node_func 是否要求 uses_a；
    备选：用 c(idt) + 0*ld(dummy) 强制 uses_a，或对 X 行 + 常量 clamp；实现时本地试）
  - copy2d: X 行 r 的 D 个元素 -> Xp 行 r 前 D 元素（src_row=D, dst_row=Dp, rows=R, copy=D）
  - 若 D%512==0 且 stride_a==D：Xp 直接引用 X（零拷贝）
stage1(c=0..C-1): tile_reduce(Xp_c, partial_c, kind=sum/max/min)
  - Xp_c = subbuf alias(Xp, base=c*512*ea, size=(R-1)*Dp*ea + 512*ea)  # 基址 c*1024/2048B 对齐
  - node: rows=R, stride_a=Dp, width=512, stride_c=1, in/out dtype d
  - partial_c 缓冲独立（每块一个），大小 >= Rb*512*ea（Rb=ceil(R/512)，供合并节点读取）；
    实际 reduce 只写前 R 个标量（offset r*1），其余保持 init=zero/out（合并不读尾部结果）
combine: 对 C 个 partial_c 做树形 elementwise 合并（C-1 个 tile_pointwise v1 节点，log2 深度）
  - 每节点 rows=Rb, width=512, stride_a=stride_b=512, stride_c=512, expr=add/max/min(ld a, ld b)
    （C=1 时跳过）
  - 每节点输出缓冲 Rb*512*ea（只前 R 个值最终有效）；最后 mean 节点 expr=mul(ld last, c(1/D))
状态：先只验证前 R 个输出；中间缓冲尾部为 init 值（0x55/0，有限值，不参与前 R 结果）。
```

- **不新增 ELF 类型**：`tile_reduce`/`tile_pointwise` 已有 v1/v2 代码生成；但 canonical key 含
  `rows/stride_a/stride_c/width`，所以每个新 `(R,Dp)` 组合会生成新 ELF（见 §2.4 选项）。
- **行数/形状限制**：`rows=R` 进入 reduce canonical key（新 ELF per R）；`Dp` 进 `stride_a`
  （新 ELF per Dp）。若模型多 shape，ELF 数量线性增长；可接受（静态 shape）但 SHA 入册多。
- **合并节点的 `rows=Rb,width=512`** 是对 partial 缓冲（长度 n_pad=Rb*512 元素）的 2D 视图；
  `stride=512`、TMA box=512，走已验证 v1 窄行模板；只使用前 R 个值 → 尾部 init 值有限且被丢弃。
  若 R≤512 且想省缓冲，可令 rows=1,width=R（但 canonical key 仍含 width=R → 新 ELF且 TMA box=R 非 512，模板允许 width≤512）。

### 2.3 参考语义（numpy，与设备逐字节对齐）

- 每块 c：对 512 lanes 按 9 级树 fold（shift=1,2,…,256）：`S_k[i]=op(S_{k-1}[i], S_{k-1}[i+shift])`，
  输入 lane = Xp[r, c*512+lane]（尾块填充 idt）→ 结果 `p_c[r]=S_9[0]`（f32 每级舍入；f16 输入先扩 f32）。
- 块间：按平衡二叉树次序合并 p_c[r]（C 不是 2 的幂时，按顺序贪心成对/补 idt 再合并，固定规则；
  建议：把 C 补齐到 2^k（补 idt），按相邻配对层级合并，使次序与 C 无关的确定树序）；
  合并每步 f32 round。
- mean：最后 `out = rn_f32(sum_tree * f32(1/D))`，再窄化到 out dtype（f16 744/0c RNE）与 reduce v2
  mean 的 p6 处理一致；参考记录 1/D 的 f32 值。
- max/min：`max(±FLT_MAX, ...)` 对有限输入等价恒等；NaN/Inf 输入不支持（文档声明，有限性由模型保证）。
- 该顺序与"单 512 长行 tree"不同，参考必须按上述两阶段树序，测试固定种子逐字节比较。

### 2.4 冲突/待验证点与后备

1. **ELF 爆炸/守卫**：新 `(R,Dp)` 产生 14→更多 ELF，每个需 kc-guard2 SHA 入册；
   后备 A（推荐评估）：`tile_reduce` 的 canonical key 对 `stride_a/stride_c/rows` 做 opt-in 规范化
   （kernel body 不依赖 stride，仅 TMA desc 参数变化；rows 不影响 body），使同 dtype/kind 共用 1 个 ELF；
   注意：现有 14 个 ELF 名称/字节是已入册/测试断言（重 emit 逐字节一致），改动必须**仅对新 flag 生效**
   或保持旧 key 路径完全不变；需与 lead/kc-guard2 确认。
   后备 B：先用现有 stride_a 特例（512/600）不覆盖任意 D，不够；不可取。
2. **tile_pointwise 常量填充节点**：`_validate_expr_v1` 要求 const 有限；`c(±FLT_MAX)` 可行；
   需确认 GC `tile_pointwise` 在 expr 不含 `ld(a)` 时仍要求/允许输入 A（可给 dummy 缓冲或
   `mul(c(idt), c(1))`；若校验要求 uses_a，用 `add(mul(ld(dummy), c(0.0)), c(idt))`，注意
   `ld(dummy)*0` 对有限 dummy 为 ±0，加 idt 精确；dummy 输入可复用 X/Xp 同形或最小缓冲）。
   max/min 时 `0*ld` 对 NaNs 不适用（X 有限声明）；`-0`+idt 结果对 idt=0 为 +0/±0，sum identity 用 +0，
   写 `c(0.0)` 即可（不用 dummy 乘零时若 allowed 更简单）。实现时本地验证 interpret 输出。
3. **copy2d 填充/拷贝**：copy2d 的行主序任意 stride 已有 layout_ops 使用；需要确认 `copy=D`
   很大（>1024）时自动分段与目标 buffer 长度（Xp 需 `R*Dp*ea`），并验证 dst 非 16B 对齐行宽
   （Dp 是 512 倍数→行跨度对齐；Xp 基址对齐）。
4. **partial 合并的位级次序**：块间树合并固定为补齐 2^k 的相邻配对；参考同序；避免设备实现
   （tile_pointwise 顺序组合）与参考差异。合并树深度 log2(C)≤9；节点数 C-1。
5. **内存**：partial 缓冲 C × Rb*512*ea ≈ C*R*ea（例如 R=2560, C=4, f32 ≈ 40KB），Xp=R*Dp*ea
   （Dp≈D+尾垫）；可接受；若 R 大/多图则 Cs 复用/arena 由 GC 管理（GC pack_arena 可能存在）。
6. **D≤512**：C=1；仍需 Xp 填 idt + copy（或直接 copy 到 [R,512] 缓冲）后 1 个 reduce；
   等价于当前 reduce 的调用方 padding 责任，现在由 helper 自动生成。
7. **真机**：全部使用已在白名单的 reduce/pw/pointwise 模板 ELF 的**新 SHA**（因 R/Dp 进 key）→
   需预生成 ELF 清单给 kc-guard2 复核；真机单次窗口按 lead 放行。若沿用已有 14 个 ELF 的
   `R/stride` 组合（如 R=2 等旧测试）则无需新 SHA；新 shape 必有新 ELF。
8. **不做**：跨行（沿 R 维）任意归约、i8/u8 归约、f16 累加 f16（除现支持）、动态 D。
   行维归约（如 ReduceMean axis 0/2 等）通过布局转置 + 本 helper 或 conv/GAP 路线另行评估。

### 2.5 R 分块（R>65535 或控制单 node rows）

- 若 R>65535：按行带切（每带 Rb≤65535 行），每带独立走 §2.2，输出连续；plan 节点数 ×ceil(R/65535)。
- 若 R 与 `Dp` 使输入缓冲超出单 node 地址/TMA 容量：按行带切，带内 `base` 偏移
  逐带调整（子缓冲别名，偏移 `band*Rb*Dp*ea` 16B 对齐）。

## 3. GEMM/MatMul 生成：`gemm_v1`（K-loop 外积累加，依赖 task-93）

### 3.1 目标与形状

- 计算 `C[M,N] = A[M,K] × B[K,N]`（+可选 bias/激活后可链 tile_pointwise）。
  - A 行主序 [M,K]，B 行主序 [K,N]（常量权重可编译期 prepack；动态 B 需先 transpose 或布局约束）。
  - dtype：f32/f16（f32 输入 f32 累加；f16 输入推荐 f32 累加，输入加载 758/02 转 f32；f16 累加可选）。
  - 分块：N_tile=512（列 tile；尾列 prepack 填零/单独 width 配置），K_block=512（A 窗口容量：
    512 f32=2KB；若 M_tile 行则 M_tile*K_block*4≤8KB → M_tile≤4 for K=512）；
    v1：`M` 行映射 blocks（dispatch=M 或 M×Ntiles），K≤512 单循环；K>512 外层 K 分块（见 3.3）；
    M>65535 行分块（行带节点）。
  - 精度：无 FMA → 每 k `t = rn(a_k * b_k); acc = rn(acc + t)`，k 顺序累加 0..K-1；
    参考 numpy 同序（f32 每步）。f16 输入先转 f32（758/02）再算；输出 f32 直接/ f16 744/0c RNE。
    误差口径按 roadmap（浮点 ≤1–2 ULP 声明累加顺序；与 ORT/numpy 参考对比）。

### 3.2 推荐路线：K-loop 外积累加（`gemm_v1`）

每 block 负责输出行 m、列 tile `n0..n0+511`：

```
入口：A[m, 0..K-1] 用 desc A TMA 一次载入 A 窗口（box=K≤512，K 长度按 512 对齐或尾块 box=K；
      若 K%512!=0：A 预填充 0 到 512；或 desc box=K 且广播只取 <K 项）
      vC（一个 vreg，512 lanes f32）清零；v9 = 0（A 窗口基址偏移）；k=0
K-loop（count=K，u64@slot? 见 3.4）：
  1) a00 T=9 reg=vA（low f32→(b3<<24)|0x100000|(9<<12)）: 从 A 窗口广播读 A[m,k]（512 lanes 同值）
     （TMA A 窗口已 load 完毕，无需每轮 sync？——需按 kc-guard 模板：循环内 a00 与 ALU 间 sync）
  2) TMA load B 行 k 到 B 窗口（desc B，box=N_tile=512；内循环推进 `voff += 2048` 或 desc advance）
     + SYNC4 (b4=1,b5l=4) 等待 B 行
  3) a00 T=voff reg=vB: 读 B[k, n0..n0+511]（512 lanes）
  4) vT = vA * vB (602/00 f32 mul)；vC = vC + vT (602/01 f32 add)
  5) 推进：v9 += 4（A 窗口元素步进）；voff += 2048（B 行步进）；k++ 计数器更新/回跳
  （注意：a00 读 A 窗口的偏移 v9 是 uniform 向量，全 lanes 同值；A 窗口是否在循环内被 TMA 重载？否）
循环结束（仅末段收尾）：
  6) a20 把 vC 写入 C 窗口（v0 = 0x4000+4*lane）→ SYNC7 + SYNC3 → 后缀 TMA store
     （C 描述符指向输出 C 行 m 的列 tile n0；box=N_tile；P1={Nstride, M,1}）
```

- **A 广播的正确性**：rowparam 在 v2/row-fallback 真机证明 `movi_v(9, uniform_off)` + `a00 T=9`
  广播 512 lanes 读 SMEM；扩展点是循环内让 `v9` 每轮 +4（INT_ADD 均匀向量寄存器 + 立即数 4）。
  需要探针 P-G1：验证 `movi_v(9,0); loop{ a00 T=9; ...; movi_v(11,4); INT_ADD(9,9,11) }`
  与 A 窗口 TMA 载入配合（A 窗口是 0x0000 基址，offset 4k）；同时验证 A 窗口可同时作
  desc A 的 TMA 载入目标（同 tile_pointwise）。若 A 窗口与 B 窗口同时使用，A@slot0/窗口0x0000、
  B@slot2/窗口0x2000（desc slot 与窗口对应关系同 DemoAdd A/B/C）。
- **B 行 TMA-in-loop**：每次迭代 TMA load（desc B box=512）→ 计算 → 下一轮 TMA load 覆盖 B 窗口。
  需要 task-93 v2 的完整 TMA setup（bind+cfg+f00）+ P-L2a 成功的 loop。B 行地址推进：
  - 方案 (i)：TMA 描述符 P1={N, K, 1} 让 TMA 用 loop 计数/块坐标自动取行？需硬件坐标语义确认；
  - 方案 (ii)：循环内每次改 B 窗口偏移向量？TMA load 是整行 512 元素，偏移通过描述符坐标
    或 `f00` 的坐标寄存器；task-93 需给出 `tma_advance` 机制（可能正是 P-L2a 原 `advance` 未验证项）；
  - 方案 (iii)：B 行偏移编码进 a00 偏移 vreg（B 窗口内偏移）但 TMA 仍需把新行载入窗口 →
    需要 TMA 坐标/基址在循环中变化；若 TMA 只按 descriptor P1 按 blockIdx 自动取行（无 loop），
    则 loop 内 TMA 重载同一行，无法换行 → 这是 P-L2a/GEMM 核心硬件语义缺口，需 task-93 探针确认。
- **多行/M_tile 扩展（G2）**：每 block M_tile 行（vregs：vC0..vC3）+ 每次 B 行 load 复用，A 行 m 的
  广播从 A 窗口行 offset 读取；输出 M_tile 行需要多次 a20/C 窗口写入 + store（当前 stock 后缀只有
  一个 C store：可通过多次 TMA store 循环或自定义 suffix/新模板，属后续）。
- **列 tile 与尾块**：N≤512 单 tile；N>512 每列 tile 一个独立节点（alias 偏移 n0*ea 到 A? B/C 基址）
  或 dispatch 2D（blockIdx.y 作列 tile，需 TMA 坐标/块索引语义验证）。**建议 v1 用 per-tile 节点**
  （Clang 编译期展开，类似宽行列向多节点；plan 节点数 ×ceil(N/512)）。
  尾列：常量权重 prepack 把 N 补到 512 倍数（零列）并把输出写到 padded C 再 copy2d/slice；
  动态权重需 pad 节点（fill+copy2d）→ 动态 GEMM 需额外布局步骤。
- **K>512**：外层 K 分块 Kb=ceil(K/512)。方案 K1：每块算部分 C [M,512] 到 separate 缓冲，
  再用 tile_pointwise add 链合并（同 reduce_anyd combine；M*512 缓冲小；节点数 Kb + merge）。
  方案 K2：块间把 C 行读出/累加写回（多 pass TMA load/store；多 pass 当前失败教训禁止）。
  推荐 K1（组合式，已证原语）。
- **小 M 并行度**：M=1 时仅 1 个 block 跑 K 循环（慢）。后续 split-K：K 分块 cross-block
  （Kblocks=ceil(K/Kb) 个块并行算部分 C，merge add 链），测性能后决定默认。

### 3.3 备选/降级路线对比

| 路线 | 可行性 | 依赖 | 结论 |
|---|---|---|---|
| R1 stock conv 1x1（现状） | 可用 f16；受 OC≤511、512%OC==0、方核/stride1、仅 f16 | 无 | 继续作为底层 fallback（尤其模型已有 M1 路径） |
| R2 组合式 dot（K≤512：mul pointwise + reduce 树；B 需转置 [N,K]；每输出一次归约） | 本地可做，但输出向量化差/需 prepack 转置/无 x 行广播供给 | 无新硬件语义；新 ELF | 仅作小规模原型/正确性参考；不推荐主力 |
| R3 `gemm_v1` K-loop 外积（推荐） | 依赖 TMA-in-loop + 广播偏移 + ABI 槽位 | task-93 v2、P-G1、新 guard 模板 `gemm_v1` | 通用 GEMM 目标路线；先 K≤512, M 行每 block, N=512 tile |
| R4 生成式 GEMM via conv 单元（stock conv 参数化/新 conv 生成） | 需要 conv 硬件微码（c00/30/OP50 等）语义（kc-asm/kc-ir） | conv 硬件逆向 | 性能最优路径，但风险高、非本侧范围；可作后续探索 |
| R5 f16→1x1 conv 生成器已有（convgen/lowering） | 现成 | 无 | 非 f32/非受限形状的短期补丁 |

### 3.4 关键阻塞：ABI 槽位冲突（需 kc-asm/kc-guard2/lead 裁决）

- demo/copyKernel counted loop 计数 u64 在 **slot4**；TMA v1 3-desc 的 C 描述符在 **slot4**
  （A@slot0、B@slot2、C@slot4）。GEMM 需要 A+B+C 三描述符 + count。
- 已知证据：
  - P-L2a 2-desc 版本：A@slot0、C@slot2、count@slot4（A/C 窗口映射 slot0→0x0000、slot2→0x2000 待 v2 验证；
    DemoAdd 中 slot2 对应 B 窗口 0x2000（同窗口）；窗口与 slot 是否可重映射未知）。
  - count@slot8 的 u32 变体曾真机 StreamSync=14 失败（`notes/xmnpu-p2-loop-semantics.md`）；
    u64@slot8 是否可用未验证。slot6/8 为 u32 runtime 参数槽（V1 ABI），count 需 8B 槽。
- 候选方案：
  1. **新 ABI/模板 `tma_loop_v2`**：描述符放 slot0/2/4，count 放 slot6+slot7（两个 u32 槽组成 u64？
     `d02/13 0x6004` 固定 low 0x6004 是 slot? 若计数读地址固定 slot4 无法改 → 需确认 d02/13 low 编码
     是否能换槽；kc-asm 语义表可知）；
  2. count 放 slot8（若 8B 对齐/64-bit 支持；先探针/kc-asm 确认）；
  3. 少一个描述符：
     - A 不用 TMA：A 行通过 VMEM 加载/广播（`800` 系列或 copyKernel VMEM 路径）→ 但广播仍需
       SMEM/window 或标量加载；或
     - C 不用 TMA：输出用 VMEM store（需 ISA/VMEM 写配方确认；当前 1B store 坑与 VMEM 写未知）；
     - B 共用描述符/窗口复用（A 与 B 不同步加载时序下复用同 slot？）
  4. 双内核/双阶段：A 行 TMA 载入 A 窗口由独立前置节点完成？SMEM 不跨 kernel 持久；不可行。
- **本侧建议**：由 kc-asm 在 task-93 v2 里同时给 ABI 方案（含 d02/13 low 槽地址约束、slot8 实验）；
  在未定前 `gemm_v1` 仅设计、不写生产；kc-ir 的 `xmnpu_tileir_loop.py`/tilegen 接口预留
  `count_slot`/`abi_id` 字段，避免后期改签名。

### 3.5 探针与里程碑（离线优先；真机每项单独 lead 窗口）

| 编号 | 目的 | 形态 | 依赖 |
|---|---|---|---|
| P-G1 | uniform 广播偏移：`movi_v(9,0)` + `a00 T=9` 从 A 窗口读；循环内 `v9+=4` 每轮广播下一元素；输出与 numpy 对比 | 在 task-93 v2 骨架上加 ALU/load（微码化），最小 64w 级 | TMA-v2 PASS |
| P-G2 | K=2/4 外积：A[1,K] 与 B[K,512] TMA→mul/add 累加→store C[512]；对拍 `acc=rn(acc+rn(a*b))` | 新探针生成器（loopgen draft/gemm probe），fail-closed | P-G1 + task-93 v2 |
| P-G3 | M>1（dispatch=M 多 block）、列 tile（节点展开）、f16 输入（758/02）、K>512（Kb 分块+合并） | 逐步；guard 新模板 `gemm_v1` | P-G2 |
| P-G4 | 性能测量（µs、blocks、B 重复读取量）对比 stock conv 1x1 f16；决定 split-K/M_tile | 真机窗口 | P-G3 |

- 每个探针先本地：ELF 结构 check、numpy 参考对拍（纯 Python 模拟窗口/循环）、guard strict/preflight（新 SHA 送 kc-guard2 入册）；
  真机守纪律：持 `.devlock`+timeout+单次+健康检查+失败即停。

### 3.6 与 Lowering/接口的分工（kc-ir）

- `_lowering` 侧先不改：Gemm/MatMul 继续 → 1x1 conv（f16）+ 失败诊断/回退；
  等 `gemm_v1` 真机 PASS + guard 模板 + 性能数据后，由 kc-ir 加 opt-in `tile_backend` 路由：
  pattern `Gemm/MatMul`（f32/f16、任意 K,N,M 静态）→ `gemm_v1` 计划，不满足则回退现有路径。
- 建议 `TileProgram`/`tile_loop` 预留字段：`kind="gemm_v1"`, `loops=[LoopSpec(var="k",count=Kb,step=1)]`,
  `tiling={m,n_tile,k_block}`, `abi_id="tma_loop_v2"`, `count_slot`, `k_dtype`；`interpret` 同步提供 numpy 参考。
- 接口草案中的 `compile_tile_program` 只编译内核；plan 组装/别名偏移由 `xmnpu_tileir_ops`/GC 或新 helper
  （`xmnpu_tileir_gemm.py`）完成；不改 GC 默认路径，仅 opt-in 新算子树。
- 常量权重 prepack（B 行主序或 [K,N] 重排、N 补 512 零列、K 补 512 零行）放在 lowering/权重预处理；
  动态权重需图内 pad/transpose（layout_ops），性能另计。

## 4. 实施顺序与交付物（建议）

1. **N0（离线，可立即做，本侧）**：`tools/xmnpu_reduce_anyd.py` + `tools/test_xmnpu_reduce_anyd.py`
   + notes（本文件 §6 回填实现状态）。先在本地用 `tools/xmnpu_tileir.py` 构造 `tile_reduce`/`tile_pointwise`
   TileFunc + GC interpret/plan 组装验证，固定树序 numpy 参考与逐字节对拍；
   支持 R/D/dtype/kind 组合表与拒绝例（C>512、R 超限、非法 dtype、max/min 的 Inf 声明等）。
   不触设备；生成 plan/ELF 清单供 guard2 预审（如新增 SHA）。
2. **N1（真机窗口，lead 放行）**：先 R≤4,D∈{512,600,1536}, sum/max/mean f32；持锁单次；记录耗时/结果；
   通过后扩 f16、max/min、R 大/行带。
3. **G0（离线，等 task-93 v2 设计/PASS）**：P-G1 探针生成器（fail-closed，不改生产 GC），本地自检/guard 草案；
   与 kc-asm/kc-guard2 对齐 `gemm_v1` 模板契约（TMA setup 两处、loop body 同步、广播 a00、d4c/06 标记）与 ABI 槽位方案。
4. **G1/G2（真机窗口）**：P-G2→P-G3→P-G4；`gemm_v1` 最小内核（K≤512,M=1,N=512,f32）→ f16/M>1/列 tile/K 分块；
   性能/形状表写 notes，给 kc-ir lowering 接入依据。
5. **不做什么**：不改生产 GC/guard/已有内核；不在 `gemm_v1` 真机 PASS 前替换 conv1x1；
   不重复 task-93 的 TMA setup 修复（kc-asm）；不编辑 kc-asm 的 tmaloop 文件。

## 5. 给 lead / kc-ir / kc-asm 的待确认问题

1. **reduce_anyd 的 ELF 数量/规范化**：是否允许对 `tile_reduce` 增加 opt-in canonical 规范化
   （stride/rows 不进 key，保持旧 14 ELF 路径逐字节不变）以复用 ELF、减少 guard 入册？还是按新 shape
   逐 ELF 入册（静态 shape 数量有限）？需 kc-guard2 意见。
2. **填充常量 expr**：`tile_pointwise` 是否接受纯常量表达式（需 uses_a 时用 `add(mul(ld(a),0),c(idt))`）？
   实现 N0 时本地验证，若 GC 校验限制再报。
3. **GEMM ABI（阻塞）**：task-93 v2 是否已定 count 槽位/4-desc/槽窗口映射？GEMM 需要 A+B+C 三描述符 +
   loop count；若 3-desc+count 无法共存，是否接受"2-desc + VMEM 读 A/写 C"或拆分方案？请 kc-asm/lead 裁决。
4. **TMA 循环内换行/坐标推进**：task-93 v2 是否确认能在 loop 内每迭代换 B 行（描述符基址/坐标推进），
   这是 K-loop 外积（R3）的核心；若只能循环内重复同一 TMA 行，则 K-loop 外积不可行，需要重新评估路线
   （R2 组合式/conv 单元路线 R4）。
5. **与 kc-ir 的接口/分工**：`gemm_v1`/`reduce_anyd` 的 lowering 接入是否仍走 `TileProgram`/`tile_loop`
   （`kind`、`loops`、`tiling`、`abi_id` 字段）？reduce_anyd 是图级 helper（组合已注册节点）不新增 TileFunc kind，
   请 kc-ir 确认这与 lowering 的 reduce 降级入口衔接方式。性能目标（≥手写 70–80%）对生成式 GEMM 的验收口径
   （对比 stock conv 1x1 f16 还是手写 f32 路径）需 lead 明确。

## 6. 实现状态（回填）

- （待 N0 实现后补：文件、测试数、生成 ELF/plan sha、本地对拍结果、guard preflight、限制。）
