# P2 下一步设计：静态 A·B 点积链（离线可行性，2026-12-24）

> 状态：**设计/可行性报告，未实现、未生成 ELF/plan/input/expected、未触设备、未改 guard、未 commit**。
>
> 进展补记（2026-12-24 06:29，lead）：§4.1 的 AB1a 已由 kc-elem 实现、kc-guard3 登记并完成单窗真机
> PASS（`notes/xmnpu-p2-gemm-ab1.md` §10，evidence `evidence_ab1a_20261224_062910`）；AB1b/AB2 仍未实现。
>
> 进展补记（2026-12-24 07:13，lead）：**AB1b 已实现、kc-guard3 登记（guard §9.64，strict waived=74）
> 并由 lead 唯一单窗真机 PASS**（M=8,K=7,N=512 f32；576 词；out 16384 B 全 8 行逐字节 == expected；
> `notes/xmnpu-p2-gemm-ab1b.md` §10，evidence `evidence_ab1b_20261224_071324`）。AB2（3 描述符）、
> K>7、动态 A gather、f16/int8 与通用 GEMM/性能仍未实现；Gate M2 未达。
>
> 进展补记（2026-12-24 08:27，lead）：§4.2 的 AB2 按证据分级先交付 **AB2a**
> （3 描述符 DemoAdd ABI，M=8,K=1,N=512 f32，128 词；box 512×1 + dispatch=8；
> A 窗口 lane0=A[m,0]、B 8 行复制 B[0,:]、C 8 行全比较 16,384 B）；kc-guard3 登记
> （guard §9.65，strict waived=11；模板 `gemm_probe_ab2a_3desc_f32`）并由 lead 唯一
> 单窗真机 PASS（`evidence_ab2a_20261224_082728`，out == expected）。**full AB2
> （B box8、3 描述符 8 行 C_SETUP、K=8 累加）仍未实现**；B 行复制会掩盖 B 映射，
> AB2a 不作为 full AB2/Gate M2 证明；K>7 动态 gather/f16/性能亦未达。
>
> 进展补记（2026-12-24 09:06，lead）：AB2b（3 描述符 B box8、M=1,K=8,N=512 f32）按
> task-10 先做离线字段审计，结论为 **blocker（fail-closed）**：195 个 `.xkg/.plan` 中
> 1,900,273 个 3-TMA node 的 P3 box 行全部为 1，仓库无 3 描述符 B box8 实例；f00/f10
> 17–18 bit CFG 未解码，无法从 A/C 8 行或 AB2a 推出 B setup；按约定**未生成候选
> ELF/plan/工具/测试，未登记 guard、未开真机窗口**。证据与限制见
> `notes/xmnpu-p2-gemm-ab2b.md`；解除需字段解码或权威参考。AB2a 基线不变。
>
> 复核补记（2026-12-24 10:15，lead）：`notes/xmnpu-p2-tma-cfg-decode.md`
> 对 3 描述符 (ELF,kernel) 去重 996 个（992 个可定位）后确认：全部 3 描述符
> setup `P3[1]=1`、A/B/C `f00/f10` 固定为 `0x1b010/0x10/0x1006`，无 B box8
> 样本；低字段语义未解，且 gather store 的 `f10` 在 box 行 1→128 时恒
> `0x1a00e`（反例），旧“与 box 行数强相关”降级为未证实。**AB2b blocker
> 维持**；报告建议的最小后续（未另立/未执行）是 M=1,K=8,N=512 f32、
> 3 描述符 A/C box1、B box8、dispatch=1，先 guard/lead 审查再唯一单窗。
>
> 本任务只写 `notes/xmnpu-p2-gemm-next.md`；不改 S1i 的生成器/测试/设备脚本/产物，也不改
> `notes/xmnpu-p2-gemm-static.md`。下面出现的 AB 编号、文件名都是**待批准的新候选**，不是已登记产物。
>
> 输入基线：`notes/xmnpu-p2-gemm-static.md` §15–§18、`notes/xmnpu-p2-tmaloop-v5-safe.md`、
> `notes/xmnpu-p2-reduce-gemm-design.md`、`notes/xmnpu-p2-tmaloop-v4.md` §7、
> `notes/xmnpu-p2-gemm-probe.md` §8–§10、`tools/xmnpu_p2_gemm_static.py`、
> `tools/xmnpu_kernels_dense.py`、`tools/xmnpu_kernels_tile.py`、`notes/xmnpu-tileir-reduce.md`。
>
> 登记注记（2026-12-24 04:40）：本稿完成期间 guard §9.60 已由 lead/guard 侧登记 S1i 的
> ELF/plan 精确 SHA；非本任务改动，device 仍未运行。本稿设计不依赖该登记。

## 0. 结论摘要

1. **推荐布局：N=512 列放 512 lanes，K 维静态展开、逐 k 累加；不做 K 维水平归约。**
   硬件没有已验证的 FMA，也没有已证明的单指令 hadd；`tile_reduce` 的 9 级 SMEM fold 能归约，
   但每次只产出标量、输出向量化极差。K-in-lanes + 水平归约不作为 GEMM 主路线。
2. **当前最保守的真实 A·B 探针是 AB0：M=3、K=2、N=512，f32。**
   把一个 8 行 A 窗口预先打包成“2 行 B + 6 行 A 标量常量向量”，仅用已验证的
   `T=4`/`T=5` 行向量读、`sync4 low=0`、`MUL+ADD`、`a20 T=8`、`sync4 low=0x7000`、
   2 描述符 4 参数 ABI 和 stock 8 行 box。没有新的广播、描述符、TMA 方向或同步 low 值。
   它证明“K>1 的 A·B 累加”这件事本身；**不是**通用 GEMM，输出只有 3 行有效，K 只有 2。
3. **要到 M=8、K>2，真正的门槛是 A 标量广播的 4 字节粒度。**
   可行路线是 AB1：在 2 描述符 A/C 骨架上，把 A 的 56 个标量打包进一行（56×4=224 B），
   用 uniform offset 广播 `A[m,k]`；A 窗口放 7 行 B + 1 行标量，故 **K≤7、M=8**。
   这需要单独验证“A 窗口内 4 字节粒度 uniform 广播”（行参数用 `T=9` 已有 4 字节粒度真机先例，
   S1i 用的是 `T=5` 的 0x800 对齐行），不能直接假定。
4. **K 再大只能图级分块：** 每块 K≤7（2 描述符）或 K≤8（3 描述符），由多个 node 算 partial C，
   再用已验证的 `tile_pointwise` add 合并。K=512 时，2 描述符 K=7 需 `ceil(512/7)=74` 个 partial node
   + 73 个 add node；K=8 也需 64+63 个 node。**节点数/访存量级决定：这不是性能路线，只是正确性路线。**
5. **干净的自然 A/B/C 三描述符形态（AB2）需要 B 描述符 8 行 box（或克隆 A_SETUP 的几何并改绑定/窗口），
   目前未验证。** 它最多把 K chunk 从 7 提到 8，边际收益小；只有在需要避免 A 标量 gather、
   或以后能验证更大的 B box 时才值得优先做。
6. **单个 kernel 内完成 K=512 的静态 A·B 在当前已证语义下不可行：**
   512 行 B 全量 1 MiB > 128 KiB DSMEM；单描述符只经 stock 路径证明“一次装入一个 box”；
   多次 TMA 装入/推进只出现在未验证的 stock loop 里。静态展开 512×M 次还会让代码量爆炸，
   同时仍要图级合并。要接近手写性能，必须等新的安全 TMA/循环语义，不能靠继续堆静态展开。
7. 本稿不改变任何既有结论：count 循环（P-G1/v3a/v4）继续冻结；S1i 只作为离线静态展开参考，
   其登记/真机窗口由 lead/guard 独立推进；本文不依赖 S1i 真机结果。

## 1. 已验证基线与硬约束

| 项 | 已证事实 | 来源/备注 |
|---|---|---|
| stock unary | 144 词；A/C box 512×8；静态 8 行 `a00 T=0,2..8` + ABS→ADD + `a20`；真机 PASS 是 stock 基线 | `notes/xmnpu-p2-gemm-static.md` §15.3、`notes/xmnpu-p2-tmaloop-v5-safe.md` §3 |
| S1d/S1h | S1d 144 词 row0 PASS；S1h 176 词、8 行 C 写回 PASS（rows1..7 是 row0 复制） | §17；S1h 真机 18:42:41 |
| S1i | 176 词、8 行独立 `A[r,i]*A[r,0]`；2 描述符/4 参数；**离线产物；本稿完成时 guard §9.60 已登记（非本任务），device NOT RUN** | §18；不要把它当作真机通过依据 |
| 计数循环 | P-G1 FAIL（runner rc=8，3806.604 ms）；v3a FAIL；v4 cleanup2 FAIL；loop8 被拒 | §9–§15；继续冻结，不复用 |
| v5safe 静态链 | 8 个依赖 node 替代循环，每 node 为同一 static8 ELF，144 词，真机 chain1..8 PASS | `notes/xmnpu-p2-tmaloop-v5-safe.md` §1–§3 |
| DemoAdd | 112 词；A/B/C 三描述符、box 512×1；6 参数（desc slots 0/2/4 + u32 slots 6/7/8）；真机 PASS | `tools/xmnpu_kernels_dense.py`；`notes/xmnpu-p2-rowfallback.md` |
| rowparam 广播 | `movi_v(9, 0x2000+4*idx)` + `a00 T=9` 在 B 窗口 4 字节粒度广播，真机 PASS | `tools/xmnpu_tileir.py`、`notes/xmnpu-p2-reduce-gemm-design.md` §1 |
| a00/a20 语义 | `T` 是偏移 vreg 编号、`reg` 是数据 vreg；T=4/T=5 的偏移内容可为 ramp（512 lane 各不同）或 uniform（512 lane 相同→广播） | §15.2；stock static8 中 T=5 作行向量偏移，S1i 中 T=5 作 uniform 标量 |
| 同步配方 | 2×a00 后 `sync4 low=0`；8×a00 后 `sync4 low=0x7000`；a20 后用 `low=0x7000`；收尾 `sync7+sync3` | §15.2/§17；S1d/S1h/S1i |
| word8 | stock d44 必须保留；删除/替换会改变 A 加载行为（全 1.0） | §17.3；新探针不要做 word8 控制实验 |
| ABI | 2 描述符 4 参数 `0003020304020502`（u32×2）；3 描述符 + 3 u32 有 DemoAdd 先例；vreg 声明不是参数索引 | §18；`tools/xmnpu_asm.py` |
| DSMEM | 128 KiB；8 行 ×512×f32 = 16 KiB/窗口；stock A/C 在 0x0000/0x10000 | S1i §18.1 |
| 数值 | f32 无 FMA：`t=rn(a*b); acc=rn(acc+t)`；f32 乘、加分别舍入 | 旧设计 §1、elem 先例 |
| C 写回 | C box 为 8 行时，TMA store 会写出 C 窗口全部 8 行；未计算的 SMEM 行内容未定义 | §15.4、§15.7；不能比较未写行 |

**不是已验证事实、但容易误用的点：**

- T 字段本身**不**区分“广播”或“行向量”；它只是偏移 vreg 的编号，内容决定语义。
- stock unary 的 f00/f10 字段只做了经验映射（A 8 行 `0x1700c`、C 8 行 `0x100c`；
  A/B/C 1 行分别为 `0x1b010/0x10/0x1006`），没有完整字段解码。
- 3 描述符 ABI 有 DemoAdd 先例，但没有“3 描述符 + stock 8 行 A/C setup”的组合先例。
- 多行 box 只在 stock A/C 的 512×8 上真机 PASS；tile helper 的 `P3[1]>1` 仍被拒绝
  （`tools/xmnpu_kernels_tile.py:238-246`），v2c 多行 box 曾失败。
- 多个 `a00` 批次之间重复 `sync4 low=0` 的静态序列（AB0 要引入）尚未有 device 证据；
  这是 AB0 的主要新增风险，不是 A·B 数值语义风险。

## 2. K 维规约：方案选择

### 2.1 主路线：N-in-lanes，K 静态累加（推荐）

- 一个 512-lane vreg 表示一行输出 `C[m, n0:n0+512]`。每个 k：
  1. 取 B 第 k 行的 512 个 f32 到 `vB`；
  2. 把 `A[m,k]` 广播到 512 lanes 的 `vA`；
  3. `vT = vB * vA`（602/00），`vAcc = vAcc + vT`（602/01）。
- K 的累加顺序固定为 k=0..K-1（每步乘、加各一次 f32 舍入），不需要水平归约。
- 代价：K 是时间维，必须靠编译期展开或循环；当前只用静态展开；每个 K 分块需要独立 node。

### 2.2 K-in-lanes + 水平归约（不推荐为主路线）

- 若把 K 放 lanes（K≤512），`vA*vB` 后要对 512 lanes 做 sum。`tile_reduce` v1/v2 的已验证实现是
  **9 级 C 窗口移位 fold**（shift=1,2,…,256），每级含 `a20`→`sync7+sync3`→`a00 T=2` shifted→
  `sync4`→ALU add；每个 block 一行，512 lanes 归约后只留一个标量。它适合归约，不适合 GEMM：
  - 一个输出元素就要做一次 512-lane 归约；要得到 N=512 列需 512 次输出标量化；
  - 需要把 B 转置成 `[N,K]`，还需 K 尾块填充；
  - 没有已验证的单指令 hadd；即便有，输出仍是标量。
- 作为**正确性后备/小规模参考**可以保留：先 `B^T` 打包，再逐列做 `tile_pointwise` 乘 +
  `tile_reduce`。但输出向量化差、需要转置/打包、节点数多，**不作为本设计的主路径**。
- 结论：选择 §2.1；K 维不是硬件归约维，而是静态展开维/图级分块维。

### 2.3 A 标量广播的子问题

`A[m,k]` 是运行时标量，不能直接作为立即数（除非 A 是常量权重，且每权重值一个 ELF，不可取）。
已验证的广播途径有三种：

1. **常量向量行**：把 A 标量复制满 512 lanes 存成一行，用普通向量 `a00` 读；
   不需要 uniform 语义，但每个 A 标量占一整行 A 窗口。**AB0 用这条。**
2. **uniform offset 广播**：偏移 vreg 的 512 lanes 存同一个地址，`a00` 广播该 SMEM 值。
   rowparam 已以 `T=9`、4 字节步进真机 PASS；S1i 以 `T=5`、0x800 对齐行真机 PASS。
   把这两点合并（任意行内 4 字节偏移 + 2 描述符 A 窗口）是 AB1 的待证组合。
3. **第三描述符拿 A 矩阵、B 矩阵另放**：自然 A/B/C 三描述符布局，A 窗口 8 行 ×512 存 A 矩阵；
   A 标量从 A 窗口读；B 用独立的 8 行 box 窗口。需要 AB2。

### 2.4 各形态的 K/M 上限（本设计的关键算术）

A 窗口固定 8 行（512×8，stock setup 已证）。要求一个 node 同时装下 B 行和 A 标量/常量行：

| 形态 | A 窗口行内容 | 可支持 M/K | 条件 |
|---|---|---|---|
| 常量向量行（AB0） | K 行 B + M×K 行 A 常量向量 | `K×(M+1) ≤ 8` | M=3,K=2 或 M=1,K=4；M=8 时任何 K≥1 都不行（需 9 行） |
| 2 描述符标量打包（AB1） | K 行 B + 1 行 A 标量 | `K+1 ≤ 8` → K≤7；M=8 时 64 个标量 =256 B 可放一行 | 需 4 字节粒度 uniform 广播；A 标量 gather 预处理 |
| 3 描述符自然布局（AB2） | A 描述符 8 行 A 矩阵；B 描述符 8 行 B 矩阵 | K≤8；M≤8 | 需 B 8 行 box/窗口、3 描述符 ABI、A 行内 4 字节广播；A chunk 要 padding |

表中 K 是**单 node 的 K chunk**，不是完整 K。M=8、K=7 的 2 描述符打包形态把 A 标量放一行，
是 2 描述符体系下的最大自然形态；3 描述符自然布局最多把 K 提到 8。

## 3. 最小可行探针 AB0（M=3、K=2、N=512）

### 3.1 目的与最小性

- 用已验证指令/同步/box 证明：**K=2 的真实 A·B 行点积可以逐字节复现**，
  且 3 行 C 写回、2 行独立 B 向量和 6 个 A 标量都落在已验证的 8 行 A 窗口几何内。
- 只新增“多行、多 k 的静态指令顺序”；不新增广播语义、不加第三描述符、不改 TMA 方向、
  不使用 count/回边、不使用未验证的 f00/f10 组合。

### 3.2 输入打包（8 行 A 窗口）

计算 `C[3,512] = A[3,2] × B[2,512]`，f32。A 输入缓冲为 8×512 f32（16384 B），行布局：

| A 窗口行 | 内容 |
|---:|---|
| 0 | `B[0,0..511]` |
| 1 | `B[1,0..511]` |
| 2 | 512 个 `A[0,0]` |
| 3 | 512 个 `A[0,1]` |
| 4 | 512 个 `A[1,0]` |
| 5 | 512 个 `A[1,1]` |
| 6 | 512 个 `A[2,0]` |
| 7 | 512 个 `A[2,1]` |

- 行 2..7 是“常量向量行”，用 `a00 T=5` 按行向量读取，不需要 uniform 广播。
  stock static8 的 `a00 T=5` 本就是 8 行向量偏移之一（§15.2），故不引入新语义。
- 只有一个 A 描述符 box 512×8 + 一个 C 描述符 box 512×8；C 输出 buffer 16 KiB。
- 输入/输出都按小端 f32；`A`/`B` 的标量由测试生成器打包到上述布局，**这是探针 packing，
  不是最终 GEMM 的公开输入布局**。

### 3.3 内核静态序列（无计数/无回边）

整体骨架复用 stock unary/S1i：

```
stock prefix 0..7; word8 = stock d44; stock A_SETUP(f00=0x1700c);
marker; init(v0=4i ramp, ...); 数据体; sync7; sync3; marker;
stock cleanup; stock C_SETUP(f10=0x100c); EXIT; NOP pad
```

数据体（每个 `m ∈ {0,1,2}`）：

```
v1 = +0.0f
for k in {0,1}:
    v4 = 0x800*k     + v0      # B[k,:] 行向量
    v5 = 0x800*(2+2m+k) + v0   # A[m,k] 常量向量行
    a00 T=4 reg=2              # v2 = B[k,:]
    a00 T=5 reg=3              # v3 = A[m,k]×512
    sync4 b5l=4 low=0          # S1d 已验证的 2×a00 等待
    v2 = MUL(v2,v3)            # rn
    v1 = ADD(v1,v2)            # rn
v8 = 0x10000 + 0x800*m + v0
a20 T=8 reg=1                  # 写 C 行 m（C 窗口 0x10000 起）
sync4 b5l=4 low=0x7000         # S1d/S1h/S1i 已验证的 store wait
```

- 偏移用已知的 `movi_v` + `int_add vreg += v0` 配方设置；`v0=4i` 的 ramp 由 init 建立。
- 所有 `a00 T=4/5`、`a20 T=8`、`sync4 low=0`、`sync4 low=0x7000`、
  `sync7/sync3`、word8 d44 都来自已验证词表；不生成 `d02/13` count read、
  `d4c/02` 回边或任何计数参数。
- 每个 m 重新 `v1=0` 和重新计算 v4/v5/v8，因此 3 行独立，且不需 3 个累积器。
- **新组合**：在一个 kernel 内对同一行重复 2×a00+sync4 low=0 两次。没有 device 先例；
  AB0 的单变量目的就是验证这些静态等待顺序，数值语义本身已由 S1d/T=5 行向量证明。

### 3.4 ABI、plan 与几何

- 复用 S1d/S1i 的 2 描述符/4 参数 ABI：`k_arg=0003020304020502`（u32×2），
  A 描述符 slot0、C 描述符 slot2；TMA args 为 A/C 两个 `512,8` box。
- 入参两个 `u32:0` 无 count；plan 可沿用 S1d/S1i 的 `buf a 16384`/`buf c 16384`、
  `block=512 dispatch=1 traversal=0 shared=0x20000`。具体 `k_abi`/info/符号名由生成器按
  既有 helper 生成，**不新造字段编码**。
- 新 kernel/module 名与新的 ELF/plan SHA；不复用/不覆盖 S1i、S1h、S1d 产物。
- 8 行 C box 仍会写出全部 8 行，但只有 C 行 0..2 被计算；**比较只取 `3×512×4=6144 B`**。
  plan 里 C buffer 初始化零不能作为行 3..7 的期望依据（TMA store 会用未写 SMEM 覆盖它们）。
  若后续需要 16 KiB 全量比较，可另加把行 3..7 写零的 a20 组，但那不是 AB0 的最小范围，
  且会增加一次写回风险，建议先做 6144 B 有效区比较。

### 3.5 参考语义（独立 NumPy）

```python
# a: (3,2) float32, b: (2,512) float32
acc = np.zeros(512, dtype=np.float32)
for k in range(2):
    prod = np.multiply(b[k], np.float32(a[m, k]), dtype=np.float32)
    acc = np.add(acc, prod, dtype=np.float32)
# 每步严格分开舍入，不允许 FMA / 用 np.dot 代替
```

- 比较前把 `a` 打包成 8×512 输入（行 2..7 为常量向量），expected 为前 3 行的 6144 B。
- 首版输入用有限、非次正规的随机 f32 与固定 seed；另加能区分 FMA 与两次舍入的构造值。
- 不用 `np.dot`/BLAS 作为唯一参考；独立式与逐元素参考应完全相等。
- K 尾块/零填充对本探针不适用；对后续 K chunk 方案，零项要按相同 `rn(acc + t)` 次序进入参考，
  不能把“加 0”当作可忽略项（NaN/Inf/符号零不在本设计输入域）。

### 3.6 通过标准与不能证明的事

通过标准：输出前 6144 B 与独立 expected 逐字节相等；输入/输出 SHA 固定；
无 count/回边；guard strict 通过；单窗健康/清理正常。失败则冻结该 ELF/plan，不重试。

AB0 **不**证明：M=8 的 8 行独立输出、K>2 的累加、B 描述符、多行 B box、
4 字节 uniform 广播、图级 partial 合并的数值/性能、f16 路径、性能。这些分别由 AB1/AB2/后续探针处理。

## 4. 从 AB0 走向可扩展形态（建议门控）

### 4.1 AB1：A 窗口内 uniform 4 字节广播（2 描述符）

- **AB1a（先隔离广播）**：M=8、K=1、N=512；A 窗口行0=B[0,:]，行1 的
  `0x800+4*m` 处放 A[m,0]（8 个标量）；对每行 m 用 uniform offset 广播 A[m,0] 后乘 B[0,:]，
  写 C 行 m。仍用 2 描述符/4 参数、stock A/C 8 行 box。目的只有一个：
  验证 A 窗口内 4 字节粒度 uniform 广播。
  - 依据：rowparam 的 `T=9` 在 B 窗口 4 字节粒度广播真机 PASS；S1i 的 `T=5` 在 0x800 行对齐
    广播真机 PASS。需要从 rowparam 的已验证 low 形式复制相应字段，**不凭猜编码新 low 位**。
  - 只比较 8 行有效 C = 16384 B（M=8）。
- **AB1b（K chunk 上限）**：M=8、K=7、N=512；A 窗口行0..6=B 行，行7 放 56 个 A 标量
  （56×4=224 B），用 uniform 4 字节广播累加 K=7，写 8 行 C。若 AB1a 已过，这一步只增加静态
  累加和 A 标量打包，仍需独立 ELF/登记/单窗。
- AB1 的 A 输入是“B 行 + A 标量行”的打包格式；动态 A 需要 Prepare 步骤（见 §5.3）。

### 4.2 AB2：3 描述符自然 A/B/C 布局（可选、非首选）

- 形态：A 描述符 8 行 ×512 存 A 矩阵（按 K=8 chunk 的 8 列 padding 到 512 宽），
  B 描述符 8 行 ×512 存 B chunk，C 描述符 8 行 ×512；A/B/C 三描述符 + 3 个 u32，
  复用 DemoAdd 的 ABI 槽位先例；A 标量在 A 窗口行内按 `0x800*m+4*k` 广播。
- 需要验证：B 8 行 box 的 setup/window mapping、三条描述符的组合、C 8 行 box 在三描述符
  ABI 下的 C_SETUP。B 的 8 行 setup 可以研究“把 stock A_SETUP 的几何设复制到 B 槽并改绑定/窗口”，
  但在真机通过前是假设。控制变量：先做 B box=1 的三描述符 stock 风格对照，再做 B box=8。
- 收益只有 K 7→8 与可能省掉 A 标量 gather；不应在 AB0 之前优先做。

### 4.3 建议顺序

1. AB0（2 描述符、常量向量行、K=2、M=3）——最小真实 A·B 证明。
2. AB1a（2 描述符、M=8、K=1）——只验证 A 窗口 uniform 4 字节广播。
3. AB1b（2 描述符、M=8、K=7）——验证单 node 的最大 2 描述符点积。
4. 只有 AB1b 通过且需要自然布局/更大 K chunk 时，才开 AB2（B 8 行描述符）。
5. 每个新 ELF/plan 独立 SHA、独立登记、lead 单窗；不要复用冻结失败 SHA。

## 5. 生产 GEMM 的可行性与边界

### 5.1 单 kernel 的极限

- 一个 node 输出的 C tile 受 A/C 8 行 box、A 窗口 8 行、128 KiB DSMEM 约束。
- 2 描述符 + A 标量打包的 K chunk 上限是 7；3 描述符自然布局上限是 8。
- K=512 的 B 输入是 1 MiB；不能一次装入。把一个 descriptor 在同一 kernel 内重复 TMA load
  以换 K 块，当前没有已验证的坐标/advance 语义；现有 stock 的多 TMA 序列只在未验证循环中。
- 静态展开全部 K=512 并强行分块，会产生数万词代码（代码量估算在几千到数万词量级）、
  多次未证 TMA setup/sync，以及 64/74 个部分和需要合并；**不能作为下一个候选**。

### 5.2 图级 K 分块与合并

- 每个 node 计算 `C_k = A[:, k0:k0+Kc] × B[k0:k0+Kc, :]` 的 f32 partial；
  用 `tile_pointwise` add 按固定顺序合并。`tile_pointwise` 是已验证原语，但新 shape（如 rows=8、width=512）
  可能需要新 ELF/SHA 与 guard 登记。
- 顺序合并（`((p0+p1)+p2)+...`）与树合并的舍入顺序不同；CPU expected 必须完全镜像所选结构。
  与单次顺序 K 累加相比，分块求和会引入额外舍入，不能承诺 ≤1 ULP 的“顺序 K 结果”；
  只能承诺“按本实现求和顺序的逐字节结果”，并按 roadmap 的浮点口径另行评估。
- 对 `K=512, Kc=7`：74 个 partial + 73 个 add；`Kc=8`：64+63。输出每 partial 16 KiB；
  顺序合并至少 2 个 C buffer，树合并需要更多。节点/触发/访存开销在该规模下占主导。
- 结论：该路线能作为“正确性桥”，**不满足“性能 ≥ 手写 70–80%”的生产目标**；
  需要 lead 在“先拿正确性/能否合并”与“等待新 TMA/循环开发生效”之间做决定。

### 5.3 预处理成本（A 标量打包）

- AB0/AB1 的打包格式不是标准 GEMM 的 `A[M,K]`。对每个 K chunk，需要把
  `A[m,k]` 收集到一行（K≤7）或做 padding（AB2）。动态 A 时这是图内运行时成本：
  最坏每 chunk 每行一次 copy/gather，或者一个专用 prepack kernel；K=512 时节点数/带宽进一步恶化。
- 常量权重可离线 prepack B（通常 B 是权重），但 A 是激活时仍需运行时 gather。
  这是“2 描述符打包”路线相对“3 描述符自然布局”的主要缺点，也是 AB2 唯一值得评估的理由。
- 旧设计中的 rowparam 乘法可做 `B 行 × A 标量` 的图组合同样受 K 节点数限制，不能作为高性能主路径。
- stock 1×1 conv 仍只在 f16、受限 OC 等形状可用；它不是 f32/通用形状的替代，继续作为旧 fallback。

## 6. 验证、guard 与单窗要求（仅计划，不在本任务执行）

任何 AB0/AB1/AB2 实现都必须满足：

- **静态合同**：新生成器/测试；检查 prefix 与 stock 一致、word8=stock d44、
  每个 2×a00 后的 `sync4 low=0`（词位由布局断言）、no `d02/13` count read、no `d4c/02` 回边、
  no count/u64 参数、
  expected 独立 NumPy 与逐字节哈希、每个 A/B 行映射/偏移不变式、C 有效行/字节数元数据。
- **负例**：错误 T/reg、重复/缺失 a00、错 sync low、额外 count/回边、错 box、错 plan、
  未登记 SHA、expected 篡改、输出越过有效区等都应 fail-closed。
- **guard/preflight**：只使用已登记/允许的 ELF/plan SHA；先 `--check` strict PASS，再由 lead
  单窗 `--run --confirm-window`；S1i/AB0/AB1 各是独立候选，不能互相借 SHA；
  失败立即冻结 ELF/plan，不重试、不换 variant 连跑。
- **真机纪律**：持 `.devlock`、单次、timeout 30s、健康前/后检查、cleanup、记录 attempts=1/retry=false。
- **失败分诊**（不触设备即可先做）：
  1. 检查输出 pattern：全 1.0/全 0（A/B load 未交付）→ word8/绑定/setup/wait；
     仅第一行/第一 k 正确 → 第二 k 的偏移/等待/累加；行错位 → C 行偏移；NaN/Inf → 输入域/未初始化 SMEM。
  2. 逐字节比对时只比较有效行，避免把 C 行 3..7 的未定义内容误判成失败。
  3. 对已失败 ELF/plan 冻结；不要在设备上做第二个变体的“顺手重试”。
- **本稿没有执行任何上述设备步骤**；当前 S1i 也没有由本稿登记或运行。

## 7. 风险与未决问题

1. **K>1 静态累加的同步顺序**：AB0 首次把同行的 2×a00 low=0 重复两次；没有 device 先例。
   若失败，优先怀疑同步/等待批次，而不是 MUL/ADD 数值语义。
2. **A 标量广播的 4 字节粒度**：rowparam 有 4 字节先例、S1i 有 T=5 行对齐先例，但两者不在
   同一 ABI/窗口组合中；AB1a 必须单变量验证。
3. **B 描述符 8 行 box/窗口**：三描述符组合没有 stock 先例；B 8 行 setup 仍属推断。
4. **C 行未写部分的未定义性**：任何 M<8 的探针都只能比较有效行；脚本/meta 需要
   `valid_output_bytes` 之类的字段，否则无法正确判定。
5. **图级合并的数值与性能**：合并顺序改变舍入；节点数 64/74+63/73，性能目标很可能不达标。
6. **prepack/gather**：动态 A 的打包是本设计未解决的主要非内核成本；AB2 也不自动消除
   A chunk 的 padding/提取。
7. **f16、偏置/激活、N>512、M>8**：本设计先专注 f32、N=512、M≤8；f16 需另验
   输入转换（758/02）、box 宽度（f16 是 1 KiB/行）和舍入；不要混入第一探针。
8. **字段解码缺口**：f00/f10、描述符窗口/绑定、TMA 多次装载/推进语义仍未完整解码；
   本稿所有 setup 变化都只做经验/对照，不宣称机制已解出。
9. **S1i 的登记状态**：写本稿时 S1i 仍只是离线产物；本稿完成时 guard §9.60 已登记其 SHA
   （非本任务），device NOT RUN；本报告不依赖 S1i 真机结果。
10. **性能目标**：若 lead 要的是生产 GEMM，而不是正确性桥，建议把资源先投入
    “B 多行 box + 窗口/绑定 + 重复 TMA load/advance”的硬件语义验证，而不是继续堆静态展开。

## 8. 建议 lead 决策

1. 是否批准先做 **AB0**（M=3,K=2,N=512，新离线候选，不登记/不上设备直到本地验证）？
2. AB0 通过后，是否批准 **AB1a → AB1b**（4 字节广播 → M=8,K=7）作为下一门控？
3. 是否需要同时准备 **AB2**（3 描述符自然布局，需 B 8 行 box）的离线设计/负例，还是等
   AB1 结果后再决定？
4. 是否接受“图级 K 分块 + pointwise add”作为正确性路线，同时明确它不作为性能交付？
5. 动态 A 的 prepack 是由图编译器/layout_ops 负责，还是先只支持预打包输入（探针）？
6. f16 与 f32 的优先级；本稿第一探针建议只用 f32。

## 9. 证据索引（供复核）

- `notes/xmnpu-p2-gemm-static.md` §15.2（T 语义）、§15.3（2×a00 low 扫描/K=2 失败）、
  §15.4（C 8 行未定义）、§17（S1d/S1f 真机、word8 d44）、§18（S1i 176 词、2 描述符、
  A/C 8 行、T=4/5、word37 等）。
- `notes/xmnpu-p2-tmaloop-v5-safe.md` §1–§3（静态链/8 行 A/C setup/144 词）、§7–§9（guard/风险）。
- `notes/xmnpu-p2-tmaloop-v4.md` §7（P-G1/v3a 失败、静态展开替代）。
- `notes/xmnpu-p2-gemm-probe.md` §8–§10（count 循环失败与静态对照背景）。
- `notes/xmnpu-p2-reduce-gemm-design.md` §1（rowparam 4 字节广播、TMA box 限制、无 FMA）、
  §3（旧 `gemm_v1` K-loop、ABI 槽位、TMA-in-loop 缺口）。
- `notes/xmnpu-tileir-reduce.md`（9 级 fold 水平归约）。
- `tools/xmnpu_kernels_dense.py`（DemoAdd 112 词、3 描述符/A+B/C）、
  `tools/xmnpu_kernels_tile.py:230-255`（`demo_add_args` 的 box_rows 限制）、
  `tools/xmnpu_p2_tmaloop_v5.py`（stock/static8/v5safe 词表）、
  `tools/xmnpu_p2_gemm_static.py`（stock unary/2 描述符 A/C、S1d/S1h/S1i 生成器）、
  `tools/xmnpu_guard.py`（ABI/模板/登记；本稿未改）。
