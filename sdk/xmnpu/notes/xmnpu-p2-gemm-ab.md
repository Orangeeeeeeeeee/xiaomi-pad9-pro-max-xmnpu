# P2-AB0 最小真实 A·B 静态探针（guard 已登记；真机单窗 PASS）

> 日期：2026-12-24
> 执行：kc-elem
> 状态：**guard 已登记；真机单窗 PASS（2026-12-24 05:23:43，唯一窗口，无重试）**；
> `meta.device_verified=false` 为冻结产物字段，不改动（AB0 产物 SHA 已由 guard 登记），
> 真机结果以 §10 与 evidence 为准。
> 任务：tree-32da4e82a762abff / `gemm-ab0-offline`。
> 前置决策：lead 批准先做 AB0（M=3,K=2,N=512 f32），先只支持**预打包 A**；f32 先行；暂不做 AB2；图级 K 分块只作为未来正确性路线，不作性能承诺。设计依据见 `notes/xmnpu-p2-gemm-next.md`。

## 0. 结论

- AB0 是首个**真实 A·B 乘加**的静态探针：1536 个输出元素（3×512），K=2，无 count read/update、无回边、无 B 描述符，完全沿用 S1d/S1i 已验证的 stock 8 行骨架、T=4/T=5 偏移、MUL/ADD、a20 T=8 与 4 参 ABI。
- 输入预打包为一个标准 8×512 f32 A 窗口：行 0/1 是 B 的 k=0/1 两行，行 2..7 是 6 个均匀 A 标量行（顺序 `A00,A01,A10,A11,A20,A21`）。通过组合 `a00 T=4`（取 B 行向量）与 `a00 T=5`（v5 为 uniform offset，取 A 行首标量并在 512 lanes 得到同一值，等效广播）在 512 lanes 上做 rank-1 累加，得到真实 matmul 的前 3 行。
- C 仍使用 stock 的 512×8 C 窗口，TMA 会写出 8 行；本次只计算并比较输出行 0..2（`out[0:6144]`），**行 3..7 是未计算 SMEM 被 TMA 拷出的未定义数据**，任何情况下不比较。
- 离线证据：生成器/测试/门禁自测全部通过；`--emit` 重放 6 个文件逐字节一致；独立 NumPy 逐 k f32 参考与 ELF 语义逐 bit 一致；guard strict 预检在登记前按预期 FAIL（errors=19），kc-guard3 独立复核登记后 strict PASS（waived=19，无新形式；见 §10）。详细命令与结果见 §6。
- 真机（2026-12-24 05:23:43，唯一单窗，lead 执行）：`xmnpu_p2_gemm_ab_run.py --run --confirm-window` PASS；输出 16384 B，仅比较 `out[0:6144]` 与 expected 逐字节相同（sha `c49be999…`），full out sha `fae179aa…`；runner rc=0（0.108 s，Launch/Stream/DeviceSync=0；graph launch 1.109 ms），health 前后及 boot_id 不变，cleanup ok；证据 `artifacts/xmnpu/p2gemm_static/evidence_ab0_20261224_052343/`。详见 §10。

## 1. 范围与非目标

做：

- 新文件隔离的最小真实 A·B 探针，M=3,K=2,N=512,f32；输入预打包为 stock A 窗口；目标仅为验证 A·B 数据通路、偏移/等待顺序与 K=2 累加语义。
- 产出可审计 ELF / plan / input / expected / meta / SHA256SUMS；独立 CPU 参考逐字节比较；离线门禁 `--check`；失败分诊与窗口前置条件。

不做（本任务约束）：

- 不修改 S1i/S1d/S1h 相关生成器、测试、设备脚本、产物，不改 `notes/xmnpu-p2-gemm-static.md`，不改 `tools/xmnpu_guard.py`；不登记 guard；不触 adb/设备/远端；不 commit。
- 不支持动态 gather A、通用 B 布局、AB1a/AB1b、AB2、K 分块图链、f16/int8、性能承诺。AB1a/AB1b 待 AB0 真机结果后再推进。

## 2. 语义、布局与 CPU 参考

### 2.1 矩阵与输出

```
A (3×2 f32) = [[ 1.0, 2.0],
               [-3.0, 4.5],
               [ 0.25,-0.5]]
B (2×512 f32): rng.standard_normal(seed=20261227)
C[m,i] = rn(rn(+0.0f + rn(A[m,0]*B[0,i])) + rn(A[m,1]*B[1,i]))
```

- 逐 k 顺序、两次 f32 舍入（`602/00 MUL` 后 `602/01 ADD`），**无 FMA、无 BLAS**。`np.matmul` 因 FMA/累加顺序在个别 lane 与标量参考差 1 ULP，因此不作为 expected 来源（见 §5.2）。
- 输出 `C` 为 3×512 f32 = **6144 B**；输入窗口 8×512 f32 = **16384 B**；输出缓冲区 8×512 f32 = **16384 B**。
- B 的固定边界 lane：`B[0,0]=-0.0, B[1,0]=1.0, B[0,1]=2.0, B[1,1]=-3.0, B[0,2]=1e-20, B[1,2]=-1e-20, B[0,511]=1e20, B[1,511]=-1e20`；其余为种子 20261227 的 standard normal `f32`。
- 已知参考点：输出 lane 0 的 3 行为 `2.0 / 4.5 / -0.5`；行 0 lane 511 为 `-1e20`。测试覆盖 lane 0/1/2/511。

### 2.2 预打包 A 窗口（8×512 f32，行跨度 0x800 = 2048 B）

| W 行 | 内容 | 取法 | 偏移 |
|---:|---|---|---:|
| 0 | `B[k=0,:]` | `a00 T=4`（v4） | 0x0000 |
| 1 | `B[k=1,:]` | `a00 T=4`（v4） | 0x0800 |
| 2 | `A[0,0]` 均匀行 | `a00 T=5`（v5 uniform offset，等效广播） | 0x1000 |
| 3 | `A[0,1]` 均匀行 | `a00 T=5` | 0x1800 |
| 4 | `A[1,0]` 均匀行 | `a00 T=5` | 0x2000 |
| 5 | `A[1,1]` 均匀行 | `a00 T=5` | 0x2800 |
| 6 | `A[2,0]` 均匀行 | `a00 T=5` | 0x3000 |
| 7 | `A[2,1]` 均匀行 | `a00 T=5` | 0x3800 |

说明：

- 语义上 A 的行 2..7 只需行首标量；生成器为便于检查/审计把整行填成同一常量。`T=5` 的 v5 是每 lane 相同的 uniform offset（如 0x1000），各 lane 用同一偏移读同一行首地址，等效广播到 512 lanes。这是 offset-vreg 语义的推论，不是“T 选择 broadcast”；S1d/S1i 真机 PASS 及 S1i 的 8 行独立单窗 PASS 已支持该语义（`notes/xmnpu-p2-gemm-static.md` §15.2/§17/§18.8）。
- `T=4` 读 B 行向量到数据 vreg；`T=5` 通过 uniform v5 偏移读 A 标量（每 lane 同一地址，等效广播）。T 语义是偏移 vreg 索引，不是窗口索引（见 §3.3）。
- 输入由 `build_ab0_input()` 生成，种子 `20261227`，`C` 期望由 `simulate_ab0()` 的独立顺序 f32 乘加循环生成；不复用 S1i/S1d/S1h/static8 的 input/expected。

### 2.3 执行数据通路（每个输出行 m，K=2）

对 m=0..2：

1. 设置 B k=0 / A[m,0] 的偏移与基址；`a00 T=4` 载入 B[0,:] 到 v2，`a00 T=5` 通过 uniform v5 载入 A[m,0] 的广播值到 v3；`sync (low=0, b5l=4)` 等待 load；`movi_v v1=0`；`MUL v2=v2*v3`；`ADD v1=v1+v2`。
2. 设置 B k=1 / A[m,1]；重复 `a00 T=4` + `a00 T=5` + `sync(low=0)` + `MUL` + `ADD`，累加进同一 `v1`。
3. `a20 T=8` 把 v1 写到 C 窗口第 m 行（`v8=0x10000+0x800*m`）；`sync(low=0x7000, b5l=4)` 等 store。
4. 三次后：`sync7` → `sync3` → `D4C/06` 标记 → stock cleanup → stock C_SETUP → EXIT → 4 NOP。

任何 K=2 中间结果都不单独回写；只在两对乘加之后做一次 a20。

## 3. ELF / ABI / plan

### 3.1 固定标识

| 项 | 值 |
|---|---|
| kernel | `ProbeGemmAb0M3K2N512F32` |
| module | `probe_p2_gemm_ab0.mida` |
| template | `gemm_probe_ab0_f32` |
| probe | `P2-AB0` |
| geometry | `512,8,1:512,8,1,1:512,8,1,1` |
| stem | `gemm_ab0_m3k2n512` |
| ELF 文件名 | `probe_ProbeGemmAb0M3K2N512F32_30b9ed3700.elf`（SHA 前 10 hex） |
| words / text | 144 words / 1152 B |
| ELF 大小 | 2664 B |
| dsmem | 128 KiB（`.bss 0x20000`，`llvm.xmnpu.kernel.ProbeGemmAb0M3K2N512F32.dsmem`） |

### 3.2 ABI 与 k_arg

- 4 参 ABI，和 S1d/S1i 同型：
  - `k_arg = 0003020304020502`（4×u16：a buffer 0x0300/size 0x0302、c buffer 0x0304、launch 0x0206×? 等，沿用 stock；不引入第 5 个参数/count）。
  - `k_abi = 1c0b00012026000018000000`（sreg=28, vreg=11, dsmem units=128, control_raw=0x2620, mode_raw=0x18）。
  - `info = 000000000000000007000000`。
- 没有 u64 count 参数，没有 `tma:b` 描述符，没有第三个 descriptor。
- 与 S1d/S1i 相同：`word8` 保留 stock d44；`word34` 保留 D4C/06 标记；无 `D02/13` count read，无 `D4C/02` 回边。

### 3.3 plan（`gemm_ab0_m3k2n512.xkg`）

```
buf a 16384 zero
buf c 16384 zero
node n0 probe_ProbeGemmAb0M3K2N512F32_30b9ed3700.elf ProbeGemmAb0M3K2N512F32 \
  arg=tma:a:3:0:512,8,1:512,8,1,1:512,8,1,1 \
  arg=tma:c:3:1:512,8,1:512,8,1,1:512,8,1,1 \
  arg=u32:0 arg=u32:0 \
  block=512 dispatch=1 traversal=0 shared=0x20000
```

- 单 node；a/c 两个 TMA descriptor 槽，box 均 `512×8`，窗口 a=0x0000 / c=0x10000（由 stock A_SETUP/C_SETUP 决定，未改 f00/f10 几何）。
- 没有 `tma:b`；B 的 k 行位于 A 窗口的行 0/1；无 B 描述符/AB2 语义。
- plan 结构与 S1i 完全同型（仅 kernel/module/文件名与注释不同）：两 descriptor、4 参、`block=512 dispatch=1 traversal=0 shared=0x20000`。

### 3.4 `T`、`reg` 与同步（审计依据）

- 本探针的 `a00/a20` 形式中，`T = low[15:12]` 指示偏移 vreg（v0..v15），`reg = data vreg`；`T` **不是**描述符窗口号。该结论来自 S1d/S1i（§15.2）并由真机 PASS 支持；AB0 沿用同一编码，未引入新指令族。
- `T=4` 偏移为向量 ramp（v4=0x800r+v0），`T=5` 的 v5=0x800r 是 uniform offset（每 lane 相同）；各 lane 读同一行首地址，因此得到同一标量（等效广播，非 T 字段的 broadcast 选择器）。AB0 分别用 T=4 取 B 行、T=5 取 A 标量；**两者在真实 A·B 中的组合是新的**。
- 每条 2×a00 后用 `sync(0x01, low=0, reg=0, b5l=4)` 等 load；每个 a20 后用 `sync(0x01, low=0x7000, reg=0, b5l=4)` 等 store；最后 `sync7` + `sync3`。S1c_c 的 2×a00 + low=0x7000 失败、改为 low=0 的 S1d 成功；AB0 保持每一对后 low=0。
- 每行有 **两对** 2×a00（K=2）累加到同一 v1，中间没有 a20；这是 AB0 首个新风险点（见 §7）。

## 4. 144 词逐词审计

### 4.1 区域布局

| 词区间 | 数量 | 内容 |
|---|---:|---|
| 0..34 | 35 | stock prefix：prologue 0..7、word8 d44、A_SETUP 9..33、D4C/06 标记 34 |
| 35..44 | 10 | S1i 式 init：ramp、`movi_v v4=0`（word37）、B/A/C base 与常量 |
| 45..65 | 21 | 行 m=0：4×a00、2×load sync、2×MUL/ADD、a20、store sync |
| 66..86 | 21 | 行 m=1：同模板，B/A/C 偏移改用 row / 0x800 |
| 87..107 | 21 | 行 m=2：同模板 |
| 108..110 | 3 | `sync7`、`sync3`、D4C/06 marker |
| 111..114 | 4 | stock cleanup（复制 stock[102:106]） |
| 115..138 | 24 | stock C_SETUP（复制 stock[106:130]） |
| 139 | 1 | stock EXIT（stock[130]） |
| 140..143 | 4 | NOP 补齐到 144 词 |

关键词位：

- `word8 = 0xD44F7F0200000017`（stock d44 保留）
- `word34 = 0xD4C00F0600000000`（A/C marker）
- `word37 = 0x70204F0200000000`（`movi_v v4=0`；S1d 为 `...0800`）
- 标记在 34/110；cleanup 在 111..114；C_SETUP 从 115；EXIT=139；4 NOP=140..143。
- 无 count read（`0xD02FAF1300006004`）、无 count update（`0xD02FAF130000C004`）、无回边；测试包含负例，会拒绝这些词。

### 4.2 每行 21 词模板（以 m=0，词 45..65 为例）

| 词 | 值（hex） | 语义 |
|---:|---|---|
| 45 | `70204f0200000000` | movi_v v4=0（B row0 基址） |
| 46 | `60204f1400004100` | 602/14 base v4 = v0 + v4（加 ramp） |
| 47 | `70205f0200001000` | movi_v v5=0x1000（A[0,0] 行首） |
| 48 | `70208f0200010000` | movi_v v8=0x10000（C row0） |
| 49 | `60208f1400008100` | 602/14 base v8 = v0 + v8 |
| 50 | `a000200004104000` | a00 T=4，B 行向量 → v2 |
| 51 | `a000300004105000` | a00 T=5（v5 uniform offset），A[0,0] → v3 |
| 52 | `d600040100000000` | sync load-wait low=0（2×a00 后） |
| 53 | `70201f0200000000` | movi_v v1=0（累加器） |
| 54 | `60202f0000003102` | 602/00 MUL v2 = v2*v3 |
| 55 | `60201f0100002101` | 602/01 ADD v1 = v1+v2 |
| 56 | `70204f0200000800` | movi_v v4=0x800（B row1 基址） |
| 57 | `60204f1400004100` | 602/14 base v4 = v0 + v4 |
| 58 | `70205f0200001800` | movi_v v5=0x1800（A[0,1] 行首） |
| 59 | `a000200004104000` | a00 T=4，B row1 → v2 |
| 60 | `a000300004105000` | a00 T=5（v5 uniform offset），A[0,1] → v3 |
| 61 | `d600040100000000` | sync load-wait low=0 |
| 62 | `60202f0000003102` | MUL |
| 63 | `60201f0100002101` | ADD（累加到 v1） |
| 64 | `a200100004108000` | a20 T=8，v1 → C row0 |
| 65 | `d600040100007000` | sync store-wait low=0x7000 |

行 m=1（词 66..86）、m=2（词 87..107）使用同一模板，仅以下立即数不同：

| 行 m | 第一对 `v5` | 第二对 `v5` | C 基址 `v8` | 绝对词区间 |
|---:|---:|---:|---:|---:|
| 0 | 0x1000 | 0x1800 | 0x10000 | 45..65 |
| 1 | 0x2000 | 0x2800 | 0x10800 | 66..86 |
| 2 | 0x3000 | 0x3800 | 0x11000 | 87..107 |

完整 144 词十六进制见附录 A；机器可读的全部字段（layout、差异、contract、风险和 SHA）在 `artifacts/xmnpu/p2gemm_static/ab0/meta.json`。上表的“a00 T=5”均依赖 v5 的 uniform offset 语义（见 §3.4）。

## 5. 与 stock / S1d / S1i 的逐词差异

### 5.1 差异索引（直接由构建后的词数组比较）

| 对照 | 长度（对照 / AB0） | AB0 相同词区间 | AB0 不同词区间（词数） | 要点 |
|---|---:|---|---|---|
| stock unaryABSFloat | 144 / 144 | `0..36`、`86`、`140..143` | `37..85`、`87..139`（102） | 从 word37 起 init/body 不同；stock 的 8 行 ABS body 被替换；word86 恰好同值（store wait） |
| S1d | 144 / 144 | `0..36`、`38..44`、`140..143` | `37`、`45..139`（96） | 只有 word37 和 body/tail 不同；S1d word37=`movi_v v4=0x800`，AB0=`v4=0` |
| S1i | 176 / 144 | 公共前缀 `0..44` | 公共区间 `45..143`（99） | S1i 还有 144..175；AB0 无对应；两者 0..44 完全相同 |

注意：上表是严格按索引逐个比较的“不同”区间；S1d/S1i 因为 body 缩短/移位，很多同值词会落在不同绝对索引。若把 AB0 的 45..107 与 S1i 的某一段“看起来相同”直接比较，会误判；请以本表索引和 §4 模板为准。

### 5.2 具体差异说明

**对比 stock unaryABSFloat**

- 词 0..34 完全一致（prologue、word8 d44、A_SETUP 9..33、marker 34）。因此 A/C 描述符的 stock 几何（`f00=0x1700c` / `f10=0x100c`）被完整复用。
- 词 35..36 也一致；从 37 起：
  - stock 的 8 行 ABS/ADD body（包含 8 组 a00 等）在 AB0 中被 35..44 init + 45..107 三行真实 A·B 组替代。
  - stock cleanup 在 102..105、C_SETUP 106..129、EXIT 130；AB0 整体移到 111..114、115..138、139，并在 108..110 插入 `sync7/sync3/D4C06`。
  - stock 的 131..143 NOP 区在 AB0 仅 140..143 为 NOP；这两段恰好有 140..143 的 4 个 NOP 同值。
- 输入/输出语义不同：stock 输入是 8×512 f32 任意值、输出是 `abs(x)+...` 类逐点 unary 的 8 行；AB0 输入是预打包窗口、只比较 3×512 真实 A·B 结果。word86 相同只是 store wait 常量，不代表语义相同。

**对比 S1d**

- S1d 是 144 词、ABI 同型、word8 d44 保留、行 0 的单次乘积（`word37` 取 A row1 base 0x800）静态探针；AB0 把行 0 改为 K=2 真 A·B，并扩展到三行。
- AB0 词 37 为 `movi_v v4=0`（与 S1i 同），S1d 为 `v4=0x800`（与 S1h 同）。AB0 每行显式设置 v4/v5/v8。
- body：S1d 45..54 是单个 `2×a00 T=4/T=5 → sync low=0 → MUL/ADD → a20 T=8 → sync low=0x7000` 后接 `sync7/sync3/marker`；AB0 45..107 是三组 21 词，每组两对乘加累加进 v1 后一次 a20/store wait。
- 指令计数变化：`a00` 2→12、MUL 1→6、ADD 1→6、load sync 1→6、a20 1→3、store sync 1→3。
- tail 从 S1d 52..54 改为 108..110；cleanup 55..58→111..114；C_SETUP 59..82→115..138；EXIT 83→139；NOP 从 60 个（84..143）变为 4 个（140..143）。
- 输入/期望不同：S1d 用 S1b 的 8×512 input，expected 仅 2048 B（row0）；AB0 用新 16384 B 预打包输入，expected 6144 B（3 行）。

**对比 S1i**

- S1i 和 AB0 的 0..44 完全相同（prefix+init，包括 word37 v4=0、word8 d44、A_SETUP、marker34），ABI/plan 几何也相同（4 参、2 TMA a/c、512×8、vreg11/dsmem128）。
- 数据体：S1i 的 row0 为 7 词（45..51），后面 7 组 13 词（52..142）做“每行独立乘积”：8 个输出行各用一次 `a00 T=4/T=5 + sync low=0 + MUL/ADD + a20 T=8 + store wait`；AB0 是 3 组 21 词（45..107），每组**两次**乘加共用 v1（K=2 累加）再存一行。
- 尾部：S1i 有 176 词，tail 143..145、cleanup 146..149、C_SETUP 150..173、EXIT 174、NOP 175；AB0 144 词，tail 108..110、cleanup 111..114、C_SETUP 115..138、EXIT 139、NOP 140..143。
- 指令计数：AB0 12 a00/6 load waits/3 a20/3 store waits；S1i 16 a00/8 load waits/8 a20/8 store waits。
- 输入/期望：S1i 8 行独立随机行（seed 20261226），`y[r,i]=rn(x[r,i]*x[r,0])` 全 8 行 16384 B；AB0 是种子 20261227 的预打包 A 窗口，真实 3×2×512 矩阵乘，仅比较 3 行 6144 B。旧 S1i expected 不复用。

## 6. 产物、SHA 与测试命令/结果

### 6.1 产物（`artifacts/xmnpu/p2gemm_static/ab0/`）

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `probe_ProbeGemmAb0M3K2N512F32_30b9ed3700.elf` | 2664 | `30b9ed37007321ec4c75e4049c321a0872f89b00ddf5e254e21bc82215897235` |
| `gemm_ab0_m3k2n512.xkg` | 466 | `070012066df3340af3100b14c3b7d7604b1b0991787514c34bb3625881f5e226` |
| `gemm_ab0_m3k2n512.input.bin` | 16384 | `d9a8b8d80a57e278df8962f12f7b1c101a84bcd57261ee460d79ed6684bbbb33` |
| `gemm_ab0_m3k2n512.expected.bin` | 6144 | `c49be9999e9014c81078f25b3885ee892dfa007986fded3c8b02b7e6aa04bd59` |
| `meta.json` | 20701 | `3ad4c29ffae83e3e1960aad4a8afe61d55de38c847657d4ecd7b8b4149365b68` |
| `SHA256SUMS` | 466 | `4ba7aa87d5c2d8d559ad4c887450222a21b641c19a2ba0074c7246d40d7ee7a5` |

- `meta.json` 含 34 个顶层字段（abi、tma、layout、geometry、compare、语义、stock/S1d/S1i 差异、风险、完整 contract 等）。
- `--emit` 到临时目录重放后，6 个文件与上述产物 `cmp` 全部逐字节一致。
- 本次新增文件清单：
  - `tools/xmnpu_p2_gemm_ab.py`（927 行）
  - `tools/test_xmnpu_p2_gemm_ab.py`（583 行）
  - `tools/xmnpu_p2_gemm_ab_device.py`（335 行）
  - `tools/test_xmnpu_p2_gemm_ab_device.py`（245 行）
  - `notes/xmnpu-p2-gemm-ab.md`（本文件）
  - `artifacts/xmnpu/p2gemm_static/ab0/`（6 文件）
- 本任务没有修改上述之外的现有文件；仓库里现有的 guard/S1i 相关修改是并行任务改动，不属于本任务（见 `git status`）。未 commit。

### 6.2 测试/门禁命令与结果

统一使用 `tools/mlvenv/bin/python`。

| 命令 | 结果 |
|---|---|
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab.py` | `AB0 TEST: passed=250 failed=0`，rc=0 |
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab_device.py` | `AB0 DEVICE TEST: passed=66 failed=0`，rc=0 |
| `tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab_device.py --check --skip-guard` | `AB0 GATE: PASS (artifacts/recipe only; guard skipped)`，rc=0 |
| `tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab_device.py --check` | 当前 rc=1：唯一阻断是 guard strict（新 SHA 未登记，19 errors） |
| `tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab.py --emit --out-dir /tmp/ab0_replay` + `cmp` 6 文件 | 6/6 逐字节相同，rc=0 |
| `tools/mlvenv/bin/python tools/xmnpu_guard.py plan --summary --elf-root artifacts/xmnpu/p2gemm_static/ab0 artifacts/xmnpu/p2gemm_static/ab0/gemm_ab0_m3k2n512.xkg` | `FAIL (strict=True errors=19 warnings=0 infos=0 waived=0)`，rc=1 |
| `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` | `Ran 188 tests ... OK`；`GUARD TEST: ran=188 failures=0 errors=0 skipped=0 -> PASS`，rc=0 |
| `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` | `Ran 65 tests ... OK`，rc=0 |
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static.py` | `1145/1145 PASS`，rc=0（只读回归；并行的 S1i/guard 改动未破坏） |

测试重点：

- 生成器的 144 词结构/常量、无 count read/update、无回边、word8 d44、marker 34/110、每行 4 a00/2 load sync/2 MUL/2 ADD/1 a20/1 store sync、tail/cleanup/C_SETUP/EXIT 位置；对篡改词/错误 ABI/错位、错误 plan 等负例有拒绝测试。
- 独立 NumPy 标量 f32 参考（k 顺序、两次舍入）与 `simulate_ab0` 逐 bit 一致；不使用 BLAS expected；边界 lane 0/1/2/511 覆盖。
- ELF 解析、符号、ABI 字节、plan 正反例、meta/contract；`--emit` byte-identical；与 S1 生成器隔离（AB0 生成器不导入 S1 生成器/设备门禁；测试仅只读导入 S1 生成器及其 stock 常量，用于旧 SHA denylist 与边界对照，不修改旧产物）。
- 离线门禁：精确 pin（6 文件集合）、SHA256SUMS、重生成对比、ELF/plan 检查、S1i denylist、guard 可选严格检查；篡改 expected、篡改 plan（仅追加注释）、多文件、缺文件、错误目录均 fail-closed；`--help`/源码检查确认没有 `--run` 或 adb 调用。

## 7. guard strict 预检（未登记状态，预期失败）

当前（2026-12-24 05:00 左右）：

```
== PLAN artifacts/xmnpu/p2gemm_static/ab0/gemm_ab0_m3k2n512.xkg : FAIL
   (strict=True errors=19 warnings=0 infos=0 waived=0) ==
  ERROR ISA_CTRL_UNVERIFIED  ... kernel=ProbeGemmAb0M3K2N512F32 (x2):
    [elf probe_..._30b9ed3700.elf] d4c/06 control form at 0x110 is not decoded (gaps G-03)
  ERROR ISA_SYNC_UNVERIFIED  ... (x17):
    [elf probe_..._30b9ed3700.elf] unverified sync/barrier pattern at 0x70
    (kernel ProbeGemmAb0M3K2N512F32): b4=0x2 reg=0x0 low=0x0 b5l=0x1;
    observed d60 variant but not the documented verified d60/01 reg=0 low=0 b5l=1 form (gaps G-04)
```

- 19 = 2× `ISA_CTRL_UNVERIFIED`（D4C/06 控制形式未解码，G-03）+ 17× `ISA_SYNC_UNVERIFIED`（存在未在 guard 已验证表中登记的 sync 形式，G-04；上面是该聚合错误给出的样本形式之一）。
- 这是**新 ELF/plan SHA 未登记**的预期结果，不是新探针的缺陷证明；不要用 `--lax`/waiver 绕过。按本任务约束，本任务没有修改 `tools/xmnpu_guard.py`、没有登记 AB0（S1i 已由 kc-guard3 登记并在 2026-12-24 04:50 真机单窗 PASS，见 `notes/xmnpu-guard.md` §9.61 与 `notes/xmnpu-p2-gemm-static.md` §18.8；AB0 尚未登记）。guard 严格 PASS 必须由 kc-guard3/lead 在审查后完成。
- 登记/窗口审查需要的信息：
  - ELF SHA-256 `30b9ed37007321ec4c75e4049c321a0872f89b00ddf5e254e21bc82215897235`；
  - plan SHA-256 `070012066df3340af3100b14c3b7d7604b1b0991787514c34bb3625881f5e226`；
  - contract：见 `meta.json["contract"]`，包括 144 词布局、4 参/2 TMA A/C、无 B descriptor、较 stock/S1d/S1i 的差异、`device_verified=false`、`artifact_dir=artifacts/xmnpu/p2gemm_static/ab0`。
- 注意 guard 当前仍会把 `ISA_CTRL_UNVERIFIED`/`ISA_SYNC_UNVERIFIED` 计入 strict errors；是否需要更新 guard 的白名单/已验证模式表由 guard 责任方决定，本任务不代做。
- 建议登记时新增 AB0 专属模板契约 `gemm_probe_ab0_f32` + 精确 ELF/plan/contract SHA 映射（参照 S1i 的 `gemm_probe_static_s1i_f32`），并审查 2×D4C/06 与 17×sync 变体；不要直接套用 S1i 的“176 词/8 行全比较 16384 B”契约，AB0 是 144 词、仅比较 6144 B。是否增加 waiver/已验证模式由 guard 责任方按流程决定。

## 8. 失败分诊与窗口前置条件

### 8.1 单窗口前必须满足

1. kc-guard3/lead 审查并**精确登记** AB0 ELF/plan SHA 与 contract（新增 `gemm_probe_ab0_f32` 模板契约/SHA 映射；参照 S1i §9.61 流程）；`tools/xmnpu_guard.py plan --summary ...` 对 AB0 达到 `PASS (strict=True errors=0...)`。
2. `tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab_device.py --check` 通过（而不是仅 `--skip-guard`）；新测试保持全部通过。
3. lead 审批一个**单次**真机窗口；设备锁（`flock`）/超时（建议 30 s 或与现有窗口一致）/健康检查/证据目录由窗口脚本负责；确保没有并发 NPU 任务。
4. 只比较 `out[0:6144]`；输入 16384 B、输出缓冲 16384 B，行 3..7 未定义，不读不比较。
5. 不得重试：FAIL 即停止、保留证据，回到离线分析；按 lead 约定决定是否冻结。

### 8.2 首个新风险与症状定位

- **首风险**：每行重复两次 `2×a00 + sync(low=0)`，并且两次的 MUL/ADD 结果累加在同一个 v1 中，中间没有 a20/回读；第二对的 `a00` 在第一对 ADD 后立即把新的 B/A 值写进 v2/v3，也没有额外的 ALU/WAR 等待。S1i 已经真机单窗 PASS（8 行独立单乘积，2026-12-24 04:50），但每行在进入下一行前经过了 a20 + store wait；AB0 的“同一行两对乘积累加 + 紧接重载”是新的，不能由 S1i 的 PASS 直接外推。
- 次要新组合：3 组 21 词，后面连续接 stock cleanup/C_SETUP；每组各自 a20 T=8 与 sync low=0x7000。S1h/S1i 验证过逐组/逐行 store，但是 176 词布局；本探针是 144 词、3 组。
- 语义组合新：T=4 取 B 行与 T=5 取 A 标量各自已验证，但同一条 A·B 中 K=2 的搭配未真机验证。
- 建议分诊顺序（先离线证据，再判断是否属于可解释的探针问题；不在窗口内反复试错）：
  1. 若全输出接近 `1.0` 或连 row0 都错：优先核对 word8 d44 是否保留、load-wait low=0 顺序、A/B 行偏移与 ABI/plan；对照 S1d 的已知 PASS 骨架。
  2. 若 row0 正确但 row1/row2 错：优先核对每行 v5 偏移（0x1000/0x1800 等）、C 行基址 v8 与 `a20 T=8` 的写入行、v1 是否在每行开始清零。
  3. 若输出有限但低位/1 ULP 级偏差：核对该元素在 f32 参考中的舍入顺序（两次舍入、无 FMA）；不要把 BLAS `np.matmul` 结果当 expected，也不要为此重复上机。
  4. 若个别行整行错位或 C 行 3..7 有数据：确认只比较 6144 B；行 3..7 本来未定义；若 row0..2 的 6144 B 正确，整体算通过。
- 预期输出已知值（测试断言）：lane0 行 0/1/2 = `2.0/4.5/-0.5`；row0 lane511 = `-1e20`；更多单元值由 `simulate_ab0` 逐 bit 生成。窗口结果需与 expected 6144 B 逐字节比对（注意 NaN/±0 的位模式）。
- 若因字节/指标不一致失败：记录原始 output、input、ELF/plan SHAs、guard 记录和窗口日志，标注 `device_verified=false`；不得静默改 expected 或复用其它变体输入。

### 8.3 剩余未验证项

- K=2 两对乘加累加到同一 v1 的顺序与同步（本探针核心新点）。
- 144 词、3×21 组布局与一次 a20/store 的完整窗口执行。
- T=4/B 行与 T=5/A 隔离标量的组合在真实 A·B 下是否严格等价（已分别验证）。
- 输出行 3..7 的未定义行为符合预期（写入未计算 SMEM；不比较）。
- 真机单窗已于 2026-12-24 05:23 完成并 PASS（§10）；`meta.device_verified=false` 为保持冻结 SHA 不改（结果见 evidence）；guard strict 已 PASS（waived=19）。
- 图级 K 分块、多 K 块组合、动态 A gather、f16/int8、AB1a/AB1b、AB2 均不在本探针范围。

## 9. 后续

1. 将本文件、产物 SHA、测试结果和 guard 19 errors 交 kc-guard3/lead；由他们决定/执行 AB0 精确登记（`gemm_probe_ab0_f32` 模板契约、SHA 映射、2×D4C/06 与 17×sync 变体审查/waiver）及 guard 规则审查。
2. 在得到 lead 单窗口批准后，使用独立窗口工具运行一次；首次失败先按 §8 离线分诊，不重试。
3. 若 AB0 真机通过，再按 lead 决策推进 AB1a/AB1b；此前不修改 AB0 语义/布局。若 AB0 FAIL，保留候选并记录症状，评估是否为 K=2 累加/偏移组合问题后再设计下一个隔离探针。

## 10. 真机单窗结果（2026-12-24 05:23:43）

- guard 复核登记：kc-guard3 `notes/xmnpu-guard-review-gemm-ab0.md`（sha
  `a3212998…`），guard §9.62，模板 `gemm_probe_ab0_f32`，ELF/plan 精确 SHA 与
  `NONWAIVABLE`；登记后 guard 192/192、preflight 65/65、AB0 250/250、AB0 device
  66/66、S1i 1145/1145 与 device 74/74、registry 7/7 全过；`--check`（不 skip-guard）
  `AB0 GATE: PASS`；严格预检 waived=19（d4c/06×2 + d60×17，无新形式）。
- 窗口实现：新增 `tools/xmnpu_p2_gemm_ab_run.py`（默认 host-only；`--run --confirm-window`
  才触设备）及 `tools/test_xmnpu_p2_gemm_ab_run.py`（6/6 PASS）：
  窗口前 host preflight（pins/recipe/guard strict）→ 设备 health（adb devices、boot_id
  `26dedf3e-…`、uptime、uid=0）→ mkdir 独立远端目录
  `/data/local/tmp/fsr4_npu/xmnpu/p2gemm_ab0_20261224_052343` → push ELF/plan/input/脚本 →
  在 `.devlock` `flock -x 0` 下 `timeout 30 ../xmnpu_kgraph_run --plan … --elf-dir . --in-file a:… --out-file c:out_ab0.bin`
  单次 → pull → 仅比较 `out[0:6144]`（输出长度仍须 16384 B）→ health after/transition →
  cleanup，**无重试、无变体切换**。注意此前 `xmnpu_p2_gemm_ab_device.py` 故意仅 check-only；
  本次新增 runner 未修改 guard 登记/既有冻结表/AB0 产物（`meta.device_verified=false` 保留）。
- 本地执行：`tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab_run.py --check` →
  `AB0 RUN PRECHECK: PASS`；`--run --confirm-window` 唯一窗口。
- 证据 `artifacts/xmnpu/p2gemm_static/evidence_ab0_20261224_052343/`
  （result.json、runner.txt、health_before/after.json、out.bin、run_ab0.sh、guard_summary.txt、
  sha256sums.txt）：
  - attempts=1、retry=false、failed_at=null；runner adb_rc=0、runner_rc=0、elapsed 0.108 s；
  - runner 日志：graph/exec 实例化 0.347 ms，节点 n0 dispatch=1 block=512 shared=131072，
    LaunchGraphAsync/StreamSync/DeviceSync 全 0（1.109 ms，1 iter）；
  - out_bytes=16384（output_size_ok=true），`out_sha256`（前 6144 B）
    `c49be9999e9014c81078f25b3885ee892dfa007986fded3c8b02b7e6aa04bd59` == expected，
    `out_full_sha256` `fae179aa7d48a44faff822311429c09f0c47ea6bb89a978452cca88f54cafb58`；
  - health before/after ok，boot_id 未变（`26dedf3e-08ea-45fa-84f7-a615a0c1101a`），
    uptime 单调，uid=0 保持；remote 清理 rc=0/ok。
- 结论：AB0 真机通过：M=3,K=2 预打包 A 的真实 A·B 乘加（同一 v1 上 `2×a00 T=4/T=5`
  两对 + MUL/ADD 累加，a20 T=8 只写 rows0..2）与 stock 同步/TMA 组合成立；rows3..7 未定义
  不比较。Gate M2 仍未达（AB0 仅静态最小证明）；AB1a/AB1b、更大 M/K、动态 A gather、f16/int8
  与性能矩阵未做。失败冻结表未新增；无新未验证 sync/ISA 形式。

## 附录 A：AB0 全部 144 词（小端 uint64，hex）

```
  0..  7  70000f1000000008 70201f0200000fff 6020013000001100 70201f0200000000 60204f2000001100 d2005f00000000f7 d000602000004005 d20f7f0000000006
  8.. 15  d44f7f0200000017 c000cf5000000800 c0000f2000020800 d2001f0100000010 d0016f230000100a d2001f0100000008 d600010200000000 d0001f2300001000
 16.. 23  d2006f01000000ff d0000f2000006000 d0000f2100001000 d2001f0100001000 70201f0100000000 70202f0100000012 50201f0001002101 70214f0400000101
 24.. 31  d2015f0000000013 d2017f0100000000 d2018f0000000017 d2019f0000000017 d201af0000000017 f00000000001700c d600030000000000 d00f7f21000050f7
 32.. 39  d600030200000000 d600070100000000 d4c00f0600000000 70201f0200000002 60200f3300001100 70204f0200000000 60204f1400004100 70205f0200000000
 40.. 47  70208f0200010000 60208f1400008100 70206f0200000800 70207f0200000004 70201f0200000000 70204f0200000000 60204f1400004100 70205f0200001000
 48.. 55  70208f0200010000 60208f1400008100 a000200004104000 a000300004105000 d600040100000000 70201f0200000000 60202f0000003102 60201f0100002101
 56.. 63  70204f0200000800 60204f1400004100 70205f0200001800 a000200004104000 a000300004105000 d600040100000000 60202f0000003102 60201f0100002101
 64.. 71  a200100004108000 d600040100007000 70204f0200000000 60204f1400004100 70205f0200002000 70208f0200010800 60208f1400008100 a000200004104000
 72.. 79  a000300004105000 d600040100000000 70201f0200000000 60202f0000003102 60201f0100002101 70204f0200000800 60204f1400004100 70205f0200002800
 80.. 87  a000200004104000 a000300004105000 d600040100000000 60202f0000003102 60201f0100002101 a200100004108000 d600040100007000 70204f0200000000
 88.. 95  60204f1400004100 70205f0200003000 70208f0200011000 60208f1400008100 a000200004104000 a000300004105000 d600040100000000 70201f0200000000
 96..103  60202f0000003102 60201f0100002101 70204f0200000800 60204f1400004100 70205f0200003800 a000200004104000 a000300004105000 d600040100000000
104..111  60202f0000003102 60201f0100002101 a200100004108000 d600040100007000 d600070100000000 d600030200000000 d4c00f0600000000 d2000f00000000f7
112..119  d0001f2000004000 d20f7f0000000001 d44f7f0200000018 c000cf5000000802 c0001f2000020802 d2002f0100000010 d0016f230000200a d2002f0100000008
120..127  d600010200000000 d0002f2300002001 d2003f01000000ff d0001f2000003001 d0001f2100002001 d2002f0100001000 70200f0100000001 70201f0100000012
128..135  50200f0002001100 70214f0400000100 d2015f0000000013 d2017f0100000000 d2018f0000000017 d2019f0000000017 d201af0000000017 d2001f0100010000
136..143  f10000000000100c d600030000000000 d00f7f21000000f7 d400000100000000 d400000000000000 d400000000000000 d400000000000000 d400000000000000
```

## 附录 B：关键可复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"

tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab.py --list
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab.py --emit --out-dir /tmp/ab0_replay
# 与正式产物逐字节对比：
for f in artifacts/xmnpu/p2gemm_static/ab0/*; do \
  cmp -s "$f" "/tmp/ab0_replay/$(basename "$f")" || echo "DIFF $f"; \
done

tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab.py
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab_device.py
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab_device.py --check --skip-guard
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab_device.py --check
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static.py

# guard strict 预检（预期在新 SHA 登记前 FAIL）：
tools/mlvenv/bin/python tools/xmnpu_guard.py plan --summary \
  --elf-root artifacts/xmnpu/p2gemm_static/ab0 \
  artifacts/xmnpu/p2gemm_static/ab0/gemm_ab0_m3k2n512.xkg
```
