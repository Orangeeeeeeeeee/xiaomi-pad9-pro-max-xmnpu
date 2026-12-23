# P2-AB1a：A 窗口 4 字节 uniform 广播探针（M=8,K=1,N=512 f32）

> 日期：2026-12-24
> 执行：kc-elem
> 状态：**guard 已登记（§7 为登记前预检）；真机单窗 PASS（2026-12-24 06:29:10，lead）**
> 任务：tree=a5b0ac6746790632 / Team task-4（`ab1a-offline`）
> 依据：`notes/xmnpu-p2-gemm-next.md` §4.1；baseline 为 S1d/S1h/S1i/AB0 与 rowparam 探针。

## 0. 结论

- AB1a 是第一个把已验证的 **a00 T=9** 4 字节 uniform offset 用在 **A 窗口**（offset ABI：A/C 两个 512×8 描述符 + 2 个 u32，4 参 ABI）的静态探针。它用行 0 的 `B[0,:]` 与行 1 的 8 个 A 标量（字节偏移 `0x800+4*m`）做 M=8,K=1 的真实 A·B 外积，8 行 C 全部写回并比较，有效输出 16384 B。
- 生成器产出 **192 词**（1536 B text）ELF：stock prefix 0..34 + init 35..44 + **8 × 13 词** 行组 45..148 + sync7/sync3/D4C06 149..151 + stock cleanup 152..155 + stock C_SETUP 156..179 + EXIT 180 + 11 NOP 181..191。每行组为 `a00 T=4 reg2`（B 向量）+ `a00 T=9 reg3`（A 标量）+ sync4 low=0 + `movi_v v1=0` + MUL + ADD + `a20 T=8 reg1` + sync4 low=0x7000。
- 语义：`y[m,i] = rn(+0.0f + rn(A[m] * B[0,i]))`；无 FMA、无累加（K=1）、无计数循环、无回边。A、B 布局与固定角点见 §2。expected 为 8×512 f32 = **16384 B**，独立 NumPy f32 逐元素生成；测试再用独立标量循环和独立 `np.matmul` 逐 bit 对照（三者一致）。
- 离线验证：生成器 `--build` 两次 6 个文件逐字节一致；AB1a 测试 **454/454** 通过；guard strict 预检在新 SHA 未登记状态下 **errors=26**（见 §7）；回归 AB0 250/250、guard 192/192、preflight 65/65、S1 static 1145/1145 通过。未登记 guard、未触 adb/设备、未 commit。
- 基线佐证：AB0 已在 2026-12-24 05:23:43 单窗真机 PASS（`notes/xmnpu-p2-gemm-ab.md` §10），证明同类的 `2×a00 + sync4 low=0`、T=4/T=5、MUL/ADD、a20 T=8、store wait 0x7000 在 4 参/2 描述符/8 行 C box 下可工作；S1i 也已真机单窗 PASS。AB1a 的唯一新组合是 **T=9 的 4 B uniform 偏移落在 A 窗口**，以及由此得到的 8×13 词布局。
- 登记与真机回填（2026-12-24 06:11–06:29，lead）：kc-guard3 独立复核并登记（guard §9.63、`notes/xmnpu-guard-review-gemm-ab1a.md`），guard strict `PASS (errors=0 waived=26)`、`--no-waiver` 仍 FAIL 26（既有 policy-only）；lead 用专用 runner `tools/xmnpu_p2_gemm_ab1_run.py` 单窗 PASS，evidence `artifacts/xmnpu/p2gemm_static/evidence_ab1a_20261224_062910/`，out 16384 B sha `086e8886…` == expected，8 行全部逐字节相等，attempt=1、无重试、health/boot/cleanup 正常（详见 §10）。

## 1. 范围与非目标

写范围（仅本任务）：

- `tools/xmnpu_p2_gemm_ab1.py`（新生成器）
- `tools/test_xmnpu_p2_gemm_ab1.py`（新测试）
- `artifacts/xmnpu/p2gemm_static/ab1/`（新 ELF/plan/input/expected/meta/SHA256SUMS）
- `notes/xmnpu-p2-gemm-ab1.md`（本文件）

不做（硬约束）：

- 不改 `tools/xmnpu_guard.py`，不改 S1/AB0 生成器、测试、设备脚本、产物与 `notes/xmnpu-p2-gemm-static.md`；不登记 guard。
- 不触 adb/设备/远端，不 commit；本任务不交付 AB1a 设备 runner。
- 不做 AB1b/AB2、K>1、动态 A gather、f16/int8、计数循环/回边、T=5 路径、B 描述符、性能承诺。若后续发现 A 窗口广播不可行，必须回报阻塞与证据，不能降级为 T=5 行对齐广播。

## 2. 语义、输入布局与 expected

### 2.1 公式与数据

- 固定 A 标量（顺序 m=0..7）：`[1.0, -0.5, 0.0, -0.0, 2.0, 1e-20, -1.5, 3.25]`，全部 f32。
- B 为 1×512 f32：`np.random.default_rng(20261228).standard_normal(512).astype(np.float32)`，再覆盖固定角点：
  - lane 0 = `-0.0`，lane 1 = `2.0`，lane 2 = `1e-10`，lane 3 = `-1e-10`，lane 511 = `1e20`。
- 输出 `y[m,i] = rn(+0.0f + rn(A[m] * B[0,i]))`（`rn` 为 f32 最近偶数舍入；`602/00 MUL` 一次舍入，`602/01 ADD` 再一次，无 FMA、无第三输入累加）。
  - 行 2（A=+0.0）与行 3（A=-0.0）按位全零；其余行非零。已知值示例：lane1 行 0/1/4/6/7 = `2.0/-1.0/4.0/-3.0/6.5`；行 5 lane 511 = `1.0`；行 0 lane 511 ≈ `1.000000020e20`。
- 输入是预打包 A 窗口，**不是**通用 A 矩阵：`B` 只有一行，A 只有 8 个标量。先只支持预打包 A（与 AB0 同约束）。

### 2.2 8×512 f32 A 窗口（16384 B，行跨度 0x800）

| W 行 | 字节范围 | 内容 | 用法 |
|---:|---:|---|---|
| 0 | 0x0000..0x07ff | `B[0,:]`（512 f32） | `a00 T=4`（v4 向量偏移）读入 v2 |
| 1 | 0x0800..0x0fff | `A[m]` 在 `0x800+4*m`（m=0..7），其余 0 | `a00 T=9`（v9 uniform 偏移）读 4 B 到 v3，512 lane 广播 |
| 2..7 | 0x1000..0x3fff | 全 0 | 由 A_SETUP 的 8 行 TMA box 装载但 kernel 不使用 |

- **读取方向/精确布局**：A 标量按 m 递增放在行 1 的前 32 字节；`v9 = 0x800 + 4*m`。B 向量放行 0，`a00 T=4 reg2` 从 `v4` 的每 lane 向量偏移读取；v4 的基址和 ramp 由每行组的 `movi_v(4,0)` + `BASE_B` 重建。
- **输出**：C box 仍是 stock 的 512×8（16384 B）。每行 m 用 `a20 T=8 reg1` 写一行，`v8 = 0x10000 + 0x800*m`；8 行都被写入并比较（没有未定义输出行）。
- 共享内存预算：A 窗口 0x0000..0x3fff，C 窗口 0x10000..0x13fff，共不超过 128 KiB；A_SETUP/C_SETUP 的 512×8 box 与 S1i/AB0 相同。

### 2.3 expected 的独立性与产物

- 产物 `gemm_ab1a_m8k1n512.expected.bin` 为 16384 B，由生成器 `simulate_ab1a()` 按 m 逐行做 NumPy f32 乘加（显式加 +0.0，无 FMA）生成，**不复用** AB0/S1b/S1d/S1h/S1i/rowparam 的 input/expected。
- 测试另写独立标量 Python f32 循环 `_reference_scalar()`，以及独立 `np.matmul(A.reshape(8,1), B.reshape(1,512))`（显式 `.astype(np.float32)`），与产物逐 bit 比较均一致。K=1 时 matmul 不涉及 K 累加顺序，因此此处与 AB0（K=2 时 matmul 会因 FMA 差 1 ULP）不同。

## 3. 执行数据通路、T/寄存器语义与指令来源

对每个 m=0..7，13 词行组（`start = 45 + 13*m`）：

| 组内偏移 | 词 | 指令/作用 | 来源与验证状态 |
|---:|---|---|---|
| 0 | `70204f0200000000` | `movi_v v4,0` | S1i/AB0 init 形式；每行重置 |
| 1 | `60204f1400004100` | `BASE_B`（v4 = v4 + v0 ramp，得到每 lane B 行偏移） | S1i/AB0 |
| 2 | `movi_v v9, 0x800+4*m` | 行 0 精确为 `70209f0200000800`，随 m 递增 4 | **本探针新组合**；T=9 词来自 rowparam |
| 3 | `movi_v v8, 0x10000+0x800*m` | 行 0 精确为 `70208f0200010000` | S1i/AB0 |
| 4 | `60208f1400008100` | `BASE_C`（v8 = v8 + v0 ramp，得到每 lane C 行偏移） | S1i/AB0 |
| 5 | `a000200004104000` | `a00 T=4 reg2`：B 行向量 → v2 | S1i/AB0，真机 PASS |
| 6 | `a000300004109000` | `a00 T=9 reg3`：A 标量 4 B → v3（uniform） | **rowparam T=9 词**，真机 PASS；A 窗口组合未验 |
| 7 | `d600040100000000` | `sync(b4=1, b5l=4, low=0)` | S1i/AB0（load wait） |
| 8 | `70201f0200000000` | `movi_v v1,0`（acc 清零） | S1i/AB0 |
| 9 | `60202f0000003102` | `602/00 MUL` | S1i/AB0；无 FMA |
| 10 | `60201f0100002101` | `602/01 ADD` | S1i/AB0 |
| 11 | `a200100004108000` | `a20 T=8 reg1`：v1 → C 行 m | S1i/AB0，真机 PASS |
| 12 | `d600040100007000` | `sync(b4=1, b5l=4, low=0x7000)` | S1i/AB0（store wait） |

- 行 m 的字节偏移：`v9 = 0x800+4*m`；`v8 = 0x10000+0x800*m`。位置索引：
  - 行组 `[45+13m, 57+13m]`；T=4 在 `50+13m`，T=9 在 `51+13m`；load wait `52+13m`；a20 `56+13m`；store wait `57+13m`。
  - 8 行总共：16 个 a00（8 T=4 + 8 T=9）、8 个 sync low=0、8 个 MUL、8 个 ADD、8 个 a20、8 个 sync low=0x7000。测试逐项计数并校验位置。
- **T 语义**：T 字段（`[15:12]`）选择 offset **vreg**，不是描述符窗口选择器；`a00/a20` 的 reg 字段（`[11:8]`）是数据 vreg。A/C TMA 描述符只负责把 8×512 box 搬进/搬出共享窗口；a00/a20 实际用 offset vreg 中的共享内存字节偏移：
  - `T=4`：offset vreg v4 是每 lane 不同的向量偏移（B 行向量）。
  - `T=9`：offset vreg v9 是每 lane 相同的 uniform 4 B 偏移（在 rowparam 中从 p 窗口 `0x2000` 读 scalar；此处从 A 窗口 `0x800+4m` 读 scalar）。
  - `T=5` 的 S1i 行对齐广播仍然有效，但本探针特意不使用，避免与 T=9 混淆。
  - 证据：`notes/xmnpu-p2-gemm-static.md` §15.2（T 语义纠正）；`notes/xmnpu-p2-gemm-next.md` §2.4/§4.1；rowparam 真机 1024/1024 逐 bit PASS（T=9、3 描述符、p 窗口）；AB0 真机 PASS（T=4/T=5、2 描述符、A 窗口）。**rowparam 的三描述符和本轮的两描述符/4 参数不同，所以 AB1a 是 T=9 在 A 窗口的首次隔离。**
- **无计数/回边**：无 `d02/13` count read/update、无 `d4c/02` back-edge；`word8 d44 = 0xD44F7F0200000017` 保留；marker 位于 34 与 151（均为 `D4C/06`）。尾部的 sync7/sync3 在 149/150。

## 4. ELF / ABI / plan / 192 词布局

### 4.1 标识与 ABI

| 项 | 值 |
|---|---|
| kernel | `ProbeGemmAb1aM8K1N512F32` |
| module / template | `probe_p2_gemm_ab1a.mida` / `gemm_probe_ab1a_f32` |
| probe | `P2-AB1a` |
| ELF 文件 | `probe_ProbeGemmAb1aM8K1N512F32_85a8761e4e.elf`（3184 B） |
| 词数 / text | 192 词 / 1536 B（192×8） |
| `.bss` / dsmem | `0x20000` (128 KiB) / symbol `llvm.xmnpu.kernel.ProbeGemmAb1aM8K1N512F32.dsmem` |
| k_arg | `0003020304020502`（4 参/u32：slot0 A TMA、slot1 C TMA、slot2 u32、slot3 u32） |
| k_abi | `1c0b00012026000018000000`（sreg=28、vreg=11、dsmem=128） |
| kernel_info | `000000000000000007000000` |

- **只有 A/C 两个 TMA 描述符**；无 `tma:b`，无 u64 count 参数。与 S1i/AB0 一样的外层 4 参数 ABI 形状；与 AB0 的 144 词/3 行不同，本探针由 8 个相同的 13 词行组组成。
- plan `gemm_ab1a_m8k1n512.xkg`（511 B）：`buf a 16384 zero`、`buf c 16384 zero`；单节点；参数严格为 `tma:a:3:0:512,8,1:512,8,1,1:512,8,1,1`、`tma:c:3:1:...`、`u32:0`、`u32:0`；`block=512 dispatch=1 traversal=0 shared=0x20000`。无计数、无 B 描述符、无多节点。

### 4.2 区域布局（总 192 词，恰为 128 B 对齐：1536 B）

| 词范围 | 内容 |
|---:|---|
| 0..34 | 与 stock/S1i 相同的 prefix：prologue 0..7；word8 stock `d44`；A_SETUP 9..33；marker 34 |
| 35..44 | S1i/AB0 形式 init；**word37 = `movi_v(4,0)`**（对比 S1d 为 `0x800`） |
| 45..148 | 8 个 13 词行组；行组 m 起始 45+13m，结束 57+13m |
| 149..151 | `sync7`、`sync3`、`d4c/06` marker |
| 152..155 | stock cleanup（= stock[102:106] / S1i[146:150]） |
| 156..179 | stock C_SETUP（= stock[106:130] / S1i[150:174]） |
| 180 | stock EXIT（= stock[130] / S1i[174]） |
| 181..191 | 11 个 NOP（`d400...`）填充；无其它指令 |

- 行组内位置已列于 §3；`a00` 位置：`50,51,63,64,76,77,89,90,102,103,115,116,128,129,141,142`；`a20`：`56,69,82,95,108,121,134,147`；`store wait`：`57,70,83,96,109,122,135,148`。完整 192 词见 §附录 A。
- 边界与组合：A_SETUP 装 8 行 A（16 KiB，box 512×8），C_SETUP 写回 8 行 C（16 KiB）；rows2..7 的 A 数据未用但仍被 TMA 装入。C box 未改，因此**所有 8 行 C 都必须由 8 个 a20 写入**，不得留 undefined rows。

### 4.3 与 stock / S1d / S1i / AB0 / rowparam 的差异

| 对照 | 词数 | 相同/等价部分 | AB1a 的改动 |
|---|---:|---|---|
| stock unaryABSFloat | 144 | `[0:35]` prefix、word8 d44、A/C 512×8、4 参 ABI 形状；cleanup/C_SETUP/EXIT 内容 | body 35..101（67 词 ABS/ADD）替换为 init 35..44 + 8×13 行组 45..148；尾部后移 50 词；vreg 10→11；补 11 NOP；无 count/back-edge |
| S1d | 144 | prefix 0..34 相同；word37 仅 v4 不同（S1d=0x800）；A/C box、4 参 ABI、cleanup/C_SETUP/EXIT 内容相同 | word37 v4=0；body 45..54 的 1 行 T=4/T=5 + sync7/sync3/marker 换成 8×13 行组；cleanup 55..58 → 152..155、C_SETUP 59..82 → 156..179、EXIT 83 → 180；192 vs 144；行 0..7 全比较 vs 仅 row0（S1d 的 S1b 输入 expected=2048 B） |
| S1i | 176 | `[0:45]` prefix+init、word8 d44、marker、4 参 ABI、A/C box 相同；cleanup/C_SETUP/EXIT 内容相同（位置 +6） | S1i 为 row0 7 词 45..51 + 7 个 13 词组 52..142（T=4/T=5），AB1a 为 8 个 13 词组 45..148（T=4/T=9），无 T=5；尾 149..151 对应 S1i 143..145；cleanup 152..155 对应 146..149；C_SETUP 156..179 对应 150..173；EXIT 180 对应 174；末尾 NOP 由 1 增到 11（+10）；总计 +16 词；expected 16384 vs S1i 16384（但语义是 A·B +0 而非 x*row scalar） |
| AB0 | 144 | 共用 prefix/init/word37 v4=0/4 参 ABI/A/C box；同为 2 描述符、无 B 描述符、无 count/back-edge | AB0 为 M=3,K=2 的三个 21 词组（T=4/T=5，6 个 low0、3 个 a20，只写/比 rows0..2，6144 B）；AB1a 为 M=8,K=1 的八个 13 词组（8 个 T=9，8 个 low0，8 个 a20，全部 8 行，16384 B）；expected 种子 20261228 vs AB0 20261227；AB1a 移除 T=5 与 K=2 重复对 |
| rowparam | 128 | T=9 词 `0xA000300004109000`、sync/mul/add 语义、4B uniform 概念 | rowparam 为 6 参/3 描述符（x/p/y）、4 节点，T=9 读 p 窗口 `0x2000`；AB1a 为 4 参/2 描述符（A/C）、1 节点，T=9 读 A 窗口 `0x800+4m`；**这是唯一未真机验证的新组合** |

说明：AB0 的 `T=4/T=5` 与 AB1a 的 `T=4/T=9` 不是同一对指令组合；不能把 AB0 的单窗 PASS 外推成 AB1a PASS。AB1a 的 A_SETUP word8 d44、T=4 加载、a20/store wait、C_SETUP 等均与已验证路径一致，未发明任何 low 位。

## 5. 产物与 SHA256

产物目录：`artifacts/xmnpu/p2gemm_static/ab1/`（6 个文件，均新建）：

| 文件 | 字节 | SHA256 |
|---|---:|---|
| `probe_ProbeGemmAb1aM8K1N512F32_85a8761e4e.elf` | 3184 | `85a8761e4e7eea9598693b8e630475fe93e6f231a3cf02bbb67a841172258355` |
| `gemm_ab1a_m8k1n512.xkg` | 511 | `af07251ac636c0af3e2f62cc7d0356cdae748a9b35fc3e14b1462ce4b6cf3e45` |
| `gemm_ab1a_m8k1n512.input.bin` | 16384 | `be6462bb1c7ba490ee21b943ccac5a2621c85df49ec7c4496129ab5eeaef1192` |
| `gemm_ab1a_m8k1n512.expected.bin` | 16384 | `086e88862911a91bb6650878faecc4250eec0807a54f0139bebe98ab0a9f8c9f` |
| `meta.json` | 25692 | `f51619766d1943c2e985250723059ad7c68cc6cb3cccca13b8ea69a950f92638` |
| `SHA256SUMS` | 470 | `2b9b8978a827592d7fb11c559e23dab436810e04d6f400e987b36d61960de7f3` |

- `SHA256SUMS` 覆盖 ELF/plan/input/expected/meta 五个产物（不含自身）；生成器 `check_ab1a_artifacts()` 校验文件集合、字节数、逐文件 SHA 和 `SHA256SUMS` 行内容。
- `meta.json` 为 38 个顶层键，包含 probe/template/kernel/abi/plan/layout/geometry/compare/input_row_layout/contract/differences_vs_{stock,s1d,s1i,ab0,rowparam}/risks/artifact SHA 等；`device_verified` 固定为 `false`（未真机，保持产物/元数据冻结，后续真机结果不应回写这个字段）。
- `--build` 以固定输入直接生成 `input/expected/meta`；两次构建（测试内临时目录 + 本任务手工 replay）与正式产物逐字节比较全部相同。`--check` 对当前目录返回 `AB1a CHECK: OK`。

## 6. 测试命令与结果

全部使用 `tools/mlvenv/bin/python`：

| 命令 | 结果 |
|---|---|
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab1.py` | **`AB1a TEST: passed=454 failed=0`**，rc=0 |
| `tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab1.py --check` | `AB1a CHECK: OK`，rc=0；words=192，input/expected/valid_output=16384 |
| `tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab1.py --list` | 打印上述 5 个 SHA；与制品一致 |
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab.py`（回归） | `AB0 TEST: passed=250 failed=0` |
| `tools/mlvenv/bin/python tools/test_xmnpu_guard.py`（回归） | `GUARD TEST: ran=192 failures=0 errors=0 skipped=0 -> PASS` |
| `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py`（回归） | `Ran 65 tests ... OK`（rc=0） |
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static.py`（回归） | `1145/1145 PASS` |

测试覆盖：

- 词表：192 词、prefix/init/tail 边界、word8 d44、marker 34/151、行组数/位置、T=4/T=9 位置与 `v9`/`v8` 偏移、16 a00/8 MUL/8 ADD/8 low0/8 a20/8 wait、无 count/d4c/02/回边；词级负例包括 word8 count read/update、缺 marker、缺 T=4/T=9、T=9→T=5、T=4→T=5、改 reg、错 v9 offset、缺行 7、缺 wait/a20/sync7、缺 cleanup/C_SETUP/EXIT、改 padding、插入回边/count read 等（均被 checker 拒绝）。
- 语义：独立标量 f32 循环/独立 `np.matmul` 逐 bit 对照、A 标量位置、角点值、±0 行按位为零、输入/expected 哈希与 AB0/S1i 不同、expected 与产物逐字节、非 all-zero。
- ELF/ABI/plan：ABI helper、ELF dsmem/kernel symbol、ELF 两次构建一致、SHA 与 AB0/S1i 不同；plan valid、2 个 512×8 box、`tma:a/tma:c`、4 参数、无 `tma:b`/u64、launch 与符号一致；plan 负例（缺 node、tma:b、u64、extra buffer、错误 box、错误 shared、错误 kernel、参数乱序、7 参数、错误 ELF）。
- 产物：目录文件集合/字节/SHA；`--build` 两次 byte-identical 且与正式目录一致；篡改 input/plan/meta/SHA256SUMS 被 `--check` 和内存 checker 拒绝；缺 plan/错 SHA 拒绝。
- 隔离：生成器不 import S1 static、AB0、AB0 gate；不含 subprocess/adb/device 代码；不读取 AB0 作为 source of truth。

## 7. guard strict 预检（登记前，历史记录；后续登记见 §10）

```bash
tools/mlvenv/bin/python tools/xmnpu_guard.py plan \
  --elf-root artifacts/xmnpu/p2gemm_static/ab1 \
  artifacts/xmnpu/p2gemm_static/ab1/gemm_ab1a_m8k1n512.xkg
```

结果（`--summary` 亦可）：`FAIL (strict=True errors=26 warnings=0 infos=0 waived=0)`，rc=1：

- `ISA_CTRL_UNVERIFIED` ×2：`d4c/06 control form at 0x110 is not decoded (gaps G-03)`。
- `ISA_SYNC_UNVERIFIED` ×24：`unverified sync/barrier pattern at 0x70`: `b4=0x2 reg=0x0 low=0x0 b5l=0x1`，观察到 d60 variant 但不是文档化的 verified `d60/01 reg=0 low=0 b5l=1` 形式（gaps G-04）。

说明：这是新 SHA 尚未登记时的预检；错误聚合为上述 2+24 两类，未见其它 ISA/字段形式。**本任务未修改 guard、未登记、未把 `waived` 当通过**。要让 AB1a 进入真机窗口，lead/kc-guard3 必须单独审查并精确登记 ELF/plan SHA、模板 `gemm_probe_ab1a_f32` 与 contract（可能需要 26 errors 的审查/豁免记录）；之后 strict 才可要求 PASS。AB0 的登记/窗口不覆盖 AB1a。

## 8. 失败分诊与窗口前置条件（历史规划；均已满足）

### 8.1 单窗口前必须满足（历史清单；现已全部满足）

1. lead/kc-guard3 审查并精确登记 AB1a ELF/plan SHA 与 contract；guard strict 预检达到 `PASS (strict=True errors=0...)`。
2. 由于本任务不交付 device runner，需另开任务基于 AB0 单窗框架新建 AB1a pins/expected 的只读 runner（AB0 `xmnpu_p2_gemm_ab_run.py` 仅认 AB0，不能拿来跑 AB1a）。host preflight 必须通过（AB1a 测试、`--check`、guard strict）。
3. lead 批准**唯一一次**真机窗口；设备锁（`flock`）/`timeout 30`/健康检查/证据目录/清理由窗口脚本负责；必须确认无并发 NPU 任务。
4. 输出必须为 16384 B；将 `out[0:16384]` 与 `expected.bin` 逐字节比较（包括 row2/row3 按位为 0 的符号/位模式）。`meta.device_verified=false` 不因运行而改写。
5. 不得重试、不得切换变体；FAIL 立即停止并保留证据，离线分析后再决定候选冻结/修订。本轮冻结表不应被破坏性修改；任何新登记由 guard 审查流程完成。

### 8.2 首个新风险与症状定位

- **首风险**：`a00 T=9` 的 4B uniform offset 在 **A 窗口** 的 2 描述符/4 参数 ABI 下使用。rowparam 只验证过 T=9 读 p 窗口 `0x2000`（3 描述符/6 参数），AB0/S1i 只验证过 A/C 窗口的 T=4/T=5。若所有 A 标量按错的 lane/行广播，症状会是列向缩放/全行相同错误，而不是随机错误。
- 8×13 词静态布局、8 个 a20 写全部 8 行 C、8 个 store wait 是本探针的新规模；AB0 是 3 行，S1i 的 8 行使用不同行组形状。`2×a00 + sync low=0` 的等待结构本身已有 AB0 PASS 先例，但 T=9 的 a00 是新的。
- 行组顺序风险：每行开头 `movi_v v4=0`/BASE_B、`v9`/`v8`、BASE_C 必须完全重建；`v1` 每行清零；行与行之间有 a20 和 store wait，没有跨行依赖。
- 建议分诊：
  1. 全部输出为 `1.0` 或与输入无关：查 word8 d44、load-wait low=0、TMA A_SETUP 是否保留、ABI/plan 是否正确；不要先怀疑 expected。
  2. row0 正确、其它行全零：查 `v9` 每行偏移 `0x800+4m`、A 行 1 packing、a20 的 `v8` 行地址与 store wait；T=9 若仍读 0x800 会得到 A0 值但不会导致后续行全零——按实际值判断。
  3. 所有行得到同一标量或列值错误：最可能是 T=9 的 uniform/描述符偏移语义与 A 窗口组合不符；这是探针首要目标，不能靠改 expected/T=5 降级。
  4. 有限输出低位不稳或 NaN/Inf：核对 f32 两次舍入、+0.0 加法与输入角点（1e20/1e-10/±0）；用 expected 逐 bit，而不是 ULP 容差；禁止重试真机。
  5. 行 2/3 非零：A=+0/-0 去 +0 之后应全位 0；检查 `movi_v v1=0`、MUL/ADD 和输入 row1 的字节位置。

### 8.3 剩余未验证项

- **T=9 在 A 窗口**（`0x800+4m`）的 4B uniform offset 与 2 描述符/4 参数 ABI 组合（本探针核心）。
- 192 词/8×13 行组的完整真机执行；8 个 a20 T=8 全部写满 8 行 C，且 store wait 0x7000 在 8 行上均可同步。
- A_SETUP 装载 8 行但只用行 0/1（行 2..7 全零）时，TMA/T=9 是否按预期不受未用行影响；A 窗口 4B 粒度在 16 KiB 8 行 box 内的定位。
- 所有 8 行都需比较；无未定义输出行（与 AB0/S1d 的 3/1 行比较不同）。
- 设备耗时、吞吐、寄存器/SMEM 复用、AB1b（K=7）与 AB2（3 描述符）不在本任务范围；性能与图级 K 分块仍未有承诺。
- guard 登记、严格预检通过、专用单窗 runner 仍待后续任务完成。

## 9. 后续建议

1. 先由 lead/kc-guard3 审查 AB1a 的 26 guard errors、contract 与精确 SHA；登记后 guard strict PASS。（已完成，见 §10）
2. 另开一个只读单窗 runner 任务（复用 AB0 的设备锁/健康/证据流程，但 AB1a 自己的 pins/expected/常量），单窗验证；不要把 AB0 runner 当通用 runner。（已完成：`tools/xmnpu_p2_gemm_ab1_run.py`，8/8 runner tests）
3. 若 AB1a 单窗 PASS，则推进 AB1b（M=8,K=7 或增 K 行）与 AB2（3 描述符）时，至少保留 T=9 在 A 窗口这一已验证组合；若 FAIL，按 §8.2 记录症状，优先设计只改变一个因素的下一个隔离探针（例如保持 T=9 但换单行/单值），不要重试或静默换成 T=5。
4. 图级 K 分块仍只作为未来正确性路线；动态 A gather、f16/int8、多 K 块组合未实现。

## 10. guard 登记与真机单窗结果（2026-12-24 06:11–06:29，lead）

- **guard 审查/登记**（kc-guard3）：`notes/xmnpu-guard-review-gemm-ab1a.md`、guard §9.63；
  精确登记 ELF `85a8761e…`、plan `af07251a…`（以及 plan 硬门/模板 `gemm_probe_ab1a_f32`、
  `PLAN_GEMM_AB1A_*` nonwaivable）。登记后 strict `PASS (errors=0 waived=26)`，
  `--no-waiver` 仍 `FAIL errors=26`（2×d4c/06 + 24×d60，均既有 policy-only 形式）。
  guard 测试 196/196、preflight 65/65、AB1a 454/454、AB0 250/250、AB0 device 66/66、
  S1i static 1145/1145、S1i device 74/74、registry 7/7。
- **专用单窗 runner**（lead）：新增 `tools/xmnpu_p2_gemm_ab1_run.py` 与
  `tools/test_xmnpu_p2_gemm_ab1_run.py`（8/8）；`--check` 为
  `AB1a RUN PRECHECK: PASS`（严格 guard errors=0 waived=26）；runner 要求 out 恰
  16384 B 且比较全部 8 行，无 6144 B 截断、无重试/变体切换、失败写 FROZEN。
- **唯一真机窗口 PASS（2026-12-24 06:29:10，lead 批准并执行）**：
  `tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab1_run.py --run --confirm-window`；
  evidence `artifacts/xmnpu/p2gemm_static/evidence_ab1a_20261224_062910/`（result.json、
  runner.txt、health_before/after.json、out.bin、run_ab1a.sh、guard_summary.txt、sha256sums.txt）。
  attempts=1、retry=false、variant_switch=false、runner adb_rc=0/rc=0（elapsed 0.104 s）；
  out_bytes=16384、output_size_ok=true、out[0:16384] sha `086e8886…` == expected；
  health 前后 ok、boot_id `26dedf3e…` 未变、uid=0、remote cleanup rc=0、无残留。
- **结论**：A 窗口 2 描述符/4 参数下的 T=9 4B uniform offset、8×a20 T=8、8 行 C
  store wait 0x7000 组合真机逐字节 PASS；8 行全部有效/比较，`undefined_rows=[]`。
  AB1b（K=7 累加）与 AB2（3 描述符/更大 K）仍为待验证/未实现；Gate M2 尚未达。

## 附录 A：AB1a 全部 192 词（小端 uint64，hex）

```
  0..  7  70000f1000000008 70201f0200000fff 6020013000001100 70201f0200000000 60204f2000001100 d2005f00000000f7 d000602000004005 d20f7f0000000006
  8.. 15  d44f7f0200000017 c000cf5000000800 c0000f2000020800 d2001f0100000010 d0016f230000100a d2001f0100000008 d600010200000000 d0001f2300001000
 16.. 23  d2006f01000000ff d0000f2000006000 d0000f2100001000 d2001f0100001000 70201f0100000000 70202f0100000012 50201f0001002101 70214f0400000101
 24.. 31  d2015f0000000013 d2017f0100000000 d2018f0000000017 d2019f0000000017 d201af0000000017 f00000000001700c d600030000000000 d00f7f21000050f7
 32.. 39  d600030200000000 d600070100000000 d4c00f0600000000 70201f0200000002 60200f3300001100 70204f0200000000 60204f1400004100 70205f0200000000
 40.. 47  70208f0200010000 60208f1400008100 70206f0200000800 70207f0200000004 70201f0200000000 70204f0200000000 60204f1400004100 70209f0200000800
 48.. 55  70208f0200010000 60208f1400008100 a000200004104000 a000300004109000 d600040100000000 70201f0200000000 60202f0000003102 60201f0100002101
 56.. 63  a200100004108000 d600040100007000 70204f0200000000 60204f1400004100 70209f0200000804 70208f0200010800 60208f1400008100 a000200004104000
 64.. 71  a000300004109000 d600040100000000 70201f0200000000 60202f0000003102 60201f0100002101 a200100004108000 d600040100007000 70204f0200000000
 72.. 79  60204f1400004100 70209f0200000808 70208f0200011000 60208f1400008100 a000200004104000 a000300004109000 d600040100000000 70201f0200000000
 80.. 87  60202f0000003102 60201f0100002101 a200100004108000 d600040100007000 70204f0200000000 60204f1400004100 70209f020000080c 70208f0200011800
 88.. 95  60208f1400008100 a000200004104000 a000300004109000 d600040100000000 70201f0200000000 60202f0000003102 60201f0100002101 a200100004108000
 96..103  d600040100007000 70204f0200000000 60204f1400004100 70209f0200000810 70208f0200012000 60208f1400008100 a000200004104000 a000300004109000
104..111  d600040100000000 70201f0200000000 60202f0000003102 60201f0100002101 a200100004108000 d600040100007000 70204f0200000000 60204f1400004100
112..119  70209f0200000814 70208f0200012800 60208f1400008100 a000200004104000 a000300004109000 d600040100000000 70201f0200000000 60202f0000003102
120..127  60201f0100002101 a200100004108000 d600040100007000 70204f0200000000 60204f1400004100 70209f0200000818 70208f0200013000 60208f1400008100
128..135  a000200004104000 a000300004109000 d600040100000000 70201f0200000000 60202f0000003102 60201f0100002101 a200100004108000 d600040100007000
136..143  70204f0200000000 60204f1400004100 70209f020000081c 70208f0200013800 60208f1400008100 a000200004104000 a000300004109000 d600040100000000
144..151  70201f0200000000 60202f0000003102 60201f0100002101 a200100004108000 d600040100007000 d600070100000000 d600030200000000 d4c00f0600000000
152..159  d2000f00000000f7 d0001f2000004000 d20f7f0000000001 d44f7f0200000018 c000cf5000000802 c0001f2000020802 d2002f0100000010 d0016f230000200a
160..167  d2002f0100000008 d600010200000000 d0002f2300002001 d2003f01000000ff d0001f2000003001 d0001f2100002001 d2002f0100001000 70200f0100000001
168..175  70201f0100000012 50200f0002001100 70214f0400000100 d2015f0000000013 d2017f0100000000 d2018f0000000017 d2019f0000000017 d201af0000000017
176..183  d2001f0100010000 f10000000000100c d600030000000000 d00f7f21000000f7 d400000100000000 d400000000000000 d400000000000000 d400000000000000
184..191  d400000000000000 d400000000000000 d400000000000000 d400000000000000 d400000000000000 d400000000000000 d400000000000000 d400000000000000
```

## 附录 B：关键复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"

tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab1.py --build
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab1.py --check
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab1.py --list
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab1.py

# 回归
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab.py
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static.py

# guard strict 预检（预期仍因未登记而 FAIL）
tools/mlvenv/bin/python tools/xmnpu_guard.py plan \
  --elf-root artifacts/xmnpu/p2gemm_static/ab1 \
  artifacts/xmnpu/p2gemm_static/ab1/gemm_ab1a_m8k1n512.xkg
```
