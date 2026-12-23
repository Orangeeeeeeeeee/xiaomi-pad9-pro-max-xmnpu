# xmnpu P-L2a v5：静态 8 行 / 离线 loop8 TMA 探针

状态（2026-12-23）：**仅本地离线完成，未触设备、未执行 adb/push/真机。**
lead 已完成 guard §9.48 登记（static8/S1/S2）；`--check` 主机预检 PASS，但**仍未执行 `--run`**。
`static8` 是待 lead 批准**单次真机窗口**的候选（`device_candidate=true`，
`device_verified=false`）；`loop8` 是**纯离线候选**（`offline_only=true`、`device_allowed=false`），
**不得在真机执行**。v4 四个探针已全部真机 FAIL 并冻结（见 `notes/xmnpu-p2-tmaloop-v4.md`）。

## 1. 交付物与复现命令

- 生成器：`tools/xmnpu_p2_tmaloop_v5.py`（纯离线，无 adb/网络/设备调用）
- 本地测试：`tools/test_xmnpu_p2_tmaloop_v5.py`（7 节）
- 单次真机窗口脚本：`tools/xmnpu_p2_tmaloop_v5_device.py`（默认 `--check` 纯本地；仅
  `--run --confirm-window` 可在 lead 登记/批准后执行，且只支持 `static8`，`loop8` 永不可执行）
- 窗口脚本离线测试：`tools/test_xmnpu_p2_tmaloop_v5_device.py`（27 tests，全部 mock adb，不触设备）
- 产物目录：`artifacts/xmnpu/p2tmaloop_v5/`
  - `probe_ProbeTmaLoopV5Static8F32_61bfad37a3.elf`（`static8`，144 words / 1152 B text）
  - `pl2a_v5_static8.xkg`、`v5_static8.input.bin`、`v5_static8.expected.bin`
  - `probe_ProbeTmaLoopV5Loop8F32_940297cf2d.elf`（`loop8`，96 words / 768 B text，离线）
  - `pl2a_v5_loop8.xkg`、`v5_loop8.input.bin`、`v5_loop8.expected.bin`
  - `meta_static8.json`、`meta_loop8.json`、`stock_diff.json`、`index.json`

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5.py --stock-check   # embedded stock words == elf56, rc=0
tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5.py --emit          # 写 artifacts/xmnpu/p2tmaloop_v5/
tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop_v5.py            # 278 passed, 0 failed
tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop_v5_device.py     # 27 tests OK（不触设备）
tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5_device.py --check  # 主机预检 PASS（不调 adb）
tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5_device.py --variant loop8 --check  # REFUSED rc=4
tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5.py --variant static8   # 只打印 meta，不写文件
```

**说明（仿真口径）**：`simulate()`/`reference_add1()` 是 NumPy float32 的 CPU 参考
`out = in + 1.0f`（`(rows,512)`，static8 8 行、loop8 8 行）；`interpret_elf()` 只做 ELF 解析、
词级结构检查、`k_arg`/`dsmem` 元数据校验并调用 CPU 参考，**不是指令级解释器**；当前 TMA/DMA 路径
没有可用的离线指令级仿真器，因此本次"仿真校验"限于结构审计 + CPU 参考逐字节比对。

## 2. `static8` 与 stock unaryABSFloat 逐词差异（8 行几何）

stock 对照：`artifacts/mac-analysis/kernels/elf56_unaryABSFloat.elf`
（sha256 `9c2db8678723ce56385a8a8cdefd8475262022b8f275e7bc0b32291dfdec549a`，内嵌 144 words，
sha 由 `_check_stock_embedding()` 逐词校验）：
- 512×8 f32、1 kernel、text 1152 B、dsmem/BSS `0x20000`；
- `.k_abi = [0x01000a1c, 0x00002620, 0x00000018]`（sreg=28、vreg=10、dsmem=128 单位），
  `info word2=7`；`.k_arg = 0003020304020502`（TMA A@slot0、TMA C@slot2、u32@slot4、u32@slot5）；
- control plan `artifacts/xmnpu/p2tmaloop_v3/pl2a_control_unary.xkg`（v3a 窗口真机 PASS 1.018 ms）。

`static8` 与 stock **仅 2 类差异**（无任何循环/回边/控制流新增）：
1. 在 word 35 **插入 1 条** `702/02 reg=10 low=0x3F800000`（`movi_v v10 = 1.0f`）；
2. stock 8 条 `702/0a` ABS（words 62,67,72,77,82,87,92,97）替换为 8 条
   `602/01` f32 ADD mode=1、`srcA=原 ABS src`、`srcB=v10`（reg/dest 与原 ABS 相同），
   位于 63,68,73,78,83,88,93,98。

由此 words[0:35] 与 stock[0:35] **逐字节相同**；words[36:144] 等于 stock[35:143] 平移 1 字
（`stock_diff.json` 校验 `identical_word_count=135`、`replaced_count=8`、`inserted_count=1`、
`branch_identity` 成立：两处 stock `d44` 在 w8（disp=+23 → w31；v5 位移不变，仍为 w8）
与 **stock w105**（disp=+24 → stock w129；因 w35 插入 1 字，v5 中平移为 **w106** → v5 w130），
仍落在相同的 setup/cleanup 目标；`stock_diff.json` 对应 key 为 `w105_stock_w106_v5_d44`）。
逐词差异表：

| 我们的 idx | stock idx | 我们的 word | 我们的解码 | stock word | stock 解码 | 变化 |
|---:|---:|---|---|---|---|---|
| 35 | — | `0x7020AF023F800000` | 702 b4=02 reg=10 low=0x3F800000 | — | — | 插入 `movi_v v10, 1.0f` |
| 63 | 62 | `0x60201F010000A101` | 602/01 reg=1 srcA=1 mode=1 srcB=10 | `0x70201F0A00000101` | 702/0a reg=1 src=1 | ABS→f32 ADD |
| 68 | 67 | `0x60202F010000A102` | 602/01 reg=2 srcA=2 mode=1 srcB=10 | `0x70202F0A00000102` | 702/0a reg=2 src=2 | ABS→f32 ADD |
| 73 | 72 | `0x60202F010000A103` | 602/01 reg=2 srcA=3 mode=1 srcB=10 | `0x70202F0A00000103` | 702/0a reg=2 src=3 | ABS→f32 ADD |
| 78 | 77 | `0x60202F010000A104` | 602/01 reg=2 srcA=4 mode=1 srcB=10 | `0x70202F0A00000104` | 702/0a reg=2 src=4 | ABS→f32 ADD |
| 83 | 82 | `0x60202F010000A105` | 602/01 reg=2 srcA=5 mode=1 srcB=10 | `0x70202F0A00000105` | 702/0a reg=2 src=5 | ABS→f32 ADD |
| 88 | 87 | `0x60202F010000A106` | 602/01 reg=2 srcA=6 mode=1 srcB=10 | `0x70202F0A00000106` | 702/0a reg=2 src=6 | ABS→f32 ADD |
| 93 | 92 | `0x60202F010000A107` | 602/01 reg=2 srcA=7 mode=1 srcB=10 | `0x70202F0A00000107` | 702/0a reg=2 src=7 | ABS→f32 ADD |
| 98 | 97 | `0x60201F010000A108` | 602/01 reg=1 srcA=8 mode=1 srcB=10 | `0x70201F0A00000108` | 702/0a reg=1 src=8 | ABS→f32 ADD |

其余保持 stock 原样（包括 8 行 TMA 几何/A_SETUP/C_SETUP/cleanup/d44/D4C 06 marker、
8 处 load-wait `d60/01 b5l=4 low=0x7000`、2 处 store-wait `d60/01 b5l=7 low=0` +
`d60/02 b5l=3 low=0`、d00/21 s247=0xf7、EXIT）。ABI 只有 `vreg` 从 10 增到 11
（暴露 v10），其余 `sreg=28/dsmem=128/control=0x2620/mode=0x18/info=7` 与 stock 一致；
`.k_arg` 保持 stock 的 `0003020304020502`；plan 与 stock control 同几何同参数，仅 buffer 改名
`a/c`（原 `ua/uc`）和 kernel/ELF 名替换。

**为何做 static8**：v4 的 cleanup2/static2/sync0 P3 rows=2 与 stock unary 的 8 行 setup 不一致
（geom8 虽是 rows=8 但仍是动态偏移循环）。static8 用 stock 8 行静态几何和 stock 逐词 prologue/
setup/cleanup，把变量收敛到"仅把 ABS 换成 f32 ADD 1.0f（及 v10 常量）"，若仍 FAIL 可判定
ADD/ABI/数据通路问题，而不再归因于几何或循环。

## 3. `loop8`（离线候选）与 stock TMA-in-loop 逐词/逐字段对照

对照样本（均由 `stock_diff_loop8()` 从真实 stock ELF 提取，见 `stock_diff.json`）：

| stock kernel | ELF / sha 前缀 | loop words | 循环形态 |
|---|---|---|---|
| `concatFloat_TMA_thread` | elf17 / `a29086084bd5` | 180..187 | `a00 T=6`→sync4→`d00/06`+`d00/14`+`d4c/02`（disp −7→180） |
| `rotate90KernelFloat` | elf50 / `4592ee1786cd` | 272..279 | `a00 T=8`→sync4→`a20 T=9`→`d00/06`→2×`602/14 mode0`→`d00/13`→`d4c/02`（disp −7→272） |
| `SoftmaxFP32` | elf51 / `073fa7b5f9b0` | 295..303 | `a00 T=1`→sync4→`602/00 f32 MUL`→`a20 T=1`→`d00/06`→`702/02`→`602/14 mode1`→`d00/15`→`d4c/02`（disp −8→295） |
| `SoftmaxFP16` | elf51 / `073fa7b5f9b0` | 358..366 | `a00 T=6 b4=50`→sync4→`600/00 f16 MUL`→`a20 T=6`→`d00/06`→`702/02`→`602/14 mode1`→`d00/15`→`d4c/02`（disp −8→358） |

stock 样本的关键共同点：**所有源码 loop 的 `a00` 后都是 `d60/01 b5l=4 low=0`**（4/4 样本一致），
`a20` 后的 store 等待只在循环**外**收尾（Softmax/rotate90 用 `d60/01 b5l=7 low=0` +
`d60/03 b5l=2 low=0`，concat 仅 `d60/03`）；计数/指针推进用 `d00/06`、`d00/13`、`d00/14`、
`d00/15` 加 `mode=0` 的 scalar/stream 加法（`602/14` 的 srcA 为 sreg），循环回边由
`d4c/02 reg=250`（负位移）完成；Softmax 类在循环前另有 `d00/1b` + `d4c/02` 条件跳过。

`loop8` 自己的循环体 words 43..54（`our.loop.words`，96 words 总长）：

| idx | word | 说明 |
|---:|---|---|
| 43 | `0xA000100004104000` | `a00` T=4 reg=1（v4 偏移） |
| 44 | `0xD600040100000000` | `d60/01 b5l=4 low=0`（TileIR 验证的 load wait） |
| 45 | `0x60201F0100007101` | `602/01 reg=1 srcA=1 mode=1 srcB=7`（f32 ADD v1 += 1.0f，v7=1.0f） |
| 46 | `0xA200100004105000` | `a20` T=5 reg=1 |
| 47 | `0xD600070100000000` | `d60/01 b5l=7 low=0`（TileIR store wait） |
| 48 | `0xD600030200000000` | `d60/02 b5l=3 low=0`（TileIR store wait） |
| 49 | `0x60204F1400006104` | `602/14 mode=1` v4 = v4 + v6（A 偏移 +0x800） |
| 50 | `0x60205F1400006105` | `602/14 mode=1` v5 = v5 + v6（C 偏移 +0x800） |
| 51 | `0xD200CF0000000007` | `movi_s_short s12 = 7` |
| 52 | `0xD200DF0000000007` | `movi_s_short s13 = 7` |
| 53 | `0xD02FAF130000C004` | `d02/13 s250 = [0x6004]`（copyKernel 计数减 1 指令） |
| 54 | `0xD4CFAF02000FFFF5` | `d4c/02 reg=250 disp=-11 → word 43` |

其余骨架：words[0:8] stock unaryABSFloat prologue；word 8 `d02/13 s250=[0x6004]`（u64 count
来自 inline stream slot4）；words[9:34] stock A_SETUP（25 字）；word 34/57 两枚 stock `d4c/06`
marker；words[35:43] 循环不变量 setup（v1=2、ramp v0=4i、v4/v5=offset 基址、v6=0x800、v7=1.0f）；
words[55:57] 循环后 tail `d60/01 b5l=7 low=0` + `d60/02 b5l=3 low=0`；words[58:61] stock cleanup
前缀 3 字（`d00/...` 等）；word 61 `d44/02 disp=+24 → 85`；words[62:85] stock C_SETUP（24 字）；
word 85 last C word；word 86 EXIT；words[87:96] NOP。`k_abi sreg=28 vreg=10 dsmem=128 control=0x2620
mode=0x18 info word2=7`；`.k_arg=000302030403`（3×8B：TMA A slot0、TMA C slot2、u64 count slot4）；
plan 为 512×8×1、buf a/c 16384、`arg=u64:8`。

**逐字段差异结论**（完整表在 `stock_diff.json.loop8.field_diff_table`）：

| 字段 | stock TMA loop 样本 | 我们 loop8 | 判断 |
|---|---|---|---|
| 几何/参数 | 各 kernel 不同（rotate90 4 desc、Softmax 8 args、concat 10 args），P3 rows 可变 | P3/P2/P1 = 512×8×1；3 args（TMA A@0、TMA C@2、u64 count@4） | 对齐 stock unary 8 行几何，但不是任一 stock loop 的原样参数布局 |
| a00/a20 T 与 reg | `a00 T=vreg_offset reg=data`；`a20 T=vreg_offset reg=data`（T=1/6/8/9，随 kernel） | `a00 T=4 reg=v1`、`a20 T=5 reg=v1`（v4/v5 偏移向量，继承 v4） | 偏移语义同构；具体 T 值不同且未经真机验证 |
| load wait | `a00` 后 `d60/01 b5l=4 low=0`（4/4 样本） | `a00` 后 `d60/01 b5l=4 low=0`（w44） | **完全一致** |
| 计算 | `602/00 f32 MUL`（SoftmaxFP32）、`600/00 f16 MUL`（FP16）、`602/14 mode0`（rotate90/concat） | `602/01 f32 ADD mode=1 srcA=v1 srcB=v7(1.0f)`（w45） | TileIR 已验证的 f32 ADD；与 stock unary 的 ABS 不同 |
| store wait | 循环体内**无**；循环外 tail `d60/01 b5l=7 low=0` + `d60/03 b5l=2 low=0`（rotate90/Softmax）或仅 `d60/03`（concat） | 每次 `a20` 后 `d60/01 b5l=7 low=0` + `d60/02 b5l=3 low=0`（w47/48），循环后 w55/56 同样 | 采用 TileIR 验证的配方；比 stock 多一轮 per-iteration drain，保守但语义可能更慢 |
| 偏移推进 | `d00/06` + mode0 scalar/stream add（`602/14 low=0x901b` 等）/ `d00/13`、`d00/14`、`d00/15` | `602/14 mode=1` 向量加：v4+=v6、v5+=v6（w49/50）；不用 d00 family | **未解码 d00 family 的规避设计**，真机行为未证 |
| 计数/循环控制 | 循环前 `d00/1b` + `d4c/02` 条件跳过；体内 `d00/06`/`d00/15` + `d4c/02 reg=250` 回边（rotate90 用 `d00/13`、concat 用 `d00/06`+`d00/14`） | copyKernel 验证骨架：w8 `d02/13` 初始化，w53 `movi_s` s12/s13=7 + `d02/13` 递减，w54 `d4c/02 reg=250 disp=-11` 回边；无 zero-trip 保护 | **没有逐词对齐 stock**，属于跨配方组合；`count=0` 未保护 |
| prologue/A-setup/C-setup | 各 kernel 各自 prologue、descriptor setup、cleanup | 逐字使用 stock unaryABSFloat 的 w0..7、A_SETUP w9..33、cleanup 前缀、C_SETUP w62..84、EXIT | 与 stock unary 相同；消除 v4 的 2 行几何失配 |
| k_arg / ABI | rotate90 24 B、Softmax 16 B（8×u16）、concat 20 B；ABI sreg/vreg/dsmem 均 128 单位 | k_arg `000302030403`（3×8B：TMA A、TMA C、u64 count@slot4）；ABI sreg=28 vreg=10 dsmem=128 control=0x2620 mode=0x18 info word2=7 | 与 v4 同类；未在真机验证 u64 slot4 绑定 |

**结论**：stock 的真实 TMA-in-loop 计数/寻址主要依赖尚未完整解码的 `d00` family（`d00/06`、
`d00/13/14/15`、`d00/1b`）及 `d4c/02` 条件/回边；`loop8` 不能也不可能逐词等同某个 stock kernel。
因此 `loop8` 只作为**离线结构候选**：它验证的是"copyKernel 已证 d02/13 + TileIR 已证 sync 配方 +
stock unary 8 行 setup"的组合，任何真机登记都必须单独评估且当前明确 `device_allowed=false`。

## 4. 与 v4 的差异

v4（`notes/xmnpu-p2-tmaloop-v4.md`）：cleanup2/static2/sync0 的 P3 rows=2（与 stock unary 8 行
setup 不匹配），geom8 虽 rows=8 但仍是动态偏移计数循环；v4 的 loop 用 `d60/... low=0x7000`
（sync0 变体 low=0）；v4 的 ABI 为 `sreg=28 vreg=10 dsmem=128 control=0x2620 mode=0x18 info=7`，
`.k_arg` 为 3 参数 count 布局（TMA A、TMA C、u64 count），ELF 96 words；4 变体全部真机 FAIL：

| 变体 | 真机结果（v4 evidence） |
|---|---|
| `cleanup2` | rc=8 / StreamSync=14，无输出 |
| `static2` | rc=0 但输出错误（行/列位置错） |
| `geom8` | FAIL / 冻结 |
| `sync0` | FAIL / 冻结 |

v5 相对 v4 的变化：

| 维度 | v4（4 变体，已冻结） | v5 `static8` | v5 `loop8`（离线） |
|---|---|---|---|
| P3 行几何 | cleanup2/static2/sync0 rows=2；geom8 rows=8 | **rows=8（与 stock unary 一致）** | rows=8 |
| 控制流 | 计数循环 d02/13 + d4c 回边；static2 展开 2 行 | **无计数、无回边、静态展开 8 行**；仅保留 stock d44 两处早退 | 计数循环（copyKernel d02/13 + `movi_s` + d4c 回边），96 words |
| 代码来源 | 自行拼装 prologue/body/cleanup，96 words，2 行/循环 | **stock unaryABSFloat 逐词 144 words**，仅插入 w35 `movi_v v10,1.0f` + 8 处 ABS→f32 ADD | stock unary prologue/A/C setup/cleanup + copyKernel 计数骨架 + TileIR 配方 |
| 循环体 T | T=4/T=5（v4 偏移向量） | 沿用 stock 8 行 `a00/a20` T=0..9（静态偏移 v0..v9） | T=4/T=5（继承 v4） |
| sync low | loop sync `low=0x7000`（sync0 变体 `low=0`） | 与 stock unary 相同（含 8×load wait `low=0x7000`、tail store wait `low=0`） | 全部按 TileIR 已验证配方 `low=0`（a00 后 sync4；a20 后 sync7+sync3；tail 同） |
| ABI | sreg=28 vreg=10 dsmem=128 ctrl=0x2620 mode=0x18 info=7 | **vreg=11**（v10 常量），其余同 stock | sreg=28 vreg=10 dsmem=128 ctrl=0x2620 mode=0x18 info=7 |
| `.k_arg` | 3 参数（TMA A/C + u64 count） | **stock 4 参数 `0003020304020502`**（+u32 slot4/5） | 3 参 `000302030403`（TMA A/C + u64 count@slot4） |
| ELF 长度 | 96 words（2608–2616 B，BSS 已修 `0x20000`） | 144 words / 1152 B text / 2680 B ELF | 96 words / 768 B text / 2664 B ELF |
| 是否可上真机 | 全部冻结，禁止 | **仅 lead guard 登记 + 单次窗口后** | **仅离线，禁止真机** |

## 5. 本地验证证据

```text
$ tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5.py --stock-check
stock unary embed OK: artifacts/mac-analysis/kernels/elf56_unaryABSFloat.elf \
  9c2db8678723ce56385a8a8cdefd8475262022b8f275e7bc0b32291dfdec549a  (rc=0)

$ tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop_v5.py
[1] stock unaryABSFloat embedding
[2] static8 structure and stock word diff
[3] loop8 offline structure
[4] negative mutations
[5] ELF metadata, static diff, CPU reference
[6] plans, artifacts, guard --lax, reproducibility
[7] offline hygiene
P-L2a v5 local tests: 278 passed, 0 failed
```

- `[1]`：stock ELF 解析出 144 words，sha 匹配，`_check_stock_embedding()` 通过。
- `[2]`：static8 144 words；w[0:35]==stock[0:35]；w[35] 为 `movi_v v10=1.0f`；
  w[36:144]==stock[35:143] 且 8 处 ABS→ADD；两处 stock d44 分支目标仍正确；无 d02/d4c 循环新增。
- `[3]`：loop8 96 words；prefix/A_SETUP/C_SETUP/cleanup/marker 位置检查；w8=d02/13 0x6004；
  w43/W46 T=4/T=5；sync low 全 0；w54 d4c 回边到 w43；无 d00 family/ABS/`movi_v b4=0x01`。
- `[4]`：变异用例（改 k_arg、改几何、引入 d00/回边、改 sync low、把 ADD 改成 ABS 等）均被检查器拒绝。
- `[5]`：ELF 解析 + 元数据（ABI/k_arg/info/dsmem/text 大小）+ CPU 参考 `out == in + 1.0f` 逐字节一致。
- `[6]`：plan 文件文本与 `gen_plan()` 逐字一致；重复 `--emit` 可复现相同 ELF/plan/input/expected；
  guard `--lax` 对两个 ELF/plan 均 PASS（见下）；`[7]` AST 检查生成器无 subprocess/socket/网络 import、
  无 `os.system/popen/exec*` 调用。

Guard 现状（**未改** `tools/xmnpu_guard.py`；lead 已统一完成 §9.48 的 `static8`/S1/S2 登记）：

| 对象 | strict（不带 `--lax`） | `guard --lax --summary` |
|---|---|---|
| `probe_ProbeTmaLoopV5Static8F32_61bfad37a3.elf` | PASS（rc=0, strict=True, errors=0, warnings=18, infos=1, waived=18） | PASS（errors=0, warnings=18, infos=1） |
| `pl2a_v5_static8.xkg` | PASS（rc=0, strict=True, errors=0, warnings=0, infos=0, waived=18） | PASS（errors=0, warnings=0, infos=0） |
| `probe_ProbeTmaLoopV5Loop8F32_940297cf2d.elf` | FAIL（rc=1, errors=13；未登记、禁止真机） | PASS（errors=0, warnings=13, infos=1） |
| `pl2a_v5_loop8.xkg` | FAIL（rc=1, errors=13；未登记、禁止真机） | PASS（errors=0, warnings=13, infos=0） |

`static8` 的 strict warnings 为未登记 sync/marker 等既有 guard 缺口（已 waiver 18 项，errors=0），
不是本地结构错误。`loop8` 保持 strict FAIL（offline-only，**不要登记/不要真机执行**）。
注意 `xmnpu_guard.py --summary` 在 verdict 行后还会输出多行 waived 明细；窗口脚本已改用
`_guard_verdict_line()` 取首条 `: PASS/FAIL ... strict=` verdict 行校验（旧版取最后一行会误判）。

回归测试：

```text
$ tools/mlvenv/bin/python tools/test_xmnpu_guard.py
Ran 184 tests in 7.4s — OK / GUARD TEST: ran=184 failures=0 errors=0 -> PASS (rc=0)

$ tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop_v4.py
P-L2a v4 local tests: 174 passed, 0 failed
```

v4 的旧测试曾报 `161 passed, 8 failed`：lead 已按真机 FAIL 结果把 v4 四个 ELF/plan 冻结进
guard `DEVICE_FAILED` 记录，`--lax` 仍 fail-closed 拒绝
（ELF `ELF_DEVICE_FAIL_RECORDED` / plan `PLAN_PL1_DEVICE_FAILED`），而旧测试仍断言 `--lax` PASS。
按 lead 指示已更新 `tools/test_xmnpu_p2_tmaloop_v4.py`：断言四个 v4 ELF/plan 均被 guard 拒绝
（rc≠0 且含对应错误码），并冻结 evidence（`result.json` `ok=false`、`failed_at`、
`"output != expected"`；cleanup2 runner `RUNNER_RC=8` 且 `StreamSync=14`；static2 输出 ≠ expected）；
离线静态 161 项继续 PASS，合计 **174 passed, 0 failed**。本次未改 v4 产物、未改 guard。

## 6. guard 登记信息（给 lead）

产物绝对路径：`/vol1/1000/DeepSeek 工作区/小米Pad项目/artifacts/xmnpu/p2tmaloop_v5/`

| 文件 | sha256 | 说明 |
|---|---|---|
| `probe_ProbeTmaLoopV5Static8F32_61bfad37a3.elf` | `61bfad37a38e5e5a8c14f56db9a8209d43247045590ced9482f29f7fffcf7cde` | **device candidate**，2680 B；text 1152 B / 144 words；dsmem/BSS `0x20000` |
| `pl2a_v5_static8.xkg` | `854c393cacd5b93901aed496df096c21539c5eae9544545c04bad4bf990f39a5` | static8 plan |
| `v5_static8.input.bin` | `927d0b929015dad769ea360c3e09b6ec0e1d1be35d5aa2559b3538c8b0474c3c` | 16384 B（8×512 f32，seed 20261223） |
| `v5_static8.expected.bin` | `06d97fbc5c9698c9995feab6fb49f7679391a8285510e8a67efad92f5f44df2f` | CPU 参考 `x+1.0f` 逐字节 |
| `probe_ProbeTmaLoopV5Loop8F32_940297cf2d.elf` | `940297cf2d261b9575e2885687e24d0ed471ef9ef8de44eb92833dc268ce932e` | **offline_only，禁止真机**，2664 B；text 768 B / 96 words |
| `pl2a_v5_loop8.xkg` | `ce79ab0e977a9a2abd9d4062be76eca20b200a2c76628eeaa1491cebe9e376c6` | loop8 plan（仅离线审计） |
| `v5_loop8.input.bin` | `c5051b1d3febd43d1179d6b66226a6724c5c51a500f6134fff7af68d63e8575b` | 16384 B（seed 20261224） |
| `v5_loop8.expected.bin` | `9cdc6611f84cfb772462f2a7f73ddc5243cdb658fe15db9b3e42d7b7db3143a0` | CPU 参考 `x+1.0f` |
| `index.json` | `5d86ecf271e91f0831246797492c0357f5c208def9cad0575c9e861a966de006` | 含全部 schema/meta/guard_contract/risk_notes |
| `meta_static8.json` | `dd534dbaa3affacf05ce658fd5f9474d7074da6ff781edb320b60851f7781a71` | static8 元数据 |
| `meta_loop8.json` | `5e77185a0f8e1d6269ea2cb9542e8a5408736e0ba733335f8a56b8a11e3ee7c5` | loop8 元数据 |
| `stock_diff.json` | `4fbc09a75ac289358047b1bd9cab9d3d862792abf224320b9f6b9be6cae5bcd1` | 逐词/逐字段差异 |

> 上表为当前 `--emit` 产物（可复现）。修正 stock `d44` 标注（w105→v5 w106）并重新 emit 后，
> 四枚 ELF/plan 以及 input/expected 的 sha256 均不变；仅 `index.json` / `meta_static8.json` /
> `stock_diff.json` 因 `branch_identity` 标签与契约文本更新而变。
> guard 登记：lead 已完成 §9.48 `tma_loop_v5_static8_f32`（S1/S2）登记，static8 strict PASS；
> **loop8 未登记且不应登记**（offline-only，禁止真机）。

契约摘要（完整 `guard_contract` 见 `meta_*.json` / `index.json`）：
- **static8**（template `tma_loop_v5_static8_f32`）：单 kernel `ProbeTmaLoopV5Static8F32`、144 words；
  `words[0:35]` 与 stock unaryABSFloat 逐字节相同；`words[35] == movi_v(v10,0x3F800000)`；
  `words[36:144]` 等于 stock `words[35:143]`，且 stock ABS 索引 [62,67,72,77,82,87,92,97] 被
  替换为 602/01 ADD（reg/srcA 同原 ABS，mode=1，srcB=v10）于 [63,68,73,78,83,88,93,98]；
  `k_arg == 0003020304020502`；`k_abi == sreg28/vreg11/dsmem=128/control=0x2620/mode=0x18/info word2=7`；
  `dsmem == 0x20000`；plan 512×8×1、buf a/c 16384 zero、block 512、dispatch 1、traversal 0、
  shared 0x20000；两枚 `d4c/06` marker 仅在 [34,102]；禁止 702/0a ABS、额外 d02/d4c/d54、`movi_v b4=0x01`、
  dsmem 单位≠128、P3 rows≠8、未登记/未批准窗口执行。
- **loop8**（template `tma_loop_v5_loop8_offline`）：**offline_only / device_allowed=false**，仅作为
  独立模板审计对象；`k_arg == 000302030403`；96 words；sync 全部 low=0；禁止任何设备执行/push/adb。
  **建议 lead 不要把 loop8 登记为可执行模板。**

## 7. 单次真机窗口脚本（`tools/xmnpu_p2_tmaloop_v5_device.py`；本次未执行 --run）

**本次任务只交付脚本/测试并验证 `--check`，未运行 `--run`，未调用任何 adb/设备操作。**

脚本约束（`static8` ONLY）：
- `--variant` 只接受默认 `static8`；任何其它值（含 `loop8`）在调用 adb/guard 前直接 `REFUSED`（rc=4）。
  `loop8` 永不进入命令行、push 列表、runner 参数或某个可变分支。
- 默认/`--check`：纯主机预检，不调用 adb。校验四枚 SHA-256 pin（static8 ELF/plan/input/expected）、
  `meta_static8.json`/`index.json` 的 variant/template/kernel/ELF/plan/input/expected/words/rows/width 绑定、
  `plan == gen_plan('static8', elf)` 且无 loop8 标记、ELF 解析 + `check_static8_words()` + ABI/k_arg/k_info/
  dsmem、CPU 参考 `x+1.0f` 逐字节、以及 `xmnpu_guard.py` **strict**（不带 `--lax`，用默认 waiver，
  不传 `--no-waiver`）对 ELF 与 plan 均 PASS 且 `errors=0`。
- **当前 `--check` 为 rc=0 PASS**（lead 已登记 §9.48）：四枚 pin / meta / index / plan / ELF /
  CPU 参考全 OK；ELF 与 plan 的 `guard strict` 均 PASS（ELF warnings=18 waived=18、plan warnings=0
  waived=18）。`--variant loop8 --check` 在 guard 之前直接 rc=4 `REFUSED`。若日后 guard strict
  变 FAIL，`--check`/`--run` 会 rc=1 拒绝且不触 adb。
- `--run` 必须同时带 `--confirm-window`，否则 rc=3 拒绝且不触 adb；`--run` 不会自动重试/切换变体。

窗口执行顺序（仅当 lead 登记 guard strict 并批准单次窗口后）：
1. 再次 `--check` 必须 rc=0；然后只跑一次 `--run --confirm-window`；
2. 设备健康（`adb devices` 含 `192.168.233.158:5555 device`、`boot_id` 必须等于基线
   `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、`/proc/uptime` 可解析、`su -c id` 含 `uid=0`）；
3. 独立远端目录 `/data/local/tmp/fsr4_npu/xmnpu/p2tmaloop_v5_<timestamp>`，push ELF/plan/input/
   `run_static8.sh`；
4. `adb shell 'su -c "sh <remote>/run_static8.sh"'`（脚本内 `exec 0< /data/local/tmp/fsr4_npu/.devlock`
   + `flock -x 0`，`cd` 到隔离目录，`export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu`，只执行一次
   `timeout 30 ../xmnpu_kgraph_run --plan pl2a_v5_static8.xkg --elf-dir . --in-file a:v5_static8.input.bin
   --out-file v5_static8.out.bin:c`；复用已有 runner，不新建 runner）；
5. 拉回 `out.bin`，与 `v5_static8.expected.bin` **逐字节 + sha256** 比较
   （expected sha256 `06d97fbc5c9698c9995feab6fb49f7679391a8285510e8a67efad92f5f44df2f`）；
6. 复查健康：`boot_id` 不变、`/proc/uptime` 单调不减、`su -c id` 仍含 `uid=0`；任何异常/非零/超时/
   健康变化都立即停、不重试；`rm -rf <remote_dir>` 无论成功失败都执行（任一环节失败/清理失败则 rc=2）。
7. 证据写入 `artifacts/xmnpu/p2tmaloop_v5/evidence_<timestamp>/`：`result.json`、`runner.txt`、
   `run_static8.sh`、`health_before.json`、`health_after.json`、`sha256sums.txt`、`out.bin`（若产生）。

命令：

```bash
# 主机预检（不触 adb）；当前 rc=0，显示 LOCAL PREFLIGHT PASS / CHECK OK
tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5_device.py --check

# loop8 永不执行：在调用 adb/guard 前 REFUSED（rc=4）
tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5_device.py --variant loop8 --check

# 仅当 lead 已登记 guard strict PASS 并明确批准单次窗口后（本代理未执行）：
tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5_device.py --check   # 必须 rc=0
tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5_device.py --run --confirm-window
```

本地测试证据（全部 mock adb，不触设备）：

```text
$ tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop_v5_device.py
Ran 27 tests in 0.24s — OK
```

覆盖：SHA pin 篡改、meta/template 篡改、ELF 结构损坏、`--run` 无 `--confirm-window` 拒绝、未登记
guard strict 时 `--check`/`--run` 拒绝且 adb 0 次调用、`loop8` 等 variant 永远 rc=4、成功路径完整
命令序列/隔离目录/持锁脚本/证据文件/清理、runner 非零/超时/输出不匹配/`boot_id` 变化/uptime 回退/
root 丢失/健康前失败/清理失败，以及“只尝试一次、失败不重试”。测试用 mock 验证 guard strict 必须
`strict=True` + `errors=0` 且命令行不得出现 `--lax`/`--no-waiver`；另含多行 waived 明细时只读首条
verdict 行（`PASS ... strict=True errors=0`）的回归测试。

## 8. 风险与未决问题

**static8（候选）**
1. `f32 ADD mode=1`（602/01）在 TileIR 已本地验证，但 stock unaryABSFloat 真机只验证过 `702/0a`
   ABS；ADD 的 dtype/ABI 兼容性仍需真机确认。
2. ABI `vreg` 从 stock 的 10 增到 11（暴露 v10）；若 runtime/guard 对 vreg 有硬约束，需要回退设计
   （例如复用现有寄存器，但会改变更多 stock 词）。
3. stock unary 的 load-wait 为 `d60/01 b5l=4 low=0x7000`，与本次 TileIR 已验证配方的 `low=0`
   不同；static8 为保持与 stock 逐词一致而保留 `0x7000`。若 static8 失败，下一变量可考虑
   与 stock 逐词断开、改用 `low=0`（但这又引入新变量，应单独窗口）。
4. plan buffer 名称用 `a/c`（stock control 用 `ua/uc`）；语义应相同，但若 runner 对名称有隐含假设
   需检查。`d44` 早退分支依赖 stock 原布局，已本地验证目标正确。
5. guard §9.48 已登记（strict PASS），但仍 `device_verified=false`；只有 lead 明确批准**单次窗口**
   才能执行，且脚本要求 `--run --confirm-window`。
6. 窗口脚本按 lead 指示复用已有 `/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run`（不新建 runner），
   未校验该二进制 sha；若窗口前 runner 被替换，需 lead 确认版本。

**loop8（纯离线）**
1. 混合了 copyKernel 已验证 `d02/13` 计数骨架与 stock TMA-in-loop 词，而 stock 真实循环使用尚未解码
   的 `d00/06`、`d00/13/14/15` 指针/计数形式；二者运行时语义（尤其 stream slot4 的 u64 count 初始值、
   `s12/s13` 更新时序）**未经真机或指令级仿真验证**。
2. per-iteration store wait（`sync7`+`sync3`）来自 TileIR 配方，stock loop 只在循环外 drain；可能
   过保守，也不排除在真实硬件上同步配对行为不同。
3. 无 zero-trip 保护（count=0 未测试）；`d02/13` 的 u64 inline slot4 与高 32 位为 0 的假设需确认。
4. 偏移推进用 `602/14 mode=1` 向量加 v4/v5+=v6，而 stock 用 mode=0 scalar add；`a00/a20 T=4/5`
   继承自 v4 且未验证。
5. 结论：**任何情况下都不要在真机执行 loop8**；若未来要验证计数循环，应另立任务、先解决 d00
   family/计数语义并再走 guard 登记。

**工程/协作**
- 本次未修改 `tools/xmnpu_guard.py`（lead 完成 §9.48 登记）、未修改 `tools/xmnpu_compile.py`、
  `xmnpu_graph_compiler.py`、`xmnpu_onnx_*.py`、v4 生成器与 v4 产物；未 git commit。
- 按 lead 指示更新了 `tools/test_xmnpu_p2_tmaloop_v4.py`：由“期望 guard `--lax` PASS”改为
  fail-closed（拒绝四个 v4 ELF/plan + `DEVICE_FAILED` evidence 冻结），现 174/174 PASS。
- 注意：`xmnpu_p2_tmaloop_v5.py` 与 `test_xmnpu_p2_tmaloop_v4.py` 是本次在本代理写范围内
  （lead 追加授权）的修改；未触设备/adb/push，未执行 device 脚本 `--run`。
- `artifacts/xmnpu/p2tmaloop_v5/` 位于 `.gitignore` 的 `artifacts/` 下，文件已在磁盘可复现；
  如需入库请 lead 决定（本代理未改变 gitignore）。

## 9. 本次修改/新增文件

新增：
- `tools/xmnpu_p2_tmaloop_v5.py`
- `tools/test_xmnpu_p2_tmaloop_v5.py`
- `tools/xmnpu_p2_tmaloop_v5_device.py`
- `tools/test_xmnpu_p2_tmaloop_v5_device.py`
- `notes/xmnpu-p2-tmaloop-v5.md`（本文件）
- `artifacts/xmnpu/p2tmaloop_v5/`（上述 12 个产物；`artifacts/` 默认被 gitignore）

修改（按 lead 指示）：
- `tools/test_xmnpu_p2_tmaloop_v4.py`（guard fail-closed 期望 + evidence 冻结断言）

未修改其它受保护/他人文件。

## 10. 真机窗口记录（static8）

### 10.1 窗口 1（2026-12-23 13:21:50，lead）— 参数顺序错误，未执行内核

- 命令：`tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5_device.py --run --confirm-window --variant static8`。
- 结果：guard strict PASS、pin/meta/plan/ELF/CPU 预检全 PASS、健康前检查 OK；runner 以 rc=1 退出，
  日志：`plan: pl2a_v5_static8.xkg nodes=1 edges=0 bufs=2` → `error: cannot open in-file a`，
  即 `--in-file <file>:a` 被 runner 按 `NAME:PATH` 解析（NAME=file, PATH=a）；内核未 launch、
  NPU 未执行（仅 device/stream 初始化与 buffer 分配）。health after OK（boot_id 不变、uid=0、
  uptime 单调），remote run_dir 清理完成、无重试。
- 证据：`artifacts/xmnpu/p2tmaloop_v5/evidence/evidence_20261223_132150/`（result.json、runner.txt、
  run_static8.sh、health_before/after.json、sha256sums.txt）。
- 修正：`--in-file a:v5_static8.input.bin --out-file c:v5_static8.out.bin`（NAME:PATH，与 runner
  help 第 42–43 行及 R2 用法一致）；tools/xmnpu_p2_tmaloop_v5_device.py、test 期望、
  notes §7 骨架同步更正；`test_xmnpu_p2_tmaloop_v5_device.py` 27/27、`--check` PASS 后重跑单窗。
- 记录：此窗口失败属脚本参数错误（同 runner 解析层拒绝），不是 NPU/ELF 问题；static8 仍未执行。

### 10.2 窗口 2（2026-12-23 13:22:37，lead，修正参数顺序）— static8 真机 PASS

- 前置：修正 `--in-file a:v5_static8.input.bin --out-file c:v5_static8.out.bin`；
  `test_xmnpu_p2_tmaloop_v5_device.py` 27/27 PASS、`--check` 全 PASS（guard strict、pin、meta、
  plan 绑定、ELF、CPU expected）。
- 命令：`tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5_device.py --run --confirm-window
  --variant static8`；runner 复用 `/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run`
  （本窗口前实测 sha256 `ae37d85af7f25167094d3710db9df04b2908f7554603f44238d6fa18001cf50c`，
  脚本本身未改 runner、未 pin runner sha）。
- 结果：**PASS**。runner rc=0：`midaDeviceGet -> 0`、`midaStreamCreate -> 0`、
  `midaGraphInstantiate -> 0 (0.352 ms)`、`LaunchGraphAsync=0 StreamSync=0 DeviceSync=0 (2.209 ms)`，
  `buf c fnv64=961aaa33b64c74e0`，输出 16384 B sha256
  `06d97fbc5c9698c9995feab6fb49f7679391a8285510e8a67efad92f5f44df2f` 与 expected 逐字节一致；
  health before/after OK（boot_id 不变、uid=0、uptime 单调），remote run_dir 清理完成、无重试。
- 证据：`artifacts/xmnpu/p2tmaloop_v5/evidence/evidence_20261223_132237/`（result.json、runner.txt、
  run_static8.sh、health_before/after.json、out.bin、sha256sums.txt）。
- 结论：stock unaryABSFloat 8 行几何 + `movi_v v10,1.0f` + `ABS→f32 ADD mode=1` 在真机逐位正确
  （`out = in + 1.0f` 的 8 行 TMA 静态通路验证），ABI vreg=11、A/C 8 行 setup、stock 风格
  sync 0x7000 均可用；static8 由 device candidate 转为 **device PASS**（meta/index 冻结字段未改，
  以本证据与 result.json 为准）。loop8 仍未执行、`device_allowed=false`，计数循环/TMA 根因
  尚未被真机验证。
