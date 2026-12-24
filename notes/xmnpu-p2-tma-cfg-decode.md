# P2 TMA `f00`/`f10` 配置字段离线解码与 3 描述符 B box8 可推导性

> 日期：2026-12-24
> 任务：Team task-12 / Timeline `tree-d4fae5e896a78092`
> 执行：kc-elem（离线研究）
> 状态：**离线研究完成；未生成任何候选 ELF/plan；不建议解除 AB2b blocker。**
> 写入范围：仅本文件。未修改 guard、工具、既有 note、既有 artifact；未触 adb/设备；未 commit。
> 证据标签：**实测**＝本次从仓库文件直接得到；**推断**＝有间接证据但未真机确认/未解码字段；**未知**＝没有证据。

## 0. 结论（先读）

1. **不能由现有 `f00`/`f10` 数据审计推导出 3 描述符 B box8 的 setup。**
   现有 3 描述符 TMA 模板只有 DemoAdd 这一族，所有可核对的 plan 节点和 ELF 都是
   A/B/C box 行=1；B box8 的“box=8 行”路径没有任何设备样本，且 `f00`/`f10`
   的低立即数字段仍未解码，不能把 B 的 `f00=0x10` 当作已证明可用于 box8。
2. **建议保持 AB2b blocker 不解除**；但 blocker 的表述应更新：
   真正缺的是“3 描述符 B box>1 的设备证据 + 3 描述符窗口/基址约束”，不再是
   “已经知道 `f00`/`f10` 编码 box 行数”。旧的“与 box 行数强相关”说法应从
   “关键发现”降级为未证实的经验相关。
3. **新的反例证据**：1 描述符 gather store 在 plan 的 box 行数变化时，`f10`
   低值始终是 `0x1a00e`；K=63/64 有真机 PASS（K>64 的失败来自 gather 内核对
   K/线程块的硬上限 64，不是几何）。因此至少对 `f10`，不能把低字段直接解释成
   box 行数。
4. **3 描述符模板几乎完全不变**：已核对的 992 个被 3 描述符 TMA 节点引用的
   (ELF, kernel) 核全部使用
   A `f00=0x1b010`、B `f00=0x10`、C `f10=0x1006`，且 B/C 触发前的窗口基址词
   固定为 `0x2000`/`0x4000`；它们覆盖大量 dtype、宽度、tensor 行数和 dispatch。
   这套 setup 与 plan 几何解耦（但 box 行始终是 1，不能据此推出 box8 合法）。
5. **最小后续验证**：做一个独立的 3 描述符 M=1,K=8,N=512 f32 探针，A/C box1，
   B box8（dispatch=1），保留 DemoAdd A/B/C setup 和 ABI，不新编 `f00`/`f10`；
   先经 guard/lead 审查，再用一次单窗真机验证 B 8 行 box 与 K=8 顺序累加。
   若该探针 PASS，才具备重新评估 AB2b blocker 的证据。本任务不生成该 ELF。
6. **本轮产物**：只新增本 note；无候选 ELF/plan、无 test、无 artifact、无 guard 变更。
   旧 AB2b blocker 的节点扫描记录见 `notes/xmnpu-p2-gemm-ab2b.md`，本 note 不复述。

## 1. 范围、方法与限制

### 1.1 任务约束

- 只写 `notes/xmnpu-p2-tma-cfg-decode.md`；`/tmp` 允许临时脚本。
- 不生成候选 ELF/plan，不改 guard/tools/既有 note/artifacts，不触设备，不 commit。
- 需要给出：可审计的 TMA setup 模板样本表、plan 几何、位级分解、
  可证伪假说及核对、3 描述符 B box8 可推导性判断、证据缺口与最小验证实验。
- 实测只来自本地文件；真机结论只引用既有的、已在 notes 中记录的设备结果。

### 1.2 数据来源与扫描方法

本次扫描时点为 2026-12-24，覆盖仓库根下 `artifacts/` 与 `sdk/` 中 `.plan`/`.xkg`
两类 plan 文件（xmnpu 语料；`rom/` 下相机/显示用 `.plan` 不是本 TMA plan 格式，
不在本次范围）。步骤：

1. 逐行解析 `node` 行，取其中的 `arg=tma:<name>:<fmt>:<gid>:<P1>:<P2>:<P3>` 和
   `arg=u32:` 参数；按每个节点的 TMA 参数个数归类为 1/2/3 描述符节点。
2. 按 (ELF 文件名, kernel 符号名) 去重，用
   `tools/xmnpu_elf.py::MidaElf.load` 读 `.k_text` 并拆成 u64 字。
3. 最高字节 `0xF0`/`0xF1` 分别识别 `f00`/`f10`；取 `low = word & 0xffffffff`。
4. 统计每个核的 `f00`/`f10` 索引、低值、紧邻触发器的 `d20/01` 窗口配置词；
   对 3 描述符核对 A/B/C 三个触发器和 box 几何。

实测的总量（本次工作区快照）：本次扫描了 xmnpu plan/xkg 文件，3 描述符
plan 节点引用的唯一 (ELF, kernel) 组合为 **996** 个，其中 **992** 个能定位到 ELF
并核对；另外 4 个组合对应 2 个在当前 checkout 中找不到的 ELF 文件
（`elem_4054c048.elf`、`elem_6f13dfe9.elf`）。这 2 个文件不在 `artifacts/` 或
`sdk/`，因此其 setup 值不在统计中。除此之外，所有 3 描述符 plan 节点的
`P3[1]` 均为 1（几何检查不依赖 ELF 是否能定位）。

> 说明：旧 AB2b blocker 的节点级扫描数字已写入
> `notes/xmnpu-p2-gemm-ab2b.md` 与 `notes/xmnpu-p2-gemm-next.md:21-26`，本 note
> 不复述；本节的 996/992 是本次新增的模板族复核（按 ELF/kernel 去重）。
>
> 另一个易混淆点：全 ELF 扫描里 `f00`/`f10` 也大量出现在非 TMA 的 CFG 位置
> （`notes/xmnpu-isa-draft.md:233` 统计全 ELF 约 2,702 个 `f00`、1,583 个 `f10`）。
> 不能把全 ELF 的低值频率当作 TMA 几何样本；本 note 的字段结论只基于经 plan
> 归因到 A/B/C TMA 触发器的样本。

### 1.3 已知设备先例（只引用，不再执行）

| 样本 | 已验证/登记证据 | 证明范围 |
|---|---|---|
| AB1a（2 描述符，A/C box8 + dispatch=1） | guard §9.63；`notes/xmnpu-p2-gemm-ab1.md:5,242-250` 记 2026-12-24 06:29:10 唯一真机单窗 PASS | 2 描述符 stock A/C 8 行 box 可行；T=9 在 A 窗口可行 |
| AB1b（2 描述符，A/C box8） | guard §9.64；`notes/xmnpu-p2-gemm-ab1b.md:5` 记 2026-12-24 07:13:24 真机 PASS | 2 描述符 A/C 8 行 box + K=7 静态累加可行 |
| AB2a（3 描述符，A/B/C box1 + dispatch=8） | guard §9.65；`notes/xmnpu-p2-gemm-ab2.md:6` 记 2026-12-24 08:27:28 真机 PASS | 3 描述符 box1 + 多块 dispatch 的 ABI/槽位/几何可行；**不证明 B box8** |
| rowparam（3 描述符，box1） | `notes/xmnpu-p2-gemm-ab2.md:73` 提到 T=9 4B uniform broadcast on p window 设备 PASS | 3 描述符 6 参数 ABI 与 T=9 可行；仍非 B box8 |
| gather store（1 描述符，box 行可变） | `notes/xmnpu-mvs-probe.md:24,132-137`：K=63/64 PASS，K>64 FAIL | 1 描述符 TMA store 的 box 行可变化；K>64 失败是内核对 K 的上限 |

AB1b 与本任务背景中“stock unary 144 词 f10@561”的索引笔误需要区分：
144 词 stock unary 的 `f10` 在 **127**；`f10@561` 是 576 词 AB1b（body 增长后
位置后移）的结果。二者低值同为 `0x100c`。本 note 以 ELF 实测索引为准。

## 2. 实测模板样本

### 2.1 模板族总表

下表的“P3[1]”只表示 plan 描述符的 box 行字段观察值，不把未上机的 plan 当作
设备证据。

| 模板族（描述符数） | 本次样本 | A 载入 `f00` | B 载入 `f00` | C 写回 `f10` | B/C 紧邻窗口配置词 | plan 中 P3[1] | 已核实的设备证据 |
|---|---|---|---|---|---|---|---|
| DemoAdd 族（3）：DemoAdd、DenseCvt、Elem、ExactConv、rowparam、AB2a、TileIR 3-desc | 996 个唯一 (ELF,kernel) 引用；992 个可定位核 | `0x1b010` | `0x10` | `0x1006` | B `0xd2000f0100002000`（→0x2000）；C `0xd2001f0100004000`（→0x4000） | **全为 1** | 3 描述符 box1 路径由 DemoAdd/rowparam/AB2a 真机 PASS 支持 |
| stock unary 族（2）：unary/AB0/AB1a/AB1b/S1x 等 | 30 个唯一 (ELF,kernel) 引用 | `0x1700c` | — | `0x100c` | C `0xd2001f0100010000`（→0x10000）；A 无同样基址词 | plans 中出现 1,2,3,4,5,8 | box8 由 AB1a/AB1b 真机 PASS；box2 的 v4 static2 失败；其它 box 行未核实 |
| gather*TmaSt（1） | ELF 有 8 个 TmaSt 核；plan 引用其中 3 个 | — | — | `0x1a00e` | 无同样的基址词 | plans 中 1..128 均出现 | K=63/64 真机 PASS；K>64 FAIL（kernel Y 上限 64） |
| quant_stock（2） | ELF 16 个 quant 核；plan 引用 1 个（f32→u8） | `0x2501a` | — | `0x1d012` | 未见上述模式的基址词 | 1 | 本次只做静态核对，未新增设备验证 |
| 旧 TMA loop v1 探针（2） | `ProbeTmaLoopF32`（64 词） | 无 `f00` | 无 `f00` | 无 `f10` | 使用 c00/50 绑定方式 | 1 | 不是 f00/f10 setup 样本；只说明 f00/f10 并非所有 TMA 路径必需 |

- **3 描述符家族不变量（实测）**：992 个可定位核的 `f00` 低值序列均为
  `[0x1b010, 0x10]`，`f10` 低值均为 `[0x1006]`；A/B/C 触发前同样位置的窗口词
  也固定为 A `0xd201ef000000001b`（语义待定，不是基址）、
  B `0xd2000f0100002000`、C `0xd2001f0100004000`。这些核覆盖 f16/f32/u8/int8
  等 dtype、宽度 2/256/512 等、tensor 行数从 1 到数十、dispatch=1 与 dispatch=8，
  说明 `f00`/`f10` 低值**不随宽度/dtype/tensor 行数/dispatch 变化**。
- **box 行数（P3[1]）**：所有 3 描述符 plan 节点均为 1；全部 2 描述符 stock
  family 的 plan 中能看到 1/2/3/4/5/8，只有 8 行有 AB1a/AB1b 的真机 PASS。
- **窗口基址（推断）**：3 描述符的 B 配置词低立即数为 `0x2000`、C 为 `0x4000`；
  stock 2 描述符 C 为 `0x10000`。这与 DemoAdd body 使用 B 的
  `T=2` 偏移 `0x2000`、C 输出窗口以及 stock C 窗口指向 0x10000 相容。
  `notes/xmnpu-isa-tile-smem.md:126` 也把 `702/02` 的 0x2000/0x4000 称为
  “描述符 TMA 上下文/窗口基址配置，待定”；`notes/xmnpu-tileir-v1.md:34` 则记
  输入 TMA 窗口 0x0000/0x2000。**字段语义仍是推断，不是已解码事实。**

### 2.2 setup 切片与触发词位置（实测）

下表中的词号是 ELF/kernel `.k_text` 的全局 u64 索引；源码常量可从
`tools/xmnpu_kernels_dense.py:60-172`（DemoAdd）、
`tools/xmnpu_p2_tmaloop_v5.py:72-96`（stock unary）核对。

| 样本 | k_text 词数 | setup 切片（全局词号） | f00/f10 词号 | f00/f10 low |
|---|---:|---|---|---|
| DemoAdd stock 模板 | 112 | A 13..34，B 35..49，C 73..95 | f00 A@34、B@49；f10 C@95 | `0x1b010` / `0x10` / `0x1006` |
| stock unary | 144 | A 9..33，C 106..129 | f00 A@29；f10 C@127 | `0x1700c` / `0x100c` |
| AB1a | 192 | A/C 采用 stock setup | f00@29；f10@177 | `0x1700c` / `0x100c` |
| AB1b | 576 | A/C 采用 stock setup | f00@29；f10@561 | `0x1700c` / `0x100c` |
| AB2a | 128 | A/B DemoAdd setup；C 76..98 | f00@34、49；f10@98 | `0x1b010` / `0x10` / `0x1006` |
| rowparam | 128 | A 13..34，B 35..49，C 84..106 | f00@34、49；f10@106 | `0x1b010` / `0x10` / `0x1006` |
| ExactConv c16/c32/c64 | 304/480/832 | A/B/C 与 DemoAdd 的对应切片逐词一致 | f00@34、49；f10@284/460/812 | `0x1b010` / `0x10` / `0x1006` |
| gatherFloat TmaSt | 160 | 单 store setup | f10@112（int8/uint8）；@118（其余） | `0x1a00e` |
| quant_stock（16 核） | 176 | 2 描述符 setup | f00@53；f10@161..172 | `0x2501a` / `0x1d012` |

核对要点：

- DemoAdd 的 A/B/C setup 长度分别为 22/15/23 词；stock unary A/C 分别为 24/25 词。
  不同模板使用不同切片长度，但同一族内 setup 逐词一致；AB2a/ExactConv 保留
  DemoAdd 的 A/B/C setup，rowparam 也是同一 3 描述符 A/C setup。
- 在相同 3 描述符模板内，`f00`/`f10` 索引只因 body/前缀长度变化而平移；
  低值不变。
- `f00` 用于 A/B 载入，`f10` 用于 C 写回，在这 5 个族中一致；但 `f00`/`f10`
  低字段的语义尚未解码。
- 旧 `TMA loop v1` 的 2 描述符节点没有 f00/f10，采用 c00/50 绑定；因此“TMA 必须
  用 f00/f10”是错误前提，f00/f10 是特定 setup 模板的触发/配置词。

### 2.3 对应 plan 几何示例（实测）

- 3 描述符 AB2a（`artifacts/xmnpu/p2gemm_static/ab2/gemm_ab2a_m8k1n512.xkg:9`）：
  `tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1`、`tma:b:3:1:...`、`tma:c:3:2:...`，
  `block=512 dispatch=8 traversal=0 shared=0x20000`；可见 P1/P2 是 tensor 形状
  （8 行），P3 是每 dispatch 的 box（1 行）。
- 3 描述符 rowparam（`artifacts/xmnpu/p2probes/pl1_row_param.xkg:15-18`）：
  3 个 TMA 参数（x/p/y）分别为 256/2/256 宽，box 行均 1，dispatch=1。
- 2 描述符 AB1a/AB1b：
  `artifacts/xmnpu/p2gemm_static/ab1/gemm_ab1a_m8k1n512.xkg:6` 和
  `artifacts/xmnpu/p2gemm_static/ab1b/gemm_ab1b_m8k7n512.xkg:6` 均为
  `tma:a/c:3:...:512,8,1:512,8,1,1:512,8,1,1`，P3 行=8。
- 2 描述符 stock/quant：stock family 的 P3 行可为 8 或 1..5；quant 的两个
  TMA 节点是 output（fmt1/gid2）和 input（fmt3/gid1），box 行都是 1，
  例如 `artifacts/xmnpu/int8_full/plans/shuffle/plan.xkg:134287`。
- 1 描述符 gather：`artifacts/xmnpu/fsr402_gather_kprobe/k63/plan.xkg:5` 和
  `k64/plan.xkg:5` 的 P3 行分别 63/64；`k128_by64/plan.xkg:5` 的 P3 行 128，
  但 K=128 在真机失败原因是 kernel Y≤64 上限（`notes/xmnpu-mvs-probe.md:134-135`）。
- 1 描述符 gather plan 的 TMA 参数只有 store，无 A/B/C 三 desc；因此 `f10`
  的低字在 box 行变化时保持不变（实测：同一 kernel ELF 的 f10 固定，plan 中
  P3[1] 变化；K=63/64 真机 PASS）。

## 3. 位级分解与假说核对

### 3.1 本次 8 个低立即数样本

`low` 取 32 位；下表均用 `(bit17..16, bit15..12, bit4, bit3..1, bit0)` 展开。
所有样本都有 bit0=0、bits5..11=0、bits18..31=0。低值组合来自：

| 样本（role，模板） | `low` | [17:16] | [15:12] | [4] | [3:1] |
|---|---:|---:|---:|---:|---:|
| stock A f00（2 desc，box8） | `0x1700c` | 1 | 7 | 0 | 6 |
| stock C f10（2 desc，box8） | `0x100c` | 0 | 1 | 0 | 6 |
| DemoAdd A f00（3 desc，box1） | `0x1b010` | 1 | 11 | 1 | 0 |
| DemoAdd B f00（3 desc，box1） | `0x10` | 0 | 0 | 1 | 0 |
| DemoAdd C f10（3 desc，box1） | `0x1006` | 0 | 1 | 0 | 3 |
| gather store f10（1 desc，box1..128） | `0x1a00e` | 1 | 10 | 0 | 7 |
| quant in f00（2 desc，box1） | `0x2501a` | 2 | 5 | 1 | 5 |
| quant out f10（2 desc，box1） | `0x1d012` | 1 | 13 | 1 | 1 |

- 上述 `low` 字段只是 17–18 bit 打包值；其高位字段语义未解。
- 完整 64 位字的高字节还含 opcode 编码；例如 gather 的
  `0xF1000F000001A00E` 与 DemoAdd 的 `0xF100000000001006` 除 `low` 外
  （bits 47..40 等）也不同。本 note 的位分析只针对 `low[31:0]`，不把高字段
  当成已解。

### 3.2 假说与核对

| 假说 | 支持样本 | 反例/限制 | 结论 |
|---|---|---|---|
| `low` 的某个字段编码 box 行数 | stock 8 行和 DemoAdd 1 行的 `f00`/`f10` 都不同（但模板/描述符数也不同） | gather 同一 ELF f10 低值固定，而 plan box 行从 1..128；K=63/64 真机 PASS。3 描述符 992 个核 box 行始终=1，无法观察行数变化 | **不支持“低字段直接编码 box 行数”这一通用规则**；对 3 描述符无法确认 |
| `low` 编码 tensor 形状（P1/P2 行/宽） | 无；反而 3 描述符同值横跨大量 tensor 宽度/行数 | 3 描述符 996 引用/992 核均一致；ExactConv 宽度 256、tensor 22 行与 DemoAdd 512/1 相同 | 不支持直接编码 |
| `low` 编码 dtype | 无 | DemoAdd f16/u8、ExactConv int8 与 f32 共享同 setup 低值 | 不支持 |
| `low` 编码窗口基址 | stock f00 0x1700c、DemoAdd A 0x1b010 与各自窗口位置不符 | 数值与 B 0x2000/C 0x4000 不相等；窗口基址另有 d20 词 | 不支持直接编码 |
| `low` 是角色/模板相关的配置/触发码 | A/B 都用 f00 但值不同；C 都用 f10 但值不同；5 个族各有固定组合 | 具体字段语义完全未解；不能预测新 role/box 组合 | **最符合数据，但仍是推断** |

结论：**没有任何可供推导新 B box8 值的字段公式**。`f00`/`f10` 的低值在已观察样本中
表现为“模板+role 固定”，但缺少受控字段扫描；不能用它来外推 B box8。

### 3.3 对旧笔记的修订

- `notes/xmnpu-p2-gemm-static.md:291-296` 曾写“`f00`/`f10` 与 box 行数强相关
  （很可能编码行数/步长）”。基于上述新增样本，这个结论应降级为：
  **只有受控模板内的相关性观察，且被 gather f10 的 box 行扫描反例限制；
  字段语义未知。**
- `notes/xmnpu-p2-gemm-next.md:92` 说的“多行 box 只在 stock A/C 512×8 上真机
  PASS；tile helper 的 P3[1]>1 仍被拒绝”仍然成立。
- `notes/xmnpu-p2-gemm-ab2.md:12` 的 AB2 blocker 仍然成立，但原因应写成：
  “3 描述符 box>1 / B box8 无设备样本，B/C 窗口占用关系未知”，而不是
  “已知 f00/f10 编码 row 但值无法猜”。

## 4. 3 描述符 B box8 可推导性

### 4.1 可复用的部分

- A/C box1 的 3 描述符路径：DemoAdd setup（A f00 `0x1b010`、C f10 `0x1006`）
  与 3 参数槽位有设备 PASS 先例（box1；AB2a 还验证了 dispatch=8 的 3-desc box1）。
- A/B/C 三个触发器的词号/value 在 3 描述符模板内固定；换 dtype/宽度/tensor 形状
  不需要改 setup（实测）。
- 2 描述符 stock 的 8 行 A/C setup 已真机 PASS（AB1a/AB1b），说明 16 KiB 的 A
  窗口在本机可工作；但它不能直接当 3 描述符 B 的 setup（role 与窗口不同）。

### 4.2 不可推导的部分

1. **没有 3 描述符 B box>1 的样本**：全部 3 描述符 plan 节点 P3[1]=1；
   所有可定位 3 描述符核的 setup 都是 box1 路径。无法审计 B box8 是否要求
   不同的 `f00` 低值或不同的 B setup 词。仓库里的 3 描述符 DEMOADD helper 也
   把 `box_rows != 1` 直接拒绝（`tools/xmnpu_kernels_tile.py:245-246`），没有
   可审计的 3 描述符 box>1 生成路径。
2. **B 窗口可能与 C 冲突**：B 的窗口基址配置词是 `0x2000`、C 是 `0x4000`
   （相对 A 的 0；推断）。512×8 f32 的 B box = 16 KiB（0x4000），从 0x2000
   起会覆盖到 0x6000 附近；C 从 0x4000 开始。若这些确实是窗口基址，B box8
   会把 C 的窗口覆盖，或者在 TMA 侧超出原 8 KiB 间隔。是否允许“先 B load、
   后 C store”的时序重叠、以及是否必须改 d20 窗口基址，都没有审计证据。
3. **guard 不能兜底**：`tools/xmnpu_guard.py` 的 plan 解析只检查
   TMA 参数结构、P3[3]=1、P3[2]∈{1,4} 等（约 9312–9319 行），并不检查
   P3[1]=1，也不解码 f00/f10 字段；guard PASS 不能证明 B box8 合法。
4. **多块规则不等于单块规则**：`notes/xmnpu-multiblock.md:16,64` 的
   P3[1]=1 是 dispatch=R 时的约束；`notes/xmnpu-p2-tmaloop-v3.md:98` 又声称
   dispatch=1 时 P3 行=2 可行。前者不能用来证明 3 描述符 B box8 一定失败，
   后者也没有经过真机证明；该组合仍需单独设备证据。
5. **字段位与窗口字段未解码**：任何“B 的 f00 应该是 X”或“需把 B/C 基址改成 Y”
   的新值都是猜测，违反本任务约束。

### 4.3 判断

**3 描述符 B box8 的 setup 目前不可由现有 `f00`/`f10` 数据审计推导。**
建议继续把 AB2b 保持在 blocker；可以推进的是“最小 B box8 验证实验”，而不是直接
写 AB2b 上机。

## 5. 最小离线/真机验证实验（后续可上机；本任务不执行）

目的：只隔离“3 描述符 + B box8 + A/C box1”这一组合，不扩展 M=8/C_SETUP 8 行，
不猜新的字段值。

建议参数（供 lead/后续任务审阅）：

- **形状**：M=1, K=8, N=512，f32；3 描述符。
- **描述符**：ab2b 用 A/B/C 三描述符；A/C box1，B box8。
  - A：保留 DemoAdd 3 描述符 ABI 中的 A；A tensor 1 行（或按现有 seed/布局只
    使用第 0 行）；A 窗口内放 8 个 `A[0,k]` 标量；具体标量偏移沿用 AB1a/AB1b
    已验证的 T=9 4B uniform 形式（不新造 **T** 语义）。
  - B：`tensor rows=8`、`box rows=8`（P2/P3[1]=8），8 行分别是 `B[k,:]`；
    保留下面的 B setup 词和 `f00=0x10` 不改（这是待验证假说，不是推导）。
  - C：box1，`P3={512,1,1,1}`；只要求写 C 的第 0 行（512 f32 = 2048 B）；
    如果保持 C 窗口基址 0x4000，必须先确认 B 的 8 行消费完成后再做 C store，
    并把重叠风险显式写进 runner 门禁/审查。
- **ABI/参数**：沿用 DemoAdd 3 描述符 ABI（3 TMA 描述符 + 3 u32；slot 0/2/4 与
  6/7/8），不改变 f00/f10 的词或位置。
- **plan**：dispatch=1，block=512，shared=0x20000；A/C 的 P3 行=1；B 的 P3 行=8；
  tensor 形状按上述（A 1 行、B 8 行、C 1 行）。使用现有 plan 语法的显式
  `P1:P2:P3`，不依赖 runner 简写。
- **预期数值**：完全独立 NumPy 参考：
  `acc(0)=+0.0f`，对 k=0..7 顺序做
  `prod=rn(A[0,k]*B[k,i]); acc=rn(acc+prod)`，输出 512 个 f32；
  无 FMA、每步两次舍入。B 的 8 行必须取不同数据，A 标量非平凡，以检测
  B 行映射/重复/清零错误。
- **最小证据门槛**：
  1. 新 ELF/plan 的 SHA 固定；guard strict/lead 审查通过后才申请唯一真机窗口；
  2. 该窗口只跑一次，失败不重试；记录 runner/health/guard 摘要/输出；
  3. 若 PASS，则证明 3 描述符 + B box8（配合 A/C box1）在现有 setup 下可用；
     若 FAIL，先按错误形态判断是 B 8 行映射、窗口重叠还是 setup 字段问题，
     再决定是否做受控 setup 字段实验，不能直接猜新 f00/f10 值。
- **不做的扩展**：不在本实验中增加 M=8/C_SETUP 8 行；不修改 AB2a/AB1a/AB1b 的
  既有产物；不在本任务生成 ELF。

在结果出来前，**AB2b blocker 保持**。

## 6. 证据缺口与风险

- 缺失 ELF：本次扫描的 996 个 3 描述符引用中，`elem_4054c048.elf` 和
  `elem_6f13dfe9.elf` 找不到文件（4 个 pair 未核对），所以“3 描述符全量”还剩
  这一处覆盖缺口。
- 没有 vendor/编译器文档能给出 `f00`/`f10` 低字段及窗口字段的语义；ISA 笔记
  `notes/xmnpu-isa-draft.md:231-236` 和 `tools/xmnpu_isa.py:236-237` 只把
  f00/f10 归为 CFG，字段未解。
- 本次只做静态扫描；未进行设备实验，也未给 `f00`/`f10` 做受控单变量扫描。
- B/C 窗口基址解释是推断：`d20/01` 的低立即数在 DemoAdd/stock C 上与body偏移
  一致，且 `notes/xmnpu-isa-tile-smem.md:126` 也这样说；但字段语义未证明。
- 2 描述符 stock family 的 plan 曾出现 box 行 1..5，但除 8 行外没有设备 PASS；
  不能用这些未验证 plan 作为“box 行变化而 setup 不变仍正确”的证据。
- 3 描述符所有样本都是 box row=1，这是 B box8 推导的根本证据缺口；不能把
  f00/f10 的模板不变量误解为“任何 box 行都合法”。

## 7. 复现命令与脚本

以下命令均在仓库根执行，解释器为 `tools/mlvenv/bin/python`。

### 7.1 提取关键 ELF 的 f00/f10 词

```bash
PYTHONPATH=tools tools/mlvenv/bin/python - <<'PY'
import struct
import xmnpu_elf as E

paths = [
    "artifacts/xmnpu/p2gemm_static/ab1/probe_ProbeGemmAb1aM8K1N512F32_85a8761e4e.elf",
    "artifacts/xmnpu/p2gemm_static/ab1b/probe_ProbeGemmAb1bM8K7N512F32_6ee0522ecf.elf",
    "artifacts/xmnpu/p2gemm_static/ab2/probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf",
    "artifacts/xmnpu/p2probes/row_param_affine_f32_w256.elf",
    "artifacts/xmnpu/kernels/exact_ct2d.elf",
    "artifacts/mac-analysis/kernels/elf30_gatherFloat.elf",
    "artifacts/xmnpu/int8_full/bundles/mobile/elfs/quant_stock.elf",
]
for p in paths:
    e = E.MidaElf.load(p)
    for k in e.kernels:
        ws = list(struct.unpack("<%dQ" % (len(k.text)//8), k.text[:len(k.text)//8*8]))
        f0 = [(i, hex(w & 0xffffffff)) for i, w in enumerate(ws) if (w >> 56) == 0xF0]
        f1 = [(i, hex(w & 0xffffffff)) for i, w in enumerate(ws) if (w >> 56) == 0xF1]
        if f0 or f1:
            print(p.split("/")[-1], k.name, len(ws), "f00", f0, "f10", f1)
PY
```

### 7.2 核对 DemoAdd/stock setup 切片

```bash
PYTHONPATH=tools tools/mlvenv/bin/python - <<'PY'
import xmnpu_kernels_dense as KD
import xmnpu_p2_tmaloop_v5 as V5

for label, ws in [
    ("demoA", KD.DEMO_ADD_STOCK_WORDS[13:35]),
    ("demoB", KD.DEMO_ADD_STOCK_WORDS[35:50]),
    ("demoC", KD.DEMO_ADD_STOCK_WORDS[73:96]),
    ("stockA", V5.A_SETUP_WORDS),
    ("stockC", V5.C_SETUP_WORDS),
]:
    trig = [(i, hex(w & 0xffffffff)) for i, w in enumerate(ws) if (w >> 56) in (0xF0, 0xF1)]
    print(label, len(ws), trig)
PY
```

### 7.3 复核 plan 的 TMA 几何（P3[1]）

以下脚本只复现 plan 侧的几何统计（不解析 ELF）。本次执行的输出中
`p3_rows_for_3desc` 为 `[1]`，即所有 3 描述符 TMA 节点的 P3[1]=1：

```bash
tools/mlvenv/bin/python - <<'PY'
import re, collections
from pathlib import Path

pat = re.compile(r'arg=tma:([^:\s]+):(\d+):(\d+):([^:\s]+):([^:\s]+):([^\s]+)')
files = sorted(set(Path('artifacts').rglob('*.xkg')) | set(Path('artifacts').rglob('*.plan')) |
               set(Path('sdk').rglob('*.xkg')) | set(Path('sdk').rglob('*.plan')))
by_n = collections.Counter()
rows3 = set()
for p in files:
    try:
        txt = p.read_text(errors='ignore')
    except OSError:
        continue
    for line in txt.splitlines():
        ms = pat.findall(line)
        if not ms:
            continue
        by_n[len(ms)] += 1
        if len(ms) == 3:
            for m in ms:
                rows3.add(int(m[5].split(',')[1]))
print('files', len(files), 'nodes_by_tma_count', dict(sorted(by_n.items())),
      'p3_rows_for_3desc', sorted(rows3))
PY
```

- 该脚本输出中的节点计数是本次扫描的几何语料规模；完整的 setup 归因还需要
  再用 §7.1 的 `MidaElf` 办法把 plan 中的 ELF/kernel 映射到 `.k_text`，并按
  同一触发器集合统计。全量唯一 (ELF,kernel) 的去重和 2 个缺失 ELF 就是这样
  得到的（见 §1.2 与 §2.1）；本 note 未把临时扫描脚本入库。
- ELF/plan 的 SHA256 与触发词位置见 §8。

## 8. 关键文件 SHA256 索引

| 文件 | SHA256 |
|---|---|
| `notes/xmnpu-p2-gemm-ab1.md` | `f42605320f6ee0c1f1c4d534e3cfb82653e3debd65a6edbb0a4750d92fc7e873` |
| `notes/xmnpu-p2-gemm-ab1b.md` | `36ecd9964b1fe6c5263acc6bc16c90e5613006a083e9a74c1fa79eeacb4dec97` |
| `notes/xmnpu-p2-gemm-ab2.md` | `74d9e8f13d6ec9484272574fcd0300646becbb99ad5f221c86729f410a2e6917` |
| `notes/xmnpu-p2-gemm-next.md` | `66a800bf9ef74cc3a87c2b8d3eb90fb558a2df93b4128da86f9c355d08640032` |
| `notes/xmnpu-p2-gemm-static.md` | 见 §3.3；文件未修改 |
| `artifacts/xmnpu/p2gemm_static/ab1/probe_ProbeGemmAb1aM8K1N512F32_85a8761e4e.elf` | `85a8761e4e7eea9598693b8e630475fe93e6f231a3cf02bbb67a841172258355` |
| `artifacts/xmnpu/p2gemm_static/ab1/gemm_ab1a_m8k1n512.xkg` | `af07251ac636c0af3e2f62cc7d0356cdae748a9b35fc3e14b1462ce4b6cf3e45` |
| `artifacts/xmnpu/p2gemm_static/ab1b/probe_ProbeGemmAb1bM8K7N512F32_6ee0522ecf.elf` | `6ee0522ecf93c92ab61fedfb5a4414cadc5d93f2c4ccf9dbeb51d5958f038115` |
| `artifacts/xmnpu/p2gemm_static/ab1b/gemm_ab1b_m8k7n512.xkg` | `32f90eb3312097e0157f8f7edf4c694cfbb4a89effd08e9c2d2d766d6a7a9135` |
| `artifacts/xmnpu/p2gemm_static/ab2/probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf` | `7cca64e1d8b31eedfc6fdec9320315866d7d905ffd7709cbc85ccb433ef4f395` |
| `artifacts/xmnpu/p2gemm_static/ab2/gemm_ab2a_m8k1n512.xkg` | `ac50c5c53aff34feed7c3c5f92c9560b72b9afae11b88ff889c349c3c87814ed` |
| `artifacts/xmnpu/p2probes/row_param_affine_f32_w256.elf` | `c25b43fba28c74cd3257524aba5a2b985c1caa09b1a4bd54197408245e78cac9` |
| `artifacts/xmnpu/p2probes/pl1_row_param.xkg` | `f853111947ca9d935269d43f34661306d947420d4463187e322aa488092c6f95` |
| `artifacts/xmnpu/kernels/exact_ct2d.elf` | `ebe88a8104115f93947dce0c51b4dfa6b845749b0351973dadf301bf653f5e1c` |
| `artifacts/xmnpu/onnx_demo/demo.plan` | `fc009131a947f473f8db2d70415cda06ad563961c356127af54595eec2fa587f` |
| `artifacts/mac-analysis/kernels/elf30_gatherFloat.elf` | `9f607f81c71cc776e52e89d6ff791494df3d6505fee2ec06c35d03fec92e5f6c` |
| `artifacts/xmnpu/int8_full/bundles/mobile/elfs/quant_stock.elf` | `7277158824abe5f1d9ebdf4fa25d6402e0fffc54156ef2425edd95c59707f9ac` |
| `artifacts/xmnpu/int8_full/plans/shuffle/plan.xkg` | `81787c5905444508c649e7d782402bb0302ce614d9a32f314dcf7fdfaf477523` |
| `tools/xmnpu_kernels_dense.py` | `5d89f431ca04d51ed56b0a0dac108cb6d24ea7ddf7a3ead637f40454ff8a3f62` |
| `tools/xmnpu_p2_tmaloop_v5.py` | `277f4ad3d3b3801971ffb97ec071f6ad57b92c893c2126fdfdcb0e8f81070d40` |
| `tools/xmnpu_isa.py` | `0f9bbc073446e8ee5c0c718210b87eb67e668b0f57342ca52d3a56d7c8aad59b` |
| `tools/xmnpu_graph_compiler.py` | `88952f34cbe05c7a2136aae83efdccf84069c002b3d248de03b6e56c2425b22b` |
| `tools/xmnpu_kernels_tile.py` | `31ab41a14a6109045deacfd873200f7ac7ea9398a199351916740e6f0c6722aa` |

## 9. 未决问题

1. `f00`/`f10` 低字段各 bit 的语义仍未解码；尤其 [17:16]、[15:12]、[4]、[3:1]
   在 role/template 之间的含义。
2. 3 描述符下 `B` 的 box 行 >1 是否有设备先例，以及 P3[1]>1 在 dispatch=1 时
   是否可行；需要最小 B box8 实验回答。
3. 3 描述符 B 窗口 `0x2000` 与 C 窗口 `0x4000` 在 B box8（16 KiB）下的冲突/
   时序语义；是否需要修改窗口基址，以及 `d20/01` 基址字段的完整语义。
4. 两个缺失 ELF 的 3 描述符 setup 值未核对。
5. 以上都未做真机验证；本 note 不提供可上机 ELF，也不建议在字段解码前申请窗口。
