# xmnpu 控制流 / 同步指令语料复核（task-50，2026-12-21）

> 范围：仅主机静态分析 + 语料统计；**未接触设备、未修改任何 ELF/图产物**。
> 代码落点：`tools/xmnpu_guard.py`（`classify_control_word` / `classify_sync_word` /
> `CTRL_FORM_SEMANTICS` / `SYNC_VARIANT_TABLE` / `_ctrl_context_ok` /
> `_check_kernel_isa_and_cfg`），测试 `tools/test_xmnpu_guard.py`
> `TestControlSyncHost`，机器可读语料 `artifacts/xmnpu/isa_ctrl/corpus_ctrl_sync.json`。
> 相关背景：`notes/xmnpu-isa-vmem-alu.md`（PC 基址与 d60 校验记录）、
> `notes/xmnpu-isa-gaps.md` G-01/G-03/G-04、`notes/xmnpu-guard.md` §3/§9/§9.13。

## 1. 语料与重现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
# 机器可读语料已落盘 artifacts/xmnpu/isa_ctrl/corpus_ctrl_sync.json；复现命令见 §6
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
```

扫描范围：`artifacts/` 下全部 `*.elf`（不含 `/tmp` 快照）。2026-12-21 16:10 统计：

| 项目 | 数量 | 备注 |
|---|---:|---|
| ELF 文件 | 254 | 253 解析成功；`artifacts/mac-analysis/kernels/xnumd_elf_rel.elf` 已知坏节表（`ELF_SHDR_BOUNDS`） |
| 可解析含文本内核 | 3701 | 每个 `.k_text.*` 一条；含 `artifacts/xmnpu/*/tmp/` 下历史测试 ELF |
| 文本 word（8 B） | 1,003,616 | 仅计可解析 ELF 的 `.k_text.*` 原始字节 |
| `d60` sync word | 73,982 | verified 20,997 + known_unverified 52,985；无 unknown_fields/unknown_variant |
| 分支 word（三种） | 29,649 | `d44/02` 11,938、`d4c/02` 14,050、`d54/02` 3,661 |
| 非分支控制标记 | 8,647 | `d44/04` 266、`d4c/06` 8,381 |

> 注意：语料包含测试临时目录和已知坏 ELF；254 个文件中 1 个解析失败
> （`xnumd_elf_rel.elf`），另有能解析但无 kernel 的 `elf00_nokernel.elf`（253 - 1 = 252 个可用 ELF）。

## 2. 分支与 PC 基址

### 2.1 三种分支形式

`tools/xmnpu_guard.py` 的分类器对 word 解码如下（`_decode_word`）：

```text
op  = bits[63:52]  (12 bit)      reg = bits[51:44] (8 bit)
b5l = bits[43:40]  (4 bit)       b4  = bits[39:32]  (8 bit)
low = bits[31:0]   (32 bit)      imm = sign_extend20(low[19:0])
target_index = instruction_index + imm      # 单位 8 字节，PC 相对
```

已观测形式（全语料 `targets_oob = 0`，即所有 branch 目标都落在本内核非 NOP 文本范围内）：

| 形式 `(op,b4)` | 数量 | 字段约束（观测） | 目标统计 |
|---|---:|---|---|
| `0xd44/0x02` | 11,938 | reg=0xf7, b5l=0xf, low[31:20]=0；imm −1129..4155 | 到 EXIT 1 次；无越界 |
| `0xd4c/0x02` | 14,050 | reg∈{0xf6,0xf7,0xfa}, b5l=0xf；imm −440..2620 | 到 EXIT 223 次；无越界 |
| `0xd54/0x02` | 3,661 | reg=0, b5l=0xf；imm −2647..392 | 到 EXIT 0 次；无越界；紧邻前一条为分支 2,192 次 |

PC 基址为“当前指令索引 + imm”，不是“下一条指令 PC + imm”。该结论与
`notes/xmnpu-isa-vmem-alu.md` 的 PC 基址复核一致，仍属 **G-01 未完全确认** 的语义：
本语料只证明“当前索引基址”在 3,701 个内核、29,649 个分支上自洽，且无越界/奇异目标，
不能替代真机对 d44/d54 的正式 ISA 语义确认。guard 仍对 `d54/02` 保留
`ISA_CTRL_UNCONFIRMED` policy，对 `d44/0x04`、`d4c/0x06` 保留 `ISA_CTRL_UNVERIFIED`。

### 2.2 无 delay slot 的证据（本语料）

- `d54/02`（无条件跳转）有 **14** 条是内核最后一个 raw word（index n-1，其后无任何字，`is_last_word=14`），
  **235** 条位于最后一个非 NOP word（其后为填充 NOP，`is_last_nonpad=235`）；若存在 delay slot，这些位置的跳转无法在不执行下一条的情况下成立。
- `d54/02` 有 **10** 条的下一条 word 直接是 EXIT（`next_exit=10`），`d4c/02` 有 **57** 条，
  合计 67 条“分支后紧跟 EXIT”；在 delay-slot ISA 中跳转后的 EXIT 会作为槽指令执行或语义冲突。
- `d44/02` 有 1 条目标指向 EXIT（`targets_to_exit=1`）；`d4c/02` 有 223 条目标指向 EXIT。
- guard 的 CFG 按 **无 delay slot** 建模：分支只有目标后继（条件分支另有顺序 fallthrough），
  分支后的顺序 word 只有被其他路径到达才可达；若不可达且非 NOP，会由 `CFG_UNREACHABLE` 报告
  未建模控制流（既存 policy gate），不把它当槽指令。

结论：**现有 29,649 条分支语料支持无 delay slot**（也与 `notes/xmnpu-isa-vmem-alu.md` 一致），
但最终 ISA 定论仍待正式反汇编/硬件确认（G-01）。

### 2.3 d44/04 与 d4c/06 的局部上下文（观测不变量）

这两类是控制标记而非分支（无 20-bit 位移），当前语义未知，guard 按“观测邻域 + 精确值”做形式校验：

- `d44/04`（266 次，23 个 ELF）：字段固定 `reg=0x64, b5l=0`，`low` 任意（观测如
  `0xfffffc70/0xfffffe60/0xfffffe32/0xfffff6f7/...`）。上下文 266/266 为：
  `word[i-2]=d60/01 b5l=15 low=0` → `word[i-1]=d60/02 b5l=3 low=0` → `d44/04` →
  `word[i+1]=d60/01 b5l=15 low=0` → `word[i+2]=d60/02 b5l=3 low=0`。
  不符合该形状/邻域 → `ISA_CTRL_FORM_UNEXPECTED`（policy；基线 SHA waiver 下可降级，新 ELF 须复核）。
- `d4c/06`（8,381 次，227 个 ELF）：观测均为**精确 word `0xd4c00f0600000000`**（reg=0, low=0,
  b5l=0xf；`reg` 来自 word 位域，`form_ok` 要求 `exact_word`）；其前一条 8,381/8,381 为
  `0xd600070100000000`（`d60/01 b5l=7 low=0`，4,740 次）或 `0xd600030200000000`
  （`d60/02 b5l=3 low=0`，3,641 次）。非精确 word 或前邻不在该集合 → `ISA_CTRL_FORM_UNEXPECTED`。
- **注意**：这些上下文规则是语料观测不变量，不是已证实的硬件语义；新形式的正确性是 P2 待验项
  （G-03）。d4c/06 在 CFG 中按 **fallthrough** 处理（不视为分支）；如果实际语义为跳转/同步屏障，
  当前 CFG 的可达性结论可能保守或漏报。

### 2.4 循环 / 调用 / 返回 / 分支尾随（当前结论与界限）

- **循环**：`d54/02` 后向跳转 1,266 次、`d4c/02` 后向跳转 911 次、`d44/02` 后向 378 次，
  均由 `target = idx + s20` 构成；guard 的 CFG 对后向边不展开无限循环（只做可达性/目标范围），
  真机需保证循环终止由数据/计数条件负责（既有 probe/图已有证据，不在本 task 重跑）。
- **调用/返回**：控制形式中**没有**发现写 link/返回地址寄存器或函数调用/返回专用形式：
  `d44/d4c` 观测为条件分支（`reg` 为 0xf6/0xf7/0xfa，`b5l=0xf`），`d54/02` 为无条件跳转
  （`reg=0`）；`d44/04`、`d4c/06` 是固定字段标记且全语料从未出现“写 PC/寄存器作返回地址”的
  伴随字段。因而 v1 静态模型不假设 CALL/RET；若 P2 需要函数调用，须先按 §7 探针或找到新指令，
  不能拿现有分支模拟返回栈。
- **分支尾随**：分支只有目标（条件分支另加顺序后继）两条路径；不存在 delay slot
  （§2.2 证据）。`d54/02` 位于内核最后一个非 NOP 字 235 次、最后 raw word 14 次；紧接 EXIT
  10 次（`d4c/02` 57 次），与“分支后无槽指令”一致。guard 会把“分支后不可达的非 NOP 指令”
  报告为 `CFG_UNREACHABLE`（policy）而不是当槽指令执行。

## 3. d60 同步/屏障形式

### 3.1 字段变体表（全语料观测）

`SYNC_VARIANT_TABLE[(b4,b5l)]` 记录 10 个已观测 `(b4,b5l)` 组合及其 `low` 允许值集合
（`reg` 在全部观测中恒为 0）。共 52 个 `(b4,b5l,low)` 字段模式；`low` 不是任意 32-bit 值：

| `(b4,b5l)` | 观测数 | `low` 取值集合 | `reg` | 语料中的定位（摘要） |
|---|---:|---|---:|---|
| `(0,3)` | 4,405 | `{0}` | 0 | 常在 `d4c/06` 前/后成对出现（`b4=0` 档） |
| `(0,8)` | 108 | `{0}` | 0 | `d60/00 b5l=8` 配对出现 |
| `(0,15)` | 22 | `{0}` | 0 | 位于 `d60/01 b5l=4` 前 |
| `(1,1)` | 21,070 | `{0,1,2,3,8,9,10,11,12,13,14,15}` | 0 | 含 **唯一 verified 形式** `low=0`（20,997）；其余 73 个 low 为 known_unverified |
| `(1,4)` | 13,638 | `{0} ∪ {0x1000·k, k=1..15} ∪ {0x11000}`（17 值） | 0 | 多与 vmem 类指令相邻 |
| `(1,5)` | 8 | `{0}` | 0 | 见 2 个 ELF |
| `(1,7)` | 8,452 | `{0}` | 0 | 大多紧接 `d4c/06`（4,740）或 `d60/02 b5l=3` |
| `(1,15)` | 532 | `{0}` | 0 | 同 23 个 ELF（`d44/04` 邻域） |
| `(2,1)` | 16,812 | `0..15`（16 值） | 0 | 数量最大的屏障形式 |
| `(2,3)` | 8,935 | `{0}` | 0 | 常与 `d60/01 b5l=7` 成对 |

完整 `low` 列表、前后指令 top-N 见 `artifacts/xmnpu/isa_ctrl/corpus_ctrl_sync.json`。

**风险分类**（不泛化放行；全部非 verified 变体在 guard 中都是 policy，基线 SHA waiver 才降级）：

- **已验证（低）**：仅 `(b4=0x01, b5l=0x01, low=0)`；20,997 次。
- **高频但未知作用域（中高）**：`(0x02,0x01)`（16,812）、`(0x01,0x04)`（13,638）、
  `(0x01,0x07)`（8,452）、`(0x02,0x03)`（8,935）、`(0x00,0x03)`（4,405）——
  出现次数多不等于语义已验，禁止在 P2 后端把它们当 verified 复用。
- **低频/不常见组合（高）**：`(0x00,0x08)`（108）、`(0x00,0x0f)`（22）、`(0x01,0x05)`（8）、
  `(0x01,0x0f)`（532）、以及 `(0x01,0x01)` 中 `low≠0` 的 73 次（low 值属于 flags 还是地址未知）。
- **未观测（拒绝）**：不在 10 组合/52 字段模式内，或 `reg≠0`，或 `low` 不在对应集合 →
  `ISA_SYNC_UNKNOWN_VARIANT`（新 ELF 不通过主防线；不得靠改表放行）。

**verified 定义**仍是窄口径：仅 `(op=0xd60, b4=0x01, reg=0, low=0, b5l=0x01)`（20,997 次）。
其余 52,985 次均被 guard 报 `ISA_SYNC_UNVERIFIED`（policy，基线 SHA waiver 可降级；新 ELF 需复核）；
未观测字段组合报 `ISA_SYNC_UNKNOWN_VARIANT`（policy），未知字段与 verified 冲突时报
`ISA_SYNC_UNKNOWN_VARIANT` / `unknown_fields` 分类（`classify_sync_word`）。

### 3.2 仍未决的问题（P2）

- `b4=0/1/2` 各自的内存/Cache/Global scope 与执行顺序语义未知
  （`notes/xmnpu-isa-vmem-alu.md` 的 d60 表与 §4 已明确“仅 `(01, reg=0, low=0, b5l=01)` 已验证”）。
  因此 guard **不会**因某形式在语料中很常见就自动升级为 verified；新 ELF 即便只使用已观测变体，
  仍需走 `notes/xmnpu-guard.md` §9.5 的逐 SHA 实测证据流程。
- `b5l=3/4/7/15` 等高位字段的作用域、是否带地址/掩码（`low` 非零）仍未验证；
  任何把 `low` 解读为地址/掩码的优化后端规则不得直接写入 P2。
- `d44/04`、`d4c/06` 的真实语义（可能是 cache/描述符/同步/分支延迟相关标记）未决；
  guard 仅做语料邻域校验并在 CFG 中保守 fallthrough。

## 4. guard 规则落地与分级

- `classify_control_word(word)`：校验三种分支的字段形状 `form_ok`（`reg` 集合、`b5l=0xf`、
  `low[31:20]==0`）并计算 `imm=signed20(low[19:0])`；不合法（如低位高位非符号扩展位）→
  `ISA_CTRL_FORM_UNEXPECTED` policy ERROR。分支目标 = `idx + imm`（无 delay slot）。
- `classify_sync_word(word)`：返回 `variant_known/fields_ok/verified/status`
  （`verified` / `known_unverified` / `unknown_fields` / `unknown_variant`）；只有 verified 静默，
  其余分别落 `ISA_SYNC_UNVERIFIED` / `ISA_SYNC_UNKNOWN_VARIANT`（均为 policy，基线 waiver 下 WARN，
  新 ELF 需复核）。
- CFG 加固（hard，不可豁免）：不可达代码中的分支越界 → `CFG_BRANCH_OOB`；不可达自环 →
  `CFG_SELF_LOOP`；不可达条件分支落出文本 → `CFG_FALLOFF`；可达路径原有
  `CFG_BRANCH_OOB`/`CFG_SELF_LOOP`/`CFG_FALLOFF`/`CFG_UNREACHABLE` 保留。
  （`_check_kernel_isa_and_cfg` 中 3 段 CFG 检查；新 hard 项已加入 `NONWAIVABLE_CODES`。）
- 基线产物 254 个有效 ELF 在 waiver 模式下全部 `ok=True`，没有新增 hard/未知 code 误报；
  `test_xmnpu_guard.py` 62/62 PASS，`test_xmnpu_preflight.py` 17/17 PASS。

## 5. 主机侧额外约束（与 `host_constraints` 配合）

控制/同步规则之外，`tools/xmnpu_guard.py` 新增 `host_constraints(path)` 做**不依赖设备**的
loader/IB 静态约束：`.k_text.*` 运行偏移 128B 对齐（`notes/xmnpu-loader.md` 的 `Load` 规则，
不齐 rc=8）、IB 文本大小上限 `0x800000`、block/launch 维度范围（1..4095 block；product 与
warps 取整告警）、sreg/vreg×warps 资源配额（PU1 4096/1024 为 WARN，通用 8192/2048 为 ERROR）。
完整命令、字段和豁免语义见 `notes/xmnpu-guard.md` §9.13。该 API 的结论不是 ISA policy waiver，
不改变 `validate_elf`/`validate_plan` 的既有摘要白名单语义。

ABI 策略本 task **未放宽**：`.k_abi` 位域（w0 高位必须为 0、control 必须在 `KNOWN_ABI_CONTROL`、
mode=0x18 only）、`.k_info` grid/cache 集合、`.k_arg` dtype/mode/inline slot 对齐/重叠检查
保持既有规则；仅对控制/同步及 host 布局/配额增加了上述检查。新 ELF 仍走精确 SHA 复核
（`notes/xmnpu-guard.md` §9.5）。

## 6. 复现与已知限制

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python
$PY tools/test_xmnpu_guard.py
$PY tools/test_xmnpu_preflight.py
$PY tools/xmnpu_guard.py host artifacts --summary
# 机器可读语料：artifacts/xmnpu/isa_ctrl/corpus_ctrl_sync.json
$PY - <<'PY'
import sys, json
sys.path.insert(0, "tools")
import xmnpu_guard as G
d = json.load(open("artifacts/xmnpu/isa_ctrl/corpus_ctrl_sync.json"))
print(d["scope"], d["status_counts"])
PY
```

限制：

1. 语料扫描包含临时/旧测试 ELF，数字随新增 ELF 变化；JSON 记录生成时快照。
2. `low`/上下文的“完整覆盖”只针对当前 artifacts，不证明不存在其他合法字段组合。
3. `d44/04` 与 `d4c/06` 的语义、同步作用域仍是未验证项（G-03/G-04）；
   不得以“语料里常见”为由绕过 §9.5 的精确 SHA 复核。
4. 该分析不替代真机最小用例；任何新控制/同步模式上设备前仍需 lead 许可、持锁与超时。

## 7. 待 lead 批准的最小真机探针设计（本 task 不执行）

> 以下仅为设计；**未触设备**。上机前须 lead 明确批准、按 `AGENTS.md` §2 串行持锁、带 `timeout`、
> 使用 `/data/local/tmp/fsr4_npu` 范围；任何失败/超时立即停并离线分析。

1. **PC 基址 + 无 delay slot + 条件方向**（若需官方确认 G-01）：
   - 构造单 kernel（仅 8–16 word），在入口用 `d54/02` 越过一条写哨兵值的 store，末尾 EXIT；
     若不死机且输出中哨兵未写（被跳过），支持“目标相对当前指令”；在跳转后放 EXIT 的版本
     验证 `d54/02 → EXIT` 不执行槽指令。
   - 条件分支探针：同一 kernel 用 `d44/02`（reg=0xf7，分别取 low 位移 0/2）与 `d4c/02`（reg 三个值），
     通过传入不同输入/累加器状态翻转条件，观察是否走 fallthrough；用于确认条件寄存器/谓词来源。
   - 前提：先让新 ELF 过 `validate_elf`（若含未验证 policy 形式，按 §9.5 逐 SHA 复核后要求
     允许 waiver 模式 0 未豁免 ERROR；不能靠旧 SHA 豁免新文件）与 `interpret`；
     单次、最小输出 buffer、串行持锁。
2. **d60 作用域**（G-04）：为每个 `(b4,b5l)` 变体准备成对 probe：store→sync→load 相同/不同
   buffer、不同 warp/block 共享场景，验证顺序/可见性；先只测与 stock 相同用途的
   `(1,1)` 对照，再申请 `(0,3)/(1,7)/(2,1)` 等新增语义探针。
3. **d44/04、d4c/06**（G-03）：构造包含/去除标记的最小 kernel 对比输出与周期，仅允许既有邻域
   形式；非精确形式不得上机。若新形式需验证，先列入 gaps 表并单独审批。
