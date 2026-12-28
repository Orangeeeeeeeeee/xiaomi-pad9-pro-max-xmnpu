# xmnpu P2 AB2b — 三描述符 B 8 行 TMA box 可行性 blocker（2026-12-24）

- 状态：**BLOCKED（blocker 交付；未生成候选 ELF/plan/工具/测试/artifacts）**。
- 执行：kc-elem；Team `task-10`（rev 2，owner kc-elem）；Timeline `tree=tree-c43a0226bbe946e6` / `task=ab2b-offline`。
- 上游：`notes/xmnpu-p2-gemm-ab2.md`（AB2a）、`notes/xmnpu-p2-gemm-ab1b.md`（A/C 8 行、2 描述符）、`notes/xmnpu-p2-gemm-static.md`。
- 写范围：仅新增本文件。未修改 guard、现有工具/笔记/artifacts；未触 adb/设备；未 commit。

## 0. 结论（先读）

按 Team task-10 的约定：**“若无法从已解码/可审计字段推出 B box8 setup，不得猜 TMA 配置，先交付 blocker 说明与证据，不要生成可上机 ELF。”**

本轮判定：

1. 仓库中已审计的 3 描述符 A/B/C 配置全部是 `P3[1] = 1`（box 一行）；3 描述符下没有任何 box rows=8 的实例，也没有任何 `tma:b` + box8 的 plan/ELF。
2. 8 行 TMA box 的已验证实例只有 2 描述符 A/C：stock unary、AB1a、AB1b、S1i。它们的 `f00`/`f10` 为 `0x1700c`/`0x100c`；3 描述符 box1 的对照值则是 A=`0x1b010`、B=`0x10`、C `f10=0x1006`。`f00`/`f10` 是未完整解码的 17–18 bit CFG 字段，A/B 在同为 box1 时已不相同，A/C 又随 box 行数变化；**B 的 box8 值从未出现，无法从已有数据点推出**。
3. 3 描述符 DemoAdd/AB2a 的 A 与 B setup 块本身也不对称（A 22 词、B 15 词），stock 的 8 行 setup 属于 2 描述符 A/C ABI；没有可审计的规则把 stock A 8 行 setup 换算成 3 描述符 B box8。连 16 KiB B 的目标窗口/基址与 C 窗口边界也没有 3 描述符 box8 设备证据。

因此本轮**不构造 B box8 setup、不生成 AB2b 候选**。这是“缺少可审计证据”的 blocker，不是断言 dispatch=1 的 3 描述符 B box8 在硬件上一定不可能；需要字段解码或已验证参考 ELF 后另立任务验证。

是否建议上机：**否**。不应登记任何 AB2b SHA，也不应开真机窗口。

> **2026-12-24 后续复核（lead）**：`notes/xmnpu-p2-tma-cfg-decode.md` 对 3 描述符
> plan 引用的 (ELF,kernel) 去重 996 个（992 个可定位）；这些核的 `f00/f10` 固定为
> A `0x1b010`、B `0x10`、C `0x1006`，且所有 3 描述符节点 `P3[1]=1`，无 B box8
> 样本。`f00/f10` 低字段语义仍不可推导；另发现 gather store box 行 1→128 时
> `f10` 不变（`0x1a00e`，K=63/64 真机 PASS），进一步削弱“行数强相关”的旧解释。
> 因此 blocker **维持**。上文“A/C 随 box 行数变化”的说法混合了 2/3 描述符差异，
> 不能单独归因于行数。报告建议的最小后续（尚未另立/执行）是 M=1,K=8,N=512 f32、
> 3 描述符 A/C box1、B box8、dispatch=1 的独立探针，保留 DemoAdd ABI 与已知
> `f00/f10` 值、显式几何、先 guard/lead 审查再唯一单窗；若 PASS 才重评 blocker。
> 证据与缺口见该笔记及 `notes/xmnpu-p2-gemm-next.md` 的 2026-12-24 补记。

## 1. 任务语义与判定口径

Team task-10 的目标：M=1,K=8,N=512 f32，3 描述符 A/B/C；A/C 保持 box1（tensor 可 8 行），B 用 8 行 box（8×512 f32），在单 block 内静态展开 k=0..7；A 标量 4B/T=9，顺序 f32 累加（无 FMA、两次舍入）。必须基于 AB2a（DemoAdd 3 描述符 ABI slots 0/2/4 + u32 6/7/8）与 stock unary 的 8 行 `f00`/`f10` 证据推导。

目标输入/输出契约（未实施，仅记录 blocker 所针对的规格）：父输入 32768 B = `A_tensor(8×512, row0 前 8 f32 = A[0,k]) || B_tensor(8×512, row k = B[k,:])`；CPU 参考为 `acc=+0.0f`，按 k=0..7 顺序 `prod=rn(A[k]*B[k,i])`、`acc=rn(acc+prod)`；C 输出 16384 B，仅 row0（前 2048 B）有效，rows1..7 必须明确为未定义。plan 应为 A/B/C 三描述符、`dispatch=1`、`block=512`、`shared=0x20000`，并保留 DemoAdd 模板前缀（含 word8 load-config 与 d44@12/75）及已证 suffix/同步顺序。

本任务明确限制：

- 无法从可审计/已解码字段推出 B box8 setup 时，先交 blocker，不猜 TMA，不生成可上机 ELF。
- 不扩展 M=8、不探索 3 描述符 8 行 `C_SETUP`。
- 写范围仅 `tools/xmnpu_p2_gemm_ab2b.py`、`tools/test_xmnpu_p2_gemm_ab2b.py`、`notes/xmnpu-p2-gemm-ab2b.md`、`artifacts/xmnpu/p2gemm_static/ab2b/`；本任务实际只创建本笔记，其余路径未创建。
- 不改 guard/旧文件/旧 artifacts、不触 adb/设备、不 commit。

## 2. 证据一：三描述符 plan 全部是 box1

对 `artifacts/` 下全部 **195 个 `.xkg/.plan`** 文本做只读扫描（167 个含 TMA 参数）：共 **1,900,273** 个带 3 个 TMA 参数的 node（5,700,819 个 TMA 参数项）。所有 3-TMA node 的 **P3 box 行数（P3[1]）均为 1**；没有任何 3-TMA node 使用 box 行 >1。

代表实例：

| plan | 行 | 3 个 TMA 几何 | 说明 |
|---|---|---|---|
| `artifacts/xmnpu/p2gemm_static/ab2/gemm_ab2a_m8k1n512.xkg` | 9 | A/B/C 均 `512,1,1:512,8,1,1:512,1,1,1` | AB2a，box1/tensor8，dispatch=8 |
| `artifacts/xmnpu/onnx_demo/demo.plan` | 15–17 | 全 `512,1,1:512,1,1,1:512,1,1,1` | DemoAdd 三描述符，box1 |
| `artifacts/xmnpu/p2probes/pl1_row_param.xkg` | 15–18 | x/y=`256,1,1:256,1,1,1:256,1,1,1`；p=`2,1,1:2,1,1,1:2,1,1,1` | rowparam，box1，3 描述符 |

全扫描中带 `tma:b` 的 3-TMA node 只有 3 个：`demo.plan:16`、`demo.plan:17`、`gemm_ab2a_m8k1n512.xkg:9`，三者都是 box1。

（2-TMA node 中确有 box 行=8 的实例，即 stock unary/AB1b 的 A/C 几何；它们不是三描述符 B 的描述符配置。）

## 3. 证据二：`f00`/`f10` 角色与行数相关，B box8 值不存在

直接读取 ELF `.k_text` 词表（只读）：

| ELF / 配置 | 描述符语义 | box 行 | f00/f10 值与词索引 |
|---|---|---|---|
| `artifacts/xmnpu/p2gemm_static/ab1b/probe_ProbeGemmAb1bM8K7N512F32_6ee0522ecf.elf`（576 词，2 描述符） | A、C | 8 | `f00@29=0x1700c`；`f10@561=0x100c` |
| `artifacts/xmnpu/p2gemm_static/ab2/probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf`（128 词，3 描述符） | A | 1 | `f00@34=0x1b010` |
| 同上 | B | 1 | `f00@49=0x10` |
| 同上 | C | 1 | `f10@98=0x1006` |
| `artifacts/xmnpu/p2probes/row_param_affine_f32_w256.elf`（128 词，3 描述符） | A（宽 256） | 1 | `f00@34=0x1b010` |
| 同上 | B（宽 2） | 1 | `f00@49=0x10` |
| 同上 | C（宽 256） | 1 | `f10@106=0x1006` |
| DemoAdd 112 词模板（3 描述符；`notes/xmnpu-p2-gemm-static.md:294`） | A、B、C | 1 | A `f00=0x1b010`；B `f00=0x10`；C `f10=0x1006` |
| **B box8** | B | **8** | **无观测值、无 plan/ELF 实例** |

观察与结论：

- A 与 B 在**同为 box1** 时 `f00` 已经不同（`0x1b010` vs `0x10`）；A 与 C 的值又随 box 行数从 1 变到 8 而改变（`0x1b010→0x1700c`、`0x1006→0x100c`）。
- 宽度不改变 `f00/f10`（rowparam 的 A/C 宽 256、B 宽 2 与 512 宽使用相同角色值），但**行数改变 A/C**；不能据此假设 B 也有未观测的 8 行常量，更不能猜它。
- `notes/xmnpu-isa-draft.md:233` 明确记录 `f00/f10` 是 17–18 bit 打包值，具体字段未解；`notes/xmnpu-p2-gemm-static.md:291-296` 记录“与 box 几何强相关但未完全解码”。`notes/xmnpu-p2-gemm-next.md:81-84` 同样记录只有经验映射（A/C 8 行、A/B/C 1 行），无完整字段解码。

## 4. 证据三：B setup 块与窗口不能从 A/C 的 8 行 setup 推导

- 3 描述符 DemoAdd 模板（112 词，`tools/xmnpu_kernels_dense.py`）中：A setup 13..34（22 词，bind 14/15，`f00@34`）；B setup 35..49（15 词，bind 36/37，`f00@49`）；C setup 76..98（AB2a 布局，23 词，bind 76/77，`f10@98`；DemoAdd 原文为 73..95）。A 与 B 的配置块长度、cfg 内容、触发字都不同，并不是“把 box1 配置的某个位改成 8”就能得到。
- stock unary 的 8 行 setup 是 **2 描述符 A/C ABI**（`sreg=28/vreg=11`、2 个 TMA；`notes/xmnpu-p2-gemm-ab1b.md`、`gemm-static §17/§18`）。它使用 stock A_SETUP 25 词（9..33）和 C_SETUP 24 词（106..129）；没有 3 描述符 B role 的 setup 规则。
- `notes/xmnpu-p2-tmaloop.md:159-162` 与 `notes/xmnpu-p2-loopgen.md:365-374` 只说明每个描述符由 bind + cfg + `f00/f10` 触发组成，没有给出 `f00/f10`/cfg 的字段公式；`notes/xmnpu-p2-gemm-ab2.md:43` 也记录窗口/字段语义未完整解码。
- 3 描述符 box1 的已知窗口语义不能外推到 B box8：B box8 为 16 KiB，而 3 描述符已验证的只是单行 2 KiB box；3 描述符下 B 的目标窗口基址/大小，以及它与 C 窗口的关系，没有设备证据，也没有可审计 setup 证据。即使只复制 `f00` 而不调整 cfg/窗口，也不是可上机配置。

## 5. 为什么现有负例不能直接证明“不可能”

- `tools/xmnpu_kernels_tile.py:233-257` 的 `demo_add_args(..., box_rows=1)` 和 `notes/xmnpu-multiblock.md:16,64` 的 `P3[1] 必须=1` 针对的是 **dispatch=R 的多 block 分工**；`notes/xmnpu-p2-tmaloop-v3.md:98-99` 明确说明 `dispatch=1` 的多行 box 是另一情况。因此不能用多 block 负例证明 dispatch=1 B box8 不成立。
- `tools/xmnpu_guard.py:9248-9334` 的 TMA plan 解析只校验 fmt/gid、P2[3]、P3[3]、P3[2]、零维/溢出等结构字段；**不检查 P3[1] 行数，也不解码 f00/f10**。guard PASS 或 FAIL 都不能证明 B box8 setup 正确。`notes/xmnpu-p2-gemm-ab2.md` 也说明 guard 不能替代字段证据。
- 所以本报告不是“已证明 B box8 不可能”，而是**“仓库内没有可审计的 B box8 setup 推导；按 task-10 的规则不得猜，先 blocker”**。

## 6. 已排除的捷径（避免重复试错）

1. 直接把 B box1 setup（`f00=0x10`）配上 plan `P3=512,8,1,1`：无证据说明 B 的 `f00` 是否需要变；也不会改变 B 窗口 16 KiB 的目标/边界问题。禁止。
2. 把 stock A box8 的 `f00=0x1700c` 复制到 B slot，或换绑 A/B 槽复用 stock A_SETUP：A/B role 不同、2 描述符 vs 3 描述符 ABI/setup 长度不同，未审计。禁止。
3. 用 2 描述符 A/C box8 的 stock 模板当“B box8 已证”：那没有 B 描述符。禁止。
4. 先造一个 plan/ELF，再用 guard 或真机把它“试出来”：违反 task-10 的“不得猜 TMA、不要造不可上机 ELF”；不得登记/上机。
5. 扩 M=8 或做 3 描述符 8 行 C_SETUP：超出本任务，未做。
6. 使用 waiver / 改 guard / 侧路调低校验：未做且不允许。

## 7. 本轮产物与状态

- 新增文件：仅本文件 `notes/xmnpu-p2-gemm-ab2b.md`。
- 未生成：`tools/xmnpu_p2_gemm_ab2b.py`、`tools/test_xmnpu_p2_gemm_ab2b.py`、`artifacts/xmnpu/p2gemm_static/ab2b/`（空目录也未创建）、任何 ELF/plan/input/expected/meta/SHA256SUMS。
- 因此**没有 AB2b 候选 ELF/plan/expected 的 SHA256**；没有新测试，也没有 guard strict 预检可报（无 plan）。本轮未登记 guard、未加 waiver、未触 adb/设备、未 commit；未修改 AB2a/AB1b/S1/stock 等旧文件。
- 现有已审计基线仅作证据引用：AB2a `notes/xmnpu-p2-gemm-ab2.md` 状态为 guard §9.65、2026-12-24 08:27:28 单窗 PASS；AB1b `notes/xmnpu-p2-gemm-ab1b.md` 状态为 guard §9.64、2026-12-24 07:13:24 单窗 PASS。均非本轮新结果。

证据文件 SHA256（sha256sum，2026-12-24）：

| 文件 | SHA256 |
|---|---|
| `artifacts/xmnpu/p2gemm_static/ab1b/probe_ProbeGemmAb1bM8K7N512F32_6ee0522ecf.elf` | `6ee0522ecf93c92ab61fedfb5a4414cadc5d93f2c4ccf9dbeb51d5958f038115` |
| `artifacts/xmnpu/p2gemm_static/ab2/probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf` | `7cca64e1d8b31eedfc6fdec9320315866d7d905ffd7709cbc85ccb433ef4f395` |
| `artifacts/xmnpu/p2probes/row_param_affine_f32_w256.elf` | `c25b43fba28c74cd3257524aba5a2b985c1caa09b1a4bd54197408245e78cac9` |
| `artifacts/xmnpu/onnx_demo/demo.plan` | `fc009131a947f473f8db2d70415cda06ad563961c356127af54595eec2fa587f` |
| `artifacts/xmnpu/p2gemm_static/ab2/gemm_ab2a_m8k1n512.xkg` | `ac50c5c53aff34feed7c3c5f92c9560b72b9afae11b88ff889c349c3c87814ed` |
| `artifacts/xmnpu/p2probes/pl1_row_param.xkg` | `f853111947ca9d935269d43f34661306d947420d4463187e322aa488092c6f95` |

## 8. 解除 blocker 需要什么

优先级最高的是**获得 TMA setup 的字段语义或已验证参考**：

1. 解码 `f00`/`f10` 的 17–18 bit 字段语义，以及 B setup 的 cfg 块（bind + cfg + `f00`）如何编码 box rows；或
2. 提供仓库内权威、可审计的 3 描述符 B box8 参考 ELF/plan（必须能识别 B 描述符、slot 和 box rows，且不是待证明的候选本身）；并明确 3 描述符下 B 的 16 KiB 目标窗口与 C 窗口的布局。

拿到上述证据后，建议的最小验证顺序（另立任务，不在本轮）：

1. 先离线构造 3 描述符 B box8 的**最小搬运/无 ALU**控制（读回与已知输入逐字节核对），证明 setup/窗口/同步成立；仍不触设备。
2. 再恢复 M=1,K=8 的 `a00` B row + `a00 T=9` A 标量、8 次 MUL+ADD(+0)、顺序 f32 参考、C box1 store；A/C box1 与 C 8 行 tensor 复用 AB2a 已证几何。
3. C_SETUP 8 行/box8 与 full AB2（M=8 等）保持独立任务，不耦合进 AB2b。

另一种不进 B box8 的方向是继续采用 AB2a 的 3 描述符 box1+dispatch 证据，在**图级**用 8 个 K=1 输出做归约/累加；这会引入新的节点/数据流设计，需单独评审，不等同于 AB2b 的 B box8，也未在本轮实施。

## 9. 复现证据

### 9.1 3-TMA plan 扫描

`tools/mlvenv/bin/python`：

```python
import re, glob
from pathlib import Path

pat = re.compile(r'arg=tma:([^:\s]+):(\d+):(\d+):([^:\s]+):([^:\s]+):([^\s]+)')
files = sorted(set(glob.glob('artifacts/**/*.xkg', recursive=True) +
                     glob.glob('artifacts/**/*.plan', recursive=True)))
n3 = n3_args = 0
rows3 = set()
for path in files:
    for line in Path(path).read_text(errors='ignore').splitlines():
        ms = pat.findall(line)
        if len(ms) == 3:
            n3 += 1
            n3_args += 3
            for m in ms:
                rows3.add(int(m[5].split(',')[1]))
print(len(files), n3, n3_args, sorted(rows3))
```

输出：`195 1900273 5700819 [1]`。

### 9.2 f00/f10 词位置

使用 `tools/xmnpu_elf.py::MidaElf.load()` 读取 `.ktext` 的 64-bit 词，按 `(word>>48)` 过滤 `0xF000`/`0xF100`，再取对应位置；得到的值/位置见 §3。ELF 文件 SHA256 见 §7。

## 10. 限制与风险

- 本 blocker 结论基于现有离线语料；若后续出现新的 stock/workspace 3 描述符 B box8 参考，需要先复现本扫描并排除该新证据后再解除 blocker。
- 当前仓库有其它代理并行改动（`git status` 可见 guard/静态笔记等变更）；本轮未触碰这些文件，亦未用它们的未提交状态作为结论依据。本结论只依赖 §7 中列出的冻结编号文件和本笔记。

---

## 11. 设备证据追加（2026-12-28，beam-tma-evidence）

本轮在真机 `M367FC/yingtian`（adb `192.168.233.158:5555`，KernelSU root，boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`）做了受限只读设备调查，详细记录见 `notes/xmnpu-p2-tma-device-evidence.md`。

结果：
- 设备 vendor 库 `libxnumd.so` sha256 `135a5fe6...` 与 `/vendor/lib64` 相同；`MIBoxTmaLsArgsInit/Update` 与 `libxnnl.so` `xnnlSetTensorDescriptorBoxInfo` 仅是 TMA descriptor/box-info API，未提供 3-desc B box>1 的 `f00/f10/cfg/窗口` 语义。
- `/vendor/etc/npu/models/ainr/model_id_9/AINR_WIDE_BINNING_MODEL_1.bell` sha256 `1914eedc...` 与 host 样本一致；无 3-desc B box>1 证据。
- `/odm/etc/camera/aidrc_vela_{tele,ultra,wide}.bell` 为 OMDL，无 ELF magic，无 TMA 几何证据（tele/wide hash `b591b3f0...`，ultra `fefbc234...`）。
- `/data/local/tmp/npu/elfs` 65 个 ELF 为 stock NPU family，非 xmnpu DemoAdd 3-desc family。
- `/data/local/tmp/onnx_demo/demo.plan` 所有 3-desc TMA 几何仍为 box1。

结论：**AB2b blocker 维持**；未生成候选 ELF/plan，未登记 guard SHA，未触设备执行。下一步仍需 `f00/f10` 字段语义或可审计 3-desc B box>1 参考 ELF/plan。
