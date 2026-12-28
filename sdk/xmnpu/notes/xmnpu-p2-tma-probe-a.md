# xmnpu P2-TMA-Probe-A：候选 A（B box rows=2，单 block dispatch=1）离线准备与单窗执行

- 日期：2026-12-28
- 状态：**离线/主机准备完成；获用户（经 lead）授权后已完成唯一一次真机单窗执行并 PASS（2026-12-28 20:21:52），无重试、无第二窗**
- 分支/worktree：`ds/p2-tma-probe-a` / `.worktrees/ds_tma_probe_a`（基线 `7eac730`）
- 任务：Timeline tree `tree-73f5a29c8ac27b1c` / `p2-tma-probe-a`

## 0. 结论摘要

候选 A 最终方案：

- **kernel/ELF**：逐字节复用已上机验证的 AB2a 3 描述符 ELF
  `probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf`
  （sha256 `7cca64e1d8b31eedfc6fdec9320315866d7d905ffd7709cbc85ccb433ef4f395`，
  128 words，kernel `ProbeGemmAb2aM8K1N512F32`），**不新编 kernel/ELF**；
  其语义为 **multiply**（`MUL` + `ADD`，无 FMA），不是 stock DemoAdd 的 A+B。
- **plan**：相对 AB2a 只改两处：
  1. B TMA 描述符由
     `512,1,1:512,8,1,1:512,1,1,1`
     改为
     `512,2,1:512,2,1,1:512,2,1,1`；
  2. launch 由 `dispatch=8` 改为 `dispatch=1`。
  A/C 的 TMA 几何、父/子缓冲区、3 个 `u32:0` 参数、`block=512`、`shared=0x20000`、
  `traversal=0`、触发词/窗口词全部不变。
- **CPU oracle**：
  `C[0,i] = rn(+0.0f + rn(A[0,0] * B[0,i]))`，`A[0,0]=1.0`，
  只比较 C row0（2048 B）。
- **新 plan SHA256**：
  `7b4dcc324e657aa61a760b04afe61375c4d9b7c3e5f77ba6b0ce3c481fbe5c53`。
- **guard**：已在 `tools/xmnpu_guard.py` 以最小增量登记新的 exact-plan 合同
  `tma_probe_a_b2_f32_plan`（新 plan SHA + 8 个 non-waivable
  `PLAN_TMA_PROBE_A_*` 错误码）；不改任何旧 AB2a/GEMM 合同、阈值、waiver、SHA 集，
  不新增 waiver。`xmnpu_guard.py plan` 严格校验 PASS（`errors=0 waived=11`，
  11 条为 AB2a ELF 原有已评审豁免）。
- **真机单窗结果**：PASS。`result.json`: adb_rc=0 / runner rc=0 / elapsed
  0.12 s、`out[0:2048]` 与 expected 逐字节一致（sha256 `7dcc5f80…`）、
  `output_size_ok=true`、`match=true`、attempts=1、retry=false、boot_id 前后不变、
  uid=0、cleanup ok。证据在 `artifacts/xmnpu/p2gemm_static/evidence_tma_probe_a_20261228_202152/`
  （gitignored），详见 §9。

## 1. 设计稿不一致的裁决

### 1.1 kernel 与 oracle（add vs multiply）

设计稿 §3.1 同时出现两种口径：一处说“kernel 逐字复用 `DEMO_ADD_STOCK_WORDS`
（DemoAdd 逐元素 A+B）”，另一处 oracle 写 `0+rn(A*B)` 并提及 AB2a 的 T=9/MUL/ADD。
核对真实源码后选定唯一方案：

**采用 AB2a 已验证 ELF（multiply 语义），oracle 为
`C[0,i] = rn(+0.0f + rn(A[0,0] * B[0,i]))`。**

理由：

1. 设计稿 oracle 和候选 A 的探针目标（验证 `B box rows=2` 与 `dispatch=1`）
   都建立在 AB2a kernel 语义上；stock DemoAdd 的 f00/f10/window 虽同为 3 描述符
   模板，但 kernel body 是加法，若逐字复用 stock ELF，oracle 必须是 A+B，
   与设计稿 multiply 公式矛盾，也会改变本次要验证的变量。
2. AB2a ELF 是**已上机验证、已登记 exact SHA**的现成二进制；复用它可以做到
   “不改 f00/f10/cfg/窗口词、不新编 kernel”，并且 guard 可按 exact ELF SHA
   做 fail-closed 校验（stock `DemoAddKernel` ELF 被大量 plan 共用，无法仅凭
   ELF SHA 把候选 A 的 plan 单独钉死）。
3. AB2a ELF 正文（`MUL v2=v2*v3`、`ADD v1=v1+v2`、T=9 标量 A 加载、T=2 向量 B
   加载、a20 T=0 存储）在源码/测试中有逐字 word 绑定；本次生成器再次校验 128 word
   与关键 word 逐一相等。
4. `f00/f10/window` 等控制/加载配置词在 AB2a ELF 中与 stock 模板一致，已由
   `PROBE_A_KEY_WORDS` 与 `check_probe_a_words` 逐词固定；本次不改这些词。

因此本方案中 kernel、oracle、测试、guard 四处语义一致，不存在
“kernel 是 A+B 而 expected 是 MUL”的矛盾。**没有生成 stock DemoAdd 的 A+B
expected。**

### 1.2 plan 字段改动（设计稿表述不一致）

设计稿有的地方写“只改 B p3[1]=2”，有的地方写“p1/p2 行数字段同步为 2”。
按 `xmnpu_p2_gemm_ab2.py` 的 plan 语法、`xmnpu_kgraph_run.cpp` 的 TMA 解析/构建、
guard 的 TMA 检查和实际语料核对：

- 3 描述符 TMA 的 `arg=tma:<name>:<fmt>:<gid>:<p1>:<p2>:<p3>` 三段分别是
  加载/存储的 box、tensor 行与步进相关字段。B 要承载
  `512 × 2 × 4 = 0x1000` 字节（两行 f32），并使 B 窗口 `[0x2000,0x3000)` 严格小于
  C 窗口起始 `0x4000`，因此 B 的 **p1/p2/p3 行数必须同步为 2**：
  - `p1 = 512,2,1`
  - `p2 = 512,2,1,1`
  - `p3 = 512,2,1,1`
- 只改 `p3[1]=2` 而 p1/p2 仍为 1 会形成几何自相矛盾，不能表达“B 加载两行”，
  且无法让 guard 的 B box 字节数与窗口断言通过。
- A 保持 `512,1,1:512,8,1,1:512,1,1,1`（tensor 8 行、box 1 行），C 保持
  `512,1,1:512,8,1,1:512,1,1,1`。A/C 的 box 行数仍为 1，tensor 行数仍为 8；
  本次未把 A/C 改成设计稿表格里曾出现的 `512,1,1:512,1,1,1:...`，
  因为那会额外改变已验证 AB2a 的 A/C tensor 几何且无实验依据。

**改动前/后精确字符串（只列变化项）：**

B TMA：

```
# 改动前（AB2a）
arg=tma:b:3:1:512,1,1:512,8,1,1:512,1,1,1
# 改动后（候选 A）
arg=tma:b:3:1:512,2,1:512,2,1,1:512,2,1,1
```

launch：

```
# 改动前（AB2a）
block=512 dispatch=8 traversal=0 shared=0x20000
# 改动后（候选 A）
block=512 dispatch=1 traversal=0 shared=0x20000
```

未改动的 node/plan 骨架（AB2a → 候选 A 相同）：

```
buf ab 32768 zero
subbuf a ab 0 16384
subbuf b ab 16384 16384
buf c 16384 zero
node n0 probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf ProbeGemmAb2aM8K1N512F32 \
  arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1 \
  arg=tma:b:3:1:<B 几何，见上> \
  arg=tma:c:3:2:512,1,1:512,8,1,1:512,1,1,1 \
  arg=u32:0 arg=u32:0 arg=u32:0 \
  block=512 dispatch=1 traversal=0 shared=0x20000
```

（实际 `.xkg` 为单行 node；上面的 `\` 仅为本笔记排版换行。）

### 1.3 与已有 AB2a 的具体差异

| 项目 | AB2a（已有） | 候选 A（本次） | 说明 |
|---|---|---|---|
| kernel / ELF | `ProbeGemmAb2aM8K1N512F32` / `7cca64e1…` | 相同，逐字节复用 | 不新编、不改 f00/f10/窗口 |
| A TMA | `512,1,1:512,8,1,1:512,1,1,1` | 相同 | box1、tensor rows 8 |
| B TMA | `512,1,1:512,8,1,1:512,1,1,1` | `512,2,1:512,2,1,1:512,2,1,1` | **新组合**：box rows=2、tensor rows=2 |
| C TMA | `512,1,1:512,8,1,1:512,1,1,1` | 相同 | box1、tensor rows 8 |
| dispatch | 8 | **1** | 新组合；只跑 block 0 |
| block | 512 | 512 | 相同 |
| shared | 0x20000 | 0x20000 | 相同 |
| traversal | 0 | 0 | 相同 |
| 参数 | 3 TMA + 3 `u32:0` | 相同 | 相同 |
| 缓冲区 | `ab 32768`（A 0..16384，B 16384..32768），`c 16384` | 相同 | 相同 |
| 比较范围 | 8 行 C，16384 B | C row0，2048 B | 候选 A 只验证 block 0 的 row0 |

即：**沿用**已验证 AB2a 的 kernel/ELF、ABI（3 TMA + 3 u32）、A/C 几何、
缓冲区布局、f00/f10/window/d44/调度词；**本次新组合**仅为
（B TMA p1/p2/p3 行数=2、dispatch=1）。`dispatch=8 → 1` 是相对 AB2a 的
行为变化，不能从 AB2a 的 8 行通过结果直接外推。

## 2. 几何、字节与窗口

单位：字节；f32 元素 4 B。

```
全局/父缓冲区 ab（32768 B）：
  [0x0000, 0x4000)  A subbuf   (512 * 8 * 4 = 16384 B；tensor rows=8，box rows=1)
  [0x4000, 0x8000)  B subbuf   (512 * 8 * 4 = 16384 B；本次只声明/加载前 2 行)
全局缓冲区 c（16384 B）：
  [0x0000, 0x4000)  C         (512 * 8 * 4 = 16384 B；只比较 row0)

TMA 共享内存窗口（模板中的 window 常量保持不变）：
  A: 窗口起点 0x0000，box 0x800  → [0x0000, 0x0800)
  B: 窗口起点 0x2000，box 0x1000 → [0x2000, 0x3000)   # 512*2*4 = 0x1000
  C: 窗口起点 0x4000，box 0x800  → [0x4000, 0x4800)
约束：B 窗口结束 0x3000 < C 窗口起点 0x4000；B box 0x1000 字节。
```

断言（生成器、测试、guard 三方均检查）：

- `B box bytes = 512 * 2 * 4 = 0x1000`
- `B_window_end = 0x2000 + 0x1000 = 0x3000 < C_window_start = 0x4000`
- `A/C` 的 box rows=1、tensor rows=8；B 的 box rows=2、tensor rows=2
- `dispatch=1`、`block=512`、`shared=0x20000`、`traversal=0`
- 输入 32768 B；expected/compare 2048 B；C 有效输出声明 2048 B（其余 C 未定义）

## 3. Kernel / ELF 绑定

- 名称：`probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf`
- 来源：`tools/xmnpu_p2_gemm_ab2.py::build_ab2_elf()`（已上机验证的 AB2a 工件，
  逐字节复用；生成器输出 ELF 副本到 gitignored 产物目录，不提交二进制）
- sha256：`7cca64e1d8b31eedfc6fdec9320315866d7d905ffd7709cbc85ccb433ef4f395`
- 128 words；关键未变 word 校验（`PROBE_A_KEY_WORDS` / `check_probe_a_words`）：
  - `word[34] = 0xF00000000001B010`（A f00）
  - `word[49] = 0xF000000000000010`（B f00）
  - `word[48] = 0xD2000F0100002000`（B window 0x2000）
  - `word[97] = 0xD2001F0100004000`（C window 0x4000）
  - `word[98] = 0xF100000000001006`（C f10）
  - `word[12] = 0xD44F7F0200000026`、`word[75] = 0xD44F7F0200000018`
  - `word[54] = word[71] = 0xD4C00F0600000000`（D4C/06 marker）
  - `word[58] = 0xA000300004109000`（T=9 A 标量）、
    `word[61] = 0xA000200004102000`（T=2 B 向量）
  - `word[64] = 0x60202F0000003102`（MUL）、
    `word[65] = 0x60201F0100002101`（ADD）、
    `word[68] = 0xA200100004100000`（a20 T=0 store）
  - `word[8] = 0x60209F2000002101`（DemoAdd load config；不是字面 d44）
  - `word[100] = 0xD400000100000000`（exit）
- 生成器拒绝：长度 ≠128、任一词不一致、`d44@12/75` 变体、word 54/71 变体、
  `word[12]` 改成 `0xD4C00F0200000000`（D4C/02 回边）、ELF SHA 不等于
  `7cca64e1…`。测试另验证逐词改动的 ELF 会触发 guard 的
  `PLAN_TMA_PROBE_A_ELF_SHA` 硬错误。

## 4. 输入与 CPU oracle

- 输入种子：`20261230`（与 AB2a 相同；`AB2.AB2_INPUT_SEED`）
- 输入 32768 B = A 区 16384 B + B 区 16384 B：
  - A 区与 AB2a 输入 A 区逐字节相同：`A[0,0]=1.0`，A row0 其余元素为 `+0.0`；
    其余 A 行保留 AB2a 的边缘值，但 A box rows=1，只加载/使用 row0。
  - B row0 与 AB2a B row0 逐字节相同（固定种子标准正态，含边缘 lane：
    `-0.0, 2.0, 1e-10, -1e-10, 1e-20`，lane511=`1e20`）。
  - B row1 = `-2.0 * B row0`（f32 结果）；B rows 2..7 为 `+0`。
- oracle（block 0 / C row0）：

```
for i in 0..511:
    prod_i = rn_f32(A[0,0] * B[0,i])     # 单独 f32 舍入，无 FMA
    C[0,i] = rn_f32(+0.0f + prod_i)
expected = C[0,i] 的 512 个 f32 = 2048 B
```

- 语义要点：
  - `A[0,0]=1.0`，所以期望值基本等于 B row0；但 `+0.0 + (-0.0) = +0.0`，
    负零 lane 被归一化为 `+0.0`（这与 stock A+B 的 `1.0 + (-0.0)=1.0` 不同）。
  - B lane 为 `2.0` 时输出 `2.0`，不是 `1.0 + 2.0 = 3.0`；测试显式断言
    “不是 A+B”。
  - lane511 的 `1e20` 保持为 f32 `1e20`；`1e-20` 保持。
  - B row1 虽由 box-2 TMA 加载到共享内存 `0x2000 + 0x800 = 0x2800` 起，
    但 AB2a kernel 在 block 0 不读取它；测试验证改 B row1 不改变输出。
    **B row1 的映射/内容正确性本次不验证**，这是已知覆盖空白。
- 测试中的独立 CPU 参考不调用生成器 oracle：测试用 `struct`/逐 lane
  `struct.pack("<f")` 重新计算 f32 乘加；并另用 numpy 构造输入做逐字节核对。

## 5. 生成产物、确定性重放与 SHA256

默认输出目录（gitignored，不提交）：

`artifacts/xmnpu/p2gemm_static/tma_probe_a/`

（本次测试使用 worktree 内 `.tmp_probe_a/` 等临时目录，提交前已清理；
未在 worktree 留下默认 artifacts 目录。）

产物文件（6 个）：

| 文件 | 大小 | sha256 |
|---|---|---|
| `probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf` | 2672 B | `7cca64e1d8b31eedfc6fdec9320315866d7d905ffd7709cbc85ccb433ef4f395` |
| `tma_probe_a_b2_f32.xkg` | 997 B | `7b4dcc324e657aa61a760b04afe61375c4d9b7c3e5f77ba6b0ce3c481fbe5c53` |
| `tma_probe_a_b2_f32.input.bin` | 32768 B | `f01b6e9e9ec580360cbe188bcb22db3fe4d4de9af5dd227387eb747f2c1c75e5` |
| `tma_probe_a_b2_f32.expected.bin` | 2048 B | `7dcc5f80ef94abfd9e20a92be101aca0b2babfc7b9f97b8f0ae469026e856265` |
| `meta.json` | 18068 B | 见 `SHA256SUMS` |
| `SHA256SUMS` | — | 列出上述 5 个 payload 的 SHA256 |

CLI：

```bash
PY="/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python"
# 离线生成（默认目录，或 --out-dir 指定）
"$PY" tools/xmnpu_p2_tma_probe_a.py --emit [--out-dir DIR]
# 离线核对：产物字节 + 合同/meta + guard 严格 plan 检查
"$PY" tools/xmnpu_p2_tma_probe_a.py --check [--out-dir DIR]
```

- `--check` 默认不触设备；任何一项不一致返回非 0。
- `--check` 会读取 `meta.json`、校验 `SHA256SUMS`、逐字节重放生成、并运行
  `xmnpu_guard.py plan --summary --elf-root <dir> <plan>`；要求严格 PASS
  （`errors=0`）才算通过。
- 工具故意**没有** `--skip-guard` / 豁免绕过参数；测试验证传入
  `--skip-guard` 会以非 0 退出。
- 两次独立 `--emit`（不同临时目录）逐字节一致；`meta.json` 包含 ELF/plan/
  input/expected SHA256、精确 plan 参数、几何/字节断言、kernel 来源与
  word 一致性校验记录、`device_verified=false`。

## 6. Guard / 静态合同

### 6.1 新增内容（最小增量）

文件 `tools/xmnpu_guard.py`（未改旧 AB2a 合同/阈值/waiver/SHA 集）：

- 常量（约 line 7747 起）：`TMA_PROBE_A_CONTRACT = "tma_probe_a_b2_f32_plan"`、
  `TMA_PROBE_A_PLAN_SHA256 = 7b4dcc32…`、复用 `AB2A_ELF_SHA256` /
  `AB2A_ELF_TOKEN` / `AB2A_KERNEL`、`TMA_PROBE_A_MARKER = "P2-TMA-Probe-A"`、
  `TMA_PROBE_A_B_BOX_ROWS=2`、`TMA_PROBE_A_B_BOX_BYTES=0x1000`、
  `TMA_PROBE_A_B_WINDOW_START=0x2000`、`TMA_PROBE_A_B_WINDOW_END=0x3000`、
  `TMA_PROBE_A_C_WINDOW_START=0x4000`、`TMA_PROBE_A_DISPATCH=1` 等。
- `NONWAIVABLE_CODES` 新增 8 个：
  `PLAN_TMA_PROBE_A_SHA`、`PLAN_TMA_PROBE_A_ELF_SHA`、
  `PLAN_TMA_PROBE_A_ARGS`、`PLAN_TMA_PROBE_A_TMA`、`PLAN_TMA_PROBE_A_U32`、
  `PLAN_TMA_PROBE_A_BUFFER`、`PLAN_TMA_PROBE_A_LAUNCH`、
  `PLAN_TMA_PROBE_A_LAYOUT`。
- plan 解析前检查：任何 plan 文本包含 marker `P2-TMA-Probe-A`
  且 SHA ≠ 新 plan SHA，直接报 `PLAN_TMA_PROBE_A_SHA` 硬错误。
- node 级检查 `_tma_probe_a_plan_node_check`（约 line 11132）：
  - 6 个参数（3 TMA + 3 个 `u32:0`）；TMA gid/name 为 a=0/b=1/c=2；
  - A/C = `512,1,1:512,8,1,1:512,1,1,1`；
  - B = `512,2,1:512,2,1,1:512,2,1,1`，box 字节 0x1000，窗口不重叠 C；
  - 缓冲区与 subbuf 大小/偏移；`block=512`、`dispatch=1`、`grid=1`、
    `traversal=0`、`shared=0x20000`；
  - 语义行必须严格等于已评审的 5 行布局（4 buffer/subbuf 行 + 1 node 行），
    node id `n0`、ELF token 固定。
- node 级 ELF binding（约 line 12203）：若 plan 是新 plan SHA 或含 marker，
  要求 kernel=`ProbeGemmAb2aM8K1N512F32`、ELF token 固定、解析出的 ELF
  sha256=`7cca64e1…`，否则 `PLAN_TMA_PROBE_A_ELF_SHA`；并把旧 AB2a 分支条件
  加上 `and not probe_a_marked`，避免新 plan 误走旧合同。
- **未改**：旧 `AB2A_CONTRACT`、`AB2A_PLAN_SHA256`、AB2a/AB1/A/B/S1i 等其他
  合同、阈值、waiver 集合、`BASELINE_*`/`DEVICE_FAILED_*`/`REVIEWED_*` SHA 集；
  未新增 waiver。AB2a 的 `TEMPLATE_ELF_CONTRACTS[7cca…]` 仍是
  `gemm_probe_ab2a_3desc_f32`。

### 6.2 严格校验结果

使用主仓 Python 与 worktree 代码验证：

- 新 plan 严格检查：
  `PASS (strict=True errors=0 warnings=0 infos=0 waived=11)`；
  11 条 waived 是 AB2a ELF 既有的 `ISA_CTRL_UNVERIFIED x2` +
  `ISA_SYNC_UNVERIFIED x9`，不是新增 waiver。
- `--no-waiver`：`FAIL errors=11`（同样 11 条旧 ELF 审查豁免被去掉），
  且没有任何 `PLAN_TMA_PROBE_A_*` 错误。
- 旧 AB2a plan（主仓/临时生成）仍严格 PASS（`errors=0 waived=11`）；
  把旧 AB2a plan 的 `dispatch=8` 改成 `1` 后仍失败（`PLAN_GEMM_AB2A_SHA`、
  `PLAN_GEMM_AB2A_LAUNCH`），说明旧合同未放宽。
- 设计稿 §4 原说本轮不改 guard；根据本次任务约定（“优先评估以最小增量登记
  candidate A exact-SHA/plan 合同”），已做上述最小增量登记，并补齐针对性测试。
  旧合同行为保持不变。

## 7. 测试命令与结果

环境：主仓 Python `/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python`。
`/vol1` 部分路径不可写，因此 `TMPDIR` 使用 worktree 内
`.tmp_probe_a`（已清理）；worktree 无主仓 `artifacts/` 时，对依赖主仓
artifact 的旧测试临时建立只读符号链接 `artifacts -> 主仓 artifacts`，跑完立即删除，
未修改主仓文件。

1. 新模块全套测试（17 项）：

```bash
cd .worktrees/ds_tma_probe_a
TMPDIR="$PWD/.tmp_probe_a" "$PY" -m unittest -v tools.test_xmnpu_p2_tma_probe_a
```

结果：`Ran 17 tests ... OK`。

覆盖：几何常量、精确 plan 字段、plan 负例（B p1/p2/p3、宽度、gid、A/C 行数、
dispatch/block/shared/traversal、u32、缓冲区/subbuf、extra buffer、node id、
ELF token、kernel 名、注释/换行）；输入布局与重放；独立 CPU 参考（struct/numpy，
不调用生成器 oracle）；A[0,0]/负零/MUL 语义/非 A+B；B row1 与 rows 2..7 不消费；
ELF 与 AB2a 逐字节相同、128 word 关键绑定、word 负例；产物重放逐字节一致、
meta/SHA256SUMS、篡改检测、CLI emit/check、无 `--skip-guard`；guard exact PASS、
无 waiver 失败、plan 变异矩阵、同名 ELF 逐 word 篡改、缺失 ELF、旧 AB2a 合同不变。

2. 新增的 guard 针对性测试（在 `tools/test_xmnpu_guard.py` 中）：

```bash
TMPDIR="$PWD/.tmp_probe_a" "$PY" -m unittest -v tools.test_xmnpu_guard.TestTmaProbeAPolicy
```

结果：`Ran 5 tests ... OK`。

3. 完整 guard 测试（含新增 5 项，214 项）：

```bash
ln -sfn "/vol1/1000/DeepSeek 工作区/小米Pad项目/artifacts" artifacts
TMPDIR="$PWD/.tmp_probe_a" "$PY" -m unittest tools.test_xmnpu_guard
rm -f artifacts
```

结果：`Ran 214 tests in 12.335s / OK`（无失败/错误）。

4. 旧 AB2a 全套测试：

```bash
ln -sfn "/vol1/1000/DeepSeek 工作区/小米Pad项目/artifacts" artifacts
TMPDIR="$PWD/.tmp_probe_a" "$PY" tools/test_xmnpu_p2_gemm_ab2.py
rm -f artifacts
```

结果：`AB2a TEST: passed=269 failed=0`。

5. 生成器手工离线 emit/check：

```bash
TMPDIR="$PWD/.tmp_probe_a" "$PY" tools/xmnpu_p2_tma_probe_a.py --emit --out-dir .tmp_probe_a/out1
TMPDIR="$PWD/.tmp_probe_a" "$PY" tools/xmnpu_p2_tma_probe_a.py --check --out-dir .tmp_probe_a/out1
```

结果：均 rc=0；输出包含
`ProbeA words=128 elf=probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf sha256=7cca64e1… plan_sha256=7b4dcc32… input_sha256=f01b6e9e… expected_sha256=7dcc5f80…`
`ProbeA CHECK: OK (artifacts/recipe)`、
`PASS (strict=True errors=0 warnings=0 infos=0 waived=11)`、
`ProbeA GUARD: PASS (strict precheck; contract=tma_probe_a_b2_f32_plan)`。

6. 单窗 runner 离线测试（12 项，mock adb，不触设备）与主机预检：

```bash
TMPDIR="$PWD/.tmp_probe_a" "$PY" -m unittest -v tools.test_xmnpu_p2_tma_probe_a_run
TMPDIR="$PWD/.tmp_probe_a" "$PY" tools/xmnpu_p2_tma_probe_a_run.py --check
```

结果：`Ran 12 tests ... OK`；`--check` 输出
`GUARD: == PLAN .../tma_probe_a_b2_f32.xkg : PASS (strict=True errors=0 warnings=0 infos=0 waived=11) ==`
与 `TMA PROBE-A RUN PRECHECK: PASS`。runner 与测试见提交 `a3cb557`。

## 8. 已知限制、风险与混杂因素

1. **新几何组合无先例**：已有 3-descriptor 语料中 `p3[1]` 全为 1；
   本次 B `p1/p2/p3` 行数=2 是新组合。f00/f10/window 控制词保持不变是按假设
   H_A（TMA 行数由 p1/p2/p3 描述符字段表达、无需改 f00/f10/window）设计；
   若硬件实际还依赖 f00/f10/窗口词编码行数，候选 A 可能不按预期工作甚至挂起。
   guard 只能做静态几何/字节约束，不能证明硬件 TMA 语义。
2. **dispatch=1 新组合**：AB2a 已有结果来自 dispatch=8；候选 A 只执行 block 0。
   虽然复用同一 kernel，且 block 0 的 row0 语义与 AB2a 的 block0 一致，
   但单 block 启动在本次单窗前未经上机验证，不能由 AB2a 结果直接推出；
   2026-12-28 单窗已实测通过（见 §9），仍只覆盖本输入/本 plan 这一种组合。
3. **B row1 不被消费**：box-2 TMA 会加载 row1，但 AB2a kernel 只读 row0；
   本次预期不验证 row1 的内容/映射正确性。如果只需要验证 B box rows=2
   是否能运行且不破坏 row0，这是可接受的覆盖；若想验证 row1 加载，需要新 kernel
   或后续探针。
4. **C 只比较 row0**：C 其余行未定义/不比较；本次单窗实测中 C rows 1..7 读出
   全 +0，与输入 A rows 1..7 全 0 的数学结果一致，但合同仍只比较 row0，
   不能据此宣称已把完整 8 行比较纳入验收。
5. **不验证 C 以外的内存**：输入/输出缓冲区布局、runner 的 buffer 初始化/读回
   行为依赖 runner；本次单窗已端到端运行 runner 一次（见 §9），但未验证
   C 以外内存/文件系统的副作用；证据目录为 gitignored，不入库。
6. **ELF 既有 11 条 waive**：复用 AB2a ELF 带来既有的 2 条控制流未解码和
   9 条同步模式未验证豁免；本次没有新增 waiver，但上机时这些仍是已知风险。
7. **plan SHA 冻结**：任何 plan 文本变化（哪怕注释）都会改变 SHA 并触发
   `PLAN_TMA_PROBE_A_SHA`；若后续需要改 plan 字段，应新建合同/新 SHA 并重新评审，
   不能复用本 SHA。
8. **环境**：worktree 缺主仓 artifacts/夹具，旧 AB2a/guard 测试通过临时只读符号
   链接运行；符号链接和 `.tmp_probe_a` 均已删除，未纳入提交。离线阶段未执行
   任何 adb/su/NPU/runner/真机命令；真机阶段仅在用户（经 lead）授权并备案后
   执行了 §9 记录的唯一一次单窗，未生成/保留可复用的真机脚本（远端目录已删）。
9. **设计稿差异**：本方案明确不采用 stock DemoAdd A+B 语义、不采用 A/C
   `tensor rows=1` 的表格写法、并做了 guard 登记（见 §1、§6）；这些均与设计稿
   个别表述不同，已在此记录。

## 9. 真机单窗执行结果（2026-12-28 20:21:52，PASS）

- **授权与备案**：lead 于 2026-12-28 转达用户新授权：离线+主机测试+guard
  严格通过后，可在 AGENTS §2 红线内执行最小单窗，执行前向 lead 备案具体
  adb/runner 命令、文件路径、输入尺寸、预期行为与风险；无需每次再等批准，
  异常除外。已发送备案（含命令/路径/SHA/预期/停止条件），lead 回复无异议，
  并要求执行前额外确认：远端 `../xmnpu_kgraph_run` 存在且可执行、`.devlock`
  当前无持有者。
- **执行前只读确认**：
  - `adb -s 192.168.233.158:5555 shell ls -l /data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run`
    → `-rwxrwxrwx ... 179896 ...`，`test -x` → `EXEC_OK`；
  - 非阻塞锁检查（toybox `flock` 只收 fd）：`( exec 0< /data/local/tmp/fsr4_npu/.devlock; flock -n 0; echo LOCK_NB_RC=$? )`
    → `LOCK_NB_RC=0`（未持有；检查后子 shell 退出即释放）；
  - 设备系统 `flock` 为 toybox 0.8.13（`flock [-sxun] fd`），故脚本用 `exec 0< ...; flock -x 0`。
- **提交/产物**：`a09b808`（生成器/guard 合同/离线测试/笔记）、`a3cb557`
  （单窗 runner + 离线测试）；执行前 runner 通过 pin 校验与
  `xmnpu_guard.py plan --summary` 严格 PASS（`errors=0 waived=11`），产物目录
  `artifacts/xmnpu/p2gemm_static/tma_probe_a/`（gitignored）与 `meta.json` 一致。
- **主机命令（唯一一次，无重试）**：
  ```
  cd "/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/ds_tma_probe_a"
  TMPDIR="$PWD/.tmp_probe_a" \
    "/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python" \
    tools/xmnpu_p2_tma_probe_a_run.py --run --confirm-window
  ```
- **主机输出**：
  `SINGLE-WINDOW TMA PROBE-A: PASS remote=/data/local/tmp/fsr4_npu/xmnpu/p2gemm_tma_probe_a_20261228_202152 evidence=<worktree>/artifacts/xmnpu/p2gemm_static/evidence_tma_probe_a_20261228_202152`，
  退出码 0。
- **设备端动作**：`mkdir` 一次性远目录 → push ELF/plan/input/`run_tma_probe_a.sh`
  → `su -c "sh <remote>/run_tma_probe_a.sh"` → pull `out_tma_probe_a.bin`
  → 比较 → 健康复查 → `rm -rf` 远目录；未 push 其他文件、未改动系统分区。
- **设备端脚本（生成并 `sh -n` 检查）**：
  ```
  #!/system/bin/sh
  exec 0< /data/local/tmp/fsr4_npu/.devlock || exit 91
  flock -x 0 || exit 92
  cd /data/local/tmp/fsr4_npu/xmnpu/p2gemm_tma_probe_a_20261228_202152 || exit 93
  export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64
  timeout 30 ../xmnpu_kgraph_run --plan tma_probe_a_b2_f32.xkg --elf-dir . \
    --in-file ab:tma_probe_a_b2_f32.input.bin --out-file c:out_tma_probe_a.bin
  rc=$?
  echo RUNNER_RC=$rc
  exit $rc
  ```
- **runner 日志关键行**（完整见证据 `runner.txt`）：
  - `alloc ab req=32768 alloc=32768 va=0x1000 init=0`、
    `alloc c req=16384 alloc=16384 va=0x9000 init=0`；
  - `elf file: ./probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf size=2672 magic=7f 45 4c 46`；
  - `node n0 kernel=ProbeGemmAb2aM8K1N512F32 ... args=6 dispatch=1,1,1 block=512,1,1 shared=131072 il=1 tr=0`；
  - `midaGraphInstantiate -> 0 ... (0.275 ms)`、`LaunchGraphAsync=0 StreamSync=0 DeviceSync=0 (1.215 ms)`、
    `graph-launch nodes=1 iters=1 avg=1.215 ms`；
  - `buf ab va=0x1000 size=32768 fnv64=f6fbc713321e3bba changed_vs_0x55=32762`、
    `buf c va=0x9000 size=16384 fnv64=a7e7a02705bc1e2a changed_vs_0x55=16381`；
  - `wrote out_tma_probe_a.bin <- buf c (16384 bytes)`、`RUNNER_RC=0`。
- **结果（`result.json`）**：`ok=true`、`adb_rc=0`、`rc=0`、`elapsed_s=0.12`、
  `out_bytes=16384`、`output_size_ok=true`、`match=true`、`compare_bytes=2048`、
  `out_sha256=expected_sha256=7dcc5f80ef94abfd9e20a92be101aca0b2babfc7b9f97b8f0ae469026e856265`（out 前
  2048 B 与 expected 逐字节相同）、`out_full_sha256=3a008b10df95c13725d24b1466576ddfa9c7f748ff6e4d22e59c583e020c2400`、
  `attempts=1`、`retry=false`、`variant_switch=false`、`failed_at=null`。
- **健康/清理**：health before/after `boot_id=26dedf3e-08ea-45fa-84f7-a615a0c1101a`
  不变、`uid=0(root)`、`problems=[]`；uptime 923488.62 → 923489.00 s；
  `cleanup ok=true rc=0`；执行后独立只读复查：远目录不存在、`.devlock`
  `LOCK_NB_RC=0`、boot_id 不变；`FROZEN.json` 不存在。
- **离线复核 out.bin**（字节级/数值级，独立于 runner）：
  - `out[0:2048] == expected`；无 NaN/Inf；
  - C row0 = `A[0,0]*B[0,i]`（A[0,0]=1.0，B row0 原样，multiply oracle）；
  - C rows 1..7 全为 `+0`（与 A rows 1..7 全 0 的数学结果一致）；
    `out[2048:]` 全零，不是 `0x55` 残留，说明本次硬件执行确实写满了 C 的
    8 行，而非仅写 row0；但验收合同仍只比较 row0（保守口径，见 §8 第 4 条）。
- **证据文件**（`artifacts/xmnpu/p2gemm_static/evidence_tma_probe_a_20261228_202152/`，
  gitignored、不提交）：`result.json`、`runner.txt`、`guard_summary.txt`、
  `health_before.json`、`health_after.json`、`out.bin`（16384 B，sha256
  `3a008b10…`）、`run_tma_probe_a.sh`、`sha256sums.txt`。
- **结论**：候选 A（B TMA `512,2,1:512,2,1,1:512,2,1,1` + `dispatch=1` +
  `block=512` + `shared=0x20000` + 复用 AB2a multiply ELF）在唯一一次单窗中
  通过：无超时、无非零退出、无重启/root 丢失，输出 C row0 与 CPU oracle
  逐字节一致。这验证了在当前输入/窗口下，box-2 B 描述符与 `dispatch=1`
  组合可正确执行且不破坏 row0。
- **未覆盖/后续**：B row1 的加载内容未被 kernel 消费，仍未验证；C rows 1..7
  未纳入合同比较；未开第二窗、未扫参、未改旧 AB2a 工件/合同/waiver、未 push。
  是否进一步验证 B row1/C 全 8 行或扩展其他几何，由 lead/用户决定。
