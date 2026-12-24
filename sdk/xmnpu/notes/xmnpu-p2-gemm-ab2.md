# xmnpu P2 AB2a 探针（三描述符 box1 + dispatch=8）

- 日期：2026-12-24
- 执行：kc-elem（离线候选）/ kc-guard3（guard 独立复核）/ lead（runner 与真机单窗）
- Team task：task-8（rev 2，owner kc-elem），Timeline tree-46a7761be61f0a5c / task ab2-offline
- 状态：**guard 已登记（§9.65，waived=11）；唯一真机单窗 PASS（2026-12-24 08:27:28）**。full AB2 仍未实现。
- 说明：§0–§9 为离线交付时的作者记录；lead 对 word8 的决策、guard 登记与真机结果见 §10，冲突时以 §10 为准。
- 写范围：只新增 `tools/xmnpu_p2_gemm_ab2.py`、`tools/test_xmnpu_p2_gemm_ab2.py`、`notes/xmnpu-p2-gemm-ab2.md`、`artifacts/xmnpu/p2gemm_static/ab2/`；未修改 guard / S1i / AB0 / AB1a / AB1b / 设备脚本，未触 adb/设备，未 commit。

## 0. 结论（先读）

1. **本候选是 AB2a，不是 full AB2。** full AB2 要求的 3 描述符 A/B/C 各 8 行 box、以及 3 描述符下的 8 行 `C_SETUP`，当前仓库没有可审计的设备先例：仓库已验证的 8 行 TMA box 只有 stock unary / AB1a / AB1b 的 **2 描述符 A/C** 配置；3 描述符 `DemoAdd` 只用过 `512x1` box。`f00/f10` 字段不能无歧义推导出三描述符 8 行 box，因此不猜 TMA 配置。
2. **AB2a 的已证实组合**：沿用 stock `DemoAdd` 的 3 描述符 ABI（slots 0/2/4 + 6/7/8）、`512x1` box；使用 `TILE_OPS` 已验证的 3 描述符 `box=512x1 + dispatch=8` 多块 route，使每个 block 处理一行；A tensor 第 m 行 lane0 放 `A[m,0]`，B tensor 8 行均复制 `B[0,:]`，C 写出全部 8 行（16384B）。
3. **降级理由**：full AB2 的 B 8 行 box 和 3 描述符 C_SETUP 缺证据；本任务允许先交付可证的 AB2a（缩小 M/K）。AB2a 保留 3 描述符 ABI/参数槽/描述符窗口语义和 B tensor 多行（box1 + dispatch 逐行选择），但 **没有验证单 block 内 B box8 或 K=8 累加**。
4. **word8 d44 约束冲突**：验证过的 3 描述符 `DemoAdd` 前缀的 word8 是 load-config（`0x60209f2000002101`），不是 `d44`；该模板的 d44 在 word12（及 word75）。"字面 word8 必须是 d44" 与 "使用已验证 DemoAdd 三描述符前缀" 不能同时满足。本候选保留 DemoAdd 前缀（d44 在 12/75）并在 meta/test/本笔记中明确记录；若 lead 要求字面 word8=d44，则需先构造新的 3 描述符前缀，这是未决 blocker，不应上机。
5. guard strict 预检 **FAIL errors=11（2× d4c/06 + 9× d60 sync），waived=0**；form 只新增/沿用与 AB1b 相同的两类，见 §5。**guard 不得加 waiver，未登记前不得上机**。
6. 离线验证：`AB2a TEST: passed=269 failed=0`；`--check --skip-guard` rc=0；`--emit`/`--build` 重放逐字节一致（测试覆盖）。回归 guard/preflight/S1/AB0/AB1a/AB1b 均通过，见 §6。

## 1. 任务要求与本候选的边界

Team task-8 的 full AB2 目标：M=8,K=8,N=512 f32；A/B/C 三个自然描述符；A 8 行第 m 行放 A[m,k]（4B 标量紧凑布局，T=9 广播）；B 8 行每行 `B[k,:]`；C 8 行每行 `C[m,:]`；全部 8 行 16384B 有效；独立验证 B 8 行 box/窗口、三描述符 C_SETUP/ABI、A 标量 4B/T=9、每行 8 次 MUL/ADD（无 FMA、两次舍入）、store 时序。

本候选 **AB2a**：

| 项目 | full AB2（未交付） | AB2a（本候选） |
|---|---|---|
| M, K, N | 8, 8, 512 | 8, 1, 512 |
| A 布局 | A[m,k] 8×8 标量在 A 8 行 box | A 8×512 tensor 每行 lane0=A[m,0]；box1 + dispatch |
| B 布局 | B 8 行 `B[k,:]`，B box8 | B tensor 8 行相同 `B[0,:]`，box1 + dispatch |
| C 布局 | C 8 行 box8 | C tensor 8 行，box1 + dispatch |
| A/B/C TMA 描述符 | 3 个，box 8 行 | 3 个，box 1 行，tensor 8 行 |
| 每行 MUL/ADD | 8 次 MUL + 8 次 ADD | 1 次 MUL + 1 次 ADD(+0.0) |
| expected | k=0..7 顺序 f32 累加 | `+0.0` 起始单元，一次乘积+一次加法 |

**保留**：3 描述符 ABC、6 参数的 DemoAdd ABI（slots 0/2/4 + 6/7/8）、DemoAdd 3 TMA + 3 u32 setup、A 4B T=9 广播、store 用 DemoAdd `a20 T=0` + `sync7/sync3`、A/B/C 8 行 tensor 的逐 block 行选择、C 8 行全写全比较。  
**未验证/未交付**：B box8、3 描述符 8 行 C_SETUP、A box8、K=8 的 8 次 MUL/ADD、一个 block 内完成 8 次 K 累加、B 8 行在单 block 内的窗口映射。

### 1.1 为什么不能直接做全量 AB2（证据）

- stock unary 144 词是 **2 描述符 A/C**，其 `A_SETUP`/`C_SETUP` 为 512×8 box（`f00=0x1700c` / `f10=0x100c`）；AB1a/AB1b 也只用 A/C 两个描述符。
- `DemoAdd` 112 词是 **3 描述符 A/B/C**，但 box 全部是 512×1（`f00` A=0x1b010、B=0x10；`f10` C=0x1006），没有 box8 证据。
- `TILE_OPS` 3 描述符路线（`tools/xmnpu_graph_compiler.py:806-821`）用的是 `tma_extra="512,1,1:512,R,1,1:512,1,1,1"` + `dispatch=R`：tensor 为 R 行、单 block box 1 行；这是已验证的 `box1 + dispatch` 组合，不是 8 行 box。Dense cvt 也复用此几何（`tools/xmnpu_dense.py:90-108`）。
- `xmnpu-isa-tile-smem.md` 只给出 bind/c00、c00/50 槽位和 `f00/f10` 需显式配置的事实；字段语义没有完整解码。没有证据支持从 stock 8 行 A/C setup 直接外推 3 描述符 B box8 和 C_SETUP box8。
- 因此本次不猜 TMA 配置；先交付 AB2a，并把 AB2b→AB2 验证桥写明（§8）。

## 2. 计算语义、数据布局与 ABI

### 2.1 计算

对 m=0..7、i=0..511：

```
C[m,i] = rn(+0.0f + rn(A[m,0] * B[m,i]))
B[m,i] = B[0,i]        （B tensor 的 8 行都是同一行的复制）
```

- 两个独立 f32 运算：先 MUL，再 ADD；不允许 FMA；expected 逐位比较。
- A 的第 0 行=1.0、第 1 行=-0.5、第 2 行=+0.0、第 3 行=-0.0、第 4 行=2.0、第 5 行=1e-20、第 6 行=-1.5、第 7 行=3.25；行 2/3 是带符号零用例（结果均按位 +0）。
- B 由 seed **20261230** 生成：`rng.standard_normal(512).astype(np.float32)`，另把 lane 0..4 设为 `-0.0, 2.0, 1e-10, -1e-10, 1e-20`，lane 511 设为 `1e20`；8 行复制同一行。
- B 行复制是明确的降级：如果 B 行映射错误，复制会掩盖错误（仅 A/C 行映射仍可暴露），列为风险。

### 2.2 tensor 与输入文件

- A tensor：8×512 f32 = 16384B；第 m 行字节偏移 `0x800*m`，`A[m,0]` 在行首 4B，其余 511 lanes 为 +0。
- B tensor：8×512 f32 = 16384B；8 行均复制 `B[0,:]`。
- C tensor：8×512 f32 = 16384B；全部 8 行有效、全写。
- plan 输入父 buffer：`ab = A_tensor || B_tensor`，共 32768B；输入文件就是父 buffer；`expected` = C 16384B。
- plan 输出：`buf c` 16384B；所有 8 行与独立 NumPy expected 逐字节比较。
- 输入/输出均 little-endian f32。

### 2.3 T=9 的 A 标量读取

- `a00`/`a20` 的 T 字段=offset vreg 索引；vreg 内容为 shared memory 字节偏移，T 不是描述符窗口编号。静态笔记 §15.2 已用 S1d/S1h/S1i 证实；rowparam 用 3 描述符/6 参数在 p 窗口给出 `T=9` 的 4B uniform broadcast 设备 PASS，AB1a 用 2 描述符/4 参数在 A 窗口给出 `T=9` 设备 PASS。本候选是 **T=9 在 DemoAdd 3 描述符 setup 的 A 窗口（offset 0）** 组合，尚未设备验证。
- AB2a 的 body 先把 `v9=0`，然后用 `a00 T=9 reg3` 读取 A 窗口 shared offset 0 的 4 字节：A tensor 当前 block 行首的 `A[m,0]`。
- B 用 `a00 T=2 reg2`，offset ramp v2 = ramp + 0x2000（DemoAdd 既有 B 窗口配置）；C 用 stock `a20 T=0 reg1`，store 偏移/配置沿用 DemoAdd 尾部的 `movi_v(2,0x4000)` + `602/31` 序列。T=9 与 3 描述符 DemoAdd setup 的组合是本候选的首要新风险，尚未设备验证。

### 2.4 ABI、描述符槽位与 plan 几何

- 6 inline args：A/B/C 描述符在 slot **0/2/4**，3 个 u32 在 slot **6/7/8**；sreg=32，vreg=16，dsmem=128 KiB，control_raw=0x2630，mode_raw=0x18。
- `k_abi = 201000013026000018000000`；`k_arg = 000302030403060207020802`；`info = 000000000000000007000000`（word2=7；沿用 `KD.ABI/ARG/INFO`）。
- `TILE_OPS` 3 描述符 multi-block 几何：`512,1,1:512,8,1,1:512,1,1,1`；launch `block=512 dispatch=8 traversal=0 shared=0x20000`。图编译器注释为 p1/p2=tensor shape `{W=512,R rows,1}`、p3=per-dispatch box `{W=512,1 row,1,1}`、`dispatchDim[0]=R`；8 行由 dispatch 逐块选择，**不是** box8。
- plan 里 A 和 B 用同一父 buffer 的 subbuf：`buf ab 32768 zero`、`subbuf a ab 0 16384`、`subbuf b ab 16384 16384`、`buf c 16384 zero`。`--in-file ab:...input.bin` 绑定输入，`--out-file c:...` 写出 C。subbuf + TMA 有 rowparam 设备 PASS 先例，但本 kernel/几何的组合未上机。

## 3. 独立 CPU 参考与测试

- 参考实现不调用生成器：测试中由同一 seed 独立生成 A/B tensor，再用 `np.float32` 逐步 `rn(0 + rn(A[m,0]*B[m,i]))` 计算 expected；`input.bin` 与 expected 的 SHA 被冻结。测试使用独立常量 `REF_SEED/REF_A_VALUES/REF_B_EDGES/REF_B_LANE511`。
- 独立 NumPy 结果与 `simulate_ab2`、artifact expected、plan/ELF/元数据逐字节/逐项核对；不存在 undefined 行，8 行全比较。
- 测试文件 5 个测试组（269 个检查）：
  - `test_words_and_negatives`：128 词、前缀/后缀等于 DemoAdd 切片、markers 54/71、d44 12/75、word8 不是 d44、a00 位置 58/61、a20 68、sync 位置、T=2/T=9、无 d4c/02、无 d02/13、T=4/T=5 不存在、MUL/ADD 计数、25+ 个负例（删 d44/marker/sync/ACC0/MUL/ADD/a20、改 T/reg、插 d4c/02 或 d02/13、改前缀/C_SETUP、截断/增词等）。
  - `test_semantics_and_input`：输入长度/字节、A/B tensor 解包、B 行复制、边界 lane、expected 精确性、有限性、符号零行、独立公式抽样、input/expected frozen SHA。
  - `test_elf_and_plan`：ELF 2672B、kernel/ABI/ARG/INFO/dsmem、text=1024B、128 字节对齐；plan SHA、3 TMA + 3 u32、几何计数、dispatch/block/shared、父 buffer/subbuf；21+ 个 plan 负例（删 subbuf、改 offset、box8、错 slot、u64、丢 B arg、改 dispatch/shared、增 node 等）。
  - `test_artifacts_determinism_and_tamper`：6 文件集合和 SHA、meta 字段；`--emit`/`--build` 两次构建与 committed 逐字节一致；每个文件翻转 1 bit、额外/缺失文件、错误 SHA256SUMS、meta 篡改均能检出。
  - `test_contract`：meta contract 关键字段、AB2a-only 声明、artifact 列表、AB2b bridge、guard 未登记状态、词表映射等。
- 可审计的失败分诊/限制来自 `meta.json` 的 `failure_triage`、`full_ab2_limits`、`risks`、`ab2_bridge`（生成器写入，测试要求关键文本）。
- guard strict precheck **不**作为免责路径：未登记前 `--check` 返回 rc=1；只有 `--check --skip-guard` 用于离线/构建验证。

## 4. ELF 词表布局与相对 DemoAdd 的差异

- 生成器新建 `tools/xmnpu_p2_gemm_ab2.py`，只依赖 `xmnpu_asm`、`xmnpu_elf`、`xmnpu_kernels_dense` 的 stock DemoAdd 模板（`DEMO_ADD_STOCK_WORDS`），不导入 S1/AB0/AB1a/AB1b 作为真相；plan/input/expected/meta 均自行生成。
- **128 词（1024B ELF text，128 字节对齐，dsmem 128KiB）**。相比 DemoAdd 112 词：body 由 13 词变为 16 词（+3），后缀整体 +3；最后补 13 个 padding NOP 到 128 词。
- 布局（0-based）：
  - 0..54：DemoAdd 原样 prefix（0..12 prologue/load config；A setup 13..34，bind 14/15，f00@34=0x1b010；B setup 35..49，bind 36/37，f00@49=0x10；common sync/marker 50..54；marker@54）。
  - 55..70：16 词 body（见下表）。
  - 71..114：DemoAdd 原样 suffix，整体 +3（marker 71，cleanup 72..75，d44@75；C_SETUP 76..98（原 73..95；bind 原 74/75 → 新 77/78），word 96→99、EXIT 97→100）。
  - 115..127：新增 13 个 padding NOP（stock 原 NOP 98..111 移位后为 101..114，加上新增 NOP 后 NOP 共 101..127）。
- **markers = 54, 71**；**d44 = 12, 75**；sync 词（opcode d60）= 19, 39, 51, 52, 53, 62, 69, 70, 82；a00 @ 58 (T=9 reg3), 61 (T=2 reg2)；a20 @ 68 (T=0 reg1)；无 d4c/02、无 d02/13、无 count read/update、无 T=4/T=5。
- word8 = DemoAdd load config `0x60209f2000002101`，不是 d44；详见 §0 第 4 条与风险。

body 16 词（全部 16 进制）：

| idx | word | 作用 |
|---|---|---|
| 55 | `70201f0200000002` | stock[55] dtype/load opcode selector |
| 56 | `60200f3300001100` | stock[56] load-channel ramp |
| 57 | `70209f0200000000` | movi_v(9,0): shared offset 0 |
| 58 | `a000300004109000` | a00 T=9 reg3: A[m,0] 4-byte uniform |
| 59 | `70202f0200002000` | stock[58] B window base 0x2000 |
| 60 | `60202f1400002100` | stock[59] B offset = ramp + 0x2000 |
| 61 | `a000200004102000` | stock[60] a00 T=2 reg2: B vector |
| 62 | `d600040100000000` | stock[61] sync4 low=0 |
| 63 | `70201f0200000000` | movi_v(1,0): +0.0 accumulator |
| 64 | `60202f0000003102` | MUL reg2 = reg2 * reg3 |
| 65 | `60201f0100002101` | stock[62] ADD reg1 = reg1 + reg2 |
| 66 | `70202f0200004000` | stock[63] store base 0x4000 |
| 67 | `60200f3100002100` | stock[64] store configuration |
| 68 | `a200100004100000` | stock[65] a20 T=0 reg1: C vector |
| 69 | `d600070100000000` | stock[66] sync7 |
| 70 | `d600030200000000` | stock[67] sync3 |

## 5. plan、ABI 与 guard strict 预检

- plan（`gemm_ab2a_m8k1n512.xkg`，9 行，5 个非注释行）：
  - `buf ab 32768 zero`；`subbuf a ab 0 16384`；`subbuf b ab 16384 16384`；`buf c 16384 zero`。
  - `node n0 probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf ProbeGemmAb2aM8K1N512F32`。
  - `arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1`，`arg=tma:b:3:1:...`，`arg=tma:c:3:2:...`，3 个 `arg=u32:0`。
  - `block=512 dispatch=8 traversal=0 shared=0x20000`。
- 该 plan 是 3 TMA descriptors + 3 u32 的 **DemoAdd 6 参数形式**；与 AB1a/AB1b 的 4 参数 2 描述符 ABI 不同。ELF 的 `arg`/`abi`/`info`/dsmem 均通过 `KD` 常量和手动 `E.MidaElf` 写入。
- Guard strict 预检（不修改 guard、不加 waiver）：

```text
tools/mlvenv/bin/python tools/xmnpu_guard.py plan --summary --elf-root artifacts/xmnpu/p2gemm_static/ab2 artifacts/xmnpu/p2gemm_static/ab2/gemm_ab2a_m8k1n512.xkg
== PLAN artifacts/xmnpu/p2gemm_static/ab2/gemm_ab2a_m8k1n512.xkg : FAIL (strict=True errors=11 warnings=0 infos=0 waived=0) ==
rc=1
```

- JSON 结果：`n_errors=2`（唯一 finding 数），`counts.errors=11`，`warnings=0`，`infos=0`，`waived=0`。两类 finding（与 AB1b 同一 error code 族）：
  1. `ISA_CTRL_UNVERIFIED`，count **2**：`d4c/06 control form at 0x1b0 is not decoded (gaps G-03)`（对应 markers 54/71）。
  2. `ISA_SYNC_UNVERIFIED`，count **9**：`d60 variant at 0x98; b4=0x2 reg=0x0 low=0x0 b5l=0x1; ... not the documented verified d60/01 reg=0 low=0 b5l=1 form (gaps G-04)`。代表地址 0x98（word 19 的首个 sync）；全部 9 个 sync 词。
- 没有新增 error code，也没有 "未登记 SHA" 行；meta `guard.status=unregistered`，只报告上述 forms。**未跑设备，未对 guard 添加任何 waiver/修改**。
- 复用 ABI 与槽位：`sreg=32, vreg=16, dsmem=128KiB, k_abi=201000013026000018000000, k_arg=000302030403060207020802, info=000000000000000007000000`。

## 6. 产物 SHA256 与测试/回归命令结果

| 角色 | 文件 | 大小 (B) | SHA256 |
|---|---|---:|---|
| ELF | `probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf` | 2672 | `7cca64e1d8b31eedfc6fdec9320315866d7d905ffd7709cbc85ccb433ef4f395` |
| plan | `gemm_ab2a_m8k1n512.xkg` | 757 | `ac50c5c53aff34feed7c3c5f92c9560b72b9afae11b88ff889c349c3c87814ed` |
| input | `gemm_ab2a_m8k1n512.input.bin` | 32768 | `3efc6fd9a04c5c7987d8a59c2a8a1109b5e6c01c0414cbc8c64dc726a960a5fd` |
| expected | `gemm_ab2a_m8k1n512.expected.bin` | 16384 | `e751b1614f0e3dd1df206882350a8e7ea1fc938639ceef03b86c369348a081ef` |
| meta | `meta.json` | 30030 | `ca6769d23b9626e276d0f39694d487edc3c8bc90f42d2ea262742b77c5bd49e8` |
| SHA256SUMS | `SHA256SUMS` | 470 | `a91c8cf1d817bc3ead2b7ffbd855d88dff7a0d10b1d043cafb412d85c04ff25a` |

- `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab2.py` → **`AB2a TEST: passed=269 failed=0`**, rc=0。
- `tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab2.py --check --skip-guard --out-dir artifacts/xmnpu/p2gemm_static/ab2` → `AB2a CHECK: OK (artifacts/recipe; guard skipped)`, rc=0。
- `tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab2.py --check --out-dir artifacts/xmnpu/p2gemm_static/ab2` → 先打印 `AB2a CHECK: OK (artifacts/recipe)`，随后 guard strict FAIL，`AB2a GUARD: FAIL (strict precheck; SHA registration required)`, rc=1（未登记预期）。
- `tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab2.py --emit --out-dir artifacts/xmnpu/p2gemm_static/ab2` / `--build --out-dir ...`：生成 6 文件；测试用两个临时目录重放，全部 6 文件与 committed 逐字节一致。
- 独立 NumPy 参考 + 逐字节 expected：测试/emit 均通过；A/B/C 8 行、16384B 全比较，无 undefined 行。
- 回归（本次 AB2a 修改后）：
  - `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → `GUARD TEST: ran=200 failures=0 errors=0 skipped=0 -> PASS`，rc=0。
  - `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` → `Ran 65 tests ... OK`，rc=0。
  - `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static.py` → `1145/1145 PASS`，rc=0。
  - `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab.py` → `AB0 TEST: passed=250 failed=0`，rc=0。
  - `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab1.py` → `AB1a TEST: passed=454 failed=0`，rc=0。
  - `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab1b.py` → `AB1b TEST: passed=342 failed=0`，rc=0。
- 测试无需 adb/设备；全部离线。没有运行任何设备/远端命令。

## 7. 风险、失败分诊与窗口前置条件

### 7.1 风险（按优先级）

1. **T=9 + 3 描述符 DemoAdd setup 组合未验证**：T=9 已在 rowparam/AB1a 的 2 描述符 B/A 窗口验证，DemoAdd 3 描述符 setup 也独立验证过，但两者合用未验证；A 标量在 shared offset 0（v9=0）的 4B 读取是本 kernel 的第一新组合。
2. **dispatch=8 + box1 + subbuf 绑定**：TILE_OPS 3 描述符几何本身有设备 PASS 先例，但本 kernel body（T=9/MUL/ADD）和 A/B 同父 subbuf 的输入绑定未上机。
3. **word8 d44 与 DemoAdd 3 描述符前缀冲突**：本候选保留 word8=load config；这是对 task-8 字面约束的显式冲突报告，需 lead 决策；不可在未重新推导前缀的情况下改一字。
4. **B 行复制会掩盖 B 行映射错误**：只有 A/C 行映射会在输出中暴露；B 8 行 tensor 由 dispatch 选择，复制使 B 行选择错误不可见。
5. **store 时序**：沿用 DemoAdd 的 `a20 T=0` + `sync7`/`sync3`，不是 AB1b 的 `a20 T=8` + `sync4 low=0x7000`；没有 box8 store 时序证据。
6. **guard/登记**：未登记，strict 11 errors；不得加 waiver/未登记上机。若 JSON 报新 form，记录并报告，不得自我豁免。
7. **full AB2 缺失**：B box8、3 描述符 8 行 C_SETUP、K=8 累加和每行 8 次 MUL/ADD 均未实现，本候选不能作为 full AB2 的性能/正确性证明。

### 7.2 失败分诊（先离线，后单窗口）

- 若 8 行全为 0/1.0/NaN 等：首查 `v9=0`、`a00 T=9` word/reg、A/B 模板词是否被改动、input parent/subbuf 绑定、ELF/plan SHA 是否登记；不要重试相同 SHA。
- 若仅 row0 正确、其余 0：查 dispatch/tensor shape 512×8、box1、`dispatch=8`、launch 行与 C tensor 行选择。
- 若行错位：查 A 行 lane0 位置、B 复制/行选择、dispatch 行索引。
- 若 C 含 NaN/Inf 或陈旧字节：查 store 序列（a20 T=0、sync7/sync3）、C setup 移位、C buffer 绑定。
- 若 guard 报新 forms：记录 opcode/form/count、位置；不加 waiver；交 lead/guard reviewer；不触设备。
- 本候选 SHA 在 FAIL 后冻结；无新候选、登记和 lead 批准不得再开窗口。`--check --skip-guard` 只允许离线自测，不是上机豁免。

### 7.3 设备窗口前置条件（未满足，因此未触设备）

1. lead/guard reviewer 明确审查本报告并处理 §0 第 4 条的 word8 冲突；
2. 精确登记 ELF SHA `7cca64e1...`、plan SHA `ac50c5c5...`、2 个 strict form / 11 个 error 实例（或 guard 明确的 waiver 流程）；
3. 重新运行 guard strict 预检并保存结果；meta/ELF/plan 一致；`--check --skip-guard` 与测试全通过；
4. 单次、最小、带超时的 lead 指定窗口，持设备锁、先健康检查、失败不重试、保留 evidence/结果，并在结束后清理；
5. 任何设备结果必须记录 kernel/plan hash、输入/输出 hash、误差计数、耗时/StreamSync 状态与结论。

## 8. AB2a → AB2b → AB2 验证桥

- **AB2a（本候选）**：验证 3 描述符 ABI/slots + 3 u32、`a00 T=9` 在 DemoAdd setup 的 A 标量 4B、`box1 + dispatch=8` 的 8 行 tensor 行选择、8 行 C store 和 DemoAdd store/sync 顺序。
- **AB2b（下一步）**：在 3 描述符下构造并验证 A/B/C box 8 行 setup（至少先完成 B box8 的最小控制：M=1,K=8 或 no-ALU/只搬运；C_SETUP 8 行需明确的 stock/C_SETUP 证据，不得猜 f00/f10）；记录 guard 的精确 forms/count。若 B box8 与 3 描述符 C_SETUP 仍不可证，继续以可证的中间级缩小 M/K，而不是猜。
- **AB2（full）**：box8 证据成立后在单 block 中恢复 K=8，每输出行 8 次独立 MUL + ADD（无 FMA、按 k=0..7 顺序 f32 rn），expected 用独立 NumPy 同顺序累加，8 行全 16384B 比较；仍需精确 guard 登记与 lead 单窗口。
- 图级 K 分块只作为正确性/规模回退路线，不构成本任务性能承诺。

## 9. 未决问题 / 当前状态

- full AB2 未完成：B 8 行 box、3 描述符 8 行 C_SETUP、K=8 累加、每行 8 次 MUL/ADD 均待 AB2b/AB2。
- **lead 决策**：word8 字面 d44 与 DemoAdd 三描述符前缀冲突；本候选保留 DemoAdd 前缀，请确认是否接受，或要求新 3 描述符前缀推导（需新的隔离候选，不应在当前 SHA 上改）。
- guard 未登记；strict 预检 11 errors（2 ctrl + 9 sync）待 reviewer 处理；未触设备/adb，未 commit。
- 本任务无设备验证结论；所有输出为离线实现/测试证据。

## 10. guard 登记与真机单窗结果（2026-12-24）

### 10.1 独立复核与登记（kc-guard3）

- 独立复核 128 词 ELF/ABI/arg/plan/input/expected；从 input 解包 A/B，按
  `acc=+0.0, prod=rn(A*B), C=rn(acc+prod)`（无 FMA）独立 NumPy 重算，与 expected
  16,384 B 逐字节相等（max_abs=0）；8 行 C 全比较、无 undefined_rows。
- 登记前 11 条 strict errors 均为既有 policy-only：2×`d4c/06` markers @54,71 +
  9×`d60`（`SYNC_VARIANT_TABLE` 内有记录、均非 `VERIFIED_SYNC`）；无新形式、未改
  `VERIFIED_SYNC`、未加全局 waiver。登记后 strict `PASS (waived=11)`，
  `--no-waiver` 仍 FAIL 11。
- Lead 决策：以已验证的 DemoAdd 三描述符前缀为准（word8 是 load-config；d44 在
  word12/75），不把“字面 word8 d44”作为门；guard 精确保留该前缀/后缀切片、
  `d44@12/75`、body 55..70、3 描述符 ABI/slots，并继续禁 `d02/13`、`d4c/02`、
  回边/计数循环。该决定记录于 guard §9.65 与复核笔记。
- 登记：ELF `7cca64e1…` → `REVIEWED_P1_ELF_SHA256`；plan `ac50c5c5…` →
  `BASELINE_PLAN_SHA256`；模板 `gemm_probe_ab2a_3desc_f32` 精确 SHA 映射与
  plan 硬门（6 args = 3 TMA + 3×u32、box 512×1、tensor rows 8、A/B 各 16,384 B
  共享 32,768 B 父 buffer、C 16,384 B、block 512/dispatch 8、shared 0x20000）；
  `PLAN_GEMM_AB2A_*` nonwaivable。未改 `DEVICE_FAILED_*` 或旧冻结表。
- 回归：guard **204/204**（新增 4）、preflight 65/65、AB2a 269/269、AB1a 454/454、
  AB1b 342/342、AB0 250/250、S1 静态 1145/1145、registry 7/7、static device 74/74、
  AB0 device 66/66、AB1 run 8/8、AB1b run 9/9、AB2 run 9/9；`--check` PASS。

### 10.2 专用 runner 与唯一真机窗口（lead）

- 新增 `tools/xmnpu_p2_gemm_ab2_run.py` 与 `tools/test_xmnpu_p2_gemm_ab2_run.py`
  （9/9）；pin 六产物，`--check` 必须 guard strict PASS（不 skip guard），持
  `.devlock`、timeout 30、健康/boot_id 前后检查、全 16,384 B 比较、失败写 FROZEN
  且不重试/不切换变体。
- `--check`：`GUARD ... PASS (strict=True errors=0 waived=11)` /
  `AB2a RUN PRECHECK: PASS`。
- 唯一单窗（2026-12-24 08:27:28，lead）：evidence
  `artifacts/xmnpu/p2gemm_static/evidence_ab2a_20261224_082728/`；runner
  adb_rc=0/rc=0、0.125 s；attempts=1、retry=false、variant_switch=false；
  plan nodes=1 edges=0、args=6、dispatch=8；out 16,384 B、`out[0:16384]` sha
  `e751b1614f0e3dd1df206882350a8e7ea1fc938639ceef03b86c369348a081ef` ==
  expected（全 8 行逐字节、无 undefined_rows）；health_before/after ok、boot_id
  `26dedf3e…` 未变、uid=0、remote cleanup rc=0；无 FROZEN。设备未重启。
- 结论：AB2a 当前单向验证成立——3 描述符 DemoAdd ABI（slots 0/2/4 + u32 6/7/8）、
  3 TMA + 3 u32、`box512×1 + dispatch=8`、A 窗口 `T=9` 4B uniform 标量读取、
  A/B 共享 32,768 B 父 buffer 的 subbuf 绑定、C 8 行写回与全 16,384 B 逐字节比较
  已在真机通过。AB2a 不是 full AB2：B 的 8 行是 `B[0,:]` 复制（可掩盖 B 行映射
  错误；A rows2/3 的 ±0 输出均 +0），没有证明 B box8、三描述符 8 行 C_SETUP、
  K=8 累加或每行 8 次 MUL/ADD；仍需 AB2b/AB2 独立候选、guard 登记与单窗；不宣称
  Gate M2 或性能达成。旧冻结表与 loop8 fail-closed 不变。

## 附录 A：完整 128 词（16 进制）

```text
  0  70001f100000000c 70200f0200000fff 6020013000000101 d2009f010000000c 70202f0100000009 4c201f0009002101 60201f3100001100 70202f0200000000
  8  60209f2000002101 d200af00000000f7 d000b0200000900a d20f7f000000000b d44f7f0200000026 d0006f070040600e c0010f5000000800 c0000f2000020800
 16  d2001f0100000010 d001af2300001006 d2006f0100000008 d600010200000000 d000bf2300006000 d200cf01000000ff d0000f200000c000 d0000f210000b000
 24  d200bf0100001000 70201f0100000000 70202f0100000016 50201f000b002101 70218f0400000101 d2019f0000000017 d201bf0100000000 d201cf000000001b
 32  d201df000000001b d201ef000000001b f00000000001b010 d0000f070040700e c0010f5000000802 c0002f2000020802 d001af2300001000 d600010200000000
 40  d0000f2300006002 d0001f200000c002 d0000f2100000001 70201f0100000000 70202f0100000016 50201f000b002101 70218f0400000101 d2019f0000000017
 48  d2000f0100002000 f000000000000010 d00f7f210000a0f7 d600030000000000 d600030200000000 d600070100000000 d4c00f0600000000 70201f0200000002
 56  60200f3300001100 70209f0200000000 a000300004109000 70202f0200002000 60202f1400002100 a000200004102000 d600040100000000 70201f0200000000
 64  60202f0000003102 60201f0100002101 70202f0200004000 60200f3100002100 a200100004100000 d600070100000000 d600030200000000 d4c00f0600000000
 72  d2000f00000000f7 d0001f2000009000 d20f7f0000000001 d44f7f0200000018 d0001f070040800e c0006f5000000804 c0002f2000020804 d2003f0100000010
 80  d0010f2300003001 d2001f0100000008 d600010200000000 d0001f2300001002 d2003f01000000ff d0002f2000003002 d0001f2100001002 d2002f0100001000
 88  70200f0100000001 70201f010000000c 50200f0002001100 7020ef0400000100 d200ff000000000d d2011f0100000000 d2012f0000000011 d2013f0000000011
 96  d2014f0000000011 d2001f0100004000 f100000000001006 d00f7f21000000f7 d400000100000000 d400000000000000 d400000000000000 d400000000000000
104  d400000000000000 d400000000000000 d400000000000000 d400000000000000 d400000000000000 d400000000000000 d400000000000000 d400000000000000
112  d400000000000000 d400000000000000 d400000000000000 d400000000000000 d400000000000000 d400000000000000 d400000000000000 d400000000000000
120  d400000000000000 d400000000000000 d400000000000000 d400000000000000 d400000000000000 d400000000000000 d400000000000000 d400000000000000
```

## 附录 B：复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab2.py --build --out-dir artifacts/xmnpu/p2gemm_static/ab2
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab2.py --check --skip-guard --out-dir artifacts/xmnpu/p2gemm_static/ab2
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab2.py
tools/mlvenv/bin/python tools/xmnpu_guard.py plan --summary --elf-root artifacts/xmnpu/p2gemm_static/ab2 artifacts/xmnpu/p2gemm_static/ab2/gemm_ab2a_m8k1n512.xkg
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
```
