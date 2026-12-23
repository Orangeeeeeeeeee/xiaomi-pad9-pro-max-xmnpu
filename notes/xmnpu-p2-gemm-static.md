# xmnpu P-G1-S1/S2 无回边静态展开 GEMM 探针（离线）

> 日期：2026-12-23；状态：**S1/S2/S1b 均已真机单次 FAIL 并冻结（S1/K2/K4：§9.49；S1b：§9.51）；S1c 三路离线对照已完成（§14），guard 尚未登记，未上真机；`--check` 对冻结族预期 fail-closed，对 S1c 因 guard strict 未登记而 FAIL；kc-elem 未触设备/adb/push，未改 `tools/xmnpu_guard.py`，未 commit**。
> 主交付按 lead m00600 与 `notes/xmnpu-p2-gemm-probe.md` §9：**S1（K=1，无回边/无计数循环）** 与 **S2（K=2/4，固定偏移静态展开）**。
> S1b 追加交付（lead m01283/m01331）：`artifacts/xmnpu/p2gemm_static/s1b/`、`tools/xmnpu_p2_gemm_static.py`、`tools/test_xmnpu_p2_gemm_static.py`、本文件 §13。
> S1c 追加交付（lead m01959/m02099）：`artifacts/xmnpu/p2gemm_static/s1c/{a,b,c}/`、同一生成器/测试、设备脚本/设备测试，本文件 §14。
> 写范围：`artifacts/xmnpu/p2gemm_static/{s1,s2,s1b}/`、`tools/xmnpu_p2_gemm_static.py`、`tools/test_xmnpu_p2_gemm_static.py`、`tools/xmnpu_p2_gemm_static_device.py`、`tools/test_xmnpu_p2_gemm_static_device.py`、本文件。
> 本文件不替代 P-G1/v3a/v4/旧 S1 的冻结记录；那些 SHA 均未覆盖、未改登记。

## 0. 结论速览

- **S1 已完成**：保留 stock unary `prologue[0:8]`、**word8 = P-G1 u64 count read**、stock `A_SETUP`、`d4c/06` marker、stock `C_SETUP`/EXIT/NOP 对齐，删除 P-G1 words 50..55（2 个 step add、`s12/s13` reset、`d02/13 0xC004` 计数更新、`d4c/02` 回边），线性执行 1 次外积（`a00×2 + sync + MUL + ADD + a20 + TMA store`）。**无回边、无计数循环**。
- **S2 已完成**：K=2 与 K=4 固定偏移静态展开（同一套 5 词外积体重复 K 次，中间仅 2 词 `int add` 步进；无回边/无动态计数），仍写 1 行输出、在累加器上做 K 项求和。
- **S1b 已完成（离线设计 §13；14:30 单次真机 FAIL、§9.51 冻结，结果见 §14.1）**：与 S1 **逐词相同**的 80 词内核（无回边/无计数循环、保留 word8 count read），只把 plan 的 A/C TMA box 改为 **512×8**、input/output buffer 改为 8 行（16384 B），并把 input row0 设为全 512 lane 常量 a、row1 为 B；独立 numpy 按真实 elementwise 路径算 `acc=+0.0; prod=rn(x[0]*x[1]); out=rn(acc+prod)`。仅比较输出 row0（2048 B）；row1..7 由 8 行 C TMA store 写入未计算 SMEM，明确未定义/不比较。产物：ELF `b9c8850e…`、plan `1d0d0f7d…`、input `a25dab54…`、expected `6d7cef74…`、meta `1701668a…`。
- **逐词关系（可审计）**：`P-G1 words == S1[:50] + P-G1[50:56] + S1[50:] + [NOP]*10`；S1/S2 的 stock prefix/A_SETUP/C_SETUP/EXIT/ABI/arg/info 与 P-G1 逐项相等。唯一差异是回边/计数措辞与长度。S2 每段也与 S1/P-G1 逐词对齐。
- **本地验证（当前，含 S1c）**：`tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static.py` → **728/728 PASS**；`tools/test_xmnpu_guard.py` → **184/184 PASS**；`tools/test_xmnpu_preflight.py` → **65/65 PASS**；`tools/test_xmnpu_p2_gemm_static_device.py` → **57/57 PASS**（mock 全部 adb，不触设备）；`--check` 当前为 `LOCAL CHECK FAIL`（rc=1）：S1/K2/K4/S1b 冻结，S1c 未登记（guard strict errors=18/18/12）。无 adb。
- **CPU 预期**：K=1/K=2 expected 与 P-G1 冻结 `count1/count2` expected 逐字节相等；K=1 input 与 P-G1 input 逐字节相等；K=4 新增 5 行输入/新 expected，逐字节冻结。
- **已冻结**：S1 真机窗口 2026-12-23 13:26 FAIL（runner rc=0、`StreamSync`/`DeviceSync` 无错误，但输出与 expected 不符：got `53f99e62…`、want `ecf96604…`，512 个 f32 中 511 个不同，仅 idx0 同为 0）；lead 随后把 S1/K2/K4 的 ELF+plan 全部移入 `DEVICE_FAILED_ELF_SHA256`/`DEVICE_FAILED_PLAN_SHA256`（guard §9.49）。`guard strict` 现对三者均 FAIL（ELF errors=13；plan errors=3），**禁止再跑**；v5 static8（box=8）仍 PASS。
- **根因首选（离线，见 §12）**：S1 并非干净的“只去回边”对照——它沿用了 P-G1 的 **A box=4/C box=1**，而 stock unary 的 `A_SETUP`/`C_SETUP` 的 `f00`/`f10` 是按 **8 行 box** 编码的（`0x1700c`/`0x100c`；DemoAdd 的 1 行 box 是 `0x1b010`/`0x1006`）。v4 `static2`（box=2）同样错输出、v5 `static8`（box=8）PASS，支持“TMA setup 与 box 几何不匹配”而非回边本身。S1 的 `.dsmem` 符号缺失已由 loader/guard review 解释为非根因（loader 读 `.k_abi w0`）。
- **参考语义修正（见 §12.5）**：S1/S2 的 `simulate_s` 把 `a00 T=4/5` + `602/00 MUL` 误当标量广播；内核实际是 512-lane elementwise，因此 S1/S2 的 expected 是错误参考，**不可作为正确性判据、S2 expected 不可复用**。S1 真机 got 出现 `-2.99e34`/57 个 NaN 仍指向几何/搬运问题，不能仅用 expected 错解释。S1b 已改用真实 elementwise 参考。
- **S1b 真机结果（14:30，FAIL，已冻结 §9.51）**：A/C box=512×8、stock 3 TMA 描述符/2 个 u32 槽改为 u64 count 的骨架仍输出错；runner rc=0、instantiate 0.234 ms、launch/sync 38.876 ms、无 StreamSync/DeviceSync；行 0 的 512 个 f32 中 511 个不符（仅 lane0 同为 0），got row0 SHA `40014d20…` vs expected `6d7cef74…`，行 1..7 全零；输出含 60 个非有限值（6 NaN、35 +inf、19 -inf）。**几何不匹配假设（box=8 即可）被证伪**；见 §14。
- **S1c 离线完成（§14，未登记/未上真机）**：三路最小对照（输入/expected 见 §14）——`s1c_a` = v5 static8 的 144 词（8 行 y=x+1）**核体逐词不变**，仅 `k_arg`/plan 改为 3 参数（A@0、C@2、u64 count@4）；`s1c_b` = static8 144 词**仅 word8** 改 count read（4 参数/plan `u32:0 u32:0` 不变）；`s1c_c` = static8/stock unary 144 词骨架（4 参数、word8 `d44`、cleanup 保留）换入 S1b 的 20 词数据体（2×a00+MUL+ADD），input/expected 同 S1b（只比 row0）。产物：a ELF `bd45184a…`/plan `64455650…`，b ELF `9991c0f1…`/plan `ec5fbf76…`，c ELF `9a471c35…`/plan `be9fe559…`。guard strict 当前 a/b errors=18、c errors=12（均未登记）；device 脚本已支持并在未登记时拒绝 `--run`。
- **未决**：① S1c 三路新 ELF/plan 待 lead/guard 审查与登记，登记前禁止 `--run`，见 §14；② S1/K2/K4/S1b 已全部冻结，不再作为窗口候选；③ S2 语义与 §9 字面“输出 2/4 行”不同（本实现 1 行输出/K 项累加），见 §8；④ S1/S1b FAIL 根因仍未定论，需等 S1c 单窗口消融结果。

## 1. 任务、设计与 §9 对应

P-G1 计数循环探针真机 FAIL（count=1：rc=8、`StreamSync=10/DeviceSync=10`、3806.604 ms，ELF/plan 已冻结）；v3a 计数循环也 FAIL（`StreamSync=14/DeviceSync=14`、12.070 ms）。`notes/xmnpu-p2-gemm-probe.md` §9 要求用**无回边静态展开**把“共享 stock unary 骨架/无回边”与“计数循环”解耦：

- **S1（本交付主项）**：保留 stock unary prologue/count read/A_SETUP/C_SETUP + marker/EXIT，删除 `d02/13` 回边更新与 `d4c/02` 回跳，只线性执行 K 次外积；K=1 时即单次 `a00×2+sync+mul+add+a20+TMA store`。其余寄存器/同步逐字沿用已入册 ELF（P-G1），唯一差异是回边/计数措辞与长度。
  - PASS 含义：共享 unary 骨架 + A/C TMA 设置可用，问题在回边/循环计数/登记。
  - FAIL 含义：共享骨架/box/sync 有缺陷（下一步 S3）。
- **S2**：K=2/4 静态展开，用固定偏移（K 组固定 `a00` 位置 + 中间 2 词常量步进），无回边/无动态计数；用于验证多层外积累加语义。
- **不在本交付内**：单 block 8 行、TileIR R=8/dispatch=8 复验（见 §6 次级对照）、真机执行、guard 修改。

内核语义（K=1/2/4 相同骨架）：A 为 TMA box `512×4`（K=1/2）或 `512×5`（K=4）的 f32，B 为同一 buffer 的后续行；每个外积项 `a00 T=4` 取 A 行 0、`a00 T=5` 取 B 行 k，`MUL` 到临时 v2、`ADD` 到累加 v1，最后 `a20 T=8` 存 C 行 0。`block=512, dispatch=1, traversal=0, shared=0x20000`；plan 绑定 `arg=u64:K`（count read 仍执行，但不用于循环）。

## 2. 产物与 SHA-256

所有文件均在本仓库 `artifacts/xmnpu/p2gemm_static/`；目录内 `SHA256SUMS` 为最终清单。旧族（`probe_ProbeGemmStaticK{1,2,3}F32_*.elf`、`gemm_static_k{1,2,3}.xkg`、`meta.json`）**保持未动**。

### 2.1 S1（`artifacts/xmnpu/p2gemm_static/s1/`）

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `probe_ProbeGemmOuterStaticK1F32_a1d1ffc016.elf` | 2096 | `a1d1ffc016dba54758da73963bc216679724ff6a880684dbd7a8188ecb32f663` |
| `gemm_static_s1.xkg` | — | `7bb675104ba5f723c8167281d2d229f37896240a7876f8337d307a23601a475b` |
| `gemm_static_s1.input.bin` | 8192 | `ff2f8304bf966831b1330f5fa030d98edcae5bc7eb22aa183b6dd3f6a00d2a5d` |
| `gemm_static_s1.expected.bin` | 2048 | `ecf96604bf3b26f17668581564f3b578be78744fd537601fbbdccd0bb96d1456` |
| `meta.json` | — | `a82032772307f9a4c56658b2da7ef2cf5a78995a9d39a6fd1b3201d7ae83a22a` |

### 2.2 S2（`artifacts/xmnpu/p2gemm_static/s2/`）

| 变体 | 文件 | 字节 | SHA-256 |
|---|---|---:|---|
| K=2 | `probe_ProbeGemmOuterStaticK2F32_a0b307e57d.elf` | 2608 | `a0b307e57d695bfa009be89986b51082033fd38c3c54808e6c668bbb4852360e` |
| K=2 | `gemm_static_s2.xkg` | — | `e990533872bd2d0dfa06d0955e538781e959486ba5285a9533b91e9a931c16ee` |
| K=2 | `gemm_static_s2.input.bin` | 8192 | `ff2f8304bf966831b1330f5fa030d98edcae5bc7eb22aa183b6dd3f6a00d2a5d` |
| K=2 | `gemm_static_s2.expected.bin` | 2048 | `65a308335c41f1347902bf27ec910d58cbf7a23aeacef66589f3a57dbf95a281` |
| K=4 | `probe_ProbeGemmOuterStaticK4F32_111d70b229.elf` | 2608 | `111d70b2290cb0734deaee25ac879c45174e1d31a48aca901bf97753945fd4ec` |
| K=4 | `gemm_static_s4.xkg` | — | `a409a7042f2c39c2988e64c5797a48c2211db329698243537228830db36e439a` |
| K=4 | `gemm_static_s4.input.bin` | 10240 | `a762ff428d8372fd410489a761b601fa37a1bba8e663164c87d8d744aee00a8b` |
| K=4 | `gemm_static_s4.expected.bin` | 2048 | `c75a99d34e467e957bf54b94cbcd195b4b0ccc56fa037547f3e16cf40116cde9` |
| K=2/4 | `meta.json` | — | `a3f129298c3d9ba7fb67ca1a4295ad804866d9a9c73e8b29cc90893154429689` |

> 说明：K=2/K=4 ELF 同为 2608 B 是 ELF 段对齐造成的（`.k_text` 768/896 B 均位于 0x180，后续段固定从 0x600 起）；`text_bytes` 分别为 768/896。

## 3. 内核/word 布局与逐词对照

通用 ABI（与 stock unary 相同）：`abi_bytes=1c0a00012026000018000000`（sreg=28、vreg=10、control=9760、mode=24、dsmem units=128、`.bss=0x20000`）；`info_bytes=000000000000000007000000`（word2=7）；`arg_bytes=000302030403`（2 个 TMA 描述符 + 1 个 u64 count）；kernel/module 名新起，不复用旧族。

| 区间 | 内容 | 来源 |
|---|---|---|
| `words[0:8]` | stock unary prologue | stock unary 0..7，逐词相等 |
| `word8` | `0xD02FAF1300006004`（`d02/13 s250,[0x6004]` u64 count read） | P-G1，逐词相等 |
| `words[9:34]` | stock `A_SETUP`（25 词） | stock unary 9..33，逐词相等 |
| `word34` | `0xD4C00F0600000000`（`d4c/06` body marker） | stock unary 34，逐词相等 |
| `words[35:45]` | P-G1 init 10 词（v0=4i、v4=0x800+4i、v5=0、v8=0x10000+4i、v6=0x800、v7=4、v1=0 等） | P-G1 35..44，逐词相等 |
| `words[45:45+5K+2(K-1)]` | K 段 5 词外积体 + (K-1) 个 2 词 step：`a00 T=4 reg=2 low=0x04104000`、`a00 T=5 reg=3 low=0x04105000`、`sync(0x01,0x7000,0,4)`、f32 `MUL v2=v2*v3`、f32 `ADD v1=v1+v2`；step=`int add v4+=v6`、`int add v5+=v7` | P-G1 45..49 及 step 50/51；**无 d02/13 更新、无 d4c/02** |
| `post_start` | `a20 T=8 reg=1 low=0x04108000`、`sync(0x01,0x7000,0,4)`、`sync7`、`sync3`、`d4c/06` marker | P-G1 56..60，逐词相等 |
| `c_setup_start` | stock `C_SETUP`（24 词） | stock unary 106..129，逐词相等 |
| `exit` | `EXIT` | stock unary，逐词相等 |
| `exit+1..words` | NOP 到 16 词对齐 | 新增长度差异 |

精确布局：

| 变体 | words | text_bytes | `post_start` | `c_setup_start` | `exit` | `pad_nops` | `iter_starts` |
|---|---:|---:|---:|---:|---:|---:|---|
| S1 K=1 | 80 | 640 | 50 | 55 | 79 | 0 | `[45]` |
| S2 K=2 | 96 | 768 | 57 | 62 | 86 | 9 | `[45, 52]` |
| S2 K=4 | 112 | 896 | 71 | 76 | 100 | 11 | `[45, 52, 59, 66]` |

**逐词重建证明**（测试 `s.k1.pg1_reconstruct`）：`P-G1 (96 词) == S1[:50] + P-G1[50:56] + S1[50:] + [NOP]*10`；即 P-G1 与 S1 的全部差异恰为 6 个循环词与尾部长度。`S1` 与 `P-G1` 的 `prefix/post/C_SETUP/EXIT/ABI/arg/info` 全部逐词/逐字节相等；S2 的每段 `5+2` 词与 S1/P-G1 的对应段相等，仅多 2 词 step。K=1 的静态体 `a00×2+sync+mul+add` 与 P-G1 循环体第 1 次迭代逐词一致。

## 4. CPU 语义与输入/预期

- 语义（K=1/2/4 通用）：`acc = +0.0f; for k in range(K): acc = rn(acc + rn(x[0,k] * x[1+k,i])); out[i] = acc`。**逐运算 f32 round-to-nearest，非 FMA**；每个 `k` 是独立的 `MUL` 再 `ADD`。
- 输入布局：A 行 0 与 B 行 `1..K` 连续存放，共 `K+1` 行 × 512 f32；K=1/2 输入 8192 B（4 行），K=4 输入 10240 B（5 行）。K=4 的行 4 在 P-G1 输入中不存在，是新增数据。
- 输入生成：K=1/2 与 P-G1 `gemm_probe.input.bin` 完全一致（seed 20261222；边界值含 `-0.0`、`1e20`、`-2.5`、`1e30`）；K=4 追加 row4（seed 20261224；row4[0]=0.25、row4[4]=1e-20）。
- 预期逐字节比较：K=1 `expected` 与 P-G1 `count1` 相等；K=2 与 P-G1 `count2` 相等；K=4 新 expected。输入含 `-0.0` 边界值；CPU 参考按 IEEE f32 round-to-nearest 计算（`acc` 初值 `+0.0`），比较用位模式；当前 K=1/K=4 expected 中无 `-0.0` lane。

## 5. 本地验证证据

```bash
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static.py   # 当前 728/728 PASS（旧 185 + S1/S2 266 + S1b 107 + S1c 170）
tools/mlvenv/bin/python tools/test_xmnpu_guard.py            # 184 tests OK / GUARD TEST PASS
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py        # 65 tests OK
tools/mlvenv/bin/python tools/test_xmnpu_guard_gemm_v5_registry.py  # 6/6 PASS（S1/K2/K4 fail-closed，static8 PASS）
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static_device.py  # 57/57 PASS（mock adb，不触设备）
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py --check  # 当前预期 rc=1：冻结族 + S1c 未登记
```

新增测试覆盖（`tools/test_xmnpu_p2_gemm_static.py` 的 S1/S2 段）：

- `test_s_stock_slices`：P-G1 96 词/`.bss=0x80`/循环词 50..55；S1 重建式；prefix/post/C_SETUP/EXIT/ABI/arg/info 逐项相等；K=1 输入、K=1/K=2 expected 与 P-G1 逐字节相等。
- `test_s_structure`：K=1/2/4 精确布局、`a00/a20` 位置、marker 数、`sync low=0x7000` 数 = K+1、禁止回边/count update/s12/s13/d44/d54。
- `test_s_negatives`：每 K 22/24 词变异 + 3 个长度变异 + K=2/4 各 10 个 padding 变异，共 **99 个**结构负变异全部被拒绝。
- `test_s_elf`：ELF SHA/大小/确定性/module/kernel/ABI/arg/info/bss/words/text_bytes/meta SHA。
- `test_s_semantics`：shape/input SHA/expected SHA/有限值/标量两轮舍入 7 lane/K2、K4 非 FMA 与 FMA 不同/K1 FMA 相等/K4 前 4 行 == K1 输入、row4[0]=0.25、row4[4]=1e-20。
- `test_s_plan`：5 行 plan、单 node、ELF/kernel、A/C TMA 几何、`arg=u64:K`、无 u32、launch 串、3 个 plan SHA 互异。
- `test_s_artifacts`：s1/s2 meta 与文件 SHA、expected 内容 == `simulate_s`。
- `test_s_contract`：contract SHA/kernel/words/ABI/plan/forbidden/required；新 SHA 不撞旧 FROZEN/P-G1；plan 不撞旧 plan。

S1b 段（`tools/test_xmnpu_p2_gemm_static.py` 的 S1b 函数，共 107 个检查）：

- `test_s1b_structure`：80 词与 S1 逐词相等；prologue/A_SETUP/marker/init/iter/post/C_SETUP/EXIT 分段；无回边/count update/d44/s12/s13；`a00=[45,46]`、`a20=[50]`；与 v5 static8 逐词对照（prefix/A_SETUP/marker/C_SETUP 相等，word8 count read vs static8 d44，body 80 vs 144）。
- `test_s1b_negatives`：25 个词结构负例 + 13 个 plan 几何/绑定负例（A box=4、C box=1、buffer 4/1 行、u64 变值/缺失、u32、dispatch/shared 变值、错 ELF/kernel、缺/多 node、多 buf）全部被拒绝。
- `test_s1b_elf`：SHA/大小/确定性/module/kernel/ABI/arg/info/words/text_bytes/meta/geometry/compare/新 SHA 不撞旧族。
- `test_s1b_semantics`：row0 全 -1.5、row1 边界值、input/expected SHA、7 lane 标量舍入、outer-product 等价、rows2..7 未使用、S1 旧参考与 elementwise 在 511/512 lane 不同、S1b 输入下标量/逐 lane 一致。
- `test_s1b_plan`：7 行 plan（4 注释 + 2 buf + 1 node）、A/C box 512×8、`arg=u64:1`、无 u32、launch、`s1b_check_plan`、与 static8 几何基线对照。
- `test_s1b_artifacts`：meta/文件 SHA、SHA256SUMS 5 行全核、expected 仅 2048 B、geometry/compare/differences、未覆盖 S1。
- `test_s1b_contract`：contract SHA/kernel/words/ABI/plan/geometry/compare/required/forbidden/negative_tests/差异字段；新 SHA 不撞旧族。

**guard strict 状态**（§9.48 登记 → §9.49 冻结，未修改 guard）：

- 登记后/设备 FAIL 前（历史）：S1 `PASS (… waived=12)`；K2 `PASS (… waived=13)`；K4 `PASS (… waived=15)`。
- **设备 FAIL 后（当前，guard §9.49）**：S1/K2/K4 ELF 均 `FAIL errors=13`（`ELF_DEVICE_FAIL_RECORDED` + 既有 ISA 缺口 2+10）；3 个 plan 均 `FAIL errors=3`（`ELF_DEVICE_FAIL_RECORDED` + 2×`PLAN_PL1_DEVICE_FAILED`；waived=12/13/15）。`tools/test_xmnpu_guard_gemm_v5_registry.py` 已改为断言 fail-closed（6/6 PASS）；v5 static8 ELF/plan 仍 PASS。
- 登记前（更早历史）：S1 `FAIL errors=12`、K2 `errors=13`、K4 `errors=15`，3 个 plan 共 40 errors；登记后清零。当前任何 `--run` 必须被冻结门拒绝。

## 6. 与 stock / v3a / v4 / P-G1 / 旧 S1 的差异

| 对象 | 形态 | 真机 | 与 S1/S2 的关系 |
|---|---|---|---|
| stock unary（`control_unaryABSFloat.elf`） | 8 行静态展开 body，`d44` early-exit，无 TMA A/B/C，无 count arg，`.bss=0x20000`，144 词 | **PASS**（v3a 窗口 1.018 ms） | S1/S2 的 prologue/A_SETUP/C_SETUP/marker/EXIT/ABI 逐词取自它；未改其 body 语义 |
| v3a（`tma_loop_v3a`） | stock unary 骨架 + TMA 计数循环/回边 | **FAIL** `StreamSync=14/DeviceSync=14`，12.070 ms | 证明“stock 骨架 + 自写计数循环”失败；S1 去循环做对照 |
| v4 `cleanup2` | TMA 计数循环，stock-unary 风格 `sync low=0x7000` | **FAIL** rc=8、`StreamSync=14/DeviceSync=14`、11.020 ms | v4 已冻结（`803393d3…`/`4721dc01…`），禁止再跑；S1 不复刻其循环 |
| v4 `static2` | 去循环但 P3 行=2、A/TMA setup 与 stock 8 行不匹配 | rc=0，**输出错**（row0 全 1.0、row1 lanes 320..447=2.0），冻结 `9d6c2735…`/`cc44a9c6…` | 说明“去循环”不足以保证正确；S1 保留 stock 8 行 A_SETUP 与 P-G1 box 几何，变量更少 |
| P-G1（`probe_ProbeGemmOuterF32_9b1b771b76.elf`） | 96 词，count read + 计数循环 + 回边，A box 512×4，1 行输出，`.bss=0x80` | **FAIL** count=1：rc=8、`StreamSync=10`、3806.604 ms；已退役冻结 | **S1 的直接母本**：S1 == P-G1 去掉 words 50..55；S1 K=1 输入/expected 与 P-G1 逐字节相同 |
| 旧 S1（`probe_ProbeGemmStaticK{1,2,3}F32_*`） | stock unary 骨架，word8=NOP（无 count read），无 count arg，stock unary ABI（2 TMA + 2 u32 dummy），K=1..3，`.bss=0x20000` | **未跑**（guard 已登记 REVIEWED；`device_verified=false`） | 与 lead m00600 的“保留 count read/count arg”不同；旧族已冻结，本交付用新族 `s1/s2` 新 SHA，不覆盖旧族 |
| **S1（本交付）** | P-G1 去 words 50..55；word8 count read 保留；u64 count arg 固定为 K；无回边/无循环；`.bss=0x20000` | **FAIL 2026-12-23 13:26**：rc=0、无 Sync 错误，输出错（got `53f99e62…`、want `ecf96604…`，511/512 不同）；冻结 §9.49 | 主交付；FAIL 不能单独归因于回边，见 §12 几何不匹配 |
| **S2（本交付）** | 同上，K=2/4，固定偏移 + 2 词 step | **未跑**（与 S1 同骨架；S1 FAIL 后已冻结，禁止再跑） | 次级交付（§9 S2）；需按 §12 重新设计几何后另立新 SHA |
| **S1b（几何对照，§13）** | 内核字与 S1 **逐词相同**（80 词，无回边/无循环，保留 word8 count read）；A/C box=512×8、input/output 8 行（16384 B）；input row0 全 512 lane 常量 a；仅比较 row0 | **FAIL 2026-12-23 14:30**：rc=0、无 Sync 错误，输出错（row0 got `40014d20…`、want `6d7cef74…`，511/512 不同，60 个非有限，rows1..7 全 0）；冻结 §9.51 | 几何 hypothesis 被证伪；下一步由 §14 S1c 三路隔离 |
| 次级 TileIR R=8/dispatch=8 | 已验证 v1 配方（`a00 T=8/T=9`、`d60/01 b5l=4 low=0`、`a20 + b5l=7 + b5l=3`、DemoAdd prefix/suffix） | 该配方在 TileIR v1 中真机 PASS | **不能隔离 stock 骨架问题**（换掉 A_SETUP/C_SETUP/同步风格/ABI），仅作次级对照；未落盘（重生成 SHA `b96d1bba…`，见 §8） |

**与 stock 的逐词对照结论**：

1. S1/S2 的 `words[0:8]`、`words[9:34]`、`C_SETUP`、marker、EXIT 与 stock unary 对应词**逐词相等**（测试 `test_s_stock_slices`），因此 stock 已验证的 prologue/A/C TMA 设置/收尾被原样保留。
2. 与 stock unary **不同**的是 body：stock 是 8 行展开（`a00 T=0..8`、8 次 `a20`、每次后 `sync low=0x7000`），S1/S2 是 P-G1 的单行外积循环体线性化（`a00 T=4/5`、`a20 T=8`、单个 `sync` 后 `a20`）。这是 §9 S1 的设计（“保留 stock 骨架，线性执行 K 次外积”），不是 stock 8 行 body 的复刻。
3. 与 P-G1 的差异**只有** words 50..55 与长度/padding；ABI/arg/info/`.bss`（`0x20000`）与 P-G1 的 `.bss=0x80` 是唯一非词级差异，原因是沿用 stock unary/旧 S1 的 `.bss`（v4 已证明 `.bss` 不是充分根因）。
4. S1 真机 FAIL 后，按 §9 原判断“共享骨架/A_SETUP/box/sync 仍有问题”成立；离线进一步定位到 **TMA setup 与 box 几何不一致**（见 §12），不是回边本身。下一步不应重试 S1/K2/K4，也不应仅“再删一次回边”；需改用已验证几何（stock 8 行 box 或 DemoAdd 1 行 setup）重新生成/登记。
5. S1b 把几何对齐到 stock/static8（A/C box=8、buffer 8 行）而**不改任何内核词**；因此 S1b 与 S1 的对照是干净的“几何单变量”对照。S1b 的 CPU 参考已按真实 elementwise 语义重算（S1/S2 的标量参考 bug 见 §12.5）。

## 7. guard 登记/冻结信息（§9.48 登记 → §9.49 冻结；本任务未改 guard）

- **S1b（lead 登记 → 2026-12-23 14:30 FAIL → guard §9.51 冻结）**：ELF `b9c8850e5060463022b9866e01b52f06fa2c373b452e4d164a6b6ba8b00cc233`、plan `1d0d0f7d5cf87d85408448dda6b69b6f93ca148db7342bdb60cea831ac476ce3` 已移入 `DEVICE_FAILED_*`（guard §9.51；strict ELF errors=13 / plan errors=15）。**禁止再跑 S1b**；device 脚本已加入 frozen 门并拒绝 `--run`。
- **S1c（§14，离线候选，未登记）**：3 个 ELF/plan 未在 REVIEWED/BASELINE；guard strict 当前对 `s1c_a`/`s1c_b` FAIL errors=18（`s1c_c` errors=12），device 脚本 `--check` 因此 FAIL、`--run` 拒绝。待 lead 审查/登记（新 SHA 见 §14.3）；登记后再按窗口流程申请。S1c 不入 §9.49/§9.51 冻结表。
- **状态：已冻结（lead 2026-12-23，guard §9.49）**：S1 13:26 单次窗口输出 FAIL 后，3 个 ELF SHA 已从 `REVIEWED_P1_ELF_SHA256` 移入 `DEVICE_FAILED_ELF_SHA256`，3 个 plan SHA 已进 `DEVICE_FAILED_PLAN_SHA256`（plan SHA 仍可在 `BASELINE_PLAN_SHA256` 查到，但 DEVICE_FAILED 硬拒绝优先）；`guard strict` 现对 S1/K2/K4 均 FAIL（ELF errors=13、plan errors=3）。**禁止再跑**。以下为历史登记契约摘要，保留供审计。

- 新 ELF SHA（3 个）：
  - S1 K=1：`a1d1ffc016dba54758da73963bc216679724ff6a880684dbd7a8188ecb32f663`（kernel `ProbeGemmOuterStaticK1F32`，80 词）
  - S2 K=2：`a0b307e57d695bfa009be89986b51082033fd38c3c54808e6c668bbb4852360e`（kernel `ProbeGemmOuterStaticK2F32`，96 词）
  - S2 K=4：`111d70b2290cb0734deaee25ac879c45174e1d31a48aca901bf97753945fd4ec`（kernel `ProbeGemmOuterStaticK4F32`，112 词）
- 新 plan SHA（3 个）：`7bb67510…`（S1）、`e9905338…`（S2 K=2）、`a409a704…`（S2 K=4），完整值见 §2。
- 登记方式（历史，lead §9.48）：3 个 ELF SHA 加入 `REVIEWED_P1_ELF_SHA256`、3 个 plan SHA 加入 `BASELINE_PLAN_SHA256`（或新增精确结构契约）；当时 `guard strict` 对 S1/K2/K4 均 PASS（errors=0，waived=12/13/15）。**kc-elem 未修改 `tools/xmnpu_guard.py`**。
- 契约摘要（每变体 meta `contract` 字段完整可用）：
  - `required_words`：stock prologue、`word8=0xD02FAF1300006004`、stock A_SETUP、`word34=0xD4C00F0600000000`、P-G1 init 10 词、K 段 `[a00 T=4, a00 T=5, sync(0x01,0x7000,0,4), MUL, ADD]` + (K-1) 个 `[int add v4+=v6, int add v5+=v7]`、post（`a20 T=8` + sync + sync7 + sync3 + marker）、stock C_SETUP、EXIT、NOP 对齐。
  - `forbidden`：`d02/13 0xC004` count update、`d4c/02` 回边、`d44/d54` early-exit、`s12/s13` reset（`0xD200CF0000000007`/`0xD200DF0000000007`）、`sync(0x01,0,0,1)`、v1 风格 `sync(0x01,0,0,4) low=0`、额外 a00/a20/marker/count read。
  - `plan`：单 node、A TMA box `512×rows`（rows=K+1）、C box `512×1`、`arg=u64:K`、`block=512 dispatch=1 traversal=0 shared=0x20000`；K=1 输入 8192 B/输出 2048 B，K=2 8192/2048，K=4 10240/2048。
  - ABI：`1c0a00012026000018000000`；arg：`000302030403`；info word2=7；`.bss=0x20000`。
- 已保留旧族登记（`1868bae3…`/`bf523b21…`/`4b4d648f…` 等）未动；P-G1/v4/v3a 冻结记录未动。

## 8. 风险与未决问题

1. **已发生（13:26 S1 FAIL）**：S1 沿用 A box=4/C box=1 + stock unary 8 行 `A_SETUP`/`C_SETUP`；与 v4 `static2`（box=2）错输出一致，而 v5 `static8`（box=8）PASS；当时强指向几何不匹配（§12）。
1a. **已发生（14:30 S1b FAIL）**：A/C box 改为 512×8 后仍错（row0 511/512 不符、60 非有限；rows1..7 为零），**几何假设被证伪**；S1b 已冻结 §9.51（§14）。当前未定位到根因；S1c（§14）是尚未上真机的三路最小对照。
2. **K=2/K4 已冻结（§9.49）**：禁止再跑；K=4 的 A box 512×5 新几何未验证，仅在重新设计/登记后才可考虑。
3. **同步配方是 stock-unary 风格**（`sync(0x01,0x7000,0,4)`、`a20 + sync7 + sync3`），不是 TileIR 已验证的 `low=0` 配方；这是有意的单变量设计（对齐 P-G1/stock 骨架），若 S1 FAIL 不能据此否定 TileIR 配方。
4. **count read/arg 保留但不用**：`word8` 仍读 `u64` count（plan 固定为 K），无回边；guard 契约需明确“count 绑定固定 K”。这与旧 S1（word8=NOP、无 count arg）不同。
5. **`.bss=0x20000` 与 P-G1 的 `.bss=0x80` 不同**：沿用 stock unary/旧 S1；v4 已证明 `.bss` 不是充分根因；若真机 FAIL 需记录此差异。
6. **S2 语义与 §9 字面“输出 2/4 行”不同**：本实现 K 是累加项数（1 行输出、K 项求和），不是 2/4 个输出行；§9 的“输出 2/4 行”若指多行输出，需要另立变体（当前 K=4 输入 5 行、输出 1 行）。请在窗口前确认此口径。
7. **次级 TileIR R=8/dispatch=8 对照未落盘**：按 lead m00600 保留为说明性对照；其 SHA 为 `b96d1bba…`（此前临时生成），但当前 `s1/s2` 不包含它，避免混淆。
8. **guard 已冻结（§9.49/§9.51）**：S1/K2/K4/S1b 的 ELF+plan 均在 `DEVICE_FAILED`；`--check` 预期 rc=1 `LOCAL CHECK FAIL`，`--run` 必须拒绝；不得绕过。`tools/test_xmnpu_guard_gemm_v5_registry.py` 已断言 fail-closed，v5 static8 仍 PASS。
9. **真机窗口**：S1（13:26）与 S1b（14:30）均已单次执行并 FAIL，均无 Sync 错误；K2/K4 禁止。S1c 尚未登记、未获窗口批准，禁止 `--run`；任何新窗口必须新 SHA、重新登记、lead 批准；单次、最小规模、持锁、`timeout 30`、健康前后检查；FAIL 立即归档/冻结、不重试。
10. **未 commit**；`artifacts/` 被 gitignore，产物未进 git；notes/tools 为未提交改动。

## 9. 单次真机窗口建议命令（历史；S1 已执行 FAIL，K2/K4 禁止）

> **2026-12-23 13:26 S1 单次窗口已执行并 FAIL**（见 §11/§12）；S1/K2/K4 已冻结进 guard §9.49，**禁止再执行本节的任何命令**。以下仅作历史参考。**优先使用 §11 的 `tools/xmnpu_p2_gemm_static_device.py`**（自动 pin 校验、guard strict、健康检查、持锁、timeout 30、证据与清理）；本任务未改 `tools/xmnpu_p2_gemm_probe_device.py`。

1. 本地门禁（已通过，窗口前复跑）：

```bash
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static.py
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
```

2. 仅 S1（先跑最小 K=1；K=2/4 等 S1 PASS 后再单独申请）：

```bash
# 设备目录（新路径，不动 P-G1 的 p2gemm/）
DEV=/data/local/tmp/fsr4_npu/xmnpu/p2gemm_static_s1
adb -s 192.168.233.158:5555 shell "mkdir -p $DEV"
adb -s 192.168.233.158:5555 push artifacts/xmnpu/p2gemm_static/s1/probe_ProbeGemmOuterStaticK1F32_a1d1ffc016.elf "$DEV/"
adb -s 192.168.233.158:5555 push artifacts/xmnpu/p2gemm_static/s1/gemm_static_s1.xkg "$DEV/"
adb -s 192.168.233.158:5555 push artifacts/xmnpu/p2gemm_static/s1/gemm_static_s1.input.bin "$DEV/"

# 设备侧脚本（持锁/超时/固定 runner 路径；参考 artifacts/xmnpu/p2gemm/evidence/run_count1.sh）
cat > /tmp/run_s1.sh <<'EOF'
#!/system/bin/sh
exec 0< /data/local/tmp/fsr4_npu/.devlock || exit 91
flock -x 0 || exit 92
cd /data/local/tmp/fsr4_npu/xmnpu/p2gemm_static_s1 || exit 93
export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64
timeout 30 ../xmnpu_kgraph_run --plan gemm_static_s1.xkg --elf-dir . --in-file inp:gemm_static_s1.input.bin --out-file out:out_s1.bin
rc=$?
echo RUNNER_RC=$rc
exit $rc
EOF
adb -s 192.168.233.158:5555 push /tmp/run_s1.sh "$DEV/run_s1.sh"

# 运行前 health（boot_id 期望 26dedf3e-08ea-45fa-84f7-a615a0c1101a、uid=0、uptime 单调）
adb -s 192.168.233.158:5555 shell "su -c 'id; cat /proc/sys/kernel/random/boot_id; cat /proc/uptime'"

# 单次运行（超时 + 持锁）
adb -s 192.168.233.158:5555 shell "su -c 'sh $DEV/run_s1.sh'"
```

3. 运行后：拉回 `out_s1.bin` 与 `artifacts/xmnpu/p2gemm_static/s1/gemm_static_s1.expected.bin` 做逐字节比较（host `cmp`/`sha256sum`），记录 runner rc、StreamSync/DeviceSync、耗时、health post（boot_id 不变、uptime 单调、uid=0）；**任何 FAIL/超时/健康异常立即停止并归档，不重试**。成功后才按同一模式申请 K=2/K=4。

## 10. 复现

```bash
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static.py --emit-s1 --emit-s2
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static.py --list-s1 --list-s2
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static.py
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static_device.py
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py --check
```

旧族（不覆盖）：`--emit`、`--list` 仍指向 `artifacts/xmnpu/p2gemm_static/` 下旧 S1 K1-K3 冻结文件；新族在 `s1/`、`s2/`。

## 11. 设备窗口脚本（S1 13:26、S1b 14:30 已执行 FAIL/冻结；S1c 未登记）

脚本：`tools/xmnpu_p2_gemm_static_device.py`；测试：`tools/test_xmnpu_p2_gemm_static_device.py`。

- 默认 `--check`（纯本地、不触 adb）：硬编码并核对 7 个变体 `s1/k2/k4/s1b/s1c_a/s1c_b/s1c_c` 的 ELF/plan/input/expected/meta SHA、meta/template、plan 绑定（逐字节对生成器 `*_gen_plan()`）、`xmnpu_guard.py plan --summary` 默认 waiver 的 `PASS (strict=True errors=0 ...)`、以及冻结门（`FROZEN_DEVICE_FAILED_SHA256`，独立于 guard）。当前预期 `LOCAL CHECK FAIL`（rc=1）：S1/K2/K4 `frozen by guard §9.49 DEVICE_FAILED`（guard strict errors=15/16/18）；S1b `§9.51`（errors=15）；S1c_a/b 报 `guard strict not PASS`（errors=18）、S1c_c（errors=12，均未登记，无 frozen）。这是 fail-closed，不是回归。
- S1b 额外绑定：template `gemm_probe_static_s1b_f32`、probe `P-G1-S1b`、A/C box=512×8、input/output=16384 B、expected=2048 B、`contract.geometry/compare/semantics`；S1c 绑定 template `gemm_probe_static_s1c_{a,b,c}_f32`、probe `P-G1-S1c-{A,B,C}`、A/C box=512×8/input 16384/expected 16384（c 为 2048，compare 2048），plan buffer `a`/`c`（不是 inp/out），arg a=`u64:1`、b/c=`u32:0 u32:0`。
- `--run --confirm-window --variant <7 变体之一>`：必须先给 `--confirm-window`，一次只能一个 variant；否则拒绝（rc=3/4）且不触 adb。执行顺序：guard strict → 设备健康（`adb devices`、boot_id 必须等于 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、uptime 可解析、`su -c id` 含 `uid=0`）→ push 到独立目录 `/data/local/tmp/fsr4_npu/xmnpu/p2gemm_static_<variant>_<YYYYMMDD_HHMMSS>` → `su -c "sh <dir>/run_<variant>.sh"`（脚本内 `flock -x` 持 `/data/local/tmp/fsr4_npu/.devlock`、`timeout 30`、`../xmnpu_kgraph_run --plan <plan> --elf-dir . --in-file <buf>:<input> --out-file <obuf>:out_<variant>.bin`）→ 拉回 `out.bin` → 复检 boot_id 不变/uptime 单调/uid=0 → 清理远程目录（无论成败）→ 写证据。S1c_a/b 拉回 16384 B 与 expected 全量比较；S1c_c 只比较 `out[0:2048]` row0、要求全输出 16384 B。
- **buffer 名**：runner 语法 `NAME:PATH`；S1/S1b/S2 用 `inp`/`out`，S1c 用 `a`/`c`（已按各 plan 自动生成）。`_run_script` 参数化 `in_buf`/`out_buf`。
- 证据目录：`artifacts/xmnpu/p2gemm_static/evidence_<variant>_<timestamp>/`，含 `result.json`、`runner.txt`、`health_before.json`、`health_after.json`、`sha256sums.txt`、`out.bin`、`run_<variant>.sh`。任何异常只尝试一次并停止，不重试、不换 variant。
- 测试：`tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static_device.py` → **57/57 PASS**（mock 全部 adb，不触设备；当前会话新增 11 个 S1c/冻结变体测试；覆盖见文件）。
- **历史（禁止再跑）**：S1 2026-12-23 13:26、S1b 2026-12-23 14:30 已分别单次窗口 FAIL 并冻结（§9.49/§9.51）；K2/K4 从未执行且已冻结。`--run --variant s1|s1b|k2|k4` 均拒绝。
- **S1c 窗口命令（未登记/未批准前 `--run` 禁止；登记并获 lead 批准后才可单次执行）**：

```bash
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py --check --variant s1c_a
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py --check --variant s1c_b
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py --check --variant s1c_c
# 当前：a/b 预期 FAIL（guard strict errors=18），c 预期 FAIL（errors=12）；登记后须 PASS
# 获 lead 批准后（仅单次、单 variant）：
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py --run --confirm-window --variant s1c_a
```

- 历史 `device_verified`：S1=FAIL、S1b=FAIL、K2/K4=未跑且冻结；S1c 未跑且未登记（待 §14.5 guard 登记/审查）。冻结后 `--check` 输出 `PIN s1/k2/k4/s1b/s1c_*` 匹配、`GUARD STRICT` 按上；无 adb。

## 12. S1 设备 FAIL 根因分析（离线，2026-12-23）

### 12.1 窗口事实（来自 lead m01001 与 evidence）

- S1：runner rc=0，`instantiate=0.306 ms`、`launch/sync=18.160 ms`，无 `StreamSync`/`DeviceSync` 错误；输出 2048 B 与 expected 不符：got sha `53f99e62…`、want `ecf96604…`；512 个 f32 中 511 个不同（仅 idx0 同为 0）；out 含 57 个 NaN，其余量级随机（如 -5.56e7、-6.35e-11、32.5、-2.99e34）。设备健康、cleanup 正常，无重试。证据：`artifacts/xmnpu/p2gemm_static/evidence_s1_20261223_132648/`。
- K2/K4 未跑；guard §9.49 已将 S1/K2/K4 冻结为 `DEVICE_FAILED`。

### 12.2 关键发现：TMA setup 的 `f00`/`f10` 与 box 行数强相关

- stock unary（144 词，真机 PASS，A/C box 512×8）：`A_SETUP` 的 `f00` low=`0x1700c`；`C_SETUP` 的 `f10` low=`0x100c`。
- DemoAdd（112 词，真机 PASS，A/B/C box 512×1）：`A_SETUP` 的 `f00` low=`0x1b010`、`B_SETUP` 的 `f00` low=`0x10`、`C_SETUP` 的 `f10` low=`0x1006`。
- v4 `static2`（box=2，stock unary 8 行 setup）→ rc=0 但输出错；v4 `geom8`（box=8，但带计数循环）→ FAIL（冻结，具体 rc/Sync 未在 v5 表细列；cleanup2 为 StreamSync=14）；v5 `static8`（box=8，静态、无回边）→ **PASS**；TileIR v1（DemoAdd 1 行 setup，box=1，dispatch=R）→ **PASS**。
- S1/S2 沿用 stock unary 的 `A_SETUP`/`C_SETUP`（8 行 setup），但 plan 是 A box=4、C box=1（S1/K2）或 A box=5、C box=1（K4）。`f00`/`f10` 的打包字段尚未完全解码（`notes/xmnpu-isa-draft.md`），但上述对照显示它们与 box 几何强相关（很可能编码行数/步长）；**setup 与 plan 的 box 行数不一致**是 S1 错输出的首选根因，而不是删回边本身。
- 这解释了为什么“去循环”的 v4 static2 和 S1 都错，而“保留 8 行 box”的 v5 static8 PASS；S1 没有隔离循环变量（它同时改了 box 几何），因此不能据此判定 P-G1 FAIL 是否来自计数循环。

### 12.3 次要假设（按优先级）

1. **box 几何不匹配（首选）**：见 12.2。可证伪预测：用 stock unary 8 行 box（A/C box=8、输出 8 行、仅核 row0）且 body 用 S1 的静态 `MUL/ADD`，应 PASS；或用 DemoAdd 1 行 setup + box=1 的 TileIR v1 配方，也应 PASS。
2. **A_SETUP 的 8 行搬入覆盖了 S1 的 B 窗口（0x2000）**：S1 的 A box=4 只分配 0x0..0x2000，但 8 行 setup 可能搬 0x0..0x4000，覆盖 0x2000..0x4000；S1 的 B 数据就在 0x2000 起（v4=0x800、v5=0），若被覆盖则 A 行 1 不是预期值，MUL/ADD 结果随机/NaN。这与输出随机量级/NaN 一致。可证伪预测：改用 8 行 box（0x0..0x4000 A，B 放 0x4000 起或按 8 行布局）后输出恢复。
3. **`.dsmem` 符号缺失**：S1/K2/K4 无 `llvm.xmnpu.kernel.<name>.dsmem` 符号（`k.dsmem=0`），但 `.k_abi w0` dsmem=128、loader 不读该符号（`notes/xmnpu-loader.md`），且旧 K1-K3 同样缺失；guard review 认为非根因。若新探针仍缺符号且 PASS，可最终排除。
4. **count read/s250 副作用**：S1 保留 word8 count read（写 s250）但不用；与 P-G1 相同。若 8 行 box 新探针仍 FAIL，再对照去掉 count read 的版本。
5. **C_SETUP/box=1**：C box=1 与 8 行 C_SETUP 不匹配，可能 TMA store 写 8 行/越界；同样需改 C box=8（输出 8 行）或 DemoAdd 1 行 setup。

### 12.4 下一步建议（需 lead 决策/登记）

- **不要重试 S1/K2/K4/S1b**（已冻结）。
- 新探针 **S1b（建议）**：保留 stock unary prologue/count read/A_SETUP/C_SETUP + 静态 `MUL/ADD` body（无回边），但把 plan/输入/输出改成 **stock unary 8 行几何**（A box=8、C box=8、输出 8×512；输入按 8 行布局，检查 row0 或全部 8 行）。这是“只改回边、不改几何”的干净对照，可同时验证 12.3-1/2/5。
- 或 **S1c**：DemoAdd 1 行 setup + v1 风格（A box=1、B box=1、C box=1、dispatch=R），但外积需要 a 与 B 两行，需先设计 2 行 box 的 setup 或把 a/B 合并到 1 行（不推荐，未验证）。
- 任何新 ELF/plan 都需新 SHA、重新登记（lead/kc-guard2）后才可申请窗口；单次、持锁、`timeout 30`、健康检查、FAIL 即冻结不重试。

### 12.5 参考语义错误：`simulate_s` 与内核实际数据通路不一致（lead 审查发现，2026-12-23）

- **错误**：`tools/xmnpu_p2_gemm_static.py` 的 `simulate_s` 把 A row0（`x[0,k]`）当成标量，再与 B row（`x[1+k,i]`）逐 lane 相乘（`np.multiply(x[0, idx], x[1 + idx])`，标量广播）。但 `602/00 MUL mode=1` 是 **vreg/vreg elementwise**：`a00 T=4` 取到 B row 整行 512 lane 的 v2，`a00 T=5` 取到 A row0 整行 v3，`MUL v2=v2*v3` 逐 lane 相乘。P-G1/S1 的真实语义是 `out[0,i] = x[0,i] * x[1,i]`，不是 `x[0,0] * x[1,i]`。
- **影响**：S1 输入 row0 并非常量（seed 20261222 随机 + 边界值），旧 `simulate_s` 与真实 elementwise 参考在 512 lane 中 **511 lane 不同**。因此 S1 的 `expected`（`ecf96604…`）是错误参考生成的，**不能作为真机正确性判据**；S1 真机 got `53f99e62…` 与 expected 不同，不能仅凭这一点证明内核错。
- **但不能仅用“参考错”解释 FAIL**：S1 真机 got 中出现 `-2.99e34` 量级、57 个 NaN 等，远非“expected 用标量参考”能解释；仍指向 TMA 搬运/几何问题（§12.2/§12.3）。
- **S2 的 expected 不可复用**：K=2/4 的 expected 同样基于标量参考；后续若要验证 K 项外积累加，必须用真实 elementwise 参考重做：`acc=+0.0; for k: prod=rn(x[0]*x[1+k]); acc=rn(acc+prod)`，并重新登记 SHA。
- **S1b 已修正**：按真实 elementwise 路径重算 expected，并用 input row0 全 512 lane 常量 a 使 elementwise 与 `a*B` 外积等价；`test_s1b_semantics` 断言旧参考在 S1 输入上 511/512 lane 不同，作为该 bug 的回归证据。**S1b 已于 14:30 真机 FAIL（§14.1），本节保留作历史设计记录。**

## 13. S1b 几何匹配静态对照（离线设计；14:30 真机 FAIL、§9.51 冻结；历史）

### 13.1 目的与设计

S1 的 plan 用 A box=4/C box=1，而内核逐字沿用 stock unary 的 8 行 `A_SETUP`/`C_SETUP`（`f00=0x1700c`/`f10=0x100c`），见 §12.2。S1b 把几何对齐到已验证的 v5 static8/stock unary 基线，**只改 plan/buffer/input 与 kernel/module 名（使 ELF SHA 变化）**：

- **内核字逐字沿用 S1（80 词）**：stock unary prologue 0..7、word8 count read `0xD02FAF1300006004`（保留但不用于控制）、stock A_SETUP 9..33、marker 34、P-G1 init 35..44、单次外积 45..49（`a00 T=4`/`a00 T=5` + `sync low=0x7000` + `MUL` + `ADD`）、post 50..54（`a20 T=8` + `sync` + `sync7` + `sync3` + marker）、stock C_SETUP 55..78、EXIT 79。**无回边/无计数循环/无 `d02/13` 计数更新/无 `d4c/02`**。
- **A/C TMA box 改为 512×8**；input 8×512 f32（16384 B）、output buffer 8×512 f32（16384 B）；launch 不变 `block=512 dispatch=1 traversal=0 shared=0x20000`；args 为两条 TMA（A gid 0、C gid 1，`512,8,1`×3）+ `arg=u64:1`。
- **真实语义**：`a00 T=4` 取 A row1（B），`a00 T=5` 取 A row0（a），`602/00 MUL mode=1` 逐 lane。input row0 设为全 512 lane 常量 `a=-1.5`，row1 为 B（边界值 `-0.0`/`1e20`/`2.0`），使 elementwise 乘积等价于外积 `a*B`。rows 2..7 被 8 行 A box 搬入但内核不使用。
- **CPU 参考（独立 numpy，非 FMA）**：`acc=+0.0f; prod=rn(x[0]*x[1]); out[0]=rn(acc+prod)`；expected 仅 row0 2048 B。
- **只比较 `out[0:2048]`**；C box=8 的 TMA store 会把 SMEM rows 0..7 写出，但内核只计算 row0；output rows 1..7 未计算/未定义，**不比较、不得使用**，已写入 meta `geometry`/`compare` 与 contract。
- 与 S1 的差异（全部）：A box 4→8、C box 1→8、input 8192→16384 B、output 2048→16384 B、input row0 随机→常量 a、seed 20261222→20261225、CPU 参考标量→elementwise、expected 改为 row0 逐 lane 参考、kernel/module 名变化（新 SHA）。内核字/ABI/arg/C_SETUP 不变。
- 与 static8 的差异：word8 count read vs `d44` early-exit；body 80 词单外积 vs 144 词 8×ABS→ADD；ABI `vreg=10`/3-arg `000302030403` vs `vreg=11`/4-arg `0003020304020502`；其余 prologue/A_SETUP/C_SETUP/box 8 行/buffer/launch 相同。`.dsmem` 符号仍按 S1 缺失（`k.dsmem=0`，`.bss=0x20000`），见 13.5 风险。

### 13.2 产物与 SHA-256（`artifacts/xmnpu/p2gemm_static/s1b/`）

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `probe_ProbeGemmOuterStaticK1bF32_b9c8850e50.elf` | 2104 | `b9c8850e5060463022b9866e01b52f06fa2c373b452e4d164a6b6ba8b00cc233` |
| `gemm_static_s1b.xkg` | 582 | `1d0d0f7d5cf87d85408448dda6b69b6f93ca148db7342bdb60cea831ac476ce3` |
| `gemm_static_s1b.input.bin` | 16384 | `a25dab543f73171a4241f0f341390e3b30f9546e40bc317f55ae9ad5ce572130` |
| `gemm_static_s1b.expected.bin` | 2048 | `6d7cef740ecc2365f28781f299c443cfa8b6c6e5fd45207694c4a3b09b48c181` |
| `meta.json` | 10127 | `1701668add276a59c200cdd6f3f9b1d970e625c2be70e83e67667dfa3d761f2a` |
| `SHA256SUMS` | 463 | `8d1b93221f94b8aced9b0d2f01248fb41a06e5ca8aeb18833066773d0043b578` |

- ELF：2104 B，80 词 text（640 B），`.bss=0x20000`，ABI `1c0a00012026000018000000`（sreg=28/vreg=10/dsmem=128 units/control=0x2620/mode=0x18），arg `000302030403`，info `000000000000000007000000`，kernel `ProbeGemmOuterStaticK1bF32`，module `probe_p2_gemm_static_s1b.mida`。
- plan 绑定：`buf inp 16384 zero`、`buf out 16384 zero`；单 node；`arg=u64:1`；无 `arg=u32`。
- `meta.json` 含 `geometry`（A/C box 8、input/output rows 8、computed/compared rows `[0]`、undefined rows 1..7、kernel A rows used `[0,1]`/loaded unused `[2..7]`、tma_store_rows 8）、`compare`（rows `[0]`/bytes 2048）、`differences_vs_S1`、`differences_vs_static8`、`contract`。

### 13.3 逐词对照结论（S1b vs S1 vs stock/static8）

| 区段/字段 | S1b | S1 | stock unary / v5 static8 |
|---|---|---|---|
| words[0:8] | stock unary prologue | 同 | 同 |
| word8 | count read `0xD02FAF1300006004` | 同 | `d44` early-exit `0xD44F7F0200000017` |
| words[9:34] | stock A_SETUP | 同 | 同 |
| word34 | marker `0xD4C00F0600000000` | 同 | 同 |
| words[35:44] | P-G1 init 10 词 | 同 | static8: movi v10=1.0 + stock body |
| words[45:49] | 单次外积 5 词（`a00 T=4/T=5`、sync low=0x7000、MUL、ADD） | 同 | stock unary 8 行 body / static8 8×ABS→ADD |
| words[50:54] | post（`a20 T=8`、sync、sync7、sync3） | 同 | stock unary 8 行 store / static8 8 行 store |
| words[55:78] | stock C_SETUP 24 词 | 同 | static8 `words[107:131]` 相同 |
| word79 / 长度 | EXIT / 80 词 | 同 | stock/static8 144 词 |
| ABI / arg | `vreg=10` / 3-arg `000302030403` | 同 | static8 `vreg=11` / 4-arg `0003020304020502` |
| plan A/C box | 512×8 / 512×8 | 512×4 / 512×1 | stock/static8 512×8 / 512×8 |
| input/output buffer | 16384 / 16384 B | 8192 / 2048 B | static8 16384 / 16384 B |
| `.dsmem` 符号 | 缺失（`k.dsmem=0`，`.bss=0x20000`） | 同 | stock/static8 有（`k.dsmem=0x20000`） |

结论：S1b 是“只改几何/输入、内核字与 S1 逐词相同”的对照。若 S1b 真机 PASS，支持 S1 FAIL 来自 box 几何/搬运而不是回边本身；若 FAIL，则几何不是唯一原因（下一步 S1c：去掉 count read 或补 `.dsmem` 符号，保持其余不变）。

### 13.4 本地验证证据

```bash
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static.py --emit-s1b
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static.py   # 当前 728/728 PASS（后增 S1c；S1b 107 检查）
tools/mlvenv/bin/python tools/test_xmnpu_guard.py            # 184/184 PASS
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py        # 65/65 PASS
```

- S1b 专属 107 检查：结构/负例/ELF/语义/plan/产物/contract（见 §5 末）。
- 结构负例：25 词 + 13 plan；`s1b_check_plan` 拒绝 A box=4、C box=1、buffer 4/1 行、u64 变值/缺失、u32、dispatch/shared 变值、错 ELF/kernel、缺/多 node、多 buf。
- 语义证据：S1 旧 `simulate_s` 与真实 elementwise 参考在 S1 input 上 **511/512 lane 不同**；S1b input row0 常量 a，两者在 512 lane 全一致；`test_s1b_semantics` 已断言。
- 旧族未动：S1/K2/K4 的 ELF/plan/input/expected 与 §2 冻结 SHA 一致（`test_s_artifacts`/`test_s_elf` 仍过）。

### 13.5 guard 登记信息与风险

- **guard 状态（历史）**：登记前 `guard strict` 为 `FAIL errors=12`；随后 lead 登记（§9.50），14:30 单次窗口 FAIL 后移入 `DEVICE_FAILED_*`（§9.51，ELF errors=13/plan errors=15）。**S1b 已冻结，禁止 `--run`**；以下保留为审查/窗口历史记录。当前状态见 §7、§14。
- 登记所需：ELF `b9c8850e5060463022b9866e01b52f06fa2c373b452e4d164a6b6ba8b00cc233`；plan `1d0d0f7d5cf87d85408448dda6b69b6f93ca148db7342bdb60cea831ac476ce3`；template `gemm_probe_static_s1b_f32`；contract 见 `meta.json["contract"]`（无回边/无 `d02/13` 计数更新/无 `d4c/02`/无 `d44`/`d54`；A/C box 8 行；input/output 8 行；仅比较 row0；负例测试 `test_s1b_negatives`）。
- 风险：
  1. `.dsmem` 符号缺失与 S1 相同（`k.dsmem=0`），static8/stock 有该符号；loader/guard review 认为非根因（读 `.k_abi w0`），但这是 S1b 与 static8 的残余差异。若 S1b 仍 FAIL，优先做“补 `.dsmem` 符号”的 S1c 对照。
  2. word8 count read 保留（写 s250 但不用于控制），与 S1/P-G1 相同；若几何修正后仍 FAIL，做“去掉 count read”的对照。
  3. C box=8 的 TMA store 写 output rows 1..7（未定义）；只比较 row0；下游不得使用 rows 1..7。
  4. 未上真机；S1/K2/K4 仍冻结，不能重试。S1b 窗口应单次、持锁、`timeout 30`、健康检查，FAIL 即冻结不重试。
- 建议窗口命令（**未执行**；由 lead 在审批后执行；**登记前 `--check` 预期 FAIL，登记后须 PASS 才可申请窗口**）：

```bash
# 本地检查（当前未登记 → 预期 GUARD STRICT s1b FAIL/PENDING, rc=1；
# 登记后必须 LOCAL CHECK PASS 才可申请窗口）
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py --check --variant s1b
# lead 批准后的单次窗口（登记前禁止；单次/持锁/timeout 30/健康前后/清理/不重试）
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py --run --confirm-window --variant s1b
```

- 脚本内 runner 参数（自动生成；buffer 名为 `inp`/`out`，不是 `a`/`c`）：`../xmnpu_kgraph_run --plan gemm_static_s1b.xkg --elf-dir . --in-file inp:gemm_static_s1b.input.bin --out-file out:out_s1b.bin`；`timeout 30`、`--out-file` dump 16384 B 全输出，只比较 `out[0:2048]` 与 expected（sha `6d7cef74…`），rows 1..7 不比较。
- 窗口脚本已支持 s1b：pins/meta/plan/语义契约校验、`--check` 默认包含 s1b、`--run` 仍只允许单 variant 且缺 `--confirm-window` 拒绝；S1/K2/K4 继续由 §9.49 frozen 门拒绝，S1b 登记前 guard strict 不 PASS 时 `--run` 拒绝且不触 adb。

### 13.6 复现

```bash
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static.py --emit-s1b
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static.py
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
```

- 发射到其他目录：`--emit-s1b --s1b-out-dir <dir>`；列出：`--list-s1b`。
- 所有 S1b 文件均由 `--emit-s1b` 确定性生成；SHA 见 §13.2/§13.5。

### 13.7 独立审查索引（kc-guard3，2026-12-23）

- 审查报告：`notes/xmnpu-guard-review-gemm-s1b.md`（独立离线复核；未触设备/未改 guard/未 commit）。
- **结论：可登记为 `device NOT RUN` 离线候选。** 未登记 ELF strict FAIL errors=12（仅 policy：sync×10 + ctrl×2）；登记 ELF SHA 后 strict PASS（errors=0，waived=12），`--no-waiver` 仍 FAIL errors=12。plan 未登记 FAIL errors=12；登记 ELF 后 plan 默认 PASS。
- ~~待 lead 登记~~：lead 已登记（§9.50）；14:30 单次窗口 FAIL 后 ELF `b9c8850e…`/plan `1d0d0f7d…` 移入 `DEVICE_FAILED_*`（§9.51）。原登记索引保留供审计。
- 窗口前必须保持：device 脚本 pin ELF/plan/input/expected SHA；只比较 `out[0:2048]`（row0）；rows1..7 未定义；A/C box 512×8、buffer 16384、`shared=0x20000`；S1/K2/K4 继续 frozen，不因 S1b 登记而复跑。
- 审查限制：`a00 T` 的广播/整行语义仍有文献冲突，S1b row0 常量使两种解释 expected 相同，故 S1b 只能作几何对照、不能单独裁决 §12.5；`.dsmem` 符号缺失同 S1；word8 count read 保留；guard 不校验 plan 几何/arg 且 plan waiver 可掩蔽未登记 ELF 的 policy findings（窗口脚本 pin 为必需防线）。
- **结果回填**：S1b 已于 2026-12-23 14:30 单次真机 FAIL 并冻结（§14.1）；上述窗口命令仅作历史。S1b 失败后 lead 启动 S1c 三路最小对照（§14）。

## 14. S1b 真机 FAIL 与 S1c 三路最小对照（离线完成，未登记/未上真机，2026-12-23）

### 14.1 S1b 单次窗口结果（14:30，FAIL，guard §9.51 冻结）

- 窗口：2026-12-23 14:30:49，`--variant s1b`，单次；runner 命令 `--plan gemm_static_s1b.xkg --elf-dir . --in-file inp:gemm_static_s1b.input.bin --out-file out:out_s1b.bin`；证据 `artifacts/xmnpu/p2gemm_static/evidence_s1b_20261223_143049/`。
- runner rc=0、instantiate 0.234 ms、`LaunchGraphAsync=0 StreamSync=0 DeviceSync=0`（38.876 ms）；`guard strict PASS waived=12`；health 前后 boot_id 均为 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、uptime `470422.68→470423.22 s`、uid=0；cleanup 成功；attempts=1、retry=false。
- **输出错**：拉回 16384 B；row0（比较的 2048 B）SHA `40014d20280f638fefe1cb84fbea558137235a38e8bfd076ccd996371ecc6cb6` ≠ expected `6d7cef740ecc2365f28781f299c443cfa8b6c6e5fd45207694c4a3b09b48c181`；512 个 f32 中 511 个与 expected 不同（仅 idx0 同为 0.0）；out 含 6 NaN、35 +inf、19 -inf（60 个非有限），rows1..7 全 0（row0 仅 471 个非零）。
- **结论**：A/C box=512×8、3 个 TMA 描述符、`a00 T=4/T=5`、`MUL/ADD`、`a20 T=8`、8 行 C TMA store 的“几何已匹配”版本仍错，**§12/§13 的“box 8 行即 PASS”假设被证伪**。S1b 的 ELF `b9c8850e…`/plan `1d0d0f7d…` 已由 lead 在 guard §9.51 移入 `DEVICE_FAILED_*`；禁止再跑。
- 与 PASS 的 v5 static8 的差异：① S1b 3 参数（`u64:1@slot4`）/vreg10/80 词/无 stock cleanup；② 数据体为 2×a00（`T=4/5`）+`MUL`/`ADD`，而 static8 是 stock unary 的 8×a00（`T=0..8`）+8 次 `ABS`→`ADD`、144 词/4 参数 `u32:0@slot4,5`/vreg11；③ S1b 仍保留 word8 count read。三个剩余候选因子依次由 S1c 对照隔离。

### 14.2 S1c 设计与三路对照（lead m01959/m02099）

- 全部无回边/无计数循环/无 `d02/13 0xC004`/无 `d4c/02`，A/C box 均为 512×8、`block=512 dispatch=1 traversal=0 shared=0x20000`、无 cleanup 变化以外写入；每路独立新 kernel/module/plan SHA，不改旧产物。
- **`s1c_a`**（参数布局对照）：v5 static8 的 144 词核体**逐词不变**（8 行 `y=x+1`、word8=`d44`、stock cleanup）；仅 `k_arg` 由 `0003020304020502`（A@0,C@2,u32@4,u32@5）改为 `000302030403`（A@0,C@2,count u64@4），plan arg 改为 `arg=u64:1`；ABI vreg11/box/buffer a,c 不变。input/expected 与 static8 逐字节相同（16384 B）。→ 隔离“3 参数/u64@slot4/plan 计数绑定”单独是否破坏 stock 骨架。
- **`s1c_b`**（word8 count read 对照）：v5 static8 144 词仅 **word8** `d44F7F0200000017`→`D02FAF1300006004`；`k_arg`/plan 仍为 static8 的 4 参数 `u32:0 u32:0`、vreg11、box、input/expected 全部不变。→ 隔离“word8 读 u64 count@s250”单独是否破坏（即使 4 参数槽 4/5 都有效）。
- **`s1c_c`**（数据体对照）：stock unary 144 词骨架（stock prologue、word8=`d44`、stock A_SETUP、4 参数 `u32:0 u32:0`、stock cleanup 102..105、stock C_SETUP/EXIT）换入 S1b 的 20 词数据体（init 35..44 + 2×a00 `T=4/5` + sync + MUL + ADD + a20 + sync + sync7 + sync3 + marker）并 NOP padded 到 144 词；ABI vreg11/box 8 行。input/expected 同 S1b（`row0 elementwise row0*row1`，expected 2048 B），脚本只比较 `out[0:2048]`、要求全输出 16384 B。→ 隔离“S1b 数据体（2×a00 + MUL/ADD）放在已验证的 stock 4 参数/cleanup/word8=`d44` 骨架中”是否出错。
- 语义：a/b 为 8 行 elementwise `y=rn(x+0.0+1.0)`（逐字节与 static8 同）；c 为 8 行 `row0` 的 `acc=+0.0f; out=rn(acc+rn(x[0]*x[1]))`（与 S1b expected 同，仅比较 row0）。

### 14.3 产物与 SHA-256（`artifacts/xmnpu/p2gemm_static/s1c/{a,b,c}/`）

| 变体 | 文件 | 字节 | SHA-256 |
|---|---|---|---|
| a | `probe_ProbeGemmStaticS1cAArgsU64F32_bd45184a87.elf` | 2712 | `bd45184a87ca7bec66501e337d0cd9444342bbc2894e5ac32bb5737adffd0d9a` |
| a | `gemm_static_s1c_a.xkg` | 471 | `64455650786f2ef19c072f68962bfdfd12b2d2b3a83fbbe9b23830c5951db651` |
| a | `gemm_static_s1c_a.input.bin` | 16384 | `927d0b929015dad769ea360c3e09b6ec0e1d1be35d5aa2559b3538c8b0474c3c` |
| a | `gemm_static_s1c_a.expected.bin` | 16384 | `06d97fbc5c9698c9995feab6fb49f7679391a8285510e8a67efad92f5f44df2f` |
| a | `meta.json` | 9018 | `ea4736182f455cc007a27fe8792e6dc6b54987ce804ecc7e16ef464fb3704c41` |
| b | `probe_ProbeGemmStaticS1cBCountReadF32_9991c0f115.elf` | 2720 | `9991c0f115af268633e47fa2fc22282c0a539fcbe90bf10d68cd1609a31a97e4` |
| b | `gemm_static_s1c_b.xkg` | 482 | `ec5fbf76642f57546057dd32f34dd5c2697070af9c2108c97a96095dc6d86c1c` |
| b | `gemm_static_s1c_b.input.bin` | 16384 | `927d0b929015dad769ea360c3e09b6ec0e1d1be35d5aa2559b3538c8b0474c3c` |
| b | `gemm_static_s1c_b.expected.bin` | 16384 | `06d97fbc5c9698c9995feab6fb49f7679391a8285510e8a67efad92f5f44df2f` |
| b | `meta.json` | 8549 | `05a4695338f06f368d2b44b6f897417cdeb5ebc38ee982870a6db77c4d045844` |
| c | `probe_ProbeGemmStaticS1cCBodyOnlyF32_9a471c35e9.elf` | 2712 | `9a471c35e9b46dec3a2b4f69270741c5c016185806f2edd65aee053c1e8723c8` |
| c | `gemm_static_s1c_c.xkg` | 485 | `be9fe55940517af659cc00bc760a95ea169e5d5233f4d2adf119078b8520e6fd` |
| c | `gemm_static_s1c_c.input.bin` | 16384 | `a25dab543f73171a4241f0f341390e3b30f9546e40bc317f55ae9ad5ce572130` |
| c | `gemm_static_s1c_c.expected.bin` | 2048 | `6d7cef740ecc2365f28781f299c443cfa8b6c6e5fd45207694c4a3b09b48c181` |
| c | `meta.json` | 9562 | `30cd2995f8f2047817fb73248f7cf5c1c08b55967fdfd66285e1776796cb6c40` |

- 各目录 `SHA256SUMS` 为最终清单（含 5 个文件）；ELF/plan/kernel 名均新、互不重名；a/b/c 的 ABI、`info`、`.bss=0x20000`/`.dsmem` 符号见 meta（vreg11、control 0x2620、`.dsmem` 符号存在）。a/b 的 `k_arg` 分别为 `000302030403` / `0003020304020502`；c 为 `0003020304020502`。
- **元数据修正**：初版 c 的 `differences_vs_static8` 误抄 b 文案；已改为准确的三路描述并重新发射（c meta `30cd2995…`，9562 B；c `SHA256SUMS` `ab5d5742…`；a/b 未变），并新增 3 条差异文案断言（`s1c.art.{a,b,c}.diffs_vs_static8`）。device 脚本的 s1c_c meta pin 已同步 `30cd2995…`。
- plan：a `tma:a`/`tma:c` box `512,8,1` + `u64:1`；b/c 同 box + `u32:0 u32:0`；全部 `buf a 16384 zero`/`buf c 16384 zero`、launch 相同。
- 逐词：a = static8 全部 144 词（仅 kernel/module 名、k_arg/plan 变动）；b = static8 全部 144 词除 word8；c = `stock[0:35] + S1b[35:55] + stock[102:106] + stock[106:130] + [stock[130]] + NOP×60`（144 词）。三者均无 `d02/13 0xC004`、`d4c/02`、`s12/s13` reset。

### 14.4 guard 登记信息与风险

- **未登记（kc-elem 未改 `tools/xmnpu_guard.py`）**：3 个新 ELF/plan 不在 `REVIEWED_P1_ELF_SHA256`/`BASELINE_PLAN_SHA256`；`guard strict` 当前：a/b FAIL errors=18（`ISA_CTRL_UNVERIFIED d4c/06`×2 + `ISA_SYNC_UNVERIFIED d60/01 b5l=1 low=0`×16），c FAIL errors=12（同前者×2 + ×10）。按 §13.7 同类审查预期登记 ELF 后仅余 waiver（需 lead/guard 复核）；**登记前禁止 `--run`**。若登记，新登记对象为 `bd45184a…`/`64455650…`、`9991c0f1…`/`ec5fbf76…`、`9a471c35…`/`be9fe559…`（a/b/c 顺序）。
- 三路都沿用 stock unary sync 形态（`d60/01 b5l=4 low=0x7000`、`sync7`、`sync3`、`d4c/06` marker、`d44`），不是 TileIR 的 low=0 配方；当前都是离线候选。
- **关键风险/解读**：① 若 a FAIL → 3 参数/u64@slot4（连同 plan `arg=u64:1`）本身会破坏 stock 骨架（与 S1b 的 arg 布局同因子）；若 a PASS → 排除该因子。② 若 b FAIL → word8 count read 单独即有害（`d02/13` 在 TMA 设置前）；若 b PASS → 排除（S1b 的 count read 本身无害）。③ 若 c FAIL → S1b 数据体（2×a00/MUL/ADD 或 a00 `T=4/5`）在已验证骨架上仍错；若 c PASS → S1b 失败来自它与 static8 的其余骨架差异（3 参数/无 cleanup/word8 count read），须结合 a/b 判读。④ a/b 与 static8 的 `k_arg` 字节、plan arg 数不同（a）或 word8 不同（b），三者互不替代；每路只作一次单窗口。
- 语义/比较：a/b 与 static8 expected 逐字节一致，c 与 S1b row0 expected 逐字节一致；c 只比 row0，rows1..7 未定义（SMEM 未计算）。所有输入/expected 已持久化，无动态生成。
- 新探针仍受 §12.5 `a00 T` 语义歧义影响；S1c 用 static8/S1b 真实参考逐字节判读，不能把旧 S1/S2 `simulate_s` 期望当作正确性依据。
- 窗口建议：待 lead/kc-guard3 对上述新 SHA 出独立审查并登记；一次仅选一个 variant（建议先 a 后 b 再 c，逐次由 lead 批准）、单次、持锁、`timeout 30`、健康前后检查、清理、任何异常/失败立即归档并冻结、不重试；若某路 PASS 也只能作为消融证据，不改变 S1/S1b 已冻结结论。

### 14.5 本地验证（2026-12-23，纯本地，无 adb/push）

- `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static.py` → **728/728 PASS**（含 S1c 的 ELF/plan/meta/input/expected 字节、逐词结构、99 个旧负变异 + S1c 负例、语义、合同、旧族未覆盖、3 条 meta 差异文案）。
- `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static_device.py` → **57/57 PASS**（mock 全部 adb；覆盖 S1c SHA pin/meta/plan/contract、未登记拒绝 `--run`、a/c 成功解析、c row0 不符失败、S1b/S1/K2/K4 frozen 拒绝；无设备调用）。
- `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → **184/184 PASS**；`tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` → **65/65 PASS**。
- `tools/xmnpu_p2_gemm_static_device.py --check --variant s1c_a|s1c_b|s1c_c` 当前均 rc=1（预期未登记）：`GUARD STRICT ... FAIL/PENDING`，errors=18/18/12；无 adb；S1b `--check` 仍因 §9.51 frozen rc=1。
- 复现生成：`tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static.py --emit-s1c`（或分别 `--emit-s1c-a/--emit-s1c-b/--emit-s1c-c`；`--list-s1c`）；设备脚本未来窗口命令仅待登记批准后执行（见 §11）。

### 14.6 独立审查索引（kc-guard3，2026-12-23）

- 独立审查报告：`notes/xmnpu-guard-review-gemm-s1c.md`（sha256 `839da50f7c52d26feb3679889dc67acbbcf48aa252d897b1d75613b268d5c26f`，216 行）。
- 结论：a/b/c 三路离线可登记（device NOT RUN）；a/b guard strict errors=18、c errors=12，均 policy-only，无 hard；建议窗口 a→b→c；c 的 `a00 T=4/5` 语义与 rows1..7 未定义为 device-only risk；未登记/未触设备。
- 登记建议：ELF `bd45184a…`/`9991c0f1…`/`9a471c35…` 入 `REVIEWED_P1_ELF_SHA256`；plan `64455650…`/`ec5fbf76…`/`be9fe559…` 入 `BASELINE_PLAN_SHA256`；不加入 `DEVICE_FAILED_*`；loop8/S1b 不变。
- 需修正文字：lead 消息“a/b 4 u32 args”“c y=B*(x+1)”与产物不符（a 3 参数 u64:1；c row0*row1）；notes §14.4 sync 形态描述不完整；a/b meta semantics 文案 `602/01` 与实际 `602/33` 不一致（描述性）。
