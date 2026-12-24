# xmnpu P-G1-S1/S2 无回边静态展开 GEMM 探针（离线）

> 日期：2026-12-23；状态：**S1/K2/K4 与 S1b、S1c_b、S1c_c、S1f 均已冻结（真机 FAIL：§9.49/§9.51/§9.54/§9.55/§9.57）；S1c_a、S1d 真机 PASS（§15.1/§17.1，已登记保持）；S1e 未跑；S1g 后补真机单窗 PASS（2026-12-24 08:49，§19）；S1h 已离线发射、18:40 由 lead 登记（guard §9.58、`notes/xmnpu-guard-review-gemm-s1h.md`），并于 18:42:41 真机单窗 PASS（§17.8，evidence `evidence_s1h_20261223_184241`）；kc-elem 未触设备/adb/push，未改 guard，未 commit**。
> 主交付按 lead m00600 与 `notes/xmnpu-p2-gemm-probe.md` §9：**S1（K=1，无回边/无计数循环）** 与 **S2（K=2/4，固定偏移静态展开）**。
> S1b 追加交付（lead m01283/m01331）：`artifacts/xmnpu/p2gemm_static/s1b/`、`tools/xmnpu_p2_gemm_static.py`、`tools/test_xmnpu_p2_gemm_static.py`、本文件 §13。
> S1c 追加交付（lead m01959/m02099）：`artifacts/xmnpu/p2gemm_static/s1c/{a,b,c}/`、同一生成器/测试、设备脚本/设备测试，本文件 §14。
> S1d–S1g 追加交付（lead m02343/m02873）：`artifacts/xmnpu/p2gemm_static/{s1d,s1e,s1f,s1g}/`、同一生成器/测试、设备脚本/设备测试，本文件 §15；S1h 追加交付（lead m03152）：`artifacts/xmnpu/p2gemm_static/s1h/`、同一生成器/测试、设备脚本/设备测试，本文件 §17。
> 写范围：`artifacts/xmnpu/p2gemm_static/{s1,s2,s1b,s1c,s1d,s1e,s1f,s1g,s1h}/`、`tools/xmnpu_p2_gemm_static.py`、`tools/test_xmnpu_p2_gemm_static.py`、`tools/xmnpu_p2_gemm_static_device.py`、`tools/test_xmnpu_p2_gemm_static_device.py`、本文件。
> 本文件不替代 P-G1/v3a/v4/旧 S1 的冻结记录；那些 SHA 均未覆盖、未改登记。

## 0. 结论速览

- **最新（§19，2026-12-24 08:49；S1g 后补）**：**S1g 真机单窗 PASS**（evidence `evidence_s1g_20261224_084903`）：static8 保留 word8 `d44` 后，在 A_SETUP 后插 `d02/13 0x6004` count read，全 8 行 16,384 B 与 expected 逐字节一致（out/expected sha `06d97fbc…`）。结合 S1f（仅 d44→NOP FAIL）与 S1c_b（d44 被 count read 替换 FAIL），**S1c_b 的失败来自 word8 d44 缺失/替换，而非 count read 指令本身**；但 count read 置于 A_SETUP 前、非零 count、分支/回边、zero-trip guard、TMA 循环体仍未验证（§19）。
- **（§17 历史；S1d/S1f 真机后）**：S1d 真机 PASS（17:57:29，1.477 ms，row0 `6d7cef74…` == expected；S1c_c 仅 word47 low 0x7000→0 即修复）⇒ **H1 成立**；S1f 真机 FAIL（17:58:01，37.868 ms，4096×1.0，已冻结 §9.57；static8 仅 word8 d44→NOP）⇒ **word8 d44 是 A load/控制流必需**，H2 的“count read 本身”解释被否定；S1e 未跑；S1g 后补 PASS（§19）。**S1h** 已离线发射（S1d 骨架 + 7 组 a20 写回 rows1..7，176 词，expected 16 KiB 全 8 行独立 numpy），**18:40 已由 lead 登记（guard §9.58；`--check` 应 PASS）**，未上真机。机制、证据与未决见 §17。
- **S1d–S1g 单变量探针（§15.4–§15.8）**：S1d = S1c_c 仅 word47 load-wait low 0x7000→0，真机 PASS（§17.1）；S1e = 同处→0x1000，未跑；S1f = static8 仅 word8 d44→NOP，真机 FAIL 冻结（§9.57）；S1g = static8 保留 d44、在 word35 插入 count read，后补真机单窗 PASS（2026-12-24 08:49，§19）。
- **S1 已完成**：保留 stock unary `prologue[0:8]`、**word8 = P-G1 u64 count read**、stock `A_SETUP`、`d4c/06` marker、stock `C_SETUP`/EXIT/NOP 对齐，删除 P-G1 words 50..55（2 个 step add、`s12/s13` reset、`d02/13 0xC004` 计数更新、`d4c/02` 回边），线性执行 1 次外积（`a00×2 + sync + MUL + ADD + a20 + TMA store`）。**无回边、无计数循环**。
- **S2 已完成**：K=2 与 K=4 固定偏移静态展开（同一套 5 词外积体重复 K 次，中间仅 2 词 `int add` 步进；无回边/无动态计数），仍写 1 行输出、在累加器上做 K 项求和。
- **S1b 已完成（离线设计 §13；14:30 单次真机 FAIL、§9.51 冻结，结果见 §14.1）**：与 S1 **逐词相同**的 80 词内核（无回边/无计数循环、保留 word8 count read），只把 plan 的 A/C TMA box 改为 **512×8**、input/output buffer 改为 8 行（16384 B），并把 input row0 设为全 512 lane 常量 a、row1 为 B；独立 numpy 按真实 elementwise 路径算 `acc=+0.0; prod=rn(x[0]*x[1]); out=rn(acc+prod)`。仅比较输出 row0（2048 B）；row1..7 由 8 行 C TMA store 写入未计算 SMEM，明确未定义/不比较。产物：ELF `b9c8850e…`、plan `1d0d0f7d…`、input `a25dab54…`、expected `6d7cef74…`、meta `1701668a…`。
- **逐词关系（可审计）**：`P-G1 words == S1[:50] + P-G1[50:56] + S1[50:] + [NOP]*10`；S1/S2 的 stock prefix/A_SETUP/C_SETUP/EXIT/ABI/arg/info 与 P-G1 逐项相等。唯一差异是回边/计数措辞与长度。S2 每段也与 S1/P-G1 逐词对齐。
- **本地验证（当前，含 S1h 离线发射）**：`tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static.py` → **1034/1034 PASS**；`tools/test_xmnpu_guard.py` → **184/184 PASS**；`tools/test_xmnpu_preflight.py` → **65/65 PASS**；`tools/test_xmnpu_p2_gemm_static_device.py` → **73/73 PASS**（mock 全部 adb，不触设备）；`--check --variant s1c_a|s1d` → rc=0 PASS；`--check --variant s1h` → rc=1（仅 guard strict PENDING，errors=19）；冻结族 S1/K2/K4/S1b/S1c_b/S1c_c/S1f fail-closed。无 adb。
- **CPU 预期**：K=1/K=2 expected 与 P-G1 冻结 `count1/count2` expected 逐字节相等；K=1 input 与 P-G1 input 逐字节相等；K=4 新增 5 行输入/新 expected，逐字节冻结。
- **已冻结**：S1 真机窗口 2026-12-23 13:26 FAIL（runner rc=0、`StreamSync`/`DeviceSync` 无错误，但输出与 expected 不符：got `53f99e62…`、want `ecf96604…`，512 个 f32 中 511 个不同，仅 idx0 同为 0）；lead 随后把 S1/K2/K4 的 ELF+plan 全部移入 `DEVICE_FAILED_ELF_SHA256`/`DEVICE_FAILED_PLAN_SHA256`（guard §9.49）。`guard strict` 现对三者均 FAIL（ELF errors=13；plan errors=3），**禁止再跑**；v5 static8（box=8）仍 PASS。
- **根因首选（历史快照，见 §12；**S1b/S1c 后已更新，最终见 §15.3**）**：S1 并非干净的“只去回边”对照——它沿用了 P-G1 的 **A box=4/C box=1**，而 stock unary 的 `A_SETUP`/`C_SETUP` 的 `f00`/`f10` 是按 **8 行 box** 编码的（`0x1700c`/`0x100c`；DemoAdd 的 1 行 box 是 `0x1b010`/`0x1006`）。v4 `static2`（box=2）同样错输出、v5 `static8`（box=8）PASS，当时支持“TMA setup 与 box 几何不匹配”而非回边本身；该假设已被 S1b（box=8 FAIL）与 S1c_a/b/c 证伪。S1 的 `.dsmem` 符号缺失已由 loader/guard review 解释为非根因（loader 读 `.k_abi w0`）。
- **参考语义修正（见 §12.5）**：S1/S2 的 `simulate_s` 把 `a00 T=4/5` + `602/00 MUL` 误当标量广播；内核实际是 512-lane elementwise，因此 S1/S2 的 expected 是错误参考，**不可作为正确性判据、S2 expected 不可复用**。S1 真机 got 出现 `-2.99e34`/57 个 NaN 仍指向几何/搬运问题，不能仅用 expected 错解释。S1b 已改用真实 elementwise 参考。
- **S1b 真机结果（14:30，FAIL，已冻结 §9.51）**：A/C box=512×8、stock 3 TMA 描述符/2 个 u32 槽改为 u64 count 的骨架仍输出错；runner rc=0、instantiate 0.234 ms、launch/sync 38.876 ms、无 StreamSync/DeviceSync；行 0 的 512 个 f32 中 511 个不符（仅 lane0 同为 0），got row0 SHA `40014d20…` vs expected `6d7cef74…`，行 1..7 全零；输出含 60 个非有限值（6 NaN、35 +inf、19 -inf）。**几何不匹配假设（box=8 即可）被证伪**；见 §14。
- **S1c 离线完成（§14；真机结果与冻结见 §15.1）**：三路最小对照（输入/expected 见 §14）——`s1c_a` = v5 static8 的 144 词（8 行 y=x+1）**核体逐词不变**，仅 `k_arg`/plan 改为 3 参数（A@0、C@2、u64 count@4）；`s1c_b` = static8 144 词**仅 word8** 改 count read（4 参数/plan `u32:0 u32:0` 不变）；`s1c_c` = static8/stock unary 144 词骨架（4 参数、word8 `d44`、cleanup 保留）换入 S1b 的 20 词数据体（2×a00+MUL+ADD），input/expected 同 S1b（只比 row0）。产物：a ELF `bd45184a…`/plan `64455650…`，b ELF `9991c0f1…`/plan `ec5fbf76…`，c ELF `9a471c35…`/plan `be9fe559…`。发射/审查时 a/b errors=18、c errors=12；**后续真机：a PASS、b/c FAIL 冻结（§9.54/§9.55），见 §15.1**。
- **未决**：① S1c 已由 lead 逐路执行：a PASS 已登记，b/c FAIL 并冻结；② S1/K2/K4/S1b/S1c_b/S1c_c/S1f 均已冻结，不再作为窗口候选；③ S2 语义与 §9 字面“输出 2/4 行”不同（本实现 1 行输出/K 项累加），见 §8；④ S1d 已 PASS、S1f 已 FAIL 冻结；S1h 已发射、待 lead/guard 审查与登记（§17.2），不得在未登记前运行；S1e/S1g 暂停未跑（§17.5）。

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

## 11. 设备窗口脚本（历史快照；当前 11 变体与 S1d–S1g 状态见 §15.7–§15.8）

脚本：`tools/xmnpu_p2_gemm_static_device.py`；测试：`tools/test_xmnpu_p2_gemm_static_device.py`。

> 本节保留 S1c 发射时（14:xx）的快照：当时 7 个变体、S1b 已 FAIL、S1c 未登记、设备测试 59 项。**当前（17:41）**：11 个变体、设备测试 68/68；S1c_a PASS 已登记，S1c_b/S1c_c 已冻结（§9.54/§9.55），S1d–S1g 已发射未登记（§15.5–§15.8）；`--check --variant s1c_a` PASS，`--check --variant s1d|s1e|s1f|s1g` 因未登记 guard strict PENDING 而 rc=1。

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

## 12. S1 设备 FAIL 根因分析（历史快照，2026-12-23；box 几何/仅去回边假设已被 S1b/S1c 证伪，最终结论见 §15.3）

### 12.1 窗口事实（来自 lead m01001 与 evidence）

- S1：runner rc=0，`instantiate=0.306 ms`、`launch/sync=18.160 ms`，无 `StreamSync`/`DeviceSync` 错误；输出 2048 B 与 expected 不符：got sha `53f99e62…`、want `ecf96604…`；512 个 f32 中 511 个不同（仅 idx0 同为 0）；out 含 57 个 NaN，其余量级随机（如 -5.56e7、-6.35e-11、32.5、-2.99e34）。设备健康、cleanup 正常，无重试。证据：`artifacts/xmnpu/p2gemm_static/evidence_s1_20261223_132648/`。
- K2/K4 未跑；guard §9.49 已将 S1/K2/K4 冻结为 `DEVICE_FAILED`。

### 12.2 关键发现：TMA setup 的 `f00`/`f10` 与 box 行数强相关（历史快照）

- stock unary（144 词，真机 PASS，A/C box 512×8）：`A_SETUP` 的 `f00` low=`0x1700c`；`C_SETUP` 的 `f10` low=`0x100c`。
- DemoAdd（112 词，真机 PASS，A/B/C box 512×1）：`A_SETUP` 的 `f00` low=`0x1b010`、`B_SETUP` 的 `f00` low=`0x10`、`C_SETUP` 的 `f10` low=`0x1006`。
- v4 `static2`（box=2，stock unary 8 行 setup）→ rc=0 但输出错；v4 `geom8`（box=8，但带计数循环）→ FAIL（冻结，具体 rc/Sync 未在 v5 表细列；cleanup2 为 StreamSync=14）；v5 `static8`（box=8，静态、无回边）→ **PASS**；TileIR v1（DemoAdd 1 行 setup，box=1，dispatch=R）→ **PASS**。
- S1/S2 沿用 stock unary 的 `A_SETUP`/`C_SETUP`（8 行 setup），但 plan 是 A box=4、C box=1（S1/K2）或 A box=5、C box=1（K4）。`f00`/`f10` 的打包字段尚未完全解码（`notes/xmnpu-isa-draft.md`），但上述对照显示它们与 box 几何强相关（很可能编码行数/步长）；**setup 与 plan 的 box 行数不一致**是 S1 错输出的首选根因，而不是删回边本身。
- 这解释了为什么“去循环”的 v4 static2 和 S1 都错，而“保留 8 行 box”的 v5 static8 PASS；S1 没有隔离循环变量（它同时改了 box 几何），因此不能据此判定 P-G1 FAIL 是否来自计数循环。

> **2026-12-24 校准（lead）**：上面的“与 box 行数强相关”只是早期跨模板经验观察，
> 现已降级为未证实相关。`notes/xmnpu-p2-tma-cfg-decode.md` 复核了 996 个三描述符
> (ELF,kernel) 引用（992 个可定位）：三描述符 setup 的 A/B/C `f00/f10` 固定为
> A `0x1b010`、B `0x10`、C `0x1006`，全部 `P3[1]=1`；且 gather store 的 box 行从
> 1 变到 128 时 `f10` 恒 `0x1a00e`（K=63/64 真机 PASS，K>64 是 kernel Y≤64 限制）。
> `f00/f10` 低字段语义仍未解码，2 描述符 8 行与 3 描述符 box1 的差异同时混合了
> 描述符数量/角色，不能据此推出三描述符 B box8 的 setup。AB2b blocker 维持。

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

> 时序说明：本节保留发射/审查当时的状态文字（S1c“未登记/未上真机”）。S1c 实际真机窗口（2026-12-23 16:09–16:10）结果、a 登记与 b/c 冻结（guard §9.54/§9.55）、以及后续离线根因复盘见 §15。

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

## 15. S1c 真机三路结果、离线根因复盘与 S1d–S1g 单变量探针（2026-12-23）

> 状态：**S1c_a 单次真机 PASS（已登记保持）；S1c_b、S1c_c 单次真机 FAIL 并由 lead 移入 guard `DEVICE_FAILED_*`（§9.54/§9.55），禁止再跑。** S1d/S1e/S1f/S1g 为 lead m02873 指示的后续离线单变量候选：**17:3x 已发射并离线验证，未登记、未上真机**；device `--check` 对四者均 fail-closed。本任务未改 guard、未登记、未触设备/adb/push、未 commit。

### 15.1 S1c 三路真机结果（lead 单次窗口，2026-12-23 16:09–16:10）

| variant | 证据目录 | runner 窗口 | 输出（16384 B = 8 行×512 f32） | 判定 |
|---|---|---|---|---|
| `s1c_a` | `artifacts/xmnpu/p2gemm_static/evidence_s1c_a_20261223_160906/` | 单次，launch/sync **1.374 ms**；health/cleanup OK | 4096 f32 全有限，全 8 行 `y=x+1`；out SHA `06d97fbc5c9698c9995feab6fb49f7679391a8285510e8a67efad92f5f44df2f` == expected | **PASS**；3 参数/u64@slot4 布局在 stock 骨架无害（排除参数布局因子）；保持已登记 |
| `s1c_b` | `artifacts/xmnpu/p2gemm_static/evidence_s1c_b_20261223_160917/` | 单次，launch/sync **39.750 ms**；health/cleanup OK | **4096 个 f32 全部 == 1.0**；out SHA `3035aac5fb87474c303702f9030301b4e6bb7aee93be3710b8ab8dcea201db70` | **FAIL**；`word8 = count read` 替换 `word8 = d44` 单独足以使 A 窗口读成零（`abs(0)+1.0 = 1.0`）；已冻结 |
| `s1c_c` | `artifacts/xmnpu/p2gemm_static/evidence_s1c_c_20261223_161032/` | 单次，launch/sync **1.069 ms**；health/cleanup OK | out SHA `d1530e4e4f77120ae39eaa3b19ed92b08beca1e3d392a20453098f96006b0330`；row0 SHA `1bc8b4d8ebabe66fb29e309813a8db3f886474f62a6444a94647baebe5a9ca38` ≠ expected `6d7cef740ecc2365f28781f299c443cfa8b6c6e5fd45207694c4a3b09b48c181`；row0 512 f32 中 511 不同（451 finite、6 NaN、55 ±inf）；**rows1..7 均非零垃圾** | **FAIL**；数据体（2×a00 T=4/5 + MUL + ADD + 1×a20 T=8）放入已验证的 stock 4 参数/d44/cleanup 骨架仍错；已冻结 |

- 三路比较口径：a/b 比较全部 16384 B（8 行 `y=x+1`，与 v5 static8 expected 逐字节相同）；c 只比较 row0 的 2048 B（expected 与 S1b 的 row0 SHA `6d7cef74…` 相同）。c 的 rows1..7 按设计不比较（见 §15.3）。
- lead 回报：b/c 的 ELF/plan 已移入 guard `DEVICE_FAILED_*`，a 保持登记；S1c 三路窗口序列结束。**任何失败后不重试、不换 variant 再跑。**

### 15.2 `a00`/`a20` 的 T 字段：定论为偏移 vreg 编号

- 指令低 32 位中 bits[15:12] `T` 选择**偏移 vreg 编号**（`vT` 中保存 32 bit 的 lane 偏移），`reg` 字段是数据源/目的 vreg；T **不是行号**、也不是广播/绝对值选择器。`a20` 同构（S1c_c word50 `a20 T=8 reg=1` 读 v8=0x10000+4i，即 C 行 0 偏移）。
- 证据链：① rowparam 已验证 kernel 用 `movi_v(9, 0x2000+4*idx)` + `a00 T=9 reg=3` 完成 512-lane 广播（真机 PASS）；② TileIR v1 已验证点式内核 `a00 T=8 reg=1`（v8=4i 的 A 偏移）、`a20 T=0 reg=1`（v0=0x4000+4i）真机 PASS（`tools/xmnpu_p2_tileir.py` 的 `_V1Emitter`）；③ DemoAdd 真机 PASS：`a00 T=0 reg=1`、`a00 T=2 reg=2`、`a20 T=0 reg=1`；④ v5 static8 真机 PASS：8 行用 `a00 T=0,2,3,4,5,6,7,8` / `reg=1..8`、`a20 T=9,1,1,1,1,1,1,0`；⑤ 全 stock TMA 扫描：T=4/T=5 常见。故 S1b/S1c_c 的 `a00 T=4/T=5` 本身不是非法指令形态。
- S1c_c 数据体偏移已按真实语义初始化：w35..44 置 `v0=4i`、`v4=0x800+4i`（A 行 1）、`v5=0`（A 行 0 常量广播）、`v8=0x10000+4i`（C 行 0）、`v1=0`（累加器）；`v6/v7` 未用。w45 `a00 T=4 reg=2`（v2 = A 行 1）、w46 `a00 T=5 reg=3`（v3 = A 行 0 常量）、w48 `MUL 602/00`（v2=v2*v3）、w49 `ADD 602/01`（v1=v1+v2）、w50 `a20 T=8 reg=1`。即 row0 = `rn(+0.0 + rn(row1 * row0_const))`，无 T 选择错位。
- 结论：S1b/S1c_c 的失败**不是**“T 应当是行号/行号写错”导致；§12.5 的旧 `simulate_s` 语义是错的（已修正，S1b/S1c 的 expected 用 512-lane 真实 elementwise 参考）。旧的 tile-smem 手记把 T 写成 window/row 的口径以本条为准。

### 15.3 逐词对照与根因判定

对照表（stock unary / v5 static8 / S1c / 旧 S1/S1b）：

| 内核 | words | k_arg | vreg | word8 | A/C box | cleanup | 数据体 | 真机 |
|---|---:|---|---:|---|---|---|---|---|
| stock unary | 144 | 4 参数 `0003020304020502`（u32@4,5） | 10 | `d44` | 512×8 / 512×8 | 有（102..105） | 8×(a00+ABS)、8×a20；load wait low=0x7000 | —（stock 参考） |
| v5 static8 | 144 | 4 同上 | 11 | `d44` | 512×8 / 512×8 | 有（103..106） | stock 8 行改为 8×ADD 1.0（ABS→ADD），8×a20；load wait low=0x7000 | **PASS** |
| s1c_a | 144 | **3 参数** `000302030403`（u64@4） | 11 | `d44` | 512×8 / 512×8 | 有 | 同 static8 | **PASS** |
| s1c_b | 144 | 4 参数 | 11 | **count read** | 512×8 / 512×8 | 有 | 同 static8 | **FAIL 全 1.0** |
| s1c_c | 144 | 4 参数 | 11 | `d44` | 512×8 / 512×8 | 有（55..58） | 20 词数据体：2×a00 + wait + MUL/ADD + a20 + wait + sync7/3；**1 个 a20** | **FAIL row0 垃圾** |
| S1b（旧） | 80 | 3 参数 | 10 | count read | 512×8 / 512×8 | **无** | 同 S1c_c 数据体（35..54），C_SETUP 55..78 | **FAIL row0 垃圾；rows1..7 零** |
| S1（旧） | 80 | 3 参数 | 10 | count read | **512×4 / 512×1** | 无 | 同 S1c_c 数据体 | FAIL；含 13 errors（冻结） |

**已排除的因子**

- **参数布局/u64@slot4**：s1c_a 与 static8 只差 k_arg/plan 的 3 参数 u64 布局（词体逐词相同），真机 PASS；故 S1b/S1 的 3 参数不是失败因子，S1b/S1c_c 的差异不能归因于此。
- **box 几何（4/1 或 2 行）**：S1c_b 与 static8 同为 box 512×8，但 FAIL；S1c_c 也为 box 512×8 且 FAIL；S1c_b/c 的 A/C box 与 PASS static8 相同。旧 S1 的 box 4/1 问题只解释旧 S1，不解释 S1c_b/c。
- **`.dsmem` 符号缺失 / k.dsmem=0**：S1c_a PASS（static8/3 参数）以及此前 dense_cvt/elem 等 device-PASS ELF 的 `.dsmem` 符号缺失均表明 loader 读取 `.k_abi w0`（dsmem bytes=0x20000），不是本次失败根因；guard review 已记录。
- **T 语义（行号/广播）**：见 §15.2；T=4/T=5 在 stock 和 static8 中合法，且 S1c_c 的 v4/v5 初始化与 row1/row0 语义一致。

**剩余首因 H1（load-wait low 与 2×a00 批不匹配）**

- S1c_c 的 w47 是 `d60/01 b5l=4 low=0x7000`（`D600040100007000`），位于 2 个 a00 与 MUL 之间；全 stock 扫描：`sync` b5l=4 low=0x7000 在 8/12/18 个 a00 批次分别 64/24/13 次、2 个 a00 批 **0 次**；2 个 a00 批的 wait low 只用 0x0（99 次）、0x1000（75 次）、0x3000（3 次）、0x4000（2 次）。device-PASS 的 2×a00（DemoAdd/TileIR v1）均 low=0；device-PASS static8（8×a00）用 0x7000；FAIL 的 S1/S1b/S1c_c 都是 2×a00+0x7000。v4 static2（box=2、2 行、0x7000）同样 FAIL（rc=0 但输出错），与 H1 一致。
- 机制未定：low 不是已文档化字段；可能表示 TMA 完成 batch 的计数/掩码，也可能仅为等待范围。H1 目前是**中高相关证据**，缺单变量真机对照；S1d/S1e 就是为此设计。

**剩余首因 H2（word8 count read 位于 A_SETUP 前）**

- S1c_b 与 PASS static8 仅 word8 不同：`d44` → `D02FAF1300006004`（读 u64 slot4 到 s250；在 4 参数 plan 下 slot4/5 为两个 u32:0，实际读到 0）。结果 A 窗口全零（全 1.0 输出），说明 A TMA 未交付数据；其他 8 行 ALU/C 写路径正常。
- 全 stock（686 个可解析 kernel）：573 个 TMA 内核（f00/f10），64 个含 `d02/13`，**二者交集为 0**；没有 stock TMA 内核在 A_SETUP 前读 count 的先例。stock 的非 TMA `copyKernel` 可以在 word8 读 count（3 参数）并正常，但那没有 TMA setup；不能直接外推。
- 待分：是 word8 的 **d02/13 读取副作用**，还是 **删掉 d44 forward branch**（S1c_b 两者同时发生）。S1f（d44→NOP）与 S1g（保留 d44、在 A_SETUP 后插入 count read）分别隔离。

**次因候选（尚未单变量隔离，低于 H1/H2）**：相邻两个 a00（stock 有相邻 a00 先例）；uniform-zero 偏移 v5=0（stock 也有，如 `FftF32_Row` 等）；数据体仅 1 个 a20 store（本身不是 A 读取问题）；无 cleanup（S1b 有、S1c_c 有 cleanup 仍 FAIL）。

### 15.4 rows1..7 的解释

- C TMA box 是 512×8，`C_SETUP` 的 TMA store 会把 SMEM 中 **8 行** C 窗口写出到输出（16384 B）。S1b/S1c_c 只有 **1 个 a20** 写 C 行 0（SMEM 0x10000 起）；rows1..7 的 SMEM 窗口（0x10800..0x13800）从未被计算，含上一次运行/残留字节，故 rows1..7 = 未定义垃圾（S1c_b/static8 都计算 8 行，故正常；S1b 该次残留碰巧为零，S1c_c 为非零垃圾）。因此 **S1b/S1c_c 的 rows1..7 不能作为正确性判据**；只比较 row0（S1d/S1e 同）；S1f/S1g/static8 全 8 行、可比较全部 16384 B。
- 这也修正 guard review 中“rows1..7 未写（未定义）”的描述：不是不写，而是 TMA store 写出未写 SMEM，故属未定义，不应比较。

### 15.5 S1d–S1g 单变量探针设计（lead m02873；已发射）

每路只改一个因子，其余逐字沿用基准（S1c_c 或 v5 static8），全套新 kernel/module/plan 名与新 SHA；不覆盖冻结产物。

| variant | 基准（逐词） | 唯一变更 | 输入/expected（字节） | 比较范围 | 语义/目的 |
|---|---|---|---|---|---|
| `s1d` | S1c_c（144 词） | w47 `D600040100007000` → `D600040100000000`（load wait low 0x7000→0） | S1c_c/S1b input `a25dab54…`（16384）/ row0 expected `6d7cef74…`（2048） | row0（2048） | 若 PASS → 直接验证 H1（load-wait low 不匹配是 S1c_c 根因）；若 FAIL → H1 不足 |
| `s1e` | S1c_c（144 词） | w47 → `D600040100001000`（load wait low→0x1000，2×a00 常见 wait） | 同 s1d | row0（2048） | 若 PASS 而 s1d 也 PASS → 2×a00 需非 0x7000 的 wait；若仅 s1e PASS → low 值语义；若 FAIL → 2×a00 组本身的问题 |
| `s1f` | v5 static8（144 词） | word8 `d44`（`D44F7F0200000017`）→ `NOP`；4 参数/plan u32:0×2 不变 | static8 input `927d0b92…`（16384）/ expected `06d97fbc…`（16384） | 全 8 行（16384） | 若 PASS → d44 不是必需；若 FAIL → d44/其 branch 单独必需，b 的 count read 非唯一原因 |
| `s1g` | v5 static8（144 词） | 保留 d44；在 word34 marker 后（A_SETUP 已完成）插入 count read `D02FAF1300006004` 为 word35，后续整体 +1，145 词并补 NOP 到 160 词 | 同 s1f | 全 8 行（16384） | count read 位于 A_SETUP 后是否无害；与 s1f 共判 H2 的“d44 移除” vs “count read 副作用/位置” |

- s1f/s1g 的 4 参数 plan 中 slot4/5 为 u32:0（u64 值 0）；s1g 只检验“A_SETUP 之后执行 count read”这一形态，不依赖 count 值。
- s1g 词数：原 144 词 + 1 插入 = 145，ELF `.k_text` 对齐到 160 词（+15 NOP）；EXIT 在 132，尾部 NOP 共 27；A_SETUP/f00 与 C_SETUP/f10 不变。
- 判读规则：先 s1d；只有 lead 批准且 s1d 无异常后再 s1e；s1f/s1g 独立于 s1d 但同一时间窗口只能选一个 variant。任何 FAIL 立即归档/冻结、不重试；不得复用 S1/S1b/S1c 冻结产物。

### 15.6 产物与 SHA-256（`artifacts/xmnpu/p2gemm_static/s1d..s1g/`）

| variant | 文件 | 字节 | SHA-256 |
|---|---|---:|---|
| s1d | `probe_ProbeGemmStaticS1dLow0F32_60fba30d6e.elf` | 2680 | `60fba30d6ee38ece3d16eeb4ec7a859c22f3b34453e3c29b3bb0816e50c0fe66` |
| s1d | `gemm_static_s1d.xkg` | 466 | `59ce896016da9b3475f8ed63b9edf21f2044d07296683d2c180125db935b2c5f` |
| s1d | `gemm_static_s1d.input.bin` | 16384 | `a25dab543f73171a4241f0f341390e3b30f9546e40bc317f55ae9ad5ce572130` |
| s1d | `gemm_static_s1d.expected.bin` | 2048 | `6d7cef740ecc2365f28781f299c443cfa8b6c6e5fd45207694c4a3b09b48c181` |
| s1d | `meta.json` | 9790 | `810da3cffb5dbb56fc8acbc44582a5018fb199d8ac0d21c96175d2bedc5e4759` |
| s1d | `SHA256SUMS` | 462 | `41401298ba005513ba20c97e774fa5dc997b565a795d5bba57f49637e768e017` |
| s1e | `probe_ProbeGemmStaticS1eLow1000F32_bfa138b5d2.elf` | 2704 | `bfa138b5d28806f4e325a6ec43369d98332972ba6c8e17a3558e5339ab816061` |
| s1e | `gemm_static_s1e.xkg` | 472 | `68400c3bf967a5e3faf900709caaacd8b7878bd8d536830ad21926bed1f6c775` |
| s1e | `gemm_static_s1e.input.bin` | 16384 | `a25dab543f73171a4241f0f341390e3b30f9546e40bc317f55ae9ad5ce572130` |
| s1e | `gemm_static_s1e.expected.bin` | 2048 | `6d7cef740ecc2365f28781f299c443cfa8b6c6e5fd45207694c4a3b09b48c181` |
| s1e | `meta.json` | 9832 | `3b507b1affec7d54e336f45caf453cc574194272f91eaabb403cf13488083bdf` |
| s1e | `SHA256SUMS` | 465 | `e802fecb9e8e61c070d3e5ff1140d863965c01a654ee968ae0ac3a1d8ba3e230` |
| s1f | `probe_ProbeGemmStaticS1fWord8NopF32_cecfef5a7f.elf` | 2704 | `cecfef5a7fb6e3d8c13322b1f93ef3755cce7e47211558a6b74dfcf31399f777` |
| s1f | `gemm_static_s1f.xkg` | 461 | `4f45f79fbd42ad63354e6230875008bd819c155f73a0ac1fffa47670b979104e` |
| s1f | `gemm_static_s1f.input.bin` | 16384 | `927d0b929015dad769ea360c3e09b6ec0e1d1be35d5aa2559b3538c8b0474c3c` |
| s1f | `gemm_static_s1f.expected.bin` | 16384 | `06d97fbc5c9698c9995feab6fb49f7679391a8285510e8a67efad92f5f44df2f` |
| s1f | `meta.json` | 9062 | `e07d0b4abfe1dabae7b563ab1c438d350c6af1362e1a8bce37af5786ffd598ff` |
| s1f | `SHA256SUMS` | 466 | `37115ebc9c1939e9cf16b5003762d666be0a1276b971acb4bea019bc92471eff` |
| s1g | `probe_ProbeGemmStaticS1gCountAfterSetupF32_517223eddb.elf` | 3264 | `517223eddb6fefe1f6e847799cbb20a8b023611e0f838a68b7edf53e27695881` |
| s1g | `gemm_static_s1g.xkg` | 497 | `17513d04e29046989618e98070a20d24acf6c99cabc784f894c0b7d5f0ba8a74` |
| s1g | `gemm_static_s1g.input.bin` | 16384 | `927d0b929015dad769ea360c3e09b6ec0e1d1be35d5aa2559b3538c8b0474c3c` |
| s1g | `gemm_static_s1g.expected.bin` | 16384 | `06d97fbc5c9698c9995feab6fb49f7679391a8285510e8a67efad92f5f44df2f` |
| s1g | `meta.json` | 9414 | `c994ace465ccba88299d3b0709e4798baa91e66b20652c605bd368a69a354358` |
| s1g | `SHA256SUMS` | 473 | `1693eeb9e78756208b1e8cb6e7b488a576bec60437f8fde49138da207561341a` |

- kernel 名：`ProbeGemmStaticS1dLow0F32` / `ProbeGemmStaticS1eLow1000F32` / `ProbeGemmStaticS1fWord8NopF32` / `ProbeGemmStaticS1gCountAfterSetupF32`；module：`probe_p2_gemm_static_s1{d,e,f,g}.mida`；template：`gemm_probe_static_s1{d,e,f,g}_f32`；probe：`P-G1-S1{d,e,f,g}`；ABI 均 vreg11、control 0x2620，`k_arg` 均为 4 参数 `0003020304020502`，`info` word2=7，dsmem=0x20000。每目录 `SHA256SUMS` 列出该目录 5 个文件（elf、plan、input、expected、meta；不含自身）。计划名 `gemm_static_s1{d,e,f,g}.xkg`。
- 逐词摘要：`s1d`/`s1e` 与 S1c_c 仅 word47 不同，其余 144 词（含 w8 d44、cleanup 55..58、C_SETUP 59..82、EXIT 83、NOP 84..143）逐词相同；`s1f` 与 v5 static8 仅 word8（d44→NOP）不同（A/C box 8、8×a20、cleanup 103..106、C_SETUP 107..130、EXIT 131、NOP 132..143）；`s1g` = static8[0:35] + count read + static8[35:144] + NOP×15（160 词；EXIT 132；cleanup 104..107；C_SETUP 108..131；NOP 133..159）。
- plan/产物状态：四者 plan 均 `buf a 16384 zero`/`buf c 16384 zero`、A/C box `512,8,1`、`block=512 dispatch=1 traversal=0 shared=0x20000`、`arg=u32:0 arg=u32:0`（4 参数）；s1d/e 比较 2048 B（row0 only），s1f/g 比较 16384 B（全 8 行）；未登记、未上真机。

### 15.7 本地验证与 guard/窗口状态（17:37，纯本地）

- `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static.py` → **947/947 PASS**（新增 `FROZEN_S1X`、`test_s1x_structure/negatives/elf/semantics/plan/artifacts/contract`；含 S1d–g SHA、逐词、语义、plan、contract、负例）。
- `tools/mlvenv/bin/python -W error::ResourceWarning tools/test_xmnpu_p2_gemm_static_device.py` → **68/68 PASS**（新增 `S1xDeviceTests`；mock 全部 adb，无设备调用）。
- `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → **184/184 PASS**；`tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` → **65/65 PASS**。
- `tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py --check --variant s1c_a` → rc=0，`GUARD STRICT s1c_a PASS`（waived=18）、`LOCAL CHECK PASS`。
- `--check --variant s1d|s1e|s1f|s1g` → 均 rc=1，`PIN` 行正确，`GUARD STRICT ... FAIL/PENDING`：`PLAN ... FAIL (strict=True errors=12/12/18/18, warnings=0, infos=0, waived=0)`；这是未登记的预期 fail-closed，**未执行 `--run`**。
- 当前 device 脚本（`tools/xmnpu_p2_gemm_static_device.py`）：11 个 variant（s1,k2,k4,s1b,s1c_a,s1c_b,s1c_c,s1d,s1e,s1f,s1g）；`FROZEN` 表仍只含 S1/K2/K4/S1b/S1c_b/S1c_c（S1d–g 未加）；`--run` 要求 `--confirm-window`、guard strict PASS、设备健康、单次、持锁、timeout 30、清理；未登记/未确认的不跑。旧文件 S1/S2 原目录未覆盖。
- 复现命令：

```bash
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static.py --emit-s1x
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static.py --list-s1x
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static.py
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static_device.py
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
```

- 注意：`--emit-s1c` / `--emit-s1x` 是确定性重发射，会重写对应目录；已冻结/已登记目录（s1、s2、s1b、s1c）日常不要重发射，仅在本任务验证可复现性时离线比对字节。

### 15.8 给 lead/guard 的登记信息与未来窗口命令（未执行）

- **S1d/S1e/S1f/S1g 不在** `REVIEWED_P1_ELF_SHA256`、`BASELINE_PLAN_SHA256`、`DEVICE_FAILED_*`（kc-elem 未改 guard）。待独立审查/登记的新 SHA 对：
  - S1d：ELF `60fba30d6ee38ece3d16eeb4ec7a859c22f3b34453e3c29b3bb0816e50c0fe66`，plan `59ce896016da9b3475f8ed63b9edf21f2044d07296683d2c180125db935b2c5f`；
  - S1e：ELF `bfa138b5d28806f4e325a6ec43369d98332972ba6c8e17a3558e5339ab816061`，plan `68400c3bf967a5e3faf900709caaacd8b7878bd8d536830ad21926bed1f6c775`；
  - S1f：ELF `cecfef5a7fb6e3d8c13322b1f93ef3755cce7e47211558a6b74dfcf31399f777`，plan `4f45f79fbd42ad63354e6230875008bd819c155f73a0ac1fffa47670b979104e`；
  - S1g：ELF `517223eddb6fefe1f6e847799cbb20a8b023611e0f838a68b7edf53e27695881`，plan `17513d04e29046989618e98070a20d24acf6c99cabc784f894c0b7d5f0ba8a74`。
- 未登记时 `guard strict` 仅因 policy（d/e plan errors=12，f/g=18）；设备脚本 pin 已含 ELF/plan/input/expected/meta SHA，`--run` 仍 fail-closed。**登记后**窗口（由 lead 执行，kc-elem 不触设备）：

```bash
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py --check --variant s1d
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py --run --confirm-window --variant s1d
```

  其余同理替换 `s1e`/`s1f`/`s1g`；一次仅一个 variant、先 d 后 e、f/g 独立；任何 FAIL 立即归档/冻结、不重试、不换 variant 续跑。冻结的 S1/K2/K4/S1b/S1c_b/S1c_c 仍由 frozen 表拒绝；S1c_a 已登记 PASS，不属于窗口候选。
- 风险提示：S1d/S1e 仍只比较 row0（rows1..7 未定义），且仍共用 S1c_c 的 2×a00/MUL/ADD/单个 a20 其余部分；若 S1d FAIL，H1 被削弱，需结合 s1e/s1f/s1g 与后续新对照；若 S1f FAIL，H2 细分到 d44/word8 branch；S1g 词数增加可能影响代码对齐但已按 160 词 NOP 对齐。不得把旧 `simulate_s` 当参考；S1d/S1e 语义与 S1c/S1b 相同（row0*row1），S1f/S1g 语义为 8 行 `y=x+1`。

## 16. S1d/S1e/S1f/S1g 审查与真机结果（2026-12-23 17:56–17:59，lead）

> 状态（17:59）：**S1d PASS，S1f FAIL 已冻结；S1e/S1g device NOT RUN（暂停）。**
> §15.8 的"未登记"已过时：四者先经 kc-guard3 审查
> （`notes/xmnpu-guard-review-gemm-s1x.md`，235 行 sha `1193d1c4…`）并由 lead
> 登记入 guard（§9.56）；随后 S1d PASS、S1f FAIL 被 lead 移入
> DEVICE_FAILED（§9.57）。设备脚本 main guard 错位已修复，重跑 72/72。

### 16.1 审查与登记

- kc-guard3 结论：s1d/s1e（errors=12：2×d4c/06 + 10×d60）、s1f/s1g（errors=18：
  2×d4c/06 + 16×d60）均 policy-only，无 hard finding、无 d4c/02、d54、
  d02/13 0xC004、d00/06、无循环/越界；ABI/info/k_arg/plan/几何通过。
- lead 登记：REVIEWED_P1_ELF_SHA256 + BASELINE_PLAN_SHA256 加入 s1d/s1e/s1f/s1g
  的 ELF/plan；`--check` 四者 LOCAL CHECK PASS（guard strict errors=0；
  waived=12/12/18/18）。`tools/test_xmnpu_p2_gemm_static_device.py` 的
  `if __name__ == "__main__"` 原在四个 S1x 测试之前导致未执行，lead 移至文件末尾，
  `72/72 PASS`。

### 16.2 真机单窗结果

- **S1d PASS**（17:57:29，`evidence_s1d_20261223_175729/`）：runner rc=0，
  instantiate 0.312 ms、launch/sync 1.477 ms，1 node/2 buffer；out 16384 B sha
  `41410b51…`；row0 2048 B sha `6d7cef74…` == expected；health before/after OK
  （boot_id `26dedf3e-…` 不变、uid=0）、cleanup ok、attempts=1、retry=false。
  **结论：S1c_c 仅把 word47 low 0x7000→0 即 row0 通过 ⇒ H1 成立，word47
  load-wait low 0x7000 是 S1c_c 失败根因。** 按审查规则 s1e（low=0x1000）不再
  执行（仅 s1d FAIL 才批准）。
- **S1f FAIL**（17:58:01，`evidence_s1f_20261223_175801/`）：runner rc=0，
  instantiate 0.292 ms、launch/sync 37.868 ms；out 16384 B sha `3035aac5…`
  （4096 个 f32 全 1.0）≠ expected `06d97fbc…`；health before/after OK
  （boot_id 不变、uid=0）、cleanup ok、attempts=1、retry=false。
  **结论：v5 static8 仅把 word8 d44→NOP，TMA load 即未生效（A 全 0，
  abs(0)+1=1.0）；word8 d44 是 load/控制流必需指令，H2 被否定。** S1f
  ELF `cecfef5a…`/plan `4f45f79f…` 已从 REVIEWED/BASELINE 移入
  DEVICE_FAILED_ELF/PLAN（guard §9.57）。
- S1g（count read 移到 A_SETUP 后）保留登记但**暂停不执行**：s1f FAIL 后不换
  variant 续跑；先离线分析 d44 语义。**后补（2026-12-24 08:49）**：lead 重新批准
  该已登记单变量单窗，真机 PASS（§19）；S1/S1b/S1c_b/S1c_c/S1f/loop8 仍全
  fail-closed；S1e device NOT RUN。

### 16.3 结论与下一步

- 现已验证：S1b/S1c_c 的 2×a00 `T=4/5` + MUL/ADD 数据体本身可在 stock 4 参数/
  word8 d44 骨架上正确（S1d row0 PASS），前提是 word47 load-wait low 配成 0；
  word8 d44 不可删除/不可换成 count read（S1f/S1c_b）；参数 3 参数/u64@slot4
  布局无害（S1c_a PASS）。
- 下一步（待 lead 决策）：基于 S1d 的合法骨架设计完整 8 行 GEMM 静态链
  （T=4/5，word47 low=0，保留 d44；补全 rows1..7 的 a20/C 写回与独立 expected），
  离线自由仿真与 guard 审查后再上真机；S1g 后补单窗 PASS（§19）仅定位
  count read 位置，不代表循环语义。禁止重跑 S1f 或复用已冻结产物。

## 17. S1d/S1f 真机结果、机制复盘与 S1h 全 8 行探针（lead m03152）

### 17.1 S1d PASS / S1f FAIL（lead 单窗，已冻结）

- **S1d PASS**（17:57:29，evidence `artifacts/xmnpu/p2gemm_static/evidence_s1d_20261223_175729/`）：
  runner rc=0，instantiate 0.312 ms、launch/sync 1.477 ms；out 16384 B sha
  `41410b51…`，row0 2048 B sha `6d7cef74…` == expected；health before/after OK
  （boot_id `26dedf3e-…` 不变、uid=0）、cleanup ok、attempts=1、retry=false。
  S1d 与 S1c_c 仅 word47 不同（`d60/01 b5l=4 low=0x7000` → `low=0`），row0
  从垃圾变 PASS ⇒ **H1 成立**。S1d 已登记（guard §9.56），未冻结；S1e 按规则未跑。
- **S1f FAIL**（17:58:01，evidence `artifacts/xmnpu/p2gemm_static/evidence_s1f_20261223_175801/`）：
  runner rc=0，instantiate 0.292 ms、launch/sync 37.868 ms；out 16384 B sha
  `3035aac5…`（4096 个 f32 全 1.0）≠ expected `06d97fbc…`；health/cleanup OK、
  attempts=1、retry=false。S1f 与 v5 static8 仅 word8 不同
  （`0xd44f7f0200000017` → NOP `0xd400000000000000`），ABI/arg/plan/其余 143 词
  全同。S1f ELF `cecfef5a…`/plan `4f45f79f…` 已移入 DEVICE_FAILED（guard §9.57）；
  S1g 按规则未跑。
- 证据汇总（同 runner，单窗）：S1c_a 1.374 ms PASS；S1c_b 39.750 ms 全 1.0；
  S1c_c 1.069 ms row0 垃圾；S1d 1.477 ms PASS；S1f 37.868 ms 全 1.0；
  S1b 38.876 ms 垃圾；S1 18.160 ms 垃圾。S1c_b/S1f 都缺 word8 d44 且 box=8，
  均全 1.0 且 ~38–40 ms；S1c_a/S1d 保留 d44，~1.4 ms PASS。

### 17.2 S1h：S1d 合法骨架上的完整 8 行静态探针（离线，18:40 已登记，18:42 真机 PASS）

> 18:40 更新：lead 已复核产物 SHA、逐词 diff、独立 numpy expected 与测试
> （1034/1034、73/73、guard 184/184、preflight 65/65），并把 S1h ELF
> `2197820f…` / plan `4378ad87…` 登记入 `REVIEWED_P1_ELF_SHA256` /
> `BASELINE_PLAN_SHA256`（guard §9.58、`notes/xmnpu-guard-review-gemm-s1h.md`）。
> `--check --variant s1h` PASS；18:42:41 真机单窗 PASS（§17.8）。以下未登记状态文字保留作
> 交付时记录。

- **设计**：以 S1d（144 词，4 参数，word8 d44，word47 low=0，A/C box 512×8）为
  骨架，保留 S1c_c/S1b 的 2×a00 T=4/T=5 + MUL/ADD 数据体与 row0 的 a20 T=8 写回；
  在 S1d word51（row0 store wait）之后、sync7/sync3 之前插入 7 组 a20 写回，使
  C rows1..7 也写出与 row0 相同的乘积。**不是**每行独立 GEMM 累加：rows1..7 是
  row0 结果的复制，用于验证 T=4/5 数据体 + 8 行 C 写回可推广。
- **逐词 diff（可审计）**：`S1h[0:52] == S1d[0:52]`；`S1h[52:80]` 为 7 组、每组
  4 词 `[movi_v(v8, 0x10000+0x800*r), int_add(v8=v8+v0), a20 T=8 reg=1
  (low=0x04108000), sync4 low=0x7000]`（r=1..7）；`S1h[80:172] == S1d[52:144]`
  （sync7/sync3/marker/cleanup/C_SETUP/EXIT）；`S1h[172:176] == NOP`。总长 176 词
  （1408 B text，ELF 3216 B）。word8 仍为 stock d44；word47 仍为 low=0；
  A/C box 仍为 512×8。
- **几何/ABI/plan**：4 参数 `0003020304020502`（A@0、C@2、u32@4、u32@5）；
  ABI `1c0b00012026000018000000`（vreg=11、sreg=28、control=0x2620、
  dsmem=128 units/0x20000）；info word2=7；`.bss=0x20000`，带 `.dsmem` 符号；
  kernel `ProbeGemmStaticS1hFull8RowF32`，module
  `probe_p2_gemm_static_s1h.mida`，template
  `gemm_probe_static_s1h_f32`。plan：`buf a 16384 zero`、`buf c 16384 zero`、
  `arg=tma:a:3:0:512,8,1:512,8,1,1:512,8,1,1`、
  `arg=tma:c:3:1:512,8,1:512,8,1,1:512,8,1,1`、`arg=u32:0`×2、
  `block=512 dispatch=1 traversal=0 shared=0x20000`。
- **输入/expected（独立 numpy，不复用 simulate_s）**：input 同 S1b/S1d（8×512 f32；
  row0 全 512 lane 常量 -1.5，row1 为 B，rows2..7 为填充），sha `a25dab54…`；
  expected 由独立 numpy 计算 `p = np.float32(x[1]) * np.float32(x[0,0])`，再
  tile 成 8 行（16384 B），sha `37d1f487…`；row0 2048 B sha `6d7cef74…` 与 S1d
  expected 一致。A box 载入 8 行，但数据体只消费 A row1（T=4）与 A row0（T=5）；
  rows2..7 为已载入未使用。
- **产物与 SHA-256**（`artifacts/xmnpu/p2gemm_static/s1h/`）：
  - ELF `probe_ProbeGemmStaticS1hFull8RowF32_2197820fd9.elf`：
    `2197820fd97f47f68450099956bb79bbe4064f7579e8b56f61195235f52a9b42`（3216 B）
  - plan `gemm_static_s1h.xkg`：
    `4378ad87350f29387e84dfae760317eac8504dcb8dbe0c4e87d672a3bff5047b`（489 B）
  - input `gemm_static_s1h.input.bin`：
    `a25dab543f73171a4241f0f341390e3b30f9546e40bc317f55ae9ad5ce572130`（16384 B）
  - expected `gemm_static_s1h.expected.bin`：
    `37d1f4873e169cea82fb05fbad5ecd155b29ad43fc3c8f243508acc530140a46`（16384 B）
  - meta `meta.json`：
    `26869868ff748b98e7e79fa924ed0cf640b58ebddb9220884be83c3b43acdeda`（11660 B）
  - `SHA256SUMS` 466 B（含以上 5 项）
- **测试/检查**：`tools/test_xmnpu_p2_gemm_static.py` **1034/1034 PASS**（新增
  FROZEN_S1H 与 7 个 test_s1h_*：字节/SHA/语义/plan/负例/契约）；
  `tools/test_xmnpu_p2_gemm_static_device.py` **73/73 PASS**（mock adb，含 s1h
  全 16384 B 比较与未登记 fail-closed）；`--check --variant s1h` 当前 rc=1，
  PIN 正确，仅 guard strict `FAIL (strict=True errors=19 warnings=0 infos=0
  waived=0)`（未登记，预期 fail-closed）。未触设备/adb，未改 guard。
- **guard 审查所需 SHA 对**：ELF `2197820f…` + plan `4378ad87…`（meta
  `26869868…`；input/expected 如上）。请 lead/kc-guard3 按新 SHA 登记；登记前
  `--run` 必须拒绝。

### 17.3 word8 d44 与 S1f 全 1.0 机制（证据 / 推断 / 未决）

**证据**

- S1f 是 v5 static8 的 144 词内核，**唯一差异**是 word8：
  `0xd44f7f0200000017` → NOP `0xd400000000000000`；ABI/arg/plan/其余词全同
  （guard review 中写的 NOP=0x0 是笔误）。
- S1f 真机：out 4096 个 f32 全 1.0（A 窗口零 → `abs(0)+1.0`），launch/sync
  37.868 ms；S1c_b（word8 count read、4 参数）同样全 1.0、39.750 ms；S1c_a
  （word8 d44 保留、3 参数/u64）1.374 ms PASS；S1d（word8 d44、word47 low=0、
  S1c_c 数据体）1.477 ms PASS。S1f 与 S1c_a 的差异只在 word8 与参数布局，而
  S1c_a 证明参数布局无害；S1c_b 与 S1f 都缺 word8 d44 且都全 1.0，S1f 无
  count read，故 **word8 d44 缺失单独足以使 A load 失效**，count read 不是
  必要条件。
- static8/stock unary 的 word7 为 `d20f7f0000000006`（s247=6）；word8
  `d44/02 reg=0xF7 imm=0x17`，按 PC 基址目标为 word31（`d00/21`），按 next-PC
  为 word32；两者都跳过 word29 的 `f00`（A TMA 触发）与 word30 的 sync。
  guard review 原假设“s247=6 ⇒ 分支不跳 ⇒ NOP 等价”；S1f 否定该等价性。
- 若 word8 分支在 static8 中实际被跳走，A_SETUP 的 f00 不会执行，static8 不可能
  PASS；因此不能解释为“S1f 把分支变成跳走”。更合理的推断是：**d44 在“不跳”
  路径仍有必需的副作用/串行化作用**（例如对 A_SETUP 的标量/描述符写入或 TMA
  触发提供控制流屏障），缺失后 A TMA 未正确触发/未完成；sync 等待约 38 ms
  （疑似 TMA/硬件超时）后读到零 A，输出全 1.0。S1c_b 的 count read 替换同样
  破坏该路径，故同为全 1.0。
- S1f 的 A 输入 buffer 在 runner 中仍被加载（`buf a` 与 0x55 初值不同），但 A
  SMEM 窗口未被正确填充；输出全 1.0 与 A=0 一致。无 profiler/硬件计数器，
  37.9 ms 的具体来源不能进一步分解。

**推断（中高证据）**

- 对 stock unary 模板，**word8 d44 是 A_SETUP/TMA 路径的必需控制流指令**；不能
  以 NOP 或 count read 替换。S1c_b/S1f 的失败不是参数布局、box 几何、dsmem
  符号或数据体造成。
- 该结论只对 stock unary 模板（word8 位置、A_SETUP f00=0x1700c）成立；不能
  外推到所有 d44 或所有 TMA 内核。

**未决**

- d44 的精确 ISA 语义（条件分支的副作用、是否隐含 scoreboard/fence、PC 基址是
  word 还是 next-PC）未定；为何“不跳”仍必需未定。
- 37.9 ms 是否为 TMA 超时、硬件重试或其它等待未定；无 profiler 证据。
- 合法 NOP 在其它可达代码中已验证安全（fill/zero 实验），故不是 NOP 编码本身
  非法；S1f 的失败是“缺少 d44”而非“NOP 指令非法”。

### 17.4 word47 load-wait low 0x7000→0 的机制（证据 / 推断 / 未决）

**证据**

- S1c_c 与 S1d 仅 word47 不同：`d60/01 b5l=4 low=0x7000` → `low=0`；S1c_c
  row0 垃圾（1.069 ms），S1d row0 PASS（1.477 ms）。数据体、A/C box、word8 d44、
  参数布局、C_SETUP 全同 ⇒ **H1 成立**。
- stock 扫描：8×a00 批后的 `sync4 low=0x7000` 常见；2×a00 批的同一 sync low
  统计为 0（99 次）、0x1000（75）、0x3000（3）、0x4000（2），**没有 0x7000**；
  TileIR/DemoAdd 的 2×a00 用 low=0 且 device PASS；S1c_a（static8 8×a00 +
  low=0x7000）PASS。
- S1d 的 store 侧 word51 仍为 `sync4 low=0x7000` 且 PASS；S1c_c/S1b 的 load 侧
  word47 为 2×a00 后配 0x7000，是唯一错误点。

**推断（中高证据）**

- `low` 字段是 TMA sync 的 wait 事件/掩码/槽位选择，不是通用“等待所有”；
  `0x7000` 与 stock unary 的 8 行 A_SETUP（f00=0x1700c）配套，配给 2×a00 时未
  覆盖 A load 完成（或等待错误事件），ALU 在 A 数据就绪前读取旧/残留 SMEM，
  row0 垃圾；`low=0` 是默认 full wait，能正确排序。store 侧 low=0x7000 在 S1d
  中仍正确，说明该字段与指令角色/描述符 setup 相关，不能简单按 load/store 二分。

**未决**

- low 位各字段的精确编码与硬件等待语义未定；为何 8×a00 与 2×a00 对同一
  A_SETUP 需要不同 low 未定（可能与 TMA 触发/完成事件槽或指令延迟有关）。

### 17.5 S1g 评估（不执行）

- S1g = static8 保留 word8 d44，在 word35（A_SETUP 后）插入 count read，4 参数
  u32×2，160 词，8 行全比较。它只能回答“count read 放在 A_SETUP 后是否无害”。
- S1f 已证明 word8 d44 必须保留；S1d 已证明数据体可用；S1h 不需要 count read。
  **建议 S1g 继续暂停，不在下一窗口执行**。若未来 counted-loop/静态展开方案必须
  让 count read 与 d44 共存，再单独申请窗口验证 S1g；不得自动续跑。

### 17.6 风险、限制与下一步

- S1h 的 rows1..7 是 row0 的复制，不是 8 行独立 GEMM；它验证 T=4/5 数据体 +
  8 行 C 写回，不验证 8 行独立累加。A box 载入 8 行但只消费 rows0/1。
- S1h 依赖 7 组 `a20 T=8` + `sync4 low=0x7000` 写回 rows1..7；stock unary 有
  8×a20 + 同 low 的 device PASS 先例，但 S1h 的 7 组是插入在 row0 store wait
  之后、sync7 之前，需真机确认写回顺序/覆盖范围。
- S1h 已登记并由 lead 单窗执行（18:42:41 PASS，§17.8）。S1f/S1c_b/S1c_c/
  S1b/S1/K2/K4 已冻结，禁止重跑；S1e/S1g 暂停。
- 下一步：S1h PASS 说明 T=4/5 数据体可推广到 8 行写回，但其 rows1..7 仍是
  row0 复制；需继续做 8 行独立数据/地址探索（新变体、新登记、新单窗），并保持
  冻结表不重跑。
- 本次未触设备/adb/push，未改 guard，未 commit；仅新增
  `artifacts/xmnpu/p2gemm_static/s1h/`、扩展生成器/测试/设备脚本/设备测试、
  更新本笔记。

### 17.7 复现与验证命令

```bash
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static.py
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static_device.py
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py --check --variant s1h   # 当前 rc=0，guard strict PASS
# 18:42:41 已执行：
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py --run --confirm-window --variant s1h
```

### 17.8 S1h 真机单窗结果（18:42:41，lead）

- 命令：`tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py --run --confirm-window --variant s1h`。
- 结果：runner rc=0，instantiate 0.237 ms，Launch/StreamSync/DeviceSync 1.028 ms，
  graph-launch 1.028 ms；executed nodes=1、iters=1；buf a 16384 B fnv64
  `1a5d9984f75b0770`，buf c 16384 B fnv64 `d1fbe298dbdedd63`。
- 比较：out 16384 B，out_sha256 `37d1f4873e169cea82fb05fbad5ecd155b29ad43fc3c8f243508acc530140a46`
  == expected SHA，match=true，compare_bytes=16384，output_size_ok=true。
- 健康/清理：health before/after OK（boot_id `26dedf3e-…` 不变、uid=0），
  cleanup ok，attempts=1，retry=false，remote 目录已删除。
- 证据：`artifacts/xmnpu/p2gemm_static/evidence_s1h_20261223_184241/`
  （result.json、runner.txt、health_before.json、health_after.json、
  sha256sums.txt、out.bin、run_s1h.sh）。
- 结论：S1d 骨架 + 7 组 `a20 T=8` + `sync4 low=0x7000` 写回 rows1..7 的
  扩展在真机 PASS，16384 B 全 8 行与 numpy expected 逐位一致；T=4/5 数据体与
  C 8 行写回可推广。限制：rows1..7 仍是 row0 的复制，不是独立 GEMM 行累加；
  独立 8 行地址/数据将至后续新变体验证。

## 18. S1i：8 行独立数据/地址静态探针（已登记；真机单窗 PASS，2026-12-24）

**状态**：**已登记 + 真机单窗 PASS（2026-12-24 04:50:10，§18.8）**。新
ELF/plan/input/expected/meta 位于 `artifacts/xmnpu/p2gemm_static/s1i/`；
kc-guard3 独立复核后登记（`notes/xmnpu-guard-review-gemm-s1i.md`、guard
§9.61），`--check --variant s1i` 现在 rc=0（strict PASS，waived=26；
`--no-waiver` 仍 FAIL errors=26，只属 device-only policy，未获得永久 waiver）。
本节 §18.1–§18.5 保留离线交付时的设计与验证记录，§18.8 为窗口实测。

### 18.1 目标与设计约束

- 响应 §16.3/§17.6 的下一步：S1d/S1h 只验证 T=4/5 数据体 + 8 行写回
  （S1h rows1..7 是 row0 复制）；S1i 要让 8 行各自有独立的 A 行、独立的
  scalar、独立的 C 行偏移，并由独立 NumPy 参考生成全 8 行 expected。
- 沿用 S1d/S1h 已在真机 PASS 的元素，不做再发明：
  - stock unary 4 参数骨架：prefix 0..7、word8 d44、A_SETUP 9..33、
    marker 34、stock cleanup、C_SETUP、EXIT；
  - S1d/S1h 的 2×a00 T=4/T=5 + MUL/ADD + a20 T=8 数据体；
    word47 `sync4 low=0`；word8 保留 d44（不删、不换成 count read）；
  - 4-arg `0003020304020502`（u32:0 ×2）、ABI vreg=11/dsmem=128 单位/
    `.dsmem` symbol/.bss=0x20000、info word2=7、A/C box 512x8、
    plan a/c 16384 zero、block=512 dispatch=1 traversal=0 shared=0x20000。
- 8 行独立必须落在已验证的几何内：A box 512x8 ⇒ A window 0x0..0x4000 可容纳
  8 行；C box 512x8 ⇒ C window 0x10000..0x14000 可容纳 8 行；row r 使用
  `v4=0x800*r+v0`（A vector）、`v5=0x800*r`（A scalar）、
  `v8=0x10000+0x800*r+v0`（C row）。由 S1d/S1h 的 `f00=0x1700c` /
  `f10=0x100c` 8 行 box 与 rowparam 的 `T=9` uniform-offset 先例支撑。

### 18.2 ELF 布局（176 words，1408 B text + pad = 3264 B ELF）

| 区域 | 词索引 | 内容 |
|---|---:|---|
| stock prefix | 0..7 | stock unary prologue |
| word8 | 8 | stock d44 `0xD44F7F0200000017`（保留） |
| A_SETUP | 9..33 | stock unary A_SETUP（f00=0x1700c） |
| marker | 34 | d4c/06 |
| init | 35..44 | S1d/S1h init；仅 word37 从 `movi v4=0x800` 改为 `movi v4=0` |
| row0 body | 45..51 | a00 T=4、a00 T=5、sync4 low=0、MUL、ADD、a20 T=8、sync4 low=0x7000 |
| rows1..7 | 52..142 | 7×13 词独立行组（见下） |
| tail | 143..145 | sync7、sync3、d4c/06 marker |
| cleanup | 146..149 | stock cleanup（4 词） |
| C_SETUP | 150..173 | stock unary C_SETUP（f10=0x100c） |
| EXIT/pad | 174, 175 | stock EXIT、1×NOP |

每行 r=1..7 的 13 词组（起点 `52+13*(r-1)`）：
`movi v4=0x800*r`、`v4+=v0`、`movi v5=0x800*r`、
`movi v8=0x10000+0x800*r`、`v8+=v0`、`a00 T=4 reg=2`、`a00 T=5 reg=3`、
`sync4 low=0`、`movi v1=0`、`MUL 602/00`、`ADD 602/01`、
`a20 T=8 reg=1`、`sync4 low=0x7000`。row r 读 A 的 row r（v4 是向量偏移；
v5 是常量偏移，硬件 broadcast 到 512 lanes），写 C 的 row r；每行完全独立。

### 18.3 ABI / plan / 输入 / 期望

- `k_arg=0003020304020502`，`k_abi=1c0b00012026000018000000`，
  `info=000000000000000007000000`，`.bss=0x20000` 且带
  `llvm.xmnpu.kernel.ProbeGemmStaticS1i8RowIndependentF32.dsmem`；
  template `gemm_probe_static_s1i_f32`、module
  `probe_p2_gemm_static_s1i.mida`。
- plan：`buf a 16384 zero`、`buf c 16384 zero`；args
  `tma:a:3:0:512,8,1:512,8,1,1:512,8,1,1`、
  `tma:c:3:1:512,8,1:512,8,1,1:512,8,1,1`、`u32:0`、`u32:0`；
  `block=512 dispatch=1 traversal=0 shared=0x20000`。
- 输入：8×512 f32 独立标准正态（seed 20261226，16384 B）。
- 期望：独立 NumPy（非 `simulate_s1b`/`simulate_s`）逐行计算
  `y[r,i]=rn(+0.0f+rn(x[r,i]*x[r,0]))`，全 8 行 16384 B；并已用向量化独立式
  `(x * x[:,0:1]).astype(np.float32)` 复核 exact equal（max_abs=0.0）。
  8 行 expected 的 SHA 各不相同；row0 expected SHA
  `d4946385c92438f9b9d09e9546d0a4864a5a3602fe8c97864dd1b0096eeff3b9`
  （与 S1h 的 row0 不同：S1i 的 word37=0 使 row0 用 A row0，而非 A row1）。

### 18.4 与 S1h / S1d / static8 的逐词对照

- **vs S1h**：两者都是 176 词、stock 0..34、init 35..44（仅 word37：S1h
  `v4=0x800`，S1i `v4=0`）、row0 body 45..51 相同、word8 d44、word47
  low=0、4-arg、ABI、box 相同。S1h 在 52..79 放 7×4 词“只写回”组
  （`movi v8`/`v8+=v0`/`a20 T=8`/store wait），rows1..7 是 row0 复制；
  S1i 在 52..142 放 7×13 词完整独立行组，tail 后移到 143..175。
  其余 123 个词位置因 row 组长度不同而整体位移，未被改写的语义逐词沿用。
- **vs S1d**：S1d 是同一 S1d/S1h 数据体的单行版（144 词、只比较 row0
  2048 B，rows1..7 为 undefined）；S1i 保留其 row0 数据体并扩展七个独立
  行组，同时把 word37 从 `0x800` 改 0 使 row0 使用 A row0。S1i 的
  word47 low=0 与 S1d 一致。
- **vs static8**：static8 是 stock 144 词、8×a00 T=0/2..8 + 8×ABS→ADD +
  8×a20、1 行/步的静态 8 行；S1i 保持同一 stock 骨架与 8 行 box，但数据体
  改为每行 2×a00 T=4/5 + MUL/ADD + a20 T=8，word37=0，输入/expected 全新。
- **vs stock / v3a / v4（§6，旧 P-G1 路线）**：stock unary 是 144 词、
  无 count arg、8 行 × `a00 T=0/2..8` + `ABS`→`ADD` 的静态基线（真机 PASS）；
  v3a 是 stock 骨架 + 自写 TMA 计数循环/回边（真机 FAIL，StreamSync/DeviceSync=14）；
  v4 `cleanup2` 是带循环/回边的 TMA 计数循环（FAIL），v4 `static2` 虽去循环但
  box=2 与 stock 8 行 setup 不匹配（rc=0、输出错）。S1i 不沿用任何计数循环/
  回边，也不再走 P-G1 的 count-read 路线；它是 stock 4 参数骨架 + S1d/S1h
  已验证数据体的 8 行独立静态展开（`d44` 保留在 word8，作为 stock 前向
  early-exit guard（word8→32），不是 count read），
  因此与 v3a/v4/P-G1 的循环失败机制不同；其 176 词长度来自 7×13 词的独立
  行组，而不是循环或计数更新。

### 18.5 本地验证、guard strict 预检与产物 SHA

- 生成器：`tools/xmnpu_p2_gemm_static.py --emit-s1i`（也可 `--list-s1i`）。
- 独立重放：把 `--emit-s1i` 写到一个临时目录，5 个产物文件 + `SHA256SUMS`
  与 `artifacts/xmnpu/p2gemm_static/s1i/` 全部 byte-identical。
- 测试（离线交付时，2026-12-24）：
  - `tools/test_xmnpu_p2_gemm_static.py` → **1145/1145 PASS**；
  - `tools/test_xmnpu_p2_gemm_static_device.py` → **74/74 OK**；
  - `tools/test_xmnpu_guard.py` → **184 passed, 0 failed**；
  - `tools/test_xmnpu_preflight.py` → **65 tests OK**；
  - `tools/test_xmnpu_guard_gemm_v5_registry.py` → **7 tests OK**。
- **登记前离线状态**：`--check --variant s1i` 曾 rc=1（PIN 全中；guard strict
  errors=26 = 2×`ISA_CTRL_UNVERIFIED` d4c/06 + 24×`ISA_SYNC_UNVERIFIED`，
  无 meta/plan 绑定问题）。
- **登记后（kc-guard3，2026-12-24）**：guard 188/188、gemm 1145/1145、
  device 74/74、preflight 65/65、registry 7/7 全 PASS；
  `--check --variant s1i` **rc=0（LOCAL CHECK PASS）**：PIN 5 SHA 命中，
  guard strict PASS errors=0 waived=26；`--no-waiver` 仍 FAIL errors=26
  （2×d4c/06 + 24×d60 policy-only，未永久豁免）。
- 产物 SHA-256（`artifacts/xmnpu/p2gemm_static/s1i/`）：
  - ELF `69dc52d4201420cf186337b54ca09fef45370fbef7127b2971215fd4acd83515`
    （`probe_ProbeGemmStaticS1i8RowIndependentF32_69dc52d420.elf`，3264 B）
  - plan `cba8309f90cedbe647b5c1f831f4830308d408f47851e30a9d92cd6e0e1b28aa`
    （`gemm_static_s1i.xkg`，500 B）
  - input `c2ecafa38dd459103b0d0b10faf29391010c5ccbc32880e83f803eaac3ca81ff`
    （`gemm_static_s1i.input.bin`，16384 B）
  - expected `ff0d658117e6f77e4377a37f4ebd8163ba0325e9ec0b80ae63c9711fc127fb0e`
    （`gemm_static_s1i.expected.bin`，16384 B）
  - meta `d45ac5f7fff41b8f1dd4cb99ffa08721b70657007027304d4aaaacc577289a36`
    （`meta.json`）
- guard 审查所需契约：176 词；前缀 0..34 stock + word8 d44；init 35..44
  （word37=0）；row0 45..51；7×13 行组 52..142；143..145 sync7/sync3/marker；
  146..149 stock cleanup；150..173 stock C_SETUP；174 EXIT；175 NOP。禁止
  d4c/02 回边或任何 count read/update；只允许 plan 中 a/c 16384、A/C box
  512x8、u32:0 ×2、launch 512/1/0/0x20000；必须对全部 16384 B 比较，
  禁止复用 S1d/S1h/S1b 的期望或只比 row0。

### 18.6 风险与真机窗口前置条件（离线交付时记录）

以下为窗口前风险清单；窗口结果见 §18.8。新组合已由窗口 PASS 验证，剩余
限制（scalar broadcast 依赖、仓库冻结节、窗口纪律）继续有效。

- **新组合在当时未被真机验证**：S1i 首次把八组“2×a00 low=0 + 2×sync（load low=0、
  store low=0x7000） + a20 T=8”顺序串在同一个 stock 8 行 box 上。S1d 证明
  单组可 PASS，S1h 证明 8×a20 写回可 PASS，static8 证明多 sync 静态 8 行
  可 PASS，但三者的确切组合尚未运行。若 FAIL，优先怀疑的是该组合的
  sync/流水顺序或 8 行 A_SETUP 的多次 load wait，而不是数据体语义本身。
- **行 0 与 S1h 不同**：S1i word37=0（`v4=0`），row0 是
  `A[0,i]*A[0,0]`，因此 expected row0 与 S1h/S1d 的
  `6d7cef74…` 不同；不要误用旧输入/期望。输入 seed 也是新的 20261226。
- **scalar broadcast 仍依赖硬件 uniform-offset 语义**：v5 每行是一个 512
  lane 相同的 0x800*r 偏移；rowparam 已验证 stock 的 T=9 uniform offset，
  但 S1i 的每个 row 都依赖同一机制。
- **登记与窗口（已完成）**：kc-guard3 已按精确 SHA 登记并新增
  `gemm_probe_static_s1i_f32` 契约/负例，`--check` rc=0；lead 已执行唯一
  一次真机单窗（持锁、confirm-window、timeout 30、前后健康、清理），
  **PASS**（§18.8）。S1/S1b/S1c_b/S1c_c/S1f 冻结表不变。
- 离线交付时未改 guard/未触设备/未 commit；后续的 guard 登记（kc-guard3）
  与 lead 窗口/证据/提交见 §18.8 与 `notes/xmnpu-guard.md` §9.61。

### 18.7 复现与审查命令

```bash
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static.py --list-s1i
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static.py --emit-s1i
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static.py
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static_device.py
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py --check --variant s1i  # rc=0（已登记）
# 已完成唯一真机单窗（lead；勿重跑）：
# tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py --run --confirm-window --variant s1i
```

### 18.8 真机单窗结果（lead，唯一窗口，PASS）

- 时间/窗口：2026-12-24 04:50:10（本地）；`--variant s1i --run --confirm-window`；
  timeout 30s（runner 实测 elapsed_s=0.122；LaunchGraphAsync=0 StreamSync=0
  DeviceSync=0，1.064 ms）。
- 证据目录：`artifacts/xmnpu/p2gemm_static/evidence_s1i_20261224_045010/`
  （result.json、runner.txt、run_s1i.sh、out.bin、health_before/after.json、
  sha256sums.txt）。
- 结果：`ok=true match=true failed_at=null error=null`；输出 16384 B，
  `out_sha256=out_full_sha256=expected_sha256=`
  `ff0d658117e6f77e4377a37f4ebd8163ba0325e9ec0b80ae63c9711fc127fb0e`；
  全 8 行逐字节一致（16384/16384）。
- 健康：前后 `ok=true`、boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`
  不变、uptime 正常增长、transition_problems=[]；清理 rc=0；无重试。
- 结论：8 行各自独立的 A 行/scalar/C 行偏移 + 逐行 T=4/5/MUL/ADD/8×a00/sync4
  静态展开真机语义成立（该探针是逐行 elementwise 乘积，不是 A·B 点积 GEMM）。
  未写新冻结/失败条目；guard §9.61 仍为 device-only policy 风险提示。

## 19. S1g 后补真机单窗 PASS（2026-12-24 08:49，lead）

> 状态更新：S1g 不是重试——它在 12-23 已经 guard §9.56 登记（strict PASS
> waived=18），因 S1f FAIL 被 lead 暂停；后续在 S1d/S1h/S1i/AB0/AB1a/AB1b/AB2a
> 多次真机健康与离线分析后，lead 决定重新批准这一单变量静态探针，且只跑一次。
> S1e 仍设备 NOT RUN；loop8 继续 fail-closed。

- 探针：`static8` 保留 word8 stock `d44`，在 A_SETUP（word34 marker）后插入
  `d02/13 0x6004` count read，word35 起整体 +1，NOP 补齐为 160 词；无回边、
  无计数循环；plan 4 个 bind 参数（A/C TMA + 2×u32:0），A/C box 512×8、完整
  16384 B 比较，语义全 8 行 `y=x+1`（非 GEMM）。
- 文件与 pin（`--check --variant s1g` 全部一致）：
  - ELF `517223eddb6fefe1f6e847799cbb20a8b023611e0f838a68b7edf53e27695881`（3,264 B）
  - plan `17513d04e29046989618e98070a20d24acf6c99cabc784f894c0b7d5f0ba8a74`
  - input `927d0b929015dad769ea360c3e09b6ec0e1d1be35d5aa2559b3538c8b0474c3c`（16,384 B）
  - expected `06d97fbc5c9698c9995feab6fb49f7679391a8285510e8a67efad92f5f44df2f`
  - meta `c994ace465ccba88299d3b0709e4798baa91e66b20652c605bd368a69a354358`
  - precheck：`GUARD STRICT s1g PASS (waived=18)`；`LOCAL CHECK PASS (s1g;
    pinned SHA/meta/plan binding/guard strict; no adb)`。
- 单窗命令：`tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py --run
  --confirm-window --variant s1g`。
- 结果（evidence `artifacts/xmnpu/p2gemm_static/evidence_s1g_20261224_084903/`）：
  - 08:49:03–08:49:04；`ok=true`、`match=true`、`failed_at=null`、`error=null`；
    attempts=1、retry=false、variant_switch=false、guard_strict_required=true。
  - out 16,384 B、compare_bytes 16,384；
    `out_sha256=out_full_sha256=expected_sha256=06d97fbc…`（全 8 行 16,384/16,384
    逐字节一致）；独立 `cmp` 一致。
  - runner rc=0；instantiate 0.260 ms、launch/sync 1.462 ms；plan nodes=1
    edges=0 args=4 dispatch=1 block=512 shared=0x20000。
  - 健康：前后 ok、boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 未变、uid=0、
    transition_problems=[]；cleanup rc=0。
- 结论：在保留 word8 `d44` 的前提下，`d02/13 0x6004` 读 count 指令放在
  A_SETUP 后不破坏 A load / C store 的 8 行静态通路（至少 plan 中 count 参数
  为 0 的这一次）。结合 S1f（仅 d44→NOP FAIL）与 S1c_b（word8 d44 被 count read
  替换 FAIL）：**S1c_b 失败可归因于 word8 d44 缺失/替换，而非“count read 指令
  本身必然破坏 A 通路”**；S1g 消除了这一混淆。
- 未证明/仍未解：count read 置于 A_SETUP 之前、非零 count 的行为、count 驱动的
  分支/回边、zero-trip guard、TMA loop 体内 a00/a20 偏移重用、逐迭代 sync、
  `d4c/02` 等仍是 E0/E1/E3/E4 要验证的问题；S1g 无循环，不能作为 loop8/TMA
  循环安全性证据。loop8 仍 fail-closed；S1e 仍 NOT RUN。
- 文档/SDK：新结果回填本笔记、`notes/xmnpu-p2-loop8-analysis.md`（E2=已完成）、
  `notes/xmnpu-guard.md` §9.56 补记、`notes/xmnpu-toolchain-status.md` §62、
  `notes/xmnpu-v1-acceptance.md` 与 README；guard 代码/登记列表未改（S1g 仍在
  REVIEWED_P1_ELF_SHA256/BASELINE_PLAN_SHA256，无需移动）。
