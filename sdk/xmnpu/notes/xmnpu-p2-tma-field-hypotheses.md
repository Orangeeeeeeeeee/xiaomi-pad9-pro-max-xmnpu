# P2 AB2b/TMA 描述符字段离线证据整理与可检验假设（Q55）

> **2026-12-29 更正注（Q105/Q110/Q111，R139 集成）**：本笔记含历史阶段判断；其中“M8N 生产默认/安全默认/推荐 M8N 生产化”等表述以 Q105/Q110 为准更正为：M8N 为已设备验证的**探针专用/opt-in 生产替代候选**（未接 IR/lowering/CLI，非当前生产默认）；通用 GEMM 默认仍 **Route A**。AB2b 全解/P0-B2' 未验证；Gate M2 未达成不变。

> 日期 2026-12-29；执行：本地 Qwen 子代理（只读/主机离线；不触设备、不改代码、不 push）。
> 工作树 `.worktrees/qwen_tma_fields`，分支 `qwen/p2-tma-field-hypotheses`，基线 `b280dff`。
> 证据分级：[L1]=设备单窗已验证；[L2]=字节级/主机静态证明；[推断]=数值相关无字段解码；[猜测]=不可写成结论。

## 0. 结论（先读）
- **B box8 的 f00 值已被设备验证为 `0x10`（与 box1 相同）**：B8/M8N 仅搬 B 窗口（word48 立即数 `0x2000→0x8000`）+ body B 基址，f00(word49)=`0x10` 不变即 PASS。故 **f00/f10 低字段不是 box 行数编码**；行数由 plan `P3[1]` 承载。
- **f00/f10 位域语义仍未解码**（G1 高）；AINR 样本只扩展值域、无配对真值，不可外推。C box>1/C_SETUP 仍零样本（G4 高），2-desc C_SETUP 不可搬。
- **dispatch 行偏移 = box 起点行 = blockIdx（单位步长）**：c29 先验（tileir.py:574-590）+ W3（dispatch=2,H1）+ W4a（dispatch=8,d=0..7 全 h1_exact）一致；但泛化到其它几何/dispatch 未证（L3）。
- **W4b-full（单节点 dispatch=8+K=8）不建议**：H1 下 block d 消费 B 行 d..d+7，d≥1 越 8 行 tensor（d=7 读 14336B 超），W4a 只证 K=1 行 0 消费；无安全 oracle。M8N（8 节点×dispatch=1×K=8，16384B bit-exact）为已设备验证的探针专用/opt-in 生产替代候选（非生产默认）；通用 GEMM 默认仍 **Route A**（Q105/Q110/Q111）。

## 1. 描述符截面证据表（值→来源）
| 探针/合同 | desc | A/B/C box | f00/f10 | 窗口(A/B/C) | dispatch | K | 结果 | 来源 |
|---|---|---|---|---|---|---|---|---|
| AB2a `gemm_probe_ab2a_3desc_f32` | 3 | 1/1/1 | A`0x1b010` B`0x10` C`0x1006` | 0x0/0x2000/0x4000 | 8 | 1 | PASS 12-24 | ledger§1.1; gemm-ab2b§3; kernels_dense:87-172 |
| Probe-A `tma_probe_a_b2_f32_plan` | 3 | 1/2/1 | 同 AB2a（复用 ELF） | 0x0/0x2000/0x4000 | 1 | 1 | PASS 12-28 | ledger§1.2; window-design§1 |
| AB2b-B8 `tma_probe_ab2b_b8_f32` | 3 | 1/8/1 | A`0x1b010` B`0x10` C`0x1006` | 0x0/**0x8000**/0x4000 | 1 | 8 | PASS 12-28 | ledger§1.3; b8-impl:37-52 |
| AB2b-M8N `tma_probe_ab2b_m8k8_f32` | 3×8节点 | 1/8/1 | 同 B8（共享 B box8） | 0x0/0x8000/0x4000 | 1×8 | 8 | PASS 12-29 全8行 | ledger§1.5 |
| AB2b-W2 `tma_probe_ab2b_w2_f32` | 3 | 1/8/1 | 同 B8 | 0x0/0x8000/0x4000 | 2 | 1 | FAIL(row1=3*B1) | ledger§1.6; w2-audit |
| AB2b-W3 `tma_probe_ab2b_w3_f32` | 3 | 1/8/1 | 同 B8 | 0x0/0x8000/0x4000 | 2 | 1 | PASS(both_shift+1) | ledger§1.7; w3-audit |
| AB2b-W4a `tma_probe_ab2b_w4a_f32` | 3 | 1/8/1 | 同 B8 | 0x0/0x8000/0x4000 | 8 | 1 | PASS 全8行 d=7无fault | w4a§10; Q54 fe37512 |
| stock unary/AB1b（2-desc） | 2 | 8/–/8 | A`0x1700c` C`0x100c` | –/–/0x10000 | 1 | 7 | PASS | gemm-ab2b§3; c8-evidence§2 |
| gather*TmaSt（1-desc） | 1 | –/–/rows1..128 | f10 固定`0x1a00e` | – | 1 | 63/64 | PASS | cfg-decode:150-176 |

窗口字（d200*）：B box1 `0xd2000f0100002000`→B box8 `0xd2000f0100008000`（仅基址立即数变）；C `0xd2001f0100004000`；stock C `0xd2001f0100010000`；A 侧邻近 `0xd201ef000000001b`（语义 TBD）。plan TMA blob 编码 `build_tma_desc`（kgraph_run.cpp:851-878，p3[1]=box rows @:875-876）；guard 仅查 p3[2]（guard.py:10202），不查 p3[1]/不解码 f00/f10。

## 2. 事实 / 未定语义 / 猜测 分层
**已证事实**：[L1] B box8@f00=0x10+窗0x8000+P3[1]=8 设备 PASS（B8/M8N）；[L1] dispatch=2/8 行偏移=box 起点=d（W3/W4a）；[L1] C store 行偏移=d（W2 H5 字节级）；[L2] 3-desc 992 可定位样本全 P3[1]=1、C 恒 box1 f10=0x1006；[L2] 宽度不变 f00/f10（rowparam 宽 256/2 同角色值）。
**测量值但语义未定**：f00/f10 低 32-bit 全部位域（bits[17:16]/[15:12]/[4]/[3:1]/[0]）是否编码 role/trigger/窗口选择/elem size——未知（isa.py:236-237 仅 ISA 分类，asm.py 无解码器）；d200* 窗口字上 16-bit `0xd2000f01/0xd2001f01` 语义未知（仅基址立即数与窗口数值相关[推断]）；AINR 值域（`0x2501a/0x701a/0xb016/0x13004/0x1000d00c…`）无配对真值[已审计负结果]。
**纯猜测（禁止写成结论）**：f00/f10 低字段=box 行数/字节/stride 的任何公式；B/C box8 的 f00/f10 取值；把 stock 2-desc setup 搬 3-desc；C box8 f10=`0x1006` 或 `0x100c`。

## 3. f00/f10 编码结构可检验假设
值域（低立即数）：A`0x1b010` B`0x10` C`0x1006` stockA`0x1700c` stockC`0x100c` gather`0x1a00e`。
- **H0「低字段=box 行数」——已否证[L1]**：B box1 与 box8 同为 `0x10`（B8/M8N）；gather f10 固定 `0x1a00e` 而 P3[1]=1..128。→ 行数由 plan P3[1] 承载，f00/f10 非行数编码。
- **H1「高位编码角色/描述符家族」——中低置信[推断]**：A/B/C/stock/gather 高位互异（`0x1b`/`0x00`/`0x1`/`0x17`/`0x1a`），A、B 同 box1 已不同（`0x1b010` vs `0x10`）→ 角色相关。判别实验：固定几何下受控角色交换 + 设备差分（需权威样本，禁盲扫）。
- **H2「f00/f10=TMA load/store 触发配置字，低位打包{role,trigger,可能窗口选择}」——低置信[猜测]**：ISA 分类「config/sync with low imm only」；位位置未知。判别：f10 bitfield 权威解码或受控字段变化+设备差分。
- **H3「d200* 窗口字低 32-bit=窗口基址，上 16-bit 角色常量」——中置信[推断]**：`0x2000/0x4000/0x8000/0x10000` 数值一致；B8 移窗 0x2000→0x8000 PASS 支持「基址立即数」但高位未解码。窗口大小不在此字（由 P3[0]*P3[1]*4 蕴含）。
- **与 elem size 关系**：语料无 f16/f32 描述符族对照，**不可推测**。

## 4. C box>1 / C_SETUP（阻塞与最小探针序列，仅设计）
**缺什么**：3-desc C box>1 权威样本零（992 全 P3[1]=1、C 恒 box1）；f10 位域未解码；C box8 的 f10 取值未知；C box8@[0x4000,0x8000) 与 B[0x8000,0xC000) 几何不重叠但硬件时序/相位未知[推断]（c8-evidence§2/§5）。
**为何 2-desc C_SETUP 不能直接复制**：唯一 8 行 C_SETUP 先例在 2-desc unary（`AB1_STOCK_WORDS[106:130]`，24 词、f10=`0x100c`、窗 0x10000）；与 3-desc C_SETUP（恒 23 词、f10=`0x1006`）**21/21 前置词全不同**，role/ABI/窗口/desc 数均不同构（ledger§1.4；c8-evidence§2）。
**所需证据**：(a) 可审计 3-desc C box>1 参考样本（vendor/ROM/已批准只读 dump，含 C slot f10、C_SETUP 窗口字、plan P3[1]、C_SETUP 长度/内容）或 (b) f10 bitfield 解码；+ 窗口/时序冲突证据 + plan/descriptor/shape/stride/box 配对真值。
**最小探针序列（仅设计，不执行）**：① 取得权威样本或 f10 解码（G1/G7 根因）→ ② 离线设计 C_SETUP 8 行（窗口字/f10/cfg/bind、与 B box8 不重叠校验、192+ 词设计稿与 8 行 expected，不生成 ELF）→ ③ 新增独立 guard 合同（新模板名/SHA/plan 合同，`--no-waiver` 语义不变，本地 `--local-only`/静态全过）→ ④ lead 批准唯一单窗（持锁/timeout/boot_id 钉扎/失败即停/证据落盘）。**预期/判别**：C box8 全 8 行 bit-exact→C_SETUP 8 行在该几何合法；若 f10 须变→解码 f10；若窗口重叠→搬迁。**风险**：OOB（C box8 16KiB 窗口重叠）、窗口重叠、未知 f10 字段、挂死。**前置**：权威样本或解码 + guard 合同 + 静态检查齐备。

## 5. 现在能安全做 / 必须等 / 禁止猜测
**能安全做（离线）**：本证据整理；探针序列设计；guard 只读清单；M8N 作为探针专用/opt-in 生产替代候选（dispatch=1 避开未解 dispatch 偏移，非生产默认；Q105/Q110/Q111）；conv GEMM 路线（Route A，通用 GEMM 默认，设备验证 f16）。
**必须等**：权威 3-desc B box8/C box>1 样本或 f00/f10 解码；lead 批准设备单窗；窗前沿持锁重测 runner SHA（Q45 G1，当前 pin `6cccfb7a…`/179896B）。
**禁止猜测**：B/C box8 的 f00/f10 低字段值；搬 stock 2-desc setup 到 3-desc；设备盲扫字段；把「dispatch 行偏移」写成已完全证明的硬件规律（泛化未证 L3）；把 W4a PASS 当生产/Gate M2；假设 C box8 f10=`0x1006`/`0x100c`。

## 6. 对 W4b（K=8）与生产化（M8N/Q47）的影响
**W4b-full 不建议**（w4b-design§0/§2）：H1 下 block d 消费 B 行 d..d+7，d≥1 越 8 行 tensor（d=7 读 14336B 超 ab 尾）；W4a 只证 K=1 行 0 消费（OOB 行仅搬运不消费），K=8 时被消费风险显著升高；偏移施加位置（TMA 源 vs VMEM 读）未解码无法补偿；**无安全 oracle**。**W4b-lite 可选**（dispatch=2+K=2，B 行 d..d+1，d=1 行 1..2 全在界内）仅作机制探针区分偏移施加位置与累加顺序，需新 K=2 ELF/合同、lead 单独批准、不阻塞生产。
**生产化**：M8N 是唯一全 8 行 bit-exact f32 GEMM 证据（dispatch=1 避开未解语义）；Route A（MatMul/Gemm→1×1 conv f16）已 dev-verify 单窗 PASS（max_abs 0.00088）为通用 f16 GEMM 路线；AB2b 为固定几何手写探针**不能作通用生产 GEMM**。Gate M2 未达成、v1.0 验收 3 PARTIAL。生成式后端硬限 box_rows=1 且拒 row_tiles>1（tileir.py:574-590），无法发 B box8。M8N 生产化需 IR/lowerer 发 8 节点共享 B 布局（Q47 G-P0-1..4）+ K-loop/C box1 + 精度契约 + 性能 A/B（G-P2-1）。

## 7. 阻塞项与下一步建议
**阻塞**：G1 f00/f10 语义（高）；G4 C 多行输出/C_SETUP（高）；G2 窗口/地址边界（中）；G3 dispatch×box 泛化（中高）；G7 AINR/独立复现（高）。
**下一步**：① 优先取得权威 3-desc B box8/C box>1 参考或 f00/f10 解码（根因）；② 推进 M8N 生产化（Route A conv GEMM 或 Route B IR/lowerer）；③ W4b-lite 可选机制探针；④ 性能受控 A/B。**不盲扫字段、不猜低字段、不未验证上机**。

## 8. 引用
笔记：`notes/xmnpu-p2-tma-field-evidence.md`（§2/§5/§6/§10）、`xmnpu-p2-gemm-ab2b.md`（§2/§3/§6/§8）、`xmnpu-p2-tma-cfg-decode.md`、`xmnpu-ab2b-probe-ledger.md`、`xmnpu-p2-ab2b-c8-evidence.md`、`xmnpu-p2-ab2b-b8-implementation.md:37-52`、`xmnpu-p2-ab2b-w2/w3-result-audit.md`、`xmnpu-p2-ab2b-compiler-production-gaps.md`（Q47）、`xmnpu-p2-tma-loop-decision.md`。分支：`ds/p2-ab2b-w4a`（w4a§10）、`beam/p2-ab2b-w4b-design`、`beam/p2-ab2b-window-design`、Q53 `8cfcbb0`、Q54 `fe37512`、Q46 `804aef5`、Q47 `34cb63d`、Q49 `0a6d28f`。源码：`tools/npu/src/xmnpu_kgraph_run.cpp:851-878`、`tools/xmnpu_guard.py:10202/11997`、`tools/xmnpu_tileir.py:574-590`、`tools/xmnpu_isa.py:236-237`、`tools/xmnpu_kernels_dense.py:87-172`。样本：`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/device_samples_20261228/`（AINR，只读，负结果）。

---
_Q55 本地 Qwen 子代理，2026-12-29。只读离线；未触设备、未改代码、未 push。仅新增本笔记。_