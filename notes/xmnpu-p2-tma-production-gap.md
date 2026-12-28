# P2 TMA/AB2b 探针生产化差距审计

> 只读审计笔记（主机/离线；未触设备、未改代码/现有测试/夹具、未 push、未改 Timeline）。
> 审计基线：worktree `qwen_tma_prod_gap` @ `52bde77`（main）；ds 分支 `ds/p2-ab2b-b8` @ `d199798`。
> 审计日期：2026-12-28。审计者：`local-qwen4-tma-gap`（Qwen 子代理，供 lead 更新 Gate M2 口径与后续设备窗决策）。
> 范围：仅 P2 TMA/AB2b 探针线（AB2a / Probe-A / AB2b-B8）；不展开与 Q36/Q35 无关的编译器部分。
> 证据分级：**[设备已验证]**=有单窗真机 PASS 证据；**[仅主机静态]**=仅主机仿真/guard/测试；**[推断]**=无设备证据的推理。

## 0. 结论摘要

- 三探针构成递进证据链：AB2a（3-desc box1 + dispatch=8，C 全 8 行比较）→ Probe-A（B box2 + dispatch=1，仅 C row0）→ AB2b-B8（B box8 + 窗口 0x8000 + K=8 静态展开，C row0 逐字节、B 8 行全参与）。
- **AB2b-B8 单窗 PASS 是"受控单窗已验证事实"，不是生产可用**：C row1..7 未定义、f00/f10 语义未解码、未一般化到 M>8/K>8/其它宽度、无性能对照、无独立复现。
- Gate M2 未达成（GEMM/Transpose/通用 Conv 生成式代码生成缺失）；v1.0 验收 3（性能）仍 PARTIAL。
- `notes/xmnpu-p2-gemm-ab2b-args-fields.md` **不存在**（逐分支 `git cat-file`/`git log --diff-filter=A` 验证均无）；最接近的是 `notes/xmnpu-p2-tma-field-evidence.md`。

### 0.1 关键数字速查（AB2b-B8，供 lead 引用）

| 项 | 值 |
|---|---|
| ELF sha256 | `2c789098ea1b94cd174f97aa15aa2fc6bd6bbe73ae1b1461511c4b09fec50018`（3168B / 192 词） |
| plan sha256 | `97540bcba0c7f26afab24a744e83b062365fa7d88028f216866a5037f18c84fd`（1143B） |
| input sha256 | `b1e6cee6d7284a089a82b41896b34fd351e2f2af513752c9bf73343051d613b0`（32768B） |
| expected sha256 | `0f858de63d1e6c7cd0c4294899d6afb66ebd4ce7bfd36e3b058c5d39871173f2`（2048B） |
| out.bin 全文件 sha256 | `0fac0d4ac5141c73bc05f9e667ee6ce088582996217a3208796dd7c07f3613af`（16384B） |
| out[0:2048] vs expected | match=True（本审计独立复核） |
| boot_id（前后不变） | `26dedf3e-08ea-45fa-84f7-a615a0c1101a`；uptime 932643.35→932643.78（无重启） |
| 执行 | elapsed 0.13s；graph-launch avg 1.058ms；attempts=1 retry=false variant_switch=false |
| guard | strict PASS waived=18（2×ISA_CTRL_UNVERIFIED + 16×ISA_SYNC_UNVERIFIED）；--no-waiver FAIL 18 |

## 1. 三探针精确建立 / 未建立什么

| 探针 | kernel/ELF | 窗口 | B rows | dispatch | K 展开 | oracle 比较 | 设备状态 | 证据位置 | 提交 |
|---|---|---|---|---|---|---|---|---|---|
| AB2a | `ProbeGemmAb2aM8K1N512F32` 128 词 2672B sha `7cca64e1…` | A offset0 / B base 0x2000 / C store base 0x4000（box1+dispatch=8） | box1（8 行复制，行映射被掩盖） | 8 | K=1 | C 全 8 行 16384B 逐字节（sha `e751b161…`） | PASS 2026-12-24 08:27:28，boot_id 未变，cleanup ok | `evidence_ab2a_20261224_082728/`（gitignored） | ds 分支；guard §9.65 `tools/xmnpu_guard.py:839-847` |
| Probe-A | 复用 AB2a ELF 逐字节（sha `7cca64e1…`） | A[0,0x800) / B[0x2000,0x3000) / C[0x4000,0x4800) | box2（row1 加载但不消费） | 1 | K=1 | C row0 2048B 逐字节（sha `7dcc5f80…`） | PASS 2026-12-28 20:21:52，boot_id 未变，cleanup ok | `evidence_tma_probe_a_20261228_202152/` | `a09b808`/`a3cb557`/`ed1b6a5`（ds/p2-tma-probe-a） |
| AB2b-B8 | `ProbeAb2bB8M8K8N512F32` 192 词 3168B sha `2c789098ea…` | A[0,0x800) / B[0x8000,0xC000) / C[0x4000,0x4800) | box8（row k 在 0x8000+0x800k，8 行全参与 C[0]） | 1 | K=8 静态展开（8 轮×8 词，MUL+ADD 无 FMA） | C row0 2048B 逐字节（sha `0f858de6…`） | PASS 2026-12-28 22:54:26，boot_id 未变，无重启，cleanup ok | `ab2b_b8_evidence_20261228_225426/`（main 只读）+ worktree `evidence_tma_probe_ab2b_b8_20261228_225426/` | `36c2dc2` 设计 / `e5df020` 实现 / `d199798` 设备证据（ds/p2-ab2b-b8） |

### 1.1 各探针建立 / 未建立

**AB2a [设备已验证]** 建立：3-desc DemoAdd ABI（A/B/C 描述符 slot 0/2/4 + 3 u32 slot 6/7/8）、box512×1 + dispatch=8、A 窗口 T=9 4B uniform 标量读取、A/B 共享 32768B 父 buffer subbuf 绑定、C 8 行写回全比较。未建立：B box8、K=8 累加、B 行映射（8 行复制掩盖）、3-desc 8 行 C_SETUP（`notes/xmnpu-p2-gemm-ab2.md:14,36`）。

**Probe-A [设备已验证]** 建立：B box2 + dispatch=1 组合在当前输入/窗口下可执行、C row0 逐字节；改 B row1 不改变输出（row1 加载但不消费）；C row1..7 读 +0、out[2048:] 全零（硬件写满 C 8 行，但合同只比较 row0）。未建立：B row1 映射正确性、C 全 8 行合同、第二窗/扫参（`notes/xmnpu-p2-tma-probe-a.md` §8）。

**AB2b-B8 [设备已验证]** 建立：B 窗口 0x8000 + B box8（0x4000B）+ K=8 静态展开（无 FMA）+ 192 词 + dispatch=1，C row0 与两次舍入 oracle 逐字节一致；B 8 行（row k 在 0x8000+0x800k）全参与 C[0]——B[k,i]=(k+1)·B0[i] 各行互异，错行会致值不同，故逐字节一致蕴含行映射正确 **[设备已验证+推断]**；A/C 窗口/几何/f00/f10 不变。未建立：C row1..7（未定义；out[2048:] 全零与"未写、缓冲零初始化"一致但非证明）、f00/f10 语义、M>8/K>8/其它宽度、dispatch>1×box>1、性能对照（`notes/xmnpu-p2-ab2b-b8-implementation.md` §9）。

## 2. 到生产化/通用 3-desc B box>1 的差距清单

| # | 类别 | 现有证据 | 阻塞级别 | 离线/设备窗 |
|---|---|---|---|---|
| G1 | 字段/描述符语义（f00/f10） | 仅 ISA 分类：`tools/xmnpu_isa.py:236-237`（0xF00/0xF10 CFG low-imm-only）、`notes/xmnpu-isa-draft.md:233,255`（"具体字段未解"）、`tools/xmnpu_asm.py` 无解码/编码器；AB2b-B8 保持已证值成功，未解码 | 高（一般化阻塞） | 需权威参考样本或设备差分；**不建议盲扫** |
| G2 | 布局/窗口/地址边界 | B box8 需窗口 0x8000（0x2000 会覆盖 C 0x4000）；已证 0x8000+0x4000=0xC000<shared 0x20000、三窗不重叠；窗口冲突规则未解码 | 中 | 离线设计 + 设备确认 |
| G3 | dispatch/遍历组合 | dispatch=1×box8（AB2b-B8）、dispatch=8×box1（AB2a）、dispatch=1×box2（Probe-A）已证；dispatch>1×box>1 未证；traversal 仅 0 | 中高 | 离线设计 + 设备窗 |
| G4 | 输出多行 | C row0 三探针均证；AB2a 经 dispatch=8×box1 证 8 行写回；box8+dispatch=1 下 C row1..7 输出未证（需 C_SETUP 8 行） | 高 | 离线设计 + 设备窗 |
| G5 | 静态守卫与 waiver 边界 | waived=18 按精确 SHA（2×ISA_CTRL + 16×ISA_SYNC）；guard 通用 TMA 解析不校验 p3[1] 与 f00/f10 一致性（仅 `tools/xmnpu_guard.py:9718` 查 p3[2]）；PLAN_AB2B_B8_SHA 含注释 fail-closed；waiver 文本"device NOT RUN"写于设备执行前未更新 | 中 | 离线 |
| G6 | 性能/稳定性 | 仅单次执行（elapsed 0.13s、graph-launch avg 1.058ms，记录值非对照）；无 K=8 vs dispatch=8 对照、无重复/稳定性窗、无控频 | 中 | 设备窗 |
| G7 | AINR 对照与独立复现 | AINR bell 不可审计（无 plan/xkg、无 3-desc B box>1）；`tools/check_xmnpu_p2_tma_field_evidence.py` ok=true / ab2b_blocked=true / f00_f10_semantics_decoded=false；独立复现仅此一窗 | 高 | 需权威样本或设备窗 |
| G8 | 文档/SDK 入册 | ds 分支（d199798）未集成 main；main `notes/xmnpu-toolchain-status.md:7` 未含 AB2b-B8 设备 PASS；sdk/roadmap/release-notes 未同步 | 中 | 离线集成 |

## 3. 下一步最小实验/验证建议（排序；仅设计，未执行）

1. **[离线·前置] 取得权威 3-desc B box>1 参考样本，或解码 f00/f10**：这是 G1/G7 的根因；AB2b-B8 已在无解码下得到可用配置，但一般化（其它宽度/角色）仍需 f00/f10 语义。预期证据：可审计的 3-desc B box>1 参考 ELF/plan + 窗口布局。风险：若无权威样本，只能靠设备差分（改码实验），违反"不盲扫"约束——故列为前置而非立即执行。
2. **[离线] C_SETUP 8 行设计**：把 oracle 扩到 C row1..7（G4）。依赖 B box8（已有）+ C box8 setup 依据。预期证据：192+ 词 kernel 设计稿 + 8 行 expected。风险：C_SETUP 8 行无先例，需先确认 C 描述符 box8 合法性。
3. **[设备窗·待 1/2] AB2b-C8 全 8 行比较单窗**：验证 C row1..7。预期证据：8 行 16384B 逐字节。风险：需 lead 批准单窗、持锁、超时、boot_id 钉扎。
4. **[离线] dispatch>1 × box>1 组合设计**（G3）：预期证据：新 plan 几何 + guard 合同。风险：dispatch 与 box 交互无先例。
5. **[设备窗] 性能对照**（G6，属 Gate M2 性能证据）：K=8 静态展开 vs dispatch=8×box1，控频、多次、记录 elapsed/graph-launch。预期证据：性能比 ≥70–80% 判定。风险：需受控同精度 A/B 口径（验收 3 仍 PARTIAL）。

**明确不建议**：盲扫 f00/f10 低字段、未登记 SHA 上机试错、重叠/相接窗口、无界循环、放宽 guard/waiver、猜值试错找 B box8 setup（`notes/xmnpu-p2-ab2b-window-design.md` 失败分支、`notes/xmnpu-p2-gemm-ab2b.md` §6 已排除捷径）。

## 4. Gate M2 与 v1.0 验收 3 状态建议 + 可引用限制性表述

- **Gate M2 未达成**。路线图 `notes/xmnpu-general-compiler-roadmap.md:63` 要求"任意广播逐点图/Reduce 图无需手写内核即生成并逐位通过；至少 GEMM、Transpose、通用 Conv 各 1 类由生成器覆盖；生成内核性能 ≥ 手写内核的 70–80%"；`:93` Gate M2 表行同口径。当前 TMA 探针仅是 3-desc DemoAdd ABI 探针，**不构成 GEMM 生成覆盖**，GEMM/Transpose/通用 Conv 代码生成缺失。
- **v1.0 验收 3（性能）仍 PARTIAL**（`notes/xmnpu-v1-acceptance.md:4`："验收 3/4 仍 PARTIAL"）。

**可直接引用的限制性表述**（避免把单窗 PASS 写成 AB2b 生产可用）：

1. 「AB2b-B8 单窗 PASS 仅证明：在固定 3-desc DemoAdd ABI 下，B 窗口 0x8000 + B box8（K=8 静态展开、无 FMA）+ dispatch=1 时，C row0（前 2048B）与两次舍入 oracle 逐字节一致，且 B 8 行（0x8000+0x800k）全参与；C row1..7 未定义、不可作结论；f00/f10 语义仍未解码。这是受控单窗事实，**不是 AB2b 生产可用证据**。」
2. 「Gate M2 未达成：GEMM/Transpose/通用 Conv 生成式代码生成缺失；TMA 探针证据不构成 GEMM 生成覆盖，也不构成性能 ≥ 手写 70–80%。」
3. 「v1.0 验收 3（性能）仍 PARTIAL：无受控同精度 A/B 性能证据；探针耗时（elapsed 0.13s / graph-launch 1.058ms）为记录值，**非性能结论**。」

## 5. 证据索引与复现命令

- **工具**（ds 分支，均只读核实）：`tools/xmnpu_p2_tma_probe_ab2b.py`（1077 行；`check_probe_ab2b_geometry:193`、`check_probe_ab2b_words:243`、`build_probe_ab2b_words:401`、`build_probe_ab2b_elf:446`、`make_probe_ab2b_input:494`、`simulate_probe_ab2b:535`、`gen_probe_ab2b_plan:559`、`probe_ab2b_contract:804`）；`tools/xmnpu_p2_tma_probe_ab2b_run.py`（547 行；boot_id 钉扎 `:456` `SD.EXPECTED_BOOT_ID`）；`tools/test_xmnpu_p2_tma_probe_ab2b.py`（942 行，17 测试）；`tools/xmnpu_guard.py`（13294 行；AB2B_B8 合同常量 `:7835-7865`、PLAN_AB2B_B8_* 码 `:1751-1758`、REVIEWED_P1 条目 `:859-860`、§9.65a `:849`）。
- **设计/证据笔记**（跨分支引用）：`notes/xmnpu-p2-ab2b-b8-implementation.md`（ds/p2-ab2b-b8@d199798，164 行）；`notes/xmnpu-p2-ab2b-window-design.md`（36c2dc2，232 行）；`notes/xmnpu-p2-tma-probe-design.md`（beam 7eac730，126 行）；`notes/xmnpu-p2-tma-field-evidence.md`（ice 6d1d8e6，159 行）；`notes/xmnpu-p2-gemm-ab2b.md`（blocker，189 行）；`notes/xmnpu-p2-tma-loop-decision.md`（78 行）；`notes/xmnpu-p2-gemm-ab2.md`（AB2a，298 行）；`notes/xmnpu-p2-tma-probe-a.md`（516 行）。
- **证据目录**：main 只读 `artifacts/xmnpu/qa/ab2b_b8_evidence_20261228_225426/`（8 文件，与 worktree `evidence_tma_probe_ab2b_b8_20261228_225426/` SHA 一致：out.bin `0fac0d4a…`、result.json `b75df024…`）；产物 `artifacts/xmnpu/p2gemm_static/ab2b_b8/`（6 文件）。独立字节校验（本审计）：out[0:2048] sha `0f858de6…` == expected sha，match=True；out[2048:] 全零。
- **复现命令**（主机/离线）：`tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_ab2b.py --emit`（再生成产物）、`--check`；runner `tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_ab2b_run.py --check` / `--dry-run`（不触 adb）；`--run --confirm-window`（设备，需 lead 批准）。

## 6. 遗留问题 / 开放问题

- `notes/xmnpu-p2-gemm-ab2b-args-fields.md` 不存在（任务清单要求读，实际无此文件）。
- guard waiver 文本"device NOT RUN"写于设备执行前，设备 PASS 后未更新（口径细节，非错误）。
- ds 分支（d199798）未集成 main；集成后需同步 `notes/xmnpu-toolchain-status.md`、roadmap、release-notes、sdk。
- C row1..7 未定义；f00/f10 未解码；dispatch>1×box>1 未验证；性能无对照。
- 本笔记为只读审计，未改任何代码/测试/夹具；worktree 保持干净。