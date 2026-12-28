# P2 AB2b-C8 权威依据调研（C_SETUP 8 行 / C row1..7 全合同）

> 日期：2026-12-29；执行：`beam-ab2b-c8-evidence`（只读/主机）；worktree `beam/p2-ab2b-c8-evidence`，基线 `b107fd2`。
> 范围：为 AB2b-C8（3-desc DemoAdd ABI 下 C_SETUP 8 行 / C row1..7 全合同）与后续 f00/f10 解码搜集**权威依据**；不触设备、不改代码/测试/夹具、不改 Timeline、不 push、不读用户数据。
> 证据分级：**[设备已验证]**=单窗真机 PASS；**[仅主机静态]**=主机仿真/guard/扫描；**[推断]**=无直接证据的推理；**[未证实]**=无证据。

## 0. 方法与只读范围

- 必读 notes 全部核对：Q37 差距（G1/G4/G7/G8）、`xmnpu-p2-tma-field-evidence.md`、`xmnpu-p2-gemm-ab2b.md`、`xmnpu-p2-ab2b-b8-implementation.md`、`xmnpu-p2-gemm-ab2.md`、`xmnpu-p2-tma-probe-a.md`、`xmnpu-p2-ab2b-window-design.md`、`xmnpu-p2-tma-probe-design.md`、`xmnpu-p2-tma-cfg-decode.md`。
- 代码/符号只读：`tools/xmnpu_guard.py`（AB2b-B8 合同段 `:7835-7865`、`PLAN_AB2B_B8_*` `:1751-1758`）、`tools/xmnpu_p2_tma_probe_ab2b.py`、`tools/xmnpu_p2_gemm_ab2.py`、`tools/npu/src/xmnpu_kgraph_run.cpp:851-879`（`build_tma_desc`，确认 p3[1]=box rows）、`tools/npu/src/xmnpu_elf_run.cpp:176+`、`tools/npu/src/xnnl_raw_kn_probe.cpp:497-540`。
- 样本只读：`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/device_samples_20261228/`（AINR in-bell NPU ELF + host ELF/OMDL）；主仓 `artifacts/` 3-desc plan/xkg 扫描；本 worktree 内无 device 访问。
- 明确不做：不重复 2-desc/box1/3-desc B box1 穷举（Q37/`xmnpu-p2-gemm-ab2b.md` §2 已覆盖）；不生成 ELF/plan；不改 guard/阈值/SHA/waiver。

## 1. 结论摘要

- **没有** 3-desc DemoAdd 家族中 C descriptor box rows>1 / C_SETUP 8 行的权威样本。所有 3-desc plan 节点（992 个可定位 ELF）的 P3[1] 全为 1；3-desc C 始终为 box1（f10=0x1006）+ tensor 8 行经 dispatch=8（AB2a [设备已验证]）或 dispatch=1 仅 row0（AB2b-B8 [设备已验证]）。
- 唯一 box8（C_SETUP 8 行）证据在 **2-desc** stock unary / AB1a / AB1b（A/C box8，f10=0x100c）[设备已验证]，**不能**外推到 3-desc C（role/ABI/窗口不同）[推断/未证实]。
- AB2b-C8 若要“C row1..7 全合同”，必须先获得 3-desc C box>1 的权威依据或 f10 bitfield 解码；当前仍阻塞 [未证实]。
- 几何上 C box8 候选窗口 `[0x4000,0x8000)` (16 KiB) 与 B `[0x8000,0xC000)`、A `[0,0x800)`、shared `0x20000` 严格不重叠 —— **仅几何可行，未硬件验证** [推断]。
- f10 对 C box8 在 3-desc 下的取值**未知**：不能假设保持 0x1006（3-desc box1）或变成 0x100c（2-desc box8）[未证实]。

## 2. C 描述符 / C_SETUP 证据表

| 样本 / 来源 | 描述符数 | C box rows | C 8 行? | 证据级别 | 路径 / SHA |
|---|---:|---:|---|---|---|
| stock unary / AB1a / AB1b | 2 (A,C) | 8 | 是 (C_SETUP 8 行) | [设备已验证] | `artifacts/xmnpu/p2gemm_static/ab1b/probe_ProbeGemmAb1bM8K7N512F32_6ee0522ecf.elf` sha `6ee0522ecf93…f038115`；C f10=0x100c |
| AB2a (box1+dispatch=8) | 3 (A,B,C) | 1 (tensor 8 行经 dispatch) | 否（dispatch 逐行） | [设备已验证] 2026-12-24 | ELF sha `7cca64e1d8b3…ef4f395`；C f10=0x1006；guard §9.65 |
| Probe-A (B box2, dispatch=1) | 3 | 1 | 否 | [设备已验证] 2026-12-28 | 复用 AB2a ELF 逐字节；plan sha `7b4dcc324e65…1fbe5c53` |
| AB2b-B8 (B box8, dispatch=1) | 3 | 1 (仅 row0；rows1..7 未定义) | 否 | [设备已验证] 2026-12-28 | ELF sha `2c789098ea1b…fec50018`；plan sha `97540bcba0c7…18c84fd`；out[0:2048] sha `0f858de63d1e…1173f2` |
| 3-desc plan/xkg 扫描 | 3 | 1 (P3[1]=1 全部) | 否 | [仅主机静态] | `artifacts/**/*.xkg/.plan` 195 文件 / 1,900,273 3-TMA 节点；`rows3={1}` |
| AINR in-bell NPU ELF | 非 DemoAdd 3-desc | n/a (无 plan/xkg/TMA blob) | 否 | [已审计, 负结果] | `device_samples_20261228/extracted_npu_elfs_full/{7c7a,d274,c460}.mida` sha `7c7aec5d…`/`d27449bf…`/`c460c347…`；forms 5f00+1f10(10 slots)/2f00+1f10(4)/1f00+1f10(5) |
| **3-desc C box>1 权威样本** | — | — | — | **[未证实 / 负结果]** | 全仓（notes/artifacts/tools/npu/已有 worktrees）无实例 |

结论：3-desc C_SETUP 8 行在现有语料中**零样本**；2-desc box8 证据不可迁移。

### 2.1 C box8 候选几何对照（仅设计，未验证）

| 对象 | 基址 | 字节数 | 区间 | 与其它窗口关系 |
|---|---:|---:|---|---|
| A (box1) | 0x0000 | 0x0800 | [0x0000,0x0800) | 不重叠 |
| C (box8 候选) | 0x4000 | 0x4000 | [0x4000,0x8000) | 与 A/B 不重叠 |
| B (AB2b-B8) | 0x8000 | 0x4000 | [0x8000,0xC000) | 与 C 不重叠 |
| shared | — | 0x20000 | — | C/B end 0x8000/0xC000 < 0x20000 |

几何不重叠 ≠ 硬件合法；时序/相位/缓存一致性仍无证据（[未证实]）。

## 3. f00/f10 证据与负结果

- **已确认（[仅主机静态]）**：3-desc 家族固定 A f00=0x1b010、B f00=0x10、C f10=0x1006；B/C 窗口词固定 `0xd2000f0100002000` / `0xd2001f0100004000`；p3[1]=1 全部（`notes/xmnpu-p2-tma-cfg-decode.md` §1.2/2.1；992 可定位 ELF）。
- **gather 反例（[设备已验证]）**：1-desc gather store 的 f10 固定 `0x1a00e`，而 plan P3[1] 覆盖 1..128（K=63/64 PASS）—— 否定“f10 低字段 = box 行数”的通用假说。
- **2-desc 对照（[设备已验证]）**：stock unary/AB1b 的 C f10=0x100c 对应 box8；3-desc box1 的 C f10=0x1006。行数变化伴随 f10 变化在 2-desc 成立，但 3-desc 无 box>1 样本验证对应关系 [推断]。
- **AINR 样本（[已审计, 负结果]）**：扩展了 f00/f10/窗口值域（5-f00 kernels 低值 `0x2501a/0x701a/0x201a/…`），但无 plan/descriptor/shape 配对真值，**不能**映射到 box rows/width/window/role；host ELF 仅暴露 `model_main`/`xnnlDPPCreateKernel`/TensorDescriptor API，OMDL 无 tma/box 字符串 [未证实]。
- **libxnumd/xnnl（[已审计]）**：`MIBoxTmaLsArgsInit/Update` 与 `xnnlSetTensorDescriptorBoxInfo` 仅为 TMA descriptor/box-info API，无 f00/f10/cfg/窗口语义；`tools/npu/shim/libxnumd.so` strings/objdump 无可用语义符号。
- **负结论**：f10 对 3-desc C box8 的取值**未解码**；AINR 值域更宽不能外推任何 B/C box8 字段配方（与 Q37/G1/G7 一致）。

### 3.1 f10 位域未知清单（来自 `xmnpu-p2-tma-field-evidence.md` §5）

除 opcode 高字节外，f00/f10 低 32-bit 立即数的**全部 bitfield 语义未知**：bits[17:16]/[15:12]/[4]/[3:1]/[0] 及其它未观察位是否编码 box rows/box bytes/stride/rank/role/通道/窗口选择/触发模式均无公式；f00 与 f10 同值字段在 load/store 角色下是否同语义未知；B box8 合法 f00 值未知（现仅 box1=0x10）；3-desc C 在 B box8 时是否仍为 f10=0x1006 未知；guard 不校验 p3[1] 行数与 f00/f10/窗口一致性。

## 4. 对 AB2b-C8 的约束与建议

- **禁止猜 f10**：不得把 3-desc C box8 的 f10 假设为 0x1006（box1）或 0x100c（2-desc box8）；不得搬 stock 2-desc C_SETUP 到 3-desc C slot（role/ABI 不同）。
- **窗口几何（仅设计，未验证）**：C box8 = 512×8×4 = 0x4000 B；候选 C 窗口 `[0x4000,0x8000)`，与 B `[0x8000,0xC000)`、A `[0,0x800)`、shared `0x20000` 严格不重叠且 B end 0xC000 < shared。几何可行但硬件合法性未证 [推断]。
- **Guard 前置**：guard 当前不校验 p3[1] 行数、不解码 f00/f10/窗口一致性（仅 `tools/xmnpu_guard.py:9718` 查 p3[2]）；AB2b-C8 必须是**独立合同**（新模板名 + 新 ELF/plan SHA），不得复用/修改 AB2a/AB2b-B8 合同、阈值、SHA 集或 waiver；`--no-waiver` 语义不变。
- **合同范围先澄清**：AB2b-B8 下 C rows1..7 为未定义/未写（零初始化）且合同只比较 row0。AB2b-C8 需明确是 (i) 在 C box8 下仍把 rows1..7 定义为未写/零并全合同校验，还是 (ii) 为全部 8 行定义 oracle（后者要求 M=8 / full AB2，超出 AB2b M=1 范围）。应在离线设计阶段钉死，避免设备窗语义漂移。
- **建议路径**：保持离线——先取得 (a) 可审计 3-desc C box>1 参考样本（vendor/ROM/已批准只读 dump，含 C slot f10、C_SETUP 窗口字、plan P3[1]）或 (b) f10 bitfield 解码；再做 guard 只读清单与离线静态检查；任何新 ELF/plan 必须先入 guard 可审计合同，再考虑单窗。候选 C（图级 K=1 归约 / 静态展开 / AB2a）可继续推进 v1.0，不阻塞交付。

### 4.1 最小合法推进顺序（离线）

1. 取得权威 3-desc C box>1 样本或 f10 解码（G1/G7 根因）。
2. 离线设计 C_SETUP 8 行：窗口字、f10、cfg/bind、与 B box8 不重叠校验；产出 192+ 词设计稿与 8 行 expected（仅设计，不生成 ELF）。
3. 新增独立 guard 合同（新模板名/SHA/plan 合同），`--no-waiver` 语义不变；本地 `--local-only`/静态检查全过。
4. lead 批准唯一单窗：持锁、超时、boot_id 钉扎、失败即停、保留 evidence；仅在 1-3 齐备后执行。

## 5. 仍未证实

- 3-desc C box>1 / C_SETUP 8 行的任何权威样本或设备证据 [未证实]。
- f10（及 f00）低字段 bitfield 语义（box rows/bytes/stride/rank/role/window/trigger）[未证实]。
- 3-desc C box8 的 f10 取值与 C_SETUP 长度/内容 [未证实]。
- B box8 @ 0x8000 与 C box8 @ 0x4000 的空间/时序冲突规则 [未证实]（几何不重叠但硬件时序未知）。
- dispatch=1 × C box8（3-desc）的硬件合法性 [未证实]（仅 2-desc A/C box8 PASS）。
- C rows1..7 在 box8 store 下的输出内容与 oracle [未证实]。
- M>8 / 其它宽度 / dispatch>1×box>1 [未证实]（Q37 G3/G4）。

## 6. 引用清单

- Q37 差距：`.worktrees/qwen_tma_prod_gap/notes/xmnpu-p2-tma-production-gap.md`（G1/G4/G7/G8）。
- 字段审计：`notes/xmnpu-p2-tma-field-evidence.md`（§2/§5/§6/§10）；`tools/check_xmnpu_p2_tma_field_evidence.py`（`f00_f10_semantics_decoded=false`、`ab2b_blocked=true`）。
- AB2b blocker：`notes/xmnpu-p2-gemm-ab2b.md`（§2/§3/§6/§8）；cfg 解码：`notes/xmnpu-p2-tma-cfg-decode.md`。
- AB2b-B8：`notes/xmnpu-p2-ab2b-b8-implementation.md`（§3/§4/§9）；设计：`.worktrees/beam_ab2b_window_design/notes/xmnpu-p2-ab2b-window-design.md`（§3）；探针设计：`.worktrees/beam_tma_probe_design/notes/xmnpu-p2-tma-probe-design.md`（§3.1）。
- AB2a：`notes/xmnpu-p2-gemm-ab2.md`（§1/§8/§10）；Probe-A：`notes/xmnpu-p2-tma-probe-a.md`。
- 代码/符号：`tools/xmnpu_guard.py`（`:1751-1758`、`:7835-7865`、`:9718`）；`tools/npu/src/xmnpu_kgraph_run.cpp:851-879`；`tools/npu/src/xmnpu_elf_run.cpp:176+`；`tools/npu/src/xnnl_raw_kn_probe.cpp:497-540`；`tools/xmnpu_isa.py:236-237`；`tools/xmnpu_asm.py:95-105`。
- 样本：`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/device_samples_20261228/`（AINR bells + extracted NPU/host ELF/OMDL）。
- 设备证据：`notes/xmnpu-p2-tma-device-evidence.md`（vendor libxnumd / AINR bells 负结果）。
- 工具：`tools/xmnpu_p2_tma_probe_ab2b.py`、`tools/xmnpu_p2_gemm_ab2.py`（只读引用，未修改）。
