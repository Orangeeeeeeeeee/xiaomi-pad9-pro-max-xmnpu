# P2 TMA 描述符字段来源与 B box8 证据审计（AB2b / probe D）

> 日期：2026-12-28
> 执行：ice-p2-tma-fields（离线/只读审计）
> 分支：`ice/p2-tma-fields`（baseline `260e716`）
> 状态：**仍阻塞（B box8 / 3-desc B box>1 无可审计字段来源）**。未触设备；未生成/提交 ELF/plan；未改 guard SHA/阈值/waiver；未改生产 lowering/编译器默认行为。

## 0. 结论（先读）

- **仍阻塞。** 当前仓库没有可审计证据能唯一确定 3 描述符 B box8 所需的 `f00`/`f10`/窗口配置字段值；**不能构造合法 probe D 配方**（不得猜 `f00/f10` 低字段、不得猜 B/C 窗口基址）。
- 计划侧 TMA 描述符（64B `.xkg`/runner arg blob）字段已由源码可审计：`fmt/gid/p1/p2/p3/VA`（`tools/npu/src/xmnpu_kgraph_run.cpp:851-879` `build_tma_desc`；`tools/npu/src/xmnpu_elf_run.cpp:176+` `build_tma`）。这**不包含** kernel text 里的 `f00/f10/cfg` 触发字。
- kernel text 侧 `f00/f10` 仅有“CFG + 低立即数”的 ISA 草案分类（`tools/xmnpu_isa.py:236-237`；`notes/xmnpu-isa-draft.md:233,255`），**无 bitfield 语义解码**；`tools/xmnpu_asm.py` 无解码/编码器。
- 既有离线扫描（`notes/xmnpu-p2-tma-cfg-decode.md`）已给出反例：1-desc gather*TmaSt 的 `f10` 低值固定 `0x1a00e`，而 plan `P3[1]` 覆盖 1..128（K=63/64 真机 PASS，K>64 失败为内核 Y<=64 上限）=> 不能把 `f10` 低字段当作 box 行数通用编码。3-desc 992 个可定位样本全部 P3[1]=1，A/B/C `f00/f10` 固定 `0x1b010/0x10/0x1006`，B/C 窗口词固定 `0xd2000f0100002000`/`0xd2001f0100004000`。
- AB2b blocker 维持（`notes/xmnpu-p2-gemm-ab2b.md`）：缺“3-desc B box>1 的设备/参考证据 + 3-desc 窗口/基址约束”，不是“已知 f00/f10 编码 box 行数”。

## 1. 审计范围与方法（离线）

审计对象（存在性/内容核对）：
- 笔记：`notes/xmnpu-p2-tma-cfg-decode.md`、`notes/xmnpu-p2-gemm-ab2b.md`、`notes/xmnpu-p2-gemm-ab2.md`、`notes/xmnpu-p2-gemm-static.md`、`notes/xmnpu-p2-tma-loop-decision.md`、`notes/xmnpu-p2-tmaloop.md`、`notes/xmnpu-isa-draft.md`、`notes/xmnpu-isa-tile-smem.md`、`notes/xmnpu-p2-loop8-e0.md`、`notes/xmnpu-p2-tmaloop-v5-safe.md`、`notes/xmnpu-p2-gen-capability.md`。
- 代码/源码：`tools/xmnpu_p2_gemm_ab2.py`、`tools/xmnpu_p2_gemm_probe.py`、`tools/xmnpu_p2_gemm_static.py`、`tools/xmnpu_kernels_dense.py`、`tools/xmnpu_guard.py`、`tools/xmnpu_isa.py`、`tools/xmnpu_asm.py`、`tools/npu/src/xmnpu_kgraph_run.cpp`、`tools/npu/src/xmnpu_elf_run.cpp`、`tools/npu/src/xnnl_raw_kn_probe.cpp`、`tools/npu/shim/libxnumd.so`。
- 方法：`grep`/源码读/`strings`+`objdump -T`（libxnumd）静态检查；复用既有 `notes/xmnpu-p2-tma-cfg-decode.md` 的 plan/xkg 统计结论（该 note 记录了实测扫描方法与数量）。未执行设备命令，未运行会生成 device ELF/plan 的构建脚本。

## 2. 字段-证据-未知项表

| 字段/对象 | 可审计证据（来源） | 当前可确认语义 | 未知/未解码 | 对 B box8 的可推导性 |
|---|---|---|---|---|
| Plan TMA 64B descriptor blob（xparam type 1） | `tools/npu/src/xmnpu_kgraph_run.cpp:851-879` `build_tma_desc`：写 `w0=(fmt&7)|(3<<3)|((gid&0xffff)<<5)|(1<<26)`，p1@8/10/12，p2@14/16/18/20，VA@21..25，p3@26/28/30/32/33/34/36/38。`tools/npu/src/xmnpu_elf_run.cpp:176+` `build_tma` 同布局（含 tflags bit22 选项）。`tools/npu/src/xnnl_raw_kn_probe.cpp:497-540` 使用 builder/MIBoxTmaLsArgsInit 产出 tma64。 | 格式/gid/p1/p2/p3/VA 的打包位置可审计；p3[1] 对应 box rows（计划几何字段）。 | 不含 kernel-text `f00/f10/cfg`；不证明 TMA 硬件如何解释 f00/f10。 | **不可推导** B box8 的 kernel setup；只能表达 plan 几何意图。 |
| `f00`（kernel text CFG） | `tools/xmnpu_isa.py:236`：`0xF00 CFG ctrl med "config/sync with low imm only (f0000000000xxxxx)"`。`notes/xmnpu-isa-draft.md:233,255` 同类记录（低 17-18bit 打包值，字段未解）。DemoAdd 实测字：A `0xf00000000001b010`（idx34）、B `0xf000000000000010`（idx49）见 `tools/xmnpu_kernels_dense.py:87-156`。 | 作为 A/B 侧 TMA load 触发/配置字出现（模板内角色固定）；3-desc DemoAdd 族固定 A=0x1b010,B=0x10（`notes/xmnpu-p2-tma-cfg-decode.md`）。 | 低字段 bit 语义未知（box rows/width/stride/window/role/opcode 子域均未解码）；是否含 box 行数无公式。 | **不可推导**。无 3-desc B box>1 样本，且无字段语义。 |
| `f10`（kernel text CFG） | `tools/xmnpu_isa.py:237`：`0xF10 CFG ... (f1000000000xxxxx)`。DemoAdd C `0xf100000000001006`（idx95）`tools/xmnpu_kernels_dense.py:156-172`。stock unary C `0x100c`（2-desc box8）/AB1a/AB1b 同值（既有笔记）。gather*TmaSt `f10` 固定 `0x1a00e` 且 plan P3[1]=1..128（`notes/xmnpu-p2-tma-cfg-decode.md:150-176,382-397`）。 | C/store 侧触发/配置字；角色固定。 | 同上；且 gather 反例否定“f10 低字段=box rows”通用假说。 | **不可推导**。 |
| `d2000f01`/`d2001f01` 窗口配置词（B/C） | DemoAdd: B `0xd2000f0100002000`（idx48），C `0xd2001f0100004000`（idx94）`tools/xmnpu_kernels_dense.py`；3-desc family 固定（`notes/xmnpu-p2-tma-cfg-decode.md`）。stock 2-desc C 为 `0xd2001f0100010000`（笔记记录）。 | 数值与已观察窗口基址（B 0x2000, C 0x4000, stock C 0x10000）一致。 | 这只是**数值相关/推断**，非字段解码；B box8 (16KiB) 是否与 C 窗口冲突无证据。 | **不可推导**（不能仅改 P3[1] 而不证明窗口/时序合法）。 |
| `d201ef...`（A 侧邻近配置词） | DemoAdd A `0xd201ef000000001b`（idx33）等，`notes/xmnpu-p2-tma-cfg-decode.md` 标为“语义 TBD, not base”。 | 位置/角色固定。 | 语义未知。 | 不可推导。 |
| `cfg`（`c00/c00/50/ d44` 等 setup/control） | DemoAdd 模板含 d44@12/72、c0010f50/c000*f20 绑定等（`tools/xmnpu_kernels_dense.py`）；`notes/xmnpu-isa-tile-smem.md`/`notes/xmnpu-isa-draft.md` 有部分经验。 | 作为模板内控制/绑定序列可复制（同模板）。 | 多数位域未完整解码；不同 box/desc-count 组合的必要充分条件未知。 | 仅同构模板可复用；**B box8 不同构**。 |
| B box8（3-desc, dispatch=1）setup | 负证据：无 3-desc B box>1 plan/ELF 样本（AB2b 扫描：3 tma:b 3-TMA nodes 全 box1；3-desc plan P3[1] 全 1）；`tools/xmnpu_kernels_tile.py:245-246` 明确拒绝 `box_rows!=1`；guard 不校验 P3[1] 也不解码 f00/f10（`tools/xmnpu_guard.py` plan parse 仅结构检查）。正证据仅 2-desc A/C box8（AB1a/AB1b PASS）。 | B role/窗口/slot 与 A/C 不同构；A/B 同 box1 时 f00 已不同（0x1b010 vs 0x10）。 | B box8 的 f00 低值、B setup 长度/字段、窗口基址/大小、与 C 是否重叠/时序约束。 | **不可唯一确定**。 |

## 3. 已排除的候选（不得作为 probe D 依据）

| 候选 | 排除原因 | 证据 |
|---|---|---|
| 直接复用 B box1 `f00=0x10` + 只把 plan P3[1] 改 8 | f00 语义未解码；窗口 0x2000 基址下 16KiB B box 可能覆盖 C(0x4000)；guard 不验证该语义。 | `notes/xmnpu-p2-gemm-ab2b.md` §6；`notes/xmnpu-p2-tma-cfg-decode.md` §4.2/7。 |
| 把 stock A box8 `f00=0x1700c` / A_SETUP 搬到 B slot | A/B role 不同、2-desc vs 3-desc ABI/槽位/窗口不同；A/B 同 box1 已不同值。 | `notes/xmnpu-p2-gemm-ab2b.md` §6；DemoAdd/stock 对照。 |
| 用 2-desc A/C box8 证据推出 3-desc B box8 | 不同描述符数量/角色/窗口布局。 | AB1a/AB1b vs AB2a/DemoAdd。 |
| 用 `P3[1]` 与 f00/f10 低字段线性对应关系推值 | gather 反例（f10 固定、P3[1] 变）；3-desc 无 box-row 变化样本。 | `notes/xmnpu-p2-tma-cfg-decode.md` §3.2/3.3。 |
| 设备试错/猜字段上机 | 违反用户约束（不猜 f00/f10 低字段、先离线/guard 审查，禁止未验证上机）。 | 任务约束。 |
| 扩 M=8 / C_SETUP 8 rows 作为绕过 | C_SETUP 8-row 同样无 3-desc box>1 证据；改变问题定义。 | `notes/xmnpu-p2-gemm-ab2b.md`。 |
| 修改 `tools/xmnpu_guard.py` 放行 | 明确禁止。 | 任务约束。 |

## 4. 来源清单（本次审计使用）

| 来源 | 用途 | 关键证据点 |
|---|---|---|
| `tools/npu/src/xmnpu_kgraph_run.cpp:851-879` | plan TMA desc 编码 | `build_tma_desc` 仅 fmt/gid/p1/p2/p3/VA。 |
| `tools/npu/src/xmnpu_elf_run.cpp:176-210` | plan/ELF-run TMA desc 编码 | `build_tma` 同字段布局。 |
| `tools/npu/src/xnnl_raw_kn_probe.cpp:497-540` | xnnl probe TMA 构造 | `MIBoxTmaLsArgsInit`/手工 64B。 |
| `tools/xmnpu_kernels_dense.py:60-183, 224-340` | DemoAdd 模板真值 | ARG/ABI/INFO、A/B/C f00/f10 与窗口字。 |
| `tools/xmnpu_p2_gemm_ab2.py` | AB2a 固定合同 | 3-desc box1 几何、AB2 not-verified 警告。 |
| `tools/xmnpu_guard.py:1713-1719,7694-7735,11958-11972` | AB2a guard 合同 | 精确 SHA/结构检查；无 f00/f10 语义解码。 |
| `tools/xmnpu_isa.py:236-237` | ISA 分类 | f00/f10=CFG low-imm-only，未解码。 |
| `tools/xmnpu_asm.py:95-105` | 汇编器边界 | 无 f00/f10 语义编码；仅 sreg 说明。 |
| `tools/npu/shim/libxnumd.so` (`strings`/`objdump -T`) | 二进制符号/字符串 | 无 TMA/descriptor/box/f00/f10 可用语义符号。 |
| `notes/xmnpu-p2-tma-cfg-decode.md` | 主离线统计 | 996/992、P3[1]=1、固定 f00/f10/窗口、gather 反例。 |
| `notes/xmnpu-p2-gemm-ab2b.md` | AB2b blocker | 不可推导、排除候选、后续条件。 |
| `notes/xmnpu-p2-gemm-static.md` + addendum | 历史相关性与降级 | “f00/f10 与 box 行数强相关”已被降级。 |
| `notes/xmnpu-p2-tma-loop-decision.md` | 决策约束 | 不猜 f00/f10；probe D 需用户批准单窗+guard 审查+静态检查。 |

## 5. 仍不能确定的位/字段（具体）

- `f00/f10` 64-bit word 中除 opcode 高字节可识别外的**低 32-bit 立即数全部 bitfield 语义**（含 bits[17:16]/[15:12]/[4]/[3:1]/[0] 及其它未观察位）：是否编码 box rows/box bytes/stride/tensor rank/role/通道/窗口选择/触发模式均未知。
- `f00` vs `f10` 的同一低值字段在 load/store 角色下是否同语义：未知。
- 3-desc B role 的 box8 合法 `f00` 值：未知（现仅 box1=`0x10`）。
- 3-desc C role 在 B box8 时是否仍为 `f10=0x1006`：未知（无样本）。
- B/C 窗口配置词 `0xd2000f0100002000` / `0xd2001f0100004000` 的字段语义：未知（仅观察到与 0x2000/0x4000 数值一致）。
- B box8（16KiB，512*8*f32）与 C 窗口 `0x4000` 的空间/时序冲突规则：未知。
- A 侧 `0xd201ef000000001b` 类配置词语义：未知。
- `c00/c00 0f50/2f20` 绑定字中与 box/窗口相关的字段：未知。
- dispatch=1 且 P3[1]>1 在 3-desc B slot 下的硬件合法性：未知（仅 2-desc A/C box8 PASS；3-desc 无样本）。
- guard 未覆盖项：P3[1] 行数语义与 f00/f10/窗口字段一致性（当前 guard 不检查）。

## 6. 合法构造 probe D 之前最少还缺的可观测数据

> 以下是“缺什么证据”，不是 probe 配方。未获用户/设备窗口批准不得执行任何设备测量。

Probe D（用户语境：M=1,K=8,N=512 f32, A/C box1, B box8, dispatch=1, DemoAdd ABI）只有在拿到下列最小证据后才可合法构造：

1. **一个可审计的 3-desc B box>1 参考样本**（同 ABI 家族）：至少包含 ELF/kernel 反汇编或原始 words，能看到 B slot 的 `f00` 触发字、B setup 窗口字、C setup 窗口字、plan P3[1]。来源可以是：厂商/ROM/libxnumd 可审计反汇编片段、或已批准单窗设备上对现有 stock/template 的只读 dump（非猜测生成）。缺此项则 B `f00` 不可确定。
2. **窗口/地址冲突证据**：证明 B box8（16KiB）在 0x2000 基址时与 C(0x4000) 的关系（可重叠但分 phase？或必须重定位）。需要对应样本的 d200* 窗口字或硬件可观测行为。
3. **guard/静态前置**：在不改 SHA/阈值/waiver 前提下新增/复用一个只读静态检查清单（见 §7），并通过本地 `--local-only`/解释器/结构校验；任何新 ELF/plan 必须先落在 guard 可审计合同里再考虑设备窗。
4. **用户/设备窗口批准**：明确批准单窗、单次、超时、持锁、失败即停；本次未获执行授权。

在 1-2 缺失时，**probe D 仍阻塞**。

## 7. Guard 审查清单 / probe D 安全前置条件（若未来证据补齐）

仅当 §6 的证据补齐且用户明确批准单窗后，才可进入 probe D 设计审查：

- guard：不得改 SHA/阈值/waiver；新 probe 必须是独立合同（新模板名/新 SHA/新 plan 合同），默认不纳入通用放行。
- 静态：ELF/plan SHA 固定；3 TMA + 3 u32 参数形状与 AB2a 合同一致；dispatch=1、block=512、shared=0x20000、traversal=0；A/C P3[1]=1，B P3[1]=8 仅在有参考证据时出现；buffer/bytes/VA 布局可审计；无 d02/13/d54/回边（按既有控制面约束）。
- 字段：B `f00`、B/C 窗口字、c00 绑定字必须逐字有来源（文件:行/反汇编地址/原始对象 hash），禁止“按模式猜”。
- 设备：`flock /data/local/tmp/fsr4_npu/.devlock`、单次、`timeout`、最小规模；先 `--local-only`/interpreter/静态检查全过；任何异常输出停机离线分析。
- 产物：不提交二进制；note 记录来源、SHA、命令、结果。

## 8. 本次交付物与校验

- 新增：`notes/xmnpu-p2-tma-field-evidence.md`（本审计）。
- 新增：`tools/check_xmnpu_p2_tma_field_evidence.py`（只读常量/笔记/源码锚点检查；不生成 ELF/plan，不触设备）。
- 校验：
  - `TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_ice_p2_tma_fields" tools/mlvenv/bin/python tools/check_xmnpu_p2_tma_field_evidence.py` => PASS（JSON: `f00_f10_semantics_decoded=false, b_box8_derivable_from_repo_evidence=false, ab2b_blocked=true`）。
  - `TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_ice_p2_tma_fields" tools/mlvenv/bin/python -m py_compile tools/check_xmnpu_p2_tma_field_evidence.py` => PASS。

## 9. 最终状态

**仍阻塞。** 原因不是缺 probe 代码，而是缺 B box8 的可审计字段来源（`f00` 低字段语义 + B/C 窗口/冲突证据 + 3-desc B box>1 参考样本）。在缺失证据下不给出猜测性 probe D 配方。

## 10. AINR 设备样本补充审计（2026-12-28，离线）

样本（只读，不触设备）：`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/device_samples_20261228/`
- bells：`ainr/model_id_9/AINR_WIDE_BINNING_MODEL_1.bell`、`ainr/model_id_15/AINR_WIDE_BINNING_MODEL_1.bell`、`ainr/model_id_20/AINR_FRONT1_BINNING_MODEL_1.bell`（另有其他 model_id/stripe/FD/FLR cipher 文件未逐一深挖）。
- bell 内 NPU ELF（完整 ELF blob，按 section table 末尾截取；`extracted_npu_elfs/*.mida` 为截断拷贝，缺 section-table 尾部，分析时未使用）：
  - `model_id_9` @`0xb0800` sha256 `7c7aec5d7cf102e54d7aa45477c619020aff61121948a9d8e1c93e29d472a742`（17 kernels, AINR_WIDE）
  - `model_id_15` @`0xb3780` sha256 `d27449bf3ca6ca6ff95a9481e0ab3d48330f4f40d9190fdb43b67db6d82d250c`（18 kernels, AINR_WIDE）
  - `model_id_20` @`0xb3580` sha256 `c460c34728cbca252249ac7c12ddb9d716eb6de37068b33374bf4b1e374c9dc7`（18 kernels, AINR_FRONT1）
- host ELF：`extracted_host_elfs_full/host_x86_64.so`（symbols 含 `model_main`、`xnnlDPPCreateKernel`、`xnnlCreate/Set/DestroyTensorDescriptor`；无 `tma/box` 字符串）。OMDL（`.bell`）字符串仅见 TensorDescriptor 相关，无 `tma/box_rows/p3/descriptor` 可审计几何字段。

### 10.1 可观测事实（实测）

| ELF | kernel | arg bytes(slots) | f00 count / lows | f10 count / lows | d2000f01/d2001f01 窗口词数 |
|---|---|---:|---|---|---:|
| 7c7a | kernel_16 | 20(10) | 5: 0x2501a,0x701a,0x701a,0x201a,0x2000001a | 1: 0xb016 | 8 |
| 7c7a | kernel_13 | 20(10) | 5: 0x2501a,0x701a,0x701a,0x401a,0x2000001a | 1: 0xb016 | 8 |
| 7c7a | kernel_10 | 20(10) | 5: 0x2501a,0x501a,0x501a,0x501a,0x2000001a | 1: 0xb01c | 6 |
| 7c7a | kernel_0 | 8(4) | 2: 0x1000d00c,0x2000700c | 1: 0x4 | 2 |
| 7c7a | kernel_14 | 8(4) | 2: 0x1000d00c,0x2002000c | 1: 0x13004 | 3 |
| 7c7a | kernel_2/1/6/5/4/3/8/7/18/19 | 10(5) | 1: 0x2000b000(或 kernel_2=0xb000) | 1: 0xd014/0xd012 | 8-12 |
| d274 | kernel_slc_input_pad_0 | 8(4) | 2: 0x10011010,0x20002010 | 1: 0x6 | 2 |
| d274/c460 | (对应 kernel_* 同结构，部分 f10/窗口数有小差异) | 同上 | 同上模式 | 同上/见脚本输出 | 见脚本输出 |

（完整逐 kernel 明细由 `tools/check_xmnpu_p2_tma_field_evidence.py` 同风格可复现；本次用只读 Python 脚本从 in-bell ELF 解析，命令见下。）

复现命令（只读）：
```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_p2_tma_fields"
TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_ice_p2_tma_fields" \
  tools/mlvenv/bin/python - <<'PY'  # 解析 3 个 in-bell NPU ELF 的 f00/f10/arg/win
# (same logic as audit: MidaElf.parse on in-bell blob [off:end], scan top-byte F0/F1 and d2000f01/d2001f01)
PY
```

### 10.2 对问题的回答

- **能否提供 3 描述符 B box>1 的可审计证据？不能。** 样本中没有 plan/xkg/TMA 描述符 blob，无法观测 P3[1]/box rows。ELF 内核形态也不是 DemoAdd 3-desc (2 f00 + 1 f10 + 6 arg slots)；出现的是 5 f00+1 f10(10 slots)、2 f00+1 f10(4 slots)、1 f00+1 f10(5 slots) 等不同家族。没有任何对象可被审计标定为“3 描述符 B 且 box>1”。
- **能否提供 f00/f10/窗口字段语义的可审计证据？不能（仍不可审计）。** 可确认的只有“这些字段存在且值域比现有语料更宽”；但缺少 plan/descriptor/shape/stride/box 的配对真值，无法把任一 f00/f10 低位或 d200* 窗口字映射到 box rows/width/window base/role 等语义。特别地：
  - 5-f00 kernels 的 `f00` 低值含 `0x2501a/0x701a/0x201a/0x401a/0x501a/0x2000001a`，但无对应 box/几何真值，不能推导字段含义。
  - `d2000f01/d2001f01` 窗口词数量多且值与 DemoAdd 0x2000/0x4000 模式不同（大量非 0x2000/0x4000 立即数），不能外推为“B/C 窗口基址字段=固定 0x2000/0x4000”的通用规则，也不能反推出 AB2b 所需 B box8 窗口。
  - arg slot 数量与 f00/f10 数量存在粗相关（10 slots->5f00+1f10；4->2f00+1f10；5->1f00+1f10），但这不是字段语义证据，也不能推出 TMA 描述符个数/角色/box。
- **host/OMDL 是否有可验证张量形状/box/plan 几何？未发现可审计证据。** `host_x86_64.so` 仅暴露 `model_main`/`xnnlDPPCreateKernel`/TensorDescriptor API 符号；无 tma/box 字符串；未见可直接读取的 plan/TMA descriptor 参数表。`.bell`(OMDL) 中无 `tma/box_rows/p3/descriptor` 字符串命中。未做反编译推断（会变成不可审计猜测）。

### 10.3 边界/结论

- 这些 AINR 样本**扩展了 f00/f10/窗口值域观察**（有价值的反例来源），但**不构成** B box8 或 f00/f10/窗口字段语义的可审计证据。
- 对 AB2b/probe D 的阻塞状态无改变：**仍不可审计，仍阻塞**。不得因 AINR 值域更宽而外推任何 B box8 字段配方。
