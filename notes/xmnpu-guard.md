# xmnpu_guard —— 主机侧静态校验器（P0-GUARD）

> 交付：`tools/xmnpu_guard.py`、`tools/test_xmnpu_guard.py`、`notes/xmnpu-guard.md`、
> `notes/xmnpu-isa-gaps.md`（task-37，P0.5）。**纯主机**：只用 Python 标准库，不 adb、不推文件、
> 不执行内核、不访问设备。与 `AGENTS.md` §2“新内核/新图先仿真/静态验证通过”配套。
>
> 生成日期：2026-12-21；基线：`notes/xmnpu-toolchain-status.md` §16（226 个 ELF、102 个 plan）。

## 1. 定位与边界

- 输入两类既有产物：
  1. `.mida` ELF（内核库/ASM/图产物），逐 kernel 做 ELF 结构、section 类型/大小/对齐/边界、指令解码白名单、
     CFG 分支目标/终止/到达性、`.k_abi`/`.k_info`/`.k_arg` ABI 约束检查；
  2. xkg / `.plan` 文本（或 runner 认可的等价图计划格式），解析指令行并做语法/引用/依赖/环/维度/TMA/
     参数配对/资源配额检查，同时递归校验其引用的 ELF（按同一命名的 `artifacts/` 目录解析，按摘要缓存）。
- **不做**：真机/仿真执行、barrier 正确性证明、TMA 描述符位级构造、跨节点 hazard 调度执行、loader 运行时
  完整模拟。它只把“静态可判定的危险”和“未验证策略”分级报告，是上线前的第一道门，不是唯一门。
- 缺口依据见 `notes/xmnpu-isa-gaps.md`（G-01..G-16），每条规则对应其证据/风险/阶段。

## 2. 用法

### 2.1 CLI

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python

$PY tools/xmnpu_guard.py elf  artifacts/xmnpu/kernels/exactconv.elf --summary
$PY tools/xmnpu_guard.py plan artifacts/xmnpu/kgraph/plans/p_zero_a5.plan --summary
$PY tools/xmnpu_guard.py scan --summary                 # 默认扫描 artifacts/（默认 strict+waiver）
$PY tools/xmnpu_guard.py scan artifacts --json > /tmp/guard.json
$PY tools/xmnpu_guard.py elf  FILE.elf --no-waiver      # 关闭基线摘要豁免（新产物默认如此）
$PY tools/xmnpu_guard.py plan FILE.plan --lax           # 策略项降为 WARN
$PY tools/xmnpu_guard.py elf FILE.elf --json --show-info
$PY tools/xmnpu_guard.py plan FILE.plan --elf-root DIR  # 用指定目录解析 plan 内的 ELF 名
```

- 子命令：`elf`、`plan`、`scan`（可接受文件或目录；默认 `artifacts/`；按扩展名/ELF magic 分类）。
- 选项：
  - 默认 `strict=True`：**策略违例（policy）为 ERROR**，CLI 返回非 0；`--lax` 时 policy 变 WARN（可供
    legacy/信息性审计），**hard 危险项永远 ERROR**。
  - 默认 `waiver=True`：仅当文件 SHA-256 命中 §3 基线摘要时，把该文件（或该 plan）的 policy ERROR
    降级为 `[WAIVED] WARN` 并在报告列出来源；`--no-waiver` 关闭。新/改过的文件不会命中。
    hard 错误从不豁免。
  - `--summary` 只打印每个 target 一行摘要（含 PASS/FAIL 与计数；**不打印 findings 详情**，要看
    code 用不带 `--summary` 或 `--json`）；`--show-info` 包含 INFO；`--json` 输出机器可读报告。
- 退出码：任一 target 的 `ok=False`（存在未豁免 ERROR）→ `1`；否则 `0`。IO 错误也是 ERROR（`GUARD_IO_ERROR`）。

### 2.2 Python API

```python
import sys
sys.path.insert(0, "tools")
import xmnpu_guard as G

r = G.validate_elf("artifacts/xmnpu/kernels/exactconv.elf")      # strict=True, waiver=True
assert r.ok
print(r.text(show_info=True))          # 文本报告
d = r.to_dict(show_info=True)          # {"target","kind","strict","sha256","ok","counts",
                                       #  "findings","waivers","elapsed_s"}
r.sha256; r.errors; r.warnings; r.infos
r.has_code("ISA_CTRL_UNVERIFIED", "ERROR")
r.waived_count; r.codes(); r.waivers

p = G.validate_plan("artifacts/xmnpu/kgraph/plans/p_cycle.plan",
                    strict=True, waiver=True, elf_root=None)
assert p.ok and p.has_code("PLAN_CYCLE", "WARN", waived=True)
```

`validate_elf(path, strict=True, waiver=True) -> Report`；
`validate_plan(path, strict=True, waiver=True, elf_root=None) -> Report`。
`Report` 的 finding 分级为 `ERROR` / `WARN` / `INFO`；`strict=False` 仅把 policy findings 降为 WARN。

### 2.3 测试与计划清单

```bash
$PY tools/test_xmnpu_guard.py                 # 39 tests（既有产物 + 自造坏 ELF/坏 plan + CLI）
$PY tools/test_xmnpu_guard.py --plans         # 遍历 artifacts 全部 plan，列非 clean 项与豁免代码
$PY tools/test_xmnpu_guard.py --plans --json /tmp/guard_plans.json
$PY tools/test_xmnpu_guard.py --json /tmp/guard_test.json
```

## 3. 白名单、证据与豁免机制

### 3.1 摘要豁免（按文件，不按目录/通配）

`tools/xmnpu_guard.py` 常量在 2026-12-21 冻结现有基线：

| 集合 | 数量 | 作用 |
|------|------|------|
| `BASELINE_ELF_SHA256` | 181 个唯一 SHA-256（覆盖 224 个有效既有 ELF，含重复文件） | 命中的 ELF：policy findings 降级为 waived WARN；hard 仍 ERROR |
| `BASELINE_PLAN_SHA256` | 96 个唯一 SHA-256（覆盖 102 个既有 plan/`.xkg`） | 命中的 plan：policy findings 降级为 waived WARN；hard 仍 ERROR |
| `KNOWN_INVALID_ELF_SHA256` | 2 个 | 直接报 INFO `KNOWN_INVALID_ELF_BASELINE` 并跳过校验：`xnumd_elf_rel.elf`（节头越界，永不设备运行）、`elf00_nokernel.elf`（有效 ELF 但无 kernel） |
| `KNOWN_NEGATIVE_PLAN_SHA256` | 1 个 | `p_cycle.plan`：有意负例，报 INFO `PLAN_KNOWN_NEGATIVE_FIXTURE`，其 `PLAN_CYCLE` 降级为 waived WARN |

规则：
- 只按**内容摘要精确匹配**。字节改动 1 个就会失去豁免，按正常规则判定；不允许按目录整体放行。
- 豁免只把 **policy** 级 findings（未验证 ISA/ABI/plan 策略等）降级；ELF 截断、坏 magic、section 越界、
  分支越界/自环/fall-off、slot 重叠、plan 解析错误、依赖/环（未豁免时）等 **hard** 错误绝不豁免。
- 对 `--no-waiver`，基线文件在 strict 下会 FAIL（预期，如 copyKernel/exactconv）；`--lax` 下回 PASS 并 WARN。
- 根因说明在 `notes/xmnpu-isa-gaps.md` §3；新增基线/豁免必须带证据（文件、实测记录、笔记行号）并更新
  常量与本节，不能“静音”。

### 3.2 ISA/ABI/plan 白名单常量（源自现有语料的实测/证据）

- `KNOWN_OP_B4`：语料中出现过的 55 组 `(op, b4)`；未列出的 op/b4 → policy `ISA_UNKNOWN_OP`/
  `ISA_UNKNOWN_SUBOP`。只按 family/b4 放行“存在”，不表示语义已验证。
- `VERIFIED_VMEM = {(0x30,1), (0x50,2), (0x00,4)}`（u8/f16/f32；`notes/xmnpu-isa-vmem-alu.md:16-18`）；
  其它 0x800/0x820 访存 → policy `ISA_VMEM_UNVERIFIED`。
- `VERIFIED_SYNC = {(0xd60, 0x01, reg=0, low=0, b5l=1)}`（`notes/xmnpu-isa-vmem-alu.md:28`）；
  其它 d60 变体 → policy `ISA_SYNC_UNVERIFIED`。
- 控制流：
  - `PC-relative`：`target = 当前 word 索引 + sign_extend20(low & 0xfffff)`（`notes/xmnpu-isa-vmem-alu.md:21-24`、
    `notes/xmnpu-asm.md:134-146`；旧 `notes/xmnpu-isa-draft.md:23-31` 的 next-PC 假设已废弃）。
  - `(0xd44,0x02)`/`(0xd4c,0x02)` = 条件分支（policy 语义假设）；`(0xd54,0x02)` = 无条件跳转（CFG 按跳转处理，
    但报 `ISA_CTRL_UNCONFIRMED`，因任务方仍未确认最终语义）；`(0xd44,0x04)`、`(0xd4c,0x06)` 报
    `ISA_CTRL_UNVERIFIED`（仅在既有产物中观察到）。
  - `(0xd40,0x01)` = EXIT；`(0xd40,0x00)` = NOP；其它 d40 变体报 `ISA_EXIT_VARIANT`/`ISA_NOP_VARIANT`。
- ABI 观测值：
  - `KNOWN_MODE_RAW={0x18}`（`.k_abi` w2）；`KNOWN_ABI_CONTROL` 30 个实测 control 值；
    `KNOWN_GRIDDIM={0,1,2,3,7}`；`KNOWN_CACHEINFO={0,6,7,0x404,0x406,0x407}`；`w0` 高位 ≥28 未用；
  - dtype 允许 0..3；`.k_info` 期望 12 字节（8 字节走 policy `ELF_INFO_SIZE_8`，<8 或 9..11 为 hard
    `ELF_META_TRUNCATED`；>12 报 `ELF_META_EXTRA`）；inline 参数按 slot 区间检查重叠（hard
    `ABI_SLOT_OVERLAP`）与 u64 对齐；混合 inline/memory 参数报 `ABI_MIXED_MODE`（policy）。
- Plan：
  - TMA `fmt∈{1,2,3}`、`gid≤0xffff`、5 字段 `WxR` 简写报 `PLAN_TMA_WXR_UNVERIFIED`（且 `R!=1` 报
    `PLAN_TMA_WXR_R`）、7 字段 `P1:P2:P3` 需 `P2[3]==1`、`P3[3]==1`、`P3[2]∈{1,4}`、W/R 非零、
    数值 ≤0xffffffff；`type=2` 参数为 hard `ABI_PARAM_TYPE2`；参数个数按 ELF `.k_arg` 配对
    （短 hard `ABI_ARG_COUNT_SHORT`，多 policy `ABI_ARG_COUNT_EXTRA`）；
  - 资源配额按 guard 内常量（`MAX_WARPS_SREG=8192`, `MAX_WARPS_VREG=2048`, `MAX_WARPS_PU1_SREG=4096`,
    `MAX_WARPS_PU1_VREG=1024`, warps=block[0]*block[1]*block[2]>>5）：超出通用配额无条件下失败（hard
    `ABI_QUOTA_EXCEEDED`），超出 PU1 配额但未超通用配额为 policy `ABI_QUOTA_PU1`。
- 这些常量是“当前证据边界”；P1/P2 新增 ISA/ABI/TMA 编码时必须先补证据再改常量（`notes/xmnpu-isa-gaps.md`）。

## 4. 规则清单（ERROR / WARN / INFO 与 strict/lax）

`strict=True`：**hard → ERROR；policy → ERROR；INFO 仅信息**。
`strict=False`（`--lax`）：**hard → ERROR（不变）；policy → WARN**。
`waiver=True` 且摘要命中：**该文件/plan 的 policy findings → `[WAIVED] WARN`（计入 waived），hard 不变**。
完整 code 列表以 `--json` 或源码为准（80+ 个）；按域分组如下：

### 4.1 ELF 结构与 section（hard 前缀 `ELF_`/`GUARD_IO_ERROR`）

- hard：`GUARD_IO_ERROR`（不存在/不可读）、`ELF_TRUNCATED_HEADER`、`ELF_BAD_IDENT`、`ELF_SHDR_BOUNDS`
  （节头表/单节头越界）、`ELF_PHDR_BOUNDS`、`ELF_SECTION_BOUNDS`、`ELF_SECTION_NAME_BOUNDS`、
  `ELF_SHSTRNDX`、`ELF_META_TRUNCATED`（`.k_abi/.k_info` 截断，loader 按固定长度读取会越界）。
- policy：`ELF_HEADER_FIELD`（e_type=2/e_machine=0x120/e_version/e_entry/e_flags/e_ehsize 等不符）、
  `ELF_PHDR_ALIGN`/`ELF_PHDR_MEMSZ`/`ELF_NO_PT_LOAD`、`ELF_DUP_SECTION`、`ELF_SECTION_NAME`、
  `ELF_DUP_KERNEL_SECTION`、`ELF_ORPHAN_META`、`ELF_KERNEL_SECTION_MISSING`、`ELF_NO_KERNEL`、
  `ELF_EMPTY_KERNEL_TEXT`；`.k_text` 大小/对齐（`ELF_TEXT_SECTION_SIZE`/`ELF_TEXT_ALIGN`/
  `ELF_TEXT_SIZE_ALIGN`）；section 类型如 `.k_abi/.k_info/.k_arg` 不是 0x70000030/31/32
  （`ELF_SECTION_TYPE`；类型不对的 meta 视为缺失，同时报 `ELF_KERNEL_SECTION_MISSING`）；
  `ELF_INFO_SIZE_8`、`ELF_META_EXTRA`、`ELF_ARG_SIZE_ODD`。
- 同时校验 `.k_text.<k>` 的 ELF 结构、`.k_abi`/`.k_info`/`.k_arg` 与 `.k_text` 的成对一致性。

### 4.2 ISA 与 CFG（hard `CFG_*`，policy `ISA_*`）

- hard：`CFG_BRANCH_OOB`（分支目标在 `[0, aligned_words)` 之外）、`CFG_SELF_LOOP`（d54 跳到自身）、
  `CFG_FALLOFF`（可达路径沿非 NOP 走完文本仍未执行 EXIT）。另 `CFG_NO_EXIT` 为 policy。
- policy：`ISA_UNKNOWN_OP`（op 不在语料）、`ISA_UNKNOWN_SUBOP`（b4 不在该 op 语料集合）、
  `ISA_CTRL_UNCONFIRMED`（d54/02）、`ISA_CTRL_UNVERIFIED`（d44/04、d4c/06）、`ISA_SYNC_UNVERIFIED`、
  `ISA_VMEM_UNVERIFIED`、`ISA_EXIT_VARIANT`、`ISA_NOP_VARIANT`、`CFG_UNREACHABLE`（从 entry 0 不可达的
  非 NOP 字）、`CFG_NO_EXIT`（无可达 EXIT）。
- CFG：从索引 0 做可达性；尾部继续视为非 NOP 的真实指令（只有最后连续 NOP 才是 padding，裁剪后按有效长度）；
  条件分支（d44/02、d4c/02）同时探索 fallthrough 与 target，d54/02 只走 target；超出有效文本的
  fallthrough 报 `CFG_FALLOFF`。INFO `CFG_SEMANTICS_ASSUMPTION` 说明静态假设。
- 注：PC-relative 基址/符号扩展与 `--no-waiver` 下既有产物部分 policy 失败均属“策略”，不是解析错误。
  未知/未验证 ISA 模式（`mode!=0x18` 等）由 `ISA_MODE_UNVERIFIED` 拦截。

### 4.3 ABI（hard `ABI_*`，policy `ABI_*`/`ISA_MODE_UNVERIFIED`）

- hard：`ABI_DTYPE_UNSUPPORTED`（`.k_arg` dtype>3）、`ABI_SLOT_OVERLAP`（inline 参数 slot 区间重叠）、
  `ABI_PARAM_TYPE2`（plan/runner 参数 type=2，runner 不支持）、`ABI_PARAM_SIZE`（未知/不支持的参数大小）、
  `ABI_QUOTA_EXCEEDED`。
- policy：`ABI_RESOURCE_HIGH_BITS`、`ABI_CONTROL_UNVERIFIED`、`ISA_MODE_UNVERIFIED`、
  `ABI_STACK_ALIGN`（`.k_info` w0 非 512 对齐，loader 静默向下对齐）、`ABI_GRIDDIM_UNVERIFIED`、
  `ABI_CACHEINFO_UNVERIFIED`、`ABI_ARG_MODE`、`ABI_MEM_LOW_BYTE`、`ABI_INLINE_SLOT_RANGE`、
  `ABI_INLINE_U64_ALIGN`、`ABI_MIXED_MODE`、`ABI_QUOTA_PU1`、`ABI_STRUCT_DTYPE`、
  `ABI_PARAM_TYPE_UNKNOWN`、`ABI_ARG_COUNT_EXTRA`。

### 4.4 Plan / 图计划（hard `PLAN_*`，policy `PLAN_*`）

- 解析语法（与 `tools/xmnpu_graph_compiler.py` / runner 节点格式一致）：
  - `buf NAME SIZE [INIT]`（INIT 标准词 `zero/0/in/1/out/sentinel/2`）；
  - `subbuf NAME PARENT OFF [SIZE]`；
  - `node ID ELF KERNEL [arg=...] [dispatch=...] [block=...] [grid=...] [shared=N]
    [interleave=N] [traversal=N] [subgrid=N] [gridid=N] [deps=a,b] [任意 key=value 扩展]`；
  - `edge FROM TO`；`#` 注释。
  - 参数前缀：`u32:`、`u64:`、`ptr[:NAME[:SIZE[:INIT]]]`、`va:NAME`、`raw:HEX[:TYPE]`、
    `va5:HEX:NAME[:TYPE]`、`tma:BUF:FMT:GID:(WxR|P1:P2:P3)`。
- hard：`PLAN_PARSE`（非法行/字段/参数/维度语法）、`PLAN_BUF_REDECLARED`、`PLAN_SUBBUF_PARENT`
  （父 buffer 不存在）、`PLAN_SUBBUF_DUP`、`PLAN_SUBBUF_RANGE`（越界）、`PLAN_DUP_NODE_ID`、`PLAN_DEP`
  （deps 引用未知/非法）、`PLAN_EDGE`（端点不存在）、`PLAN_NO_BUFFER`（arg 引用未声明 buffer）、
  `ABI_PARAM_TYPE2`、`ABI_ARG_COUNT_SHORT`。
- policy：`PLAN_CYCLE`（依赖/edge 成环；strict 出错，lax WARN）、`PLAN_ELF_UNRESOLVED`（plan 引用 ELF
  按 basename/path 找不到）、`PLAN_ELF_AMBIGUOUS`（同名多候选择）、`PLAN_KERNEL_MISSING`（ELF 内无该
  `.k_text.<kernel>`）、`PLAN_DIM_ZERO`、`PLAN_DIM_EMPTY`、`PLAN_DIM_EXTRA`、`PLAN_DIM_OVERFLOW`、
  `PLAN_INTERLEAVE_UNVERIFIED`、`PLAN_TRAVERSAL_UNVERIFIED`、`PLAN_SUBGRID_UNVERIFIED`、
  `PLAN_GRIDID_UNVERIFIED`、`PLAN_TMA_*`（见 §3.2）、`PLAN_AUTOCREATE_BUF`（kind5/6/7 buffer 缺失时
  runner 自动建，需显式确认）、`PLAN_EXTRA_TOKEN`、`PLAN_HEX_ODD`、`PLAN_NODE_KEY_DUP`、
  `PLAN_VALUE_OVERFLOW`、`PLAN_BUF_REDECLARED_SMALLER`、`PLAN_U32_OVERFLOW`、`ABI_ARG_COUNT_EXTRA`。
- plan 引用的每个 ELF 递归走 `validate_elf`（同一 strict/waiver，按路径去重）；因此 plan 报告会包含
  嵌入 ELF 的 policy findings 与豁免（如 d54/d4c/06/d60 等）。
- INFO：`PLAN_KNOWN_NEGATIVE_FIXTURE`（仅 `p_cycle.plan` 摘要命中）。

## 5. 既有产物验证结果（2026-12-21，主机，无设备）

### 5.1 全量扫描

```bash
tools/mlvenv/bin/python tools/xmnpu_guard.py scan --summary
# TOTAL: 328 targets, 0 ERROR, 107110 WARN, 179842 waived -> PASS   (rc=0, ~30.8s)
```

- 目标 = 226 个 `.elf` + 102 个 plan/`.xkg`；全部 PASS（0 未豁免 ERROR）。WARN 均为既有产物在 strict 下的
  策略性 findings，按摘要豁免后 PASS；`--no-waiver` 下会变 ERROR（见 §5.2/§6）。
- 独立统计（直接调用 API 汇总，不重复计入嵌入 ELF）：
  - **ELF（226 个）**：224 个有效 ELF 在 `strict=True, waiver=True` 下全 PASS；另 2 个已知无效基线报
    INFO `KNOWN_INVALID_ELF_BASELINE`（`xnumd_elf_rel.elf`、`elf00_nokernel.elf`）。未豁免 ERROR = 0。
    策略告警（全部被 waived）：`ISA_SYNC_UNVERIFIED 52569`、`ISA_CTRL_UNCONFIRMED 3661`、
    `ISA_CTRL_UNVERIFIED 8587`、`ISA_VMEM_UNVERIFIED 565`（合计 65382）。
  - **Plan（102 个）**：`strict=True, waiver=True` 下 102/102 PASS；0 ERROR；非豁免 WARN 0；豁免 114458
    （`ISA_SYNC_UNVERIFIED 57881`、`ISA_CTRL_UNCONFIRMED 4773`、`ISA_CTRL_UNVERIFIED 10076`、
    `PLAN_ELF_UNRESOLVED 41726`、`ABI_QUOTA_PU1 1`、`PLAN_CYCLE 1`）；99 个 plan 有告警/豁免记录，
    3 个完全 clean。
- 基线中需要人工关注的告警/豁免（全部有明确来源，不是放行掩盖）：
  1. `PLAN_ELF_UNRESOLVED`（41726 节点引用）：51 个 plan 引用缺失 ELF：
     `convSplitHW.elf` 41718 次、`elem_4054c048.elf` 4 次、`elem_6f13dfe9.elf` 4 次。
     这些 ELF 不在 `artifacts/` 中（基线缺产物），仅对摘要命中的既有 plan 豁免；新 plan/修改后的 plan
     必须解析成功，否则 strict FAIL。代表：`artifacts/xmnpu/fsr402_e2e/tmp/*/npu/plan.xkg`、
     `artifacts/xmnpu/fsr402_full/tmp/*/plan.xkg`、`artifacts/xmnpu/fsr402_p0e2e/plan_*.xkg`、
     `artifacts/xmnpu/fsr402_p36e2e/plan_*_p*.xkg` 等。
  2. `artifacts/xmnpu/kgraph/plans/p_cycle.plan`：有意负例；`strict+waiver` PASS（waived `PLAN_CYCLE`
     + INFO `PLAN_KNOWN_NEGATIVE_FIXTURE`）；`strict --no-waiver` FAIL（rc=1）；`--lax` PASS（WARN）。
  3. `artifacts/xmnpu/fsr402_ct2d_probe/ct2d.plan`：`ABI_QUOTA_PU1 x1`（PU1 配额依赖设备 pu mode，
     见 `notes/xmnpu-isa-gaps.md` G-09/G-13）；strict 无豁免会 ERROR。
  4. `artifacts/xmnpu/kgraph/plans/p_z* / p_e* / p_hazard* / p_topo* / p_chain* / p_two*` 与
     `artifacts/xmnpu/onnx_demo/demo.plan`：继承 `asm_kernels.elf` / `demo_add_*.elf` 的
     `ISA_CTRL_UNCONFIRMED`/`ISA_CTRL_UNVERIFIED`/`ISA_SYNC_UNVERIFIED` 策略告警，全部摘要豁免。
  5. `artifacts/xmnpu/fsr402_full/tmp/480x360/plan.xkg` 等 51 个 plan：每条嵌入 ELF 告警均列入 waived。

### 5.2 典型单文件对比

| 命令（省略 `tools/mlvenv/bin/python tools/xmnpu_guard.py`） | 结果 |
|---|---|
| `elf artifacts/mac-analysis/kernels/elf07_copyKernel.elf --summary` | PASS（waived=32：d54/02×24 + sync×8） |
| `elf .../elf07_copyKernel.elf --no-waiver --summary` | FAIL（rc=1，policy 变 ERROR） |
| `elf artifacts/xmnpu/kernels/exactconv.elf --no-waiver --summary` | FAIL（waived=399：d4c/06×12 + sync×387） |
| `elf artifacts/xmnpu/kernels/quant.elf --no-waiver --summary` | PASS（无 policy 告警） |
| `plan artifacts/xmnpu/kgraph/plans/p_zero_a5.plan --summary` | PASS（waived=1: `ISA_CTRL_UNCONFIRMED` 来自 asm_kernels.elf） |
| `plan .../p_cycle.plan --no-waiver` | FAIL（ERROR `PLAN_CYCLE`） |
| `scan artifacts --summary` | TOTAL 328, 0 ERROR, PASS（rc=0） |

## 6. 已知假阳性 / 例外 / 限制

1. **Policy 噪声（有证据但不豁免即 FAIL）**：既有 stock ELF 使用 `d54/02`（`ISA_CTRL_UNCONFIRMED`）、
   `d44/04`/`d4c/06`（`ISA_CTRL_UNVERIFIED`）、非 `d60/01` 同步（`ISA_SYNC_UNVERIFIED`）、以及非
   `{0x30/1,0x50/2,0x00/4}` 的 0x800/0x820 访存（`ISA_VMEM_UNVERIFIED`）。这些是已知策略边界，新内核
   不应再生成；基线只靠摘要豁免。`notes/xmnpu-isa-gaps.md` G-01/G-02/G-05 记录。
2. **缺 ELF 的基线 plan（41726 引用）**：`convSplitHW.elf`、`elem_4054c048.elf`、`elem_6f13dfe9.elf`
   实际不在仓库；属于真实缺产物而非规则误报。仅既有 plan 摘要豁免，不意味着这些图可重新生成/执行。
3. **负例 fixture**：`p_cycle.plan` 在 strict 下被拦截是预期行为；仅用于测试环检测；已在
   `KNOWN_NEGATIVE_PLAN_SHA256` 明确标注，不是可执行 plan。
4. **计划/runner 语义差异**：`interleave/traversal/subgrid/gridid` 及 kind5/6/7 自动建 buffer 等属策略
   告警（conservative），基线中未触发或已豁免；`--lax` 仅下调 policy，不可用于真机放行（真机前仍须
   strict + 必要豁免审计，且按 `AGENTS.md` §2 先仿真）。
5. **静态模型限制（可能漏报）**：不模拟执行；不校验 TMA 描述符位级内容（bit22 等仅由 plan 字段/证据表
   约束）；不做 barrier 作用域/配对证明、跨 block/跨 stream event、异步 DMA 证明；不完整复制 loader
   运行时资源检查（仅做 guard 内配额）；不检查内核读写 buffer 的别名/hazard 是否保序（runner 语义在
   `notes/xmnpu-xnnl-mix.md:92-136`）；寄存器资源配额按 block 维度静态估算，不覆盖运行时分配。
6. **摘要显示截断**：文本报告/豁免原因中的 sha256 只显示前 16 位十六进制；完整值在
   `Report.sha256` 与 `--json` 输出中。`--summary` 不打印 findings 详情（看 code 用默认输出或 `--json`）。
7. **ELF 结构严格性**：guard 要求 section 类型匹配 `.k_text`=`SHT_PROGBITS`、`.k_abi`=0x70000030、
   `.k_info`=0x70000031、`.k_arg`=0x70000032；类型不符既报 policy `ELF_SECTION_TYPE` 又按缺失处理
   （`ELF_KERNEL_SECTION_MISSING`）。因此对节类型不规范的旧文件会同时出现两个 finding（不是重复 bug，
   是结构不一致），新工具链应输出正确类型。
8. **TMA 常量证据边界**：`TMA_P3_STRIDES={1,4}`、`TMA_P2_FIELD4=TMA_P3_FIELD4=1` 来自现有语料观测；
   若 P2 真机/描述符实验证明其它合法值，先补证据再放宽常量，不能直接 `--lax` 放行上机。

## 7. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python

# 1) 守卫自测（39 项）
$PY tools/test_xmnpu_guard.py
$PY tools/test_xmnpu_guard.py --json /tmp/guard_test.json

# 2) 既有图 plan 逐项验证与告警/豁免列表（102 个）
$PY tools/test_xmnpu_guard.py --plans
$PY tools/test_xmnpu_guard.py --plans --json /tmp/guard_plans.json

# 3) 全量 artifacts 扫描（226 ELF + 102 plan，严格+豁免）
$PY tools/xmnpu_guard.py scan --summary
$PY tools/xmnpu_guard.py scan --json > /tmp/guard_scan.json

# 4) 单文件严格/无豁免/lax 行为
$PY tools/xmnpu_guard.py elf artifacts/mac-analysis/kernels/elf07_copyKernel.elf --summary
$PY tools/xmnpu_guard.py elf artifacts/mac-analysis/kernels/elf07_copyKernel.elf --no-waiver --summary; echo rc=$?
$PY tools/xmnpu_guard.py plan artifacts/xmnpu/kgraph/plans/p_cycle.plan --no-waiver; echo rc=$?

# 5) 自造坏 ELF/坏 plan 由测试脚本在临时目录生成并自动清理（无需手工保留）
```

## 8. 本次交付清单

- `tools/xmnpu_guard.py`：主机静态校验器（Python API + CLI，无第三方依赖）。
- `tools/test_xmnpu_guard.py`：39 项 unittest（现有 ELF/tile/exactconv/quant/demo/plan 通过；截断/坏
  magic/坏 section 边界/未知 op/分支越界/自环/fall-off/slot 重叠/不支持 dtype/短 .k_info/缺 .k_info/坏头
  字段/坏 plan 语法/重复节点/坏 deps/环/参数过少或过多/缺 ELF 或 kernel/未声明或越界 buffer/type=2/TMA
  策略/CLI 退出码与 JSON；`--plans` 列出 102 个 plan 的告警/豁免）。最近一次：`ran=39 failures=0
  errors=0 -> PASS`（约 1.9s）。
- `notes/xmnpu-isa-gaps.md`：ISA/ABI/loader/图计划缺口与危险点表（16 项 + 证据行号/风险/阶段）。
- `notes/xmnpu-guard.md`：本文件。
