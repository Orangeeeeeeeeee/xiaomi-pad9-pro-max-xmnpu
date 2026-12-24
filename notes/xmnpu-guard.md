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
`validate_plan(path, strict=True, waiver=True, elf_root=None, extra_waivers=None, elf_aliases=None) -> Report`。
`elf_aliases` 是精确 token→路径映射（见 §9.8 的 `KNOWN_ELF_ALIASES`）；默认 `None` 保持旧行为，
别名命中的文件照常完整校验，且仅当 SHA-256 在基线集合中才享有 policy 豁免。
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
| `BASELINE_ELF_SHA256` | 238 个唯一 SHA-256（= P0 冻结的 181 个，覆盖 224 个有效既有 ELF 含重复文件；+ 1 个按 §9.5 复核新增的 P1 ELF `bcast_f16.elf`（15:18 修复版，见 §9.11）；+ 27 个 task-45 Tile IR v0 ELF（23 测试 + 4 perf），见 §9.12；+ 15 个 task-48 Tile IR v1 ELF，见 §9.14；+ 14 个 task-56 TileIR reduce ELF，见 §9.16） | 命中的 ELF：policy findings 降级为 waived WARN；hard 仍 ERROR |
| `REVIEWED_P1_ELF_SHA256` | 57 个（精确 SHA-256 → 复核证据映射；并入 `BASELINE_ELF_SHA256`） | P0 之后逐个静态复核并记录证据的新 ELF；禁止通配/按名/按目录；仅精确 SHA 匹配 |
| `BASELINE_PLAN_SHA256` | 96 个唯一 SHA-256（覆盖 102 个既有 plan/`.xkg`） | 命中的 plan：policy findings 降级为 waived WARN；hard 仍 ERROR |
| `KNOWN_INVALID_ELF_SHA256` | 2 个 | 直接报 INFO `KNOWN_INVALID_ELF_BASELINE` 并跳过校验：`xnumd_elf_rel.elf`（节头越界，永不设备运行）、`elf00_nokernel.elf`（有效 ELF 但无 kernel） |
| `KNOWN_NEGATIVE_PLAN_SHA256` | 1 个 | `p_cycle.plan`：有意负例，报 INFO `PLAN_KNOWN_NEGATIVE_FIXTURE`，其 `PLAN_CYCLE` 降级为 waived WARN |

规则：
- 只按**内容摘要精确匹配**。字节改动 1 个就会失去豁免，按正常规则判定；不允许按目录整体放行。
- 豁免只把 **policy** 级 findings（未验证 ISA/ABI/plan 策略等）降级；ELF 截断、坏 magic、section 越界、
  分支越界/自环/fall-off、slot 重叠、plan 解析错误、依赖/环（未豁免时）等 **hard** 错误绝不豁免。
- 对 `--no-waiver`，基线文件在 strict 下会 FAIL（预期，如 copyKernel/exactconv）；`--lax` 下回 PASS 并 WARN。
- 根因说明在 `notes/xmnpu-isa-gaps.md` §3；新增基线/豁免必须带证据（文件、实测记录、笔记行号）并更新
  常量与本节，不能“静音”。新产物一律先按 §9.5 流程复核，只允许把有完整证据的精确 SHA-256 加入
  `REVIEWED_P1_ELF_SHA256`（自动并入 `BASELINE_ELF_SHA256`，豁免原因会标注 “reviewed P1 addition”）。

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
     **2026-12-21 13:50 修正**：`convSplitHW.elf` 并非缺产物，而是设备脚本 push 别名，内容即
     `artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf`（sha256 `1c11d990…`，已在
     `BASELINE_ELF_SHA256`，kernel `convSplitHW`）。`xmnpu_preflight`/`validate_plan(..., elf_aliases=
     KNOWN_ELF_ALIASES)` 通过精确别名解析这 41718 个引用；真正仍缺失的基线引用仅
     `elem_4054c048.elf` 4 次、`elem_6f13dfe9.elf` 4 次（共 8）。guard 默认（`elf_aliases=None`）
     保持旧行为以便既有单测与 digest 语义不变。详见 §9.8。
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

---

## 9. P1 预检入口 `tools/xmnpu_preflight.py`（task-43）

P1-GUARD 在 `xmnpu_guard` 之上增加一个**设备前强制预检门**：输入一组 plan/ELF 文件（或目录），
校验全部目标并解析/列出 plan 引用的所有 ELF、缺失引用、未豁免 ERROR/WARN 摘要，输出 PASS/FAIL
（退出码 0/1）与 JSON。纯主机、不接设备、只用 Python 标准库。2026-12-21 13:50 起 preflight 通过
`elf_aliases` 启用精确别名（`convSplitHW.elf` → `conv_raw/conv_16x16_c16_oc16_3x3_f16.elf`，见 §9.8），
不改动既有 waiver 语义。

### 9.1 安全语义（与 guard 的差异）

- **验收口径（lead 2026-12-21 13:42 确认，P1 期间统一执行）**：
  1. 新 plan 运行 `tools/mlvenv/bin/python tools/xmnpu_preflight.py <plan> --allow-waiver --summary`
     要求 `PASS`（0 未豁免 ERROR、0 未豁免 missing）；同时保留并检查 `allow_waiver=False` 的输出，其
     全部未豁免项必须只属于复用 pinned 基线 ELF 的既有 policy findings（按 SHA-256 精确匹配、无新 plan
     引入的未知项）。
  2. 新自研 ELF 必须先用严格模式（`allow_waiver=False`，可单文件 `validate_elf` / preflight CLI）
     核对；确认语法/语义正确后，才按精确 SHA-256 加入白名单并在 notes 记录语义依据，不写通配。
  3. 不得把基线 ELF 的既有 findings 永久降级/放宽 guard；`--allow-waiver` 只启用已 pinned 的既有
     基线白名单。
  4. `--lax` 不得用于真机门禁。

- **默认无豁免**：`allow_waiver=False`（CLI 不加 `--allow-waiver`），关闭 guard 的 SHA-256 基线白名单；
  任何 policy finding 都是 ERROR。既有基线 ELF/plan 在这个模式下会 FAIL（预期行为，不是回归）。
- **显式豁免**：`allow_waiver=True` / `--allow-waiver` 才启用 guard 的 pinned SHA-256 基线白名单；
  只有**字节完全相同**的既有 stock 文件会被豁免为 `waived WARN`；任何新建/修改/追加字节的 ELF 或新
  plan 的 sha256 不在名单，仍严格检查（硬危险永远不豁免）。
- `strict=True` 默认；`--lax` 仅把 policy 降为 WARN（不可用于真机放行）。`fail_on_warn=True` /
  `--fail-on-warn` 时可把未豁免 WARN 也判 FAIL。
- `ok` / PASS 条件：无未豁免 ERROR（含缺失 ELF 的未豁免引用）、无输入路径错误、无目标文件；
  `fail_on_warn` 时还须无未豁免 WARN。`waived` 的 WARN 计入 `waived`，不计入 `errors`/`warnings`。
- `missing` 无论是否豁免都会列出（`waived` 标志、plan `line`/`node`/`elf`/`kernel`/`reason`）。
  被豁免的缺失只出现在既有基线 plan（且是真实缺产物，不能重新生成/执行该图）；新 plan 引用缺失
  ELF 时 `PLAN_ELF_UNRESOLVED`/`PLAN_KERNEL_MISSING` 为未豁免 ERROR，必 FAIL。
- 支持目录、多个 plan/ELF 混合输入并按绝对路径去重；`.elf/.mida` 按 ELF、`.plan/.xkg` 按 plan，
  其他文件按魔数 `\x7fELF` 嗅探。plan 的 ELF token 解析复用 guard 逻辑：plan 目录优先 → `elf_root`
  → 仓库 `artifacts/` 索引（按 basename + kernel 过滤 + 路径最近/摘要去重）。

### 9.2 Python API

```python
import sys; sys.path.insert(0, "<repo>/tools")
from xmnpu_preflight import preflight

res = preflight([plan_path, *elf_paths],   # 也接受目录/单个字符串路径
                strict=True,              # 默认 True
                allow_waiver=True,        # 复用既有基线 ELF 时必须显式开启；新产物仍严格
                elf_root=None,            # None = 仓库 artifacts/ 索引；也可传 ELF 目录
                fail_on_warn=False,
                elf_aliases=None)         # None = PINNED_ELF_ALIASES；{} 关闭别名解析
print(res.ok, res.counts(), res.codes("ERROR"), res.codes("WARN"))
print(res.text())          # 人类可读摘要（默认最多列 30 条错误/警告详情，其余提示用 --json）
obj = res.to_dict()        # JSON 可序列化；res.to_dict(include_findings=False) 更精简
res.errors                 # 未豁免 ERROR 列表（dict）
res.warnings               # 未豁免 WARN 列表
res.missing                # 所有缺失 ELF 引用（含 waived）
res.plans                  # 每个 plan：ok/sha256/waived/waiver_reason/elf_refs/missing/findings...
res.elfs                   # 每个输入或引用 ELF：path/sha256/requested/referenced_by/计数...
res.counts()               # targets/plans/elfs/missing/missing_unwaived/errors/warnings/waived
```

`to_dict()` 顶层字段：`tool/version/ok/strict/allow_waiver/fail_on_warn/elf_root/counts/error_codes/
warning_codes/errors/warnings/missing/plans/elfs/path_errors/elapsed_s`。`plans[*].elf_refs` 每项含
`node,line,elf,kernel,resolved,sha256,status(ok|not_found|kernel_missing),waived`（经精确别名解析时
额外带 `alias: true, alias_of: <真实基名>`）；`elfs[*]` 含
`path,sha256,requested,referenced_by,ok,errors,unwaived_errors,warnings,unwaived_warnings,waived,
waiver_reason,waivers,codes,findings`。`res.ok=False` 时 `errors` 必有内容；未豁免缺失若因 plan
解析异常未被 guard 记为 ERROR，会补 `PREFLIGHT_MISSING_ELF`；坏输入补 `PREFLIGHT_INPUT_ERROR`。

### 9.3 CLI

```bash
PY=tools/mlvenv/bin/python
# 既有基线 plan/ELF（显式 --allow-waiver；输出摘要）
$PY tools/xmnpu_preflight.py artifacts/xmnpu/quantraw/plan_64x40.xkg --allow-waiver --summary
# 严格无豁免（默认）：既有基线 plan 会 FAIL（预期）
$PY tools/xmnpu_preflight.py artifacts/xmnpu/quantraw/plan_64x40.xkg --summary; echo rc=$?
# 完整文本 + JSON 落盘
$PY tools/xmnpu_preflight.py PLAN [ELF_OR_DIR ...] --allow-waiver \
    --json-out models/reports/m1_preflight.json
# 仅 stdout JSON（可管道给 jq；stdout 无其他文本）
$PY tools/xmnpu_preflight.py PLAN --allow-waiver --json
# lax / WARN 也拦 / 非默认 ELF 查找目录
$PY tools/xmnpu_preflight.py COPYKERNEL.elf --lax --fail-on-warn --elf-root DIR --summary
```

退出码：`0`=PASS，`1`=FAIL（含输入路径不存在），`2`=argparse 用法错误（无 paths 等）。
`--json-out` 会创建父目录；写失败返回 1 并报 stderr。`--summary` 只打每个目标一行 + 未豁免 code
计数，不列详情；完整错误/告警详情用默认文本或 `--json`。

### 9.4 已在既有产物上验证的行为（2026-12-21）

| 目标 | 模式 | 结果 | 证据 |
|---|---|---|---|
| `artifacts/xmnpu/quantraw/plan_64x40.xkg`（sha `dba301b4…`，引用同目录 `quant.elf` sha `72771588…`） | strict + `--allow-waiver` | **PASS**，0 unwaived，waived=304，elfs=1 | `elf_refs=[{node q1,line 5,quant.elf,resolved,ok}]` |
| 同上 | 默认（无豁免） | **FAIL** | 未豁免 ERROR：`ISA_CTRL_UNCONFIRMED`x96、`ISA_CTRL_UNVERIFIED`x80、`ISA_SYNC_UNVERIFIED`x416（plan 合并+elf 去重后 7 行） |
| `artifacts/mac-analysis/kernels/elf07_copyKernel.elf`（sha `79fb4809…`） | strict + `--allow-waiver` | **PASS**，waived=32 | 基线 ELF 白名单 |
| 同上 | 默认（无豁免） | **FAIL** | `ISA_CTRL_UNCONFIRMED`x24、`ISA_SYNC_UNVERIFIED`x8 |
| 同上 | `--lax`（无豁免） | **PASS**，未豁免 WARN 2 行 | 加 `--fail-on-warn` 则 FAIL |
| `artifacts/xmnpu/fsr402_e2e/tmp/e2e_64x40/npu/plan.xkg`（sha `2a29d979…`） | strict + `--allow-waiver` | **PASS**，waived=3024，elfs=10，missing=420（全部 `waived=True`） | 例：line 3523 node `n12_p01_c_p018` `convSplitHW.elf`/kernel `convSplitHW` 缺（`not_found`）；真实缺产物，仅基线 plan 摘要豁免 |
| 同上 | 默认（无豁免） | **FAIL** | `missing_unwaived=420`；`PLAN_ELF_UNRESOLVED` 等 |
| 复制 `copyKernel.elf` 并追加 1 字节（sha 变） | strict + `--allow-waiver` | **FAIL** | 仍报 `ISA_CTRL_UNCONFIRMED`/`ISA_SYNC_UNVERIFIED`（证明豁免按 SHA-256 精确，非按文件名/路径） |
| `b"\x7fELFjunk"` 截断 ELF | strict + `--allow-waiver` | **FAIL** | `ELF_TRUNCATED_HEADER`x1（硬危险不豁免） |
| 自造缺 ELF 的 plan（`node n0 nonexistent_elf_xyz.elf nonexistentKernel ...`） | strict + `--allow-waiver` | **FAIL** | `missing=1`（`not_found`,`waived=False`），`PLAN_ELF_UNRESOLVED`x1 |
| 全量 `artifacts/` 目录（328 目标：102 plan + 226 ELF） | strict + `--allow-waiver` | **PASS** | `unwaived_errors=0 unwaived_warnings=0 waived=179842 missing=41726 (unwaived=0)`；约 33.9s；缺失全部是既有基线 plan 的真实缺产物（`convSplitHW.elf` 等）且已豁免；无新增未豁免告警 |

全量扫描复现命令：`tools/mlvenv/bin/python tools/xmnpu_preflight.py artifacts --allow-waiver --summary`
（102 个既有 plan 的引用全部解析；缺失 41726 条引用与 `notes/xmnpu-guard.md` §6 记录一致，全部
`waived=True`；新 plan 若出现任何缺失引用则为未豁免 ERROR）。

单测：`tools/test_xmnpu_preflight.py`（14 tests，约 1.0s，全部 OK）覆盖：基线 plan/ELF 豁免与无豁免、
`--lax`/`--fail-on-warn`、缺 ELF 基线 plan 与未豁免缺失、篡改/截断 ELF 不被豁免、目录输入去重与
显式 ELF 标记、混合输入去重、`--json`/`--json-out`/`--summary` CLI 退出码、JSON 结构与 counts 一致性、
文本报告 code 摘要。复现：

```bash
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py -v
```

### 9.5 P1 新增内核 / 新 ELF 的静态验证流程

1. 生成后的 ELF（以及使用它的 plan）先在主机跑：
   ```bash
   tools/mlvenv/bin/python tools/xmnpu_preflight.py NEW_PLAN.xkg NEW_ELF.elf \
       --allow-waiver --json-out /tmp/preflight_new.json
   ```
   `--allow-waiver` 仅为了兼容计划里复用的既有基线 ELF；新 ELF 与新 plan 的 sha256 不在白名单，
   任何未豁免 ERROR 都会 FAIL。
2. 要求 **0 未豁免 ERROR**（`res.ok` 为 True；`res.errors == []`；`res.missing` 中无未豁免项）。
   若存在缺失 ELF，补齐真实路径或在 plan 用正确 token（新 plan 缺失不是可豁免项）。
3. 若新 ELF 因已知策略边界产生 policy finding（如 `ISA_CTRL_UNCONFIRMED` 的 `d54/02`/非确认控制流、
   `ISA_SYNC_UNVERIFIED`、`ISA_VMEM_UNVERIFIED` 等）：优先改汇编/内核消除；确实 unavoidable 时，
   记录**完整 sha256 + preflight JSON 摘录 + 逐条 finding 的语义依据**，按精确 SHA-256 把它加入
   `tools/xmnpu_guard.py` 的 `BASELINE_ELF_SHA256`（以及 notes 依据），**禁止通配/按名字/整目录豁免**；
   若属 hard hazard 则不可豁免，必须修内核或拒绝上机。
4. 复用既有 ELF 的新 plan：若 ELF 在基线白名单，允许 `--allow-waiver` 后通过；若计划中有新 ELF，
   必须按第 2 步单独确认。
5. e2e/compile 集成：把 `preflight(...).ok` 作为推送/上机前的硬门；失败时不 push、不占设备锁、不执行
   runner，并把 `to_dict(include_findings=False)` 写入报告 JSON（见 9.6）。

### 9.6 `xmnpu_compile` / e2e 集成检查与建议（未修改他人文件）

- `tools/xmnpu_compile.py`：`compile_model()` line 110；`plan.xkg` 写入 line 223；`compile_report.json`
  写入 line 371-372（`--report` 在 line 364）。**建议（需 kc-ir 协调）**：在写完 `plan.xkg` 之后、
  写 `compile_report.json` 之前调用
  `from xmnpu_preflight import preflight`，对 `[result.plan_path, *referenced_elf_paths]`（或 plan 所在
  ELF 目录）执行 `preflight(..., strict=True, allow_waiver=True)`；把
  `res.to_dict(include_findings=False)` 写入 `result.report["preflight"]`；若 `not res.ok`，写入错误报告
  并抛出编译错误/退出码非 0（不要在报告里只写 warning 而仍交付 plan）。`allow_waiver=True` 是为了
  兼容复用的既有基线 ELF；新 ELF/新 plan 仍受严格检查。
- e2e 脚本（`tools/xmnpu_fsr402_exact_e2e.py`: `verify_device` line 358、`plan_path` line 370、push ELF/plan
  line 361-404、runner line 395；`tools/xmnpu_fsr402_ct2d_e2e.py`: `push_elfs` line 514、写 plan
  line 548、push plan line 557、runner line 565；`xmnpu_fsr402_p0_e2e.py`: push line 395-400、runner
  line 413；`xmnpu_fsr402_p36_e2e.py`: 写 plan line 416、push line 422、runner line 432；
  `xmnpu_fsr402_body_e2e.py`: push_elfs line 1293、写 plan line 1376、push line 1389、runner line 1397）：
  **建议**在 `push_base_elfs()`/`push_elfs()` 与 push plan 之前、获取设备锁之前调用
  `preflight([plan_path, elf_dir], strict=True, allow_waiver=True)`；失败立即打印 `res.text()` 并返回
  非 0，不 push、不执行真机。新 e2e harness（kc-model `tools/xmnpu_e2e_model.py`）直接按 9.2 API 调用并
  把 JSON 写入 `models/reports/m1_<model>.json`。
- 本次没有修改 `xmnpu_compile.py`、任何 e2e 脚本、`xmnpu_graph_compiler.py` 或现有产物（写范围外），
  以上为集成建议，供 kc-ir/kc-model 落地；若需要我可协助最小 hunk。

### 9.7 P1 新增产物校验状态

- 截至本记录写入（2026-12-21 13:21），`tools/` 尚无 kc-asm/kc-elem/kc-conv 的新 ELF/plan 产物；
  `artifacts/` 最新仍为 13:02-13:03 的既有基线文件（已核对：`artifacts/xmnpu/fp8/fp8_quant.elf`、
  `kernels/dense_cvt.elf`、`quantraw/plan_64x40.xkg` 的 sha256 均在 guard 基线白名单）。
  已向 kc-model、kc-elem 发出 API/用法；kc-asm/kc-conv 新 ELF 就绪后按 9.5 流程跑 preflight 并把
  结果/豁免依据追加到本文件。当前结论：**既有基线通过验证；P1 新内核待产物齐备后校验**。

#### 9.7.1 更新（2026-12-21 13:42）：kc-elem layout 25 plans 已由本代理独立复验

- 复现命令：
  ```
  tools/mlvenv/bin/python tools/xmnpu_preflight.py /tmp/xmnpu_layout_ops/*/plan.xkg \
      artifacts/xmnpu/tile/elfs/demo_add_{f16,f32,u8}_copy.elf \
      artifacts/mac-analysis/kernels/elf30_gatherFloat.elf --allow-waiver --summary
  ```
- `allow_waiver=True`：`PASS`，`targets=29 (plans=25 elfs=4) unwaived_errors=0 unwaived_warnings=0
  waived=1339 missing=0`，无 `PLAN_ELF_AMBIGUOUS`/`PLAN_KERNEL_MISSING`；25 个 plan 复用的 4 个 ELF
  （`demo_add_f16_copy.elf` 等）均在 guard `BASELINE_ELF_SHA256`。与 kc-elem 报告一致。
- `allow_waiver=False`：`FAIL`，`unwaived_errors=18`，错误代码全部是复用基线 ELF 的既有 policy
  finding（`ISA_CTRL_UNCONFIRMED x64`、`ISA_CTRL_UNVERIFIED x28`、`ISA_SYNC_UNVERIFIED x278`），
  不是新 plan 语义/结构缺口；这是既有基线 ELF 在设计上必须靠 pinned SHA 白名单豁免的体现（§3.1、
  §5.2）。**验收口径建议（需 lead 确认）**：P1 plan 以 `allow_waiver=True` 下 0 未豁免 ERROR/
  未豁免 missing 为准，并同时保留 `allow_waiver=False` 输出用于确认所有未豁免项均归属基线 ELF；
  若新 ELF/新 plan 自身出现未豁免 ERROR（或新 plan 语义错误），则 FAIL 不交付。
- kc-model `tools/xmnpu_e2e_model.py` 已按 §9.2 接入（`run_guard_preflight`，`allow_waiver=True`，
  在 push/上机前，失败写 blocker）；实跑 `/tmp/e2e_add_a7n37knq/reports/m1_tiny_add.json` 与
  `/tmp/e2e_probe_mf1znjp7/reports/m1_tiny_conv.json` 的 guard 段 `ok=true`、`errors=0`。
- kc-asm 池化已确认复用 7 个基线 ELF（`demo_add_f16_{add,max}.elf`、`demo_add_f32_{add,max}.elf`、
  `dense_cvt.elf`、`asm_param.elf`、`elf30_gatherFloat.elf`，SHA-256 均在 `BASELINE_ELF_SHA256`），
  并已提醒 plan 的 `elf`/`kernel` 必须用真实文件名/ELF 符号（`DemoAddKernel`/`scaleF32U64Kernel`/
  `gatherHalfTmaSt` 等）。其 plan 产出后按同样的两条命令复验并追加结果。
- kc-ir `xmnpu_lowering.py` 已落盘，`mnist` 首份 P1 plan 及 compile 集成 hunk 待其产出；到达后
  追加 9.7.2 结果。

#### 9.7.2 更新（2026-12-21 14:00）：kc-elem 30 plans 与 5 个 m1 模型计划复验

- kc-elem 最新 30 个 layout plan（`/tmp/xmnpu_layout_ops/*/plan.xkg`，新增 5 个大用例）本代理独立复验：
  `tools/mlvenv/bin/python tools/xmnpu_preflight.py /tmp/xmnpu_layout_ops/*/plan.xkg \
  artifacts/xmnpu/tile/elfs/demo_add_{f16,f32,u8}_copy.elf \
  artifacts/mac-analysis/kernels/elf30_gatherFloat.elf --allow-waiver --summary`
  → `PASS targets=34 (plans=30 elfs=4) unwaived_errors=0 unwaived_warnings=0 waived=1535 missing=0`
  （4 个复用 ELF 均 pinned；`layout_*` 高层节点展开为 copy2d/gather，gather 索引用显式 `hex:`
  buffer `__lo_idx_<md5>`，copy2d 带 `out_bytes`）。实现/GC 集成见 `notes/xmnpu-layout-ops.md`。
  `allow_waiver=False` 仅剩上述 4 个基线 ELF 的既有 policy findings（见 §9.7.1 口径）。
- kc-model 的 5 个 m1 模型 plan（`/tmp/m1_probe/{mnist,super_resolution,resnet18_v2,squeezenet11,
  mobilenetv2}/plan.xkg`）全部被**同一真实风险**拦截：`PLAN_TMA_ZERO_DIM`（10/12/72/74/180 处，
  均在 `demo_add_f16_copy.elf` 的 copy2d 节点）；定性见 §9.9，不豁免、未上真机。
- kc-asm 池化 5 个 plan（`/tmp/xmnpu_pool_test/{mnist_max2,mnist_max3,mobilenet_gap,resnet_max3s2p1,
  squeeze_avg13}/plan.xkg`）本代理独立复验：
  `tools/mlvenv/bin/python tools/xmnpu_preflight.py /tmp/xmnpu_pool_test/*/plan.xkg \
  artifacts/xmnpu/kernels/asm_param.elf artifacts/xmnpu/tile/elfs/demo_add_f16_max.elf \
  artifacts/xmnpu/tile/elfs/demo_add_f32_add.elf artifacts/xmnpu/kernels/dense_cvt.elf \
  artifacts/mac-analysis/kernels/elf30_gatherFloat.elf --allow-waiver --summary`
  → `PASS targets=10 (plans=5 elfs=5) unwaived_errors=0 unwaived_warnings=0 waived=1187 missing=0`
  （5 个 ELF 均 pinned）。无豁免 → FAIL 仅 `ISA_SYNC_UNVERIFIED 368`、`ISA_CTRL_UNCONFIRMED 64`、
  `ISA_CTRL_UNVERIFIED 48`（elf30_gatherFloat.elf 等基线 ELF 的既有 policy findings，无新 plan 错误）。
- kc-ir 已于 14:01 修改 `xmnpu_lowering.py` 去掉 `src_row=0`（完整 hex buffer 物化），14:03–14:04
  重生成 5 个模型 plan（`/tmp/xmnpu_m1_e2e/*/plan.xkg`，另有 `/tmp/p1_local/*/plan.xkg` 同尺寸）：
  - `preflight /tmp/xmnpu_m1_e2e/*/plan.xkg --allow-waiver --summary` →
    `PASS targets=5 (plans=5 elfs=10) unwaived_errors=0 unwaived_warnings=0 waived=1322 missing=0`；
    各 plan `errors=0 warnings=0(u=0)`，`elf_refs` 45/2554/1519/1534/5612；零 TMA 参数 0 处；
    kc-model e2e 的 `preflight.json` 5 个均 `ok:true, errors:0, warnings:0`（mnist waived=410、
    super_resolution 432、squeezenet11 586、resnet18_v2 608、mobilenetv2 608）。
  - `preflight /tmp/xmnpu_m1_e2e/*/plan.xkg --summary`（无豁免）→ FAIL，但 `error_codes` 仅
    `ISA_SYNC_UNVERIFIED 482`、`ISA_CTRL_UNCONFIRMED 82`、`ISA_CTRL_UNVERIFIED 66`，全部归属 10 个
    pinned 基线 ELF（elf30_gatherFloat、conv_16x16_c16_oc16_3x3_f16、dense_cvt、demo_add_*）；
    `missing=0`、无 `PLAN_TMA_ZERO_DIM`、无其它 plan 错误。修复验证通过，可解除“不上真机”的 guard 阻塞
    （mobilenetv2 仍有局部 `E_LOCAL_MISMATCH`，属 kc-model/kc-ir 精度/模型问题，不在 guard 范围）。

#### 9.7.3 更新（2026-12-21 14:27–14:30）：kc-ir `/tmp/p1_local` 5 plan 两条口径独立复验

- 输入：kc-ir 指定的 `/tmp/p1_local/{mnist,super_resolution,resnet18_v2,squeezenet11,mobilenetv2}/plan.xkg`
  （文件系统 mtime 均为 14:03；sha256 前 16 位分别为 mnist `a49157b746d5faf7`、
  super_resolution `dd77970975ea6959`、resnet18_v2 `14ff63d429fea132`、squeezenet11
  `58e5fe07ea70573f`、mobilenetv2 `c8749441830ec598`；若 kc-ir 14:25 另有重写请确认落盘路径，
  本条记录的是上述实际文件）。
- 口径 1（`--allow-waiver`）：
  ```
  tools/mlvenv/bin/python tools/xmnpu_preflight.py /tmp/p1_local/*/plan.xkg --allow-waiver --summary
  ```
  → `PASS (strict=True, allow_waiver=True)`：
  `targets=5 (plans=5 elfs=10) unwaived_errors=0 unwaived_warnings=0 waived=1322 missing=0`。
  各 plan：mnist waived=205 / super_resolution 216 / squeezenet11 293 / resnet18_v2 304 /
  mobilenetv2 304（合计 1322），`errors=0 warnings=0(u=0)`，`elf_refs` 45/5612/1534/1519/2554，
  `missing=0`；10 个被引用 ELF 全部命中 pinned 基线 `BASELINE_ELF_SHA256`。
- 口径 2（无豁免）：
  ```
  tools/mlvenv/bin/python tools/xmnpu_preflight.py /tmp/p1_local/*/plan.xkg --summary
  ```
  → `FAIL (strict=True, allow_waiver=False)`，`targets=5 (plans=5 elfs=10) unwaived_errors=40
  (dedup findings) unwaived_warnings=0 waived=0 missing=0`；`Unwaived ERROR codes:
  ISA_CTRL_UNCONFIRMED x82, ISA_CTRL_UNVERIFIED x66, ISA_SYNC_UNVERIFIED x482`，全部为 9 个 pinned
  基线 ELF 的既有 policy finding（`asm_param.elf` errors=0），无 `PLAN_TMA_ZERO_DIM`、无 plan 语法/
  TMA/结构错误、无 missing。
- Python API 交叉核对：`guard.validate_plan(p, strict=True, waiver=True,
  elf_aliases=guard.KNOWN_ELF_ALIASES)` 对 5 plan 全部 `ok=True, errors=0, warnings=0`，waived 同上；
  `waiver=False` 仅返回三类 ISA policy code。注意 `validate_plan` 默认 `elf_aliases=None` 不启用
  `convSplitHW.elf`/`asm_param.elf` 等别名，须显式传 `KNOWN_ELF_ALIASES`（preflight 已默认传入）。
- 零广播 TMA 独立统计（直接解析 plan 文本）：5 plan 的 `arg=tma:` 总数 74/15162/3611/4124/7148；
  `P1[:2]+P2[:2]+P3[:2]` 含 0 的描述符 = **0**；`copy2d` 中 `P1[0]==0`（`src_row=0`）= **0**。
  mnist plan 已无 copy2d 常量广播节点，`z0_25088`/`z0_6272` 为显式 `zero` buffer，权重/bias/索引为
  完整 `in` + `hex:` 物化，符合 §9.9 修复要求。结论：**静态门禁通过（两条口径均符合预期）**。
  遗留（非 guard 范围，见 §9.10）：e2e staging 必须用 `--in-file` 加载这些 `hex:`→`in` 常量/索引
  buffer 后真机才可能正确；否则 runner 以 pattern 填充触发 `StreamSync=14`。

### 9.8 精确 ELF 别名 `convSplitHW.elf`（2026-12-21 13:50 补充）

- 背景：`tools/xmnpu_preflight.py`/`xmnpu_guard.py` 的 `PLAN_ELF_UNRESOLVED` 对
  `/tmp/xmnpu_conv_graph/*/plan.xkg`（12 个 plan）、`artifacts/xmnpu/fsr402_p36e2e/plan_64x40_p3.xkg`、
  kc-elem/kc-ir 新 plan 报缺 `convSplitHW.elf`。该名是**设备脚本 push 别名**，不是缺产物：
  `tools/xmnpu_e2e_model.py:739-743` 的 `_static_elf_candidates`、`tools/test_xmnpu_conv_graph.py:187`、
  `tools/test_xmnpu_fsr402_body.py:62` 均把 `convSplitHW.elf` 映射到
  `artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf`（与
  `artifacts/mac-analysis/kernels/elf18_convSplitHW.elf` 同 SHA-256
  `1c11d990910eac79e1b238e7aef3fb4d125feeeb8cb9bcee6782200fafe3a5e8`，kernel 符号 `convSplitHW`，
  已在 `BASELINE_ELF_SHA256`）。
- 实现（向后兼容）：
  - `tools/xmnpu_guard.py`：`KNOWN_ELF_ALIASES = {"convSplitHW.elf": "artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf"}`
    （line ~461）；`_resolve_elf_for_node(..., elf_aliases=None)` 在直接相对/搜索路径找不到时按别名候选解析，
    别名候选同样做 SHA-256 校验与 pinned 豁免判定；`validate_plan(path, ..., extra_waivers=None, elf_aliases=None)`
    透传（默认 `None` 保持旧行为，显式传 dict 才启用）。
  - `tools/xmnpu_preflight.py`：`PINNED_ELF_ALIASES`（line 83，来自 `guard.KNOWN_ELF_ALIASES`）、
    `_resolve_ref(..., elf_aliases=None)`、`preflight(..., elf_aliases=None)`；默认 `None` 启用 pinned 别名，
    传 `{}` 可关闭用于对比测试；解析成功的 alias ELF 报告 `alias:true, alias_of:<basename>`；
    仍必须命中 `BASELINE_ELF_SHA256` 才能获得 policy 豁免（别名不绕过 pinned 校验）。
- 验证：
  - 12 个 conv plan：`allow_waiver=True` → `PASS targets=12 (plans=12 elfs=2) waived=383 missing=0`；
    `allow_waiver=False` → FAIL 仅基线 ELF 的 `ISA_SYNC_UNVERIFIED 60`、`ISA_CTRL_UNCONFIRMED 18`、
    `ISA_CTRL_UNVERIFIED 6`（无 `PLAN_ELF_UNRESOLVED`）。
  - `p36` plan：missing 6→2（仅 `elem_4054c048.elf` ×2，夹具本就用于缺 ELF 豁免测试）；
    基线 102 plan missing 420→0。
  - `tools/test_xmnpu_guard.py` 40/40 PASS（新增 `test_known_elf_alias_resolves_convSplitHW`）；
    `tools/test_xmnpu_preflight.py` 16/16 OK（新增 alias 启用/关闭两例，p36 断言更新为 missing=2）。

### 9.9 `PLAN_TMA_ZERO_DIM` 定性（2026-12-21 13:58）：真实未验证 TMA，拒绝豁免

- 触发：kc-model 5 个 m1 模型 plan 的 `preflight.json` 全部 `ok:false`、唯一 ERROR 为
  `PLAN_TMA_ZERO_DIM`：mnist 10、super_resolution 12、resnet18_v2 72、squeezenet11 74、
  mobilenetv2 180 处（`errors` 聚合 1 类）。例 mnist line 66：
  `node n1_copy2d demo_add_f16_copy.elf DemoAddKernel arg=tma:c_2bb1f1b6:2:0:0,784,1:0,784,1,1:16,1,1,1`
  → `P1=[0,784,1] P2=[0,784,1,1] P3=[16,1,1,1]`（按 `notes/xmnpu-guard.md`/runner 7 字段解析：
  TMA 第 1/2 维是 W（几何/行 stride），第 3/4/5 维是 R/W/R 等，P3[1] 须为 1）。
- **结论：不是“零维占位”，是 stride0 广播 TMA 描述符，无已验证安全语义；守卫保持 ERROR，不放行、
  不按 copy2d 特例豁免，要求 kc-ir 修改 lowering 消除 `src_row=0`。5 模型在修复并通过 0 未豁免 ERROR
  之前禁止上真机。**
- 证据：
  1. 基线全量 artifacts 中 569826 条 `arg=tma:`（7 字段）里 P1/P2/P3 前两维出现 0 的次数 = **0**；
     P3[1] 恒为 1（`tools/xmnpu_guard.py` 既有检查）。零值描述符在既有真机验证包络之外。
  2. `tools/xmnpu_graph_compiler.py:644` 把 `copy2d` 的 `src_row` 编码进 `tma_s`：
     `"%d,%d,1:%d,%d,1,1:%d,1,1,1" % (src_row, rows, src_row, rows, seg_len)`，即
     `P1[0]=P2[0]=src_row`；GC 仅校验 `>=0`、`interpret` 按行拷贝允许 `src_row=0` 广播，但设备验证
     从未覆盖 `src_row=0`。
  3. `notes/xmnpu-multiblock.md:55-121` 实测 P1/P2/P3 各维：P1[0]=256 时仅 row0 正确（其余行 0），
     P2[0]=256 时各行前半对/后半错，P3[0]=256 半行、1024 垃圾——字段就是几何/行距，0 未测试。
  4. `notes/xmnpu-exact-conv.md:73,151` 明写 broadcast 模式 `P1[0]=0`（试探 row pitch=0）
     **“未真机验证，仅 1 block 语义正确”**、**“未真机单独验证”**；`tools/xmnpu_exactconv_ops.py:38`
     同样标注“P1={0,n_blocks,1}（pitch=0 广播；未真机验证）”。
  5. kc-ir 确认（m01331）：`tools/xmnpu_lowering.py:347-377` 的 `_copy2d/_materialize_scalar/
     _materialize_vec_rows` 对常量广播用 `src_row=0`（line 364/375），`:776-790` `_bias_broadcast`
     与 `_full_from_const_array`（line 386/396/416）亦然；故 mnist/super_res/resnet/squeezenet/
     mobilenet 的零 TMA 参数全部位于 `demo_add_f16_copy.elf` 的 copy2d 节点（含 `_1/_2` 分段），
     其它 conv/gather/tile/pool 节点的 TMA 均非零。
- 规则位置：`tools/xmnpu_guard.py:2043-2048`：
  `zeros = [v for v in p1[:2] + p2[:2] + p3[:2] if v == 0]` 非空 →
  `("PLAN_TMA_ZERO_DIM", ...)` hard ERROR（policy waiver 不覆盖；plan 自身错误不因 alias/pinned 豁免）。
- 修复要求（已发 kc-ir/kc-model/lead）：lowering 将常量标量/向量广播物化为显式完整 buffer（`hex:`，
  按 `n_el` 或 `rows*Cp` 展开），再用已验证 `tile_*` 或 `copy2d`（`src_row=copy` 非零）计算；
  若后续确有性能需要硬件 stride0 广播，须单独立项做受控真机小用例（持锁/超时/单次）验证后再改
  守卫规则。修复后复验两条命令：
  ```
  tools/mlvenv/bin/python tools/xmnpu_preflight.py <plans...> <elfs...> --allow-waiver --summary
  tools/mlvenv/bin/python tools/xmnpu_preflight.py <plans...> <elfs...> --summary
  ```
  前者须 0 未豁免 ERROR/missing；后者 FAIL 项只允许是 pinned 基线 ELF 的
  `ISA_CTRL_UNVERIFIED/ISA_CTRL_UNCONFIRMED/ISA_SYNC_UNVERIFIED`（已记入 notes/xmnpu-isa-gaps.md #8/#11）。
- 进展：14:01 kc-ir 已落盘 `tools/xmnpu_lowering.py` 修改（`_materialize_scalar` 零值用 zero-init/
  非零用完整 hex；`_materialize_vector_repeat`/`_full_from_const_array` 展开完整 f16 buffer，无
  `src_row=0`）；14:03–14:04 重生成 5 个 m1 plan 已复验：
  `PASS targets=5 (plans=5 elfs=10) unwaived_errors=0 unwaived_warnings=0 waived=1322 missing=0`，
  零 TMA 参数 0 处，无 `PLAN_TMA_ZERO_DIM`；无豁免模式仅 10 个 pinned 基线 ELF 的
  `ISA_SYNC_UNVERIFIED 482/ISA_CTRL_UNCONFIRMED 82/ISA_CTRL_UNVERIFIED 66`。**TMA 零维拦截闭环完成。**
- 修复后独立复验（2026-12-21 14:27–14:30，`/tmp/p1_local/*/plan.xkg` 5 个 plan，详见 §9.7.3）：
  - `--allow-waiver --summary` → `PASS targets=5 (plans=5 elfs=10) unwaived_errors=0
    unwaived_warnings=0 waived=1322 missing=0`；
  - 无豁免 `--summary` → `FAIL targets=5 (plans=5 elfs=10) unwaived_errors=40 ...`，ERROR codes 仅
    `ISA_CTRL_UNCONFIRMED x82 / ISA_CTRL_UNVERIFIED x66 / ISA_SYNC_UNVERIFIED x482`（全部 9 个 pinned
    基线 ELF 的既有 ISA policy；`asm_param.elf` 0 errors），无 `PLAN_TMA_ZERO_DIM`、无 missing；
  - plan 文本独立统计：`arg=tma:` 74/15162/3611/4124/7148，零维 TMA=0，copy2d `src_row=0`=0。
    结论：TMA 零维修复静态验证通过；真机前仍需 e2e staging 加载 11 个 `hex:` 常量/索引 buffer（§9.10）。

### 9.10 P1 mnist 首跑 FAILED 离线归因（2026-12-21 14:18，守卫边界记录）

- 现象：kc-model 14:09 首次 mnist 真机 smoke `rc=8 StreamSync=14 DeviceSync=14 (5485 ms)`，未超时、
  无重试；plan sha256 `fdb8c47b…`（45 节点/59 buffer），本地 `interpret` PASS，guard/preflight PASS
  （0 未豁免 ERROR）。`unbound_in_buffers` 在 `device/manifest.json` 中有 **11** 项。
- 根因（静态确定，e2e staging 缺陷，不在 guard/plan 语法）：
  1. `tools/xmnpu_graph_compiler.py:495-496,981` 把常量/索引 `hex:` buffer 只在 plan 文本中降级为
     `buf NAME SIZE in`；`interpret` 仍直接读 `hex:`（`:1009-1021`），故本地 PASS。
  2. 设备 runner `tools/npu/src/xmnpu_kgraph_run.cpp:255-305` 对 `buf … in` 的 `parse_init` = 1，
     分配时用 `fill_pattern`（`(i*37+11)&0xff`）填充；它不是“等待外部输入”，只有 `--in-file` 才覆盖
     （`:1290-1300`）。
  3. mnist `plan.xkg` 共 12 个 `in` buffer：契约输入 `in_Input3` + 11 个常量/索引
     （`bc_Plus30`, `bc_Plus112`, `bc_Plus214`, `v_Convolution28/110__w`, `v_Times212__w`,
     `pool3_idx0/1`, `pool7_idx0/1/2`）。`tools/xmnpu_e2e_model.py:1334-1396` 只把契约输入写
     bin/`--in-file`（`:1355`）；`:1386-1387` 算出 `unbound_in` 只写 manifest；`:1529/1586` 只推
     `staging["inputs"]`。因此 11 个 `in` buffer 在设备上全是 pattern 垃圾；池化索引 buffer 的原始
     hex 仅 4 B（`00/01/02…`，需补零到 4152/4112 B 的显式 gather 索引表），pattern 化为越界索引，
     gather TMA 读取非法地址 → 流同步失败/超时 `StreamSync=14`（5485 ms）；权重/bias 同样为垃圾。
  4. 对照：`tools/test_xmnpu_pool.py:202-212,250-257` 与 `tools/test_xmnpu_layout_ops.py:496-506,
     533-540` 的 `emit_in_files` 会加载**所有** `comp["bufs"]` 的 `hex:` 并逐个加 `--in-file`；
     同类池化/layout plan 真机全 PASS，显式索引表与 `--in-file` 语义已验证。
- 修复建议（kc-model 写范围 `tools/xmnpu_e2e_model.py`）：`stage_device_artifacts` 拿到 compiled
  `bufs`（或从 `compile_model` 结果传常量映射），为每个 `hex:` buffer 写补零到 `size` 的
  `device/consts/<name>.bin`、追加 `--in-file <name>:consts/<name>.bin`，并加入推送清单；
  对仍无法绑定的 `in` buffer 或 raw 长度 > size 直接 `E_UNBOUND_IN_BUFFER` 阻塞上机（fail-closed）。
  `plan.xkg` 本身不改；修复后需重新生成 staging 并走 local→preflight→（lead 放行）最小真机。
- 守卫边界：`validate_plan` 只看 plan 文本，无法知道运行期是否提供 `--in-file`，且 plan 语法正确；
  此缺陷应在 e2e staging（或未来 plan 级“所有 `in` buffer 必须有输入来源”元数据）兜底，不属于
  既有白名单/豁免放宽。设备侧 `StreamSync=14` 按既有笔记为可恢复流错误（`notes/xmnpu-isa-tile-smem.md:284-289`
  等自动恢复未重启），是否只读探活由 lead/kc-model 持锁决定，本文档不触设备。
- 复现命令（离线）：`grep -n '^buf .* in$' /tmp/xmnpu_m1_e2e/mnist/plan.xkg`；
  `tools/mlvenv/bin/python` 读 `device/manifest.json` 对照 `runner_args`（仅含 `in_Input3` 与输出）；
  `Graph.from_json(ir_v2.json)` → `lower_graph` → `compile_graph` 列出 11 个 hex buffer（与 unbound 列表一致）。
- 后续（14:30）：kc-model 已在 `tools/xmnpu_e2e_model.py` 落盘 staging 修复：
  `stage_device_artifacts(..., compiled=parts["compiled"])` 为每个非输入 `in` buffer 从 compiled
  `hex:` 写 `device/consts/<name>.bin`（raw 补零到 plan buffer size）并加入 `--in-file`/推送清单；
  缺少 `hex:` 源、raw 超过 size 或仍存在未绑定 `in` buffer 时 fail-closed 抛
  `E_UNBOUND_IN_BUFFER`（`stage` 前预检、不遗留半成品目录）；`run_device` 也校验 manifest/args
  涵盖全部 `in` buffer。14:33 本代理以新 staging 跑 `--models mnist --local-only`（work-root
  `/tmp/kc_guard_e2e_test`，未触设备）通过：`plan_sha256=3679660b4b7aeb11`，`guard ok=True
  errors=0 warnings=0 waived=410 missing=0`，`local_interpret_ms=4.372`；`device/consts/` 11 个
  `.bin`，`--in-file` 12 个（输入+常量），`manifest.unbound_in_buffers=[]`。真机最小复测仍需 lead 放行。

#### 9.7.4 更新（2026-12-21 14:45）：kc-asm `bcast_f16.elf` 静态复核并通过白名单

- kc-asm 新固定 ELF `artifacts/xmnpu/kernels/bcast_f16.elf`（3 个内核：`TileClipF16Kernel` /
  `TileAddBcastF16Kernel` / `TileMulBcastF16Kernel`）由 `tools/xmnpu_kernels_bcast.py` 从 stock
  `DemoAddKernel` 模板 + 已验证 `pre_prologue` 配方生成；按 §9.5 复核后仅 policy 类
  `ISA_CTRL_UNVERIFIED x6`（`d4c/06`）+ `ISA_SYNC_UNVERIFIED x27`，无 hard/结构/ABI/CFG 错误。
  以精确 SHA-256 加入 `REVIEWED_P1_ELF_SHA256`（→ `BASELINE_ELF_SHA256`）。
- 复验：`preflight bcast_f16.elf --allow-waiver --summary` → `PASS targets=1 (plans=0 elfs=1)
  unwaived_errors=0 unwaived_warnings=0 waived=33 missing=0`；无豁免 → `FAIL`，未豁免 ERROR 仅
  `ISA_CTRL_UNVERIFIED x6, ISA_SYNC_UNVERIFIED x27`（预期，硬项不豁免）。证据、模板/分支/槽位分析见 §9.11。
- 真机最小 probe 由 kc-asm 在 lead 放行后持锁+超时单次执行；本代理未触设备。若探针发现异常，立即
  回退该白名单条目并从 `REVIEWED_P1_ELF_SHA256` 删除。

### 9.11 `bcast_f16.elf` 静态复核证据（2026-12-21 14:45，P1 新增条目）

- **身份与可复现**：
  - 文件 `artifacts/xmnpu/kernels/bcast_f16.elf`，5328 B，md5 `083e34b2c54d69bcc4e456c80fb2f3ff`，
    sha256 `44155f20474f10bd70d00b3c5cf58bf16bfa35cccf1ac46ed43a9a83dab993fa`（与 kc-asm 报告一致）。
  - `tools/mlvenv/bin/python tools/xmnpu_kernels_bcast.py --selftest` → `OK (3 kernels, ELF 5328 B,
    md5 083e34b2…, sha256 44155f20…)`；`xmnpu_kernels_bcast.build_elf_bytes()` 与磁盘文件逐字节相等
    （源→ELF 可复现，无手工二进制差异）。
  - ELF 结构：3 个 kernel 各 `.k_text.*` 128 words（1024 B，128B 对齐），其余按 stock 布局；
    `.k_abi` = `make_abi(32,16,128,control=0x2630,mode=0x18)`，`.k_info` = `(0,0,7)`，
    `.k_arg` = `[0x300,0x302,0x304,0x206,0x207,0x208]`（与 stock DemoAdd 相同的 6 参数布局）；
    其中 slot0/2/4 为 u64 TMA 指针，slot6/7 为硬件预载的运行期 u32 标量（`TileClip` 用 lo/hi，
    `TileAdd/Mul` 用 scalar），slot8 仅为保持 stock 参数布局且内核不读取（硬件只预载 s0..s7，
    见 `notes/xmnpu-param-abi.md:15-24`）。
- **生成配方与既有真机验证锚点**：
  - 以 stock `DemoAddKernel`（`artifacts/mac-analysis/kernels/elf22_DemoAddKernel.elf`,
    sha256 `fdb457e0fc75d85d6914e2bc4c1115c1a6f72e1e3a08a214b638260217c6aa84`）为 112-word 模板：
    `tools/xmnpu_kernels_dense.py:56-58`（`BODY_START=55, BODY_END=68`），
    仅替换模板 word 55..67 为逐点循环体并在最前追加 `pre_prologue`（`kernel_words`：
    `pre + stock[:55] + body + stock[68:] + NOP 至 128 words`）。
  - `pre_prologue`：`movi_v(15,0); sync; 602/14 mode=0 reg=v13 srcA=slot6 srcB=15; sync`
    （`TileClip` 另加 `602/14 reg=v14 srcA=slot7 srcB=15; sync`），与已验证的参数量化 prologue
    配方一致（`notes/xmnpu-param-abi.md:17,49,65-67`；`notes/xmnpu-asm.md:104-107,241`）。
  - 循环体仅使用既有验证配方：`test/load`（`a00/50` TMA load f16 → `758/02` f32）、`602/33` ramp、
    `a20/50` TMA store、`602/14`/`744/0c`（f16→f32/f32→f16 RNE）、f32 ALU `602/03/02/01/00`
    （MAX/MIN/ADD/MUL，真机表见 `notes/xmnpu-param-abi.md:51-67`、`notes/xmnpu-asm.md:238-241`）、
    `SYNC_TMA`/`SYNC7`/`SYNC3`。模板 stock `DemoAddKernel` 有真机验证（`notes/xmnpu-runner.md:80`、
    `notes/xmnpu-conv-feasibility.md:167` DemoAdd 512-lane 18/18 PASS；模板分支/循环结构见
    `notes/xmnpu-elem-kernels.md:15`、`notes/xmnpu-exact-conv.md:99`）。
- **guard 结果（修改前→修改后）**：
  - 修改前 `validate_elf(bcast, strict=True, waiver=True/False)` 均 FAIL：无豁免仅 2 类 grouped ERROR +
    1 INFO，`ISA_CTRL_UNVERIFIED x6`（`d4c/06` first `@0x1d0 TileAddBcastF16Kernel`）、
    `ISA_SYNC_UNVERIFIED x27`（first `@0xb8 TileAddBcastF16Kernel`）、`INFO CFG_SEMANTICS_ASSUMPTION x1`，
    `waived=0`（SHA 不在基线）。
  - 修改后（`REVIEWED_P1_ELF_SHA256` → `BASELINE_ELF_SHA256`，共 182）：
    `guard elf bcast_f16.elf --summary` → `PASS (strict=True errors=0 warnings=33 infos=1 waived=33)`，
    waiver 原因含 `reviewed P1 addition: artifacts/xmnpu/kernels/bcast_f16.elf (... notes/xmnpu-guard.md §9.11)`；
    `preflight bcast_f16.elf --allow-waiver --summary` → `PASS targets=1 (plans=0 elfs=1)
    unwaived_errors=0 unwaived_warnings=0 waived=33 missing=0`；无豁免 →
    `FAIL ... unwaived_errors=2 (ISA_CTRL_UNVERIFIED x6, ISA_SYNC_UNVERIFIED x27)`，无 hard 错误。
  - 每 kernel：`TileClipF16Kernel` 128 words，d4c/06 `@0x1e0,0x280`；`TileAddBcastF16Kernel`/
    `TileMulBcastF16Kernel` 128 words，d4c/06 `@0x1d0,0x260`；各 kernel 1 个 `d40/01` EXIT
    （`0x368` / `0x348` / `0x348`）。`ISA_SYNC_UNVERIFIED` 27 = 50 处 sync 中减去 23 处已验证
    `(0xd60,0x01,reg=0,low=0,b5l=1)`；其余 sync 形式（b4=0/b5l=3、b4=1/b5l=1,4,7、b4=2/b5l=1,3）
    全部命中基线语料既有模式。
- **语料覆盖与 CFG/分支核验**：
  - 遍历 `artifacts/`+`sdk/` 中命中 `BASELINE_ELF_SHA256` 的 268 个 ELF/3826 kernels（含重复副本）：
    unique op/b4 = 254、sync pattern = 52、ctrl pattern = 2072；新 ELF 的 op/b4、sync、ctrl 集合全部
    ⊆ 基线集合（差集为空：无新 ISA 编码家族/同步形式/控制流形式引入）。
  - 分支（PC 相对 `target=idx+sign_extend20(low)`）：
    stock 模板 `d44/02 idx12 low=0x26→idx50`、`idx72 low=0x18→idx96`；`d4c/06 idx54` 与 `idx68`。
    新 ELF 中上述分支随 `pre`/`body` 平移（`TileClip`：`d44/02 @0x090→idx56(0x1c0)`、
    `@0x2a0→idx108(0x360)`；`TileAdd/Mul`：`@0x080→idx54(0x1b0)`、`@0x280→idx104(0x340)`），
    均在 0..127 有效范围内且目标落在模板前缀/后缀；无自环、无越界、无 fall-off，EXIT 可达。
  - `d4c/06`（low=0）在 stock 模板中即存在（模板 idx54/68），语义仍未解码（`notes/xmnpu-isa-gaps.md`
    G-03）；guard 的 CFG 将其按 fallthrough 处理并报 policy `ISA_CTRL_UNVERIFIED`，本次不改变该
    语义假设。新 ELF 中所有 `d4c/06` 均为 stock 模板原 word 平移而来，无新增控制流形状；这是
    本次白名单的**残余语义风险**，真机最小 probe（kc-asm 持锁/超时/单次；输出仅先小规模）用于
    实证，失败即撤下白名单并回到模板分析。
- **豁免依据与回归测试**：
  - `tools/xmnpu_guard.py` 新增 `REVIEWED_P1_ELF_SHA256`（精确 SHA-256→证据，1 条）并并入
    `BASELINE_ELF_SHA256`；不按文件名/目录/通配；hard 错误不可豁免。`tools/test_xmnpu_guard.py`
    新增 `test_reviewed_p1_bcast_elf`（41 tests）：断言 SHA、严格+豁免 PASS/`errors=[]`/`waived=33`/
    仅 `ISA_CTRL_UNVERIFIED`+`ISA_SYNC_UNVERIFIED` 降级、无豁免 strict FAIL 且无 `CFG_*` hard 错误、
    waiver 原因含 `reviewed P1 addition`。修改后 `test_xmnpu_guard.py` 41/41 PASS；
    `test_xmnpu_preflight.py` 新增 `test_reviewed_p1_bcast_elf` 后 17/17 OK。
  - 备注（不在本次白名单范围）：14:55 快照 `guard scan --summary` 全量 `artifacts/` 为
    346 targets / 207 ERROR（较 14:44 的 197 ERROR 仍在增长，来自 P1 期间新增且尚未复核的
    ELF/plan，如 `artifacts/xmnpu/tileir/t_*.elf` 等，不在 P0 基线也不在本条）；本白名单只覆盖
    `bcast_f16.elf` 一个文件，其余新产物须各自按 §9.5 复核，不能借本条或通配放行。（更新：后续
    Tile IR 27 个 ELF 已逐个精确登记，见 §9.12；其余新产物仍须各自按 §9.5 复核。）

#### 9.11 更新（2026-12-21 15:18）：kc-asm 标量 pre_prologue 修复后替换 SHA

- **旧 sha 废弃**：`44155f20…`（14:45 登记）在 kc-asm 真机 scalar 探针中暴露：slot6 低 16 位非 0 时
  (`0.1`、`f16(0.1)`、`1/49`、`0x3f000001` 等) 输出全 0，而低 16 为 0 的标量正常（kc-asm m01908）。
  反汇编 stock `DemoAddKernel` prefix：word13/17 在 word18 `movi_s s6,8` 前消费 **s6**，stock 计划恒传
  slot6=0；`_presave` 之前只把 s6→v13/s7→v14，没有恢复 s6/s7=0，非 0 s6 破坏 prefix 的 TMA/流设置。
- **修复**：`tools/xmnpu_kernels_bcast.py::_presave` 在 v13/v14 转存后、模板开始前追加
  `movi_s(6,0); movi_s(7,0); sync`；新 `artifacts/xmnpu/kernels/bcast_f16.elf` =
  5328 B、md5 `0ef912215a7d5e31ace5acf5ec3a50e9`、sha256
  `5b6e4d8716639b80f82175ed87b7053b02f7722eed84237cf4ba732136d8fa7f`（`--selftest` OK、
  `build_elf_bytes()` 与磁盘逐字节相等；3 kernels × 128 words；ABI/info/arg 布局不变：
  `201000013026000018000000` / `(0,0,7)` / 6 槽）。kc-asm 报告 `--local-only` 14/14 PASS，真机 5/5
  待其回报；`notes/xmnpu-guard.md` 本记录不把“待测”当已测证据，真机结果由 kc-asm 写入任务笔记。
- **静态复核新 sha**：`guard elf bcast_f16.elf --summary` → `PASS (strict=True errors=0 warnings=33
  infos=1 waived=33)`；findings 仍仅 `ISA_CTRL_UNVERIFIED @0x1e8 (x6)`（stock `d4c/06` x2/kernel）、
  `ISA_SYNC_UNVERIFIED @0xd0 (x27)`（stock `d60/02 b5l=1` prefix）、`INFO CFG_SEMANTICS_ASSUMPTION`；
  无豁免 → FAIL `errors=33 (grouped 2)`、`ISA_CTRL_UNVERIFIED x6, ISA_SYNC_UNVERIFIED x27`，无 CFG/ABI hard。
  `preflight --allow-waiver --summary` → `PASS targets=1 (plans=0 elfs=1) unwaived_errors=0 waived=33`。
- **白名单更新**：`REVIEWED_P1_ELF_SHA256`/`BASELINE_ELF_SHA256` 中旧 sha 替换为新 sha（旧 sha 不在
  任何集合；`test_xmnpu_guard.py::test_reviewed_p1_bcast_elf` 断言旧 sha 不在 REVIEWED/BASELINE）。
  guard 42/42、preflight 17/17 PASS（15:21 重跑）。
- **最终真机确认（kc-asm m01907/m01997）**：`tools/test_xmnpu_bcast.py --verify` 本地 16/16 + 真机
  12/12 PASS（preflight 严格+豁免、持 `.devlock`、timeout、逐字节对拍；含修复相关的低 16 位非零标量
  clip/add/mul 用例，各 0.09–0.11s；日志 `/tmp/xmnpu_bcast_device_verify.log`；说明见
  `notes/xmnpu-bcast.md`）。`tools/xmnpu_kernels_bcast.py --write` 重建后 sha256 应与
  `5b6e4d87…` 一致（本代理核 `build_elf_bytes()` 与磁盘相等）；白名单与本条记录一致。

### 9.12 task-45 Tile IR v0 27 个 ELF 静态复核证据（2026-12-21 15:14–15:21，P1 新增条目）

- **来源与实测证据**：`tools/xmnpu_tileir.py` + `tools/test_xmnpu_tileir.py` 生成
  `artifacts/xmnpu/tileir/*.elf`；`notes/xmnpu-tileir.md` §5（行 131–153）记录 `--device`
  真机 **23/23 bit-exact PASS**（16 pointwise + 7 reduce，flock+timeout 12，无异常/重启）；
  §6（行 155–168）与 `artifacts/xmnpu/tileir/perf.json` 记录 `--perf` 真机对比：`perf_add_f16_1024`、
  `perf_add_f32_512`、`perf_add_f32_1024` 对 `demo_add` 及 `perf_reduce_sum_f32_2048` 均
  `tileir.ok=true`、`bitexact=true`（f16 add 112 words 0.82ms vs demo 0.91ms）。`manifest.json`
  27 项 `elf_sha256` 与磁盘逐项一致。
- **逐字节可复现**：本代理用当前 `xmnpu_tileir.compile_func(..., write=False)` 重算全部 27 个，
  sha256 均与磁盘文件相等：23 个 `build_cases()` 用例 + 4 个 perf 函数
  （`pointwise("perf_add_<dt>_<n>", add(ld a, ld b), width=512)` ×3：f16/1024、f32/512、f32/1024，
  各 112 words、W=512、R=2/1/2；`reduce_fn("perf_reduce_sum_f32_2048", "f32", "sum", 2048)` 171 words、
  W=512、R=4）。`compile_func` 写入文件名为 `<func.name>.elf` 且 module_name=`<name>.mida`，
  重跑或改名会改变 SHA，须重新登记（不自动继承）。
- **结构与静态 findings**：每个 ELF 1 kernel；prefix words 0..54 与 stock `elf22_DemoAddKernel.elf`
  逐 word 相同、suffix 为 stock[68:112] 44 words 随 body 平移重现、`body` 从 word55 起变长；尾部补
  NOP 至 16-word 对齐；ABI `201000013026000018000000`（`make_abi(32,16,128,0x2630,0x18)`）、
  INFO `(0,0,7)`、ARG 6 槽 `[0x300,0x302,0x304,0x206,0x207,0x208]`；相对分支随 body 平移且全部落在
  有效文本内。`validate_elf(strict=True, waiver=False)` 每文件只有 2 类 policy ERROR + 1 INFO
  `CFG_SEMANTICS_ASSUMPTION`，无 hard/CFG/ABI 错误：
  1. `ISA_CTRL_UNVERIFIED` ×2：stock 模板 `d4c/06`（未解码，`notes/xmnpu-isa-gaps.md` G-03）；
  2. `ISA_SYNC_UNVERIFIED` ×9/10/27：见下表。
- **sync 实况纠正**（kc-elem m01820 称“正文新增 sync 均为已验证形式”不准确）：`tools/xmnpu_guard.py:178`
  `VERIFIED_SYNC` 只放行 `(op=0xd60, b4=0x01, reg=0, low=0, b5l=1)`（即 `notes/xmnpu-asm.md:92,247,264`
  的 `sync()`）。27 个 tileir ELF 每个含 9/10/27 处 sync，**没有一处**是 `b4=1,b5l=1` 形式，全部被
  guard 报 `ISA_SYNC_UNVERIFIED`。逐 form 解码分桶（与 stock DemoAdd 模板的 9 处完全相同）：
  - 9 处档（stock 同形）：`(b4=2,b5l=1) x3`、`(b4=0,b5l=3) x1`、`(b4=2,b5l=3) x2`、`(b4=1,b5l=7) x2`、`(b4=1,b5l=4) x1`；
  - 10 处档（`t_abs_f32`、`t_lrelu_f32`）：9 处档 + `(b4=1,b5l=4) x1`（共 x2）；
  - 27 处档（7 个 reduce + `perf_reduce_sum_f32_2048`）：`(2,1) x3`、`(0,3) x1`、`(2,3) x2`、`(1,7) x11`、`(1,4) x10`。
  文档现状：`notes/xmnpu-isa-vmem-alu.md:28,184-189,298` 明确 `d60` 的 b4=0/1/2 与 b5l=3/4/7/15
  精确作用域/掩码语义**未决**，仅知 `copyKernel 0x90` 的 `d60/01 low=0 b5l=1` 必需；stock DemoAdd
  的 9 处 sync 在无豁免时同样被 guard 报 policy。故本次仅凭真机 23/23 + perf bit-exact 对这些特定
  ELF/plan/输入提供行为证据并逐 SHA 登记（不是把新形式加入 `VERIFIED_SYNC`），属残余语义风险
  （P2 待验 `notes/xmnpu-isa-gaps.md` sync 语义项）；若真机出现 StreamSync/DeviceSync≠0 或输出异常，
  立即回退本 § 对应 SHA 复核，不得推广/放行新改动。
- **白名单处理**：`REVIEWED_P1_ELF_SHA256` 为 27 个文件的**精确 SHA-256** 各存一条证据（含名称、
  evidence、sync/ctrl 计数、指向本 §9.12），自动并入 `BASELINE_ELF_SHA256`（181 + bcast 1 + 27 = 209）。
  **拒绝** kc-elem 提议的“与 stock 模板逐 word 相同的继承字自动豁免/继承豁免”通用规则：same-word 的
  安全性依赖上下文移位/绝对地址与前后指令状态（同会话中 bcast 标量 bug 正来自照搬 stock prefix 的
  s6 消费假设），通用继承会放行任意嵌入模板字节的新 ELF，违背 §3.1/§9.5 的精确 SHA + 逐件实测证据
  原则；因此仅登记逐文件 SHA，不做通配/模板继承。
- **验证记录（15:21）**：
  - `test_xmnpu_guard.py::test_reviewed_p1_tileir_elfs` 覆盖 27 文件（= 23 `t_*.elf` + 4 `perf_*.elf`）：
    每文件 SHA 在 REVIEWED 与 BASELINE、waiver 下 `ok=True`/`errors=[]`/`waiver_reason` 含
    `reviewed P1 addition`、`waived_count = sync + ctrl`、只有上述 2 类 ERROR + 1 INFO；无豁免 FAIL 且
    ERROR code 集合恰为 `{ISA_CTRL_UNVERIFIED, ISA_SYNC_UNVERIFIED}`、无 `CFG_*` hard 错误、`waived=0`。
    汇总断言 `(sync, ctrl, waived) = (389, 54, 443)`。全量 `test_xmnpu_guard.py` **42/42 PASS**；
    `test_xmnpu_preflight.py` **17/17 PASS**。
  - `tools/mlvenv/bin/python tools/xmnpu_preflight.py artifacts/xmnpu/tileir --allow-waiver --summary`
    → `PASS targets=27 (plans=0 elfs=27) unwaived_errors=0 unwaived_warnings=0 waived=443 missing=0`。
  - 单文件示例 `t_abs_f32.elf`：PASS `waived=12`（sync10 + ctrl2）；`perf_reduce_sum_f32_2048.elf`：
    PASS `waived=29`（sync27 + ctrl2）。

| 文件 | sha256 前 16 | 类别 | `ISA_SYNC_UNVERIFIED` 次数 | `ISA_CTRL_UNVERIFIED` 次数 |
|---|---|---|---:|---:|
| `t_abs_f32.elf` | `cb261fef4f765659…` | t | 10 | 2 |
| `t_add_f16_700.elf` | `2e747e790ff697dd…` | t | 9 | 2 |
| `t_add_f32_1000.elf` | `c0b386aa8d6ad25d…` | t | 9 | 2 |
| `t_add_f32_512.elf` | `bf2de6355701b544…` | t | 9 | 2 |
| `t_addc_f16.elf` | `03c2813c43175425…` | t | 9 | 2 |
| `t_addc_f32.elf` | `3c11c03af54e6eed…` | t | 9 | 2 |
| `t_axpy_f16.elf` | `2efd104005631d35…` | t | 9 | 2 |
| `t_clamp_f16.elf` | `5861ef57ca608a00…` | t | 9 | 2 |
| `t_clamp_f32.elf` | `333a4e82002184c2…` | t | 9 | 2 |
| `t_copyb_f32.elf` | `7b6ae00cfc6e2dd1…` | t | 9 | 2 |
| `t_lrelu_f32.elf` | `07b9eb25ac9b0929…` | t | 10 | 2 |
| `t_neg_f32.elf` | `8ffd317d53084879…` | t | 9 | 2 |
| `t_reduce_max_f16_1536.elf` | `4d4e4874299d1425…` | t | 27 | 2 |
| `t_reduce_max_f32_2048.elf` | `f3776b3996113fa7…` | t | 27 | 2 |
| `t_reduce_min_f32_512.elf` | `18a53d089352c6bc…` | t | 27 | 2 |
| `t_reduce_sum_f16_1024.elf` | `cd0fd4c4d390542c…` | t | 27 | 2 |
| `t_reduce_sum_f32_1024.elf` | `79ec512835a3267b…` | t | 27 | 2 |
| `t_reduce_sum_f32_1400.elf` | `b4a9742256a193fd…` | t | 27 | 2 |
| `t_reduce_sum_f32_512.elf` | `e4edee5aca16a7a3…` | t | 27 | 2 |
| `t_relu_f16.elf` | `5de45c7e78715cf5…` | t | 9 | 2 |
| `t_relu_f32.elf` | `9f84bed6db028a40…` | t | 9 | 2 |
| `t_sub_ab_f16.elf` | `6ec87edba55e2a31…` | t | 9 | 2 |
| `t_sub_mul_f32.elf` | `c7dc2830591808a4…` | t | 9 | 2 |
| `perf_add_f16_1024.elf` | `0d5e1b4ceac19742…` | perf | 9 | 2 |
| `perf_add_f32_1024.elf` | `d16e378aa138f0f6…` | perf | 9 | 2 |
| `perf_add_f32_512.elf` | `1b5ba1c7d407693c…` | perf | 9 | 2 |
| `perf_reduce_sum_f32_2048.elf` | `42f8f78a5e681293…` | perf | 27 | 2 |

- 备注：本表 SHA 前 16 仅作对照，完整 SHA 与逐条证据字符串在 `tools/xmnpu_guard.py`
  `REVIEWED_P1_ELF_SHA256`。范围外提示：`notes/xmnpu-tileir.md` 已记录真机结果与 perf，kc-elem
  如继续新增/重写 ELF 请按 §9.5 重新提交复核；不要覆盖本 § 已登记文件而不更新 SHA。

### 9.13 task-50：控制/同步形式分类、CFG 加固与主机侧约束 `host_constraints`（2026-12-21 16:15）

> 改动范围：`tools/xmnpu_guard.py`、`tools/test_xmnpu_guard.py`、本文件、
> `notes/xmnpu-isa-ctrl-sync.md`、`artifacts/xmnpu/isa_ctrl/corpus_ctrl_sync.json`。
> 纯主机；未触设备、未改任何 ELF/plan/图编译器。语料与逐项证据见
> `notes/xmnpu-isa-ctrl-sync.md`（task-50）。

#### 9.13.1 控制 / 同步分类器（取代旧 `VERIFIED_SYNC` 粗判）

- 位域解码：`op=bits[63:52], reg=bits[51:44], b5l=bits[43:40], b4=bits[39:32], low=bits[31:0]`；
  分支位移是 `sign_extend20(low[19:0])`，单位 8B，`target_index = instruction_index + imm`
  （**PC 相对当前指令**，非下一条 PC；无 delay slot；证据：57 条 `d4c/02` + 10 条 `d54/02` 后紧接
  EXIT、14 条 `d54/02` 为内核最后一个 raw word（index n-1）、235 条位于最后一个非 NOP 字
  （其后为填充 NOP）；见 `xmnpu-isa-ctrl-sync.md` §2）。
- `CTRL_FORM_SEMANTICS`（`classify_control_word`）：
  - `d44/02`: reg=0xf7, b5l=0xf, low[31:20]=0；条件分支；
  - `d4c/02`: reg∈{0xf6,0xf7,0xfa}, b5l=0xf；条件分支；
  - `d54/02`: reg=0, b5l=0xf；无条件分支（仍保留 `ISA_CTRL_UNCONFIRMED` policy，G-01）；
  - `d44/04`: reg=0x64, b5l=0；非分支控制标记；需要观测邻域（前后各
    `d60/01 b5l=15 low=0` + `d60/02 b5l=3 low=0` 对称出现，266/266 语料一致）；
  - `d4c/06`: **精确 word `0xd4c00f0600000000`**；非分支标记；需要前一条为
    `d60/01 b5l=7 low=0`（`0xd600070100000000`，4740 次）或 `d60/02 b5l=3 low=0`
    （`0xd600030200000000`，3641 次）；CFG 中保守按 fallthrough。
  - 字段形状不符或邻域不符 → policy `ISA_CTRL_FORM_UNEXPECTED`（新 ELF 复核；基线 SHA waiver 可降级）。
- `SYNC_VARIANT_TABLE`（`classify_sync_word`）收录 10 个 `(b4,b5l)` 观测组合与精确 `low` 集合
  （52 个字段模式；完整表与低 32 位取值/前后指令统计见 `artifacts/xmnpu/isa_ctrl/corpus_ctrl_sync.json`）。
  **只有** `(0xd60, b4=0x01, reg=0, low=0, b5l=0x01)` 是 verified（20,997 次）；
  其余观测组合（52,985 次）→ `ISA_SYNC_UNVERIFIED`（policy）；不在表内/字段越界 →
  `ISA_SYNC_UNKNOWN_VARIANT`（policy）。没有任何语料变体被自动升级为 verified；
  新 ELF 仍走 §9.5 精确 SHA + 真机证据流程。
- CFG 加固（`NONWAIVABLE_CODES`，hard）：**不可达代码中的分支也不得越界/自环/条件落出**：
  `CFG_BRANCH_OOB`、`CFG_SELF_LOOP`、`CFG_FALLOFF`（可达路径原有 hard 规则保留；
  `CFG_UNREACHABLE` 仍为 policy 报告未建模控制流）。

#### 9.13.2 `host_constraints(path)` 与 CLI `host`（无豁免、无设备）

```python
import sys; sys.path.insert(0, "tools")
import xmnpu_guard as G
H = G.host_constraints("artifacts/xmnpu/tile/elfs/demo_add_f16_add.elf")
assert H["ok"], H["violations"]                 # dict: tool/version/path/kind/ok/violations/warnings/text_layout/sha256
H2 = G.host_constraints("my.plan", elf_root="artifacts/xmnpu/kernels",
                        elf_aliases=G.KNOWN_ELF_ALIASES)
```

```bash
PY=tools/mlvenv/bin/python
$PY tools/xmnpu_guard.py host artifacts/xmnpu/tile/elfs --summary
$PY tools/xmnpu_guard.py host my.plan --elf-root DIR --json
$PY tools/xmnpu_guard.py host my.elf --summary        # rc=1 if any violation
```

规则（不读取设备状态，也不套用 `BASELINE` waiver；纯 static）：

- **ELF 文本运行布局**（`_host_elf_layout`，依据 `notes/xmnpu-loader.md`）：
  按节表顺序模拟运行偏移；`.k_text.*` 的起始运行偏移必须 128B 对齐（否则 hard
  `HOST_TEXT_RUN_ALIGN`，loader `Load` rc=8）；对齐后 size > `0x800000` → hard
  `HOST_TEXT_BLOCK_RANGE`（IB 文本块计数 16-bit packed 上限）；空文本 → hard
  `HOST_TEXT_EMPTY_KERNEL`；无任何 `.k_text.*` → hard `HOST_TEXT_NO_KERNEL`；
  `.k_text` 原始大小非 128 倍数 → WARN `HOST_TEXT_RAW_UNALIGNED`，`.text` 大小非 128 倍数
  → WARN `HOST_TEXT_COMMON_UNALIGNED`（可能使后续 kernel 偏移失配）。
- **Plan 维度**（`_host_plan_nodes` 只解析 `node` 行维度，不替代 `validate_plan` 的完整语义检查）：
  默认 `block=(128,1,1), dispatch=(1,1,1), grid=(1,1,1)`（与 plan 解析器一致）；
  block 任一维 >4095 → hard `HOST_BLOCK_DIM_RANGE`（IB word10 packed 12-bit 字段）；任一维 0/负 →
  hard `HOST_DIM_ZERO`；block product <32 → WARN `HOST_BLOCK_WARP_ZERO`（loader warps=0）；
  product&31 ≠0 → WARN `HOST_BLOCK_WARP_TRUNC`（warps=product>>5 截断）；
  product >0xffffffff → WARN `HOST_BLOCK_PRODUCT_WRAP`。
- **资源配额**：用节点 block product 的 warps 与解析到的内核 `.k_abi` 计算 `sreg*warps/vreg*warps`：
  >8192/2048 → hard `HOST_QUOTA_EXCEEDED`；超过 PU1 档 4096/1024 但未超通用档 →
  WARN `HOST_QUOTA_PU1`（真机 pu 模式未知，不硬失败）；`elf_resolved=False` 时不报配额，
  引用缺失仍由 `validate_plan` 处理。`ok = not violations`，不套用 policy waiver。

**验证（2026-12-21 16:15，主机）**：

- `$PY tools/test_xmnpu_guard.py` → **62/62 PASS**（新增 `TestControlSyncHost` 20 项：
  分类器矩阵、字段/邻域/不可达 CFG 负例、host ELF/plan/CLI、synthetic layout 等；
  测试里 `_copy_patch` 生成坏 ELF 均在 `/tmp` 自动清理）。
- `$PY tools/test_xmnpu_preflight.py` → **17/17 PASS**。
- `$PY tools/xmnpu_guard.py scan --summary` → `TOTAL: 356 targets, 0 ERROR, 107586 WARN, 180318 waived -> PASS`。
  新分类器/CFG 加固在仓库 254 个 ELF 文件（253 个可解析，3701 内核、1,003,616 文本 word）上无新增 hard 误报；
  所有控制/同步 policy 项落在既有基线 SHA 豁免或新分类的 policy 项内。
- `$PY tools/xmnpu_guard.py host artifacts --summary` → `HOST TOTAL: 356 targets, 2 violation(s), 1 warning(s) -> FAIL`
  （`rc=1`，**无豁免**）：2 个 violation 均来自已知无效基线 ELF
  （`mac-analysis/kernels/elf00_nokernel.elf` → `HOST_TEXT_NO_KERNEL`；
  `mac-analysis/kernels/xnumd_elf_rel.elf` → `ELF_SHDR_BOUNDS`）；1 个 warning 为既有已验证 probe
  `artifacts/xmnpu/fsr402_ct2d_probe/ct2d.plan` 节点 `n0_o` 的 `HOST_QUOTA_PU1`
  （sreg=32×128=4096≤4096，vreg=9×128=1152>1024；pu 模式相关，真机 probe 已验证）。
  356 个 target = 254 ELF + 102 plan；排除这 2 个已知无效 ELF 后其余 354 个 target 均通过
  （1 个 WARN 为上述 ct2d.plan）。

#### 9.13.3 已知假阳性 / 例外（补 §6）

1. `host` 命令对既有无效基线不套用 §3 waiver；`elf00_nokernel.elf`、`xnumd_elf_rel.elf` 被报
   violation 是预期（不能合法加载体），不是新回归。`validate_elf --waiver` 对它们仍按
   `KNOWN_INVALID_ELF_BASELINE` 放行（既有规则）。
2. `ct2d.plan` 的 `HOST_QUOTA_PU1` WARN 是已知例外（设备 pu 模式/既有 probe 已验证），
   说明 PU1 阈值 4096/1024 在真机语境下并非硬墙；只作上机前提示，不阻止。
3. `d44/04`、`d4c/06` 邻域与同步字段表来自语料观测（52 个 sync 字段模式），不是 ISA 架构保证；
   在 `notes/xmnpu-isa-ctrl-sync.md` §3.2 仍列为 G-03/G-04 待验项，不得据此生成新指令模式。
4. `_host_elf_layout` 只看 PROGBITS 节表顺序与大小，不校验节 flags/程序头/重定位；与 loader
   `Load` 一致的子集，不替代 loader 全量仿真。

### 9.14 task-48 Tile IR v1 15 个 ELF 静态复核证据（2026-12-21 17:05–17:07，P1 新增条目）

- **请求与来源**：kc-elem（task-48，m02849）提交 `artifacts/xmnpu/tileir/v1/` 15 个确定性
  `tile_<10hex>.elf` + `manifest.json`；由 `tools/test_xmnpu_tileir_ops.py --emit-elf DIR`
  （`tools/xmnpu_tileir_ops.py` / `xmnpu_tileir` v1）生成；覆盖 f32/f16/u8/i8 互转、2D stride、
  运行时参数槽、链式 2 节点（2-func ELF）。
- **本代理独立复核（主机，无设备）**：
  - 15 个文件 SHA-256、大小、manifest 的 `elfs[].sha256/bytes` 逐项与 kc-elem 列表一致：
    2472B×2（`tile_14688a7f55ad`、`tile_7936500ff93b`）、3928B×1（`tile_fa062fe6a714`，2 funcs）、
    其余 12 个 2344B；总 15 files。
  - 可复现：`tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --emit-elf /tmp/kc_tileir_v1_repro`
    重新生成 15 个 ELF，与仓库文件**逐字节相同**（15/15 names same, diffs=[]）；
    `tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --local-only` → **22/22 PASS**
    （14 正向 + 7 拒绝 + selftest；repo 未改动）。
  - 结构/静态：`xmnpu_guard.validate_elf(path, strict=True, waiver=False)` 对每个 ELF 仅报
    `ISA_CTRL_UNVERIFIED`（stock `d4c/06`，G-03；1 kernel 的 ELF x2，2-func `tile_fa062fe6a714` x4）
    + `ISA_SYNC_UNVERIFIED`（sync 配方，见下）+ 1 条 INFO `CFG_SEMANTICS_ASSUMPTION`；
    **无 hard/ELF/ABI/CFG ERROR**（无 `CFG_*`、无 `TEMPLATE_OVERUSE` 等）。15 文件合计
    `ISA_SYNC_UNVERIFIED=146`、`ISA_CTRL_UNVERIFIED=32`、`waived=178`。
    prefix/suffix 与 stock `elf22_DemoAddKernel.elf` 模板逐 word 对齐（随 body 平移；分支目标在文本内），
    ABI `201000013026000018000000`、INFO `(0,0,7)`、ARG 6 槽一致。
  - 逐文件 sync/ctrl 计数（本代理实测，waiver 下 `waived_count=sync+ctrl`）：
    | ELF | sync | ctrl | ELF | sync | ctrl |
    |---|---:|---:|---|---:|---:|
    | tile_14688a7f55ad | 9 | 2 | tile_acec0ae4f874 | 9 | 2 |
    | tile_7936500ff93b | 10 | 2 | tile_c90295371312 | 9 | 2 |
    | tile_2e57e5a550da | 9 | 2 | tile_8f1991ec21a9 | 9 | 2 |
    | tile_0ba0348558a9 | 9 | 2 | tile_71ad3f04349f | 9 | 2 |
    | tile_2601eaa342c4 | 9 | 2 | tile_fa062fe6a714 | 19 | 4 |
    | tile_1eb4d72ee8bf | 9 | 2 | tile_ad98922745e8 | 9 | 2 |
    | tile_c29d6f2ab92f | 8 | 2 | tile_983d5ced2eed | 9 | 2 |
    | tile_4b51c1b4cef1 | 10 | 2 | | | |
- **sync 归因纠正（重要）**：kc-elem 的说明称“v1 正文新增 sync 仅 `b5l=4`/`b5l=1` 且均已验证、
  guard findings 全部来自 stock prefix/suffix”——实测不准确：
  - `tools/xmnpu_guard.py` 的 `VERIFIED_SYNC` 仅 `(op=0xd60, b4=0x01, reg=0, low=0, b5l=1)`；
    15 个 v1 ELF 的 body 中新出现的 sync 按字段有 `(b4=1,b5l=1)`（已验证 canonical）、
    `(b4=1,b5l=4)`（TMA load/store 侧配方）、`(b4=1,b5l=7)`（SYNC7）、`(b4=2,b5l=3)`（SYNC3）。
    后三者不在 `VERIFIED_SYNC` 中，均被报 `ISA_SYNC_UNVERIFIED`；prefix/suffix 自身也含 stock 的
    未验证 sync 配方（`(2,1)x3`、`(0,3)x1`、`(2,3)x2`、`(1,7)x2`、`(1,4)x1` 等）。因此并非
    “正文新 sync 全已验证”或“findings 全部来自 prefix/suffix”：本白名单只依据**精确 SHA + 逐件实测
    证据**，不把新 sync 形式加入 `VERIFIED_SYNC`，也不允许模板继承豁免。
  - 这些 TMA 配方 sync（`b4=1,b5l=4/7`、`b4=2,b5l=3`）与 `notes/xmnpu-isa-vmem-alu.md`、
    `notes/xmnpu-isa-ctrl-sync.md` §2.3 一致的未决语义（G-04 / P2 sync 作用域）；bcast/dense/tileir v0
    的特定 ELF 此前已有设备 bit-exact 先例。残余风险：若真机出现 StreamSync/DeviceSync≠0 或输出
    异常，立即回退本 § 对应 SHA 并重新复核。
- **白名单处理**：15 个精确 SHA-256 已加入 `tools/xmnpu_guard.py` 的 `REVIEWED_P1_ELF_SHA256`（每项
  记录路径/大小/kernel 数/可复现证据/sync+ctrl 计数/指向本 §），自动并入 `BASELINE_ELF_SHA256`
  （181 + 1 bcast + 27 v0 + 15 v1 = **224**；`REVIEWED_P1_ELF_SHA256` = 1+27+15 = **43**）。
  仍禁止通配/按名/按目录；若 kc-elem 重新生成/改名/新增 tile ELF 导致 SHA 变化，自动失去豁免并须
  按 §9.5 重新提交复核。`notes/xmnpu-tileir-v1.md` 由 kc-elem 维护，其 §7 状态待其更新。
- **设备证据**：kc-elem（任务外消息）称 `test_xmnpu_tileir_ops.py --device-only` 真机 **15/15
  bit-exact PASS**（GC.compile_graph → plan + ELF push `/data/local/tmp/fsr4_npu/tileops/<case>`，
  flock + timeout 20；无异常/重启）；本代理未触设备，仅独立复现静态/字节结果并登记。
- **验证记录（17:07）**：
  - `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → **65/65 PASS**（新增
    `TestReviewedP1.test_reviewed_p1_tileir_v1_elfs`：15 文件 SHA 命中、waiver 下 ok/errors=[]、
    `waiver_reason` 含 `reviewed P1 addition`、`waived_count=sync+ctrl`、仅 2 类 policy + INFO；
    无 waiver 下 FAIL 且 ERROR code 恰为 `{ISA_CTRL_UNVERIFIED, ISA_SYNC_UNVERIFIED}`、无 `CFG_*`、
    `waived=0`；合计 `(sync,ctrl,waived)=(146,32,178)`）。
  - `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` → **17/17 PASS**。
  - `tools/mlvenv/bin/python tools/xmnpu_preflight.py artifacts/xmnpu/tileir/v1 --allow-waiver --summary`
    → `PASS targets=15 (plans=0 elfs=15) unwaived_errors=0 unwaived_warnings=0 waived=178 missing=0`。
  - 无豁免对照：`xmnpu_preflight.py artifacts/xmnpu/tileir/v1 --summary` → FAIL
    `unwaived_errors=32`（`ISA_CTRL_UNVERIFIED x32, ISA_SYNC_UNVERIFIED x146`）。

### 9.15 task-55 TileIR v1 pointwise 结构模板契约（opt-in，2026-12-21 19:55）

- **背景**：`artifacts/xmnpu/tileir/v1/` 的 TileIR v1 pointwise ELF 会随 body 变化产生新 SHA；若每个新
  ELF 都走 §9.14 的精确 SHA 白名单，生成式后端每出一组内核都要人工复核登记。本任务为这一类 ELF
  增加**结构契约** `tileir_pointwise_v1`，以 `--template-policy` **显式启用**（默认关闭），默认行为与
  当时既有 224 条 SHA 白名单完全不变（§9.16 新增 reduce 14 条后为 238 条）。
- **启用方式**（guard / preflight 同款）：
  - `xmnpu_guard.validate_elf(path, strict=True, waiver=False, template_policy=True)`
  - `xmnpu_guard.validate_template_elf(path, contract="tileir_pointwise_v1", ...)`
  - `xmnpu_guard.validate_template_words(words, "tileir_pointwise_v1", abi_raw=..., info_raw=..., arg_raw=...)`
  - `xmnpu_guard.validate_plan(path, ..., template_policy=True)` / `xmnpu_preflight.preflight(..., template_policy=True)`
  - CLI：`tools/mlvenv/bin/python tools/xmnpu_guard.py elf <file> --no-waiver --template-policy --summary`、
    `... template <file> --contract tileir_pointwise_v1 ...`；
    `tools/mlvenv/bin/python tools/xmnpu_preflight.py <plan> --elf-root artifacts/xmnpu/tileir/v1 --template-policy --summary`
- **结构契约检查内容**（逐 word，全部为硬规则）：
  - 仅识别 **1–2 kernel** 的 TileIR v1 pointwise ELF：`presave=0/7/9`，55-word stock 前缀
    `TILEIR_V1_PREFIX`、`words[ps+55:ps+57] == [movi_v(1,0), RAMP]`；body 稳定头 + `0xA00` load
    （b4∈{0,0x30,0x50}，低 20 位格式 `(b3<<24)|0x100000|(t<<12)` 及 b5l=0）、`0xA20` store（b4 与
    out dtype 一致）、`602/600/14` 向量 ALU 的 b4 集合与寄存器范围、`0x758` CVT、尾部
    `movi_v(11,0) → 602/14 epilogue → a20 → SYNC7+SYNC3`；padding 仅允许尾部 NOP（16-word 对齐）。
  - metadata（ABI/INFO/ARG）逐字段校验：ABI 6 字段为 v1 常量、INFO=(0,0,7)、ARG 6 槽
    `[0x0300,0x0302,0x0304,0x0206,0x0207,0x0208]`；损坏报 `TEMPLATE_META`。
  - 控制流：`d44/02`、`d4c/02` 的目标必须落在 `.k_text` 范围内且指向当前函数字边界；`d4c/06`
    仅允许 prefix/suffix stock 位置且前邻必须是对应 SYNC7/SYNC3；未知 opcode/b4 报 `TEMPLATE_OP`。
  - 同步：允许 stock prefix/suffix 同步配方 + v1 body 的 `(1,1) canonical`、`(1,4)`、`(1,7)`、
    `(2,3)`（含逐 load 后 BSYNC4）；为此 `tileir_pointwise_v1` 仅把基础 ELF 报告中这两类
    `ISA_SYNC_UNVERIFIED` / `ISA_CTRL_UNVERIFIED` finding 归因为模板上下文已知并降为
    `WARN (waived, waived_by="tileir_pointwise_v1")`。**不把新同步形式加入 `VERIFIED_SYNC`，
    也不改变 SHA 白名单。**
- **不误判 stock 模板**：DemoAdd/bcast/TileIR v1 共用同一 55-word 前缀和 44-word 后缀；
  识别依据 body 首两条 `movi_v(1,0)+RAMP`（DemoAdd 是 `movi_v(1,2)`、bcast 是 `movi_v(1,1)`）。
  显式 `contract="tileir_pointwise_v1"` 检查到非 v1 候选骨架时直接报 `TEMPLATE_SKELETON`。
- **豁免边界**：只有 `template_policy=True` 时才会触发结构模板路径；`strict=True, waiver=False`
  且不开启 policy 时，15 个 v1 ELF 仍因新 SHA 无白名单而 FAIL。结构检查失败（`TEMPLATE_*`）为
  **hard / 不可豁免**；默认 `waiver=True` 下旧 SHA 路径逐条断言不变（DemoAdd waived=11、bcast=33、
  counted_loop probe waived=0、tileir v1 waived=178）。
- **已知假阳性/边界**：仅覆盖 TileIR v1 pointwise 生成器当前语法（含 CVT、2D stride、参数槽、2-func
  链式）；未来 reduce/conv/tile pipeline 的 body 必须新增 contract 或走精确 SHA；结构通过**不**证明
  数值正确，也不解除 G-03（`d4c/06` 语义未定）与 G-04（sync 作用域未验证）；真机首测仍须最小规模、
  持锁与超时。旧前缀/后缀 stock sync 本身仍为未验证配方这是 §9.14 的已知约束。
- **验证（2026-12-21 19:52–19:53）**：
  - `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → **70/70 PASS**（新增 `TestTileirV1Policy`：
    15 个 v1 ELF 在 policy+no-waiver 下全 PASS、CLI/plan 开关、stock 不误判、6+ 负例结构变异拒绝、
    `validate_template_words` API）。
  - `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` → **19/19 PASS**（新增 `TestTileirPolicy`：
    policy 下 plan 无 waiver 通过、默认仍 FAIL 且错误码为 ISA_SYNC/ISA_CTRL、旧 `--allow-waiver` 路径通过）。
  - 负例（均 `no-waiver + template_policy=True` 被拒且有 `TEMPLATE_*`）：坏 head、SYNC4 改 NOP、
    未知 opcode、`d44/02` 目标越界、`d4c/06` 标记 low 变异、尾部非 NOP padding、`d4c/06` 前邻破坏、
    含 `0x744` 转换 ELF 去掉 CVT、损坏 `.k_abi.*`。
- **后续提醒（lead 2026-12-21 m04205）**：每次模板/结构放行都要记住“SHA 或结构合法 ≠ 数值正确”；
  **stock `convSplitHW` 在特定几何（f16 K3 pad1 C64 OC64 H16/28 W56）已被 kc-ir 单节点复现为静默
  错误**（见 `notes/xmnpu-conv-geometry.md`）。后续任何白名单/模板契约必须注明已知静默错几何及单节点
  证据；已排期把不安全 convSplitHW 几何判据接入 guard/lowering preflight（默认拒绝 + pad 到 16 倍数
  等规避建议），在该规则落地前，既有 convSplitHW 白名单**不得**被当作数值安全证明。

### 9.16 task-56 TileIR v1 `tile_reduce` 14 个 ELF 复核（2026-12-21 20:02，P1 新增条目）

- **请求与来源**：kc-elem（task-56，m04056）提交 `artifacts/xmnpu/tileir/reduce/` 14 个
  `tile_<hash>.elf` + `manifest.json`（`tools/test_xmnpu_tileir_reduce.py --emit-elf DIR` 确定性生成；
  覆盖 sum/mean/max/min、f16/f32 输入输出/累加、2D stride、行数 1、行内 512-lane 树形 fold、
  以及 `chain_pw_reduce` 双 kernel）。设备证据由 kc-elem 提供：修复后
  `test_xmnpu_tileir_reduce.py --device-only` 连跑 3 次均 **15/15 逐字节 PASS**；高频复测 **80/80 PASS**；
  本地 `--local-only` **15 例 + 9 拒例 PASS**。本代理**未触设备**，只做主机静态/字节复核。
- **真机根因/修复（应记录在案）**：修复前 fold 内 `a20`（写 C 窗口）只跟 `SYNC7` 就 `a00`（t=2 读
  C 窗口），偶发 RAW 可见性竞态（~25%，row1 读到上两级旧值；反推值 `-26.1256/-31.4823` 唯一匹配）。
  修复为 `a20` 后 **`SYNC7` + `SYNC3` 成对**（`d60/01 b5l=7` + `d60/02 b5l=3`），与 stock
  `elf21_DecodeGRQ.elf` 的 a20→SYNC7+SYNC3→a00 近邻一致；详见 kc-elem 的
  `notes/xmnpu-tileir-reduce.md` §3。**这类静默/偶发正确性问题再次说明 SHA 或静态合法不等于数值正确。**
- **本代理独立复核**：
  - 14 个文件 SHA-256、bytes 与 manifest 逐项一致；`--emit-elf /tmp/kc_guard_reduce_repro`
    重生成 14 个 ELF，与仓库文件逐字节相同（names_same=True, diffs=[]）。
  - `validate_elf(strict=True, waiver=False)`：每个 ELF 仅 2 类 policy finding
    `ISA_CTRL_UNVERIFIED`（stock `d4c/06`）+ `ISA_SYNC_UNVERIFIED`（stock/TMA/fold 配方），
    **无 hard/ELF/ABI/CFG 错误**；13 个单 kernel 为 `sync=36, ctrl=2`，`tile_54eac1a0e5f7.elf`
    双 kernel 为 `sync=45, ctrl=4`；合计 `(sync, ctrl, waived)=(513, 30, 543)`。
  - ABI/INFO/ARG 与 v1 pointwise 相同（`201000013026000018000000` / `(0,0,7)` / 6 槽
    `[0x0300,0x0302,0x0304,0x0206,0x0207,0x0208]`）；所有 ELF 的 kernel 名/函数数与 manifest 一致。
  - `xmnpu_preflight.py artifacts/xmnpu/tileir/reduce --summary` → FAIL（14 个 ELF 各 `errors=2`；
    聚合 `Unwaived ERROR codes: ISA_CTRL_UNVERIFIED x30, ISA_SYNC_UNVERIFIED x513`）；
    `--allow-waiver --summary` → PASS（14 个 ELF，waived=543）。
- **白名单处理**：14 个精确 SHA-256 逐项加入 `REVIEWED_P1_ELF_SHA256`（每项含路径、大小、kernel 数、
  重生成一致性、kc-elem 设备证据、sync/ctrl 计数、指向本 §）；自动并入 `BASELINE_ELF_SHA256`
  （224 + 14 = **238**；`REVIEWED_P1_ELF_SHA256` = 43 + 14 = **57**）。仍然禁止通配/按名/按目录；
  若 reduce 生成器再改动导致 SHA 变化，须重新走 §9.5 复核，或另立结构契约（目前 reduce body 不套用
  `tileir_pointwise_v1`）。
- **测试**：`tools/test_xmnpu_guard.py` 新增 `test_reviewed_p1_tileir_reduce_elfs`（核对 14 个 SHA/bytes
  与 manifest、waiver 下 PASS 且 only policy classes、无豁免下仅报这两类、双 kernel 计数、聚合
  sync/ctrl/waived）；总数 **71/71 PASS**。`test_xmnpu_tileir_reduce.py --local-only` 15 例 PASS
  （9 拒例输出在末尾）。
- **模板/SHA 放行的数值安全提醒**：与 §9.15 末尾一致——stock `convSplitHW` 已在特定几何出现静默
  错误输出（`notes/xmnpu-conv-geometry.md`）；本节登记的依据是**精确 SHA + 可复现证据 + kc-elem 真机
  逐字节结果**，不代表所有 reduce 形状/未来改动均数值安全；真机新形状仍需小规模持锁验证。

### 9.17 task-57 stock `convSplitHW` 不安全几何静态守卫（2026-12-21 20:35，P1-GUARD）

- **请求与来源**：lead/task-57（rev3，m04404/m04432/m04322）与 kc-ir 矩阵
  `notes/xmnpu-conv-geometry.md`、kc-conv 节点格式说明（m04478）。背景：stock `convSplitHW`
  （`conv_16x16_c16_oc16_3x3_f16.elf`）在部分 f16 几何下静默算错输出 tile（本地 `interpret`/NumPy
  参考却正确，见 task-54），必须在图计划进入真机前离线拒绝；本代理**未接设备**。
- **新增/改动文件**：
  - 新增 `tools/xmnpu_conv_geometry.py`（纯 stdlib/numpy-free，约 480 行）：
    `check_convsplit_geometry(dtype,H,W,C,OC,KH,KW,pad=0,stride=1,dilation=1,group=1)
    -> (safe, reason, suggestion)`、`parse_conv_split_node_args(args)`、
    `parse_conv_split_node_line(line)`；`SMEM_LIMIT=0x80000`。
  - `tools/xmnpu_guard.py`：`NONWAIVABLE_CODES` 新增 `E_CONV_GEOMETRY`；`validate_plan` 节点循环开头
    （ELF resolve 之前）对 `nd.kernel == "convSplitHW"` 调用解析与几何分类，失败生成
    `report.hard("E_CONV_GEOMETRY", ...)`，附带 `shape H=.. W=.. C=.. OC=.. K=KxK pad=.. stride=..
    -> OH=.. OW=.. Hp=.. Wp=.. smem p5+p6+p7=.. (0x.., limit 0x80000)` 与建议文本。放在 resolve
    之前是刻意的：缺 ELF/别名时也不得跳过几何检查；解析异常一律 fail closed。
  - `tools/test_xmnpu_guard.py` 新增 `TestConvSplitGeometry`（5 个方法，含 6 safe + 6 unsafe 矩阵、
    硬约束/未验证模式、resnet/squeeze 证据与建议、parser 一致性/篡改拒绝、plan hard 拒绝与 safe 通过）；
    `tools/test_xmnpu_preflight.py` 新增 `TestConvGeometryGuard`（2 个方法：safe plan 通过、unsafe
    plan 在 allow_waiver/relaxed/CLI/JSON 下均 FAIL 且带 `E_CONV_GEOMETRY`）。
- **几何重建（仅从 plan 现有字段，无 IR v2 JSON 字段）**：
  - 节点 `convSplitHW` 的 20 个核心参数 = 5 个 descriptor + 15 个 u32：`s0/s1/s2` = `va5:<hex>:<buf>`
    （input/weight/output TMA 32B 结构），`s3` = `raw:<hex>:1`（56B conv descriptor），`s4` = SDP descriptor
    （f16 `raw:`，i8 `va5:`）；`p5..p7`=smem bytes，`p8=OH p9=OW p10=Hp p11=Wp p12=p13=-pad
    p14=p15=stride p16=is_i8 p17/p18=SDP p19=f16 flag`。
  - 解码：`s0` 0x08=(C,W,H)、0x1a=(C,Wp,Hp)；`s1` 0x08=(Kp,OC,1)；`s2` 0x08=(OC,OW,OH)；`s3`
    b0/b1=16*KH/16*KW、b3 gate 0x52=f16/0x20=i8、0x0e=(C,Wp,Hp)、0x14=(OC,OW,OH)；并核对
    `p5/p6/p7` 公式、`OH/OW` 公式、`p12==p13` 有符号非正、`p14==p15>0`、`p16` 与 gate 一致、
    `p19 == 1-(is_i8)`、TMA dims 与 p8..p11 一致。任何缺参/长度不足/字段矛盾都返回错误，
    guard 报 hard `E_CONV_GEOMETRY`（不静默放行）。
- **判据（保守）**：
  - 先做硬约束（不满足即 UNSAFE）：正数维度；`dtype` 归一化后必须 f16（**i8 整类拒绝**：task-54
    只探测 f16，矩阵未覆盖 i8）；KH==KW；stride=dilation=group=1；`C%16==0`；`OC∈{1,2,4,8}`
    或 `OC%16==0`；`OH/OW>0`；`p5+p6+p7 < 0x80000`。
  - 已验证安全类（按 task-54 矩阵）：`K==1`；`OW<=16`；`OW%16==0`；`C==16` 或 `OC==16`。
    其余一律 UNSAFE。
  - 建议文本：先算 `delta=(16-OW%16)%16`、`W'=W+delta`、`OW'=OW+delta`；若 padded
    `p5'+p6'+p7'<0x80000` → “pad input W to W'=… (right zero pad), run conv, then copy2d rows=OH
    copy=OW*OC src_row=OW'*OC dst_row=OW*OC …”；否则附 `copy2d` 参数与
    `reduce row band to H<=N with padded W'=… (p5'+p6'+p7'=… >= 0x80000)`，并提示 split W 或回退
    `convgen`。resnet18_v2 stage1_conv0（H28 W56 C64 OC64 K3 p1）实测建议含 `W'=64`、`copy2d`、
    `H<=23`；squeeze conv13（H13 W13 C256 OC48 K1 p0）判 safe。
- **明确已知假阳性/保守拒绝**（相对 task-54 矩阵 PASS）：
  1. `C=32/OC=64` 的 W17/24（OW=17/24）与 `C=64/OC=32` 同型实测 PASS，但规则按“其余多 tile
     非对齐”拒绝；在更多证据前不信任这类窄组合。
  2. `C=64 OC=64 K=3 pad=1` 的 `OW%16 ∈ {13,14,15}` 矩阵 PASS，本规则仍拒绝。
  3. `C=16`/`OC=16` 的“全 PASS”来自矩阵抽样，未证明所有 H/W/K/pad；仍按本类放行，但需在真机前
     按最小用例确认。
  4. i8 全拒绝（未验证），即便未来某 i8 几何可能安全；需要另立设备矩阵。
  5. `convSplitHW` 若未来出现非 stock ABI 的同名 kernel（不同 descriptor 布局），parser 会 fail
     closed；必须换 kernel 名或更新 parser/contract，不得削弱本规则。
- **全 artifacts 几何/解析扫描（2026-12-21 20:29）**：`artifacts/**/*.xkg` 与 `*.plan` 共 51 个含
  `convSplitHW` 的计划、41,718 个节点；`parse_conv_split_node_line` 全部成功；几何分类 41,717 个
  safe；**唯一 unsafe 是既有探针**
  `artifacts/xmnpu/fsr402_fast/tmp/probe_conv_w/plan.xkg:80`
  （H=23 W=56 C=64 OC=128 K=1×1 pad=0，smem p5+p6+p7=534528 >= 0x80000），该文件为早期 tmp 探针，
  不在现有 guard/preflight 测试基线中；不是本规则的假阳性，而是真实的上游资源超限几何。其余
  基线计划（P0/P36/E2E/QA 26 等）无误伤。
- **测试与验证（实际运行）**：
  - `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → **76/76 PASS**（旧 71 全过 + 5 个新
    `TestConvSplitGeometry`；总数 71→76）。
  - `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` → **21/21 PASS**（旧 19 全过 + 新
    `TestConvGeometryGuard` 2 项）。
  - `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**（35.5s，无回归）。
  - 合成 plan 抽查：safe `H16 W32 C64 OC64 K3p1` strict+waiver PASS；unsafe `H28 W56 …` 在
    strict/waiver/relaxed 下均 FAIL，错误 `E_CONV_GEOMETRY`；`H16 W17`/`H16 W28`/`H16 W40 C32`
    拒绝。CLI 退出码 1，`--allow-waiver` 也不能豁免该 hard 码（`Report.hard` /
    `NONWAIVABLE_CODES`）。
- **复现命令**：
  ```bash
  tools/mlvenv/bin/python tools/test_xmnpu_guard.py
  tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
  tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
  # 合成 unsafe plan 被拒（使用 xmnpu_conv_ops.node_line 生成；见 test_* 文件）
  tools/mlvenv/bin/python -c 'import sys; sys.path.insert(0,"tools"); import xmnpu_conv_geometry as C; print(C.check_convsplit_geometry("f16",28,56,64,64,3,3,pad=1))'
  ```
- **边界/后续**：本检查只读 plan 现有参数，不修改 `.xkg` 语法、不碰 kc-conv lowering；若 lowering
  自行 pad-W + copy2d，它生成的 plan 必须满足本规则（pad 后 OW%16==0 且 smem<0x80000），否则仍被
  拒绝。规则证明的是“该几何不在已知静默错集合 + 资源约束内”，**不**证明 conv 数值正确（仍以现有
  golden/真机最小用例为准）；任何放宽需要新的 task-54 设备证据或新结构契约。

### 9.18 task-56 TileIR v2 6 个 ELF 的 SHA 复核与入册（2026-12-21 21:05，task-60）

- **请求与来源**：kc-elem 消息 m04596（task-56 TileIR v2，`artifacts/xmnpu/tileir/v2/`）、lead m04672
  要求按 §9.16 的 SHA 白名单流程逐一复核。对应小任务 `task-60`（kc-guard，已 claim/complete）；
  task-55/task-57 保持完成。**本复核未连接设备**，只做主机静态/字节核对；设备证据来自 kc-elem
  报告：local `test_xmnpu_tileir_ops.py --local-only` 32/32 PASS、device `--device-only` 21/21
  bit-exact PASS ×3、QA 26/26。
- **复核对象**（manifest 与仓库文件 sha256/bytes/funcs/cases 全部一致）：

| ELF | bytes | kernel | case | sha256 | sync | ctrl |
|---|---:|---|---|---|---:|---:|
| tile_7d8639a40d74.elf | 2344 | tile_7d8639a40d | c15_rowparam_affine_f32 | ebed72d31de727400c1978d08a4b745ddb8b86fd64d55dc7ca81c5f61974c6be | 11 | 2 |
| tile_bbc427602f07.elf | 2344 | tile_bbc427602f | c16_rowparam_only_f32 | 3e98da64288c44a329b5db1b8624dfca276ad0356aedb8724528c7771e922684 | 9 | 2 |
| tile_f780e4860d63.elf | 2344 | tile_f780e4860d | c17_f32_to_u8_sat | bee919763a12394855c80109b805fd629733d0ea066e3829b0fc30d769743ec3 | 9 | 2 |
| tile_5340051c83d0.elf | 2344 | tile_5340051c83 | c18_f32_to_i8_sat | 1e093ca333ee4fa4fe2dc0cc52a8671bf42772b3b3a0f3bbe11d005fca7add4c | 9 | 2 |
| tile_8c9df4b10957.elf | 2472 | tile_8c9df4b109 | c19_u8_f32_u8 | 6cb5e7335ade5fcda98ef30d341defad2c1b966184d50c1ae4d3ff51ca2142eb | 9 | 2 |
| tile_bea3653ee316.elf | 2472 | tile_bea3653ee3 | c20_rowparam_u8_out | d8895a22c11db57eed5cf3240b6e4757b3e056835b8864a8db7209890b5c455a | 11 | 2 |

  - 确定性重生成核对：`tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --emit-elf
    /tmp/kc_guard_v2_repro --v2` → 6 个 ELF 与仓库 `artifacts/xmnpu/tileir/v2/` 逐字节 `cmp`
    6/6 MATCH。每个 ELF 1 个 kernel，`_extract_kernel_raws` 的 key 与 manifest `funcs` 一致。
  - 入册前独立复核（内存中临时从 `BASELINE_ELF_SHA256` 去掉这 6 个 SHA，不改文件）：
    `validate_elf(strict=True, waiver=True)` 6/6 FAIL，均只有
    `ISA_SYNC_UNVERIFIED`(9 或 11) + `ISA_CTRL_UNVERIFIED`(2)，waived=0；与 kc-elem 报告
    “新 ELF errors=2 / 总 unwaived_errors=6（plan+ELF）”一致。`strict/no-waiver` 下也仅这两类
    policy code，无 `CFG_*`/TMA/ABI/ELF 结构错误；`CFG_SEMANTICS_ASSUMPTION` 为 INFO。
- **代码改动**（不修改 kc-elem 的文件，不改 `xmnpu_preflight.py`）：
  - `tools/xmnpu_guard.py`：`REVIEWED_P1_ELF_SHA256` 追加 6 条（reduce 条目之后、独立注释
    `task-56 TileIR v2`），逐条记录 `artifacts/xmnpu/tileir/v2/<file>`、size、1 kernel、
    re-emitted byte-identical、kc-elem device 21/21 bit-exact PASS ×3、cases、policy-only findings
    及 `notes/xmnpu-guard.md §9.18`。`BASELINE_ELF_SHA256` 自动并入这 6 个 SHA。
  - `tools/test_xmnpu_guard.py`：新增 `test_reviewed_p1_tileir_v2_elfs`（共 6 个 ELF），核对
    manifest count/by_name、每项 size/sha/func/case、`REVIEWED`/`BASELINE` 成员、strict+waiver
    ok/errors 为空/`waiver_reason` 含 `reviewed P1 addition`、每项 sync/ctrl 与 waived_count、
    只允许 `ISA_SYNC_UNVERIFIED`/`ISA_CTRL_UNVERIFIED`/`CFG_SEMANTICS_ASSUMPTION`（INFO）、
    waiver=False 时仅两类 code 且无 CFG ERROR；全局断言 `(sync,ctrl)=(58,12)`、waived=70。
- **验证结果**：
  - `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → **77/77 PASS**（旧 76 + 新 1）。
  - `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` → **21/21 PASS**（未改 preflight；回归）。
  - `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**（35.6s）。
  - v2 plan 主机复核：从 `test_xmnpu_tileir_ops.build_cases()` 取 c15–c20，
    `GC.compile_graph(ir)` 把 plan 写到 `/tmp/kc_guard_v2_plans/<case>/plan.xkg`（仅 plan，
    ELF 由 guard artifact index 解析到仓库 v2 ELF）。运行
    `tools/mlvenv/bin/python tools/xmnpu_preflight.py /tmp/kc_guard_v2_plans --allow-waiver --summary`
    → **PASS**，`strict=True allow_waiver=True`，`targets=6 (plans=6 elfs=6)`，
    `unwaived_errors=0 unwaived_warnings=0 waived=70 missing=0`；逐 plan waived 为 c15/c20=13、
    c16/c17/c18/c19=11。另将 plan 与本地 ELF 放在同一临时目录运行 preflight 也 PASS
    （`targets=12 plans=6 elfs=12`，`waived=140`，重复 ELF 为同一 sha 的本地/仓库副本）。
    `validate_plan(strict=True, waiver=True)` 6/6 PASS。
- **豁免依据与边界**：
  - 6 个 ELF 的正文为 stock DemoAdd prefix/suffix + TileIR v2 生成 body；新指令（f32 clamp /
    `756/0c` RNE 等）已被现有解码器识别，没有触发未知指令或 CFG/ABI/ELF 错误。豁免的只是
    **policy findings**：stock `d4c/06` ×2（`ISA_CTRL_UNVERIFIED`）与 stock 同步形式
    （`ISA_SYNC_UNVERIFIED`，合计 58 次），与 v1/reduce 同类。
  - 豁免键是精确 sha256：任何字节改动都会失配并恢复 fail-closed；hard 错误（ABI/CFG/资源/
    几何等）从不豁免。本次是**SHA 白名单路径**，不依赖 `--template-policy` 的逐点模板结构契约，
    也不改其默认关闭行为。
  - 守卫只能证明“字节与已复核产物一致、静态结构未触发已知危险规则”，**不能**证明数值/真机
    语义正确；真机正确性证据仍由 kc-elem 的 21/21 bit-exact ×3 与 golden 测试承担。
  - 编号说明：`notes/xmnpu-tileir-v2.md` 原写“等 kc-guard §9.17”，但 §9.17 已用于 task-57
    conv geometry，本项实际记录为 §9.18；两条互不冲突。
- **复现命令**：
  ```bash
  tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --emit-elf /tmp/kc_guard_v2_repro --v2
  for f in /tmp/kc_guard_v2_repro/*.elf; do cmp -s "$f" "artifacts/xmnpu/tileir/v2/$(basename "$f")" && echo MATCH "$f"; done
  tools/mlvenv/bin/python tools/test_xmnpu_guard.py
  tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
  tools/mlvenv/bin/python tools/xmnpu_preflight.py /tmp/kc_guard_v2_plans --allow-waiver --summary
  ```

### 9.19 task-62 / kc-elem task-59 TileIR v2b 8 个 ELF 的复核与 SHA 入册（离线复核 2026-12-21 21:52；真机 22:04–22:06 8/8 PASS，task-68 同步备注）

- **请求与来源**：kc-elem m04723（后按 lead 更正：kc-elem 实现 task-59，kc-guard 复核/入册
  task-62）与 lead m04762：TileIR v2b（f16→u8/i8/f32 输出、i8 逐点 min/max/relu/clamp）新增
  8 个 ELF 与 manifest 落在 `artifacts/xmnpu/tileir/v2b/`，生成器/测试/笔记在
  `tools/xmnpu_tileir.py`、`tools/test_xmnpu_tileir_ops.py`、`notes/xmnpu-tileir-v2b.md`。
  **本次复核未连接设备**，只做主机静态/字节/源码核对；kc-elem 报告本地
  `test_xmnpu_tileir_ops.py --local-only` **41/41 PASS**（原 31 + v2b_c21..c28 8 新 + 2 拒绝），
  初始离线复核时 **真机 NOT RUN**（manifest `checks.device` 仍保留历史字样
  `NOT RUN: guard review (kc-guard task-62) + lead approval pending; run with --include-v2b`，
  本次 task-68 未改 artifacts）。**后续真机结果（kc-elem，lead 放行后单次，
  2026-12-21 22:04–22:06）**：`--device-only --include-v2b` **8/8 逐字节 bit-exact
  PASS**（每 case 0.44–0.58s，均持 `.devlock` flock + timeout；输出与 `GC.interpret`
  参考逐字节相同，含 RNE/clamp 边界值）；同次既有 21 case 回归 **21/21 PASS**；
  健康检查前后 `adb get-state`=device、`su -c id -u`=0、boot_id 一致。证据对照
  `notes/xmnpu-tileir-v2b.md` §4。
- **复核对象**（manifest 与仓库文件 sha256/bytes/funcs/cases 全部一致；另与
  `/tmp/kc_elem/v2b_elfs/` 逐字节一致）：

| ELF | bytes | kernel | case | sha256 | sync | ctrl |
|---|---:|---|---|---|---:|---:|
| tile_6eead0bf960c.elf | 2344 | tile_6eead0bf96 | v2b_c21_f16_to_u8 | a2656f04fa9f8c00cb132b197bd48e401e11afa7d570476f621c01b20aa42741 | 9 | 2 |
| tile_e45fe64b0c76.elf | 2344 | tile_e45fe64b0c | v2b_c22_f16_to_i8 | 5a10f61304a7517ef93710ad017c8ea3a5c6917335a049ab85ef91f2d58967cf | 9 | 2 |
| tile_3821ef177868.elf | 2344 | tile_3821ef1778 | v2b_c23_f16_to_f32 | 975d9a9353a8697f8552c61de6f0a965afe5c231a6780df9b330134f55eb55f4 | 9 | 2 |
| tile_0f8e967ecae7.elf | 2472 | tile_0f8e967eca | v2b_c24_i8_int_max | 218c102c38fd685daf563203b2cea2a7b011d6a6aff14ff4a959beb34a3af334 | 9 | 2 |
| tile_e5b82269f5ab.elf | 2472 | tile_e5b82269f5 | v2b_c25_i8_min_wrap | 0eb1c3c94c0b9c1d6edee353cedbd89e3e9dde26537d0ccc9ff3a7325a91e1d5 | 9 | 2 |
| tile_cf19b38dbbf9.elf | 2344 | tile_cf19b38dbb | v2b_c26_i8_int_relu | a8d59d61ea53d7a9beb1f08e6166d554b8b7c681ceb9025360050c4813ef9879 | 9 | 2 |
| tile_91b958a5e350.elf | 2472 | tile_91b958a5e3 | v2b_c27_i8_clamp_neg | 9c5c8a60fc3bd186ef8cba504b4546bf5b996652887c30126870dbded00a8357 | 9 | 2 |
| tile_26662edf7169.elf | 2472 | tile_26662edf71 | v2b_c28_i8_tree | 297ef535d402eac02bb1e6d4182e865ac7216dbbe17db1a58f71f187c0138fa9 | 10 | 2 |

  - **源码一致性**：`tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --emit-v2b
    /tmp/kc_guard_v2b_repro2` → 8/8 与 `artifacts/xmnpu/tileir/v2b/` 逐字节 `cmp` MATCH。
    另用 `--emit-elf /tmp/kc_guard_all_repro` 重 emit 全部 29 个 ELF，旧 `v1` 15/15、`v2` 6/6
    与仓库逐字节 MATCH，证明 task-59 改动未改变既有产物字节。
  - **新指令/模板契约审查**（对照 `tools/xmnpu_tileir.py` 源码与 v2b 笔记）：
    `compute='f16'` 仅允许 `out_dtype ∈ {f16,u8,i8,f32}`、无 runtime params/rowparam；
    f16→f32 用 `758/02`；f16→u8/i8 用 `758/02` → sync → f32 域 clamp（`602/03`/`602/02`，
    常量 f32 位型）→ `756/0c` RNE → `sync+nop+sync`。i8 min/max/relu/clamp 不用行为异常的
    `602/1d|1f`，改走已验证链 `758/09`(s8→f32) → `602/02|03`(f32 min/max) → `756/0c` RNE；
    i8 add/sub/mul 仍用原生 `602/14,1a,0e`；clamp 界须整数 −128..127。8 ELF 均为 stock
    55-word prefix + stock 44-word suffix + 既有 `tma_pointwise_v1` body 形状（单行 TMA、
    无循环/无 CFG/尾部 SYNC7+SYNC3），**无新 opcode/(op,b4)/TMA/ABI 形式**。因此不新增
    `TEMPLATE_ELF_CONTRACTS` 条目，沿用 SHA 白名单路径；`--template-policy` 仍默认关闭、
    `counted_loop_v1`/`tma_pointwise_v1` 契约未改动。
- **入册前独立复核**：在内存中排除 8 个 SHA（不改文件），`validate_elf(strict=True, waiver=True)`
  8/8 FAIL、waived=0，findings 只有 `ISA_SYNC_UNVERIFIED`（7 个×9 + c28×10 = 73）+
  `ISA_CTRL_UNVERIFIED`（每 ELF×2 = 16，d4c/06）+ `CFG_SEMANTICS_ASSUMPTION`(INFO)；
  `waiver=False` 也仅这两类 policy code，无 `CFG_*` ERROR、未知指令、TMA/ABI/ELF 结构错误。
  与 kc-elem“0 个新代码 ERROR、2 类 stock finding、无新指令/控制流”的结论一致。
- **代码/文档改动**：
  - `tools/xmnpu_guard.py`：`REVIEWED_P1_ELF_SHA256` 追加 8 条（v2 条目之后、独立注释
    `task-59 TileIR v2b (kc-elem; guard review task-62)`），逐条记录
    `artifacts/xmnpu/tileir/v2b/<file>`、size、1 kernel、re-emitted byte-identical、
    `local --local-only 41/41 PASS`、后续真机证据
    `kc-elem device --device-only --include-v2b 8/8 bit-exact PASS (2026-12-21 22:04-22:06)`、
    cases、policy-only findings 与 `notes/xmnpu-guard.md §9.19`；`BASELINE_ELF_SHA256` 自动并入。
    （task-68 前 8 条 reason 曾写 `device NOT RUN (offline-only, pending lead approval)`，
    2026-12-22 按 lead m05565 同步为真机 PASS，并改注历史离线复核边界。）
  - `tools/test_xmnpu_guard.py`：新增 `test_reviewed_p1_tileir_v2b_elfs`（8 个 ELF），核对
    manifest count/task/local/device 字段、每项 size/sha/bytes/func/case、`REVIEWED`/`BASELINE`
    成员、白名单 reason 明确含 `local --local-only 41/41 PASS`、
    `device --device-only --include-v2b 8/8 bit-exact PASS`、`22:04-22:06`、strict+waiver
    ok/errors=[]/`waived_count=sync+ctrl`、只允许 `ISA_SYNC_UNVERIFIED`/`ISA_CTRL_UNVERIFIED`/
    `CFG_SEMANTICS_ASSUMPTION`(INFO)、无 waiver 时两类 code 与 `CFG_` 无 ERROR；全局断言
    `(sync,ctrl)=(73,16)`、waived=89。旧 v1/reduce/v2/bcast 用例保持通过。
  - `notes/xmnpu-tileir-v2b.md`：把“待 kc-guard task-62 复核加白”更新为“8 个精确 SHA 已入册、
    只豁免 policy findings；真机仍需 lead 放行”。`notes/xmnpu-tileir-v2.md` §6 由 kc-elem 维护，
    其 §9.19 指针与本条对齐。未修改 `xmnpu_preflight.py`、`tools/xmnpu_tileir*.py`、
    `artifacts/xmnpu/tileir/v2b/` 或 GC。
- **验证结果**：
  - `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → **78/78 PASS**（旧 77 + 新 1）。
  - `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` → **21/21 PASS**（未改 preflight）。
  - `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**（35.6s）。
  - `tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --local-only` → **41 checks PASS**。
  - v2b plan 主机预检：`build_cases()` 过滤 `v2b_*`（8 个）→ `GC.compile_graph(ir)` 把
    plan 写到 `/tmp/kc_guard_v2b_plans/<case>/plan.xkg`；`validate_plan(strict=True,
    waiver=True, elf_root='artifacts/xmnpu/tileir/v2b')` 8/8 PASS、errors=0、waived 11/11/…/12
    （no-waiver 8/8 FAIL）。`tools/mlvenv/bin/python tools/xmnpu_preflight.py
    /tmp/kc_guard_v2b_plans --allow-waiver --summary` → **PASS**，`targets=8 (plans=8 elfs=8)`、
    `unwaived_errors=0 unwaived_warnings=0 waived=89 missing=0`（计划 waived 合计 7×11+12=89）。
  - ELF 目录直接预检：`tools/mlvenv/bin/python tools/xmnpu_preflight.py
    artifacts/xmnpu/tileir/v2b --allow-waiver --summary` → **PASS**（targets=8 plans=0 elfs=8、
    unwaived_errors=0、waived=89）；不带 `--allow-waiver` 时 8/8 FAIL（errors=2/ELF，
    `Unwaived ERROR codes: ISA_CTRL_UNVERIFIED x16, ISA_SYNC_UNVERIFIED x73`），说明改字节或
    新 SHA 未入册仍 fail-closed。
- **豁免依据与边界（真机放行判定）**：
  - 8 个 SHA 全部精确入册（`REVIEWED_P1_ELF_SHA256`）；豁免仅限 stock 前后缀的
    `ISA_SYNC_UNVERIFIED`(73) 与 `ISA_CTRL_UNVERIFIED`(16)，共 89 条 policy findings；
    hard 错误（ABI/CFG/资源/TMA 几何/未知指令/ELF 结构）从不豁免，任何字节改动失配即恢复
    strict ERROR。
  - **真机证据已追加**：kc-elem 在 lead 放行后（2026-12-21 22:04–22:06）以
    `--device-only --include-v2b` 在持锁（`/data/local/tmp/fsr4_npu/.devlock`）+ timeout 下
    运行 8 个最小用例，**8/8 逐字节 PASS**（另既有 21/21 回归 PASS）；结果已记录在
    `notes/xmnpu-tileir-v2b.md` §4。manifest 的 `checks.device` 仍为历史 NOT RUN 字样
    （未修改 artifacts）；白名单 reason 已由 task-68 与本节同步。
  - 守卫只能证明“字节与源码重生成一致、静态解码/结构无已知危险规则”，不证明数值或真机语义；
    `notes/xmnpu-isa-gaps.md` 的 ISA/ABI/loader 缺口不变。
- **复现命令**：
  ```bash
  tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --local-only
  tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --emit-v2b /tmp/kc_guard_v2b_repro2
  for f in artifacts/xmnpu/tileir/v2b/*.elf; do b=$(basename "$f"); cmp -s "$f" "/tmp/kc_guard_v2b_repro2/$b" && echo "MATCH $b"; done
  tools/mlvenv/bin/python tools/test_xmnpu_guard.py
  tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
  tools/mlvenv/bin/python tools/xmnpu_preflight.py /tmp/kc_guard_v2b_plans --allow-waiver --summary
  tools/mlvenv/bin/python tools/xmnpu_preflight.py artifacts/xmnpu/tileir/v2b --allow-waiver --summary
  tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
  ```

### 9.20 task-63 / kc-elem task-59 TileIR v2c 3 个 ELF 的复核与 SHA 入册（离线，2026-12-21 22:32）— **已撤销（task-66，真机实验失败）**

> **撤销记录（2026-12-21 22:45，task-66）**：kc-elem 真机单次验证 `v2c_c29_f32_rowtiles2`
> 失败：rows 0..4 正确、rows 5..7 未写；根因是 TMA 多行 box 语义不支持不重叠多行 tile
> （block 行起点 = blockIdx 单位步长，box rows=2 行重叠），`row_tiles` 特性已撤销，
> `artifacts/xmnpu/tileir/v2c/` 三个 ELF 已由 kc-elem 删除。本节以下内容保留为历史复核记录，
> **其“已入册/可放行”结论作废**：三个 SHA 已从 `REVIEWED_P1_ELF_SHA256` 移除（连带
> `BASELINE_ELF_SHA256` 自动收窄；计数由当时 74/255 回到 **71/252**），guard 注释保留撤销原因；
> `tools/test_xmnpu_guard.py` 的旧 `test_reviewed_p1_tileir_v2c_elfs` 已替换为
> `test_reviewed_p1_tileir_v2c_elfs_withdrawn`（断言 3 SHA 不在 REVIEWED/BASELINE、无
> `tileir/v2c` 条目；若本地仍存在冻结文件，则必须 fail-closed）。静态复核不能证明 TMA
> 多行语义/数值；本失败说明白名单复核必须保持“仅离线证据、真机另判”的边界。
> 真机未崩溃（LaunchGraphAsync/DeviceSync=0，健康/boot_id 正常，锁已释放）。

- **请求与来源**：kc-elem m04869（task-59 ①）：TileIR v2c `row_tiles` 多行 tile
  （rpb=2/4）新增 3 个 ELF 与 manifest 落在 `artifacts/xmnpu/tileir/v2c/`，生成器/测试/
  笔记在 `tools/xmnpu_tileir.py`、`tools/xmnpu_tileir_ops.py`、`tools/test_xmnpu_tileir_ops.py`、
  `notes/xmnpu-tileir-v2.md §7`。kc-guard 在任务板建 task-63（rev1→claim rev2）并完成。
  **本次复核不连接设备**，只做主机静态/字节/源码核对；kc-elem 报告
  `test_xmnpu_tileir_ops.py --local-only` **49/49 PASS**，**真机 NOT RUN**（manifest
  `checks.device` 明确写 `NOT RUN: guard review + lead approval pending; run with --include-v2c`）。
- **复核对象**（manifest 与仓库文件 sha256/bytes/funcs/cases 全部一致）：

| ELF | bytes | kernel | case | sha256 | sync | ctrl |
|---|---:|---|---|---|---:|---:|
| tile_ad6e261e3fdf.elf | 2472 | tile_ad6e261e3f | v2c_c29_f32_rowtiles2 | 43c70a0ae95be0038f747c7dadf7a0734a6323214c786ab924cbc1cd9b6cb987 | 12 | 2 |
| tile_1f269c71ea9f.elf | 2600 | tile_1f269c71ea | v2c_c30_u8_rowtiles4 | e58e9ef775bcedba381d4ce52f902bf6b045dbeee82a3189bdf7868267735e14 | 18 | 2 |
| tile_a1edf812b6a7.elf | 2472 | tile_a1edf812b6 | v2c_c31_f16_rowtiles2 | 9974499486b2746e8d849fc1bdbe789fb2d2b21e87fa643d1df16d0431c57c60 | 12 | 2 |

  - **源码一致性**：`tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --emit-v2c
    /tmp/kc_guard_v2c_repro` → 3/3 与 `artifacts/xmnpu/tileir/v2c/` 逐字节 `cmp` MATCH，
    重生成的 `manifest.json` 与仓库逐字段一致。另用 `--emit-elf /tmp/kc_guard_all_repro2`
    重 emit 全部 32 个 ELF：v2c 3/3 及旧 `v1` 15/15、`v2` 6/6、`v2b` 8/8 共 32/32 与仓库逐字节
    MATCH，证明 task-59 的 v2c 改动未改变任何既有产物字节。
  - **新指令/模板契约审查**（对照 `tools/xmnpu_tileir.py`、`tools/xmnpu_tileir_ops.py` 与
    `notes/xmnpu-tileir-v2.md §7`）：`tile_pointwise` 新增可选 `row_tiles`（1..16；1 等价未给；
    reduce 不支持）；`row_tiles>1` 时校验 `rows % row_tiles == 0`、`n == rows*width`、不支持
    rowparam、`R/rpb <= 65535`、`stride_a/b/c == width`（连续行）、8KB 窗口
    `rpb*W*ea <= 0x2000` 且 `rpb*W*ec <= 0x2000`。plan 侧仅把 TMA `P3` 从 `{W,1,1,1}` 改为
    `{W,rpb,1,1}`、`dispatch=R/rpb`（`node_node`），并为每种 TMA 描述符保留原有 P1/P2。
    body 侧在既有 `_build_body_v1` 中按 `rpb` 展开：每行仍是 `eval_expr → flush → 输出转换
    （同 v1/v2/v2b）→ sync → v0←v10 → a20 T=0 → SYNC7 → SYNC3`；非末行额外以
    `movi_v(11, W*ea)`/`movi_v(11, W*ec)` + 已验证 `602/14` INT_ADD 更新 v8/v9/v10 窗口行偏移。
    **无新 opcode/(op,b4)、无新 sync 形式、无循环/控制流/新 TMA 编码形式**；3 ELF 仍是
    stock 55-word prefix + stock 44-word suffix + 既有 pointwise body 形状。因此未新增
    `TEMPLATE_ELF_CONTRACTS` 条目，沿用精确 SHA 路径；`--template-policy` 默认关闭、
    `counted_loop_v1`/`tma_pointwise_v1` 契约未改动。
- **入册前独立复核**：入册前在内存中排除 3 个 SHA，`validate_elf(strict=True, waiver=True)`
  3/3 FAIL、waived=0；findings 只有 `ISA_SYNC_UNVERIFIED`（0x98 stock prefix `d60/01`，
  count 12/18/12 = 42）+ `ISA_CTRL_UNVERIFIED`（0x1b0 stock suffix `d4c/06`，count 2/2/2 = 6）
  + `CFG_SEMANTICS_ASSUMPTION`(INFO，每 ELF 1)；`waiver=False` 也仅这两类 policy code，
  无 `CFG_*` ERROR、未知指令、TMA/ABI/ELF 结构错误。与 kc-elem“每个 ELF 仅 2 条既有模板词
  ERROR + 1 INFO、无新代码 finding”结论一致。
- **代码/文档改动**：
  - `tools/xmnpu_guard.py`：`REVIEWED_P1_ELF_SHA256` 追加 3 条（v2b 条目之后、独立注释
    `task-59 TileIR v2c (kc-elem; guard review task-63)`），逐条记录
    `artifacts/xmnpu/tileir/v2c/<file>`、size、1 kernel、re-emitted byte-identical、
    `local --local-only 49/49 PASS`、`device NOT RUN (offline-only, pending lead approval)`、
    cases、policy-only findings 与 `notes/xmnpu-guard.md §9.20`；`BASELINE_ELF_SHA256` 自动并入
    （入册后当时 `REVIEWED_P1_ELF_SHA256`=74、`BASELINE_ELF_SHA256`=255；**2026-12-21 22:45
    task-66 撤销后为 71/252**）。
  - `tools/test_xmnpu_guard.py`：新增 `test_reviewed_p1_tileir_v2c_elfs`（3 个 ELF），核对
    manifest count/task/local/device 字段、每项 size/sha/bytes/func/case、`REVIEWED`/`BASELINE`
    成员、白名单 reason 含 `task-59`/`task-63`/`offline-only`/`device NOT RUN`/
    `local --local-only 49/49 PASS`/case/`§9.20`、strict+waiver
    ok/errors=[]/`waived_count=sync+ctrl`、只允许 `ISA_SYNC_UNVERIFIED`/`ISA_CTRL_UNVERIFIED`/
    `CFG_SEMANTICS_ASSUMPTION`(INFO)、无 waiver 时两类 code 与 `CFG_` 无 ERROR；全局断言
    `(sync,ctrl)=(42,6)`、waived=48。旧 v1/reduce/v2/v2b/bcast 用例保持通过。
  - `notes/xmnpu-tileir-v2.md §7` 由 kc-elem 维护，仍待 kc-elem 把“需 kc-guard 加白名单”更新为
    “3 个精确 SHA 已入册、只豁免 policy findings；真机待 lead 放行/§9.20”；本次未修改该笔记、
    `xmnpu_tileir*.py`、GC、`artifacts/xmnpu/tileir/v2c/` 或 `xmnpu_preflight.py`。
- **验证结果**：
  - `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → **79/79 PASS**（旧 78 + 新 1）。
  - `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` → **21/21 PASS**（未改 preflight）。
  - `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**（34.5s）。
  - `tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --local-only` → **49 checks PASS**。
  - v2c plan 主机预检：`build_cases()` 过滤 `v2c_*`（3 个）→ `GC.compile_graph(ir)` 把 plan
    写到 `/tmp/kc_guard_v2c_plans/<case>/plan.xkg`（每 plan 单个 `tile_pointwise` 节点，
    TMA P3 行=rpb、dispatch=R/rpb）。入册前 `validate_plan(strict=True, waiver=True,
    elf_root='artifacts/xmnpu/tileir/v2c')` 3/3 FAIL（waived=0）；入册后 3/3 PASS、
    errors=0、waived=14/20/14（合计 48），no-waiver 3/3 FAIL（仅两类 policy code）。
    `tools/mlvenv/bin/python tools/xmnpu_preflight.py /tmp/kc_guard_v2c_plans --allow-waiver
    --summary --elf-root artifacts/xmnpu/tileir/v2c` → **PASS**，`targets=3 (plans=3 elfs=3)`、
    `unwaived_errors=0 unwaived_warnings=0 waived=48 missing=0`。
  - ELF 目录直接预检：`tools/mlvenv/bin/python tools/xmnpu_preflight.py
    artifacts/xmnpu/tileir/v2c --allow-waiver --summary` → **PASS**（targets=3 plans=0 elfs=3、
    unwaived_errors=0、waived=48）；不带 `--allow-waiver` 时 3/3 FAIL（errors=2/ELF，
    `Unwaived ERROR codes: ISA_CTRL_UNVERIFIED x6, ISA_SYNC_UNVERIFIED x42`），说明改字节或
    新 SHA 未入册仍 fail-closed。
- **豁免依据与边界（真机放行判定）**：
  - 3 个 SHA 全部精确入册（`REVIEWED_P1_ELF_SHA256`）；豁免仅限 stock 前后缀的
    `ISA_SYNC_UNVERIFIED`(42，含 c30 的 4 行展开重复 sync) 与 `ISA_CTRL_UNVERIFIED`(6)，
    共 48 条 policy findings；hard 错误（ABI/CFG/资源/TMA 几何/未知指令/ELF 结构）从不豁免，
    任何字节改动失配即恢复 strict ERROR。
  - **仍不能据此直接跑真机**：本次为离线复核，`device NOT RUN`，白名单 reason 与 manifest
    均显式标注。v2c 新增语义——多行 TMA box（P3 行=rpb）的 SMEM 行偏移/写回映射、行间
    `602/14` 偏移递增、`dispatch=R/rpb` 的实机行为——尚未在设备验证，且 guard/plan 只检查
    结构/数值范围，不证明 TMA 多行语义或数值正确性。**需 lead 放行后**由 kc-elem 以
    `--device-only --include-v2c` 在持锁（`/data/local/tmp/fsr4_npu/.devlock`）+ timeout
    下先跑最小 f32 `v2c_c29_f32_rowtiles2`（可 `--only v2c_c29_f32_rowtiles2`），逐字节对比
    `GC.interpret`；通过后再跑 c30/c31。已知限制：尾行不可整除不支持（无 predication/mask）、
    rowparam 需 rpb=1、reduce 需 rpb=1、行间窗口不重叠（总窗口 ≤8KB）。
  - 守卫只能证明“字节与源码重生成一致、静态解码/结构无已知危险规则”，不证明数值或真机语义；
    `notes/xmnpu-isa-gaps.md` 的 ISA/ABI/loader 缺口不变。
- **复现命令**：
  ```bash
  tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --local-only
  tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --emit-v2c /tmp/kc_guard_v2c_repro
  for f in artifacts/xmnpu/tileir/v2c/*.elf; do b=$(basename "$f"); cmp -s "$f" "/tmp/kc_guard_v2c_repro/$b" && echo "MATCH $b"; done
  tools/mlvenv/bin/python tools/test_xmnpu_guard.py
  tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
  tools/mlvenv/bin/python tools/xmnpu_preflight.py /tmp/kc_guard_v2c_plans --allow-waiver --summary --elf-root artifacts/xmnpu/tileir/v2c
  tools/mlvenv/bin/python tools/xmnpu_preflight.py artifacts/xmnpu/tileir/v2c --allow-waiver --summary
  tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
  ```

### 9.21 task-65：K=1 宽度对齐规则修正（`OC>64`，2026-12-21 23:10，P1-GUARD）

- **背景与证据**：kc-conv2 22:35 dump C 根因（`notes/xmnpu-conv-geometry.md §10`）
  证明 stock `convSplitHW` 的 tiling 几何 bug 同样命中 K=1：
  - `resnet18_v2 stage2_conv2`：K=1 stride2 C64→OC128 H=W=56（full-res OW=56，
    `56>16` 且 `56%16=8`）真机输出 8 行×16 列×16OC tile 损坏；
  - `stage3_conv2`：K=1 stride2 C128→OC256 H=W=28（full-res OW=28，stride 后 OW=14
    仍不安全）；`stage4_conv2` W=14（OW≤16，未 pad）。
  - 既有设备证据同时限定安全类：task-54 K=1 探针只覆盖 OC≤64
    （`C1_k1_w56_c64oc64`、`C1_h27w27c128oc64k1`、`C1_h16w32c256oc48k1` 全 PASS）；
    FSR4 的 K=1 1×1 列宽探针（`notes/xmnpu-fsr402-fast.md §9.2`、
    `notes/xmnpu-fsr402-scale.md §5.2`）记录 **OC=64 全 OK / OC≤64 全部探针安全**，
    坏块按 64-OC 周期重复；同时 `C=16, OC=128, H=23, W=40/60` 实测 BAD，故
    **C=16 不是 K=1 的安全例外**。
- **实现规则（`tools/xmnpu_conv_geometry.py`）**：
  - K=1 早期几何检查（`check_convsplit_geometry` 行 227–267）：当
    `dtype∈{f16,i8}`, `KH==1`, `OC>64` 且 **full-resolution**
    `OW0=W+2*pad-KW+1 > 16` 且 `OW0%16 != 0` 时返回 unsafe（geometry reason +
    `_width_pad_suggestion`；`stride!=1` 时 reason 注明 full-res OW，例如 `stage3_conv2` W28 s2
    → `OW=28`）。该检查放在 dtype/stride 拒绝之前，保证未对齐 K=1 节点得到几何诊断；
    i8、stride!=1 仍随后被拒绝（保守，未因 K=1 放行）。
  - 安全类（行 314）：`KH==1 and OC<=64` 的 f16 节点（经过前面的 hard constraints、
    stride/dilation/group=1、smem 检查后）判 safe，依据上述 OC≤64 设备证据；原有
    `OW<=16`、`OW%16==0`、`C==16 or OC==16`（K≥3 task-54 判据）保持。
  - K≥3 判据不变：`OW<=16` / `OW%16==0` / `C==16 or OC==16` 仍 safe；其余 f16
    多列 tile 仍 unsafe。`C==16` 在 K=1/OC>64 时不再豁免（被早期检查拦截）。
- **为何不采用“所有 K=1 非对齐 >16 都拒绝”**：会误伤 2,791 个已有 FSR4 旧 tmp
  plan 节点（32 个文件，主要是 OC32/64 的 K1；例如 930 个 H18 W120 C64 OC32、
  264 个 H30 W40 C64 OC64），其中大部分有设备 PASS 证据；`fsr402_p36e2e/plan_320x240_p6.xkg`
  （H30 W40 C32 OC64 K1）预检也会因 4 个节点失败。保留 `OC<=64` 安全类后，
  p6 320x240 预检 PASS（`unwaived_errors=0 waived=566 missing=2`）。
- **全产物扫描（24 个顶层目录，102 个 `*.xkg/*.plan`，241,893 nodes / 41,718
  convSplitHW / 18,326 K1）**：新规则共标 103 个 unsafe 节点，全部是 K=1 宽度对齐
  （OC>64），分布在 6 个旧 FSR4 探针/tmp 计划：
  `fsr402_fast/tmp/probe_conv_grid/plan.xkg`(70)、
  `fsr402_fast/tmp/probe_conv_tall/plan.xkg`(15)、
  `fsr402_fast/tmp/probe_conv_w/plan.xkg`(12)、
  `fsr402_fast/tmp/480x360/plan.xkg`(2)、
  `fsr402_fast/tmp/probe_ct/480x360_p09/plan.xkg`(2)、
  `fsr402_fast/tmp/probe_p09_node/plan.xkg`(2)。这些正是 FSR4 已知 OC>64 列宽
  bug 的探针或 workaround 前旧计划（`probe_conv_*` 为设备探针矩阵），并非当前
  基准计划；当前测试计划 `fsr402_p36e2e/plan_64x40_p3.xkg`、`quantraw/plan_64x40.xkg`、
  `fsr402_e2e/.../e2e_64x40` 等均不被误伤。
- **改动文件**：
  - `tools/xmnpu_conv_geometry.py`：模块 docstring 更新；新增 `_width_pad_suggestion`
    并重排 `check_convsplit_geometry` 的 K=1 宽度检查，新增 K=1 `OC<=64` 安全类；
    `xmnpu_guard.py` / `xmnpu_preflight.py` 的 E_CONV_GEOMETRY 接入为 task-57 既有逻辑，
    本次无需改其代码（仅新增测试）。
  - `tools/test_xmnpu_guard.py::TestConvSplitGeometry.test_k1_width_alignment_rule`
    （行 1013）：K1 W56 OC128 / W28 OC256 / stride2 W28 / C=16 OC128 均 unsafe；
    W16/32/64 OC128、W56 OC64 safe；i8 触发几何 reason 后仍 unsafe；stride2 对齐走
    stride reason 而非 width alignment；plan 级 `validate_plan` 对 unsafe K1 返回
    不可豁免 `E_CONV_GEOMETRY`，safe K1 plans 通过。
  - `tools/test_xmnpu_preflight.py::TestConvGeometryGuard.test_k1_width_alignment_guard`
    （行 399）：preflight 对 K1 unsafe plans 报 `E_CONV_GEOMETRY`，W16/32/64 与 K1
    W56 OC64 plan PASS。
  - 本笔记 §9.21。未修改 `notes/xmnpu-conv-geometry.md`（其 §10 末行旧“第 211 行
    `KH==1 → safe` 规则已过时”的提示现应更新为已落地的 OC>64 规则；该文件不在
    task-65 的 writeScopes，留待其 owner/lead 更新或本笔记交叉引用）。
- **验证结果（无设备）**：
  - `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → **80/80 PASS**（旧 79 + 新 1）。
  - `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` → **22/22 PASS**（旧 21 + 新 1）。
  - `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**（36.0s）。
  - `tools/mlvenv/bin/python tools/xmnpu_preflight.py artifacts/xmnpu/fsr402_p36e2e/plan_320x240_p6.xkg --allow-waiver --summary`
    → **PASS**（unwaived_errors=0 unwaived_warnings=0 waived=566 missing=2）；
    该计划含 4 个 K1 H30 W40 C32 OC64 节点，`OC<=64` 安全类避免误伤。
- **已知假阳性/限制**：
  - 上述 6 个旧 FSR4 探针/tmp 计划里的 103 个 K1 OC>64 节点现被 hard 标记；它们是
    已知 bug 探针或 workaround 前计划，不建议作为通过基线；其中个别 H 很小或未
    实测的宽度组合也可能实际 PASS（保守误报，需重编而非豁免）。
  - `OW<=16` 的 K1 仍按任务/任务-54 判据直接 safe，但 FSR4 notes 记录
    `OC=128/C=16 W=12` 在 H≥90 可能 PASS/FAIL（H 依赖），`W=48` 在 H≤30 安全而
    H 更大未知；guard 不做 H 依赖细化，属于已知粗粒度限制。
  - `OC<=64` 的 K1 安全类依据 task-54 OC48/64 + FSR4 全部 OC≤64 探针；OC∈{1,2,4,8}
    小通道仍沿用 stock 硬约束放行，未被单独设备探针覆盖。
  - i8 整体仍未验证；K=1 i8 会先得到几何 reason（若 OC>64 且未对齐），随后仍被
    dtype 拒绝；stride≠1 的 f16 K=1 仍被 stride 拒绝（除未对齐几何 reason 优先）。
- **复现命令**：
  ```bash
  tools/mlvenv/bin/python tools/test_xmnpu_guard.py
  tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
  tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
  tools/mlvenv/bin/python tools/xmnpu_preflight.py artifacts/xmnpu/fsr402_p36e2e/plan_320x240_p6.xkg --allow-waiver --summary
  tools/mlvenv/bin/python - <<'PY'
  import xmnpu_conv_geometry as G
  for a in [(16,56,64,128),(28,28,128,256),(16,32,64,128),(16,56,64,64)]:
      print(a, G.check_convsplit_geometry('f16', *a[:2], a[2], a[3], 1, 1)[:1])
  PY
  ```

### 9.22 task-67：K=1 宽度对齐规则覆盖 OW≤16（stage4_conv2）与保守大-OC 拒绝（2026-12-21 23:55，P1-GUARD）

- **证据来源（不改主数据，只引用）**：`/tmp/conv_probe_kconv2/batch_K1big.json`（11 例）与
  `batch_K1big_b2.json`（7 例）的单节点真机探针；`/tmp/conv_probe_kconv2/run_q8.py`
  另测 Q8。几何均为 f16 K=1x1 pad=0 stride=1（P10 名字带 s2，但节点实际也是同几何），
  H 为行带高、W 为全分辨率宽（canonical conv 宽，`_smem` 不过 stride 下采样）。
  - **FAIL**：P1 H11 W14 C256 OC512（ndiff 42760/78848, max 452）、P5 H11 W14
    C256 OC384（max 164）、P9 H11 W14 C128 OC512（max 339）、P10 H11 W14 C256
    OC512、Q3 H12 W14 C128 OC512、Q4 H13 W14 C128 OC512、Q6 H14 W14 C128 OC512。
  - **PASS**：P2 H3 W14 C256 OC512、P3 H11 W14 C256 OC256、P4 H11 W14 C256 OC192、
    P7 H11 W13 C256 OC512、P8 H8 W16 C256 OC512、P11 H10 W14 C256 OC512、
    P12 H11 W14→16 C256 OC256、Q1 H11 W14 C256 OC320、Q2 H11 W14 C256 OC352、
    Q5 H11 W14 C256 OC448、Q7 H11 W15 C256 OC256、Q8 H10 W16 C256 OC512。
  - 探针在 OC 上非单调（W14 H11 时 OC192/256/320/352/448 PASS，OC384/512 FAIL）；
    根因由 kc-conv2 dump 定位为 stage4_conv2 最后一行输出写入权重 smem C-block0，
    污染 OC≥192（不是 NaN）。kc-conv2 23:34/23:41 消息把 W13/W15/W16 表述为“不通”
    与 raw JSON 不一致；lead 23:46 明确以 batch JSON 为准（P7/Q7 PASS）。guard 规则
    不依赖这些 PASS 点，仍按 fail-closed 保守拒绝。
- **规则（`tools/xmnpu_conv_geometry.py::check_convsplit_geometry`）**：
  - 早期 K=1 几何检查条件由 task-65 的
    `KH==1 && OC>64 && full-res OW>16 && OW%16!=0` 改为
    `dtype∈{f16,i8} && KH==1 && OC>64 && full-res OW%16!=0`：**不再要求 `OW>16`**，
    即 OW≤16 但未 16 对齐的 stage4_conv2（W14 OC512 H11）也会判 unsafe。full-res
    `OW0=W+2*pad-KW+1` 按 stride 下采样前计算（stage4 stride2: 逻辑 OW=7、full-res
    OW=14；stage3 stride2: W28 → full-res OW=28），stride≠1 时 reason 带
    `full-resolution output width before stride downsampling is OW=...`。
  - 该检查仍在 dtype/stride 拒绝之前：未对齐 K=1 的 i8 / stride2 节点先得到宽度
    几何诊断（随后仍被 dtype/stride 拒绝，不放行）。reason 明确标注
    `conservative/fail-closed`，并带 `_width_pad_suggestion`。
  - 安全类保留且顺序明确：f16 `KH==1 && OC<=64`（task-54/FSR4 OC≤64）→
    `OW<=16`（K≥3 单列 tile）→ `OW%16==0`（K=1 对齐宽，OC>64 仍须过 smem）→
    `C==16 || OC==16`（K≥3）。C=16 对 K=1/OC>64 非豁免（未对齐仍由早期检查拒绝）。
    `p5+p6+p7 < 0x80000`、C%16、OC 取整、方核、stride/dilation/group=1 等硬约束不变。
    例：H11 W16 C256 OC512 虽宽度对齐，但 smem=529088 ≥ 0x80000 仍拒绝；H10 W16
    C256 OC512（probe Q8 PASS）smem 可行且放行；H11 W14→16 C256 OC256 放行。
- **实现与测试改动**：
  - `tools/xmnpu_conv_geometry.py`：模块 docstring 增 task-67 说明；K=1 早期检查去掉
    `OW0>16` 限定；reason 增 task-67 stage4 证据与保守性说明；删除旧安全类的
    `OW>16` 前提；K=1 `OC<=64` 安全类显式保留。
  - `tools/test_xmnpu_guard.py::TestConvSplitGeometry.test_k1_oc_gt64_width_alignment_rule`
    （新增）：stage4 W14 OC512、H12/13/14、OC384、OC352、W13、W15 均 unsafe 且 reason
    含 `K=1`/`width alignment`/`conservative`；stride2 W14 带 `OW=14`+`stride=2`；
    W16/32/64、W14→16、OC64、K≥3 OW10、H11 W16 OC512 smem 边界、C=16/i8 均覆盖；
    plan 级 `E_CONV_GEOMETRY` 不可豁免，width_pad/对齐/OC64/K=3 单列 plan 通过。
  - `tools/test_xmnpu_preflight.py::TestConvGeometryGuard.test_k1_oc_gt64_width_guard`
    （新增）：preflight 硬错上述 unsafe plans（含 stage4 stride2、OC352/384、
    W13/W15），width_pad/对齐/OC64/K=3 plan PASS，H11 W16 OC512 仍 smem 拒绝。
  - `tools/xmnpu_guard.py` / `tools/xmnpu_preflight.py` **代码无需改**：task-57 已有
    `E_CONV_GEOMETRY` 解析/接入与不可豁免逻辑，本任务只更新几何规则、测试与本文档。
  - 本笔记 §9.22；未改 `notes/xmnpu-conv-geometry.md`（不在 task-67 写范围）。
    该文 §11 已由 kc-ir 于 2026-12-22 00:40 落盘（覆盖 task-67/69），记录
    squeeze conv21/24 K=3 根因、全 K≥1 右 pad 规则与 G1–G5 证据；§10 保留旧口径作为
    历史，后续以 §11 为准。本条落盘时点为 §11 之前，保留原始证据链。
- **扫描结果（104 个计划文件 = 77 `*.xkg` + 27 `*.plan`，全部 artifacts/xmnpu）**：
  - `E_CONV_GEOMETRY` 共 175 节点 / 15 文件，**全部是 K=1 宽度对齐（OC>64）**，且全部
    落在旧 FSR4 tmp/probe 计划：`fsr402_fast/tmp/probe_conv_grid/plan.xkg`(112)、
    `probe_conv_tall`(33)、`probe_conv_w`(14)、`fsr402_fast/tmp/480x360/plan.xkg`(2)、
    `960x544`(2)、`probe_ct/480x360_p09`(2)、`probe_p09_node`(2)、`probe_ct/320x240_p09`(1)、
    `320x240`(1)、`480x360_split/A`(1)、`64x40`(1)、`64x40diag`(1)、
    `fsr402_e2e_fast/tmp/fast_320x240/npu_fast`(1)、`fast_480x360/npu_fast/A`(1)、
    `fast_480x360_temporal3/npu_fast/A`(1)。相对 §9.21（103 节点/6 文件）新增
    72 节点/9 文件，主要是旧 tmp/probe 里 `OW≤16`（如 W8/12/28/40）但
    `K=1 OC=128` 的未对齐节点；这些是 FSR4 已知 bug 的探针或 workaround 前计划，
    不是当前基准计划。
  - 当前基准/回归计划预检仍 PASS：
    `fsr402_p36e2e/plan_320x240_p6.xkg` → waived=566 missing=2；
    `fsr402_p36e2e/plan_64x40_p3.xkg` → waived=566 missing=2；
    `fsr402_e2e/tmp/e2e_64x40/npu/plan.xkg` → waived=2635 missing=0；
    `quantraw/plan_64x40.xkg` → waived=304 missing=0（均 unwaived_errors=0）。
    旧 `fsr402_fast/tmp/probe_conv_w/plan.xkg` 预检因 14 条 `E_CONV_GEOMETRY` FAIL
    （符合预期，旧探针计划不应作为通过基线）。
- **验证（无设备；冻结解除后运行）**：
  - `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → **81/81 PASS**（80 + 新 1）。
  - `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` → **23/23 PASS**（22 + 新 1）。
  - `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**
    （35.7s）；`fsr402_fast` selftest 不含旧 tmp 计划的 guard 校验，未受 175 条影响。
- **已知保守误报/限制**：
  - 所有 `K=1 OC>64 OW%16!=0` 都拒绝，包括 raw 探针 PASS 的 P2/P3/P4/P7/P8/P11/P12/
    Q1/Q2/Q5/Q7/Q8（全在旧探针/旧 tmp 计划或测试用例中）。因此 E_CONV_GEOMETRY 为
    hard/non-waivable，旧计划必须重编（width_pad 或 OC≤64 重构）而不能靠白名单放行；
    当前基准计划无误伤。
  - H 依赖与非单调阈值未建模（不能证明某具体大 OC/小 H 形状安全）；选择 fail-closed
    是 task-67 的明确取舍。探针 W13/W15/W16、H≤10、OC≤352/448 的个别 PASS 不改变
    保守规则；kc-conv2 消息与 raw JSON 的差异以 lead 23:46 裁定和 raw JSON 为准。
  - 宽度对齐的 K=1 仍继续受 SMEM_LIMIT 约束；H11 W16 OC512 需行分带（如 H10 + 调整）
    而不是仅 width_pad；i8/非单位 stride 仍未验证（只增加早期几何诊断）。
- **复现命令**：
  ```bash
  tools/mlvenv/bin/python tools/test_xmnpu_guard.py
  tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
  tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
  tools/mlvenv/bin/python tools/xmnpu_preflight.py artifacts/xmnpu/fsr402_p36e2e/plan_320x240_p6.xkg --allow-waiver --summary
  tools/mlvenv/bin/python tools/xmnpu_preflight.py artifacts/xmnpu/fsr402_p36e2e/plan_64x40_p3.xkg --allow-waiver --summary
  tools/mlvenv/bin/python tools/xmnpu_preflight.py artifacts/xmnpu/fsr402_fast/tmp/probe_conv_w/plan.xkg --allow-waiver --summary
  tools/mlvenv/bin/python - <<'PY'
  import glob, sys
  sys.path.insert(0, 'tools')
  import xmnpu_guard as G
  plans = sorted(set(glob.glob('artifacts/xmnpu/**/*.xkg', recursive=True)) |
                 set(glob.glob('artifacts/xmnpu/**/*.plan', recursive=True)))
  hits = 0; files = 0
  for p in plans:
      fs = [f for f in G.validate_plan(p, strict=True, waiver=True).findings
            if f.code == 'E_CONV_GEOMETRY' and f.severity == 'ERROR']
      if fs: files += 1; hits += len(fs)
  print('plans', len(plans), 'files', files, 'nodes', hits)  # 104 15 175
  PY
  ```

### 9.23 task-68 / kc-elem task-59 TileIR wide 2 个 ELF 的复核与入册；v2b 备注同步（离线，2026-12-22 00:12）

**范围与做法**：复核 `artifacts/xmnpu/tileir/wide/` 两个新 ELF（kc-elem task-59，>64 宽的
TileIR v1/v2 配方），按 task-45/48/60 的 exact-SHA 流程入 `REVIEWED_P1_ELF_SHA256`；
同时按 lead m05565 同步 v2b 8 条的白名单 reason 与 §9.19（真机已 8/8 PASS）。未触设备、
未改 artifacts、未改 `xmnpu_preflight.py` 或模板契约实现。写范围：
`tools/xmnpu_guard.py`、`tools/test_xmnpu_guard.py`、`notes/xmnpu-guard.md`。

**证据（kc-elem m05456/m05481 + 独立核验）**：
- `artifacts/xmnpu/tileir/wide/tile_dbd4f042642e.elf`：sha256
  `71256a94120dd74027b562e73681a788f3e5f2e0be1551038e170abb5765d961`，2472B，
  1 kernel `tile_dbd4f04264`，text 144 words，presave=9，case
  `wide_c30_f32_affine_relu_800`；device plan `.../wide_c30_f32_affine_relu_800/plan.xkg`
  sha `d8cf571a3afdd5fa…`。
- `artifacts/xmnpu/tileir/wide/tile_755d2fda1724.elf`：sha256
  `4d0c1f0029ee6a1e8780ac2467fee0287b032d4ff8b8b5f36fce00e0ddfe6969`，2472B，
  1 kernel `tile_755d2fda17`，text 144 words，presave=0，case
  `wide_c31_rowparam_f16_u8_1100`；device plan
  `.../wide_c31_rowparam_f16_u8_1100/plan.xkg` sha `8540e61156c76333…`。
- `manifest.json`：count=2，`checks.local=51/51 PASS (all cases incl 2 wide + local-wide
  structural checks)`，`checks.device=NOT RUN: guard review (new wide ELFs) + lead approval
  pending`（历史状态，本次未改）。
- 独立重 emit：`tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --emit-wide
  /tmp/kc_guard_wide_repro` 两 ELF 与 artifacts 逐字节一致（re-emitted 2/2 byte-identical）；
  device 目录 plan 的 ELF 引用与 SHA 均能解析。
- c30：入册前 plain `--allow-waiver` 的 hard findings 仅为 policy 类
  `ISA_CTRL_UNVERIFIED(d4c/06 x2)` + `ISA_SYNC_UNVERIFIED x9`（加 CFG INFO）；
  body 24 words、presave 9、stock prefix/suffix；`--template-policy` 通过（errors=0，
  waived=11）。c31：入册前 plain policy-only findings 为 `d4c/06 x2` + `ISA_SYNC x11`；
  **但 `--template-policy` 仍 FAIL 9 个 `TEMPLATE_*`**（及 policy WARN）——body 33 words、
  presave 0；kc-elem 更正此前“两 plan 均 PASS”：c31 差异 idx23 `756/0c`、idx25 `d40/00`
  NOP、混合 load b4 `0x50/0x0`、f16-in + f32-rowparam + u8-out（`a20 b4=0x30`）；
  属 v1 pointwise 模板 grammar 之外的新 recipe，不扩展模板契约（后续需要时另立 task）。

**改动**：
- `tools/xmnpu_guard.py`：`REVIEWED_P1_ELF_SHA256` 在 v2b 8 条之后、v2c REVOKED 段之前
  增加注释块与 2 条 SHA。reason 明确：路径、size=2472、1 kernel、text 144 words、
  presave 9/0、re-emitted byte-identical、`local --local-only 51/51 PASS`、
  `device NOT RUN (pending lead approval)`、cases、policy-only findings、
  `notes/xmnpu-guard.md §9.23`；c30 另记 `template-policy passes`，c31 另记
  `plain --allow-waiver PASS but --template-policy still TEMPLATE_* (f16-in+f32-rowparam+u8-out
  recipe outside v1 template grammar; 756/0c, d40/00 NOP, mixed load b4)`。
  `BASELINE_ELF_SHA256` 自动并入。
  v2b 8 条 reason 按 lead m05565 从 `device NOT RUN (offline-only, pending lead approval)`
  同步为 `kc-elem device --device-only --include-v2b 8/8 bit-exact PASS (2026-12-21
  22:04-22:06)`（见 §9.19；`notes/xmnpu-tileir-v2b.md` §4 为真机证据）。
- `tools/test_xmnpu_guard.py`：新增 `test_reviewed_p1_tileir_wide_elfs`（2 个 ELF）：核对
  manifest count/task/local/device 历史字段、SHA/bytes/funcs/cases、REVIEWED/BASELINE 成员、
  reason tokens、strict+waiver 下 c30 `(sync=9, ctrl=2), ok, waived=11`、c31
  `(sync=11, ctrl=2), ok, waived=13`；no-waiver 仅 `ISA_SYNC_UNVERIFIED`/`ISA_CTRL_UNVERIFIED`；
  c30 `template_policy=True` PASS、c31 FAIL 且 codes 为
  `{TEMPLATE_OP, TEMPLATE_CONTROL, TEMPLATE_BODY, TEMPLATE_SYNC}`；两 device plan
  `validate_plan(strict=True, waiver=True)` PASS、waived 11/13。同时更新
  `test_reviewed_p1_tileir_v2b_elfs` 的 reason token 为真机 PASS 证据（manifest 的
  device 字段仍断言历史 `NOT RUN`，注明预真机记录）。
- `notes/xmnpu-guard.md`：§9.19 同步真机 8/8 PASS（保留离线复核历史与 manifest NOT RUN
  说明）；本 §9.23。

**验证（无设备）**：
- `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → **82/82 PASS**（原 81 + wide 1；
  v2b 用例更新后仍过）。
- `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` → **23/23 PASS**。
- `tools/mlvenv/bin/python tools/xmnpu_preflight.py artifacts/xmnpu/tileir/wide/device
  --allow-waiver --summary` → **PASS**（targets=4 plans=2 elfs=2 unwaived_errors=0
  unwaived_warnings=0 waived=48 missing=0；c30 plan/ELF waived=11，c31 plan/ELF waived=13）。
- 同上加 `--template-policy` → **FAIL**（unwaived_errors=4；c30 PASS；c31 plan errors=4、
  ELF errors=9，codes 为 `TEMPLATE_OP/BODY/SYNC/CONTROL` 各 1 去重聚合；waived=48 不变）。
  即 `--template-policy` 对 c31 仍 fail-closed，这是 c31 结构确不在 v1 模板 grammar 的
  真实诊断，不是误报；默认（不带 `--template-policy`）行为不受影响。
- `tools/mlvenv/bin/python tools/xmnpu_guard.py template
  artifacts/xmnpu/tileir/wide/tile_dbd4f042642e.elf --contract tileir_pointwise_v1 --summary`
  → **PASS**（strict=True errors=0 warnings=11 infos=1 waived=11；policy 字段显示
  `template-policy:tileir_pointwise_v1 structural contract`）。同命令对
  `tile_755d2fda1724.elf` → **FAIL**（errors=9 warnings=13 waived=13）。注意 `template`
  子命令未显式 `--contract` 时按 SHA 查找合同会报 `TEMPLATE_SHA_UNKNOWN`，这是既有 CLI
  语义；该子命令需用 `--contract tileir_pointwise_v1`。`--template-policy` 是
  `elf`/`plan`/scan 与 `xmnpu_preflight.py` 的 opt-in 结构策略（走
  `validate_elf(template_policy=True)` / `_validate_elf_with_template_policy`），在
  `template` 子命令中不参与合同选择。

**豁免依据与边界**：
- 两个 SHA 均为 exact-SHA 入册；白名单只把已复核的 policy findings
  （`ISA_CTRL_UNVERIFIED` d4c/06、`ISA_SYNC_UNVERIFIED` stock/TMA sync）降级为 waived WARN，
  不放行任何未知 opcode/b4、CFG/ABI/TMA hard 规则或其它文件；任何字节改动/新 SHA 仍
  fail-closed，除非走模板结构合同（c30 可通过 `tileir_pointwise_v1`；c31 不能）。
- 初始状态为离线复核，`device NOT RUN`（manifest/reason 已记录），真机尚未验证；
  白名单 reason 的 `device NOT RUN (pending lead approval)` 在 lead 放行并实跑后需像 v2b
  一样同步更新。守卫仍不证明数值正确性或真机权限/语义。
- c31 的 `--template-policy` FAIL 是已知模板覆盖缺口（f16-in + f32-rowparam + u8-out、
  mixed load b4、756/0c、d40/00 NOP），保留为 ERROR 且不可通过 SHA 白名单豁免
  （默认路径可用 exact-SHA waiver；开启 `--template-policy` 时应由模板扩展解决，而不是
  调宽 grammar）。
- lead m05565 ② 新规则（squeezenet conv24 K3 W13→NaN、kc-ir 后续删 `OW<=16 and KH!=1`
  豁免）目前仅待 kc-conv2 二次确认；本 task 未改 task-67 规则。

**复现命令**：
```bash
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python tools/xmnpu_preflight.py artifacts/xmnpu/tileir/wide/device --allow-waiver --summary
tools/mlvenv/bin/python tools/xmnpu_preflight.py artifacts/xmnpu/tileir/wide/device --allow-waiver --template-policy --summary
tools/mlvenv/bin/python tools/xmnpu_guard.py template artifacts/xmnpu/tileir/wide/tile_dbd4f042642e.elf --contract tileir_pointwise_v1 --summary
tools/mlvenv/bin/python tools/xmnpu_guard.py template artifacts/xmnpu/tileir/wide/tile_755d2fda1724.elf --contract tileir_pointwise_v1 --summary
tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --emit-wide /tmp/kc_guard_wide_repro
```

### 9.24 task-69：K≥1 未对齐宽度统一守卫与取消 OW≤16 豁免（2026-12-22，P1-GUARD）

**范围与结论**：本 task 修改 `tools/xmnpu_conv_geometry.py`（规则本体）与
`tools/test_xmnpu_guard.py` / `tools/test_xmnpu_preflight.py`（正负例）；`xmnpu_guard.py`
与 `xmnpu_preflight.py` 无需改动（现有 `validate_plan` 节点解析调用
`check_convsplit_geometry`，`E_CONV_GEOMETRY` 为 hard/non-waivable，见
`tools/xmnpu_guard.py:5715`）。本 §9.24 取代 §9.17/§9.21/§9.22 的安全类部分，旧节
保留历史证据。未触设备、未改 artifacts、未 git 提交。

**证据**（kc-conv2 2026-12-22，消息 m05618 + 独立校验；详细数据以 JSON 为准）：
- squeeze11 conv21：`H=13 W=13 C=64 OC=256 K=3 pad=1`（G2）单节点真机
  `ndiff=15646/43264=36.2%`、`max_abs=1056`、输出含 NaN；坏块为 8 行×16 OC 块：
  `r0_c0_o{8,9,10,12,13,14}`、`r1_c0_o{7..15}`（`probe_G.json`，路径
  `/tmp/xmnpu_conv2_work/probe_G/probe_G.json`；同目录 `G1..G5/plan.xkg`）。
- probe_G.json 五例（脚本 `/tmp/xmnpu_conv2_work/probe_G.py`）：
  - G1 `H13 W13 C48 OC192 K3 p1`：`smem=255488`、`exact=true`（原始 PASS，但被统一
    `OC>64 & OW%16!=0` 规则保守拒绝；见“假阳性/例外”）。
  - G2 `H13 W13 C64 OC256 K3 p1`：`smem=412160`、`exact=false`、`ndiff=15646`、
    `max_abs=1056`。
  - G3 `H13 W13 C64 OC256 K3 p1 padW16`（逻辑 W13、物理 W16）：`smem=462848`、
    `exact=true`；G4 `H13 W16 C64 OC256 K3 p1`（全分辨率 W16）：`exact=true`。
  - G5 `H13 W13 C64 OC64 K3 p1`：`smem=131072`、`exact=true`。
- K1 探针 JSON（`/tmp/conv_probe_kconv2/batch_K1big.json`、
  `batch_K1big_b2.json`，lead m05363 校准、勿再用“W13/W15/W16 不通”的歧义表述）：
  `P7_h11w13c256oc512k1` exact PASS、`Q5_h11w14c256oc448k1` exact PASS、
  `Q7_h11w15c256oc256k1` exact PASS、`P12_h11w14->16c256oc256k1` exact PASS、
  `Q2_h11w14c256oc352k1` exact PASS；这些 raw PASS 的未对齐 OC>64 形状仍按本规则
  保守拒绝。
- 参考笔记：`notes/xmnpu-conv-geometry.md` §5（旧 task-54 矩阵）、§9（squeeze 首 NaN
  归因）、§10（K=1 dump 实证与修复）、**§11（kc-ir 2026-12-22 00:40 落盘）**。§11 记录
  squeeze conv21/24 K=3 根因与全 K≥1 右 pad 规则：G1（C48 OC192 W13 K3 p1）raw device
  PASS 但 guard 仍按 `OC>64 & OW0%16!=0` 保守拒绝（**不能写成 G1 FAIL**）；G2（C64
  OC256）FAIL ndiff=15646/43264=36.2%、max_abs=1056；G3/G4/G5 PASS；G3/G4 的
  pad 路径已验证。raw 证据 `/tmp/xmnpu_conv2_work/probe_G/probe_G.json`。

**规则**（`tools/xmnpu_conv_geometry.py:53-83` docstring、`:265-416`）：
1. 既有硬约束保留：方核、`C%16==0`、`OC in {1,2,4,8}` 或 `OC%16==0`、
   `stride=dilation=group=1`、`p5+p6+p7 < 0x80000`，以及 f16/i8 之外的 dtype
   未验证拒绝（i8 仍未被 task-54 矩阵覆盖，最终 `dtype!=f16` 仍拒绝）。
2. **统一宽度规则**：`K>=1`（含 K=1）时用 convgen 的**全分辨率**（unit-stride）
   输出宽度 `OW0 = (W + 2*pad - KW + 1)`（**忽略 stride**；convgen 在 downsample
   copy2d 前执行该宽度，例 resnet `stage3_conv2` W=28 stride2 逻辑 OW=14、全分辨率
   OW0=28）。若 `dtype_s in ("f16","i8")` 且 `OC>64` 且 `OW0%16!=0` →
   `unsafe`（plan 级 `E_CONV_GEOMETRY`）。该早期规则位于 dtype/stride 拒绝之前，保证
   未对齐的 K1/i8 节点先得到几何诊断。
3. 诊断：K=1 保留 task-65/67 的 K1 width 文案，并把探针证据改为按 JSON 的
   `P7 W13 OC512 / Q5 W14 OC448 / Q7 W15 OC256 / P12 pad W14->16` exact PASS 与
   `conservative/fail-closed`；K>=2 文案引用 task-69 squeeze11 conv21 G2
   `36.2% ndiff/max_abs=1056/NaN`、G3/G4/G5、G1 保守拒绝和“OW<=16 exemption is
   removed for OC>64; C=16/OC=16 is not an exception”。两者都调用
   `_width_pad_suggestion`（`W' = W + (16 - OW0%16)%16`，建议 copy2d slice 回 OW；
   含 stride 说明与 smem 不足时的行带提示）。
4. 已验证安全类（保守）：`OW%16==0`；`K=1 & OC<=64`；`K>=2 & OW<=16 & OC<=64`
   （task-54 单列矩阵 + task-69 G5 `C64 OC64 W13 K3`）；`C==16 or OC==16` 仅
   `OC<=64`（task-54 样本；C=16 对 OC>64 未对齐**不是**例外）。其余 f16
   `K>=2, OW>16, OW%16!=0`（OC<=64）仍由既有 generic unsafe 分支拒绝。规则保守、
   未证明所有 C/K 组合安全（G1 及若干 task-54 raw PASS 仍被拒）。

**测试与验证（全部主机，无设备）**：
- `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → **83 tests OK**
  （新增 `test_k_ge2_oc_gt64_width_alignment_rule`：G2 FAIL+token、G1 保守 FAIL、
  G3/G4/G5 PASS、OC64/OC96 W10、C16 OC128 拒绝、plan 级 E_CONV_GEOMETRY；K1 用例与
  `SAFE_CASES`/`UNSAFE_CASES` 回归通过）。
- `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` → **24 tests OK**
  （新增 `test_k_ge2_oc_gt64_width_guard`：sq_conv21/sq_g1 fail E_CONV_GEOMETRY；
  sq_g3_pad16/sq_g4_w16/sq_g5_oc64/sq_aligned_oc128 pass；strict=False 仍 hard reject）。
- `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**
  （total 34.7s，FAILS []）。
- 新重编模型计划（`/tmp/xmnpu_conv2_work/local_*`，kc-conv2 2026-12-22 00:24 落盘；
  `validate_plan(strict=True, waiver=True, elf_root=<dir>/elfs)`）：8/8
  `ok, errors=0, E_CONV_GEOMETRY=0`：
  `mnist 5c650c473905…`、`emotion_ferplus feb347374a09…`、
  `super_resolution baa804278ab7…`、`resnet18_v2 1c7db427d821…`、
  `squeezenet11 8629fa11a099…`、`mobilenetv2 04a6102f86d8…`、
  `densenet121 1972129af7f5…`、`tinyyolov2 25dc00342b1e…`（均 `local ok=true`，
  `conv_width_pad` 计数分别 2/0/0/7/24/30/118/3；这些 plan 暂在 `/tmp`，artifacts
  目录尚无重编后的模型 plan）。这覆盖 lead 所称“当前 6 模型新计划 0 误伤”（实际 8 个
  local 计划均 0）。
- probe_G 单独校验：`G1/G2 E_CONV_GEOMETRY=1`，`G3/G4/G5 E_CONV_GEOMETRY=0`
  （另有 `PLAN_ELF_UNRESOLVED` 仅因 probe plan 的 ELF 引用不在 artifacts 解析根，
  非几何 finding）。
- 全量 artifacts 扫描（104 plans，`strict=True, waiver=True`）：**15 个文件 /
  175 个节点** 仍报 `E_CONV_GEOMETRY`（全部为旧 FSR4 tmp/probe 计划，无新模型 plan）：
  `fsr402_fast/tmp/probe_conv_grid` 112、`probe_conv_tall` 33、`probe_conv_w` 14；
  `fsr402_fast/tmp/320x240` 1、`480x360` 2、`480x360_split/A` 1、`64x40` 1、
  `64x40diag` 1、`960x544` 2、`probe_ct/320x240_p09` 1、`probe_ct/480x360_p09` 2、
  `probe_p09_node` 2；`fsr402_e2e_fast/tmp/fast_320x240/npu_fast` 1、
  `fast_480x360/npu_fast/A` 1、`fast_480x360_temporal3/npu_fast/A` 1。
  这些计划均为历史实验产物，不随 task-69 修复自动重编；不下调为 waiver（保持
  fail-closed）。

**假阳性 / 例外（有意保守，非缺陷）**：
- G1 `C48 OC192 W13 K3 p1` raw device exact PASS，但落在统一
  `OC>64 & OW0%16!=0` 规则内，被保守拒绝；诊断明确写 “G1 … is conservatively
  rejected by the OC>64 rule”。
- K1 未对齐 OC>64 的 raw PASS（`P7 W13 OC512`、`Q5 W14 OC448`、`Q7 W15 OC256`、
  `P12 pad`、`Q2 W14 OC352` 等 JSON 证据）同样保守拒绝；K1 文案已改为引用 JSON
  而非笼统的“W13/W15/W16”表述。若后续需要放行这些 shape，应先扩展真机证据矩阵再
  修改规则，不要用 SHA waiver 放宽（`E_CONV_GEOMETRY` 本身不可豁免）。
- `i8` / `stride>1` 仍最终按未验证拒绝；其中未对齐 OC>64 的节点会先给出几何诊断。
- 既有 FSR4 `tmp/probe` 旧计划仍被扫出（见上）；它们不是当前模型产物，不在本 task
  写范围（未改 artifacts），也不应加入任何模型基线豁免。
- `--allow-waiver` 对 `E_CONV_GEOMETRY` 无效（hard）；通过 `--lax` 也不放行
  hard rule（测试覆盖 strict=False 仍 FAIL）。

**复现命令**：
```bash
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py

# probe_G 单节点（G1/G2 FAIL；G3/G4/G5 几何通过）
tools/mlvenv/bin/python tools/xmnpu_guard.py plan \
  /tmp/xmnpu_conv2_work/probe_G/G2_h13w13c64oc256k3p1/plan.xkg --summary

# 所有重编 local 模型计划（需 --elf-root 指向各自 elfs/；期望 0 ERROR）
tools/mlvenv/bin/python - <<'PY'
import glob, os, sys
sys.path.insert(0, 'tools')
import xmnpu_guard as G
for p in sorted(glob.glob('/tmp/xmnpu_conv2_work/local_*/plan.xkg')):
    d = os.path.dirname(p)
    r = G.validate_plan(p, strict=True, waiver=True,
                        elf_root=os.path.join(d, 'elfs'))
    geom = [f for f in r.findings if f.code == 'E_CONV_GEOMETRY']
    print(os.path.basename(d), 'ok' if r.ok else 'FAIL',
          'errors', sum(f.severity == 'ERROR' for f in r.findings),
          'geom', len(geom))
PY

# artifacts 全量扫描（期望仅 15 个旧 tmp/probe 文件，175 E_CONV_GEOMETRY）
tools/mlvenv/bin/python - <<'PY'
import glob, sys
sys.path.insert(0, 'tools')
import xmnpu_guard as G
plans = sorted(set(glob.glob('artifacts/xmnpu/**/*.xkg', recursive=True)) |
               set(glob.glob('artifacts/xmnpu/**/*.plan', recursive=True)))
hits = 0
for p in plans:
    r = G.validate_plan(p, strict=True, waiver=True)
    n = sum(f.code == 'E_CONV_GEOMETRY' and f.severity == 'ERROR'
            for f in r.findings)
    if n:
        hits += n
        print(n, p)
print('plans', len(plans), 'nodes', hits)
PY
```

### 9.24.1 task-70：大图单次 instantiate 上限告警与自动分段联动（2026-12-22，P1-GUARD）

**背景与证据**：
- `notes/xmnpu-fsr402-fast.md` §9.1：libxnumd 单次 `midaGraphInstantiate` 的实测边界——
  compiled 7081 节点 / 1,622,452 arg-bytes OK，7082 节点 / 1,622,560 arg-bytes FAIL；
  纯合成 8000 节点单 buffer OK、多 buffer 6000 节点即崩（多资源上限叠加，不做单点
  归因）。最稳单次 instantiate 节点数为 ≤3000。
- 旧 runner 在 graph inspection 对 n=11020 分配 1.94 GB 导致 SIGABRT，已加
  `--no-inspect` 门控与 `--split-nodes N` 分片 instantiate（md5
  `2397e51c6ce0a74816c788c504407415`）；`tools/xmnpu_e2e_model.py:2244-2247`
  在 `plan_node_count > 4096` 时自动设 `split_nodes=3000`，`:2324` 追加
  `--split-nodes 3000 --no-inspect`。大 plan 本身合法，但必须分段执行。

**规则**（`tools/xmnpu_guard.py`）：
- 常量：`PLAN_LARGE_INSTANTIATE_THRESHOLD = 4096`、
  `PLAN_SINGLE_INSTANTIATE_OBSERVED_MAX_NODES = 7081`、
  `PLAN_SINGLE_INSTANTIATE_OBSERVED_MAX_ARGBYTES = 1622452`；`PLAN_LARGE_INSTANTIATE`
  属于 `NONWAIVABLE_CODES`（仅不可豁免，不改变 severity）。
- `validate_plan` 在解析节点后、重复 id 等检查前，`len(nodes) > 4096` 报
  `WARN PLAN_LARGE_INSTANTIATE`（non-blocking，不因 `--allow-waiver` 或 baseline SHA
  被豁免；≤4096 静默）。消息给出节点数、4096 阈值、observed 7081/1,622,452 与
  7082/1,622,560 边界；>7081 时明确写“exceeds observed libxnumd single-instantiate
  limit … a single midaGraphInstantiate will fail”，并提示 runner
  `xmnpu_e2e_model.py` 的 `--split-nodes 3000 --no-inspect` 规避。
- 与 preflight 联动：默认 `--allow-waiver` 下仍 `ok=True`（WARN 不阻断）；
  `--fail-on-warn` 时未豁免 WARN 令 CLI 返回 1（不是把 WARN 变成 ERROR）。

**测试与回归**：
- `tools/test_xmnpu_guard.py::TestLargePlanAdvisory` 4 项：常量；4096 节点无 WARN 且
  `ok=True`；4097 节点 `ok=True`、`errors=[]`、未豁免 WARN、消息含
  `above the 4096-node auto-split threshold`/`split-nodes 3000`；7082 节点消息含
  `exceeds observed libxnumd single-instantiate limit`、7081/1622452 与 7082/1,622,560。
- `tools/test_xmnpu_preflight.py::TestTask70T71Advisories` 中 2 项：
  `test_large_plan_4096_silent`、`test_large_plan_4097_warns_and_fail_on_warn_cli`
  （默认 CLI rc=0 且 PASS，`--fail-on-warn` rc=1 且 FAIL/`Unwaived WARN codes`）。
- 全套：guard **114/114 PASS**，preflight **35/35 PASS**（host-only）。
- 回归：`artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**；
  `tools/test_xmnpu_e2e_model.py` → **27/27 PASS**（task-70 描述所写 26/26 为旧计数，
  当前实际 27 项；均 host-only）。

**假阳性 / 例外 / 限制**：
- 合法大图（>4096 节点）不会被硬拒绝；只在没有分段能力或单次 instantiate 时才会在
  设备侧失败。`--fail-on-warn` 是 CI/放行策略开关，不属于默认硬错误。
- 4096/7081 是经验边界而非精确容量证明：节点数之外还有 arg-bytes、buffer 数等资源，
  多 buffer 合成 6000 节点也可崩（§9.1）；故 WARN 不能当作“已安全”的证书。
- 本规则不改变/不重写 plan，也不自动加 `--split-nodes`；实际分段由 runner/e2e 负责。
- `notes/xmnpu-runner.md` 已补“单次 instantiate 上限与自动分段”小节（与本条一致）。

**复现命令**：
```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python - <<'PY'
import sys
sys.path.insert(0, 'tools')
import xmnpu_guard as G
for n in (4096, 4097, 7082):
    txt = "buf in 4096 in\nbuf zout 4096 out\n" + "".join(
        "node z%d asm_kernels.elf zeroKernel arg=ptr:zout arg=ptr:in arg=u64:300\n" % i
        for i in range(n))
    p = '/tmp/large_%d.plan' % n
    open(p, 'w').write(txt)
    r = G.validate_plan(p, strict=True, waiver=True)
    print(n, r.ok, r.codes())
PY
tools/mlvenv/bin/python tools/xmnpu_preflight.py /tmp/large_4097.plan \
  --allow-waiver --summary
tools/mlvenv/bin/python tools/xmnpu_preflight.py /tmp/large_4097.plan \
  --allow-waiver --fail-on-warn --summary   # rc=1（预期）
```

### 9.25 task-71：stock `gather*TmaSt` 线程块 / K 上限 fail-closed 守卫（2026-12-22，P1-GUARD）

**背景与证据**：
- `notes/xmnpu-mvs-probe.md` §2.1：stock gather 探针 K=63/64 PASS；K=65（ndiff
  1037/1040）、K=66、K=80、K=96、K=128 FAIL；split-block 变体 `k65_by64`、`k66_by64`、
  `k128_by64`、`k128_by32` 同样 FAIL。判读：gather 内核 Y(K) 上限 64，且没有沿 K 的
  循环，把 `block_y` 压到 64 不能使 K>64 安全。
- `notes/xmnpu-lowering.md` §12：tinyyolov2 旧 plan `25dc00342b1e…`（9916 nodes）首段
  835 个 `gatherHalfTmaSt` 为 `block=32,112,1`、K=112（3584 线程），命中该失败模式；
  根因 `_POOL_GATHER_K_MAX=112`；修为 64 后新 plan `ba3db60e8170eb07`（12,250 nodes）
  gather K>64=0。
- `tools/xmnpu_graph_compiler.py` GATHER_SPEC 生成 11 个参数：3 个 TMA/VA 描述符
  + 8 个 u32（顺序 outer, inner, K, D, inner, K, 1, 1），K 位于 u32 索引 2 与 5；
  stock launch 为 `block={32,K,1}`（K=64 时 2048 线程）、`shared=0x20000`。

**规则**（`tools/xmnpu_guard.py`）：
- `E_GATHER_THREADS` 为 hard（`NONWAIVABLE_CODES`），由 `validate_plan` 在节点循环
  最前（convSplitHW 规则之前、ELF 解析之前）执行，故不依赖 ELF/alias/waiver：
  `_is_gather_tma_kernel(kernel)`（`startswith("gather") and endswith("TmaSt")`）命中后，
  `_gather_tma_limit_reasons(kernel, args, block)` 在以下任一条件报错：
  1. `block_x*block_y*block_z > 2048`；
  2. `block_y > 64`；
  3. u32 参数无法解析、或不足 6 个（无法证明 8 槽 ABI 的 K<=64）；
  4. u32 槽 2 或槽 5 的值 >64。
  常量：`GATHER_TMA_MAX_BLOCK_THREADS=2048`、`GATHER_TMA_MAX_BLOCK_Y=64`、
  `GATHER_TMA_MAX_K=64`、`GATHER_TMA_K_U32_SLOTS=(2,5)`。
- 报错消息含超限原因、安全包络 `block={32,K,1} with K<=64` 及
  `notes/xmnpu-mvs-probe.md §2.1` / `notes/xmnpu-guard.md §9.25` 引用。
- `host_constraints` 的 `_host_plan_nodes` 现在保留 `arg=` 列表；plan 分支用同一
  helper 报 `HOST_GATHER_THREADS`（host 命名空间，fail-closed 同样不可豁免）。
- `xmnpu_preflight.py` 直接复用 `validate_plan`，因此默认 preflight、`--allow-waiver`、
  `--lax` 下 `E_GATHER_THREADS` 都保持 ERROR/FAIL；测试另验 host helper。

**测试与回归**：
- `tools/test_xmnpu_guard.py::TestGatherThreadGuard` 7 项：k64/k63 真实 plan 通过
  （plan + host）；k65/k66/k65_by64/k66_by64/k80_by64/k128_by64/k128_by32 负例拒绝；
  synthetic K=112/block 32,112,1（tinyyolov2 形态，消息含 3584 threads）与 K=65、
  block_y=64 split 变体拒绝；threads/block_y 边界（32×65、65×32 拒绝；64×32 通过）；
  8 个 `gather*TmaSt` kernel 名覆盖；缺 u32/4 个 u32/不可解析 u32 fail-closed；
  `host_constraints` K=112 报 `HOST_GATHER_THREADS`、K=64 通过；非法族名不被误匹配。
- `tools/test_xmnpu_preflight.py::TestTask70T71Advisories` 中 3 项：k63/k64 preflight
  PASS；7 个 K>64 probe + `fsr402_ct2d_probe/ct2d.plan` FAIL；synthetic K=112 CLI
  rc=1、`--lax` 仍 FAIL、host 检查拒。
- 既有测试更新：`TestBaselinePlans` 的 baseline PASS 列表移除 `P_CT2D`；
  `test_ct2d_quota_policy` 改为断言 `E_GATHER_THREADS` ERROR 且 `ABI_QUOTA_PU1` WARN
  仍被豁免；`test_host_baseline_ct2d_warning` 改为断言 `HOST_GATHER_THREADS` violation。
- 全套：guard **114/114 PASS**，preflight **35/35 PASS**（host-only）。
- artifacts 扫描（106 个 plan）：9 个 plan / 9 个节点命中，全为已知负例/探针：
  `fsr402_ct2d_probe/ct2d.plan`（K=128）与
  `fsr402_gather_kprobe/{k65,k66,k65_by64,k66_by64,k80_by64,k128_by32,k128_by64,k128_by64_dy2}`
  各 1；合法 plan 中 gather 最大 K=64；tinyyolov2 旧失败 plan 不在 artifacts 中。

**假阳性 / 例外 / 限制**：
- K=65+ 的 probe/负例 plan 被拒是**预期行为**（它们本来就是设备失败证据），不是回归；
  不要为它们加白名单/豁免。
- 规则只检查 launch 包络（threads、block_y、K 参数），不检查 gather 内核 ELF 内部
  语义或其他 kernel；非 `gather*TmaSt` 内核不受本规则影响。
- 对 `block={32,K,1}` 之外但满足 threads<=2048、block_y<=64、K<=64 的 block 也放行，
  因为 fail-closed 只覆盖已知危险包络；若后续真机证实这些 block 形态不安全，再收紧规则
  并补负例，不能放宽 K/线程上限。
- 本规则未改 artifacts、图编译器、内核或 runner；只改 guard/host + 测试 + 文档。

**复现命令**：
```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/xmnpu_guard.py plan \
  artifacts/xmnpu/fsr402_ct2d_probe/ct2d.plan --summary   # 预期 FAIL E_GATHER_THREADS
tools/mlvenv/bin/python tools/xmnpu_guard.py plan \
  artifacts/xmnpu/fsr402_gather_kprobe/k64/plan.xkg --summary  # 预期 PASS
tools/mlvenv/bin/python tools/xmnpu_guard.py host \
  artifacts/xmnpu/fsr402_ct2d_probe/ct2d.plan --json       # 预期 HOST_GATHER_THREADS
tools/mlvenv/bin/python tools/xmnpu_preflight.py \
  artifacts/xmnpu/fsr402_gather_kprobe/k65/plan.xkg \
  --allow-waiver --summary                                 # 预期 rc=1 E_GATHER_THREADS
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
```

### 9.26 task-72：动态 `elem_*.elf` 的 builder provenance（fail-closed，2026-12-22 02:35–02:53，P1-GUARD）

**背景与威胁模型**：googlenet 原型用 `xmnpu_elem.py` / `xmnpu_kernels_elem.py`
把逐元素 fma 链改为 512-lane `ElemAffineF32Kernel`，图编译器按图内首次出现顺序
把任意配置集合合并成一个动态 ELF `elem_<8hex>.elf`（`0x6c`… 由 `KE.kernel_name`
的 md5 配置哈希命名）。这类 ELF 的 stock DemoAdd prefix/suffix 会触发既有
`ISA_CTRL_UNVERIFIED d4c/06 ×2/kernel`、`ISA_SYNC_UNVERIFIED ×9/kernel` 策略 finding；
若为每个组合登记 SHA 既不可维护也会把“任意伪造字节”与合法 builder 输出混为一谈。
task-72 改为**程序化 provenance 校验**：只有能由 `KE.build_elf_bytes` 逐字节重建的
`elem_*.elf` 才自动获得既有 stock policy findings 的 waiver；不新增任何 SHA 白名单。
不改 `xmnpu_kernels_elem.py` / artifacts / preflight 代码（preflight 自动受益于
`validate_plan`→`validate_elf(waiver=...)` 的既有路径），不触设备。

**实现（`tools/xmnpu_guard.py`）**：
- `NONWAIVABLE_CODES` 新增 `ELF_ELEM_PROVENANCE_MISMATCH`（`xmnpu_guard.py:871`）；
  该 finding 在 `waiver`/`strict=False` 下始终按 hard ERROR 保留。
- 文件名候选（`xmnpu_guard.py:1518-1535`）：`elem.elf` 为 canonical；
  `elem_<8 位小写 hex>.elf` 为 dynamic。其它名字（含大写 hex）不进入 provenance
  路径，维持原来的 fail-closed 策略 findings（除非命中旧 SHA baseline）。
- 配置解码（`xmnpu_guard.py:1538-1575`）：按 ELF section 顺序遍历每个
  `.k_text.<kernel>`，仅接受 `ElemAffineF32Kernel_*` / `ElemMulF32Kernel_*` 前缀；
  从 word 62 起读取 `KE.kernel_text` 里的 `movi_v(3+j, bits)` 常量（affine 5 个：
  ka/kb/bias/lo/hi；mul 3 个：bias/lo/hi），要求整 word 等于对应
  `movi_v` 编码、kernel 名等于 `KE.kernel_name(cfg)`、kernel text 逐字节等于
  `KE.kernel_text(cfg)`；`lo`/`hi` 若为 NaN 直接拒绝（`(bits & 0x7F800000)==0x7F800000`
  且低位非零）。`ka`/`kb`/`bias` 不做有限性限制，与 builder 能力一致（见下“边界”）。
- 重放（`xmnpu_guard.py:1578-1655`）：
  canonical `elem.elf` 的解码集合必须恰好等于 `KE.CANONICAL_CONFIGS`，且文件字节
  逐位等于 `KE.build_elf_bytes(KE.CANONICAL_CONFIGS)`；
  dynamic 要求文件名 hash == `md5(",".join(sorted(kernel_names)))[:8]`，并按 **ELF
  section 顺序**（不是排序顺序）构造 `{name: cfg}` 调 `KE.build_elf_bytes`，比较
  整文件长度与全部字节（含 ELF header、`.k_abi`/`.k_info`/`.k_arg`、padding）。
  因此任何字节篡改、错名、未知 kernel、body/name 配置不一致都会失败。
- 集成（`xmnpu_guard.py:2200-2222`）：解析 ELF 后、host layout 检查前调用
  `_elem_builder_provenance_from_raw`。成功时 `report.notes` 记录
  `elem builder provenance: ...`；若 `waiver=True` 且尚无 waiver 原因，则设置
  `waiver_reason="elem builder provenance: ... notes/xmnpu-guard.md §9.26; ..."`
  （已有 baseline `waiver_reason` 不覆盖，仍显示 baseline）。失败时追加
  hard `ELF_ELEM_PROVENANCE_MISMATCH`（key `("elem_provenance", basename)`），
  即使该 SHA 在 baseline 中也不能豁免。
- 计数器不变：成功 provenance 仅把既有 stock policy findings 按原机制降级为
  waived WARN；waived 总数、按 code 的 WARN 数、INFO 数保持原口径。

**验证证据（2026-12-22 02:35–02:53）**：
| 对象 | 大小/摘要 | provenance | `validate_elf` waiver=True | waiver=False |
|---|---|---|---|---|
| googlenet 原型动态 ELF `elem_c0d985b8.elf`（68 配置/312 nodes） | 112,624B；md5 `92a9c3fba79c403525e0951b0c4abfa0`；sha256 `a90e1772cb21f1822f077ceda35d6d3440ba10003a4bd818554ad7b40033d740` | ok；`dynamic`；68 kernels；ELF 顺序 byte-exact replay | PASS；waived=748（`ISA_SYNC_UNVERIFIED:612` + `ISA_CTRL_UNVERIFIED:136`）；waiver_reason 以 `elem builder provenance:` 开头 | FAIL；ERROR 612+136；无 `ELF_ELEM_PROVENANCE_MISMATCH` |
| kc-ir task-73 hybrid googlenet `elem_89eb343f.elf`（58 配置/288 nodes） | 96,200B；md5 `6e4c110d7464e9b654b98d40779eb2bd`；sha256 `cb6ca8d0f05d01a1170dfbcff125c26bd941b5af71ae3f4fc5824ef831783822` | ok；`dynamic`；58 kernels；byte-exact replay | PASS；waived=638（522 sync + 116 ctrl） | FAIL；ERROR 522+116 |
| canonical `artifacts/xmnpu/kernels/elem.elf` | 8,968B；sha256 `3af57ef3e040655eed9082e7c35c5409099cf05c622f5ddbfe2a40267f55f543`；5 kernels | ok；`canonical`；集合等于 `CANONICAL_CONFIGS`；逐字节重建 | PASS；waived=55（45 sync + 10 ctrl）；`waiver_reason` 仍为 baseline | FAIL；ERROR 45+10；无 provenance mismatch |
| artifacts 下 42 个 `elem_*.elf` 动态产物 | — | 全部 ok；`dynamic` | 全部 PASS、0 ERROR | — |
| 单 kernel ElemMul（`norm_cfg(mode="mul")`） | 动态 `elem_<md5>.elf` | ok；`ElemMulF32Kernel_*` | PASS；waived=11（9 sync + 2 ctrl） | FAIL；ERROR 9+2 |

preflight 端到端（只读 /tmp 产物）：
- `tools/mlvenv/bin/python tools/xmnpu_preflight.py /tmp/xmnpu_conv2_work/googlenet_proto/plan.xkg --elf-root /tmp/xmnpu_conv2_work/googlenet_proto/elfs --allow-waiver --summary`
  → **PASS**，plans=1、elfs=15、waived=1097、unwaived_warnings=1
  （`PLAN_LARGE_INSTANTIATE`，plan 侧 349 + elem 748），missing=0。
  不加 `--elf-root` 时因 312 个 elem 引用找不到而 FAIL（属 plan 外部路径问题，
  不是 provenance）；不加 `--allow-waiver` 时 stock policy findings 按 ERROR 拦截。
- `/tmp/kc_ir_t73b/googlenet/plan.xkg` + `elfs/`：`--allow-waiver` → **PASS**，
  waived=987（plan 349 + elem 638），同样保留 `PLAN_LARGE_INSTANTIATE x1`。

**负例（全部 hard 拒绝，waived=0，`ELF_ELEM_PROVENANCE_MISMATCH`）**：
- 篡改 googlenet 任一配置常量字节（改 1 bit）、文件名不改 → provenance `kernel
  text is not a byte-exact KE.kernel_text replay`；`--lax` 下 hard ERROR 仍在。
- 合法动态字节改名为另一个合法 8hex `elem_<wrong>.elf` → `filename ... does not
  bind to kernel name set`；`elem_DEADBEEF.elf`（大写）不进入候选，默认 strict 仍 FAIL。
- 未知 kernel 名（`UnknownKernel_*`）→ `kernel name is not ElemAffine.../ElemMul...`；
  合法 kernel 名但 body 常量来自另一个配置 → `kernel name hash does not bind`。
- `lo`/`hi` 为 NaN（`0x7fc00000` / `0x7f800001`）→ `lo/hi constant is NaN`。
- 上述均通过 `NONWAIVABLE_CODES` 拦截；即使同时 `waiver=True`/`--lax` 也不降级。

**边界与假阳性说明**：
- `elem.elf` canonical 名字的唯一合法内容是固定 5 配置重建；任何改动都会被
  provenance 或原有 baseline/结构规则拒绝。
- 动态 ELF 的 kernel 顺序必须等于 section 顺序；按名字排序重建的 googlenet ELF
  sha 为 `d0377fa4...`，与真实产物 `a90e1772...` 不同，验证了顺序是必需约束。
- 只拒绝 NaN 的 `lo`/`hi`；无限大 `±inf` 是默认边界，允许。`ka`/`kb`/`bias` 的
  任意 f32 bits（含 NaN/Inf）目前仍允许——它们是语义常量而非越界控制，且 builder
  本身不拒绝；若后续数值契约要求，先扩展 `xmnpu_kernels_elem.norm_cfg` 再同步本规则。
- provenance 只对 `elem.elf` / `elem_<8hex>.elf` 生效；其它名字 ELF 仍走原
  fail-closed 策略（不会因未命中 provenance 而放行）；已知 baseline SHA 仍优先保留
  原 waiver 说明，但 provenance 失败会覆盖为 hard ERROR。
- task-70/71 已于 2026-12-22 06:00–06:20 落盘：大 plan WARN/自动分段联动见 §9.24.1，
  gather 线程块/K 上限见 §9.25；本条保留 task-72 落盘时点的历史说明。

**测试与回归**：
- 新增 `tools/test_xmnpu_guard.py::TestElemProvenance` 7 项（googlenet 68-config
  静态 fixture 精确重建 `a90e1772...`、canonical/42 动态产物、篡改、8hex 改名、
  未知 kernel/body 错配、NaN/ ElemMul、guard CLI `--no-waiver`）；全套 **90/90 PASS**
  （`tools/mlvenv/bin/python tools/test_xmnpu_guard.py`）。
- 新增 `tools/test_xmnpu_preflight.py::TestElemProvenance` 2 项（`--allow-waiver`
  通过/默认 strict 拒绝、篡改 ELF 即使 allow-waiver 也 FAIL）；全套 **26/26 PASS**
  （`tools/mlvenv/bin/python tools/test_xmnpu_preflight.py`）。
- `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**。

**复现命令**：
```bash
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py

# 动态 elem ELF 与 googlenet/hybrid plan（只读 /tmp 证据，若存在）
tools/mlvenv/bin/python - <<'PY'
import sys, os
sys.path.insert(0, 'tools')
import xmnpu_guard as G
for p in ['/tmp/xmnpu_conv2_work/googlenet_proto/elfs/elem_c0d985b8.elf',
          '/tmp/kc_ir_t73b/googlenet/elfs/elem_89eb343f.elf']:
    if os.path.exists(p):
        print(os.path.basename(p), G.elem_builder_provenance(p))
        r = G.validate_elf(p, strict=True, waiver=True)
        print('  waiver', r.ok, r.waived_count, r.codes('WARN'))
        r0 = G.validate_elf(p, strict=True, waiver=False)
        print('  no-waiver', r0.ok, r0.codes('ERROR'))
PY
```

### 9.27 task-76：固定 `tile_pointwise_f32.elf` 复核入册与 plan 级 TMA 契约

**范围**：离线主机审查（无设备动作）；新增 `REVIEWED_P1_ELF_SHA256` 精确条目、
`validate_plan` 对 3 个固定 kernel 的 plan/TMA/启动参数硬契约、guard/preflight 回归测试。
文件改动仅 `tools/xmnpu_guard.py`、`tools/test_xmnpu_guard.py`、
`tools/test_xmnpu_preflight.py`、本笔记。

**ELF 复核（kc-asm task-74 Phase1，lead 2026-12-22 04:00 放行）**：
- 路径 `artifacts/xmnpu/kernels/tile_pointwise_f32.elf`，大小 3936 B，
  sha256 `192de77ff9f2509bf8570653a846f87ff57660a6ed2562672e9bbea93ee34cfb`；
  两个 kernel：`tile_6d9f40a85c`（affine，3 TMA + 3 u32）与
  `tile_ed0fe47577`（scale-only，3 TMA + 3 u32）。
- 生成来源：`tools/xmnpu_kernels_vecpoint.py`（`build_info()` 的 `data` 字节）；
  kc-conv2 的 `/tmp/xmnpu_conv2_work/vecpoint_repro/verify.py` 重建字节、sha256、md5、
  kernel 名均一致（`verify_file` 输出 `{"ok": true}`）。原 `/tmp` 探针副本见
  `/tmp/kc_asm_task74/tile_pointwise_f32.elf`。
- 结构模板：`tools/mlvenv/bin/python tools/xmnpu_guard.py template
  artifacts/xmnpu/kernels/tile_pointwise_f32.elf --contract tileir_pointwise_v1 --summary`
  → `PASS (strict=True errors=0 warnings=22 infos=1 waived=22)`；仅 policy-only
  `ISA_CTRL_UNVERIFIED x4`（d4c/06）+ `ISA_SYNC_UNVERIFIED x18` 被
  `template-policy:tileir_pointwise_v1 structural contract` 豁免，无 hard finding。
  默认（不带 `--template-policy` 且无 SHA 条目）`validate_elf(waiver=False)` 报
  `ISA_CTRL_UNVERIFIED x4`、`ISA_SYNC_UNVERIFIED x18`。
- 入册：`REVIEWED_P1_ELF_SHA256` 增加该 sha 的精确条目（理由记录在条目字符串中，
  含 replay/模板 PASS/真机未跑）。这与 v1/reduce/v2/wide 的 SHA 白名单流程相同；
  默认可不依赖 per-kernel DFS 结构模板即可通过 `xmnpu_preflight --allow-waiver`，
  避免 `e2e.run_guard_preflight` 默认路径对 densenet121 新 plan 误报。
- **真机状态**：入册时设备未运行（kc-asm 本地 41/41、kc-conv2 densenet local
  interpret PASS）；**kc-model 真机复验已通过**（lead 通知 2026-12-22 04:11：
  densenet121 Phase1 真机 PASS，0ab231787ced5737 plan）。若后续失败仍按 task-66
  撤销 sha 条目并回退该 ELF；本条目不改变任何硬危险检查。

**plan 级硬契约（task-76，位于 `_vecpoint_plan_node_check` / `validate_plan`）**：
- 仅当 node 的 kernel 属于 `{tile_6d9f40a85c, tile_ed0fe47577}` 且解析后 ELF 的
  sha256 等于 `VECPOINT_ELF_SHA256` 时触发；其它 ELF/普通节点不受影响。
- 全部硬 ERROR，加入 `NONWAIVABLE_CODES`（`--allow-waiver`/`waiver=True` 不可降级）：
  - `PLAN_VECPOINT_ARGS`：恰好 6 个参数；第 3/4/5 位必须是 u32（kind=1, size=4,
    ptype=0）；参数数量不足/多余或 u32 类型不符均报。
  - `PLAN_VECPOINT_TMA`：第 0/1/2 位必须是 TMA descriptor（kind=6）；`fmt==3`；
    `gid==0/1/2`；`P1==[512,R,1]`、`P2==[512,R,1,1]`、`P3==[512,1,1,1]`；
    同一 node 的 P1/P2 R 必须一致；dummy 参数 1 的 buffer 必须与参数 0 相同。
  - `PLAN_VECPOINT_ROWS`：R 在所有描述符一致，且 `1 <= R <= 65535`；否则报。
  - `PLAN_VECPOINT_BUFFER`：输入/dummy/输出引用 buffer 必须在 plan `buf` 声明，
    且 `size >= R*512*4`（`512` f32 元素×4B，R 行）。dummy 与输入同 buffer 时
    只检查一次；同一 buffer 可作 in-place 输入输出（按两个引用均检查尺寸）。
  - `PLAN_VECPOINT_LAUNCH`：`block==[512,1,1]`、`dispatch==[R,1,1]`、
    `traversal==0`、`shared==0x20000`；未显式写启动属性时 parser 默认
    `block=[128,1,1]`/`traversal=1` 会按契约拒绝（保守，要求显式合法启动参数）。
- 对应 `tools/xmnpu_kernels_vecpoint.py` docstring 契约与
  `tools/xmnpu_graph_compiler.py` 的 `fma_f32`/`scale_f32` len>4096 路由：
  3 TMA（a/fmt3 gid0、a dummy/fmt3 gid1、out/fmt3 gid2；P1/P2/P3 如上）、
  3 u32（p6=scale bits、p7=bias bits 或 0、p8=0）、`block=512 dispatch=R
  traversal=0 shared=0x20000`；buffer `R*512*4`。

**densenet121 默认 preflight 路径证据**（kc-conv2 `/tmp/xmnpu_conv2_work/t74_densenet_local/`）：
- 入册前保存的 `preflight.json`：`ok=False`, `counts={targets:12, plans:1, elfs:11,
  errors:4, warnings:1, waived:630}`, `error_codes={ISA_SYNC_UNVERIFIED:36,
  ISA_CTRL_UNVERIFIED:8}`；4 个 errors 来自 plan 与 ELF 各 2 个 find（`tile_pointwise_f32.elf`
  d4c/06 / d60 同步形式），不是新 TMA/ABI 问题。
- 入册后直接 plan + `--elf-root`：
  `tools/mlvenv/bin/python tools/xmnpu_preflight.py
  /tmp/xmnpu_conv2_work/t74_densenet_local/plan.xkg
  --elf-root /tmp/xmnpu_conv2_work/t74_densenet_local/elfs --allow-waiver --summary`
  → `PASS`, `unwaived_errors=0`, `unwaived_warnings=1`（`PLAN_LARGE_INSTANTIATE`
  非阻塞 WARN），plan `waived=337`；11 个 ELF 全部 PASS，含
  `tile_pointwise_f32.elf waived=22`。默认严格（不带 `--allow-waiver`）对单独该 ELF
  仍 FAIL：`ISA_CTRL_UNVERIFIED x4 + ISA_SYNC_UNVERIFIED x18`（符合“只有精确
  sha + waiver 才豁免”的既有策略）。`e2e.run_guard_preflight` 默认
  `allow_waiver=True, template_policy=False`，白名单后该路径可通过：
  `xmnpu_e2e_model.run_guard_preflight(plan.xkg, elfs_dir)` → `ok=True`,
  `counts={targets:12, plans:1, elfs:11, errors:0, warnings:1, waived:674}`,
  `error_codes={}`, `warning_codes={PLAN_LARGE_INSTANTIATE:1}`（原 4 个 policy
  finding 变成 waived，630→674 的差值即 4 个 finding 的计数合计 44）。
- task-74 Phase1 影响面（kc-conv2）：densenet121 的 3 个 `scale_f32`
  （100352/50176/25088）使用该 ELF；googlenet `0fd768a7` 不涉及。

**测试与回归**：
- `tools/test_xmnpu_guard.py::TestVecpointPlanContract` 新增 7 项：ELF
  waiver/no-waiver 行为、模板契约与 CLI、合法 scale/affine plan、TMA 配对负例
  （gid/fmt/dummy buffer/P1-P2 R）、R 边界（0/65536/不一致）、buffer 过小与
  参数数量/u64 负例、launch 属性负例。全套 **97/97 PASS**
  （`tools/mlvenv/bin/python tools/test_xmnpu_guard.py`）。
- `tools/test_xmnpu_preflight.py::TestVecpointPlanContract` 新增 2 项：默认
  preflight 带 allow_waiver 通过/默认严格拒绝；`PLAN_VECPOINT_LAUNCH` 即使
  `--allow-waiver` 也保持硬 ERROR。全套 **28/28 PASS**
  （`tools/mlvenv/bin/python tools/test_xmnpu_preflight.py`）。
- `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**。

**边界与已知假阳性/限制**：
- plan 契约不检查 p7 语义（scale kernel 的 p7 是否为 0、affine p7 的数值），仅检查
  u32 类型；这是为了不误伤 graph compiler 的 padding/parameter 路由，语义校验留给
  后续动态参数或专门数值测试。
- 未检查 `grid`/`interleave`/`subgrid`/`gridid` 与 buffer 初始 token；这些由通用
  `PlanNode` 默认/既有 policy 处理，未被本契约改变。
- 触发依赖解析 ELF 的 sha256；若 ELF 重新生成哪怕 1 字节变化，whitelist 不命中，
  默认 preflight 回到 FAIL（需重新复核入册），这是故意的 fail-closed。
  使用相同 kernel 名但另一份 ELF（即使也以 `tile_pointwise_f32.elf` 命名）不会被
  本契约豁免。
- 仅对 exact sha 且 kernel 名匹配的节点生效，不改普通 plan/其他 ELF 的既有规则；
  不修改任何既有产物、图编译器或 e2e 文件；无设备动作。

**复现命令**：
```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/xmnpu_guard.py template \
  artifacts/xmnpu/kernels/tile_pointwise_f32.elf --contract tileir_pointwise_v1 --summary
tools/mlvenv/bin/python tools/xmnpu_preflight.py \
  artifacts/xmnpu/kernels/tile_pointwise_f32.elf --allow-waiver --summary
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
```

### 9.28 task-77：动态 TileIR `tile_<12hex>.elf` 的 builder provenance（fail-closed，2026-12-22 05:05–05:45，P2-GUARD）

**背景与威胁模型**：P2 TileIR 后端（`tools/xmnpu_tileir.py` / `xmnpu_tileir_ops.py`）按图内
TileFunc 集合动态合并生成 `tile_<12hex>.elf`（ELF 名 = `md5("\n".join(sorted(canonical_keys)))[:12]`，
kernel 名 = `md5(canonical_key)[:10]`）。googlenet / densenet121 动态 ELF 分别含 25 / 162 个
v1 pointwise kernel，触发既有 `ISA_CTRL_UNVERIFIED`（d4c/06×2/kernel）与
`ISA_SYNC_UNVERIFIED`（9/kernel）策略 findings；为每个图/配置登记 SHA 既不可维护又把
“任意伪造字节”与合法 builder 输出混为一谈。task-77 采用**程序化 builder provenance**：
sidecar recipe + 官方 builder 逐字节重放 + 独立 TileIR v1 结构契约；成功仅把既有 stock
policy findings 按原有 `waiver=True` 机制降级，**不新增泛化 SHA 白名单**。不接设备、不改
内核/图编译器/产物；`tools/xmnpu_tileir_provenance.py` 与
`tools/xmnpu_tileir_ops.py::write_tile_elf` 的 recipe 写出为 kc-ir 同任务产出，本守卫侧只读调用。

**recipe 清单（`tile_<12hex>.recipe.json`，与 ELF 同目录）**：
```json
{
  "format": "xmnpu-tileir-recipe-v1",
  "module_name": "tileir.mida",
  "elf": "tile_<12hex>.elf",
  "elf_sha256": "<64 hex>",
  "functions": ["<TileFunc.to_dict() ...>"]
}
```
- `functions` 必须保持 **builder 写入序**（即 `compiled["tile_funcs"]` 的插入序）；按
  canonical key 排序会得到不同 ELF 字节（`E_TILE_PROV_REPLAY`）。仅使用
  `xmnpu_tileir_ops.write_tile_elf` / `xmnpu_tileir_provenance.write_tile_recipe_for_compiled`
  写 recipe；`compile`/e2e materialize/bundle/GC `--emit-elf` 已走该入口，失败会 unlink ELF。
- 运行时分发（e2e staging/bundle）只推送 `.elf` 与 plan；recipe 留 host 的 `elfs/` 与 ELF
  同目录，供 host 侧 guard/preflight 校验。`run_guard_preflight` 在 ELF 所属目录读取，
  **不要求**把 recipe 推到设备。
- 格式/字段校验由 `xmnpu_tileir_provenance.tile_elf_provenance(path, strict=False)` 提供：
  文件名 regex、ELF 实际 sha、recipe format/module_name/elf 名、TileFunc 字段/类型/`validate()`、
  kernel 名重算与唯一性、`elf_name_for_funcs == basename`、按 recipe 顺序调用
  `elf_bytes_for_funcs` 逐字节重放。错误码 `E_TILE_PROV_PATH/MISSING/JSON/FORMAT/SCHEMA/
  FUNC/DUP/NAME/SHA/REPLAY`。**note**：该 helper 对 recipe 顶层未知字段容忍，因此 guard
  适配层额外做顶层字段严格白名单（只允许上述 5 个键），任何额外顶层键直接
  `E_TILE_PROV_SCHEMA` 拒绝；函数对象内未知字段由 helper 的 schema 检查拒绝。

**guard 实现（`tools/xmnpu_guard.py`）**：
- `NONWAIVABLE_CODES` 新增 `ELF_TILEIR_PROVENANCE_MISMATCH`（`xmnpu_guard.py:905`）；
  `waiver`/`strict=False`/`--lax` 下均保持 hard ERROR。
- 常量与文件名分类（`xmnpu_guard.py:1739-1778`）：`tile_<12 位小写 hex>.elf` 为
  dynamic；`tile_<12hex>.recipe.json` 为同目录 recipe；缓存键把 recipe 的 sha256
  （缺失记 `<missing>`）并入 `validate_elf` 缓存。
- 适配器 `_tileir_recipe_provenance`（`xmnpu_guard.py:1780-1866`）：懒加载 helper，
  `strict=False` 调用（异常/非 dict 均 fail-closed）；把 helper 的
  `{"ok": True, "functions": N, "kernels": [tile_<10hex>...], "recipe_sha256", ...}`
  规范化为含 `ok/reason/filename/kind/kernels/recipe/errors` 的 dict；失败 reason 由
  错误码+消息拼接。
- 结构契约 `_tileir_structural_into`（`xmnpu_guard.py:1868-1906`）：对 ELF 每个
  `.k_text.<kernel>` 解出 words，调用既有 `_tileir_v1_check_kernel(kn, words, rk,
  report, require_meta=True)`（TEMPLATE_* hard：`.k_abi`/`.k_info`/prefix/suffix/
  offsets/表达式/body 白名单/同步/CVT/CFG）。动态 ELF 当前只允许 **v1 pointwise**；
  v0/reduce 即使 recipe 重放逐字节成功，也会被结构检查 hard 拒绝（`waived=0`）。
- 集成（`xmnpu_guard.py:2460-2495`）：`_parse_elf_raw` 成功后，若 basename 是 dynamic
  `tile_<12hex>.elf` 且实际 sha **不在** `BASELINE_ELF_SHA256`，先跑 recipe provenance；
  失败追加 `ELF_TILEIR_PROVENANCE_MISMATCH`（key `("tileir_provenance", basename)`）；
  成功再跑结构契约；仅当 recipe 与结构均通过且 `waiver=True`、已有 `waiver_reason`
  为空时设置 `waiver_reason="tileir builder provenance: ... notes/xmnpu-guard.md §9.28; ..."`。
  recipe 失败/结构失败都不豁免；`template_policy=True` 也不能绕过 provenance。
- 已知静态复核 ELF（`REVIEWED_P1_ELF_SHA256` 中 `artifacts/xmnpu/tileir/v1|v2|v2b|reduce|wide/
  tile_<12hex>.elf` 与 `tile_pointwise_f32.elf`）sha 命中 `BASELINE_ELF_SHA256`，仍按原
  精确 SHA waiver 通过，不要求 recipe；它们是不可变的静态测试 fixture，不是动态 builder 输出。
  任何字节改动都会失去 SHA 命中并走 dynamic provenance（无 recipe → hard 拒绝）。
- 公开 API：`G.tileir_builder_provenance(path) -> dict`（recipe 重放 + 结构检查；
  `ok=False` 时 `reason`/`errors`/`structural_errors` 给出首因），不写文件、不触设备。

**实测证据（2026-12-22 05:25–05:38，纯主机）**：
| 对象 | 大小/摘要 | provenance | `validate_elf` waiver=True | waiver=False |
|---|---|---|---|---|
| googlenet `tile_c28ec5ad19bc.elf`（kc-model 重跑 05:25） | 37,144B；sha256 `7bbb902738b942ac6df2680a470443cb2e891e05b1e9d258f64ec795663db32f`；recipe 12,164B | ok；25 kernels；byte-exact `elf_bytes_for_funcs`；结构 PASS | PASS；errors=0 warnings=2 waived=275 | 走 provenance 通过但 policy findings 保持 ERROR（无 PROVENANCE_MISMATCH） |
| densenet121 `tile_861b64d7bd92.elf`（kc-model 重跑 05:29） | 235,800B；sha256 `ceb5e531228921e0804fc311ab3c76f10cd16d743432baf02e1ce8ce00679401`；recipe 83,285B | ok；162 kernels；byte-exact；结构 PASS | PASS；errors=0 warnings=2 waived=1,782 | 同上（policy findings ERROR） |
| 合成 v1 单/双 kernel 正例（guard/preflight 测试） | `tile_<12hex>.elf` 2,344B+；`tile_<12hex>.recipe.json` | ok；结构 PASS | PASS；waived>0 | FAIL（ISA_SYNC/ISA_CTRL policy ERROR；无 provenance mismatch） |

计划级 preflight（host，`elf_root` 指向 ELF/recipe 目录）：
- googlenet：`tools/mlvenv/bin/python tools/xmnpu_preflight.py
  /tmp/xmnpu_p2_e2e_0500/work/googlenet/plan.xkg
  --elf-root /tmp/xmnpu_p2_e2e_0500/work/googlenet/elfs --allow-waiver --summary`
  → **PASS**，errors=0、warnings=1（`PLAN_LARGE_INSTANTIATE`：5283 kernel nodes > 4096，
  非阻塞 WARN）、waived=1262（仅 plan）；`elfs=16`、missing=0。plan 引用的动态 tile ELF
  均 PASS（googlenet tile waived=275）。e2e `run_guard_preflight` 把 plan + 16 ELF 作为
  显式 target 再跑一遍，所以其汇总 reported `waived=2524`（plan 1262 + ELFs 汇总 1262，
  同 kc-model 报告），语义等价。
- densenet121：`/tmp/xmnpu_p2_e2e_0500/work_dense/densenet121/plan.xkg` +
  `--elf-root .../elfs` → **PASS**，errors=0、warnings=1（`PLAN_LARGE_INSTANTIATE`：
  8042 nodes，超过实测单次 instantiate 上限 7081）、waived=2108（仅 plan）；e2e 显式
  plan+ELF 汇总为 `4216`。动态 ELF 162 kernels waived=1782，recipe 83,285B。
- `e2e_model.run_guard_preflight` / bundle CLI 默认 preflight 的通过证据由 kc-model 在
  05:25–05:30 同 tools 版本运行并回传：googlenet status=pass、plan `b89729e8…`、
  `prob_1` max_ulp=6.0、bytes/off 一致；densenet status=pass、plan `74a6edaf…`、
  fc6_1 max_abs=0.02159/max_ulp=11634；bundle 目录 elfs 含 elf+recipe，exit 0、
  errors=0 warnings=1。

**负例（真实 googlenet 拷贝 + 合成篡改，均 hard 拒绝、waived=0）**：
- 删除/移走 recipe（真实 ELF 拷贝到无 recipe 目录）：
  `ELF_TILEIR_PROVENANCE_MISMATCH`，消息 `E_TILE_PROV_MISSING: missing recipe
  tile_c28ec5ad19bc.recipe.json`；即使 `waiver=True`/`--allow-waiver` 也 FAIL。
- 篡改 ELF body 1 bit、recipe 保持原样：`E_TILE_PROV_SHA: recipe elf_sha256 ...`；
  若同时把 recipe 的 `elf_sha256` 改成篡改后的 sha，则 `E_TILE_PROV_REPLAY`
  （builder 重放字节不一致）仍拒绝。
- 改名为另一个合法 `tile_<12hex>.elf`：无同名 recipe → `E_TILE_PROV_MISSING`；
  若同时复制 recipe 到新名（内部 `elf` 仍旧名）→ `E_TILE_PROV_NAME: recipe elf
  'tile_c28ec5ad19bc.elf' != file basename 'tile_000000000000.elf'`。
- recipe 篡改（guard 测试 `TestTileirProvenance` 7 个 mutation）：顶层/函数未知字段、
  缺字段、`elf` 名不符、空 module_name、错误 format、修改 `n`、反转 functions 顺序；
  全部 `ELF_TILEIR_PROVENANCE_MISMATCH` + helper `ok=False`。
- 合成 v0 pointwise + 合法 recipe：recipe 重放 ok，但结构契约报
  `TEMPLATE_META/SKELETON/BODY/SYNC`，不豁免（动态 ELF 目前仅 v1 pointwise）。
- plan 集成：合法 plan + recipe → PASS waived>0；删 recipe → PLAN 校验 hard
  `ELF_TILEIR_PROVENANCE_MISMATCH`；recipe 恢复但 `waiver=False` → 无 provenance
  mismatch，仅 policy findings ERROR。

**边界、限制与已知假阳性**：
- 动态 provenance 只认 `tile_<12 位小写 hex>.elf`；大写/其它名字走原策略（fail-closed
  或无 SHA 即 policy ERROR），不会被 recipe 豁免。
- 静态复核的 `tile_<12hex>.elf`（v1/v2/v2b/reduce/wide + `tile_pointwise_f32.elf`）
  因精确 SHA 在 baseline 中跳过 provenance；这是有意的 fixture 豁免，其 sha 条目变更需
  走既有复核流程；无泛化 glob/前缀豁免。
- 结构契约仅覆盖 v1 pointwise；动态 v0 pointwise / TileIR reduce 当前会被保守拒绝
  （即使 builder recipe 重放一致）。后续若产品化 reduce 动态 ELF，必须在 guard
  `_tileir_structural_into` 增加对应 v1 reduce 结构检查并同步正/负测试，不得直接放行。
- recipe 与 ELF 的绑定依赖 host 同目录文件；若只拷贝 ELF 到新目录/新机器而忘带
  recipe，会 fail-closed（预期，不是误报）；分发/调试时需连同 `.recipe.json` 一起复制。
- 结构契约的 `TEMPLATE_*` 与 helper 的错误码均 hard；若未来 `TileFunc` 配置新增字段，
  需同步 `xmnpu_tileir_provenance` 的 schema 与 guard 顶层字段白名单，否则会 fail-closed
  （有意：先更新校验器再放行新格式）。
- 未再改 `xmnpu_preflight.py` 主逻辑：preflight 直接复用
  `validate_plan`→`validate_elf(waiver=...)`，因此 recipe provenance 自动生效；
  `xmnpu_preflight.py` 的 plan/elf 汇总会按 target 计数，故直接 plan 与 e2e
  `run_guard_preflight`（plan+ELFs 显式）的 waived 数字相差一个 ELF 汇总，属计数口径差异。
- 未接设备；真机 tileir 结果与性能/数值证据由 kc-model 负责（本次仅静态守卫与 host
  回归）；未修改 artifacts 内核、图编译器、e2e 或 ELF 产物。

**测试与回归**：
- `tools/test_xmnpu_guard.py::TestTileirProvenance` 新增 6 项（正例/waiver、缺 recipe、
  recipe mutations、ELF 篡改+改名、v0 结构拒绝、plan 集成）；全套 **103/103 PASS**
  （`tools/mlvenv/bin/python tools/test_xmnpu_guard.py`）。
- `tools/test_xmnpu_preflight.py::TestTileirProvenance` 新增 2 项（allow-waiver 通过/
  默认拒绝、缺 recipe/篡改 ELF 即使 allow-waiver 也 FAIL、直接 ELF 输入同样拦截）；
  全套 **30/30 PASS**（`tools/mlvenv/bin/python tools/test_xmnpu_preflight.py`）。
- `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**。
- 复现命令：
```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/xmnpu_guard.py elf \
  /tmp/xmnpu_p2_e2e_0500/work/googlenet/elfs/tile_c28ec5ad19bc.elf --summary
tools/mlvenv/bin/python tools/xmnpu_guard.py elf \
  /tmp/xmnpu_p2_e2e_0500/work/googlenet/elfs/tile_c28ec5ad19bc.elf --no-waiver --summary
tools/mlvenv/bin/python tools/xmnpu_preflight.py \
  /tmp/xmnpu_p2_e2e_0500/work/googlenet/plan.xkg \
  --elf-root /tmp/xmnpu_p2_e2e_0500/work/googlenet/elfs --allow-waiver --summary
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
```

### 9.29 kc-elem task-75 P-M1-loop 复核（2026-12-22 06:14，P2 探针）

**范围**：只做主机静态与 preflight 复核，未接设备、未改 kc-elem 的 ELF/plan/manifest；
仅在 guard 的 `REVIEWED_P1_ELF_SHA256` 增加 P-M1 精确 SHA 的 traceability 条目。

**P-M1-loop：APPROVED（仅限当前最小探针）**
- ELF `artifacts/xmnpu/p2probes/probe_aluLoopProbe_6502085dd8.elf`，sha256
  `6502085dd8f78a51cc0e60b8126d295fb33d1b1cd29bd849a52f6763d8a22ba2`，48 instr /
  1696 B，kernel `aluLoopProbe`（copykernel_asm 计数循环骨架）。对照 plan
  `artifacts/xmnpu/p2probes/pm1_alu_loop.xkg`（sha256 `4aa73f93…a877`）：
  `buf out 4096 zero`、`buf in 256 zero`、节点
  `probe_aluLoopProbe_6502085dd8.elf aluLoopProbe arg=ptr:out arg=ptr:in arg=u64:8`，
  block 128,1,1 / dispatch 1,1,1 / traversal 1。
- guard 静态：`validate_elf(..., waiver=False)` 与 `waiver=True` 均 **0 ERROR / 0 WARN**，
  仅 1 条 INFO `CFG_SEMANTICS_ASSUMPTION`（d44/d4c/d54 的 PC 相对 `pc+s20(imm)*8` 假设）；
  没有需要豁免的 stock policy finding。preflight（`--template-policy --allow-waiver`）
  两 target（plan+ELF）均 PASS，errors=0 warnings=0 waived=0。
- 批准范围与条件：**仅** `pm1_alu_loop.xkg` 的 len=8、block=128,1,1、dispatch=1,1,1、
  traversal=1 单次探针；在真机结果回来前不泛化到任意 len/block、不做后端默认输出。
  真机须 lead 放行窗口 + `.devlock` 持锁 + timeout 15–20 s；按 kc-elem 计划对拍 out
  前 8 个 f32=1..8、其余 0；超时或异常立即停并按 AGENTS.md §7 离线分析，不盲试。
- **真机结果（2026-12-22 06:19，lead 放行窗口，kc-elem 执行）**：上述精确范围单次
  **PASS**——`.devlock` + timeout 15 s；`midaGraphInstantiate ->0 (0.207 ms)`、
  `StreamSync=0 DeviceSync=0 (1.206 ms)`；out 4096 B sha256
  `ed2e27076a663527be8c387e42f1971eaf07295bbf00d210a1cbb8069998384e`，前 8 个 f32
  =1..8 其余 0，与 expected 逐字节一致；运前/后健康正常（boot_id 不变、root 在）。
  证据：`artifacts/xmnpu/p2probes/device_pm1.log`、`device_pm1_out.bin`、
  `notes/xmnpu-p2-probes.md` §4.2。未泛化到其他 len/block，未改 guard/生产 tools。
- 入册：`REVIEWED_P1_ELF_SHA256` 已加入该 sha（注释写明 probe-only、device NOT RUN、
  仅 pm1_alu_loop.xkg、P-L1 未批准；06:19 真机 PASS 后注释更新为 device PASS 并引
  上述证据）。因无 policy findings，此条目不产生 waiver；
  **不需要 `alu_loop_v1` 模板契约**——模板契约只用于收紧/豁免 stock policy 位型，当前
  没有这类 finding 可收紧或豁免。登记后 guard 全套重跑仍 114/114 PASS。

**P-L1-pack：当前不 APPROVED（不可入册/不触真机）**
- `probe_ProbePackRowF32_f339c7137e.elf`（2608 B，sha `f339c713…`，`ProbePackRowF32`，
  2×24w body=TMA pack 探针）在 `--template-policy --allow-waiver` 下复现未豁免
  **7 errors**：2 条 stock policy——`ISA_SYNC_UNVERIFIED`（prefix 中 `d60/02 b5l=1`）+
  `ISA_CTRL_UNVERIFIED`（suffix 中 `d4c/06`）；5 条 `TEMPLATE_BODY/OP/SYNC`
  （第 2 段 `a20`/`RAMP_WORD`/两段 `SYNC7`+`SYNC3` 超出单 pass `tma_pointwise_v1`
  词法）。`--no-waiver` 时 unwaived 9 errors。SHA 白名单只能降级 ISA policy finding，
  **不能绕过 TEMPLATE_* 硬错误**，因此不能靠入册放行。
- kc-elem 提供的精确结构（`notes/xmnpu-p2-probes.md` §3.2 / §4.1）：meta
  `abi=201000013026000018000000`、`info=000000000000000007000000`、
  `arg=000302030403060207020802`；text 160 words：0–8 presave([6,7])、9–63 stock
  prefix、64–111 body=2×24w、112–155 stock suffix、156–159 NOP；每段 24w 以
  `movi_v(1,0)+RAMP_WORD` 起、含 offsetsA/offsetsC、`a00 T=8 reg=1`、算术/`flush`、
  `sync(1,0,0,4)`、ALU、`sync()`、`movi_v(11,0)+6ADD`、`a20 T=0 reg=1`、
  `sync7`、`sync3`；第 2 段 base+1024 B 且 p6/p7 交换。plan `pl1_desc_pack.xkg`
  （sha `88de6223…`）= desc0/1/2 同缓冲 in-place、box=512、P1=512,2,1、
  block=512,1,1、dispatch=2,1,1、traversal=0、shared=0x20000。
- 放行前需要：新增 `multi_tma_pass_v1` 结构契约（stock prefix/suffix 固定、3 TMA
  meta/arg pairing、box≤512、两段 24w 的精确 word 语法与同步配方、a20+SYNC7/SYNC3
  位置、负例拒绝），然后我复核并以新 SHA 入册（注明 multi_tma_pass_v1、device NOT
  RUN）。静态检查只能证明结构与策略位，不能证明“pass1 覆盖 C[256..511] 时 C[0..255]
  保留 / 越 box 读数安全 / suffix store 看到最终 C”等数据语义，仍需最小真机验证；
  P-L1 真机应等新契约落地、SHA 入册与 lead 窗口，本窗口建议只跑 P-M1-loop。
- 参考：`notes/xmnpu-p2-probes.md` §3.1/§3.2/§4.1；kc-elem m07835；kc-guard 复核
  消息 m07804。

### 9.30 `multi_tma_pass_v1` 结构契约与 P-L1-pack 复核（2026-12-22 07:15，P2 探针）

> **【已撤销 2026-12-22 08:20，kc-guard2 / task-85】P-L1-pack v1 真机 FAIL，guard 已撤销其
> 全部放行路径（fail-closed）**：2026-12-22 07:05 单次真机运行 `multi_tma_pass_v1`
> （ELF sha `f339c7137e58a00b0b27004245f0a764f33bb5a5dbc9571fab15bd4acb5a3481`，
> plan `pl1_desc_pack.xkg`）输出 out sha `e5c991de…` ≠ expected `5dd41c78…`，
> 1024/1024 元素全部等于 pass0 公式 `1.5x-0.25`（row1/3 应得 pass1 公式 `-0.25x+1.5`），
> rc0、无重启、设备健康（boot_id 26dedf3e 不变、uptime +0.37s）。**本节以下“静态
> APPROVED / 正例 PASS”仅为 07:15 契约落地当时的历史记录，已被真机 FAIL 推翻。** 自
> 2026-12-22 08:10 起：v1 已从 `TEMPLATE_CONTRACTS`、`TEMPLATE_ELF_CONTRACTS`、
> `REVIEWED_P1_ELF_SHA256` 全部移除并列入 `DEVICE_FAILED_ELF_SHA256`；`--template-policy`、
> `--allow-waiver`、preflight 均不得放行，plan 报 `PLAN_PL1_DEVICE_FAILED`、ELF 报
> `ELF_DEVICE_FAIL_RECORDED`（均 hard 且不可 waive）。替代 v2 契约见 §9.31。

**范围**：实现 kc-elem task-75 的 P-L1-pack 静态结构契约，供 kc-elem 后续在真机窗口
复核。未接设备、未改 kc-elem 的 ELF/plan/manifest；改动仅
`tools/xmnpu_guard.py`、`tools/test_xmnpu_guard.py`、本笔记。
§9.29 中“P-L1-pack 当前不 APPROVED（待模板契约）”是当时的记录；本节记契约落地后
的静态结论，仍不构成真机放行。

**结论：P-L1-pack 静态结构 APPROVED（仅主机）；真机未跑，待 lead 窗口 + 持锁。**
- 目标 ELF：`artifacts/xmnpu/p2probes/probe_ProbePackRowF32_f339c7137e.elf`
  （sha256 `f339c7137e58a00b0b27004245f0a764f33bb5a5dbc9571fab15bd4acb5a3481`，
  2608 B / 160 words，kernel `ProbePackRowF32`）；plan
  `artifacts/xmnpu/p2probes/pl1_desc_pack.xkg`（sha256 `88de6223724eb32a...`，
  `buf t 4096 zero`，`node n0 probe_ProbePackRowF32_f339c7137e.elf
  ProbePackRowF32 arg=tma:t:3:0:512,2,1:512,2,1,1:512,1,1,1` ×3（gid 0/1/2）
  + `arg=u32:1069547520`、`arg=u32:3196059648`、`arg=u32:0`，
  `block=512 dispatch=2 traversal=0 shared=0x20000`）。

**契约实现**
- 模板常量/解析：`xmnpu_guard.py` L4112+ 新增 `MULTI_TMA_PASS_CONTRACT`、
  `MULTI_TMA_PASS_*` 精确 word 常量、`_multi_tma_pass_v1_candidate_words`、
  `_multi_tma_pass_v1_parse_pass`、`_multi_tma_pass_v1_check_kernel`（L4298）。
  候选骨架要求 presave `[6,7]` 9 words、stock prefix 55 words、suffix@112 44 words、
  body 48 words、尾部 NOP；总长 160 words。
- 两段 body 的精确语法：pass0（word 64..85，base=0）与 pass1（word 86..111，
  base=1024 B，TMA 参数槽 6/7 交换）。每段必须以 `movi_v(1,0) + RAMP_WORD` 开始，
  含 offsetsA/offsetsC、`a00 T=8 reg=1`、mul/add、`flush`（sync4/canonical/sync7/sync3）、
  `movi_v(11,0) + ADD(0,10,11)`、`a20 T=0 reg=1`；仅允许白名单 op
  （`0x702/0x602/0xA00/0xA20/0xD60`）及 `nop`，不允许 LOOP/branch（suffix 的
  `d4c/06` 仍按原控制流 policy 处理）。任何未知 op、寄存器/常量偏移不符、同步缺失、
  槽位错误、meta 不符都会产生 `TEMPLATE_*` ERROR。
- 模板分发：`_validate_elf_with_template_policy`（L2870）先计算每个 kernel 的 v1/
  multi 候选；multi 候选优先尝试 multi checker，通过即选 `multi_tma_pass_v1`；
  否则 v1 候选再试 v1；都不通过则保留 multi 结果。policy 降级仅针对 base 的
  `ISA_SYNC_UNVERIFIED`/`ISA_CTRL_UNVERIFIED` ERROR，降为 WARN+waived，reason
  `template-policy:multi_tma_pass_v1 structural contract (no SHA-256 registry;
  notes/xmnpu-guard.md §9.30)`；`TEMPLATE_*` 永不降级。
- API/CLI：
  - `validate_template_policy_elf(path, strict=True, waiver=True, contract=None)`
    支持 `contract` 为 `None` / `tileir_pointwise_v1` / `multi_tma_pass_v1`；显式 contract
    会对每个 kernel 再跑请求契约并用 `(code,kernel,severity)` 去重追加，防止 auto 选中
    另一契约时错放行。
  - `validate_elf(..., template_policy=True)` 自动选择并按上述规则降级；默认
    `template_policy=False` 保持旧语义。
  - `validate_template_elf(path, contract=None, ...)` 支持 multi；`contract=None` 先按
    `TEMPLATE_ELF_CONTRACTS` 查精确 SHA 并用对应契约（避免 `validate_elf` 的 auto
    路径在 `waiver=False` 时保留 policy ERROR）。
  - `validate_template_words(words, contract, name=..., abi_raw=..., info_raw=...,
    arg_raw=...)` 可直接做单 kernel 结构校验。
  - CLI `elf --template-policy`、`template --contract multi_tma_pass_v1` 均支持。
- 精确 SHA 入册：`REVIEWED_P1_ELF_SHA256` 增加 `f339c713...a3481`（注释：
  probe-only、仅 `pl1_desc_pack.xkg`、plain waiver 降级 `ISA_CTRL_UNVERIFIED x2 +
  ISA_SYNC_UNVERIFIED x12`、device NOT RUN、§9.30）；`TEMPLATE_ELF_CONTRACTS`
  增加同 SHA→`multi_tma_pass_v1`。SHA 条目仅把 policy finding 降为 WARN；任何字节/
  meta 改动会使 SHA 失配，且 struct 契约必需通过。没有新增泛化 SHA 白名单。
- plan 级硬规则：`validate_plan` 在解析到 kernel `ProbePackRowF32` 且解析 ELF 的
  sha256 == `PL1_ELF_SHA256` 时调用 `_pl1_plan_node_check`（L5721）。硬错误码
  `PLAN_PL1_ARGS/TMA/BUFFER/LAUNCH`：
  3 个 TMA 必须同 buffer、fmt=3、gid=0/1/2、P1=`[512,2,1]`、P2=`[512,2,1,1]`、
  P3=`[512,1,1,1]`；该 buffer 必须声明且 >=4096 B（2×512×4）；后 3 个参数必须为
  u32（kind=1,size=4,ptype=0）；`block=(512,1,1)`、`dispatch=(2,1,1)`、
  `traversal=0`、`shared=0x20000`。规则绑定精确 ELF SHA，不影响其它 kernel。
- 元数据校验：`.k_abi`/`.k_info`/`.k_arg` 任一字节变化都会触发 `TEMPLATE_*`/meta
  错误（负例已覆盖），不会因 `template_policy` 被放行。

**复核证据（本机）**
- 正例：
  - `tools/mlvenv/bin/python tools/xmnpu_guard.py template
    artifacts/xmnpu/p2probes/probe_ProbePackRowF32_f339c7137e.elf
    --contract multi_tma_pass_v1 --no-waiver --summary` → PASS（errors=0,
    warnings=14, infos=1, waived=14；waived 为 2×CTRL + 12×SYNC）。
  - `... guard.py elf <同上 ELF> --template-policy --no-waiver --summary` → PASS
    （同样 waived=14）。
  - `... guard.py plan artifacts/xmnpu/p2probes/pl1_desc_pack.xkg
    --template-policy --no-waiver --summary` → PASS（waived=14，无 PLAN_PL1_*）。
  - `... guard.py elf <同上 ELF> --summary`（默认 waiver=True，不启 template）→
    PASS，WARN `ISA_SYNC_UNVERIFIED x12` + `ISA_CTRL_UNVERIFIED x2`，靠精确
    SHA 降级；`--no-waiver`（不启 template）仍失败（policy ERROR），证明 SHA 豁免
    只覆盖 policy 类，不覆盖结构。
  - `... xmnpu_preflight.py artifacts/xmnpu/p2probes/pl1_desc_pack.xkg
    --elf-root artifacts/xmnpu/p2probes --template-policy --summary` → PASS
    （targets=1, errors=0, warnings=0 unwaived, waived=14, missing=0）。
  - `validate_plan(pl1_desc_pack.xkg, template_policy=True)` waiver=True/False 均
    PASS；`validate_plan(..., waiver=True)` 正例 PASS（P-L1 ELF 的 policy 降级
    仍使 plan PASS）。
- 负例（均产生 `TEMPLATE_*` 硬错误或 `PLAN_PL1_*` 硬错误，不被 waiver 放行）：
  缺 sync7/sync3、a20 提前/重复、base 1536 / 改 v9 / 缺 1024 base、pass1 p6/p7 不
  交换、pad 非 NOP、a00/a20 T 错误、未知 body op、prefix/suffix 词位改动、3-pass
  扩展、`.k_abi/.k_info/.k_arg` 改动；ELF 级改 word84 后 `--template-policy` 与
  显式 contract 均失败；P-L1 以 `tileir_pointwise_v1` 校验失败；v1 ELF 以
  `multi_tma_pass_v1` 校验失败；plan 级 gid/fmt/P1/P3/混用 buffer/buffer 4095/
  参数数量/u64/block/dispatch/traversal/shared 负例均被 `PLAN_PL1_*` 拦截。
- 测试统计：
  - `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → **119/119 PASS**
    （新增 `TestMultiTmaPassV1` 5 项：正例+注册表、错契约、word/meta 负例、
      ELF/CLI 负例、plan 正负例）。
  - `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` → **35/35 PASS**。
  - `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**
    （任务前基线同；本次未改动内核/图编译器）。
- `validate_template_policy_elf`/`validate_template_elf` 的 `contract=None` 修复前
  在 `waiver=False` 下会因 auto 路径保留 policy ERROR 而失败；现按
  `TEMPLATE_ELF_CONTRACTS` 映射到具体契约后通过，已含在 `TestMultiTmaPassV1`
  positive 用例中。

**已知限制 / 假阳性边界**
- 契约刻意只接受这一条精确的 2-pass、f32、probe-only 配方（`ProbePackRowF32` /
  `pl1_desc_pack.xkg`）。任何通用多 pass 变体（不同 TMA 数、box/rows、段长、参数槽
  顺序、dtype、寄存器分配）都会被 `TEMPLATE_*` 拒绝，这是 fail-closed 的预期假阳性；
  泛化需要新契约与新复核，不应放宽本契约。
- 语法结构检查只证明指令/描述符/启动形状与 policy 位型；不证明数据语义（例如 pass1
  写 C[256..511] 时 C[0..255] 是否保留、是否越 box 读、suffix store 是否看到最终 C、
  sync 的硬件可见性）。因此 P-L1 仍需最小规模单次真机验证；当前真机状态 **NOT RUN**。
- `validate_elf` 默认 `waiver=True` 对已入册的精确 SHA 会直接降级 policy findings
  （这是既有白名单机制）；为安全复核应使用 `--no-waiver --template-policy` 或
  `template --contract ... --no-waiver`。结构硬错误/未知指令/越界/CFG 错误始终
  不可豁免。
- plan 级规则只在解析 ELF 的精确 SHA 命中时触发；如果换了同 kernel 名但字节不同的
  ELF，`validate_elf` 会在 plan 校验中先失败（SHA/recipe/结构），不会跳过。
- 负例 3-pass 用例是在合成 word 序列上验证候选拒绝；它不代表对任意长度扩展的
  通用拒绝器，仅覆盖已知的多段拼接形态。
- 未实现真机/模拟执行；设备侧仍遵循 AGENTS.md：lead 放行窗口、`.devlock` 持锁、
  timeout、单次最小执行、异常即停、不得重启/刷机/改系统分区。

**复现命令**
```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
ELF=artifacts/xmnpu/p2probes/probe_ProbePackRowF32_f339c7137e.elf
PLAN=artifacts/xmnpu/p2probes/pl1_desc_pack.xkg
tools/mlvenv/bin/python tools/xmnpu_guard.py elf "$ELF" --template-policy --no-waiver --summary
tools/mlvenv/bin/python tools/xmnpu_guard.py template "$ELF" --contract multi_tma_pass_v1 --no-waiver --summary
tools/mlvenv/bin/python tools/xmnpu_guard.py plan "$PLAN" --template-policy --no-waiver --summary
tools/mlvenv/bin/python tools/xmnpu_preflight.py "$PLAN" --elf-root artifacts/xmnpu/p2probes --template-policy --summary
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
```
- 参考：kc-elem m07835 的结构总结；`notes/xmnpu-p2-probes.md` §3.2/§4.1；
  `tools/xmnpu_guard.py` L296/L4125/L4298/L5721；任务板 task-75（P-L1 静态复核）。

### 9.31 `multi_tma_pass_v1/v2` 真机 FAIL 冻结拒绝、d4c/06 语义与回退（2026-12-22 08:52，P2 探针）

**范围**：kc-guard2 接替 kc-guard 完成 task-85。只改 `tools/xmnpu_guard.py`、
`tools/test_xmnpu_guard.py`、本笔记；未改 kc-elem 的 ELF/plan/manifest/生成器
（`tools/xmnpu_p2_probes.py`、`tools/xmnpu_kernels_p2probe.py`、`notes/xmnpu-p2-probes.md`），
未触设备、未 git 提交。本节为 v1 真机 FAIL 后的 fail-closed 记录与 v2 静态复核。

> **2026-12-22 08:32 最新更新（最终状态）**：`multi_tma_pass_v2` 单次真机运行也
> **FAIL**（out sha256 `e5c991de…47e` 与 v1 完全相同，1024/1024 全为 pass0 公式，
> pass1 未生效；rc0、无重启、设备健康）。v2 的“sync7/sync3 仅末段”假设被证伪，
> lead 已决定停止 multi-pass 单核 TMA 打包路线，转每 pass 独立节点回退。guard 已把
> v2 ELF/plan 也冻结为 fail-closed 拒绝，并撤回 v2 模板注册/分发；**以下
> “三、四、五”为 08:28 时的历史记录，现状以“六”为准**。

**一、v1 真机 FAIL 与 fail-closed 冻结（已落盘）**
- 证据（kc-elem 07:05 单次真机，lead 批准）：ELF `artifacts/xmnpu/p2probes/
  probe_ProbePackRowF32_f339c7137e.elf`（sha256 `f339c7137e58a00b0b27004245f0a764f33bb5a5dbc9571fab15bd4acb5a3481`）
  + plan `artifacts/xmnpu/p2probes/pl1_desc_pack.xkg`。out sha256 `e5c991de…` 与 expected
  `5dd41c78…` 不等；1024/1024 元素全为 pass0 公式 `1.5x-0.25`，row1/3 应得 pass1 公式
  `-0.25x+1.5`；rc0、无重启、boot_id `26dedf3e` 不变、uptime +0.37s（设备健康）。
  kc-elem 静态根因：stock 686 核扫描 `sync7+sync3` 后 727/727 紧跟 `d4c/06` 且只在末段
  出现；pass0 的 `sync7+sync3` 被扫描器当成段末，提前收敛 TMA store，pass1 未写入。
- guard 冻结：
  - `DEVICE_FAILED_ELF_SHA256` 含 v1 sha → `_validate_elf_uncached` 在任何 waiver/模板
    降级前直接产生 hard `ELF_DEVICE_FAIL_RECORDED`（`NONWAIVABLE_CODES` 含之）。
  - v1 从 `TEMPLATE_CONTRACTS`（`--contract multi_tma_pass_v1` 已不是合法 choices，CLI
    在 argparse 层退出码 2）、`TEMPLATE_ELF_CONTRACTS`、`REVIEWED_P1_ELF_SHA256` 移除；
    `--template-policy` 不再有 v1 checker 可降级 policy finding。
  - `validate_plan` 解析到节点 ELF 的 sha ∈ `DEVICE_FAILED_ELF_SHA256` 时产生 hard
    `PLAN_PL1_DEVICE_FAILED`（`NONWAIVABLE_CODES` 含之），在 ELF 校验之前即拒绝；
    v1 节点不再走 `_pl1_plan_node_check`。
  - 结论验证：v1 ELF `--template-policy` 与 `--no-waiver --template-policy` 均 FAIL
    （`ELF_DEVICE_FAIL_RECORDED` + 残留 policy/TEMPLATE 错误，全部不豁免）；v1 ELF 显式
    `--contract multi_tma_pass_v2` FAIL（22 errors，含 TEMPLATE_*）；v1 plan 在
    `--template-policy`（以及默认 waiver 下）均 FAIL（19 errors，含 `PLAN_PL1_DEVICE_FAILED`）；
    preflight（`tools/xmnpu_preflight.py`）无论 `--allow-waiver`/`--template-policy` 组合均
    rc=1（实测 `--allow-waiver --template-policy`：targets=1 plans=1 elfs=1、errors=9、
    `ELF_DEVICE_FAIL_RECORDED` + `PLAN_PL1_DEVICE_FAILED` + `TEMPLATE_*` + 未豁免
    `ISA_SYNC/CTRL_UNVERIFIED`），保留不可豁免错误码。（guard CLI 的 `plan`/`elf` 子命令
    只有 `--no-waiver`，无 `--allow-waiver`；`--allow-waiver` 是 preflight 选项。）
    v1 真机失败状态为**永久记录**，不得再被任何豁免/模板/注册表放行。

**二、d4c/06 语义**
- 既有笔记（`notes/xmnpu-isa-ctrl-sync.md` §2.3，task-50 语料观测）：`d4c/06` 不是分支，
  观测为**精确 word `0xd4c00f0600000000`**（reg=0, low=0, b5l=0xf）；其前一条 8,381/8,381
  为 `0xd600070100000000`（`d60/01 b5l=7 low=0`）或 `0xd600030200000000`
  （`d60/02 b5l=3 low=0`）；CFG 中按 fallthrough 处理（不视为分支）；真实语义未解码
  （G-03）。guard 分类为 policy `ISA_CTRL_UNVERIFIED`（精确 word + 邻域形状不符则
  `ISA_CTRL_FORM_UNEXPECTED`）；v1/v2 模板契约允许 stock prefix/suffix 原样出现、并把
  2×CTRL（v2 为词 63 与 suffix 首词，v1 为词 63 与词 112）作为模板策略降级（waived）。
- v1 静态根因（kc-elem）：686 个 stock 核中 727/727 个 `d4c/06` 紧跟 sync7+sync3 且只在
  末段；v1 的 pass0 中段 `sync7+sync3` 被扫描器当作段末标记，提前收敛 TMA store，导致
  pass1 未写入（输出全为 pass0 公式）。即 **d4c/06（及与它成对的 sync7/sync3）是段末/尾部
  标记形态，出现在中间会截断后续 pass 的 TMA 流水**，并不是“每段必须的退出指令”。
- kc-asm 初步（08:17，经 kc-elem 转述）：该 word 全库 564 核 / 2522 个 marker；DemoAdd
  w54/w68 成对定界 body；**同段多个 a20 合法**；v1 失败最可能原因是中段 sync7+sync3
  破坏后续 pass 流水。方向与 kc-elem 根因一致。kc-guard2 已直接消息 kc-asm 请其确认
  精确语义与“仅末段 vs 每段”约束；截至本节落盘，其直接回复尚未到（见协调记录）。
- **kc-asm 直接确认（2026-12-22 09:10）**：stock 语料中 `d4c/06` 固定出现在
  SDP/TMA 固定体尾部（前面常见 `a20/sync7/sync3` 序列）；编码 `d4c` 的 low 只有
  subop=0x06，**无 s20 目标位，静态并非跳转**；它更像**体/段终止标记而非屏障**；
  **没有证据它能作为多 TMA 同核 pass 之间的安全分隔**（v2 单核多 TMA 仍 FAIL）。
  建议 guard 不把 `d4c/06` 当通用多-pass 标记，新 kernel 只按已验证 stock 配方复用
  整段后缀。该确认与 08:32 v2 真机 FAIL 一致，并补充说明：即便不把它当分支，也不能
  据此推出它可安全出现在多 pass 中间；多 pass 同核路线已停用，回退每 pass 独立节点。
- 结论/风险：没有证据表明 `d4c/06` 是“每个 pass 必须的结束/退出/barrier”；现有语料反而
  支持它作为成对段末标记、出现在中间会截断流水。因此 v2（pass0 止于 a20、仅末段
  a20;sync7;sync3 后接 stock suffix）在静态与已知语义上可行，**但不是硬件语义已证**；
  若 kc-asm 后续确认它必须在每段末尾，则 v2 不可行，回退方案为每 pass 独立 kernel/节点
  （每段独立 a20;sync7;sync3;d4c/06），需新 ELF/plan、新精确 SHA 与新契约，不得放宽
  v2 的“pass0 无 sync7/sync3”检查来迁就。

**三、v2 产物与契约（08:28 历史记录；注册/分发已被“六”撤回，结构 checker 仅 forensic）**
- 产物（kc-elem 生成，guard 只读绑定）：
  - ELF `artifacts/xmnpu/p2probes/probe_ProbePackRowF32V2_1cf3a6338f.elf`，
    sha256 `1cf3a6338f01ae4824c781b3632e00ff2ca549844beacb40e93fb777674f992e`，
    2624 B / 160 words，kernel `ProbePackRowF32V2`。
  - plan `artifacts/xmnpu/p2probes/pl1_desc_pack_v2.xkg`（420 B，sha256 `cdb80be06e3b1d8c69bfd9718e2cb77e5ced929ea5614ee075d8bc4effef9f2e`，
    见 p2-probes §4.5）：`buf t 4096 zero`、3 个 TMA 参数
    `arg=tma:t:3:0:512,2,1:512,2,1,1:512,1,1,1`、`arg=u32:1069547520`、
    `arg=u32:3196059648`、`arg=u32:0`；`block=512,1,1 dispatch=2,1,1 traversal=0
    shared=0x20000`；node kernel=`ProbePackRowF32V2`、ELF=`probe_ProbePackRowF32V2_1cf3a6338f.elf`。
  - v1 证据文件 `probe_ProbePackRowF32_f339c7137e.elf` / `pl1_desc_pack.xkg` 保留未覆盖。
  - kc-elem 08:31 确认：上述 v2 ELF/plan 文件名与 sha **冻结不变**；input sha `e4a2e576…32615`、
    expected sha `5dd41c78…4dd8`；manifest stage=`stage-4b-pl1-v2-guard-approved-awaiting-device-window`；
    kc-elem 复跑 `test_xmnpu_p2_probes.py` 136/136 PASS、preflight（`--allow-waiver
    --template-policy`）PASS（unwaived_errors=0 warnings=0 waived=24，plan waived=12、
    ELF waived=12）。若产物将来变更须先报新 sha 由 guard 复核。
- 精确结构（`MULTI_TMA_PASS_V2_*` 常量，严格 160 words = 154 逻辑 + 6 NOP pad，不再允许
  追加 NOP）：presave `[6,7]` 9 words；stock prefix word 9..63（55 words，与 v1 相同）；
  body word 64..109（46 words）：
  - pass0 word 64..83（20 words，base=0，TMA 参数槽 6/7，p6→p7）：movi_v(1,0)、RAMP、offsetsA、
    offsetsC（原入）、a00 T=8 reg=1、movi/add（索引）、sync4/canonical、mul/add（缩放+偏置）、
    movi_v(11,0)、ADD(0,10,11)、**a20 T=0 reg=1 收尾，无 sync7/sync3**。
  - pass1 word 84..109（26 words，base=+1024 B，TMA 参数槽 7/6 交换）：同 pass0 结构，但
    在 movi/add 后先 `movi11_1024 + add(8/10,11)` 加 base，且末尾 `a20; sync7; sync3`
    之后接 stock suffix。
  - stock suffix word 110..153（44 words，含 word110 `0xd4c00f0600000000`，即 d4c/06）；
    pad word 154..159（6 NOP）；`.k_abi/.k_info/.k_arg` 同 v1。
  - 检查器 `_multi_tma_pass_v2_check_kernel`：候选/解析/白名单 op/寄存器/常量偏移/描述符/
    sync 位置/槽位/meta/总长度全部精确校验；任何偏移产生 `TEMPLATE_*` hard error，
    不被 `--template-policy` 降级。kc-guard 直接对真实 v2 ELF 调用该校验器：candidate=True、
    errors=[]（与 kc-elem 产物吻合）。
- 注册与分发：`TEMPLATE_CONTRACTS["multi_tma_pass_v2"]`；
  `TEMPLATE_ELF_CONTRACTS[1cf3a633…] = "multi_tma_pass_v2"`；
  `_validate_elf_with_template_policy` 用 v2 candidate/checker；`validate_template_policy_elf`、
  `_tp_run_contract`、`validate_template_elf`、`validate_template_words` 均支持 v2；
  `validate_template_words(words, "multi_tma_pass_v2", ...)` 可独立校验。
  v2 ELF **不**加入 `REVIEWED_P1_ELF_SHA256`（无泛化 SHA 白名单）：默认 `validate_elf`
  在 `waiver=True` 下仍因 policy findings 失败；必须走 template 契约
  （`--template-policy` 或 `--contract multi_tma_pass_v2`）才 PASS。
- plan 级硬规则：`validate_plan` 仅当节点 kernel=`ProbePackRowF32V2` 且解析 ELF
  sha==`PL1_V2_ELF_SHA256` 时调用 `_pl1_plan_node_check`（L5721+）；3 TMA 同 buffer/fmt=3/
  gid=0,1,2/P1=`[512,2,1]`/P2=`[512,2,1,1]`/P3=`[512,1,1,1]`、buffer 声明且 ≥4096 B、
  后三参数 u32(kind=1,size=4,ptype=0)、block=(512,1,1)、dispatch=(2,1,1)、traversal=0、
  shared=0x20000；违规报 `PLAN_PL1_ARGS/TMA/BUFFER/LAUNCH` hard errors。规则绑定精确 SHA，
  不影响其它 kernel。

**四、08:28 时本地静态验证（历史记录；v2 正例性质已被“六”的 fail-closed 取代）**
- `tools/mlvenv/bin/python tools/xmnpu_guard.py template
  artifacts/xmnpu/p2probes/probe_ProbePackRowF32V2_1cf3a6338f.elf
  --contract multi_tma_pass_v2 --no-waiver --summary` → PASS（errors=0 warnings=12
  infos=1 waived=12；12=10×ISA_SYNC_UNVERIFIED + 2×ISA_CTRL_UNVERIFIED）。
- `... guard.py elf <同上 v2 ELF> --template-policy --summary` → PASS（waived=12）；
  `... guard.py elf <v2 ELF> --summary`（默认 waiver 无 template）→ FAIL（policy findings
  未豁免，符合有意设计）；`... template <v2 ELF> --contract multi_tma_pass_v1` 已不可选。
- `... guard.py plan artifacts/xmnpu/p2probes/pl1_desc_pack_v2.xkg --template-policy
  --no-waiver --summary` → PASS（waived=12，无 PLAN_PL1_*）；解析 plan 正确认到
  `ProbePackRowF32V2` + 1cf3a633…；`validate_plan(..., waiver=False, template_policy=True)`
  PASS，`waiver=True, template_policy=True` PASS。
- `... xmnpu_preflight.py artifacts/xmnpu/p2probes/pl1_desc_pack_v2.xkg
  --elf-root artifacts/xmnpu/p2probes --template-policy --summary` → PASS（rc=0，
  errors=0 warnings=0 waived=12）；`--allow-waiver --template-policy` 亦 PASS。
  `--allow-waiver` 单独（不带 template-policy）→ FAIL（policy findings 仍在；与旧契约一致）。
- 负例（全部产生不可豁免 `TEMPLATE_*` 或 `PLAN_PL1_*`、被守卫拒绝）：v1 形 pass0
  (word82/83) 加 sync7/sync3、pass1 头部加 sync7/sync3、pass0 缺 a20/重复 a20/a20 在 a00
  前、pass1 缺 sync7 或 sync3、base 1536/2048/改 v9/缺失/未加 1024、pass1 槽位不交换、
  pad 非 NOP（word159）、a00/a20 错 T、未知 body op、prefix/suffix 词位改动（word110
  d4c/06、word113、word20）、额外 NOP 176 words、截断 154 words、three_passes、
  retired v1 48-word layout、meta `.k_abi/.k_info/.k_arg` 改动；plan 级 gid/fmt/P1/P3/
  混用 buffer/buffer 4095/参数数量/u64/block/dispatch/
  traversal/shared 负例均被 `PLAN_PL1_*` 拦截；v1 各入口被拒（见上）。
- 测试统计：
  - `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → **ran=123, failures=0,
    errors=0, skipped=0 → PASS**（`TestMultiTmaPassV1` 改写为 v1 拒绝对照，含
    `test_v1_is_retired_and_fail_closed` / `test_v1_plan_and_cli_rejected` /
    `test_preflight_never_releases_v1`；新增 `TestMultiTmaPassV2` 6 项：正例+注册表、
    错契约拒绝、word 变异负例、ELF/CLI 负例、plan 正负例、preflight 放行；旧 119 中 3 FAIL
    全部修复；v1 契约 CLI 走 argparse exit 2 单独断言）。
  - `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` → **35/35 PASS**。
  - `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**
    （36.1s，FAILS: []；本次未改内核/图编译器/ONNX 前端）。

**五、08:28 时真机待办、风险与回退（已被“六”取代；multi-pass 真机路线已停止）**
- **v2 真机 NOT RUN（待 lead 放行窗口）**。放行条件建议：仅 `pl1_desc_pack_v2.xkg` +
  精确 ELF sha 1cf3a633…，单次最小运行、`.devlock` 持锁、timeout 15–20 s、运行前后检查
  boot_id/root；预期 row0/2 公式 `1.5x-0.25`、row1/3 公式 `-0.25x+1.5`（1024 f32 逐元素
  对比、out sha256 记录），rc0、无重启；异常立即停并按 AGENTS.md §7 离线分析，不得盲试。
- 风险：v2 的语义仍未被硬件证明；d4c/06 在 v1 被扫描器当段末是失败根因，v2 依赖
  “d4c/06 只在末段一次”的假设（待 kc-asm 确认）；若硬件存在额外的整 kernel 结束状态
  要求（如 sync7 在每次 store 后必须配对），仍需实测验证。guard 只能证明结构位型，
  不证明数据语义/硬件可见性。
- 回退：若 v2 不可行或 d4c/06 必须每段，采用每 pass 独立 kernel/节点（每段独立
  a20;sync7;sync3;d4c/06），需新 ELF/plan、新精确 SHA 与新契约，不得放宽 v2 的
  “无 sync7/3”检查来迁就。
- 未完成/交接：kc-asm 的 d4c/06 语义确认（见协调记录）；kc-elem 产物文件名/sha 最终
  确认；lead 放行后由持有设备锁的代理执行 v2 单次真机并回填本节状态；notes §9.30 旧
  正例记录已标注撤销。

**六、v2 真机 FAIL 与 fail-closed 冻结（2026-12-22 08:32–08:52，最终状态）**
- **真机证据**（kc-elem 08:32 单次窗口，lead 批准；plan
  `artifacts/xmnpu/p2probes/pl1_desc_pack_v2.xkg`、block=512,1,1 dispatch=2,1,1
  traversal=0、`.devlock` + timeout 15 s、仅 1 次）：
  `midaGraphInstantiate -> 0 (0.305 ms)`；
  `LaunchGraphAsync=0 StreamSync=0 DeviceSync=0 (1.038 ms)`；health before/after
  boot_id `26dedf3e…`、root uid=0、无重启。
  out 4096 B sha256 `e5c991dedeb012f395a674abce1fd015ffb183e5ce547fc69317ed832547847e`
  **与 v1 完全相同**，≠ expected `5dd41c78…`；rows 0/2 == f0 == expected，rows 1/3
  == f0（应 f1），pass1 仍未生效。证据：
  `artifacts/xmnpu/p2probes/device_pl1_v2_out.bin`（sha 同 `e5c991de…`）、
  `device_pl1_v2.log`（sha `db2733e0cc0e46dcf7c11335dbb03630ebac219795452d7000489f8fc089a343`）；
  kc-elem 记录于 `notes/xmnpu-p2-probes.md` §4.5（guard 不改该文件）。
- **根因证伪**：v2 按“非末段 pass 无 sync7/sync3、仅末段 a20;sync7;sync3 后接 stock
  suffix”修改后输出与 v1 **逐字节相同**，说明 v1 的“中段 sync7/sync3 被扫描器当段末、
  提前收敛 TMA store”根因假设并不足以解释/解决 pass1 未生效问题；多 pass 单核 TMA 打包
  的真实硬件/运行时语义仍未查明。lead 已决定**停止该路线**（v1/v2 均不再上机），
  不再为 multi-pass 单核模板申请设备窗口；后续转为**每 pass/每行独立单 pass 节点**
  （已验证的单 TMA 描述符单 pass 路径 + 已证 P-M1 计数循环思路），需新 ELF/plan、
  新精确 SHA 与新契约，由 kc-elem 离线产出后再由 guard 静态复核。
- **guard fail-closed 冻结（已落盘）**：
  - `DEVICE_FAILED_ELF_SHA256` 新增 v2 条目
    `1cf3a6338f01ae4824c781b3632e00ff2ca549844beacb40e93fb777674f992e` →
    `_validate_elf_uncached` 在任何 waiver/模板降级前产生不可豁免 hard
    `ELF_DEVICE_FAIL_RECORDED`；v1/v2 ELF 在 `validate_elf`、`validate_template_policy_elf`、
    `validate_template_elf`、`--template-policy`、`--no-waiver`、preflight 下全部
    fail-closed。
  - 新增 `DEVICE_FAILED_PLAN_SHA256`：`PL1_PLAN_SHA256`
    `88de6223724eb32a35d833c95a1554e1ce878d9fc8fdbdabdafe7fab9173eb8c`（v1
    `pl1_desc_pack.xkg`）与 `PL1_V2_PLAN_SHA256`
    `cdb80be06e3b1d8c69bfd9718e2cb77e5ced929ea5614ee075d8bc4effef9f2e`（v2
    `pl1_desc_pack_v2.xkg`）。`validate_plan` 在读入后、baseline/waiver/模板处理前
    检查 plan sha，命中即 hard `PLAN_PL1_DEVICE_FAILED`（`NONWAIVABLE_CODES` 含之）；
    节点循环对解析 ELF 仍以 `ELF_DEVICE_FAIL_RECORDED`/`PLAN_PL1_DEVICE_FAILED` 拒绝。
  - 撤回 v2 注册/分发：`TEMPLATE_CONTRACTS` 移除 `multi_tma_pass_v2`（仅剩
    `counted_loop_v1`、`tma_pointwise_v1`、`tileir_pointwise_v1`）；
    `TEMPLATE_ELF_CONTRACTS` 移除 `1cf3a633…`（multi_tma_pass_v1/v2 均不注册、
    也不进 `REVIEWED_P1_ELF_SHA256`）；`_validate_elf_with_template_policy` 只保留
    `tileir_pointwise_v1` 候选/检查/降级；删除 `MULTI_TMA_PASS_WAIVER_REASON`；
    `validate_template_policy_elf` 仅接受 None/`tileir_pointwise_v1`，显式
    `--contract multi_tma_pass_v1/v2` 在 argparse 层 exit 2；`validate_template_words`
    对 multi 契约返回 `TEMPLATE_CONTRACT_UNKNOWN`；`validate_template_elf` 显式 multi
    契约返回 `TEMPLATE_CONTRACT_UNKNOWN`（base 仍含 `ELF_DEVICE_FAIL_RECORDED`）。
  - 移除 plan 级 `_pl1_plan_node_check` 调用（v2 节点 hook 删除，函数/常量/checker
    保留仅作 forensic 与变异负例测试，不再参与放行判定）；`--template-policy` 与
    `template` 子命令 help 明确 multi_tma_pass_v1/v2 已退役；`_pl1_plan_node_check`
    docstring 标 RETIRED。
- **验证结果（2026-12-22 08:50，离线）**：
  - `guard.py plan artifacts/xmnpu/p2probes/pl1_desc_pack_v2.xkg --template-policy
    --summary`、`--no-waiver --template-policy`、`--no-waiver` 均 rc=1 FAIL（含
    `PLAN_PL1_DEVICE_FAILED` 与未豁免 `ELF_DEVICE_FAIL_RECORDED`）；
    `guard.py elf <v2 ELF> --no-waiver --template-policy` / `--template-policy` 均
    rc=1 FAIL（`ELF_DEVICE_FAIL_RECORDED`）；`guard.py template <v2 ELF> --no-waiver`
    与 `--contract tileir_pointwise_v1 --no-waiver` 均 rc=1 FAIL；`--contract
    multi_tma_pass_v1/v2` 均 argparse exit 2。
  - `xmnpu_preflight.py pl1_desc_pack_v2.xkg --elf-root artifacts/xmnpu/p2probes`
    在 `--allow-waiver` 与 `--template-policy` 的全部 4 种组合下均 FAIL（rc=1），
    errors 含 `PLAN_PL1_DEVICE_FAILED` 与 `ELF_DEVICE_FAIL_RECORDED`；仅 v2 ELF 亦
    FAIL；新伪造的 v2 plan（指向 v2 ELF）同样被 `ELF_DEVICE_FAIL_RECORDED` +
    `PLAN_PL1_DEVICE_FAILED` 拒绝，且不再触发任何 `PLAN_PL1_TMA/ARGS/LAUNCH/BUFFER`。
  - `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` →
    **ran=122, failures=0, errors=0, skipped=0 → PASS**。测试改动：
    `TestMultiTmaPassV1` 的 policy-elf 放行循环收缩为 (None, tileir_pointwise_v1)，
    并对 multi 显式契约断言 `TEMPLATE_CONTRACT_UNKNOWN`（v2 不再在 TEMPLATE_CONTRACTS
    的断言也已改为 assertNotIn）；`TestMultiTmaPassV2` 由 6 项正例契约改写为 5 项
    fail-closed/forensic 测试：`test_v2_is_retired_and_fail_closed`（sha 登记/
    未注册、validate_elf 四种 waiver×template 组合均 ELF 拒绝、policy_elf/
    template_elf 拒绝、validate_template_words multi→CONTRACT_UNKNOWN、真实 v2 工件
    直接过 `_multi_tma_pass_v2_check_kernel` forensic 正例）、
    `test_wrong_contract_is_rejected`（v2 当 tileir / v1 ELF 当 v2 均拒）、
    `test_negative_word_mutations`（25 个 word 变异 + abi/info/arg 变异经
    `_multi_tma_pass_v2_check_kernel` 直调全部报 `TEMPLATE_*`；因契约已不可分发，
    走直接校验器）、`test_plan_and_cli_rejected`（真实 plan/新伪造 plan/全部 CLI 组合
    拒绝 + argparse exit 2）、`test_preflight_never_releases_v2`（plan/ELF/新伪造 plan
    在 allow_waiver×template_policy 组合下全部不放行）。
  - `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` → **35/35 PASS**。
  - `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**
    （36.2s，FAILS: []）。
- **真机待办/风险**：v2 及整个 multi-pass 单核模板不再上机，无待执行真机窗口。
  回退“每 pass 独立节点”由 kc-elem 离线实现，新产物须新 ELF/plan sha + 新模板契约
  静态复核后，再按 lead 放行流程决定是否真机；kc-guard2 保持待命、不触设备。
  风险：d4c/06 与 sync7/sync3 的真实硬件语义仍未查明，v1/v2 的静态根因假设已被证伪，
  回退方案同样需以单 pass 已验证路径为基线并保持严格结构/精确 SHA 绑定。

**协调记录**
- 2026-12-22 08:27 已 `send_message` kc-asm 询问 d4c/06 语义及“仅末段 vs 每段”的约束与
  回退方案；已 `send_message` kc-elem 确认 v2 ELF/plan sha、d4c/06 语义一致性、p2-probes
  §4.5 记录。
- 2026-12-22 08:31 kc-elem 回复（已并入上文）：v2 ELF/plan 文件名与 sha 冻结；d4c/06 在 v2
  与 v1 为同一 stock 精确 word（v2 word 110、v1 word 112、prefix word 63 同），无自造/中段
  marker；转述 kc-asm 08:17 初步语义（见“二、d4c/06 语义”）；p2-probes §4.5 为 v2 规格；
  manifest stage=`stage-4b-pl1-v2-guard-approved-awaiting-device-window`；其复跑 p2_probes
  136/136 PASS、preflight v2 PASS（waived=24）、v1 被 fail-closed 拒绝。
- kc-asm 直接回复截至 08:32 未到（agent running）；收到后在此追加/修正本节语义段。
- 2026-12-22 09:10 kc-asm 直接回复 `d4c/06` 语义（已并入“二、d4c/06 语义”末条：
  low 仅 subop=0x06、无 s20 目标位、非跳转、更像体/段终止标记而非屏障、不能作为
  多 TMA 同核 pass 安全分隔、建议新 kernel 复用整段 stock 后缀）。同消息询问
  int8 GC 节点（`qconv_i8/qlinear_add_u8/qgap_u8/qlinear_matmul_u8/qcast_u8`）的
  静态登记/validate 白名单与 guard 测试命令；guard 侧答复见下条（09:11）：
  guard 无硬编码 GC op 白名单，放行取决于节点引用的 ELF 是否通过精确 SHA/模板
  契约；需 kc-asm 提供 op→ELF 映射、kernel 名、sha256、plan 样例与 args。
- 2026-12-22 09:11 已回复 kc-asm：guard 为 ELF 级精确 SHA/模板契约校验（GC plan 层
  不维护 op 白名单）；新 int8 节点接入前需提交 op 清单、每个 op 产生的/引用的 ELF
  路径+sha256+kernel 名、plan 节点 args/extra 样例；若 ELF 已登记则直接复用，
  否则静态审阅后加入 `REVIEWED_P1_ELF_SHA256`/模板契约；自测命令
  `tools/mlvenv/bin/python tools/test_xmnpu_guard.py`、
  `tools/test_xmnpu_preflight.py`、`tools/xmnpu_guard.py elf|plan ... --summary`、
  `tools/xmnpu_preflight.py <plan> --elf-root <dir> --summary`。
- 2026-12-22 08:46 kc-elem 通报 v2 真机 FAIL（见上），请求把 v2 ELF/plan sha 加入
  fail-closed 并回报错误码/生效文件/测试；guard 08:52 已回复：v2 ELF
  `1cf3a633…f992e` → `ELF_DEVICE_FAIL_RECORDED`，v2 plan `cdb80be0…f9f2e` →
  `PLAN_PL1_DEVICE_FAILED`，生效文件 `tools/xmnpu_guard.py`、`tools/test_xmnpu_guard.py`、
  本 notes §9.31，测试 guard 122/122、preflight 35/35、QA 26/26 PASS。

**复现命令**
```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
V2ELF=artifacts/xmnpu/p2probes/probe_ProbePackRowF32V2_1cf3a6338f.elf
V2PLAN=artifacts/xmnpu/p2probes/pl1_desc_pack_v2.xkg
# fail-closed 拒绝复现（均 rc=1 FAIL；--contract multi_tma_pass_v1/v2 为 argparse rc=2）
tools/mlvenv/bin/python tools/xmnpu_guard.py elf "$V2ELF" --template-policy --no-waiver --summary
tools/mlvenv/bin/python tools/xmnpu_guard.py plan "$V2PLAN" --template-policy --no-waiver --summary
tools/mlvenv/bin/python tools/xmnpu_guard.py plan "$V2PLAN" --no-waiver --summary
tools/mlvenv/bin/python tools/xmnpu_preflight.py "$V2PLAN" --elf-root artifacts/xmnpu/p2probes --allow-waiver --template-policy --summary
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
```
- 参考：kc-elem 的 v1 真机 FAIL 结论（07:05 单次运行）；kc-elem `tools/xmnpu_p2_probes.py`
build_multi_tma_pass_v2 / `tools/xmnpu_kernels_p2probe.py` build_pack_row_f32_v2 /
`notes/xmnpu-p2-probes.md` §4.5（v2 规格；§4.3 是 v1 原模板 spec）、
`notes/xmnpu-isa-ctrl-sync.md` §2.3（d4c/06 观测不变量）；
`tools/xmnpu_guard.py` 常量（`PL1_*`/`DEVICE_FAILED_*`）、v2 checker（forensic，约
L4442+）、`_pl1_plan_node_check`（forensic，约 L6026+）；
task-85（guard 冻结 v1 + v2 契约）、task-83（kc-elem v2 生成器）。

### 9.32 task-85 后续：task-75 row-fallback 单 pass 产物复核入册与 `tileir_pointwise_v1_rowparam`（2026-12-22 09:50，P2 探针）

**范围与结论**
- lead 08:38 停用 multi-pass 路线后，kc-elem 改为“每行独立单 pass”回退（未触设备）：
  复用已验证 `tile_pointwise_f32.elf` 的 `tileir_pointwise_v1`（stock 固定 LAUNCH
  参数槽、TMA 3 描述符）与行 `subbuf` 别名、serial edges；无新 ISA、无新模板语义。
- 本次静态复核/入册于 09:50 完成（当时 **device NOT RUN**）；09:51/09:53 在 lead 批准的
  串行单次窗口中两组合真机 **PASS**（见下“真机验证”，由 kc-elem 执行），不改 kc-elem 文件；
  改动限于 `tools/xmnpu_guard.py`、`tools/test_xmnpu_guard.py`、本 notes。
- 结论：scalar row 组合直接符合既有 `tileir_pointwise_v1` 精确 SHA 契约，复核入册；
  rowparam 组合的 `T=9` 参数描述符载入形态为既有 `tools/xmnpu_tileir.py` rowparam
  发射路径直出（无自造指令），经**最小规则扩展**纳入同一 v1 模板族并新增独立契约
  `tileir_pointwise_v1_rowparam`（仅精确 SHA 绑定，任何改动 ELF 仍落入普通 v1 并拒）。
  `multi_tma_pass_v1/v2` 的 fail-closed 拒绝保持不变。

**入册资产（`artifacts/xmnpu/p2probes/`，sha256 已二次核验）**
- scalar 组合（既有 v1 契约）：
  - plan `pl1_row_scalar.xkg` sha `7aaf2bc9bf69d70cc9743ac32821b6d56a29e2ed04844cadd36aa856b812379d`；
  - ELF `row_affine_f32_w256.elf` sha `d356818794d4d176921dab6b953a794fae00ea3f86348543040986c5e927114c`
    （2480B，kernel `tile_7c787be4d3`，W=256/R=1，144 words，ps=9/suf=86，body 22 words
    与 stock affine）。expr `a*p6+p7`；4 节点共享 1 ELF，args 槽 6/7 交换 p6/p7，槽 8=0。
- rowparam 组合（新增 `tileir_pointwise_v1_rowparam`）：
  - plan `pl1_row_param.xkg` sha `f853111947ca9d935269d43f34661306d947420d4463187e322aa488092c6f95`；
  - ELF `row_param_affine_f32_w256.elf` sha `c25b43fba28c74cd3257524aba5a2b985c1caa09b1a4bd54197408245e78cac9`
    （2352B，kernel `tile_7148b066d6`，W=256/R=1，128 words，ps=0/suf=79，body 24 words）；
  - p 数据 `pl1_row_param.p.bin` sha `f2341617b871af07b5e9529a60b449a7adfc1a3c11271145359c6aed16cafd5e`；
    plan 4 节点 + `subbuf p__r{r} p r*8 8`。
- 两者 stock 固定位 `d4c/06`×2 + `sync` 共 11 个位置（与既有 P1/TileIR v1 模板同源），
  仍由 `--template-policy`/`REVIEWED_P1_ELF_SHA256` 作为 policy-only WARN 豁免（不静默
  放行）：row_affine waived=11，row_param waived=13（含 2 组 T=9 参数组 sync4）。

**静态复核依据**
- row_affine：body 22 words 与 stock affine kernel 逐 word 一致（只换 kernel 名/expr
  参数槽），属既有 `tileir_pointwise_v1` 精确 SHA 契约，不放松任何检查。
- row_param：body 24 words（head 2 + offsets 6（uses_a=True/uses_b=False ea=4 ec=4）+
  expr 10（T=8 tensor load+sync4 加 2 组 param load 四元组）+ tail 6）：
  `movi_v(9,0x2000)` → `a00 b4=0 T=9 low=0x04109000 reg=3` → `sync4` →
  `vec602 b4=0 low=0x3101 reg=1`（f32 mul，src_a=1,src_b=3）；
  `movi_v(9,0x2004)` → `a00 T=9 reg=3` → `sync4` →
  `vec602 b4=1 low=0x3101 reg=1`（f32 add）；随后 canonical tail
  `sync_canon, movi_v(11,0), add0, a20, sync7, sync3`。
  与 `tools/xmnpu_tileir.py` 的 rowparam 发射（`movi_v(9,0x2000+4*idx)` +
  `A.word(0xA00, f32["b4"], (f32["b3"]<<24)|0x100000|(9<<12), reg=dst, b5l=0)`）逐字吻合；
  T=9 为内部参数描述符窗口（desc1/box=2），由此前“T 集合仅 {8}”误拒。
- 未经本契约扩展时现状为 FAIL：`TEMPLATE_BODY: offset setup uses_a=True/uses_b=False
  disagrees with load T set [8, 9]`（kc-elem 留存
  `artifacts/xmnpu/p2probes/row_fallback_preflight.txt`）。

**guard 规则扩展（最小、fail-closed、精确 SHA）**
- 新增契约常量 `TILEIR_V1_ROWPARAM_CONTRACT = "tileir_pointwise_v1_rowparam"`；
  `TEMPLATE_CONTRACTS` 增加同名字典条目（description/status/evidence）；
  `TEMPLATE_ELF_CONTRACTS` 仅登记：`d3568187…114c → tileir_pointwise_v1`、
  `c25b43fb…cac9 → tileir_pointwise_v1_rowparam`；两者加入
  `REVIEWED_P1_ELF_SHA256`（普通 strict 无 waiver 仍因 ISA_SYNC/ISA_CTRL 等 policy-only
  findings 拒绝，`--allow-waiver` 才豁免；策略检查用 `--template-policy` 或
  `validate_template_elf` 且**不依赖** SHA 白名单）。
- `_validate_elf_with_template_policy` 按 `TEMPLATE_ELF_CONTRACTS[sha]` 自动选契约：
  登记为 rowparam 才以 rowparam 模式校验并采用 `TILEIR_V1_ROWPARAM_WAIVER_REASON`；
  其余（含未登记/被篡改 ELF）一律普通 `tileir_pointwise_v1`，T=9 仍被拒（保持
  fail-closed）；`validate_template_policy_elf` 允许显式传入两契约，未知契约报
  `TEMPLATE_CONTRACT_UNKNOWN`。
- 新校验函数 `_tileir_v1_check_rowparam_expr`（v1 body checker 内仅在 rowparam=True
  时调用）：
  - body offsets 必须 rowparam 形态（uses_a=True、uses_b=False、ea=ec=4、in_b4=out_b4=0）；
  - T=8 tensor load 仍按 v1 检查；T 集合 = {8, 9}；
  - 每个 param 组必须为 `movi_v(9, 0x2000|0x2004)` → `a00 f32 T=9 load`（dst≠9）→
    `TILEIR_V1_SYNC4` → 紧随 `f32 vec602` 且 src_a/src_b 之一消费该 loaded reg
    （b4∈{0,1,2,3}=f32 mul/add/min/max，dst≠9）；至少一组；
  - 任何不在四元组内的 T=9 load、param index≠0/1、move reg≠9、缺 sync4、load 未消费、
    v9 被其他指令读写、int b4、T=8 tensor load 被改成 T=9 等一律 TEMPLATE_* ERROR；
  - 普通 `tileir_pointwise_v1` 路径完全不变（仍拒 T=9 / rowparam body）。

**本地验证（主机，无设备）**
- `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → **126/126 PASS**（较 §9.31 的 122
  新增 `TestTileirV1RowparamPolicy` 4 项：registry/正例、plan/CLI、契约错配与
  retired 契约、11 个 rowparam 变异 + row_affine 变异；全部 fail-closed）。
- `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` → **35/35 PASS**。
- `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**（35.5s，
  FAILS: []）。
- `tools/mlvenv/bin/python tools/xmnpu_preflight.py
  artifacts/xmnpu/p2probes/pl1_row_scalar.xkg artifacts/xmnpu/p2probes/pl1_row_param.xkg
  --allow-waiver --template-policy --summary` → **PASS** rc=0，
  `targets=2 (plans=2 elfs=2) unwaived_errors=0 unwaived_warnings=0 waived=24 missing=0`；
  逐项：scalar plan PASS waived=11、rowparam plan PASS waived=13、row_affine ELF PASS
  waived=11、row_param ELF PASS waived=13；无 TEMPLATE_* ERROR。
- CLI 行为：`plan <row plan> --no-waiver --template-policy --summary` rc=0；
  `plan <row plan> --no-waiver --summary` rc=1（仅 ISA_SYNC/ISA_CTRL policy findings）；
  `template <row_param> --contract tileir_pointwise_v1_rowparam --no-waiver --summary`
  rc=0；同一 ELF 用 `--contract tileir_pointwise_v1` rc=1；`--contract multi_tma_pass_v1/v2`
  argparse exit 2（契约已退休）。
- 复核确认 rowparam 发端有据：kc-elem 报告两模式 interpret 与
  `pl1_desc_pack.expected.bin` 逐字节一致、`test_xmnpu_p2_probes.py` 146/146 PASS、
  QA 26/26 PASS；本 notes 仅记录其证据，不代替其自测。

**限制与风险**
- `tileir_pointwise_v1_rowparam` 只接受精确 SHA `c25b43fb…cac9` 的该 ELF；rowparam
  仅支持 f32（b4∈{0,1,2,3}）、仅 2 个 param index（0/1）、且每个 T=9 参数载入必须
  紧随 sync4 被 f32 ALU 立即消费；若 kc-elem 生成器未来改寄存器分配、增加 rowparam
  数量/其它 dtype 或跨组复用，须生成新 ELF 并重新提交静态复核（不得复用本 SHA 契约）。
- guard 无 plan 层 GC op 白名单：plan 放行仍取决于其引用的 ELF 通过精确 SHA/模板契约，
  以及 plan 结构/TMA/依赖检查；`p.bin`/数值结果不在 guard 静态职责内（由 interpret
  与真机验证负责）。
- `d4c/06` 语义仍未由硬件反汇编确认（见 §9.31：kc-asm 判断 low 仅 subop=0x06、无跳转
  目标位、更像段/体终止标记而非屏障，不能作为多 pass 安全分隔）；row-fallback 为单
  pass 每行独立节点，沿用 stock 后缀固定位，guard 不对其运行时语义作额外断言。
- **device 状态（10:07 更新）**：两组合已于 2026-12-22 09:51/09:53 由 kc-elem 在 lead
  批准的单次串行窗口内各跑一次真机 **PASS**：scalar `pl1_row_scalar.xkg` +
  `row_affine_f32_w256.elf`（Instantiate 0.788ms，LaunchGraphAsync=0 StreamSync=0
  DeviceSync=0，1.089ms）、rowparam `pl1_row_param.xkg` +
  `row_param_affine_f32_w256.elf` + `p.bin`（Instantiate 0.681ms，Launch=0
  StreamSync=0 DeviceSync=0，1.248ms）；两次 out sha 均为 `5dd41c78…dd8`，
  1024/1024 f32 bit-exact；健康 before/after boot_id 不变、root uid=0。scalar 与 rowparam
  各只跑一次、无重启/无重试。guard 契约未因此放宽或改动；v1/v2 multi-pass 继续
  fail-closed。本次记录不触发 guard 再上机，guard 仍不触设备、不提交 git。
  风险：`d4c/06` 语义仍无硬件反汇编确认（现仅真机行为符合预期）；若 row-fallback
  生成器改动（SHA/寄存器分配/param 数量或索引/dtype）须重新静态复核，不能沿用本契约；
  rowparam 的 desc1 参数窗口语义目前仅对本精确 SHA+plan 真机实证有效。

**协调记录**
- 2026-12-22 10:06 kc-elem 通报 row-fallback 两组合真机 PASS（scalar 09:51、rowparam
  09:53；out sha `5dd41c78…dd8`、1024/1024 bit-exact、健康正常），preflight 四文件
  `targets=4 (plans=2 elfs=2) unwaived_errors=0 unwaived_warnings=0 waived=48 missing=0`
  （刷新 `artifacts/xmnpu/p2probes/row_fallback_preflight.txt`）；证据
  `device_rf_scalar_out.bin/.log`、`device_rf_rowparam_out.bin/.log`；manifest
  `stage-4e-row-fallback-device-pass`、`device_verified` 加两 row 项。guard 侧仅登记
  追踪记录，契约不变，v1/v2 fail-closed 不变。
- 2026-12-22 09:29 kc-elem 通报 row-fallback 两组合（scalar/rowparam）资产与 preflight
  现状（scalar PASS、rowparam 因 T=9 参数载入被 v1 误拒），请求复核入册并评估
  `tileir_pointwise_v1` rowparam 形态扩展；本回复/实现见上。
- 截至本节落盘（09:50）未收到 kc-elem/kc-asm 新的 d4c/06 语义更新；若后续收到新语义
  且影响 row-fallback 可行性，将立即报告 lead 并更新规则/本 notes。
- 维持 §9.30/§9.31 冻结：`multi_tma_pass_v1/v2` 产物继续 fail-closed 拒绝。

**复现命令**
```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
tools/mlvenv/bin/python tools/xmnpu_preflight.py \
  artifacts/xmnpu/p2probes/pl1_row_scalar.xkg artifacts/xmnpu/p2probes/pl1_row_param.xkg \
  --allow-waiver --template-policy --summary
tools/mlvenv/bin/python tools/xmnpu_guard.py plan artifacts/xmnpu/p2probes/pl1_row_param.xkg \
  --no-waiver --template-policy --summary
```

### 9.33 task-85 后续：GC `row_fallback` 封装 ELF 精确 SHA 入册与 f16→u8 边界（2026-12-22 11:10，P2 探针）

**范围与触发**
- kc-elem 2026-12-22 10:51 通报：GC `row_fallback` 集成落盘，GC 生成的 row-view ELF
  与 `xmnpu_p2_rowfallback.py` 探针产物**仅封装不同**（module 名 `tileir.mida` vs
  `row_fallback_p2.mida`，ELF 小 8B），kernel 名相同；默认无字段路径与 15 个冻结
  模型 plan sha/bytes 15/15 不变；GC/plan 未用于任何真机。
- lead 同日指示：复核并登记 GC 新 ELF 精确 SHA，与已真机 PASS 的探针 ELF 作逐字节
  diff 并作为真机证据映射；f16→u8 仅本地、标 device NOT RUN，谨慎处理；不改
  kc-elem 文件；跑 guard/preflight/QA 回归并更新本 notes §9.33。
- 本任务全程离线：未上机、未改 kc-elem 文件、未 git 提交；v1/v2 multi-pass 继续
  fail-closed（§9.30/§9.31 不变）。

**新资产（GC 离线 emit，用 `tools/test_xmnpu_tileir_rowfallback.py` 构造 IR +
`xmnpu_graph_compiler.compile_graph` 可重现；sha256 与 kc-elem 通报逐一吻合）**

| 资产 | 文件名 | 大小 | kernel | kernel `.k_text` sha256 (len) |
|---|---:|---:|---|---|
| GC scalar row_fallback | `tile_7c787be4d3bf.elf` | 2472 B | `tile_7c787be4d3` | `24c51c94101c88c4…5d6c978e5` (1152 B) |
| GC rowparam row_fallback | `tile_7148b066d648.elf` | 2344 B | `tile_7148b066d6` | `c140847a420b3b35…04cf09abb` (1024 B) |
| GC f16→u8 rowparam | `tile_fc6903def60a.elf` | 2472 B | `tile_fc6903def6` | `f27fd926a8567f1e…5c17f4ff9` (1152 B) |

- 文件 sha256（入册值）：
  - scalar：`9028b0fa9509f2a37da2389824df9b2e499f8407c3bf16ba9fca87ac198583e7`；
  - rowparam：`c87ec5695e57978c930896f5e5c222276d983aad0ccb76e31184badef60051e9`；
  - f16→u8：`170d58efa0102dded1311b322d3cd123ae572ca0f683ea38be0234debe3a11b8`。
- 离线生成 plan（未登记为冻结 plan，不进 DEVICE_FAILED_PLAN_SHA256）：
  - scalar `plan.xkg` sha256 `7d992626ae5b853e62ddfed60a1bfda94034312ba981c5b978cc882e97f9726b`（4 row 节点）；
  - rowparam `plan.xkg` sha256 `84d8f0491d95714534308c2b2ac2b3049a991045d4f3a759b56aed3ae4c1db30`（4 row 节点 + 行 subbuf）；
  - f16→u8 `plan.xkg` sha256 `c4757c358984e6fc7843f29cea6385816f9cedbdd9234d17703e626dc6fb82de`（3 row 节点）。
- 真实 GC 写出路径（`tools/xmnpu_tileir_ops.py:460-475`）在写 ELF 后调用
  `xmnpu_tileir_provenance.write_tile_recipe_for_compiled()` 生成同目录
  `tile_<12hex>.recipe.json`（`RECIPE_FORMAT=xmnpu-tileir-recipe-v1`）；失败会删除
  半成品 ELF。本次复核的 /tmp 产物也写了 recipe，但入册后 guard 对这三个精确 SHA
  的 provenance 门按既有 BASELINE 规则跳过（见下）。

**逐字节 diff 结论（make_*_ir 重建 vs 已入册探针/已复核 c31）**
- scalar：GC `tile_7c787be4d3bf.elf`（2472 B）vs 探针 `row_affine_f32_w256.elf`
  d3568187…114c（2480 B，真机 PASS 09:51）：
  - `.k_text.tile_7c787be4d3` 1152 B **逐字节相同**（sha 24c51c94…978e5），
    `.k_abi`=`201000013026000018000000`、`.k_info`=`000000000000000007000000`、
    `.k_arg`=`000302030403060207020802` 均相同，`.comment`/`.shstrtab`/程序头相同；
  - 差异仅 `.strtab`（38 B vs 29 B，module 名 `row_fallback_p2.mida` vs
    `tileir.mida`；kernel 名相同）、`.symtab` 的 st_name 偏移、e_shoff/节偏移
    （0x728 vs 0x730，整体少 8 B）。
- rowparam：GC `tile_7148b066d648.elf`（2344 B）vs 探针
  `row_param_affine_f32_w256.elf` c25b43fb…cac9（2352 B，真机 PASS 09:53）：
  - `.k_text.tile_7148b066d6` 1024 B **逐字节相同**（sha c140847a…9abb），
    abi/info/arg 相同；差异同上仅 module 名、symtab 偏移、e_shoff（0x6a8 vs 0x6b0）。
- f16→u8：GC `tile_fc6903def60a.elf`（2472 B）vs 已复核 c31 wide
  `artifacts/xmnpu/tileir/wide/tile_755d2fda1724.elf` 4d0c1f00…6969（2472 B）：
  - `.k_text` 1152 B **逐字节相同**（sha f27fd926…f4ff9）、abi/info/arg 全相同，
    文件大小相同，均 module `tileir.mida`；即同一 recipe（f16-in + f32-rowparam +
    u8-out；756/0c CVT、d40/00 NOP、mixed load b4 0x50/0x0）。c31 的结论（plain
    `--allow-waiver` PASS，`--template-policy` 仍 TEMPLATE_*，device NOT RUN）同样适用。
- **真机证据映射**：scalar/rowparam 的 GC 封装与已真机 PASS 的探针仅 module 名/ELF
  封装差 8 B、kernel 字节相同，按 lead 要求登记为证据映射；**GC 封装本身未单独
  上机**，module 名对加载器的影响未单独设备验证（仅既存行为推断）。

**guard 改动（`tools/xmnpu_guard.py`，仅精确 SHA 登记/描述更新）**
- `REVIEWED_P1_ELF_SHA256`：
  - 更新两条探针描述：`device NOT RUN` → 真机 PASS 09:51/09:53（out sha
    `5dd41c78…dd8`，1024/1024 bit-exact，证据 `device_rf_scalar_out.bin/.log`、
    `device_rf_rowparam_out.bin/.log`）；
  - 新增 GC scalar `9028b0fa…83e7`、GC rowparam `c87ec569…51e9`（注明 kernel
    `.k_text` 等于 device-PASS probe、GC wrapper NOT RUN、plan sha、waived=11/13）；
  - 新增 GC f16→u8 `170d58ef…11b8`（注明 kernel `.k_text` 等于 c31 wide
    4d0c1f00…6969、device NOT RUN、plain waiver 可过但 template-policy 仍
    TEMPLATE_*、ISA_CTRL x2 + ISA_SYNC x11）。
- `TEMPLATE_ELF_CONTRACTS`：
  - 新增 GC scalar `9028b0fa…` → `tileir_pointwise_v1`；
  - 新增 GC rowparam `c87ec569…` → `tileir_pointwise_v1_rowparam`；
  - **f16→u8 `170d58ef…` 有意不入表**（配方超出 v1/rowparam 模板语法，与 c31 同一
    边界；不新增模板规则、不放宽语法）。
- 未改：`DEVICE_FAILED_ELF_SHA256`/`DEVICE_FAILED_PLAN_SHA256`（v1/v2 fail-closed
  不变）、模板规则代码、默认阈值、反汇编/语义假设。
- 安全边界说明：登记到 `REVIEWED_P1_ELF_SHA256` 后 SHA 进入
  `BASELINE_ELF_SHA256 = frozenset({...}) | frozenset(REVIEWED_P1_ELF_SHA256)`，
  `validate_elf` 对动态命名 `tile_<12hex>.elf` 的 recipe 重放门（`sha not in
  BASELINE_ELF_SHA256` 才强制）按既有规则跳过，保留 policy-only 豁免；这是既有
  评审登记语义，不是放宽模板。任何字段修改都会产生新 SHA：若仍用动态名且无正确
  recipe，则 hard `ELF_TILEIR_PROVENANCE_MISMATCH`，且模板检查（如适用）拒绝；
  已用“body 首词改 NOP”的篡改测试验证。

**静态复核 GC 改动（无新 ISA 生成路径）**
- `tools/xmnpu_graph_compiler.py` 与 row_fallback 相关的 2 处改动：
  1. `TO.node_nodes(...)` → `TO.node_rows(...)`：`node_rows` 在
     `_row_fallback_requested(nd)` 为假时直接 `return node_nodes(...)`，默认路径
     字节级等价；仅显式 `row_fallback: True` 的 `tile_pointwise` v1 节点展开为每行
     一个节点（tile_pointwise 节点内已有 v1 指令生成，未新增 ISA 生成路径）。
     `node_rows` 规则：单共享 row-view ELF/kernel（rows=1、width=W、stride*=W）；
     TMA 仍 3 描述符 + 3 个 u32 参数（rowparam desc1 box=kW）、
     `block=512 dispatch=1 traversal=0 shared=0x20000`；r=0 用父缓冲、r>=1 建
     `<nid>__r{r}_a/_b/_p/_c` 行 subbuf 别名；r=0 才列 in_names，GC 串行边
     row{r}→row{r+1}；warnings/ELF 均由既有 TileIR 后端生成。
  2. 别名 4 元组：`for al in tn["aliases"]` 取 `(name,parent,off[,size])`，有第 4
     元就用显式 size（单行字节省略），旧三元组仍按 `bufs[parent]["size"] - off`；
     `add_alias`/plan `subbuf` 写出逻辑不变，只是把单行大小显式化。无新指令/描述符
     类型。
- kc-elem 11:08 追加 `E_ROW_ALIGN`（`tools/xmnpu_tileir_ops.py::_row_view_nd`）：
  行输入别名 `(W*in_elem)%16!=0` 或行输出别名 `(W*out_elem)%16!=0` 编译期拒绝
  （如 W=7 f32 行 28B、W=4 u8 行 4B）；p 行参别名 8/16/24B 按 pl1_row_param 真机
  PASS 证据保留。该检查只拒绝未对齐 shape，已生成 ELF 字节/SHA 不变；本 notes
  已复核代码存在并对齐规则匹配，kc-elem 报告其本地 `test_xmnpu_tileir_rowfallback.py`
  16/16、QA 26/26、15 模型 plan 不变（本任务独立复跑该测试见下）。
- 范围说明：当前 `git diff -- tools/xmnpu_graph_compiler.py` 还包含 kc-asm 的 int8
  lower 钩子（`import xmnpu_int8_ops as I8OPS`、`op in I8OPS.OPS` 时
  `I8OPS.compile_node(nd)` / `interpret_gc()`），不属本任务，未审计其语义；它不
  改变 row_fallback 分支/既有 ELF 生成路径，未用于真机。

**本地验证（主机，2026-12-22 11:09–11:10，无设备）**
- `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → **129/129 PASS**（6.5 s；
  较 §9.32 的 126 新增 `TestRowFallbackGcWrappers` 3 项：registry/kernel 字节映射、
  GC 封装模板/plan 边界（scalar/rowparam PASS waived=11/13；f16→u8 仅
  plain-waiver PASS、template-policy FAIL、plan 同）、篡改 body 词丢失 SHA 后
  provenance 硬拒绝）。
- `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` → **35/35 PASS**。
- `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**
  （37.6 s，FAILS: []）。
- `tools/mlvenv/bin/python tools/test_xmnpu_tileir_rowfallback.py` →
  **16/16 PASS**（含 `neg_row_align`，独立复跑确认 kc-elem 报告）。
- GC 产物 preflight（在 `/tmp/guard_gc_review/` 重建，命令加 `--elf-root`）：
  - `scalar/plan.xkg` + ELF，`--allow-waiver --template-policy --summary` → **PASS**
    rc=0，`targets=1 (plans=1 elfs=1) unwaived_errors=0 unwaived_warnings=0 waive=11
    missing=0`；plan PASS waived=11（elf_refs=4），ELF PASS warnings=11 waived=11；
  - `rowparam/plan.xkg` + ELF 同参数 → **PASS** rc=0，waived=13（plan/ELF 均 13，
    elf_refs=4）；
  - `f16u8/plan.xkg` + ELF `--allow-waiver --template-policy --summary` → **FAIL**
    rc=1，unwaived_errors=4（codes：`TEMPLATE_BODY x1, TEMPLATE_CONTROL x1,
    TEMPLATE_OP x1, TEMPLATE_SYNC x1`；ELF errors=9、waived=13；plan errors=4、
    waived=13）；
  - 同一 f16u8 plan 仅 `--allow-waiver --summary` → **PASS** rc=0，waived=13
    （ELF warnings=13）；与 c31 wide 边界一致。
- 单元直测（API）：scalar/rowparam GC ELF `validate_elf(strict=True, waiver=False,
  template_policy=True)` ok 且 waived 分别 11/13；`validate_template_elf` auto 选
  对契约；`validate_plan(..., elf_root=dir, template_policy=True)` ok；f16u8 GC ELF
  template_policy 失败（仅 `TEMPLATE_*`，无 device-fail code），plain waiver 成功。

**限制与风险**
- scalar/rowparam 的真机证据来自 kernel 字节相同的探针封装；GC 封装（module
  `tileir.mida`、8 B 差异）未单独上机。如 lead 要求“封装级”真机证据，仍需单次窗口。
- f16→u8 `tile_fc6903def60a.elf` 与 c31 wide 同 recipe，**device NOT RUN** 且
  template-policy 仍拒绝；若未来要用模板契约放行，必须扩展 v1/rowparam 语法并
  重新静态评审，不能只加 SHA。其数值语义目前仅有 kc-elem 本地测试/interpret
  证据（本次未独立验证数值结果）。
- 登记到 REVIEWED 后这三种精确 SHA 不再强制 recipe 重放（既有 BASELINE 机制）；
  真实 GC 产物会写 recipe，但手工构造并命中这些 SHA 的 ELF 只能靠 SHA 匹配保证。
  任何 kernel/plan/args 改动必须走新 SHA 评审。
- GC 生成的 plan sha 仅为离线 /tmp 证据，不作为冻结 plan；GC 后续若改 plan 注释/顺序，
  需重新记录。guard 仍无 GC op 级白名单，安全仍由 ELF 精确 SHA/模板 + plan 结构
  检查承担。
- `E_ROW_ALIGN` 仅约束 W*elem 16B 对齐；Rowparam 的 p 行别名（8/16/24B）按已通过
  真机证据豁免，若未来 kW/offset 变化需重新评估。

**协调记录**
- 2026-12-22 10:51 kc-elem 通报 GC row_fallback 集成与新 SHA（scalar/rowparam/
  f16→u8，未触设备；详见 `notes/xmnpu-p2-rowfallback.md` §6）。
- 2026-12-22 10:51 lead 指示复核入册、逐字节 diff + 真机证据映射、f16→u8 标
  device NOT RUN、静态复核 GC 2 处改动、更新 notes §9.33 并回报。
- 2026-12-22 11:08 kc-elem 通报 `E_ROW_ALIGN`（不改 guard、不改已生成 ELF SHA）。
- 本任务未触发设备运行、未改 kc-elem 文件、未 git 提交；v1/v2 fail-closed 保持。

**复现命令**
```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
tools/mlvenv/bin/python tools/test_xmnpu_tileir_rowfallback.py
# GC 产物重建/登记验证在 test_xmnpu_guard.py::TestRowFallbackGcWrappers 内完成；
# 手工 preflight（/tmp/guard_gc_review 由 GC 重建）：
tools/mlvenv/bin/python tools/xmnpu_preflight.py /tmp/guard_gc_review/scalar/plan.xkg \
  --elf-root /tmp/guard_gc_review/scalar --allow-waiver --template-policy --summary
tools/mlvenv/bin/python tools/xmnpu_preflight.py /tmp/guard_gc_review/rowparam/plan.xkg \
  --elf-root /tmp/guard_gc_review/rowparam --allow-waiver --template-policy --summary
tools/mlvenv/bin/python tools/xmnpu_preflight.py /tmp/guard_gc_review/f16u8/plan.xkg \
  --elf-root /tmp/guard_gc_review/f16u8 --allow-waiver --template-policy --summary   # 期望 FAIL rc=1
```

### 9.34 kc-elem P2 loopgen 设计评审意见（2026-12-22 11:15，仅评审，未实现模板）

评审对象：`notes/xmnpu-p2-loopgen-design.md`（kc-elem 11:10，仅 notes，未改 tools）。
结论：**接受**两层命名（`tile_loop` IR vs guard 模板）与双模板拆分
`alu_loop_v1`（P-M1 同构，先离线落）/`tma_loop_v1`（等 P-L2a 语义表与真机 PASS），
但实现前 guard 契约需按下列收紧；本评审未改 guard 模板或 loopgen，待 lead 派实现。

**`alu_loop_v1` 契约（首版只允许 P-M1 同构）**
- 基线（已入册 probe-only，`REVIEWED_P1_ELF_SHA256`）：`probe_aluLoopProbe_6502085dd8.elf`，
  sha `6502085d…22ba2`，1696 B / 48 words，kernel `aluLoopProbe`，
  `.k_abi=101000002026000018000000`、`.k_info=000000000000000004040000`、
  `.k_arg=000302030403`（slots 0/2/4 dtype 3）；计划 `pm1_alu_loop.xkg`：
  `arg=ptr:out arg=ptr:in arg=u64:8`，无 extra（默认 block=128/dispatch=1/traversal=1），
  `out[0..7]=1..8`、其余 0；06:20 真机单次 PASS。
- 固定字模（必须逐字节校验）：word0..2 `pre_prologue`（`702/02 reg=4 low=0`、
  `702/02 reg=12 low=0x3f800000`、`d60/01` sync）；word3..19 copyKernel 前缀/流初始化
  （含 word11 `d02/13 reg=fa low=0x6004`、word18 `d44/02 reg=f7 low=0x10`）；
  word20 VMEM load `800/00 reg=0 low=0x04000802`；word25 VMEM store
  `820/00 reg=0 low=0x04000800`；word26..33 tail（`d20/00 s11=0xa`、`d02/06`×3
  low `0xa004/0x6000/0x6002`、`d20/00 s12/s13=7`、`d02/13 reg=fa low=0xc004`、
  `d4c/02 reg=fa low=0xffff3`→target 20）；word34 `d00/21 reg=f7 low=0x80f7`；
  word35 `d40/01 EXIT`；word36..47 `d40/00` NOP；总长 48 words。
- 可变区仅 body ALU 钩子（word21..24 的已批准 TileIR f32 ALU/CVT 配方；P-M1 为
  `602/01 reg=4 low=0xc104`、`d60/01`、`512/00 reg=0 low=0x4000`、`d60/01`）与
  `pre_prologue` 常量初始化。首版建议先固定为 P-M1 精确 4/3 words；若允许长度变化，
  必须按结构锚点（load/store/EXIT/尾序列）校验并动态验证：`d4c/02` 的 signed-20
  `target=i+s20(low)` **必须等于 load/body 入口**（P-M1 33-13=20），`d44/02` target
  必须等于 epilogue（34）；不得出现其它 `d00`/分支/EXIT。
- 寄存器/指令约束：ALU 钩子只允许批准的向量目的寄存器（首版 `v4`）与源（`v4/v12`），
  不得写骨架标量/流寄存器（s0/s2/s4/s6/s10/s11/s12/s13/s247/s250 等），不得生成
  TMA/描述符/sync7/sync3；sync 只允许 P-M1 的 `d60/01`（`0xd600010100000000`）。
- plan 契约：`arg=ptr:X arg=ptr:Y arg=u64:<len>`（顺序固定，u64 必须落 slot4/5），
  无 TMA/额外 u32；`len` 静态上限由 buffer/参考检查（首版文档限 `len<=buffer_len/4`，
  真机只验过 len=8、block=128；生成器未列入白名单的 (len,block) 必须报错）。
  与 `row_fallback` 互斥；节点 extra 默认与 P-M1 一致或按模板明确白名单（expr 泛化
  前不改 block/traversal/dispatch）。
- 负例（首版测试应覆盖）：word11 low 改 `0x6008` / word32 改 `0xc008`（slot8 count）、
  arg 改 `u32` 或 slot4→8/dtype 改；任一 d00 自造（word13/14/16/34 改 b4/low 或新增）；
  `d4c/02` target 改 19/21（非法回跳）、`d44/02` target 改 33/35；sync 改 b4≠01 或
  sync2/4/7/3（含 body 插入 sync7/3）；body 混入 TMA（`a00/a20/c00`、sync4）；
  load/store op/b4/reg/low 改动；meta 改（abi/info/arg、arg 截短）；ELF 非 48 words、
  NOP padding 非零/尾部指令改、kernel 名/metadata 不符；plan 参序错误、多 loop/嵌套、
  带 TMA 参数、`row_fallback: True` 与 `loop` 同时。guard 对未入册 SHA 一律不自动豁免。

**`tma_loop_v1` 契约（P-L2a 前不实现、不入表）**
- `supports()` 必须 False 并报 `E_LOOP_UNVERIFIED`，不产生含 TMA 循环/回边的 ELF；
  不把候选 ABI `[0x0300,0x0302,0x0304,0x0306]`（A@0/B@2/count@4/C@6；C binding
  low 暂拟 `0x806/0x20806`）当已验证：尤其 `c00/50` reg 不固定、slot→窗口映射
  在 stock 语料中不可外推（0x4000 只是 C@slot4 的已验证配方）；P-L2a 必须给出
  精确绑定字/窗口/坐标推进编码与真机对拍，再由 guard 按 P-L2a 序列固化模板。
- P-L2a 语义表至少要回答：count u64@slot4 与 TMA 描述符槽共存；循环内 TMA load/store
  顺序、`sync(1,4)` 等每轮同步配方（禁止未验证 sync 组合）；advance 编码/单位
  （`none` 之外全部 pending 拒绝）；epilogue 仅 `sync7+sync3` 且**紧接** stock suffix
  `d4c/06`，中段禁止 sync7/sync3；`sink=per_iter` 与 `tail_box` 初始拒绝；`box<=512`、
  `rows_per_block`/行步长/16B 行对齐（沿用 `E_ROW_ALIGN`）；单循环（禁止多 pass
  形态）；与 `row_fallback` 互斥；与 `tile_pointwise_v1` 不共享 body 校验器。
- plan args 契约：A/B/count/C 槽位须与 `.k_arg` 实际类型（TMA dtype2 vs u64 dtype3）
  一致，候选槽集合 `[0,2,4,6]` 待 P-L2a 证实；负例：count 非 slot4、C 槽 low 仍
  0x804/0x20804、4+ 描述符/未知窗口、per_iter、中段 sync7/3、多 pass 形态、
  回跳目标错误、box>512、行未对齐、TMA arg 数/类型不符。

**其他**
- 设计稿 §7 item 3 的 GC `row_fallback` 三 SHA 已在 §9.33 入册（`9028b0fa…`/
  `c87ec569…` 进模板；`170d58ef…` 仅 REVIEWED、device NOT RUN）；请 kc-elem 更新
  设计稿该条（不代改其文件）。
- `alu_loop_v1` 可先落离线 guard 模板 + 负例（不动真机、不产新 ELF），但需 lead
  派实现任务并明确“首版是否允许 hook 长度变化/新 kernel 名”；在此之前不修改
  `TEMPLATE_CONTRACTS`/`TEMPLATE_ELF_CONTRACTS`。真机仍每项单独 lead 窗口。

### 9.35 task-92：P-L2a `tma_loop_v1` 探针 ELF/plan 复核入册（2026-12-22 12:10，P2 探针）

**登记对象（lead 12:00 方案 B 裁决后的最终版，旧 9f5e68ad 作废不登记）**

- ELF：`artifacts/xmnpu/p2tmaloop/probe_ProbeTmaLoopF32_3bc935fea2.elf`
  sha256 `3bc935fea2056d05cdfce92e67db812aa572fcf470f0c3276a093ed4b80500f6`，
  2040 B，1 kernel `ProbeTmaLoopF32`，text 64 words = **49 逻辑 + 15 NOP 对齐**
  （47 words/旧 `9f5e68adb1…` 版保留为历史，**未**入 TEMPLATE_ELF_CONTRACTS /
  REVIEWED_P1 / DEVICE_FAILED，用 `tma_loop_v1` 显式契约会报
  `TEMPLATE_SHA_UNKNOWN`）。
- plan：`artifacts/xmnpu/p2tmaloop/pl2a_tmaloop.xkg` sha256
  `1630b95a39172dd33333b6029f25c405c43a994679fe6068dd3e500e61ddf5da`
  （kc-asm 11:48 重写，指向 3bc935fea2 ELF；buf a/c 各 4096 B，2 TMA args
  `tma:a:3:0:512,2,1:512,2,1,1:512,1,1,1` + `tma:c:3:1:…` + `u64:2`，
  block=512 dispatch=1 traversal=0 shared=0x20000）。
- 结构（guard `_tma_loop_v1_check_kernel` 逐字锁定）：stock copyKernel
  prefix 0..14；idx15 `d44/02` → epilogue idx45（早退不执行 TMA）；idx16..19
  恰 2 描述符（A slot0 low 0x800/0x20800 reg16/0；C slot2 low 0x802/0x20802
  reg16/2）；idx20..27 固定 setup（v1=0,v4=0x100,v5=0x2000,v12=0x800,v13=1.0f,
  RAMP 0x1100）；**idx28 固定 stock `d4c/06`（a00 前）**；idx29..40 单计数循环
  （a00 T=4 @29、d60/01 b5l=4 stock load wait @30、602/01 f32 add @31、
  sync canon @32、movi_v11 @33、602/14 v0=v5 @34、a20 T=0 store @35、
  v4/v5 += 0x800 @36/37、s12=s13=7 @38/39、d02/13 0xc004 @40）；idx41
  `d4c/02` → idx29；idx42 SYNC7(1,0,0,7)、idx43 SYNC3(2,0,0,3)、**idx44 固定
  stock `d4c/06`（SYNC3 后、epilogue 前）**、idx45 stock epilogue
  `d00/21 0x80f7`、idx46 EXIT、idx47/48 NOP、idx49..63 NOP 对齐；
  `_tma_loop_v1_check_kernel` 为唯一结构验证器（meta 精确 abi/info/arg
  `201000013026000018000000` / `000000000000000007000000` / `000302030403`）。
- 负例：`d4c/06` 仅允许 idx28/44 的精确 stock 字形
  `0xD4C00F0600000000`（lead 裁决 B）；任何其它位置/字形、`d4c/06` 当分支或
  屏障、`d4c/02` 回跳/早退目标改、`d44/04`、`f00`、`d02/06`、`d54`、
  `d60` 其他形式、SYNC7/3 出现在循环中段、额外描述符、多 pass（>1 a00 或
  >1 a20）、>512 box、非规定 TMA 槽/窗口、count 非 slot4 或 1..4 越界、
  count 与 TMA rows 不一致、缓冲区未声明/不足/同名、launch 属性改动，全部
  fail-closed（TEMPLATE_* / PLAN_TMA_LOOP_*，非豁免）。
- **为什么允许两枚 stock `d4c/06`**：kc-asm 最终探针按 stock TMA 体同构把
  a00/a20 夹在两个固定段终止 marker 之间（stock 语料 727/727 紧跟 sync7+sync3
  且在仅末段出现），lead 12:00 裁决 B 接受；`d4c/06` 仍是 stock 固定段终止
  marker 语义（非分支/非屏障），其**位置/语义未真机验证**。
- guard 改动（`tools/xmnpu_guard.py`；写范围仅 guard/test/notes）：
  `NONWAIVABLE_CODES` + `PLAN_TMA_LOOP_{ARGS,TMA,COUNT,BUFFER,LAUNCH,ELF}`；
  `TEMPLATE_CONTRACTS["tma_loop_v1"]`（`status` 含 device NOT RUN）；
  `TEMPLATE_ELF_CONTRACTS[3bc935fe…] == "tma_loop_v1"`；
  `REVIEWED_P1_ELF_SHA256` 加 3bc935fe… 条目（旧 SHA 不入）；
  `_tma_loop_v1_check_kernel` / `_tma_loop_v1_check_elf_raws`；
  `_validate_elf_with_template_policy` 对 tma_loop 运行结构检查后，把
  `ISA_SYNC_UNVERIFIED`/`ISA_CTRL_UNVERIFIED`/`ISA_CTRL_FORM_UNEXPECTED`
  降为 waived WARN 并记 `TMA_LOOP_V1_WAIVER_REASON`（不依赖整块 SHA 入册）；
  `validate_template_policy_elf`/`_tp_run_contract`/`validate_template_elf`

  - 允许 `tma_loop_v1` 并做**精确 SHA 绑定**（其它文件 `TEMPLATE_SHA_UNKNOWN`）；
  `_tma_loop_plan_node_check` + `validate_plan` hook（按 `nd.kernel ==
  ProbeTmaLoopF32` 精确 SHA 绑定；不是该 SHA 报 `PLAN_TMA_LOOP_ELF`）；
  CLI help 更新。
- 验证命令/结果（未触设备、未 git 提交、未改 kc-asm/kc-elem 文件）：
  - `tools/mlvenv/bin/python -m py_compile tools/xmnpu_guard.py` → OK。
  - `guard elf --no-waiver` 3bc935fe ELF → **FAIL errors=6**
    （`ISA_CTRL_FORM_UNEXPECTED` x1 + `ISA_CTRL_UNVERIFIED` x2（d4c/06@0xe0）
    + `ISA_SYNC_UNVERIFIED` x3（d60/01 b5l=4@0xf0 + SYNC7/3））；
    `guard elf --no-waiver --template-policy` → **PASS errors=0 waived=6**
    （warnings 6：上述 1+2+3 降级 waived WARN）；默认 waiver（REVIEWED 入册）→
    PASS errors=0 waived=6。
  - `guard plan --no-waiver --template-policy` 真实 plan → **PASS errors=0**，
    waived=6（ELF 侧 policy）；默认 waiver + template-policy 同样 PASS；
    `guard template --contract tma_loop_v1`（或自动）+ `--no-waiver` → PASS；
    旧 9f5e68ad 显式契约 → FAIL `TEMPLATE_SHA_UNKNOWN` + ISA_SYNC x3。
  - `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → **135/135 PASS**
    （新增 `TestTmaLoopV1Policy` 6 项：注册/常量、正例+旧探测拒绝、负例
    19 词变异 + meta/kernel 绑定、有效 plan/CLI、负例 15 项 plan 变异、
    preflight）；`tools/test_xmnpu_preflight.py` → **35/35 PASS**；
    `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` →
    **26/26 PASS**（总 38.5 s）。
  - `xmnpu_preflight.py artifacts/xmnpu/p2tmaloop/pl2a_tmaloop.xkg`
    默认（strict、无 template-policy）→ 仅 6 个 ISA policy errors（见上），
    非放行；`--allow-waiver --template-policy` 或 `--template-policy` → PASS
    `unwaived_errors=0 waived=6`（ELF ref sha=3bc935fea205 核对通过）。
  - 既有 plan/ELF sha 未改（本任务仅改 `tools/xmnpu_guard.py`、
    `tools/test_xmnpu_guard.py`、`notes/xmnpu-guard.md`；`git status --short`
    仅这 3 个文件）。
- 结论：`tma_loop_v1` 已按 lead 裁决 B 入册（offline-structural，exact SHA
  binding，`device NOT RUN`），strict 不放行且“默认 fail-closed、显式
  policy/waiver 才降级”符合本项目既有守卫约定。

- **2026-12-22 12:18 追记：本契约已撤销并冻结** — 3bc935fe ELF + plan
  1630b95a… 在 12:15 真机单次运行输出全零（FAIL），已加入
  `DEVICE_FAILED_ELF_SHA256` / `DEVICE_FAILED_PLAN_SHA256`、从
  `TEMPLATE_ELF_CONTRACTS` / `TEMPLATE_CONTRACTS` / `REVIEWED_P1_ELF_SHA256`
  移除，测试改为 fail-closed；详见 §9.36。

### 9.36 P-L2a 真机 FAIL 与 fail-closed 冻结（2026-12-22 12:18，未触设备）

- **真机结果（2026-12-22 12:15，lead 批准的修正封装单次窗口）**：
  - 对象：`artifacts/xmnpu/p2tmaloop/probe_ProbeTmaLoopF32_3bc935fea2.elf`
    sha256 `3bc935fe…00f6` + `pl2a_tmaloop.xkg` sha256 `1630b95a…f5da`。
  - runner 安全：`RUNNER_RC=0`、`StreamSync=0`、`DeviceSync=0`、
    `LaunchGraphAsync=0`、1.241 ms；`boot_id 26dedf3e-08ea-45fa-84f7-a615a0c1101a`
    前后不变、uptime 375874.42→375874.77（+0.35 s）、`su -c id` root 正常、
    无崩溃/重启。
  - **输出 mismatch**：c 缓冲区 4096 B 全零（sha256
    `ad7facb2586fc6e966c004d7d1d16b024f5805ff7cb47c7a85dabd8b48892ca7`），
    预期 `26df46c0075df645cd5d6c566b8901072e2b95dbe632f57b9c54e4d8c277eff0`
    （input `e4a2e576…2615`）；`error: output mismatch got=4096 exp=4096`。
  - 证据：`/tmp/kc_asm_p2tmaloop_device_r2/result.json`、`c.bin`、
    `run_p2tmaloop.sh`；kc-asm 已按协议立即停止、不重试、不改 ELF/plan
    字节，正在离线检查 C 绑定/ABI 与 TMA store。
  - 说明：先前 §9.36 列出的风险（slot2→0x2000 窗口映射、循环内 TMA 自动
    推进/排空时序、两枚 `d4c/06` 位置语义）仍未定位为唯一根因，以 kc-asm
    离线分析为准；runner 本身安全通过，属功能/数据路径 FAIL。
- **lead 12:18 裁决：立即冻结（按 §9.31 先例）**，已实施：
  - `DEVICE_FAILED_ELF_SHA256` 加 `3bc935fe…` 条目（FAIL 证据与原因）；
    `DEVICE_FAILED_PLAN_SHA256` 加 plan `1630b95a…` 条目（新增常量
    `TMA_LOOP_V1_PLAN_SHA256`）。
  - 从 `TEMPLATE_ELF_CONTRACTS`、`TEMPLATE_CONTRACTS`（`tma_loop_v1`）、
    `REVIEWED_P1_ELF_SHA256` 移除；`validate_template_policy_elf`、
    `_tp_run_contract`、`validate_template_elf` 不再接受 `tma_loop_v1`；
    `_validate_elf_with_template_policy` 的 tma_loop 降级分支移除；
    `validate_plan` 的 tma_loop hook 移除（`_tma_loop_v1_check_kernel` /
    `_tma_loop_plan_node_check` 及常量仅留作取证参考，注释已标 RETIRED）。
  - 旧 `9f5e68ad…` 探针保持历史未登记、未加入 DEVICE_FAILED（未动）。
  - `tools/test_xmnpu_guard.py::TestTmaLoopV1Policy` 重写为 fail-closed：
    静态冻结状态/注册表移除断言；`validate_elf` 全 waiver×template_policy
    组合报 `ELF_DEVICE_FAIL_RECORDED`；`validate_template_policy_elf` /
    `validate_template_elf` 各契约（含显式 `tma_loop_v1` →
    `TEMPLATE_CONTRACT_UNKNOWN`）拒绝；`validate_plan` 真实 plan 全组合报
    `PLAN_PL1_DEVICE_FAILED` + `ELF_DEVICE_FAIL_RECORDED`，新生成 plan 同样
    拒绝且无 `PLAN_TMA_LOOP_*`；CLI 全部 rc=1；preflight 全
    allow_waiver×template_policy 组合拒绝并报两码；保留原取证 checker 的
    正例/19 词变异/meta 篡改测试与「旧 9f5e68ad 仍历史未登记」测试。
- **冻结后验证（未触设备、未 git 提交；仅改 guard/test/notes 三文件）**：
  - `guard elf --no-waiver --template-policy` 3bc935fe → **FAIL** errors=4
    （`ELF_DEVICE_FAIL_RECORDED` + ISA_CTRL_FORM_UNEXPECTED x1 +
    ISA_CTRL_UNVERIFIED x2 + ISA_SYNC_UNVERIFIED x3）；默认/`--no-waiver`
    各种组合均 FAIL 且 `ELF_DEVICE_FAIL_RECORDED` 未豁免。
  - `guard plan --no-waiver --template-policy` `pl2a_tmaloop.xkg` → **FAIL**
    errors=6（`PLAN_PL1_DEVICE_FAILED` x2 + `ELF_DEVICE_FAIL_RECORDED` +
    ISA 三项）；`guard template ...` rc=1；`--contract tma_loop_v1` 被
    argparse 拒绝（rc=2）。
  - `xmnpu_preflight.py`：`pl2a_tmaloop.xkg` 与 3bc935fe ELF 在
    allow_waiver True/False × template_policy True/False 全组合 → **FAIL**，
    errors codes 含 `PLAN_PL1_DEVICE_FAILED`（plan）与
    `ELF_DEVICE_FAIL_RECORDED`；新生成 plan 同样 FAIL。
  - `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → **136/136 PASS**；
    `tools/test_xmnpu_preflight.py` → **35/35 PASS**；
    `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**。
  - 既有 plan/ELF sha 与 `9f5e68ad` 历史探针未改；仍满足现有 v1 模型/
    既有 plan 回归（QA 26/26）。
- **后续**：kc-asm 离线定位 C 绑定/ABI/TMA store 根因后，若产出新 ELF/plan
  需重新报新 sha 走契约变更（重新设计结构规则、负例、预检与独立真机窗口），
  严禁复用 3bc935fe/1630b95a 冻结 sha；若根因涉及 ISA/ABI 新语义（如
  d60/01 b5l=4 或 d4c/06 位置语义），需先经 kc-asm/notes 确认并上报 lead
  后再评估回退方案（如标量/每行独立节点）。`alu_loop_v1`（kc-elem/task-91）
  仍待 lead 派任务入册。

### 9.37 P1-d Exact-First int8 ELF 的 builder provenance（task-95，2026-12-22 14:50，未触设备）

- **对象/背景**：P1-d int8 Exact-First 图链的内核不再按手写 SHA 白名单登记，
  改为“由确定性 builder 重放”的 provenance（`device NOT RUN`）。kc-ir 与
  kc-conv2 对齐的固定口径：
  - 文件名固定 `exactconv_int8.elf`（`tools/xmnpu_int8_plan.py::EXACTCONV_ELF`，
    落盘目标 `artifacts/xmnpu/kernels/exactconv_int8.elf`）；
  - `module_name` 固定 `exactconv_int8_kernel.mida`
    （`EXACTCONV_MODULE`；长度影响 ELF 字节，`exactconv_int8.mida` 会得到
    5280 B 的不同产物）；
  - `union_specs()` 取两模型 qconv 并集：`EO.ExactConvSpec` 全部
    `u8×s8→f32、phases=1、phase_base=0、bias=False、post_scale=None、
    w_scale=1.0、weight_mode=replicated|broadcast`，按 `EO.kernel_name`
    去重并升序；当前两模型共 37 个 spec，全为 replicated（broadcast 尚未
    出现在 union）；`arg_raw=[0x0300,0x0302,0x0304]` 计划参数 3 个 `u32:0`。
  - 模块 `tools/xmnpu_int8_plan.py::exactconv_int8_elf_bytes()` 直接调用
    `EO.build_elf_bytes(union_specs(), module_name=EXACTCONV_MODULE)`；
    本地重算 `37 spec → 325192 B, sha256
    bf2b16917ba24db4814c28afa5ed1d5555d93a7d0195e4429817f1f050b1bac1`
    （与 kc-ir `/tmp/exactconv_int8_union.elf`、kc-conv2 一致；
    `--write-elfs` 由 kc-conv2 在 kc-ir 确认 single-spec 差异后落盘）。
  - 参考单 spec（C=32/OC=16 replicated）：`5288 B, sha256
    c5b974ef139c7aefc97668a0ef5dff0461c420dc601639947cb2bed8eaece58d`；
    kc-ir 此前报的 `108fea23…` 对应略有不同的测试 spec（已请双方核对），
    guard 以重建/重放字节相等为准，不登记单个 SHA。
  - `tools/xmnpu_int8_kernels.py`（`int8_kernels.elf`，5688 B，含
    `Int8MergeS32Kernel` 127w / `Int8DdRequantU8Kernel` 358w，
    `module_name=int8_kernels.mida`）的 int32_merge/dd_requant 规格尚未定稿
    （等 kc-conv2 v_480 与 ISA）；本任务不登记其 SHA/模板，保持普通
    strict 策略（文件名不是 `exactconv_int8.elf`，不享受 provenance
    waiver）。kc-ir 的 DD 数值前置（随机 12M 组 int32 acc+ratio+yzp
    对 exact64 0 mismatch、精确 .5 tie 0 mismatch）仅作数值证据，设备 ISA
    序列待验证。
- **guard 实现（`tools/xmnpu_guard.py`）**：
  - 常量：`EXACTCONV_INT8_PROV_FILENAME="exactconv_int8.elf"`、
    `EXACTCONV_INT8_PROV_MODULE_NAME="exactconv_int8_kernel.mida"`、
    `EXACTCONV_INT8_PROV_WAIVER_NOTE="notes/xmnpu-guard.md §9.37"`、
    `EXACTCONV_INT8_PROV_KERNEL_RE`（仅
    `ExactConv_u8_ws8_p1_c(\d+)_o(\d+)_f32(_bc)?Kernel`）。
  - `_exactconv_int8_parse_kernel_name`：正则 + 十进制规范（拒绝前导零）
    → `{C,OC,weight_mode}`；`_exactconv_int8_provenance_from_raw`：
    文件名必须精确匹配；收集 `.k_text.*` 并逐项检查：非空、非重复、
    严格按 `EO.kernel_name` 升序、名称允许形态（拒绝 p2/p4/bias/scale/
    f16/其它 kind）、`EO.validate_spec`、`EO.kernel_name(spec)==nm`、
    text 8B 对齐、`EO.kernel_text(spec)` 逐字节相等；最后
    `EO.build_elf_bytes(specs, module_name=exactconv_int8_kernel.mida)`与文件长度+全字节一致，任何一步失败
    返回 fail-closed（含 expected sha 诊断）；成功返回
    `{"ok":True,"reason":"byte-exact EO.build_elf_bytes replay: N
    kernel(s), module_name=..., ascending EO.kernel_name order",...,
    "kernel_meta":[{"C","OC","weight_mode"},...]}`。
  - `exactconv_int8_builder_provenance(path)` 为公开只读 helper；
    `_validate_elf_uncached` 在 Elem provenance 之后执行：
    - 失败 → `report.hard("ELF_EXACTCONV_PROVENANCE_MISMATCH",
      "ELF %s rejected by exactconv_int8 builder provenance: %s")`；
      `ELF_EXACTCONV_PROVENANCE_MISMATCH` 已加入 `NONWAIVABLE_CODES`，
      所有 waiver/strict/lax/template-policy 组合不放宽；
    - 成功且 `waiver=True` 且尚无 waiver_reason → `set_waiver_reason(...)`
      把 stock 未验证 ISA 策略 findings（`ISA_SYNC_UNVERIFIED`/
      `ISA_CTRL_UNVERIFIED`）降为 waived WARN，并在 report.notes 记录
      provenance 原因；不触碰其它 hard findings。provenance 成功但
      `waiver=False` 时 stock 策略 findings 仍为 ERROR（不静默放行）。
  - 修正 `_validate_elf_with_template_policy` 的 TileIR 候选取样：
    仅 kernel 名以 `tile_` 开头才作为 `_tileir_v1_candidate_words` 候选，
    避免 exactconv/elem 等非 TileIR 内核被误报
    `TEMPLATE_SKELETON/BODY/OP/SYNC`。
  - 实测（14:33–14:48）：union ELF `waiver=True`（strict）→ PASS
    errors={}，waived=3389（WARN `ISA_SYNC_UNVERIFIED` x3315、
    `ISA_CTRL_UNVERIFIED` x74）；`waiver=False` → FAIL 仅
    `ISA_SYNC_UNVERIFIED`/`ISA_CTRL_UNVERIFIED`（无 provenance
    mismatch、waived=0）；`template_policy=True` + waiver → PASS（无
    TEMPLATE_*）；`--lax` → PASS；单条 tampered bit / wrong module_name /
    unsorted / duplicate / p2 / p4 / f16 / 改名为合法形态名 → 全部
    `ELF_EXACTCONV_PROVENANCE_MISMATCH` ERROR 且 `waived_count=0`；
    非固定文件名 `exactconv_int8_v2.elf` 不享受 provenance waiver
    （基础策略 findings 仍报错）。
  - CLI：`guard elf <union> --summary` rc=0；`--no-waiver` rc=1；
    `--template-policy` rc=0；tampered → rc=1。
- **测试新增**：
  - `tools/test_xmnpu_guard.py`：`import xmnpu_exactconv_ops as EO`；
    新类 `TestExactConvInt8Provenance(_TmpMixin, unittest.TestCase)` 10 项：
    sorted union（8264 B/sha b24331c7…，2 kernels）正例与 provenance
    字段/waiver 降级/template-policy/no-waiver/lax；单 spec（5288 B/sha
    c5b974ef…）；文件名绑定；kernel-text bitflip；wrong module_name；
    unsorted；duplicate；disallowed p2/p4/f16；合法形态名
    （c16→c64）篡改经 `.shstrtab` patch 后 text replay 拒绝；CLI 正负。
  - `tools/test_xmnpu_preflight.py`：新类
    `TestExactConvInt8Provenance(PreflightTestBase)` 4 项：plan 在
    `allow_waiver=True` × `template_policy` 两值均 PASS 且 waived>0；
    plan no-waiver 仅报 ISA 策略错误、waived=0；tampered/wrong-module
    对 direct ELF 与 plan（waiver+template-policy）均 FAIL 含
    `ELF_EXACTCONV_PROVENANCE_MISMATCH`、waived=0；direct ELF
    waiver PASS / no-waiver FAIL。
  - 回归结果：`tools/mlvenv/bin/python tools/test_xmnpu_guard.py` →
    **146/146 PASS (6.9 s)**；`tools/test_xmnpu_preflight.py` →
    **39/39 PASS (2.8 s)**；
    `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` →
    **26/26 PASS (37.9 s)**。未改 kc-conv2/kc-ir 文件；未触设备；未 git
    提交。
- **限制/待办**：`artifacts/xmnpu/kernels/exactconv_int8.elf` 正式文件由
  kc-conv2 在 kc-ir 确认后 `--write-elfs` 落盘，届时 guard 按上述 provenance
  复核并记录最终 SHA；单 spec `108fea23…` 差异由 kc-ir/kc-conv2 对齐。
  `int8_kernels.elf`（int32_merge/dd_requant）规格/ISA 未定稿，暂不登记
  SHA 或新模板；其 ELF 当前只能走既有 stock 策略（不含 provenance waiver）。
  本 provenance 仅本地静态验证，真机前仍需 lead 窗口与 kc-elem/kc-ir 仿真
  证据。

### 9.38 task-93：P-L2a v2a 探针 `tma_loop_v2a` 精确 SHA 登记与静态复核（2026-12-22 15:34 登记；15:53 真机 FAIL 并冻结）

- **任务/归属**：kc-asm 的 P-L2a v2a 探针（task-93）guard 复核由 kc-guard2 完成，
  记在 task-93/kc-guard2 名下（lead 15:22 指示）；未单独 claim 任务，未触设备、未 git 提交。
  仅离线静态登记与复核；真机须 lead 单独放行窗口。
- **产物（`artifacts/xmnpu/p2tmaloop_v2/`，说明见 `notes/xmnpu-p2-tmaloop-v2.md`）**：
  - ELF `probe_ProbeTmaLoopV2F32_3c46ba0604.elf`：2568 B，sha256
    `3c46ba060427d2ebeee44f8611b449e55668f7cd5e821c25a3aada52a25a49fb`，单 kernel
    `ProbeTmaLoopV2F32`，text 768 B = 96 words（89 逻辑 + 7 NOP pad 到 16-word 对齐）。
  - plan `pl2a_tmaloop_v2.xkg`：**勘误（2026-12-22 15:41–15:47，kc-asm 15:44 重生成）**：
    原 sha `3cc7c0dde8c280faf5b2f7bcaf983b61bf1277f78fcbb0bd84491f5514a085eb` 的
    P3=`512,1,1,1`（box 高 1 行）只装/写 1 行、第 2 行必错，未获批准、未上机即**作废**；
    现 sha256 `cbfbe116d4230036995bf8abe9a3e0860639563616c228e08fed5f31510887e6`，
    `buf a/c` 4096 B zero；2 个 `tma` args（A gid0/slot0、C gid1/slot2，fmt3，p1=512,2,1、
    p2=512,2,1,1、**p3=512,2,1,1**，与 stock unary `512xR` 约定一致）+ `arg=u64:2`（slot4）；
    `block=512 dispatch=1 traversal=0 shared=0x20000`。旧 plan sha 记入
    `WITHDRAWN_PLAN_SHA256`（`PLAN_WITHDRAWN` hard/non-waivable，区分于已上机 FAIL 的
    `DEVICE_FAILED_PLAN_SHA256`）；`TMA_LOOP_V2A_PLAN_SHA256` 已绑定新 sha，
    `_tma_loop_v2a_plan_node_check` 要求 `p3==[512,p1[1],1,1]` 且 `p1/p2` 行数一致；
    另新增 `PLAN_TMA_LOOP_V2A_SHA`（exact plan sha 绑定，non-waivable）：仅精确新 plan 可通过，
    合成/改写 plan 一律拒绝，即使几何正确。
  - input/expected 各 4096 B（seed 20261222，语义 `out[r,i]=f32(in[r,i]+1.0)`）；meta.json。
  - 生成/测试：`tools/xmnpu_p2_tmaloop_v2.py`、`tools/test_xmnpu_p2_tmaloop_v2.py`
    （kc-asm 报 74/74 PASS）；真机脚本 `tools/xmnpu_p2_tmaloop_v2_device.py`
    （默认 `--check` 纯本地；`--run --confirm-window` 才触设备，目录
    `/data/local/tmp/fsr4_npu/xmnpu/p2tmaloop_v2`，持 `.devlock`、`timeout 30`、单次）。
- **结构复核（`TMA_LOOP_V2A_CONTRACT`/`_tma_loop_v2a_check_kernel`）**：
  - 常量：`TMA_LOOP_V2A_CONTRACT="tma_loop_v2a"`、`TMA_LOOP_V2A_KERNEL="ProbeTmaLoopV2F32"`、
    `TMA_LOOP_V2A_SHA256=3c46ba06…`、`TMA_LOOP_V2A_PLAN_SHA256=3cc7c0dd…`、`LOGICAL_WORDS=89`、
    `WORDS=96`、`MARKER_IDX=(41,63)`；逐词绑定 ABI/INFO/ARG 元数据。
  - words 0..14 = copyKernel stock prologue；15 早退 `d44/02` → idx87（EXIT 前 C cleanup；
    idx88 EXIT，89..95 NOP）；16..40 = unaryABSFloat stock A setup 原字（f00 仅 idx36）；
    41 `d4c/06`（stock sync7 邻接）；42..49 循环初始化（v4/v5=0x10000+4i、v6=0x800、v7=1.0f）；
    50..60 计数循环（a00 T=4 → d60/01 b5l=4 low0 → f32 602/01 v1+=1.0 → a20 T=5 →
    d60/01 b5l=4 low0x7000 → 2×602/14 int add v4/v5+=v6 → s12/s13 → d02/13 → d4c/02 回跳）；
    61/62 `SYNC7`+`SYNC3`；63 `d4c/06`（stock sync3 邻接）；64..87 = unaryABSFloat stock
    C setup 原字（f10 仅 idx85，`0xF10000000000100C`）；无循环内 f00/f10/d4c/06/b5l=1。
  - 拒绝：额外/移位 d4c/06、d02/06、d54、f00/f10 入循环/非 setup 位、额外 a00/a20、改 A/C
    setup、改早退/回跳位移、改 stock 独立步进、删 EXIT、NOP pad 破坏、words 数不符、
    kernel 名/metadata 篡改（负例测试覆盖）。
- **guard 登记与策略接线**（`tools/xmnpu_guard.py`）：
  - `TEMPLATE_ELF_CONTRACTS[3c46ba06…]="tma_loop_v2a"`、`TEMPLATE_CONTRACTS["tma_loop_v2a"]`、
    `REVIEWED_P1_ELF_SHA256` 增 3c46ba06… 注释条目；`DEVICE_FAILED_*` 不含 v2a。
  - `_validate_elf_with_template_policy`：auto 命中 v2a 对**全部 kernel** 送 v2a checker
    （不走 `tile_` 前缀过滤）；text 非 8 字节倍数 → hard `TEMPLATE_LAYOUT`；通过并用
    `TMA_LOOP_V2A_WAIVER_REASON` 记录 reason；`_tp_run_contract`、`validate_template_elf`
    （auto 列表含 v2a；文件 sha≠3c46ba06… → hard `TEMPLATE_SHA_UNKNOWN`）、
    `validate_template_policy_elf`（允许 v2a；显式 contract 先校文件 sha）均已接线。
  - plan：`_tma_loop_v2a_plan_node_check(nd, parsed, bufs, report)` 校验恰 3 args、TMA A/C
    gid/slot/fmt、p1/p2/p3 shape（count 1..8 且一致、`p3=[512,count,1,1]`）、u64 count@slot4、
    buf a/c 存在/不同且
    ≥count*512*4、block/grid/dispatch/traversal/shared；错误码
    `PLAN_TMA_LOOP_V2A_{ARGS,TMA,COUNT,BUFFER,LAUNCH,SHA}` 已加入 `NONWAIVABLE_CODES`（waiver
    不放宽）。`validate_plan` hook 仅在 `nd.kernel==ProbeTmaLoopV2F32` 且
    `_cached_sha(resolved)==3c46ba06…` 时触发；CLI `--template-policy`/`template` help 已更新
    为 v2a（旧 multi_tma_pass_v1/v2、tma_loop_v1 仍为 retired/fail-closed）。
- **静态验证结果（15:18–15:34）**：
  - `guard elf <v2a>` 默认 / `--template-policy` / `--no-waiver --template-policy`：PASS；
    policy-only findings 为 `ISA_SYNC_UNVERIFIED`×10 + `ISA_CTRL_UNVERIFIED`×2（stock unary
    A/C setup sync 变体 + 固定 d4c/06 idx41/63），waived=12；`--no-waiver`（无 template-policy）
    FAIL 仅此两类、waived=0。
  - `guard plan <v2a 新 sha>` 默认 / `--template-policy` PASS；`--no-waiver` FAIL 同两类；WAIVED 12
    （15:50 修正后复测）；旧 P3=`512,1,1,1` 合成 plan → `PLAN_TMA_LOOP_V2A_TMA` +
    `PLAN_TMA_LOOP_V2A_SHA` 双 hard；旧 plan sha `3cc7c0dd…` 在任何模式下被
    `PLAN_WITHDRAWN` 拒绝。
    `guard template <ELF>` 与 `--contract tma_loop_v2a` PASS。其他 ELF 用显式 v2a contract
    → `TEMPLATE_SHA_UNKNOWN`；tampered v2a → 不 ok、无 waive、显式 contract
    `TEMPLATE_SHA_UNKNOWN`、关联 plan 不触发 v2a hook 且失败。
  - `PYTHONPATH=tools tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v2_device.py --check`
    → `LOCAL PREFLIGHT PASS (elf/plan/input sha, structure, sim, guard strict)`（dry-run）。
  - 测试（15:51 修正后）：`tools/test_xmnpu_guard.py` **157/157 PASS**（含新
    `TestTmaLoopV2APolicy` 7 项 + `TestInt8KernelsProvenance`）；`tools/test_xmnpu_preflight.py`
    **47/47 PASS**（含 v2a 5 项 + int8 3 项）；
    `artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS（38.6 s）**；kc-asm
    `tools/test_xmnpu_p2_tmaloop_v2.py` **74/74 PASS**。未改 kc-asm/kc-elem 文件/artifact；
    既有 plan/artifact sha 未变（本轮只改 guard/guard 测试/preflight 测试/notes）。
- **未验证假设与真机风险（lead 窗口前必须知晓）**：
  - `slot2 → C 窗口 base 0x10000`（覆盖 8 行×0x800 B）、unary A/C stock setup 放在
    copyKernel 之后仍自洽（未借用 unary 0..8 prologue 的 s0/s1 初值）、TMA 计数循环内
    a00/a20 不自动推进全局坐标——均来自 kc-asm notes，尚未真机验证；本次 guard 仅静态
    精确绑定该 ELF/plan，不代表语义已验证。
  - 真机单次（lead 放行后）：`--run --confirm-window`，持 `.devlock`、`timeout 30`，预期
    rc0/StreamSync=0/DeviceSync=0，输出 4096 B 非零、两行不同、逐位 `f32(a+1.0)`；
    失败即停、不重试、离线分析，不改旧冻结文件。
- **限制**：`tma_loop_v2a` 是精确 SHA 单探针契约（非通用代码生成后端）；已登记 `REVIEWED_P1`
  的 `slot2` 窗口等假设仅待真机窗口确认；未放行前不得推设备。
- **⚠️ 真机 FAIL 与 fail-closed 冻结（2026-12-22 15:53，lead 15:55 指示；上文的"登记/未上机"
  是 15:34 当时状态，以下为最新状态）**：
  - 单次真机（lead 批准窗口，持 `.devlock`/timeout，无重试）**FAILED**：输出 `c` 4096 B 全零，
    `c.bin` sha256 `ad7facb2586fc6e966c004d7d1d16b024f5805ff7cb47c7a85dabd8b48892ca7`
    = `zero[4096]`，expected `26df46c0…`；runner 安全退出 **rc=0、StreamSync=0、
    DeviceSync=0、0.999 ms**；设备健康（boot_id `26dedf3e` 不变、uptime
    `388961.85 → 388962.25 s`、`su -c id` uid=0、无重启）。证据：kc-asm
    `/tmp/kc_asm_p2tmaloop_v2_device/result.json` + `c.bin`，`notes/xmnpu-p2-tmaloop-v2.md §6`。
  - 冻结（按 §9.31 流程）：ELF `3c46ba06…` 与 plan `cbfbe116…` 加入
    `DEVICE_FAILED_ELF_SHA256` / `DEVICE_FAILED_PLAN_SHA256`，hard/non-waivable
    `ELF_DEVICE_FAIL_RECORDED` / `PLAN_PL1_DEVICE_FAILED`，`--template-policy`、
    `--allow-waiver`、preflight 均不得放行；从 `REVIEWED_P1_ELF_SHA256`、
    `TEMPLATE_ELF_CONTRACTS`、`TEMPLATE_CONTRACTS` 移除；`TMA_LOOP_V2A_CONTRACT` 常量与
    `_tma_loop_v2a_check_kernel` / `_tma_loop_v2a_plan_node_check` 保留为 **forensic**（不再
    被任何校验路径调用；`validate_template_policy_elf`/`validate_template_elf` 显式
    `--contract tma_loop_v2a` 报 `TEMPLATE_CONTRACT_UNKNOWN`，CLI `--contract` 也不再把
    `tma_loop_v2a` 列为选项）。旧 plan `3cc7c0dd…` 仍在 `WITHDRAWN_PLAN_SHA256`
    （`PLAN_WITHDRAWN`）。**不得再登记/放行该 ELF 或 plan；证据文件保留不删**。
  - 根因未定（kc-asm 离线分析中）；不得把"登记成功/离线通过"当作当前状态。任何修复须新
    ELF/新 SHA、重新登记与复核，并经 lead 新窗口。
  - 测试改写：guard `TestTmaLoopV2APolicy` 改为 fail-closed（`test_elf_fail_closed_all_modes`、
    `test_plan_fail_closed_all_modes`、`test_cli_and_preflight` 等；forensic word 负例保留），
    **157/157 PASS**；preflight `TestTmaLoopV2APolicy` 改为 fail-closed，
    **47/47 PASS**；QA **26/26 PASS（38.3 s）**；v480 int8 preflight（kc-conv2 路径
    `/tmp/kc_ir_v480/plan.xkg` + `--allow-waiver --elf-root /tmp/kc_ir_v480`）**PASS errors=0
    waived=3411**；kc-asm `tools/test_xmnpu_p2_tmaloop_v2.py` 77/77 PASS；
    kc-p3 `test_xmnpu_p3_autosplit.py` 16/16 PASS、`test_xmnpu_lowering.py` 99 passed。
  - 修复 import 顺序事故（15:56–15:58）：新增 v2a device-fail 注记时曾使
    `DEVICE_FAILED_PLAN_SHA256` 引用尚未定义的 `TMA_LOOP_V2A_PLAN_SHA256` → `NameError`；
    已把常量前移至字典之前（值不变），`import xmnpu_guard` 恢复；已通知 kc-conv2/kc-p3/lead。
    kc-conv2 的 v480 真机随后单次 **PASS**（ndiff=0，输出 200704 B sha256 `76572381…` == golden，
    设备健康；证据 `/tmp/kc_conv2_int8/v480_device_evidence_20261222_155920/`，
    `notes/xmnpu-int8-lowering.md §7.3`）。

### 9.39 task-95：`int8_kernels.elf`（v480 merge+DD）builder provenance 与登记（2026-12-22 15:50，未触设备）

- **产物**：`artifacts/xmnpu/kernels/int8_kernels.elf`（5768 B，sha256
  `1e69227d7b402b272fd4f4a1399737826e2b71edcb22f86e8b64ac3718ec3e71`，
  module_name=`int8_kernels.mida`，kernel `Int8MergeS32Kernel` text 1024 B=128 words +
  `Int8DdRequantU8Kernel` text 2944 B=368 words，均 128 B 对齐、尾部 NOP 填充；生成器
  `tools/xmnpu_int8_kernels.py:build_elf_bytes()`，kc-conv2/kc-ir 定稿）。同目录
  `exactconv_int8.elf` 325192 B sha256 `bf2b16917ba24db4814c28afa5ed1d5555d93a7d0195e4429817f1f050b1bac1`
  （37 specs，module_name=`exactconv_int8_kernel.mida`，§9.37 路径已实测 PASS waived 42）。
- **guard 实现**（`tools/xmnpu_guard.py`，task-95）：
  - 固定文件名/模块名常量（`INT8_KERNELS_PROV_*`）：仅 basename=`int8_kernels.elf`、
    module_name=`int8_kernels.mida`；从 ELF kernel 名反解、校验非空且严格升序、恰为
    `Int8MergeS32Kernel`+`Int8DdRequantU8Kernel`、text 长度 1024/2944 B；调用
    `tools/xmnpu_int8_kernels.build_elf_bytes()` 重建并逐字节比对，SHA 必须等于上值；
    任何失败 → hard/non-waivable `ELF_INT8_KERNELS_PROVENANCE_MISMATCH`（reason 含
    `builder module_name=int8_kernels.mida` 等），且**不**降级 ISA findings。
  - 成功时把 stock 模板 policy findings（DD: `ISA_CTRL_UNVERIFIED d4c/06`×4 +
    `ISA_SYNC_UNVERIFIED d60 b5l=2`×18；merge 另有 2 项 stock `ISA_SYNC`）按
    builder-provenance 降级为 waived（与 `--allow-waiver` 无关；`--no-waiver` 仍 FAIL；
    篡改/改名→不可豁免 error）。
  - 新 code `ELF_INT8_KERNELS_PROVENANCE_MISMATCH` 加入 `NONWAIVABLE_CODES`；
    `validate_elf` / `--template-policy` / `validate_plan` 节点路径自动生效（plan 中 ELF 路径
    按 basename 精确匹配）。
- **验证**（15:43–15:51）：
  - `guard elf int8_kernels.elf --summary`：严格模式（含 waiver）PASS errors=0 waived=22；
    `--no-waiver` FAIL errors=22 waived=0；篡改 DD 1 字节 → `ELF_INT8_KERNELS_PROVENANCE_MISMATCH`
    errors=23 waived=0（不可豁免）；改文件名 `int8_kernels_v2.elf` → 无 provenance，仅 ISA
    两类 unwaived。
  - 模拟 v480 plan（`exactconv_int8.elf`+`int8_kernels.elf`）：`preflight --allow-waiver
    --template-policy` PASS errors=0 waived=3411（3389+22）；无 `--allow-waiver` FAIL
    （ISA_SYNC/ISA_CTRL）；kc-conv2/kc-ir/lead 复测一致（15:52 kc-ir 报 guard 157/157、
    preflight 47/47、v480 preflight PASS waived 3411）。
  - 测试：`tools/test_xmnpu_guard.py` **157/157 PASS**（`TestInt8KernelsProvenance` 4 项）；
    `tools/test_xmnpu_preflight.py` **47/47 PASS**（`TestInt8KernelsProvenance` 3 项）；
    `artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS**（见下）。
- **未验证/限制**：int32_merge/dd 的设备 ISA 语义尚未真机验证（仅 kc-ir 本地 DD 12M 组
  int32 数值压测 0 mismatch，属数值前置证据）；本轮未触设备、未上机；provenance 仅覆盖
  这两个固定内核集合（非通用后端）；`int8_kernels.elf` 旧 sha 5688 B `f32c45fa…`
  （无 NOP 对齐，24 errors）未登记、已被 5768 B 版取代。真机须 lead 放行窗口，跑
  `xmnpu_int8_kernels` / v480 验证后回填结果。

### 9.40 task-98：kc-elem task-97 `reduce_anyd_v1` 8 个探针 ELF 精确 SHA 入册（2026-12-22 16:35，未触设备）

- **产物**：`artifacts/xmnpu/p2reduce/device_candidates/`（8 套 plan `*.xkg` + 输入/期望
  + `manifest.json` + 8 个 `tile_<12hex>.elf` + 8 个 `*.recipe.json`）。manifest 的
  `unique_elfs`/`cases` 均 8 项，`unique_kernels` 16 项（11 个唯一 `.k_text`）。
- **8 个 ELF → SHA-256（精确入册 `REVIEWED_P1_ELF_SHA256`，自动并入 `BASELINE_ELF_SHA256`）**：
  - `tile_01030a01da8b.elf` 6016 B `4a0e22feeaa3446e1a5d7d7230411b23a18bfa34b8ad8137d362bef654673afa`
    （c1_min_f16_tail：R=3,D=104,f16,min→f32,C=1,tail=408；kernel `tile_66684bb135` +
    `tile_4f37ccd753` + `tile_9d0ad85acd`）
  - `tile_63ea5a9f2029.elf` 6016 B `2405efb07e5b4f2097065800e4e2e10b0639954263d1af6b46648f389317c0a2`
    （c2_sum_f32：R=4,D=1024,f32,sum→f32,C=2；`tile_f1f6acc849` + `tile_c5a3e68e98` + `tile_9d0ad85acd`）
  - `tile_75c5e1414e8a.elf` 6016 B `52ee9fdbb8d769bf150a35e8fffbd5bc9687a09a131868b5f53d934c6f82c609`
    （c2_sum_tail_outf16：R=2,D=513,f32,sum→f16,tail=511；`tile_013d70f524` + `tile_c5a3e68e98` + `tile_6403072d5f`）
  - `tile_9f61fa0300b5.elf` 4568 B `7f994669a3cb8321879af787dc82f80b489a4f0bbb70e4ab8c44e2c8f81613e3`
    （c1_sum_f32：R=1,D=512,f32,sum→f32,C=1；`tile_94dc34bd49` + `tile_9d0ad85acd`）
  - `tile_9c3cf5b0eef5.elf` 4568 B `8de7d554af8ece6933a15b02c39319800781f05b7bb46aae838909aaaea9e2a7`
    （c1_f16in_sum：R=4,D=512,f16,sum→f32,C=1；`tile_789a7113b1` + `tile_9d0ad85acd`）
  - `tile_b95fe694f94b.elf` 7464 B `99b9febe8d9ddc001fe749d37c25402163ee266b2f0e822801d64ed92084a486`
    （c2_max_f32_tail24：R=4,D=1000,f32,max→f32,C=2,tail=24+fill；`tile_a09ba07e00` +
    `tile_0506e13125` + `tile_83815a1259` + `tile_9d0ad85acd`；tail copy2d dst off=1952 B）
  - `tile_fbc672974f9b.elf` 6016 B `f42c6864c59b44ca776d22589245e094827e4dab9f3d88681df92ac9976b453a`
    （c2_mean_f16：R=7,D=1024,f16,mean→f32,C=2；`tile_e5baa9bb81` + `tile_c5a3e68e98` + `tile_f5959df29c`）
  - `tile_69281184bb4f.elf` 4568 B `21a181abb58e30d09e685a3ad150eb3b34af019cf5548932636e596bdbe9fe38`
    （rb2_sum_f32：R=600>512,D=512,f32,sum→f32,Rb=2；`tile_d9d265f3b7` + `tile_b9deadd777`）
  - 8 个 plan sha256（未单独登记，guard 的 plan 无 SHA 策略豁免）：c1_sum_f32 `5e8787e2…`、
    c1_f16in_sum `97cc7293…`、c2_sum_f32 `867e49c5…`、c2_sum_tail_outf16 `9bd573f2…`、
    c2_max_f32_tail24 `ff4026b6…`、c1_min_f16_tail `1e324c14…`、c2_mean_f16 `fee91805…`、
    rb2_sum_f32 `d0090cf0…`。
- **复核证据**（16:17–16:25，离线）：
  - 8 个 ELF 文件 SHA、manifest `unique_elfs`、16 个 kernel `.k_text` 的 SHA/长度均一致；
    7/16 个 kernel 名（3 个唯一文本 `55765b18…`/`15f2b548…`/`616f0b10…`）与已入册旧
    task-56 `tile_reduce` 核逐字节相同；其余 9 个 kernel 名（8 个唯一文本）为已审
    `tile_reduce` 生成器的 final load/fill/combine 输出，无新增 ISA 编码（opcode 全覆盖
    既有指令，见 `notes/xmnpu-reduce-anyd.md`）。
  - 8 个 ELF 的 `_tileir_recipe_provenance` 全部 ok：`byte-exact xmnpu_tileir.elf_bytes_for_funcs
    replay`；`test_xmnpu_reduce_anyd.py --emit-device-subset /tmp/kg2_reduce_reemit` 重生成
    49 文件与候选目录 **diff 0**（含 plans/inputs/expected/recipes）。
  - 复核时确认既有 task-56 reduce ELF（`tile_013d70f52485.elf` sha `1468a80c…`）仍在
    `REVIEWED_P1_ELF_SHA256`/`BASELINE_ELF_SHA256`（本次插入保持原条目不变）。
- **guard 改动**（最小 hunk）：仅在 `tools/xmnpu_guard.py` 的 `REVIEWED_P1_ELF_SHA256` 中、
  GC row_fallback 条目后与 REVOKED 注释前插入 task-98 注释块 + 8 条描述（每条含文件名/
  大小/case/kernel 列表/重生成与 recipe 重放证据/`device NOT RUN`/本 notes 节号）。
  `BASELINE_ELF_SHA256` 自动 union；未改 plan sha 列表、未改既有 15 模型/plan 任何 SHA、
  未加新 ISA 规则或放宽 `--no-waiver`。
- **行为验证**：
  - `guard elf <8 ELF> --template-policy`（waiver 默认）：PASS errors=0；
    `--no-waiver`：FAIL，仅 policy finding（`ISA_SYNC_UNVERIFIED` d60 b4=2 变体 +
    `ISA_CTRL_UNVERIFIED` d4c/06，无 TEMPLATE）；
  - `guard plan <8 plan>` 默认 + `preflight --allow-waiver`：**8/8 PASS** errors=0
    （waived 60/71/82 等，plan 的 ELF policy findings 继承入册豁免；stock
    `demo_add_f32_copy.elf` 已有 baseline 豁免）；`--no-waiver` FAIL（仅 ISA_SYNC/ISA_CTRL）；
  - `preflight --allow-waiver --template-policy`：**8/8 仍 FAIL**（`TEMPLATE_BODY`×1~10 +
    `TEMPLATE_SYNC`×1；`tileir_pointwise_v1` 不覆盖 reduce 核的 offset/尾形式，旧 task-56
    reduce 核亦未入 template 契约）——这是**产品化缺口**（`notes/xmnpu-reduce-anyd.md §7.1`），
    本次按精确 SHA 入册不声称 template-policy 通过；后续如加 reduce 结构模板再放开；
  - 篡改 ELF 1 字节（带 recipe）→ `ELF_TILEIR_PROVENANCE_MISMATCH`（`E_TILE_PROV_SHA`，
    unwaived、waived=0）；篡改且无 recipe → `E_TILE_PROV_MISSING` unwaived；未篡改副本
    （即使目录无 recipe）仍按内容 SHA 命中 baseline 豁免 PASS——入册是**按内容 SHA**、
    不按路径；改名/改内容即失去豁免并触发动态 `tile_<12hex>.elf` provenance fail-closed。
  - 注意：8 个 plan 未登记 plan SHA；篡改 plan 若仍语法/引用合法且引用同一批已入册 ELF
    则预检仍可 PASS（与既有非源码/plan 的按 ELF SHA 口径一致）；需要 plan 级绑定需另设
    plan SHA 白名单（本次未要求）。
- **测试**（16:30–16:34，host-only，未触设备）：
  - `tools/test_xmnpu_guard.py` 新增 `TestReduceAnydEnrollment` 6 项（registry+manifest+
    kernel 映射、recipe 逐字节重放、allow-waiver 正例/no-waiver 负例 8 ELF+8 plan、
    `--template-policy` 缺口保持 fail-closed、篡改/缺 recipe/未篡改副本、CLI rc）→
    全套 **163/163 PASS**（failures=0 errors=0 skipped=0）。
  - `tools/test_xmnpu_preflight.py` 新增 `TestReduceAnydEnrollment` 4 项（8 plan
    `--allow-waiver` PASS、`--no-waiver`/`--template-policy` FAIL、篡改 ELF 不可豁免、
    CLI rc）→ **51/51 PASS**。
  - `tools/test_xmnpu_reduce_anyd.py` **360/360 PASS**；`artifacts/xmnpu/qa/run_local_tests.py`
    **26/26 PASS（39.9s，FAILS: []）**。
- **未验证/待办/风险**：device **NOT RUN**（等 lead 放行窗口；不得自行上机）；tail copy2d
  目标偏移 1952 B（max f32 tail=24）与 208 B（min f16 tail）编译期由 kc-elem `E_ALIGN`
  保证 16 B 对齐，但设备行为未验证；`--template-policy` 的 reduce 结构覆盖仍缺（§7.1）；
  d4c/06（结束/回跳语义）与 d60 sync 变体仍为 stock policy findings（waived，未解码）；
  8 个 ELF 为 `tile_reduce` 生成器的确定性产物，若生成器/公式后续变更必须重新生成并
  重新入册；本次未改 `notes/xmnpu-reduce-anyd.md` 与 kc-elem 文件，未 git 提交。

### 9.41 task-101：reduce_anyd 行带切分新 ELF 入册 + rb2 大 R 旧产物 fail-closed（2026-12-22 18:35，未触设备）

- **背景**：kc-elem P2 reduce 真机 8 例中 7/8 PASS，`rb2_sum_f32`（R=600,D=512,f32,sum）
  FAIL；根因：单 `tile_reduce` rows=600 过大。kc-elem 按 lead 12:08 决定保守行带切分
  （每生成核 rows<=4、dispatch<=7；R<=7 legacy 不变），重生成候选：
  `artifacts/xmnpu/p2reduce/device_candidates/`（`emit_banded.log`）。
- **新入册 ELF**：`tile_1179fe1d8031.elf`，4568 B，sha256
  `63c97285577acb46b827ffc2f7cd66e25f09cf77c083796797497a72467b670f`；2 kernels：
  `tile_f1f6acc849`（reduce rows=4 f32 sum，文本与已入册 `tile_63ea5a9f2029.elf` 相同）+
  `tile_b9deadd777`（final pointwise rows=2，文本与旧 rb2 ELF 内文本逐字节相同）；recipe
  `tile_1179fe1d8031.recipe.json` 经 `T.TileFunc.from_dict`+`T.elf_bytes_for_funcs`
  重放逐字节一致（sha 一致）。新 banded plan `rb2_sum_f32.xkg` sha256
  `899e2b8ef783b1c430c3e21927dca60b0632ba8d1a106d8dc22d81cb15a4553b`（169012 B，452
  节点，298 subbuf，全部 off%16==0；其余 7 个 plan sha 不变）。入册（精确内容 SHA）：
  `REVIEWED_P1_ELF_SHA256` 新增条目（`BASELINE_ELF_SHA256` 自动 union）；`device NOT RUN`，
  待 lead 真机窗口。
- **旧 rb2 冻结**：旧 ELF `tile_69281184bb4f.elf`（4568 B，sha
  `21a181abb58e30d09e685a3ad150eb3b34af019cf5548932636e596bdbe9fe38`，含 rows=600
  `tile_d9d265f3b7`）从 `REVIEWED_P1_ELF_SHA256` 移除并加入 `DEVICE_FAILED_ELF_SHA256`；
  旧 plan `rb2_sum_f32.xkg`（1015 B，sha
  `d0090cf008dc72d17f64ec071254531e5089493e6acb61e970a5c2a12aebaae4`，3 节点单步
  n1_tile_reduce dispatch=600）加入 `DEVICE_FAILED_PLAN_SHA256`（新常量
  `RB2_UNBANDED_PLAN_SHA256`）。两者均报 `ELF_DEVICE_FAIL_RECORDED`（unwaived）与
  `PLAN_PL1_DEVICE_FAILED`。
- **新规则**：`TILE_REDUCE_MAX_DISPATCH = 7`；`validate_plan` 对节点 id 为 `tile_reduce`
  或 `*_tile_reduce` 且 `dispatch[0] > 7` 报 `PLAN_TILE_REDUCE_DISPATCH`（`NONWAIVABLE_CODES`，
  waiver 不能降级）；仅限 tile_reduce 节点，不影响其它 dispatch>7 的 dense/elem/quant/
  copy2d 节点（全 artifacts 计划实测无 tile_reduce>7，旧 rb2 为 600）。
- **验证（host-only）**：
  - `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → **166/166 PASS**；
  - `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` → **53/53 PASS**；
  - `preflight artifacts/xmnpu/p2reduce/device_candidates/*.xkg *.elf --allow-waiver
    --summary` → **PASS**：targets=16（plans=8 elfs=10），unwaived_errors=0，waived=1004；
    新 banded plan `rb2_sum_f32.xkg` PASS errors=0 waived=60；新 ELF `tile_1179fe…`
    PASS waived=49；日志 `artifacts/xmnpu/p2reduce/preflight_guard_banded.log`；
  - `artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**（40.0s，FAILS: []）。
  - 新测试：`TestReduceAnydBandingAndDeviceFail`（guard）5 项：旧 ELF/plan 在
    waiver×template_policy 4 组合均 fail-closed 且错误 unwaived、旧 sha 不在此白名单、
    dispatch=8 突变计划（含名为 `tile_reduce` 的节点）报 `PLAN_TILE_REDUCE_DISPATCH`
    且无其它 ERROR、dispatch=7 的 `c2_mean_f16.xkg` 仍允许、新 ELF recipe 重放；
    preflight 新增 2 项（旧 ELF/plan fail-closed、dispatch=8 计划拒绝）。
- **待验证/风险**：新行带计划 device **NOT RUN**（需 lead 放行窗口，单次最小用例+持锁）；
  行带切分（每行带 4 行/150 带）及 8 个 reduce ELF 的 `--template-policy` 结构模板仍缺
  （TEMPLATE_BODY/TEMPLATE_SYNC 既有缺口，未因本任务放宽，见 §9.40）；旧 rb2 真机 FAIL
  输出/证据保留在 `artifacts/xmnpu/p2reduce/device_run.log` 与 device_results；
  本次未改 `notes/xmnpu-reduce-anyd.md`、kc-elem 文件，未 git 提交。

### 9.42 task-105：严格 DD quant `int8_quant_dd.elf` builder provenance 登记（2026-12-22 19:10，未触设备）

- **背景**：kc-conv2 Round 1（task-106）交付可选/后置严格 DD 除法 quant 内核
  （`tools/xmnpu_int8_quant_dd.py`，notes/xmnpu-int8-lowering.md §12.4）：
  `q = rint(f32(x/scale)) + zp` clamp[0,255]，48-bit DD 近似；离线 19 个 quant 节点
  1,120,576 元素 0 mismatch + tie/压力 7,662,000 元素 0 mismatch（均 host-only）。
  固定仓库工件 `artifacts/xmnpu/kernels/int8_quant_dd.elf`：**3,776 B，sha256
  `35ad9ba5e9e0eb0cdef65abdf7e92e1b1ae4db64b2d3f6bac4d5bb0622fc9073`**，290 words
  （text 2432 B = 304 words 含尾部 NOP），module_name=`int8_quant_dd.mida`，单 kernel
  `Int8QuantDdU8Kernel`；`QD.build_elf_bytes()` 在 repo 内重放与文件逐字节一致。
- **登记前 guard 状态**：strict 只报 2 类既有 stock 模板 policy 错误——`ISA_SYNC_UNVERIFIED`
  @0xe0（`d60` b4=2 b5l=1 变体）与 `ISA_CTRL_UNVERIFIED` `d4c/06` @0x1f8，与
  `int8_kernels.elf` 登记前同类；未触设备、未改生产 GC。
- **guard 实现**（`tools/xmnpu_guard.py`）：
  - 新增 nonwaivable 错误码 `ELF_QUANT_DD_PROVENANCE_MISMATCH`；
  - 常量 `QUANT_DD_PROV_FILENAME="int8_quant_dd.elf"`、
    `QUANT_DD_PROV_MODULE_NAME="int8_quant_dd.mida"`、
    `QUANT_DD_PROV_KERNEL_NAME="Int8QuantDdU8Kernel"`、
    `QUANT_DD_PROV_TEXT_SIZE=2432`、`QUANT_DD_PROV_SHA256`（上述 pin）、
    `QUANT_DD_PROV_WAIVER_NOTE="notes/xmnpu-guard.md §9.42"`；
  - `_quant_dd_provenance_from_raw()` / `quant_dd_builder_provenance()`（公开 host-only）：
    硬校验固定文件名、builder `MODULE_NAME`/`KERNEL_NAME`（及存在时的 `ELF_NAME`）、
    `.k_text.*` 恰为单 kernel、text 长度 2432、`QD.build_elf_bytes()` 逐字节重放、reviewed
    SHA pin；任一不符 → ok=False；
  - `_validate_elf_uncached()` 在 int8_kernels provenance 之后挂载：provenance ok 且
    `waiver=True` 时设置 waiver reason（stock policy findings 降级为 waived WARN）；
    失败或 `waiver=False` 时 hard ERROR unwaived。**不放宽任何 hard 检查**（ISA/ABI/大小/
    托管布局等仍照常执行；`--template-policy` 下非 `tile_*` kernel 维持原 policy）。
  - 仅 provenance 通过时：strict+waiver 下 11 findings 全部 waived WARN
    （`ISA_SYNC_UNVERIFIED` ×9 + `ISA_CTRL_UNVERIFIED` ×2），`waived_count=11`；
    `--no-waiver` 时同 2 类为 unwaived ERROR；`--lax`+waiver PASS。
- **单层切片 plan**（kc-conv2 固定件）：`artifacts/xmnpu/int8/quant_dd_slice/mobile/plan.xkg`
  sha256 `59ba17613d49a9628d71826ac2e956526d9efa71bddf6efbae6e7826adaff370`（421 B，n=150528/
  294 blocks）；`shuffle/plan.xkg` sha256
  `c4c83c7e8c2f02a06b5a32d03ea6b540b63485160712d9a742e54e01e73c6999`（419 B，n=90944/178 blocks）；
  清单 `artifacts/xmnpu/int8/quant_dd_slice/manifest.json`（golden sha、input sha）。
  `preflight <mobile> <shuffle> --allow-waiver --elf-root artifacts/xmnpu/kernels [--template-policy]
  --summary` → **PASS**：targets=2（plans=2 elfs=1），unwaived_errors=0，waived=22（每 plan
  waived=11；ELF waived=11）；无 waiver 时 **FAIL**（`ISA_SYNC_UNVERIFIED`/`ISA_CTRL_UNVERIFIED`
  仍为 unwaived ERROR）。v480 既有路径（TestInt8KernelsProvenance）回归 PASS。
- **测试**：`tools/test_xmnpu_guard.py` 新增 `TestInt8QuantDdProvenance` 5 项（正例 policy 全模式、
  篡改非豁免、builder module/kernel 名绑定、reviewed SHA pin 改动拒绝、CLI）；preflight 新增
  `TestInt8QuantDdProvenance` 3 项（slice plan 接受/默认拒绝、篡改 ELF 即使 allow-waiver 也拒、
  CLI 退出码）。
  - `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → **171/171 PASS**；
  - `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` → **56/56 PASS**；
  - `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**（37.7 s）。
- **限制/风险**：登记时（19:10）device **NOT RUN**（历史状态）；后续 2026-12-22 20:45–20:54 经 lead
  批准单次窗口，使用本 ELF 的 `quant_dd_shuffle`/`quant_dd_mobile`/`qadd_v339` 三探针**全部真机 PASS**
  （0 mismatch；见 §9.43 与 `notes/xmnpu-int8-p1d-status.md §10`、`artifacts/xmnpu/int8/device_probes/evidence/`）；
  该 PASS 仅覆盖这三条 plan/输入的逐字节对照，不等价于通用 DD quant 语义的形式证明，也不改变本 ELF
  的 provenance/fail-closed 登记；
  provenance 只为 stock 模板 policy findings 提供 waiver，并未对 quant 指令流做独立语义/
  结构合同；DD 精度为经验验证（48-bit 近似非形式证明）；切片 plan 未单独 SHA 入册（沿用
  现有语义：plan 接受依赖 ELF provenance + plan 静态检查）；`int8_quant_dd.elf` 任何字节
  变化都会触发 nonwaivable provenance error；本任务未改 kc-conv2 文件、未触设备、未 git 提交。

### 9.43 task-111：int8 设备探针独立 guard 审计（2026-12-22 20:39 离线审计；20:45–20:54 真机三探针 PASS）

- 审计对象（kc-conv2 task-109 离线探针，`artifacts/xmnpu/int8/device_probes/`）：
  `quant_dd_shuffle`（plan `c4c83c7e…6999`，1 节点/178 blocks）、`quant_dd_mobile`
  （`59ba1761…f370`，1 节点/294 blocks）、`qadd_v339`（`ba213683…1f76`，4 节点/147 blocks，
  dense_cvt×2 + 动态 `elem_dd080073.elf` + `int8_quant_dd.elf`）。
- **结论：三个探针均可按单次窗口放行**（建议顺序 shuffle → mobile → qadd；qadd 最后）。
  bundle 重建后 plan/ELF/inputs/golden 与 manifest 逐项一致；preflight
  `--allow-waiver --elf-root <bundle> --template-policy` 全 PASS（mobile/shuffle waived=11；
  qadd waived=88=66+11+11，errors=0/missing=0）；无 `--allow-waiver` 均 FAIL。
  `run_probe.dry_run` 三探针 `sim_bad=0`、`preflight_ok=True`（qadd 65536 穷举 0）。
- **后续真机执行结果（lead 批准窗口，2026-12-22 20:45:30 / 20:53:20 / 20:54:05，各单次）**：
  三探针**全部 PASS**——`quant_dd_shuffle` 前 90,944 B bitwise == golden（trim sha `26a16286…`，
  ndiff=0，尾 192 B 全 0x00=zp；首轮比较脚本 bug 的误报经离线复核，未重跑）、`quant_dd_mobile`
  150,528 B sha `51c86f9b…` == golden（ndiff=0）、`qadd_v339` 75,264 B sha `ca24b00c…` == golden
  （ndiff=0，dense_cvt×2→elem_affine 2 项→quant_dd）。boot_id `26dedf3e…` 不变、uid=0、uptime
  单调 +0.4~0.6s、无 timeout/fault/重启；证据
  `artifacts/xmnpu/int8/device_probes/evidence/{quant_dd_shuffle_20261222_204530,quant_dd_mobile_20261222_205320,qadd_v339_20261222_205405}/`。
  该 PASS 仅覆盖这三条 plan/输入；本审计结论得到真机确认。
- **provenance 适用性**：`int8_quant_dd.elf`（35ad9ba5…）经 §9.42 `quant_dd_builder_provenance`
  ok（builder 逐字节重放 + reviewed SHA pin；仅将 stock policy findings 降级 waived，无 hard
  放宽）；`elem_dd080073.elf`（fe9879b7…）经 §9.26 dynamic builder provenance ok（文件名
  `elem_<md5(kernel)[:8]>` + 配置 hash + 逐字节重放绑定）；`dense_cvt.elf`（efb5ffeb…）在
  `BASELINE_ELF_SHA256`。三者不在 `DEVICE_FAILED_ELF_SHA256`。`--template-policy` 对这些
  非 `tile_*` kernel 只走 base guard（`_validate_elf_with_template_policy` 跳过 TileIR grammar），
  不增加模板结构合同。
- **fail-closed 篡改实测**（/tmp 副本，`--allow-waiver --template-policy` 下全部 rc=1）：
  翻转 elem 字节/改名 `elem_deadbeef.elf` → `ELF_ELEM_PROVENANCE_MISMATCH`；
  翻转 quant_dd 字节 → `ELF_QUANT_DD_PROVENANCE_MISMATCH`；翻转 dense_cvt（baseline 失效）
  → stock 项 unwaived；删 elem → `PLAN_ELF_UNRESOLVED`；错 kernel 名 → `PLAN_KERNEL_MISSING`。
- **设备脚本审计**（`run_probe.py`）：`--lead-approved-sha256` 必须等于该探针 manifest plan sha
  （否则触设备前 `SystemExit`；实测 deadbeef/None 均拒绝且无证据目录）；dry-run/preflight PASS
  → health before（uid=0/boot_id/uptime）→ push → `flock .devlock` + `timeout 20` 单次 →
  pull 逐字节对 golden → health after（boot_id 不变、uptime 单调）→ 失败即停不重试。
  残余低危：device_run 未再次核对当前 runner 文件 sha 与 manifest（当前一致
  `6cccfb7a…3986`）；远端旧 `out.bin` 未预删；flock 仅包执行段（与仓库既有脚本一致）。
- **回归**：guard **171/171 PASS**、preflight **56/56 PASS**、`test_xmnpu_int8_device.py`
  **14/14 PASS**、QA **26/26 PASS**（38.9 s）。本次仅新增
  `notes/xmnpu-int8-device-probe-audit.md`（逐探针可放行/顺序/风险/证据详见该文），
  未改 guard/测试/探针文件、未触设备、未 git 提交。

### 9.44 task-105 item2：P-L2a `v3a` 探针独立守卫审计与 `tma_loop_v3a` 登记（2026-12-22 21:44 登记；21:50 真机 FAIL；21:55 冻结）

- 审计对象（kc-asm task-102，`artifacts/xmnpu/p2tmaloop_v3/`）：
  `probe_ProbeTmaLoopV3F32_7d922e373c.elf` sha256 `7d922e373c318bdf05399d9911188f26605c76cfd63dd5acd846740b8e7b14ff`
  （2568 B、96 words=82 逻辑+14 NOP pad，kernel `ProbeTmaLoopV3F32`）；
  plan `pl2a_tmaloop_v3.xkg` sha256 `1355c70ce0bf8815dab7cd6f1e6f3d9bfa72efc6c5fd87bd933a1a1b0ba4f3ad`；
  stock control `control_unaryABSFloat.elf` sha256 `9c2db8678723ce56385a8a8cdefd8475262022b8f275e7bc0b32291dfdec549a`、
  `pl2a_control_unary.xkg` sha256 `701174712cf14a4d2d3b364f2e801d51677a47e1b505722403c2c63db2806fab`。
  逐项审计与风险详见 `notes/xmnpu-p2-tmaloop-v3-audit.md`。
- **结构复核**：0..7=stock unary prologue 逐字；8=`d02/13` 读 slot4 count 低字；9..33=stock unary
  A setup 逐字（A@slot0）；34=`d4c/06` 分段 marker；35..42 固定 ramp；43..53 唯一 count 循环
  （`a00` T=4 low=0x04104000 reg1 → `d60/01 b5l=4 low=0x7000` → `602/01` v1+=1.0 → `a20` T=5
  low=0x04105000 reg1 → 同 `d60` → 2×`602/14` +2048 → s12/s13=7 → `d02/13 0xC004` →
  `d4c/02 -10` 回 43）；54 SYNC7(1,0,0,7)；55 SYNC3(2,0,0,3)（仅循环后）；56 `d4c/06`；
  57..80=stock unary C setup 逐字（C@slot2，f10@78）；81 EXIT；82..95 NOP（14）。ABI
  `1c0a00012026000018000000`、info `…07`（与 stock unary 完全一致）；ARG `[0x0300,0x0302,0x0304]`
  = TMA A@0、TMA C@2、u64 count@4/5。`d4c/06` 语义（kc-asm 确认）：代码分段 marker，
  非分支、不退出、不跳转；**没有** d44 早退/分支、f00、d02/06、d54、额外 a00/a20/c00/marker；
  `d02F/13 0xC004` 为本循环唯一计数增量，回跳 -10 固定 43。生成器 `xmnpu_p2_tmaloop_v3.py::build_elf()`
  与 `gen_plan()/gen_control_plan()` 逐字节重放一致；`check_words()` 无 issue。
- **guard 登记**：`REVIEWED_P1_ELF_SHA256` 新增 `7d922e37…` 条目（device NOT RUN，不计 PASS）；
  `TEMPLATE_CONTRACTS["tma_loop_v3a"]` + `TEMPLATE_ELF_CONTRACTS[7d922e37…]`；
  新常量 `TMA_LOOP_V3A_*` 与严格 checker `_tma_loop_v3a_check_kernel` /
  `_tma_loop_v3a_check_elf_raws`（96 words 逐字 + ABI/info/arg/kernel 名 + 全部禁止项）；
  `_validate_elf_with_template_policy` 自动识别并仅当结构通过时将 `ISA_SYNC_UNVERIFIED`/
  `ISA_CTRL_UNVERIFIED` 降级 waived WARN；温度/改名/任何字节篡改 → `TEMPLATE_SHA_UNKNOWN`
  （non-waivable，plan 不会借用 hook）。`validate_template_policy_elf`/`validate_template_elf`/
  `_tp_run_contract`/`validate_template_words` 均接入；显式 contract + 非登记 SHA 报
  `TEMPLATE_SHA_UNKNOWN`。plan 契约 `TMA_LOOP_V3A_PLAN_SHA256` 精确 pin `1355c70c…` +
  `_tma_loop_v3a_plan_node_check`（3 args：TMA A gid0/slot0 槽位、TMA C gid1、u64 count slot4；
  P1=[512,2,1]、P2/P3=[512,2,1,1]；u64 count==2 且与 TMA rows 一致；a/c 互异、声明且 ≥4096B；
  block=[512,1,1]、dispatch/grid=[1,1,1]、traversal=0、shared=0x20000）；
  `PLAN_TMA_LOOP_V3A_{ARGS,TMA,COUNT,BUFFER,LAUNCH,SHA}` 全入 `NONWAIVABLE_CODES`。
- **本地结果**：`tools/test_xmnpu_guard.py` **177/177 PASS**（新增 `TestTmaLoopV3aPolicy` 6 项：
  正例全模式、30+ 结构负例、SHA 绑定/tamper、plan 正负例、CLI/preflight）；
  `tools/test_xmnpu_preflight.py` **60/60 PASS**（新增 `TestTmaLoopV3aPolicy` 4 项）；
  `artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS**。既有 v1/v2a 冻结测试与旧 plan SHA
  均未变；未改 kc-asm 文件/产物；未改 15 模型；未 git 提交。kc-asm 自带测试当前 94 PASS/
  1 FAIL（旧断言 “new SHA still requires guard2 enrollment”，应改为 strict PASS，由 kc-asm 更新）；
  `tools/xmnpu_p2_tmaloop_v3_device.py --check` 本地 `LOCAL PREFLIGHT PASS`（dry-run，未触设备）。
- **真机结果（2026-12-22 21:50，单次窗口，kc-asm 执行，已停止未重试）**：
  control `pl2a_control_unary.xkg`（`7011747…`）**PASS**（1.018 ms，输出 sha256 前 8 位
  `3096eda7…`）；候选 `pl2a_tmaloop_v3.xkg`（`1355c70c…`）**FAIL**：runner `rc=8`，
  `LaunchGraphAsync=0` 后 `StreamSync=14` / `DeviceSync=14`（12.070 ms），graph run failed，
  无候选输出。设备健康：boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 未变、uptime 单调、
  `uid=0`。证据：`artifacts/xmnpu/p2tmaloop_v3/evidence/result.json` 与同目录日志。
  失败提示循环/同步语义仍有未解问题（v2a 根因假设仍未证实），不得据此把未验证的 loop 同步
  作为可信基线。
- **冻结（fail-closed，2026-12-22 21:55，task-105 item2 收尾）**：候选 ELF
  `7d922e37…b14ff` 与 plan `1355c70c…4f3ad` 加入 `DEVICE_FAILED_ELF_SHA256` /
  `DEVICE_FAILED_PLAN_SHA256`；`ELF_DEVICE_FAIL_RECORDED` / `PLAN_PL1_DEVICE_FAILED` 为
  non-waivable hard error；从 `REVIEWED_P1_ELF_SHA256`、`TEMPLATE_ELF_CONTRACTS`、
  `TEMPLATE_CONTRACTS` 移除，`--template-policy` / `--allow-waiver` / preflight 均不得放行；
  `_validate_elf_with_template_policy` / `validate_template_policy_elf` /
  `_tp_run_contract` / `validate_template_elf` / CLI help 已移除 `tma_loop_v3a` 自动与显式
  通路（显式 `--contract tma_loop_v3a` 报 `TEMPLATE_CONTRACT_UNKNOWN`）。checker/plan hook
  仅作 forensic 保留，合成计划只触发 `PLAN_TMA_LOOP_V3A_SHA` + `PLAN_PL1_DEVICE_FAILED`。
  测试 `TestTmaLoopV3APolicy`（guard 6 项、preflight 4 项）正例全部改为 fail-closed 断言；
  guard `6/6`、preflight `4/4` 定向 PASS；全量回归见下节。
  control `control_unaryABSFloat.elf`（`9c2db867…`）与 `pl2a_control_unary.xkg`（`7011747…`）
  保持可用（control PASS），不再复用 v3a 候选做任何设备运行。

#### 9.44.1 冻结后回归（2026-12-22 22:10–22:11）

- `tools/mlvenv/bin/python tools/test_xmnpu_guard.py`：**177/177 PASS**
  （`GUARD TEST: ran=177 failures=0 errors=0 skipped=0 -> PASS`；`TestTmaLoopV3aPolicy`
  6 项为 fail-closed 正例 + 原 30+ 结构负例 + tamper/SHA 绑定 + CLI/preflight）。
- `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py`：**60/60 PASS**
  （`TestTmaLoopV3aPolicy` 4 项为 fail-closed）。
- `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py`：**26/26 PASS**
  （43.4 s，`FAILS: []`）。
- 回归：control ELF/plan 保持可用（preflight `_run_cli` 断言 rc=0）；既有 v1/v2a 冻结测试与
  旧 plan SHA 均未变；未改 15 模型/产物/kc-asm 文件，未触设备，未 git 提交。

### 9.45 task-105 item3：P-G1 `gemm_probe_f32` 独立守卫审计与登记（2026-12-22 22:28 登记；2026-12-23 08:14 真机 count=1 FAIL → 08:24 冻结 fail-closed；v3a FAILED 后风险复核）

> **UPDATE 2026-12-23 08:14–08:50（冻结记录，覆盖本节下列 2026-12-22 的“device NOT RUN/未放行”历史叙述）**：
> lead 批准的 **count=1 单次窗口**（2026-12-23 08:14:15 起，实际使用 ELF
> `9b1b771b765ea42900939fb2643bb5b137de45b1f75827343ae8946af7f35e66` + plan
> `463ccf1e0cc8551f903a34517395b21604acb68c717266bd8bc5fd49af63957e`）**FAIL**：runner rc=8，
> `LaunchGraphAsync=0` 后 `StreamSync=10`/`DeviceSync=10`（3806.604 ms），`graph-launch FAILED`，
> 无输出/未比对；adb 封装 3.92 s。设备健康：before/after boot_id
> `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 不变、uptime `447829.41 → 447833.72` 单调、`su -c id` 前后
> `uid=0(root)`；失败即停、未重试、count2/3 未跑。证据（kc-elem 归档）：
> `artifacts/xmnpu/p2gemm/evidence/result.json` sha `db1facb772b838b920479b564203cfdb997f0dbbcac06ace57f740bf7f34e1e5`
> （ok=false）、`count1_runner.txt` `04a2ceb3…`、`run_count1.sh` `06fca04b…`、
> `failure_summary.txt` `27c8f1a5…`；详见 `notes/xmnpu-p2-gemm-probe.md` §0/§8–§10、
> `notes/xmnpu-toolchain-status.md` §32。
>
> **冻结（kc-guard2，2026-12-23 08:24，fail-closed、nonwaivable，不触设备、未 git 提交）**：
> - `DEVICE_FAILED_ELF_SHA256` 加入 `9b1b771b…5e66`（notes §9.45；08:14 FAIL，rc=8/no output，
>   StreamSync=10/DeviceSync=10 3806.604 ms）；
> - `DEVICE_FAILED_PLAN_SHA256` 加入三个 plan：`463ccf1e…957e`（K=1，executed FAIL）、
>   `7749646a…6bb0`（K=2，NOT executed）、`29fbb9ae…f51a`（K=3，NOT executed）——K=2/3 虽未跑，
>   与 FAILED ELF 共用同一 86-word 逻辑体/计数循环骨架，按 lead 指令一并冻结；
> - 从 `REVIEWED_P1_ELF_SHA256`、`TEMPLATE_ELF_CONTRACTS`、`TEMPLATE_CONTRACTS` 移除
>   `gemm_probe_f32`；`validate_template_policy_elf` 不再接受 `gemm_probe_f32`（报
>   `TEMPLATE_CONTRACT_UNKNOWN`，CLI `template --contract gemm_probe_f32` 为 argparse rc=2）；
>   `_validate_elf_with_template_policy`/`_tp_run_contract`/`validate_template_elf` 的 gemm 自动
>   分支已删除；`GEMM_PROBE_*` 常量、`_gemm_probe_check_kernel`/`_gemm_probe_check_elf_raws`、
>   `_gemm_probe_plan_node_check`、plan hook 与 `GEMM_PROBE_WAIVER_REASON` 仅保留 forensic 注释，
>   不再放行任何 waiver/contract 路径（与 §9.44 v3a 冻结方式一致；plan hook 仅对合成 tamper 测试
>   继续报 `PLAN_GEMM_PROBE_SHA`/几何错误，真实三 plan 在 validate_plan 顶部即被
>   `PLAN_PL1_DEVICE_FAILED` 拦截）。control stock unary（`9c2db867…` / `70117471…`，control PASS）
>   保持可用、不受影响。
> - 实际行为：gemm ELF `validate_elf` 全 4 组合（waiver/template_policy）FAIL，errors=13
>   （`ELF_DEVICE_FAIL_RECORDED` + 原 ISA_SYNC×10 + ISA_CTRL×2，waived=0）；三个 real plan
>   `validate_plan` 全组合 FAIL，errors=15（`PLAN_PL1_DEVICE_FAILED`×2（顶部 plan sha + 节点 ELF）+
>   `ELF_DEVICE_FAIL_RECORDED` + ISA_SYNC/CTRL，waived=0）；`PF.preflight` 所有 aw/tp 组合 FAIL，
>   waived=0。`template ELF --no-waiver` FAIL errors=14（含 `TEMPLATE_CONTRACT_UNKNOWN`）。
> - 测试改写（fail-closed）：`tools/test_xmnpu_guard.py::TestGemmProbePolicy` 7 项改为
>   冻结登记断言/ELF 全模式拒绝/forensic checker+负例字/plan 全模式拒绝与合成 SHA 拒绝/
>   plan 负例加 `PLAN_PL1_DEVICE_FAILED`+`ELF_DEVICE_FAIL_RECORDED`/篡改与合同拒绝/CLI+preflight
>   全失败；`tools/test_xmnpu_preflight.py::TestGemmProbePolicy` 5 项同样改为全模式拒绝、
>   waived=0、tampered 报 ERROR 不 waiver。全量回归：
>   `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` **184/184 PASS**；
>   `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` **65/65 PASS**；
>   `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS**（38.7 s，`FAILS: []`）；
>   15 模型/既有冻结 plan SHA 未变。
> - 风险更新：v3a（21:50，rc=8/StreamSync=14/12.070 ms）与本 gemm count=1（08:14，rc=8/
>   StreamSync=10/3806.604 ms）两次在计数循环写回探针上 FAIL，错误码/耗时不同；**共享的计数循环、
>   d02/13+d4c/02 回边、TMA 自动推进/排空与同步语义仍无任何真机 PASS 证据**；本 gemm 的 init 35..44、
>   两次 a00(T=4/T=5)+单次 wait、f32 MUL/ADD、两次 int add、post 单次 a20(T=8) 等也未获验证。
>   后续任何新探针（如静态展开对照/无回边版本）须新 ELF/plan SHA + 重新登记 + lead 新窗口批准；
>   未获批准绝不上机。

**审计对象与精确 SHA256**（`artifacts/xmnpu/p2gemm/`；任务 task-103/kc-elem，审计/登记
task-105 item3/kc-guard2，离线、未触设备）：

| 角色 | 文件 | sha256 | 说明 |
|---|---|---|---|
| 探针 ELF | `probe_ProbeGemmOuterF32_9b1b771b76.elf` | `9b1b771b765ea42900939fb2643bb5b137de45b1f75827343ae8946af7f35e66` | 2560 B，text 768 B/96 words（86 逻辑 + 10 NOP pad），kernel `ProbeGemmOuterF32` |
| plan K=1 | `gemm_probe_count1.xkg` | `463ccf1e0cc8551f903a34517395b21604acb68c717266bd8bc5fd49af63957e` | `arg=u64:1` |
| plan K=2 | `gemm_probe_count2.xkg` | `7749646ab110916ba49db4c3dc8deb1a53119e464022c2dfb048bd1e26ca6bb0` | `arg=u64:2` |
| plan K=3 | `gemm_probe_count3.xkg` | `29fbb9aea52ea4c7ec17b4898907000740a6091f7821e5c20e116c3a2ea5f51a` | `arg=u64:3` |
| input | `gemm_probe.input.bin` | `ff2f8304bf966831b1330f5fa030d98edcae5bc7eb22aa183b6dd3f6a00d2a5d` | 8192 B（A 4×512 f32） |
| expected K=1/2/3 | `gemm_probe_count{1,2,3}.expected.bin` | `ecf96604…1456` / `65a30833…a281` / `4aee5fde…6e3` | 各 2048 B（C 512 f32） |

- **重建与来源**：`tools/xmnpu_p2_gemm_probe.py::build_elf()` 重放与 ELF 逐字节一致；
  `gen_plan(elf_name, count)` 对 K=1/2/3 与 3 个 plan 逐字节一致；`check_words()` 无 issue；
  `tools/test_xmnpu_p2_gemm_probe.py` **119/119 PASS**（kc-elem 本地结构/仿真/负例/runner
  静态/模拟门测试）。ELF ABI `1c0a00012026000018000000`、info `000000000000000007000000`、
  arg `000302030403`（与 stock unaryABSFloat / v3a 相同）；`tools/xmnpu_p2_gemm_probe_device.py --check`
  在入册后输出 `LOCAL PREFLIGHT PASS (sha/structure/sim/plan/guard strict/preflight)`（dry-run，未触设备）。
- **ELF 96 words 逐字结构（guard 检查器只接受该精确结构 + 精确 SHA）**：
  - 0..7 = stock `unaryABSFloat` prologue 逐字（与 v3a 相同；无 copyKernel prologue，不写 s10）；
  - 8 = `0xD02FAF1300006004`（`d02/13` 从 slot4 `[0x6004]` 读 u64 count 低字）；9..33 = stock
    unary A_SETUP 逐字（`c00/50` slot0 low=0x800 + `c00/20` low=0x20800，2 描述符 A@slot0/C@slot2
    窗口 0x0/0x10000；`f00@29` 等 stock 原样）；34 = `d4c/06`（`0xD4C00F0600000000`，分段 marker，
    非分支/不退出，kc-asm 语义确认 §9.26/§9.36）；35..44 = 固定 init 10 words（ramp v1/v2/v3/v4/v5/v6/v7
    常量与偏移，无 TMA/sync/分支/marker）；
  - 45..55 = 唯一计数循环 11 words：45 `a00` T=4 low=0x04104000 reg=2、46 `a00` T=5 low=0x04105000
    reg=3（两次 A load 到不同偏移/目的 reg）、47 `d60/01` b4=1 b5l=4 low=0x7000（一次 wait，无
    low=0 形态）、48 `602/00` f32 MUL v2=v2*v3、49 `602/01` f32 ADD v1=v1+v2（非 FMA，两次舍入；
    kc-elem 119 项中 numpy 对照）、50/51 `602/14` v4+=v6、v5+=v6（各 +2048 B）、52/53 s12=s13=7、
    54 `d02/13` 0xC004、55 `d4c/02` 0xFFFFF6 回跳 45（-10）；
  - 56..60 = post 5 words：56 `a20` T=8 low=0x04108000 reg=1（循环外一次 store）、57 `d60/01`
    b4=1 b5l=4 low=0x7000、58 SYNC7(`d60/07`)、59 SYNC3(`d60/03`)、60 `d4c/06` marker；61..84 =
    stock unary C_SETUP 逐字（含 `f10@82`；与 stock unary 106..129、v3a 57..80 逐字相同，s10 未被写）；
    85 = EXIT（`TEMPLATE_EXIT_WORD`）；86..95 = 全 NOP pad；86 逻辑之外无其它字。
  - 禁止/负例：任何 `d44`/`d54`/`d02/06`、`f00` 仅 A_SETUP 允许、`f10` 仅 C_SETUP 允许、loop/post 中
    额外 `a00`/`a20`/marker、`d60` 其他形态（incl. `b5l=1`、low=0）、TMA 描述符 slot/gid 变更、
    T/A/C 描述符几何变更、backedge 目标/offset 变更、SYNC7/SYNC3 顺序或替换、count word/step 变更、
    EXIT/NOP pad 变更、metadata（ABI/info/arg）篡改、kernel 名不同、截断/多余词；均 fail-closed。
- **plan 契约与精确 SHA 绑定（fail-closed）**：恰好 1 个 node（`ProbeGemmOuterF32` + 上述 ELF 名）、
  2 buffers `inp 8192 zero` 与 `out 2048 zero`、3 个 args 按序：
  `arg=tma:inp:3:0:512,4,1:512,4,1,1:512,4,1,1`（gid0 fmt3，A 4 行）、
  `arg=tma:out:3:1:512,1,1:512,1,1,1:512,1,1,1`（gid1 fmt3，C 1 行）、`arg=u64:K`；
  `block=512 dispatch=1 traversal=0 shared=0x20000`；K 仅 1/2/3 且必须对应各自 pinned plan SHA。
  三个 plan 文本仅 `arg=u64:K` 不同（改 count1 文本为 u64:2 即逐字节等于 count2 plan），因此
  `plan_sha256 <-> K` 为一对一绑定：任何其它字节改动（包括注释/空白）都改变 plan SHA 并触发
  `PLAN_GEMM_PROBE_SHA`（不可 waiver）；几何/参数错误分别触发 `PLAN_GEMM_PROBE_{ARGS,TMA,COUNT,
  BUFFER,LAUNCH}`，全部在 `NONWAIVABLE_CODES`。未 pin 的合成 plan 只允许命中几何错误之外仅报
  `PLAN_GEMM_PROBE_SHA`，绝不因 template_policy/waiver 放行。
- **guard 登记改动**（`tools/xmnpu_guard.py`）：新增常量/检查器 `GEMM_PROBE_*` 与
  `_gemm_probe_check_kernel` / `_gemm_probe_check_elf_raws`；`_validate_elf_with_template_policy`
  在注册 SHA + `gemm_probe_f32` 时自动运行检查器，结构通过后仅把该探针的 `ISA_SYNC_UNVERIFIED`/
  `ISA_CTRL_UNVERIFIED` policy findings 降级为 waived WARN（reason 记 `GEMM_PROBE_WAIVER_REASON`），
  任何未注册 `ProbeGemmOuterF32` 或 tampered ELF 报 hard `TEMPLATE_SHA_UNKNOWN` 且不 waiver；
  `validate_template_policy_elf` / `_tp_run_contract` / `validate_template_elf` 增加
  `gemm_probe_f32` 显式 contract 通路并核对精确 ELF SHA；`REVIEWED_P1_ELF_SHA256`、
  `TEMPLATE_ELF_CONTRACTS`、`TEMPLATE_CONTRACTS["gemm_probe_f32"]` 登记（status 明确
  `device NOT RUN` 且注明与 v3a 共享 loop/sync/stock setup）；plan hook +
  `_gemm_probe_plan_node_check(..., expected_count=...)` 仅对精确 ELF SHA 生效并绑定精确 plan SHA。
  CLI help 同步列出 `gemm_probe_f32`；退役合同名（v3a 等）仍 argparse 拒绝。未恢复/未触碰任何
  v1/v2a/v3a 冻结项，control 保持可用。
- **测试与回归（2026-12-22 22:35–22:50）**：
  - `tools/test_xmnpu_guard.py`：**184/184 PASS**（新增 `TestGemmProbePolicy` 7 项：登记状态、
    正例全模式、30+ 结构负例+tamper/name/meta、plan 正例全模式与精确 SHA 绑定、plan 负例
    args/TMA/count/buffer/launch、ELF/plan 篡改与合同拒绝、CLI/preflight rc 与模式）；
    `GUARD TEST: ran=184 failures=0 errors=0 skipped=0 -> PASS`。
  - `tools/test_xmnpu_preflight.py`：**65/65 PASS**（新增 `TestGemmProbePolicy` 5 项：登记/SHA、
    正例矩阵 `(aw,tp)`、负例不可 waiver、tampered ELF/plan、CLI rc）。
  - `artifacts/xmnpu/qa/run_local_tests.py`：**26/26 PASS**（37.4 s，`FAILS: []`）；15 模型/既有
    冻结 plan SHA 未变；未改 kc-elem/kc-asm 文件；未触设备；未 git 提交。
- **v3a FAIL 后的共享风险与放行建议（重要）**：
  - v3a 候选（`7d922e37…`/`1355c70c…`）2026-12-22 21:50 单次真机已 **FAIL**：runner rc=8，
    `LaunchGraphAsync=0` 后 `StreamSync=14`/`DeviceSync=14`（12.070 ms），无候选输出，设备健康
    （boot_id 不变）；control stock unary PASS（1.018 ms）。v3a 已冻结（§9.44），其“s10 未写”
    根因假设未证实；v2a 同样 FAIL（c 全零）说明**计数循环/TMA 自动推进/排空与同步语义在真机上
    从未验证成功**。
  - 本 gemm 探针共享 v3a 的：stock `unaryABSFloat` prefix 0..7、count word8、A_SETUP 9..33、
    `d4c/06` marker 34/60、计数循环与 `d02/13` + `d4c/02` 回边、循环后 `SYNC7`+`SYNC3`、
    stock C_SETUP + `f10` 写回和 EXIT/stock suffix；差异仅在于：init 35..44、loop 内两次 `a00`
    （T=4 reg=2 / T=5 reg=3）+ 单次 wait + f32 MUL/ADD + 两次 int add、post 一次 `a20`（T=8
    reg=1）。**共享组件均未被任何真机 PASS 验证**；本探针还额外引入动态 SMEM 偏移（v4/v5 变量
    偏移被所有 lane 读）、两次 `a00` 后单次 wait、T=4/T=5 与目的 reg 组合、循环外单次 a20、
    A/C 描述符窗口 0x0/0x10000 与 C 写回路径等未验证语义。template_policy waiver 仅表示
    “离线结构与 SHA 已绑定的静态审查”，**不是真机正确性证据**。
  - 建议顺序（供 lead 决策，未获放行绝不运行）：① 最优先——kc-elem 增加静态展开对照 ELF
    （无回边/无 `d02/13`+`d4c/02`，按 K 次静态 `a00`/`a20` 偏移，独立新 SHA + guard 登记），
    真机先跑静态展开对照与 stock 对照，以区分“静态 TMA/ALU/窗口语义”与“计数循环/回边/自动推进”
    哪一层失败；② 若 lead 决定不等静态展开，则**仅批准 count=1 单探针**首次窗口（精确
    ELF `9b1b771b…` + 仅 `gemm_probe_count1.xkg` `463ccf1e…`；执行前复核无/单次、.devlock、
    timeout、前后健康、boot_id 不变、失败即冻结且不重试），count=2/3 在 count=1 PASS 后另开窗口；
    不建议把 K=1→2→3 首窗口连续跑完（count=1/2/3 仅 u64 count 不同，若 loop/同步层 FAIL 会重复
    触发同一失败）；③ 任何 gemm 单次 FAIL 即把该次实际使用的 ELF/plan SHA 加入
    `DEVICE_FAILED_ELF_SHA256`/`DEVICE_FAILED_PLAN_SHA256`（fail-closed），从 REVIEWED/TEMPLATE
    移除，更新 §9.45 与测试；④ 若未来 count=1 PASS，仍需 new window 验证 K=2/3 的循环次数/回边
    与排空，并保留 v3a/v2a 失败对照。
  - 当前 **尚未** 放行/批准任何真机窗口；本审计结论为 “**离线结构与精确 SHA 已登记，fail-closed；
    device NOT RUN；共享 v3a 未验证循环/同步骨架，建议先静态展开或 count=1 单次**”。批准 SHA
    列表（若 lead 选 count=1 先行）：ELF `9b1b771b765ea42900939fb2643bb5b137de45b1f75827343ae8946af7f35e66`
    + plan `463ccf1e0cc8551f903a34517395b21604acb68c717266bd8bc5fd49af63957e`（K=1）。

### 9.46 task-115：P-L2a v4 探针登记（lead 自登）与真机 cleanup2 FAIL 冻结（2026-12-23 10:25–10:35）

- 背景：kc-asm 于 10:00 交付 P-L2a v4 四变体（`ProbeTmaLoopV4{Cleanup2,Static2,Geom8,Sync0}F32`，
  `.bss=0x20000`，ABI dsmem=128 units；`notes/xmnpu-p2-tmaloop-v4.md`）及 gemm_static 三探针
  （lead task-113）。kc-guard2 当时已无产出，lead 接管 task-115 完成登记。
- **`.bss` 不变量尝试被证伪**：lead 曾加 `ELF_DSMEM_BSS_MISMATCH`（要求 `.bss >= 声明 DSMEM`），
  但扫描 `artifacts/**/*.elf` 发现 **232 个 device-PASS baseline ELF**（`elem.elf`、`dense_cvt.elf`、
  `exactconv.elf`、`bcast_f16.elf`、`tile_pointwise_f32.elf` 等）都有 `.bss` 0 或小于 ABI dsmem；
  注：`xmnpu_elf` 中 `.k_abi` resource dsmem 的符号 size 是字节（parser 用符号 size），而
  `xmnpu_elf.py:34` 旧文档写 `<<7` 与 `make_abi` 1KiB 单位不一致，需澄清。该不变量已**完全移除**，
  guard 中保留说明：`.bss` 非通用硬规则，kc-asm 的 `.bss` 根因仅待真机证伪。
- 登记（2026-12-23 10:25）：在 `REVIEWED_P1_ELF_SHA256` 加入 v4 四个 ELF 与 gemm_static K1–K3
  （`.bss=0x20000`，local 169/185 passed，device NOT RUN）；guard plan baseline 加入 v4
  `pl2a_v4_cleanup2.xkg` 与 gemm_static 三个 plan（严格 SHA）。
- 真机窗口（10:30，lead 执行，单次）：`tools/xmnpu_p2_tmaloop_v4_device.py --run --confirm-window`
  （默认 cleanup2）→ health pre OK（boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`），runner rc=8，
  `LaunchGraphAsync=0 StreamSync=14 DeviceSync=14 (11.020 ms)`，无输出，`RUNNER_RC=8`；health post OK。
  **cleanup2 FAIL**，`.bss=0x20000` 未能修复。
- 冻结（10:31–10:34）：
  - `DEVICE_FAILED_ELF_SHA256`：`803393d3…a690`（cleanup2，10:30 FAIL）+ 三个 NEVER-RUN siblings
    `9d6c2735…af98`（static2）、`ec965d81…a4b0`（geom8）、`db8853fb…f0b7`（sync0），均共享同 setup/sync 骨架；
  - `DEVICE_FAILED_PLAN_SHA256`：`4721dc01…5e02`（cleanup2）+ `cc44a9c6…7216`、`9a3ed92f…98a6`、
    `37e6b5c4…6897`（siblings）；
  - 从 `REVIEWED_P1_ELF_SHA256` 移除 v4 四 ELF（仅保留 gemm_static 三探针）；v4 plans 不再是 baseline。
  - 回归：`test_xmnpu_guard.py` **184/184 PASS**；`test_xmnpu_preflight.py` **65/65 PASS**；
    v4 `--check` 现在 strict FAIL（ELF_DEVICE_FAIL_RECORDED/PLAN_PL1_DEVICE_FAILED）并拒绝 `--run`。
- 结论：v4 探针证明 `.bss` 非根因；低层 sync/TMA 语义仍未解。下一步对照 device-PASS TileIR 配方
  （a00 T=8 + `d60/01 b5l=4 low=0` load wait；a20 后 `d60/01 b5l=7 low=0` + `d60/02 b5l=3 low=0`），
  或静态展开；不得复用 v4/v3a/P-G1 冻结骨架。证据：`artifacts/xmnpu/p2tmaloop_v4/evidence/result.json`。

### 9.46 补记：v4 static2 输出错误并冻结（2026-12-23 10:53，lead）

- static2 在 10:46 临时解冻（REVIEWED + baseline）后单窗口运行：runner rc=0、无 StreamSync 错误，
  但输出错误（got `fca7197b…`，want `a4618f45…`；row0 全 1.0、row1[320..447]=2.0）；health post OK。
- 随后从 `REVIEWED_P1_ELF_SHA256` 移除 `9d6c2735…af98`，加入 `DEVICE_FAILED_ELF_SHA256`；
  plan `cc44a9c6…7216` 从 `BASELINE_PLAN_SHA256` 移除并加入 `DEVICE_FAILED_PLAN_SHA256`。
  geom8 `ec965d81…`/plan `9a3ed92f…`、sync0 `db8853fb…`/plan `37e6b5c4…` 保持冻结；v4 家族全部
  fail-closed。`test_xmnpu_guard.py` 184/184 PASS（11:14 复跑）。
- 结论：`.bss` 修复与去除循环均不解决数据通路异常；怀疑 P3 行=2 与 8 行 stock setup 不匹配，
  或 a00/a20 T=4/5+low=0x7000 等待配方问题。新 v5 探针（task-116 kc-asm）不得复用 v4 SHA/骨架。

### 9.47 task-115 结论补记：dsmem/.bss 单位根因、8 个坏 ELF 清单与 v4/P-G1 最终冻结矩阵（2026-12-23 11:10–11:45，kc-guard2 记录）

- **根因（kc-asm 09:21 发现，离线复核）**：`kernel_def(dsmem=...)` 接收的是 `.bss` 字节数，
  而 `xmnpu_asm.make_abi(dsmem=...)` 的 dsmem 字段是 **1 KiB 单位**（128 = 128 KiB）；v1/v2/v3a/P-G1
  的生成器把 `128` 传给 `kernel_def`，实际 `.bss` 只有 `0x80`，但 `.k_abi` resource 声明 128 units
  （`1c0a0001 20260000 18000000`），与 stock TMA A/C setup 使用的 dsmem 窗口（0x800/0x20000）不匹配。
  v4 生成器改为 `DSMEM_UNITS=128`（仅传给 `make_abi`）与 `DSMEM_BYTES=131072`（传给 `kernel_def`），
  四个 v4 ELF 实测 `.bss=0x20000`；gm_static 新 K1–K3 同样 `.bss=0x20000`（旧 aee6aa44/362958e9/55a25327
  实测 `0x80`，已移入 `artifacts/xmnpu/p2gemm_static/frozen_bad_bss/` 留证）。
- **8 个历史坏 ELF（`.bss=0x80`，全部保持 DEVICE_FAILED 冻结、不再申请真机）**：
  - P-L2a v1：`9f5e68ad…`、`3bc935fe…`（后并入 v1 冻结记录）；
  - P-L2a v2a：`3c46ba06…`；v3a：`7d922e37…`（10:53 已补记冻结）；
  - P-G1：`9b1b771b765ea42900939fb2643bb5b137de45b1f75827343ae8946af7f35e66`（08:14 count=1 FAIL）；
  - gemm_static 旧 K1/K2/K3：`aee6aa44…`、`362958e9…`、`55a25327…`（未上机，已冻结）。
  `.k_abi` 的 12 字节在旧坏 ELF 与 stock unary `control_unaryABSFloat.elf` 上相同（均
  `1c0a0001 20260000 18000000`），因此仅比较 `.k_abi` 不能发现 `.bss` 错；`.bss` 与 dsmem 的不变量
  尝试已被 §9.46 记录的 232 个 device-PASS baseline 反例证伪并移除（无 `ELF_DSMEM_BSS_MISMATCH`
  代码留存），当前防线是精确 SHA fail-closed 冻结 + 生成器单位修正。
- **v4 static2 最终状态（11:10 重新冻结）**：10:46 lead 仅为其诊断窗口临时从
  `DEVICE_FAILED_ELF_SHA256`/`DEVICE_FAILED_PLAN_SHA256` 解冻并加入 REVIEWED/baseline；10:53
  单次窗口 rc=0、StreamSync=0 但输出错误（got `fca7197b…`，want `a4618f45…`；row0 全 1.0、
  row1[320..447]=2.0，输出 4096 B，health post OK）。11:10 lead 已把 ELF
  `9d6c2735c979c43077a1d4c67da744b5443178082ca058aaebadedd26436af98` 与 plan
  `cc44a9c6fba1e71b75c7cbc125d1c9e2a2b79a3942c9edfd86cdaa2bac5b7216` 重新放回 DEVICE_FAILED
  并从 REVIEWED_P1/BASELINE 移除。**至此 v4 四变体（cleanup2/static2/geom8/sync0）全部冻结**；
  cleanup2 为 10:30 StreamSync=14 FAIL，geom8/sync0 为 NEVER-RUN siblings，禁止复用。
- **P-G1 最终状态**：ELF `9b1b771b…5e66` 与三个 plan `463ccf1e…`（K=1）、`7749646a…`（K=2）、
  `29fbb9ae…`（K=3）全部在 DEVICE_FAILED_ELF/PLAN 中并从 REVIEWED/TEMPLATE 移出；仅 count=1 于
  08:14 执行一次 FAIL（rc=8、LaunchGraphAsync=0、StreamSync=10/DeviceSync=10 3806.604 ms、无输出，
  boot_id 不变），count2/3 未执行。checker 仅留 forensic，guard 测试按 fail-closed 断言。
- **gemm_static 新登记（`.bss=0x20000`，device NOT RUN）**：REVIEWED_P1 含
  K1 `1868bae392e464efac71ace963fd3ff5bc104cb64792fe89795e4654889368d4`、
  K2 `bf523b21449f1d268f3aef2ef4135acd56275805709e4b05a4a313298b74b81b`、
  K3 `4b4d648f7342bd76ca5dea8049b876cb66188aea5c26c6ad6a7ae34194059ddb`；
  BASELINE_PLAN_SHA256 含 K1 `eae140ca…`、K2 `255b4d5b…`、K3 `29fa4898…`。三步静态展开探针
  不依赖循环/同步未解语义，但仍未获 lead 真机窗口；不得将其当作已验证基线。
- **当前回归**：`test_xmnpu_guard.py` 184/184 PASS、`test_xmnpu_preflight.py` 65/65 PASS、
  `artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（11:10 后 lead/kc-guard2 以工作区为准复跑）。
  kc-guard2 在 08:50 之后未再改 guard.py/tests；本 §9.47 仅为事件与状态记录。后续 task-116 的
  v5（static8/static2y/loop8）需等 kc-asm 新 SHA 到货，按精确 SHA 做独立契约/负例/登记后再报
  lead 窗口；在此之前不触设备、不复活任何冻结条目。

### 9.48 task-116/new：gemm_static S1/S2 与 TMA-loop v5 static8 登记（lead，2026-12-23 13:15）

- **独立审查**：`notes/xmnpu-guard-review-gemm-v5.md`（321 行，sha256
  `913805fd800ad02f28cae80e573ba5dedfd990cc94e375cd4c3ae7cbc15f5233`，kc-guard3）。
  Verdict：S1 K1、S2 K2、S2 K4、v5 static8 可登记为 device 候选（尚未真机）；
  loop8 拒绝登记（离线候选，保持 fail-closed）。
- **登记（REVIEWED_P1_ELF_SHA256）**：
  - S1 `a1d1ffc016dba54758da73963bc216679724ff6a880684dbd7a8188ecb32f663`
  - K2 `a0b307e57d695bfa009be89986b51082033fd38c3c54808e6c668bbb4852360e`
  - K4 `111d70b2290cb0734deaee25ac879c45174e1d31a48aca901bf97753945fd4ec`
  - static8 `61bfad37a38e5e5a8c14f56db9a8209d43247045590ced9482f29f7fffcf7cde`
- **登记（BASELINE_PLAN_SHA256）**：
  - S1 `7bb675104ba5f723c8167281d2d229f37896240a7876f8337d307a23601a475b`
  - S2 `e990533872bd2d0dfa06d0955e538781e959486ba5285a9533b91e9a931c16ee`
  - S4 `a409a7042f2c39c2988e64c5797a48c2211db329698243537228830db36e439a`
  - static8 `854c393cacd5b93901aed496df096c21539c5eae9544545c04bad4bf990f39a5`
- **不登记**：loop8 ELF `940297cf…` / plan `ce79ab0e…`；`device_allowed=false` 保持。
- **policy findings（全部 waived）**：S1 12（sync10+ctrl2）、K2 13（11+2）、K4 15（13+2）、
  static8 18（16+2）。诊断均为 `ISA_CTRL_UNVERIFIED`(d4c/06) + `ISA_SYNC_UNVERIFIED`；
  `--no-waiver` 仍 FAIL（预期）；`xmnpu_preflight.py` 默认无 waiver，门禁需 `--allow-waiver`。
- **本地证据**：lead 复核 `xmnpu_guard.py elf/plan --summary` 四个新 ELF/plan 均 strict PASS
  （waived 12/13/15/18），loop8 strict FAIL（13 errors）；`test_xmnpu_guard.py` 184/184；
  新增 `tools/test_xmnpu_guard_gemm_v5_registry.py` 5/5（登记 SHA/文件存在、strict PASS、
  --no-waiver FAIL、loop8 fail-closed、新老 SHA 区分）。
- **审查要点与限制**：
  - 期望值由审查方独立 numpy 重算，全部与作者 expected 逐字节一致（S1/K2/K4/static8/loop8）。
  - static8 = stock unary 144 词 + w35 `movi_v v10,1.0f` + 8 处 ABS→f32 ADD（mode=1,srcB=v10）；
    作者差异表把 stock d44 记作 w106 有误，实际 stock w105、v5 w106（语义目标一致）。
  - `.bss=0x20000`、ABI vreg（S1/S2=10，static8=11）、k_arg、plan box/buf/shared 一致；
    S1/S2 的 A box 4 行/5 行是新几何，P-G1 的 uniform A 广播假设未真机验证。
  - **guard 不校验 plan 字节/几何/arg 值**（plan SHA 登记不强制未列出 plan）：
    实机脚本必须另行 pin plan SHA（每个窗口脚本固定 plan/ELF/input/expected SHA）。
  - 负例：改传递 1 opcode/未知指令/d4c/06/同 basename 副本/内嵌换 ELF/arg u64→u32 均 FAIL；
    plan 改 block/buf/shared/arg 仍 PASS（记录为 guard 已知缺口）。
  - 旧 task-115 gemm_static K1–K3（`1868bae3…/bf523b21…/4b4d648f…`，plans
    `eae140ca…/255b4d5b…/29fa4898…`）**superseded**，设备不得再跑；当前保留在登记集合仅为
    历史/测试稳定，不视为已验证基线；§9.46 补记即此状态。
- **设备窗口**：尚未真机。static8 先行单独窗口（不跑 loop8、不重试）；gemm S1 次之，
  K1/K2→K4 分级。窗口脚本须 pin plan SHA、guard strict、持锁 `.devlock`、timeout 30、
  前后 boot_id/uptime/root 健康检查。v4 cleanup2 已 DEVICE_FAILED，`test_xmnpu_p2_tmaloop_v4.py`
  的 8 项失败应改为期望 fail-closed（作者待修，非本次问题）。

## 9.49 P-G1-S1 gemm static 真机输出 FAIL 与冻结（2026-12-23 13:26，lead）

- 单次窗口：`tools/xmnpu_p2_gemm_static_device.py --run --confirm-window --variant s1`
  （13:26:48，evidence `artifacts/xmnpu/p2gemm_static/evidence_s1_20261223_132648/`）。
  runner rc=0、instantiate 0.306 ms、launch/sync 18.160 ms、StreamSync=0、DeviceSync=0、
  buf inp fnv64=8ba2b34709f0810d、buf out fnv64=988a10ca40cdc15f；**输出错误**：
  2048 B，got sha256 `53f99e62604b4e1cb7ef338d95f10a16e444248915b9f73d71ce6d13b45e73b8`
  vs expected `ecf96604bf3b26f17668581564f3b578be78744fd537601fbbdccd0bb96d1456`。
- 离线对比：512 个 float 中 511 个不同（仅 idx0 同为 0.0），got 值呈量级异常/随机
  （如 -5.56e7、-6.35e-11、32.5、-2.99e34），exp 为正常量级；尚不能判定是 TMA A box
  行数 4 与 stock 8 行几何不匹配、MUL+ADD 数据通路，还是 sync/unpack 问题——待 kc-elem 离线根因。
- 设备健康：boot_id 不变 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、uptime 466582.44→466582.90、
  uid=0、无残留 runner；remote run_dir 清理完成、无重试。
- 冻结：S1/K2/K4 三个 ELF（`a1d1ffc0…`/`a0b307e5…`/`111d70b2…`）与三个 plan
  （`7bb67510…`/`e9905338…`/`a409a704…`）从 REVIEWED/baseline 移入
  `DEVICE_FAILED_ELF_SHA256`/`DEVICE_FAILED_PLAN_SHA256`，fail-closed 不可豁免；
  K2/K4 从未执行，共享 K1 骨架一并冻结。static8（`61bfad37…`/`854c393c…`）保持 reviewed
  device PASS。任何修复必须生成新 ELF/plan/新 SHA 并重新审查登记。
- 测试/脚本待同步：`test_xmnpu_guard_gemm_v5_registry.py` 与
  `xmnpu_p2_gemm_static_device.py --check` 需改为 S1/K2/K4 预期 fail-closed（kc-elem 处理）。

### 9.49 补记（2026-12-23 13:45，kc-elem 复核）

- S1/S2 的 `simulate_s` 参考把 `a00 T=4/5` + `602/00 MUL (mode=1)` 误当成“标量广播”；
  实际 `a00 T=5` 是整 512-lane 向量装载、`MUL` 是逐 lane 相乘（elementwise），
  因此 S1/S2 的 expected 文件本身与内核真实数据通路不一致（S1 输入 row0 非常数，511/512 lane 不同）。
  S2 K=2/4 每轮 +4B 是行内未对齐平移，不是 a[k] 广播，expected 更不可复用。
- 这不改变冻结结论：S1 真机 got 出现 -2.99e34 等异常量级，仍指向 TMA 几何/搬运或数据通路问题；
  S1b（新 ELF/plan）按真实 elementwise 语义重算 expected，并只比较 row0，作为几何假设对照。

## 9.50 P-G1-S1b（几何匹配静态 K=1）审查与登记（2026-12-23 14:30，lead/kc-guard3）

- 候选：`artifacts/xmnpu/p2gemm_static/s1b/`（新目录；内核 80 词与 S1 逐词相同，无回边、
  `d02/13` 更新、`d4c/02`；A/C box=512×8、input/output 16 KiB，仅比较 row0 2048 B；
  expected 按真实 elementwise 语义独立重算 sha `6d7cef74…`）。ELF `b9c8850e50604630…`、
  plan `1d0d0f7d5cf87d85…`、input `a25dab54…`、meta `1701668a…`。
- 独立审查：`notes/xmnpu-guard-review-gemm-s1b.md`（181 行，sha256
  `aa8095444b70dd1d23bac1d161f8d2d98f9593ccc50d078eeb8a105db22d8dd2`；D0 family 11 条：
  index 6,12,15,17,18,31,58,61,63,64,78；b4 0x20×3/0x21×4/0x23×4）。结论：可登记为
  device NOT RUN 离线候选；无阻塞性 ELF/plan/expected 修订。未登记 strict ELF errors=12
  （policy-only：d4c/06×2 + d60 sync ×10），plan errors=12；登记后两者 strict PASS
  （ELF errors=0 warnings=12 waived=12）。
- 登记：`REVIEWED_P1_ELF_SHA256` 加 `b9c8850e…`（注释 device NOT RUN、review 路径、
  §9.50）；`BASELINE_PLAN_SHA256` 加 `1d0d0f7d…`。同时从 `BASELINE_PLAN_SHA256` 移除
  已冻结的 S1/K2/K4 plan SHA（`7bb67510…`/`e9905338…`/`a409a704…`，DEVICE_FAILED 仍
  硬拒绝，static8 `854c393c…` 保留 reviewed）。
- 已知缺口（kc-guard3 复核）：guard 只登记 plan SHA 时会把内嵌未登记 ELF 的 policy
  findings 一并降级；因此**必须登记 ELF**，窗口脚本必须独立 pin ELF/plan/input/expected
  的 SHA 与比较长度（只比 row0）；guard 不校验 plan 几何/arg/node 数。
- 窗口前 `tools/xmnpu_p2_gemm_static_device.py --check --variant s1b` 须 PASS；
  `--run --confirm-window --variant s1b` 单次/持锁/timeout 30/健康前后/清理/不重试。

## 9.51 P-G1-S1b 真机窗口输出 FAIL 与冻结（2026-12-23 14:30，lead）

- 登记后单次窗口 `xmnpu_p2_gemm_static_device.py --run --confirm-window --variant s1b`
  （14:30:49，evidence `artifacts/xmnpu/p2gemm_static/evidence_s1b_20261223_143049/`）：
  runner rc=0、instantiate 0.234 ms、launch/sync 38.876 ms、StreamSync=0/DeviceSync=0、
  buf inp fnv64=1a5d9984f75b0770、buf out fnv64=a2420b937779d4cd、out 16384 B；
  **row0 输出错误**：got sha256 `40014d20280f638fefe1cb84fbea558137235a38e8bfd076ccd996371ecc6cb6`
  vs expected `6d7cef740ecc2365f28781f299c443cfa8b6c6e5fd45207694c4a3b09b48c181`，
  512 个 f32 中 511 不同；got 含 `-inf`/NaN/1e34 量级（呈 SMEM 未初始化/随机值），
  rows1..7 为 0。设备健康（boot_id 不变、uptime 470422.68→470423.22、uid=0、无残留）、
  remote 清理完成、无重试。
- 结论：几何假设（stock 8 行 box vs setup 不匹配）被证伪——S1b 已是 8 行 box/8 行 setup/
  16 KiB buffer + 逐元素语义 expected，仍错；根因转向内核数据通路（a00 T=4/T=5 的
  reg/low 或 load-wait/同步、init 地址/几何、MUL/ADD 写回、.dsmem 符号缺失等），
  kc-elem 离线复盘（notes/xmnpu-p2-gemm-static.md §14）。
- 冻结：S1b ELF `b9c8850e5060463022b9866e01b52f06fa2c373b452e4d164a6b6ba8b00cc233` 与
  plan `1d0d0f7d5cf87d85408448dda6b69b6f93ca148db7342bdb60cea831ac476ce3` 从
  REVIEWED/baseline 移入 `DEVICE_FAILED_ELF_SHA256`/`DEVICE_FAILED_PLAN_SHA256`；
  strict 验证 ELF FAIL errors=13、plan FAIL errors=15。S1/S2 仍冻结；static8 保持 reviewed
  device PASS。`test_xmnpu_guard_gemm_v5_registry.py` 7/7（新增 S1b fail-closed 断言）。

## 9.52 P-L2a v5safe 静态链 ELF+8 plan 审查登记（2026-12-23 15:01，lead）

- 独立审查：`notes/xmnpu-guard-review-v5safe.md`（kc-guard3）；结论可登记为 device NOT
  RUN，chain1→chain2 分阶段，loop8 继续拒绝/offline-only。审查发现：v5safe ELF
  `34c7a8f9…` 144 词与已真机 PASS 的 static8 `61bfad37…` 逐词完全相同（仅 kernel/module
  名改），ABI/arg/info/.bss 一致，无新增危险 opcode；8 个 plan 结构/deps/buffer/args
  符合 N=1..8 合同，SHA 与 index/manifest/notes 一致；expected 独立 numpy 逐字节复核，
  8 行全量 16KB 比较。未登记 strict：ELF errors=18（policy-only d4c/06×2 + d60 sync×16），
  plan errors=18；无 hard error。
- 登记：`REVIEWED_P1_ELF_SHA256` 加 `34c7a8f9…`（device NOT RUN；§9.52）；
  `BASELINE_PLAN_SHA256` 加 8 个 plan：`258069f4…`(chain1)、`d93ea5d1…`(chain2)、
  `fe9c2433…`、`7ac92710…`、`0ff789b5…`、`59f44c66…`、`40b4f9b4…`、`1155d3ab…`(chain8)。
  loop8 `940297cf…`/`ce79ab0e…` 保持 NOT enrolled、offline-only；static8 与 S1/S1b 条目不变。
- 登记后 strict：ELF/plan PASS（waived=18）；`--no-waiver` 对 ELF/plan 仍 FAIL（chain8 rc1）。
  回归：`test_xmnpu_guard.py` 184 PASS；`test_xmnpu_preflight.py` 65 PASS；
  `test_xmnpu_guard_gemm_v5_registry.py` 7 PASS；`test_xmnpu_p2_tmaloop_v5safe.py` 1189 PASS；
  `xmnpu_p2_tmaloop_v5safe.py --check/--audit` rc0。
- guard/plan waiver 缺口（审查 §7.2）：plan SHA 登记会把内嵌未登记 ELF 的 policy findings
  一并降级；窗口脚本必须独立 pin ELF/plan/input/expected 完整 SHA 与 buffer 名
  `b0`/`b1`..`bN`，不得仅凭 guard PASS 派发；N=8 多节点 shared/DSMEM 复用未真机验证，
  必须逐窗 chain1 然后 chain2，异常即停。
- 待办：kc-asm 写 `tools/xmnpu_p2_tmaloop_v5safe_device.py`（chain1 --check/--run
  --confirm-window，pin、持锁、timeout 30、健康、清理、单次）；修正 index 的 node_args
  元数据（仅元数据，不改已审 SHA）；lead 批准 chain1 窗口。
- 新增 `tools/test_xmnpu_guard_v5safe_registry.py` 6/6（pin 文件 SHA、ELF/8 plan strict PASS waived=18、
  `--no-waiver` FAIL、loop8 ELF/plan 仍拒、S1b 仍冻结）；kc-guard3 报告最终 243 行 sha256
  `7b644082bb229c085f9898365c4cd9c3d55f5c2aae4db521d6761ad6bacf0ac0`（修正 index 元数据后
  由 kc-asm 另报；已审 ELF/plan SHA 不变）。

## 9.53 P-G1-S1c a/b/c 审查与登记（2026-12-23 16:08，lead，kc-guard3 独立审查）

- 审查报告 `notes/xmnpu-guard-review-gemm-s1c.md`（kc-guard3，独立离线；未改 guard、未登记、
  未触设备）。结论：三路均无 blocking 离线问题，建议全部登记为 device NOT RUN，窗口
  a→b→c 逐路单次；c 的 `a00 T=4/5` 语义/rows1..7 未定义属 device-only risk。
- 重算 SHA 与 notes §14.3 一致：a ELF `bd45184a…`/plan `64455650…`/input `927d0b92…`/
  expected `06d97fbc…`/meta `ea473618…`；b ELF `9991c0f1…`/plan `ec5fbf76…`/meta
  `05a46953…`；c ELF `9a471c35…`/plan `be9fe559…`/input `a25dab54…`/expected
  `6d7cef74…`/meta `30cd2995…`。
- 逐词：a 与 static8 144 词完全相同（仅 kernel/module、k_arg、plan 参数不同；3 参数
  `u64:1@slot4`）；b 仅 word8 `d44f7f02…`→`d02faf13…`（count read，无回边/无
  `d02/13 0xC004`）；c = stock[0:35]+S1b[35:55]+stock[102:106]+stock[106:130]+[stock[130]]
  +NOP×60。三路无 hard error、无 `d4c/02`、`d54/02`、`d02/13 0xC004`、`d02/06`、`d00/06`、
  `d4c/0d`、`d4c/0f`；未登记 strict errors=18/18/12 全 policy-only（d4c/06×2 + d60 未验证变体）。
- lead 登记：`REVIEWED_P1_ELF_SHA256` 加 a/b/c 三个 ELF；`BASELINE_PLAN_SHA256` 加三个 plan；
  不加入 DEVICE_FAILED（初始）；loop8/S1b 不变。登记后 a 检查 PASS（strict waived=18），
  回归 guard 184、registry 7。
- 审查指出的文档/元数据差异（不改变已审 SHA，lead 记录）：lead 消息曾误称 a/b 为 4 参数、
  c 为 y=B*(x+1)；实际 a 3 参数、b/c 4 参数，c 为 row0*row1（row0 常量 -1.5）。a/b meta
  的 semantics 文案 `602/01 ADD` 实际 word37 为 `602/33`（描述性，未改）；§14.4 的 d60 形态
  描述不完整（a/b 共 16 个 d60、c 10 个）。c 每目录 6 文件（5 产物+SHA256SUMS）。

## 9.54 P-G1-S1c a PASS（16:09:06）与 b FAIL 冻结（16:09:17）（2026-12-23，lead）

- **a 单窗 PASS**（`--variant s1c_a`，16:09:06）：evidence
  `artifacts/xmnpu/p2gemm_static/evidence_s1c_a_20261223_160906/`；runner rc=0，plan 1 node/2
  buf，instantiate 1 node，LaunchGraphAsync=0 StreamSync=0 DeviceSync=0（1.374 ms），out
  16384 B sha `06d97fbc…` == expected（8 行 x+1）；health before/after OK（boot_id 26dedf3e…
  不变、uptime 476320.24→476320.73、uid=0）、cleanup ok、attempts=1/retry=false、无残留。
  结论：**3 参数/u64@slot4 布局 + plan 计数绑定在 static8 stock 骨架上无害**（排除 S1b 的
  参数布局因子）；a 窗口只验证参数布局，未执行任何 count 循环。
- **b 单窗 FAIL**（`--variant s1c_b`，16:09:17）：evidence
  `artifacts/xmnpu/p2gemm_static/evidence_s1c_b_20261223_160917/`；runner rc=0，1 node/2 buf，
  LaunchGraphAsync=0 StreamSync=0 DeviceSync=0（39.750 ms），out 16384 B sha
  `3035aac5fb87474c303702f9030301b4e6bb7aee93be3710b8ab8dcea201db70` ≠ expected
  `06d97fbc…`；4096 个 f32 全部 == 1.0（expected 为 x+1）。health before/after OK（boot_id
  不变、uptime 476331.61→476332.10、uid=0）、cleanup ok、attempts=1/retry=false、无残留。
  推断：word8 的 `d02/13 count read`（替换 static8 word8 的 `d44` forward branch）导致控制流/
  TMA setup 被破坏，A 窗口未加载（零缓冲 -> abs(0)+1=1.0）；launch/sync 从 1.374 ms 增到
  39.750 ms 亦异常。word8 位置/指令语义是失败根因因子。
- lead 冻结：把 b ELF `9991c0f1…`/plan `ec5fbf76…` 从 REVIEWED/BASELINE 移入
  `DEVICE_FAILED_ELF_SHA256`/`DEVICE_FAILED_PLAN_SHA256`；a 保持已登记 PASS；c 未执行
  （device NOT RUN，继续登记但暂停，等离线分析/lead 决策）。S1c c 窗口是否继续按审查的
  "b FAIL 即停" 暂缓；S1b/S1/K2/K4/loop8 状态不变。

## 9.55 P-G1-S1c c 真机 FAIL 并冻结（2026-12-23 16:10，lead）

- 在 b FAIL 后离线分析确认 b 的输出全 1.0（A 窗口未加载；word8 `d02/13` count read 替换
  `d44` forward branch 是已确认破坏因子），a PASS 已排除 3 参数/u64 布局因子；c 无 count read、
  使用 stock 骨架与 word8 `d44`，仅换入 S1b 20 词数据体（2×a00 `T=4/5` + MUL/ADD），是对
  "数据体/`a00 T` 语义"因子的单一对照。lead 在 b 冻结后批准 c 单窗（审查/登记已覆盖）。
- **c 单窗 FAIL**（`--variant s1c_c`，16:10:32）：evidence
  `artifacts/xmnpu/p2gemm_static/evidence_s1c_c_20261223_161032/`；runner rc=0，1 node/2 buf，
  LaunchGraphAsync=0 StreamSync=0 DeviceSync=0（1.069 ms），out 16384 B sha
  `1bc8b4d8ebabe66fb29e309813a8db3f886474f62a6444a94647baebe5a9ca38`（row0 2048 B 比较），
  expected `6d7cef74…`；row0 511/512 不同（511 个中 451 finite、6 NaN、55 inf），rows1..7
  全为非零垃圾（3584 个）；health before/after OK（boot_id 不变、uptime 476406.56→476407.01、
  uid=0）、cleanup ok、attempts=1/retry=false、无残留。
- 结论：S1b 的 20 词数据体（2×a00 `T=4/5` + MUL + ADD，在 stock 4 参数/cleanup/word8=`d44`
  骨架上）仍输出错误，与 a PASS / b FAIL 合并可知：S1b 失败由 **word8 count read（b 因子）+
  数据体（c 因子）** 共同造成；3 参数布局已排除。`a00 T=4/5` 语义（或 body 的 TMA/sync/MUL
  组合）是剩余根因；S1/S1b/S1c_b/S1c_c 全部真机 FAIL，a 仅证明参数布局无害。
- lead 冻结：把 c ELF `9a471c35…`/plan `be9fe559…` 从 REVIEWED/BASELINE 移入
  DEVICE_FAILED_ELF_SHA256/DEVICE_FAILED_PLAN_SHA256；S1c 序列结束（a PASS 唯一真机成功）；
  S1/S1b/S1c_b/S1c_c/loop8 均 fail-closed；下一步离线分析数据体（T=4/5 语义、a00/a20 参数、
  sync 顺序）并设计新单变量探针，未经审查不触设备。

## 9.56 P-G1-S1d–S1g 审查登记（2026-12-23 17:56，kc-guard3 审查 / lead 登记）

- 审查结论（kc-guard3，`notes/xmnpu-guard-review-gemm-s1x.md`，235 行 sha
  `1193d1c4…`）：s1d/s1e/s1f/s1g 四组静态探针 **可登记，device NOT RUN**；
  policy-only findings：s1d/s1e `2×d4c/06 + 10×d60`（errors=12），s1f/s1g
  `2×d4c/06 + 16×d60`（errors=18）；无 hard finding、无 d4c/02、d54、d02/13 0xC004、
  d00/06、无循环/越界；ABI/info/k_arg/plan/几何复核通过。
- 登记（lead 加入 REVIEWED_P1_ELF_SHA256 与 BASELINE_PLAN_SHA256）：
  - s1d ELF `60fba30d…` / plan `59ce8960…`（word47 low 0x7000→0）
  - s1e ELF `bfa138b5…` / plan `68400c3b…`（word47 low 0x7000→0x1000，与 s1d 互斥）
  - s1f ELF `cecfef5a…` / plan `4f45f79f…`（word8 d44→NOP，全 8 行比较）
  - s1g ELF `517223ed…` / plan `17513d04…`（count read 移到 A_SETUP 后，全 8 行比较）
- 阻断项已由 lead 修复：`test_xmnpu_p2_gemm_static_device.py` 的
  `if __name__ == "__main__"` 原在 4 个 S1x 测试之前，导致测试被吞；移至文件末尾后
  `72/72 PASS`。`--check s1d..s1g` 现均 LOCAL CHECK PASS（guard strict errors=0、
  waived=12/12/18/18；pins/meta/plan 绑定通过）。窗口顺序 s1d →（仅 s1d FAIL 且 lead
  批准）s1e → s1f → s1g；每窗失败即冻结、不重试；s1d/e 只比 row0 2048 B、rows1..7
  未定义，s1f/g 全 8 行 16384 B。
- 残余风险：plan-SHA waiver 可掩盖未登记 ELF 的 policy findings，box/buf/shared 几何
  变异 guard 不拒绝；窗口必须依赖设备脚本独立 pin ELF/plan/input/expected 全 SHA。

### 9.56 补记（2026-12-24 08:49，lead）

- S1g 在完成登记、S1f 冻结后曾被 lead 暂停（device NOT RUN）；后续经 S1d/S1h/S1i/
  AB0/AB1a/AB1b/AB2a 真机健康与离线分析，lead 重新批准这一个已登记单变量探针的
  唯一窗口，并在 guard strict 复核下执行：
  `tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py --run
  --confirm-window --variant s1g`。
- 结果：**PASS**（2026-12-24 08:49:03–08:49:04；evidence
  `artifacts/xmnpu/p2gemm_static/evidence_s1g_20261224_084903/`）；out 16,384 B
  全 8 行逐字节等于 expected（`out/out_full/expected sha 06d97fbc…`），
  attempts=1、retry=false、variant_switch=false；health/boot_id `26dedf3e…`
  前后不变、uid=0、cleanup rc=0。静态 pin 仍为 ELF `517223ed…` / plan
  `17513d04…`；guard strict PASS (waived=18)。
- 结论：保留 word8 `d44` 时，在 A_SETUP 后插 `d02/13 0x6004` count read 不破坏
  A/C 通路；S1c_b 的失败归于 word8 d44 被替换/缺失，而非 count read 指令本身。
  S1g 无循环，不验证 zero-trip/回边/非零 count/TMA 循环体；loop8 仍 fail-closed。
- 登记状态未变：S1g 未从 REVIEWED_P1_ELF_SHA256 / BASELINE_PLAN_SHA256 移动，
  无新增模板或代码修改；S1e 仍 device NOT RUN。详见
  `notes/xmnpu-p2-gemm-static.md` §19（该补记只记录已登记 SHA 的真机结果，不改变
  本节的审查/waiver 口径）。

## 9.57 P-G1-S1d 真机 PASS、S1f 真机 FAIL 并冻结（2026-12-23 17:57–17:58，lead）

- 设备健康预检：boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、uptime
  482816.42、`su -c id` uid=0；单窗均持锁、timeout、清理，无重试。
- **s1d 单窗 PASS**（17:57:29，evidence
  `artifacts/xmnpu/p2gemm_static/evidence_s1d_20261223_175729/`）：runner rc=0，
  instantiate 0.312 ms、launch/sync 1.477 ms（1 node/2 buf），out 16384 B sha
  `41410b51…`；row0 2048 B sha `6d7cef74…` == expected；health before/after OK
  （boot_id 不变、uid=0）、cleanup ok、attempts=1、retry=false、无残留。
  结论：S1c_c（2×a00 T=4/5 + MUL/ADD 数据体）仅把 word47 low 0x7000→0 后
  row0 即通过，**H1 成立**：`D600040100007000` 的 load-wait low 0x7000 是
  S1c_c 失败根因；S1e（low=0x1000）按审查规则不再执行（仅 s1d FAIL 才批准）。
- **s1f 单窗 FAIL**（17:58:01，evidence
  `artifacts/xmnpu/p2gemm_static/evidence_s1f_20261223_175801/`）：runner rc=0，
  instantiate 0.292 ms、launch/sync 37.868 ms，out 16384 B sha `3035aac5…`
  （4096 个 f32 全 1.0）≠ expected `06d97fbc…`；health before/after OK
  （boot_id 不变、uid=0）、cleanup ok、attempts=1、retry=false、无残留。
  结论：v5 static8 仅把 word8 `d44`→NOP 即导致 TMA load 未生效（A 窗口全 0，
  abs(0)+1=1.0），**word8 `d44` 是 TMA load/控制流的必需指令**，与 S1c_b 的
  word8 count read 同效；H2（d44 可删）被否定。S1f 立即冻结：
  ELF `cecfef5a…`/plan `4f45f79f…` 已从 REVIEWED/BASELINE 移入
  DEVICE_FAILED_ELF/PLAN；S1g 登记保留但**暂停不执行**（s1f FAIL 后不换
  variant 续跑，先离线分析）。S1/S1b/S1c_b/S1c_c/S1f/loop8 均 fail-closed；
  s1e/s1g device NOT RUN。

## 9.58 P-G1-S1h 全 8 行写回探针审查登记（2026-12-23 18:40，lead）

- 产物：ELF `2197820fd97f47f68450099956bb79bbe4064f7579e8b56f61195235f52a9b42`、
  plan `4378ad87350f29387e84dfae760317eac8504dcb8dbe0c4e87d672a3bff5047b`、
  input `a25dab54…`（与 s1d 相同）、expected
  `37d1f4873e169cea82fb05fbad5ecd155b29ad43fc3c8f243508acc530140a46`、
  meta `26869868…`、176 词/1408 B text/3216 B ELF；`guard strict` 登记前
  errors=19（policy-only：`d4c/06`×2 + `d60/01 b5l=1 low=0`×17，infos=1），
  无 hard finding；`--no-waiver` 仍 FAIL errors=19。
- 逐词审计：`S1h[0:52] == S1d[0:52]`；在 S1d word51 后插入 7 组
  `[movi_v v8=0x10000+0x800*r, int_add v8=v8+v0, a20 T=8 reg=1 low=0x04108000,
  sync4 low=0x7000]`（r=1..7）；`S1h[80:172] == S1d[52:144]`；
  `S1h[172:176] == NOP`。数据体仍为 S1d 的 2×a00 T=4/T=5 + MUL/ADD +
  row0 a20 T=8，word8 `d44` 保留、word47 low=0、4 参数
  `0003020304020502`、A/C box 512×8 不变。
- expected 独立验证：lead 用 numpy 按 `p=rn(x[1]*x[0,0])` 重算并 tile 8 行，
  与 expected 逐字节相等（max_abs=0）；row0 sha `6d7cef74…` 与 s1d expected
  一致；8 行全部等于 row0。**rows1..7 是 row0 的复制，不是独立 GEMM 行**；
  S1h 只验证 8 行写回/几何与 T=4/5 数据体可推广，不能替代独立行累加。
- 测试证据：`test_xmnpu_p2_gemm_static.py` 1034/1034 PASS；
  `test_xmnpu_p2_gemm_static_device.py` 73/73 PASS；`test_xmnpu_guard.py`
  184/184；`test_xmnpu_preflight.py` 65/65；均无 adb。
- 登记：lead 将 ELF/plan 加入 `REVIEWED_P1_ELF_SHA256` /
  `BASELINE_PLAN_SHA256`；`--check --variant s1h` 应 PASS（无 adb）。
  `notes/xmnpu-guard-review-gemm-s1h.md` 记录审查。**device NOT RUN**；
  单窗仍需 lead 明确批准，按 `--check` → 健康预检 → 持锁/timeout 30 →
  全 16384 B 逐字节比较 → 失败立即冻结的流程；不得重试或换 variant 续跑。
- 残余风险：7 组 `a20 T=8` + `sync4 low=0x7000` 的写回顺序/覆盖为
  device-only；若 FAIL 需冻结 ELF/plan 并回到 d44/a20 语义分析。S1e/S1g
  继续暂停。plan-SHA waiver 仍可掩盖未登记 ELF 的 policy findings，窗口脚本
  必须独立 pin 全部 SHA。
- **18:42:41 真机单窗 PASS**（evidence
  `artifacts/xmnpu/p2gemm_static/evidence_s1h_20261223_184241/`）：runner rc=0、
  1.028 ms、out 16384 B sha
  `37d1f4873e169cea82fb05fbad5ecd155b29ad43fc3c8f243508acc530140a46` ==
  expected、health before/after OK、cleanup ok、attempts=1、retry=false。
  S1h ELF/plan 保持已登记；S1f 等冻结项仍禁止重跑。

## 9.59 int8 shuffle 前缀诊断 ELF 审查（2026-12-23 20:12，lead）

- 背景：int8 shuffle 整图真机输出与 host 语义参考不一致；为定位首个分歧
  算子，截取前缀并在输出量化张量后追加 DequantizeLinear 得到 f32 输出。
  p341 只含 QuantizeLinear + QLinearConv（3→24, 3×3, stride 2, 224→112）
  + DequantizeLinear。
- 产物：`artifacts/xmnpu/int8_prefix/p341/elem_647b1ed0.elf`，sha256
  `c6043b4c76fdcea577684dd09332831869f288b7a07479dc9a5c8fcc9a5edde9`；
  5 kernels，其中 4 个与已 pin `elem_87a4f668.elf` 逐字节相同。
- 新 kernel `ElemAffineF32Kernel_0d8ff027` 与已 pin
  `ElemAffineF32Kernel_53d999f2` 仅 word 62 不同：新 word 62 low32
  `0x3d4e00fe` = f32 `0.05029391497373581` = `341_scale`；旧 word 62
  low32 `0x3d03f030` = f32 `0.032211482524871826` = `347_scale`。
  其余 143 words、arg/info 完全一致；无新 ISA 模式或控制流变化。
- 登记：`REVIEWED_P1_ELF_SHA256` 增加该 ELF sha；审查后 `--check` 应
  PASS（strict errors=0，waived=4604）。设备 NOT RUN；仅批准一次 p341
  诊断窗口，失败即冻结。审查记录见
  `notes/xmnpu-guard-review-int8-prefix.md`。

- 追加 pinput（输入 QuantizeLinear + DequantizeLinear）诊断 ELF
  `artifacts/xmnpu/int8_prefix/pinput/elem_91b30d7b.elf`，sha256
  `26cbc0c11319e492bc2db6393de28ad78fb12ee83fc0c44ed71ef25aff29b3cd`；
  3 kernels，其中 2 个常量变体：word 62 low32 `0x3c98d99a` =
  `input_scale` 0.018658448，word 64 low32 `0xc2e40000` = `-input_zp`
  -114.0；其余与已 pin 变体一致。已登记 `REVIEWED_P1_ELF_SHA256` 与
  gate `ELF_PINS`；设备 NOT RUN，仅一次诊断窗口。

## 9.60 int8 xpad/copy2d 修复后终版守门复核（2026-12-23 22:25，lead）

- xpad/copy2d 修复不新增 ELF，沿用 §9.59 已登记集合（p341 `elem_647b1ed0…` /
  pinput `elem_91b30d7b…` 未作为生产入口；终版全图仍用 `elem_87a4f668…` 与
  `elem_22f970a5…`）。`tools/xmnpu_int8_full_device.py --check --variant all`
  终版两变体均 CHECK PASS、guard strict PASS（errors=0，waived 4604/5651）；
  no-waiver 仍按预期 FAIL（4588/5635）。
- 该次修复的语义约束：copy2d 每段 `seg_max=min(512, copy)` 必须满足
  `src_row>=seg_max` 且 `dst_row>=seg_max`；`src_row<copy` 的 TMA 行广播会被
  张量宽度截断（实测每行只写 `src_row` 字节），graph compiler 已将其改为硬拒绝，
  不可再以“零维占位/广播 stride”生成 plan。
- 真机结果：shuffle/mobile 终版 plan 均单窗 PASS（diff=0；evidence 见
  `notes/xmnpu-int8-p1d-status.md` §19）；无新设备失败，无新增 frozen plan/ELF。
  旧 shuffle 失败 evidence 保留其 FROZEN/v2 记录，旧 plan 已由终版替代。

## 9.61 P-G1-S1i 8 行独立静态探针审查与登记（2026-12-24 04:48，kc-guard3 审查）

- 对象：`artifacts/xmnpu/p2gemm_static/s1i/`（176 words / ELF 3264 B）。
  ELF sha256 `69dc52d4201420cf186337b54ca09fef45370fbef7127b2971215fd4acd83515`，
  plan sha256 `cba8309f90cedbe647b5c1f831f4830308d408f47851e30a9d92cd6e0e1b28aa`；
  生成器/产物未改；审查记录 `notes/xmnpu-guard-review-gemm-s1i.md`。
  **device NOT RUN**（本审查不触 adb/设备）。
- 独立复核：S1i 为 stock 4 参数骨架 + 8 行独立数据体（2×a00 T=4/5 + MUL/ADD +
  a20 T=8），word37=0，row0 `A[0,i]*A[0,0]`；8 行全算/全写/全比（16384 B），
  input/expected 的 NumPy 独立重算 max_abs=0，expected row0 sha256
  `d4946385c92438f9b9d09e9546d0a4864a5a3602fe8c97864dd1b0096eeff3b9`，
  不与 S1h 的 `6d7cef74…` 混用。词位无 count read/update、无 d02/13、
  无 d4c/02 回边、无 d54；仅 stock 前向 d44（word8→32、word149→174）和
  d4c/06（34、145）。24 个 d60 均为 corpus 已知但未设备验证的变体。
- 登记前 ELF/plan strict 均 errors=26（2× ISA_CTRL_UNVERIFIED + 24×
  ISA_SYNC_UNVERIFIED，policy-only，无 HARD）；登记后 ELF strict PASS
  （waived=26），`--no-waiver` 仍 FAIL 26。已登记：
  `REVIEWED_P1_ELF_SHA256`（`tools/xmnpu_guard.py:812`）与
  `BASELINE_PLAN_SHA256`（`:1427`），注释 device NOT RUN。
- 已加入 S1i 专属模板契约 `gemm_probe_static_s1i_f32` 与精确 SHA 映射
  （`tools/xmnpu_guard.py:4279`、`:4362`）、`_s1i_expected_words` /
  `_tp_check_gemm_s1i`（`:6902` 起）、`_s1i_plan_node_check`（`:9609`）；
  `PLAN_GEMM_STATIC_S1I_ARGS/TMA/U32/BUFFER/LAUNCH/SHA` 已加入
  `NONWAIVABLE_CODES`（`:1619`）。plan 硬门检查 4 args（2 TMA + 2×u32:0）、
  A/C 512×8、buffer 16384、launch 512/1/1、dispatch 1、traversal=0、
  shared=0x20000。
- 回归：`test_xmnpu_guard.py` 188/188（新增 `TestGemmStaticS1iPolicy`），
  `test_xmnpu_p2_gemm_static.py` 1145/1145、
  `test_xmnpu_p2_gemm_static_device.py` 74/74、
  `test_xmnpu_preflight.py` 65/65、
  `test_xmnpu_guard_gemm_v5_registry.py` 7/7 均 PASS；
  `tools/xmnpu_p2_gemm_static_device.py --check --variant s1i` 为
  `LOCAL CHECK PASS`（PIN 5 个 SHA 全匹配；无 adb）。
- 风险：S1i 组合未上真机；24 个 d60 变体未验证；TMA T=4/5/word37=0 的
  8 行独立语义仍为 device-only。若 FAIL，冻结 S1i ELF/plan、保留 evidence、
  不重试。旧 S1/S1b/S1c_b/S1c_c/S1f 等冻结项不变。
- 说明：`notes/xmnpu-p2-gemm-static.md` §18.4 关于 word8 d44“不做 control
  使用”的措辞不准确（实为 stock 前向 early-exit guard）；§18.5 的 184/
  “未改 guard” 已被本次登记更新，但按任务约束未改 §18。

## 9.62 P-G1-AB0 真实 A·B 静态探针审查与登记（2026-12-24 05:13，kc-guard3 审查）

- 对象：`artifacts/xmnpu/p2gemm_static/ab0/`（144 words / ELF 2664 B）。
  ELF sha256 `30b9ed37007321ec4c75e4049c321a0872f89b00ddf5e254e21bc82215897235`，
  plan sha256 `070012066df3340af3100b14c3b7d7604b1b0991787514c34bb3625881f5e226`。
  **device NOT RUN**；审查记录 `notes/xmnpu-guard-review-gemm-ab0.md`。
- 独立复核：stock 4 参数骨架 + 3 个 21 词真实 A·B row group（每行 2 个
  2×a00 T=4/T=5 + MUL/ADD 的 K=2 累加，再 a20 T=8/store wait）；word8
  stock d44，word37=0；12×a00、3×a20（仅位置 64/85/106）、无 count
  read/update、无 d02/13、无 d4c/02 回边、无 d54；d44 仅 stock 前向
  word8（target word32）和 word114（target word139），d4c/06 在 34/110。
  A 窗口 8 行预打包（0/1=B k=0/1，2..7=A 标量），A/C box 512×8；
  AB0 只写 C rows 0..2，窗口只比较 out[0:6144]（6144 B），rows 3..7
  是未定义拷贝数据。独立 NumPy 顺序 f32（无 FMA）重算与 expected
  `c49be999…` 逐字节相等，max_abs=0；f64 matmul 再舍入 f32 有
  211/1536 lane 不同，不能当参考。
- 登记前 ELF/plan strict 均 errors=19（2×`ISA_CTRL_UNVERIFIED` d4c/06 +
  17×`ISA_SYNC_UNVERIFIED`，policy-only，无 HARD）。17 个 d60 变体是
  `(0,0,0,3)×2`、`(1,0,0,4)×6`、`(1,0,0,7)×2`、`(1,0,28672,4)×3`、
  `(2,0,0,1)×2`、`(2,0,0,3)×2`，全部是 S1i 24 个 d60 变体的子集；
  没有新 b4/reg/low/b5l 形式，`VERIFIED_SYNC` 未改，也未给新形式加
  waiver。登记后 ELF strict PASS（waived=19），plan PASS（waived=19）；
  `--no-waiver` 仍 FAIL 19。
- 登记：`REVIEWED_P1_ELF_SHA256`（`tools/xmnpu_guard.py:820`）与
  `BASELINE_PLAN_SHA256`（`:1440`）；模板契约 `gemm_probe_ab0_f32`
  （`:4319`）及精确 SHA 映射（`:4409`）；`AB0_CONTRACT/WORDS=144/
  COMPARE_BYTES=6144`、`_ab0_expected_words`、`_tp_check_gemm_ab0`
  （`:7146`）、`_ab0_plan_node_check`（`:9917`）和 validate_plan hook
  （`:10826`）。`PLAN_GEMM_AB0_ARGS/TMA/U32/BUFFER/LAUNCH/SHA` 已加入
  `NONWAIVABLE_CODES`（`:1638..1646`）。未加入 DEVICE_FAILED，旧冻结表
  与 S1x/S1i 条目未动。
- 回归：`test_xmnpu_guard.py` 192/192（新增 `TestGemmStaticAb0Policy`
  4 个用例）、`test_xmnpu_preflight.py` 65/65、
  `test_xmnpu_p2_gemm_ab.py` 250/250、`test_xmnpu_p2_gemm_ab_device.py`
  66/66、`test_xmnpu_guard_gemm_v5_registry.py` 7/7；
  `tools/xmnpu_p2_gemm_ab_device.py --check` 为 `AB0 GATE: PASS`（rc=0，
  不 skip guard，无 adb）；`--check --variant s1i` 为 `LOCAL CHECK PASS`
  （1145/1145、74/74 同步复验）。
- 风险：K=2 同一 v1 累加的 T=4/T=5 数据路径、A 预打包布局、17 个 d60
  变体和 2 个 d4c/06 的 AB0 组合均仍为 device-only 未验证；只允许 lead
  批准的单窗 AB0，窗口前重跑 gate `--check`（不能 `--skip-guard`），
  只比较 out 前 6144 B（rows 3..7 未定义），失败立即冻结 AB0 ELF/plan、
  不重试、不切换 S1d–S1g。`validate_template_policy_elf` 仍只走既有
  TileIR 分支；AB0 由精确 SHA 映射、模板契约和 plan 硬门守门。
- 真机回填（2026-12-24 05:23，lead）：授权单窗已 PASS，
  evidence `artifacts/xmnpu/p2gemm_static/evidence_ab0_20261224_052343/`；
  out[0:6144] sha `c49be999…` == expected，runner rc=0（1.109 ms），
  health 前后/boot_id/cleanup 正常，attempt=1 无重试；AB0 风险组合已实测成立、
  未冻结/未新增 waiver；详见 `notes/xmnpu-guard-review-gemm-ab0.md` §9。

## 9.63 P-G1-AB1a A 窗口 4B uniform 广播探针审查与登记（2026-12-24 06:11–06:23，kc-guard3 审查）

- 对象：`artifacts/xmnpu/p2gemm_static/ab1/`（192 words / ELF 3184 B）；
  ELF sha256 `85a8761e4e7eea9598693b8e630475fe93e6f231a3cf02bbb67a841172258355`，
  plan sha256 `af07251ac636c0af3e2f62cc7d0356cdae748a9b35fc3e14b1462ce4b6cf3e45`。
  **device NOT RUN**；审查记录
  `notes/xmnpu-guard-review-gemm-ab1a.md`。Team task-5（tree
  `a5b0ac6746790632`）已 claim。
- 独立复核：8×13=104 词行组，8 行 m=0..7；每行 2×a00（T=4 B / T=9 A 标量
  `0x800+4*m`）+ sync low=0 + MUL/ADD + a20 T=8 + sync low=0x7000。
  `word37=0`，word8 为 stock d44（前向 target word32），marker 34/151，
  cleanup 的 d44 在 word155（target word180），C_SETUP 156..179，EXIT
  180，NOP 181..191；16×a00、8×a20、无 count read/update、无 d02/13、
  无 d4c/02 回边、无 d54、无 B descriptor。A 窗口 8 行预打包：row0=B，
  row1 前 8 个 f32 为 A[0..7]，位于 0x800+4*m，row2..7 零且不使用；
  C 8 行全部由 8 个 a20/store wait 写出。独立 NumPy（f32 两次舍入，不用
  BLAS/FMA）重算与 expected `086e8886…` 逐字节相等，max_abs=0，16384 B
  全 8 行比较；无未定义输出行。
- 登记前 ELF/plan strict 均 errors=26（2×`ISA_CTRL_UNVERIFIED` d4c/06 +
  24×`ISA_SYNC_UNVERIFIED`，policy-only，无 HARD）。24 个 d60 变体为
  `(0,0,0,3)×2`、`(1,0,0,4)×8`、`(1,0,28672,4)×8`、`(1,0,0,7)×2`、
  `(2,0,0,1)×2`、`(2,0,0,3)×2`，与 S1i 的 24 个 d60 变体完全一致；
  `VERIFIED_SYNC` 未改，未给新形式加 waiver。登记后 ELF strict PASS
  （waived=26），plan PASS（waived=26）；`--no-waiver` 均仍 FAIL 26。
  说明：lead 消息中“19 errors”是 AB0 旧数；AB1a 实际 26。
- 登记：`REVIEWED_P1_ELF_SHA256`（`tools/xmnpu_guard.py:828-830`）与
  `BASELINE_PLAN_SHA256`（`:1453`）；模板 `gemm_probe_ab1a_f32`
  （`:4363-4392`）及精确 SHA 映射（`:4455-4458`）；
  `AB1A_CONTRACT/KERNEL/ELF_SHA256/PLAN_SHA256/ABI/INFO/ARG/WORDS=192/
  COMPARE_BYTES=16384`（`:7247-7275`）、`_ab1a_expected_words()`
  （`:7275`）、`_tp_check_gemm_ab1a()`（`:7326`）、分发（`:8454`）、
  plan 硬门 `_ab1a_plan_node_check()`（`:10225`）与 validate_plan hook
  （`:11147-11166`）。`PLAN_GEMM_AB1A_ARGS/TMA/U32/BUFFER/LAUNCH/SHA`
  已加入 `NONWAIVABLE_CODES`（`:1664-1669`）。未加入 DEVICE_FAILED；
  旧冻结表与 S1x/S1i/AB0 条目未动。
- 回归：`test_xmnpu_guard.py` 196/196（新增 `TestGemmStaticAb1aPolicy`
  4 个用例）、`test_xmnpu_preflight.py` 65/65、
  `test_xmnpu_p2_gemm_ab1.py` 454/454、`test_xmnpu_p2_gemm_ab.py` 250/250、
  `test_xmnpu_p2_gemm_ab_device.py` 66/66、`test_xmnpu_p2_gemm_static.py`
  1145/1145、`test_xmnpu_p2_gemm_static_device.py` 74/74、
  `test_xmnpu_guard_gemm_v5_registry.py` 7/7；
  `xmnpu_p2_gemm_ab_device.py --check` 为 AB0 GATE PASS，
  `xmnpu_p2_gemm_static_device.py --check --variant s1i` 为 LOCAL CHECK
  PASS；`xmnpu_p2_gemm_ab1.py --check` 为作者自检 OK（无 adb）。
- 风险/窗口：T=9 的 4B uniform offset 在 **A 窗口** + 2 描述符/4 参数 +
  8 行 C box 是 device-only 新组合；24 d60 变体和 2 d4c/06 在 AB1a 自身
  组合上未实测。**目前没有 AB1a 专用 device runner**（AB0 runner 只认
  AB0），需另建只读单窗 runner；窗口前重跑 guard strict 与 gate `--check`
  （不能 skip-guard），单次、持锁、timeout 30、健康/清理、不重试、不切
  变体，失败即冻结 AB1a ELF/plan 与证据；只比较 `out[0:16384]` 全 8 行，
  不得沿用 AB0/S1d 的 6144/2048 截断。`validate_template_policy_elf`
  仍仅走既有 TileIR 分支；AB1a 由精确 SHA 映射、模板契约和 plan 硬门守门。
- 真机回填（2026-12-24 06:29:10，lead）：批准的单窗 PASS，
  evidence `artifacts/xmnpu/p2gemm_static/evidence_ab1a_20261224_062910/`；
  `out[0:16384]` sha `086e88862911a91bb6650878faecc4250eec0807a54f0139bebe98ab0a9f8c9f`
  == expected，attempt=1、无重试、runner rc=0（0.104 s）、health 前后/boot_id/cleanup 正常；
  AB1a 组合（T=9 A 窗口 4B uniform、2 描述符/4 参数、8×a20/bin/xp8 行等）已实测成立，
  未新增 waiver/冻结条目；详见 `notes/xmnpu-guard-review-gemm-ab1a.md` §9、
  `notes/xmnpu-p2-gemm-ab1.md` §10。

## 9.64 P-G1-AB1b（M=8,K=7,N=512，576 词）独立审查与登记（2026-12-24，kc-guard3）

- 任务：Team task-7（tree `tree-324faf09e84f7871`）；离线审查，未触 adb/设备/runner/远端，未 commit。
  产物 `artifacts/xmnpu/p2gemm_static/ab1b/`：ELF `6ee0522e…`（6256 B，576 词）、
  plan `32f90eb3…`（520 B）、input `3a373d15…`、expected `2d33285c…`（16384 B）、
  meta `7cfb50f1…`、SHA256SUMS `042d7618…`；`sha256sum -c` 5/5 OK。
- 逐词：`0..34` stock 前缀（word8 `d44` 前向）+ `35..44` init + `45..532` 8×61 行组
  + `533..535` sync7/sync3/marker + `536..539` stock cleanup（word539 `d44` 前向）
  + `540..563` C_SETUP + `564` EXIT + `565..575` NOP。每行 7 次
  `a00 T=4/B + a00 T=9/A(0x3800+4*(8k+m)) + sync4 low=0 + MUL + ADD`，再
  `a20 T=8 + sync4 low=0x7000`；8 行 C 全写。独立重建 576 词与 ELF 逐词相等；
  无 count read、无 `d02/13`、无回边、无 `d4c/02`、无 `d54`、无 `d00/06`、无 B descriptor；
  C/A buffer 各 16384，box 512×8，4 参数（2 TMA + 2×u32:0），plan 3 行非注释。
- 独立 NumPy（`acc=+0.0`，每乘/每加各一次 f32 舍入，无 FMA）重算 8×512，
  `expected.bin` 逐字节相等，max_abs=0，全部 8 行 16384 B 比较；无未定义输出行。
  input 为 seed 20261229 的 8×512 预打包 A（rows0..6=B[k,:]，row7 A k-major）。
- 登记前 strict/no-waiver ELF/plan 均 errors=74（2×`ISA_CTRL_UNVERIFIED` d4c/06 在
  34/535 + 72×`ISA_SYNC_UNVERIFIED`），policy-only；无新形式。72 个 d60 为
  `(0,0,0,3)×2`、`(1,0,0,4)×56`、`(1,0,0,7)×2`、`(1,0,0x7000,4)×8`、
  `(2,0,0,1)×2`、`(2,0,0,3)×2`；与 `SYNC_VARIANT_TABLE` 已知未验证集合一致，
  `VERIFIED_SYNC` 未改、未新增 waiver。登记后 ELF strict PASS（waived=74），
  plan PASS（waived=74）；`--no-waiver` 两者仍 FAIL 74。
- 登记：`REVIEWED_P1_ELF_SHA256`（`tools/xmnpu_guard.py:836`，注释 `:829-835`）、
  `BASELINE_PLAN_SHA256`（`:1466`）；模板 `gemm_probe_ab1b_f32`（`:4407-4429`）
  与精确 SHA 映射（`:4507-4508`）；词表/checker（`:7444-7693`，`_ab1b_expected_words`
  `:7470`、`_tp_check_gemm_ab1b` `:7526`、分发 `:8674`）；plan 硬门
  `_ab1b_plan_node_check` `:10563`、hook `:11516`；
  `PLAN_GEMM_AB1B_ARGS/TMA/U32/BUFFER/LAUNCH/SHA` 加入 `NONWAIVABLE_CODES`
  `:1686-1692`。未改冻结表/旧 SHA/旧 policy/旧 plan，未加 DEVICE_FAILED。
- 新测试 `TestGemmStaticAb1bPolicy`（`tools/test_xmnpu_guard.py:7190-7396`，4 用例）：
  登记状态、词表负例（word8/37/52/a20/marker/cleanup/EXIT/count read/截断/ABI）、
  旧变体不可复用、plan 负例（SHA/args/TMA/u32/u64/buffer/launch/shared）；均 FAIL
  对应 hard/policy 检查。
- 回归（2026-12-24）：guard 200/200（新增 4）、preflight 65/65、AB1b 342/342、
  AB1a 454/454、AB0 250/250、S1 静态 1145/1145、AB0 device 66/66、
  `test_xmnpu_p2_gemm_static_device.py` 74/74、`test_xmnpu_p2_gemm_ab1_run.py` 8 tests、
  `test_xmnpu_p2_gemm_ab1b_run.py` 9 tests、registry 7/7；`xmnpu_p2_gemm_ab1b.py --check` OK；`xmnpu_p2_gemm_ab1b_run.py --check`
  为 `AB1b RUN PRECHECK: PASS`（未触 adb，无 `--skip-guard`）。注：
  `tools/test_xmnpu_p2_gemm_ab1_device.py` 不存在，实际为 `*_ab1_run.py`。
- 风险/窗口：AB1b 未真机运行；8 行 × 7×(T=9 A 4B uniform + 低 0 sync4) 与
  row7 A `0x3800+4*(8k+m)`/K=7 顺序累加是新组合，属 device-only 风险。
  只建议 lead 另批**单一** AB1b 窗口：`xmnpu_p2_gemm_ab1b_run.py --check` 必须
  guard strict PASS（不能 skip-guard），pin 六文件 SHA；单次、持锁、timeout 30、
  health/清理/boot_id、失败即冻结、不重试/不切变体；比较 `out[0:16384]` 全 8 行。
  `validate_template_policy_elf` 仍仅既有 TileIR 分支；AB1b 由精确 SHA/模板/plan
  硬门守门。详见 `notes/xmnpu-guard-review-gemm-ab1b.md`。
- **真机单窗补记（2026-12-24 07:13:24，lead）**：专用 runner
  `tools/xmnpu_p2_gemm_ab1b_run.py` 单次窗口 PASS（evidence
  `artifacts/xmnpu/p2gemm_static/evidence_ab1b_20261224_071324/`；out 16384 B sha
  `2d33285c…` == expected、全 8 行；attempts=1/retry=false；health/boot_id `26dedf3e…`/
  cleanup 正常）。本次未改 guard 条目/waiver 表/`VERIFIED_SYNC`；strict 仍
  waived=74、`--no-waiver` 仍 FAIL 74；旧冻结表（含 S1f）与 loop8 fail-closed 不变。

## 9.65 P-G1-AB2a（3 描述符 DemoAdd，M=8,K=1,N=512，128 词）独立审查与登记（2026-12-24，kc-guard3）

- 任务：Team task-9（tree `tree-46a7761be61f0a5c`）；离线审查，未触
  adb/设备/runner/远端，未 commit。产物 `artifacts/xmnpu/p2gemm_static/ab2/`：
  ELF `7cca64e1…`（2672 B，128 词）、plan `ac50c5c5…`（757 B）、
  input `3efc6fd9…`（32768 B）、expected `e751b161…`（16384 B，8 行全比较）、
  meta `ca6769d2…`（30030 B）、SHA256SUMS `a91c8cf1…`；`sha256sum -c` 5/5 OK。
- 逐词：`0..54` stock DemoAdd 3 描述符前缀原样（word8 是 load-config，
  `0x60209f2000002101`，不是 d44；d44 在 12/75，均前向；markers 54/71）+
  `55..70` 16 词 A 窗口 body（v9=0、`a00 T=9 reg3` @58 读 A[m,0] 4B uniform、
  `a00 T=2 reg2` @61 读 B、sync4 low=0、v1=0、MUL/ADD、`a20 T=0 reg1` @68、
  sync7/sync3 @69/70）+ `71..114` stock suffix（+3：marker 71、cleanup
  72..75、d44@75、C_SETUP 76..98、EXIT 100）+ `115..127` 13 个新增 NOP
  （stock 尾部 NOP 移位后为 101..114）。无 count read/update、无 `d02/13`、
  无回边/循环、无 `d4c/02`、无 `d54`、无 `d00/06`、无 B descriptor、无 T=4/T=5。
- Lead 决策（记录）：字面 word8 d44 是 stock unary 2 描述符前缀约束，不适用
  本 3 描述符前缀；接受保留 DemoAdd 已验证前缀，但 guard 必须锁 d44@12/75、
  DemoAdd prefix/suffix 切片、3 描述符 ABI/slots，并继续禁 d02/13、d4c/02、
  回边/计数循环；**不得把字面 word8 d44 作门**。本登记以 128 词精确比较
  + 位置/opcode/ABI 检查实现，不检查“word8 是否 d44”。
- 独立 NumPy：从 input 解包 A/B；A 行首为 `[1.0,-0.5,0.0,-0.0,2.0,1e-20,
  -1.5,3.25]`，其余 511 lanes 为 +0；B 8 行复制 B[0,:]（seed 20261230，
  lane0..4=-0,2,1e-10,-1e-10,1e-20，lane511=1e20）；`acc=+0.0`，
  `prod=rn(A[m,0]*B[m,i])`，`C=rn(acc+prod)`，MUL→ADD 顺序无 FMA。
  expected 16384 B 逐字节相等，max_abs=0，8 行有限；`compare.rows=[0..7]`、
  `undefined_rows=[]`。A rows2/3 为 ±0，输出均 +0（按位 7 种行值），不是
  未定义输出。
- 11 errors 审计（登记前 strict/no-waiver 均 errors=11，warnings=0，infos=1；
  n_errors=2）：2×`ISA_CTRL_UNVERIFIED` d4c/06 @54,71（stock markers）+
  9×`ISA_SYNC_UNVERIFIED` d60 @19,39,51,52,53,62,69,70,82。9 个 d60 的
  `(b4,b5l)`（reg=0 low=0）为 (2,1)×3 (19,39,82)、(0,3)×1 (51)、
  (2,3)×2 (52,70)、(1,7)×2 (53,69)、(1,4)×1 (62)，全部在
  `SYNC_VARIANT_TABLE`、均非 `VERIFIED_SYNC` 的 (1,1)；无新形式。
  未改 `VERIFIED_SYNC`、未加全局 waiver、未改旧冻结表/旧 SHA；登记精确
  SHA 后 strict PASS（waived=11），`--no-waiver` 仍 FAIL 11。
- 登记：`REVIEWED_P1_ELF_SHA256`（`tools/xmnpu_guard.py:846`，注释
  `:839-846`）、`BASELINE_PLAN_SHA256`（`:1481`）；模板
  `gemm_probe_ab2a_3desc_f32`（`TEMPLATE_CONTRACTS` `:4456-4472`；
  `TEMPLATE_ELF_CONTRACTS` 精确映射 `:4554-4555`）；AB2a 常量/expected
  words `:7654-7727`、checker `_tp_check_gemm_ab2a` `:7729-7811`、分发
  `:8885`；plan 硬门 `_ab2a_plan_node_check` `:10892-11045`、hook
  `:11904`。plan 硬门检查 6 args（3 TMA gid0/1/2 + 3×u32:0）、
  TMA box 512×1 / tensor rows 8、subbuf a/b（32768 父 buffer、各 16384）、
  c 16384、block 512/dispatch 8/grid1/traversal0/shared0x20000、精确
  5 行 layout、node n0 无 deps、ELF token。
- `NONWAIVABLE_CODES` 新增 `PLAN_GEMM_AB2A_ARGS/TMA/U32/BUFFER/LAUNCH/SHA/LAYOUT`
  （`:1708-1718`）。未加入 `DEVICE_FAILED_*`；旧 plan 冻结表未动。
- 新测试 `TestGemmStaticAb2aPolicy`（`tools/test_xmnpu_guard.py:7401-7634`，
  4 用例）：登记/模板状态、128 词负例（word8/d44/markers/body/T9/T2/a20/
  exit/count/d4c02/截断/ABI/kernel）、旧变体不可复用、plan 负例
  （SHA/args/TMA gid/box/u32/u64/buffer/subbuf offset/额外 buf/node id/
  launch/shared）。
- 回归：guard **204/204**（新增 4）、preflight **65/65**、AB2a **269/269**、
  AB1a **454/454**、AB1b **342/342**、AB0 **250/250**、S1 静态
  **1145/1145**、registry **7/7**、static device **74/74**、AB0 device
  **66/66**、AB1 run **8/8**、AB1b run **9/9**、AB2 run **9/9**。
  `xmnpu_p2_gemm_ab2.py --check` 与 `xmnpu_p2_gemm_ab2_run.py --check`
  均 PASS（不 skip guard；后者无 adb）。`--no-waiver` ELF/plan 均 FAIL 11。
- 风险/窗口：AB2a 未真机运行。T=9 4B uniform 在 A 窗口 + 3 描述符
  DemoAdd setup + box1/dispatch=8 + 8 行 C + subbuf 输入绑定是
  device-only 新组合；B 8 行复制会掩盖 B 行映射错误；A rows2/3 的 ±0
  输出均 +0。只建议 lead 另批**单一** AB2a 窗口：`xmnpu_p2_gemm_ab2_run.py
  --check` 必须 guard strict PASS（不能 skip-guard），pin 六文件 SHA；
  单次、持锁、timeout 30、先健康检查（boot_id/uptime/root）与结束清理；
  比较 `out[0:16384]` 全 8 行；失败即冻结 AB2a ELF/plan/证据，不重试、
  不切变体。full AB2（B box8、3 描述符 8 行 C_SETUP、K=8 累加）仍未实现，
  本窗口不作为 full AB2 证明。见 `notes/xmnpu-guard-review-gemm-ab2.md`。
- **真机单窗补记（2026-12-24 08:27:28，lead）**：专用 runner
  `tools/xmnpu_p2_gemm_ab2_run.py`（测试 9/9，`--check` 为 PASS waived=11 /
  `AB2a RUN PRECHECK: PASS`）唯一单窗 PASS；evidence
  `artifacts/xmnpu/p2gemm_static/evidence_ab2a_20261224_082728/`；out 16,384 B
  `out[0:16384]` sha `e751b161…` == expected（全 8 行逐字节，无 undefined_rows）；
  attempts=1/retry=false/variant_switch=false、runner adb_rc=0/rc=0（0.125 s）、
  plan nodes=1 edges=0 args=6 dispatch=8；health before/after ok、boot_id
  `26dedf3e…` 未变、uid=0、cleanup rc=0、无 FROZEN。本次未改 guard 条目/waiver
  表/`VERIFIED_SYNC`；strict 仍 waived=11、`--no-waiver` 仍 FAIL 11；旧冻结表
  （含 S1f）与 loop8 fail-closed 不变。AB2a 仅证明 3 描述符 ABI/slots、3 TMA +
  3 u32、B box1+dispatch8 行选择、T=9 A 窗口 4B 标量与 subbuf 绑定、8 行 C
  16,384 B 写回；B 8 行复制会掩盖 B 行映射错误，A rows2/3 ±0 输出均 +0；
  B box8、3 描述符 8 行 C_SETUP、K=8 累加未验证，不作为 full AB2/Gate M2 证明。

## 9.66 P2 E1 纯 VMEM 计数探针审查、登记与真机三档 PASS（2026-12-24，kc-guard3 审查 / lead 收尾）

- 任务：Team task-14（tree `tree-e567ae9465fb4ded`）；E1 产物
  `artifacts/xmnpu/p2e1/`：ELF `4d94ea9a…`（1560 B，32 词、仅 61 B 等长改名，
  text sha `902a0ee8…` 与 stock copyKernel 32 词逐词相同）、3 个精确 plan
  （count0 `43c4f2c7…`、count1 `d2fd47cb…`、count2 `062df55f…`，各 232 B）、
  8B input/expected 与 index；未改 ELF text/plan 格式。
- 控制结构仅 stock copyKernel 既有 `d44/02` 早退 + `d02/13` count 读/更新 +
  `d4c/02` 回边；count 为 u64@slot4，仅 count∈{0,1,2}；**不是新 ISA/TMA**，
  不能外推为无控制流或 TMA 计数循环。
- 登记：`TEMPLATE_ELF_CONTRACTS[4d94ea9a…]="counted_loop_v1"`（`tools/xmnpu_guard.py:4567`）；
  3 个精确 plan SHA + ELF/text/ABI/INFO/ARG/words 常量（`:7127-7143`）；
  `PLAN_E1_VMEM_SHA`（解析前 marker 非白名单或节点引用 E1 ELF 但 plan 非白名单）
  与 `PLAN_E1_VMEM_ELF_SHA`（白名单 plan 引用非 E1 ELF）加入
  `NONWAIVABLE_CODES`（`:1723-1724`）。未加入 REVIEWED/BASELINE/冻结表；
  未动 `VERIFIED_SYNC` 与旧 waiver。
- 独立审查（kc-guard3）：负例全拒（count9、cap4、100B 截断、3 arg 错序、TMA 注入、
  u32×2、删除注释、同 basename 改 ELF word）；32 个 word XOR1/ABI/INFO/ARG/
  kernel 名/长度突变均拒。strict：ELF `errors=0 warnings=0 infos=1`，template
  `errors=0`，3 plan `errors=0`；`--no-waiver` 同样 0（无新 waiver）。文件 shas：
  guard `e6b83cc4…`、guard 测试 `a9f88f81…`、审查笔记 `ca36d3e0…`（登记时；
  终版回填后 `e8a89a59…`，见 `notes/xmnpu-p2-e1-vmem-loop.md` §8）。
  测试：guard **209/209**（新增 `TestE1VmemLoopPolicy` 5 用例）、preflight
  **65/65**、E1 静态 **271/271**、E1 runner **17/17**。
- lead 独立复核：哈希一致，3 档 `--check` 全 PASS，E1 template/plans strict
  PASS；随后三次**独立**真机单窗（count0→1→2，持锁、timeout 30、每次一次、
  完整 8B 比较、失败即冻结不重试）全部 PASS：
  - count0：`artifacts/xmnpu/p2e1_device/evidence_e1_count0_20261224_103138/`，
    out sha `e0b5711a…` == expected（8B `5555…`，canary 保持）；
  - count1：`.../evidence_e1_count1_20261224_103157/`，out sha `f47c4f46…`
    == expected（`0155…`）；
  - count2：`.../evidence_e1_count2_20261224_103206/`，out sha `b0630829…`
    == expected（`0123 55…`）；
  - 三档 attempts=1、retry=false、adb_rc/rc=0/0、runner 0.103/0.119/0.106 s、
    health before/after ok、boot_id `26dedf3e…` 未变、cleanup rc=0、无 FROZEN。
- 边界：仅证明 pinned ELF 纯 VMEM count 0/1/2 的早退/canary/完整 8B 输出
  与改名后加载；不证明 count>2、TMA/f00/f10/setup、loop8 或 TMA 计数循环、
  通用 M/K GEMM/Gate M2。AB2b blocker（`notes/xmnpu-p2-gemm-ab2b.md`）维持；
  S1g 边界与 E0 冻结表不变。证据/边界见 `notes/xmnpu-p2-e1-vmem-loop.md` §8
  与 `notes/xmnpu-guard-review-e1-vmem-loop.md` §9。

## 9.67 P1 Gather K>64 单窗 runner/plan 独立核查与真机 PASS（2026-12-24，kc-guard3 审查 / lead 收尾）

- **范围**：独立核查 `k70_f16_rank4_1x1x1_outer_inner1` 单 case runner/plan（不是新增
  ISA/ELF/guard 规则登记）。只读复核，未改文件、未触 adb/设备、未提交：
  `tools/xmnpu_p1_gather_k64_device.py` 720 行 sha `2d41bdad…4994`；
  `tools/test_xmnpu_p1_gather_k64_device.py` 376 行 sha `4d0441a0…1a4`；artifacts 8
  文件冻结（plan `8a4afa6f…`、expected 140 B `289cbc11…`、stock ELF
  `elf30_gatherFloat.elf` `9f607f81…`、`demo_add_f16_copy.elf` `0721c025…`）。
- **结论**：复核 PASS，无阻断项，准予唯一 lead 授权单窗。plan 为 4 节点/3 边：
  2 个既有 stock `gatherHalfTmaSt`（K=64、6）+ 2 个 DemoAdd copy2d，Y 4096 B
  （前 140 B expected、尾 3956 B 零）；`attempts=1`、无 retry/备选、失败 FROZEN、
  cleanup in finally、`flock -x` + `timeout 30`、3 输入、boot_id/root/uptime 动态
  检查、`--run` 必须 `--confirm-window` 且先跑 host preflight。
- **guard 证据**：`--check` PASS
  `strict=True errors=0 warnings=0 infos=0 waived=163`；163 个 waiver 全为既有
  baseline（32×`d54/02`、10×`d4c/06`、121×`d60`）；两 ELF 均在
  `BASELINE_ELF_SHA256`；`--no-waiver` 仍 FAIL errors=163；无 guard diff、无新
  waiver；host test 25/25 PASS（0.952 s，kc-guard3 独立复跑）。
- **非阻断发现**：状态锁只包 NPU 执行；无全局历史 FROZEN 拒绝；未硬断言
  `waived=163`；远端 runner 依赖需窗口前确认；K=70 split 组合无既往真机证据。
  已由 lead 窗口前确认无并发任务、无历史证据、远端既有 v5safe runner
  sha `ae37d85af7f25167…`（171072 B）与 `.devlock` 就位。
- **唯一真机单窗（lead，12:22:12）**：PASS；evidence
  `artifacts/xmnpu/p1_gather_k64/evidence_gather_k64_20261224_122212/`；
  attempts=1/retry=false，adb/runner rc=0/0（0.104 s），out 4096 B 前 140 B ==
  expected sha `289cbc11…`、尾 3956 B 零（full sha `1bfb668b…`；result 的
  `out_sha256` 是前缀哈希），health/boot_id `26dedf3e…` 一致，cleanup ok、无 FROZEN。
- **边界**：只证明该单 case；不证明其他 K>64 shape/i8、运行时 Gather/Scatter、
  通用 GEMM/TMA 计数循环/loop8/Gate M2；K>65535/非末轴 rank>5 限制、S1f 冻结、
  S1e NOT RUN、AB2b blocker 不变。细节见
  `notes/xmnpu-guard-review-gather-k64.md` §0–§6。
