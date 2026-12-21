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
