# P-G1 `gemm_probe_f32` 独立守卫审计（task-105 item3）

- 审计/登记：kc-guard2（task-105 item3）；探针作者：kc-elem（task-103）；日期：2026-12-22（离线，**未触设备**）。
- 写范围：`tools/xmnpu_guard.py`、`tools/test_xmnpu_guard.py`、`tools/test_xmnpu_preflight.py`、
  `notes/xmnpu-guard.md`、`notes/xmnpu-toolchain-status.md`、本 note。未改 kc-elem/kc-asm 文件；未 git 提交。
- **2026-12-23 08:14 UPDATE：真机 count=1 单次窗口 FAIL（runner rc=8，无输出；device healthy），
  同日 08:24 已 fail-closed 冻结 ELF + 全部三个 plan 并移出登记，见 §9。** 下列 §1–§7 是 2026-12-22
  离线审计/登记的历史记录（当时的 device NOT RUN 状态与放行建议已被真机结果取代）。
- 历史结论（2026-12-22）：离线结构/来源/精确 SHA 绑定已登记，fail-closed；device NOT RUN。

## 1. 对象与精确 SHA256（`artifacts/xmnpu/p2gemm/`）

| 角色 | 文件 | sha256 | 说明 |
|---|---|---|---|
| 探针 ELF | `probe_ProbeGemmOuterF32_9b1b771b76.elf` | `9b1b771b765ea42900939fb2643bb5b137de45b1f75827343ae8946af7f35e66` | 2560 B；text 768 B/96 words（86 逻辑 + 10 NOP pad）；kernel `ProbeGemmOuterF32` |
| plan K=1 | `gemm_probe_count1.xkg` | `463ccf1e0cc8551f903a34517395b21604acb68c717266bd8bc5fd49af63957e` | `arg=u64:1` |
| plan K=2 | `gemm_probe_count2.xkg` | `7749646ab110916ba49db4c3dc8deb1a53119e464022c2dfb048bd1e26ca6bb0` | `arg=u64:2` |
| plan K=3 | `gemm_probe_count3.xkg` | `29fbb9aea52ea4c7ec17b4898907000740a6091f7821e5c20e116c3a2ea5f51a` | `arg=u64:3` |
| input | `gemm_probe.input.bin` | `ff2f8304bf966831b1330f5fa030d98edcae5bc7eb22aa183b6dd3f6a00d2a5d` | 8192 B（A 4×512 f32） |
| expected K=1 | `gemm_probe_count1.expected.bin` | `ecf96604…1456` | 2048 B（C 512 f32） |
| expected K=2 | `gemm_probe_count2.expected.bin` | `65a30833…a281` | 2048 B |
| expected K=3 | `gemm_probe_count3.expected.bin` | `4aee5fde…6e3` | 2048 B |

对照 stock：`artifacts/xmnpu/p2tmaloop_v3/control_unaryABSFloat.elf`
`9c2db8678723ce56385a8a8cdefd8475262022b8f275e7bc0b32291dfdec549a` /
`pl2a_control_unary.xkg` `701174712cf14a4d2d3b364f2e801d51677a47e1b505722403c2c63db2806fab`（control PASS）。

## 2. 来源/重建独立复核（kc-guard2，2026-12-22 22:51–22:53）

- `tools/xmnpu_p2_gemm_probe.py::build_elf()` 重放逐字节 == ELF（sha 9b1b771b…，2560 B）。
- `gen_plan(elf_name, k)` 对 k=1/2/3 逐字节 == 三个 plan（argv 中 ELF 文件名固定
  `probe_ProbeGemmOuterF32_9b1b771b76.elf`）。
- metadata：ABI `1c0a00012026000018000000`、info `000000000000000007000000`、arg
  `000302030403`（与 stock unaryABSFloat / v3a 相同）。
- `tools/test_xmnpu_p2_gemm_probe.py`：**119/119 PASS**；`tools/xmnpu_p2_gemm_probe_device.py --check`
  输出 `LOCAL PREFLIGHT PASS (sha/structure/sim/plan/guard strict/preflight)`（dry-run，未触设备）。
- 与 stock/v3a 逐字比对：words 0..7 == stock unary prefix；9..33 == `TMA_LOOP_V3A_A_SETUP`；
  61..84 == `TMA_LOOP_V3A_C_SETUP`；prefix/A/C 与 stock unary（0..33、106..129）对应段逐字一致。
  `f10` 仅在 C_SETUP（idx82），`f00` 仅在 A_SETUP（idx29）。

## 3. ELF 96 words 逐字结构（guard 检查器仅接受该精确结构）

| idx | 字/内容 |
|---|---|
| 0..7 | stock `unaryABSFloat` prologue（不写 s10） |
| 8 | `0xD02FAF1300006004`（`d02/13` 从 slot4 `[0x6004]` 读 u64 count 低字） |
| 9..33 | stock unary A_SETUP（`c00/50` slot0 low=0x800 + `c00/20` low=0x20800；A slot0/C slot2，窗口 0x0/0x10000；含 `f00@29`） |
| 34 | `0xD4C00F0600000000`（`d4c/06` 分段 marker，非分支/不退出，kc-asm 语义确认 §9.26/§9.36） |
| 35..44 | 固定 init 10 words（ramp/常量偏移，无 TMA/sync/分支/marker） |
| 45 | `0xA000200004104000`（`a00` T=4 low=0x04104000 reg=2） |
| 46 | `0xA000300004105000`（`a00` T=5 low=0x04105000 reg=3） |
| 47 | `0xD600040100007000`（`d60/01` b4=1 b5l=4 low=0x7000；无 low=0 形态） |
| 48 | `0x60202F0000003102`（f32 MUL v2=v2*v3） |
| 49 | `0x60201F0100002101`（f32 ADD v1=v1+v2；非 FMA，两次舍入） |
| 50 | `0x60204F1400006104`（`602/14` v4+=v6，+2048 B） |
| 51 | `0x60205F1400007105`（`602/14` v5+=v6） |
| 52/53 | s12=s13=7 |
| 54 | `0xD02FAF130000C004`（`d02/13` 0xC004） |
| 55 | `0xD4CFAF02000FFFF6`（`d4c/02` 回跳 45，offset -10） |
| 56 | `0xA200100004108000`（`a20` T=8 low=0x04108000 reg=1；循环外一次 store） |
| 57 | `0xD600040100007000`（d60 b4=1 b5l=4 low=0x7000） |
| 58 | `0xD600070100000000`（SYNC7） |
| 59 | `0xD600030200000000`（SYNC3） |
| 60 | `0xD4C00F0600000000`（d4c/06 marker） |
| 61..84 | stock unary C_SETUP（含 `f10@82`；s10 未被写） |
| 85 | EXIT（`TEMPLATE_EXIT_WORD`） |
| 86..95 | 全 NOP padding |

判定基于上述**精确 SHA** + 全字结构：任何单字改动（TMA 描述符 slot/gid、T/A/C 几何、count word、
ramp、sync 形态/位置、a00/a20 数量与 reg/T、ALU op、s12/s13、backedge 目标/offset、marker、SYNC7/SYNC3、
C_SETUP、EXIT、NOP pad）、metadata/kernel 名修改、截断/附加字均 fail-closed；`f00` 不在 A_SETUP、
`f10` 不在 C_SETUP、loop/post 出现额外 TMA/sync/marker、`d44`/`d54`/`d02/06` 一律拒绝。

## 4. plan 契约与精确 SHA 绑定（fail-closed）

- 单 node：kernel `ProbeGemmOuterF32` + 上述 ELF 文件名；2 buffers：`inp 8192 zero`、`out 2048 zero`；
  3 args 依序：
  - `arg=tma:inp:3:0:512,4,1:512,4,1,1:512,4,1,1`（gid0 fmt3，A 4 行）
  - `arg=tma:out:3:1:512,1,1:512,1,1,1:512,1,1,1`（gid1 fmt3，C 1 行）
  - `arg=u64:K`
  `block=512 dispatch=1 traversal=0 shared=0x20000`；K∈{1,2,3}。
- 三个 plan 文本仅 `arg=u64:K` 不同（含空白/换行/ELF 名固定），改 count1 plan 的 K 为 2 即逐字节等于
  count2 plan，因此 **ELF sha ↔ plan sha ↔ K** 构成 1:1 精确绑定；任何旁路字节改动即 SHA 不匹配。
- guard 新增：`PLAN_GEMM_PROBE_{ARGS,TMA,COUNT,BUFFER,LAUNCH,SHA}` 进 `NONWAIVABLE_CODES`；
  `_gemm_probe_plan_node_check(nd, parsed, bufs, report, expected_count=...)` 在 ELF SHA == 登记 SHA 时
  由 `validate_plan` hook 调用；`expected_count` 来自 `GEMM_PROBE_PLAN_COUNT_BY_SHA256[plan_sha]`。
  未 pin 的合成 plan 仅报 `PLAN_GEMM_PROBE_SHA`（不因 waiver/template_policy 放行）；几何/参数错误
  不可 waiver。已核对既有 15 模型与冻结 plan SHA 不变。

## 5. guard 登记与测试（2026-12-22 历史；2026-12-23 08:24 冻结后改动见 §9）

- `tools/xmnpu_guard.py`：新增 `GEMM_PROBE_*` 常量与 `_gemm_probe_check_kernel` /
  `_gemm_probe_check_elf_raws`；`_validate_elf_with_template_policy` 仅对登记 ELF SHA 自动运行检查器，
  静态结构通过后只把 `ISA_SYNC_UNVERIFIED`/`ISA_CTRL_UNVERIFIED` policy findings 降级为 waived WARN
  （`GEMM_PROBE_WAIVER_REASON`）；未登记/被改的 `ProbeGemmOuterF32` 报 hard `TEMPLATE_SHA_UNKNOWN`
  且不 waiver；`validate_template_policy_elf` / `_tp_run_contract` / `validate_template_elf` 增加
  `gemm_probe_f32` 显式合同分支并核对精确 ELF SHA；`REVIEWED_P1_ELF_SHA256`、
  `TEMPLATE_ELF_CONTRACTS`、`TEMPLATE_CONTRACTS["gemm_probe_f32"]` 登记（status `device NOT RUN`，
  注明与 v3a 共享组件）；CLI help 列出 `gemm_probe_f32`；退役合同名仍在 argparse 被拒。
- 测试（2026-12-22 22:35–22:50）：
  - `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → **184/184 PASS**
    （含 `TestGemmProbePolicy` 7 项；正例全模式、30+ 结构与 tamper 负例、plan 正/负例与精确 SHA、
    ELF/plan 篡改与错误合同、CLI/preflight 模式）。
  - `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` → **65/65 PASS**
    （含 `TestGemmProbePolicy` 5 项）。
  - `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**（37.4 s，`FAILS: []`）。
- 未触设备；未改 kc-elem/kc-asm 文件；未 git 提交。

## 6. 残余风险与 v3a 共享组件（重点）

- v3a 候选（`7d922e373c318bdf05399d9911188f26605c76cfd63dd5acd846740b8e7b14ff` /
  plan `1355c70ce0bf8815dab7cd6f1e6f3d9bfa72efc6c5fd87bd933a1a1b0ba4f3ad`）已于 2026-12-22 21:50
  单次真机 **FAIL**：rc=8，`LaunchGraphAsync=0` 后 `StreamSync=14`/`DeviceSync=14`（12.070 ms），
  无候选输出，设备健康（boot_id `26dedf3e…` 不变，uid=0）；control stock unary PASS（1.018 ms）。
  v3a 已冻结（§9.44），其“s10 未写”根因假设未证实。v2a 同样 FAIL（c 全零）→ **计数循环、
  TMA 自动推进/排空、同步语义在真机上从未验证成功**。
- 本 gemm 探针与 v3a 共享：stock unary prefix 0..7、count word 8、A_SETUP 9..33、`d4c/06` markers
  34/60、计数循环（`d02/13` 0xC004 + `d4c/02` 回边）、循环后 SYNC7+SYNC3、stock C_SETUP + `f10`
  写回、EXIT/stock suffix。v3a 中这些组件未获真机 PASS。
- gemm 独有/新增风险：loop 内两次 `a00`（T=4 reg=2 / T=5 reg=3）+ 单次 wait、f32 MUL+ADD
  （两次舍入，非 FMA）、两次 int add 推进偏移（v4/v5 变量偏移被 v6 常量读）、post 单次 `a20`
  （T=8 reg=1）、固定 init 10 words、A/C 描述符窗口 0x0/0x10000 与 C 写回路径。均未在真机验证。
- `template_policy` waiver 仅表示离线结构 + 精确 SHA 已绑定的静态审查，**不是真机正确性证据**。

## 7. 真机窗口建议与待批准 SHA（未批准/未运行）

1. **最优先建议**：kc-elem 增加静态展开对照 ELF（无回边/无 `d02/13`+`d4c/02`，按 K 次静态
   `a00`/`a20` 偏移，独立新 ELF/plan SHA + guard 登记），先跑静态展开对照 + stock 对照，以区分
   “静态 TMA/ALU/窗口语义”与“计数循环/回边/自动推进”哪一层失败；当前不批准 gemm 循环探针首跑。
2. 若不等静态展开：**仅批准 count=1 单探针首窗口**（精确 ELF `9b1b771b…` + 仅
   `gemm_probe_count1.xkg` `463ccf1e…`）。要求：单次、`.devlock`、`timeout`、执行前后健康检查、
   boot_id `26dedf3e…` 不变、失败即停不重试、证据归档；count=2/3 等 count=1 PASS 后再另开窗口。
   不建议首窗口连跑 K=1→2→3（三 plan 仅 u64 count 不同，若 loop/同步层 FAIL 会重复触发同一失败）。
3. 任何 gemm 单次 FAIL：立即把该次实际 ELF/plan SHA 加入 `DEVICE_FAILED_ELF_SHA256`/
   `DEVICE_FAILED_PLAN_SHA256`（fail-closed、nonwaivable），移出 REVIEWED/TEMPLATE 登记，更新
   §9.45 与本 note 及测试；若未来 count=1 PASS，仍需新窗口验证 K=2/3 回边次数/排空，并保留
   v2a/v3a 失败对照。
4. 本审计**未批准**任何真机窗口；批准 SHA 列表若 lead 选择 count=1 先行：
   - ELF：`9b1b771b765ea42900939fb2643bb5b137de45b1f75827343ae8946af7f35e66`
   - plan（K=1）：`463ccf1e0cc8551f903a34517395b21604acb68c717266bd8bc5fd49af63957e`

## 8. 复现命令（离线）

```bash
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_probe.py
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_probe_device.py --check
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
```

## 9. 2026-12-23 08:14 真机 FAIL 与 08:24 冻结（UPDATE，覆盖 §1–§8 的放行状态）

- **执行范围**：lead 批准仅 **count=1** 单次窗口（2026-12-23 08:14:15 起，实际
  `artifacts/xmnpu/p2gemm/probe_ProbeGemmOuterF32_9b1b771b76.elf`
  sha `9b1b771b765ea42900939fb2643bb5b137de45b1f75827343ae8946af7f35e66` +
  `gemm_probe_count1.xkg` sha `463ccf1e0cc8551f903a34517395b21604acb68c717266bd8bc5fd49af63957e`）；
  在 `DEV_DIR /data/local/tmp/fsr4_npu/xmnpu/p2gemm`、`.devlock` flock、timeout 30 下由 lead 执行。
- **结果**：**FAIL** — runner `rc=8`；`midaModuleLoadData -> 0`、`midaGraphInstantiate -> 0 (0.257 ms)`、
  `LaunchGraphAsync=0 StreamSync=10 DeviceSync=10 (3806.604 ms)`、`graph-launch FAILED`、
  `graph run failed rc=8`；**无输出生成/未比对**；adb 封装 3.92 s。与 v3a（`StreamSync=14`、12.070 ms）
  同为 launch 后 sync 失败但错误码与耗时不同。
- **设备健康**：before/after boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 不变；uptime
  `447829.41 → 447833.72` 单调；`su -c id` 前后 `uid=0(root)`/`u:r:ksu:s0`；失败即停、未重试、
  count=2/3 未跑、无其它设备操作。
- **证据**（kc-elem 归档，`artifacts/xmnpu/p2gemm/evidence/`）：`result.json` sha
  `db1facb772b838b920479b564203cfdb997f0dbbcac06ace57f740bf7f34e1e5`（ok=false）、
  `count1_runner.txt` `04a2ceb3…`、`run_count1.sh` `06fca04b…`、`failure_summary.txt` `27c8f1a5…`、
  `check_pass_pre_window.log`（窗口前 `LOCAL PREFLIGHT PASS`）。真机记录详见
  `notes/xmnpu-p2-gemm-probe.md` §0/§8–§10 与 `notes/xmnpu-toolchain-status.md` §32。
- **冻结改动（kc-guard2，08:24–08:50，fail-closed、nonwaivable，未触设备）**：
  - `DEVICE_FAILED_ELF_SHA256[9b1b771b…5e66]`；`DEVICE_FAILED_PLAN_SHA256` 加入
    `463ccf1e…957e`（K=1，executed FAIL）、`7749646a…6bb0`（K=2，NOT executed）、
    `29fbb9ae…f51a`（K=3，NOT executed）——K=2/3 与 FAILED ELF 共用同一 86-word 逻辑体/
    计数循环骨架，按 lead 指令与 ELF 一并冻结；
  - 从 `REVIEWED_P1_ELF_SHA256`、`TEMPLATE_ELF_CONTRACTS`、`TEMPLATE_CONTRACTS` 移除
    `gemm_probe_f32`；`validate_template_policy_elf`/`_tp_run_contract`/`validate_template_elf`/
    `_validate_elf_with_template_policy` 删除 gemm 自动/显式分支，显式合同报
    `TEMPLATE_CONTRACT_UNKNOWN`，CLI `template --contract gemm_probe_f32` 为 argparse rc=2；
    `GEMM_PROBE_*` 与 checker、plan hook、`GEMM_PROBE_WAIVER_REASON` 仅保留 forensic 注释
    （plan hook 仅供合成 tamper 负例继续报 `PLAN_GEMM_PROBE_SHA`/几何错误；真实三 plan 在
    `validate_plan` 顶部即被 `PLAN_PL1_DEVICE_FAILED` 拦截）；control stock unary
    （`9c2db867…`/`70117471…`，control PASS）保持可用；
  - 行为实测：gemm ELF `validate_elf` 全部 waiver/template_policy 组合 FAIL errors=13
    （`ELF_DEVICE_FAIL_RECORDED` + ISA_SYNC×10 + ISA_CTRL×2），waived=0；三 real plan 全组合
    FAIL errors=15（`PLAN_PL1_DEVICE_FAILED`×2 + `ELF_DEVICE_FAIL_RECORDED` + ISA_SYNC/CTRL），
    waived=0；`PF.preflight` 所有 aw/tp 组合 FAIL、waived=0；
  - 测试改为 fail-closed：`tools/test_xmnpu_guard.py::TestGemmProbePolicy` 7 项
    （登记/冻结断言、ELF 全模式拒绝、forensic checker+负例字、plan 全模式拒绝与合成 SHA 拒绝、
    plan 负例、篡改/合同拒绝、CLI+preflight）与 `tools/test_xmnpu_preflight.py::TestGemmProbePolicy`
    5 项全部改为拒绝断言。
- **回归（2026-12-23 08:48–08:50）**：`tools/mlvenv/bin/python tools/test_xmnpu_guard.py`
  → **184/184 PASS**；`tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` → **65/65 PASS**；
  `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**（38.7 s，`FAILS: []`）；
  15 模型/既有冻结 plan SHA 未变；docs 同步 `notes/xmnpu-guard.md §9.45` 与
  `notes/xmnpu-toolchain-status.md §33`。
- **风险结论**：v3a（2026-12-22 21:50，rc=8/StreamSync=14/12.070 ms）与 gemm count=1
  （2026-12-23 08:14，rc=8/StreamSync=10/3806.604 ms）连续在计数循环写回探针上 FAIL，错误码/耗时
  不同；**共享的计数循环、`d02/13`+`d4c/02` 回边、TMA 自动推进/排空与同步语义仍无任何真机 PASS
  证据**；本 gemm 独有的 init 35..44、两次 `a00`(T=4/T=5)+单次 wait、f32 MUL/ADD、两次 int add、
  post 单次 `a20`(T=8) 等也未获验证。本 note 的旧建议（§7）仅作历史；任何新探针须使用新 ELF/plan
  SHA、重新走 guard 登记与测试，并等 lead 新窗口批准；未获批绝不运行。
