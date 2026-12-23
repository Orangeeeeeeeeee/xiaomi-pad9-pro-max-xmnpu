# P-L2a v3a 独立 guard 审计（task-105 item2）

日期：2026-12-22（离线审计 21:36–21:41；**21:50 单次真机 FAIL**；21:55 冻结）
审计：kc-guard2；产物：kc-asm task-102；写范围：`tools/xmnpu_guard.py`、
`tools/test_xmnpu_guard.py`、`tools/test_xmnpu_preflight.py`、`notes/xmnpu-guard.md`、本文件。

## 1. 审计对象与精确 SHA256

| 角色 | 文件 | sha256 | 备注 |
|---|---|---|---|
| 候选 ELF | `artifacts/xmnpu/p2tmaloop_v3/probe_ProbeTmaLoopV3F32_7d922e373c.elf` | `7d922e373c318bdf05399d9911188f26605c76cfd63dd5acd846740b8e7b14ff` | 2568 B，96 words（82 逻辑 + 14 NOP pad），kernel `ProbeTmaLoopV3F32` |
| 候选 plan | `artifacts/xmnpu/p2tmaloop_v3/pl2a_tmaloop_v3.xkg` | `1355c70ce0bf8815dab7cd6f1e6f3d9bfa72efc6c5fd87bd933a1a1b0ba4f3ad` | count 2，P1/P2/P3 均为 2 行几何 |
| control ELF | `artifacts/xmnpu/p2tmaloop_v3/control_unaryABSFloat.elf` | `9c2db8678723ce56385a8a8cdefd8475262022b8f275e7bc0b32291dfdec549a` | 与 stock `elf56_unaryABSFloat.elf` 逐字节相同（未修改） |
| control plan | `artifacts/xmnpu/p2tmaloop_v3/pl2a_control_unary.xkg` | `701174712cf14a4d2d3b364f2e801d51677a47e1b505722403c2c63db2806fab` | stock unaryABSFloat 512×8 abs |

- 重建：`tools/xmnpu_p2_tmaloop_v3.py::build_elf()` 重放逐字节等于候选 ELF；
  `gen_plan(..., count=2)` / `gen_control_plan(...)` 逐字节等于两个 plan；`check_words()` 无 issue；
  `meta.json` 逐项一致。
- 输入/期望（审计时核对）：`pl2a_tmaloop_v3.input.bin` sha256 `ff2f8304…`? 以
  `artifacts/xmnpu/p2tmaloop_v3/meta.json` 为准（本次审计未改产物）。仿真 count=1..8 逐位一致
  （kc-asm 测试）；本审计只确认结构/ABI/控制流与文件绑定，不复核 numpy 的浮点边界。

## 2. ELF 结构（96 words，逐字）

- 0..7：stock unaryABSFloat prologue 逐字（不再写 `s10=-1`，也不带 v1/v2a copyKernel prologue）。
- 8：`0xD02FAF1300006004`（`d02/13` 从 slot4 `[0x6004]` 读 u64 count 低字到 s250）。
- 9..33：stock unaryABSFloat A setup 逐字（`c00` bind low=0x800/0x20800，A slot0；f00@29
  low=0x1700c；含 stock 的 d60 sync 形式）。
- 34：`0xD4C00F0600000000`（stock `d4c/06` 分段标记，非分支；kc-asm/kc-asm 语义确认见 notes
  §9.26/§9.36：固定段 marker，不跳转不退出）。
- 35..42：固定 ramp（v4=4i，v5=0x10000+4i，v6=0x800，v7=1.0f，v1=2）。
- 43..53：唯一计数循环：
  - 43 `a00` T=4 low=0x04104000 reg=1（A load）
  - 44 `d60/01` b4=1 b5l=4 low=0x7000（load wait，win 0x0）
  - 45 `602/01` f32 v1 += 1.0
  - 46 `a20` T=5 low=0x04105000 reg=1（C store）
  - 47 同 `d60/01` b4=1 b5l=4 low=0x7000（store drain）
  - 48/49 `602/14` v4 += v6、v5 += v6（+2048 B）
  - 50/51 `s12=s13=7`
  - 52 `d02/13` `0xC004`（count step）
  - 53 `d4c/02` `0xFFFF6`（回跳 -10 → 43）
- 54 `d60/01 b5l=7` = SYNC7(1,0,0,7)；55 `d60/02 b5l=3` = SYNC3(2,0,0,3)；均仅在循环后。
- 56 `d4c/06` end marker。
- 57..80：stock unaryABSFloat C setup 逐字（`c00` bind low=0x802/0x20802，C slot2；f10@78
  low=0x100c；cleanup@80）。
- 81 `EXIT`；82..95 全 NOP（14 个，96 words 对齐 768 B / 128 B）。

禁止模式（guard 结构契约强制）：`d44` 任何早退/分支、`d54`、`d02/06`、额外 `a00/a20/c00/`
marker、`d60` 其它形式、循环内 `b5l=1`/low=0 的等待、非指定窗口/偏移、非 96 words 或 NOP pad
破坏。

## 3. ABI / metadata 与 stock 对照

- `.k_abi` = `1c0a00012026000018000000`（与 stock unaryABSFloat **完全一致**；v1/v2a 的
  copyKernel ABI `201000013026000018000000` 不同）；`.k_info` = `000000000000000007000000`
  （unary 949/982 info word2=7）；`.k_arg` = `000302030403` = `[0x0300,0x0302,0x0304]`
  （TMA A@slot0、TMA C@slot2、u64 count@slot4/5）。
- 与 stock unaryABSFloat（144 words）对比：0..33 仅 idx8 不同（stock 为早退 `0xD44F7F02…`，v3a
  为 count read）；A/C setup 逐字相同；v3a 删掉 d44 早退、用 count loop 替代 stock 8×a00
  unroll；a00/a20 窗口 low 值（0x04104000/0x04105000）与 stock unary 一致；`d60/01 b5l=4
  low=0x7000` 是 stock unary 已用的形式，但 v3a 将其放在**每次 a00/a20 之后**（stock unary 为
  8×load 后 store 前一次 low=0x7000 + 每 load 的 low=0 b5l=4）；该排列组合为未真机验证项。
- 风险点（非阻断、如实记录）：
  1. v2a 失败根因（s10=-1 / copyKernel prologue 与 unary A/C setup 不兼容）仍是假设；v3a 改为
     stock unary prologue 且 A/C setup 逐字一致，逻辑上消除该差异，但未实验证实。
  2. 循环 TMA 自动推进与每次 load/store 的 `low=0x7000` 等待/排空顺序不是 stock unary 原样；
     需真机单次最小 count=2 探针确认。
  3. slot2 → 窗口 0x10000 的 C 映射与 P3 高度=2（count=2）几何需真机确认。
  4. 无 d44 早退：plan guard 已固定 count==2、TMA 行数==2、box 512×2；任何 count 0/其它值
     无法使用该 ELF 通过 plan 契约。
  5. 若需要更大 count 或多 pass，必须新 ELF/新 SHA/新契约，不能复用本登记。

## 4. guard 登记与契约

`tools/xmnpu_guard.py` 变更：
- 精确 SHA 审核：`REVIEWED_P1_ELF_SHA256` 增 `7d922e37…` 条目（device NOT RUN，notes §9.44）。
- 新模板契约 `tma_loop_v3a`：`TEMPLATE_CONTRACTS` + `TEMPLATE_ELF_CONTRACTS[7d922e37…]`；
  `TMA_LOOP_V3A_*` 常量 + `_tma_loop_v3a_check_kernel`（96 words 逐字、prefix/count/A setup/
  ramp/loop/back-edge/SYNC7+3/C setup/EXIT/NOP pad、metadata 精确值、禁止表）；
  `_tma_loop_v3a_check_elf_raws`；`_validate_elf_with_template_policy` 自动选择 `tma_loop_v3a`
  并仅在该契约结构通过时把 `ISA_SYNC_UNVERIFIED`/`ISA_CTRL_UNVERIFIED` 降级为 waived WARN；
  若 ELF 含 `ProbeTmaLoopV3F32` 但 SHA 不是登记值 → hard `TEMPLATE_SHA_UNKNOWN`。
- `validate_template_policy_elf` / `validate_template_elf` / `_tp_run_contract` /
  `validate_template_words` 均接入 `tma_loop_v3a`；显式 contract + 非登记 SHA 报
  `TEMPLATE_SHA_UNKNOWN`（非 waived）。
- plan 契约：`TMA_LOOP_V3A_PLAN_SHA256` 精确 pin `1355c70c…` + `_tma_loop_v3a_plan_node_check`：
  恰 3 args（TMA A gid0、TMA C gid1、u64 count；对应 slot0/2/4）、fmt=3、P1=[512,2,1]、
  P2/P3=[512,2,1,1]、u64 count==2 且与 TMA rows 一致、a/c 互异且声明且 ≥4096 B、
  block=[512,1,1]、dispatch=[1,1,1]、grid=[1,1,1]、traversal=0、shared=0x20000；
  `PLAN_TMA_LOOP_V3A_{ARGS,TMA,COUNT,BUFFER,LAUNCH,SHA}` 全部加入 `NONWAIVABLE_CODES`。
- 状态：**21:50 单次真机 FAIL 后已冻结（2026-12-22 21:55）**：ELF `7d922e37…b14ff` 与
  plan `1355c70c…4f3ad` 加入 `DEVICE_FAILED_ELF_SHA256` / `DEVICE_FAILED_PLAN_SHA256`，
  `ELF_DEVICE_FAIL_RECORDED` / `PLAN_PL1_DEVICE_FAILED` non-waivable；`tma_loop_v3a` 从
  `TEMPLATE_CONTRACTS` / `TEMPLATE_ELF_CONTRACTS` / `REVIEWED_P1_ELF_SHA256` 移除，自动与
  显式 `--template-policy` 通路均退役（显式 contract 报 `TEMPLATE_CONTRACT_UNKNOWN`）；
  checker/plan hook 仅作 forensic。未登记到 baseline 计划/15 模型；既有 v1/v2a 冻结与旧
  plan SHA 不受影响。control ELF/plan（`9c2db867…` / `7011747…`）保持可用。

## 5. 本地测试与回归结果（2026-12-22 21:36–21:41）

- `tools/test_xmnpu_guard.py`：**177/177 PASS**（新增 `TestTmaLoopV3APolicy` 6 项；含 ELF/plan
  正例、全模式、负例 30+ 项、tamper/SHA 绑定、CLI、preflight）。
- `tools/test_xmnpu_preflight.py`：**60/60 PASS**（新增 `TestTmaLoopV3APolicy` 4 项）。
- `artifacts/xmnpu/qa/run_local_tests.py`：**26/26 PASS**。
- 回归：既有 v1/v2a 冻结测试仍 PASS；既有 plan SHA/15 模型文件未改（本次未修改任何产物/生成器）。
- kc-asm `tools/test_xmnpu_p2_tmaloop_v3.py`：当前 94 PASS / 1 FAIL，唯一 FAIL 为旧断言
  “new SHA still requires guard2 enrollment (strict fail)”；登记后该断言应改为 strict guard PASS
  （由 kc-asm 更新测试文件）。`tools/xmnpu_p2_tmaloop_v3_device.py --check` 本地输出
  `LOCAL PREFLIGHT PASS`（dry-run，未触设备）。
- 冻结后回归（2026-12-22 22:10–22:11）：`tools/test_xmnpu_guard.py` **177/177 PASS**、
  `tools/test_xmnpu_preflight.py` **60/60 PASS**、`artifacts/xmnpu/qa/run_local_tests.py`
  **26/26 PASS**；`TestTmaLoopV3APolicy` 的 guard 6 项/preflight 4 项正例均已改为
  fail-closed 断言；control ELF/plan 仍可用；既有 plan SHA/15 模型未变。

## 6. 结论与真机结果（2026-12-22 21:50，单次窗口）

**结论：候选 FAIL，已冻结，禁止复用 v3a 做设备运行。** 窗口顺序为先 control 后候选、各一次、
失败即停不重试：

1. control `artifacts/xmnpu/p2tmaloop_v3/pl2a_control_unary.xkg`
   （sha256 `701174712cf14a4d2d3b364f2e801d51677a47e1b505722403c2c63db2806fab`；
   ELF `control_unaryABSFloat.elf` sha256 `9c2db8678723ce56385a8a8cdefd8475262022b8f275e7bc0b32291dfdec549a`）
   **PASS**（1.018 ms，输出 sha256 前 8 位 `3096eda7…`）。
2. 候选 `artifacts/xmnpu/p2tmaloop_v3/pl2a_tmaloop_v3.xkg`
   （sha256 `1355c70ce0bf8815dab7cd6f1e6f3d9bfa72efc6c5fd87bd933a1a1b0ba4f3ad`；
   ELF `probe_ProbeTmaLoopV3F32_7d922e373c.elf` sha256 `7d922e373c318bdf05399d9911188f26605c76cfd63dd5acd846740b8e7b14ff`）
   **FAIL**：runner `rc=8`，`LaunchGraphAsync=0` 后 `StreamSync=14` / `DeviceSync=14`
   （12.070 ms），graph run failed，无候选输出。
3. 设备健康：boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 未变、uptime 单调、`uid=0`；
   运行后已停止，未重试。证据：`artifacts/xmnpu/p2tmaloop_v3/evidence/result.json` 与日志。

失败提示循环/同步语义仍有未解问题（§3 风险 2 成立；v2a 根因假设未证实）。冻结记录见
`notes/xmnpu-guard.md §9.44` 与 §9.44.1：ELF/plan digest 入 `DEVICE_FAILED_*`、
`ELF_DEVICE_FAIL_RECORDED`/`PLAN_PL1_DEVICE_FAILED` non-waivable、contract 与 SHA 审核退役、
测试正例改 fail-closed。
