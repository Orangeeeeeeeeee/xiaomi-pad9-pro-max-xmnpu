# P2-AB2b-W3 非线性无碰撞哨兵探针（复用 W2 128 词 ELF）— 离线实现与冻结记录

状态：**离线实现完成并冻结；设备唯一单窗已于 2026-12-29 02:00:24–02:00:25 执行 PASS
（device_verified=true；H1 确认，`both_shift_plus1`）**。
工作树：`.worktrees/ds_ab2b_w3` 分支 `ds/p2-ab2b-w3`。设计依据：
`notes/xmnpu-p2-ab2b-w3-design.md`（W2 单窗 FAIL 后为解 W2 线性歧义而加）。

## 1. 目标与不变量

W2 单窗 FAIL 显示 row1 = `3*B1`（`6*B0`），但 W2 的 B 行是线性倍数 `(r+1)*B0`，
无法区分 "A/B 都 +1 行" 与 "A 不偏移、B +2 行"。W3 只替换输入/期望，不改 ELF、几何、
窗口、字段或调度：

- ELF：复用 W2 的 128 词 `ProbeAb2bW2D2K1N512F32`，**不新增 kernel 词**，
  `probe_ProbeAb2bW2D2K1N512F32_1b34824c65.elf`（2656 B，
  sha256 `1b34824c652308daf280cb72bca5183ac94d4768bf518ed68ccb3b79dd2aa91b`，与 W2 逐字节相同）。
- 几何/窗口/字段不变：
  - A：box1 / tensor8 / f00 `0x1b010`，窗口 `[0x0000, 0x0800)`；
  - B：box8 / tensor8 / f00 `0x10`，窗口 `[0x8000, 0xC000)`，subbuf 偏移 16384；
  - C：box1 / tensor8 / f10 `0x1006`，窗口 `[0x4000, 0x4800)`；
  - shared `0x20000`、traversal 0、block 512、dispatch=2、K=1、5 条语义行与 W2 完全一致。
- 输入（32768 B = A 16384 + B 16384，A/B 各 8×512 f32）：
  - A[d,0] = `2^(d+1)`（d=0..7 → 2,4,8,16,32,64,128,256），其余 lane `+0.0`；
  - B[r,0] = `1.0`，B[r,1] = `r+2.0`（r=0..7 → 2..9），其余 lane `+0.0`；
  - 无随机数、无碰撞（lane0 读出 A 行，lane1/lane0 读出 B 行的 `r+2`）。
- 期望（H1 基准，写入 expected，4096 B = row0+row1，`out[b] = A[b] × B[b]`）：
  - row0 lane0/1 = `2.0, 4.0`，其余 510 lane `+0.0`；
  - row1 lane0/1 = `4.0, 12.0`，其余 510 lane `+0.0`；
  - 全量 output 窗口仍为 16384 B；**rows 2..7 未定义**
    （`undefined_rows=["2","3","4","5","6","7"]`），不参与比较。
- 语义分类（`classification`）：`both_shift_plus1`、`A_no_shift_B_plus1`、
  `A_no_shift_B_plus2`、`A_plus1_B_no_shift`、`A_plus1_B_plus2`、
  `garbage_or_nan`、`zero_row`、`oob_hang`。行判读记 `L=lane0`（A_used 值）和
  `R=lane1/lane0`（B_used 的 lane1 = `r+2`）；row0 必须为 H1 row0（L=2, R=2）。
  runner 另有 `short_output`（读出不足 2 行）作为数据缺失标记，不改变上述分类表。
  H1 通过对应 row1 `(L=4, R=3)`。

## 2. 冻结产物（`artifacts/xmnpu/p2gemm_static/ab2b_w3/`，gitignored，`--emit` 可逐字节重生成）

| 文件 | 字节 | SHA-256 |
| --- | ---: | --- |
| `probe_ProbeAb2bW2D2K1N512F32_1b34824c65.elf` | 2656 | `1b34824c652308daf280cb72bca5183ac94d4768bf518ed68ccb3b79dd2aa91b` |
| `tma_ab2b_w3_d2k1n512.xkg` | 943 | `c0cedf23a79a9054149d3be2e8feccb5f0f98d65b34873b7df281e5c4a93900e` |
| `tma_ab2b_w3_d2k1n512.input.bin` | 32768 | `379fd6984b1cd456082b03f483d5bb79c3cc880b9c11b74d3187ccb4de8db27c` |
| `tma_ab2b_w3_d2k1n512.expected.bin` | 4096 | `8d77a91b9d90a46700b2a465ce277d100a96a93b91f710abdf6bdbb0d7ef3a8b` |
| `meta.json` | 17579 | `17211d0af93b7e590a2279d7915e90dd830cdff58a6a62255820231b69aa6528` |
| `SHA256SUMS` | 474 | `0dc3dfc720c755ab33187d708024d528a3723d95ee2496e98f5dbb329f02b1e4` |

epoch 由 deterministic build 保证（meta 不含时间/随机字段；两次独立 `--emit` 到不同
输出目录逐字节一致）；`--emit` 无需设备即可重生成全部 6 个文件。

W2 旧合同保持逐字节不变（用于对照）：
`tma_ab2b_w2_d2k1n512.xkg` 888 B，
sha256 `2b82b539aa21e5373e925104c0682960893a0542646df9cbada1dc2a95f5e61c`；
W2 的 ELF/输入/期望/生成器/waiver 语义未修改。

## 3. 合同与“一个 SHA 对应唯一合同”的实现

新合同：`tma_probe_ab2b_w3_f32`（模板检查注册名）/
`tma_probe_ab2b_w3_f32_plan`（meta `contract_name`）；marker `P2-AB2b-W3`；
plan 5 条语义行与 W2 相同，仅注释头/marker 与 plan SHA 不同（`gen_probe_w3_plan`
生成的 10 行中 5 条注释 + 4 条 buffer + 1 条 node）。

W3 复用同一 ELF，但**合同由 plan SHA + marker 唯一确定，而不是由 ELF SHA 扩增映射**：

1. `TEMPLATE_ELF_CONTRACTS[ELF_SHA]` 仍唯一映射到 W2 模板
   `tma_probe_ab2b_w2_f32`（未新增 W3 的 ELF→模板条目，故不存在“同一 ELF 两个
   模板合同”的歧义）。
2. guard 对含 W3 marker 的 plan 先强制精确 plan SHA
   （不符即 `PLAN_AB2B_W3_SHA`，且为不可豁免 hard code）；随后节点进入 W3 分支：
   校验 kernel/ELF token/ELF sha（`PLAN_AB2B_W3_ELF_SHA`）并运行 W3 结构检查
   （`PLAN_AB2B_W3_{ARGS,TMA,U32,BUFFER,LAUNCH,LAYOUT}`）。
3. W3 标记的节点不会再进入 W2 分支（`ab2b_w2_marked = not ab2b_w3_marked and ...`），
   W3 结构错误统一重映射为 `PLAN_AB2B_W3_*`（不出现 `PLAN_AB2B_W2_*`）。
4. 只有 `plan_sha == AB2B_W3_PLAN_SHA256` 或正文出现 `P2-AB2b-W3` 才进入 W3 分支；
   若把 W3 头部 marker 改写成 `P2-AB2b-W2`，则触发 W2 的 exact SHA 门
   （`PLAN_AB2B_W2_SHA`），实测不会出现 W3 码，也不会误通过。
5. meta 记录 `contract_uniqueness`：ELF SHA→W2 模板、plan SHA→W3 plan 合同、
   W3 marker；`probe_w3_contract()` 输出可机读合同。

因此：**ELF SHA 唯一 → W2 模板合同；plan SHA 唯一 → W3 plan 合同**；同一计划
SHA 不可能同时命中两个合同。W3 模板结构检查注册在 `TEMPLATE_CONTRACTS`
（`tma_probe_ab2b_w3_f32`），与 W2 共用相同的 128 词结构检查器，但合同名独立。

guard 增量（`tools/xmnpu_guard.py`，+149/-3）：
- `NONWAIVABLE_CODES` 增 8 个 `PLAN_AB2B_W3_*`（SHA/ELF_SHA/ARGS/TMA/U32/BUFFER/LAUNCH/LAYOUT），
  均不可被 waiver 降级；
- `TEMPLATE_CONTRACTS` 注册 `tma_probe_ab2b_w3_f32`；
- W3 常量（复用 W2 ELF/geometry/args/launch 常量）与 `AB2B_W3_*`；
- `_tma_ab2b_w3_plan_node_check()`：调用 W2 结构检查器并把所有 finding 重映射到
  `PLAN_AB2B_W3_*`；`_tp_run_contract()` 支持 W3 模板；
- plan 层 marker + exact SHA 门与节点分支路由（见上）。

## 4. 文件与行数（本次提交范围）

- `tools/xmnpu_p2_tma_probe_w3.py`（新增，950 行）：哨兵输入、H1 oracle、候选行诊断、
  plan/meta/合同、artifact 校验/emit/check、guard 调用。
- `tools/xmnpu_p2_tma_probe_w3_run.py`（新增，697 行）：单窗 runner（check/dry-run/run）。
- `tools/test_xmnpu_p2_tma_probe_w3.py`（新增，561 行）：30 个离线单测。
- `tools/xmnpu_guard.py`（增量，+149/-3）：W3 合同/模板/不可豁免码/路由。
- `notes/xmnpu-p2-ab2b-w3-design.md`（前置设计，已在基线提交中）。
- `notes/xmnpu-p2-ab2b-w3.md`（本记录）。

## 5. runner 安全控制（与 W2/Q45 对齐；单窗执行见 §9）

- `--run` 必须同时给 `--confirm-window`，否则 rc=3 且不触 adb；`--check`/`--dry-run`
  不调 adb/su、不创建 evidence 目录；默认 `--run` 也会先跑同一 preflight
  （pins + strict guard PASS + `--no-waiver` 必须 FAIL 11）。
- 远端执行脚本：`exec 0< /data/local/tmp/fsr4_npu/.devlock || exit 91`、
  `flock -x 0 || exit 92`、`cd` 失败 exit 93、`timeout 30 ../xmnpu_kgraph_run --plan
  tma_ab2b_w3_d2k1n512.xkg --elf-dir . --in-file ab:... --out-file c:out_...`；
  mkdir/push/runner/pull/rm 均在持锁窗口内（push→lock? 实际为 runner 脚本内持锁；
  `mkdir/push` 在 remote_dir 内，`rm -rf` 在 finally 执行）。
- attempts=1、无 retry/无变体切换；失败写 `FROZEN.json` 并保留全部证据；
  `out.bin` 拉到完整 16384 B，比较 `out[0:4096]` 与 expected 精确字节，并记录
  row0/row1 lane 判读与 classification；前置/后置 `device_health()`
  （boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、root、型号/版本）与
  transition 检查；health_after 失败或 boot_id/root 变化即 fail-stop。
- 远端 runner `../xmnpu_kgraph_run` 当前 sha
  `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`
  仅记录在 result/evidence（`remote_runner_sha_recorded_only=true`），不改变既有
  单窗纪律、不阻止执行。
- 证据文件：`result.json`、`runner.txt`、`guard_summary.txt`、
  `health_before.json`、`health_after.json`、`out.bin`、`sha256sums.txt`、
  `run_tma_probe_ab2b_w3.sh`（失败另有 `FROZEN.json`）；evidence 目录
  `artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_w3_<ts>`。
- 单窗成功判据：runner rc=0 且 `out` 恰为 16384 B 且 `out[0:4096]` 等于 expected；
  失败分类（含 timeout/hang 的 `oob_hang`、`garbage_or_nan`、`zero_row` 等）写入
  result/row_diagnostic；失败即冻结、离线分析，不自动重试。

## 6. 测试与验证实数（离线项均主机执行；设备单窗见 §9）

| 项 | 命令 | 结果 |
| --- | --- | --- |
| W3 新单测 | `tools/test_xmnpu_p2_tma_probe_w3.py` | **30/30 PASS** |
| W2 单测 | `tools/test_xmnpu_p2_tma_probe_w2.py` | **18/18 PASS** |
| guard 全套 | `tools/test_xmnpu_guard.py` | **214/214 PASS** |
| 本地 QA | `artifacts/xmnpu/qa/run_local_tests.py` | **26/26 PASS** |
| W3 生成器 emit/check | `tools/xmnpu_p2_tma_probe_w3.py --emit` / `--check` | PASS，strict `errors=0 waived=11`，`--no-waiver` `FAIL errors=11` |
| W3 runner 预检 | `tools/xmnpu_p2_tma_probe_w3_run.py --check` | PASS（strict guard PASS；no-waiver FAIL 11） |
| W3 runner dry-run | `--dry-run --timestamp 20260101_000000` | PASS（无 adb/su、无 evidence 目录） |
| W3 设备单窗 | `--run --confirm-window --timestamp 20261229_020500` | **PASS**（仅执行一次；详见 §9） |

说明：工作树缺 ignored fixtures 时临时以只读 symlink 指向主仓
`artifacts`/`models`/`tools/fsr4`/`tools/npu` 等（QA 的 `qa/logs` 与
`results.json` 使用本地真实目录，避免写入主仓）；验证后已移除全部临时链接，
未提交任何 fixture。W3 单测用 `tmp` 目录独立 emit，不依赖主仓 fixture。

W3 单测覆盖：几何/字段/ELF 逐字节复用、哨兵值、无碰撞与 5 个 `(L,R)` 候选行、
H1 期望 SHA、plan 形状/语义行与 SHA、W2 合同复现、ELF→模板唯一映射、
W3 8 个结构/合同负例码（marker SHA、args、tma、u32、buffer、launch、layout、
ELF sha）、W3 plan 冒充 W2 被 W2 SHA 门拒绝、模板校验、emit 确定性、
artifact/meta 篡改检出、guard strict/no-waiver 计数（2 ctrl + 9 sync）、
runner pins/check/dry-run/拒绝 `--run` 无确认、脚本/flock/timeout 结构、
时间戳校验、分类器（H1 与 5 个候选、garbage/NaN/zero/short）、输出大小与精确比较。

## 7. 与设计的偏差/风险（需 lead 知悉）

1. **ELF 共享与唯一性**：`TEMPLATE_ELF_CONTRACTS` 保留 ELF→W2 唯一映射，W3 通过
   plan SHA + marker 选择；若有人只改 plan 正文注释而不触发 marker，仍会因 W3
   SHA 门失败（不可豁免）。没有给同一 ELF 注册第二个模板合同，避免 guard
   “一个 SHA 两个模板”歧义；W3 的模板检查通过新增的 W3 合同名/结构检查器实现。
2. **分类对 `(4,5)` 的解释**：按设计表逐字采用
   `A_plus1_B_plus1?`（见设计表 `L=4,R=5` → `A_plus1_B_plus2`）。在当前哨兵编码中
   `R` 是 `lane1/lane0 = B_used_lane1`；`R=5` 对应 B 行 3（`r+2=5`），而
   `R=4` 对应 B 行 2。W2 的 `A_no_shift_B_plus2` 按 `(2,4)` 归一到 B 行 2；
   `A_plus1_B_plus2` 的 `R=5` 是设计表原文值，未按“相对 B 行号 +2”重算。
   若 lead 认为该标签应与行号语义一致，需要先仲裁分类表，runner/生成器当前
   与设计文档逐字一致。
3. **`oob_hang`**：由 runner 超时/无输出（timeout 30、adb 失败、runner 非 0）
   在 evidence 中体现；`_classify_row1` 仅对已有 out 做数据分类，不把超时伪装成
   行分类。`short_output` 是额外的数据缺失标记。
4. **设备单窗（已执行）**：经 lead 批准于 2026-12-29 02:00 执行一次
   `--run --confirm-window --timestamp 20261229_020500`，结果 PASS（§9）。
   远端 runner sha 仅记录、未作为门禁（与既有纪律一致）；health_before/after
   与 transition 均正常，无重试、无变体切换。
5. **rows 2..7 未比较**：全量 16384 B out 只校验大小并保存 `out.bin`；
   rows 2..7 的未定义内容不参与 PASS/FAIL，但会保留 byte 数/整包 sha 供离线复核。

## 8. 复现命令

```bash
# 在 worktree 根目录，tools/mlvenv 为只读 fixture 链接
tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w3.py --emit     # 重生成 6 个冻结文件
tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w3.py --check    # strict PASS waived=11；no-waiver FAIL 11
tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w3_run.py --check
tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w3_run.py --dry-run --timestamp 20260101_000000
tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_w3.py -v
tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_w2.py
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
artifacts/xmnpu/qa/run_local_tests.py
# 唯一单窗已执行（2026-12-29 02:00，timestamp 20261229_020500；禁止重跑）：
# tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w3_run.py --run --confirm-window --timestamp 20261229_020500
```

设备单窗批准后的判读（供 lead）：H1 PASS（row0 `(2,4)`、row1 `(4,12)`，L=4,R=3）
→ 确认 A/B/C 均 +1 行偏移；row1 `(2,3)`/`(2,4)`/`(4,2)`/`(4,5)` 分别按设计表
落入 `A_no_shift_B_plus1`/`A_no_shift_B_plus2`/`A_plus1_B_no_shift`/
`A_plus1_B_plus2`；NaN/垃圾、零行或挂死则 fail-stop 保留证据并离线分析。

## 9. 设备唯一单窗结果（2026-12-29 02:00:24–02:00:25，attempts=1）

执行命令（预检 `--check` 先 PASS，strict `errors=0 warnings=0 infos=0 waived=11`）：

```bash
tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w3_run.py \
  --run --confirm-window --timestamp 20261229_020500
```

- 结果：**PASS**，runner exit **0**，`failed_at=null`，无 `FROZEN.json`，未重试/未切换变体。
- 远端目录：`/data/local/tmp/fsr4_npu/xmnpu/p2gemm_tma_probe_ab2b_w3_20261229_020500`
  （cleanup `ok=true`、rc=0，已删除）。
- 远端 runner：`../xmnpu_kgraph_run`，记录 sha
  `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`
  （`remote_runner_sha256`，仅记录）；`LaunchGraphAsync=0 StreamSync=0 DeviceSync=0`，
  运行 1.037 ms，`RUNNER_RC=0`；ELF 加载 2656 B、plan nodes=1、dispatch=2。
- 输出：`out.bin` **16384 B**，full sha256
  `a4d6b2c1e237e7554a511c99818bb8f3efc8834557f769f345efd4b41f696d56`；
  `out[0:4096]` 与 expected 逐字节比较 **match=true**（前缀 sha
  `8d77a91b9d90a46700b2a465ce277d100a96a93b91f710abdf6bdbb0d7ef3a8b`）；
  `output_size_ok=true`，rows 2..7 未比较。
- row 判读：
  - row0 lane0=**2.0**、lane1=**4.0**（= H1 row0，`row0_match_expected=true`）；
  - row1 lane0=**4.0**、lane1=**12.0**，`R = lane1/lane0 = 3.0`(`L,R)=(4,3)`）；
  - **classification = `both_shift_plus1`**（H1 确认：A/B/C 均 +1 行偏移）。
- 健康：`health_before`/`health_after` 均 `ok=true`；boot_id before=after=
  `26dedf3e-08ea-45fa-84f7-a615a0c1101a`；uid=0(root)；`transition_problems=[]`；
  M367FC / CP2A.260605.016 由 lead 单窗批准前锁定。
- 证据目录（本地 gitignored）：
  `artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_w3_20261229_020500/`，
  含 `result.json`、`out.bin`、`runner.txt`、`run_tma_probe_ab2b_w3.sh`、
  `health_before.json`、`health_after.json`、`guard_summary.txt`、`sha256sums.txt`。

供后续 W4：H1 确认，下一步按设计表为
`W4a：dispatch=8 K=1 非线性验证 d=0..7`。本次未执行任何额外设备试探。
