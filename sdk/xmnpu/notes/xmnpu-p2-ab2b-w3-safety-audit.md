# P2-AB2b-W3 主机侧只读安全/合同审计（Q48）

审计代理：local-qwen4-w3-safety（Qwen4，主机离线，未触设备/未改代码/未 push）。
基线 `fefea21`（ds W3 实现，含 W2 历史与设计笔记 `4cd20e6`）；分支 `qwen/p2-ab2b-w3-safety-audit`。
对照：Q45 `notes/xmnpu-p2-ab2b-w2-safety-audit.md`、Q46 `notes/xmnpu-p2-ab2b-w2-result-audit.md`、`notes/xmnpu-guard-review-v5safe.md`。
范围：`notes/xmnpu-p2-ab2b-w3.md`、`notes/xmnpu-p2-ab2b-w3-design.md`、`tools/xmnpu_p2_tma_probe_w3.py`、`tools/xmnpu_p2_tma_probe_w3_run.py`、`tools/test_xmnpu_p2_tma_probe_w3.py`、`tools/xmnpu_guard.py` W3 增量。

## 1. 合同与 SHA — PASS

- 6 artifact SHA/大小与 lead 冻结记录逐一吻合（`--emit --out-dir /tmp/w3_emit_audit` 逐字节重生成，exit 0）：
  ELF `1b34824c…`/2656、plan `c0cedf23…`/943、input `379fd698…`/32768、expected `8d77a91b…`/4096、meta `17211d0a…`/17579、SHA256SUMS `0dc3dfc7…`/474。
- guard strict `PASS errors=0 waived=11` exit 0；`--no-waiver` `FAIL errors=11` exit 1（11 = ISA_CTRL_UNVERIFIED×2 + ISA_SYNC_UNVERIFIED×9）。generator `--check` exit 0（内部 strict PASS + no-waiver 负例 11 FAIL）。
- W2 旧合同逐字节未变：`tma_ab2b_w2_d2k1n512.xkg` sha `2b82b539…`；W2 `--check` exit 0（no-waiver 负例 11 FAIL）。
- 唯一绑定无歧义：`TEMPLATE_ELF_CONTRACTS[ELF_SHA]` 仅→W2 模板（无 W3 ELF 条目）；W3 由 plan SHA + marker `P2-AB2b-W3` 选定。
  负例实测：marker 改写为 `P2-AB2b-W2` → `PLAN_AB2B_W2_SHA` FAIL exit 1（无 W3 错码、不误放行）。
  低位备注：删除 plan 唯一含 marker 行 → strict PASS 以 W2 合同放行（语义行/kernel/ELF/几何与 W2 逐字节同；属既有 W2 行为：SHA 门仅 marker 触发；非设备安全缺口）。
- run/guard pins 与生成器一致（runner `--check` 两次 strict PASS waived=11）。

## 2. runner 安全 — PASS（含 Q45 G1 沿用缺口）

- `--run` 必须 `--confirm-window`，否则 `REFUSED` exit 3 且不触 adb（实测）。`--check`/`--dry-run` 不调 adb/su、不建 evidence 目录（实测确认）。
- attempts=1、无 retry/无变体切换；远端脚本 `exec 0< .devlock||exit 91`、`flock -x 0||exit 92`、`cd||exit 93`、`timeout 30 ../xmnpu_kgraph_run --plan … --in-file ab:… --out-file c:out_…`；mkdir/push/runner/pull/rm 在持锁窗口内，`rm -rf` 在 finally。
- boot_id 钉扎 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`；前置/后置 `device_health()`（boot_id/root/型号/版本）+ transition 检查；health_after 失败或 boot_id/root 变化即 fail-stop；异常即停写 `FROZEN.json` 保留全部证据；partial/失败不误判 PASS（成功判据 = runner rc=0 且 out 恰 16384B 且 out[0:4096]==expected）。
- 证据目录 `artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_w3_<ts>`：result.json/runner.txt/guard_summary.txt/health_before.json/health_after.json/out.bin/sha256sums.txt/run_*.sh（失败另 FROZEN.json）。
- 远端 runner `tools/npu/out/xmnpu_kgraph_run` 当前 sha `6cccfb7a…`（仓库副本 179896B）仅记录（`remote_runner_sha_recorded_only=true`），不作 gate。
  **GAP（沿用 Q45 G1，中★）**：`6cccfb7a…` 为仓库副本 sha，≠ 2026-12-23 锁下设备实测 `ae37d85a…`（171072B，v5 static8 同二进制）；W3 不校验设备 runner 二进制。放行前提须窗前沿持锁重测设备 runner SHA 并记录，不符/缺失 fail-closed。

## 3. 分类逻辑 — PASS（含 1 低位标签差一，已披露）

- 触发条件与设计表 (L,R) 映射一致：H1 `(4,3)`→both_shift_plus1；`(2,3)`→A_no_shift_B_plus1；`(2,4)`→A_no_shift_B_plus2（解 W2 歧义）；`(4,2)`→A_plus1_B_no_shift；`(4,5)`→A_plus1_B_plus2；NaN/垃圾→garbage_or_nan；全 0→zero_row；超时/挂死→runner 失败+FROZEN（classification=None，不伪装成行分类）；读出不足 2 行→short_output（数据缺失标记，不改分类表）。
- expected 按 H1 正确构造（独立用哨兵公式复算）：row0 lane0/1=`2.0/4.0`、row1 lane0/1=`4.0/12.0`、lane2=`0.0`，与 expected.bin 逐位吻合（row0=2·[1,2]、row1=4·[1,3]）。input 布局复核：A[0,0]=2、B[0,0]=1、B[0,1]=2、B[1,1]=3、B[2,1]=4、B[3,1]=5 ✓。
- rows2..7 不判定但保存：`undefined_rows=["2".."7"]`，全量 16384B out 只校验大小并保存 out.bin，未定义内容不参与 PASS/FAIL，保留 byte 数/整包 sha 供离线复核。
- **低位备注（差一，已披露）**：`(4,5)` 标签 `A_plus1_B_plus2` 与哨兵语义差一——R=lane1/lane0=r+2，R=5⇒B 行 3⇒应 "B+3"；真正 "A+1,B+2"（B 行 2）是 `(4,4)`，不在 map。设计矩阵行 "row1 L=4,R=5 | A+1,B+2" 与 "A_no_shift_B_plus2 (2,4)"（B+2=行 2/R=4）内部不一致。notes §7.2 + meta deviations_from_design + 测试注释已披露；不影响主 H1(4,3)/H2(2,4) 判别；(4,5) 无论标签均落 "混合步长需 W4"；原始 (L,R) 已记录可复核。若 lead 要求标签与行号语义一致，需先仲裁分类表。
- 其它低位：dry-run classification 列表含 oob_hang 但 `_classify_row1` 不产生该标签（notes §7.3 已披露）；测试 L169 `hb=…` 死变量（lint）。

## 4. 主机复跑实数（`tools/mlvenv/bin/python`；临时只读 symlink 主仓 fixtures，跑完已删、未提交）

- W3 单测 `test_xmnpu_p2_tma_probe_w3.py`：**30/30 OK**（3.99s）exit 0。
- W2 单测 `test_xmnpu_p2_tma_probe_w2.py`：**18/18 OK**（1.90s）exit 0。
- guard 全套 `test_xmnpu_guard.py`：**214/214 OK**（24.23s）exit 0（ran=214 failures=0 errors=0 skipped=0）。
- 本地 QA `run_local_tests.py`：**26/26 PASS**（34.3s）exit 0（首跑 17/26 因缺 gitignored npz/runner，补只读 symlink 后全过；26 个 QA 测试 0 个 import xmnpu_guard，guard 增量不影响 QA）。
- generator `--check` exit 0（strict PASS waived=11 / no-waiver FAIL 11）；runner `--check` exit 0、`--dry-run` exit 0（无 adb/su、无 evidence）；`--run` 无 confirm 被拒 exit 3。

## 5. 结论 — 有条件批准唯一单窗

可有条件批准 W3 唯一单窗（`--run --confirm-window`）。合同/SHA/唯一绑定/runner 安全/分类逻辑均 PASS，无中/高严重度阻断项；唯一中★缺口为 Q45 G1（设备 runner 二进制不校验，沿用既有纪律）。

批准前置条件（窗前沿，持 `.devlock`）：
1. 重测设备 `/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run` SHA 并记录；与 `6cccfb7a…`/`ae37d85a…` 均不符或缺失 → fail-closed。
2. 确认 boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 与 root/型号/版本健康；变化即停。
3. 锁内确认无并发设备任务（同一时间仅一个设备任务）。
4. 异常即停写 FROZEN、保留证据、离线分析，不自动重试/不变体切换。

判读：H1 PASS（row0 `(2,4)`、row1 `(4,12)`，L=4,R=3）→ A/B/C 均 +1 行；`(2,3)`/`(2,4)`/`(4,2)`/`(4,5)` 按设计表落对应标签；NaN/垃圾/零行/挂死 → fail-stop 保留证据离线分析。

**明确：PASS / W3 通过 ≠ 生产可用 ≠ Gate M2 达成。** W3 仅解 W2 线性歧义；不能区分偏移施加位置（TMA 源 vs VMEM 读地址）；dispatch=2 仅观测 block1（不能定 d vs 2d，需 dispatch≥3/W4a）；矩阵未覆盖 A 偏移≥2（L=8）；K=1/acc=0 不能区分 FMA；B[r,0]=1.0 全行同。

_审计完成：2026-12-29；主机离线，未触设备、未改代码、未 push；仅新增本笔记并提交。_