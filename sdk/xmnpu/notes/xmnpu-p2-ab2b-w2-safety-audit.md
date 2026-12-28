# AB2b-W2 主机侧独立安全审计（Q45）

- 审计对象：分支 `qwen/p2-ab2b-w2-safety-audit`，基线 `69af46a`（ds-ab2b-w2 提交，父 `cf7dcee`=主仓 HEAD）。
- 工作树：`.worktrees/qwen_ab2b_w2_safety`；严格只读审计，仅提交本笔记；未改代码、未触设备、未 push。
- 审计范围：`tools/xmnpu_p2_tma_probe_w2.py`（生成器/合同/guard）、`tools/xmnpu_p2_tma_probe_w2_run.py`（runner）、
  `tools/test_xmnpu_p2_tma_probe_w2.py`、`tools/xmnpu_guard.py`（W2 增量）、`notes/xmnpu-p2-ab2b-w2.md`；
  参照 Q43（`934498a`，`notes/xmnpu-ab2b-probe-runner-safety-audit.md`，经 `git show` 读取，不在本基线）。
- 日期：2026-12-29。审计者：本地 Qwen 子代理（主机/离线）。

## 0. 结论

**有条件批准唯一设备单窗。** 主机侧安全不变量整体 PASS，无 §2 红线硬违反；唯一中危项为 G1（远端 runner
二进制不校验），且 lead 记录的 device runner SHA `6cccfb7a…` 经取证为**仓库副本** SHA，与 2026-12-23 锁下实测
的设备二进制 `ae37d85a…`（171072 B）不一致。**放行前提**：窗前沿 `.devlock` 重测
`/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run` 实际 SHA 并记录；缺失/不符 → fail-closed，不跑窗。
其余 G2/G3/G4/G6 为低危，与仓库既有探针脚本一致，可接受。

## 1. 逐项不变量（PASS / GAP / 严重度）

| # | 不变量 | 判定 | 证据 |
|---|---|---|---|
| 1 | `--run` 强制 `--confirm-window` | PASS | 无 confirm → `REFUSED: --run requires --confirm-window`，exit 3，在 preflight/adb 之前（runner :586-588） |
| 1 | attempts 严格单次、无重试、无变体切换 | PASS | `run_once` attempts=1 硬编码（:307-512），无 retry 循环、无 variant 参数 |
| 1 | 失败写 FROZEN、保留证据、停止不重跑 | PASS | 失败写 `FROZEN.json`（note="no retry; triage offline…" :502-510）+ result.json + sha256sums.txt；evidence 目录已存在即 RuntimeError（:315-316） |
| 2 | flock `.devlock` + `timeout 30` 在远端命令内 | PASS | `_run_script`（:206-222）：`exec 0< DEV_LOCK; flock -x 0; … timeout 30 ../xmnpu_kgraph_run …`；dry-run 输出实测含该三行 |
| 2 | push/pull/rm 在持锁内（G2） | GAP 低中 | mkdir/push/pull/rm 在 flock 外，仅执行段持锁（与仓库既有脚本一致） |
| 2 | flock 带超时（G3） | GAP 低 | `flock -x 0` 无 `-w`；主机侧 adb timeout=50s（TIMEOUT_S+20）封顶等待 |
| 2 | health 含 boot_id/root/型号/版本（G4）+ 前后对比 | GAP 低 / PASS | `device_health`（SD :963-983）含 boot_id==钉扎值、`su -c id` uid=0、uptime 可解析；**无型号/版本/电量/温度**；`_check_transition`（:993-1009）boot_id 变化/uptime 回退/root 丢失即失败 |
| 2 | push 后复核远端 SHA（G6） | GAP 低 | 无远端 SHA 复核步骤 |
| 3 | 远端 runner 存在/可执行/SHA 前置校验（G1） | GAP 中★ | runner 调 `../xmnpu_kgraph_run` 前不校验；缺失→rc=127 fail-closed 但误归因（浪费窗）；异版→未验证二进制跑窗 |
| 4 | 只比较 out[0:4096]、要求 16384B 输出 | PASS | `compare_output`（:280-285）：len==16384 ∧ got[:4096]==expected ∧ sha(got[:4096])==钉扎 |
| 4 | `undefined_rows=["2".."7"]` | PASS | result 字典 :332 正确写 `["2","3","4","5","6","7"]`（Q43 的 M8N 残留 ["1".."7"] 问题在 W2 不存在） |
| 4 | row1 判读矩阵写入 notes/result | PASS（文档不一致 低） | result 含 classification；但 runner `RESULT_MATRIX` 5 条（:68-85）vs 生成器/notes §4 6 条——文档计数不一致 |
| 4 | sentinel/expected 与 K=1 语义一致 | PASS | sentinel B row0=(-0.0,2,-2,0.5,-0.5,1,3,-1) 平铺 512 lane；expected C[d,i]=+0.0+A[d,0]*B0[i] 两步舍入无 FMA（simulate :491-503）；K=1 单轮 128 词 |
| 4 | 产物 pin（ELF/plan/input/expected/meta/SHA256SUMS）固定 | PASS | runner `PINNED`（:87-94）6 文件 size+sha256；`check_artifacts` 逐字节对 fresh build + meta 字段校验 |
| 5 | strict PASS waived=11、--no-waiver FAIL 11 | PASS（实测） | 生成器 `--check` 实测：`PASS (strict=True errors=0 waived=11)` + `--no-waiver negative=11 FAIL` |
| 5 | 旧合同/SHA 未被改动 | PASS | commit 69af46a 纯增量（+517/-1）；唯一删除行是 AB2A 分派条件加 `and not ab2b_w2_marked`；旧 waived 语义零改动（W2 测试 `test_old_contracts_unchanged` 实测 AB2a/Probe-A/B8 不变） |
| 5 | W2 纳入 negative 测试 | PASS | W2 测试文件含 plan 负例/词负例/ELF 替换/arg slots 负例 + `--no-waiver` 负例；guard 测试文件无 W2 专属负例，经 W2 测试 subprocess 调用 guard 覆盖 |

## 2. 与 Q43 G1-G6 对账

- **G1（中★）远端 runner 不校验**：W2 持续存在（同上表 #3）。**SHA 取证**：`6cccfb7a793b13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986` =
  仓库副本 `tools/npu/out/xmnpu_kgraph_run`（179,896 B，int8 探针 manifest pin，见 `notes/xmnpu-int8-device-probe-audit.md:44`）；
  而 `notes/xmnpu-guard-review-v5safe.md:250`（2026-12-23 15:19）lead 锁下实测远端二进制 = `ae37d85a…`（171,072 B，
  与 v5 static8 PASS 窗口同一二进制），仓库副本"仅作信息记录（不推送/不使用）"。→ lead 记录的 6cccfb7a **未必等于当前设备二进制**。
  W2 用同一通用 runner（`--plan/--elf-dir/--in-file/--out-file` CLI 与探针无关），任何已审版本均可，但 runner 无法强制。
  **处置**：窗前沿锁重测设备二进制 SHA 并记录；不符/缺失 → fail-closed。
- **G2（低中）push/pull/rm 在 flock 外**：W2 同 Q43，接受。
- **G3（低）flock 无 -w**：W2 同 Q43，主机 adb timeout 封顶，接受。
- **G4（低）health 无型号/版本**：W2 同 Q43；B8 靠 lead 人工核对 M367FC/CP2A.260605.016，W2 窗时同样人工核对。
- **G5（低）undefined_rows 残留**：W2 **无此问题**（正确写 ["2".."7"]）。
- **G6（低）push 后无远端 SHA 复核**：W2 同 Q43，接受。

## 3. W2 特有风险

1. **dispatch×B box8 行语义未验证**：dispatch=2 + B box8（rows=8/0x4000）组合是首次真机探针；rows 2..7 未定义，仅 row0/row1 被比较。
2. **B 窗口 0x8000 为推断**：复用 B8 冻结字 48（0xD2000F0100008000）的 immediate，非字段解码确认；若 immediate 语义与窗基址假设不符，row 映射可能错位。
3. **只验证 4096B**：out[0:4096]（C row0+row1）之外 12288B 不比较；B rows1..7 的 canary 不单独校验（落入 garbage_or_other 诊断），无法区分"row1=3*B_r 偏移"与"完全垃圾"。
4. **wrap 歧义 / sentinel 对 FMA 无区分力**：sentinel 值无法区分 FMA 与两步舍入（notes §6 已述）；row1=3*B0 但 row0 不匹配或 wrap 歧义为独立判读行。
5. **文档计数不一致**：runner RESULT_MATRIX 5 条 vs notes §4/生成器 6 条（低危，建议后续对齐）。

## 4. 复现命令（主机/离线，TMPDIR 设 /vol1）

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/qwen_ab2b_w2_safety"
PY="/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python"   # worktree 无 mlvenv（gitignored），用主仓 venv
# guard 测试需 artifacts ELF 夹具（gitignored，worktree 缺）→ 临时只读 symlink 主仓 artifacts，跑完 unlink 清理
ln -s "/vol1/1000/DeepSeek 工作区/小米Pad项目/artifacts" artifacts
TMPDIR="$PWD/.tmp" "$PY" -m unittest tools.test_xmnpu_guard            # 214
TMPDIR="$PWD/.tmp" "$PY" -m unittest tools.test_xmnpu_p2_tma_probe_w2  # 18
unlink artifacts
TMPDIR="$PWD/.tmp" "$PY" tools/xmnpu_p2_tma_probe_w2.py --emit --out-dir .tmp/w2_emit
TMPDIR="$PWD/.tmp" "$PY" tools/xmnpu_p2_tma_probe_w2.py --check --out-dir .tmp/w2_emit
TMPDIR="$PWD/.tmp" "$PY" tools/xmnpu_p2_tma_probe_w2_run.py --check --art-dir .tmp/w2_emit
TMPDIR="$PWD/.tmp" "$PY" tools/xmnpu_p2_tma_probe_w2_run.py --dry-run --art-dir .tmp/w2_emit
TMPDIR="$PWD/.tmp" "$PY" tools/xmnpu_p2_tma_probe_w2_run.py --run --art-dir .tmp/w2_emit  # 无 confirm → REFUSED exit 3
rm -rf .tmp
# 可选 QA（主仓基线；W2 diff 不触编译器工具，无 QA 项跑 xmnpu_guard.py）
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目" && tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
```

## 5. 测试实数（本审计实际运行）

| 项 | 结果 | 备注 |
|---|---|---|
| `tools.test_xmnpu_guard` | **214/214 OK**（20.3s） | 需 artifacts ELF 夹具；临时 symlink 主仓，跑完清理，未提交链接 |
| `tools.test_xmnpu_p2_tma_probe_w2` | **18/18 OK**（1.96s） | 自包含 tmpdir，无夹具依赖 |
| 生成器 `--emit` | exit 0 | ELF/plan/input/expected SHA 与钉扎一致 |
| 生成器 `--check` | exit 0 | `PASS strict waived=11` + `--no-waiver negative=11 FAIL` |
| runner `--check` | exit 0 | `PRECHECK: PASS`（guard strict waived=11） |
| runner `--dry-run` | exit 0 | 输出含 flock/timeout 30 行；**未调 adb/su、未建 evidence 目录**（实测无 20261229 时间戳目录） |
| runner `--run`（无 confirm） | exit 3 | `REFUSED: --run requires --confirm-window`，preflight/adb 之前拒绝 |
| QA（主仓基线） | **26/26 PASS**（34.1s） | 验证基线工具链健康；W2 diff 不触编译器工具 |

夹具依赖：仅 guard 测试需 artifacts ELF corpus（worktree 无，gitignored）；用临时只读 symlink 主仓 artifacts，跑完 `unlink` 清理，未提交任何链接；主仓 artifacts 未被写入（QA 日志为主仓 gitignored 输出）。

## 6. 遗留问题

1. **G1 中危**：窗前沿锁重测设备 runner 二进制 SHA（`ae37d85a…` vs 仓库副本 `6cccfb7a…` 需澄清）并记录；不符/缺失 fail-closed。
2. lead 记录的 device runner SHA `6cccfb7a…` 应更正为锁下实测值（或注明为仓库副本 pin）。
3. runner RESULT_MATRIX（5 条）与 notes §4/生成器（6 条）计数对齐（低危，后续提交）。
4. G2/G3/G4/G6 低危缺口与 Q43 一致，窗时人工核对型号/版本/boot_id、无并发任务、单窗、窗后核证据。
5. 本审计未触设备；所有真机判读（dispatch×B box8 行语义、B 窗 0x8000 immediate 假设）待唯一单窗验证。
