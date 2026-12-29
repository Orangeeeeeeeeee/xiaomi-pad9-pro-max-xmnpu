# Q53：AB2b-W4a 单窗前独立安全审计

> **2026-12-29 更正注（Q105/Q110/Q111，R139 集成）**：本笔记含历史阶段判断；其中“M8N 生产默认/安全默认/推荐 M8N 生产化”等表述以 Q105/Q110 为准更正为：M8N 为已设备验证的**探针专用/opt-in 生产替代候选**（未接 IR/lowering/CLI，非当前生产默认）；通用 GEMM 默认仍 **Route A**。AB2b 全解/P0-B2' 未验证；Gate M2 未达成不变。

- 审计：本地 Qwen 子代理（只读、主机离线、不触设备、不改代码、不 push）
- 工作树 `.worktrees/qwen_ab2b_w4a_audit`，分支 `qwen/p2-ab2b-w4a-safety-audit`，基线 `5965ffb`
- 依据：Q52 预审 `b1d8b5c` §6 十二条；W4a 设计 `9805ad4`；Q50 `d617f5b`；Q51 `8efbfd2`
- 环境：临时只读 symlink 主仓 `tools/mlvenv`、`artifacts`、`tools/fsr4/tests`、`tools/npu/out`（gitignored，跑完删除）；TMPDIR=`/tmp/q53_audit_tmp`（`/vol1` 根不可写）；全程无 adb/su、无设备接触。

## 结论

**有条件批准单窗**；**无代码级阻断（无 P0）**。W4a 实现与 Q50/Q51 核算、设计口径一致，guard/生成器/runner 全部 fail-closed，旧合同无回归。窗前必做见 §4。

## 1. 实跑证据（fixture 齐全环境）

| 命令 | 结果 |
|---|---|
| `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` | **214/214 OK**（33.0s，rc=0） |
| `… tools/test_xmnpu_p2_tma_probe_w4a.py` | **34/34 OK**（6.6s，rc=0） |
| `… tools/test_xmnpu_p2_tma_probe_w2.py` | **18/18 OK**（1.9s，rc=0） |
| `… tools/test_xmnpu_p2_tma_probe_w3.py` | **30/30 OK**（4.4s，rc=0） |
| `… tools/xmnpu_p2_tma_probe_w4a.py --check` | PASS strict waived=11；`--no-waiver` 负向 FAIL 11；字节级重生成比对 OK |
| `… tools/xmnpu_p2_tma_probe_w4a_run.py --check` | PRECHECK PASS errors=0 waived=11（rc=0） |
| `… --dry-run` | PASS，打印脚本/钉扎/证据清单，**无 adb/su、不建证据目录** |
| `… --run`（无 `--confirm-window`） | **REFUSED rc=3**，未触设备、未建证据目录 |
| `xmnpu_guard.py plan <旧合同>` ×5 | AB2a waived=**11**、B8 **18**、M8N **18**、W2 **11**、W3 **11** —— 全部未回归 |

产物 6 文件 SHA 实测全部等于钉扎值（ELF `1b34824c…`、plan `c1a98975…`、input `379fd698…`、expected `66878cb4…`、meta `3d7a8973…`、SHA256SUMS `f462add7…`）。

## 2. 十二条逐项验证（Q52 §6）

1. guard 全套 214/214 于 symlink 环境实跑通过（上表）。
2. 旧合同逐字节不变：生成器 `--check` 重生成比对 OK；5 旧合同 guard PASS 且 waiver 数不变（上表）。
3. runner SHA 门**真在持锁内**：`_run_script`（`tools/xmnpu_p2_tma_probe_w4a_run.py:225-260`）先 `exec 0< DEV_LOCK`(:230)→`flock -x 0`(:231)→`echo LOCK_ACQUIRED=1`，**之后**才 `sha256sum`(:240-246)；缺失 exit **94**(:235-239)、不符 exit **95**(:244-246)；Python 侧 `sha_gate_ok = runner_sha_ok and lock_acquired`(:586-587)，`recorded_only=False`(:473) 硬编码；pin `6cccfb7a…`(:73-74) 与 lead 锁内实测一致。
4. boot_id 钉扎 `:526-531`（`health_before.boot_id != EXPECTED_BOOT_ID` → fail）；health `:521-525` fail-closed；health_after `:624-635`（`!ok` 或 transition → `failed_at=health_after`）；`SD._check_transition`(`tools/xmnpu_p2_gemm_static_device.py:993-1009`) 检 boot_id 变化/uptime 回退/root 丢失。**独立探针**（monkeypatch `SD.device_health`/`SD.adb`，41/41 PASS）实证：health 失败与 boot_id 不符时 **零 adb 调用**即 fail-closed；SHA 不符/缺失/未持锁、timeout rc=124→`oob_hang`、transition 三态均 fail-closed。补上 Q52 指出的"W4a 单测仅 mock 健康路径"缺口（建议落入测试套件，见 §3 P2）。
5. dispatch=8 钉扎：生成器 `W4A_DISPATCH=8`(`tools/xmnpu_p2_tma_probe_w4a.py:90`)、launch 行 `block=512 dispatch=8 traversal=0 shared=0x20000`(:104-105，:261 校验)；guard `PLAN_AB2B_W4A_LAUNCH` 不可豁免（`tools/xmnpu_guard.py:1822`，结构门 :12751-12765 校验 block/dispatch/grid/traversal/shared）。
6. marker 路由 `tools/xmnpu_guard.py:14060-14129`：`ab2b_w4a_marked`（plan_sha==pin **或** marker in text，:14060-14061）**先判**；W3 分支 `not ab2b_w4a_marked`(:14080)、W2 `not w4a and not w3`(:14102)、AB2A `not w4a`(:14129)；marker+SHA 不符 → hard `PLAN_AB2B_W4A_SHA`(:13219-13229)。无 marker 的 W4a plan 落 W2 分支并失败（生成器 :361 强制 marker）。
7. 8 个不可豁免码注册 `NONWAIVABLE_CODES`（`tools/xmnpu_guard.py:1816-1823`：SHA/ELF_SHA/ARGS/TMA/U32/BUFFER/LAUNCH/LAYOUT）；`--no-waiver` 负向实测 FAIL 11。
8. expected `66878cb4…`/16384B 与 `undefined_rows=[]` 三处一致：生成器(:97,:163,:427,:582)、meta.json（compare_bytes=16384、undefined_rows=[]）、runner(:63,:164-165,:478)。
9. 全量比较：`compare_output`(:399-404) 要求 `len(got)==16384` 且 `got[:16384]==expected` 且 sha==pin；result `compare_range="out[0:16384]"`(:477)；C 缓冲 16384B=8 行全比较。
10. 分类器 `classify_output`(:342-396) 逐行 d=0..7（每行 2048B），截断→`missing_row`，全零→`zero_row`，NaN/Inf→`garbage_or_nan`，逐字节→`h1_exact`，否则 `row_mismatch`；聚合 fail-closed（默认非 H1）；d=7 为安全关键行，无部分 PASS 路径（`all_match` 需 8 行全 H1）。
11. FROZEN/cleanup/证据：mkdir 非 `-p`(:536)、`cleanup_needed` 仅 mkdir 成功后置位(:540)、cleanup 路径前缀校验(:673-676)、cleanup 失败→`ok=False`(:685-695)；失败写 `FROZEN.json`(:696-706)；证据已存在→RuntimeError(:456-457) 不误删；`sha256sums.txt`(:407-420) 含 6 产物+证据文件；result.json 字段（attempts=1、retry=False、variant_switch=False、recorded_only=False）探针 C 实证。
12. `--check`/`--dry-run` 无 adb/su、不建证据目录（实跑确认 artifacts 仍 6 文件、无新 evidence 目录）；`--run` 必须 `--confirm-window`（rc=3）；多模式互斥 rc=2；远端路径 `REMOTE_RUNNER_PATH=DEV_ROOT/xmnpu/xmnpu_kgraph_run`(:67)、`REMOTE_RUNNER_REL=../xmnpu_kgraph_run`(:68) 与 lead 实测路径一致；`shlex.quote` 全程；timeout `TIMEOUT_S=30`(:60)+adb 50s；flock `.devlock`；证据目录唯一时间戳。

## 3. Findings（按严重度）

- **P0：无。** 无代码级阻断。
- **P1（残余风险，可接受）**：① P1 源行机制下 d=7 的 **14336B OOB 读**（行 8..14 越 ab 缓冲尾，读取末 ab+47104）——Q51§5 核算准确；kernel K=1 仅消费窗行 0、OOB 行载入不消费，风险仅可用性（fault/hang）；描述符声明 tensor 8 行倾向 clamp；W3 已证 2048B 越读无故障。缓解：timeout 30、flock、FROZEN、无重试、boot_id 钉扎。② `device_health`(`tools/xmnpu_p2_gemm_static_device.py:963-983`) **无型号/版本检查**（G4）——仅 boot_id/uptime/root；boot_id 为设备唯一且已钉扎，lead 预检确认 M367FC/CP2A.260605.016，可接受；建议后续补 `ro.product.model`/build 断言。
- **P2（非阻断，建议修）**：① 脚本 exit 91/92/93（锁打开/flock/cd 失败）不回显 `RUNNER_RC` → `runner_rc=None` → 分类被标 `oob_hang`、`failed_at=remote_runner_sha`（因 `sha_gate_ok` 需 `lock_acquired`）——**fail-closed 但标签误导**；建议脚本对 91/92/93 回显 `RUNNER_RC` 以准确分类。② `classify_output` 的 `short_ok` 参数未用（:343 死参数）；`VALID_OUTPUT_BYTES`(:64) 定义未用。③ W4a 单测仅 mock 健康路径（Q52 缺口）——本审计已用独立探针补验，建议将 boot_id/health/transition/SHA 负例落入 `test_xmnpu_p2_tma_probe_w4a.py` 作回归保护。

## 4. 窗前必做 / 设备预检确认

1. lead 单独批准 + `--run --confirm-window`（单窗、attempts=1、无重试/无变体切换）。
2. 设备预检（锁内）：`su -c id` uid=0、boot_id==`26dedf3e-08ea-45fa-84f7-a615a0c1101a`、远端 runner SHA 锁内重测==`6cccfb7a…`（179896B）、无并发任务。
3. 跑前 `--check`（strict PASS waived=11）+ `--dry-run` 复核；跑后核对证据目录 8 文件 + `result.json` 字段 + `health_after`/transition 干净。
4. 异常即停：任何 NaN/垃圾/row7 零/挂死/超时 → `oob_hang`/fail-stop FROZEN，**不得部分 PASS**，离线分析后再议。

## 5. 残余风险与接受条件

- 14336B OOB 读（P1）：接受条件＝timeout 30 + flock + FROZEN + 无重试 + boot_id 钉扎 + lead 批准；若 P1 风险不可接受，替代方案（设计 §42）：保留 M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）/ dispatch=4 分步（最大越界 6144B）/ W4b 机制探针解 P1/P2。
- health 无型号/版本：接受条件＝boot_id 钉扎 + lead 预检确认型号；后续补断言。
- 单测健康路径缺口：接受条件＝本审计独立探针已验 fail-closed；建议补测试。

## 6. R120 集成 / 后续注意

- 本笔记仅新增 `notes/xmnpu-p2-ab2b-w4a-safety-audit.md`，不改代码；P2 三项（脚本 91/92/93 回显、死参数清理、负例落测试）建议排入 R120 集成批或 W4b 前修复。
- W4a 通过后才可讨论 W4b（dispatch=8 K=8）；若 d=7 OOB 触发 fault/hang，按 §4.4 fail-stop 并转 W4b 机制探针。
- 集成时校准计数：guard 214、W4a 34、W2 18、W3 30、waiver AB2a 11/B8 18/M8N 18/W2 11/W3 11。

_审计完成：2026-12-29；只读、主机离线、无设备接触、无代码改动。_
