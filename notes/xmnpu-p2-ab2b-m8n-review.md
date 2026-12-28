# P2-AB2b-M8N 分支主机侧独立复核（Q44）

- 日期：2026-12-29 ｜ 复核者：local-qwen4-m8n-review（Qwen 子代理）
- 工作树：`.worktrees/qwen_ab2b_m8n_review`，分支 `qwen/p2-ab2b-m8n-review` @ `283e60f`
  （= ds 实现 `b9b4aa5` + lead 修 undefined_rows `283e60f`）
- 方法：**静态只读复核 + 主机侧测试运行，不触设备**（无 adb/su/push/`--run`）。被审代码未修改；
  发现的 bug 只报告，由 lead 决定。
- 基线：Q43 审计笔记 `.worktrees/qwen_ab2b_safety/notes/xmnpu-ab2b-probe-runner-safety-audit.md`（只读）。

## 0. 结论摘要

M8N 分支（8 节点 × dispatch=1 共享 B box8、全 8 行 16384B oracle）**主机侧复核通过**：

- diff 复核：任务书列出的全部要点命中（§1）；旧合同/旧 generator/waiver 规则未被改动。
- 测试实数：M8N 16/16、AB2b-B8 17/17、Probe-A 17/17、guard 214/214（§2）。
- 产物：emit+check 确定性，6 项 SHA 全部与钉值一致；guard strict PASS waived=18、
  `--no-waiver FAIL 18`（设计预期，非缺陷）。
- runner：`--check` PRECHECK PASS；`--dry-run` 不调 adb/su；`--run` 强制 `--confirm-window`；
  单次无重试；flock+timeout；boot_id before/after；失败 FROZEN+证据保留；finally 清理。
- Q43 G1–G6：G5 已修（283e60f）、G1 由 lead 记录设备 runner sha 关闭；G2/G3/G4/G6 仍为
  已记录缺口（与 B8 同骨架，单窗纪律下可接受）（§5）。
- **可进入单窗**（待 lead+用户批准）；遗留风险见 §7。
- 发现 4 处非功能性问题（生成器 docstring 残留、断言名误导、笔记单测计数过时、guard 注释
  off-by-one），均不影响判定，见 §4。

## 1. diff 复核证据表

| 项 | 结论 | 证据 |
|---|---|---|
| 8 节点 × dispatch=1 | PASS | `AB2B_NODE_COUNT=8`、`AB2B_DISPATCH=1`、`AB2B_LAUNCH="block=512 dispatch=1 traversal=0 shared=0x20000"`；guard `_tma_ab2b_m8n_plan_node_check` 校验 node id n0..n7、dispatch=[1,1,1]、grid=[1,1,1]、traversal=0 |
| A/C subbuf 偏移 | PASS | `a<d>=ab+d*2048`、`c<d>=c+d*2048`（d=0..7）；guard 校验 subbuf 行与 buffer 尺寸（a/c≥2048、ab≥32768、c≥16384） |
| 共享 B box8 | PASS | `subbuf b ab 16384 16384`（`AB2B_B_OFFSET_IN_AB=16384`）；B box8=0x4000（512×8×4）；guard 校验 b_end≤shared |
| B 窗口 0x8000 | PASS（假设） | B 窗口 [0x8000,0xC000) 由 stock 0x2000 移走；A [0,0x800)、C [0x4000,0x4800)；窗口两两不重叠；**窗口立即数语义为推断，非字段解码**（实现笔记 §6.1） |
| 全 8 行 16384B oracle | PASS | `simulate_probe_ab2b` 逐步 f32 双舍入 k=0..7；expected 16384B；`compare_output` 要求 len==16384 逐字节 + sha 一致 |
| 192 词 K=8 body | PASS | prefix 55 + body 72（8 轮×8 词，无 FMA）+ suffix 44 + 21 NOP = 192；词级检查含禁词 d02/13、d4c/02、d54/02、exit@156、marker@54/127、A_f00@34、B_f00@49、C_window@153、C_f10@154；与 B8 逐词一致（`test_kernel_body_matches_b8_wordwise`） |
| 新合同 SHA 与 marker | PASS | 合同 `tma_probe_ab2b_m8k8_f32`(_plan)；marker `P2-AB2b-M8N`；ELF `fa430f55…`/plan `4293a675…`/input `b762a11c…`/expected `6a421aa8…`/meta `3a8f870f…`/SHA256SUMS `8ac1242b…` 全部与钉值一致（emit+check 与主仓 artifacts 交叉核验） |
| guard 新错误码均非豁免 | PASS | 8 码 `PLAN_AB2B_M8N_SHA/ELF_SHA/ARGS/TMA/U32/BUFFER/LAUNCH/LAYOUT` 全部入 `NONWAIVABLE_CODES` 且 report.hard |
| 旧合同/旧 generator/waiver 未改动 | PASS | `git show b9b4aa5` 仅改 5 文件；`xmnpu_p2_tma_probe_ab2b.py`/`_ab2b_run.py`/`xmnpu_p2_gemm_ab2.py` 未动；guard 5 行删除仅为 `_tp_check_gemm_ab2b_b8` 签名扩展（默认回退 B8 常量）+ AB2A 分支加 `not ab2b_m8n_marked` 条件；waiver 仍 18（ISA_CTRL×2+ISA_SYNC×16） |
| undefined_rows 修复（283e60f） | PASS | runner :61 `UNDEFINED_ROWS: list = []`、:262 `undefined_rows: list(UNDEFINED_ROWS)`；新测 `test_result_metadata_marks_all_rows_defined` 断言 `== []`；M8N 单测 16/16 |
| runner `--run` 强制 `--confirm-window` | PASS | :512-514 缺失 → REFUSED rc=3；模式互斥（--check/--dry-run/--run 多选 rc=2） |
| 单次无重试 | PASS | attempts=1、retry=False、variant_switch=False；evidence 目录已存在 → raise |
| flock+timeout | PASS | 远端脚本 `exec 0< .devlock` + `flock -x 0`（exit 91/92）+ `cd`（93）+ `timeout 30` runner + `echo RUNNER_RC`；主机 adb 均带 timeout |
| boot_id before/after | PASS | `SD.device_health()` 前后 + `SD._check_transition`；health_before 失败即 return（未建远端目录，无需清理） |
| 失败 FROZEN/证据保留 | PASS | 非 ok 写 `FROZEN.json`（variant/timestamp/failed_at/error/pins/note "no retry; triage offline"）；证据 result.json/runner.txt/guard_summary.txt/health_before.json/health_after.json/out.bin/sha256sums.txt/run script |
| 清理与远端 runner 调用 | PASS | finally `rm -rf remote_dir`；清理失败把 ok 翻 False；远端调用 `../xmnpu_kgraph_run --plan … --in-file ab:… --out-file c:…` |

## 2. 测试输出摘要（真实数字，主机侧）

| 命令 | 结果 |
|---|---|
| `unittest tools/test_xmnpu_p2_tma_probe_m8n.py` | **16/16 OK**（约 1.2s） |
| `unittest tools/test_xmnpu_p2_tma_probe_ab2b.py` | **17/17 OK**（约 0.7s） |
| `unittest tools/test_xmnpu_p2_tma_probe_a.py` | **17/17 OK**（约 0.7s） |
| `xmnpu_p2_tma_probe_m8n.py --emit --out-dir artifacts/xmnpu/p2gemm_static/ab2b_m8n` | emit 成功，6 产物 |
| `xmnpu_p2_tma_probe_m8n.py --check --out-dir …` | **AB2bM8N CHECK: OK**；guard `PASS (strict=True errors=0 warnings=0 infos=0 waived=18)`；`--no-waiver FAIL 18 as designed (waived=0)` |
| `xmnpu_p2_tma_probe_m8n_run.py --check --art-dir …` | **TMA PROBE-AB2b-M8N RUN PRECHECK: PASS** |
| `xmnpu_p2_tma_probe_m8n_run.py --dry-run … --timestamp 20261229_010000` | DRY-RUN 不调 adb/su；打印 remote_dir/evidence/pins/未来命令；未创建 evidence 目录 |
| `unittest tools/test_xmnpu_guard.py` | **214/214 OK**（24.9s，需主仓 artifacts fixtures 镜像） |

fixtures 说明：worktree 缺 gitignored `artifacts/`；按既有惯例以文件级只读 symlink 镜像主仓
`artifacts/`（`cp -rs`，167159 链接，约 3.4s）运行 guard 套件，结束后清理（不提交、未改动主仓）。
沙箱下 `TMPDIR=/vol1` 不可写，`tempfile.mkdtemp` 自动回退 `/tmp`（对结果无影响）。

## 3. 合同 / SHA / waiver

- 合同：`tma_probe_ab2b_m8k8_f32`（ELF）/ `tma_probe_ab2b_m8k8_f32_plan`（plan）；marker
  `P2-AB2b-M8N`；`device_verified=false`。
- 6 项产物 SHA 与钉值一致（§1 表）；主仓 `artifacts/xmnpu/p2gemm_static/ab2b_m8n` 交叉核验一致
  （ds 产物 = 本分支确定性输出）。
- waiver=18：`ISA_CTRL_UNVERIFIED`×2 + `ISA_SYNC`×16（reviewed P1 addition）；`--no-waiver`
  FAIL 18 为设计预期（policy-only d4c/06×2 + d60×16），非缺陷。
- guard plan 语义行 **27 行**精确匹配（buf ab + 8×A subbuf + subbuf b + buf c + 8×C subbuf +
  8×node，已用 `_ab2b_m8n_expected_plan_lines` 实测计数）；`REVIEWED_P1_ELF_SHA256` 新增 M8N ELF 条目。

## 4. 发现（非功能性，只报告未修改）

1. **生成器 docstring 残留**：`tools/xmnpu_p2_tma_probe_m8n.py:27` "A[0,k] = 2^k for k=0..7
   (rest zero)" 与 `:32` "Only C row 0 (2048 B) is defined and compared" 为 B8 时代残留，与实际
   实现（A[d,k]=2^(d+k)、全 8 行 16384B）矛盾；meta/notes 均正确。建议后续修正。
2. **断言名误导**：`tools/xmnpu_p2_tma_probe_m8n.py:677` 键名 `"B_below_C_window"`，但断言为
   `AB2B_B_WINDOW_END(0xC000) > AB2B_C_WINDOW_START(0x4000)`（B 实际在 C 之上）；不重叠由
   `windows_pairwise_disjoint` 单独保证，无功能影响。
3. **笔记单测计数过时**：`notes/xmnpu-p2-ab2b-m8n.md:49,89` 写 "15 个离线单测 / 15/15 OK"，
   283e60f 后实为 16（新增 undefined_rows 测试）。
4. **guard 注释 off-by-one**：`tools/xmnpu_guard.py:1768,12145,12327` 注释写 "28 lines"，实际
   `_ab2b_m8n_expected_plan_lines`=27 行。仅注释。

以上均不影响判定或安全；是否修复由 lead 决定。

## 5. Q43 G1–G6 对账

| GAP | Q43 严重度 | M8N 状态 |
|---|---|---|
| G1 远端 runner 二进制不推送/不校验 | 中 ★ | **由 lead 记录关闭**：设备 runner sha `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`（同 B8 模式）。代码级缺口仍在：M8N runner 无 `test -x`/`sha256sum` 对 `../xmnpu_kgraph_run` 前置校验（缺 → rc=127 fail-closed 但误归因） |
| G2 mkdir/push/pull/rm 在 flock 之外 | 中低 | **仍在**（与 B8 同骨架）：仅 runner 执行在 flock 内；单窗无并发前提下可接受（Q43 §3.4） |
| G3 flock 无 `-w` | 低 | **仍在**：:185 `flock -x 0` 无 `-w`；主机 adb timeout 50s 封顶连接，风险低 |
| G4 device_health 无型号/版本/电量/温度 | 低 | **仍在**：`SD.device_health()` 仅 boot_id+root+uptime；lead 人工核对（Q43 §3.3） |
| G5 undefined_rows 残留 | 低 | **已修**（283e60f）：`UNDEFINED_ROWS=[]` + 新测；16/16 |
| G6 push 后无远端 SHA 复核 | 低 | **仍在**：主机钉扎 + adb 长度校验已缓解 |

## 6. 是否可进入单窗

**可进入单窗**（待 lead+用户批准）。依据：离线实现与静态验证完成、全部单测与旧合同回归通过、
guard 合同已注册且 strict PASS、preflight PASS、dry-run 干净、单窗纪律（confirm-window/flock/
timeout/单次/FROZEN）齐备。单窗应使用 `artifacts/xmnpu/p2gemm_static/ab2b_m8n/` 固定产物，比较
16384B 全输出；若设备行为与 oracle 不符，停止并按 D2000F01/B box8/K-offset 假设逐项做最小诊断，
不猜测 f00/f10、不新增 waiver。

## 7. 遗留风险

1. B d2000f01 窗口立即数语义为推断（窗口 0x2000→0x8000 搬运是待测假设），非字段解码。
2. B box rows=8 + P2/P3 tensor rows=8 + dispatch=1 是未验证的硬件组合（设计目标即探测该组合）。
3. A[d,k] 在字节偏移 4k 的 T=9 标量 load 仅在本族 AB2a 的 offset 0 验证过（K=8 标量偏移是新的）。
4. 8 节点共享只读 B、无 deps；运行期调度顺序/并发不由 runner 强制（结果按行独立，理论上顺序无关）。
5. f00/f10 未解码、无 C box>1（M8N 以 8 节点 box1 A/C + box8 B 绕过）。
6. 本阶段未上设备，无真机输出/误差数据；`device_verified=false`。

## 8. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/qwen_ab2b_m8n_review"
PY="/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python"
$PY -m unittest tools/test_xmnpu_p2_tma_probe_m8n.py       # 16/16
$PY -m unittest tools/test_xmnpu_p2_tma_probe_ab2b.py      # 17/17
$PY -m unittest tools/test_xmnpu_p2_tma_probe_a.py         # 17/17
$PY tools/xmnpu_p2_tma_probe_m8n.py --emit --out-dir artifacts/xmnpu/p2gemm_static/ab2b_m8n
$PY tools/xmnpu_p2_tma_probe_m8n.py --check --out-dir artifacts/xmnpu/p2gemm_static/ab2b_m8n
$PY tools/xmnpu_p2_tma_probe_m8n_run.py --check --art-dir artifacts/xmnpu/p2gemm_static/ab2b_m8n
$PY tools/xmnpu_p2_tma_probe_m8n_run.py --dry-run --art-dir artifacts/xmnpu/p2gemm_static/ab2b_m8n --timestamp 20261229_010000
$PY -m unittest tools/test_xmnpu_guard.py                  # 214/214（需主仓 artifacts 镜像）
```

本笔记为只读复核产物，未修改被审代码；bug 仅报告（lead 决定）。