# AB2 探针设备 runner 静态安全审计

- 日期：2026-12-29 ｜ 审计者：local-qwen4-ab2b-safety（Qwen 子代理）
- 工作树：`.worktrees/qwen_ab2b_safety`，分支 `qwen/p2-ab2b-safety-audit`，基线 `cf7dcee`
- 方法：**静态、只读、未触设备**（无 adb/su/push/runner --run）。仅主机只读运行了 M8N runner 的 `--check`（见 §5）作为 preflight 证据。
- 目的：为接下来 W2/M8N 唯一单窗把关；核对 AB2 探针 runner 的设备安全不变量（AGENTS.md §2/§7 红线）。

## 审计读取的文件（只读）

- 共享安全模块：`tools/xmnpu_p2_gemm_static_device.py`（device_health/_run_script/flock/timeout 模板）。
- 探针 runner：`tools/xmnpu_p2_tma_probe_a_run.py`、`tools/xmnpu_p2_tma_probe_ab2b_run.py`、`tools/xmnpu_p2_gemm_ab2_run.py`（AB2a）；旧 `tools/xmnpu_p2_gemm_ab_run.py`/`_ab1_`/`_ab1b_`/`_e1_vmem_loop_run.py`（同骨架，非重点）。
- runner 内核参数/退出码：`tools/npu/src/xmnpu_kgraph_run.cpp`（--plan/--elf-dir/--in-file/--out-file/--iters/--reuse/--timing；usage→2、rt_init→3、成功→0、die→exit 1）。
- 离线测试：`tools/test_xmnpu_p2_tma_probe_a_run.py`（门控/锁/超时/判读覆盖）。
- 笔记：`notes/xmnpu-runner.md`、`notes/xmnpu-p2-ab2b-b8-implementation.md` §9 单窗、`notes/xmnpu-p2-tma-probe-a.md`、`notes/xmnpu-p2-ab2b-c8.md`（阻塞）、`notes/xmnpu-guard-review-reduceprod-device.md:103`（runner 二进制不校验的已知限制）。
- 新工作树（只读）：`.worktrees/ds_ab2b_m8n/tools/xmnpu_p2_tma_probe_m8n.py`+`_run.py`+artifacts；`.worktrees/ds_ab2b_w2/tools/xmnpu_p2_tma_probe_w2.py`（仅生成器）。

## 0. 结论摘要

四个已提交探针 runner（Probe-A / AB2a / AB2b-B8，及旧 AB0/AB1/AB1b/E1）共享同一安全骨架
（`tools/xmnpu_p2_gemm_static_device.py` 的 `device_health`/`_run_script`/flock/timeout 模板）。
10 项不变量中 **7 项 PASS、3 项部分/GAP**；**无"会直接违反 §2 红线"的硬缺陷**（无 remount/系统分区/系统属性/SELinux/系统库改动、无用户数据访问、单窗+持锁+超时+异常即停齐备）。

按严重度 GAP（★=上真机前必须处理）：

- **G1（中·★）远端 runner 二进制不推送/不校验**：探针 runner 调 `../xmnpu_kgraph_run`，但不检查其存在/可执行/SHA。缺失→rc=127 fail-closed（安全但误归因、浪费窗）；陈旧/异版→用未验证二进制跑窗。已知限制见 `notes/xmnpu-guard-review-reduceprod-device.md:103`（"runner 不推送、不校验这个二进制，须 lead 确认 SHA/来源"）。
- **G2（中低）mkdir/push/pull/rm 在 flock 之外**：仅 runner 执行在 `.devlock` 内；AGENTS.md §2 要求推文件/短命令也串行。单窗+无并发任务时可接受，但属缺口。
- **G3（低）flock 阻塞无 `-w`**：设备侧等锁无界；主机 adb timeout 50s 封顶连接，远端 sh 随会话结束消亡，风险低。
- **G4（低）device_health 无型号/版本/电量/温度**：仅 boot_id+root+uptime；B8 靠 lead 人工核对 M367FC/CP2A.260605.016（记录于 `notes/xmnpu-p2-ab2b-b8-implementation.md` §9）。
- **G5（低）M8N `undefined_rows` 残留**：`ds_ab2b_m8n/tools/xmnpu_p2_tma_probe_m8n_run.py:261` 仍写 `["1".."7"]`（B8 复制残留），但 M8N 全 8 行比对——仅证据元数据误导，不影响判定。
- **G6（低）push 后无远端 SHA 复核**：主机尺寸+SHA 钉扎 + adb 长度校验已缓解。

就绪度：**AB2a/Probe-A/B8 已上机 PASS**（窗已消耗，重跑需新批准）；**M8N 结构就绪但全部未提交（WIP，待审）**；**W2 无 runner/无 artifacts（待审/未就绪）**。
建议：**阻止 M8N/W2 排窗**直至就绪（见 §3 清单）；AB2a/Probe-A/B8 模式安全，无需阻止。

## 1. 不变量逐项表

共享模块 `tools/xmnpu_p2_gemm_static_device.py`：DEVICE:78、DEV_ROOT:79、DEV_LOCK:80、LIB_PATH:81、EXPECTED_BOOT_ID:83、TIMEOUT_S:84、`_run`:574-583、`adb`:586-587、`device_health`:963-983、`_check_transition`:993-1009、`_run_script`:1024-1042、`run_once`:1071（旧 runner 用）、`main`:1302。

| # | 不变量 | 代码位置 | 结论 | 风险/说明 |
|---|--------|----------|------|-----------|
| 1 | 默认不触设备（fail-closed；--check/--dry-run 无 adb；serial 明确） | Probe-A `main`:435-441（--run 无 --confirm-window→rc=3）；B8:498-502；M8N 同构；`adb`:586-587 `["adb","-s",DEVICE]` | **PASS** | --check/--dry-run 路径无 adb 调用；serial 显式。注：Probe-A/AB2a 无 --dry-run（B8/M8N 有）。 |
| 2 | 单窗纪律（一次、无重试/换 variant；窗口/时间戳唯一；异常即停） | Probe-A `run_once`:217-417（evidence 存在→RuntimeError:224-225；FROZEN:406-415）；attempts=1 硬编码 | **PASS** | 无自动重试/循环变体；timestamp 唯一+evidence 覆盖被拒；任何失败→FROZEN+停。 |
| 3 | 设备健康与身份（boot_id/root/型号/版本/电量前后比对；su -c id；异常即停） | `device_health`:963-983（boot_id==EXPECTED_BOOT_ID、uptime 单调、`su -c id` 含 uid=0）；`_check_transition`:993-1009 | **部分** | boot_id 钉扎前后比对+root+uptime=PASS 部分；**G4**：无型号/版本/电量/温度（B8 靠 lead 人工核对，§9 记录）。 |
| 4 | 持锁（`.devlock` flock；锁内单任务；不绕过） | `_run_script`:1024-1042（`exec 0< DEV_LOCK \|\| exit 91`、`flock -x 0 \|\| exit 92`） | **部分** | runner 执行在 flock 内=PASS；**G2**：mkdir/push/pull/rm 在锁外；**G3**：flock 阻塞无 `-w`。锁文件缺失→exit 91 fail-closed（安全）。 |
| 5 | 超时与挂死保护（每步/整窗 timeout；无 unprotected adb/su；退出码处理） | `_run`:574-583（默认 30，TimeoutExpired→124）；push/pull/cleanup timeout=60；runner `su -c` timeout=50；设备侧 `timeout 30` 包 runner | **PASS（带注）** | 所有 adb 有 timeout；**G3**：flock 等待本身设备侧无界（主机 50s 封顶连接）。 |
| 6 | 写入边界（仅 `/data/local/tmp/fsr4_npu/...` 与 `/tmp` 专属；无 remount/系统分区/属性/SELinux/系统库；无越权/用户数据） | `_run_script`:1024-1042（仅 DEV_ROOT/xmnpu/<唯一ts> 下 mkdir/push/rm）；LIB_PATH:81 只读搜索路径；`su -c` 仅 `id`+`sh <脚本>` | **PASS** | 无 remount/setprop/SELinux/系统库改动；无用户数据访问；这些 runner 只用 `/data/local/tmp`（未用 `/tmp`，均在允许内）。 |
| 7 | 清理与证据（远端清理；本地 result/evidence 含 out sha/expected/boot_id 前后/健康/exit/耗时；清理失败上报不吞） | Probe-A cleanup finally:384-403（失败→ok=False/failed_at=cleanup）；result.json:405；FROZEN:406-415；sha256sums:416 | **PASS** | finally 必清理；清理失败上报；证据完整。 |
| 8 | Runner/二进制前置（远端 runner 存在/可执行/预期 SHA；缺→fail-closed；plan/ELF/IO 长度+SHA 校验） | 主机 artifacts 尺寸+SHA 钉扎 Probe-A `check_artifacts`:83-120、B8、M8N `PINNED`:64-71 | **部分** | 主机钉扎=PASS；**G1**：远端 runner 二进制无存在/SHA 前置（缺→rc=127 fail-closed 但误归因；异版→未验证二进制跑窗）；**G6**：push 后无远端 SHA 复核。 |
| 9 | 输出与判读（失败/部分/异常可判读；不把异常写为 PASS；不覆盖证据） | Probe-A `compare_output`:190-195（16384B 全量+前缀==expected+sha）；PASS 需 adb_rc==0∧runner_rc==0∧pull ok∧size∧逐字节∧sha | **PASS（带注）** | 异常无法写为 PASS；证据覆盖被存在检查阻止；**G5**：M8N undefined_rows 残留（仅元数据）。 |
| 10 | 其他（注入/路径空格、adb 多设备、并发、凭据/日志、set -e/错误吞掉、--no-waiver/guard 前置） | `shlex.quote`+timestamp 正则（Probe-A `validate_timestamp`:180-182）；`adb -s`；`run_guard`:129-150 需 `: PASS (strict=True errors=0` | **PASS（带注）** | 无注入/凭据；无 set -e 但每步 `\|\| exit NN`；guard strict PASS 前置（B8/M8N 各 waived=18 已评审，--no-waiver FAIL——runner 用 strict 模式允许已评审 waiver，lead 清单应注明）；**G2** 并发交叉引用。 |

## 2. Runner 对比与就绪度

| Runner | 文件 | 状态 | 关键差异 | 就绪度 |
|--------|------|------|----------|--------|
| AB2a | `tools/xmnpu_p2_gemm_ab2_run.py` | 已提交，已上机 PASS | 全 16384B 比对（`compare_output`:184-186）；复用 Probe-A ELF；无 --dry-run | 已验证（窗已消耗） |
| Probe-A | `tools/xmnpu_p2_tma_probe_a_run.py` | 已提交，已上机 PASS | 2048B 前缀比对；无 --dry-run；离线测试 `tools/test_xmnpu_p2_tma_probe_a_run.py`（222L）覆盖门控/锁/超时/判读 | 已验证（窗已消耗） |
| AB2b-B8 | `tools/xmnpu_p2_tma_probe_ab2b_run.py` | 已提交，已上机 PASS | 2048B；有 --dry-run:432-479；meta `device_verified=false`:125-126 | 已验证（窗已消耗） |
| M8N | `.worktrees/ds_ab2b_m8n/tools/xmnpu_p2_tma_probe_m8n_run.py` | **未提交（WIP）** | 全 16384B/8 节点（`compare_output`:209-214）；--dry-run:440-487；**G5** undefined_rows 残留:261；artifacts SHA 与 PINNED 一致；guard 已加 M8N 合同（未提交） | **待审/待提交** |
| W2 | （无 runner） | 仅生成器 `xmnpu_p2_tma_probe_w2.py` | 无 runner、无 artifacts | **待审/未就绪** |
| 旧 AB0/AB1/AB1b/E1 | `tools/xmnpu_p2_*_run.py` | 已提交 | 同骨架（共享 `run_once`:1071）；E1 有 `--count N` | 不在本次审计重点 |

## 3. Lead 单窗批准前检查清单（M8N/W2 适用）

1. 确认工作树/分支/commit：M8N 须**已提交** + 本地 QA + guard strict PASS（当前未提交，先派 ds 提交）。
2. **记录设备 runner 二进制 SHA**（`/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run`）与来源，确认与已审版本一致——关闭 G1。
3. 人工核对 `adb devices`/M367FC/系统版本/boot_id/`su -c id` uid=0——缓解 G4。
4. 确认窗期间**无并发设备任务**（或扩锁范围覆盖 push/pull）——缓解 G2。
5. 主机运行 `--check` 确认 preflight PASS（M8N 已验证 RC=0）。
6. （可选）`--dry-run` 核对计划命令/脚本/证据布局。
7. 单窗执行 `--run --confirm-window --timestamp <唯一>`；异常即停，保留证据。
8. 窗后核对 `result.json`/`FROZEN.json`/`sha256sums` 与 boot_id 不变。

## 4. 建议修复点（供 lead 派 ds，本审计不改代码）

- **F1（G1，优先）**：runner 执行前（锁内或 push 阶段）加 `test -x ../xmnpu_kgraph_run && sha256sum ../xmnpu_kgraph_run` 前置校验，或推送已审 runner 并校验 SHA；缺/不符→fail-closed。
- **F2（G2）**：将 mkdir/push/pull/rm 纳入 `.devlock`，或文档化"单窗期间无并发任务"为前提。
- **F3（G3）**：flock 加 `-w 30`（避免设备侧无界等待）。
- **F4（G4）**：`device_health` 增加型号/版本读取（电量/温度可选），异常即停。
- **F5（G5）**：修正 M8N `undefined_rows` 为 `[]`（全 8 行比对）。
- **F6（G6，可选）**：push 后远端 `sha256sum` 复核。

## 5. 审计版本与限制

- 审计基线 `cf7dcee`（本工作树）；M8N/W2 读取自各自工作树当时 HEAD（均 `cf7dcee` + 未提交 WIP），**审计到该版本**；W2 无 runner 标"待审"。
- 静态审计，未触设备、未运行 runner 内核；仅主机只读运行 M8N `--check`：`TMA PROBE-AB2b-M8N RUN PRECHECK: PASS`、guard `: PASS (strict=True errors=0 warnings=0 infos=0 waived=18)`、RC=0——证明 M8N preflight（artifacts 钉扎+生成器检查+guard 合同）端到端可用。
- 未验证设备侧 `.devlock` 是否预存在（缺失→exit 91 fail-closed，安全）。
- 本笔记为只读审计产物，未修改任何代码/runner；GAP 修复点仅供 lead 派 ds。
