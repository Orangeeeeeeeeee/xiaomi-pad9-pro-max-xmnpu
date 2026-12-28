# AB2b-W4a P2 修复（Q53 安全审计三项）

纯主机离线修复；未触设备、未 push。分支 `ice/p2-ab2b-w4a-p2fix`，基线 main `c45838b`。
仅改 `tools/xmnpu_p2_tma_probe_w4a_run.py`、`tools/test_xmnpu_p2_tma_probe_w4a.py`，新增本笔记；未改共享文件、未改 `notes/xmnpu-p2-ab2b-w4a.md` 既有设备结果。冻结合同、ELF/plan/input/expected、pins/SHA、guard 规则与 waiver 均未变（`--check` 重算一致，11 项 waiver 不变）。

## 三项修复

1. **前置失败标签**：`_run_script` 中 91（打开 `.devlock`）、92（flock）、93（cd）失败分支现在先 `echo RUNNER_RC=<rc>` 再 `exit <rc>`；91 用 `command exec 0< ... ||`（POSIX `sh` 下 `exec` 重定向失败会直接退出不执行 `||`，已用 host sh/dash/bash 验证）。94（runner 缺失）/95（SHA 不符）语义保留。`run_once` 解析后新增前置分支：91/92 exit → `failed_at=lock`，93 → `failed_at=precheck`，无 `RUNNER_RC` 且无 `LOCK_ACQUIRED` → `failed_at=lock`；这些分支 `classification=null`、`rows=null`、`ok=false`、不 pull、不清理远端、写 `FROZEN.json`，不再误标 `oob_hang` 或 `remote_runner_sha`。94/95 保持 `failed_at=remote_runner_sha` 但 `classification=null`，错误文本带 `RUNNER_RC`/missing/mismatch。超时 124 仍为 `failed_at=runner`、`classification=oob_hang`（runner 已持锁跑内核挂死，语义不变）。
2. **死代码**：删除 runner 未使用的 `VALID_OUTPUT_BYTES`（无外部调用）；`classify_output(got, expected)` 去掉未使用 `short_ok` 参数（全部调用点同步）。生成器的冻结 `W4A_VALID_OUTPUT_BYTES=16384`（meta/合同字段）保留；`W4A_CLASSIFICATIONS` 枚举未变。
3. **负例测试**：W4a 测试 34→**46**（+12），覆盖 health_before 失败（断言 0 次 adb 调用）、boot_id 不符、health_after 失败、transition 异常（boot_id 变化/uptime 回退/root 丢失）、runner SHA 不符(95)/缺失(94)、锁 91/92/93、无 `RUNNER_RC` 无锁、脚本前置回显与 `sh -n`、死代码清理回归。断言 fail-closed、`FROZEN.json` 存在、无 `out.bin`、不 pull、不产生 PASS、分类/失败标签正确；原有 34 项全部保留（`test_run_script_shape` 两处旧脚本字符串断言按新形态同步更新）。

## 验证（均用 `tools/mlvenv/bin/python`，TMPDIR=`/tmp/w4a_p2fix_tmp`，`PYTHONDONTWRITEBYTECODE=1`）

- `tools/test_xmnpu_p2_tma_probe_w4a.py`：**46/46 OK**（13.7s）
- `tools/test_xmnpu_p2_tma_probe_w3.py`：**30/30 OK**；`tools/test_xmnpu_p2_tma_probe_w2.py`：**18/18 OK**；`tools/test_xmnpu_guard.py`：**214/214 OK**
- `tools/xmnpu_p2_tma_probe_w4a.py --check`：rc=0，`AB2bW4a CHECK: OK`；guard strict `PASS waived=11`，`--no-waiver` 负例 `FAIL errors=11`（内部验证）；SHA/frozen pins 一致
- runner `--check`：rc=0 `PRECHECK: PASS`；`--dry-run`：rc=0（NO ADB）；`--run` 无 `--confirm-window`：rc=3 `REFUSED`；未调用 adb/su
- `artifacts/xmnpu/qa/run_local_tests.py`：**26/26 PASS**（39.1s）
- host 执行生成的脚本验证 91 路径：输出 `RUNNER_RC=91`、rc=91、`sh -n` OK（未触设备）
- 冻结产物 SHA（与 main 只读夹具一致，未变）：ELF `1b34824c…`、plan `c1a98975…`、input `379fd698…`、expected `66878cb4…`、meta `3d7a8973…`、SHA256SUMS `f462add7…`

## 未变合同 / 残余风险

- 未变：W4a ELF/plan/input/expected/meta/pins、5 项冻结 SHA、guard 合同与 11 项 waiver、W4a 分类枚举、exit 94/95 语义、W2/W3/M8N 产物与合同；未写设备、未 push、未 ff main。
- 残余：负例经 mock adb 与 host `sh` 验证，未在设备 mksh 上实跑 91/92/93（受离线约束）；建议 R121 真机窗口首次运行前用 `--check`/`--dry-run` 复核，若设备上出现 `RUNNER_RC=91/92/93` 现可如实定位为锁/前置失败。临时只读 symlink 夹具与 TMPDIR 在提交前清理。
