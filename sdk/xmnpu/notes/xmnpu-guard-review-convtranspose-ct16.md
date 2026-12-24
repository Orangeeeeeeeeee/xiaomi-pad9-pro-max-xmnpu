# P1 ConvTranspose stride1 单窗 runner / frozen artifacts 独立安全复核

- 日期：2026-12-24
- 复核：kc-guard3（独立复核，非作者）
- Tree：`tree-0660ddd2eb4d0074`；Task：Team `task-22`
- 复核对象：
  - `tools/xmnpu_p1_convtranspose_device.py`（901 行）
  - `tools/test_xmnpu_p1_convtranspose_device.py`（614 行，35 tests）
  - `artifacts/xmnpu/p1_convtranspose_static/case16x16x16_f16/**`
- 约束：**仅离线只读复核；未执行任何 adb/真机命令；未修改 guard/ELF/artifacts/runner/test；未 commit。** 本笔记是唯一新增文件。

## 1. 结论

**PASS（离线/主机侧复核通过，无阻断问题）。**

这不是真机 PASS：**未运行设备**。runner 的 `--check`、35 个 host tests、pin/guard/preflight 契约均通过；未发现新的未验证 ELF、新的 waiver、非法控制流或会未经 preflight 触设备的路径。建议在 lead 已批准且满足第 6 节前置条件时，**只执行一个冻结 case 窗口**；不得重试或切换变体。

## 2. 实际运行的命令与结果

```text
$ tools/mlvenv/bin/python -m py_compile \
    tools/xmnpu_p1_convtranspose_device.py \
    tools/test_xmnpu_p1_convtranspose_device.py
PY_COMPILE_OK                         # rc=0，无语法错误

$ tools/mlvenv/bin/python -m unittest -v \
    tools/test_xmnpu_p1_convtranspose_device.py
...
Ran 35 tests in 1.105s
OK                                    # 35/35；仅有 unclosed-file ResourceWarning
```

`--check`（host-only，无 adb）输出：

```text
== PLAN /.../case16x16x16_f16/plan.xkg : PASS (strict=True errors=0 warnings=0 infos=0 waived=42) ==
  waived summary:
    ISA_CTRL_UNCONFIRMED x9: ... [elf convSplitHW.elf]
    ISA_CTRL_UNVERIFIED x3: ... [elf convSplitHW.elf]; ... [elf demo_add_f16_add.elf]
    ISA_SYNC_UNVERIFIED x30: ... [elf convSplitHW.elf]; ... [elf demo_add_f16_add.elf]
== XNPU PREFLIGHT: PASS (strict=True, allow_waiver=True, fail_on_warn=False) ==
targets=1 (plans=1 elfs=2) unwaived_errors=0 unwaived_warnings=0 waived=42 missing=0 (unwaived=0)
  [PLAN] .../plan.xkg  sha=9388dc0e3c0f56c6  PASS  errors=0 warnings=0(u=0) waived=42 elf_refs=2 missing=0
  [ELF]  .../conv_raw/conv_16x16_c16_oc16_3x3_f16.elf  sha=1c11d990910eac79  PASS ... waived=31
  [ELF]  .../case16x16x16_f16/demo_add_f16_add.elf  sha=1a7f6db2734a7e87  PASS ... waived=11
CT16 CHECK PASS: pins + plan + io + guard/preflight strict (waived=42)
```

说明：`convSplitHW.elf` 的 guard 既有 corpus 解析命中 `artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf`，其 SHA 与本 case 的本地 `convSplitHW.elf` 完全相同（`1c11d990…`）；runner 实际 push 的是本地冻结文件，且 `PINNED` 已锁定其 SHA。

## 3. Pin / SHA / provenance

`PINNED` 有 **10** 个条目；artifact 目录实际有 **11** 个文件，另有 `meta.json`（不在 `PINNED` 中）。逐项计算均与模块表一致，`check_artifacts()` 返回 `[]`，`PINNED` 中无缺失。

| 文件 | size | sha256 |
|---|---:|---|
| `model.onnx` | 9512 | `5c68b3fbfa3bd5a6627e767a2b3144fe253f46f783666574d59c296435720124` |
| `plan.xkg` | 1488 | `9388dc0e3c0f56c635d9b493e08cd60c74f7d4ebdd59ace02a9a7ede9e47dd66` |
| `io_layout.json` | 1161 | `dc87d34fca80165b7b566e1fa9bbf148ee757439f4350eafba35b3a4e6caeb94` |
| `convSplitHW.elf` | 5168 | `1c11d990910eac79e1b238e7aef3fb4d125feeeb8cb9bcee6782200fafe3a5e8` |
| `demo_add_f16_add.elf` | 2600 | `1a7f6db2734a7e87596a990f70b5d79e9321f5ada41873c50c62850daf2b91db` |
| `consts/bias_y_fbaaa025.bin` | 12288 | `3be315a6d781d3f22963963d2e97b00922299996f217d73410a920eb54a6bb02` |
| `consts/s_conv_y__w.bin` | 8704 | `24737973cb36aa7a7d858d7bdfffb6dd15c0609d44bc092ddd70f74f42d3a5de` |
| `inputs/x.bin` | 14464 | `2d24e7285f7b8ed82ed593fb00c35bb337488440633facdcb708c0e2b997d37c` |
| `reference_y.npy` | 16512 | `839ba0e8bb345f2b16762d34159d3495ef4e8cab03e46b8d7288c9f92e715ea8` |
| `host_y.npy` | 16512 | `4b5b8e416f68bc033d27895db78050c2e7d75ba2cc85da7e096925f3aa2fa8ee` |
| `meta.json`（未在 PINNED） | 2891 | `5903550df2a9a94ac6173a33afc1cdace43b24f1d4559297c3c06ce8078967e1` |

- `ELF_BASELINES` 两 SHA 与 `PINNED` 一致；均为既有 stock baseline，不是新 ELF。
- `BASELINE_WAIVERS = 42`；`OUT_BYTES = 8192`；`ATOL = RTOL = 0.02`。
- 独立重算：`reference_y` 与 `host_y` 均为 `(1,16,16,16)` float32、有限；`max_abs = 0.003627300262451172`，`np.allclose(..., atol=0.02, rtol=0.02) = True`，与 `meta.json` 一致。`test_generate_reproduces_all_frozen_files` 通过（在临时目录重新编译/ORT/解释器后 10 个 pin 文件逐字节一致），说明生成流程可复现且不触设备。

## 4. Plan / IO / 输出契约

- plan 5 buffers / 2 nodes / 1 edge：
  - `n0_s_conv_y` → `convSplitHW.elf`，`convSplitHW`；
  - `n1_tile_add_f16` → `demo_add_f16_add.elf`，`DemoAddKernel`。
- 输入 `in_x` 14464B（payload 8192B + 零填充）、`bias_y_fbaaa025` 12288B、`s_conv_y__w` 8704B；中间 `s_conv_y` 12288B；输出 `v_y` 8192B。
- `io_layout`：x/y 逻辑布局 NCHW，物理 NHWC，f16 compute，`channel_pad=16`，shape `[1,16,16,16]`。
- spec：stride `[1,1]`、pads `[1,1,1,1]`、dilation `[1,1]`、group 1、output_padding `[0,0]`；输出 shape `[1,16,16,16]`。
- `_unpack_output` 要求输出物理字节恰好 `1*16*16*16*2 = 8192`，按 NHWC 解包、`[..., :16]` 转 NCHW；`compare_output` 要求 8192B、shape、finite、`atol/rtol=0.02` 全量比较。没有只比较子集或忽略尾部，写入的 8192B 全部参与比较。
- host 测试用 `FakeADB`/`mock.patch.object(R, "adb")`，没有真实 adb；`subprocess.run` 只用于本地 `sh -n` 语法检查和被 mock 的超时路径。`--check`/`generate_artifacts`/`test_real_guard...` 均不调用 adb。

## 5. Runner 安全 / 失败语义

| 要求 | 证据 | 结论 |
|---|---|---|
| preflight 失败不触设备 | `tools/xmnpu_p1_convtranspose_device.py:504-507` 在 `run_once` 内先 `preflight_problems`，失败即 raise；CLI 捕获返回 2。测试 `test_preflight_failure_refuses_before_device` 断言 adb 未调用。 | 通过 |
| 单 case / 冻结 pin | `--check` 固定 plan SHA、10 个 PINNED、io/meta 契约；无 `--reuse`、无 variant 参数；`run_once` 仅加载 `ART_DIR` 的计划、2 ELF、3 输入、1 expected。 | 通过 |
| 单次 / no retry | `run_once` 无循环；`:518-519` 固定 `retry=False, variant_switch=False`；`:579` 在真正 runner 前设 `attempts=1`；失败后写 FROZEN（`:675-683`）。测试覆盖 attempts/retry/无重试。 | 通过（见 F3） |
| lock / timeout 30 | `_run_script`（`:347-365`）生成 `exec 0< .devlock`、`flock -x 0`、`timeout 30 ../xmnpu_kgraph_run`；host 侧 adb 超时为 `RUNNER_TIMEOUT_S + 20`（`:581-583`）。 | 通过（见 F4） |
| 只写 DEV_ROOT 下临时目录 | `remote_dir_for`（`:134-136`）只返回 `/data/local/tmp/fsr4_npu/xmnpu/p1_ct16_<ts>`；`run_once` 在此 mkdir/push，finally `rm -rf`（`:654-673`）；不写系统分区、不改属性/boot。 | 通过 |
| 动态 boot_id / root / uptime | `device_health`（`:392-413`）每次读取 `/proc/sys/kernel/random/boot_id`、`/proc/uptime`、`su -c id`；`_check_transition`（`:416-431`）要求 boot_id 相同、uptime 单调、root 保留；无硬编码 expected boot id。 | 通过（见 F5） |
| 失败 FROZEN | `finally` 在 `not ok` 时写 `FROZEN.json`（`:675-683`），`result.json`/hash 落盘（`:674-684`）。测试覆盖 compare/runner/pull/health/cleanup/mkdir 失败、health_before 失败。 | 通过（见 F1） |
| 输出全量比较 | 详见 §4；`compare_output` 对 8192B 全量解包，要求 finite/allclose，失败不重试。测试覆盖错长度、NaN、错误 shape、全零不匹配。 | 通过 |

## 6. 发现（按严重度）

| # | 严重度 | 位置 | 问题 | 建议/最小修法 |
|---|---|---|---|---|
| F1 | Low | `tools/xmnpu_p1_convtranspose_device.py:661-666` | 当 compare 已成功但 finally 中 `rm -rf` 返回非零时，设置 `failed_at="cleanup"`，但只写 `cleanup["error"]`，**`result["error"]` 仍为 `None`**；`FROZEN.json` 的 `error` 因此为空，诊断不完整。 | 在该分支补 `result["error"] = "cleanup failed rc=%d: ..."`；不改变安全结论。 |
| F2 | Low | `tools/xmnpu_p1_convtranspose_device.py:87-98, 222, 229-237, 247-260` | `PINNED` 为 10 项，`meta.json` 只是预期文件集中的第 11 项，**没有 SHA pin**；`check_artifacts` 仅对 `meta` 做语义检查，未验证 meta 的 `plan_sha256` 等字段与 pin 的交叉一致性。实际 plan/ELF/输入/参考/输出文件都有 pin，故不是设备安全阻断。 | 若要把“frozen artifacts”做成完整哈希闭包，可在生成完成后把 `meta.json` SHA 也纳入配置/pin，或对 meta 的未检查字段做完整交叉校验。 |
| F3 | Low | `tools/xmnpu_p1_convtranspose_device.py:508-513, 675-683` | `run_once` 只拒绝**同名 evidence 目录**；没有跨 `--timestamp` 的全局 FROZEN/单窗口检查，理论上换个 timestamp 可以再次调用 runner。无内部循环，`attempts=1` 仍成立。 | 由 lead/操作流程强制“本 case 只跑一次”，或增加全局 prior-FROZEN 拒绝/证据目录索引检查。 |
| F4 | Low | `tools/xmnpu_p1_convtranspose_device.py:347-365, 542-658` | `.devlock` 仅包住远端 NPU 执行；`device_health`、`mkdir`、`push`、`pull`、cleanup 在锁外执行。与既有 runner 约定一致，但严格按 AGENTS §2“真机操作串行”需要窗口独占、无并发任务。 | 不阻断本 case；建议由窗口调度保证独占，或后续把 host 侧设备操作也纳入统一锁。 |
| F5 | Nit/Low | `tools/xmnpu_p1_convtranspose_device.py:385-389, 421-428` | `_uptime_seconds` 使用 `float()`，会接受 `nan`/`inf`；此时非 `None`，`u1 < u0` 为 false，单调检查可能被绕过（真实 `/proc/uptime` 不应产生该值）。 | 增加 `math.isfinite` 检查，拒绝非有限 uptime。 |
| F6 | Nit | `tools/xmnpu_p1_convtranspose_device.py:601`（测试 `:426`） | `open(out_local, "rb").read()` 未显式关闭，unittest 输出 ResourceWarning；不影响结果。 | 使用 `with open(...) as fh`。 |

以上均不阻断本次离线复核；未发现 HARD error、未发现新 ELF 或新增 waiver。

## 7. 窗口前置条件与结论范围

- 由 lead 批准一个冻结 case 窗口；窗口内只执行本 case 一次，不复用旧 plan、不切 variant、不重试。
- 确认设备已连接、`adb -s 192.168.233.158:5555` 正常、root 保持、`/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run` 已存在且为审阅版本、`.devlock` 可用；宿主机无其他并发 NPU/设备任务。
- 运行 `--check` 应继续输出 `strict=True errors=0 warnings=0 infos=0 waived=42` 和 `targets=1 (plans=1 elfs=2) unwaived=0 waived=42`；若不符立即停止，不进入 `--run`。
- 单窗失败时必须写 `FROZEN.json`、保留证据、清理 remote temp，不换 timestamp 重试；先把失败证据交回 lead/作者离线分析。
- **本次复核未运行设备，不能替代真机结果。** `--check` 的 PASS 仅证明 pin/契约/guard/preflight 和 host 安全路径；真机输出、健康转换、cleanup 与 runner 路径仍需窗口实测。

## 8. 复核证据索引

- `tools/xmnpu_p1_convtranspose_device.py`: 901 行；`tools/test_xmnpu_p1_convtranspose_device.py`: 614 行；35 tests。
- 关键代码位置：pin/ELF baseline `:80-98`；`check_artifacts:217-283`；`guard_summary_ok:286-296`；`_run_script:347-365`；`device_health:392-413`；`_check_transition:416-431`；`compare_output:459-482`；`run_once:499-685`；`main:847-897`。
- guard baseline 行：两个 ELF SHA 在 `tools/xmnpu_guard.py:1244`（demo）和 `:1247`（conv）；worktree 无 guard diff。
- 未修改文件；未执行 adb；未 commit。
