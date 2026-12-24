# P1 ReduceProd 单窗 runner 独立安全复核

- 日期：2026-12-24
- 复核：kc-guard3（task-27；Timeline tree=`tree-0660ddd2eb4d0074`）
- 对象：`tools/xmnpu_p1_reduce_prod_device.py`、`tools/test_xmnpu_p1_reduce_prod_device.py`、`artifacts/xmnpu/p1_reduce_static/case_prod_ax23_kd1_f16/`
- 范围：只读、无 adb/设备、无窗口、无 commit；仅新建本文件。
- **结论：PASS（无阻断项）。** 离线证据完整；在满足下方“唯一单窗前置条件”后，可由 lead 批准一次单窗。未发现可归因于本 runner 的非法 ELF/控制流或必然崩溃路径；真机仍属于未验证状态。

## 1. 实际命令与计数

```text
$ PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python -m py_compile \
    tools/xmnpu_p1_reduce_prod_device.py tools/test_xmnpu_p1_reduce_prod_device.py
rc=0

$ PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python \
    tools/test_xmnpu_p1_reduce_prod_device.py
Ran 35 tests in 1.219s
OK
rc=0

$ PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python \
    tools/xmnpu_p1_reduce_prod_device.py --check
== PLAN .../plan.xkg : PASS (strict=True errors=0 warnings=0 infos=0 waived=88) ==
== XNPU PREFLIGHT: PASS (strict=True, allow_waiver=True, fail_on_warn=False) ==
targets=1 (plans=1 elfs=3) unwaived_errors=0 unwaived_warnings=0 waived=88 missing=0 (unwaived=0)
  [PLAN] .../plan.xkg  sha=53d908ede2ba5f8b  PASS  errors=0 warnings=0(u=0) waived=88 elf_refs=17 missing=0
  [ELF] .../demo_add_f32_copy.elf  sha=5913d2c37967e946  PASS  warnings=11(u=0) waived=11
  [ELF] .../demo_add_f32_mul.elf  sha=1d2b080865edce8b  PASS  warnings=11(u=0) waived=11
  [ELF] .../dense_cvt.elf  sha=efb5ffebff15e202  PASS  warnings=66(u=0) waived=66
REDUCE CHECK PASS: pins + plan + io + guard/preflight strict (waived=88)
rc=0
```

补充：`xmnpu_guard.py plan --summary --no-waiver ...` 返回 rc=1、`errors=88 warnings=0 infos=0 waived=0`。strict 模式的无豁免策略发现为 `ISA_CTRL_UNVERIFIED x16` + `ISA_SYNC_UNVERIFIED x72`，全部来自三个既有 stock ELF baseline；没有 hard error，没有新增 waiver。`test_xmnpu_p1_reduce_prod_device.py` 全部使用 `FakeADB`/`mock`，`test_real_guard_and_preflight_accept_frozen_case` 也只调用 host guard/preflight；本次复核未执行 `--run`，未调用 `adb`/`su`，未接触设备。

## 2. 冻结产物独立核对

目录实际包含 10 个文件（9 个 `PINNED` + `meta.json`）；`inputs/` 目录仅含 `x.bin`；没有额外文件。

| 文件 | 字节 | SHA256 | PINNED |
|---|---:|---|---|
| `demo_add_f32_copy.elf` | 2600 | `5913d2c37967e9463f4c63204f17760e864c8f460c188e53c67d6a807f2877c8` | 是 |
| `demo_add_f32_mul.elf` | 2600 | `1d2b080865edce8b48198fb88d787411c1f84d10f979908d4cd15000ba32049d` | 是 |
| `dense_cvt.elf` | 9200 | `efb5ffebff15e202bb6a3c0ea0d18c5c17a20430c5f49099a9542a5206674662` | 是 |
| `host_y.npy` | 136 | `e2450b9808af168ba671e34f39c3cfa32c6373d8d08b3a1697a5cc61c4b1114a` | 是 |
| `inputs/x.bin` | 4576 | `142beb5bcf66b83509043cefc36154bc795d9e9308cc7646742bc078870bd483` | 是 |
| `io_layout.json` | 1149 | `af5cd513c14b460a4c00db27273d71f167636cc76ad16e116fb263519b66d654` | 是 |
| `model.onnx` | 146 | `95e8a8b47f747a6f9d1c3410e923197b3a3c209173fd291c99ab2c5294a53c40` | 是 |
| `plan.xkg` | 6310 | `53d908ede2ba5f8b8f9e11e493e3226e2c47af5f6c3ee5aec4b641e733b71664` | 是 |
| `reference_y.npy` | 136 | `3fb80b18aa62b25bbcb704a88fc10499248d6739c7288a32a64c36e208e17638` | 是 |
| `meta.json` | 5235 | `e4d361265d6f02e0f730d4a63c310151fa2322757dd738a44ce15ce721ed5b43` | **否** |

- 9 个 PINNED 文件逐项大小/SHA 一致；`PINNED` 不含 `meta.json`；3 个 ELF 与 runner 的 `ELF_BASELINES` 完全一致。
- 3 个 ELF 的 SHA 也存在于 `tools/xmnpu_guard.py` 的 `BASELINE_ELF_SHA256`（分别为 `:1248`、`:1290`、`:1388` 附近）；`git diff --name-only -- tools/xmnpu_guard.py tools/xmnpu_preflight.py` 为空，未发现 guard/preflight 改动。
- 独立解析 `plan.xkg`：17 nodes、22 edges、20 buffers（另有 6 条 `subbuf`）；`in_x` 4576/init `in`，`v_y` 4096/init `out`；与 `_expected_plan_signature()` 完全一致。`meta.plan` 与该签名一致，`meta.plan_sha256` 与实际 plan SHA 一致。
- 额外独立检查：`inputs/x.bin` 前 480 B 为 f16 payload，后 4096 B 全零；用固定 seed 20261224 + 两个符号翻转重生成，payload 逐字节一致。`v_y` 4096 B 中仅前 32 B 是 2 个 f32 逻辑输出（f16 布局），尾部 4064 B 不参与比较（与任务定义一致）。

## 3. 独立数值复核

- 独立从 `inputs/x.bin` 解包成 `[1,2,3,5]`，按 axes `[2,3]` keepdims 做 float32 乘积：`reference_y.npy` 与该独立结果 `max_abs = 0.0`。
- 独立运行 ONNX Runtime CPU（model + 解包后的 x）：与 `reference_y.npy` `max_abs = 0.0`。
- `host_y.npy` vs `reference_y.npy`：`max_abs = 9.956955909729004e-05`，与 `meta.host_vs_reference` 一致，小于 `atol/rtol=0.02`；8 个逻辑值均有限。`reference_y.npy` shape `[1,2,1,1]`、`host_y.npy` 同 shape。
- 结论：host check 的 32B payload 语义、32B/4096B 几何与输入 tail 均有独立证据；未发现误读 padding 的数值问题。

## 4. Runner 安全逻辑逐段复核

| 检查项 | 实现位置 | 结论 |
|---|---|---|
| `--run` 必须 `--confirm-window` | `tools/xmnpu_p1_reduce_prod_device.py:879-913` | 通过；无 confirm 返回 2，不进入 `run_once`。 |
| 唯一 case、唯一 window、无 retry/variant | `:543-576`、`:624`、`:879-929` | 通过；结果固定 `attempts` 最终为 1，`retry=False`、`variant_switch=False`；无循环/自动重试。 |
| 严格 guard/preflight 失败不触设备 | `:352-385`、`:543-551` | 通过；先 `preflight_problems`，失败即抛 `RuntimeError`，早于 `device_health`/`mkdir`/push；测试 `:545-566` 覆盖。 |
| `.devlock` + timeout 30 | `:388-406` | 脚本执行 `exec 0< .devlock`、`flock -x 0`、`timeout 30 ../xmnpu_kgraph_run`；外层 adb 超时 50 s（`:626-628`）。lock 等待是否计入 timeout 见 L2。 |
| push 清单 | `:613-616` | 仅 3 ELF + `plan.xkg` + `x.bin` + `run_reduce.sh`；无其他 ELF/runner/产物推送。 |
| pull 与逻辑 payload | `:638-651`、`:475-488`、`:502-526` | 拉回 `outputs/y.bin`，要求完整 4096 B；只解包前 32 B 与 reference 比较；shape/有限性/长度均有检查。 |
| health before/after 与 boot_id/root/uptime | `:433-472`、`:589-596`、`:669-679` | 通过；before 失败不创建/写远端目录；after 检查 boot_id 不变、uptime 单调、root 保留；失败写入 `FROZEN.json`。 |
| cleanup 与失败冻结 | `:700-729` | 通过；无论失败/异常均尝试清理并写 `result.json`，失败写 `FROZEN.json`，无重试。cleanup rc 分支的 error 字段问题见 L1。 |
| 测试覆盖 | `tools/test_xmnpu_p1_reduce_prod_device.py:384-567` 等 | 35 个用例覆盖成功、mismatch、runner/pull/health/cleanup/mkdir 失败、preflight 拒绝、重复 evidence、CLI 无 confirm；全部 mock。存在覆盖缺口见 §5。 |

未发现：新增 ELF、未知 ELF 引用、非法 plan 绑定、未知同步/控制流 opcode、越界写入、负 offset、超 TMA box、对 padding 的数值比较。3 个 ELF 是既有 stock baseline；plan 只使用 `DenseF16ToF32Kernel`、`DemoAddKernel`（copy/mul）、`DenseF32ToF16Kernel`，无新内核。

## 5. 发现与建议（均为非阻断，LOW）

| ID | 位置 | 发现 | 影响/建议 |
|---|---|---|---|
| L1 | `tools/xmnpu_p1_reduce_prod_device.py:707-712` | cleanup `rc != 0` 时只设置 `cleanup.error`，没有设置顶层 `result["error"]`（异常分支 `:713-719` 才设置）。 | `result.json`/`FROZEN.json` 的 `error` 可能为 `null`，失败原因仅在 `cleanup.error`；不影响 fail-closed，但不利排障。建议同步设置 `result["error"] = "cleanup failed rc=..."`，并加断言测试。 |
| L2 | `:388-406`、`:626-628` | `flock -x 0` 在 `timeout 30` 之前；timeout 只约束拿到锁后的 runner，不约束锁等待。外层 adb 超时 50 s。 | 若 `.devlock` 被占用，命令可能等待至 adb 超时，远端 shell 可能残留；当前窗口应确保锁空闲/无并发。建议改为 `timeout 30 flock -x 0`（或等价有界锁等待）并测试。未发现当前设备有锁占用证据。 |
| L3 | `:502-510`、`:658`、`:475-477` | `run_once` 调 `compare_output(got, ref)` 未传 `io`；内部回退 `_load_io()` 默认 `ART_DIR`。 | 仅当 `run_once(art_dir=非默认)` 时可能用错 io；本次冻结路径 `art_dir=ART_DIR` 不受影响。建议传 `_load_io(art_dir)` 并补测试。 |
| L4 | `:426-430`、`:449-450`、`:462-469` | `_uptime_seconds` 接受 `nan`/`inf`；`_check_transition` 只做 `u1 < u0`，非有限 uptime 可能通过健康检查。 | boot_id/root 仍检查；`/proc/uptime` 正常为有限数，属防御性加固。建议 `math.isfinite` 并测试非有限值。 |
| L5 | `:600-601`、`:617-619` | `mkdir -p remote_dir` 后直接 push，未检查/清理已存在的远端目录。 | 常规时间戳唯一 + evidence 目录拒绝重复；若复用 timestamp 且 evidence parent 不同，旧 `outputs/y.bin` 可能残留。建议 push 前 `rm -rf`/断言目录不存在并测试。 |
| L6 | `:222-253` | `_check_meta` 未校验 `meta.plan_sha256`、`meta.inputs[0].sha256`、`meta.reference.sha256`、`meta.host.sha256` 等自述值；文件 SHA 由 `check_artifacts`/PINNED 覆盖，测试另有 plan_sha 断言。 | 属元数据证据一致性缺口，不是设备安全缺陷。建议补这些字段与 PINNED 的比较；或明确“meta 仅语义、文件以 PINNED 为准”。 |
| L7 | `:272`、`:287-289`、`:646`；测试 `:429` | 多处 `open(...).read()` 未关闭，测试输出大量 `ResourceWarning`。 | 不影响 35/35 通过；建议 with-open 清理。 |

未将 `_check_meta` 的 mentions 或 cleanup error 缺省列为阻断；因为实际文件 SHA/plan/host/input 已由 PINNED 与 guard/preflight 锁定，cleanup 失败仍会 `ok=False` 并写 `FROZEN.json`。

## 6. 唯一单窗建议与判读

**是否允许：允许 lead 批准一次单窗；但先满足以下前置条件。**

必须确认：

1. 设备在线且 root 可用；当前没有其他 NPU/设备任务持有 `.devlock`；不并发 push/run。
2. 远端 `xmnpu_kgraph_run` 已是已审/已知版本，位于 `/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run`（脚本用 `../xmnpu_kgraph_run`）。**runner 不推送、不校验这个二进制**，因此必须由 lead 确认其 SHA/来源；否则即使 3 个 ELF 是 baseline，也不能排除旧 runner 行为差异。
3. 使用新 timestamp，无同名 `evidence_reduce_prod_<ts>`；不重跑失败窗口。
4. 执行命令（仅一次，不重试）：

```bash
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python \
  tools/xmnpu_p1_reduce_prod_device.py --run --confirm-window
```

成功判读：`SINGLE-WINDOW REDUCE: PASS`；`attempts=1`、`retry=False`；`compare.ok=True`、32B payload 对比 `atol/rtol=0.02`、`max_abs` 有限且 ≤0.02；`health_before/after` 均 ok 且 boot_id 不变、root 保留、uptime 单调；`cleanup.ok=True`；evidence 目录有 `result.json`、无 `FROZEN.json`。

失败判读：任何 `RUN REFUSED`（preflight/confirm）不得触设备；若已进入窗口，`FROZEN.json` 存在即按冻结处理，保留 `guard_preflight.txt`、`runner.txt`、`result.json`、`health_*.json` 与 `out_v_y.bin`，不重试、不改 timestamp 重跑；由 lead 决定离线 triage/后续。

**风险分层**：当前离线复核为 **device-NOT-RUN PASS**；真机未知项包括 T=9/4B A-window 语义、8 行 C 写入及远端 runner 版本。没有证据显示需要阻断；窗口失败后应先按冻结流程处置，不自动重试。

## 7. 结论

- 35/35 host tests、py_compile、`REDUCE CHECK PASS`（waived=88）均通过；9 PINNED 与 plan/meta 独立一致；host/ref 独立数值语义一致。
- 3 个 ELF 均为既有 stock baseline，未发现新增 ELF/非法控制流/越界或 padding 误用；guard 88 个 waived 均为 baseline policy-only，无 hard error、无新增 waiver。
- 发现 7 项 LOW 级（见 §5）和一项窗口前置（远端 `xmnpu_kgraph_run` 未校验，见 §6），**均不阻断离线复核**。
- **最终：PASS；允许 lead 批准唯一单窗**，但必须遵守 §6 的前置条件；本文件是唯一写入，未 touch 工具/产物/设备/commit。
