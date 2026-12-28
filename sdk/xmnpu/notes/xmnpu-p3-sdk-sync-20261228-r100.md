# Round 100：Q7 设备队列证据整理集成（只读校验脚本 + 12-26 复跑记录）、R99 计数笔误更正与 SDK 同步记录（2026-12-28，flash/integrate-r100）

> 日期：2026-12-28 · 分支/worktree：`flash/integrate-r100`（`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r100`） · 基线 main `cacf090`（Round 99 校准提交） · TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r100` · **仅主机/离线**，未触设备/adb/su/NPU/重启，不 push，不改验收口径/guard/preflight/阈值/默认行为/ELF/内核库/模型注册表结论。

## 1. 背景与集成

- 源分支：`qwen/device-evidence` @ `30dd68d`（父 `ab95628`，再父 `c626990` = Round 98 校准，即基于 R98 而非 R99 基线；源分支自身未含 R99 内容）。本轮只 cherry-pick 两个提交：
  - `ab95628` → 本 worktree `1e43bba`：新增只读校验脚本 `tools/check_device_queue_evidence.py`（245 行，+245/-0）；
  - `30dd68d` → 本 worktree `0172002`：新增 2026-12-26 P4 真机 15 模型门禁队列复跑证据整理记录 `notes/xmnpu-p4-device-rerun-20261226.md`（160 行，+160/-0）。
  - 两提交均无冲突自动应用；**未带源分支基线历史**；保留 main `cacf090` 的 R99 全部内容（Gemm transA=1 lowering、`test_xmnpu_onnx_gemm_transa.py`、R99 同步记录等）。
- 复核：diff vs `cacf090`（Q7 部分）恰为 2 files +405/-0（`tools/check_device_queue_evidence.py` 245、`notes/xmnpu-p4-device-rerun-20261226.md` 160）；无其它源码/测试/配置改动；`xmnpu_lowering.py`/`xmnpu_ir.py`/importer/registry/内核库/ELF/guard/preflight/阈值/默认行为未改；模型注册表结论未改。
- **性质声明（重要）：Q7 是既有 2026-12-26 设备队列复跑证据的整理记录，不是新的设备实验。** 本轮未重跑设备队列、未写新设备结论、未修改证据源 `.tmp_device_queue/`（保持只读）；不得把该记录写成新设备实验或超出证据的 device proven。

## 2. 本轮改动

- `tools/check_device_queue_evidence.py`（新增，245 行，仅标准库、只读）：
  - 核对 2026-12-26 设备队列复跑证据（默认 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_device_queue`）与 12-22 冻结注册表（`tools/xmnpu_p4_queue.py` 的 `PLAN_REGISTRY`，AST 字面量读取）及 12-22 旧队列报告（`models/reports/p4_device_20261222_100852.json` / `p4_device_bench_20261222_100852.json`）的一致性；
  - 覆盖：15 模型 plan sha256 / plan bytes / tile_backend 与注册表逐项比对、device_compare（max_abs / max_ulp_nonzero / fail_count）与旧队列逐项比对、设备健康记录（47 条 ok/root_uid_0/boot_id 唯一）、队列退出码、bench 汇总对比；只读，不写文件、不触 adb/设备、不修改证据源；退出码 0 = 全部核对项通过，1 = 存在不一致/缺失（如实报告，不补造）。
  - CLI：`--evidence-dir`、`--repo`、`--old-report`、`--old-bench`（均有默认值，与源脚本一致）。
- `notes/xmnpu-p4-device-rerun-20261226.md`（新增，160 行）：Q7 设备的 12-26 复跑证据整理（15 个 f16 模型 15/15 pass、fail_count=0；plan sha/bytes/tile 15/15 与冻结注册表一致；device_compare 与 12-22 旧队列 15/15 逐项一致；bench `plan_bytes` 88,092,436 / `plan_node_count` 147,889 不变，compile_ms +5.71%、graph_core_ms +4.70%、all_steps_elapsed +1.26%；47 条健康记录、boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 前后不变、单窗 08:31:40–08:42:11；证据源文件 sha256/字节、方法、限制与未做项）。**该记录只整理既有证据，非新设备实验。**
- **R99 计数笔误更正（非验收结论变化）**：`notes/xmnpu-p3-sdk-sync-20261228-r99.md` §6（及 SDK 镜像）原写根 `tools/*.py` **348**（基线 `c626990` **347**）；实测 main 顶层 `tools/*.py` = **305**（基线 `c626990` = **304**，R99 新增 `test_xmnpu_onnx_gemm_transa.py` 1），已改为 **305/304** 并加更正说明。R99 notes 计数（395 md / 398 files）与 `git ls-files sdk/xmnpu`（845 / 21,182,197 B）实测不变。**仅计数笔误更正，不改任何验收口径/证据结论。**
- 文档/SDK：`README.md`（新增 Round 100 节 + notes 计数）、`notes/xmnpu-toolchain-status.md` §154、`notes/xmnpu-v1-acceptance.md` 顶部 Round100 注（不改验收口径）、本记录；`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`；SDK 镜像新增 `tools/check_device_queue_evidence.py`、`notes/xmnpu-p4-device-rerun-20261226.md`、`notes/xmnpu-p3-sdk-sync-20261228-r100.md`，更新 `notes/xmnpu-p3-sdk-sync-20261228-r99.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`。

## 3. 复审要点（Q7 证据与限制，保留全部 limitations）

- 证据源全程只读，未修改/删除/移动 `.tmp_device_queue/`；本轮未重跑设备、未触 adb/su/NPU，**不得写 device proven 或“新设备实验”**。
- 证据仅支持「15 个 f16 模型在 2026-12-26 单次设备窗口 fresh 编译 + 真机运行 pass，plan 与 12-22 冻结注册表逐字节一致」；不支持更强泛化宣称。
- **int8 2 模型（`mobilenetv2_int8`、`shufflenetv2_int8`）不在本队列**，且存在 **dry_run 口径冲突**（主报告 `mode=dry_run`/`status=fail`/`precision=f32` vs `models.json` e2e 标 `status=pass`/`mode=device` 引 12-23 证据）；如实并存两处口径，不裁决、不补造。
- **5 个 synthetic 非 CNN 模型单列**（`attn_pool`、`embedding_lookup`、`mlp_tabular`、`seq_tagging_mlp`、`wide_deep_rec`），不在本队列；其证据在 `models/reports/e2e_evidence_20261223/`。
- **编译 HEAD/commit 证据未记录**：`run/results.json` 与设备报告 JSON 无 git/commit/head 字段；仅复跑 md 文字记录开始 main @ `b1a913c`（Round91）、结束 main @ `08c47f2`（Round93，lead 并行推进），具体编译 commit 无法从证据确定。
- **`preflight_summary.json` 的 `plan_sha256` 字段为 null、`sha_match=false`**（摘要未填该字段），但 15 条 preflight `status=pass`/`ok=true`；plan sha 断言实际体现在各 `run/logs/*.preflight.log` 与设备报告 `plan_sha256_expected` vs `device.plan_sha256`（15/15 一致）。
- 未做快照门禁（旧快照对应旧 HEAD，以 fresh 编译 sha 比对替代）；新报告未入库 `models/reports/`；未做 int8/非 CNN/新 host lowering。
- 校验脚本只读、仅标准库；不改验收口径/guard/preflight/阈值/默认行为/ELF/内核库/模型注册表结论。

## 4. 证据与验收状态

- 验收状态沿用 R99 与 ULP Path C 结论：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL；Gate M1 PASS；Gate M4 项1 PASS、项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标；原 23 注册表 22 device_pass = 17+5。**口径不变**。
- Q7 记录不是新设备实验，未改变验收结论；R99 计数笔误更正不改验收结论/证据。
- 校验脚本运行结果（TMPDIR `.tmp_flash_r100/logs/checker.log`，RC=0）：`结论: 全部核对项通过（15/15 PASS、plan sha/bytes/tile 与冻结注册表一致、device_compare 与旧队列一致、健康/退出码/bench 正常）`；健康 47 条全 ok=True/root_uid_0=True、boot_id 唯一且前后不变、QUEUE_EXIT=0、models_ok=15/15。
- py_compile：`tools/check_device_queue_evidence.py`、`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_gemm_transa.py` RC=0。

## 5. 主机回归

- TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r100`；fixtures（`models/prepared` 23、`models/golden` 27、`tools/fsr4/tests` 4 及根临时单数组 npz `ulp_smoke_r100_tmp.npz`）仅临时只读逐文件 symlink，跑后删除；无漏入提交的 symlink/tmp/onnx/npz/__pycache__。
- **47 条目（46 个测试脚本 + py_compile）全部 RC=0**：checker（RC=0，15/15）、py_compile；gemm_transa 63、gemm_rank2_m 46、matmul_rank2_m 24、matmul_batch 19、IR 36、passes 35、lowering 311、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、QA 26/26（36.8s，FAILS []）、softmax 25、resize 36、ncl1d_act 23、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、pool1d_ext 139、pool1d 148、gap1d 111、gmp1d 76、globalmaxpool 86、bn1d 41、io_ncl1d 52、slice1d 38、split1d 33、slice 8、bcast 35、bcast_pos 40、bcast_old 16、concat1d 32、pad1d 65、layout_ops 30、compile 32、robustness 40、ops_kernels 8、p4_evidence 8、ulp_report 23、e2e_registry 5、e2e_model 29。
- 说明：任务清单中的 `test_xmnpu_p4_evidence_matrix.py` 在仓库中不存在（全仓 find 无此文件）；对应 8 项回归为 `tools/test_xmnpu_p4_evidence.py` **8/8 PASS**，已覆盖。`robustness` 经 symlink 写回 `models/reports/p4_robustness.json`，已 `git checkout --` 还原。`test_xmnpu_ulp_report.py` 的 `test_real_repo_smoke` 需根单数组 npz（已临时置入并删除，23/23 PASS）。
- 环境：`tools/mlvenv/bin/python`；非设备；`g++` 未触发新编译。日志：`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r100/logs/`（摘要 `summary.log`）。

## 6. 计数（tracked 与主仓磁盘含 ignored artifacts 口径）

- 本轮 worktree 实测：根 `tools/*.py` **306**（基线 `cacf090` 305 + Q7 `check_device_queue_evidence.py` 1）；根 `notes/*.md` **397**（基线 395 + Q7 记录 1 + 本记录 1），`notes/` 共 **400** 文件（基线 398 + 2）；`git ls-files sdk/xmnpu` **848** files（基线 845 + 新增 `tools/check_device_queue_evidence.py`、`notes/xmnpu-p4-device-rerun-20261226.md`、`notes/xmnpu-p3-sdk-sync-20261228-r100.md` 3）；SDK tracked 字节合计 **21,233,097** B；`du -sb sdk/xmnpu` **21,274,717** B；worktree `find sdk/xmnpu -type f` 848（tracked == 磁盘，无 ignored 残留）。
- 基线 main `cacf090`：`git ls-files sdk/xmnpu` 845 files / 21,182,605 B；根 tools 305 py、notes 395 md / 398 files；根目录 `git diff --stat` vs `cacf090` = 2 files +405/-0（Q7 两个 cherry-pick；不含本轮文档/SDK 同步）。
- R99 计数笔误更正：R99 原写 348/347 更正为 305/304（见 §2；实测 main 顶层 tools），notes/sdk 计数原值不变。
- 主仓 main ff 后实测（`/vol1/1000/DeepSeek 工作区/小米Pad项目`）：根 `tools/*.py` 306；根 `notes/*.md` 397 / `notes/` 400 文件；`git ls-files sdk/xmnpu` 848 files / 21,233,097 B；`find sdk/xmnpu -type f` 1,580 files / 299,646,460 B；`du -sb sdk/xmnpu` 299,713,202 B；`git status` clean
- 提交链：`cacf090 → 1e43bba`（cherry-pick `ab95628`）`→ 0172002`（cherry-pick `30dd68d`）`→ 文档/SDK 同步提交` `→ 校准提交（本节计数，HEAD）`。

## 7. 限制与未做

- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**；Q7 不是新设备实验。
- 未修改证据源 `.tmp_device_queue/`；未重跑设备队列；未写新设备结论；未改验收口径/guard/preflight/阈值/默认行为/ELF/内核库/模型注册表结论。
- Q7 记录的限制全部保留（int8 dry_run 口径冲突、5 synthetic 单列、编译 commit 未记录、`preflight_summary.json` `plan_sha256` null、未做快照门禁、新报告未入库）。
- 主仓仅 `git merge --ff-only`（不 push）；ff 后确认 worktree 与 main 均为 clean。
