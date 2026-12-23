# int8 设备探针独立 guard 审计（task-111，2026-12-22 20:20–20:39）

> 审计者：kc-guard2。**未运行任何 adb/设备命令**，未改 kc-conv2 的探针文件，未改
> `tools/xmnpu_guard.py` / 测试（本次审计无需改代码）。所有重建/篡改实验只在 `/tmp/kg2_audit/`
> 进行，仓库原产物未动。前置设计/离线计划见 `notes/xmnpu-int8-device-probe-plan.md`（kc-conv2）。

## 1. 结论（逐探针）

| 探针 | plan sha256 | 结论 | 建议顺序 |
|---|---|---|---|
| `quant_dd_shuffle` | `c4c83c7e8c2f02a06b5a32d03ea6b540b63485160712d9a742e54e01e73c6999` | **可放行（单次）**；无 fail-closed 缺口 | 1（最小，1 节点/178 blocks/90,944 B out） |
| `quant_dd_mobile` | `59ba17613d49a9628d71826ac2e956526d9efa71bddf6efbae6e7826adaff370` | **可放行（单次）**；无 fail-closed 缺口 | 2（1 节点/294 blocks/150,528 B out） |
| `qadd_v339` | `ba213683594ad9b8f8245709f0b06a9e76113aa9da72b3ae70d17fd6d8019f76` | **可放行（单次）**，但必须在两个单层 `quant_dd` 探针通过后；4 节点组合无专门 plan SHA 合同，靠 manifest + `--lead-approved-sha256` + 通用绕过检查 | 3（4 节点/147 blocks/3 ELF，动态 elem 与 quant_dd 组合） |

核心判断：

- 三个探针的 plan/ELF/inputs/golden 均可由当前代码逐字节重建并与 `manifest.json` 逐项一致；
  本地 preflight（`--allow-waiver --elf-root <bundle> --template-policy --summary`）全 PASS
  （errors=0，unwaived_errors=0，missing=0）。
- `elem_dd080073.elf` 的 builder provenance（§9.26）与 `int8_quant_dd.elf` 的 provenance
  SHA pin（§9.42）在 `qadd_v339` 4 节点组合里**按 ELF 独立生效**，与单层探针相同；两者均经
  `validate_elf` 的 nonwaivable 检查，任何字节/文件名/kernel 配置不符都会 hard fail。
- 篡改实验（换字节、改文件名、删 ELF、改 kernel 名）在 `--allow-waiver --template-policy`
  下全部 FAIL（rc=1），未被 waiver 放行。
- `run_probe.py --device` 强制 `--lead-approved-sha256` 等于探针 manifest 的 plan sha256，
  错误/缺失在触设备前 `SystemExit` 拒绝；`dry-run`/preflight 必须 PASS；健康检查 before/after、
  `flock` + `timeout 20` + 单次无重试、pull 输出逐字节对 golden、失败即停均存在且符合项目约定。

## 2. 逐探针核验证据（2026-12-22 20:25–20:37）

重建方式：`artifacts/xmnpu/int8/device_probes/run_probe.build_bundle(id, /tmp/kg2_audit/<id>/bundle)`
（build_bundle 会重建并校验 plan/ELF/inputs/golden 的 sha256 与字节数）；`dry_run` 使用同一重建
（`write_artifact=False`，证据写 `/tmp`，不覆盖仓库 `dryrun/*.json`）。

### 2.1 字节与 SHA pin

| 探针 | plan（artifact 与重建、manifest） | ELF | 输入/golden |
|---|---|---|---|
| `quant_dd_shuffle` | `c4c83c7e…6999` / 419 B，一致 | `int8_quant_dd.elf` 3,776 B `35ad9ba5…9073` | 输入 364,544×2；golden 91,136 B `26a16286…3265` |
| `quant_dd_mobile` | `59ba1761…f370` / 421 B，一致 | 同上 | 输入 602,112×2；golden 150,528 B `51c86f9b…38d3` |
| `qadd_v339` | `ba213683…1f76` / 1,447 B，一致 | `dense_cvt.elf` 9,200 B `efb5ffeb…4662`；`elem_dd080073.elf` 2,544 B `fe9879b7…5af1`（kernel `ElemAffineF32Kernel_0f113ba4`）；`int8_quant_dd.elf` `35ad9ba5…9073` | 输入 `a_u8`/`b_u8`/`zero_u8` 各 75,264 B + `zp_b` 301,056 B；golden 75,264 B `ca24b00c…75d2` |

- `manifest.json` 的 `runner` pin：`tools/npu/out/xmnpu_kgraph_run` 179,896 B sha256
  `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`，与当前文件实测一致。
- `qadd_v339/elfs/` 只存动态 `elem_dd080073.elf`；`dense_cvt.elf` 与 `int8_quant_dd.elf` 由
  `build_qadd_v339()` 从仓库固定路径 `artifacts/xmnpu/kernels/{dense_cvt,int8_quant_dd}.elf`
  读取，manifest 仍 pin 其 sha（不是缺失/不一致）。
- 仓库既有 `dryrun/*.json` 的 plan/golden/ELF sha 与 manifest 一致（复核通过）。

### 2.2 ELF provenance / waiver 适用性

- `int8_quant_dd.elf`（3,776 B，290 words，text 2,432 B = 304 words 含 NOP，module
  `int8_quant_dd.mida`，kernel `Int8QuantDdU8Kernel`）：`quant_dd_builder_provenance()` 返回
  ok（“byte-exact QD.build_elf_bytes replay + reviewed SHA-256 pin: 1 kernel”）。§9.42 的实现是
  **builder provenance 降级**（provenance 通过且 `waiver=True` 时，把 stock 模板 policy
  findings 降级为 waived WARN；没有任何 hard 检查被放宽；provenance 失败或 `--no-waiver` 时
  `ELF_QUANT_DD_PROVENANCE_MISMATCH` nonwaivable / stock findings 为 unwaived ERROR）。
  没有单独的 “FASTDISCARD” 代码路径；它就是 `_validate_elf_uncached` 内的同一条 provenance/
  waiver 分支（`tools/xmnpu_guard.py:3328–3348`），在 qadd 4 节点组合中按 ELF 只应用一次，
  不依赖 plan 组合，故适用性成立。
- `elem_dd080073.elf`：`elem_builder_provenance()` 返回 ok，`kind=dynamic`，
  “byte-exact KE.build_elf_bytes replay: 1 kernel(s), dynamic order”。文件名
  `elem_<md5(kernel_name)[:8]>.elf` 与 kernel 名/配置/text 绑定（kernel 配置从 text 反解后要求
  hash 回算 == kernel 名，并逐字节重放）；`fe9879b7…` 不在 `BASELINE_ELF_SHA256`，也不是
  SHA 白名单，只靠 provenance 通过。qadd 的 node `n2_qadd_elem` 引用
  `ElemAffineF32Kernel_0f113ba4` 且参数为 3 TMA + 3 u32，与 ELF `.k_arg`/`.k_abi` 匹配。
- `dense_cvt.elf`（9,200 B `efb5ffeb…`）：在 `BASELINE_ELF_SHA256`（stock demo/baseline 集合），
  `--allow-waiver` 下其 66 条 stock policy findings 被 waived；不在 `REVIEWED_P1_ELF_SHA256`、
  不在 `DEVICE_FAILED_ELF_SHA256`。
- `int8_quant_dd.elf` / `elem_dd080073.elf` 均不在 `DEVICE_FAILED_ELF_SHA256`。
- `--template-policy` 对这三个 kernel（`DenseU8ToF32Kernel`、`ElemAffineF32Kernel_*`、
  `Int8QuantDdU8Kernel`）不增加 TileIR 结构合同：`_validate_elf_with_template_policy`
  （`tools/xmnpu_guard.py:3649`）只对 `tile_*` kernel 走 TileIR grammar（另含已退役 v2a/动态
  tile 的 auto contract），非 `tile_*` 保持 base guard 判定（`tools/xmnpu_guard.py:3705–3710`）。
  即：本组探针的放行依据 = base guard（含 nonwaivable provenance/baseline）+ plan 通用静态校验，
  **不是**模板结构合同；模板合同不覆盖 int8 内核语义（语义靠离线 sim/穷举 + builder provenance
  + 真机探针）。

### 2.3 preflight 实测

命令（三探针分别，`B=/tmp/kg2_audit/<id>/bundle`）：
`tools/mlvenv/bin/python tools/xmnpu_preflight.py "$B/plan.xkg" --allow-waiver --elf-root "$B" --template-policy --summary`：

- `quant_dd_mobile`：**PASS** `plans=1 elfs=1 unwaived_errors=0 waived=11 missing=0`；
  plan errors=0 / ELF errors=0 warnings=11 waived=11。
- `quant_dd_shuffle`：**PASS** 同上（waived=11）。
- `qadd_v339`：**PASS** `plans=1 elfs=3 unwaived_errors=0 waived=88 missing=0`；
  plan errors=0；ELF waived 顺序 `[66, 11, 11]`（dense_cvt/elem/quant_dd）。
- 对照（不加 `--allow-waiver`，仍带 `--template-policy`）：三者全 **FAIL**（rc=1）：
  - mobile/shuffle：`unwaived_errors=4`（plan errors=2、ELF errors=2）；
  - qadd：`unwaived_errors=12`（plan errors=6、ELF errors=[2,2,2]）。
  即 stock 模板 policy 项只在明确 waive + provenance/baseline 成立时才被接受。

### 2.4 dry-run（重建 + 模拟 + preflight）

`run_probe.dry_run(id, bundle_dir=/tmp/..., write_artifact=False)`：三个探针均
`sim_bad=0`、`preflight_ok=True`；qadd 另有 `exhaustive_65536_bad=0`。
（与仓库 `dryrun/{quant_dd_mobile,quant_dd_shuffle,qadd_v339}.json` 字段一致。）

### 2.5 篡改 fail-closed 实验（全部在 `/tmp/kg2_audit/tamper/` 副本上，原产物未改）

条件：preflight `--allow-waiver --elf-root <副本> --template-policy --summary`；全部 rc=1：

| 篡改 | 结果（关键 code） |
|---|---|
| `qadd` 翻转 `elem_dd080073.elf` 末字节 | `ELF_ELEM_PROVENANCE_MISMATCH x1` + stock 项 unwaived（`ISA_CTRL_UNVERIFIED x4, ISA_SYNC_UNVERIFIED x18`） |
| `qadd` 将 elem 改名为 `elem_deadbeef.elf` 并同步改 plan | `ELF_ELEM_PROVENANCE_MISMATCH x1` + stock unwaived |
| `qadd` 翻转 `int8_quant_dd.elf` 末字节 | `ELF_QUANT_DD_PROVENANCE_MISMATCH x1` + stock unwaived |
| `quant_dd_mobile` 翻转 `int8_quant_dd.elf` 末字节 | `ELF_QUANT_DD_PROVENANCE_MISMATCH x1` + stock unwaived |
| `qadd` 翻转 `dense_cvt.elf` 末字节（baseline 失效） | 无 waiver 原因，stock 项全部 unwaived（`ISA_CTRL_UNVERIFIED x24, ISA_SYNC_UNVERIFIED x108`） |
| `qadd` 删除 `elem_dd080073.elf` | `PLAN_ELF_UNRESOLVED x1` |
| `qadd` plan 把 elem kernel 名改为不存在的 `ElemAffineF32Kernel_deadbeef` | `PLAN_KERNEL_MISSING x1` |

结论：provenance、baseline sha 与 plan 结构检查在 `--allow-waiver` 下仍不可绕过；未登记 ELF /
改字节 / 改文件名 / 缺 ELF / 错 kernel 名都会被拒。

### 2.6 `run_probe.py` 设备路径代码审计与拒绝路径实测

（`artifacts/xmnpu/int8/device_probes/run_probe.py:414–510`）

- `--lead-approved-sha256`：`device_run()` 第一件事比较 `lead_approved_sha256.strip().lower()`
  与 `entry["plan_sha256"].lower()`，不符/缺失即 `SystemExit("DEVICE RUN REFUSED ...")`
  （`:441–443`）。实测传 `deadbeef` 与 `None` 均立即 `SystemExit`，未创建证据目录、未执行
  dry-run/health/adb。
- 顺序：dry-run（重建+校验+模拟+preflight PASS，`write_artifact=False`）→ health before
  （`su -c 'id; cat /proc/sys/kernel/random/boot_id; cat /proc/uptime'`，要求 rc0、`uid=0`、
  boot_id 非空、uptime≥0）→ push runner + bundle ELF + plan + inputs 到
  `/data/local/tmp/fsr4_npu/xmnpu/int8probe/` → 单次
  `su -c "{ flock -x 0; cd <rem> && LD_LIBRARY_PATH=... timeout 20 ../xmnpu_kgraph_run
  --plan plan.xkg --elf-dir .. ...; } 0< /data/local/tmp/fsr4_npu/.devlock"` → pull `out.bin`
  与 golden 比较（长度相等且 ndiff=0）→ health after（`boot_id` 不变、uptime 单调、uid=0）
  → `ok = rc==0 and out_ok and health_ok`，失败返回 False（调用方 rc=1），无重试循环。
- 设备目标：`-s 192.168.233.158:5555`（与 manifest 一致）；只写
  `/data/local/tmp/fsr4_npu/xmnpu/int8probe/` 与 `/tmp`；不碰系统分区。
- `test_xmnpu_int8_device.py` 14/14 PASS（离线）。

## 3. 缺口 / 残余风险（均不阻断本次放行）

1. **runner sha 未在 `device_run` 内与 manifest 复核**（低）：manifest 已 pin runner
   sha/md5/bytes，且当前实测一致；但 `device_run` 直接 push `RUNNER`。建议 kc-conv2 后续在
   `device_run` 开头加一条 sha 对比（3 行）或由执行者在窗口前 `sha256sum`
   确认 `6cccfb7a793bb131…`。本次审计已确认当前文件一致。
2. **远端遗留 `out.bin` 未在运行前删除**（低）：`device_run` 只在本地删除旧 `out.bin`，
   `rem` 目录不清空；若同一 ID 重复运行且 runner 在写输出前失败，rc≠0 仍会判 FAIL（不会假
   PASS）；但 runner 返回 0 却未写新输出时可能 pull 到旧文件。建议运行前 `rm -f rem/out.bin`
   或换唯一目录。本次每个探针只跑一次，不触发。
3. **`flock` 只包住 NPU 执行命令**，push/pull/health 在其外（与仓库 `test_xmnpu_dense_cvt.py`、
   `test_xmnpu_elem.py` 等既有脚本模式一致）。前提是 lead 的窗口内无其他设备任务并发；
   若与其他设备脚本并行会有竞态。请按“一次一个探针、一次窗口”执行。
4. **`qadd_v339` 组合没有专门 guard plan SHA 合同**：plan 的 SHA 绑定由 manifest +
   `run_probe.py --lead-approved-sha256` 与 bundle 重建保证；guard 只做通用 plan 静态校验 +
   ELF provenance（不同 ELF 组合不会被 guard 单独 pin 成固定 plan）。因此应通过
   `tools/mlvenv/bin/python artifacts/xmnpu/int8/device_probes/run_probe.py --device qadd_v339
   --lead-approved-sha256 ba213683…` 运行，不要手改 plan 或绕过 run_probe。
5. **语义/数值限制（kc-conv2 已在计划中说明）**：`--template-policy` 不检查 int8 内核语义；
   `qadd_v339` 只有 v_339 层 65536 全对穷举 0 mismatch，f32 2 项倒数在 v_356/v_426 的
   near-half tie 有 1–2/65536 风险（本轮不验 v_356/v_426）；`qadd_v339` 用 replicated `zp_b`
   （301,056 B）未用 broadcast TMA（未真机验证）；`quant_dd` 为 48-bit DD 近似（离线 1,120,576
   元素 + 7,662,000 tie 压力 0 mismatch，非形式证明）；`quant_dd` 输出 padded u8（shuffle
   n=90,944 → 91,136 B；mobile 150,528 = 294×512 恰好整除）。
6. **`--template-policy` 对非 `tile_*` kernel 是 no-op**（设计如此，不是本次缺口）；放行依据
   已在上文写清，避免误认为模板结构合同覆盖 int8 内核。

## 4. 建议执行顺序与窗口

1. 先 `quant_dd_shuffle`（最小：1 节点/178 blocks/90,944 B out），验证 quant_dd 真机 +
   padded 输出 + TMA 自动推进；`--lead-approved-sha256 c4c83c7e…6999`。
2. 再 `quant_dd_mobile`（1 节点/294 blocks/150,528 B out），`--lead-approved-sha256
   59ba1761…f370`。
3. 最后 `qadd_v339`（4 节点/147 blocks，dense→elem→quant_dd，3 ELF），`--lead-approved-sha256
   ba213683…1f76`；前提是两个单层探针都 PASS。

（与 `notes/xmnpu-int8-device-probe-plan.md` §3 的 mobile→shuffle→qadd 顺序均可；关键约束是
qadd_v339 最后、每探针单次、失败即停、不重试、每个 SHA 由 lead 单独批准。若窗口只批一个，先
shuffle 或 mobile 均可。）

每探针运行后记录：设备健康 before/after（boot_id/uptime/uid=0）、`device_rc`、`out_sha256`
vs `golden_sha256`、`out_ndiff`、`elapsed_s`、证据目录；证据默认在
`/tmp/kc_conv2_int8/device_probes/evidence/<probe>_<timestamp>/`（`summary.json`、
`device_run.log`、`out.bin`、`dryrun/`）。失败即停并把证据交给 lead/kc-conv2/kc-guard2，
不自动重试或扩探针。

## 5. 回归与审计环境

- `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → **171/171 PASS**
- `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` → **56/56 PASS**
- `tools/mlvenv/bin/python tools/test_xmnpu_int8_device.py` → **14/14 PASS**
- `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**（38.9 s）
- 本次审计仅新增本 note 与 `notes/xmnpu-guard.md` §9.43 交叉记录；未改 guard/测试/探针文件；
  未触设备；未 git 提交。
- 审计中间产物（仅 `/tmp`）：`/tmp/kg2_audit/<probe>/bundle`、`/tmp/kg2_audit/tamper/`、
  `/tmp/kg2_audit/dryrun_<probe>/`。
